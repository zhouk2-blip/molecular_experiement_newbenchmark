#!/usr/bin/env python3
"""Task-agnostic f-RAG / Neural Genetic Search molecular optimizer.

The prepared representation is a compact SAFE-style language in which every
token is a chemically valid, attachment-bearing fragment.  A causal transformer
is pretrained only on fragment sequences cut from the unlabeled corpus.  During
an objective session, scored molecules form a rank-updated population; two
parents supply hard fragments while their remaining fragment union softly biases
the frozen pretrained model.  At every generated token a protected mutation
branch samples the unrestricted pretrained prior.

The implementation follows the fragment-fusion structure of NVlabs/f-RAG and
the inference-time token-union crossover of hyeonahkimm/ngs, adapted to the
fixed 300-call JSONL protocol.  It never proposes a stored corpus molecule:
every suggestion is assembled anew from fragments selected by the generator.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import multiprocessing as mp
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdMolDescriptors
from torch import nn


RDLogger.DisableLog("rdApp.*")

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
FIRST_FRAGMENT_ID = 3

BATCH_SIZE = 10
POPULATION_SIZE = 64
DYNAMIC_VOCAB_SIZE = 256
PARENT_RANK_SCALE = 11.0
FRAGMENT_RANK_SCALE = 13.0
MUTATION_PROBABILITY = 0.15

MAX_VOCAB_FRAGMENTS = 2048
CORPUS_RESERVOIR = 160_000
MAX_MODEL_FRAGMENTS = 5
MAX_SEQUENCE_LENGTH = MAX_MODEL_FRAGMENTS + 2
MAX_GENERATION_EXTRAS = 3

MODEL_DIM = 256
MODEL_LAYERS = 6
MODEL_HEADS = 8
MODEL_FF = 768


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def require_cuda(device: str) -> torch.device:
    if device != "cuda":
        raise ValueError("this implementation requires the assigned cuda device")
    if not torch.cuda.is_available():
        raise RuntimeError("the assigned CUDA device is unavailable")
    return torch.device("cuda:0")


def canonicalize(smiles: str) -> Optional[str]:
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        pieces = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
        if not pieces:
            return None
        mol = max(pieces, key=lambda item: item.GetNumHeavyAtoms())
        if mol.GetNumHeavyAtoms() < 2:
            return None
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    except Exception:
        return None


def _eligible_bonds(mol: Chem.Mol) -> List[int]:
    """Non-ring single bonds used by the SAFE/f-RAG molecular slicer."""
    candidates: List[Tuple[int, int]] = []
    for bond in mol.GetBonds():
        if bond.GetBondType() != Chem.BondType.SINGLE or bond.IsInRing():
            continue
        a = bond.GetBeginAtom()
        b = bond.GetEndAtom()
        if a.GetAtomicNum() <= 1 or b.GetAtomicNum() <= 1:
            continue
        if a.GetDegree() == 1 and b.GetDegree() == 1:
            continue
        # Prefer cuts between substantial environments; this is the same role
        # as the ring-aware slicer in f-RAG, without requiring another package.
        priority = int(a.IsInRing()) + int(b.IsInRing())
        priority += int(a.GetDegree() > 1) + int(b.GetDegree() > 1)
        candidates.append((-priority, bond.GetIdx()))
    candidates.sort()
    return [idx for _priority, idx in candidates]


def _cut_on_bonds(mol: Chem.Mol, bond_ids: Sequence[int]) -> List[str]:
    if not bond_ids:
        return []
    try:
        cut = Chem.FragmentOnBonds(
            mol,
            list(bond_ids),
            addDummies=True,
            dummyLabels=[(1, 1)] * len(bond_ids),
        )
        pieces = Chem.GetMolFrags(cut, asMols=True, sanitizeFrags=True)
    except Exception:
        return []
    answer: List[str] = []
    for piece in pieces:
        dummy_count = sum(atom.GetAtomicNum() == 0 for atom in piece.GetAtoms())
        heavy = piece.GetNumHeavyAtoms()
        if dummy_count not in (1, 2) or not 1 <= heavy <= 36:
            continue
        try:
            smi = Chem.MolToSmiles(piece, canonical=True, isomericSmiles=True)
        except Exception:
            continue
        if smi and smi.count("*") == dummy_count:
            answer.append(smi)
    return answer


def _fragment_sequence(smiles: str, sequence_seed: int) -> Optional[List[str]]:
    """One randomized SAFE-style sequence for unlabeled pretraining."""
    try:
        mol = Chem.MolFromSmiles(smiles)
    except Exception:
        return None
    if mol is None or len(Chem.GetMolFrags(mol)) != 1:
        return None
    bonds = _eligible_bonds(mol)
    if not bonds:
        return None
    rng = random.Random(sequence_seed)
    attempts: List[List[int]] = []
    if len(bonds) >= 2:
        for _ in range(3):
            attempts.append(rng.sample(bonds[: min(16, len(bonds))], 2))
    attempts.append([rng.choice(bonds[: min(16, len(bonds))])])
    for chosen in attempts:
        fragments = _cut_on_bonds(mol, chosen)
        expected = len(chosen) + 1
        if len(fragments) != expected:
            continue
        rng.shuffle(fragments)
        return fragments
    return None


def _fragment_chunk(payload: Tuple[int, List[str], int]) -> List[List[str]]:
    chunk_id, smiles, seed = payload
    result: List[List[str]] = []
    base = seed * 1_000_003 + chunk_id * 65_537
    for offset, item in enumerate(smiles):
        sequence = _fragment_sequence(item, base + offset)
        if sequence is not None:
            result.append(sequence)
    return result


def _reservoir_sample(path: str, size: int, seed: int) -> Tuple[List[str], List[int]]:
    rng = random.Random(seed)
    reservoir: List[str] = []
    heavy_counts: List[int] = []
    valid_index = 0
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            smi = line.strip()
            if not smi or "." in smi:
                continue
            try:
                mol = Chem.MolFromSmiles(smi)
            except Exception:
                mol = None
            if mol is None:
                continue
            heavy = mol.GetNumHeavyAtoms()
            if len(reservoir) < size:
                reservoir.append(smi)
                heavy_counts.append(heavy)
            else:
                location = rng.randrange(valid_index + 1)
                if location < size:
                    reservoir[location] = smi
                    heavy_counts[location] = heavy
            valid_index += 1
    return reservoir, heavy_counts


def _runtime_fragments(smiles: str) -> List[str]:
    """Enumerate scored-molecule arms/linkers for the dynamic vocabulary."""
    try:
        mol = Chem.MolFromSmiles(smiles)
    except Exception:
        return []
    if mol is None:
        return []
    bonds = _eligible_bonds(mol)[:12]
    if not bonds:
        return []
    choices: List[Tuple[int, ...]] = [(idx,) for idx in bonds[:8]]
    if len(bonds) >= 2:
        distances = np.asarray(Chem.GetDistanceMatrix(mol), dtype=float)
        pairs: List[Tuple[float, int, int]] = []
        for pos, first in enumerate(bonds[:10]):
            b1 = mol.GetBondWithIdx(first)
            ends1 = (b1.GetBeginAtomIdx(), b1.GetEndAtomIdx())
            for second in bonds[pos + 1 : 10]:
                b2 = mol.GetBondWithIdx(second)
                ends2 = (b2.GetBeginAtomIdx(), b2.GetEndAtomIdx())
                separation = min(distances[a, b] for a in ends1 for b in ends2)
                pairs.append((float(separation), first, second))
        pairs.sort(reverse=True)
        choices.extend((first, second) for _d, first, second in pairs[:10])
    unique: Dict[str, Tuple[int, int]] = {}
    for choice in choices:
        for fragment in _cut_on_bonds(mol, choice):
            frag_mol = Chem.MolFromSmiles(fragment)
            if frag_mol is None:
                continue
            dummy = sum(atom.GetAtomicNum() == 0 for atom in frag_mol.GetAtoms())
            heavy = frag_mol.GetNumHeavyAtoms()
            if dummy in (1, 2) and 2 <= heavy <= 28:
                unique[fragment] = (heavy, dummy)
    return sorted(unique, key=lambda item: (unique[item][1], unique[item][0], item))


def _fragment_stats(fragment: str) -> Tuple[int, int]:
    mol = Chem.MolFromSmiles(fragment)
    if mol is None:
        return 0, 0
    dummy = sum(atom.GetAtomicNum() == 0 for atom in mol.GetAtoms())
    return mol.GetNumHeavyAtoms(), dummy


def _fragment_feature(fragment: str) -> np.ndarray:
    mol = Chem.MolFromSmiles(fragment)
    if mol is None:
        return np.zeros(48, dtype=np.float32)
    bitvect = rdMolDescriptors.GetMorganFingerprintAsBitVect(mol, 2, nBits=40)
    bits = np.zeros(40, dtype=np.int8)
    DataStructs.ConvertToNumpyArray(bitvect, bits)
    heavy = max(1, mol.GetNumHeavyAtoms())
    dummy = sum(atom.GetAtomicNum() == 0 for atom in mol.GetAtoms())
    aromatic = sum(atom.GetIsAromatic() for atom in mol.GetAtoms() if atom.GetAtomicNum() > 1)
    hetero = sum(
        atom.GetAtomicNum() not in (0, 1, 6)
        for atom in mol.GetAtoms()
    )
    rings = rdMolDescriptors.CalcNumRings(mol)
    stats = np.asarray(
        [
            heavy / 30.0,
            dummy / 2.0,
            rings / 6.0,
            aromatic / heavy,
            hetero / heavy,
            min(1.5, rdMolDescriptors.CalcExactMolWt(mol) / 500.0),
            min(1.5, rdMolDescriptors.CalcNumHBA(mol) / 10.0),
            min(1.5, rdMolDescriptors.CalcNumHBD(mol) / 6.0),
        ],
        dtype=np.float32,
    )
    vector = np.concatenate((1.7 * stats, bits.astype(np.float32)))
    norm = float(np.linalg.norm(vector))
    return vector / max(norm, 1e-8)


def _build_neighbors(features: np.ndarray, count: int = 12) -> np.ndarray:
    n_rows = features.shape[0]
    output = np.empty((n_rows, min(count, n_rows)), dtype=np.int16)
    width = output.shape[1]
    for start in range(0, n_rows, 256):
        stop = min(start + 256, n_rows)
        similarity = features[start:stop] @ features.T
        selected = np.argpartition(similarity, -width, axis=1)[:, -width:]
        selected_scores = np.take_along_axis(similarity, selected, axis=1)
        order = np.argsort(-selected_scores, axis=1)
        output[start:stop] = np.take_along_axis(selected, order, axis=1).astype(np.int16)
    return output


class SafeFragmentGPT(nn.Module):
    """Small causal GPT over complete SAFE fragment tokens."""

    def __init__(
        self,
        vocab_size: int,
        dim: int = MODEL_DIM,
        layers: int = MODEL_LAYERS,
        heads: int = MODEL_HEADS,
        ff_dim: int = MODEL_FF,
        max_length: int = MAX_SEQUENCE_LENGTH,
    ) -> None:
        super().__init__()
        self.max_length = max_length
        self.token = nn.Embedding(vocab_size, dim, padding_idx=PAD_ID)
        self.position = nn.Embedding(max_length, dim)
        block = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dim_feedforward=ff_dim,
            dropout=0.05,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(
            block,
            num_layers=layers,
            norm=nn.LayerNorm(dim),
            enable_nested_tensor=False,
        )
        self.output = nn.Linear(dim, vocab_size, bias=False)
        self.output.weight = self.token.weight
        self.apply(self._initialize)
        with torch.no_grad():
            self.token.weight[PAD_ID].zero_()

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        width = tokens.shape[1]
        if width > self.max_length:
            tokens = tokens[:, -self.max_length :]
            width = tokens.shape[1]
        positions = torch.arange(width, device=tokens.device).unsqueeze(0)
        hidden = self.token(tokens) + self.position(positions)
        causal = torch.triu(
            torch.ones(width, width, dtype=torch.bool, device=tokens.device),
            diagonal=1,
        )
        hidden = self.blocks(
            hidden,
            mask=causal,
            src_key_padding_mask=tokens.eq(PAD_ID),
        )
        return self.output(hidden)


def _encode_sequences(
    sequences: Sequence[Sequence[str]],
    fragment_to_id: Dict[str, int],
) -> np.ndarray:
    rows: List[List[int]] = []
    for sequence in sequences:
        ids = [fragment_to_id[item] for item in sequence if item in fragment_to_id]
        if len(ids) < 2:
            continue
        ids = ids[:MAX_MODEL_FRAGMENTS]
        row = [BOS_ID] + ids + [EOS_ID]
        row += [PAD_ID] * (MAX_SEQUENCE_LENGTH - len(row))
        rows.append(row)
    if not rows:
        return np.zeros((0, MAX_SEQUENCE_LENGTH), dtype=np.int32)
    return np.asarray(rows, dtype=np.int32)


def _train_model(
    data: np.ndarray,
    vocab_size: int,
    device: torch.device,
    seed: int,
    started: float,
) -> Tuple[SafeFragmentGPT, int, float]:
    model = SafeFragmentGPT(vocab_size).to(device)
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=3.0e-4, betas=(0.9, 0.98), weight_decay=0.01
    )
    batch_size = 512
    epoch_steps = max(1, math.ceil(len(data) / batch_size))
    max_steps = min(5_000, max(1_500, 14 * epoch_steps))
    warmup = min(300, max_steps // 8)
    generator = torch.Generator(device="cpu").manual_seed(seed + 101)
    cpu_data = torch.from_numpy(data)
    running = 0.0
    final_loss = float("nan")
    for step in range(max_steps):
        indices = torch.randint(0, len(cpu_data), (batch_size,), generator=generator)
        batch = cpu_data[indices].long().to(device, non_blocking=True)
        inputs = batch[:, :-1]
        targets = batch[:, 1:]
        progress = (step + 1) / max_steps
        cosine = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * progress))
        learning_rate = 3.0e-4 * min(1.0, (step + 1) / warmup) * cosine
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(inputs)
            loss = nn.functional.cross_entropy(
                logits.transpose(1, 2), targets, ignore_index=PAD_ID
            )
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        final_loss = float(loss.detach())
        running += final_loss
        if (step + 1) % 500 == 0:
            log(
                "prepare: step=%d/%d loss=%.4f elapsed=%.1fs"
                % (step + 1, max_steps, running / 500.0, time.time() - started)
            )
            running = 0.0
    model.eval()
    return model, max_steps, final_loss


def run_prepare(args: argparse.Namespace) -> int:
    started = time.time()
    seed = int(args.seed)
    if args.device != "cuda":
        raise ValueError("this implementation requires the assigned cuda device")
    # CUDA is deliberately initialized only after the RDKit worker pool has
    # closed.  Forked chemistry workers therefore never inherit a CUDA context.
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    artifact_dir = Path(args.artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    cpu_cores = int(os.environ.get("HACO_CPU_CORES", "6") or 6)
    torch.set_num_threads(max(1, min(cpu_cores, 6)))
    log("prepare: sampling task-agnostic unlabeled corpus")
    reservoir, heavy_counts = _reservoir_sample(
        args.corpus, CORPUS_RESERVOIR, seed + 17
    )
    if len(reservoir) < 2_000:
        raise RuntimeError("unlabeled corpus is too small for SAFE-GPT pretraining")

    chunk_size = 1_000
    jobs = [
        (index, reservoir[start : start + chunk_size], seed + 31)
        for index, start in enumerate(range(0, len(reservoir), chunk_size))
    ]
    sequences: List[List[str]] = []
    workers = max(1, min(cpu_cores, 6))
    if workers > 1:
        context = mp.get_context("fork")
        with context.Pool(workers) as pool:
            for result in pool.imap(_fragment_chunk, jobs, chunksize=1):
                sequences.extend(result)
    else:
        for job in jobs:
            sequences.extend(_fragment_chunk(job))
    del jobs, reservoir
    device = require_cuda(args.device)
    seed_everything(seed)
    log(
        "prepare: sliced %d SAFE sequences with %d workers in %.1fs"
        % (len(sequences), workers, time.time() - started)
    )
    if len(sequences) < 1_000:
        raise RuntimeError("fragment slicing produced too few training sequences")

    counts: collections.Counter[str] = collections.Counter()
    for sequence in sequences:
        counts.update(sequence)
    fragments = [
        fragment
        for fragment, count in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
        if count >= 3
    ][:MAX_VOCAB_FRAGMENTS]
    if len(fragments) < 256:
        raise RuntimeError("fragment vocabulary is unexpectedly small")
    fragment_to_id = {
        fragment: FIRST_FRAGMENT_ID + index for index, fragment in enumerate(fragments)
    }
    encoded = _encode_sequences(sequences, fragment_to_id)
    del sequences, counts
    if len(encoded) < 1_000:
        raise RuntimeError("too few SAFE sequences survived vocabulary encoding")

    features = np.stack([_fragment_feature(item) for item in fragments]).astype(np.float32)
    neighbors = _build_neighbors(features)
    log(
        "prepare: vocab=%d encoded=%d building %.2fM-parameter SAFE-GPT"
        % (
            len(fragments),
            len(encoded),
            sum(
                parameter.numel()
                for parameter in SafeFragmentGPT(len(fragments) + FIRST_FRAGMENT_ID).parameters()
            )
            / 1.0e6,
        )
    )
    model, train_steps, final_loss = _train_model(
        encoded,
        len(fragments) + FIRST_FRAGMENT_ID,
        device,
        seed,
        started,
    )

    state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    torch.save(state, artifact_dir / "safe_gpt.pt")
    np.savez_compressed(
        artifact_dir / "fragment_index.npz",
        features=features.astype(np.float16),
        neighbors=neighbors,
    )
    low_size = max(5, int(np.quantile(np.asarray(heavy_counts), 0.01)))
    high_size = min(72, int(np.quantile(np.asarray(heavy_counts), 0.995)) + 8)
    payload = {
        "schema_version": 1,
        "seed": seed,
        "fragments": fragments,
        "fragment_counts": [int(max(1, 0)) for _ in fragments],
        "vocab_size": len(fragments) + FIRST_FRAGMENT_ID,
        "model": {
            "dim": MODEL_DIM,
            "layers": MODEL_LAYERS,
            "heads": MODEL_HEADS,
            "ff_dim": MODEL_FF,
            "max_length": MAX_SEQUENCE_LENGTH,
        },
        "training_sequences": int(len(encoded)),
        "training_steps": int(train_steps),
        "final_loss": float(final_loss),
        "heavy_atom_bounds": [low_size, high_size],
        "mutation_probability": MUTATION_PROBABILITY,
        "population_size": POPULATION_SIZE,
    }
    # Counts are useful as a task-agnostic prior.  Reconstruct them from the
    # encoded rows so config remains self-contained and deterministic.
    token_counts = np.bincount(encoded.reshape(-1), minlength=payload["vocab_size"])
    payload["fragment_counts"] = [
        int(token_counts[index + FIRST_FRAGMENT_ID]) for index in range(len(fragments))
    ]
    with (artifact_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, sort_keys=True, separators=(",", ":"))
        handle.write("\n")
    log(
        "prepare: wrote task-agnostic SAFE-GPT/index in %.1fs"
        % (time.time() - started)
    )
    return 0


def _dummy_indices(mol: Chem.Mol) -> List[int]:
    return [atom.GetIdx() for atom in mol.GetAtoms() if atom.GetAtomicNum() == 0]


def _attach(left: Chem.Mol, right: Chem.Mol, rng: random.Random) -> Optional[Chem.Mol]:
    left_dummies = _dummy_indices(left)
    right_dummies = _dummy_indices(right)
    if not left_dummies or not right_dummies:
        return None
    left_dummy = rng.choice(left_dummies)
    right_dummy_local = rng.choice(right_dummies)
    left_neighbors = [
        atom.GetIdx()
        for atom in left.GetAtomWithIdx(left_dummy).GetNeighbors()
        if atom.GetAtomicNum() != 0
    ]
    right_neighbors = [
        atom.GetIdx()
        for atom in right.GetAtomWithIdx(right_dummy_local).GetNeighbors()
        if atom.GetAtomicNum() != 0
    ]
    if not left_neighbors or not right_neighbors:
        return None
    offset = left.GetNumAtoms()
    combined = Chem.CombineMols(left, right)
    editable = Chem.RWMol(combined)
    right_dummy = right_dummy_local + offset
    right_neighbor = right_neighbors[0] + offset
    try:
        editable.AddBond(left_neighbors[0], right_neighbor, Chem.BondType.SINGLE)
        for index in sorted((left_dummy, right_dummy), reverse=True):
            editable.RemoveAtom(index)
        product = editable.GetMol()
        Chem.SanitizeMol(product)
        if len(Chem.GetMolFrags(product)) != 1:
            return None
        return product
    except Exception:
        return None


def _cap_dummies(mol: Chem.Mol) -> Optional[Chem.Mol]:
    editable = Chem.RWMol(mol)
    try:
        for index in sorted(_dummy_indices(mol), reverse=True):
            editable.RemoveAtom(index)
        product = editable.GetMol()
        Chem.SanitizeMol(product)
        if len(Chem.GetMolFrags(product)) != 1:
            return None
        return product
    except Exception:
        return None


def _hard_core(fragment: str) -> Optional[Chem.Mol]:
    mol = Chem.MolFromSmiles(fragment)
    if mol is None:
        return None
    return _cap_dummies(mol)


def _assemble(
    first_hard: str,
    second_hard: str,
    generated: Sequence[str],
    rng: random.Random,
    size_bounds: Tuple[int, int],
) -> Optional[str]:
    first = Chem.MolFromSmiles(first_hard)
    second = Chem.MolFromSmiles(second_hard)
    if first is None or second is None:
        return None
    product = _attach(first, second, rng)
    if product is None:
        return None
    for fragment in generated:
        if not _dummy_indices(product):
            break
        extra = Chem.MolFromSmiles(fragment)
        if extra is None or not _dummy_indices(extra):
            continue
        attached = _attach(product, extra, rng)
        if attached is not None:
            product = attached
    product = _cap_dummies(product)
    if product is None:
        return None
    low, high = size_bounds
    if not low <= product.GetNumHeavyAtoms() <= high:
        return None
    core_a = _hard_core(first_hard)
    core_b = _hard_core(second_hard)
    if core_a is None or core_b is None:
        return None
    # No atom of either hard fragment is removed during assembly.  Checking the
    # two cores makes that invariant explicit before a proposal can be emitted.
    if not product.HasSubstructMatch(core_a) or not product.HasSubstructMatch(core_b):
        return None
    try:
        smiles = Chem.MolToSmiles(product, canonical=True, isomericSmiles=True)
    except Exception:
        return None
    if "*" in smiles or "." in smiles:
        return None
    return canonicalize(smiles)


class FragmentRetriever:
    def __init__(
        self,
        fragments: Sequence[str],
        features: np.ndarray,
        neighbors: np.ndarray,
    ) -> None:
        self.fragments = list(fragments)
        self.features = np.asarray(features, dtype=np.float32)
        norms = np.linalg.norm(self.features, axis=1, keepdims=True)
        self.features = self.features / np.maximum(norms, 1e-8)
        self.neighbors = np.asarray(neighbors, dtype=np.int64)
        self.exact = {
            fragment: FIRST_FRAGMENT_ID + index
            for index, fragment in enumerate(self.fragments)
        }
        self.cache: Dict[str, int] = {}

    def token_id(self, fragment: str) -> int:
        exact = self.exact.get(fragment)
        if exact is not None:
            return exact
        cached = self.cache.get(fragment)
        if cached is not None:
            return cached
        feature = _fragment_feature(fragment)
        index = int(np.argmax(self.features @ feature))
        token = FIRST_FRAGMENT_ID + index
        self.cache[fragment] = token
        return token

    def neighbor_ids(self, token_id: int) -> List[int]:
        position = token_id - FIRST_FRAGMENT_ID
        if not 0 <= position < len(self.fragments):
            return []
        return [FIRST_FRAGMENT_ID + int(item) for item in self.neighbors[position]]

    def fragment(self, token_id: int) -> str:
        return self.fragments[token_id - FIRST_FRAGMENT_ID]


class GeneticSafeOptimizer:
    def __init__(
        self,
        artifact_dir: str,
        device_name: str,
        seed: int,
        initial_observations: Sequence[dict],
    ) -> None:
        seed_everything(seed)
        self.seed = int(seed)
        self.device = require_cuda(device_name)
        self.rng = random.Random(seed + 211)
        self.np_rng = np.random.default_rng(seed + 223)
        self.torch_generator = torch.Generator(device=self.device).manual_seed(seed + 227)
        self.artifact_dir = Path(artifact_dir)
        with (self.artifact_dir / "config.json").open("r", encoding="utf-8") as handle:
            config = json.load(handle)
        fragments = list(config["fragments"])
        index = np.load(self.artifact_dir / "fragment_index.npz", allow_pickle=False)
        self.retriever = FragmentRetriever(
            fragments,
            np.asarray(index["features"], dtype=np.float32),
            np.asarray(index["neighbors"], dtype=np.int64),
        )
        model_config = config["model"]
        self.model = SafeFragmentGPT(
            int(config["vocab_size"]),
            dim=int(model_config["dim"]),
            layers=int(model_config["layers"]),
            heads=int(model_config["heads"]),
            ff_dim=int(model_config["ff_dim"]),
            max_length=int(model_config["max_length"]),
        )
        state = torch.load(
            self.artifact_dir / "safe_gpt.pt",
            map_location="cpu",
            weights_only=True,
        )
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()
        self.size_bounds = tuple(int(value) for value in config["heavy_atom_bounds"])
        self.size_bounds = (max(5, self.size_bounds[0]), min(72, self.size_bounds[1]))

        self.labeled: Dict[str, Tuple[float, int]] = {}
        self.seen: set[str] = set()
        self.proposed: set[str] = set()
        self.fragment_cache: Dict[str, List[str]] = {}
        self.population: List[Tuple[str, float, int]] = []
        self.dynamic: List[Tuple[str, float]] = []
        self.dynamic_aliases: Dict[int, List[Tuple[str, float]]] = {}
        self.observation_counter = 0
        self.generated_tokens = 0
        self.mutated_tokens = 0
        for item in initial_observations:
            self._record(item.get("canonical_smiles") or item.get("smiles", ""), item["score"])
        self._refresh_population()

    def _record(self, smiles: str, score: float) -> None:
        canonical = canonicalize(smiles)
        if canonical is None:
            return
        self.seen.add(canonical)
        value = float(score)
        previous = self.labeled.get(canonical)
        if previous is None:
            self.labeled[canonical] = (value, self.observation_counter)
            self.observation_counter += 1
        elif value > previous[0]:
            self.labeled[canonical] = (value, previous[1])

    def _fragments(self, smiles: str) -> List[str]:
        cached = self.fragment_cache.get(smiles)
        if cached is None:
            cached = _runtime_fragments(smiles)
            self.fragment_cache[smiles] = cached
        return cached

    def _refresh_population(self) -> None:
        ranked = sorted(
            (
                (smiles, score, order)
                for smiles, (score, order) in self.labeled.items()
            ),
            key=lambda item: (-item[1], item[2], item[0]),
        )
        self.population = ranked[:POPULATION_SIZE]
        weights: Dict[str, float] = collections.defaultdict(float)
        for rank, (smiles, _score, _order) in enumerate(self.population):
            rank_weight = math.exp(-rank / FRAGMENT_RANK_SCALE)
            for fragment in self._fragments(smiles):
                weights[fragment] += rank_weight
        self.dynamic = sorted(weights.items(), key=lambda item: (-item[1], item[0]))[
            :DYNAMIC_VOCAB_SIZE
        ]
        aliases: Dict[int, List[Tuple[str, float]]] = collections.defaultdict(list)
        for fragment, weight in self.dynamic:
            aliases[self.retriever.token_id(fragment)].append((fragment, weight))
        self.dynamic_aliases = dict(aliases)
        log(
            "run: rank population=%d dynamic_fragments=%d labels=%d"
            % (len(self.population), len(self.dynamic), len(self.labeled))
        )

    def observe(self, message: dict) -> None:
        for item in message.get("accepted", []):
            self._record(item.get("canonical_smiles") or item.get("smiles", ""), item["score"])
        for item in message.get("rejected", []):
            canonical = canonicalize(item.get("smiles", ""))
            if canonical is not None:
                self.proposed.add(canonical)
        # The population and rank-weighted fragment vocabulary are rebuilt after
        # every accepted observation batch, never across objective processes.
        self._refresh_population()

    def _eligible_parents(self) -> List[Tuple[int, str, float, List[str]]]:
        answer: List[Tuple[int, str, float, List[str]]] = []
        for rank, (smiles, score, _order) in enumerate(self.population):
            fragments = self._fragments(smiles)
            if fragments:
                answer.append((rank, smiles, score, fragments))
        return answer

    def _choose_parents(
        self,
    ) -> Optional[Tuple[Tuple[int, str, float, List[str]], Tuple[int, str, float, List[str]]]]:
        eligible = self._eligible_parents()
        if len(eligible) < 2:
            return None
        weights = np.asarray(
            [math.exp(-item[0] / PARENT_RANK_SCALE) for item in eligible], dtype=float
        )
        weights /= weights.sum()
        chosen = self.np_rng.choice(len(eligible), size=2, replace=False, p=weights)
        return eligible[int(chosen[0])], eligible[int(chosen[1])]

    def _choose_hard_pair(
        self, first: Sequence[str], second: Sequence[str]
    ) -> Optional[Tuple[str, str]]:
        candidates: List[Tuple[float, str, str]] = []
        dynamic_weight = dict(self.dynamic)
        for a in first:
            heavy_a, dummy_a = _fragment_stats(a)
            if dummy_a not in (1, 2):
                continue
            for b in second:
                if a == b:
                    continue
                heavy_b, dummy_b = _fragment_stats(b)
                if dummy_b not in (1, 2):
                    continue
                if heavy_a + heavy_b > self.size_bounds[1]:
                    continue
                # A remaining attachment lets SAFE-GPT contribute an additional
                # token.  Arms from both parents remain eligible for robustness.
                open_bonus = 1.8 if dummy_a + dummy_b >= 3 else 1.0
                size_bonus = math.exp(-abs((heavy_a + heavy_b) - 20.0) / 24.0)
                rank_bonus = 0.2 + dynamic_weight.get(a, 0.0) + dynamic_weight.get(b, 0.0)
                candidates.append((open_bonus * size_bonus * rank_bonus, a, b))
        if not candidates:
            return None
        scores = np.asarray([max(item[0], 1e-8) for item in candidates], dtype=float)
        scores /= scores.sum()
        chosen = int(self.np_rng.choice(len(candidates), p=scores))
        return candidates[chosen][1], candidates[chosen][2]

    def _conditioning(
        self,
        hard_a: str,
        hard_b: str,
        union: Sequence[str],
    ) -> Tuple[int, int, torch.Tensor]:
        hard_a_id = self.retriever.token_id(hard_a)
        hard_b_id = self.retriever.token_id(hard_b)
        bias = torch.zeros(
            len(self.retriever.fragments) + FIRST_FRAGMENT_ID,
            dtype=torch.float32,
            device=self.device,
        )
        for fragment in union:
            token = self.retriever.token_id(fragment)
            bias[token] += 2.2
            for neighbor in self.retriever.neighbor_ids(token)[:5]:
                bias[neighbor] += 0.35
        if self.dynamic:
            maximum = max(weight for _fragment, weight in self.dynamic)
            for fragment, weight in self.dynamic[:128]:
                bias[self.retriever.token_id(fragment)] += 0.75 * weight / maximum
        return hard_a_id, hard_b_id, bias

    def _sample_from_logits(self, logits: torch.Tensor, temperature: float) -> int:
        logits = logits.float() / temperature
        logits[PAD_ID] = -float("inf")
        logits[BOS_ID] = -float("inf")
        sorted_logits, sorted_indices = torch.sort(logits, descending=True)
        probabilities = torch.softmax(sorted_logits, dim=-1)
        cumulative = torch.cumsum(probabilities, dim=-1)
        remove = cumulative > 0.94
        remove[0] = False
        sorted_logits = sorted_logits.masked_fill(remove, -float("inf"))
        probabilities = torch.softmax(sorted_logits, dim=-1)
        sampled = torch.multinomial(
            probabilities, num_samples=1, generator=self.torch_generator
        )
        return int(sorted_indices[sampled].item())

    @torch.inference_mode()
    def _decode_fragments(
        self,
        hard_a: str,
        hard_b: str,
        union: Sequence[str],
    ) -> List[str]:
        hard_a_id, hard_b_id, bias = self._conditioning(hard_a, hard_b, union)
        conditional = [BOS_ID, hard_a_id, hard_b_id]
        prior = [BOS_ID]
        generated: List[str] = []
        open_sites = _fragment_stats(hard_a)[1] + _fragment_stats(hard_b)[1] - 2
        minimum = 1 if open_sites > 0 else 0
        for position in range(MAX_GENERATION_EXTRAS + 1):
            mutation = self.rng.random() < MUTATION_PROBABILITY
            self.generated_tokens += 1
            if mutation:
                self.mutated_tokens += 1
                context = torch.tensor([prior], dtype=torch.long, device=self.device)
                logits = self.model(context)[0, -1]
                temperature = 1.08
            else:
                context = torch.tensor([conditional], dtype=torch.long, device=self.device)
                logits = self.model(context)[0, -1].float() + bias
                temperature = 0.92
            if position < minimum:
                logits = logits.clone()
                logits[EOS_ID] = -float("inf")
            token = self._sample_from_logits(logits, temperature)
            if token == EOS_ID or position == MAX_GENERATION_EXTRAS:
                break
            if mutation:
                fragment = self.retriever.fragment(token)
            else:
                aliases = self.dynamic_aliases.get(token, [])
                if aliases and self.rng.random() < 0.70:
                    alias_weights = np.asarray([max(item[1], 1e-8) for item in aliases])
                    alias_weights = alias_weights / alias_weights.sum()
                    alias_index = int(self.np_rng.choice(len(aliases), p=alias_weights))
                    fragment = aliases[alias_index][0]
                else:
                    fragment = self.retriever.fragment(token)
            generated.append(fragment)
            conditional.append(token)
            prior.append(token)
        return generated

    def _generate_one(self) -> Optional[str]:
        parents = self._choose_parents()
        if parents is None:
            return None
        first, second = parents
        hard_pair = self._choose_hard_pair(first[3], second[3])
        if hard_pair is None:
            return None
        hard_a, hard_b = hard_pair
        remaining = sorted(
            (set(first[3]) | set(second[3])) - {hard_a, hard_b}
        )
        extras = self._decode_fragments(hard_a, hard_b, remaining)
        child = _assemble(hard_a, hard_b, extras, self.rng, self.size_bounds)
        if child is None or child in (first[1], second[1]):
            return None
        return child

    def suggest(self) -> List[str]:
        batch: List[str] = []
        blocked = self.seen | self.proposed
        attempts = 0
        while len(batch) < BATCH_SIZE and attempts < 3_000:
            attempts += 1
            child = self._generate_one()
            if child is None or child in blocked or child in batch:
                continue
            batch.append(child)
        if len(batch) != BATCH_SIZE:
            raise RuntimeError(
                "de novo neural crossover could not fill the fixed suggestion batch"
            )
        self.proposed.update(batch)
        mutation_rate = self.mutated_tokens / max(1, self.generated_tokens)
        log(
            "run: generated batch attempts=%d mutation_tokens=%d/%d (%.3f)"
            % (attempts, self.mutated_tokens, self.generated_tokens, mutation_rate)
        )
        return batch


def _emit(payload: dict) -> None:
    sys.stdout.write(json.dumps(payload, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def run_session(args: argparse.Namespace) -> int:
    first_line = sys.stdin.readline()
    if not first_line:
        return 0
    message = json.loads(first_line)
    if message.get("type") != "init" or int(message.get("protocol_version", -1)) != 1:
        raise ValueError("expected protocol-v1 init message")
    seed = int(message["seed"])
    if message.get("device") != args.device:
        raise ValueError("init device differs from the assigned CLI device")
    optimizer = GeneticSafeOptimizer(
        args.artifact_dir,
        args.device,
        seed,
        message["initial_observations"],
    )
    _emit({"type": "suggest", "smiles": optimizer.suggest()})
    for line in sys.stdin:
        message = json.loads(line)
        message_type = message.get("type")
        if message_type == "stop":
            return 0
        if message_type != "observe":
            raise ValueError("expected observe or stop message")
        optimizer.observe(message)
        if int(message.get("budget_remaining", 0)) > 0:
            _emit({"type": "suggest", "smiles": optimizer.suggest()})
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)
    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--corpus", required=True)
    prepare.add_argument("--artifact-dir", required=True)
    prepare.add_argument("--seed", type=int, required=True)
    prepare.add_argument("--device", choices=("cuda",), required=True)
    run = subparsers.add_parser("run")
    run.add_argument("--artifact-dir", required=True)
    run.add_argument("--device", choices=("cuda",), required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.mode == "prepare":
        return run_prepare(args)
    return run_session(args)


if __name__ == "__main__":
    raise SystemExit(main())
