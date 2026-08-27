#!/usr/bin/env python3
"""GenMol-style whole-fragment diffusion coupled to a task-local Graph-GA.

The prepared model is an absorbing-mask denoiser over attachment-typed BRICS
fragment graphs.  Each state position is an entire valid fragment motif, while
its attachment signature and graph-neighbour mask remain fixed context.  During
optimization, empirical top-quantile parents undergo graph crossover and
mutation, and every resulting fragment graph passes through compatible masked
motif substitution before it can be proposed.  A second channel remasks a whole
fragment of strong observed molecules.  Empirical-rank-weighted whole-fragment
replay after every feedback batch retains the parent method's task-local
distillation and unlabeled-anchor prior.

The implementation is inspired by the official GenMol implementation
(https://github.com/NVIDIA-BioNeMo/genmol) and the official genetic-GFlowNet
implementation (https://github.com/hyeonahkimm/genetic_gfn).  Corpus rows are
used only for unsupervised preparation and never form a proposal library.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, BRICS

RDLogger.DisableLog("rdApp.*")


# ---------------------------------------------------------------------------
# Stable representation and protocol constants
# ---------------------------------------------------------------------------

PAD_ID = 0
MASK_ID = 1
BOS_ID = 2
EOS_ID = 3
UNK_ID = 4
SPECIAL = ("<pad>", "<mask>", "<bos>", "<eos>", "<unk>")
BLOCK = 8
MAX_FRAGS = 6
MAX_LABELS = 7
FRAGMENT_VOCAB = 12000
MULTIVIEW = 3
BATCH_SIZE = 10
REPLAY_ROWS = 48
ANCHOR_ROWS = 24
MAX_HEAVY = 72
DUMMY_RE = re.compile(r"\[(\d+)\*\]")
ONE_DUMMY_RE = re.compile(r"\[(?:\d+)?\*\]|\*")
FALLBACK_TAILS = (
    "O", "N", "F", "Cl", "OC", "NC", "C#N", "C(=O)O", "C(=O)N",
    "c1ccccc1", "c1ccncc1", "C1CCCCC1", "C1CCNCC1",
)


def log(message: str) -> None:
    sys.stderr.write(message + "\n")
    sys.stderr.flush()


def jlog(payload: Dict[str, Any]) -> None:
    sys.stderr.write(json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n")
    sys.stderr.flush()


def seed_everything(seed: int, torch=None) -> None:
    random.seed(seed)
    np.random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


def canonicalize(smiles: str) -> Optional[str]:
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or mol.GetNumHeavyAtoms() < 3 or mol.GetNumHeavyAtoms() > MAX_HEAVY:
            return None
        if len(Chem.GetMolFrags(mol)) != 1:
            return None
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# SAFE-like BRICS fragment codec
# ---------------------------------------------------------------------------

def _break_bonds(mol, bonds: Sequence[Any]):
    """Break bonds and mark each paired end with a stable shared label."""
    editable = Chem.RWMol(mol)
    label = 1
    for specification in bonds:
        ia, ib = specification[0] if isinstance(specification[0], tuple) else specification
        bond = mol.GetBondBetweenAtoms(int(ia), int(ib))
        if bond is None:
            continue
        bond_type = bond.GetBondType()
        editable.RemoveBond(int(ia), int(ib))
        for idx in (int(ia), int(ib)):
            dummy = Chem.Atom(0)
            dummy.SetIsotope(label)
            dummy.SetNoImplicit(True)
            new_idx = editable.AddAtom(dummy)
            editable.AddBond(idx, new_idx, bond_type)
        label += 1
    result = editable.GetMol()
    Chem.SanitizeMol(result)
    return result


def _relabel_fragments(raw: Sequence[Tuple[str, int, int]]) -> List[Tuple[str, int, int]]:
    mapping: Dict[int, int] = {}
    output: List[Tuple[str, int, int]] = []
    for smiles, heavy, dummies in sorted(raw, key=lambda row: (-row[1], -row[2], row[0])):
        for match in DUMMY_RE.finditer(smiles):
            old = int(match.group(1))
            if old not in mapping:
                mapping[old] = len(mapping) + 1
        relabelled = DUMMY_RE.sub(lambda m: "[%d*]" % mapping[int(m.group(1))], smiles)
        output.append((relabelled, heavy, dummies))
    if mapping and max(mapping.values()) > MAX_LABELS:
        return []
    return output


def fragment_smiles(smiles: str, rng: random.Random) -> Optional[List[Tuple[str, int, int]]]:
    """Encode one molecule as an ordered, attachment-labelled fragment sequence."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        bonds = list(BRICS.FindBRICSBonds(mol))
        rng.shuffle(bonds)
        # Different preparation epochs see different legal SAFE factorizations.
        if bonds:
            n_cut = min(len(bonds), MAX_FRAGS - 1)
            n_cut = rng.randint(1, n_cut)
            fragmented = _break_bonds(mol, bonds[:n_cut])
        else:
            fragmented = mol
        pieces = Chem.GetMolFrags(fragmented, asMols=True, sanitizeFrags=True)
        if not pieces or len(pieces) > MAX_FRAGS:
            return None
        raw: List[Tuple[str, int, int]] = []
        for piece in pieces:
            text = Chem.MolToSmiles(piece, canonical=True, isomericSmiles=True)
            n_dummy = sum(atom.GetAtomicNum() == 0 for atom in piece.GetAtoms())
            raw.append((text, piece.GetNumAtoms() - n_dummy, int(n_dummy)))
        return _relabel_fragments(raw)
    except Exception:
        return None


def _bond_code(bond) -> int:
    if bond.GetIsAromatic():
        return 4
    value = bond.GetBondTypeAsDouble()
    if value >= 2.9:
        return 3
    if value >= 1.9:
        return 2
    return 1


def _dummy_records(mol) -> List[Tuple[str, int, int, int]]:
    """Describe attachment chemistry independently of connection isotope."""
    try:
        ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=True))
    except Exception:
        ranks = list(range(mol.GetNumAtoms()))
    records: List[Tuple[str, int, int, int]] = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() != 0:
            continue
        neighbors = [value for value in atom.GetNeighbors() if value.GetAtomicNum() != 0]
        if len(neighbors) != 1:
            return []
        neighbor = neighbors[0]
        bond = mol.GetBondBetweenAtoms(atom.GetIdx(), neighbor.GetIdx())
        heavy_degree = sum(value.GetAtomicNum() != 0 for value in neighbor.GetNeighbors())
        descriptor = "%d:%d:%d:%d:%d" % (
            _bond_code(bond),
            neighbor.GetAtomicNum(),
            int(neighbor.GetIsAromatic()),
            neighbor.GetFormalCharge(),
            heavy_degree,
        )
        records.append(
            (descriptor, int(ranks[atom.GetIdx()]), atom.GetIdx(), int(atom.GetIsotope()))
        )
    return records


def normalize_fragment(fragment: str) -> Optional[Tuple[str, str]]:
    """Strip edge identities while retaining a canonical valid fragment motif."""
    try:
        mol = Chem.MolFromSmiles(fragment)
        if mol is None:
            return None
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() == 0:
                atom.SetIsotope(0)
                atom.SetAtomMapNum(0)
        template = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        normalized = Chem.MolFromSmiles(template)
        if normalized is None:
            return None
        records = _dummy_records(normalized)
        dummy_count = sum(atom.GetAtomicNum() == 0 for atom in normalized.GetAtoms())
        if len(records) != dummy_count:
            return None
        signature = "ROOT" if not records else "|".join(sorted(row[0] for row in records))
        return template, signature
    except Exception:
        return None


def instantiate_fragment(template: str, target: str) -> Optional[str]:
    """Map a typed vocabulary motif onto one seed fragment's graph edges."""
    try:
        replacement = Chem.MolFromSmiles(template)
        target_mol = Chem.MolFromSmiles(target)
        if replacement is None or target_mol is None:
            return None
        replacement_records = _dummy_records(replacement)
        target_records = _dummy_records(target_mol)
        if sorted(row[0] for row in replacement_records) != sorted(
            row[0] for row in target_records
        ):
            return None
        replacement_groups: Dict[str, List[Tuple[int, int]]] = collections.defaultdict(list)
        target_groups: Dict[str, List[int]] = collections.defaultdict(list)
        for descriptor, rank, atom_index, _isotope in replacement_records:
            replacement_groups[descriptor].append((rank, atom_index))
        for descriptor, _rank, _atom_index, isotope in target_records:
            if isotope <= 0:
                return None
            target_groups[descriptor].append(isotope)
        for descriptor in sorted(replacement_groups):
            replacement_atoms = sorted(replacement_groups[descriptor])
            target_labels = sorted(target_groups[descriptor])
            if len(replacement_atoms) != len(target_labels):
                return None
            for (_rank, atom_index), isotope in zip(replacement_atoms, target_labels):
                replacement.GetAtomWithIdx(atom_index).SetIsotope(int(isotope))
        return Chem.MolToSmiles(replacement, canonical=True, isomericSmiles=True)
    except Exception:
        return None


def bridge_fragments(fragments: Sequence[str]) -> Optional[str]:
    """Reconnect paired SAFE attachment labels into a sanitized graph."""
    if not fragments:
        return None
    if len(fragments) == 1:
        if DUMMY_RE.search(fragments[0]):
            return None
        return canonicalize(fragments[0])
    try:
        mol = Chem.MolFromSmiles(".".join(fragments))
        if mol is None:
            return None
        labels: Dict[int, List[int]] = collections.defaultdict(list)
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() == 0:
                labels[int(atom.GetIsotope())].append(atom.GetIdx())
        if not labels or any(label <= 0 or len(indices) != 2 for label, indices in labels.items()):
            return None
        joins: List[Tuple[int, int, Any]] = []
        for indices in labels.values():
            ends: List[Tuple[int, Any]] = []
            for dummy_idx in indices:
                dummy = mol.GetAtomWithIdx(dummy_idx)
                neighbors = [neighbor for neighbor in dummy.GetNeighbors() if neighbor.GetAtomicNum() != 0]
                if len(neighbors) != 1:
                    return None
                neighbor = neighbors[0]
                bond = mol.GetBondBetweenAtoms(dummy_idx, neighbor.GetIdx())
                ends.append((neighbor.GetIdx(), bond.GetBondType()))
            joins.append((ends[0][0], ends[1][0], ends[0][1]))
        editable = Chem.RWMol(mol)
        for first, second, bond_type in joins:
            if first == second or editable.GetBondBetweenAtoms(first, second) is not None:
                return None
            editable.AddBond(first, second, bond_type)
        dummy_indices = sorted(
            [idx for indices in labels.values() for idx in indices], reverse=True
        )
        for idx in dummy_indices:
            editable.RemoveAtom(idx)
        result = editable.GetMol()
        Chem.SanitizeMol(result)
        return canonicalize(Chem.MolToSmiles(result, isomericSmiles=True))
    except Exception:
        return None


class Vocab:
    def __init__(self, tokens: Sequence[str], signatures: Sequence[str]):
        self.itos = list(tokens)
        self.stoi = {token: index for index, token in enumerate(self.itos)}
        if tuple(self.itos[: len(SPECIAL)]) != SPECIAL:
            raise ValueError("invalid whole-fragment vocabulary special-token prefix")
        self.signatures = list(signatures)
        if not self.signatures or self.signatures[0] != "<none>":
            raise ValueError("invalid attachment-signature vocabulary")
        self.signature_stoi = {
            signature: index for index, signature in enumerate(self.signatures)
        }
        self.size = len(self.itos)
        self.token_signature = np.zeros(self.size, dtype=np.int64)
        self.signature_tokens: Dict[int, List[int]] = collections.defaultdict(list)
        for index, token in enumerate(self.itos[len(SPECIAL) :], start=len(SPECIAL)):
            normalized = normalize_fragment(token)
            if normalized is None:
                continue
            signature_id = self.signature_stoi.get(normalized[1], 0)
            self.token_signature[index] = signature_id
            if signature_id:
                self.signature_tokens[signature_id].append(index)


@dataclass
class Encoding:
    ids: List[int]
    types: List[int]
    topology: List[int]
    fragments: List[str]


def encode_molecule(smiles: str, vocab: Vocab, rng: random.Random) -> Optional[Encoding]:
    fragmented = fragment_smiles(smiles, rng)
    if not fragmented:
        return None
    fragmented = list(fragmented)
    rng.shuffle(fragmented)
    fragments = [row[0] for row in fragmented]
    ids: List[int] = [BOS_ID]
    types: List[int] = [0]
    for fragment in fragments:
        normalized = normalize_fragment(fragment)
        if normalized is None:
            return None
        token, signature = normalized
        ids.append(vocab.stoi.get(token, UNK_ID))
        types.append(vocab.signature_stoi.get(signature, 0))
    ids.append(EOS_ID)
    types.append(0)
    if len(ids) > BLOCK:
        return None
    topology = [0] * len(ids)
    labels: Dict[int, List[int]] = collections.defaultdict(list)
    for fragment_index, fragment in enumerate(fragments):
        for value in DUMMY_RE.findall(fragment):
            labels[int(value)].append(fragment_index)
    if len(fragments) > 1:
        if not labels or any(len(positions) != 2 for positions in labels.values()):
            return None
        for positions in labels.values():
            first, second = positions
            if first == second:
                return None
            topology[first + 1] |= 1 << second
            topology[second + 1] |= 1 << first
    return Encoding(ids=ids, types=types, topology=topology, fragments=fragments)


def decode_sequence(ids: Sequence[int], encoding: Encoding, vocab: Vocab) -> Optional[str]:
    fragments: List[str] = []
    for offset, target in enumerate(encoding.fragments, start=1):
        value = int(ids[offset])
        if value == UNK_ID:
            fragments.append(target)
            continue
        if value < len(SPECIAL) or value >= vocab.size:
            return None
        expected_type = encoding.types[offset]
        if expected_type <= 0 or int(vocab.token_signature[value]) != expected_type:
            return None
        instantiated = instantiate_fragment(vocab.itos[value], target)
        if instantiated is None:
            return None
        fragments.append(instantiated)
    return bridge_fragments(fragments)


# ---------------------------------------------------------------------------
# Corpus preparation
# ---------------------------------------------------------------------------

_WORKER: Dict[str, Any] = {}


def _worker_init(vocab_tokens: List[str], signatures: List[str], seed: int) -> None:
    _WORKER["vocab"] = Vocab(vocab_tokens, signatures)
    _WORKER["seed"] = int(seed)


def _worker_chunk(job: Tuple[int, List[str]]) -> bytes:
    index, lines = job
    vocab: Vocab = _WORKER["vocab"]
    rng = random.Random(_WORKER["seed"] * 1000003 + index * 9176)
    rows = np.zeros((len(lines) * MULTIVIEW, 3, BLOCK), dtype=np.uint16)
    kept = 0
    for smiles in lines:
        if not smiles or "." in smiles:
            continue
        seen_views: set = set()
        for _ in range(MULTIVIEW):
            encoding = encode_molecule(smiles, vocab, rng)
            if encoding is None:
                continue
            key = (tuple(encoding.ids), tuple(encoding.types), tuple(encoding.topology))
            if key in seen_views:
                continue
            seen_views.add(key)
            eligible = [
                token != UNK_ID and signature > 0
                for token, signature in zip(encoding.ids[1:-1], encoding.types[1:-1])
            ]
            if not any(eligible):
                continue
            width = len(encoding.ids)
            rows[kept, 0, :width] = np.asarray(encoding.ids, dtype=np.uint16)
            rows[kept, 1, :width] = np.asarray(encoding.types, dtype=np.uint16)
            rows[kept, 2, :width] = np.asarray(encoding.topology, dtype=np.uint16)
            kept += 1
    return rows[:kept].tobytes()


def build_vocab(
    corpus_path: str, seed: int, scan: int = 70000
) -> Tuple[List[str], List[str]]:
    counter: collections.Counter = collections.Counter()
    rng = random.Random(seed + 31)
    kept = 0
    with open(corpus_path, "r", encoding="utf-8") as handle:
        for line in handle:
            smiles = line.strip()
            if not smiles or "." in smiles:
                continue
            found = False
            for _ in range(MULTIVIEW):
                fragmented = fragment_smiles(smiles, rng)
                if not fragmented:
                    continue
                for fragment, _heavy, _dummies in fragmented:
                    normalized = normalize_fragment(fragment)
                    if normalized is not None:
                        counter[normalized[0]] += 1
                        found = True
            if not found:
                continue
            kept += 1
            if kept >= scan:
                break
    tokens = list(SPECIAL)
    for token, count in sorted(counter.items(), key=lambda item: (-item[1], item[0])):
        if count < 2:
            continue
        tokens.append(token)
        if len(tokens) >= FRAGMENT_VOCAB:
            break
    signature_values = set()
    for token in tokens[len(SPECIAL) :]:
        normalized = normalize_fragment(token)
        if normalized is not None:
            signature_values.add(normalized[1])
    signatures = ["<none>"] + sorted(signature_values)
    return tokens, signatures


def build_torch(device: str):
    import torch

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_num_threads(max(1, int(os.environ.get("HACO_CPU_CORES", "1"))))
    except Exception:
        pass
    return torch


def make_model_class(torch):
    import torch.nn as nn

    class MaskedFragmentGraph(nn.Module):
        def __init__(
            self,
            vocab_size: int,
            signature_size: int,
            dim: int,
            layers: int,
            heads: int,
            dropout: float = 0.05,
        ):
            super().__init__()
            self.token = nn.Embedding(vocab_size, dim)
            self.position = nn.Embedding(BLOCK, dim)
            self.signature = nn.Embedding(signature_size, dim)
            self.topology = nn.Embedding(1 << MAX_FRAGS, dim)
            self.noise = nn.Sequential(nn.Linear(1, dim), nn.SiLU(), nn.Linear(dim, dim))
            layer = nn.TransformerEncoderLayer(
                d_model=dim,
                nhead=heads,
                dim_feedforward=4 * dim,
                dropout=dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.blocks = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
            self.norm = nn.LayerNorm(dim)
            self.head = nn.Linear(dim, vocab_size)

        def forward(self, x, noise_level, valid, type_ids, topology):
            positions = torch.arange(x.shape[1], device=x.device)[None]
            hidden = (
                self.token(x)
                + self.position(positions)
                + self.signature(type_ids)
                + self.topology(topology)
            )
            hidden = hidden + self.noise(noise_level.float()[:, None, None])
            hidden = self.blocks(hidden, src_key_padding_mask=~valid)
            return self.head(self.norm(hidden))

    return MaskedFragmentGraph


def constrain_fragment_logits(
    torch, logits, type_ids, token_signature, positions=None
):
    """Only whole motifs with the seed slot's attachment type may be sampled."""
    compatible = token_signature[None, None, :] == type_ids[:, :, None]
    constrained_positions = type_ids[:, :, None] > 0
    if positions is not None:
        constrained_positions = constrained_positions & positions[:, :, None]
    return logits.masked_fill(constrained_positions & ~compatible, -float("inf"))


def corrupt_batch(torch, clean, valid, types, generator=None):
    """Absorbing-mask path over complete compatible fragment motifs."""
    batch = clean.shape[0]
    probability = 0.12 + 0.76 * torch.rand(batch, device=clean.device, generator=generator)
    eligible = (
        valid
        & (clean != BOS_ID)
        & (clean != EOS_ID)
        & (clean != UNK_ID)
        & (types > 0)
    )
    mask = (torch.rand(clean.shape, device=clean.device, generator=generator) < probability[:, None]) & eligible
    missing = eligible.any(dim=1) & ~mask.any(dim=1)
    if bool(missing.any()):
        rows = torch.nonzero(missing, as_tuple=False).flatten()
        for row in rows.tolist():
            candidates = torch.nonzero(eligible[row], as_tuple=False).flatten()
            if len(candidates):
                mask[row, candidates[0]] = True
    noisy = torch.where(mask, torch.full_like(clean, MASK_ID), clean)
    return noisy, mask, probability


def run_prepare(args) -> int:
    started = time.monotonic()
    seed = int(args.seed)
    seed_everything(seed)
    os.makedirs(args.artifact_dir, exist_ok=True)
    log("prepare: attachment-typed whole-fragment prior on %s" % args.device)

    vocab_tokens, signatures = build_vocab(args.corpus, seed)
    vocab = Vocab(vocab_tokens, signatures)
    log(
        "prepare: fragment_vocabulary=%d attachment_types=%d views=%d"
        % (vocab.size, len(signatures) - 1, MULTIVIEW)
    )

    with open(args.corpus, "r", encoding="utf-8") as handle:
        lines = [line.strip() for line in handle if line.strip()]
    maximum = 650000 if args.device == "cuda" else 120000
    if len(lines) > maximum:
        lines = random.Random(seed + 1).sample(lines, maximum)

    cores = max(1, min(6, int(os.environ.get("HACO_CPU_CORES", "1"))))
    chunk_size = 1600
    jobs = [
        (index, lines[index * chunk_size : (index + 1) * chunk_size])
        for index in range((len(lines) + chunk_size - 1) // chunk_size)
    ]
    blocks: List[np.ndarray] = []
    fragment_deadline = started + (520.0 if args.device == "cuda" else 260.0)
    if cores > 1:
        import multiprocessing as mp

        context = mp.get_context("fork")
        with context.Pool(
            cores,
            initializer=_worker_init,
            initargs=(vocab_tokens, signatures, seed),
        ) as pool:
            for payload in pool.imap_unordered(_worker_chunk, jobs, chunksize=2):
                array = np.frombuffer(payload, dtype=np.uint16).reshape(-1, 3, BLOCK)
                if array.size:
                    blocks.append(array.copy())
                if time.monotonic() >= fragment_deadline:
                    pool.terminate()
                    break
    else:
        _worker_init(vocab_tokens, signatures, seed)
        for job in jobs:
            array = np.frombuffer(_worker_chunk(job), dtype=np.uint16).reshape(
                -1, 3, BLOCK
            )
            if array.size:
                blocks.append(array.copy())
            if time.monotonic() >= fragment_deadline:
                break
    data = (
        np.concatenate(blocks, axis=0)
        if blocks
        else np.zeros((0, 3, BLOCK), dtype=np.uint16)
    )
    del blocks, jobs, lines
    if data.shape[0] < 1000:
        raise RuntimeError("too few valid fragment sequences")
    lengths = (data[:, 0, :] != PAD_ID).sum(axis=1)
    length_hist = np.bincount(lengths, minlength=BLOCK + 1).astype(np.int64)
    anchor_rng = np.random.default_rng(seed + 19)
    anchor_indices = anchor_rng.choice(data.shape[0], min(30000, data.shape[0]), replace=False)
    anchors = data[anchor_indices].copy()
    log("prepare: sequences=%d elapsed=%.1fs" % (len(data), time.monotonic() - started))

    torch = build_torch(args.device)
    seed_everything(seed, torch)
    if args.device == "cuda" and torch.cuda.is_available():
        dev = torch.device("cuda:0")
        dim, layers, heads, batch_size = 384, 8, 6, 192
        deadline = started + 3260.0
    else:
        dev = torch.device("cpu")
        dim, layers, heads, batch_size = 192, 4, 4, 48
        deadline = started + 1450.0
    Model = make_model_class(torch)
    model = Model(vocab.size, len(signatures), dim, layers, heads).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.98), weight_decay=0.01)
    use_amp = dev.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp else torch.float32
    host_data = torch.from_numpy(data.astype(np.int64, copy=False))
    token_signature = torch.tensor(vocab.token_signature, dtype=torch.long, device=dev)
    generator = torch.Generator().manual_seed(seed + 23)
    max_steps = 32000
    warmup = 400
    train_started = time.monotonic()
    training_span = max(60.0, deadline - train_started)
    running = 0.0
    step = 0
    model.train()
    while step < max_steps:
        now = time.monotonic()
        if step % 20 == 0 and now >= deadline:
            break
        indices = torch.randint(0, len(host_data), (batch_size,), generator=generator)
        sampled = host_data[indices].to(dev)
        clean = sampled[:, 0, :]
        types = sampled[:, 1, :]
        topology = sampled[:, 2, :]
        valid = clean != PAD_ID
        width = max(3, int(valid.sum(dim=1).max().item()))
        clean = clean[:, :width].contiguous()
        types = types[:, :width].contiguous()
        topology = topology[:, :width].contiguous()
        valid = valid[:, :width].contiguous()
        noisy, masked, probability = corrupt_batch(torch, clean, valid, types)
        progress = min(1.0, (now - train_started) / training_span)
        cosine = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
        learning_rate = 3e-4 * min(1.0, (step + 1) / warmup) * cosine
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            logits = model(noisy, probability, valid, types, topology)
        logits = constrain_fragment_logits(
            torch, logits.float(), types, token_signature, masked
        )
        token_loss = torch.nn.functional.cross_entropy(
            logits.transpose(1, 2), clean, reduction="none"
        )
        per_row = (token_loss * masked.float()).sum(dim=1) / masked.sum(dim=1).clamp_min(1)
        # Uniform time weighting avoids letting the easy low-noise path dominate.
        weights = (1.0 / probability.clamp_min(0.12))
        weights = weights / weights.mean()
        loss = (per_row * weights).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        running += float(loss.detach())
        step += 1
        if step % 500 == 0:
            log("prepare: step=%d loss=%.4f elapsed=%.0fs" % (step, running / 500.0, time.monotonic() - started))
            running = 0.0

    torch.save({name: value.detach().cpu() for name, value in model.state_dict().items()},
               os.path.join(args.artifact_dir, "model.pt"))
    np.save(os.path.join(args.artifact_dir, "anchors.npy"), anchors)
    np.save(os.path.join(args.artifact_dir, "length_hist.npy"), length_hist)
    with open(os.path.join(args.artifact_dir, "config.json"), "w", encoding="utf-8") as handle:
        json.dump(
            {
                "vocab": vocab_tokens,
                "signatures": signatures,
                "dim": dim,
                "layers": layers,
                "heads": heads,
                "block": BLOCK,
                "representation": "attachment_typed_fragment_graph",
                "multiview": MULTIVIEW,
                "train_rows": int(data.shape[0]),
                "train_steps": int(step),
                "seed": seed,
            },
            handle,
            separators=(",", ":"),
        )
    log("prepare: complete steps=%d elapsed=%.1fs" % (step, time.monotonic() - started))
    return 0


# ---------------------------------------------------------------------------
# Graph-GA operators
# ---------------------------------------------------------------------------

def _single_cut_fragments(mol, rng: random.Random) -> List[str]:
    candidates = [
        bond for bond in mol.GetBonds()
        if not bond.IsInRing() and bond.GetBondType() == Chem.BondType.SINGLE
        and bond.GetBeginAtom().GetAtomicNum() > 1 and bond.GetEndAtom().GetAtomicNum() > 1
    ]
    if not candidates:
        return []
    brics_pairs = {tuple(sorted(spec[0])) for spec in BRICS.FindBRICSBonds(mol)}
    weighted = [bond for bond in candidates if tuple(sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))) in brics_pairs]
    bond = rng.choice(weighted or candidates)
    try:
        broken = Chem.FragmentOnBonds(
            mol, [bond.GetIdx()], addDummies=True, dummyLabels=[(1, 1)]
        )
        fragments = Chem.GetMolFrags(broken, asMols=True, sanitizeFrags=True)
        output = []
        for fragment in fragments:
            text = Chem.MolToSmiles(fragment, canonical=True, isomericSmiles=True)
            text = re.sub(r"\[(?:1)?\*\]", "[1*]", text)
            if len(DUMMY_RE.findall(text)) == 1:
                output.append(text)
        return output
    except Exception:
        return []


def graph_crossover(first: str, second: str, rng: random.Random) -> Optional[str]:
    """Swap graph components across compatible single-bond cuts."""
    first_mol = Chem.MolFromSmiles(first)
    second_mol = Chem.MolFromSmiles(second)
    if first_mol is None or second_mol is None:
        return None
    for _ in range(12):
        left = _single_cut_fragments(first_mol, rng)
        right = _single_cut_fragments(second_mol, rng)
        if not left or not right:
            break
        candidates_left = [value for value in left if Chem.MolFromSmiles(value).GetNumHeavyAtoms() >= 2]
        candidates_right = [value for value in right if Chem.MolFromSmiles(value).GetNumHeavyAtoms() >= 2]
        if not candidates_left or not candidates_right:
            continue
        child = bridge_fragments([rng.choice(candidates_left), rng.choice(candidates_right)])
        if child is not None and child not in (first, second):
            return child
    return None


def graph_mutation(smiles: str, rng: random.Random) -> Optional[str]:
    """Apply an atom/bond graph mutation and retain only sanitized products."""
    parent = Chem.MolFromSmiles(smiles)
    if parent is None:
        return None
    for _ in range(30):
        editable = Chem.RWMol(parent)
        operation = rng.randrange(5)
        try:
            if operation == 0:  # atom substitution
                choices = [atom.GetIdx() for atom in editable.GetAtoms() if atom.GetAtomicNum() > 1 and not atom.GetIsAromatic()]
                if not choices:
                    continue
                atom = editable.GetAtomWithIdx(rng.choice(choices))
                atom.SetAtomicNum(rng.choice((6, 6, 7, 8, 9, 16, 17)))
                atom.SetFormalCharge(0)
            elif operation == 1:  # append a small atom at an available valence
                choices = [atom.GetIdx() for atom in editable.GetAtoms() if atom.GetAtomicNum() in (6, 7, 8, 16)]
                if not choices:
                    continue
                new_atom = Chem.Atom(rng.choice((6, 6, 6, 7, 8, 9)))
                new_idx = editable.AddAtom(new_atom)
                editable.AddBond(rng.choice(choices), new_idx, Chem.BondType.SINGLE)
            elif operation == 2:  # remove a terminal non-ring atom
                choices = [
                    atom.GetIdx() for atom in editable.GetAtoms()
                    if atom.GetDegree() == 1 and not atom.IsInRing() and atom.GetAtomicNum() > 1
                ]
                if not choices or editable.GetNumAtoms() <= 5:
                    continue
                editable.RemoveAtom(rng.choice(choices))
            elif operation == 3:  # alter a non-ring bond order
                choices = [bond for bond in editable.GetBonds() if not bond.IsInRing() and not bond.GetIsAromatic()]
                if not choices:
                    continue
                bond = rng.choice(choices)
                new_type = Chem.BondType.DOUBLE if bond.GetBondType() == Chem.BondType.SINGLE else Chem.BondType.SINGLE
                bond.SetBondType(new_type)
            else:  # add a short branch, a stronger topology mutation than one atom
                choices = [atom.GetIdx() for atom in editable.GetAtoms() if atom.GetAtomicNum() in (6, 7)]
                if not choices:
                    continue
                first_idx = editable.AddAtom(Chem.Atom(6))
                second_idx = editable.AddAtom(Chem.Atom(rng.choice((6, 7, 8))))
                editable.AddBond(rng.choice(choices), first_idx, Chem.BondType.SINGLE)
                editable.AddBond(first_idx, second_idx, Chem.BondType.SINGLE)
            child_mol = editable.GetMol()
            Chem.SanitizeMol(child_mol)
            child = canonicalize(Chem.MolToSmiles(child_mol, isomericSmiles=True))
            if child is not None and child != smiles:
                return child
        except Exception:
            continue
    return None


# ---------------------------------------------------------------------------
# Online hybrid optimizer
# ---------------------------------------------------------------------------

@dataclass
class Observation:
    smiles: str
    score: float
    source: str


@dataclass
class RepairSpec:
    smiles: str
    source: str
    strength: float
    all_fragments: bool


class HybridOptimizer:
    def __init__(self, artifact_dir: str, device: str, seed: int):
        self.started = time.monotonic()
        self.seed = int(seed)
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        self.torch = build_torch(device)
        seed_everything(seed, self.torch)
        if device == "cuda" and self.torch.cuda.is_available():
            self.dev = self.torch.device("cuda:0")
            self.torch.cuda.manual_seed_all(seed)
        else:
            self.dev = self.torch.device("cpu")
        with open(os.path.join(artifact_dir, "config.json"), "r", encoding="utf-8") as handle:
            config = json.load(handle)
        self.vocab = Vocab(config["vocab"], config["signatures"])
        Model = make_model_class(self.torch)
        self.model = Model(
            self.vocab.size,
            len(self.vocab.signatures),
            int(config["dim"]),
            int(config["layers"]),
            int(config["heads"]),
        ).to(self.dev)
        state = self.torch.load(os.path.join(artifact_dir, "model.pt"), map_location="cpu", weights_only=True)
        self.model.load_state_dict(state)
        self.model.eval()
        self.online_optimizer = self.torch.optim.AdamW(
            self.model.parameters(), lr=2.5e-5, betas=(0.9, 0.98), weight_decay=0.002
        )
        self.anchors = self.torch.from_numpy(
            np.load(os.path.join(artifact_dir, "anchors.npy")).astype(np.int64)
        )
        self.token_signature = self.torch.tensor(
            self.vocab.token_signature, dtype=self.torch.long, device=self.dev
        )
        self.observations: List[Observation] = []
        self.by_smiles: Dict[str, Observation] = {}
        self.seen: set = set()
        self.emitted_source: Dict[str, str] = {}
        self.fp_cache: Dict[str, Any] = {}
        self.round = 0
        self.stagnation = 0
        self.last_best = -float("inf")
        self.generation_counter: collections.Counter = collections.Counter()

    def elapsed(self) -> float:
        return time.monotonic() - self.started

    def add_observation(self, smiles: str, score: float, source: str) -> None:
        canonical = canonicalize(smiles)
        if canonical is None or canonical in self.by_smiles:
            return
        observation = Observation(canonical, float(score), source)
        self.observations.append(observation)
        self.by_smiles[canonical] = observation
        self.seen.add(canonical)

    def ranked(self) -> List[Observation]:
        return sorted(self.observations, key=lambda row: (row.score, row.smiles), reverse=True)

    def top_quantile(self) -> List[Observation]:
        ranked = self.ranked()
        if not ranked:
            return []
        cutoff = max(2, int(math.ceil(0.25 * len(ranked))))
        cutoff = min(len(ranked), cutoff)
        elite = ranked[:cutoff]
        # If the score surface is tied, retain structural diversity rather than
        # pretending the arbitrary tie order is evidence.
        if len({row.score for row in ranked}) == 1:
            elite = ranked
        return elite

    def select_parent(self, elite: Sequence[Observation]) -> Observation:
        weights = np.asarray([(len(elite) - index) ** 2 for index in range(len(elite))], dtype=float)
        weights /= weights.sum()
        return elite[int(self.np_rng.choice(len(elite), p=weights))]

    def make_graph_offspring(self, elite: Sequence[Observation]) -> Optional[str]:
        if not elite:
            return None
        first = self.select_parent(elite)
        second = self.select_parent(elite)
        child: Optional[str] = None
        if len(elite) >= 2 and self.rng.random() < 0.82:
            child = graph_crossover(first.smiles, second.smiles, self.rng)
        if child is None:
            child = first.smiles
        if self.rng.random() < 0.88 or child == first.smiles:
            mutated = graph_mutation(child, self.rng)
            if mutated is not None:
                child = mutated
        return child if child not in self.seen else None

    def fingerprint(self, smiles: str):
        if smiles not in self.fp_cache:
            mol = Chem.MolFromSmiles(smiles)
            self.fp_cache[smiles] = (
                AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024) if mol is not None else None
            )
        return self.fp_cache[smiles]

    def _mask_encoding(self, encoding: Encoding, spec: RepairSpec) -> Tuple[List[int], List[bool]]:
        ids = list(encoding.ids)
        masked = [False] * len(ids)
        eligible = [
            position
            for position in range(1, 1 + len(encoding.fragments))
            if encoding.types[position] > 0
            and self.vocab.signature_tokens.get(encoding.types[position])
        ]
        if not eligible:
            return ids, masked
        positions = eligible if spec.all_fragments else [self.rng.choice(eligible)]
        for position in positions:
            ids[position] = MASK_ID
            masked[position] = True
        return ids, masked

    def repair_many(self, specs: Sequence[RepairSpec]) -> List[Tuple[Optional[str], str]]:
        encoded: List[Tuple[Encoding, RepairSpec, List[int], List[bool]]] = []
        for offset, spec in enumerate(specs):
            stable = int(hashlib.sha256((spec.smiles + str(offset)).encode()).hexdigest()[:8], 16)
            encoding = encode_molecule(spec.smiles, self.vocab, random.Random(self.seed + self.round * 100003 + stable))
            if encoding is None or not encoding.fragments:
                continue
            ids, mask = self._mask_encoding(encoding, spec)
            if any(mask):
                encoded.append((encoding, spec, ids, mask))
        if not encoded:
            return []

        torch = self.torch
        width = max(len(row[2]) for row in encoded)
        batch = len(encoded)
        values = torch.full((batch, width), PAD_ID, dtype=torch.long, device=self.dev)
        original = torch.full_like(values, PAD_ID)
        types = torch.zeros_like(values)
        topology = torch.zeros_like(values)
        active = torch.zeros((batch, width), dtype=torch.bool, device=self.dev)
        valid = torch.zeros((batch, width), dtype=torch.bool, device=self.dev)
        for index, (encoding, _spec, ids, mask) in enumerate(encoded):
            length = len(ids)
            values[index, :length] = torch.tensor(ids, dtype=torch.long, device=self.dev)
            original[index, :length] = torch.tensor(encoding.ids, dtype=torch.long, device=self.dev)
            types[index, :length] = torch.tensor(
                encoding.types, dtype=torch.long, device=self.dev
            )
            topology[index, :length] = torch.tensor(
                encoding.topology, dtype=torch.long, device=self.dev
            )
            active[index, :length] = torch.tensor(mask, dtype=torch.bool, device=self.dev)
            valid[index, :length] = True
        total_masked = active.sum(dim=1)
        steps = 7 if self.elapsed() < 3000 else 4
        use_amp = self.dev.type == "cuda"
        amp_dtype = torch.bfloat16 if use_amp else torch.float32
        self.model.eval()
        with torch.no_grad():
            for step in range(steps):
                level = active.sum(dim=1).float() / valid.sum(dim=1).clamp_min(1)
                with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    logits = self.model(values, level, valid, types, topology)
                logits = constrain_fragment_logits(
                    torch, logits.float(), types, self.token_signature, active
                )
                temperature = 1.04 + 0.12 * min(3, self.stagnation) + 0.04 * (steps - step - 1)
                scaled = logits / temperature
                # Penalizing the exact source motif makes a masked position a
                # genuine whole-fragment substitution without overriding the
                # learned attachment-conditioned prior.
                scaled.scatter_add_(
                    2,
                    original.unsqueeze(-1),
                    torch.full_like(
                        original.unsqueeze(-1), -0.55, dtype=scaled.dtype
                    ),
                )
                probabilities = torch.softmax(scaled, dim=-1)
                draws = torch.multinomial(probabilities.view(-1, self.vocab.size), 1).view(batch, width)
                confidence = probabilities.gather(2, draws.unsqueeze(-1)).squeeze(-1)
                reveal = torch.zeros_like(active)
                for row in range(batch):
                    positions = torch.nonzero(active[row], as_tuple=False).flatten()
                    if not len(positions):
                        continue
                    remaining_target = int(math.ceil(float(total_masked[row]) * (math.cos(0.5 * math.pi * (step + 1) / steps) ** 2)))
                    n_reveal = max(1, len(positions) - remaining_target)
                    if step == steps - 1:
                        n_reveal = len(positions)
                    chosen = positions[torch.topk(confidence[row, positions], min(n_reveal, len(positions))).indices]
                    reveal[row, chosen] = True
                values = torch.where(reveal, draws, values)
                active &= ~reveal
                values = torch.where(active, torch.full_like(values, MASK_ID), values)
        output: List[Tuple[Optional[str], str]] = []
        rows = values.detach().cpu().numpy()
        for row, (encoding, spec, _ids, _mask) in zip(rows, encoded):
            output.append((decode_sequence(row, encoding, self.vocab), spec.source))
        return output

    def _proposal_specs(self, count: int) -> List[RepairSpec]:
        elite = self.top_quantile()
        specs: List[RepairSpec] = []
        if not elite:
            return specs
        for index in range(count):
            if index % 2 == 0:
                child = self.make_graph_offspring(elite)
                if child is not None:
                    specs.append(RepairSpec(child, "graph_ga_repair", 0.32 + 0.12 * self.rng.random(), True))
            else:
                parent = self.select_parent(elite)
                strength = 0.42 + 0.28 * self.rng.random()
                specs.append(RepairSpec(parent.smiles, "direct_diffusion", strength, False))
        return specs

    def _offer(self, pool: List[Tuple[str, str]], candidate: Optional[str], source: str) -> None:
        self.generation_counter["raw"] += 1
        if candidate is None:
            self.generation_counter["invalid"] += 1
            return
        canonical = canonicalize(candidate)
        if canonical is None:
            self.generation_counter["invalid"] += 1
            return
        if canonical in self.seen or any(canonical == previous for previous, _ in pool):
            self.generation_counter["duplicate"] += 1
            return
        pool.append((canonical, source))

    def _diverse_batch(self, pool: Sequence[Tuple[str, str]]) -> List[Tuple[str, str]]:
        remaining = list(pool)
        selected: List[Tuple[str, str]] = []
        selected_fps: List[Any] = []
        source_count: collections.Counter = collections.Counter()
        while remaining and len(selected) < BATCH_SIZE:
            best_index = 0
            best_value = -float("inf")
            for index, (smiles, source) in enumerate(remaining):
                fp = self.fingerprint(smiles)
                similarity = max(DataStructs.BulkTanimotoSimilarity(fp, selected_fps)) if fp is not None and selected_fps else 0.0
                balance = 0.12 if source_count[source] < (len(selected) + 1) / 2 else 0.0
                value = (1.0 - similarity) + balance + self.rng.random() * 1e-5
                if value > best_value:
                    best_value = value
                    best_index = index
            smiles, source = remaining.pop(best_index)
            selected.append((smiles, source))
            fp = self.fingerprint(smiles)
            if fp is not None:
                selected_fps.append(fp)
            source_count[source] += 1
        return selected

    def _emergency_scaffolds(self, count: int) -> List[RepairSpec]:
        """Construct fresh graphs, then still route each through masked repair."""
        specs: List[RepairSpec] = []
        index = 0
        while len(specs) < count and index < 500:
            chain = 2 + ((self.round * 17 + index) % 18)
            tail = FALLBACK_TAILS[(self.round * 7 + index) % len(FALLBACK_TAILS)]
            prefix = "C" * chain
            raw = prefix + tail if index % 3 else "N" + prefix + tail
            canonical = canonicalize(raw)
            index += 1
            if canonical is None or canonical in self.seen:
                continue
            specs.append(RepairSpec(canonical, "constructed_repair", 0.12, True))
        return specs

    def propose(self) -> List[str]:
        began = time.monotonic()
        pool: List[Tuple[str, str]] = []
        passes = 0
        for _ in range(10):
            if len(pool) >= 32:
                break
            specs = self._proposal_specs(64)
            if not specs:
                break
            repaired = self.repair_many(specs)
            passes += 1
            for candidate, source in repaired:
                self._offer(pool, candidate, source)
            if self.elapsed() > 3300:
                break
        if len(pool) < BATCH_SIZE:
            for _ in range(5):
                repaired = self.repair_many(self._emergency_scaffolds(80))
                for candidate, source in repaired:
                    self._offer(pool, candidate, source)
                if len(pool) >= BATCH_SIZE:
                    break

        chosen = self._diverse_batch(pool)
        # A protocol-safe final guard.  These molecules are newly constructed
        # graphs, never corpus selections; it is reached only if the trained
        # repair policy failed to return ten valid strings after bounded retries.
        fallback_index = 0
        while len(chosen) < BATCH_SIZE and fallback_index < 2000:
            chain = 3 + ((self.round * 29 + fallback_index) % 32)
            tail = FALLBACK_TAILS[(self.round + fallback_index) % len(FALLBACK_TAILS)]
            raw = ("C" * chain) + tail
            fallback_index += 1
            candidate = canonicalize(raw)
            if candidate is None or candidate in self.seen or any(candidate == value for value, _ in chosen):
                continue
            chosen.append((candidate, "protocol_guard"))
        if len(chosen) != BATCH_SIZE:
            raise RuntimeError("could not construct a complete valid batch")

        for smiles, source in chosen:
            self.seen.add(smiles)
            self.emitted_source[smiles] = source
        self.generation_counter["emitted"] += len(chosen)
        jlog(
            {
                "event": "generation",
                "round": self.round + 1,
                "passes": passes,
                "pool": len(pool),
                "sources": dict(collections.Counter(source for _, source in chosen)),
                "raw": int(self.generation_counter["raw"]),
                "invalid": int(self.generation_counter["invalid"]),
                "duplicate": int(self.generation_counter["duplicate"]),
                "elapsed_s": round(self.elapsed(), 2),
                "batch_s": round(time.monotonic() - began, 2),
            }
        )
        return [smiles for smiles, _ in chosen]

    def empirical_weights(self) -> Dict[str, float]:
        if not self.observations:
            return {}
        scores = [observation.score for observation in self.observations]
        counts = collections.Counter(scores)
        below: Dict[float, int] = {}
        running = 0
        for score in sorted(counts):
            below[score] = running
            running += counts[score]
        n = len(scores)
        weights: Dict[str, float] = {}
        for observation in self.observations:
            quantile = (below[observation.score] + 0.5 * counts[observation.score]) / n
            weights[observation.smiles] = 0.10 + 0.90 * quantile ** 3
        return weights

    def replay(self) -> None:
        if not self.observations or self.elapsed() > 3300:
            return
        weights_by_smiles = self.empirical_weights()
        observations = list(self.observations)
        probabilities = np.asarray([weights_by_smiles[row.smiles] for row in observations], dtype=float)
        probabilities /= probabilities.sum()
        steps = 6 if self.elapsed() < 2800 else 3
        torch = self.torch
        use_amp = self.dev.type == "cuda"
        amp_dtype = torch.bfloat16 if use_amp else torch.float32
        self.model.train()
        total_loss = 0.0
        completed = 0
        source_rows: collections.Counter = collections.Counter()
        try:
            for step in range(steps):
                count = min(REPLAY_ROWS, max(16, len(observations)))
                indices = self.np_rng.choice(len(observations), size=count, replace=True, p=probabilities)
                rows: List[Encoding] = []
                row_weights: List[float] = []
                for offset, index in enumerate(indices):
                    observation = observations[int(index)]
                    stable = int(hashlib.md5((observation.smiles + str(step) + str(offset)).encode()).hexdigest()[:8], 16)
                    encoding = encode_molecule(observation.smiles, self.vocab, random.Random(self.seed + stable))
                    if encoding is None:
                        continue
                    if not any(
                        token != UNK_ID and signature > 0
                        for token, signature in zip(
                            encoding.ids[1:-1], encoding.types[1:-1]
                        )
                    ):
                        continue
                    rows.append(encoding)
                    row_weights.append(weights_by_smiles[observation.smiles])
                    source_rows[observation.source] += 1
                if not rows:
                    break
                anchor_count = min(ANCHOR_ROWS, len(self.anchors))
                anchor_indices = self.np_rng.integers(0, len(self.anchors), size=anchor_count)
                anchor_rows = self.anchors[anchor_indices]
                width = max(
                    max(len(row.ids) for row in rows),
                    int((anchor_rows[:, 0, :] != PAD_ID).sum(dim=1).max().item()),
                )
                width = min(BLOCK, width)
                clean = torch.zeros((len(rows) + anchor_count, width), dtype=torch.long)
                types = torch.zeros_like(clean)
                topology = torch.zeros_like(clean)
                for row_index, row in enumerate(rows):
                    row_width = min(width, len(row.ids))
                    clean[row_index, :row_width] = torch.tensor(
                        row.ids[:row_width], dtype=torch.long
                    )
                    types[row_index, :row_width] = torch.tensor(
                        row.types[:row_width], dtype=torch.long
                    )
                    topology[row_index, :row_width] = torch.tensor(
                        row.topology[:row_width], dtype=torch.long
                    )
                clean[len(rows) :] = anchor_rows[:, 0, :width]
                types[len(rows) :] = anchor_rows[:, 1, :width]
                topology[len(rows) :] = anchor_rows[:, 2, :width]
                normalized = np.asarray(row_weights, dtype=np.float32)
                normalized /= max(1e-6, float(normalized.mean()))
                sample_weights = torch.tensor(
                    list(normalized) + [0.45] * anchor_count, dtype=torch.float32, device=self.dev
                )
                clean = clean.to(self.dev)
                types = types.to(self.dev)
                topology = topology.to(self.dev)
                valid = clean != PAD_ID
                noisy, masked, probability = corrupt_batch(
                    torch, clean, valid, types
                )
                with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    logits = self.model(
                        noisy, probability, valid, types, topology
                    )
                logits = constrain_fragment_logits(
                    torch, logits.float(), types, self.token_signature, masked
                )
                token_loss = torch.nn.functional.cross_entropy(
                    logits.transpose(1, 2), clean, reduction="none"
                )
                per_row = (token_loss * masked.float()).sum(dim=1) / masked.sum(dim=1).clamp_min(1)
                loss = (per_row * sample_weights).sum() / sample_weights.sum().clamp_min(1e-6)
                self.online_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 0.6)
                self.online_optimizer.step()
                total_loss += float(loss.detach())
                completed += 1
        except Exception as exc:
            log("run: replay skipped after error %r" % (exc,))
        self.model.eval()
        jlog(
            {
                "event": "rank_replay",
                "round": self.round,
                "steps": completed,
                "loss": round(total_loss / max(1, completed), 5),
                "sources": {key: int(value) for key, value in sorted(source_rows.items())},
            }
        )

    def observe(self, accepted: Sequence[Dict[str, Any]]) -> None:
        previous_best = max((row.score for row in self.observations), default=-float("inf"))
        for entry in accepted:
            smiles = entry.get("canonical_smiles") or entry.get("smiles", "")
            canonical = canonicalize(smiles)
            if canonical is None:
                continue
            source = self.emitted_source.get(canonical, "feedback")
            self.add_observation(canonical, float(entry["score"]), source)
        current_best = max((row.score for row in self.observations), default=previous_best)
        self.stagnation = self.stagnation + 1 if current_best <= previous_best else 0
        self.last_best = current_best
        self.round += 1
        self.replay()


# ---------------------------------------------------------------------------
# JSONL run loop and CLI
# ---------------------------------------------------------------------------

def run_loop(args) -> int:
    first = sys.stdin.readline()
    if not first:
        return 0
    try:
        initial = json.loads(first)
    except json.JSONDecodeError:
        return 0
    if initial.get("type") != "init":
        return 0
    seed = int(initial.get("seed", 0))
    seed_everything(seed)
    device = str(initial.get("device") or args.device)
    artifact_dir = str(initial.get("artifact_dir") or args.artifact_dir)
    optimizer = HybridOptimizer(artifact_dir, device, seed)
    for entry in initial.get("initial_observations", []):
        optimizer.add_observation(entry["smiles"], float(entry["score"]), "initial")
    remaining = int(initial.get("budget_remaining", 290))
    log("run: device=%s initial=%d remaining=%d" % (device, len(optimizer.observations), remaining))
    waiting_seconds = 0.0
    while True:
        if remaining > 0:
            suggestions = optimizer.propose()
            sys.stdout.write(json.dumps({"type": "suggest", "smiles": suggestions}, separators=(",", ":")) + "\n")
            sys.stdout.flush()
        waiting = time.monotonic()
        line = sys.stdin.readline()
        waiting_seconds += time.monotonic() - waiting
        if not line:
            break
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            break
        kind = message.get("type")
        if kind == "stop":
            jlog(
                {
                    "event": "final",
                    "rounds": optimizer.round,
                    "waiting_s": round(waiting_seconds, 2),
                    "wall_s": round(optimizer.elapsed(), 2),
                    "evaluations_used": message.get("evaluations_used"),
                    "final_best": message.get("final_best"),
                }
            )
            break
        if kind != "observe":
            break
        optimizer.observe(message.get("accepted", []))
        remaining = int(message.get("budget_remaining", 0))
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="masked SAFE diffusion and Graph-GA optimizer")
    subparsers = parser.add_subparsers(dest="mode", required=True)
    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--corpus", required=True)
    prepare.add_argument("--artifact-dir", required=True)
    prepare.add_argument("--seed", type=int, required=True)
    prepare.add_argument("--device", choices=("cpu", "cuda"), required=True)
    run = subparsers.add_parser("run")
    run.add_argument("--artifact-dir", required=True)
    run.add_argument("--device", choices=("cpu", "cuda"), required=True)
    args = parser.parse_args(argv)
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if args.mode == "prepare":
        return run_prepare(args)
    return run_loop(args)


if __name__ == "__main__":
    raise SystemExit(main())
