#!/usr/bin/env python3
"""GenMol-style masked SAFE diffusion coupled to a task-local Graph-GA.

The prepared model is an absorbing-mask discrete denoiser over BRICS/SAFE-like
fragment strings.  During optimization, empirical top-quantile parents undergo
graph crossover and mutation, and every resulting fragment sequence passes
through masked neural repair before it can be proposed.  A second channel
directly remasks fragments of strong observed molecules.  Following every
feedback batch, empirical-rank-weighted masked-denoising replay distils useful
outputs of both channels into the task-local denoiser, while an unlabeled anchor
loss conservatively retains the pretrained chemical prior.  Repair lineage is
retained through feedback so a Bayesian-bootstrap posterior over child-minus-
best-parent rank gain can allocate the two repair contexts and select a diverse
incumbent-expected-improvement batch from the valid decoded pool.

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
SEP_ID = 2
BOS_ID = 3
EOS_ID = 4
SPECIAL = ("<pad>", "<mask>", "<sep>", "<bos>", "<eos>")
SEP = "<sep>"
BLOCK = 128
MAX_FRAGS = 6
MAX_LABELS = 7
BATCH_SIZE = 10
REPLAY_ROWS = 48
ANCHOR_ROWS = 24
MAX_HEAVY = 72
TOKEN_RE = re.compile(r"(\[[^\]]+\]|Br|Cl|Si|Se|se|As|@@|%\d{2}|.)")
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


def fragments_to_tokens(fragments: Sequence[str]) -> List[str]:
    tokens: List[str] = []
    for index, fragment in enumerate(fragments):
        if index:
            tokens.append(SEP)
        tokens.extend(TOKEN_RE.findall(fragment))
    return tokens


def tokens_to_fragments(tokens: Sequence[str]) -> Optional[List[str]]:
    pieces: List[List[str]] = [[]]
    for token in tokens:
        if token == SEP:
            pieces.append([])
        else:
            pieces[-1].append(token)
    fragments = ["".join(piece) for piece in pieces]
    return None if any(not fragment for fragment in fragments) else fragments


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
    def __init__(self, tokens: Sequence[str]):
        self.itos = list(tokens)
        self.stoi = {token: index for index, token in enumerate(self.itos)}
        if tuple(self.itos[: len(SPECIAL)]) != SPECIAL:
            raise ValueError("invalid vocabulary special-token prefix")
        self.size = len(self.itos)
        self.attachment_ids = {
            index for index, token in enumerate(self.itos) if DUMMY_RE.fullmatch(token)
        }

    def encode(self, tokens: Sequence[str]) -> Optional[List[int]]:
        result: List[int] = []
        for token in tokens:
            value = self.stoi.get(token)
            if value is None:
                return None
            result.append(value)
        return result

    def decode(self, values: Sequence[int]) -> List[str]:
        return [self.itos[int(value)] for value in values]


@dataclass
class Encoding:
    ids: List[int]
    spans: List[Tuple[int, int]]


def encode_molecule(smiles: str, vocab: Vocab, rng: random.Random) -> Optional[Encoding]:
    fragmented = fragment_smiles(smiles, rng)
    if not fragmented:
        return None
    ids: List[int] = [BOS_ID]
    spans: List[Tuple[int, int]] = []
    for index, row in enumerate(fragmented):
        if index:
            ids.append(SEP_ID)
        encoded = vocab.encode(TOKEN_RE.findall(row[0]))
        if not encoded:
            return None
        start = len(ids)
        ids.extend(encoded)
        spans.append((start, len(ids)))
    ids.append(EOS_ID)
    if len(ids) > BLOCK:
        return None
    return Encoding(ids=ids, spans=spans)


def decode_sequence(ids: Sequence[int], vocab: Vocab) -> Optional[str]:
    tokens: List[str] = []
    started = False
    for value in ids:
        value = int(value)
        if value == PAD_ID:
            continue
        if value == BOS_ID and not started:
            started = True
            continue
        if value == EOS_ID:
            break
        if value == MASK_ID or value == BOS_ID:
            return None
        if value == SEP_ID:
            tokens.append(SEP)
        elif 0 <= value < vocab.size:
            tokens.append(vocab.itos[value])
        else:
            return None
    fragments = tokens_to_fragments(tokens)
    if fragments is None or len(fragments) > MAX_FRAGS:
        return None
    return bridge_fragments(fragments)


# ---------------------------------------------------------------------------
# Corpus preparation
# ---------------------------------------------------------------------------

_WORKER: Dict[str, Any] = {}


def _worker_init(vocab_tokens: List[str], seed: int) -> None:
    _WORKER["vocab"] = Vocab(vocab_tokens)
    _WORKER["seed"] = int(seed)


def _worker_chunk(job: Tuple[int, List[str]]) -> bytes:
    index, lines = job
    vocab: Vocab = _WORKER["vocab"]
    rng = random.Random(_WORKER["seed"] * 1000003 + index * 9176)
    rows = np.zeros((len(lines), BLOCK), dtype=np.uint16)
    kept = 0
    for smiles in lines:
        if not smiles or "." in smiles:
            continue
        encoding = encode_molecule(smiles, vocab, rng)
        if encoding is None:
            continue
        rows[kept, : len(encoding.ids)] = np.asarray(encoding.ids, dtype=np.uint16)
        kept += 1
    return rows[:kept].tobytes()


def build_vocab(corpus_path: str, seed: int, scan: int = 70000) -> List[str]:
    counter: collections.Counter = collections.Counter()
    rng = random.Random(seed + 31)
    kept = 0
    with open(corpus_path, "r", encoding="utf-8") as handle:
        for line in handle:
            smiles = line.strip()
            if not smiles or "." in smiles:
                continue
            fragmented = fragment_smiles(smiles, rng)
            if not fragmented:
                continue
            counter.update(fragments_to_tokens([row[0] for row in fragmented]))
            kept += 1
            if kept >= scan:
                break
    tokens = list(SPECIAL) + ["[%d*]" % label for label in range(1, MAX_LABELS + 1)]
    forced = set(tokens)
    for token, count in sorted(counter.items(), key=lambda item: (-item[1], item[0])):
        if token in forced or count < 3:
            continue
        tokens.append(token)
        if len(tokens) >= 512:
            break
    return tokens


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

    class MaskedSAFE(nn.Module):
        def __init__(self, vocab_size: int, dim: int, layers: int, heads: int, dropout: float = 0.05):
            super().__init__()
            self.token = nn.Embedding(vocab_size, dim)
            self.position = nn.Embedding(BLOCK, dim)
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

        def forward(self, x, noise_level, valid):
            positions = torch.arange(x.shape[1], device=x.device)[None]
            hidden = self.token(x) + self.position(positions)
            hidden = hidden + self.noise(noise_level.float()[:, None, None])
            hidden = self.blocks(hidden, src_key_padding_mask=~valid)
            return self.head(self.norm(hidden))

    return MaskedSAFE


def corrupt_batch(torch, clean, valid, generator=None):
    """Absorbing-mask path q(x_t|x_0), with one supervised site per row."""
    batch = clean.shape[0]
    probability = 0.12 + 0.76 * torch.rand(batch, device=clean.device, generator=generator)
    eligible = valid & (clean != BOS_ID) & (clean != EOS_ID)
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
    log("prepare: masked SAFE prior on %s" % args.device)

    vocab_tokens = build_vocab(args.corpus, seed)
    vocab = Vocab(vocab_tokens)
    log("prepare: vocabulary=%d" % vocab.size)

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
        with context.Pool(cores, initializer=_worker_init, initargs=(vocab_tokens, seed)) as pool:
            for payload in pool.imap_unordered(_worker_chunk, jobs, chunksize=2):
                array = np.frombuffer(payload, dtype=np.uint16).reshape(-1, BLOCK)
                if array.size:
                    blocks.append(array.copy())
                if time.monotonic() >= fragment_deadline:
                    pool.terminate()
                    break
    else:
        _worker_init(vocab_tokens, seed)
        for job in jobs:
            array = np.frombuffer(_worker_chunk(job), dtype=np.uint16).reshape(-1, BLOCK)
            if array.size:
                blocks.append(array.copy())
            if time.monotonic() >= fragment_deadline:
                break
    data = np.concatenate(blocks, axis=0) if blocks else np.zeros((0, BLOCK), dtype=np.uint16)
    del blocks, jobs, lines
    if data.shape[0] < 1000:
        raise RuntimeError("too few valid fragment sequences")
    lengths = (data != PAD_ID).sum(axis=1)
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
    model = Model(vocab.size, dim, layers, heads).to(dev)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.98), weight_decay=0.01)
    use_amp = dev.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp else torch.float32
    host_data = torch.from_numpy(data.astype(np.int64, copy=False))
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
        clean = host_data[indices].to(dev)
        valid = clean != PAD_ID
        width = max(12, int(valid.sum(dim=1).max().item()))
        clean = clean[:, :width].contiguous()
        valid = valid[:, :width].contiguous()
        noisy, masked, probability = corrupt_batch(torch, clean, valid)
        progress = min(1.0, (now - train_started) / training_span)
        cosine = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
        learning_rate = 3e-4 * min(1.0, (step + 1) / warmup) * cosine
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            logits = model(noisy, probability, valid)
        token_loss = torch.nn.functional.cross_entropy(
            logits.float().transpose(1, 2), clean, reduction="none"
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
                "dim": dim,
                "layers": layers,
                "heads": heads,
                "block": BLOCK,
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
    parents: Tuple[str, ...] = ()
    edit: str = "unspecified"


@dataclass
class Candidate:
    smiles: Optional[str]
    source: str
    seed_smiles: str
    parents: Tuple[str, ...]
    edit: str
    strength: float
    all_fragments: bool


@dataclass
class LineageRecord:
    child: str
    source: str
    seed_smiles: str
    parents: Tuple[str, ...]
    edit: str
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
        self.vocab = Vocab(config["vocab"])
        Model = make_model_class(self.torch)
        self.model = Model(
            self.vocab.size,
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
        self.observations: List[Observation] = []
        self.by_smiles: Dict[str, Observation] = {}
        self.seen: set = set()
        self.emitted_source: Dict[str, str] = {}
        self.emitted_lineage: Dict[str, Candidate] = {}
        self.lineage_records: List[LineageRecord] = []
        self.fp_cache: Dict[str, Any] = {}
        self.embedding_cache: Dict[str, np.ndarray] = {}
        feature_rng = np.random.default_rng(self.seed + 880301)
        self.feature_projection = feature_rng.choice(
            np.asarray((-1.0, 1.0), dtype=np.float32), size=(1024, 24)
        ) / math.sqrt(24.0)
        self.gain_feature_mean: Optional[np.ndarray] = None
        self.gain_feature_scale: Optional[np.ndarray] = None
        self.gain_models: List[np.ndarray] = []
        self.gain_noise = 0.08
        self.posterior_rng = np.random.default_rng(self.seed + 710221)
        self.last_spec_allocation: Dict[str, int] = {}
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

    def make_graph_offspring(
        self, elite: Sequence[Observation]
    ) -> Optional[Tuple[str, Tuple[str, ...], str]]:
        if not elite:
            return None
        first = self.select_parent(elite)
        second = self.select_parent(elite)
        child: Optional[str] = None
        crossed = False
        mutated = False
        if len(elite) >= 2 and self.rng.random() < 0.82:
            child = graph_crossover(first.smiles, second.smiles, self.rng)
            crossed = child is not None
        if child is None:
            child = first.smiles
        if self.rng.random() < 0.88 or child == first.smiles:
            mutation = graph_mutation(child, self.rng)
            if mutation is not None:
                child = mutation
                mutated = True
        if child in self.seen:
            return None
        parents = (first.smiles, second.smiles) if crossed else (first.smiles,)
        parents = tuple(dict.fromkeys(parents))
        if crossed and mutated:
            edit = "crossover+mutation"
        elif crossed:
            edit = "crossover"
        else:
            edit = "mutation"
        return child, parents, edit

    def fingerprint(self, smiles: str):
        if smiles not in self.fp_cache:
            mol = Chem.MolFromSmiles(smiles)
            self.fp_cache[smiles] = (
                AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024) if mol is not None else None
            )
        return self.fp_cache[smiles]

    def empirical_ranks(self) -> Dict[str, float]:
        """Return tie-aware task-local ranks on a stable [0, 1] scale."""
        if not self.observations:
            return {}
        counts = collections.Counter(row.score for row in self.observations)
        below: Dict[float, int] = {}
        running = 0
        for score in sorted(counts):
            below[score] = running
            running += counts[score]
        total = len(self.observations)
        return {
            row.smiles: (below[row.score] + 0.5 * counts[row.score]) / total
            for row in self.observations
        }

    def _chemical_embedding(self, smiles: str) -> np.ndarray:
        cached = self.embedding_cache.get(smiles)
        if cached is not None:
            return cached
        fp = self.fingerprint(smiles)
        bits = np.zeros(1024, dtype=np.float32)
        if fp is not None:
            DataStructs.ConvertToNumpyArray(fp, bits)
        scale = max(1.0, math.sqrt(float(bits.sum())))
        embedded = (bits @ self.feature_projection / scale).astype(np.float64)
        self.embedding_cache[smiles] = embedded
        return embedded

    def _best_parent(
        self, parents: Sequence[str]
    ) -> Optional[Observation]:
        available = [self.by_smiles[value] for value in parents if value in self.by_smiles]
        return max(available, key=lambda row: (row.score, row.smiles)) if available else None

    def _similarity(self, first: str, second: str) -> float:
        first_fp = self.fingerprint(first)
        second_fp = self.fingerprint(second)
        if first_fp is None or second_fp is None:
            return 0.0
        return float(DataStructs.TanimotoSimilarity(first_fp, second_fp))

    def _lineage_feature(
        self,
        smiles: str,
        source: str,
        seed_smiles: str,
        parents: Sequence[str],
        edit: str,
        strength: float,
        all_fragments: bool,
        ranks: Dict[str, float],
    ) -> Optional[np.ndarray]:
        parent = self._best_parent(parents)
        if parent is None:
            return None
        child_embedding = self._chemical_embedding(smiles)
        parent_embedding = self._chemical_embedding(parent.smiles)
        seed_embedding = self._chemical_embedding(seed_smiles)
        child_parent = child_embedding - parent_embedding
        seed_parent = seed_embedding - parent_embedding
        child_seed = child_embedding - seed_embedding
        parent_similarities = [self._similarity(smiles, value) for value in parents]
        edit_lower = edit.lower()
        scalars = np.asarray(
            [
                ranks.get(parent.smiles, 0.5),
                max(parent_similarities, default=0.0),
                min(parent_similarities, default=0.0),
                self._similarity(smiles, seed_smiles),
                min(1.0, len(parents) / 2.0),
                float(strength),
                float(bool(all_fragments)),
                float(source == "graph_ga_repair"),
                float(source == "direct_diffusion"),
                float(source not in ("graph_ga_repair", "direct_diffusion")),
                float("crossover" in edit_lower),
                float("mutation" in edit_lower),
                float("remask" in edit_lower),
            ],
            dtype=np.float64,
        )
        return np.concatenate(
            (
                child_embedding,
                parent_embedding,
                child_parent,
                seed_parent,
                child_seed,
                scalars,
            )
        )

    def _record_feature(
        self, record: LineageRecord, ranks: Dict[str, float]
    ) -> Optional[np.ndarray]:
        return self._lineage_feature(
            record.child,
            record.source,
            record.seed_smiles,
            record.parents,
            record.edit,
            record.strength,
            record.all_fragments,
            ranks,
        )

    def _candidate_feature(
        self, candidate: Candidate, ranks: Dict[str, float]
    ) -> Optional[np.ndarray]:
        if candidate.smiles is None:
            return None
        return self._lineage_feature(
            candidate.smiles,
            candidate.source,
            candidate.seed_smiles,
            candidate.parents,
            candidate.edit,
            candidate.strength,
            candidate.all_fragments,
            ranks,
        )

    def _fit_gain_posterior(self) -> None:
        """Bayesian-bootstrap ridge posterior for child-minus-parent rank gain."""
        ranks = self.empirical_ranks()
        rows: List[np.ndarray] = []
        targets: List[float] = []
        sources: List[str] = []
        for record in self.lineage_records:
            if record.child not in ranks:
                continue
            parent_ranks = [ranks[value] for value in record.parents if value in ranks]
            feature = self._record_feature(record, ranks)
            if feature is None or not parent_ranks:
                continue
            rows.append(feature)
            targets.append(ranks[record.child] - max(parent_ranks))
            sources.append(record.source)
        if len(rows) < 6:
            self.gain_models = []
            self.gain_feature_mean = None
            self.gain_feature_scale = None
            return

        matrix = np.vstack(rows).astype(np.float64)
        target = np.asarray(targets, dtype=np.float64)
        self.gain_feature_mean = matrix.mean(axis=0)
        self.gain_feature_scale = matrix.std(axis=0)
        self.gain_feature_scale[self.gain_feature_scale < 1e-3] = 1.0
        standardized = (matrix - self.gain_feature_mean) / self.gain_feature_scale
        design = np.concatenate((np.ones((len(matrix), 1)), standardized), axis=1)
        ridge = np.eye(design.shape[1], dtype=np.float64) * 1.5
        ridge[0, 0] = 0.05
        fit_rng = np.random.default_rng(self.seed + 1000003 * (self.round + 1))
        models: List[np.ndarray] = []
        residual_scales: List[float] = []
        for _ in range(10):
            bootstrap = fit_rng.exponential(1.0, size=len(design))
            bootstrap /= max(1e-9, float(bootstrap.mean()))
            weighted = design * bootstrap[:, None]
            system = design.T @ weighted + ridge
            rhs = design.T @ (bootstrap * target)
            try:
                coefficients = np.linalg.solve(system, rhs)
            except np.linalg.LinAlgError:
                coefficients = np.linalg.lstsq(system, rhs, rcond=None)[0]
            models.append(coefficients)
            residual = target - design @ coefficients
            residual_scales.append(
                math.sqrt(float(np.average(residual * residual, weights=bootstrap)))
            )
        self.gain_models = models
        self.gain_noise = max(0.04, float(np.median(residual_scales)))
        source_gain: Dict[str, float] = {}
        for source in sorted(set(sources)):
            values = [targets[index] for index, value in enumerate(sources) if value == source]
            source_gain[source] = round(float(np.mean(values)), 5)
        jlog(
            {
                "event": "lineage_gain_posterior",
                "round": self.round,
                "records": len(rows),
                "models": len(models),
                "noise": round(self.gain_noise, 5),
                "source_gain": source_gain,
            }
        )

    def _gain_predictions(
        self, candidate: Candidate, ranks: Dict[str, float]
    ) -> np.ndarray:
        if (
            not self.gain_models
            or self.gain_feature_mean is None
            or self.gain_feature_scale is None
        ):
            return np.zeros(0, dtype=np.float64)
        feature = self._candidate_feature(candidate, ranks)
        if feature is None:
            return np.zeros(0, dtype=np.float64)
        standardized = (feature - self.gain_feature_mean) / self.gain_feature_scale
        design = np.concatenate((np.ones(1), standardized))
        return np.clip(
            np.asarray([float(design @ model) for model in self.gain_models]),
            -1.0,
            1.0,
        )

    def _candidate_expected_improvement(
        self, candidate: Candidate, ranks: Dict[str, float]
    ) -> float:
        predictions = self._gain_predictions(candidate, ranks)
        parent = self._best_parent(candidate.parents)
        if not len(predictions) or parent is None:
            return 0.0
        baseline = ranks.get(parent.smiles, 0.5)
        mean = baseline + float(predictions.mean())
        sigma = math.sqrt(float(predictions.var()) + self.gain_noise * self.gain_noise)
        incumbent = max(ranks.values(), default=1.0)
        delta = mean - incumbent
        if sigma <= 1e-9:
            return max(0.0, delta)
        z_value = delta / sigma
        if z_value < -6.0:
            # Direct evaluation of z*Phi(z)+phi(z) catastrophically cancels in
            # the tail.  Its Mills-ratio expansion keeps EI ordered even when
            # every candidate is currently predicted below the incumbent.
            inverse_square = 1.0 / (z_value * z_value)
            correction = inverse_square * (
                1.0 - 3.0 * inverse_square + 15.0 * inverse_square * inverse_square
            )
            log_ei = (
                math.log(sigma)
                - 0.5 * z_value * z_value
                - 0.5 * math.log(2.0 * math.pi)
                + math.log(max(1e-12, correction))
            )
            return math.exp(max(-700.0, log_ei))
        density = math.exp(-0.5 * z_value * z_value) / math.sqrt(2.0 * math.pi)
        distribution = 0.5 * (1.0 + math.erf(z_value / math.sqrt(2.0)))
        return max(0.0, delta * distribution + sigma * density)

    def _mask_encoding(self, encoding: Encoding, spec: RepairSpec) -> Tuple[List[int], List[bool]]:
        ids = list(encoding.ids)
        masked = [False] * len(ids)
        spans = encoding.spans if spec.all_fragments else [self.rng.choice(encoding.spans)]
        for start, end in spans:
            eligible = [
                position for position in range(start, end)
                if ids[position] not in self.vocab.attachment_ids
                and ids[position] not in (PAD_ID, MASK_ID, SEP_ID, BOS_ID, EOS_ID)
            ]
            if not eligible:
                continue
            count = max(1, int(math.ceil(len(eligible) * spec.strength)))
            for position in self.rng.sample(eligible, min(count, len(eligible))):
                ids[position] = MASK_ID
                masked[position] = True
        # Graph edits are represented by all fragments.  Ensuring at least one
        # masked site in each span makes every edited SAFE fragment pass through
        # the neural repair policy, rather than merely accepting the raw edit.
        if spec.all_fragments:
            for start, end in encoding.spans:
                if any(masked[start:end]):
                    continue
                eligible = [position for position in range(start, end) if ids[position] not in self.vocab.attachment_ids]
                if eligible:
                    position = self.rng.choice(eligible)
                    ids[position] = MASK_ID
                    masked[position] = True
        return ids, masked

    def repair_many(self, specs: Sequence[RepairSpec]) -> List[Candidate]:
        encoded: List[Tuple[Encoding, RepairSpec, List[int], List[bool]]] = []
        for offset, spec in enumerate(specs):
            stable = int(hashlib.sha256((spec.smiles + str(offset)).encode()).hexdigest()[:8], 16)
            encoding = encode_molecule(spec.smiles, self.vocab, random.Random(self.seed + self.round * 100003 + stable))
            if encoding is None or not encoding.spans:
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
        active = torch.zeros((batch, width), dtype=torch.bool, device=self.dev)
        valid = torch.zeros((batch, width), dtype=torch.bool, device=self.dev)
        for index, (encoding, _spec, ids, mask) in enumerate(encoded):
            length = len(ids)
            values[index, :length] = torch.tensor(ids, dtype=torch.long, device=self.dev)
            original[index, :length] = torch.tensor(encoding.ids, dtype=torch.long, device=self.dev)
            active[index, :length] = torch.tensor(mask, dtype=torch.bool, device=self.dev)
            valid[index, :length] = True
        initial_mask = active.clone()
        total_masked = active.sum(dim=1)
        steps = 7 if self.elapsed() < 3000 else 4
        use_amp = self.dev.type == "cuda"
        amp_dtype = torch.bfloat16 if use_amp else torch.float32
        self.model.eval()
        with torch.no_grad():
            for step in range(steps):
                level = active.sum(dim=1).float() / valid.sum(dim=1).clamp_min(1)
                with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    logits = self.model(values, level, valid)
                logits = logits.float()
                # Fragment boundaries and attachment labels are fixed structural
                # context; repair samples only molecular content tokens.
                logits[:, :, PAD_ID] = -float("inf")
                logits[:, :, MASK_ID] = -float("inf")
                logits[:, :, SEP_ID] = -float("inf")
                logits[:, :, BOS_ID] = -float("inf")
                logits[:, :, EOS_ID] = -float("inf")
                temperature = 1.04 + 0.12 * min(3, self.stagnation) + 0.04 * (steps - step - 1)
                scaled = logits / temperature
                # A mild anti-copy term is enough to turn reconstruction into
                # optimization-oriented neighborhood generation without
                # overwhelming learned syntax.
                scaled.scatter_add_(2, original.unsqueeze(-1), torch.full_like(original.unsqueeze(-1), -0.18, dtype=scaled.dtype))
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
        output: List[Candidate] = []
        rows = values.detach().cpu().numpy()
        for row, (_encoding, spec, _ids, _mask) in zip(rows, encoded):
            output.append(
                Candidate(
                    decode_sequence(row, self.vocab),
                    spec.source,
                    spec.smiles,
                    spec.parents,
                    spec.edit,
                    spec.strength,
                    spec.all_fragments,
                )
            )
        return output

    def _proposal_specs(self, count: int) -> List[RepairSpec]:
        elite = self.top_quantile()
        if not elite:
            return []

        graph_specs: List[RepairSpec] = []
        direct_specs: List[RepairSpec] = []
        for _ in range(count):
            offspring = self.make_graph_offspring(elite)
            if offspring is not None:
                child, parents, edit = offspring
                graph_specs.append(
                    RepairSpec(
                        child,
                        "graph_ga_repair",
                        0.32 + 0.12 * self.rng.random(),
                        True,
                        parents,
                        edit,
                    )
                )
            parent = self.select_parent(elite)
            direct_specs.append(
                RepairSpec(
                    parent.smiles,
                    "direct_diffusion",
                    0.42 + 0.28 * self.rng.random(),
                    False,
                    (parent.smiles,),
                    "fragment_remask",
                )
            )

        # The first feedback batch retains the parent's equal interleaving.  As
        # soon as paired offspring evidence exists, one Bayesian-bootstrap
        # coefficient draw allocates this entire repair pass contextually.
        ranks = self.empirical_ranks()
        if not self.gain_models:
            specs: List[RepairSpec] = []
            graph_index = 0
            direct_index = 0
            for index in range(count):
                if index % 2 == 0 and graph_index < len(graph_specs):
                    specs.append(graph_specs[graph_index])
                    graph_index += 1
                elif direct_index < len(direct_specs):
                    specs.append(direct_specs[direct_index])
                    direct_index += 1
                elif graph_index < len(graph_specs):
                    specs.append(graph_specs[graph_index])
                    graph_index += 1
        else:
            model_index = int(self.posterior_rng.integers(0, len(self.gain_models)))
            candidates = graph_specs + direct_specs
            scored: List[Tuple[float, float, int, RepairSpec]] = []
            for index, spec in enumerate(candidates):
                context = Candidate(
                    spec.smiles,
                    spec.source,
                    spec.smiles,
                    spec.parents,
                    spec.edit,
                    spec.strength,
                    spec.all_fragments,
                )
                predictions = self._gain_predictions(context, ranks)
                sampled_gain = float(predictions[model_index]) if len(predictions) else -1.0
                scored.append(
                    (sampled_gain, float(self.posterior_rng.random()), index, spec)
                )
            scored.sort(key=lambda row: (row[0], row[1]), reverse=True)
            selected_indices: set = set()
            minimum = max(1, count // 5)
            for source in ("graph_ga_repair", "direct_diffusion"):
                source_rows = [row for row in scored if row[3].source == source]
                for row in source_rows[:minimum]:
                    selected_indices.add(row[2])
            for row in scored:
                if len(selected_indices) >= count:
                    break
                selected_indices.add(row[2])
            specs = [row[3] for row in scored if row[2] in selected_indices][:count]
            self.rng.shuffle(specs)

        allocation = collections.Counter(spec.source for spec in specs)
        running = collections.Counter(self.last_spec_allocation)
        running.update(allocation)
        self.last_spec_allocation = dict(running)
        return specs

    def _offer(self, pool: List[Candidate], candidate: Candidate) -> None:
        self.generation_counter["raw"] += 1
        if candidate.smiles is None:
            self.generation_counter["invalid"] += 1
            return
        canonical = canonicalize(candidate.smiles)
        if canonical is None:
            self.generation_counter["invalid"] += 1
            return
        if canonical in self.seen or any(canonical == previous.smiles for previous in pool):
            self.generation_counter["duplicate"] += 1
            return
        pool.append(
            Candidate(
                canonical,
                candidate.source,
                candidate.seed_smiles,
                candidate.parents,
                candidate.edit,
                candidate.strength,
                candidate.all_fragments,
            )
        )

    def _diverse_batch(self, pool: Sequence[Candidate]) -> List[Candidate]:
        remaining = list(pool)
        selected: List[Candidate] = []
        selected_fps: List[Any] = []
        source_count: collections.Counter = collections.Counter()
        ranks = self.empirical_ranks()
        acquisition_active = bool(self.gain_models)
        expected_improvement = {
            candidate.smiles: self._candidate_expected_improvement(candidate, ranks)
            if acquisition_active else 0.0
            for candidate in remaining
            if candidate.smiles is not None
        }
        primary_sources = {
            candidate.source for candidate in remaining
            if candidate.source in ("graph_ga_repair", "direct_diffusion")
        }
        while remaining and len(selected) < BATCH_SIZE:
            best_index = 0
            best_value = -float("inf")
            missing_sources = {
                source for source in primary_sources if source_count[source] == 0
            }
            slots_left = BATCH_SIZE - len(selected)
            must_cover_source = bool(missing_sources) and slots_left <= len(missing_sources)
            for index, candidate in enumerate(remaining):
                if must_cover_source and candidate.source not in missing_sources:
                    continue
                fp = self.fingerprint(str(candidate.smiles))
                similarity = (
                    max(DataStructs.BulkTanimotoSimilarity(fp, selected_fps))
                    if fp is not None and selected_fps else 0.0
                )
                if acquisition_active:
                    novelty = max(0.05, 1.0 - similarity * similarity)
                    value = math.log(
                        max(1e-300, expected_improvement.get(candidate.smiles, 0.0))
                    ) + math.log(novelty)
                else:
                    balance = (
                        0.12
                        if source_count[candidate.source] < (len(selected) + 1) / 2
                        else 0.0
                    )
                    value = (1.0 - similarity) + balance
                value += self.rng.random() * 1e-12
                if value > best_value:
                    best_value = value
                    best_index = index
            candidate = remaining.pop(best_index)
            selected.append(candidate)
            fp = self.fingerprint(str(candidate.smiles))
            if fp is not None:
                selected_fps.append(fp)
            source_count[candidate.source] += 1
        if acquisition_active:
            pool_values = list(expected_improvement.values())
            selected_values = [
                expected_improvement.get(candidate.smiles, 0.0) for candidate in selected
            ]
            pool_log_values = [math.log(max(1e-300, value)) for value in pool_values]
            selected_log_values = [
                math.log(max(1e-300, value)) for value in selected_values
            ]
            jlog(
                {
                    "event": "lineage_batch_acquisition",
                    "round": self.round + 1,
                    "records": len(self.lineage_records),
                    "pool_log_ei_max": round(max(pool_log_values), 5)
                    if pool_log_values else -690.0,
                    "selected_log_ei_mean": round(float(np.mean(selected_log_values)), 5)
                    if selected_log_values else -690.0,
                    "sources": dict(source_count),
                }
            )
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
            specs.append(
                RepairSpec(
                    canonical,
                    "constructed_repair",
                    0.12,
                    True,
                    (),
                    "constructed_repair",
                )
            )
        return specs

    def propose(self) -> List[str]:
        began = time.monotonic()
        pool: List[Candidate] = []
        self.last_spec_allocation = {}
        passes = 0
        for _ in range(10):
            if len(pool) >= 32:
                break
            specs = self._proposal_specs(64)
            if not specs:
                break
            repaired = self.repair_many(specs)
            passes += 1
            for candidate in repaired:
                self._offer(pool, candidate)
            if self.elapsed() > 3300:
                break
        if len(pool) < BATCH_SIZE:
            for _ in range(5):
                repaired = self.repair_many(self._emergency_scaffolds(80))
                for candidate in repaired:
                    self._offer(pool, candidate)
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
            if (
                candidate is None
                or candidate in self.seen
                or any(candidate == value.smiles for value in chosen)
            ):
                continue
            chosen.append(
                Candidate(
                    candidate,
                    "protocol_guard",
                    candidate,
                    (),
                    "protocol_guard",
                    0.0,
                    True,
                )
            )
        if len(chosen) != BATCH_SIZE:
            raise RuntimeError("could not construct a complete valid batch")

        for candidate in chosen:
            smiles = str(candidate.smiles)
            self.seen.add(smiles)
            self.emitted_source[smiles] = candidate.source
            self.emitted_lineage[smiles] = candidate
        self.generation_counter["emitted"] += len(chosen)
        jlog(
            {
                "event": "generation",
                "round": self.round + 1,
                "passes": passes,
                "pool": len(pool),
                "sources": dict(collections.Counter(value.source for value in chosen)),
                "spec_sources": dict(self.last_spec_allocation),
                "lineage_records": len(self.lineage_records),
                "raw": int(self.generation_counter["raw"]),
                "invalid": int(self.generation_counter["invalid"]),
                "duplicate": int(self.generation_counter["duplicate"]),
                "elapsed_s": round(self.elapsed(), 2),
                "batch_s": round(time.monotonic() - began, 2),
            }
        )
        return [str(candidate.smiles) for candidate in chosen]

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
                rows: List[List[int]] = []
                row_weights: List[float] = []
                for offset, index in enumerate(indices):
                    observation = observations[int(index)]
                    stable = int(hashlib.md5((observation.smiles + str(step) + str(offset)).encode()).hexdigest()[:8], 16)
                    encoding = encode_molecule(observation.smiles, self.vocab, random.Random(self.seed + stable))
                    if encoding is None:
                        continue
                    rows.append(encoding.ids)
                    row_weights.append(weights_by_smiles[observation.smiles])
                    source_rows[observation.source] += 1
                if not rows:
                    break
                anchor_count = min(ANCHOR_ROWS, len(self.anchors))
                anchor_indices = self.np_rng.integers(0, len(self.anchors), size=anchor_count)
                anchor_rows = self.anchors[anchor_indices]
                width = max(max(len(row) for row in rows), int((anchor_rows != PAD_ID).sum(dim=1).max().item()))
                width = min(BLOCK, width)
                clean = torch.zeros((len(rows) + anchor_count, width), dtype=torch.long)
                for row_index, row in enumerate(rows):
                    values = row[:width]
                    clean[row_index, : len(values)] = torch.tensor(values, dtype=torch.long)
                clean[len(rows) :] = anchor_rows[:, :width]
                normalized = np.asarray(row_weights, dtype=np.float32)
                normalized /= max(1e-6, float(normalized.mean()))
                sample_weights = torch.tensor(
                    list(normalized) + [0.45] * anchor_count, dtype=torch.float32, device=self.dev
                )
                clean = clean.to(self.dev)
                valid = clean != PAD_ID
                noisy, masked, probability = corrupt_batch(torch, clean, valid)
                with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    logits = self.model(noisy, probability, valid)
                token_loss = torch.nn.functional.cross_entropy(
                    logits.float().transpose(1, 2), clean, reduction="none"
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
            was_known = canonical in self.by_smiles
            source = self.emitted_source.get(canonical, "feedback")
            self.add_observation(canonical, float(entry["score"]), source)
            lineage = self.emitted_lineage.get(canonical)
            if not was_known and lineage is not None:
                parents = tuple(
                    value for value in lineage.parents if value in self.by_smiles
                )
                if parents:
                    self.lineage_records.append(
                        LineageRecord(
                            canonical,
                            lineage.source,
                            lineage.seed_smiles,
                            parents,
                            lineage.edit,
                            lineage.strength,
                            lineage.all_fragments,
                        )
                    )
        current_best = max((row.score for row in self.observations), default=previous_best)
        self.stagnation = self.stagnation + 1 if current_best <= previous_best else 0
        self.last_best = current_best
        self.round += 1
        self._fit_gain_posterior()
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
