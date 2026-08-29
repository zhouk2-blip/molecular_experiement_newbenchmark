#!/usr/bin/env python3
"""Frozen GenMol-style SAFE diffusion with posterior soft-value decoding.

Preparation learns an absorbing-mask denoiser over complete, attachment-typed
BRICS fragments from the *unlabelled* GuacaMol training corpus.  The resulting
model is immutable during every objective session.  At run time, objective
feedback is used only by a task-local ensemble of exact fingerprint-Tanimoto
Gaussian processes.  Held-out feedback from each completed batch updates
prequential predictive-likelihood weights before the views are refit.

Each proposal batch contains sixteen fragment-remasked de-novo particles.  At
three reverse-diffusion checkpoints every particle draws three children from
the frozen denoiser.  Two independent frozen-denoiser rollouts complete every
child before it is valued by a draw from the GP posterior.  A stable
log-mean-exp of the two clean-completion values is used to resample the child.
Thus partial SAFE states are never assigned a molecular score.  Every
canonical unseen clean completion is also retained in a bounded batch-local
archive.  After the final descendants are decoded, the archive and descendants
are ranked together by one fused correlated ensemble-posterior draw.  The fixed
16 * 3 * 3 * 2 construction still makes exactly 288 auxiliary completions per
batch.

Corpus molecules are never retained as a run-time proposal pool.  All emitted
molecules are newly decoded fragment graphs rooted only in molecules already
scored in the current, independently restarted objective session.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import re
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, BRICS


RDLogger.DisableLog("rdApp.*")


# ---------------------------------------------------------------------------
# Representation and protocol constants
# ---------------------------------------------------------------------------

PAD_ID = 0
MASK_ID = 1
UNK_ID = 2
SPECIAL = ("<pad>", "<mask>", "<unk>")
FIRST_FRAGMENT_ID = len(SPECIAL)

MAX_FRAGS = 6
PACK_WIDTH = 2 * MAX_FRAGS + MAX_FRAGS * MAX_FRAGS
MAX_HEAVY = 84
BATCH_SIZE = 10

PARTICLE_COUNT = 16
GUIDANCE_CHECKPOINTS = 3
CHILDREN_PER_CHECKPOINT = 3
ROLLOUTS_PER_CHILD = 2
MASKED_COORDINATES = GUIDANCE_CHECKPOINTS + 1
AUXILIARY_COMPLETION_CAP = (
    PARTICLE_COUNT
    * GUIDANCE_CHECKPOINTS
    * CHILDREN_PER_CHECKPOINT
    * ROLLOUTS_PER_CHILD
)
ROLLOUT_ARCHIVE_CAP = AUXILIARY_COMPLETION_CAP

GP_NOISE = 0.05
GP_JITTER = 1.0e-6
PREQUENTIAL_EVIDENCE_DISCOUNT = 0.85
PREQUENTIAL_LOG_SCORE_FLOOR = -20.0
PREQUENTIAL_LOG_SCORE_CEILING = 3.0
SOFT_VALUE_TEMPERATURE = 1.0

DUMMY_RE = re.compile(r"\[(\d+)\*\]")
PORT_TYPES = (
    "1", "2", "3", "4", "5", "6", "7a", "7b", "8", "9", "10",
    "11", "12", "13", "14", "15", "16",
)
PORT_TO_CODE = {value: index + 1 for index, value in enumerate(PORT_TYPES)}
PORT_CARDINALITY = len(PORT_TYPES)
PORT_STRIDE = 64
EDGE_TYPE_SIZE = 1 + PORT_CARDINALITY * PORT_CARDINALITY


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
        if mol is None:
            return None
        if not (3 <= mol.GetNumHeavyAtoms() <= MAX_HEAVY):
            return None
        if len(Chem.GetMolFrags(mol)) != 1:
            return None
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    except Exception:
        return None


def build_torch():
    import torch

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_num_threads(max(1, int(os.environ.get("HACO_CPU_CORES", "1"))))
    except Exception:
        pass
    return torch


def resolve_device(torch, requested: str):
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda requires the leased logical cuda:0 device")
        return torch.device("cuda:0")
    if requested == "cpu":
        return torch.device("cpu")
    raise ValueError("device must be cuda or cpu")


# ---------------------------------------------------------------------------
# SAFE-style attachment-typed fragment graph codec
# ---------------------------------------------------------------------------

def _break_typed_bonds(mol, bonds: Sequence[Any]):
    """Break BRICS bonds and encode edge identity plus endpoint environment."""
    editable = Chem.RWMol(mol)
    bond_types: Dict[int, Any] = {}
    for edge_id, specification in enumerate(bonds, start=1):
        (left_idx, right_idx), (left_type, right_type) = specification
        bond = mol.GetBondBetweenAtoms(int(left_idx), int(right_idx))
        if (
            bond is None
            or left_type not in PORT_TO_CODE
            or right_type not in PORT_TO_CODE
        ):
            return None, {}
        bond_type = bond.GetBondType()
        bond_types[edge_id] = bond_type
        editable.RemoveBond(int(left_idx), int(right_idx))
        for atom_idx, port_type in (
            (int(left_idx), left_type),
            (int(right_idx), right_type),
        ):
            dummy = Chem.Atom(0)
            dummy.SetIsotope(edge_id * PORT_STRIDE + PORT_TO_CODE[port_type])
            dummy.SetNoImplicit(True)
            dummy_idx = editable.AddAtom(dummy)
            editable.AddBond(atom_idx, dummy_idx, bond_type)
    fragmented = editable.GetMol()
    Chem.SanitizeMol(fragmented)
    return fragmented, bond_types


@dataclass
class FragmentGraph:
    fragments: List[str]
    port_edges: List[List[Tuple[int, int]]]
    bond_types: Dict[int, Any]


def fragment_graph(
    smiles: str,
    rng: random.Random,
    minimum_fragments: int = 2,
) -> Optional[FragmentGraph]:
    """Create one stochastic SAFE-style graph view of a molecule."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        bonds = [
            value
            for value in BRICS.FindBRICSBonds(mol)
            if value[1][0] in PORT_TO_CODE and value[1][1] in PORT_TO_CODE
        ]
        minimum_cuts = max(1, int(minimum_fragments) - 1)
        maximum_cuts = min(len(bonds), MAX_FRAGS - 1)
        if maximum_cuts < minimum_cuts:
            return None
        rng.shuffle(bonds)
        n_cut = rng.randint(minimum_cuts, maximum_cuts)
        fragmented, bond_types = _break_typed_bonds(mol, bonds[:n_cut])
        if fragmented is None:
            return None
        pieces = Chem.GetMolFrags(fragmented, asMols=True, sanitizeFrags=True)
        if not (minimum_fragments <= len(pieces) <= MAX_FRAGS):
            return None

        rows: List[Tuple[str, List[Tuple[int, int]]]] = []
        for piece in pieces:
            ports_by_atom: Dict[int, Tuple[int, int]] = {}
            for atom in piece.GetAtoms():
                if atom.GetAtomicNum() != 0:
                    continue
                edge_id, port_code = divmod(int(atom.GetIsotope()), PORT_STRIDE)
                if edge_id <= 0 or not (1 <= port_code <= PORT_CARDINALITY):
                    return None
                ports_by_atom[atom.GetIdx()] = (edge_id, port_code)
                # Fragment vocabulary identities retain attachment environment
                # but not the view-local edge number.
                atom.SetIsotope(port_code)
            if not ports_by_atom or piece.GetNumHeavyAtoms() < 1:
                return None
            ranks = list(Chem.CanonicalRankAtoms(piece, breakTies=True))
            ordered_atoms = sorted(
                ports_by_atom,
                key=lambda index: (ports_by_atom[index][1], ranks[index], index),
            )
            ports = [ports_by_atom[index] for index in ordered_atoms]
            text = Chem.MolToSmiles(piece, canonical=True, isomericSmiles=True)
            rows.append((text, ports))

        endpoints: Dict[int, List[int]] = collections.defaultdict(list)
        for node, (_text, ports) in enumerate(rows):
            for edge_id, _port_code in ports:
                endpoints[edge_id].append(node)
        if any(len(values) != 2 for values in endpoints.values()):
            return None
        return FragmentGraph(
            fragments=[row[0] for row in rows],
            port_edges=[row[1] for row in rows],
            bond_types=bond_types,
        )
    except Exception:
        return None


def fragment_signature(fragment: str) -> Optional[Tuple[int, ...]]:
    try:
        mol = Chem.MolFromSmiles(fragment)
        if mol is None:
            return None
        signature = sorted(
            int(atom.GetIsotope())
            for atom in mol.GetAtoms()
            if atom.GetAtomicNum() == 0
        )
        if not signature:
            return None
        if any(value < 1 or value > PORT_CARDINALITY for value in signature):
            return None
        return tuple(signature)
    except Exception:
        return None


def signature_key(signature: Sequence[int]) -> str:
    return ",".join(str(int(value)) for value in signature)


def directed_edge_type(own_port: int, other_port: int) -> int:
    return 1 + (int(own_port) - 1) * PORT_CARDINALITY + int(other_port) - 1


class Vocab:
    def __init__(self, tokens: Sequence[str], signatures: Sequence[str]):
        self.itos = list(tokens)
        self.stoi = {token: index for index, token in enumerate(self.itos)}
        if tuple(self.itos[: len(SPECIAL)]) != SPECIAL:
            raise ValueError("invalid fragment-vocabulary special prefix")
        self.size = len(self.itos)
        self.signature_itos = list(signatures)
        self.signature_stoi = {
            value: index for index, value in enumerate(self.signature_itos)
        }
        if not self.signature_itos or self.signature_itos[0] != "<unk_signature>":
            raise ValueError("invalid signature vocabulary")
        self.by_signature: Dict[Tuple[int, ...], List[int]] = collections.defaultdict(list)
        self.id_signature: Dict[int, Tuple[int, ...]] = {}
        for index, fragment in enumerate(
            self.itos[FIRST_FRAGMENT_ID:], start=FIRST_FRAGMENT_ID
        ):
            signature = fragment_signature(fragment)
            if signature is None:
                raise ValueError("fragment vocabulary item lacks typed ports")
            self.id_signature[index] = signature
            self.by_signature[signature].append(index)

    def signature_id(self, signature: Sequence[int]) -> int:
        return int(self.signature_stoi.get(signature_key(signature), 0))


@dataclass
class GraphEncoding:
    graph: FragmentGraph
    ids: List[int]
    original_ids: List[int]
    signature_ids: List[int]
    signatures: List[Tuple[int, ...]]
    edge_types: np.ndarray


def encode_molecule(
    smiles: str,
    vocab: Vocab,
    rng: random.Random,
    minimum_fragments: int = 2,
) -> Optional[GraphEncoding]:
    graph = fragment_graph(smiles, rng, minimum_fragments=minimum_fragments)
    if graph is None:
        return None
    signatures: List[Tuple[int, ...]] = []
    for fragment in graph.fragments:
        signature = fragment_signature(fragment)
        if signature is None:
            return None
        signatures.append(signature)
    ids = [int(vocab.stoi.get(fragment, UNK_ID)) for fragment in graph.fragments]
    signature_ids = [vocab.signature_id(value) for value in signatures]
    edge_types = np.zeros((len(ids), len(ids)), dtype=np.uint16)
    endpoints: Dict[int, List[Tuple[int, int]]] = collections.defaultdict(list)
    for node, ports in enumerate(graph.port_edges):
        for edge_id, port_code in ports:
            endpoints[edge_id].append((node, port_code))
    for values in endpoints.values():
        if len(values) != 2:
            return None
        (first, first_port), (second, second_port) = values
        edge_types[first, second] = directed_edge_type(first_port, second_port)
        edge_types[second, first] = directed_edge_type(second_port, first_port)
    return GraphEncoding(
        graph=graph,
        ids=list(ids),
        original_ids=list(ids),
        signature_ids=signature_ids,
        signatures=signatures,
        edge_types=edge_types,
    )


def pack_encoding(encoding: GraphEncoding) -> np.ndarray:
    packed = np.zeros(PACK_WIDTH, dtype=np.uint16)
    count = len(encoding.ids)
    packed[:count] = np.asarray(encoding.ids, dtype=np.uint16)
    packed[MAX_FRAGS : MAX_FRAGS + count] = np.asarray(
        encoding.signature_ids, dtype=np.uint16
    )
    packed[2 * MAX_FRAGS :] = np.pad(
        encoding.edge_types,
        ((0, MAX_FRAGS - count), (0, MAX_FRAGS - count)),
    ).reshape(-1)
    return packed


def assemble_graph(
    encoding: GraphEncoding,
    ids: Sequence[int],
    vocab: Vocab,
) -> Optional[str]:
    """Install compatible fragments and reconnect the sampled SAFE graph."""
    if len(ids) != len(encoding.ids) or any(int(value) == MASK_ID for value in ids):
        return None
    fragments: List[str] = []
    for node, raw_value in enumerate(ids):
        value = int(raw_value)
        if value >= FIRST_FRAGMENT_ID:
            if value >= vocab.size:
                return None
            if vocab.id_signature.get(value) != encoding.signatures[node]:
                return None
            fragments.append(vocab.itos[value])
        elif value == UNK_ID:
            fragments.append(encoding.graph.fragments[node])
        else:
            return None

    try:
        combined = None
        dummy_to_edge: Dict[int, int] = {}
        offset = 0
        for node, text in enumerate(fragments):
            mol = Chem.MolFromSmiles(text)
            if mol is None:
                return None
            ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=True))
            actual: Dict[int, List[int]] = collections.defaultdict(list)
            for atom in mol.GetAtoms():
                if atom.GetAtomicNum() == 0:
                    actual[int(atom.GetIsotope())].append(atom.GetIdx())
            expected: Dict[int, List[int]] = collections.defaultdict(list)
            for edge_id, port_code in encoding.graph.port_edges[node]:
                expected[port_code].append(edge_id)
            if set(actual) != set(expected):
                return None
            if any(len(actual[key]) != len(expected[key]) for key in expected):
                return None
            for port_code in sorted(expected):
                atom_indices = sorted(
                    actual[port_code], key=lambda index: (ranks[index], index)
                )
                for atom_index, edge_id in zip(atom_indices, expected[port_code]):
                    dummy_to_edge[offset + atom_index] = edge_id
            combined = mol if combined is None else Chem.CombineMols(combined, mol)
            offset += mol.GetNumAtoms()
        if combined is None:
            return None

        endpoints: Dict[int, List[Tuple[int, int, Any]]] = collections.defaultdict(list)
        for dummy_index, edge_id in dummy_to_edge.items():
            dummy = combined.GetAtomWithIdx(dummy_index)
            neighbors = [
                atom for atom in dummy.GetNeighbors() if atom.GetAtomicNum() != 0
            ]
            if len(neighbors) != 1:
                return None
            neighbor = neighbors[0]
            endpoints[edge_id].append(
                (dummy_index, neighbor.GetIdx(), encoding.graph.bond_types[edge_id])
            )
        if any(len(values) != 2 for values in endpoints.values()):
            return None

        editable = Chem.RWMol(combined)
        for edge_id in sorted(endpoints):
            first, second = endpoints[edge_id]
            if first[1] == second[1]:
                return None
            if editable.GetBondBetweenAtoms(first[1], second[1]) is not None:
                return None
            editable.AddBond(first[1], second[1], first[2])
        for dummy_index in sorted(dummy_to_edge, reverse=True):
            editable.RemoveAtom(dummy_index)
        result = editable.GetMol()
        Chem.SanitizeMol(result)
        return canonicalize(
            Chem.MolToSmiles(result, canonical=True, isomericSmiles=True)
        )
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Frozen masked fragment denoiser and unlabeled preparation
# ---------------------------------------------------------------------------

def make_model_class(torch):
    import torch.nn as nn

    class GraphBlock(nn.Module):
        def __init__(self, dim: int, dropout: float):
            super().__init__()
            self.self_linear = nn.Linear(dim, dim)
            self.neighbor_linear = nn.Linear(dim, dim)
            self.global_linear = nn.Linear(dim, dim)
            self.norm1 = nn.LayerNorm(dim)
            self.feed_forward = nn.Sequential(
                nn.Linear(dim, 4 * dim),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(4 * dim, dim),
            )
            self.norm2 = nn.LayerNorm(dim)
            self.dropout = nn.Dropout(dropout)

        def forward(self, hidden, edge_hidden, edge_mask, valid):
            weights = edge_mask.to(hidden.dtype)
            degree = weights.sum(dim=2, keepdim=True).clamp_min(1.0)
            messages = hidden[:, None, :, :] + edge_hidden
            neighbor = (messages * weights[:, :, :, None]).sum(dim=2)
            neighbor = neighbor / degree.sqrt()
            valid_float = valid.to(hidden.dtype)
            global_context = (hidden * valid_float[:, :, None]).sum(dim=1, keepdim=True)
            denominator = valid_float.sum(dim=1, keepdim=True).clamp_min(1.0)
            global_context = global_context / denominator[:, :, None]
            update = self.self_linear(hidden)
            update = update + self.neighbor_linear(neighbor)
            update = update + self.global_linear(global_context)
            hidden = self.norm1(hidden + self.dropout(torch.nn.functional.silu(update)))
            hidden = self.norm2(hidden + self.dropout(self.feed_forward(hidden)))
            return hidden * valid[:, :, None].to(hidden.dtype)

    class MaskedFragmentDenoiser(nn.Module):
        def __init__(
            self,
            vocab_size: int,
            signature_size: int,
            dim: int,
            layers: int,
            dropout: float = 0.05,
        ):
            super().__init__()
            self.token = nn.Embedding(vocab_size, dim)
            self.signature = nn.Embedding(signature_size, dim)
            self.edge = nn.Embedding(EDGE_TYPE_SIZE, dim, padding_idx=0)
            self.noise = nn.Sequential(
                nn.Linear(1, dim), nn.SiLU(), nn.Linear(dim, dim)
            )
            self.blocks = nn.ModuleList(
                [GraphBlock(dim, dropout) for _ in range(layers)]
            )
            self.norm = nn.LayerNorm(dim)
            self.head = nn.Linear(dim, vocab_size)

        def forward(self, tokens, signatures, edge_types, noise_level, valid):
            hidden = self.token(tokens) + self.signature(signatures)
            hidden = hidden + self.noise(noise_level.float()[:, None, None])
            edge_hidden = self.edge(edge_types)
            edge_mask = (
                (edge_types != 0)
                & valid[:, :, None]
                & valid[:, None, :]
            )
            hidden = hidden * valid[:, :, None].to(hidden.dtype)
            for block in self.blocks:
                hidden = block(hidden, edge_hidden, edge_mask, valid)
            return self.head(self.norm(hidden))

    return MaskedFragmentDenoiser


def unpack_graph_tensor(packed):
    tokens = packed[:, :MAX_FRAGS].long()
    signatures = packed[:, MAX_FRAGS : 2 * MAX_FRAGS].long()
    edge_types = packed[:, 2 * MAX_FRAGS :].long()
    edge_types = edge_types.reshape(-1, MAX_FRAGS, MAX_FRAGS)
    return tokens, signatures, edge_types


def corrupt_batch(torch, clean, valid):
    batch_size = clean.shape[0]
    probability = 0.20 + 0.68 * torch.rand(batch_size, device=clean.device)
    eligible = valid & (clean >= FIRST_FRAGMENT_ID)
    mask = (
        torch.rand(clean.shape, device=clean.device) < probability[:, None]
    ) & eligible
    missing = eligible.any(dim=1) & ~mask.any(dim=1)
    for row in torch.nonzero(missing, as_tuple=False).flatten().tolist():
        choices = torch.nonzero(eligible[row], as_tuple=False).flatten()
        if len(choices):
            mask[row, int(choices[0])] = True
    noisy = torch.where(mask, torch.full_like(clean, MASK_ID), clean)
    return noisy, mask, probability


def build_vocab(
    corpus_path: str,
    seed: int,
    scan_rows: int,
) -> Tuple[List[str], List[str]]:
    counter: collections.Counter = collections.Counter()
    rng = random.Random(seed + 31)
    retained = 0
    with open(corpus_path, "r", encoding="utf-8") as handle:
        for line in handle:
            smiles = line.strip()
            if not smiles or "." in smiles:
                continue
            graph = fragment_graph(smiles, rng, minimum_fragments=2)
            if graph is None:
                continue
            counter.update(graph.fragments)
            retained += 1
            if retained >= scan_rows:
                break
    tokens = list(SPECIAL)
    for fragment, count in sorted(counter.items(), key=lambda item: (-item[1], item[0])):
        if count < 2 or fragment_signature(fragment) is None:
            continue
        tokens.append(fragment)
        if len(tokens) >= 8192:
            break
    signatures = sorted(
        {
            signature_key(fragment_signature(fragment) or ())
            for fragment in tokens[FIRST_FRAGMENT_ID:]
        }
    )
    signatures = ["<unk_signature>"] + [value for value in signatures if value]
    return tokens, signatures


_WORKER: Dict[str, Any] = {}


def _worker_init(tokens: List[str], signatures: List[str], seed: int) -> None:
    _WORKER["vocab"] = Vocab(tokens, signatures)
    _WORKER["seed"] = int(seed)


def _worker_chunk(job: Tuple[int, List[str]]) -> bytes:
    index, lines = job
    vocab: Vocab = _WORKER["vocab"]
    rng = random.Random(_WORKER["seed"] * 1000003 + index * 9176)
    rows = np.zeros((len(lines), PACK_WIDTH), dtype=np.uint16)
    retained = 0
    for smiles in lines:
        if not smiles or "." in smiles:
            continue
        encoding = encode_molecule(smiles, vocab, rng, minimum_fragments=2)
        if encoding is None:
            continue
        if not any(value >= FIRST_FRAGMENT_ID for value in encoding.ids):
            continue
        rows[retained] = pack_encoding(encoding)
        retained += 1
    return rows[:retained].tobytes()


def _collect_training_rows(
    corpus_path: str,
    vocab_tokens: List[str],
    signature_tokens: List[str],
    seed: int,
    maximum_lines: int,
    deadline: float,
) -> np.ndarray:
    with open(corpus_path, "r", encoding="utf-8") as handle:
        lines = [line.strip() for line in handle if line.strip()]
    if len(lines) > maximum_lines:
        lines = random.Random(seed + 1).sample(lines, maximum_lines)
    chunk_size = 1600
    jobs = [
        (index, lines[index * chunk_size : (index + 1) * chunk_size])
        for index in range((len(lines) + chunk_size - 1) // chunk_size)
    ]
    cores = max(1, min(6, int(os.environ.get("HACO_CPU_CORES", "1"))))
    blocks: List[np.ndarray] = []
    if cores > 1:
        import multiprocessing as mp

        context = mp.get_context("fork")
        with context.Pool(
            cores,
            initializer=_worker_init,
            initargs=(vocab_tokens, signature_tokens, seed),
        ) as pool:
            for payload in pool.imap(_worker_chunk, jobs, chunksize=2):
                array = np.frombuffer(payload, dtype=np.uint16).reshape(-1, PACK_WIDTH)
                if array.size:
                    blocks.append(array.copy())
                if time.monotonic() >= deadline:
                    pool.terminate()
                    break
    else:
        _worker_init(vocab_tokens, signature_tokens, seed)
        for job in jobs:
            array = np.frombuffer(_worker_chunk(job), dtype=np.uint16)
            array = array.reshape(-1, PACK_WIDTH)
            if array.size:
                blocks.append(array.copy())
            if time.monotonic() >= deadline:
                break
    if not blocks:
        return np.zeros((0, PACK_WIDTH), dtype=np.uint16)
    return np.concatenate(blocks, axis=0)


def run_prepare(args) -> int:
    started = time.monotonic()
    seed = int(args.seed)
    seed_everything(seed)
    os.makedirs(args.artifact_dir, exist_ok=True)

    is_cuda = args.device == "cuda"
    scan_rows = 100000 if is_cuda else 2500
    maximum_lines = 360000 if is_cuda else 6000
    fragment_seconds = 430.0 if is_cuda else 90.0
    minimum_rows = 1000 if is_cuda else 80
    log("prepare: unlabeled SAFE fragment masked-denoiser on %s" % args.device)

    vocab_tokens, signature_tokens = build_vocab(args.corpus, seed, scan_rows)
    vocab = Vocab(vocab_tokens, signature_tokens)
    mutable_signatures = sum(
        len(values) >= 2 for values in vocab.by_signature.values()
    )
    if mutable_signatures < 2:
        raise RuntimeError("too few mutable attachment signatures in corpus")
    rows = _collect_training_rows(
        args.corpus,
        vocab_tokens,
        signature_tokens,
        seed,
        maximum_lines,
        started + fragment_seconds,
    )
    if len(rows) < minimum_rows:
        raise RuntimeError("too few valid SAFE fragment graphs for preparation")
    log(
        "prepare: fragments=%d signatures=%d mutable=%d rows=%d"
        % (
            vocab.size - FIRST_FRAGMENT_ID,
            len(signature_tokens) - 1,
            mutable_signatures,
            len(rows),
        )
    )

    torch = build_torch()
    dev = resolve_device(torch, args.device)
    seed_everything(seed, torch)
    if dev.type == "cuda":
        dim, layers, batch_size = 320, 6, 384
        maximum_steps = 20000
        deadline = started + 3300.0
    else:
        dim, layers, batch_size = 96, 2, 32
        maximum_steps = 48
        deadline = started + 180.0

    Model = make_model_class(torch)
    model = Model(vocab.size, len(signature_tokens), dim, layers).to(dev)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=3.0e-4, betas=(0.9, 0.98), weight_decay=0.01
    )
    host_rows = torch.from_numpy(rows.astype(np.int64, copy=False))
    index_generator = torch.Generator().manual_seed(seed + 23)
    use_amp = dev.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp else torch.float32
    training_started = time.monotonic()
    training_span = max(30.0, deadline - training_started)
    running_loss = 0.0
    step = 0
    model.train()
    while step < maximum_steps:
        now = time.monotonic()
        if step % 20 == 0 and now >= deadline:
            break
        indices = torch.randint(
            0, len(host_rows), (batch_size,), generator=index_generator
        )
        packed = host_rows[indices].to(dev)
        clean, signatures, edge_types = unpack_graph_tensor(packed)
        valid = clean != PAD_ID
        noisy, masked, probability = corrupt_batch(torch, clean, valid)
        progress = min(1.0, (now - training_started) / training_span)
        cosine = 0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * progress))
        warmup = min(1.0, (step + 1) / 300.0)
        for group in optimizer.param_groups:
            group["lr"] = 3.0e-4 * warmup * cosine
        with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            logits = model(noisy, signatures, edge_types, probability, valid)
        token_loss = torch.nn.functional.cross_entropy(
            logits.float().transpose(1, 2), clean, reduction="none"
        )
        per_row = (token_loss * masked.float()).sum(dim=1)
        per_row = per_row / masked.sum(dim=1).clamp_min(1)
        time_weights = 1.0 / probability.clamp_min(0.12)
        time_weights = time_weights / time_weights.mean()
        loss = (per_row * time_weights).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        running_loss += float(loss.detach())
        step += 1
        if step % 500 == 0:
            log(
                "prepare: step=%d loss=%.4f elapsed=%.0fs"
                % (step, running_loss / 500.0, time.monotonic() - started)
            )
            running_loss = 0.0

    torch.save(
        {name: value.detach().cpu() for name, value in model.state_dict().items()},
        os.path.join(args.artifact_dir, "model.pt"),
    )
    with open(
        os.path.join(args.artifact_dir, "config.json"), "w", encoding="utf-8"
    ) as handle:
        json.dump(
            {
                "artifact_version": 1,
                "representation": "safe_attachment_typed_brics_fragment_graph",
                "training_source": "unlabeled_guacamol_only",
                "vocab": vocab_tokens,
                "signatures": signature_tokens,
                "dim": dim,
                "layers": layers,
                "max_fragments": MAX_FRAGS,
                "train_rows": int(len(rows)),
                "train_steps": int(step),
                "seed": seed,
            },
            handle,
            separators=(",", ":"),
            sort_keys=True,
        )
    log(
        "prepare: frozen artifact complete steps=%d elapsed=%.1fs"
        % (step, time.monotonic() - started)
    )
    return 0


# ---------------------------------------------------------------------------
# Prequentially weighted task-local fingerprint-Tanimoto GP ensemble
# ---------------------------------------------------------------------------

def morgan_count_fingerprint(smiles: str, radius: int):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return AllChem.GetMorganFingerprint(
        mol,
        radius=int(radius),
        useChirality=True,
        useBondTypes=True,
        useCounts=True,
    )


def morgan_feature_fingerprint(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(
        mol,
        radius=2,
        nBits=2048,
        useChirality=True,
        useFeatures=True,
    )


def rdkit_path_fingerprint(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.RDKFingerprint(
        mol,
        minPath=1,
        maxPath=7,
        fpSize=2048,
        nBitsPerHash=2,
        useHs=False,
    )


def atom_pair_fingerprint(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return AllChem.GetHashedAtomPairFingerprint(
        mol,
        nBits=2048,
        includeChirality=True,
    )


def torsion_fingerprint(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return AllChem.GetHashedTopologicalTorsionFingerprint(
        mol,
        nBits=2048,
        includeChirality=True,
    )


FINGERPRINT_VIEWS: Tuple[Tuple[str, Callable[[str], Any]], ...] = (
    ("morgan_count_r2", lambda value: morgan_count_fingerprint(value, 2)),
    ("morgan_count_r3", lambda value: morgan_count_fingerprint(value, 3)),
    ("morgan_feature_r2", morgan_feature_fingerprint),
    ("rdkit_path", rdkit_path_fingerprint),
    ("atom_pair", atom_pair_fingerprint),
    ("topological_torsion", torsion_fingerprint),
)


def tanimoto_matrix(first: Sequence[Any], second: Sequence[Any]) -> np.ndarray:
    matrix = np.empty((len(first), len(second)), dtype=np.float64)
    same_object = first is second
    if same_object:
        for row in range(len(first)):
            matrix[row, row] = 1.0
            for column in range(row):
                value = float(
                    DataStructs.TanimotoSimilarity(first[row], first[column])
                )
                matrix[row, column] = value
                matrix[column, row] = value
        return matrix
    for row, fingerprint in enumerate(first):
        matrix[row] = np.asarray(
            DataStructs.BulkTanimotoSimilarity(fingerprint, list(second)),
            dtype=np.float64,
        )
    return matrix


class ExactTanimotoGP:
    """One exact non-sparse GP view, refit after every feedback batch."""

    def __init__(
        self,
        torch,
        device,
        seed: int,
        name: str,
        fingerprint_fn: Callable[[str], Any],
        view_index: int,
    ):
        self.torch = torch
        self.device = device
        self.name = str(name)
        self.fingerprint_fn = fingerprint_fn
        self.fingerprint_cache: Dict[str, Any] = {}
        self.generator = torch.Generator(device=device)
        self.generator.manual_seed(int(seed) + 7001 + 104729 * int(view_index))
        self.train_fingerprints: List[Any] = []
        self.cholesky = None
        self.alpha = None
        self.y_mean = 0.0
        self.y_scale = 1.0
        self.incumbent = 0.0
        self.active = False

    @property
    def size(self) -> int:
        return len(self.train_fingerprints)

    def fingerprint(self, smiles: str):
        if smiles not in self.fingerprint_cache:
            self.fingerprint_cache[smiles] = self.fingerprint_fn(smiles)
        return self.fingerprint_cache[smiles]

    def fit(self, observations: Sequence[Tuple[str, float]]) -> None:
        fingerprints: List[Any] = []
        scores: List[float] = []
        for smiles, raw_score in observations:
            fingerprint = self.fingerprint(smiles)
            score = float(raw_score)
            if fingerprint is None or not math.isfinite(score):
                continue
            fingerprints.append(fingerprint)
            scores.append(score)
        self.train_fingerprints = fingerprints
        self.cholesky = None
        self.alpha = None
        self.active = False
        if not scores:
            return

        values = np.asarray(scores, dtype=np.float64)
        self.y_mean = float(np.mean(values))
        empirical_scale = float(np.std(values))
        self.y_scale = max(empirical_scale, 1.0e-3)
        self.incumbent = float(np.max(values))
        normalized = (values - self.y_mean) / self.y_scale

        kernel = tanimoto_matrix(fingerprints, fingerprints)
        diagonal = np.diag_indices_from(kernel)
        kernel[diagonal] += GP_NOISE + GP_JITTER
        tensor_kernel = self.torch.as_tensor(
            kernel, dtype=self.torch.float64, device=self.device
        )
        target = self.torch.as_tensor(
            normalized[:, None], dtype=self.torch.float64, device=self.device
        )
        cholesky = None
        for extra_jitter in (0.0, 1.0e-5, 1.0e-4, 1.0e-3):
            try:
                candidate = tensor_kernel
                if extra_jitter:
                    candidate = candidate + extra_jitter * self.torch.eye(
                        len(kernel), dtype=self.torch.float64, device=self.device
                    )
                cholesky = self.torch.linalg.cholesky(candidate)
                break
            except Exception:
                cholesky = None
        if cholesky is None:
            return
        self.cholesky = cholesky
        self.alpha = self.torch.cholesky_solve(target, cholesky)
        # Sparse or tied feedback deliberately leaves the frozen generator
        # unperturbed; no arbitrary posterior direction is manufactured.
        self.active = len(scores) >= 3 and float(np.ptp(values)) > 1.0e-10

    def _posterior_tensors(self, smiles: Sequence[Optional[str]]):
        if self.cholesky is None or self.alpha is None:
            return None
        query_fingerprints: List[Any] = []
        query_indices: List[int] = []
        for index, value in enumerate(smiles):
            if value is None:
                continue
            fingerprint = self.fingerprint(value)
            if fingerprint is None:
                continue
            query_indices.append(index)
            query_fingerprints.append(fingerprint)
        if not query_fingerprints:
            return None

        cross = tanimoto_matrix(query_fingerprints, self.train_fingerprints)
        prior = tanimoto_matrix(query_fingerprints, query_fingerprints)
        cross_tensor = self.torch.as_tensor(
            cross, dtype=self.torch.float64, device=self.device
        )
        mean = cross_tensor @ self.alpha
        solved = self.torch.linalg.solve_triangular(
            self.cholesky, cross_tensor.T, upper=False
        )
        covariance = self.torch.as_tensor(
            prior, dtype=self.torch.float64, device=self.device
        ) - solved.T @ solved
        covariance = 0.5 * (covariance + covariance.T)
        diagonal = self.torch.diagonal(covariance)
        covariance = covariance + self.torch.diag(
            self.torch.clamp(1.0e-8 - diagonal, min=0.0)
        )
        return query_indices, mean[:, 0], covariance

    def predictive_moments(
        self, smiles: Sequence[Optional[str]]
    ) -> Tuple[np.ndarray, np.ndarray]:
        means = np.full(len(smiles), np.nan, dtype=np.float64)
        variances = np.full(len(smiles), np.nan, dtype=np.float64)
        posterior = self._posterior_tensors(smiles)
        if posterior is None:
            return means, variances
        query_indices, normalized_mean, covariance = posterior
        raw_mean = normalized_mean * self.y_scale + self.y_mean
        # Prequential likelihood scores the next noisy oracle observation, not
        # only the latent function, so the fitted observation noise is included.
        raw_variance = (
            self.torch.clamp(self.torch.diagonal(covariance), min=1.0e-8)
            + GP_NOISE
        ) * (self.y_scale ** 2)
        mean_values = raw_mean.detach().cpu().numpy().tolist()
        variance_values = raw_variance.detach().cpu().numpy().tolist()
        for index, mean_value, variance_value in zip(
            query_indices, mean_values, variance_values
        ):
            means[index] = float(mean_value)
            variances[index] = max(float(variance_value), 1.0e-12)
        return means, variances

    def posterior_draw_components(
        self, smiles: Sequence[Optional[str]]
    ) -> Tuple[np.ndarray, np.ndarray]:
        draws = np.full(len(smiles), np.nan, dtype=np.float64)
        means = np.full(len(smiles), np.nan, dtype=np.float64)
        if not self.active:
            return draws, means
        posterior = self._posterior_tensors(smiles)
        if posterior is None:
            return draws, means
        query_indices, normalized_mean, covariance = posterior

        root = None
        identity = self.torch.eye(
            len(query_indices), dtype=self.torch.float64, device=self.device
        )
        for jitter in (1.0e-7, 1.0e-6, 1.0e-5, 1.0e-4):
            try:
                root = self.torch.linalg.cholesky(covariance + jitter * identity)
                break
            except Exception:
                root = None
        epsilon = self.torch.randn(
            len(query_indices),
            dtype=self.torch.float64,
            device=self.device,
            generator=self.generator,
        )
        if root is None:
            marginal = self.torch.sqrt(
                self.torch.clamp(self.torch.diagonal(covariance), min=1.0e-8)
            )
            normalized_draw = normalized_mean + marginal * epsilon
        else:
            normalized_draw = normalized_mean + root @ epsilon
        raw_draw = (
            normalized_draw * self.y_scale + self.y_mean
        ).detach().cpu().numpy()
        raw_mean = (
            normalized_mean * self.y_scale + self.y_mean
        ).detach().cpu().numpy()
        for index, draw_value, mean_value in zip(
            query_indices, raw_draw.tolist(), raw_mean.tolist()
        ):
            draws[index] = float(draw_value)
            means[index] = float(mean_value)
        return draws, means


class PrequentialTanimotoEnsemble:
    """Multi-view GP guidance weighted by held-out batch predictive likelihood."""

    def __init__(self, torch, device, seed: int):
        self.models = [
            ExactTanimotoGP(
                torch=torch,
                device=device,
                seed=seed,
                name=name,
                fingerprint_fn=fingerprint_fn,
                view_index=index,
            )
            for index, (name, fingerprint_fn) in enumerate(FINGERPRINT_VIEWS)
        ]
        self.names = [model.name for model in self.models]
        self.log_evidence = np.zeros(len(self.models), dtype=np.float64)
        self.weights = np.full(
            len(self.models), 1.0 / len(self.models), dtype=np.float64
        )
        self.last_log_scores = np.full(len(self.models), np.nan, dtype=np.float64)
        self.y_scale = 1.0
        self.incumbent = 0.0

    @property
    def size(self) -> int:
        return self.models[0].size if self.models else 0

    @property
    def active(self) -> bool:
        return any(model.active for model in self.models)

    def _sync_targets(self, observations: Sequence[Tuple[str, float]]) -> None:
        values = np.asarray(
            [
                float(score)
                for _smiles, score in observations
                if math.isfinite(float(score))
            ],
            dtype=np.float64,
        )
        if not len(values):
            self.y_scale = 1.0
            self.incumbent = 0.0
            return
        self.y_scale = max(float(np.std(values)), 1.0e-3)
        self.incumbent = float(np.max(values))

    def fit_initial(self, observations: Sequence[Tuple[str, float]]) -> None:
        for model in self.models:
            model.fit(observations)
        self._sync_targets(observations)

    def update(
        self,
        new_observations: Sequence[Tuple[str, float]],
        all_observations: Sequence[Tuple[str, float]],
    ) -> None:
        query = [smiles for smiles, _score in new_observations]
        targets = np.asarray(
            [float(score) for _smiles, score in new_observations],
            dtype=np.float64,
        )
        batch_scores = np.full(len(self.models), np.nan, dtype=np.float64)
        if query:
            for index, model in enumerate(self.models):
                means, variances = model.predictive_moments(query)
                valid = (
                    np.isfinite(means)
                    & np.isfinite(variances)
                    & (variances > 0.0)
                    & np.isfinite(targets)
                )
                if not bool(valid.any()):
                    continue
                log_scores = -0.5 * (
                    np.log(2.0 * math.pi * variances[valid])
                    + ((targets[valid] - means[valid]) ** 2) / variances[valid]
                )
                log_scores = np.clip(
                    log_scores,
                    PREQUENTIAL_LOG_SCORE_FLOOR,
                    PREQUENTIAL_LOG_SCORE_CEILING,
                )
                batch_scores[index] = float(np.mean(log_scores))

            finite = np.isfinite(batch_scores)
            if bool(finite.any()):
                missing_score = min(
                    float(np.min(batch_scores[finite])),
                    PREQUENTIAL_LOG_SCORE_FLOOR,
                )
                complete_scores = np.where(finite, batch_scores, missing_score)
                self.log_evidence = (
                    PREQUENTIAL_EVIDENCE_DISCOUNT * self.log_evidence
                    + complete_scores
                )
                centered = self.log_evidence - float(np.max(self.log_evidence))
                unnormalized = np.exp(np.clip(centered, -60.0, 0.0))
                total = float(np.sum(unnormalized))
                if math.isfinite(total) and total > 0.0:
                    self.weights = unnormalized / total
        self.last_log_scores = batch_scores
        # Crucially, held-out scores above are computed against the old models;
        # only then may the just-observed labels enter all six exact GP fits.
        for model in self.models:
            model.fit(all_observations)
        self._sync_targets(all_observations)

    def posterior_draw(self, smiles: Sequence[Optional[str]]) -> np.ndarray:
        output = np.full(len(smiles), np.nan, dtype=np.float64)
        if not self.active:
            return output
        view_draws: List[np.ndarray] = []
        view_means: List[np.ndarray] = []
        for model in self.models:
            draws, means = model.posterior_draw_components(smiles)
            view_draws.append(draws)
            view_means.append(means)
        draw_matrix = np.stack(view_draws, axis=0)
        mean_matrix = np.stack(view_means, axis=0)

        for column in range(len(smiles)):
            available = np.isfinite(draw_matrix[:, column]) & np.isfinite(
                mean_matrix[:, column]
            )
            if not bool(available.any()):
                continue
            local_weights = self.weights[available]
            local_total = float(np.sum(local_weights))
            if not math.isfinite(local_total) or local_total <= 0.0:
                local_weights = np.full(
                    int(available.sum()), 1.0 / int(available.sum()), dtype=np.float64
                )
            else:
                local_weights = local_weights / local_total
            local_means = mean_matrix[available, column]
            local_draws = draw_matrix[available, column]
            fused_mean = float(np.dot(local_weights, local_means))
            # Independent joint draws from each view are fused as a weighted
            # latent sum.  sqrt(weights) preserves the convex combination of
            # posterior covariances instead of spuriously collapsing Thompson
            # uncertainty when several geometries remain plausible.
            centered_draw = float(
                np.dot(np.sqrt(local_weights), local_draws - local_means)
            )
            output[column] = fused_mean + centered_draw
        return output

    def weight_dict(self) -> Dict[str, float]:
        return {
            name: float(weight) for name, weight in zip(self.names, self.weights)
        }

    def score_dict(self) -> Dict[str, Optional[float]]:
        return {
            name: (float(score) if math.isfinite(float(score)) else None)
            for name, score in zip(self.names, self.last_log_scores)
        }


# ---------------------------------------------------------------------------
# Posterior soft-value reverse diffusion
# ---------------------------------------------------------------------------

@dataclass
class ParticleState:
    encoding: GraphEncoding
    ids: List[int]
    order: Tuple[int, ...]
    seed_smiles: str


def clone_state(state: ParticleState) -> ParticleState:
    return ParticleState(
        encoding=state.encoding,
        ids=list(state.ids),
        order=state.order,
        seed_smiles=state.seed_smiles,
    )


class SoftValueGenMol:
    def __init__(
        self,
        artifact_dir: str,
        requested_device: str,
        seed: int,
        initial_observations: Sequence[Dict[str, Any]],
    ):
        self.seed = int(seed)
        self.rng = random.Random(self.seed + 101)
        self.np_rng = np.random.default_rng(self.seed + 211)
        self.torch = build_torch()
        self.device = resolve_device(self.torch, requested_device)
        seed_everything(self.seed, self.torch)
        self.torch_generator = self.torch.Generator(device=self.device)
        self.torch_generator.manual_seed(self.seed + 307)

        config_path = os.path.join(artifact_dir, "config.json")
        model_path = os.path.join(artifact_dir, "model.pt")
        with open(config_path, "r", encoding="utf-8") as handle:
            config = json.load(handle)
        if config.get("training_source") != "unlabeled_guacamol_only":
            raise ValueError("prepared artifact is not the required unlabeled prior")
        if config.get("representation") != "safe_attachment_typed_brics_fragment_graph":
            raise ValueError("prepared artifact representation mismatch")
        self.vocab = Vocab(config["vocab"], config["signatures"])
        Model = make_model_class(self.torch)
        self.model = Model(
            self.vocab.size,
            len(config["signatures"]),
            int(config["dim"]),
            int(config["layers"]),
        ).to(self.device)
        state_dict = self.torch.load(
            model_path, map_location=self.device, weights_only=True
        )
        self.model.load_state_dict(state_dict)
        self.model.eval()
        self.model.requires_grad_(False)

        self.observations: List[Tuple[str, float]] = []
        self.seen: set[str] = set()
        for row in initial_observations:
            canonical = canonicalize(str(row.get("smiles", "")))
            score = float(row.get("score", float("nan")))
            if canonical is None or not math.isfinite(score):
                continue
            self.seen.add(canonical)
            self.observations.append((canonical, score))
        if len(self.observations) < BATCH_SIZE:
            raise ValueError("init did not provide ten valid scored molecules")

        self.gp = PrequentialTanimotoEnsemble(
            self.torch, self.device, self.seed
        )
        self.gp.fit_initial(self.observations)
        self.batch_index = 0
        self.pending: List[str] = []
        jlog(
            {
                "event": "initialized",
                "device": str(self.device),
                "frozen_parameters": int(
                    sum(parameter.numel() for parameter in self.model.parameters())
                ),
                "gp_rows": self.gp.size,
                "gp_active": self.gp.active,
                "gp_views": list(self.gp.names),
                "gp_weights": self.gp.weight_dict(),
            }
        )

    def _compatible_options(self, state: ParticleState, coordinate: int) -> List[int]:
        signature = state.encoding.signatures[coordinate]
        original = int(state.encoding.original_ids[coordinate])
        options = list(self.vocab.by_signature.get(signature, ()))
        alternatives = [value for value in options if value != original]
        return alternatives or options

    def _build_particle(self, seed_smiles: str) -> Optional[ParticleState]:
        for _ in range(32):
            encoding = encode_molecule(
                seed_smiles,
                self.vocab,
                self.rng,
                minimum_fragments=MASKED_COORDINATES,
            )
            if encoding is None:
                continue
            mutable = [
                coordinate
                for coordinate in range(len(encoding.ids))
                if self._compatible_options(
                    ParticleState(encoding, list(encoding.ids), (), seed_smiles),
                    coordinate,
                )
            ]
            if len(mutable) < MASKED_COORDINATES:
                continue
            self.rng.shuffle(mutable)
            order = tuple(mutable[:MASKED_COORDINATES])
            ids = list(encoding.ids)
            for coordinate in order:
                ids[coordinate] = MASK_ID
            return ParticleState(encoding, ids, order, seed_smiles)
        return None

    def _make_particles(self) -> List[ParticleState]:
        ranked = sorted(
            self.observations,
            key=lambda value: (-float(value[1]), value[0]),
        )
        seeds = [value[0] for value in ranked]
        particles: List[ParticleState] = []
        attempts = 0
        while len(particles) < PARTICLE_COUNT and attempts < 512:
            # Cycling through the whole scored history avoids a single-scaffold
            # collapse while the rank order gives the best seeds first.
            seed_smiles = seeds[(len(particles) + attempts) % len(seeds)]
            particle = self._build_particle(seed_smiles)
            attempts += 1
            if particle is not None:
                particles.append(particle)
        if not particles:
            raise RuntimeError("no scored molecule admits a four-fragment GenMol state")
        while len(particles) < PARTICLE_COUNT:
            source = particles[len(particles) % len(particles)]
            duplicate = clone_state(source)
            order = list(duplicate.order)
            self.rng.shuffle(order)
            duplicate.order = tuple(order)
            particles.append(duplicate)
        return particles[:PARTICLE_COUNT]

    def _model_logits(self, states: Sequence[ParticleState]):
        batch = len(states)
        tokens = np.zeros((batch, MAX_FRAGS), dtype=np.int64)
        signatures = np.zeros((batch, MAX_FRAGS), dtype=np.int64)
        edges = np.zeros((batch, MAX_FRAGS, MAX_FRAGS), dtype=np.int64)
        valid = np.zeros((batch, MAX_FRAGS), dtype=bool)
        noise = np.zeros(batch, dtype=np.float32)
        for row, state in enumerate(states):
            count = len(state.ids)
            tokens[row, :count] = np.asarray(state.ids, dtype=np.int64)
            signatures[row, :count] = np.asarray(
                state.encoding.signature_ids, dtype=np.int64
            )
            edges[row, :count, :count] = state.encoding.edge_types
            valid[row, :count] = True
            noise[row] = float(sum(value == MASK_ID for value in state.ids)) / max(
                1, count
            )
        token_tensor = self.torch.as_tensor(tokens, device=self.device)
        signature_tensor = self.torch.as_tensor(signatures, device=self.device)
        edge_tensor = self.torch.as_tensor(edges, device=self.device)
        valid_tensor = self.torch.as_tensor(valid, device=self.device)
        noise_tensor = self.torch.as_tensor(noise, device=self.device)
        with self.torch.inference_mode():
            with self.torch.autocast(
                "cuda", dtype=self.torch.bfloat16, enabled=self.device.type == "cuda"
            ):
                logits = self.model(
                    token_tensor,
                    signature_tensor,
                    edge_tensor,
                    noise_tensor,
                    valid_tensor,
                )
        return logits.float()

    def _draw_token_ids(
        self,
        logits,
        state: ParticleState,
        coordinate: int,
        count: int,
    ) -> List[int]:
        options = self._compatible_options(state, coordinate)
        if not options:
            raise RuntimeError("masked SAFE coordinate has no compatible fragment")
        option_tensor = self.torch.as_tensor(
            options, dtype=self.torch.long, device=self.device
        )
        option_logits = logits[option_tensor]
        probabilities = self.torch.softmax(option_logits, dim=0)
        if not bool(self.torch.isfinite(probabilities).all()) or float(
            probabilities.sum()
        ) <= 0.0:
            probabilities = self.torch.full_like(
                probabilities, 1.0 / len(options)
            )
        else:
            # Keep without-replacement branching well-defined even when a
            # low-probability fragment underflows in reduced precision.
            probabilities = probabilities.clamp_min(1.0e-12)
            probabilities = probabilities / probabilities.sum()
        replacement = len(options) < count
        chosen = self.torch.multinomial(
            probabilities,
            num_samples=count,
            replacement=replacement,
            generator=self.torch_generator,
        )
        return [int(options[int(index)]) for index in chosen.detach().cpu().tolist()]

    def _sample_children(
        self,
        states: Sequence[ParticleState],
        checkpoint: int,
    ) -> List[ParticleState]:
        logits = self._model_logits(states)
        children: List[ParticleState] = []
        for row, state in enumerate(states):
            coordinate = state.order[checkpoint]
            choices = self._draw_token_ids(
                logits[row, coordinate],
                state,
                coordinate,
                CHILDREN_PER_CHECKPOINT,
            )
            for choice in choices:
                child = clone_state(state)
                child.ids[coordinate] = int(choice)
                children.append(child)
        return children

    def _sample_one(
        self,
        states: Sequence[ParticleState],
        step: int,
    ) -> List[ParticleState]:
        if not states:
            return []
        logits = self._model_logits(states)
        output: List[ParticleState] = []
        for row, state in enumerate(states):
            coordinate = state.order[step]
            choice = self._draw_token_ids(
                logits[row, coordinate], state, coordinate, 1
            )[0]
            sampled = clone_state(state)
            sampled.ids[coordinate] = int(choice)
            output.append(sampled)
        return output

    def _complete_states(
        self,
        states: Sequence[ParticleState],
        start_step: int,
    ) -> List[ParticleState]:
        output = [clone_state(state) for state in states]
        for step in range(start_step, MASKED_COORDINATES):
            output = self._sample_one(output, step)
        return output

    def _assemble_many(
        self, states: Sequence[ParticleState]
    ) -> List[Optional[str]]:
        return [
            assemble_graph(state.encoding, state.ids, self.vocab) for state in states
        ]

    @staticmethod
    def _stable_log_mean_exp(values: Sequence[float]) -> float:
        finite = [float(value) for value in values if math.isfinite(float(value))]
        if not finite:
            return float("-inf")
        maximum = max(finite)
        return maximum + math.log(
            sum(math.exp(value - maximum) for value in finite) / len(finite)
        )

    def _resample_checkpoint(
        self,
        children: Sequence[ParticleState],
        rollout_scores: np.ndarray,
    ) -> Tuple[List[ParticleState], int, int]:
        selected: List[ParticleState] = []
        guided = 0
        fallbacks = 0
        cursor = 0
        scale = max(self.gp.y_scale, 1.0e-3)
        for particle_index in range(PARTICLE_COUNT):
            soft_values: List[float] = []
            for branch in range(CHILDREN_PER_CHECKPOINT):
                pair = rollout_scores[cursor : cursor + ROLLOUTS_PER_CHILD]
                cursor += ROLLOUTS_PER_CHILD
                normalized = [
                    (float(value) - self.gp.incumbent) / scale
                    for value in pair
                    if math.isfinite(float(value))
                ]
                soft_values.append(self._stable_log_mean_exp(normalized))
            base_index = particle_index * CHILDREN_PER_CHECKPOINT
            finite_values = [value for value in soft_values if math.isfinite(value)]
            if (
                not self.gp.active
                or not finite_values
                or max(finite_values) - min(finite_values) <= 1.0e-10
            ):
                # Child zero is itself an unbiased frozen-transition draw.
                selected.append(clone_state(children[base_index]))
                fallbacks += 1
                continue
            maximum = max(finite_values)
            weights = np.asarray(
                [
                    math.exp((value - maximum) / SOFT_VALUE_TEMPERATURE)
                    if math.isfinite(value)
                    else 0.0
                    for value in soft_values
                ],
                dtype=np.float64,
            )
            if not np.isfinite(weights).all() or float(weights.sum()) <= 0.0:
                selected.append(clone_state(children[base_index]))
                fallbacks += 1
                continue
            weights /= weights.sum()
            branch = int(self.np_rng.choice(CHILDREN_PER_CHECKPOINT, p=weights))
            selected.append(clone_state(children[base_index + branch]))
            guided += 1
        return selected, guided, fallbacks

    def _terminal_candidates(
        self,
        preterminal_states: Sequence[ParticleState],
    ) -> Tuple[List[str], int]:
        primary_states = self._sample_one(preterminal_states, GUIDANCE_CHECKPOINTS)
        candidates: List[str] = []
        local_seen: set[str] = set()

        def retain(smiles: Optional[str]) -> None:
            if smiles is None or smiles in self.seen or smiles in local_seen:
                return
            local_seen.add(smiles)
            candidates.append(smiles)

        for smiles in self._assemble_many(primary_states):
            retain(smiles)

        # If stochastic terminal draws collide, enumerate high-probability
        # alternatives of the same sixteen particle transitions.  These are
        # generated alternatives, not corpus retrieval and not extra rollout
        # scores, so the 288 auxiliary-completion cap remains exact.
        refill_count = 0
        if len(candidates) < BATCH_SIZE:
            logits = self._model_logits(preterminal_states)
            for row, state in enumerate(preterminal_states):
                coordinate = state.order[GUIDANCE_CHECKPOINTS]
                options = self._compatible_options(state, coordinate)
                options.sort(
                    key=lambda value: (
                        -float(logits[row, coordinate, value].detach().cpu()),
                        value,
                    )
                )
                for option in options[:32]:
                    alternative = clone_state(state)
                    alternative.ids[coordinate] = int(option)
                    before = len(candidates)
                    retain(assemble_graph(alternative.encoding, alternative.ids, self.vocab))
                    refill_count += int(len(candidates) > before)
                    if len(candidates) >= PARTICLE_COUNT:
                        break
                if len(candidates) >= PARTICLE_COUNT:
                    break

        # A second model-consistent fallback changes one earlier coordinate of
        # terminal particles.  It is used only to honor the hard ten-molecule
        # protocol when several attachment-compatible decodes canonicalize to
        # the same graph.
        if len(candidates) < BATCH_SIZE:
            logits = self._model_logits(primary_states)
            for row, state in enumerate(primary_states):
                for coordinate in reversed(state.order):
                    options = self._compatible_options(state, coordinate)
                    options.sort(
                        key=lambda value: (
                            -float(logits[row, coordinate, value].detach().cpu()),
                            value,
                        )
                    )
                    for option in options[:16]:
                        alternative = clone_state(state)
                        alternative.ids[coordinate] = int(option)
                        before = len(candidates)
                        retain(
                            assemble_graph(
                                alternative.encoding, alternative.ids, self.vocab
                            )
                        )
                        refill_count += int(len(candidates) > before)
                        if len(candidates) >= PARTICLE_COUNT:
                            break
                    if len(candidates) >= PARTICLE_COUNT:
                        break
                if len(candidates) >= PARTICLE_COUNT:
                    break
        return candidates, refill_count

    def propose(self) -> List[str]:
        particles = self._make_particles()
        current = particles
        auxiliary_count = 0
        valid_auxiliary = 0
        guided_total = 0
        fallback_total = 0
        # This archive is deliberately local to one proposal batch.  Since
        # there are exactly 288 auxiliary completions, retaining every unique
        # canonical unseen molecule is bounded without truncation or a second
        # source of generated candidates.
        rollout_archive: List[str] = []
        rollout_archive_seen: set[str] = set()
        archive_checkpoint_additions: List[int] = []
        archive_evaluated_filtered = 0
        archive_duplicate_filtered = 0

        for checkpoint in range(GUIDANCE_CHECKPOINTS):
            children = self._sample_children(current, checkpoint)
            rollout_seeds = [
                clone_state(child)
                for child in children
                for _ in range(ROLLOUTS_PER_CHILD)
            ]
            completed = self._complete_states(rollout_seeds, checkpoint + 1)
            clean_smiles = self._assemble_many(completed)
            auxiliary_count += len(clean_smiles)
            valid_auxiliary += sum(value is not None for value in clean_smiles)
            additions_before = len(rollout_archive)
            for smiles in clean_smiles:
                # assemble_graph returns only candidate-side canonicalized,
                # valid, connected molecules.  Invalid clean decodes remain
                # unavailable to both guidance and the proposal pool.
                if smiles is None:
                    continue
                if smiles in self.seen:
                    archive_evaluated_filtered += 1
                    continue
                if smiles in rollout_archive_seen:
                    archive_duplicate_filtered += 1
                    continue
                if len(rollout_archive) >= ROLLOUT_ARCHIVE_CAP:
                    raise RuntimeError("batch-local rollout archive exceeded its cap")
                rollout_archive_seen.add(smiles)
                rollout_archive.append(smiles)
            archive_checkpoint_additions.append(
                len(rollout_archive) - additions_before
            )
            posterior_scores = self.gp.posterior_draw(clean_smiles)
            current, guided, fallbacks = self._resample_checkpoint(
                children, posterior_scores
            )
            guided_total += guided
            fallback_total += fallbacks

        if auxiliary_count != AUXILIARY_COMPLETION_CAP:
            raise RuntimeError(
                "auxiliary completion invariant violated: %d != %d"
                % (auxiliary_count, AUXILIARY_COMPLETION_CAP)
            )
        candidates, refill_count = self._terminal_candidates(current)
        if len(candidates) < BATCH_SIZE:
            raise RuntimeError(
                "frozen GenMol produced only %d unique terminal molecules"
                % len(candidates)
            )

        terminal_members = set(candidates)
        archive_terminal_overlap = sum(
            candidate in rollout_archive_seen for candidate in candidates
        )
        merged_pool = list(rollout_archive)
        merged_seen = set(rollout_archive_seen)
        for candidate in candidates:
            if candidate not in merged_seen:
                merged_seen.add(candidate)
                merged_pool.append(candidate)
        if len(merged_pool) > ROLLOUT_ARCHIVE_CAP + PARTICLE_COUNT:
            raise RuntimeError("merged rollout and terminal pool exceeded its bound")
        if len(merged_pool) < BATCH_SIZE:
            raise RuntimeError(
                "merged rollout and terminal pool produced only %d molecules"
                % len(merged_pool)
            )

        # Each view constructs its full exact conditional covariance over the
        # merged pool.  Their task-local likelihood-weighted latent sum is one
        # fused correlated Thompson draw, so all ten selections still share a
        # joint realization rather than independently sampled marginals.
        pool_draws = self.gp.posterior_draw(merged_pool)
        finite_pool_draws = int(np.isfinite(pool_draws).sum())
        if self.gp.active and finite_pool_draws:
            order = sorted(
                range(len(merged_pool)),
                key=lambda index: (
                    -float(pool_draws[index])
                    if math.isfinite(float(pool_draws[index]))
                    else float("inf"),
                    merged_pool[index],
                ),
            )
        else:
            order = list(range(len(merged_pool)))
        batch = [merged_pool[index] for index in order[:BATCH_SIZE]]
        if len(batch) != BATCH_SIZE or len(set(batch)) != BATCH_SIZE:
            raise RuntimeError("joint pool selection did not produce ten unique molecules")
        if any(value in self.seen for value in batch):
            raise RuntimeError("joint pool selection repeated an evaluated molecule")
        selected_archive = sum(value in rollout_archive_seen for value in batch)
        selected_terminal = sum(value in terminal_members for value in batch)
        selected_archive_only = sum(
            value in rollout_archive_seen and value not in terminal_members
            for value in batch
        )
        selected_terminal_only = sum(
            value in terminal_members and value not in rollout_archive_seen
            for value in batch
        )
        self.pending = list(batch)
        self.batch_index += 1
        jlog(
            {
                "event": "proposal_batch",
                "batch": self.batch_index,
                "particles": PARTICLE_COUNT,
                "guidance_checkpoints": GUIDANCE_CHECKPOINTS,
                "children_per_checkpoint": CHILDREN_PER_CHECKPOINT,
                "rollouts_per_child": ROLLOUTS_PER_CHILD,
                "auxiliary_completions": auxiliary_count,
                "valid_auxiliary_completions": valid_auxiliary,
                "guided_resamples": guided_total,
                "base_transition_fallbacks": fallback_total,
                "terminal_pool": len(candidates),
                "terminal_refills": refill_count,
                "rollout_archive_cap": ROLLOUT_ARCHIVE_CAP,
                "rollout_archive_size": len(rollout_archive),
                "rollout_archive_checkpoint_additions": archive_checkpoint_additions,
                "rollout_archive_evaluated_filtered": archive_evaluated_filtered,
                "rollout_archive_duplicate_filtered": archive_duplicate_filtered,
                "archive_terminal_overlap": archive_terminal_overlap,
                "merged_pool": len(merged_pool),
                "joint_posterior_draw": True,
                "joint_posterior_finite": finite_pool_draws,
                "selected_from_rollout_archive": selected_archive,
                "selected_from_terminal_pool": selected_terminal,
                "selected_from_rollout_archive_only": selected_archive_only,
                "selected_from_terminal_pool_only": selected_terminal_only,
                "gp_rows": self.gp.size,
                "gp_active": self.gp.active,
                "gp_views": list(self.gp.names),
                "gp_weights": self.gp.weight_dict(),
            }
        )
        return batch

    def observe(self, message: Dict[str, Any]) -> None:
        accepted_count = 0
        new_observations: List[Tuple[str, float]] = []
        for row in message.get("accepted", []):
            raw_smiles = row.get("canonical_smiles") or row.get("smiles") or ""
            canonical = canonicalize(str(raw_smiles))
            score = float(row.get("score", float("nan")))
            if canonical is None or not math.isfinite(score):
                continue
            self.seen.add(canonical)
            self.observations.append((canonical, score))
            new_observations.append((canonical, score))
            accepted_count += 1
        for row in message.get("rejected", []):
            canonical = canonicalize(str(row.get("smiles", "")))
            if canonical is not None:
                self.seen.add(canonical)
        # Score the accepted batch against the six pre-update predictive
        # distributions, update task-local view weights, and only then rebuild
        # every exact Cholesky factor with the new labels.  No label, evidence,
        # or ensemble state survives an objective-process restart.
        self.gp.update(new_observations, self.observations)
        jlog(
            {
                "event": "feedback",
                "batch": self.batch_index,
                "accepted": accepted_count,
                "gp_rows": self.gp.size,
                "gp_active": self.gp.active,
                "best": self.gp.incumbent,
                "gp_weights": self.gp.weight_dict(),
                "prequential_log_scores": self.gp.score_dict(),
            }
        )


# ---------------------------------------------------------------------------
# JSONL protocol and CLI
# ---------------------------------------------------------------------------

def emit(payload: Dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def run_protocol(args) -> int:
    optimizer: Optional[SoftValueGenMol] = None
    for raw_line in sys.stdin:
        if not raw_line.strip():
            continue
        message = json.loads(raw_line)
        message_type = message.get("type")
        if message_type == "stop":
            return 0
        if message_type == "init":
            if optimizer is not None:
                raise ValueError("received duplicate init")
            if int(message.get("protocol_version", -1)) != 1:
                raise ValueError("unsupported protocol version")
            optimizer = SoftValueGenMol(
                artifact_dir=args.artifact_dir,
                requested_device=args.device,
                seed=int(message.get("seed", 0)),
                initial_observations=message.get("initial_observations", []),
            )
            emit({"type": "suggest", "smiles": optimizer.propose()})
            continue
        if message_type == "observe":
            if optimizer is None:
                raise ValueError("observe received before init")
            optimizer.observe(message)
            if int(message.get("budget_remaining", 0)) > 0:
                emit({"type": "suggest", "smiles": optimizer.propose()})
            continue
        raise ValueError("unknown protocol message type: %r" % message_type)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="frozen SAFE GenMol with posterior soft-value decoding"
    )
    subparsers = parser.add_subparsers(dest="mode", required=True)

    prepare_parser = subparsers.add_parser("prepare")
    prepare_parser.add_argument("--corpus", required=True)
    prepare_parser.add_argument("--artifact-dir", required=True)
    prepare_parser.add_argument("--seed", required=True, type=int)
    prepare_parser.add_argument("--device", required=True, choices=("cuda", "cpu"))

    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--artifact-dir", required=True)
    run_parser.add_argument("--device", required=True, choices=("cuda", "cpu"))
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.mode == "prepare":
        return run_prepare(args)
    if args.mode == "run":
        return run_protocol(args)
    parser.error("unknown mode")
    return 2


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except BrokenPipeError:
        raise SystemExit(0)
