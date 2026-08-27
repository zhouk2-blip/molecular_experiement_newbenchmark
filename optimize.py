#!/usr/bin/env python3
"""Whole-BRICS-fragment graph diffusion coupled to a task-local Graph-GA.

The prepared model is an absorbing-mask denoiser whose discrete states are
complete BRICS motifs rather than SMILES content characters.  Each graph edge
records the BRICS environment at both attachment ports, and a masked node may
only become a motif with the identical typed port multiset.  Consequently a
normal-path diffusion transition is a chemically coherent motif substitution
which can always be reattached to the seed topology, instead of a local syntax
rewrite which frequently decodes to an invalid string or the same molecule.

Unlabeled preparation presents two independently fragmented graph views of
each corpus molecule.  Masked whole-fragment reconstruction is trained jointly
with an in-batch view-alignment objective, so the denoiser learns both local
port compatibility and a molecule-level representation stable across BRICS
factorizations.  During optimization, empirical top-quantile parents still
undergo graph crossover and mutation and a second channel still directly
remasks strong observed molecules.  Empirical-rank-weighted graph-denoising
replay, the lineage gain posterior, adaptive dual-generator allocation, and
relative-gain expected improvement are retained in their causal roles.  After
each feedback batch, six complementary Tanimoto-kernel Gaussian processes fit
the task's absolute score surface.  Their prequential predictive likelihoods
weight an absolute-score expected-improvement critic, which is fused with the
lineage critic to prescreen the same whole-fragment candidate pool before ten
molecules consume oracle calls.

Oracle feedback also credits the exact attachment-typed motif replacements
realized by evaluated repair lineages.  A shrinkage posterior admits only
edits with positive observed child-versus-elite evidence, then transfers those
motifs into compatible, distinct evaluated elites as a protected third one-hop
seed channel.  The transferred seeds still undergo GenMol repair and compete
under the unchanged absolute/lineage GP fusion alongside both original
generators; no unevaluated molecule becomes a recursive lineage anchor.

The implementation is inspired by the official GenMol implementation
(https://github.com/NVIDIA-BioNeMo/genmol) and the official genetic-GFlowNet
implementation (https://github.com/hyeonahkimm/genetic_gfn).  Corpus rows are
used only for unsupervised preparation and never form a proposal library.  The
multi-fingerprint prescreen follows the low-budget critic mechanism introduced
by MolLIBRA (https://arxiv.org/abs/2602.07002).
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
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import solve_triangular
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, BRICS, MACCSkeys, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")


# ---------------------------------------------------------------------------
# Stable representation and protocol constants
# ---------------------------------------------------------------------------

PAD_ID = 0
MASK_ID = 1
UNK_ID = 2
SPECIAL = ("<pad>", "<mask>", "<unk>")
MAX_FRAGS = 6
BATCH_SIZE = 10
REPLAY_ROWS = 48
ANCHOR_ROWS = 24
MAX_HEAVY = 72
DUMMY_RE = re.compile(r"\[(\d+)\*\]")
PORT_TYPES = (
    "1", "2", "3", "4", "5", "6", "7a", "7b", "8", "9", "10",
    "11", "12", "13", "14", "15", "16",
)
PORT_TO_CODE = {value: index + 1 for index, value in enumerate(PORT_TYPES)}
PORT_CARDINALITY = len(PORT_TYPES)
PORT_STRIDE = 64
EDGE_TYPE_SIZE = 1 + PORT_CARDINALITY * PORT_CARDINALITY
PACK_WIDTH = 2 * MAX_FRAGS + MAX_FRAGS * MAX_FRAGS
FIRST_FRAGMENT_ID = len(SPECIAL)
FALLBACK_TAILS = (
    "O", "N", "F", "Cl", "OC", "NC", "C#N", "C(=O)O", "C(=O)N",
    "c1ccccc1", "c1ccncc1", "C1CCCCC1", "C1CCNCC1",
)
GP_NOISE = 0.10
GP_JITTER = 1e-6
GP_FINGERPRINTS = ("ecfp", "fcfp", "rdk", "atom_pair", "torsion", "maccs")
ABSOLUTE_EI_FUSION_WEIGHT = 0.70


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
# Attachment-typed whole-BRICS-fragment graph codec
# ---------------------------------------------------------------------------

def _break_typed_bonds(mol, bonds: Sequence[Any]):
    """Break BRICS bonds with a recoverable edge id and endpoint environment."""
    editable = Chem.RWMol(mol)
    bond_types: Dict[int, Any] = {}
    for edge_id, specification in enumerate(bonds, start=1):
        (ia, ib), (left_type, right_type) = specification
        bond = mol.GetBondBetweenAtoms(int(ia), int(ib))
        if bond is None or left_type not in PORT_TO_CODE or right_type not in PORT_TO_CODE:
            return None, {}
        bond_type = bond.GetBondType()
        bond_types[edge_id] = bond_type
        editable.RemoveBond(int(ia), int(ib))
        for idx, port_type in ((int(ia), left_type), (int(ib), right_type)):
            dummy = Chem.Atom(0)
            dummy.SetIsotope(edge_id * PORT_STRIDE + PORT_TO_CODE[port_type])
            dummy.SetNoImplicit(True)
            new_idx = editable.AddAtom(dummy)
            editable.AddBond(idx, new_idx, bond_type)
    result = editable.GetMol()
    Chem.SanitizeMol(result)
    return result, bond_types


@dataclass
class FragmentGraph:
    fragments: List[str]
    port_edges: List[List[Tuple[int, int]]]
    bond_types: Dict[int, Any]


def fragment_graph(smiles: str, rng: random.Random) -> Optional[FragmentGraph]:
    """Return one stochastic BRICS view with complete motifs as graph nodes."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        bonds = [
            value for value in BRICS.FindBRICSBonds(mol)
            if value[1][0] in PORT_TO_CODE and value[1][1] in PORT_TO_CODE
        ]
        if not bonds:
            return None
        rng.shuffle(bonds)
        # Independently sampled cut subsets create distinct graph views during
        # preparation and distinct legal transition contexts during generation.
        n_cut = rng.randint(1, min(len(bonds), MAX_FRAGS - 1))
        fragmented, bond_types = _break_typed_bonds(mol, bonds[:n_cut])
        if fragmented is None:
            return None
        pieces = Chem.GetMolFrags(fragmented, asMols=True, sanitizeFrags=True)
        if len(pieces) < 2 or len(pieces) > MAX_FRAGS:
            return None
        rows: List[Tuple[str, List[Tuple[int, int]]]] = []
        for piece in pieces:
            ports_by_atom: Dict[int, Tuple[int, int]] = {}
            for atom in piece.GetAtoms():
                if atom.GetAtomicNum() != 0:
                    continue
                encoded = int(atom.GetIsotope())
                edge_id, port_code = divmod(encoded, PORT_STRIDE)
                if edge_id <= 0 or not (1 <= port_code <= PORT_CARDINALITY):
                    return None
                ports_by_atom[atom.GetIdx()] = (edge_id, port_code)
                # The vocabulary identity retains the BRICS environment but not
                # the view-local edge number.
                atom.SetIsotope(port_code)
            if not ports_by_atom or piece.GetNumHeavyAtoms() < 1:
                return None
            ranks = list(Chem.CanonicalRankAtoms(piece, breakTies=True))
            # Slot order disambiguates repeated endpoint environments without
            # leaking view-local edge ids into the motif vocabulary.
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
            [row[0] for row in rows],
            [row[1] for row in rows],
            bond_types,
        )
    except Exception:
        return None


def fragment_signature(fragment: str) -> Optional[Tuple[int, ...]]:
    try:
        mol = Chem.MolFromSmiles(fragment)
        if mol is None:
            return None
        values = sorted(
            int(atom.GetIsotope()) for atom in mol.GetAtoms()
            if atom.GetAtomicNum() == 0
        )
        if not values or any(value < 1 or value > PORT_CARDINALITY for value in values):
            return None
        return tuple(values)
    except Exception:
        return None


def signature_key(signature: Sequence[int]) -> str:
    return ",".join(str(int(value)) for value in signature)


def directed_edge_type(own_port: int, other_port: int) -> int:
    return 1 + (int(own_port) - 1) * PORT_CARDINALITY + (int(other_port) - 1)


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
            raise ValueError("invalid vocabulary special-token prefix")
        self.size = len(self.itos)
        self.signature_itos = list(signatures)
        self.signature_stoi = {
            value: index for index, value in enumerate(self.signature_itos)
        }
        if not self.signature_itos or self.signature_itos[0] != "<unk_signature>":
            raise ValueError("invalid signature vocabulary")
        self.by_signature: Dict[Tuple[int, ...], List[int]] = collections.defaultdict(list)
        self.id_signature: Dict[int, Tuple[int, ...]] = {}
        for index, fragment in enumerate(self.itos[FIRST_FRAGMENT_ID:], start=FIRST_FRAGMENT_ID):
            signature = fragment_signature(fragment)
            if signature is None:
                raise ValueError("fragment token lacks typed attachment ports")
            self.id_signature[index] = signature
            self.by_signature[signature].append(index)

    def signature_id(self, signature: Sequence[int]) -> int:
        return int(self.signature_stoi.get(signature_key(signature), 0))


@dataclass
class GraphEncoding:
    graph: FragmentGraph
    ids: List[int]
    signature_ids: List[int]
    signatures: List[Tuple[int, ...]]
    edge_types: np.ndarray


def encode_molecule(smiles: str, vocab: Vocab, rng: random.Random) -> Optional[GraphEncoding]:
    graph = fragment_graph(smiles, rng)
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
    return GraphEncoding(graph, ids, signature_ids, signatures, edge_types)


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


def assemble_graph(encoding: GraphEncoding, ids: Sequence[int], vocab: Vocab) -> Optional[str]:
    """Install port-compatible motif states and reconnect the fixed graph."""
    if len(ids) != len(encoding.ids):
        return None
    fragments: List[str] = []
    for node, value in enumerate(ids):
        value = int(value)
        if value >= FIRST_FRAGMENT_ID:
            if value >= vocab.size or vocab.id_signature.get(value) != encoding.signatures[node]:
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
            if set(actual) != set(expected) or any(
                len(actual[key]) != len(expected[key]) for key in expected
            ):
                return None
            for port_code in sorted(expected):
                atoms = sorted(actual[port_code], key=lambda index: (ranks[index], index))
                edges = expected[port_code]
                for atom_index, edge_id in zip(atoms, edges):
                    dummy_to_edge[offset + atom_index] = edge_id
            combined = mol if combined is None else Chem.CombineMols(combined, mol)
            offset += mol.GetNumAtoms()
        if combined is None:
            return None
        endpoints: Dict[int, List[Tuple[int, int, Any]]] = collections.defaultdict(list)
        for dummy_index, edge_id in dummy_to_edge.items():
            dummy = combined.GetAtomWithIdx(dummy_index)
            neighbors = [value for value in dummy.GetNeighbors() if value.GetAtomicNum() != 0]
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
            if first[1] == second[1] or editable.GetBondBetweenAtoms(first[1], second[1]) is not None:
                return None
            editable.AddBond(first[1], second[1], first[2])
        for dummy_index in sorted(dummy_to_edge, reverse=True):
            editable.RemoveAtom(dummy_index)
        result = editable.GetMol()
        Chem.SanitizeMol(result)
        return canonicalize(Chem.MolToSmiles(result, canonical=True, isomericSmiles=True))
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Corpus preparation
# ---------------------------------------------------------------------------

_WORKER: Dict[str, Any] = {}


def _worker_init(vocab_tokens: List[str], signature_tokens: List[str], seed: int) -> None:
    _WORKER["vocab"] = Vocab(vocab_tokens, signature_tokens)
    _WORKER["seed"] = int(seed)


def _worker_chunk(job: Tuple[int, List[str]]) -> bytes:
    """Materialize two independent BRICS graph views for every retained row."""
    index, lines = job
    vocab: Vocab = _WORKER["vocab"]
    rng = random.Random(_WORKER["seed"] * 1000003 + index * 9176)
    rows = np.zeros((len(lines), 2, PACK_WIDTH), dtype=np.uint16)
    kept = 0
    for smiles in lines:
        if not smiles or "." in smiles:
            continue
        first = encode_molecule(smiles, vocab, rng)
        second = encode_molecule(smiles, vocab, rng)
        if first is None or second is None:
            continue
        # At least one known whole-fragment target in each view is required for
        # the absorbing-mask objective.  Unknown motifs remain useful context.
        if not any(value >= FIRST_FRAGMENT_ID for value in first.ids):
            continue
        if not any(value >= FIRST_FRAGMENT_ID for value in second.ids):
            continue
        rows[kept, 0] = pack_encoding(first)
        rows[kept, 1] = pack_encoding(second)
        kept += 1
    return rows[:kept].tobytes()


def build_vocab(
    corpus_path: str, seed: int, scan: int = 90000
) -> Tuple[List[str], List[str]]:
    """Build a finite state alphabet of complete typed BRICS motifs."""
    counter: collections.Counter = collections.Counter()
    rng = random.Random(seed + 31)
    kept = 0
    with open(corpus_path, "r", encoding="utf-8") as handle:
        for line in handle:
            smiles = line.strip()
            if not smiles or "." in smiles:
                continue
            graph = fragment_graph(smiles, rng)
            if graph is None:
                continue
            counter.update(graph.fragments)
            kept += 1
            if kept >= scan:
                break
    tokens = list(SPECIAL)
    for fragment, count in sorted(counter.items(), key=lambda item: (-item[1], item[0])):
        if count < 2 or fragment_signature(fragment) is None:
            continue
        tokens.append(fragment)
        if len(tokens) >= 8192:
            break
    signatures = sorted(
        {signature_key(fragment_signature(value) or ()) for value in tokens[FIRST_FRAGMENT_ID:]}
    )
    signatures = ["<unk_signature>"] + [value for value in signatures if value]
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

    class GraphBlock(nn.Module):
        def __init__(self, dim: int, dropout: float):
            super().__init__()
            self.self_linear = nn.Linear(dim, dim)
            self.neighbor_linear = nn.Linear(dim, dim)
            self.global_linear = nn.Linear(dim, dim)
            self.norm1 = nn.LayerNorm(dim)
            self.ff = nn.Sequential(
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
            neighbor = (messages * weights[:, :, :, None]).sum(dim=2) / degree.sqrt()
            valid_weights = valid.to(hidden.dtype)
            global_context = (
                hidden * valid_weights[:, :, None]
            ).sum(dim=1, keepdim=True) / valid_weights.sum(dim=1, keepdim=True).clamp_min(1.0)[:, :, None]
            update = self.self_linear(hidden) + self.neighbor_linear(neighbor)
            update = update + self.global_linear(global_context)
            hidden = self.norm1(hidden + self.dropout(torch.nn.functional.silu(update)))
            hidden = self.norm2(hidden + self.dropout(self.ff(hidden)))
            return hidden * valid[:, :, None].to(hidden.dtype)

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
            self.signature = nn.Embedding(signature_size, dim)
            self.edge = nn.Embedding(EDGE_TYPE_SIZE, dim, padding_idx=0)
            self.noise = nn.Sequential(nn.Linear(1, dim), nn.SiLU(), nn.Linear(dim, dim))
            self.blocks = nn.ModuleList(
                [GraphBlock(dim, dropout) for _ in range(layers)]
            )
            self.norm = nn.LayerNorm(dim)
            self.head = nn.Linear(dim, vocab_size)
            self.view_projection = nn.Sequential(
                nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, max(64, dim // 2))
            )

        def forward(self, x, signatures, edge_types, noise_level, valid):
            hidden = self.token(x) + self.signature(signatures)
            hidden = hidden + self.noise(noise_level.float()[:, None, None])
            edge_hidden = self.edge(edge_types)
            edge_mask = (edge_types != 0) & valid[:, :, None] & valid[:, None, :]
            hidden = hidden * valid[:, :, None].to(hidden.dtype)
            for block in self.blocks:
                hidden = block(hidden, edge_hidden, edge_mask, valid)
            normalized = self.norm(hidden)
            logits = self.head(normalized)
            weights = valid.to(normalized.dtype)
            pooled = (normalized * weights[:, :, None]).sum(dim=1)
            pooled = pooled / weights.sum(dim=1, keepdim=True).clamp_min(1.0)
            return logits, self.view_projection(pooled)

    return MaskedFragmentGraph


def corrupt_batch(torch, clean, valid, generator=None):
    """Absorbing diffusion over complete motif nodes, never syntax tokens."""
    batch = clean.shape[0]
    probability = 0.18 + 0.70 * torch.rand(batch, device=clean.device, generator=generator)
    eligible = valid & (clean >= FIRST_FRAGMENT_ID)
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


def unpack_graph_tensor(packed):
    tokens = packed[:, :MAX_FRAGS].long()
    signatures = packed[:, MAX_FRAGS : 2 * MAX_FRAGS].long()
    edge_types = packed[:, 2 * MAX_FRAGS :].long().reshape(-1, MAX_FRAGS, MAX_FRAGS)
    return tokens, signatures, edge_types


def run_prepare(args) -> int:
    started = time.monotonic()
    seed = int(args.seed)
    seed_everything(seed)
    os.makedirs(args.artifact_dir, exist_ok=True)
    log("prepare: multiview whole-fragment graph prior on %s" % args.device)

    vocab_tokens, signature_tokens = build_vocab(args.corpus, seed)
    vocab = Vocab(vocab_tokens, signature_tokens)
    compatible_groups = sum(len(values) >= 2 for values in vocab.by_signature.values())
    log(
        "prepare: motifs=%d signatures=%d mutable_signatures=%d"
        % (vocab.size - FIRST_FRAGMENT_ID, len(signature_tokens) - 1, compatible_groups)
    )

    with open(args.corpus, "r", encoding="utf-8") as handle:
        lines = [line.strip() for line in handle if line.strip()]
    maximum = 520000 if args.device == "cuda" else 100000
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
            initargs=(vocab_tokens, signature_tokens, seed),
        ) as pool:
            for payload in pool.imap(_worker_chunk, jobs, chunksize=2):
                array = np.frombuffer(payload, dtype=np.uint16).reshape(-1, 2, PACK_WIDTH)
                if array.size:
                    blocks.append(array.copy())
                if time.monotonic() >= fragment_deadline:
                    pool.terminate()
                    break
    else:
        _worker_init(vocab_tokens, signature_tokens, seed)
        for job in jobs:
            array = np.frombuffer(_worker_chunk(job), dtype=np.uint16).reshape(-1, 2, PACK_WIDTH)
            if array.size:
                blocks.append(array.copy())
            if time.monotonic() >= fragment_deadline:
                break
    data = (
        np.concatenate(blocks, axis=0)
        if blocks else np.zeros((0, 2, PACK_WIDTH), dtype=np.uint16)
    )
    del blocks, jobs, lines
    if data.shape[0] < 1000:
        raise RuntimeError("too few valid multiview fragment graphs")
    anchor_rng = np.random.default_rng(seed + 19)
    anchor_indices = anchor_rng.choice(data.shape[0], min(30000, data.shape[0]), replace=False)
    anchors = data[anchor_indices].reshape(-1, PACK_WIDTH).copy()
    log("prepare: graph_pairs=%d elapsed=%.1fs" % (len(data), time.monotonic() - started))

    torch = build_torch(args.device)
    seed_everything(seed, torch)
    if args.device == "cuda" and torch.cuda.is_available():
        dev = torch.device("cuda:0")
        dim, layers, heads, batch_size = 384, 7, 6, 192
        deadline = started + 3260.0
    else:
        dev = torch.device("cpu")
        dim, layers, heads, batch_size = 192, 4, 4, 48
        deadline = started + 1450.0
    Model = make_model_class(torch)
    model = Model(vocab.size, len(signature_tokens), dim, layers, heads).to(dev)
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
        packed = host_data[indices].reshape(-1, PACK_WIDTH).to(dev)
        clean, signatures, edge_types = unpack_graph_tensor(packed)
        valid = clean != PAD_ID
        noisy, masked, probability = corrupt_batch(torch, clean, valid)
        progress = min(1.0, (now - train_started) / training_span)
        cosine = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
        learning_rate = 3e-4 * min(1.0, (step + 1) / warmup) * cosine
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            logits, view_embeddings = model(
                noisy, signatures, edge_types, probability, valid
            )
        token_loss = torch.nn.functional.cross_entropy(
            logits.float().transpose(1, 2), clean, reduction="none"
        )
        per_row = (token_loss * masked.float()).sum(dim=1) / masked.sum(dim=1).clamp_min(1)
        # Uniform time weighting avoids letting the easy low-noise path dominate.
        weights = (1.0 / probability.clamp_min(0.12))
        weights = weights / weights.mean()
        reconstruction = (per_row * weights).mean()
        first_view = torch.nn.functional.normalize(view_embeddings[0::2].float(), dim=1)
        second_view = torch.nn.functional.normalize(view_embeddings[1::2].float(), dim=1)
        pair_logits = first_view @ second_view.T / 0.12
        labels = torch.arange(pair_logits.shape[0], device=dev)
        alignment = 0.5 * (
            torch.nn.functional.cross_entropy(pair_logits, labels)
            + torch.nn.functional.cross_entropy(pair_logits.T, labels)
        )
        loss = reconstruction + 0.10 * alignment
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
    with open(os.path.join(args.artifact_dir, "config.json"), "w", encoding="utf-8") as handle:
        json.dump(
            {
                "vocab": vocab_tokens,
                "signatures": signature_tokens,
                "dim": dim,
                "layers": layers,
                "heads": heads,
                "representation": "attachment_typed_whole_brics_fragment_graph_v1",
                "max_fragments": MAX_FRAGS,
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


@dataclass(frozen=True)
class TypedFragmentEdit:
    """One attachment-compatible whole-motif replacement."""

    signature: Tuple[int, ...]
    from_fragment: int
    to_fragment: int

    def archive_key(self) -> Tuple[Tuple[int, ...], int]:
        # The transferred capability is installing the verified motif at a
        # compatible typed attachment context.  The observed source motif is
        # retained for exact-match preference and diagnostics, but evidence is
        # pooled across compatible source motifs so sparse wins can transfer.
        return self.signature, self.to_fragment


@dataclass(frozen=True)
class TypedEditEvidence:
    """Oracle-verified utility attached to one realized typed edit."""

    edit: TypedFragmentEdit
    child: str
    parents: Tuple[str, ...]
    source: str
    rank_gain: float
    weight: float
    observed_round: int


@dataclass
class RepairSpec:
    smiles: str
    source: str
    strength: float
    all_fragments: bool
    parents: Tuple[str, ...] = ()
    edit: str = "unspecified"
    typed_edits: Tuple[TypedFragmentEdit, ...] = ()
    protected_fragments: Tuple[int, ...] = ()


@dataclass
class Candidate:
    smiles: Optional[str]
    source: str
    seed_smiles: str
    parents: Tuple[str, ...]
    edit: str
    strength: float
    all_fragments: bool
    typed_edits: Tuple[TypedFragmentEdit, ...] = ()


@dataclass
class LineageRecord:
    child: str
    source: str
    seed_smiles: str
    parents: Tuple[str, ...]
    edit: str
    strength: float
    all_fragments: bool
    typed_edits: Tuple[TypedFragmentEdit, ...] = ()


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
            len(self.vocab.signature_itos),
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
        self.typed_edit_evidence: Dict[
            Tuple[Tuple[int, ...], int], List[TypedEditEvidence]
        ] = collections.defaultdict(list)
        self.edit_rng = np.random.default_rng(self.seed + 291721)
        self.edit_archive_updates = 0
        self.fp_cache: Dict[str, Any] = {}
        self.mol_cache: Dict[str, Any] = {}
        self.gp_fp_cache: Dict[Tuple[str, str], Optional[np.ndarray]] = {}
        self.gp_log_weights: Dict[str, float] = {
            kind: 0.0 for kind in GP_FINGERPRINTS
        }
        # Models remain frozen from proposal until its labels arrive, making
        # each weight update genuinely prequential.  They are then refitted on
        # the enlarged task-local history before the next candidate pool.
        self.gp_models: Dict[str, Dict[str, Any]] = {}
        self.gp_last_weights: Dict[str, float] = {}
        self.gp_last_ei: Tuple[float, float] = (0.0, 0.0)
        self.gp_fit_size = -1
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

    def mol_for(self, smiles: str):
        if smiles not in self.mol_cache:
            self.mol_cache[smiles] = Chem.MolFromSmiles(smiles)
        return self.mol_cache[smiles]

    def gp_fingerprint(self, smiles: str, kind: str) -> Optional[np.ndarray]:
        """Return one cached binary molecular view for a Tanimoto GP."""
        key = (kind, smiles)
        if key in self.gp_fp_cache:
            return self.gp_fp_cache[key]
        mol = self.mol_for(smiles)
        fp = None
        try:
            if mol is None:
                fp = None
            elif kind == "ecfp":
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024)
            elif kind == "fcfp":
                fp = AllChem.GetMorganFingerprintAsBitVect(
                    mol, 2, nBits=1024, useFeatures=True
                )
            elif kind == "rdk":
                fp = Chem.RDKFingerprint(mol, fpSize=1024)
            elif kind == "atom_pair":
                fp = rdMolDescriptors.GetHashedAtomPairFingerprintAsBitVect(
                    mol, nBits=1024
                )
            elif kind == "torsion":
                fp = rdMolDescriptors.GetHashedTopologicalTorsionFingerprintAsBitVect(
                    mol, nBits=1024
                )
            elif kind == "maccs":
                fp = MACCSkeys.GenMACCSKeys(mol)
        except Exception:
            fp = None
        if fp is None:
            self.gp_fp_cache[key] = None
            return None
        vector = np.zeros(int(fp.GetNumBits()), dtype=np.uint8)
        try:
            DataStructs.ConvertToNumpyArray(fp, vector)
        except Exception:
            self.gp_fp_cache[key] = None
            return None
        self.gp_fp_cache[key] = vector
        return vector

    @staticmethod
    def tanimoto_matrix(left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """Dense positive Tanimoto kernel between binary fingerprint rows."""
        lhs = np.asarray(left, dtype=np.float64)
        rhs = np.asarray(right, dtype=np.float64)
        intersection = lhs @ rhs.T
        denominator = (
            lhs.sum(axis=1)[:, None]
            + rhs.sum(axis=1)[None, :]
            - intersection
        )
        return np.divide(
            intersection,
            denominator,
            out=np.zeros_like(intersection),
            where=denominator > 0,
        )

    def _absolute_gp_weights(
        self, models: Optional[Dict[str, Dict[str, Any]]] = None
    ) -> Dict[str, float]:
        """Normalize accumulated held-out likelihood with a robustness floor."""
        active = self.gp_models if models is None else models
        kinds = [kind for kind in GP_FINGERPRINTS if kind in active]
        if not kinds:
            return {}
        logs = np.asarray(
            [self.gp_log_weights[kind] for kind in kinds], dtype=np.float64
        )
        logs -= float(logs.max())
        weights = np.exp(np.clip(logs, -50.0, 0.0))
        weights /= max(1e-12, float(weights.sum()))
        # No single ten-label batch can permanently eliminate a molecular view.
        weights = 0.9 * weights + 0.1 / len(kinds)
        return {kind: float(value) for kind, value in zip(kinds, weights)}

    def _fit_absolute_gp_models(self) -> Dict[str, Dict[str, Any]]:
        """Fit absolute-score Tanimoto GPs on the current task-local history."""
        self.gp_fit_size = len(self.observations)
        if len(self.observations) < 3:
            self.gp_models = {}
            self.gp_last_weights = {}
            return self.gp_models
        scores = np.asarray(
            [observation.score for observation in self.observations],
            dtype=np.float64,
        )
        centre = float(scores.mean())
        scale = float(scores.std())
        if not math.isfinite(scale) or scale < 1e-8:
            self.gp_models = {}
            self.gp_last_weights = {}
            jlog(
                {
                    "event": "absolute_score_gp_fit",
                    "round": self.round,
                    "records": len(self.observations),
                    "models": [],
                    "reason": "tied_scores",
                }
            )
            return self.gp_models

        target = (scores - centre) / scale
        models: Dict[str, Dict[str, Any]] = {}
        for kind in GP_FINGERPRINTS:
            vectors = [
                self.gp_fingerprint(observation.smiles, kind)
                for observation in self.observations
            ]
            if any(vector is None for vector in vectors):
                continue
            train = np.stack(vectors, axis=0)
            kernel = self.tanimoto_matrix(train, train)
            kernel = 0.5 * (kernel + kernel.T)
            diagonal = np.diag_indices_from(kernel)
            kernel[diagonal] += GP_NOISE + GP_JITTER
            try:
                chol = np.linalg.cholesky(kernel)
                alpha = solve_triangular(
                    chol.T,
                    solve_triangular(
                        chol, target, lower=True, check_finite=False
                    ),
                    lower=False,
                    check_finite=False,
                )
            except np.linalg.LinAlgError:
                kernel[diagonal] += 100.0 * GP_JITTER
                try:
                    chol = np.linalg.cholesky(kernel)
                    alpha = solve_triangular(
                        chol.T,
                        solve_triangular(
                            chol, target, lower=True, check_finite=False
                        ),
                        lower=False,
                        check_finite=False,
                    )
                except np.linalg.LinAlgError:
                    continue
            models[kind] = {
                "kind": kind,
                "train": train,
                "chol": chol,
                "alpha": alpha,
                "centre": centre,
                "scale": scale,
                "noise": GP_NOISE,
            }
        self.gp_models = models
        self.gp_last_weights = self._absolute_gp_weights(models)
        jlog(
            {
                "event": "absolute_score_gp_fit",
                "round": self.round,
                "records": len(self.observations),
                "models": sorted(models),
                "weights": {
                    kind: round(value, 6)
                    for kind, value in sorted(self.gp_last_weights.items())
                },
            }
        )
        return models

    def _ensure_absolute_gp_models(self) -> Dict[str, Dict[str, Any]]:
        if self.gp_fit_size != len(self.observations):
            return self._fit_absolute_gp_models()
        return self.gp_models

    def _absolute_gp_predict_model(
        self, model: Dict[str, Any], smiles: Sequence[str]
    ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        vectors = [self.gp_fingerprint(value, model["kind"]) for value in smiles]
        if any(vector is None for vector in vectors):
            return None
        test = np.stack(vectors, axis=0)
        cross = self.tanimoto_matrix(model["train"], test)
        mean_z = cross.T @ model["alpha"]
        try:
            solved = solve_triangular(
                model["chol"], cross, lower=True, check_finite=False
            )
        except (ValueError, np.linalg.LinAlgError):
            return None
        variance_z = np.maximum(1e-8, 1.0 - np.sum(solved * solved, axis=0))
        mean = model["centre"] + model["scale"] * mean_z
        variance = (model["scale"] ** 2) * variance_z
        return mean, variance

    def _update_absolute_gp_likelihood(
        self, labeled: Sequence[Tuple[str, float]]
    ) -> None:
        """Score each fingerprint only on the next, previously unseen batch."""
        if not labeled or not self.gp_models:
            return
        smiles = [value for value, _score in labeled]
        actual = np.asarray([score for _value, score in labeled], dtype=np.float64)
        evidence: Dict[str, float] = {}
        for kind, model in self.gp_models.items():
            predicted = self._absolute_gp_predict_model(model, smiles)
            if predicted is None:
                continue
            mean, latent_variance = predicted
            variance = latent_variance + (model["scale"] ** 2) * model["noise"]
            variance = np.maximum(variance, 1e-12)
            log_probability = -0.5 * (
                (actual - mean) ** 2 / variance
                + np.log(2.0 * math.pi * variance)
            )
            # Treat a correlated batch as one evidence update rather than ten.
            value = float(np.mean(np.clip(log_probability, -20.0, 20.0)))
            self.gp_log_weights[kind] += value
            evidence[kind] = value
        if self.gp_log_weights:
            offset = max(self.gp_log_weights.values())
            for kind in self.gp_log_weights:
                self.gp_log_weights[kind] -= offset
        if evidence:
            jlog(
                {
                    "event": "absolute_score_gp_prequential",
                    "round": self.round + 1,
                    "batch": len(labeled),
                    "log_likelihood": {
                        kind: round(value, 6)
                        for kind, value in sorted(evidence.items())
                    },
                }
            )

    def _absolute_gp_expected_improvement(
        self, pool: Sequence[str]
    ) -> Optional[np.ndarray]:
        """Likelihood-weighted absolute-score EI for the generated pool."""
        models = self._ensure_absolute_gp_models()
        weights = self.gp_last_weights
        if not models or not weights or not pool:
            self.gp_last_ei = (0.0, 0.0)
            return None
        best = max(observation.score for observation in self.observations)
        acquisition = np.zeros(len(pool), dtype=np.float64)
        used_weight = 0.0
        for kind, model in models.items():
            weight = weights.get(kind, 0.0)
            if weight <= 0.0:
                continue
            predicted = self._absolute_gp_predict_model(model, pool)
            if predicted is None:
                continue
            mean, variance = predicted
            sigma = np.sqrt(np.maximum(variance, 1e-12))
            gain = mean - best
            z_value = gain / sigma
            distribution = np.asarray(
                [
                    0.5 * (1.0 + math.erf(float(value) / math.sqrt(2.0)))
                    for value in z_value
                ],
                dtype=np.float64,
            )
            density = np.exp(-0.5 * z_value * z_value) / math.sqrt(
                2.0 * math.pi
            )
            acquisition += weight * (gain * distribution + sigma * density)
            used_weight += weight
        if used_weight <= 0.0:
            self.gp_last_ei = (0.0, 0.0)
            return None
        acquisition = np.maximum(acquisition / used_weight, 1e-15)
        self.gp_last_ei = (
            float(acquisition.min()),
            float(acquisition.max()),
        )
        return acquisition

    @staticmethod
    def _acquisition_quantiles(values: Sequence[float]) -> np.ndarray:
        """Tie-aware within-pool calibration for combining unlike EI scales."""
        array = np.asarray(values, dtype=np.float64)
        if not len(array):
            return array
        finite = np.isfinite(array)
        if not bool(finite.all()):
            floor = float(array[finite].min()) - 1.0 if bool(finite.any()) else -1.0
            array = np.where(finite, array, floor)
        order = np.argsort(array, kind="mergesort")
        quantiles = np.zeros(len(array), dtype=np.float64)
        start = 0
        while start < len(order):
            end = start + 1
            while end < len(order) and array[order[end]] == array[order[start]]:
                end += 1
            # Average one-based order statistic, kept strictly inside (0, 1).
            value = (0.5 * (start + end - 1) + 1.0) / (len(order) + 1.0)
            quantiles[order[start:end]] = value
            start = end
        return quantiles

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

    def _mask_encoding(
        self, encoding: GraphEncoding, spec: RepairSpec
    ) -> Tuple[List[int], List[bool]]:
        """Mask complete motifs which have a port-compatible replacement."""
        ids = list(encoding.ids)
        masked = [False] * len(ids)
        protected = set(int(value) for value in spec.protected_fragments)
        eligible: List[int] = []
        for position, signature in enumerate(encoding.signatures):
            # A transferred, oracle-verified motif stays installed while the
            # unchanged GenMol denoiser repairs another compatible motif in
            # the same one-hop proposal.  Normal Graph-GA/direct specs carry
            # no protected motif and therefore retain their exact hot path.
            if ids[position] in protected:
                continue
            alternatives = [
                value for value in self.vocab.by_signature.get(signature, ())
                if value != encoding.ids[position]
            ]
            if alternatives:
                eligible.append(position)
        if not eligible:
            return ids, masked
        if spec.all_fragments:
            count = max(1, int(math.ceil(len(eligible) * spec.strength)))
        else:
            count = 1
        for position in self.rng.sample(eligible, min(count, len(eligible))):
            ids[position] = MASK_ID
            masked[position] = True
        return ids, masked

    def repair_many(self, specs: Sequence[RepairSpec]) -> List[Candidate]:
        encoded: List[Tuple[GraphEncoding, RepairSpec, List[int], List[bool]]] = []
        for offset, spec in enumerate(specs):
            view_count = 6 if spec.protected_fragments else 1
            for view in range(view_count):
                stable_text = (
                    spec.smiles + str(offset)
                    if not spec.protected_fragments
                    else spec.smiles + str(offset) + ":transfer:" + str(view)
                )
                stable = int(
                    hashlib.sha256(stable_text.encode()).hexdigest()[:8],
                    16,
                )
                encoding = encode_molecule(
                    spec.smiles,
                    self.vocab,
                    random.Random(self.seed + self.round * 100003 + stable),
                )
                if encoding is None or not encoding.ids:
                    continue
                if spec.protected_fragments and not all(
                    int(value) in encoding.ids for value in spec.protected_fragments
                ):
                    continue
                ids, mask = self._mask_encoding(encoding, spec)
                if any(mask):
                    encoded.append((encoding, spec, ids, mask))
                    break
        if not encoded:
            return []

        torch = self.torch
        batch = len(encoded)
        values = torch.full((batch, MAX_FRAGS), PAD_ID, dtype=torch.long, device=self.dev)
        original = torch.full_like(values, PAD_ID)
        signatures = torch.zeros_like(values)
        edge_types = torch.zeros(
            (batch, MAX_FRAGS, MAX_FRAGS), dtype=torch.long, device=self.dev
        )
        active = torch.zeros((batch, MAX_FRAGS), dtype=torch.bool, device=self.dev)
        valid = torch.zeros((batch, MAX_FRAGS), dtype=torch.bool, device=self.dev)
        for index, (encoding, _spec, ids, mask) in enumerate(encoded):
            length = len(ids)
            values[index, :length] = torch.tensor(ids, dtype=torch.long, device=self.dev)
            original[index, :length] = torch.tensor(encoding.ids, dtype=torch.long, device=self.dev)
            signatures[index, :length] = torch.tensor(
                encoding.signature_ids, dtype=torch.long, device=self.dev
            )
            edge_types[index, :length, :length] = torch.from_numpy(
                encoding.edge_types.astype(np.int64)
            ).to(self.dev)
            active[index, :length] = torch.tensor(mask, dtype=torch.bool, device=self.dev)
            valid[index, :length] = True
        total_masked = active.sum(dim=1)
        steps = 4 if self.elapsed() < 3000 else 3
        use_amp = self.dev.type == "cuda"
        amp_dtype = torch.bfloat16 if use_amp else torch.float32
        self.model.eval()
        with torch.no_grad():
            for step in range(steps):
                level = active.sum(dim=1).float() / valid.sum(dim=1).clamp_min(1)
                with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    logits, _view_embedding = self.model(
                        values, signatures, edge_types, level, valid
                    )
                logits = logits.float()
                temperature = 1.04 + 0.12 * min(3, self.stagnation) + 0.04 * (steps - step - 1)
                draws = values.clone()
                confidence = torch.zeros_like(values, dtype=torch.float32)
                # Attachment signatures are hard state-space constraints.  The
                # model can move broadly among complete motifs, but no decode is
                # allowed to invent, delete, or mistype a connection port.
                for row_index, (encoding, _spec, _ids, _mask) in enumerate(encoded):
                    for position in torch.nonzero(active[row_index], as_tuple=False).flatten().tolist():
                        allowed = [
                            value
                            for value in self.vocab.by_signature[encoding.signatures[position]]
                            if value != int(original[row_index, position])
                        ]
                        if not allowed:
                            continue
                        allowed_tensor = torch.tensor(allowed, dtype=torch.long, device=self.dev)
                        local_logits = logits[row_index, position, allowed_tensor] / temperature
                        probabilities = torch.softmax(local_logits, dim=0)
                        local_draw = int(torch.multinomial(probabilities, 1).item())
                        draws[row_index, position] = allowed_tensor[local_draw]
                        confidence[row_index, position] = probabilities[local_draw]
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
        for row, (encoding, spec, _ids, _mask) in zip(rows, encoded):
            realized_edits = list(spec.typed_edits)
            for position, original_id in enumerate(encoding.ids):
                replacement_id = int(row[position])
                if (
                    replacement_id >= FIRST_FRAGMENT_ID
                    and replacement_id != original_id
                    and self.vocab.id_signature.get(replacement_id)
                    == encoding.signatures[position]
                ):
                    realized_edits.append(
                        TypedFragmentEdit(
                            encoding.signatures[position],
                            int(original_id),
                            replacement_id,
                        )
                    )
            # A repeated motif can expose the same edit in more than one graph
            # view.  Credit each realized typed operation at most once per
            # oracle proposal.
            realized_edits = list(dict.fromkeys(realized_edits))
            output.append(
                Candidate(
                    assemble_graph(encoding, row[: len(encoding.ids)], self.vocab),
                    spec.source,
                    spec.smiles,
                    spec.parents,
                    spec.edit,
                    spec.strength,
                    spec.all_fragments,
                    tuple(realized_edits),
                )
            )
        return output

    def _update_typed_edit_archive(
        self, records: Sequence[LineageRecord]
    ) -> None:
        """Attach task-local oracle evidence to realized typed motif edits."""
        if not records:
            return
        ranks = self.empirical_ranks()
        added = 0
        positive = 0
        for record in records:
            if record.child not in ranks or not record.typed_edits:
                continue
            parent_ranks = [
                ranks[value] for value in record.parents if value in ranks
            ]
            if not parent_ranks:
                continue
            gain = float(ranks[record.child] - max(parent_ranks))
            # A composite one-hop proposal can contain a transferred motif and
            # one GenMol repair.  Each archive key receives the observed gain
            # once, with fractional evidence so composite edits cannot count a
            # single oracle label multiple times.
            edits_by_key: Dict[
                Tuple[Tuple[int, ...], int], TypedFragmentEdit
            ] = {}
            for edit in record.typed_edits:
                if (
                    edit.to_fragment < FIRST_FRAGMENT_ID
                    or self.vocab.id_signature.get(edit.to_fragment)
                    != edit.signature
                ):
                    continue
                previous = edits_by_key.get(edit.archive_key())
                if previous is None or (
                    previous.from_fragment == UNK_ID
                    and edit.from_fragment != UNK_ID
                ):
                    edits_by_key[edit.archive_key()] = edit
            if not edits_by_key:
                continue
            weight = 1.0 / math.sqrt(float(len(edits_by_key)))
            for key, edit in edits_by_key.items():
                self.typed_edit_evidence[key].append(
                    TypedEditEvidence(
                        edit=edit,
                        child=record.child,
                        parents=record.parents,
                        source=record.source,
                        rank_gain=gain,
                        weight=weight,
                        observed_round=self.round + 1,
                    )
                )
                added += 1
                positive += int(gain > 0.0)
        self.edit_archive_updates += added
        if added:
            posterior_rows = self._typed_edit_posteriors()
            jlog(
                {
                    "event": "oracle_verified_typed_edit_archive",
                    "round": self.round + 1,
                    "new_evidence": added,
                    "new_positive": positive,
                    "evidence": self.edit_archive_updates,
                    "keys": len(self.typed_edit_evidence),
                    "transfer_eligible_keys": sum(
                        row["eligible"] for row in posterior_rows
                    ),
                }
            )

    def _typed_edit_posteriors(self) -> List[Dict[str, Any]]:
        """Return shrinkage posteriors over attachment-typed motif utility."""
        rows: List[Dict[str, Any]] = []
        prior_weight = 2.0
        prior_scale = 0.12
        for key, evidence in self.typed_edit_evidence.items():
            if not evidence:
                continue
            weights = np.asarray([row.weight for row in evidence], dtype=np.float64)
            gains = np.asarray([row.rank_gain for row in evidence], dtype=np.float64)
            total_weight = float(weights.sum())
            mean = float(np.dot(weights, gains) / (prior_weight + total_weight))
            empirical_variance = float(
                (
                    prior_weight * prior_scale * prior_scale
                    + np.dot(weights, np.square(gains - mean))
                )
                / (prior_weight + total_weight)
            )
            noise = max(0.04, math.sqrt(max(0.0, empirical_variance)))
            standard_error = noise / math.sqrt(prior_weight + total_weight)
            probability_positive = 0.5 * (
                1.0
                + math.erf(
                    mean / max(1e-12, standard_error * math.sqrt(2.0))
                )
            )
            positive_evidence = [row for row in evidence if row.rank_gain > 0.0]
            rows.append(
                {
                    "key": key,
                    "mean": mean,
                    "standard_error": standard_error,
                    "probability_positive": probability_positive,
                    "positive_evidence": positive_evidence,
                    "evidence": evidence,
                    # Transfer never activates from uncertainty alone: at
                    # least one actual child must have beaten its evaluated
                    # parent, and the pooled posterior must still favor gain.
                    "eligible": bool(positive_evidence)
                    and probability_positive >= 0.55
                    and mean + standard_error > 0.0,
                }
            )
        return rows

    def _apply_typed_fragment_edit(
        self,
        target: Observation,
        donor: TypedEditEvidence,
        attempt: int,
    ) -> Optional[Tuple[str, TypedFragmentEdit]]:
        """Install one verified motif into a compatible evaluated elite."""
        requested = donor.edit
        if (
            requested.to_fragment < FIRST_FRAGMENT_ID
            or self.vocab.id_signature.get(requested.to_fragment)
            != requested.signature
        ):
            return None
        stable = int(
            hashlib.sha256(
                (
                    target.smiles
                    + signature_key(requested.signature)
                    + str(requested.to_fragment)
                    + str(self.round)
                    + str(attempt)
                ).encode()
            ).hexdigest()[:12],
            16,
        )
        view_rng = random.Random(self.seed + 170003 * (self.round + 1) + stable)
        for _view in range(6):
            encoding = encode_molecule(target.smiles, self.vocab, view_rng)
            if encoding is None or len(encoding.ids) < 2:
                continue
            compatible = [
                position
                for position, signature in enumerate(encoding.signatures)
                if signature == requested.signature
                and encoding.ids[position] != requested.to_fragment
            ]
            if not compatible:
                continue
            exact = [
                position
                for position in compatible
                if encoding.ids[position] == requested.from_fragment
            ]
            position = view_rng.choice(exact or compatible)
            replacement_ids = list(encoding.ids)
            actual = TypedFragmentEdit(
                requested.signature,
                int(replacement_ids[position]),
                requested.to_fragment,
            )
            replacement_ids[position] = requested.to_fragment
            transferred = assemble_graph(encoding, replacement_ids, self.vocab)
            if transferred is None or transferred == target.smiles:
                continue
            return transferred, actual
        return None

    def _typed_edit_transfer_specs(self, count: int) -> List[RepairSpec]:
        """Create protected one-hop transfer seeds from verified edit posteriors."""
        posterior_rows = [
            row for row in self._typed_edit_posteriors() if row["eligible"]
        ]
        elite = self.top_quantile()
        if not posterior_rows or len(elite) < 2 or count <= 0:
            return []

        output: List[RepairSpec] = []
        generated: set = set()
        uses: collections.Counter = collections.Counter()
        attempts = 0
        while len(output) < count and attempts < max(32, count * 8):
            attempts += 1
            scored_rows: List[Tuple[float, Dict[str, Any]]] = []
            for row in posterior_rows:
                sampled = float(
                    self.edit_rng.normal(row["mean"], row["standard_error"])
                )
                sampled += 0.02 * math.log1p(len(row["positive_evidence"]))
                sampled -= 0.025 * uses[row["key"]]
                scored_rows.append((sampled, row))
            _sampled, selected_row = max(
                scored_rows,
                key=lambda value: (value[0], value[1]["probability_positive"]),
            )
            positive_rows: List[TypedEditEvidence] = selected_row[
                "positive_evidence"
            ]
            donor_weights = np.asarray(
                [max(1e-6, row.rank_gain * row.weight) for row in positive_rows],
                dtype=np.float64,
            )
            donor_weights /= donor_weights.sum()
            donor = positive_rows[
                int(self.edit_rng.choice(len(positive_rows), p=donor_weights))
            ]
            forbidden = set(donor.parents)
            forbidden.add(donor.child)
            targets = [row for row in elite if row.smiles not in forbidden]
            if not targets:
                uses[selected_row["key"]] += 1
                continue
            target_weights = np.asarray(
                [(len(targets) - index) ** 2 for index in range(len(targets))],
                dtype=np.float64,
            )
            target_weights /= target_weights.sum()
            target = targets[
                int(self.edit_rng.choice(len(targets), p=target_weights))
            ]
            transferred = self._apply_typed_fragment_edit(target, donor, attempts)
            uses[selected_row["key"]] += 1
            if transferred is None:
                continue
            seed_smiles, actual_edit = transferred
            if seed_smiles in generated:
                continue
            generated.add(seed_smiles)
            output.append(
                RepairSpec(
                    seed_smiles,
                    "typed_edit_transfer",
                    0.42 + 0.18 * self.rng.random(),
                    False,
                    (target.smiles,),
                    "typed_fragment_transfer+fragment_remask",
                    (actual_edit,),
                    (actual_edit.to_fragment,),
                )
            )
        jlog(
            {
                "event": "typed_fragment_edit_transfer",
                "round": self.round + 1,
                "archive_keys": len(self.typed_edit_evidence),
                "eligible_keys": len(posterior_rows),
                "requested": count,
                "created": len(output),
                "attempts": attempts,
            }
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
        # The archive is allowed to add a channel only after oracle-positive
        # evidence exists.  Extra compatible seeds are generated here because
        # they still pass through the same bounded GenMol repair and fused GP
        # pool prescreen as both established channels.
        transfer_specs = self._typed_edit_transfer_specs(max(12, count // 4))

        # The first feedback batch retains the parent's equal interleaving.  As
        # soon as paired offspring evidence exists, one Bayesian-bootstrap
        # coefficient draw allocates this entire repair pass contextually.
        ranks = self.empirical_ranks()
        if not self.gain_models:
            specs: List[RepairSpec] = []
            graph_index = 0
            direct_index = 0
            transfer_quota = min(len(transfer_specs), max(2, count // 6))
            base_count = count - transfer_quota
            for index in range(base_count):
                if index % 2 == 0 and graph_index < len(graph_specs):
                    specs.append(graph_specs[graph_index])
                    graph_index += 1
                elif direct_index < len(direct_specs):
                    specs.append(direct_specs[direct_index])
                    direct_index += 1
                elif graph_index < len(graph_specs):
                    specs.append(graph_specs[graph_index])
                    graph_index += 1
            specs.extend(transfer_specs[:transfer_quota])
            if transfer_quota:
                self.rng.shuffle(specs)
        else:
            model_index = int(self.posterior_rng.integers(0, len(self.gain_models)))
            candidates = graph_specs + direct_specs + transfer_specs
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
                    spec.typed_edits,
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
            # A verified edit capability must remain behaviorally testable even
            # before the whole-molecule lineage model has learned a coefficient
            # for its new source.  This share protects the edit hypothesis while
            # leaving a majority of the pass to the two confirmed generators.
            transfer_minimum = min(
                len(transfer_specs), max(2, count // 6)
            )
            transfer_rows = [
                row for row in scored if row[3].source == "typed_edit_transfer"
            ]
            for row in transfer_rows[:transfer_minimum]:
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
                candidate.typed_edits,
            )
        )

    def _diverse_batch(self, pool: Sequence[Candidate]) -> List[Candidate]:
        remaining = list(pool)
        selected: List[Candidate] = []
        selected_fps: List[Any] = []
        source_count: collections.Counter = collections.Counter()
        ranks = self.empirical_ranks()
        pool_smiles = [str(candidate.smiles) for candidate in remaining]
        lineage_active = bool(self.gain_models)
        lineage_values = np.asarray(
            [
                self._candidate_expected_improvement(candidate, ranks)
                if lineage_active else 0.0
                for candidate in remaining
            ],
            dtype=np.float64,
        )
        absolute_values = self._absolute_gp_expected_improvement(pool_smiles)
        absolute_active = absolute_values is not None
        acquisition_active = lineage_active or absolute_active

        lineage_quantiles = (
            self._acquisition_quantiles(lineage_values)
            if lineage_active else np.zeros(len(remaining), dtype=np.float64)
        )
        absolute_quantiles = (
            self._acquisition_quantiles(absolute_values)
            if absolute_values is not None
            else np.zeros(len(remaining), dtype=np.float64)
        )
        if absolute_active and lineage_active:
            fused_values = (
                ABSOLUTE_EI_FUSION_WEIGHT * absolute_quantiles
                + (1.0 - ABSOLUTE_EI_FUSION_WEIGHT) * lineage_quantiles
            )
        elif absolute_active:
            fused_values = absolute_quantiles
        elif lineage_active:
            fused_values = lineage_quantiles
        else:
            fused_values = np.zeros(len(remaining), dtype=np.float64)
        lineage_ei = {
            smiles: float(value) for smiles, value in zip(pool_smiles, lineage_values)
        }
        absolute_ei = {
            smiles: float(value)
            for smiles, value in zip(
                pool_smiles,
                absolute_values
                if absolute_values is not None
                else np.zeros(len(pool_smiles), dtype=np.float64),
            )
        }
        fused_acquisition = {
            smiles: float(value) for smiles, value in zip(pool_smiles, fused_values)
        }
        primary_sources = {
            candidate.source for candidate in remaining
            if candidate.source in (
                "graph_ga_repair",
                "direct_diffusion",
                "typed_edit_transfer",
            )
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
                        max(1e-12, fused_acquisition.get(str(candidate.smiles), 0.0))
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
        if lineage_active:
            pool_values = list(lineage_ei.values())
            selected_values = [
                lineage_ei.get(str(candidate.smiles), 0.0) for candidate in selected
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
        if absolute_active and absolute_values is not None:
            selected_absolute = [
                absolute_ei.get(str(candidate.smiles), 0.0) for candidate in selected
            ]
            selected_fused = [
                fused_acquisition.get(str(candidate.smiles), 0.0)
                for candidate in selected
            ]
            jlog(
                {
                    "event": "multifingerprint_gp_fusion",
                    "round": self.round + 1,
                    "records": len(self.observations),
                    "models": sorted(self.gp_models),
                    "weights": {
                        kind: round(value, 6)
                        for kind, value in sorted(self.gp_last_weights.items())
                    },
                    "absolute_ei_min": round(float(absolute_values.min()), 10),
                    "absolute_ei_max": round(float(absolute_values.max()), 10),
                    "selected_absolute_ei_mean": round(
                        float(np.mean(selected_absolute)), 10
                    ) if selected_absolute else 0.0,
                    "selected_fused_quantile_mean": round(
                        float(np.mean(selected_fused)), 6
                    ) if selected_fused else 0.0,
                    "lineage_active": bool(lineage_active),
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
                "typed_edit_evidence": self.edit_archive_updates,
                "typed_edit_keys": len(self.typed_edit_evidence),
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
                rows: List[np.ndarray] = []
                row_weights: List[float] = []
                for offset, index in enumerate(indices):
                    observation = observations[int(index)]
                    stable = int(hashlib.md5((observation.smiles + str(step) + str(offset)).encode()).hexdigest()[:8], 16)
                    encoding = encode_molecule(observation.smiles, self.vocab, random.Random(self.seed + stable))
                    if encoding is None or not any(
                        value >= FIRST_FRAGMENT_ID for value in encoding.ids
                    ):
                        continue
                    rows.append(pack_encoding(encoding))
                    row_weights.append(weights_by_smiles[observation.smiles])
                    source_rows[observation.source] += 1
                if not rows:
                    break
                anchor_count = min(ANCHOR_ROWS, len(self.anchors))
                anchor_indices = self.np_rng.integers(0, len(self.anchors), size=anchor_count)
                anchor_rows = self.anchors[anchor_indices]
                packed = torch.zeros(
                    (len(rows) + anchor_count, PACK_WIDTH), dtype=torch.long
                )
                packed[: len(rows)] = torch.from_numpy(np.stack(rows).astype(np.int64))
                packed[len(rows) :] = anchor_rows
                normalized = np.asarray(row_weights, dtype=np.float32)
                normalized /= max(1e-6, float(normalized.mean()))
                sample_weights = torch.tensor(
                    list(normalized) + [0.45] * anchor_count, dtype=torch.float32, device=self.dev
                )
                packed = packed.to(self.dev)
                clean, signatures, edge_types = unpack_graph_tensor(packed)
                valid = clean != PAD_ID
                noisy, masked, probability = corrupt_batch(torch, clean, valid)
                with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    logits, _view_embedding = self.model(
                        noisy, signatures, edge_types, probability, valid
                    )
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
        labeled: List[Tuple[str, float]] = []
        for entry in accepted:
            smiles = entry.get("canonical_smiles") or entry.get("smiles", "")
            canonical = canonicalize(smiles)
            if canonical is None:
                continue
            labeled.append((canonical, float(entry["score"])))

        # The models used to choose this batch are still frozen here, so their
        # predictive likelihood is out-of-sample evidence about fingerprint
        # competence rather than an in-sample fit statistic.
        self._update_absolute_gp_likelihood(labeled)
        new_lineage_records: List[LineageRecord] = []
        for canonical, score in labeled:
            was_known = canonical in self.by_smiles
            source = self.emitted_source.get(canonical, "feedback")
            self.add_observation(canonical, score, source)
            lineage = self.emitted_lineage.get(canonical)
            if not was_known and lineage is not None:
                parents = tuple(
                    value for value in lineage.parents if value in self.by_smiles
                )
                if parents:
                    record = LineageRecord(
                        canonical,
                        lineage.source,
                        lineage.seed_smiles,
                        parents,
                        lineage.edit,
                        lineage.strength,
                        lineage.all_fragments,
                        lineage.typed_edits,
                    )
                    self.lineage_records.append(record)
                    new_lineage_records.append(record)
        self._update_typed_edit_archive(new_lineage_records)
        current_best = max((row.score for row in self.observations), default=previous_best)
        self.stagnation = self.stagnation + 1 if current_best <= previous_best else 0
        self.last_best = current_best
        self.round += 1
        self._fit_gain_posterior()
        self._fit_absolute_gp_models()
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
    parser = argparse.ArgumentParser(
        description="attachment-typed whole-fragment graph diffusion and Graph-GA optimizer"
    )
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
