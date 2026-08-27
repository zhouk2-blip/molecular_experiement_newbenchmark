#!/usr/bin/env python3
"""Refinement-based black-box molecular optimization with a uniform-source
discrete flow-matching generator over BRICS-fragmented SMILES.

Method (InVirtuoGen family, arXiv:2509.26405 / github.com/invirtuolabs/InVirtuoGen_results):

* Representation .... a molecule is broken on up to ``MAX_FRAGS - 1`` BRICS
  bonds and becomes a small graph whose nodes are complete BRICS motifs.  Every
  dummy endpoint retains its BRICS environment and every directed edge records
  both endpoint types.  A state transition may replace one whole motif only by
  another motif with the identical attachment-port multiset, so attachment
  syntax cannot change independently of chemistry.  Two independently
  fragmented views of each corpus molecule are aligned during pretraining.
* Generator ......... a typed-edge graph denoiser trained unsupervised in
  ``prepare`` as a *uniform-source* discrete flow: each ``x_0`` node is uniform
  over its port-compatible whole-motif class (NOT an absorbing mask), the path is
  ``p_t(x^i | x_0, x_1) = (1 - t) d_{x_0} + t d_{x_1}``, and the loss supervises
  the ``x_1`` prediction at *every* known motif node with the reference weighting
  ``1 / (1 - t^2)``.  Consequently every already-placed motif stays revisable at
  sampling time -- the model refines complete motifs rather than characters.
* Sampler ........... the discrete-flow update of the reference implementation,
  ``p(x_{t+h}^i) = d_{x_t^i} + h / (1 - t) * (p_{1|t}(. | x_t) - d_{x_t^i})``,
  applied to *all* positions simultaneously with Gumbel noise damped by
  ``(1 - t)``.  ``ETA = 1`` keeps the sampling trajectory on the training path
  so a partially re-noised elite is a genuine ``x_t`` of that elite, and every
  unclamped motif node is re-refined at every step.
* Proposal .......... each candidate is produced by partially RE-NOISING an
  already-scored elite back to flow time ``t`` and then re-refining ALL token
  positions simultaneously.  ``t`` is the continuous, scale-free
  exploration-radius dial (small ``t`` -> de novo, large ``t`` -> tight analog);
  it replaces every absolute score threshold.  A second proposal channel is
  TOPOLOGY-AWARE core-constrained conditioning: the clamp is a *connected*
  subgraph of the labeled top scorers -- the maximum common substructure of the
  distinguished elites when at least two of them exist, otherwise a random
  connected block of the single distinguished molecule's BRICS fragment graph --
  and the donor is re-fragmented so that NO bond internal to that core is ever
  broken, so the whole core (including the small connector fragments that a
  size-filtered fragment selection would discard) is clamped as one unit while
  the decorations around it are partially re-noised and re-refined.  Each such
  candidate is verified against the core substructure derived from the same
  labeled observations before it enters the batch, and candidates that lost the
  core are deferred rather than discarded.  A third channel draws graph
  topologies from the unlabeled prior but uniformly initializes every motif
  state, so it constructs molecules rather than reranking corpus rows.
* Feedback .......... after every accepted batch the flow denoiser is fine-tuned
  with scale-free quantile-rank advantages (no raw score magnitude, no absolute
  epsilon) plus an unlabeled-corpus anchor term that keeps the generator on the
  graph prior.  A tie-fraction guard zeroes the advantage of every label
  that is bit-identical to the modal label of a tie-saturated batch and, when
  the history carries no above-modal molecule at all, reverts sampling to
  the uniform-source prior.
* Acquisition ....... every accepted batch also updates predictive-likelihood
  weights over complementary Tanimoto-kernel Gaussian processes (ECFP, FCFP,
  path, atom-pair, torsion, and MACCS views).  The next round decodes a broad
  pool from the same de novo flow channels, computes uncertainty-aware expected
  improvement under the weighted ensemble, and greedily local-penalizes similar
  choices before selecting the ten molecules that consume oracle calls.  Thus
  the flow remains the proposal generator while score feedback directly decides
  which of its generated molecules are evaluated.
* Fallback .......... if the flow cannot fill a batch, the bounded fallback is
  prior sampling from the same flow at a raised temperature; the last resort is
  attachment-typed recombination of fragments taken from the scored molecules,
  which stays inside the same fragment representation and never reranks corpus
  rows.

Generation accounting: ``raw_generated`` counts every candidate that entered the
local validation funnel and equals ``local_invalid + within_batch_duplicate +
previously_seen + prescreened_out + emitted`` exactly.  Valid candidates not
selected by the GP acquisition are ``prescreened_out``.  Sequences produced by
a sampling pass after the pool was full, and core-losing constrained candidates
that the pool never needed, never enter the funnel and are ``screened_out``, with
``total_generated = raw_generated + screened_out``; the per-batch ``core_specs``
/ ``core_kept`` / ``core_rejected`` / ``core_deferred_used`` fields keep the
constrained channel's conversion rate directly readable.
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

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, BRICS, MACCSkeys, rdFMCS, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------

PAD_ID = 0
UNK_ID = 1
SEP = "<sep>"
MAX_FRAGS = 6
BLOCK = 128
MAX_LABELS = 6
MAX_HEAVY = 80
SPECIAL_FRAGMENTS = ("<pad>", "<unk>")
FIRST_FRAGMENT_ID = len(SPECIAL_FRAGMENTS)
PORT_TYPES = (
    "1", "2", "3", "4", "5", "6", "7", "7a", "7b", "8", "9", "10", "11",
    "12", "13", "14", "15", "16",
)
PORT_TO_CODE = {value: index + 1 for index, value in enumerate(PORT_TYPES)}
PORT_CARDINALITY = len(PORT_TYPES)
PORT_STRIDE = 64
BOND_TYPES = (
    Chem.BondType.SINGLE, Chem.BondType.DOUBLE,
    Chem.BondType.TRIPLE, Chem.BondType.AROMATIC,
)
BOND_TO_CODE = {value: index for index, value in enumerate(BOND_TYPES)}
PORT_SLOT_CARDINALITY = MAX_FRAGS
EDGE_TYPE_SIZE = 1 + (len(BOND_TYPES) * PORT_CARDINALITY
                      * PORT_CARDINALITY * PORT_SLOT_CARDINALITY)
EDGE_MATRIX_WIDTH = MAX_FRAGS * MAX_FRAGS
EDGE_RECORD_WIDTH = 4 * (MAX_FRAGS - 1)
PACK_WIDTH = 2 * MAX_FRAGS + EDGE_MATRIX_WIDTH + EDGE_RECORD_WIDTH
BATCH_SIZE = 10                 # fixed by the protocol
ELITE_K = 48
N_AUG = 4                       # cached fragmentations per observed molecule
ETA = 1.0                       # path-consistent discrete-flow update
SIM_CAP = 0.95                  # in-batch near-duplicate cap (Morgan-2, 1024 bit)
CORE_SIM_CAP = 0.97             # slightly looser cap for core-sharing variants
MCS_TOP = 6                     # elites entering the common-substructure search
MCS_THRESHOLD = 0.8             # fraction of those elites the core must cover
MCS_TIMEOUT = 2                 # seconds, per round (result cached)
MCS_MIN_ATOMS = 3
CORE_FRAC_LO = 0.40             # connected-block clamp: heavy-atom fraction held
CORE_FRAC_HI = 0.85
CORE_MAX_FRAC = 0.85            # never clamp (almost) the whole donor
MAX_DEFERRED = 64
MAX_PRIMARY_PASSES = 6
MAX_FALLBACK_PASSES = 4
MAX_RECOMBINATIONS = 400
PRESCREEN_POOL = 64             # broad flow pool ranked before ten oracle calls
GP_NOISE = 0.10                 # observation variance in standardized-score space
GP_JITTER = 1e-6
GP_FINGERPRINTS = ("ecfp", "fcfp", "rdk", "atom_pair", "torsion", "maccs")
TOKEN_RE = re.compile(r"(\[[^\]]+\]|Br|Cl|Si|Se|se|As|@@|%\d{2}|.)")
DUMMY_RE = re.compile(r"\[(\d+)\*\]")
LAST_RESORT_TAILS = ("O", "N", "OC", "C(=O)O", "C(=O)N", "OCC", "S", "F",
                     "c1ccccc1", "C1CCCCC1", "c1ccncc1", "C#N")
FALLBACK_SOURCES = ("fallback", "recombination", "last_resort", "repeat")


def log(msg: str) -> None:
    sys.stderr.write(msg + "\n")
    sys.stderr.flush()


def jlog(payload: Dict[str, Any]) -> None:
    sys.stderr.write(json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n")
    sys.stderr.flush()


def canonicalize(smiles: str) -> Optional[str]:
    """Candidate-side sanitization and canonicalization."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or len(Chem.GetMolFrags(mol)) != 1:
            return None
        heavy = mol.GetNumHeavyAtoms()
        if heavy < 3 or heavy > MAX_HEAVY:
            return None
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# fragment codec  (adapted from in_virtuo_gen/utils/fragments.py)
# ---------------------------------------------------------------------------


def _break_bonds(mol, bonds):
    """Break the given bonds, tagging both ends with a shared isotope label."""
    em = Chem.RWMol(mol)
    label = 1
    for spec in bonds:
        ia, ib = spec[0]
        bond = mol.GetBondBetweenAtoms(ia, ib)
        if bond is None:
            continue
        btype = bond.GetBondType()
        em.RemoveBond(ia, ib)
        for idx in (ia, ib):
            atom = Chem.Atom(0)
            atom.SetIsotope(label)
            atom.SetNoImplicit(True)
            new = em.AddAtom(atom)
            em.AddBond(idx, new, btype)
        label += 1
    res = em.GetMol()
    Chem.SanitizeMol(res)
    return res


def fragment_smiles(smiles: str, rng: random.Random) -> Optional[List[Tuple[str, int, int]]]:
    """Return canonically ordered ``(fragment_smiles, n_heavy, n_dummy)`` tuples."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        bonds = list(BRICS.FindBRICSBonds(mol))
        if bonds:
            rng.shuffle(bonds)
            res = _break_bonds(mol, bonds[: MAX_FRAGS - 1])
        else:
            res = mol
        pieces = Chem.GetMolFrags(res, asMols=True, sanitizeFrags=True)
        if not pieces or len(pieces) > MAX_FRAGS:
            return None
        raw = []
        for piece in pieces:
            smi = Chem.MolToSmiles(piece, isomericSmiles=True)
            n_dummy = sum(1 for a in piece.GetAtoms() if a.GetAtomicNum() == 0)
            raw.append((smi, piece.GetNumAtoms() - n_dummy, n_dummy))
    except Exception:
        return None
    return _canonical_order(raw)


def _canonical_order(raw: List[Tuple[str, int, int]]) -> List[Tuple[str, int, int]]:
    """Deterministic fragment order + attachment relabelling in appearance order."""
    return _relabel_sequence(sorted(raw, key=lambda item: (-item[1], -item[2], item[0])))


def _relabel_sequence(ordered: List[Tuple[str, int, int]]) -> List[Tuple[str, int, int]]:
    """Renumber attachment labels of an already ordered fragment list."""
    mapping: Dict[int, int] = {}
    out = []
    for smi, n_atoms, n_dummy in ordered:
        for match in DUMMY_RE.finditer(smi):
            key = int(match.group(1))
            if key not in mapping:
                mapping[key] = len(mapping) + 1
        relabelled = DUMMY_RE.sub(lambda m: "[%d*]" % mapping[int(m.group(1))], smi)
        out.append((relabelled, n_atoms, n_dummy))
    if mapping and max(mapping.values()) > MAX_LABELS:
        return []
    return out


def brics_bonds(mol) -> List[Any]:
    try:
        return list(BRICS.FindBRICSBonds(mol))
    except Exception:
        return []


def brics_blocks(mol, bonds: Optional[List[Any]] = None, max_bonds: int = 10):
    """BRICS fragment graph of ``mol``: (atom groups, adjacency, heavy sizes).

    Atom indices refer to the *original* molecule, so a set of blocks maps back
    to a connected atom set that can be protected from fragmentation.
    """
    bonds = brics_bonds(mol) if bonds is None else bonds
    if not bonds:
        return None
    bonds = bonds[:max_bonds]
    try:
        res = _break_bonds(mol, bonds)
        groups = Chem.GetMolFrags(res)
    except Exception:
        return None
    n_orig = mol.GetNumAtoms()
    owner: Dict[int, int] = {}
    atoms: List[set] = []
    for pos, group in enumerate(groups):
        own = {a for a in group if a < n_orig}
        atoms.append(own)
        for a in own:
            owner[a] = pos
    adj: Dict[int, set] = {}
    for spec in bonds:
        ia, ib = spec[0]
        pa, pb = owner.get(ia), owner.get(ib)
        if pa is None or pb is None or pa == pb:
            continue
        adj.setdefault(pa, set()).add(pb)
        adj.setdefault(pb, set()).add(pa)
    sizes = [len(own) for own in atoms]
    if len(atoms) < 2:
        return None
    return atoms, adj, sizes


def block_core_atoms(mol, rng: random.Random, graph=None) -> Optional[set]:
    """A random CONNECTED block of the BRICS fragment graph, as an atom set.

    Used when the labeled history distinguishes only one molecule: a contiguous
    part of that molecule (which necessarily keeps its connector bonds and their
    attachment-typed neighbours together) is held while the remainder is
    re-refined.  Different draws hold different blocks, so the constrained
    proposals of one batch stay structurally spread.
    """
    graph = brics_blocks(mol) if graph is None else graph
    if graph is None:
        return None
    atoms, adj, sizes = graph
    total = float(sum(sizes)) or 1.0
    target = (CORE_FRAC_LO + (CORE_FRAC_HI - CORE_FRAC_LO) * rng.random()) * total
    start = rng.randrange(len(atoms))
    chosen = {start}
    covered = float(sizes[start])
    frontier = [n for n in adj.get(start, ())]
    while covered < target and frontier and len(chosen) < len(atoms) - 1:
        rng.shuffle(frontier)
        nxt = frontier.pop()
        if nxt in chosen:
            continue
        chosen.add(nxt)
        covered += sizes[nxt]
        frontier.extend(n for n in adj.get(nxt, ()) if n not in chosen)
    if len(chosen) >= len(atoms):
        return None
    core: set = set()
    for pos in chosen:
        core |= atoms[pos]
    if not core or len(core) > CORE_MAX_FRAC * mol.GetNumAtoms():
        return None
    return core


def fragment_with_core(mol, core_atoms: set, rng: random.Random,
                       bonds: Optional[List[Any]] = None
                       ) -> Optional[Tuple[str, List[str]]]:
    """Fragment ``mol`` while never breaking a bond internal to ``core_atoms``.

    Boundary bonds (exactly one end in the core) are broken first, so the whole
    connected core survives as a single fragment.  Returns
    ``(core_fragment, other_fragments)`` with paired isotope labels, the core
    first, or ``None`` when the core cannot be isolated.
    """
    core = set(core_atoms)
    if not core:
        return None
    bonds = brics_bonds(mol) if bonds is None else bonds
    if not bonds:
        return None
    boundary: List[Any] = []
    outside: List[Any] = []
    for spec in bonds:
        ia, ib = spec[0]
        in_a, in_b = ia in core, ib in core
        if in_a and in_b:
            continue                     # would sever the core -- never broken
        (boundary if (in_a or in_b) else outside).append(spec)
    if not boundary:
        return None
    rng.shuffle(boundary)
    rng.shuffle(outside)
    chosen = (boundary + outside)[: MAX_FRAGS - 1]
    try:
        res = _break_bonds(mol, chosen)
        groups = Chem.GetMolFrags(res)
        pieces = Chem.GetMolFrags(res, asMols=True, sanitizeFrags=True)
    except Exception:
        return None
    if not pieces or len(pieces) < 2 or len(pieces) > MAX_FRAGS:
        return None
    n_orig = mol.GetNumAtoms()
    core_item: Optional[Tuple[str, int, int]] = None
    others: List[Tuple[str, int, int]] = []
    try:
        for group, piece in zip(groups, pieces):
            smi = Chem.MolToSmiles(piece, isomericSmiles=True)
            n_dummy = sum(1 for a in piece.GetAtoms() if a.GetAtomicNum() == 0)
            item = (smi, piece.GetNumAtoms() - n_dummy, n_dummy)
            own = {a for a in group if a < n_orig}
            if core <= own:
                core_item = item
            else:
                others.append(item)
    except Exception:
        return None
    if core_item is None or not others:
        return None
    ordered = _relabel_sequence(
        [core_item] + sorted(others, key=lambda it: (-it[1], -it[2], it[0]))
    )
    if not ordered:
        return None
    return ordered[0][0], [item[0] for item in ordered[1:]]


def core_query(mol, core_atoms: set):
    """Query molecule for the exact clamped topology, derived from observations."""
    try:
        smarts = Chem.MolFragmentToSmarts(mol, atomsToUse=sorted(core_atoms))
    except Exception:
        return None
    if not smarts:
        return None
    try:
        return Chem.MolFromSmarts(smarts)
    except Exception:
        return None


def bridge_fragments(frags: Sequence[str]) -> Optional[str]:
    """Reconnect isotope-labelled fragments into one molecule."""
    if not frags:
        return None
    if len(frags) == 1:
        if DUMMY_RE.search(frags[0]):
            return None
        mol = Chem.MolFromSmiles(frags[0])
        if mol is None:
            return None
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    mol = Chem.MolFromSmiles(".".join(frags))
    if mol is None:
        return None
    labels: Dict[int, List[int]] = {}
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 0:
            iso = atom.GetIsotope()
            if iso <= 0:
                return None
            labels.setdefault(iso, []).append(atom.GetIdx())
    if not labels or any(len(v) != 2 for v in labels.values()):
        return None
    connections = []
    for a1, a2 in labels.values():
        n1 = [(n.GetIdx(), mol.GetBondBetweenAtoms(a1, n.GetIdx()).GetBondType())
              for n in mol.GetAtomWithIdx(a1).GetNeighbors() if n.GetAtomicNum() != 0]
        n2 = [(n.GetIdx(), mol.GetBondBetweenAtoms(a2, n.GetIdx()).GetBondType())
              for n in mol.GetAtomWithIdx(a2).GetNeighbors() if n.GetAtomicNum() != 0]
        if not n1 or not n2:
            return None
        connections.append((n1[0][0], n2[0][0], n1[0][1]))
    em = Chem.RWMol(mol)
    for a1, a2, btype in connections:
        if a1 == a2 or em.GetBondBetweenAtoms(a1, a2) is not None:
            return None
        em.AddBond(a1, a2, order=btype)
    for idx in sorted([i for pair in labels.values() for i in pair], reverse=True):
        em.RemoveAtom(idx)
    out = em.GetMol()
    try:
        Chem.SanitizeMol(out)
    except Exception:
        return None
    if len(Chem.GetMolFrags(out)) != 1:
        return None
    try:
        smi = Chem.MolToSmiles(out, canonical=True, isomericSmiles=True)
    except Exception:
        return None
    check = Chem.MolFromSmiles(smi)
    if check is None or check.GetNumHeavyAtoms() < 3:
        return None
    return Chem.MolToSmiles(check, canonical=True, isomericSmiles=True)


def strip_labels(frag: str) -> Optional[str]:
    """Canonical label-free identity of a fragment (attachment points -> ``*``)."""
    generic = DUMMY_RE.sub("[*]", frag)
    mol = Chem.MolFromSmiles(generic)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def relabel_generic(frag: str, start: int) -> Tuple[str, int]:
    """Assign sequential attachment labels to a ``*``-form fragment."""
    counter = [start]

    def repl(_match):
        value = counter[0]
        counter[0] += 1
        return "[%d*]" % value

    return re.sub(r"\[\*\]|\*", repl, frag), counter[0]


def label_dummies(generic: str, labels: Sequence[int]) -> Optional[str]:
    """Stamp explicit attachment labels onto a ``*``-form fragment."""
    parts = generic.replace("[*]", "*").split("*")
    if len(parts) - 1 != len(labels):
        return None
    out = parts[0]
    for label, part in zip(labels, parts[1:]):
        out += "[%d*]" % label + part
    return out


def recombine_fragments(pool1: Sequence[str], pool2: Sequence[str],
                        rng: random.Random) -> Optional[str]:
    """Attachment-typed recombination of two/three observed generic fragments."""
    if not pool1:
        return None
    if pool2 and len(pool1) >= 2 and rng.random() < 0.5:
        pieces = [label_dummies(rng.choice(pool1), [1]),
                  label_dummies(rng.choice(pool2), [1, 2]),
                  label_dummies(rng.choice(pool1), [2])]
    else:
        pieces = [label_dummies(rng.choice(pool1), [1]),
                  label_dummies(rng.choice(pool1), [1])]
    if any(piece is None for piece in pieces):
        return None
    return bridge_fragments(pieces)


# ---------------------------------------------------------------------------
# attachment-typed whole-BRICS-fragment graph states
# ---------------------------------------------------------------------------


def _break_typed_bonds(mol, bonds: Sequence[Any]):
    """Break selected BRICS bonds while retaining edge and endpoint types."""
    editable = Chem.RWMol(mol)
    bond_types: Dict[int, Any] = {}
    for edge_id, specification in enumerate(bonds, start=1):
        (ia, ib), (left_type, right_type) = specification
        if left_type not in PORT_TO_CODE or right_type not in PORT_TO_CODE:
            return None, {}
        bond = mol.GetBondBetweenAtoms(int(ia), int(ib))
        if bond is None:
            return None, {}
        bond_type = bond.GetBondType()
        bond_types[edge_id] = bond_type
        editable.RemoveBond(int(ia), int(ib))
        for atom_index, port_type in ((int(ia), left_type), (int(ib), right_type)):
            dummy = Chem.Atom(0)
            dummy.SetIsotope(edge_id * PORT_STRIDE + PORT_TO_CODE[port_type])
            dummy.SetNoImplicit(True)
            new_index = editable.AddAtom(dummy)
            editable.AddBond(atom_index, new_index, bond_type)
    result = editable.GetMol()
    Chem.SanitizeMol(result)
    return result, bond_types


@dataclass
class FragmentGraph:
    fragments: List[str]
    port_edges: List[List[Tuple[int, int]]]
    bond_types: Dict[int, Any]
    atom_groups: List[set]
    protected_nodes: List[int]


def fragment_graph(smiles: str, rng: random.Random,
                   core_atoms: Optional[set] = None) -> Optional[FragmentGraph]:
    """One stochastic graph view whose nodes are intact typed BRICS motifs.

    If ``core_atoms`` is supplied, no bond internal to that connected core is
    cut.  At least one boundary bond is cut, making the core part of exactly one
    clampable motif node.
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or len(Chem.GetMolFrags(mol)) != 1:
            return None
        typed = [
            value for value in BRICS.FindBRICSBonds(mol)
            if value[1][0] in PORT_TO_CODE and value[1][1] in PORT_TO_CODE
        ]
        core = set(core_atoms or ())
        if not typed:
            text = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
            return FragmentGraph(
                [text], [[]], {}, [set(range(mol.GetNumAtoms()))], [0] if core else []
            )

        limit = min(len(typed), MAX_FRAGS - 1)
        if core:
            boundary: List[Any] = []
            outside: List[Any] = []
            for specification in typed:
                ia, ib = specification[0]
                in_a, in_b = int(ia) in core, int(ib) in core
                if in_a and in_b:
                    continue
                (boundary if in_a or in_b else outside).append(specification)
            if not boundary:
                return None
            rng.shuffle(boundary)
            rng.shuffle(outside)
            selected = boundary[:limit]
            room = limit - len(selected)
            if room > 0 and outside:
                n_extra = rng.randint(0, min(room, len(outside)))
                selected.extend(outside[:n_extra])
        else:
            rng.shuffle(typed)
            selected = typed[:rng.randint(1, limit)]
        if not selected:
            return None

        fragmented, bond_types = _break_typed_bonds(mol, selected)
        if fragmented is None:
            return None
        groups = Chem.GetMolFrags(fragmented)
        pieces = Chem.GetMolFrags(fragmented, asMols=True, sanitizeFrags=True)
        if len(pieces) < 2 or len(pieces) > MAX_FRAGS or len(groups) != len(pieces):
            return None
        original_atoms = mol.GetNumAtoms()
        fragments: List[str] = []
        ports: List[List[Tuple[int, int]]] = []
        atom_groups: List[set] = []
        for group, piece in zip(groups, pieces):
            ports_by_atom: Dict[int, Tuple[int, int]] = {}
            for atom in piece.GetAtoms():
                if atom.GetAtomicNum() != 0:
                    continue
                encoded = int(atom.GetIsotope())
                edge_id, port_code = divmod(encoded, PORT_STRIDE)
                if edge_id <= 0 or not (1 <= port_code <= PORT_CARDINALITY):
                    return None
                ports_by_atom[atom.GetIdx()] = (edge_id, port_code)
                # Motif identity includes its BRICS environment, never the
                # stochastic view-local edge number.
                atom.SetIsotope(port_code)
            if not ports_by_atom:
                return None
            ranks = list(Chem.CanonicalRankAtoms(piece, breakTies=True))
            ordered_atoms = sorted(
                ports_by_atom,
                key=lambda index: (ports_by_atom[index][1], ranks[index], index),
            )
            fragments.append(Chem.MolToSmiles(
                piece, canonical=True, isomericSmiles=True
            ))
            ports.append([ports_by_atom[index] for index in ordered_atoms])
            atom_groups.append({int(index) for index in group if index < original_atoms})
        endpoints: Dict[int, List[int]] = collections.defaultdict(list)
        for node, values in enumerate(ports):
            for edge_id, _port_code in values:
                endpoints[edge_id].append(node)
        if any(len(values) != 2 for values in endpoints.values()):
            return None
        protected = [
            node for node, atoms in enumerate(atom_groups) if core and core <= atoms
        ]
        if core and len(protected) != 1:
            return None
        return FragmentGraph(fragments, ports, bond_types, atom_groups, protected)
    except Exception:
        return None


def fragment_signature(fragment: str) -> Optional[Tuple[int, ...]]:
    """Sorted attachment environment multiset for a complete motif."""
    try:
        mol = Chem.MolFromSmiles(fragment)
        if mol is None:
            return None
        values = sorted(
            int(atom.GetIsotope()) for atom in mol.GetAtoms()
            if atom.GetAtomicNum() == 0
        )
        if any(value < 1 or value > PORT_CARDINALITY for value in values):
            return None
        return tuple(values)
    except Exception:
        return None


def signature_key(signature: Sequence[int]) -> str:
    return ",".join(str(int(value)) for value in signature)


def parse_signature(value: str) -> Tuple[int, ...]:
    if not value:
        return ()
    return tuple(int(item) for item in value.split(","))


def directed_edge_type(own_port: int, other_port: int, bond_type,
                       own_slot: int) -> int:
    bond_code = BOND_TO_CODE.get(bond_type)
    if bond_code is None:
        raise ValueError("unsupported BRICS bond order")
    if not (0 <= int(own_slot) < PORT_SLOT_CARDINALITY):
        raise ValueError("attachment slot exceeds graph bound")
    pair = (int(own_port) - 1) * PORT_CARDINALITY + int(other_port) - 1
    return 1 + ((bond_code * PORT_CARDINALITY * PORT_CARDINALITY + pair)
                * PORT_SLOT_CARDINALITY + int(own_slot))


def edge_ports(value: int) -> Tuple[int, int, Any, int]:
    raw = int(value) - 1
    raw, own_slot = divmod(raw, PORT_SLOT_CARDINALITY)
    width = PORT_CARDINALITY * PORT_CARDINALITY
    bond_code, pair = divmod(raw, width)
    return (pair // PORT_CARDINALITY + 1,
            pair % PORT_CARDINALITY + 1,
            BOND_TYPES[bond_code], own_slot)


class MotifVocab:
    """Whole-fragment state alphabet grouped into contiguous port classes."""

    def __init__(self, tokens: Sequence[str], signatures: Sequence[str]):
        self.itos = list(tokens)
        self.stoi = {token: index for index, token in enumerate(self.itos)}
        if tuple(self.itos[:FIRST_FRAGMENT_ID]) != SPECIAL_FRAGMENTS:
            raise ValueError("invalid whole-fragment vocabulary prefix")
        self.size = len(self.itos)
        self.signature_itos = list(signatures)
        if not self.signature_itos or self.signature_itos[0] != "<unk_signature>":
            raise ValueError("invalid signature vocabulary")
        self.signature_stoi = {
            value: index for index, value in enumerate(self.signature_itos)
        }
        self.by_signature: Dict[Tuple[int, ...], List[int]] = collections.defaultdict(list)
        self.id_signature: Dict[int, Tuple[int, ...]] = {}
        for index, fragment in enumerate(
            self.itos[FIRST_FRAGMENT_ID:], start=FIRST_FRAGMENT_ID
        ):
            signature = fragment_signature(fragment)
            if signature is None:
                raise ValueError("motif lacks a valid attachment signature")
            self.id_signature[index] = signature
            self.by_signature[signature].append(index)
        self.signature_low = np.full(len(self.signature_itos), UNK_ID, dtype=np.int64)
        self.signature_high = np.full(len(self.signature_itos), UNK_ID + 1, dtype=np.int64)
        for signature, ids in self.by_signature.items():
            signature_id = self.signature_id(signature)
            if signature_id <= 0:
                continue
            if ids != list(range(ids[0], ids[-1] + 1)):
                raise ValueError("motifs of one signature must be contiguous")
            self.signature_low[signature_id] = ids[0]
            self.signature_high[signature_id] = ids[-1] + 1

    def signature_id(self, signature: Sequence[int]) -> int:
        return int(self.signature_stoi.get(signature_key(signature), 0))


@dataclass
class GraphEncoding:
    graph: FragmentGraph
    ids: List[int]
    signature_ids: List[int]
    signatures: List[Tuple[int, ...]]
    edge_types: np.ndarray


def encode_graph(smiles: str, vocab: MotifVocab, rng: random.Random,
                 core_atoms: Optional[set] = None) -> Optional[GraphEncoding]:
    graph = fragment_graph(smiles, rng, core_atoms=core_atoms)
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
    edge_slots: Dict[Tuple[int, int], int] = {}
    for node, values in enumerate(graph.port_edges):
        counters: Dict[int, int] = collections.defaultdict(int)
        for edge_id, port_code in values:
            endpoints[edge_id].append((node, port_code))
            edge_slots[(node, edge_id)] = counters[port_code]
            counters[port_code] += 1
    for edge_id, values in endpoints.items():
        if len(values) != 2:
            return None
        (first, first_port), (second, second_port) = values
        bond_type = graph.bond_types[edge_id]
        edge_types[first, second] = directed_edge_type(
            first_port, second_port, bond_type, edge_slots[(first, edge_id)]
        )
        edge_types[second, first] = directed_edge_type(
            second_port, first_port, bond_type, edge_slots[(second, edge_id)]
        )
    return GraphEncoding(graph, ids, signature_ids, signatures, edge_types)


def pack_graph(encoding: GraphEncoding) -> np.ndarray:
    packed = np.zeros(PACK_WIDTH, dtype=np.uint16)
    count = len(encoding.ids)
    packed[:count] = np.asarray(encoding.ids, dtype=np.uint16)
    packed[MAX_FRAGS:MAX_FRAGS + count] = np.asarray(
        encoding.signature_ids, dtype=np.uint16
    )
    packed[2 * MAX_FRAGS:2 * MAX_FRAGS + EDGE_MATRIX_WIDTH] = np.pad(
        encoding.edge_types,
        ((0, MAX_FRAGS - count), (0, MAX_FRAGS - count)),
    ).reshape(-1)
    endpoints: Dict[int, List[Tuple[int, int, int]]] = collections.defaultdict(list)
    for node, values in enumerate(encoding.graph.port_edges):
        counters: Dict[int, int] = collections.defaultdict(int)
        for edge_id, port_code in values:
            endpoints[edge_id].append((node, port_code, counters[port_code]))
            counters[port_code] += 1
    offset = 2 * MAX_FRAGS + EDGE_MATRIX_WIDTH
    for position, edge_id in enumerate(sorted(endpoints)):
        values = endpoints[edge_id]
        if position >= MAX_FRAGS - 1 or len(values) != 2:
            raise ValueError("invalid bounded fragment graph")
        (first, first_port, first_slot), (second, second_port, second_slot) = values
        bond_type = encoding.graph.bond_types[edge_id]
        packed[offset + 4 * position:offset + 4 * position + 4] = (
            first + 1, second + 1,
            directed_edge_type(first_port, second_port, bond_type, first_slot),
            directed_edge_type(second_port, first_port, bond_type, second_slot),
        )
    return packed


def graph_from_packed(packed: np.ndarray,
                      vocab: MotifVocab) -> Optional[GraphEncoding]:
    """Reconstruct a corpus graph template without retaining a corpus SMILES."""
    values = np.asarray(packed, dtype=np.int64).reshape(-1)
    ids_all = values[:MAX_FRAGS]
    count = int(np.count_nonzero(ids_all))
    if count < 1 or np.any(ids_all[:count] < FIRST_FRAGMENT_ID):
        return None
    ids = [int(value) for value in ids_all[:count]]
    signature_ids = [
        int(value) for value in values[MAX_FRAGS:MAX_FRAGS + count]
    ]
    if any(value <= 0 or value >= len(vocab.signature_itos)
           for value in signature_ids):
        return None
    signatures = [parse_signature(vocab.signature_itos[value])
                  for value in signature_ids]
    if any(vocab.id_signature.get(value) != signature
           for value, signature in zip(ids, signatures)):
        return None
    matrix_end = 2 * MAX_FRAGS + EDGE_MATRIX_WIDTH
    full_edges = values[2 * MAX_FRAGS:matrix_end].reshape(MAX_FRAGS, MAX_FRAGS)
    edge_types = full_edges[:count, :count].astype(np.uint16, copy=True)
    port_edges: List[List[Tuple[int, int]]] = [[] for _ in range(count)]
    bond_types: Dict[int, Any] = {}
    edge_id = 0
    records = values[matrix_end:matrix_end + EDGE_RECORD_WIDTH].reshape(-1, 4)
    for record in records:
        if not int(record[0]):
            continue
        first, second = int(record[0]) - 1, int(record[1]) - 1
        forward, backward = int(record[2]), int(record[3])
        if not (0 <= first < count and 0 <= second < count and forward and backward):
            return None
        first_port, other, forward_bond, first_slot = edge_ports(forward)
        second_port, reverse_other, backward_bond, second_slot = edge_ports(backward)
        if (other != second_port or reverse_other != first_port
                or forward_bond != backward_bond):
            return None
        edge_id += 1
        port_edges[first].append((edge_id, first_port, first_slot))
        port_edges[second].append((edge_id, second_port, second_slot))
        bond_types[edge_id] = forward_bond
    normalized_ports: List[List[Tuple[int, int]]] = []
    for values in port_edges:
        values.sort(key=lambda item: (item[1], item[2]))
        counters: Dict[int, int] = collections.defaultdict(int)
        clean: List[Tuple[int, int]] = []
        for item_edge, port_code, slot in values:
            if slot != counters[port_code]:
                return None
            counters[port_code] += 1
            clean.append((item_edge, port_code))
        normalized_ports.append(clean)
    graph = FragmentGraph(
        [vocab.itos[value] for value in ids], normalized_ports, bond_types,
        [set() for _ in ids], [],
    )
    return GraphEncoding(graph, ids, signature_ids, signatures, edge_types)


def assemble_graph(encoding: GraphEncoding, ids: Sequence[int],
                   vocab: MotifVocab) -> Optional[str]:
    """Substitute only port-compatible whole motifs, then reconnect the graph."""
    if len(ids) != len(encoding.ids):
        return None
    fragments: List[str] = []
    for node, raw_value in enumerate(ids):
        value = int(raw_value)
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
            neighbors = [item for item in dummy.GetNeighbors()
                         if item.GetAtomicNum() != 0]
            if len(neighbors) != 1:
                return None
            endpoints[edge_id].append((
                dummy_index, neighbors[0].GetIdx(), encoding.graph.bond_types[edge_id]
            ))
        if any(len(values) != 2 for values in endpoints.values()):
            return None
        editable = Chem.RWMol(combined)
        for edge_id in sorted(endpoints):
            first, second = endpoints[edge_id]
            if first[1] == second[1] or editable.GetBondBetweenAtoms(first[1], second[1]):
                return None
            editable.AddBond(first[1], second[1], first[2])
        for dummy_index in sorted(dummy_to_edge, reverse=True):
            editable.RemoveAtom(dummy_index)
        result = editable.GetMol()
        Chem.SanitizeMol(result)
        return canonicalize(Chem.MolToSmiles(
            result, canonical=True, isomericSmiles=True
        ))
    except Exception:
        return None


# ---------------------------------------------------------------------------
# corpus preprocessing helpers (module level so that fork workers can see them)
# ---------------------------------------------------------------------------

_G: Dict[str, Any] = {}


def _worker_init(vocab_tokens: List[str], signature_tokens: List[str],
                 seed: int) -> None:
    _G["vocab"] = MotifVocab(vocab_tokens, signature_tokens)
    _G["seed"] = int(seed)


def _worker_chunk(job: Tuple[int, List[str]]) -> bytes:
    """Materialize two independent whole-fragment views of every molecule."""
    index, lines = job
    vocab: MotifVocab = _G["vocab"]
    rng = random.Random(_G["seed"] * 1000003 + index * 9176)
    rows = np.zeros((len(lines), 2, PACK_WIDTH), dtype=np.uint16)
    kept = 0
    for smiles in lines:
        if not smiles or "." in smiles:
            continue
        first = encode_graph(smiles, vocab, rng)
        second = encode_graph(smiles, vocab, rng)
        if first is None or second is None:
            continue
        if not any(value >= FIRST_FRAGMENT_ID for value in first.ids):
            continue
        if not any(value >= FIRST_FRAGMENT_ID for value in second.ids):
            continue
        rows[kept, 0] = pack_graph(first)
        rows[kept, 1] = pack_graph(second)
        kept += 1
    return rows[:kept].tobytes()


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------


def build_torch(device: str):
    import torch

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cores = os.environ.get("HACO_CPU_CORES", "1")
    try:
        torch.set_num_threads(max(1, int(cores)))
    except Exception:
        pass
    return torch


def make_model_classes(torch):
    import torch.nn as nn

    class GraphBlock(nn.Module):
        """Typed-edge message passing over the small BRICS motif graph."""

        def __init__(self, dim: int, dropout: float):
            super().__init__()
            self.self_linear = nn.Linear(dim, dim)
            self.neighbor_linear = nn.Linear(dim, dim)
            self.global_linear = nn.Linear(dim, dim)
            self.time_gate = nn.Linear(dim, 2 * dim)
            self.norm1 = nn.LayerNorm(dim)
            self.ff = nn.Sequential(
                nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(dropout),
                nn.Linear(4 * dim, dim),
            )
            self.norm2 = nn.LayerNorm(dim)
            self.dropout = nn.Dropout(dropout)

        def forward(self, hidden, edge_hidden, edge_mask, valid, time_hidden):
            weights = edge_mask.to(hidden.dtype)
            degree = weights.sum(dim=2, keepdim=True).clamp_min(1.0)
            messages = hidden[:, None, :, :] + edge_hidden
            neighbor = (messages * weights[:, :, :, None]).sum(dim=2) / degree.sqrt()
            valid_weights = valid.to(hidden.dtype)
            global_context = (hidden * valid_weights[:, :, None]).sum(dim=1, keepdim=True)
            global_context = global_context / valid_weights.sum(
                dim=1, keepdim=True
            ).clamp_min(1.0)[:, :, None]
            shift, gate = self.time_gate(time_hidden).chunk(2, dim=1)
            update = self.self_linear(hidden) + self.neighbor_linear(neighbor)
            update = update + self.global_linear(global_context) + shift[:, None, :]
            update = torch.nn.functional.silu(update) * torch.sigmoid(gate[:, None, :])
            hidden = self.norm1(hidden + self.dropout(update))
            hidden = self.norm2(hidden + self.dropout(self.ff(hidden)))
            return hidden * valid[:, :, None].to(hidden.dtype)

    class FlowNet(nn.Module):
        def __init__(self, vocab_size: int, signature_size: int, dim: int,
                     layers: int, heads: int, dropout: float = 0.05):
            super().__init__()
            del heads  # the graph is propagated explicitly through typed edges
            self.token = nn.Embedding(vocab_size, dim, padding_idx=PAD_ID)
            self.signature = nn.Embedding(signature_size, dim, padding_idx=0)
            self.edge = nn.Embedding(EDGE_TYPE_SIZE, dim, padding_idx=0)
            self.time = nn.Sequential(
                nn.Linear(1, dim), nn.SiLU(), nn.Linear(dim, dim)
            )
            self.blocks = nn.ModuleList(
                [GraphBlock(dim, dropout) for _ in range(layers)]
            )
            self.norm = nn.LayerNorm(dim)
            self.head = nn.Linear(dim, vocab_size)
            self.view_projection = nn.Sequential(
                nn.Linear(dim, dim), nn.SiLU(), nn.Linear(dim, max(64, dim // 2))
            )

        def forward(self, x, signatures, edge_types, t, valid):
            time_hidden = self.time(t.float()[:, None])
            hidden = self.token(x) + self.signature(signatures) + time_hidden[:, None, :]
            edge_hidden = self.edge(edge_types)
            edge_mask = (edge_types != 0) & valid[:, :, None] & valid[:, None, :]
            hidden = hidden * valid[:, :, None].to(hidden.dtype)
            for block in self.blocks:
                hidden = block(hidden, edge_hidden, edge_mask, valid, time_hidden)
            normalized = self.norm(hidden)
            logits = self.head(normalized)
            weights = valid.to(normalized.dtype)
            pooled = (normalized * weights[:, :, None]).sum(dim=1)
            pooled = pooled / weights.sum(dim=1, keepdim=True).clamp_min(1.0)
            return logits, self.view_projection(pooled)

    return FlowNet


def sample_path(torch, t, x0, x1):
    """Uniform-source conditional path: keep each position from the data w.p. t."""
    keep = torch.rand(x1.shape, device=x1.device) < t[:, None]
    return torch.where(keep, x1, x0), keep


def time_weight(torch, t):
    """Reference loss weighting 1 / (1 - t^2), normalized to mean one."""
    w = 1.0 / (1.0 - t * t + 0.02)
    return w / w.mean()


def uniform_source(torch, signatures, valid, low: np.ndarray, high: np.ndarray):
    """Sample uniformly inside each node's port-compatible motif class."""
    lows = torch.as_tensor(low, dtype=torch.long, device=signatures.device)[signatures]
    highs = torch.as_tensor(high, dtype=torch.long, device=signatures.device)[signatures]
    widths = (highs - lows).clamp_min(1)
    draws = lows + torch.floor(
        torch.rand(signatures.shape, device=signatures.device) * widths
    ).long()
    return torch.where(valid, draws, torch.full_like(draws, PAD_ID))


def restrict_logits(torch, logits, signatures, low: np.ndarray, high: np.ndarray):
    """Forbid every transition that changes a node's attachment signature."""
    lows = torch.as_tensor(low, dtype=torch.long, device=logits.device)[signatures]
    highs = torch.as_tensor(high, dtype=torch.long, device=logits.device)[signatures]
    states = torch.arange(logits.shape[-1], device=logits.device)
    compatible = (states >= lows[:, :, None]) & (states < highs[:, :, None])
    return logits.masked_fill(~compatible, -1.0e9)


def unpack_graph_tensor(packed):
    ids = packed[:, :MAX_FRAGS].long()
    signatures = packed[:, MAX_FRAGS:2 * MAX_FRAGS].long()
    edges = packed[:, 2 * MAX_FRAGS:2 * MAX_FRAGS + EDGE_MATRIX_WIDTH].long().reshape(
        -1, MAX_FRAGS, MAX_FRAGS
    )
    return ids, signatures, edges


# ---------------------------------------------------------------------------
# prepare
# ---------------------------------------------------------------------------


def build_vocab(corpus_path: str, seed: int, scan: int = 90000
                ) -> Tuple[List[str], List[str]]:
    """Build complete motifs grouped contiguously by attachment signature."""
    counter: collections.Counter = collections.Counter()
    rng = random.Random(seed + 31)
    seen = 0
    with open(corpus_path, "r", encoding="utf-8") as handle:
        for line in handle:
            smiles = line.strip()
            if not smiles or "." in smiles:
                continue
            graph = fragment_graph(smiles, rng)
            if graph is None:
                continue
            counter.update(graph.fragments)
            seen += 1
            if seen >= scan:
                break
    ranked: List[Tuple[str, int, Tuple[int, ...]]] = []
    for fragment, count in counter.items():
        signature = fragment_signature(fragment)
        if count >= 2 and signature is not None:
            ranked.append((fragment, int(count), signature))
    ranked.sort(key=lambda item: (-item[1], item[0]))
    ranked = ranked[:8192 - FIRST_FRAGMENT_ID]
    ranked.sort(key=lambda item: (signature_key(item[2]), -item[1], item[0]))
    tokens = list(SPECIAL_FRAGMENTS) + [item[0] for item in ranked]
    signature_values = sorted({signature_key(item[2]) for item in ranked})
    return tokens, ["<unk_signature>"] + signature_values


def run_prepare(args) -> int:
    started = time.monotonic()
    seed = int(args.seed)
    random.seed(seed)
    np.random.seed(seed)

    artifact = args.artifact_dir
    os.makedirs(artifact, exist_ok=True)
    device = args.device
    log("prepare: multiview typed whole-fragment flow device=%s corpus=%s"
        % (device, args.corpus))

    vocab_tokens, signature_tokens = build_vocab(args.corpus, seed)
    vocab = MotifVocab(vocab_tokens, signature_tokens)
    mutable = sum(len(values) >= 2 for values in vocab.by_signature.values())
    log("prepare: motifs=%d signatures=%d mutable_signatures=%d (%.1fs)"
        % (vocab.size - FIRST_FRAGMENT_ID, len(signature_tokens) - 1, mutable,
           time.monotonic() - started))

    with open(args.corpus, "r", encoding="utf-8") as handle:
        lines = [ln.strip() for ln in handle if ln.strip()]
    log("prepare: corpus rows=%d" % len(lines))

    max_rows = 520_000 if device == "cuda" else 100_000
    if len(lines) > max_rows:
        rng = random.Random(seed + 1)
        lines = rng.sample(lines, max_rows)

    cores = int(os.environ.get("HACO_CPU_CORES", "0") or 0)
    if cores <= 0:
        cores = min(8, os.cpu_count() or 1)
    workers = max(1, min(cores, 6))

    chunk = 1600
    jobs = [(i, lines[i * chunk:(i + 1) * chunk])
            for i in range((len(lines) + chunk - 1) // chunk)]
    frag_deadline = started + (520.0 if device == "cuda" else 260.0)

    blocks: List[np.ndarray] = []
    if workers > 1:
        import multiprocessing as mp

        ctx = mp.get_context("fork")
        with ctx.Pool(workers, initializer=_worker_init,
                      initargs=(vocab_tokens, signature_tokens, seed)) as pool:
            for payload in pool.imap(_worker_chunk, jobs, chunksize=2):
                arr = np.frombuffer(payload, dtype=np.uint16).reshape(
                    -1, 2, PACK_WIDTH
                )
                if arr.size:
                    blocks.append(arr.copy())
                if time.monotonic() > frag_deadline:
                    pool.terminate()
                    break
    else:
        _worker_init(vocab_tokens, signature_tokens, seed)
        for job in jobs:
            arr = np.frombuffer(_worker_chunk(job), dtype=np.uint16).reshape(
                -1, 2, PACK_WIDTH
            )
            if arr.size:
                blocks.append(arr.copy())
            if time.monotonic() > frag_deadline:
                break

    del lines, jobs
    data = (np.concatenate(blocks, axis=0) if blocks else
            np.zeros((0, 2, PACK_WIDTH), dtype=np.uint16))
    del blocks
    log("prepare: graph_pairs=%d (%.1fs, %d workers)"
        % (data.shape[0], time.monotonic() - started, workers))
    if data.shape[0] < 1000:
        raise RuntimeError("fragmentation produced too few multiview graph pairs")

    rng = np.random.default_rng(seed + 7)
    flat = data.reshape(-1, PACK_WIDTH)
    anchor_idx = rng.choice(flat.shape[0], size=min(30000, flat.shape[0]), replace=False)
    anchor = flat[anchor_idx].copy()
    motif_ids = flat[:, :MAX_FRAGS]
    known = np.all((motif_ids == PAD_ID) | (motif_ids >= FIRST_FRAGMENT_ID), axis=1)
    known &= np.any(motif_ids >= FIRST_FRAGMENT_ID, axis=1)
    template_rows = flat[known]
    if len(template_rows) < 100:
        raise RuntimeError("too few fully reconstructable graph templates")
    template_idx = rng.choice(
        len(template_rows), size=min(30000, len(template_rows)), replace=False
    )
    templates = template_rows[template_idx].copy()

    torch = build_torch(device)
    torch.manual_seed(seed)
    FlowNet = make_model_classes(torch)

    if device == "cuda" and torch.cuda.is_available():
        dev = torch.device("cuda:0")
        torch.cuda.manual_seed_all(seed)
        dim, layers, heads, pair_batch = 384, 7, 6, 96
        train_deadline = started + 3260.0
    else:
        dev = torch.device("cpu")
        dim, layers, heads, pair_batch = 192, 4, 4, 24
        train_deadline = started + 1450.0

    model = FlowNet(vocab.size, len(signature_tokens), dim, layers, heads).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    log("prepare: model dim=%d layers=%d params=%.2fM" % (dim, layers, n_params / 1e6))

    base_lr = 3e-4
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr, betas=(0.9, 0.98),
                            weight_decay=0.01)
    max_steps = 40000
    warmup = 400
    use_amp = dev.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp else torch.float32

    data_t = torch.from_numpy(data.astype(np.int64, copy=False))
    n_rows = data_t.shape[0]
    gen = torch.Generator().manual_seed(seed + 11)
    train_start = time.monotonic()
    span = max(60.0, train_deadline - train_start)

    model.train()
    step = 0
    running = 0.0
    while step < max_steps:
        now = time.monotonic()
        if step % 25 == 0 and now > train_deadline:
            break
        idx = torch.randint(0, n_rows, (pair_batch,), generator=gen)
        packed = data_t[idx].reshape(-1, PACK_WIDTH).to(dev)
        x1, signatures, edge_types = unpack_graph_tensor(packed)
        token_mask = x1 != PAD_ID
        batch = int(x1.shape[0])
        u0 = torch.rand(1, device=dev)
        offs = torch.arange(1, batch + 1, device=dev, dtype=torch.float32) / batch
        t = ((u0 + offs) % 1.0) * 0.98
        x0 = uniform_source(
            torch, signatures, token_mask, vocab.signature_low, vocab.signature_high
        )
        xt, _ = sample_path(torch, t, x0, x1)
        xt = torch.where(token_mask, xt, torch.full_like(xt, PAD_ID))

        progress = min(1.0, (now - train_start) / span)
        cosine = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
        lr = base_lr * min(1.0, (step + 1) / warmup) * cosine
        for group in opt.param_groups:
            group["lr"] = lr
        with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            logits, view_embeddings = model(
                xt, signatures, edge_types, t, token_mask
            )
            logits = restrict_logits(
                torch, logits, signatures, vocab.signature_low, vocab.signature_high
            )
        loss_tok = torch.nn.functional.cross_entropy(
            logits.float().transpose(1, 2), x1, reduction="none"
        )
        target_mask = token_mask & (x1 >= FIRST_FRAGMENT_ID)
        weight = time_weight(torch, t)
        per_row = (loss_tok * target_mask.float()).sum(dim=1) / \
            target_mask.sum(dim=1).clamp_min(1)
        reconstruction = (per_row * weight).mean()
        first_view = torch.nn.functional.normalize(
            view_embeddings[0::2].float(), dim=1
        )
        second_view = torch.nn.functional.normalize(
            view_embeddings[1::2].float(), dim=1
        )
        pair_logits = first_view @ second_view.T / 0.12
        labels = torch.arange(pair_logits.shape[0], device=dev)
        alignment = 0.5 * (
            torch.nn.functional.cross_entropy(pair_logits, labels)
            + torch.nn.functional.cross_entropy(pair_logits.T, labels)
        )
        loss = reconstruction + 0.10 * alignment
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        running += float(loss.detach())
        step += 1
        if step % 500 == 0:
            log("prepare: step %d loss %.4f lr %.2e elapsed %.0fs"
                % (step, running / 500.0, lr, time.monotonic() - started))
            running = 0.0

    log("prepare: trained %d steps (%.1fs)" % (step, time.monotonic() - started))

    torch.save({k: v.cpu() for k, v in model.state_dict().items()},
               os.path.join(artifact, "model.pt"))
    np.save(os.path.join(artifact, "anchor.npy"), anchor)
    np.save(os.path.join(artifact, "templates.npy"), templates)
    with open(os.path.join(artifact, "config.json"), "w", encoding="utf-8") as handle:
        json.dump(
            {
                "vocab": vocab_tokens,
                "signatures": signature_tokens,
                "dim": dim,
                "layers": layers,
                "heads": heads,
                "max_frags": MAX_FRAGS,
                "device": device,
                "train_steps": step,
                "train_rows": int(n_rows),
                "seed": seed,
                "representation": "attachment_typed_whole_brics_uniform_flow_v1",
                "multiview": True,
            },
            handle,
            separators=(",", ":"),
        )
    log("prepare: done in %.1fs" % (time.monotonic() - started))
    return 0


# ---------------------------------------------------------------------------
# run: optimizer
# ---------------------------------------------------------------------------


class Observation:
    __slots__ = ("smiles", "score", "encodings", "frag_keys")

    def __init__(self, smiles: str, score: float):
        self.smiles = smiles
        self.score = score
        self.encodings: List[GraphEncoding] = []
        self.frag_keys: List[Tuple[str, int, int]] = []


class Optimizer:
    def __init__(self, artifact_dir: str, device: str, seed: int):
        self.started = time.monotonic()
        self.device_name = device
        self.seed = seed
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

        self.vocab: Optional[MotifVocab] = None
        self.model = None
        self.torch = None
        self.dev = None
        self.opt = None
        self.anchor = None
        self.templates: Optional[np.ndarray] = None

        cfg: Optional[Dict[str, Any]] = None
        try:
            with open(os.path.join(artifact_dir, "config.json"), "r", encoding="utf-8") as fh:
                cfg = json.load(fh)
            if cfg.get("representation") != "attachment_typed_whole_brics_uniform_flow_v1":
                raise ValueError("artifact is not the bound whole-fragment uniform flow")
            self.vocab = MotifVocab(cfg["vocab"], cfg["signatures"])
        except Exception as exc:            # pragma: no cover - degraded path
            cfg = None
            log("run: artifact config unavailable (%r); fragment recombination only" % (exc,))

        if cfg is not None:
            try:
                self.torch = build_torch(device)
                self.torch.manual_seed(seed)
                FlowNet = make_model_classes(self.torch)
                if device == "cuda" and self.torch.cuda.is_available():
                    self.dev = self.torch.device("cuda:0")
                    self.torch.cuda.manual_seed_all(seed)
                else:
                    self.dev = self.torch.device("cpu")
                model = FlowNet(
                    self.vocab.size, len(self.vocab.signature_itos),
                    int(cfg["dim"]), int(cfg["layers"]), int(cfg["heads"])
                ).to(self.dev)
                state = self.torch.load(os.path.join(artifact_dir, "model.pt"),
                                        map_location="cpu", weights_only=True)
                model.load_state_dict(state)
                model.eval()
                self.model = model
                self.opt = self.torch.optim.AdamW(model.parameters(), lr=1e-4,
                                                  betas=(0.9, 0.98), weight_decay=0.0)
                anchor = np.load(os.path.join(artifact_dir, "anchor.npy"))
                self.anchor = self.torch.from_numpy(anchor.astype(np.int64))
                self.templates = np.load(
                    os.path.join(artifact_dir, "templates.npy")
                ).astype(np.uint16)
            except Exception as exc:        # pragma: no cover - degraded path
                self.model = None
                self.opt = None
                self.anchor = None
                self.templates = None
                log("run: flow model unavailable (%r); fragment recombination only" % (exc,))

        self.observations: List[Observation] = []
        self.by_smiles: Dict[str, Observation] = {}
        self.seen: set = set()
        self.round = 0
        self.total_rounds = 29
        self.degenerate_last = False
        self.stagnation = 0
        self.best_top10: List[float] = []
        self.generic_cache: Dict[str, Optional[str]] = {}
        self.fp_cache: Dict[str, Any] = {}
        self.gp_fp_cache: Dict[Tuple[str, str], Optional[np.ndarray]] = {}
        self.gp_log_weights: Dict[str, float] = {
            kind: 0.0 for kind in GP_FINGERPRINTS
        }
        # These models are fitted on the observations available when a batch is
        # proposed.  ``observe`` uses that pre-batch state for genuine
        # out-of-sample predictive-likelihood weight updates, then invalidates it.
        self.gp_models: Dict[str, Dict[str, Any]] = {}
        self.gp_last_weights: Dict[str, float] = {}
        self.gp_last_ei: Tuple[float, float] = (0.0, 0.0)
        self.mol_cache: Dict[str, Any] = {}
        self.bond_cache: Dict[str, List[Any]] = {}
        self.block_cache: Dict[str, Any] = {}
        self._mcs_key: Tuple[str, ...] = ()
        self._mcs_query = None
        self.cum: collections.Counter = collections.Counter()
        self.batch_index = 0
        self.dup_rate = 0.0
        self.optimizer_seconds = 0.0

    # -- budget helpers ----------------------------------------------------

    def elapsed(self) -> float:
        return time.monotonic() - self.started

    def pressure(self) -> int:
        el = self.elapsed()
        if el > 3050:
            return 2
        if el > 2500:
            return 1
        return 0

    def flow_steps(self) -> int:
        return (64, 32, 12)[self.pressure()]

    def pool_size(self) -> int:
        return (48, 32, 16)[self.pressure()]

    # -- observation bookkeeping ------------------------------------------

    def add_observation(self, smiles: str, score: float) -> Observation:
        obs = self.by_smiles.get(smiles)
        if obs is not None:
            return obs
        obs = Observation(smiles, float(score))
        stable = int(hashlib.md5(smiles.encode("utf-8")).hexdigest()[:8], 16)
        det = random.Random(stable)
        frags = fragment_smiles(smiles, det)
        if frags:
            obs.frag_keys = frags
        if self.vocab is not None:
            graph_keys: set = set()
            for k in range(N_AUG):
                aug = random.Random(self.seed * 7919 + k * 104729 + stable)
                encoding = encode_graph(smiles, self.vocab, aug)
                if encoding is None:
                    continue
                key = (
                    tuple(encoding.ids), tuple(encoding.signature_ids),
                    tuple(int(value) for value in encoding.edge_types.reshape(-1)),
                )
                if key not in graph_keys:
                    graph_keys.add(key)
                    obs.encodings.append(encoding)
        self.observations.append(obs)
        self.by_smiles[smiles] = obs
        self.seen.add(smiles)
        return obs

    def scores(self) -> List[float]:
        return [o.score for o in self.observations]

    def modal(self) -> Tuple[float, float]:
        scores = self.scores()
        if not scores:
            return 0.0, 1.0
        counts = collections.Counter(scores)
        value, count = counts.most_common(1)[0]
        return value, count / len(scores)

    # -- elite / regime logic ---------------------------------------------

    def regime(self) -> Tuple[str, List[Observation]]:
        """Return (regime, elite pool).  Purely rank/tie based -- never an epsilon."""
        modal_v, tie_frac = self.modal()
        usable = [o for o in self.observations if o.encodings]
        if not usable:
            return "blind", []
        if tie_frac >= 0.5:
            above = [o for o in usable if o.score > modal_v]
            if not above:
                return "blind", usable
            above.sort(key=lambda o: o.score, reverse=True)
            return "gated", above[:ELITE_K]
        ranked = sorted(usable, key=lambda o: o.score, reverse=True)
        if len({o.score for o in ranked}) <= 1:
            return "blind", ranked
        return "dense", ranked[:ELITE_K]

    def pick_parent(self, elites: List[Observation]) -> Observation:
        weights = [1.0 / (i + 1.0) for i in range(len(elites))]
        total = sum(weights)
        draw = self.rng.random() * total
        acc = 0.0
        for obs, w in zip(elites, weights):
            acc += w
            if draw <= acc:
                return obs
        return elites[-1]

    def generic_key(self, frag: str) -> Optional[str]:
        if frag not in self.generic_cache:
            self.generic_cache[frag] = strip_labels(frag)
        return self.generic_cache[frag]

    def fingerprint(self, smiles: str):
        if smiles in self.fp_cache:
            return self.fp_cache[smiles]
        mol = Chem.MolFromSmiles(smiles)
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024) \
            if mol is not None else None
        self.fp_cache[smiles] = fp
        return fp

    # -- complementary-fingerprint structured GPs -----------------------

    def gp_fingerprint(self, smiles: str, kind: str) -> Optional[np.ndarray]:
        """A cached binary view used by one member of the GP ensemble."""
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
        arr = np.zeros(int(fp.GetNumBits()), dtype=np.uint8)
        try:
            DataStructs.ConvertToNumpyArray(fp, arr)
        except Exception:
            self.gp_fp_cache[key] = None
            return None
        self.gp_fp_cache[key] = arr
        return arr

    @staticmethod
    def tanimoto_matrix(left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """Dense Tanimoto kernel for two binary fingerprint matrices."""
        lhs = np.asarray(left, dtype=np.float64)
        rhs = np.asarray(right, dtype=np.float64)
        intersection = lhs @ rhs.T
        denominator = (lhs.sum(axis=1)[:, None] + rhs.sum(axis=1)[None, :]
                       - intersection)
        out = np.divide(intersection, denominator,
                        out=np.zeros_like(intersection), where=denominator > 0)
        return out

    def fit_gp_models(self) -> Dict[str, Dict[str, Any]]:
        """Fit independent Tanimoto GPs on the current task-local history.

        Scores are standardized once for numerical conditioning; every model
        sees exactly the same labels and differs only in molecular view.  Model
        weights are not in-sample fit scores: they are accumulated from the
        predictive likelihood of batches that arrived after the prior fit.
        """
        if len(self.observations) < 3:
            self.gp_models = {}
            self.gp_last_weights = {}
            return self.gp_models
        scores = np.asarray(self.scores(), dtype=np.float64)
        centre = float(scores.mean())
        scale = float(scores.std())
        if not math.isfinite(scale) or scale < 1e-8:
            self.gp_models = {}
            self.gp_last_weights = {}
            return self.gp_models
        target = (scores - centre) / scale
        models: Dict[str, Dict[str, Any]] = {}
        for kind in GP_FINGERPRINTS:
            vectors = [self.gp_fingerprint(obs.smiles, kind)
                       for obs in self.observations]
            if any(vec is None for vec in vectors):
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
                    solve_triangular(chol, target, lower=True, check_finite=False),
                    lower=False,
                    check_finite=False,
                )
            except np.linalg.LinAlgError:
                # A second, still-small diagonal guard handles repeated
                # fingerprints without turning a single bad view into a failure
                # of the acquisition layer.
                kernel[diagonal] += 100.0 * GP_JITTER
                try:
                    chol = np.linalg.cholesky(kernel)
                    alpha = solve_triangular(
                        chol.T,
                        solve_triangular(chol, target, lower=True, check_finite=False),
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
        self.gp_last_weights = self.gp_weights(models)
        return models

    def gp_weights(self, models: Optional[Dict[str, Dict[str, Any]]] = None
                   ) -> Dict[str, float]:
        """Predictive-likelihood weights with a small uniform robustness floor."""
        models = self.gp_models if models is None else models
        kinds = [kind for kind in GP_FINGERPRINTS if kind in models]
        if not kinds:
            return {}
        logs = np.asarray([self.gp_log_weights[kind] for kind in kinds],
                          dtype=np.float64)
        logs -= float(logs.max())
        raw = np.exp(np.clip(logs, -50.0, 0.0))
        raw /= max(float(raw.sum()), 1e-12)
        # Early batches are noisy.  Retaining support for every complementary
        # view is the ensemble analogue of a proper prior, not a task heuristic.
        raw = 0.9 * raw + 0.1 / len(kinds)
        return {kind: float(value) for kind, value in zip(kinds, raw)}

    def gp_predict_model(self, model: Dict[str, Any], smiles: Sequence[str]
                         ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        vectors = [self.gp_fingerprint(smi, model["kind"]) for smi in smiles]
        if any(vec is None for vec in vectors):
            return None
        test = np.stack(vectors, axis=0)
        cross = self.tanimoto_matrix(model["train"], test)
        mean_z = cross.T @ model["alpha"]
        try:
            solved = solve_triangular(model["chol"], cross, lower=True,
                                      check_finite=False)
        except (ValueError, np.linalg.LinAlgError):
            return None
        var_z = np.maximum(1e-8, 1.0 - np.sum(solved * solved, axis=0))
        mean = model["centre"] + model["scale"] * mean_z
        variance = (model["scale"] ** 2) * var_z
        return mean, variance

    def update_gp_likelihood(self, labeled: Sequence[Tuple[str, float]]) -> None:
        """Update critic weights using only genuinely held-out batch labels."""
        if not labeled or not self.gp_models:
            return
        smiles = [smi for smi, _ in labeled]
        actual = np.asarray([score for _, score in labeled], dtype=np.float64)
        for kind, model in self.gp_models.items():
            predicted = self.gp_predict_model(model, smiles)
            if predicted is None:
                continue
            mean, latent_var = predicted
            variance = latent_var + (model["scale"] ** 2) * model["noise"]
            variance = np.maximum(variance, 1e-12)
            logp = -0.5 * ((actual - mean) ** 2 / variance
                           + np.log(2.0 * math.pi * variance))
            # A batch contributes one unit of evidence, preventing its ten
            # correlated members from making a critic irreversible at once.
            evidence = float(np.mean(np.clip(logp, -20.0, 20.0)))
            self.gp_log_weights[kind] += evidence
        if self.gp_log_weights:
            offset = max(self.gp_log_weights.values())
            for kind in self.gp_log_weights:
                self.gp_log_weights[kind] -= offset

    def gp_expected_improvement(self, pool: Sequence[str]
                                ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Likelihood-weighted EI and weighted structural similarity for a pool."""
        models = self.fit_gp_models()
        weights = self.gp_last_weights
        if not models or not weights or not pool:
            return None, None
        best = max(self.scores())
        acquisition = np.zeros(len(pool), dtype=np.float64)
        similarity = np.zeros((len(pool), len(pool)), dtype=np.float64)
        used_weight = 0.0
        for kind, model in models.items():
            weight = weights.get(kind, 0.0)
            if weight <= 0.0:
                continue
            predicted = self.gp_predict_model(model, pool)
            vectors = [self.gp_fingerprint(smi, kind) for smi in pool]
            if predicted is None or any(vec is None for vec in vectors):
                continue
            mean, variance = predicted
            sigma = np.sqrt(np.maximum(variance, 1e-12))
            gain = mean - best
            z = gain / sigma
            # Standard-normal CDF/PDF; pool sizes are small enough that the
            # scalar erf is deterministic and avoids another runtime dependency.
            cdf = np.asarray([0.5 * (1.0 + math.erf(float(v) / math.sqrt(2.0)))
                              for v in z], dtype=np.float64)
            pdf = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
            acquisition += weight * (gain * cdf + sigma * pdf)
            matrix = np.stack(vectors, axis=0)
            similarity += weight * self.tanimoto_matrix(matrix, matrix)
            used_weight += weight
        if used_weight <= 0.0:
            return None, None
        acquisition /= used_weight
        similarity /= used_weight
        acquisition = np.maximum(acquisition, 1e-15)
        self.gp_last_ei = (float(acquisition.min()), float(acquisition.max()))
        return acquisition, similarity

    def prescreen(self, pool: Sequence[str]) -> List[int]:
        """Select a quality-seeking, locally penalized ten from de novo proposals."""
        if len(pool) <= BATCH_SIZE:
            # Still fit: its state supplies held-out likelihood evidence when the
            # evaluator returns this batch, even if there is nothing to rank.
            self.fit_gp_models()
            return list(range(len(pool)))
        acquisition, similarity = self.gp_expected_improvement(pool)
        if acquisition is None or similarity is None:
            return list(range(BATCH_SIZE))
        selected: List[int] = []
        available = np.ones(len(pool), dtype=bool)
        while len(selected) < BATCH_SIZE and bool(available.any()):
            if selected:
                nearest = np.max(similarity[:, selected], axis=1)
                # Greedy local penalization is batch-aware: a second candidate
                # must offer EI not already covered by the selected structures.
                novelty = np.maximum(0.05, 1.0 - nearest)
                utility = acquisition * novelty
            else:
                utility = acquisition.copy()
            utility[~available] = -np.inf
            chosen = int(np.argmax(utility))
            selected.append(chosen)
            available[chosen] = False
        return selected

    def mol_for(self, smiles: str):
        if smiles not in self.mol_cache:
            self.mol_cache[smiles] = Chem.MolFromSmiles(smiles)
        return self.mol_cache[smiles]

    def bonds_for(self, smiles: str, mol) -> List[Any]:
        if smiles not in self.bond_cache:
            self.bond_cache[smiles] = brics_bonds(mol)
        return self.bond_cache[smiles]

    def blocks_for(self, smiles: str, mol, bonds):
        if smiles not in self.block_cache:
            self.block_cache[smiles] = brics_blocks(mol, bonds=bonds)
        return self.block_cache[smiles]

    def elite_mcs(self, elites: List[Observation]):
        """Connected common substructure of the distinguished top scorers.

        Derived from the labeled observations only, cached per elite set.  A
        maximum common substructure is connected by construction, so unlike a
        size-filtered fragment selection it cannot drop the small connector
        pieces that carry a motif across BRICS cuts.
        """
        key = tuple(o.smiles for o in elites[:MCS_TOP])
        if len(key) < 2:
            self._mcs_key = key
            self._mcs_query = None
            return None
        if key == self._mcs_key:
            return self._mcs_query
        self._mcs_key = key
        self._mcs_query = None
        try:
            mols = [self.mol_for(s) for s in key]
            mols = [m for m in mols if m is not None]
            if len(mols) >= 2:
                res = rdFMCS.FindMCS(mols, threshold=MCS_THRESHOLD,
                                     timeout=MCS_TIMEOUT, ringMatchesRingOnly=True,
                                     completeRingsOnly=False)
                if res is not None and res.smartsString and res.numAtoms >= MCS_MIN_ATOMS:
                    self._mcs_query = Chem.MolFromSmarts(res.smartsString)
        except Exception as exc:            # pragma: no cover - degraded path
            log("run: common-substructure search failed (%r)" % (exc,))
            self._mcs_query = None
        return self._mcs_query

    def core_constraint(self, elites: List[Observation]) -> Optional[Dict[str, Any]]:
        """One topology-aware clamp: a connected core of a labeled top scorer.

        The core is the elites' maximum common substructure when several are
        distinguished, otherwise a random connected block of the single
        distinguished molecule.  The donor is then re-fragmented without ever
        cutting inside the core, so the core -- connectors included -- becomes
        one clamped fragment while its decorations are re-noised and re-refined.
        """
        if self.vocab is None or not elites:
            return None
        for _ in range(3):                  # a tiny donor carries no clampable core
            spec = self._core_from_donor(elites, self.pick_parent(elites))
            if spec is not None:
                return spec
        return None

    def _core_from_donor(self, elites: List[Observation],
                         parent: Observation) -> Optional[Dict[str, Any]]:
        mol = self.mol_for(parent.smiles)
        if mol is None or mol.GetNumAtoms() < 6:
            return None
        core: Optional[set] = None
        kind = "block"
        query = self.elite_mcs(elites)
        if query is not None and self.rng.random() < 0.7:
            try:
                match = mol.GetSubstructMatch(query)
            except Exception:
                match = ()
            if (match and len(match) >= MCS_MIN_ATOMS
                    and len(match) <= CORE_MAX_FRAC * mol.GetNumAtoms()):
                core = set(match)
                kind = "mcs"
        bonds = self.bonds_for(parent.smiles, mol)
        if not bonds:
            return None
        if core is None:
            core = block_core_atoms(mol, self.rng,
                                    self.blocks_for(parent.smiles, mol, bonds))
        if not core:
            return None
        encoding = encode_graph(parent.smiles, self.vocab, self.rng,
                                core_atoms=core)
        if encoding is None or len(encoding.graph.protected_nodes) != 1:
            return None
        protected = list(encoding.graph.protected_nodes)
        mutable = [
            node for node, signature in enumerate(encoding.signatures)
            if node not in protected
            and len(self.vocab.by_signature.get(signature, ())) >= 2
        ]
        if not mutable:
            return None
        query_mol = core_query(mol, core)
        if query_mol is None:
            return None
        return {
            "encoding": encoding,
            "clamp_nodes": protected,
            "kind": kind,
            "query": query_mol,
            "core_atoms": len(core),
            "parent": parent.smiles,
        }

    def core_ok(self, smiles: str, query) -> bool:
        """Does a candidate still carry the clamped core?"""
        mol = self.mol_for(smiles)
        if mol is None:
            return False
        try:
            return bool(mol.HasSubstructMatch(query))
        except Exception:
            return True

    def recombination_pools(self) -> Tuple[List[str], List[str]]:
        """Generic fragments of the best-scoring molecules, split by attachment count."""
        ranked = sorted(self.observations, key=lambda o: o.score, reverse=True)[:48]
        pool1: List[str] = []
        pool2: List[str] = []
        for obs in ranked:
            for frag, n_atoms, n_dummy in obs.frag_keys:
                if n_atoms < 2 or n_dummy < 1 or n_dummy > 2:
                    continue
                key = self.generic_key(frag)
                if key is None:
                    continue
                if n_dummy == 1:
                    pool1.append(key)
                else:
                    pool2.append(key)
        return pool1, pool2

    # -- t schedule --------------------------------------------------------

    def t_window(self) -> Tuple[float, float]:
        p = min(1.0, self.round / max(1.0, self.total_rounds))
        lo = 0.35 + 0.15 * p
        hi = 0.70 + 0.15 * p
        widen = 0.12 * min(3, self.stagnation)
        lo = max(0.15, lo - widen)
        hi = max(lo + 0.10, hi - widen)
        return lo, hi

    def prior_encoding(self) -> Optional[GraphEncoding]:
        """Draw a corpus topology, never a corpus molecule, as a prior scaffold."""
        if self.templates is None or self.vocab is None or not len(self.templates):
            return None
        for _ in range(24):
            row = self.templates[int(self.np_rng.integers(0, len(self.templates)))]
            encoding = graph_from_packed(row, self.vocab)
            if encoding is None:
                continue
            if any(len(self.vocab.by_signature.get(signature, ())) >= 2
                   for signature in encoding.signatures):
                return encoding
        return None

    # -- flow sampling -----------------------------------------------------

    def generate(self, specs: List[Dict[str, Any]], noise: float, temperature: float):
        """One batched uniform-source refinement pass over motif graph nodes."""
        if self.model is None or self.vocab is None or not specs:
            return np.zeros((0, MAX_FRAGS), dtype=np.int64)
        try:
            return self._generate(specs, noise, temperature)
        except Exception as exc:            # pragma: no cover - degraded path
            log("run: flow sampling failed (%r); falling back to recombination" % (exc,))
            self.model = None
            return np.zeros((0, MAX_FRAGS), dtype=np.int64)

    def _generate(self, specs: List[Dict[str, Any]], noise: float, temperature: float):
        torch = self.torch
        F = torch.nn.functional
        b = len(specs)
        width = MAX_FRAGS
        dev = self.dev
        V = self.vocab.size

        originaln = np.zeros((b, width), dtype=np.int64)
        signaturen = np.zeros((b, width), dtype=np.int64)
        edgen = np.zeros((b, width, width), dtype=np.int64)
        clampn = np.zeros((b, width), dtype=bool)
        retainedn = np.zeros((b, width), dtype=bool)
        maskn = np.zeros((b, width), dtype=bool)
        tstartn = np.zeros(b, dtype=np.float32)

        for i, spec in enumerate(specs):
            encoding: GraphEncoding = spec["encoding"]
            length = len(encoding.ids)
            maskn[i, :length] = True
            originaln[i, :length] = np.asarray(encoding.ids, dtype=np.int64)
            signaturen[i, :length] = np.asarray(
                encoding.signature_ids, dtype=np.int64
            )
            edgen[i, :length, :length] = encoding.edge_types.astype(np.int64)
            n_data = 0
            if spec.get("source") not in ("prior", "fallback"):
                keep = self.np_rng.random(length) < float(spec.get("keep_t", 0.0))
                retainedn[i, :length] = keep
                n_data += int(keep.sum())
            for node in spec.get("clamp_nodes", ()):
                if 0 <= int(node) < length:
                    clampn[i, int(node)] = True
                    retainedn[i, int(node)] = True
            # An OOV motif has no learned replacement state.  Keeping it fixed
            # preserves its exact chemistry while neighboring known motifs are
            # still refined through the graph.
            for node, value in enumerate(encoding.ids):
                if value == UNK_ID or encoding.signature_ids[node] == 0:
                    clampn[i, node] = True
                    retainedn[i, node] = True
            n_data = int(retainedn[i, :length].sum())
            tstartn[i] = min(0.92, n_data / float(length))

        token_mask = torch.from_numpy(maskn).to(dev)
        signatures = torch.from_numpy(signaturen).to(dev)
        edge_types = torch.from_numpy(edgen).to(dev)
        original = torch.from_numpy(originaln).to(dev)
        x = uniform_source(
            torch, signatures, token_mask,
            self.vocab.signature_low, self.vocab.signature_high,
        )
        retained = torch.from_numpy(retainedn).to(dev)
        x = torch.where(retained, original, x)
        has_clamp = bool(clampn.any())
        t_start = torch.from_numpy(tstartn).to(dev)
        clamp = torch.from_numpy(clampn).to(dev) if has_clamp else None
        init = original if has_clamp else None

        steps = self.flow_steps()
        dt = (1.0 - t_start) / steps
        t = t_start.clone()
        use_amp = dev.type == "cuda"
        amp_dtype = torch.bfloat16 if use_amp else torch.float32

        # no_grad (not inference_mode): the rotary cache is populated here and is
        # reused by the fine-tuning forward, which needs ordinary autograd tensors.
        with torch.no_grad():
            for _ in range(steps):
                with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    logits, _view = self.model(
                        x, signatures, edge_types, t, token_mask
                    )
                logits = logits.float()
                if noise > 0:
                    u = torch.rand(logits.shape, device=dev).clamp_(1e-9, 1.0 - 1e-7)
                    gum = -torch.log(-torch.log(u))
                    logits = logits + gum * noise * (1.0 - t)[:, None, None]
                if temperature != 1.0:
                    logits = logits / temperature
                logits = restrict_logits(
                    torch, logits, signatures,
                    self.vocab.signature_low, self.vocab.signature_high,
                )
                probs = torch.softmax(logits, dim=-1)
                remain = (1.0 - t).clamp_min(1e-6)
                h = torch.minimum(ETA * dt, remain)
                coef = (h / remain).clamp(0.0, 1.0)[:, None, None]
                onehot = F.one_hot(x, V).float()
                mixed = (onehot + coef * (probs - onehot)).clamp_min(0.0)
                new = torch.multinomial(mixed.view(-1, V), 1).view(b, width)
                x = torch.where(token_mask, new, x)
                if clamp is not None:
                    x = torch.where(clamp, init, x)
                t = t + dt
            x = torch.where(token_mask, x, torch.full_like(x, PAD_ID))
        return x.cpu().numpy()

    # -- proposal construction --------------------------------------------

    def mixture(self, regime: str, has_core: bool) -> Dict[str, float]:
        if regime == "blind":
            return {"prior": 1.0}
        if self.degenerate_last:
            base = {"prior": 0.6, "constrained": 0.25, "renoise": 0.15}
        elif regime == "gated":
            base = {"constrained": 0.55, "renoise": 0.35, "prior": 0.10}
        else:
            base = {"renoise": 0.50, "constrained": 0.30, "prior": 0.20}
        if not has_core:
            base["renoise"] = base.get("renoise", 0.0) + base.pop("constrained", 0.0)
        total = sum(base.values())
        return {k: v / total for k, v in base.items()}

    def make_specs(self, n: int, regime: str, elites: List[Observation],
                   has_core: bool, force_prior: bool) -> List[Dict[str, Any]]:
        specs: List[Dict[str, Any]] = []
        lo, hi = self.t_window()
        if force_prior or regime == "blind" or not elites:
            for _ in range(n):
                encoding = self.prior_encoding()
                if encoding is not None:
                    specs.append({"encoding": encoding, "source": "prior"})
            return specs
        weights = self.mixture(regime, has_core)
        keys = list(weights.keys())
        probs = [weights[k] for k in keys]
        for _ in range(n):
            source = self.rng.choices(keys, weights=probs, k=1)[0]
            if source == "prior":
                encoding = self.prior_encoding()
                if encoding is not None:
                    specs.append({"encoding": encoding, "source": "prior"})
                    continue
                source = "renoise"
            if source == "constrained":
                con = self.core_constraint(elites)
                if con is not None:
                    spec: Dict[str, Any] = {
                        "encoding": con["encoding"],
                        "clamp_nodes": con["clamp_nodes"],
                        "keep_t": lo + (hi - lo) * self.rng.random(),
                        "source": "constrained",
                        "core_query": con["query"],
                        "core_kind": con["kind"],
                    }
                    specs.append(spec)
                    continue
            parent = self.pick_parent(elites)
            encoding = self.rng.choice(parent.encodings)
            t_keep = lo + (hi - lo) * self.rng.random()
            specs.append({
                "encoding": encoding, "keep_t": t_keep, "source": "renoise"
            })
        return specs

    def prior_specs(self, n: int) -> List[Dict[str, Any]]:
        specs: List[Dict[str, Any]] = []
        for _ in range(n):
            encoding = self.prior_encoding()
            if encoding is not None:
                specs.append({"encoding": encoding, "source": "fallback"})
        return specs

    # -- batch assembly ----------------------------------------------------

    def propose(self) -> List[str]:
        t_begin = time.monotonic()
        regime, elites = self.regime()
        has_core = bool(elites) and regime in ("gated", "dense") and self.vocab is not None
        force_prior = (regime == "blind")

        st: collections.Counter = collections.Counter()
        pool: List[str] = []
        pool_sources: List[str] = []
        pool_set: set = set()
        pool_fps: List[Any] = []
        kinds: collections.Counter = collections.Counter()
        # candidates from the constrained channel that lost the clamped core are
        # deferred, not thrown away: they enter the funnel only if the broad pool
        # cannot be filled with core-preserving proposals.
        deferred: List[str] = []
        deferred_used = 0

        def offer(smi: Optional[str], source: str, fallback: bool, cap: float,
                  allow_seen: bool = False) -> None:
            """Push one raw candidate through the local validation funnel."""
            st["raw"] += 1
            if fallback:
                st["fb_raw"] += 1
            if smi is None:
                st["invalid"] += 1
                return
            if smi in self.seen and not allow_seen:
                st["previously_seen"] += 1
                return
            if smi in pool_set:
                st["within_batch"] += 1
                return
            if cap < 1.0 and pool_fps:
                fp = self.fingerprint(smi)
                if fp is not None:
                    if max(DataStructs.BulkTanimotoSimilarity(fp, pool_fps)) > cap:
                        st["within_batch"] += 1
                        st["near_duplicate"] += 1
                        return
                    pool_fps.append(fp)
            elif cap < 1.0:
                fp = self.fingerprint(smi)
                if fp is not None:
                    pool_fps.append(fp)
            pool.append(smi)
            pool_sources.append(source)
            pool_set.add(smi)

        def consume(rows, specs, fallback: bool, cap: float) -> int:
            examined = 0
            for row, spec in zip(rows, specs):
                if len(pool) >= PRESCREEN_POOL:
                    break
                examined += 1
                ids = [int(v) for v in row if int(v) != PAD_ID]
                encoding = spec.get("encoding")
                st["motif_states"] += len(ids)
                if encoding is not None:
                    st["motif_changed"] += sum(
                        int(value) != int(original)
                        for value, original in zip(ids, encoding.ids)
                    )
                smi = (assemble_graph(encoding, ids, self.vocab)
                       if self.vocab is not None and encoding is not None else None)
                query = None if fallback else spec.get("core_query")
                if query is not None and smi is not None and not self.core_ok(smi, query):
                    st["core_rejected"] += 1
                    if len(deferred) < MAX_DEFERRED:
                        deferred.append(smi)
                    else:
                        st["screened_out"] += 1
                    continue
                if query is not None and smi is not None:
                    st["core_kept"] += 1
                    kinds[spec.get("core_kind", "core")] += 1
                offer(smi, "fallback" if fallback else spec["source"], fallback,
                      CORE_SIM_CAP if query is not None else cap)
            return examined

        noise = 0.3 + 0.5 * min(1.0, self.dup_rate)
        passes = 0
        for _ in range(MAX_PRIMARY_PASSES):
            if len(pool) >= PRESCREEN_POOL:
                break
            specs = self.make_specs(self.pool_size(), regime, elites, has_core,
                                    force_prior)
            st["core_specs"] += sum(1 for s in specs if s.get("core_query") is not None)
            rows = self.generate(specs, noise=1.0 if force_prior else noise,
                                 temperature=1.0)
            passes += 1
            if len(rows) == 0:
                break
            examined = consume(rows, specs, False, SIM_CAP)
            st["screened_out"] += max(0, len(rows) - examined)
            if self.elapsed() > 3200:
                break

        # core-losing constrained candidates are still valid flow proposals: use
        # them before falling back to the unconditional prior.
        while len(pool) < PRESCREEN_POOL and deferred_used < len(deferred):
            smi = deferred[deferred_used]
            deferred_used += 1
            offer(smi, "constrained_offcore", False, SIM_CAP)

        fb_passes = 0
        while len(pool) < PRESCREEN_POOL and fb_passes < MAX_FALLBACK_PASSES:
            fb_passes += 1
            specs = self.prior_specs(self.pool_size())
            rows = self.generate(specs, noise=1.0, temperature=1.0 + 0.1 * fb_passes)
            if len(rows) == 0:
                break
            examined = consume(rows, specs, True, 1.0)
            st["screened_out"] += max(0, len(rows) - examined)
            if self.elapsed() > 3400:
                break

        # method-compatible last resort: attachment-typed recombination of the
        # fragments carried by the scored molecules (same fragment representation,
        # constructed, never a corpus row).
        recombinations = 0
        if len(pool) < BATCH_SIZE:
            pool1, pool2 = self.recombination_pools()
            while len(pool) < BATCH_SIZE and recombinations < MAX_RECOMBINATIONS:
                recombinations += 1
                smi = recombine_fragments(pool1, pool2, self.rng) if pool1 else None
                offer(smi, "recombination", True, 1.0)
                if not pool1:
                    break

        if len(pool) < BATCH_SIZE:
            index = 0
            limit = len(LAST_RESORT_TAILS) * 28
            while len(pool) < BATCH_SIZE and index < limit:
                chain = 1 + (index // len(LAST_RESORT_TAILS)) % 14
                tail = LAST_RESORT_TAILS[index % len(LAST_RESORT_TAILS)]
                index += 1
                text = ("C" * chain + tail) if index % 2 else ("N" + "C" * chain + tail)
                mol = Chem.MolFromSmiles(text)
                smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True) \
                    if mol is not None else None
                offer(smi, "last_resort", True, 1.0)

        # absolute guarantee of a full 10-wide batch: resubmit already scored
        # molecules, which the evaluator rejects as duplicates without spending
        # budget.  Unreachable unless every generator above failed.
        if len(pool) < BATCH_SIZE:
            for obs in sorted(self.observations, key=lambda o: o.score, reverse=True):
                if len(pool) >= BATCH_SIZE:
                    break
                offer(obs.smiles, "repeat", True, 1.0, allow_seen=True)

        # deferred candidates that were never needed never entered the funnel
        st["screened_out"] += max(0, len(deferred) - deferred_used)

        selected = self.prescreen(pool)
        emitted = [pool[index] for index in selected]
        selected_sources = [pool_sources[index] for index in selected]
        sources = collections.Counter(selected_sources)
        all_sources = collections.Counter(pool_sources)
        st["prescreened_out"] = max(0, len(pool) - len(emitted))
        fb_emitted = sum(count for src, count in sources.items()
                         if src in FALLBACK_SOURCES)
        bucket_sum = (st["invalid"] + st["within_batch"] + st["previously_seen"]
                      + st["prescreened_out"] + len(emitted))
        record = {
            "raw_generated": int(st["raw"]),
            "local_invalid": int(st["invalid"]),
            "within_batch_duplicate": int(st["within_batch"]),
            "previously_seen": int(st["previously_seen"]),
            "prescreened_out": int(st["prescreened_out"]),
            "fallback_generated": int(st["fb_raw"]),
            "emitted": int(len(emitted)),
            "screened_out": int(st["screened_out"]),
            "total_generated": int(st["raw"] + st["screened_out"]),
        }
        for key, value in record.items():
            self.cum[key] += value
        self.batch_index += 1
        self.dup_rate = (st["previously_seen"] + st["within_batch"]) / max(1, st["raw"])
        self.optimizer_seconds += time.monotonic() - t_begin
        jlog({
            "event": "generation_stats",
            "batch": self.batch_index,
            "regime": regime,
            "t_window": [round(v, 3) for v in self.t_window()],
            "flow_steps": self.flow_steps(),
            "primary_passes": passes,
            "fallback_passes": fb_passes,
            "recombinations": int(recombinations),
            "core_specs": int(st["core_specs"]),
            "core_kept": int(st["core_kept"]),
            "core_rejected": int(st["core_rejected"]),
            "core_deferred_used": int(deferred_used),
            "core_kinds": {k: int(v) for k, v in sorted(kinds.items())},
            "whole_fragment_states": int(st["motif_states"]),
            "whole_fragment_changes": int(st["motif_changed"]),
            "mcs_available": bool(self._mcs_query is not None),
            "n_elites": len(elites),
            "degenerate_previous": bool(self.degenerate_last),
            "near_duplicate": int(st["near_duplicate"]),
            "emitted_fallback": int(fb_emitted),
            "invariant_ok": bool(bucket_sum == st["raw"]),
            "prescreen_pool": int(len(pool)),
            "pool_sources": {k: int(v) for k, v in sorted(all_sources.items())},
            "sources": {k: int(v) for k, v in sorted(sources.items())},
            "gp_models": sorted(self.gp_models),
            "gp_weights": {k: round(v, 6)
                           for k, v in sorted(self.gp_last_weights.items())},
            "gp_ei_range": [round(v, 8) for v in self.gp_last_ei],
            "optimizer_seconds": round(self.optimizer_seconds, 2),
            "elapsed_s": round(self.elapsed(), 1),
            **record,
            "cumulative": {k: int(self.cum[k]) for k in record},
        })
        for smi in emitted:
            self.seen.add(smi)
        return emitted

    # -- feedback ----------------------------------------------------------

    def observe(self, accepted: List[Dict[str, Any]]) -> None:
        t_begin = time.monotonic()
        batch_scores = [float(a["score"]) for a in accepted]
        labeled: List[Tuple[str, float]] = []
        for entry in accepted:
            smi = entry.get("canonical_smiles") or entry["smiles"]
            canon = Chem.MolFromSmiles(smi)
            if canon is not None:
                smi = Chem.MolToSmiles(canon, canonical=True, isomericSmiles=True)
            labeled.append((smi, float(entry["score"])))

        # The fitted models predate this batch, so this is honest predictive
        # evidence for choosing among complementary molecular representations.
        self.update_gp_likelihood(labeled)
        for smi, score in labeled:
            self.add_observation(smi, score)
        self.gp_models = {}

        degenerate = False
        batch_modal: Optional[float] = None
        if batch_scores:
            counts = collections.Counter(batch_scores)
            batch_modal, modal_n = counts.most_common(1)[0]
            degenerate = (modal_n / len(batch_scores)) >= 0.6

        regime, _ = self.regime()
        # tie-fraction guard: bit-identical modal labels never carry advantage, and
        # a fully uninformative history reverts sampling to the graph prior.
        self.degenerate_last = bool(degenerate and regime == "blind")

        top10 = sorted(self.scores(), reverse=True)[:10]
        if self.best_top10 and top10 == self.best_top10:
            self.stagnation += 1
        else:
            self.stagnation = 0
        self.best_top10 = top10
        self.round += 1

        if self.pressure() < 2:
            self.finetune(degenerate, batch_modal)
        self.optimizer_seconds += time.monotonic() - t_begin

    def advantages(self) -> List[Tuple[Observation, float]]:
        """Scale-free quantile-rank advantage; never a raw score or an epsilon."""
        scores = self.scores()
        n = len(scores)
        if n < 2:
            return []
        modal_v, tie_frac = self.modal()
        counts = collections.Counter(scores)
        below: Dict[float, int] = {}
        acc = 0
        for value in sorted(counts.keys()):
            below[value] = acc
            acc += counts[value]
        out = []
        for obs in self.observations:
            if not obs.encodings:
                continue
            quant = (below[obs.score] + 0.5 * counts[obs.score]) / n
            adv = max(0.0, 2.0 * quant - 1.0)
            if tie_frac >= 0.6 and obs.score == modal_v:
                adv = 0.0                      # guard: bit-identical modal labels
            if adv > 0.0:
                out.append((obs, adv))
        return out

    def finetune(self, degenerate: bool, batch_modal: Optional[float]) -> None:
        if self.model is None or self.opt is None:
            return
        torch = self.torch
        weighted = self.advantages()
        if degenerate and batch_modal is not None:
            weighted = [(o, a) for o, a in weighted if o.score > batch_modal]
        if not weighted:
            jlog({"event": "finetune", "batch": self.batch_index, "steps": 0,
                  "reason": "zero_advantage"})
            return
        weighted.sort(key=lambda pair: pair[1], reverse=True)
        weighted = weighted[:ELITE_K]
        mean_w = sum(a for _, a in weighted) / len(weighted)
        if mean_w <= 0:
            return
        weighted = [(o, a / mean_w) for o, a in weighted]

        steps = 8 if self.pressure() == 0 else 3
        anchor_n = 24 if self.anchor is not None else 0
        lam = 0.5
        dev = self.dev
        use_amp = dev.type == "cuda"
        amp_dtype = torch.bfloat16 if use_amp else torch.float32
        self.model.train()
        losses = 0.0
        done = 0
        try:
            for _ in range(steps):
                rows: List[np.ndarray] = []
                w: List[float] = []
                for obs, adv in weighted:
                    rows.append(pack_graph(self.rng.choice(obs.encodings)))
                    w.append(adv)
                if anchor_n:
                    idx = self.np_rng.integers(0, self.anchor.shape[0], size=anchor_n)
                    rows.extend(
                        np.asarray(self.anchor[idx].numpy(), dtype=np.uint16)
                    )
                weights = torch.tensor(w + [lam] * anchor_n, dtype=torch.float32)
                packed = torch.from_numpy(np.stack(rows).astype(np.int64)).to(dev)
                x1, signatures, edge_types = unpack_graph_tensor(packed)
                weights = weights.to(dev)
                token_mask = x1 != PAD_ID
                target_mask = token_mask & (x1 >= FIRST_FRAGMENT_ID)
                keep_any = target_mask.any(dim=1)
                if not bool(keep_any.all()):
                    x1 = x1[keep_any]
                    signatures = signatures[keep_any]
                    edge_types = edge_types[keep_any]
                    weights = weights[keep_any]
                    token_mask = token_mask[keep_any]
                    target_mask = target_mask[keep_any]
                bb = int(x1.shape[0])
                if bb == 0:
                    break
                u0 = torch.rand(1, device=dev)
                offs = torch.arange(1, bb + 1, device=dev, dtype=torch.float32) / bb
                t = ((u0 + offs) % 1.0) * 0.98
                x0 = uniform_source(
                    torch, signatures, token_mask,
                    self.vocab.signature_low, self.vocab.signature_high,
                )
                xt, _ = sample_path(torch, t, x0, x1)
                xt = torch.where(token_mask, xt, torch.full_like(xt, PAD_ID))
                with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    logits, _view = self.model(
                        xt, signatures, edge_types, t, token_mask
                    )
                    logits = restrict_logits(
                        torch, logits, signatures,
                        self.vocab.signature_low, self.vocab.signature_high,
                    )
                loss_tok = torch.nn.functional.cross_entropy(
                    logits.float().transpose(1, 2), x1, reduction="none")
                tw = time_weight(torch, t)
                per_seq = (loss_tok * target_mask.float()).sum(dim=1) / \
                    target_mask.float().sum(dim=1).clamp_min(1.0)
                loss = (per_seq * weights * tw).sum() / weights.sum().clamp_min(1e-6)
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.opt.step()
                losses += float(loss.detach())
                done += 1
        except Exception as exc:             # pragma: no cover - degraded path
            log("run: fine-tuning failed (%r); continuing with the frozen flow" % (exc,))
        self.model.eval()
        jlog({"event": "finetune", "batch": self.batch_index, "steps": done,
              "elites": len(weighted), "loss": round(losses / max(1, done), 4),
              "stagnation": self.stagnation})


# ---------------------------------------------------------------------------
# run: protocol loop
# ---------------------------------------------------------------------------


def run_loop(args) -> int:
    reader = sys.stdin
    line = reader.readline()
    if not line:
        return 0
    init = json.loads(line)
    if init.get("type") != "init":
        return 0
    seed = int(init.get("seed", 0))
    random.seed(seed)
    np.random.seed(seed)
    device = init.get("device", args.device) or args.device
    artifact = init.get("artifact_dir") or args.artifact_dir

    opt = Optimizer(artifact, device, seed)
    for entry in init.get("initial_observations", []):
        smi = entry["smiles"]
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        opt.add_observation(smi, float(entry["score"]))
    budget = int(init.get("budget_remaining", 290))
    opt.total_rounds = max(1, math.ceil(budget / BATCH_SIZE))
    log("run: device=%s budget=%d observations=%d flow=%s"
        % (device, budget, len(opt.observations), opt.model is not None))

    oracle_seconds = 0.0
    while True:
        if budget > 0:
            batch = opt.propose()
            if not batch:
                break
            sys.stdout.write(json.dumps({"type": "suggest", "smiles": batch},
                                        separators=(",", ":")) + "\n")
            sys.stdout.flush()
        waiting = time.monotonic()
        line = reader.readline()
        oracle_seconds += time.monotonic() - waiting
        if not line:
            break
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            break
        kind = message.get("type")
        if kind == "stop":
            jlog({"event": "final", "rounds": opt.round,
                  "optimizer_seconds": round(opt.optimizer_seconds, 1),
                  "oracle_seconds": round(oracle_seconds, 1),
                  "wall_seconds": round(opt.elapsed(), 1),
                  "evaluations_used": message.get("evaluations_used"),
                  "final_best": message.get("final_best")})
            break
        if kind == "observe":
            opt.observe(message.get("accepted", []))
            budget = int(message.get("budget_remaining", 0))
        else:
            break
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="uniform-source discrete flow optimizer")
    sub = parser.add_subparsers(dest="mode", required=True)

    prep = sub.add_parser("prepare")
    prep.add_argument("--corpus", required=True)
    prep.add_argument("--artifact-dir", required=True)
    prep.add_argument("--seed", type=int, default=0)
    prep.add_argument("--device", choices=("cpu", "cuda"), default="cpu")

    runner = sub.add_parser("run")
    runner.add_argument("--artifact-dir", required=True)
    runner.add_argument("--device", choices=("cpu", "cuda"), default="cpu")

    args = parser.parse_args(argv)
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if args.mode == "prepare":
        return run_prepare(args)
    return run_loop(args)


if __name__ == "__main__":
    raise SystemExit(main())
