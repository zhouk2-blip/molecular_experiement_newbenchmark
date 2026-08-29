#!/usr/bin/env python3
"""Hierarchical uniform-source co-flow molecular optimization.

This InVirtuoGen-family implementation represents every BRICS molecule at two
coupled levels.  An open-vocabulary content stream contains fragment-internal
SMILES tokens, generic ``<attach>`` sites, and fragment separators.  A separate
topology stream assigns paired edge labels to the attachment sites.  Attachment
topology is therefore an explicit random variable rather than an accidental
consequence of flat lexical ``[k*]`` edits.

The shared DDiT-style transformer is pretrained with uniform (never absorbing-
mask) sources at both levels.  Content, topology, fragment identity, and flow
time enter the same hidden state; separate heads predict clean internal tokens
and clean paired topology.  Sampling applies the reference discrete-flow update
simultaneously to both levels.  An exact bounded matching decoder converts the
topology posterior into a connected attachment-paired fragment tree.

Normal proposals partially re-noise both hierarchy levels of the same scored
elite and jointly re-refine them.  Connected labeled cores clamp their internal
content and incident topology while surrounding fragments remain revisable.  An
unconditional channel draws corpus-derived structural layouts but samples all
fragment content and topology de novo.  After each accepted batch, quantile-rank
advantages fine-tune both heads and the shared trunk, with paired unlabeled
anchors and the original tie guard.  The existing likelihood-weighted GP
ensemble ranks a broad co-flow pool and never constructs or steers a trajectory.

Generation accounting keeps ``raw_generated = local_invalid +
within_batch_duplicate + previously_seen + prescreened_out + emitted`` and
``total_generated = raw_generated + screened_out``.  Per-batch topology counters
make the structural co-flow's normal-path activity visible.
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
SEP = "<sep>"
ATTACH = "<attach>"
MAX_FRAGS = 5
BLOCK = 128
MAX_LABELS = 6
TOPO_NONE = 0
TOPO_SIZE = MAX_LABELS + 1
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
PRESCREEN_POOL = 64             # broad co-flow pool ranked before ten oracle calls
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


def fragments_to_tokens(frags: Sequence[str]) -> List[str]:
    tokens: List[str] = []
    for i, frag in enumerate(frags):
        if i:
            tokens.append(SEP)
        tokens.extend(TOKEN_RE.findall(frag))
    return tokens


def fragments_to_hierarchy(frags: Sequence[str]
                           ) -> Optional[Tuple[List[str], List[int]]]:
    """Split labeled fragment SMILES into content and paired-edge streams.

    Attachment isotope numbers are removed from the lexical vocabulary.  Their
    positions remain explicit generic attachment sites in ``content`` and their
    pairing labels live only in ``topology``.
    """
    content: List[str] = []
    topology: List[int] = []
    counts: collections.Counter = collections.Counter()
    for token in fragments_to_tokens(frags):
        match = DUMMY_RE.fullmatch(token)
        if match is None:
            content.append(token)
            topology.append(TOPO_NONE)
            continue
        label = int(match.group(1))
        if label < 1 or label > MAX_LABELS:
            return None
        content.append(ATTACH)
        topology.append(label)
        counts[label] += 1
    if any(count != 2 for count in counts.values()):
        return None
    n_fragments = 1 + sum(token == SEP for token in content)
    if counts and len(counts) != n_fragments - 1:
        return None
    if not counts and n_fragments != 1:
        return None
    return content, topology


def tokens_to_fragments(tokens: Sequence[str]) -> Optional[List[str]]:
    pieces: List[List[str]] = [[]]
    for tok in tokens:
        if tok == SEP:
            pieces.append([])
        else:
            pieces[-1].append(tok)
    frags = ["".join(p) for p in pieces]
    if any(not f for f in frags):
        return None
    return frags


class Vocab:
    def __init__(self, tokens: Sequence[str]):
        self.itos = list(tokens)
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}
        self.size = len(self.itos)
        self.sep_id = self.stoi[SEP]
        self.attach_id = self.stoi[ATTACH]
        self.first_lexical = max(self.sep_id, self.attach_id) + 1

    def encode(self, tokens: Sequence[str]) -> Optional[List[int]]:
        out = []
        for tok in tokens:
            idx = self.stoi.get(tok)
            if idx is None:
                return None
            out.append(idx)
        return out

    def decode(self, ids: Sequence[int]) -> List[str]:
        return [self.itos[i] for i in ids if i != PAD_ID]


def encode_fragments(frags: Sequence[str], vocab: Vocab
                     ) -> Optional[Tuple[List[int], List[int]]]:
    hierarchy = fragments_to_hierarchy(frags)
    if hierarchy is None:
        return None
    tokens, topology = hierarchy
    if not tokens or len(tokens) > BLOCK:
        return None
    content = vocab.encode(tokens)
    if content is None:
        return None
    return content, topology


def encode_molecule(smiles: str, vocab: Vocab, rng: random.Random
                    ) -> Optional[Tuple[List[int], List[int]]]:
    frags = fragment_smiles(smiles, rng)
    if not frags:
        return None
    return encode_fragments([f[0] for f in frags], vocab)


def fragment_ids(content_ids: Sequence[int], vocab: Vocab) -> List[int]:
    """Fragment-node index aligned to the flattened content stream."""
    fragment = 0
    output: List[int] = []
    for value in content_ids:
        output.append(min(fragment, MAX_FRAGS - 1))
        if int(value) == vocab.sep_id:
            fragment += 1
    return output


def topology_pairs(topology: Sequence[int]) -> Optional[Tuple[Tuple[int, int], ...]]:
    grouped: Dict[int, List[int]] = {}
    for position, raw_label in enumerate(topology):
        label = int(raw_label)
        if label > 0:
            grouped.setdefault(label, []).append(position)
    if any(len(positions) != 2 for positions in grouped.values()):
        return None
    return tuple(sorted(tuple(sorted(positions)) for positions in grouped.values()))


def attachment_bond_types(content: Sequence[int], vocab: Vocab
                          ) -> Optional[Dict[int, str]]:
    """Bond-order compatibility for every generic attachment site."""
    token_rows: List[List[Tuple[str, int]]] = [[]]
    for position, value in enumerate(content):
        token = vocab.itos[int(value)]
        if token == SEP:
            token_rows.append([])
        else:
            token_rows[-1].append((token, position))
    output: Dict[int, str] = {}
    for row in token_rows:
        text = "".join(
            ("[%d*]" % (position + 1)) if token == ATTACH else token
            for token, position in row
        )
        mol = Chem.MolFromSmiles(text)
        if mol is None:
            return None
        for atom in mol.GetAtoms():
            if atom.GetAtomicNum() != 0:
                continue
            position = int(atom.GetIsotope()) - 1
            bonds = list(atom.GetBonds())
            if position < 0 or len(bonds) != 1:
                return None
            output[position] = str(bonds[0].GetBondType())
    return output


def attachment_matching(content: Sequence[int], topology: Sequence[int], vocab: Vocab,
                        logits: Optional[np.ndarray] = None
                        ) -> Optional[Tuple[Tuple[int, int], ...]]:
    """Highest-scoring connected perfect matching of attachment sites.

    BRICS fragmentation yields at most eight sites, so exhaustive matching is
    tiny (at most 105 pairings).  Requiring a connected ``F - 1`` edge matching
    makes every decoded topology an attachment-paired fragment tree.  Posterior
    agreement across the two endpoints supplies the score; the sampled co-flow
    state breaks otherwise close ties and therefore remains causally active.
    """
    sites = [i for i, value in enumerate(content) if int(value) == vocab.attach_id]
    fragments = fragment_ids(content, vocab)
    n_fragments = 1 + sum(int(value) == vocab.sep_id for value in content)
    if n_fragments < 1 or n_fragments > MAX_FRAGS:
        return None
    if n_fragments == 1:
        return () if not sites else None
    if len(sites) != 2 * (n_fragments - 1):
        return None
    bond_types = attachment_bond_types(content, vocab)
    if bond_types is None or any(site not in bond_types for site in sites):
        return None

    def pair_score(left: int, right: int) -> float:
        sampled = (int(topology[left]) > 0
                   and int(topology[left]) == int(topology[right]))
        score = 2.0 if sampled else 0.0
        if logits is not None and logits.ndim == 2 and logits.shape[0] > right:
            joint = (np.asarray(logits[left, 1:TOPO_SIZE], dtype=np.float64)
                     + np.asarray(logits[right, 1:TOPO_SIZE], dtype=np.float64))
            if joint.size:
                maximum = float(joint.max())
                score += maximum + math.log(
                    max(1e-30, float(np.exp(joint - maximum).sum()))
                )
        return score

    best_score = -math.inf
    best_pairs: Optional[Tuple[Tuple[int, int], ...]] = None

    def connected(pairs: Sequence[Tuple[int, int]]) -> bool:
        parent = list(range(n_fragments))

        def root(value: int) -> int:
            while parent[value] != value:
                parent[value] = parent[parent[value]]
                value = parent[value]
            return value

        for left, right in pairs:
            a, b = root(fragments[left]), root(fragments[right])
            if a == b:
                return False
            parent[b] = a
        return len({root(i) for i in range(n_fragments)}) == 1

    def search(remaining: Tuple[int, ...], pairs: List[Tuple[int, int]],
               score: float) -> None:
        nonlocal best_score, best_pairs
        if not remaining:
            normalized = tuple(sorted(tuple(sorted(pair)) for pair in pairs))
            if connected(normalized) and (score > best_score or
                    (score == best_score and
                     (best_pairs is None or normalized < best_pairs))):
                best_score = score
                best_pairs = normalized
            return
        left = remaining[0]
        for offset in range(1, len(remaining)):
            right = remaining[offset]
            if (fragments[left] == fragments[right]
                    or bond_types[left] != bond_types[right]):
                continue
            rest = remaining[1:offset] + remaining[offset + 1:]
            search(rest, pairs + [(left, right)], score + pair_score(left, right))

    search(tuple(sites), [], 0.0)
    return best_pairs


def decode_sequence(ids: Sequence[int], topology: Sequence[int], vocab: Vocab,
                    topology_logits: Optional[np.ndarray] = None
                    ) -> Tuple[Optional[str], Optional[Tuple[Tuple[int, int], ...]]]:
    trimmed = [int(value) for value in ids if int(value) != PAD_ID]
    tokens = vocab.decode(trimmed)
    if not tokens:
        return None, None
    topo = [int(topology[i]) if i < len(topology) else TOPO_NONE
            for i in range(len(trimmed))]
    pairs = attachment_matching(trimmed, topo, vocab, topology_logits)
    if pairs is None:
        return None, None
    labels: Dict[int, int] = {}
    for label, (left, right) in enumerate(pairs, 1):
        labels[left] = label
        labels[right] = label
    rebuilt: List[str] = []
    for position, token in enumerate(tokens):
        if token == ATTACH:
            label = labels.get(position)
            if label is None:
                return None, None
            rebuilt.append("[%d*]" % label)
        else:
            rebuilt.append(token)
    frags = tokens_to_fragments(rebuilt)
    if frags is None or len(frags) > MAX_FRAGS:
        return None, None
    for frag in frags:
        if Chem.MolFromSmiles(frag) is None:
            return None, None
    return bridge_fragments(frags), pairs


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
# corpus preprocessing helpers (module level so that fork workers can see them)
# ---------------------------------------------------------------------------

_G: Dict[str, Any] = {}


def _worker_init(vocab_tokens: List[str], seed: int) -> None:
    _G["vocab"] = Vocab(vocab_tokens)
    _G["seed"] = seed


def _worker_chunk(job: Tuple[int, List[str]]) -> bytes:
    index, lines = job
    vocab: Vocab = _G["vocab"]
    rng = random.Random(_G["seed"] * 1000003 + index)
    rows = np.zeros((len(lines), 2, BLOCK), dtype=np.uint8)
    kept = 0
    for smi in lines:
        if "." in smi:
            continue
        encoded = encode_molecule(smi, vocab, rng)
        if encoded is None:
            continue
        content, topology = encoded
        rows[kept, 0, : len(content)] = np.asarray(content, dtype=np.uint8)
        rows[kept, 1, : len(topology)] = np.asarray(topology, dtype=np.uint8)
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
    import torch.nn.functional as F

    class Rotary(nn.Module):
        def __init__(self, dim: int, base: int = 10000):
            super().__init__()
            inv = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
            self.register_buffer("inv_freq", inv, persistent=False)
            self._cached = None

        def forward(self, length: int, device, dtype):
            if self._cached is None or self._cached[0] < length or self._cached[1] != device:
                pos = torch.arange(length, device=device).float()
                freqs = torch.outer(pos, self.inv_freq.to(device))
                self._cached = (length, device, freqs.cos(), freqs.sin())
            _, _, cos, sin = self._cached
            return (cos[:length].to(dtype)[None, :, None, :],
                    sin[:length].to(dtype)[None, :, None, :])

    def apply_rotary(x, cos, sin):
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    class WeightNorm(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))
            self.dim = dim

        def forward(self, x):
            out = F.layer_norm(x.float(), (self.dim,))
            return (out * self.weight[None, None, :]).to(x.dtype)

    class TimeEmbed(nn.Module):
        def __init__(self, hidden: int, freq_dim: int = 128):
            super().__init__()
            self.freq_dim = freq_dim
            self.mlp = nn.Sequential(
                nn.Linear(freq_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden)
            )

        def forward(self, t):
            half = self.freq_dim // 2
            freqs = torch.exp(
                -math.log(10000.0) * torch.arange(half, device=t.device).float() / half
            )
            args = (t.float() * 1000.0)[:, None] * freqs[None]
            emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
            return self.mlp(emb)

    class Block(nn.Module):
        def __init__(self, dim: int, heads: int, cond: int, dropout: float):
            super().__init__()
            self.heads = heads
            self.head_dim = dim // heads
            self.norm1 = WeightNorm(dim)
            self.qkv = nn.Linear(dim, 3 * dim, bias=False)
            self.proj = nn.Linear(dim, dim, bias=False)
            self.norm2 = WeightNorm(dim)
            self.mlp = nn.Sequential(
                nn.Linear(dim, 4 * dim), nn.GELU(approximate="tanh"), nn.Linear(4 * dim, dim)
            )
            self.ada = nn.Linear(cond, 6 * dim)
            self.ada.weight.data.zero_()
            self.ada.bias.data.zero_()
            self.dropout = dropout

        def forward(self, x, rot, c, mask):
            b, s, d = x.shape
            shift1, scale1, gate1, shift2, scale2, gate2 = self.ada(c)[:, None].chunk(6, dim=2)
            h = self.norm1(x) * (1 + scale1) + shift1
            qkv = self.qkv(h).view(b, s, 3, self.heads, self.head_dim)
            q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
            cos, sin = rot
            q = apply_rotary(q, cos, sin)
            k = apply_rotary(k, cos, sin)
            q, k, v = (t.transpose(1, 2) for t in (q, k, v))
            att = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            att = att.transpose(1, 2).reshape(b, s, d)
            x = x + gate1 * F.dropout(self.proj(att), self.dropout, self.training)
            h = self.norm2(x) * (1 + scale2) + shift2
            x = x + gate2 * F.dropout(self.mlp(h), self.dropout, self.training)
            return x

    class HierarchicalFlowNet(nn.Module):
        def __init__(self, vocab_size: int, dim: int, layers: int, heads: int,
                     cond: int = 128, dropout: float = 0.05):
            super().__init__()
            self.content_embed = nn.Embedding(vocab_size, dim)
            self.topology_embed = nn.Embedding(TOPO_SIZE, dim)
            self.fragment_embed = nn.Embedding(MAX_FRAGS, dim)
            self.input_mix = nn.Linear(3 * dim, dim, bias=False)
            self.content_time = TimeEmbed(cond)
            self.topology_time = TimeEmbed(cond)
            self.co_time = nn.Sequential(
                nn.Linear(2 * cond, cond), nn.SiLU(), nn.Linear(cond, cond)
            )
            self.rotary = Rotary(dim // heads)
            self.blocks = nn.ModuleList(
                [Block(dim, heads, cond, dropout) for _ in range(layers)]
            )
            self.norm_out = WeightNorm(dim)
            self.ada_out = nn.Linear(cond, 2 * dim)
            self.ada_out.weight.data.zero_()
            self.ada_out.bias.data.zero_()
            self.content_head = nn.Linear(dim, vocab_size)
            self.topology_head = nn.Linear(dim, TOPO_SIZE)
            self.content_head.weight.data.zero_()
            self.content_head.bias.data.zero_()
            self.topology_head.weight.data.zero_()
            self.topology_head.bias.data.zero_()

        def forward(self, content, topology, t_content, t_topology, mask,
                    fragment_index):
            # The two noised states are fused before every attention block.  A
            # topology change therefore alters the lexical posterior and vice
            # versa; this is a co-flow, not two independently decoded models.
            h = self.input_mix(torch.cat([
                self.content_embed(content),
                self.topology_embed(topology),
                self.fragment_embed(fragment_index.clamp(0, MAX_FRAGS - 1)),
            ], dim=-1))
            c = F.silu(self.co_time(torch.cat([
                self.content_time(t_content), self.topology_time(t_topology)
            ], dim=-1)))
            rot = self.rotary(content.shape[1], content.device, h.dtype)
            attn = mask[:, None, None, :]
            for block in self.blocks:
                h = block(h, rot, c, attn)
            shift, scale = self.ada_out(c)[:, None].chunk(2, dim=2)
            h = self.norm_out(h) * (1 + scale) + shift
            return self.content_head(h), self.topology_head(h)

    return HierarchicalFlowNet


def sample_path(torch, t, x0, x1):
    """Uniform-source conditional path: keep each position from the data w.p. t."""
    keep = torch.rand(x1.shape, device=x1.device) < t[:, None]
    return torch.where(keep, x1, x0), keep


def time_weight(torch, t):
    """Reference loss weighting 1 / (1 - t^2), normalized to mean one."""
    w = 1.0 / (1.0 - t * t + 0.02)
    return w / w.mean()


# ---------------------------------------------------------------------------
# prepare
# ---------------------------------------------------------------------------


def build_vocab(corpus_path: str, seed: int, scan: int = 40000) -> List[str]:
    counter: collections.Counter = collections.Counter()
    rng = random.Random(seed)
    seen = 0
    with open(corpus_path, "r", encoding="utf-8") as handle:
        for line in handle:
            smi = line.strip()
            if not smi or "." in smi:
                continue
            frags = fragment_smiles(smi, rng)
            if not frags:
                continue
            hierarchy = fragments_to_hierarchy([f[0] for f in frags])
            if hierarchy is None:
                continue
            counter.update(hierarchy[0])
            seen += 1
            if seen >= scan:
                break
    tokens = ["<pad>", SEP, ATTACH]
    forced = set(tokens)
    for tok, count in sorted(counter.items(), key=lambda kv: (-kv[1], kv[0])):
        if tok in forced:
            continue
        if count >= 5:
            tokens.append(tok)
    return tokens


def run_prepare(args) -> int:
    started = time.time()
    seed = int(args.seed)
    random.seed(seed)
    np.random.seed(seed)

    artifact = args.artifact_dir
    os.makedirs(artifact, exist_ok=True)
    device = args.device
    log("prepare: device=%s corpus=%s" % (device, args.corpus))

    vocab_tokens = build_vocab(args.corpus, seed)
    if len(vocab_tokens) > 255:
        vocab_tokens = vocab_tokens[:255]
    vocab = Vocab(vocab_tokens)
    log("prepare: vocab=%d tokens (%.1fs)" % (vocab.size, time.time() - started))

    with open(args.corpus, "r", encoding="utf-8") as handle:
        lines = [ln.strip() for ln in handle if ln.strip()]
    log("prepare: corpus rows=%d" % len(lines))

    max_rows = 1_300_000 if device == "cuda" else 200_000
    if len(lines) > max_rows:
        rng = random.Random(seed + 1)
        lines = rng.sample(lines, max_rows)

    cores = int(os.environ.get("HACO_CPU_CORES", "0") or 0)
    if cores <= 0:
        cores = min(8, os.cpu_count() or 1)
    workers = max(1, min(cores, 12))

    chunk = 2000
    jobs = [(i, lines[i * chunk:(i + 1) * chunk])
            for i in range((len(lines) + chunk - 1) // chunk)]
    frag_deadline = started + (800.0 if device == "cuda" else 400.0)

    blocks: List[np.ndarray] = []
    if workers > 1:
        import multiprocessing as mp

        ctx = mp.get_context("fork")
        with ctx.Pool(workers, initializer=_worker_init,
                      initargs=(vocab_tokens, seed)) as pool:
            for payload in pool.imap_unordered(_worker_chunk, jobs, chunksize=2):
                arr = np.frombuffer(payload, dtype=np.uint8).reshape(-1, 2, BLOCK)
                if arr.size:
                    blocks.append(arr.copy())
                if time.time() > frag_deadline:
                    pool.terminate()
                    break
    else:
        _worker_init(vocab_tokens, seed)
        for job in jobs:
            arr = np.frombuffer(_worker_chunk(job), dtype=np.uint8).reshape(-1, 2, BLOCK)
            if arr.size:
                blocks.append(arr.copy())
            if time.time() > frag_deadline:
                break

    del lines, jobs
    data = (np.concatenate(blocks, axis=0) if blocks
            else np.zeros((0, 2, BLOCK), np.uint8))
    del blocks
    log("prepare: fragmented %d sequences (%.1fs, %d workers)"
        % (data.shape[0], time.time() - started, workers))
    if data.shape[0] < 1000:
        raise RuntimeError("fragmentation produced too few sequences")

    lengths = (data[:, 0] != PAD_ID).sum(axis=1)
    hist = np.bincount(lengths, minlength=BLOCK + 1).astype(np.int64)

    rng = np.random.default_rng(seed + 7)
    anchor_idx = rng.choice(data.shape[0], size=min(40000, data.shape[0]), replace=False)
    anchor = data[anchor_idx].copy()

    torch = build_torch(device)
    torch.manual_seed(seed)
    HierarchicalFlowNet = make_model_classes(torch)

    if device == "cuda" and torch.cuda.is_available():
        dev = torch.device("cuda:0")
        torch.cuda.manual_seed_all(seed)
        dim, layers, heads, batch = 384, 12, 6, 192
        train_deadline = started + 3050.0
    else:
        dev = torch.device("cpu")
        dim, layers, heads, batch = 192, 4, 4, 64
        train_deadline = started + 1500.0

    model = HierarchicalFlowNet(vocab.size, dim, layers, heads).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    log("prepare: hierarchical co-flow dim=%d layers=%d params=%.2fM"
        % (dim, layers, n_params / 1e6))

    base_lr = 3e-4
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr, betas=(0.9, 0.98),
                            weight_decay=0.01)
    max_steps = 40000
    warmup = 400
    use_amp = dev.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp else torch.float32

    data_t = torch.from_numpy(data)
    n_rows = data_t.shape[0]
    gen = torch.Generator().manual_seed(seed + 11)
    train_start = time.time()
    span = max(60.0, train_deadline - train_start)

    model.train()
    step = 0
    running = 0.0
    while step < max_steps:
        now = time.time()
        if step % 25 == 0 and now > train_deadline:
            break
        idx = torch.randint(0, n_rows, (batch,), generator=gen)
        x1_content = data_t[idx, 0].long().to(dev)
        x1_topology = data_t[idx, 1].long().to(dev)
        token_mask = x1_content != PAD_ID
        width = max(int(token_mask.sum(dim=1).max().item()), 8)
        x1_content = x1_content[:, :width].contiguous()
        x1_topology = x1_topology[:, :width].contiguous()
        token_mask = token_mask[:, :width].contiguous()
        separator_mask = x1_content == vocab.sep_id
        attachment_mask = x1_content == vocab.attach_id
        internal_mask = token_mask & ~separator_mask & ~attachment_mask
        fragment_index = (torch.cumsum(separator_mask.long(), dim=1)
                          - separator_mask.long()).clamp(0, MAX_FRAGS - 1)

        u0 = torch.rand(1, device=dev)
        offs = torch.arange(1, batch + 1, device=dev, dtype=torch.float32) / batch
        t = ((u0 + offs) % 1.0) * 0.98
        x0_content = torch.randint(vocab.first_lexical, vocab.size,
                                   x1_content.shape, device=dev)
        xt_content, _ = sample_path(torch, t, x0_content, x1_content)
        xt_content = torch.where(internal_mask, xt_content, x1_content)
        x0_topology = torch.randint(1, TOPO_SIZE, x1_topology.shape, device=dev)
        xt_topology, _ = sample_path(torch, t, x0_topology, x1_topology)
        xt_topology = torch.where(attachment_mask, xt_topology,
                                  torch.zeros_like(xt_topology))

        progress = min(1.0, (now - train_start) / span)
        cosine = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
        lr = base_lr * min(1.0, (step + 1) / warmup) * cosine
        for group in opt.param_groups:
            group["lr"] = lr
        with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            content_logits, topology_logits = model(
                xt_content, xt_topology, t, t, token_mask, fragment_index
            )
        content_tok = torch.nn.functional.cross_entropy(
            content_logits.float().transpose(1, 2), x1_content, reduction="none"
        )
        topology_tok = torch.nn.functional.cross_entropy(
            topology_logits.float().transpose(1, 2), x1_topology, reduction="none"
        )
        weight = time_weight(torch, t)
        content_loss = (content_tok * internal_mask.float()
                        * weight[:, None]).sum() / internal_mask.sum().clamp_min(1)
        topology_loss = (topology_tok * attachment_mask.float()
                         * weight[:, None]).sum() / attachment_mask.sum().clamp_min(1)
        loss = 0.7 * content_loss + 0.3 * topology_loss
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        running += float(loss.detach())
        step += 1
        if step % 500 == 0:
            log("prepare: step %d loss %.4f lr %.2e elapsed %.0fs"
                % (step, running / 500.0, lr, time.time() - started))
            running = 0.0

    log("prepare: trained %d steps (%.1fs)" % (step, time.time() - started))

    torch.save({k: v.cpu() for k, v in model.state_dict().items()},
               os.path.join(artifact, "model.pt"))
    np.save(os.path.join(artifact, "anchor.npy"), anchor)
    np.save(os.path.join(artifact, "length_hist.npy"), hist)
    with open(os.path.join(artifact, "config.json"), "w", encoding="utf-8") as handle:
        json.dump(
            {
                "vocab": vocab_tokens,
                "dim": dim,
                "layers": layers,
                "heads": heads,
                "block": BLOCK,
                "max_frags": MAX_FRAGS,
                "hierarchy_version": 1,
                "topology_size": TOPO_SIZE,
                "device": device,
                "train_steps": step,
                "train_rows": int(n_rows),
                "seed": seed,
            },
            handle,
        )
    log("prepare: done in %.1fs" % (time.time() - started))
    return 0


# ---------------------------------------------------------------------------
# run: optimizer
# ---------------------------------------------------------------------------


class Observation:
    __slots__ = ("smiles", "score", "encodings", "frag_keys")

    def __init__(self, smiles: str, score: float):
        self.smiles = smiles
        self.score = score
        self.encodings: List[Tuple[List[int], List[int]]] = []
        self.frag_keys: List[Tuple[str, int, int]] = []


class Optimizer:
    def __init__(self, artifact_dir: str, device: str, seed: int):
        self.started = time.monotonic()
        self.device_name = device
        self.seed = seed
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)

        self.vocab: Optional[Vocab] = None
        self.block = BLOCK
        self.model = None
        self.torch = None
        self.dev = None
        self.opt = None
        self.anchor = None

        cfg: Optional[Dict[str, Any]] = None
        try:
            with open(os.path.join(artifact_dir, "config.json"), "r", encoding="utf-8") as fh:
                cfg = json.load(fh)
            if int(cfg.get("hierarchy_version", 0)) != 1:
                raise ValueError("prepared artifact is not hierarchical co-flow v1")
            self.vocab = Vocab(cfg["vocab"])
            self.block = int(cfg.get("block", BLOCK))
        except Exception as exc:            # pragma: no cover - degraded path
            cfg = None
            log("run: artifact config unavailable (%r); fragment recombination only" % (exc,))

        hist: Optional[np.ndarray]
        try:
            hist = np.load(os.path.join(artifact_dir, "length_hist.npy")).astype(np.float64)
        except Exception:
            hist = None
        if hist is None or hist.size < 13:
            hist = np.ones(self.block + 1, dtype=np.float64)
        hist = hist[: self.block + 1].copy()
        hist[:12] = 0.0
        if hist.sum() <= 0:
            hist = np.ones(self.block + 1, dtype=np.float64)
            hist[:12] = 0.0
        self.length_p = hist / hist.sum()
        self.length_v = np.arange(len(hist))

        if cfg is not None:
            try:
                self.torch = build_torch(device)
                self.torch.manual_seed(seed)
                HierarchicalFlowNet = make_model_classes(self.torch)
                if device == "cuda" and self.torch.cuda.is_available():
                    self.dev = self.torch.device("cuda:0")
                    self.torch.cuda.manual_seed_all(seed)
                else:
                    self.dev = self.torch.device("cpu")
                model = HierarchicalFlowNet(
                    self.vocab.size, int(cfg["dim"]), int(cfg["layers"]),
                    int(cfg["heads"])
                ).to(self.dev)
                state = self.torch.load(os.path.join(artifact_dir, "model.pt"),
                                        map_location="cpu", weights_only=True)
                model.load_state_dict(state)
                model.eval()
                self.model = model
                self.opt = self.torch.optim.AdamW(model.parameters(), lr=1e-4,
                                                  betas=(0.9, 0.98), weight_decay=0.0)
                anchor = np.load(os.path.join(artifact_dir, "anchor.npy"))
                if anchor.ndim != 3 or anchor.shape[1] != 2:
                    raise ValueError("paired content/topology anchors are missing")
                self.anchor = self.torch.from_numpy(anchor.astype(np.int64))
            except Exception as exc:        # pragma: no cover - degraded path
                self.model = None
                self.opt = None
                self.anchor = None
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
            for k in range(N_AUG):
                aug = random.Random(self.seed * 7919 + k * 104729 + stable)
                ids = encode_molecule(smiles, self.vocab, aug)
                if ids is not None and ids not in obs.encodings:
                    obs.encodings.append(ids)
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
        pieces = fragment_with_core(mol, core, self.rng, bonds=bonds)
        if pieces is None:
            return None
        core_frag, others = pieces
        encoded = encode_fragments([core_frag] + list(others), self.vocab)
        if encoded is None:
            return None
        content, topology = encoded
        if len(content) > self.block:
            return None
        try:
            core_end = content.index(self.vocab.sep_id)
        except ValueError:
            return None
        query_mol = core_query(mol, core)
        if query_mol is None:
            return None
        # Generic attachment carriers are part of the fixed layout.  Clamping
        # the core's lexical interior and its incident topology endpoints keeps
        # the labeled subgraph intact while the partner endpoints and every
        # surrounding fragment remain co-flow variables.
        content_clamp = [position < core_end for position in range(len(content))]
        topology_clamp = [
            position < core_end and value > TOPO_NONE
            for position, value in enumerate(topology)
        ]
        return {
            "data_content": content,
            "data_topology": topology,
            "content_clamp": content_clamp,
            "topology_clamp": topology_clamp,
            "kind": kind,
            "query": query_mol,
            "core_atoms": len(core),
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

    def sample_length(self, n: int) -> np.ndarray:
        return self.np_rng.choice(self.length_v, size=n, p=self.length_p)

    # -- flow sampling -----------------------------------------------------

    def generate(self, specs: List[Dict[str, Any]], noise: float, temperature: float):
        """Jointly sample content rows, topology rows, and topology posteriors."""
        if self.model is None or self.vocab is None or not specs:
            empty = np.zeros((0, 0), dtype=np.int64)
            return empty, empty, np.zeros((0, 0, TOPO_SIZE), dtype=np.float32)
        try:
            return self._generate(specs, noise, temperature)
        except Exception as exc:            # pragma: no cover - degraded path
            log("run: hierarchical co-flow failed (%r); falling back to recombination"
                % (exc,))
            self.model = None
            empty = np.zeros((0, 0), dtype=np.int64)
            return empty, empty, np.zeros((0, 0, TOPO_SIZE), dtype=np.float32)

    def _generate(self, specs: List[Dict[str, Any]], noise: float, temperature: float):
        torch = self.torch
        F = torch.nn.functional
        b = len(specs)
        width = max(int(s["length"]) for s in specs)
        width = max(12, min(self.block, width))
        dev = self.dev
        V = self.vocab.size

        contentn = self.np_rng.integers(
            self.vocab.first_lexical, V, size=(b, width), dtype=np.int64
        )
        topologyn = self.np_rng.integers(1, TOPO_SIZE, size=(b, width),
                                         dtype=np.int64)
        init_contentn = np.zeros((b, width), dtype=np.int64)
        init_topologyn = np.zeros((b, width), dtype=np.int64)
        content_clampn = np.zeros((b, width), dtype=bool)
        topology_clampn = np.zeros((b, width), dtype=bool)
        maskn = np.zeros((b, width), dtype=bool)
        internaln = np.zeros((b, width), dtype=bool)
        attachmentn = np.zeros((b, width), dtype=bool)
        fragmentn = np.zeros((b, width), dtype=np.int64)
        tstartn = np.zeros(b, dtype=np.float32)

        for i, spec in enumerate(specs):
            data_content = np.asarray(spec["data_content"], dtype=np.int64)
            data_topology = np.asarray(spec["data_topology"], dtype=np.int64)
            length = min(width, int(spec["length"]), len(data_content),
                         len(data_topology))
            if length <= 0:
                continue
            maskn[i, :length] = True
            layout = data_content[:length]
            structural = ((layout == self.vocab.sep_id)
                          | (layout == self.vocab.attach_id))
            attach = layout == self.vocab.attach_id
            internal = ~structural
            internaln[i, :length] = internal
            attachmentn[i, :length] = attach
            # Separators and generic attachment sites define the structural
            # carrier layout.  Their identities are fixed; the *pairing* of the
            # attachment sites is the separately refined topology state.
            contentn[i, :length] = np.where(
                structural, layout, contentn[i, :length]
            )
            topologyn[i, :length] = np.where(
                attach, topologyn[i, :length], TOPO_NONE
            )
            frag = fragment_ids(layout.tolist(), self.vocab)
            fragmentn[i, :length] = np.asarray(frag, dtype=np.int64)

            keep_t = float(spec.get("keep_t", 0.0))
            if keep_t > 0.0:
                keep_content = self.np_rng.random(length) < keep_t
                keep_topology = self.np_rng.random(length) < keep_t
                contentn[i, :length] = np.where(
                    internal & keep_content, layout, contentn[i, :length]
                )
                topologyn[i, :length] = np.where(
                    attach & keep_topology, data_topology[:length],
                    topologyn[i, :length]
                )

            raw_content_clamp = spec.get("content_clamp")
            if raw_content_clamp is not None:
                local = np.asarray(raw_content_clamp[:length], dtype=bool) & internal
                content_clampn[i, :length] = local
                init_contentn[i, :length] = layout
                contentn[i, :length] = np.where(local, layout,
                                                contentn[i, :length])
            raw_topology_clamp = spec.get("topology_clamp")
            if raw_topology_clamp is not None:
                local = np.asarray(raw_topology_clamp[:length], dtype=bool) & attach
                topology_clampn[i, :length] = local
                init_topologyn[i, :length] = data_topology[:length]
                topologyn[i, :length] = np.where(
                    local, data_topology[:length], topologyn[i, :length]
                )
            tstartn[i] = min(0.92, max(0.0, keep_t))

        contentn = np.where(maskn, contentn, PAD_ID)
        topologyn = np.where(attachmentn, topologyn, TOPO_NONE)
        x_content = torch.from_numpy(contentn).to(dev)
        x_topology = torch.from_numpy(topologyn).to(dev)
        token_mask = torch.from_numpy(maskn).to(dev)
        internal_mask = torch.from_numpy(internaln).to(dev)
        attachment_mask = torch.from_numpy(attachmentn).to(dev)
        fragment_index = torch.from_numpy(fragmentn).to(dev)
        t_start = torch.from_numpy(tstartn).to(dev)
        content_clamp = torch.from_numpy(content_clampn).to(dev)
        topology_clamp = torch.from_numpy(topology_clampn).to(dev)
        init_content = torch.from_numpy(init_contentn).to(dev)
        init_topology = torch.from_numpy(init_topologyn).to(dev)

        steps = self.flow_steps()
        dt = (1.0 - t_start) / steps
        t = t_start.clone()
        use_amp = dev.type == "cuda"
        amp_dtype = torch.bfloat16 if use_amp else torch.float32

        # no_grad (not inference_mode): the rotary cache is populated here and is
        # reused by the fine-tuning forward, which needs ordinary autograd tensors.
        terminal_topology_logits = None
        with torch.no_grad():
            for step in range(steps):
                with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    content_logits, topology_logits = self.model(
                        x_content, x_topology, t, t, token_mask, fragment_index
                    )
                content_logits = content_logits.float()
                topology_logits = topology_logits.float()
                if step == steps - 1:
                    terminal_topology_logits = topology_logits.detach()
                if noise > 0:
                    u_content = torch.rand(content_logits.shape, device=dev).clamp_(
                        1e-9, 1.0 - 1e-7
                    )
                    u_topology = torch.rand(topology_logits.shape, device=dev).clamp_(
                        1e-9, 1.0 - 1e-7
                    )
                    content_logits = content_logits - torch.log(-torch.log(u_content)) \
                        * noise * (1.0 - t)[:, None, None]
                    topology_logits = topology_logits - torch.log(-torch.log(u_topology)) \
                        * noise * (1.0 - t)[:, None, None]
                if temperature != 1.0:
                    content_logits = content_logits / temperature
                    topology_logits = topology_logits / temperature
                # Structural carrier tokens are never produced lexically, and
                # topology class zero is unavailable at attachment sites.
                content_logits[:, :, :self.vocab.first_lexical] = -torch.inf
                topology_logits[:, :, TOPO_NONE] = -torch.inf
                content_probs = torch.softmax(content_logits, dim=-1)
                topology_probs = torch.softmax(topology_logits, dim=-1)
                remain = (1.0 - t).clamp_min(1e-6)
                h = torch.minimum(ETA * dt, remain)
                coef = (h / remain).clamp(0.0, 1.0)[:, None, None]
                content_onehot = F.one_hot(x_content, V).float()
                content_mixed = (content_onehot + coef
                                 * (content_probs - content_onehot)).clamp_min(0.0)
                new_content = torch.multinomial(
                    content_mixed.view(-1, V), 1
                ).view(b, width)
                topology_onehot = F.one_hot(x_topology, TOPO_SIZE).float()
                topology_mixed = (topology_onehot + coef
                                  * (topology_probs - topology_onehot)).clamp_min(0.0)
                new_topology = torch.multinomial(
                    topology_mixed.view(-1, TOPO_SIZE), 1
                ).view(b, width)
                x_content = torch.where(internal_mask, new_content, x_content)
                x_topology = torch.where(attachment_mask, new_topology,
                                         torch.zeros_like(x_topology))
                x_content = torch.where(content_clamp, init_content, x_content)
                x_topology = torch.where(topology_clamp, init_topology, x_topology)
                t = t + dt
            x_content = torch.where(
                token_mask, x_content, torch.full_like(x_content, PAD_ID)
            )
            x_topology = torch.where(
                attachment_mask, x_topology, torch.zeros_like(x_topology)
            )
        if terminal_topology_logits is None:
            terminal_topology_logits = torch.zeros(
                (b, width, TOPO_SIZE), device=dev, dtype=torch.float32
            )
        return (x_content.cpu().numpy(), x_topology.cpu().numpy(),
                terminal_topology_logits.float().cpu().numpy())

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

        def prior_spec(source: str) -> Optional[Dict[str, Any]]:
            if self.anchor is None or int(self.anchor.shape[0]) <= 0:
                return None
            index = int(self.np_rng.integers(0, int(self.anchor.shape[0])))
            content_row = self.anchor[index, 0].numpy()
            topology_row = self.anchor[index, 1].numpy()
            length = int(np.count_nonzero(content_row))
            if length <= 0:
                return None
            return {
                "length": length,
                "data_content": content_row[:length].astype(np.int64).tolist(),
                "data_topology": topology_row[:length].astype(np.int64).tolist(),
                "keep_t": 0.0,
                "source": source,
            }

        if force_prior or regime == "blind" or not elites:
            for _ in range(n):
                spec = prior_spec("prior")
                if spec is not None:
                    specs.append(spec)
            return specs
        weights = self.mixture(regime, has_core)
        keys = list(weights.keys())
        probs = [weights[k] for k in keys]
        for _ in range(n):
            source = self.rng.choices(keys, weights=probs, k=1)[0]
            if source == "prior":
                spec = prior_spec("prior")
                if spec is not None:
                    specs.append(spec)
                    continue
            if source == "constrained":
                con = self.core_constraint(elites)
                if con is not None:
                    t_keep = lo + (hi - lo) * self.rng.random()
                    spec = {
                        "length": len(con["data_content"]),
                        "data_content": con["data_content"],
                        "data_topology": con["data_topology"],
                        "content_clamp": con["content_clamp"],
                        "topology_clamp": con["topology_clamp"],
                        "keep_t": t_keep,
                        "source": "constrained",
                        "core_query": con["query"],
                        "core_kind": con["kind"],
                    }
                    specs.append(spec)
                    continue
            parent = self.pick_parent(elites)
            content, topology = self.rng.choice(parent.encodings)
            t_keep = lo + (hi - lo) * self.rng.random()
            specs.append({
                "length": len(content),
                "data_content": content,
                "data_topology": topology,
                "keep_t": t_keep,
                "source": "renoise",
            })
        return specs

    def prior_specs(self, n: int) -> List[Dict[str, Any]]:
        if self.anchor is None or int(self.anchor.shape[0]) <= 0:
            return []
        specs: List[Dict[str, Any]] = []
        for _ in range(n):
            index = int(self.np_rng.integers(0, int(self.anchor.shape[0])))
            content_row = self.anchor[index, 0].numpy()
            topology_row = self.anchor[index, 1].numpy()
            length = int(np.count_nonzero(content_row))
            if length <= 0:
                continue
            specs.append({
                "length": length,
                "data_content": content_row[:length].astype(np.int64).tolist(),
                "data_topology": topology_row[:length].astype(np.int64).tolist(),
                "keep_t": 0.0,
                "source": "fallback",
            })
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
        deferred: List[Tuple[str, Dict[str, Any]]] = []
        deferred_used = 0

        def offer(smi: Optional[str], source: str, fallback: bool, cap: float,
                  allow_seen: bool = False) -> bool:
            """Push one raw candidate through the local validation funnel."""
            st["raw"] += 1
            if fallback:
                st["fb_raw"] += 1
            if smi is None:
                st["invalid"] += 1
                return False
            mol = Chem.MolFromSmiles(smi)
            if mol is None:
                st["invalid"] += 1
                return False
            smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
            if smi in self.seen and not allow_seen:
                st["previously_seen"] += 1
                return False
            if smi in pool_set:
                st["within_batch"] += 1
                return False
            if cap < 1.0 and pool_fps:
                fp = self.fingerprint(smi)
                if fp is not None:
                    if max(DataStructs.BulkTanimotoSimilarity(fp, pool_fps)) > cap:
                        st["within_batch"] += 1
                        st["near_duplicate"] += 1
                        return False
                    pool_fps.append(fp)
            elif cap < 1.0:
                fp = self.fingerprint(smi)
                if fp is not None:
                    pool_fps.append(fp)
            pool.append(smi)
            pool_sources.append(source)
            pool_set.add(smi)
            return True

        def consume(content_rows, topology_rows, topology_logits, specs,
                    fallback: bool, cap: float) -> int:
            examined = 0
            for row_index, (content_row, topology_row, spec) in enumerate(
                    zip(content_rows, topology_rows, specs)):
                if len(pool) >= PRESCREEN_POOL:
                    break
                examined += 1
                length = min(int(spec["length"]), len(content_row), len(topology_row))
                ids = [int(value) for value in content_row[:length]]
                topo = [int(value) for value in topology_row[:length]]
                posterior = (topology_logits[row_index, :length]
                             if row_index < len(topology_logits) else None)
                if self.vocab is not None:
                    smi, pairs = decode_sequence(ids, topo, self.vocab, posterior)
                else:
                    smi, pairs = None, None
                if pairs is not None:
                    st["topology_decoded"] += 1
                    reference = topology_pairs(spec["data_topology"][:length])
                    if float(spec.get("keep_t", 0.0)) > 0.0 and reference:
                        st["topology_compared"] += 1
                        if pairs != reference:
                            st["topology_rewired"] += 1
                        else:
                            st["topology_preserved"] += 1
                query = None if fallback else spec.get("core_query")
                if query is not None and smi is not None and not self.core_ok(smi, query):
                    st["core_rejected"] += 1
                    if len(deferred) < MAX_DEFERRED:
                        deferred.append((smi, dict(spec)))
                    else:
                        st["screened_out"] += 1
                    continue
                if query is not None and smi is not None:
                    st["core_kept"] += 1
                    kinds[spec.get("core_kind", "core")] += 1
                source = "fallback" if fallback else spec["source"]
                offer(smi, source, fallback,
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
            content_rows, topology_rows, topology_logits = self.generate(
                specs, noise=1.0 if force_prior else noise, temperature=1.0
            )
            passes += 1
            if len(content_rows) == 0:
                break
            examined = consume(content_rows, topology_rows, topology_logits,
                               specs, False, SIM_CAP)
            st["screened_out"] += max(0, len(content_rows) - examined)
            if self.elapsed() > 3200:
                break

        # core-losing constrained candidates are still valid flow proposals: use
        # them before falling back to the unconditional prior.
        while len(pool) < PRESCREEN_POOL and deferred_used < len(deferred):
            smi, _origin_spec = deferred[deferred_used]
            deferred_used += 1
            offer(smi, "constrained_offcore", False, SIM_CAP)

        fb_passes = 0
        while len(pool) < PRESCREEN_POOL and fb_passes < MAX_FALLBACK_PASSES:
            fb_passes += 1
            specs = self.prior_specs(self.pool_size())
            content_rows, topology_rows, topology_logits = self.generate(
                specs, noise=1.0, temperature=1.0 + 0.1 * fb_passes
            )
            if len(content_rows) == 0:
                break
            examined = consume(content_rows, topology_rows, topology_logits,
                               specs, True, 1.0)
            st["screened_out"] += max(0, len(content_rows) - examined)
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

        # Deferred core-losing co-flow states that were never needed did not enter
        # the canonical validation funnel.
        for _smi, _spec in deferred[deferred_used:]:
            st["screened_out"] += 1

        selected = self.prescreen(pool)
        emitted = [pool[index] for index in selected]
        selected_sources = [pool_sources[index] for index in selected]
        sources = collections.Counter(selected_sources)
        all_sources = collections.Counter(pool_sources)
        st["prescreened_out"] = max(0, len(pool) - len(emitted))
        fb_emitted = sum(
            count for src, count in sources.items()
            if src in FALLBACK_SOURCES
        )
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
        topology_fields = (
            "topology_decoded", "topology_compared", "topology_rewired",
            "topology_preserved",
        )
        for key in topology_fields:
            self.cum[key] += int(st[key])
        self.batch_index += 1
        self.dup_rate = (st["previously_seen"] + st["within_batch"]) \
            / max(1, st["raw"])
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
            "mcs_available": bool(self._mcs_query is not None),
            "n_elites": len(elites),
            "degenerate_previous": bool(self.degenerate_last),
            "near_duplicate": int(st["near_duplicate"]),
            "emitted_fallback": int(fb_emitted),
            "hierarchy": "attachment_graph_plus_open_content",
            "coflow_pool": int(len(pool)),
            "topology_decoded": int(st["topology_decoded"]),
            "topology_compared": int(st["topology_compared"]),
            "topology_rewired": int(st["topology_rewired"]),
            "topology_preserved": int(st["topology_preserved"]),
            "topology_rewire_rate": round(
                st["topology_rewired"] / max(1, st["topology_compared"]), 6
            ),
            "cumulative_topology": {
                key: int(self.cum[key]) for key in topology_fields
            },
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
        # a fully uninformative history reverts sampling to prior + length diversity.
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
        content_losses = 0.0
        topology_losses = 0.0
        done = 0
        try:
            for _ in range(steps):
                rows: List[Tuple[List[int], List[int]]] = []
                w: List[float] = []
                for obs, adv in weighted:
                    rows.append(self.rng.choice(obs.encodings))
                    w.append(adv)
                width = max(len(content) for content, _topology in rows)
                anchor_rows = None
                if anchor_n:
                    idx = self.np_rng.integers(0, self.anchor.shape[0], size=anchor_n)
                    anchor_rows = self.anchor[idx]
                    width = max(
                        width,
                        int((anchor_rows[:, 0] != PAD_ID).sum(dim=1).max().item()),
                    )
                width = max(8, min(width, self.block))
                b = len(rows) + anchor_n
                x1_content = torch.zeros((b, width), dtype=torch.long)
                x1_topology = torch.zeros((b, width), dtype=torch.long)
                for i, (content, topology) in enumerate(rows):
                    content_seg = content[:width]
                    topology_seg = topology[:width]
                    x1_content[i, :len(content_seg)] = torch.tensor(
                        content_seg, dtype=torch.long
                    )
                    x1_topology[i, :len(topology_seg)] = torch.tensor(
                        topology_seg, dtype=torch.long
                    )
                if anchor_n:
                    x1_content[len(rows):] = anchor_rows[:, 0, :width]
                    x1_topology[len(rows):] = anchor_rows[:, 1, :width]
                weights = torch.tensor(w + [lam] * anchor_n, dtype=torch.float32)
                x1_content = x1_content.to(dev)
                x1_topology = x1_topology.to(dev)
                weights = weights.to(dev)
                token_mask = x1_content != PAD_ID
                keep_any = token_mask.any(dim=1)
                if not bool(keep_any.all()):
                    x1_content = x1_content[keep_any]
                    x1_topology = x1_topology[keep_any]
                    weights = weights[keep_any]
                    token_mask = token_mask[keep_any]
                bb = int(x1_content.shape[0])
                if bb == 0:
                    break
                separator_mask = x1_content == self.vocab.sep_id
                attachment_mask = x1_content == self.vocab.attach_id
                internal_mask = token_mask & ~separator_mask & ~attachment_mask
                fragment_index = (torch.cumsum(separator_mask.long(), dim=1)
                                  - separator_mask.long()).clamp(0, MAX_FRAGS - 1)
                u0 = torch.rand(1, device=dev)
                offs = torch.arange(1, bb + 1, device=dev, dtype=torch.float32) / bb
                t = ((u0 + offs) % 1.0) * 0.98
                x0_content = torch.randint(
                    self.vocab.first_lexical, self.vocab.size,
                    x1_content.shape, device=dev
                )
                xt_content, _ = sample_path(torch, t, x0_content, x1_content)
                xt_content = torch.where(internal_mask, xt_content, x1_content)
                x0_topology = torch.randint(
                    1, TOPO_SIZE, x1_topology.shape, device=dev
                )
                xt_topology, _ = sample_path(torch, t, x0_topology, x1_topology)
                xt_topology = torch.where(
                    attachment_mask, xt_topology, torch.zeros_like(xt_topology)
                )
                with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    content_logits, topology_logits = self.model(
                        xt_content, xt_topology, t, t, token_mask, fragment_index
                    )
                content_tok = torch.nn.functional.cross_entropy(
                    content_logits.float().transpose(1, 2), x1_content,
                    reduction="none"
                )
                topology_tok = torch.nn.functional.cross_entropy(
                    topology_logits.float().transpose(1, 2), x1_topology,
                    reduction="none"
                )
                tw = time_weight(torch, t)
                per_content = (content_tok * internal_mask.float()).sum(dim=1) \
                    / internal_mask.float().sum(dim=1).clamp_min(1.0)
                per_topology = (topology_tok * attachment_mask.float()).sum(dim=1) \
                    / attachment_mask.float().sum(dim=1).clamp_min(1.0)
                has_topology = attachment_mask.any(dim=1)
                per_seq = torch.where(
                    has_topology,
                    0.7 * per_content + 0.3 * per_topology,
                    per_content,
                )
                loss = (per_seq * weights * tw).sum() / weights.sum().clamp_min(1e-6)
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.opt.step()
                losses += float(loss.detach())
                content_losses += float(per_content.mean().detach())
                if bool(has_topology.any()):
                    topology_losses += float(per_topology[has_topology].mean().detach())
                done += 1
        except Exception as exc:             # pragma: no cover - degraded path
            log("run: fine-tuning failed (%r); continuing with the frozen flow" % (exc,))
        self.model.eval()
        jlog({"event": "finetune", "batch": self.batch_index, "steps": done,
              "elites": len(weighted), "loss": round(losses / max(1, done), 4),
              "content_loss": round(content_losses / max(1, done), 4),
              "topology_loss": round(topology_losses / max(1, done), 4),
              "updated_levels": ["fragment_content", "attachment_topology"],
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
    log("run: device=%s budget=%d observations=%d hierarchical_coflow=%s"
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
    parser = argparse.ArgumentParser(
        description="hierarchical uniform-source discrete co-flow optimizer"
    )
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
