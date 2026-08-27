#!/usr/bin/env python3
"""MARS-style adaptive fragment MCMC with task-local posterior tempering.

Preparation learns only an edit proposal from unlabeled corpus structures and
stores a BRICS fragment prior.  Corpus molecules are never retained.  At run
time sixteen persistent replicas explore newly assembled molecules with
reversible add/delete/replace kernels.  A frozen proposal snapshot supplies
the forward and reverse probabilities for every trace; accepted and rejected
moves train the proposal only between oracle batches.  Six task-local
Tanimoto-GP posteriors provide independent tempered replica targets and rank
the generated trace by expected improvement and fingerprint diversity.

The adaptive edit mechanism follows MARS (https://openreview.net/forum?id=kHSu4ebxFXY)
and its reference implementation
(https://github.com/bytedance/markov-molecular-sampling).
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
from scipy.linalg import solve_triangular
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, BRICS, MACCSkeys, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

BATCH_SIZE = 10
NUM_REPLICAS = 16
BASE_MOVES = 24
TOTAL_MOVES = 768
EXTRA_MOVES = TOTAL_MOVES - NUM_REPLICAS * BASE_MOVES
MAX_HEAVY = 64
MAX_FRAGMENT_HEAVY = 16
MAX_VOCAB = 192
GP_NOISE = 0.10
GP_JITTER = 1e-6
GP_KINDS = ("ecfp", "fcfp", "rdk", "atom_pair", "torsion", "maccs")
ALLOWED_ATOMS = frozenset((5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53))
ACTION_ADD, ACTION_DELETE, ACTION_REPLACE = 0, 1, 2
ACTION_NAMES = ("add", "delete", "replace")


def log(message: str) -> None:
    sys.stderr.write(message + "\n")
    sys.stderr.flush()


def jlog(payload: Dict[str, Any]) -> None:
    sys.stderr.write(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")
    sys.stderr.flush()


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def canonical_mol(mol, proposal: bool = True) -> Optional[Tuple[str, Any]]:
    try:
        Chem.SanitizeMol(mol)
        if len(Chem.GetMolFrags(mol)) != 1:
            return None
        heavy = mol.GetNumHeavyAtoms()
        if heavy < 2 or (proposal and heavy > MAX_HEAVY):
            return None
        if any(atom.GetAtomicNum() not in ALLOWED_ATOMS for atom in mol.GetAtoms()):
            return None
        text = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        if Chem.MolFromSmiles(text) is None:
            return None
        # Keep the sanitized input atom order: edit kernels use its attachment
        # indices.  The string is nevertheless canonical and is the identity
        # used by all duplicate checks.
        return text, mol
    except Exception:
        return None


def canonicalize(smiles: str, proposal: bool = True) -> Optional[str]:
    try:
        mol = Chem.MolFromSmiles(str(smiles))
        if mol is None:
            return None
        row = canonical_mol(mol, proposal=proposal)
        return None if row is None else row[0]
    except Exception:
        return None


def _normal_fragment(mol) -> Optional[str]:
    """Canonical single-port fragment; isotope labels are deliberately erased."""
    try:
        dummies = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
        if len(dummies) != 1 or mol.GetNumHeavyAtoms() > MAX_FRAGMENT_HEAVY:
            return None
        for atom in dummies:
            atom.SetIsotope(0)
            atom.SetAtomMapNum(0)
            atom.SetNoImplicit(True)
        Chem.SanitizeMol(mol)
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    except Exception:
        return None


def _strip_dummy(fragment_mol) -> Optional[Tuple[Any, int]]:
    try:
        dummies = [a.GetIdx() for a in fragment_mol.GetAtoms() if a.GetAtomicNum() == 0]
        if len(dummies) != 1:
            return None
        dummy = dummies[0]
        neighbors = [a.GetIdx() for a in fragment_mol.GetAtomWithIdx(dummy).GetNeighbors()]
        if len(neighbors) != 1:
            return None
        site = neighbors[0]
        editable = Chem.RWMol(fragment_mol)
        editable.RemoveAtom(dummy)
        if dummy < site:
            site -= 1
        result = editable.GetMol()
        Chem.SanitizeMol(result)
        return result, site
    except Exception:
        return None


def fragment_core(fragment: str) -> Optional[str]:
    mol = Chem.MolFromSmiles(fragment)
    stripped = None if mol is None else _strip_dummy(mol)
    if stripped is None:
        return None
    row = canonical_mol(stripped[0])
    return None if row is None else row[0]


def attachment_sites(mol) -> List[int]:
    sites: List[int] = []
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() not in ALLOWED_ATOMS or atom.GetIsAromatic():
            # Aromatic carbon/nitrogen with a hydrogen is also a legal single bond site.
            if not atom.GetIsAromatic():
                continue
        if atom.GetTotalNumHs() > 0 and atom.GetAtomicNum() not in (9, 17, 35, 53):
            sites.append(atom.GetIdx())
    return sites


def attach_fragment(base_mol, base_site: int, fragment: str) -> Optional[Tuple[str, Any]]:
    try:
        if base_site not in attachment_sites(base_mol):
            return None
        frag = Chem.MolFromSmiles(fragment)
        if frag is None:
            return None
        dummies = [a.GetIdx() for a in frag.GetAtoms() if a.GetAtomicNum() == 0]
        if len(dummies) != 1:
            return None
        dummy = dummies[0]
        neighbors = [a.GetIdx() for a in frag.GetAtomWithIdx(dummy).GetNeighbors()]
        if len(neighbors) != 1:
            return None
        neighbor = neighbors[0]
        offset = base_mol.GetNumAtoms()
        editable = Chem.RWMol(Chem.CombineMols(base_mol, frag))
        editable.AddBond(int(base_site), offset + neighbor, Chem.BondType.SINGLE)
        editable.RemoveAtom(offset + dummy)
        return canonical_mol(editable.GetMol())
    except Exception:
        return None


@dataclass(frozen=True)
class Deletion:
    product: str
    fragment: str
    site: int


def deletion_candidates(mol, vocabulary: frozenset[str]) -> List[Deletion]:
    output: List[Deletion] = []
    try:
        for bond in mol.GetBonds():
            if bond.GetBondType() != Chem.BondType.SINGLE or bond.IsInRing():
                continue
            broken = Chem.FragmentOnBonds(
                mol, [bond.GetIdx()], addDummies=True, dummyLabels=[(0, 0)]
            )
            pieces = Chem.GetMolFrags(broken, asMols=True, sanitizeFrags=True)
            if len(pieces) != 2:
                continue
            for removed_i in (0, 1):
                removed = Chem.Mol(pieces[removed_i])
                retained = Chem.Mol(pieces[1 - removed_i])
                fragment = _normal_fragment(removed)
                if fragment is None or fragment not in vocabulary:
                    continue
                stripped = _strip_dummy(retained)
                if stripped is None or stripped[0].GetNumHeavyAtoms() < 2:
                    continue
                row = canonical_mol(stripped[0])
                if row is None or stripped[1] not in attachment_sites(row[1]):
                    continue
                # MolToSmiles does not mutate atom order, so the stripped site remains valid.
                output.append(Deletion(row[0], fragment, int(stripped[1])))
    except Exception:
        return []
    return output


def replacement_result(state: str, deletion: Deletion, new_fragment: str) -> Optional[Tuple[str, Any]]:
    """Apply the deterministic reverse-compatible site for a replace path."""
    base = Chem.MolFromSmiles(deletion.product)
    if base is None:
        return None
    compatible = []
    for site in attachment_sites(base):
        old = attach_fragment(base, site, deletion.fragment)
        if old is not None and old[0] == state:
            compatible.append(site)
    if not compatible:
        return None
    return attach_fragment(base, min(compatible), new_fragment)


def extract_fragments(smiles: str) -> List[str]:
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or mol.GetNumHeavyAtoms() > MAX_HEAVY:
            return []
        broken = BRICS.BreakBRICSBonds(mol)
        pieces = Chem.GetMolFrags(broken, asMols=True, sanitizeFrags=True)
        answer = []
        for piece in pieces:
            value = _normal_fragment(Chem.Mol(piece))
            if value is not None:
                answer.append(value)
        return answer
    except Exception:
        return []


# ---------------------------------------------------------------------------
# Behavior-cloned graph edit proposal
# ---------------------------------------------------------------------------

ATOM_TYPES = (5, 6, 7, 8, 9, 14, 15, 16, 17, 35, 53)
ATOM_INDEX = {value: index + 1 for index, value in enumerate(ATOM_TYPES)}


def graph_tensor(smiles: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("invalid graph")
    atoms = []
    for atom in mol.GetAtoms():
        atoms.append([
            ATOM_INDEX.get(atom.GetAtomicNum(), 0),
            int(atom.GetIsAromatic()),
            min(5, atom.GetDegree()),
            min(4, atom.GetTotalNumHs()),
            int(atom.GetFormalCharge()) + 3,
        ])
    edges: List[Tuple[int, int]] = []
    bond_types: List[int] = []
    bond_map = {
        Chem.BondType.SINGLE: 0, Chem.BondType.DOUBLE: 1,
        Chem.BondType.TRIPLE: 2, Chem.BondType.AROMATIC: 3,
    }
    for bond in mol.GetBonds():
        a, b = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        kind = bond_map.get(bond.GetBondType(), 0)
        edges.extend(((a, b), (b, a)))
        bond_types.extend((kind, kind))
    if edges:
        edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()
        edge_type = torch.tensor(bond_types, dtype=torch.long)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        edge_type = torch.empty((0,), dtype=torch.long)
    return torch.tensor(atoms, dtype=torch.long), edge_index, edge_type


def batch_graphs(smiles: Sequence[str], device: torch.device):
    atom_rows, edge_rows, edge_types, owners = [], [], [], []
    offset = 0
    for owner, text in enumerate(smiles):
        atoms, edges, kinds = graph_tensor(text)
        atom_rows.append(atoms)
        if edges.shape[1]:
            edge_rows.append(edges + offset)
            edge_types.append(kinds)
        owners.append(torch.full((atoms.shape[0],), owner, dtype=torch.long))
        offset += atoms.shape[0]
    atom_tensor = torch.cat(atom_rows, 0).to(device)
    edge_tensor = torch.cat(edge_rows, 1).to(device) if edge_rows else torch.empty((2, 0), dtype=torch.long, device=device)
    type_tensor = torch.cat(edge_types, 0).to(device) if edge_types else torch.empty((0,), dtype=torch.long, device=device)
    owner_tensor = torch.cat(owners, 0).to(device)
    return atom_tensor, edge_tensor, type_tensor, owner_tensor, len(smiles)


class EditPolicy(torch.nn.Module):
    def __init__(self, vocab_size: int, hidden: int = 64):
        super().__init__()
        self.atom = torch.nn.Embedding(32, hidden)
        self.aromatic = torch.nn.Embedding(2, hidden)
        self.degree = torch.nn.Embedding(6, hidden)
        self.hydrogens = torch.nn.Embedding(5, hidden)
        self.charge = torch.nn.Embedding(7, hidden)
        self.bond = torch.nn.Embedding(4, hidden)
        self.layers = torch.nn.ModuleList([
            torch.nn.Sequential(torch.nn.Linear(2 * hidden, hidden), torch.nn.SiLU(), torch.nn.Linear(hidden, hidden))
            for _ in range(2)
        ])
        self.action_head = torch.nn.Sequential(torch.nn.Linear(hidden, hidden), torch.nn.SiLU(), torch.nn.Linear(hidden, 3))
        self.fragment_head = torch.nn.Sequential(torch.nn.Linear(hidden, hidden), torch.nn.SiLU(), torch.nn.Linear(hidden, vocab_size))

    def forward(self, atoms, edge_index, edge_type, owner, n_graphs):
        h = (self.atom(atoms[:, 0]) + self.aromatic(atoms[:, 1]) +
             self.degree(atoms[:, 2]) + self.hydrogens(atoms[:, 3]) +
             self.charge(atoms[:, 4].clamp(0, 6)))
        for layer in self.layers:
            aggregate = torch.zeros_like(h)
            if edge_index.shape[1]:
                source, target = edge_index[0], edge_index[1]
                aggregate.index_add_(0, target, h[source] + self.bond(edge_type))
            h = h + layer(torch.cat((h, aggregate), dim=1))
        pooled = torch.zeros((n_graphs, h.shape[1]), dtype=h.dtype, device=h.device)
        pooled.index_add_(0, owner, h)
        counts = torch.bincount(owner, minlength=n_graphs).to(h.dtype).unsqueeze(1).clamp_min(1)
        pooled = pooled / counts
        return self.action_head(pooled), self.fragment_head(pooled)


def policy_outputs(model: EditPolicy, smiles: Sequence[str], device: torch.device, prior: np.ndarray):
    if not smiles:
        return []
    atoms, edges, kinds, owners, count = batch_graphs(smiles, device)
    with torch.no_grad():
        action_logits, fragment_logits = model(atoms, edges, kinds, owners, count)
        actions = torch.softmax(action_logits.float(), 1).cpu().numpy()
        fragments = torch.softmax(fragment_logits.float(), 1).cpu().numpy()
    actions = 0.90 * actions + 0.10 / 3.0
    fragments = 0.85 * fragments + 0.15 * prior[None, :]
    actions /= actions.sum(1, keepdims=True)
    fragments /= fragments.sum(1, keepdims=True)
    return [(actions[i], fragments[i]) for i in range(len(smiles))]


def _weighted_choice(rng: np.random.Generator, probabilities: np.ndarray) -> int:
    values = np.asarray(probabilities, dtype=float)
    values = np.maximum(values, 1e-12)
    values /= values.sum()
    return int(rng.choice(len(values), p=values))


# ---------------------------------------------------------------------------
# Six-fingerprint task-local Tanimoto Gaussian processes
# ---------------------------------------------------------------------------

def fingerprint(mol, kind: str) -> np.ndarray:
    if kind == "ecfp":
        bit = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024)
    elif kind == "fcfp":
        bit = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024, useFeatures=True)
    elif kind == "rdk":
        bit = Chem.RDKFingerprint(mol, fpSize=1024)
    elif kind == "atom_pair":
        bit = rdMolDescriptors.GetHashedAtomPairFingerprintAsBitVect(mol, nBits=1024)
    elif kind == "torsion":
        bit = rdMolDescriptors.GetHashedTopologicalTorsionFingerprintAsBitVect(mol, nBits=1024)
    else:
        bit = MACCSkeys.GenMACCSKeys(mol)
    array = np.zeros((bit.GetNumBits(),), dtype=np.float64)
    DataStructs.ConvertToNumpyArray(bit, array)
    return array


def tanimoto_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    intersection = a @ b.T
    denominator = a.sum(1)[:, None] + b.sum(1)[None, :] - intersection
    return intersection / np.maximum(denominator, 1.0)


@dataclass
class GPModel:
    kind: str
    train: np.ndarray
    chol: np.ndarray
    alpha: np.ndarray
    center: float
    scale: float

    def predict(self, query: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        cross = tanimoto_matrix(query, self.train)
        mean = self.center + self.scale * (cross @ self.alpha)
        solved = solve_triangular(self.chol, cross.T, lower=True, check_finite=False)
        variance = np.maximum(1e-8, 1.0 - np.sum(solved * solved, axis=0))
        return mean, (self.scale ** 2) * variance


class Posterior:
    def __init__(self):
        self.models: List[GPModel] = []
        self.log_weights = np.zeros(len(GP_KINDS), dtype=float)
        self.weights = np.full(len(GP_KINDS), 1.0 / len(GP_KINDS))
        self.cache: Dict[Tuple[str, str], np.ndarray] = {}
        self.prediction_cache: Dict[Tuple[int, str], Tuple[float, float]] = {}
        self.best = 0.0

    def fp(self, smiles: str, kind: str) -> np.ndarray:
        key = (smiles, kind)
        if key not in self.cache:
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                raise ValueError(smiles)
            self.cache[key] = fingerprint(mol, kind)
        return self.cache[key]

    def _normalize_weights(self) -> None:
        shifted = self.log_weights - np.max(self.log_weights)
        raw = np.exp(np.clip(shifted, -40, 0))
        raw /= raw.sum()
        self.weights = 0.90 * raw + 0.10 / len(raw)
        self.weights /= self.weights.sum()

    def prequential(self, new_rows: Sequence[Tuple[str, float]]) -> None:
        if not self.models or not new_rows:
            return
        actual = np.asarray([score for _, score in new_rows], dtype=float)
        for index, model in enumerate(self.models):
            query = np.stack([self.fp(text, model.kind) for text, _ in new_rows])
            mean, variance = model.predict(query)
            total_var = variance + (GP_NOISE * model.scale) ** 2 + 1e-8
            likelihood = -0.5 * np.mean(np.log(2 * math.pi * total_var) + (actual - mean) ** 2 / total_var)
            self.log_weights[index] += float(np.clip(likelihood, -20, 5))
        self._normalize_weights()

    def fit(self, rows: Sequence[Tuple[str, float]]) -> None:
        if not rows:
            return
        y = np.asarray([score for _, score in rows], dtype=float)
        center = float(np.mean(y))
        scale = max(float(np.std(y)), 0.05)
        standardized = (y - center) / scale
        models = []
        for kind in GP_KINDS:
            train = np.stack([self.fp(text, kind) for text, _ in rows])
            kernel = tanimoto_matrix(train, train)
            kernel.flat[:: len(rows) + 1] += GP_NOISE ** 2 + GP_JITTER
            jitter = GP_JITTER
            for _ in range(5):
                try:
                    chol = np.linalg.cholesky(kernel)
                    break
                except np.linalg.LinAlgError:
                    jitter *= 10
                    kernel.flat[:: len(rows) + 1] += jitter
            else:
                chol = np.linalg.cholesky(kernel + np.eye(len(rows)) * 1e-2)
            alpha = np.linalg.solve(chol.T, np.linalg.solve(chol, standardized))
            models.append(GPModel(kind, train, chol, alpha, center, scale))
        self.models = models
        self.prediction_cache.clear()
        self.best = float(np.max(y))
        self._normalize_weights()

    def model_prediction(self, smiles: str, model_index: int) -> Tuple[float, float]:
        key = (int(model_index), smiles)
        if key in self.prediction_cache:
            return self.prediction_cache[key]
        model = self.models[model_index]
        query = self.fp(smiles, model.kind)[None, :]
        mean, variance = model.predict(query)
        value = (float(mean[0]), float(variance[0]))
        self.prediction_cache[key] = value
        return value

    def expected_improvement(self, smiles: str) -> float:
        total = 0.0
        for weight, model in zip(self.weights, self.models):
            query = self.fp(smiles, model.kind)[None, :]
            mean, variance = model.predict(query)
            sigma = math.sqrt(max(float(variance[0]), 1e-12))
            delta = float(mean[0]) - self.best
            z = delta / sigma
            cdf = 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))
            pdf = math.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
            total += float(weight) * (delta * cdf + sigma * pdf)
        return max(0.0, total)

    def expected_improvements(self, smiles: Sequence[str]) -> np.ndarray:
        """Vectorized ensemble EI for a generated trace."""
        if not smiles:
            return np.empty((0,), dtype=float)
        total = np.zeros(len(smiles), dtype=float)
        for weight, model in zip(self.weights, self.models):
            query = np.stack([self.fp(text, model.kind) for text in smiles])
            mean, variance = model.predict(query)
            sigma = np.sqrt(np.maximum(variance, 1e-12))
            delta = mean - self.best
            z = delta / sigma
            cdf = np.asarray([0.5 * (1.0 + math.erf(float(value) / math.sqrt(2.0))) for value in z])
            pdf = np.exp(-0.5 * z * z) / math.sqrt(2.0 * math.pi)
            total += float(weight) * (delta * cdf + sigma * pdf)
        return np.maximum(total, 0.0)


# ---------------------------------------------------------------------------
# Reversible fragment kernels and persistent replicas
# ---------------------------------------------------------------------------

@dataclass
class Replica:
    smiles: str
    temperature: float
    model_index: int = 0
    draw_seed: int = 0
    stalled: int = 0
    valid_moves: int = 0
    accepted_moves: int = 0


@dataclass
class Proposal:
    current: str
    candidate: str
    action: int
    fragment_index: int
    fragment: str
    log_forward: float
    base: Optional[str] = None
    old_fragment: Optional[str] = None


@dataclass
class ReplayRow:
    state: str
    action: int
    fragment_index: int
    accepted: bool
    improvement: float


@dataclass
class TraceRow:
    smiles: str
    source: int
    accepted: bool
    action: int


def normal01(seed: int, smiles: str) -> float:
    digest = hashlib.blake2b((str(seed) + "|" + smiles).encode(), digest_size=8).digest()
    integer = int.from_bytes(digest, "little")
    u1 = (integer + 0.5) / float(2 ** 64)
    digest2 = hashlib.blake2b(digest, digest_size=8).digest()
    u2 = (int.from_bytes(digest2, "little") + 0.5) / float(2 ** 64)
    return math.sqrt(-2.0 * math.log(max(u1, 1e-15))) * math.cos(2 * math.pi * u2)


class MARSOptimizer:
    def __init__(self, artifact_dir: str, device: str, seed: int):
        if device != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("run requires the leased CUDA device")
        self.device = torch.device("cuda:0")
        self.seed = int(seed)
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        payload = json.loads((Path(artifact_dir) / "fragments.json").read_text())
        self.fragments = list(payload["fragments"])
        self.vocab_set = frozenset(self.fragments)
        prior = np.asarray(payload["probabilities"], dtype=float)
        self.prior = np.maximum(prior, 1e-12) / np.maximum(prior.sum(), 1e-12)
        self.fragment_index = {value: index for index, value in enumerate(self.fragments)}
        self.policy = EditPolicy(len(self.fragments)).to(self.device)
        state = torch.load(Path(artifact_dir) / "edit_policy.pt", map_location="cpu", weights_only=True)
        self.policy.load_state_dict(state)
        self.policy.eval()
        self.posterior = Posterior()
        self.observations: List[Tuple[str, float]] = []
        self.by_smiles: Dict[str, float] = {}
        self.attempted: set[str] = set()
        self.replicas: List[Replica] = []
        self.pending_replay: List[ReplayRow] = []
        self.emitted_source: Dict[str, int] = {}
        self.emitted_baseline: Dict[str, float] = {}
        self.source_pulls = np.ones(NUM_REPLICAS, dtype=float)
        self.source_reward = np.zeros(NUM_REPLICAS, dtype=float)
        self.round = 0
        self.cumulative = collections.Counter()
        self.start = time.monotonic()

    def add_initial(self, smiles: str, score: float) -> None:
        canonical = canonicalize(smiles, proposal=False)
        if canonical is None:
            return
        self.by_smiles[canonical] = float(score)
        self.observations.append((canonical, float(score)))
        self.attempted.add(canonical)

    def fresh_assembly(self, excluded: set[str], attempts: int = 72) -> Optional[str]:
        for _ in range(attempts):
            fragment_idx = _weighted_choice(self.np_rng, self.prior)
            core = fragment_core(self.fragments[fragment_idx])
            if core is None:
                continue
            current = core
            # Every seed is independently assembled from two to four prior fragments.
            target_parts = self.rng.randint(2, 4)
            assembled_parts = 1
            for _part in range(1, target_parts):
                mol = Chem.MolFromSmiles(current)
                if mol is None:
                    break
                sites = attachment_sites(mol)
                if not sites:
                    break
                frag_idx = _weighted_choice(self.np_rng, self.prior)
                result = attach_fragment(mol, self.rng.choice(sites), self.fragments[frag_idx])
                if result is None:
                    break
                current = result[0]
                assembled_parts += 1
            if assembled_parts >= 2 and current not in excluded and canonicalize(current) == current:
                return current
        return None

    def initialize_replicas(self) -> None:
        if self.replicas:
            return
        starts = [text for text, _ in self.observations[:10]]
        if not starts:
            raise RuntimeError("no valid initial observations")
        occupied = set(starts)
        while len(starts) < 10:
            starts.append(starts[len(starts) % len(starts)])
        for _ in range(6):
            value = self.fresh_assembly(occupied, attempts=256)
            if value is None:
                raise RuntimeError("fragment prior could not initialize a de novo replica")
            occupied.add(value)
            starts.append(value)
        temperatures = np.geomspace(0.55, 3.50, NUM_REPLICAS)
        self.replicas = [Replica(text, float(temp)) for text, temp in zip(starts, temperatures)]

    def adapt_policy(self) -> int:
        if not self.pending_replay:
            return 0
        rows = list(self.pending_replay)
        self.pending_replay = []
        if len(rows) > 640:
            rows = self.rng.sample(rows, 640)
        self.policy.train()
        optimizer = torch.optim.Adam(self.policy.parameters(), lr=2e-4, weight_decay=1e-6)
        steps = 0
        for _epoch in range(2):
            self.rng.shuffle(rows)
            for offset in range(0, len(rows), 64):
                chunk = rows[offset: offset + 64]
                texts = [row.state for row in chunk]
                atoms, edges, kinds, owners, count = batch_graphs(texts, self.device)
                action_logits, fragment_logits = self.policy(atoms, edges, kinds, owners, count)
                actions = torch.tensor([row.action for row in chunk], dtype=torch.long, device=self.device)
                fragments = torch.tensor([row.fragment_index for row in chunk], dtype=torch.long, device=self.device)
                accepted = torch.tensor([row.accepted for row in chunk], dtype=torch.bool, device=self.device)
                joint = torch.softmax(action_logits, 1)[torch.arange(count, device=self.device), actions]
                joint = joint * torch.softmax(fragment_logits, 1)[torch.arange(count, device=self.device), fragments]
                positive = -torch.log(joint.clamp_min(1e-8))
                negative = -torch.log1p(-joint.clamp(max=1 - 1e-6))
                gains = torch.tensor([max(0.0, row.improvement) for row in chunk], dtype=torch.float32, device=self.device)
                weights = 1.0 + gains.clamp(max=2.0)
                loss = torch.where(accepted, positive * weights, negative).mean()
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 1.0)
                optimizer.step()
                steps += 1
        self.policy.eval()
        return steps

    def assign_draws(self) -> None:
        weights = self.posterior.weights
        for index, replica in enumerate(self.replicas):
            replica.model_index = _weighted_choice(self.np_rng, weights)
            replica.draw_seed = int(self.np_rng.integers(0, 2 ** 63 - 1)) ^ (index << 24)

    def sampled_value(self, replica: Replica, smiles: str) -> float:
        mean, variance = self.posterior.model_prediction(smiles, replica.model_index)
        draw = mean + math.sqrt(max(variance, 1e-12)) * normal01(replica.draw_seed, smiles)
        model = self.posterior.models[replica.model_index]
        return (draw - model.center) / max(model.scale, 0.05) / replica.temperature

    def allocations(self) -> np.ndarray:
        allocation = np.full(NUM_REPLICAS, BASE_MOVES, dtype=int)
        pulls = np.maximum(self.source_pulls, 1.0).copy()
        rewards = self.source_reward.copy()
        for _ in range(EXTRA_MOVES):
            total = float(pulls.sum()) + 1.0
            ucb = rewards / pulls + 0.70 * np.sqrt(2.0 * math.log(total) / pulls)
            winner = int(np.argmax(ucb + self.np_rng.random(NUM_REPLICAS) * 1e-10))
            allocation[winner] += 1
            pulls[winner] += 1.0
        assert int(allocation.sum()) == TOTAL_MOVES
        return allocation

    def propose_forward(self, replica: Replica, action_p: np.ndarray, fragment_p: np.ndarray) -> Optional[Proposal]:
        current = replica.smiles
        mol = Chem.MolFromSmiles(current)
        if mol is None:
            return None
        action = _weighted_choice(self.np_rng, action_p)
        fragment_idx = _weighted_choice(self.np_rng, fragment_p)
        fragment = self.fragments[fragment_idx]
        if action == ACTION_ADD:
            sites = attachment_sites(mol)
            if not sites:
                return None
            site = self.rng.choice(sites)
            result = attach_fragment(mol, site, fragment)
            if result is None:
                return None
            multiplicity = sum(
                candidate is not None and candidate[0] == result[0]
                for candidate in (attach_fragment(mol, value, fragment) for value in sites)
            )
            q = action_p[action] * (multiplicity / len(sites)) * fragment_p[fragment_idx]
            return Proposal(current, result[0], action, fragment_idx, fragment, math.log(max(q, 1e-300)))
        deletions = deletion_candidates(mol, self.vocab_set)
        if not deletions:
            return None
        deletion = self.rng.choice(deletions)
        old_index = self.fragment_index[deletion.fragment]
        if action == ACTION_DELETE:
            multiplicity = sum(row.product == deletion.product for row in deletions)
            q = action_p[action] * multiplicity / len(deletions)
            return Proposal(current, deletion.product, action, old_index, deletion.fragment, math.log(max(q, 1e-300)))
        result = replacement_result(current, deletion, fragment)
        if result is None or result[0] == current:
            return None
        multiplicity = 0
        for path in deletions:
            candidate = replacement_result(current, path, fragment)
            multiplicity += int(candidate is not None and candidate[0] == result[0])
        q = action_p[action] * (multiplicity / len(deletions)) * fragment_p[fragment_idx]
        return Proposal(current, result[0], action, fragment_idx, fragment, math.log(max(q, 1e-300)), deletion.product, deletion.fragment)

    def reverse_log_probability(self, proposal: Proposal, action_p: np.ndarray, fragment_p: np.ndarray) -> Optional[float]:
        candidate_mol = Chem.MolFromSmiles(proposal.candidate)
        if candidate_mol is None:
            return None
        if proposal.action == ACTION_ADD:
            deletions = deletion_candidates(candidate_mol, self.vocab_set)
            matches = sum(row.product == proposal.current and row.fragment == proposal.fragment for row in deletions)
            if not deletions or matches == 0:
                return None
            q = action_p[ACTION_DELETE] * matches / len(deletions)
        elif proposal.action == ACTION_DELETE:
            sites = attachment_sites(candidate_mol)
            matches = 0
            for site in sites:
                result = attach_fragment(candidate_mol, site, proposal.fragment)
                matches += int(result is not None and result[0] == proposal.current)
            if not sites or matches == 0:
                return None
            q = action_p[ACTION_ADD] * fragment_p[proposal.fragment_index] * matches / len(sites)
        else:
            deletions = deletion_candidates(candidate_mol, self.vocab_set)
            old_index = self.fragment_index.get(proposal.old_fragment or "")
            if old_index is None or not deletions:
                return None
            matches = 0
            for deletion in deletions:
                if deletion.fragment != proposal.fragment:
                    continue
                result = replacement_result(proposal.candidate, deletion, proposal.old_fragment or "")
                matches += int(result is not None and result[0] == proposal.current)
            if matches == 0:
                return None
            q = action_p[ACTION_REPLACE] * matches / len(deletions) * fragment_p[old_index]
        return math.log(max(float(q), 1e-300))

    def run_trace(self, allocation: np.ndarray) -> Tuple[List[TraceRow], Dict[str, Any]]:
        remaining = allocation.copy()
        trace: Dict[str, TraceRow] = {}
        stats = collections.Counter()
        replay: List[ReplayRow] = []
        self.policy.eval()  # frozen for all forward and reverse probabilities in this trace
        while int(remaining.sum()) > 0:
            active = [idx for idx in range(NUM_REPLICAS) if remaining[idx] > 0]
            current_output = policy_outputs(self.policy, [self.replicas[i].smiles for i in active], self.device, self.prior)
            proposals: List[Tuple[int, Proposal]] = []
            for index, distributions in zip(active, current_output):
                remaining[index] -= 1
                stats["moves"] += 1
                proposal = self.propose_forward(self.replicas[index], distributions[0], distributions[1])
                if proposal is None:
                    stats["invalid_moves"] += 1
                    self.replicas[index].stalled += 1
                    continue
                stats["valid_moves"] += 1
                stats["proposed_" + ACTION_NAMES[proposal.action]] += 1
                proposals.append((index, proposal))
            if not proposals:
                continue
            reverse_output = policy_outputs(self.policy, [row.candidate for _, row in proposals], self.device, self.prior)
            for (source, proposal), distributions in zip(proposals, reverse_output):
                replica = self.replicas[source]
                reverse = self.reverse_log_probability(proposal, distributions[0], distributions[1])
                if reverse is None:
                    stats["zero_reverse"] += 1
                    replica.stalled += 1
                    replay.append(ReplayRow(proposal.current, proposal.action, proposal.fragment_index, False, 0.0))
                    continue
                old_value = self.sampled_value(replica, proposal.current)
                new_value = self.sampled_value(replica, proposal.candidate)
                log_alpha = min(0.0, new_value - old_value + reverse - proposal.log_forward)
                accepted = math.log(max(self.rng.random(), 1e-300)) < log_alpha
                replay.append(ReplayRow(proposal.current, proposal.action, proposal.fragment_index, accepted, new_value - old_value))
                if proposal.candidate not in self.attempted and proposal.candidate not in trace:
                    trace[proposal.candidate] = TraceRow(proposal.candidate, source, accepted, proposal.action)
                else:
                    stats["canonical_duplicates"] += 1
                if accepted:
                    replica.smiles = proposal.candidate
                    replica.accepted_moves += 1
                    replica.valid_moves += 1
                    replica.stalled = 0
                    stats["accepted_moves"] += 1
                    stats["accepted_" + ACTION_NAMES[proposal.action]] += 1
                else:
                    replica.valid_moves += 1
                    replica.stalled += 1
                    stats["mh_rejected"] += 1
        self.pending_replay = replay
        # Only the hottest quartile may be restarted, and only from a new assembly.
        hot_restarts = 0
        occupied = set(self.attempted) | {replica.smiles for replica in self.replicas}
        for index in range(12, NUM_REPLICAS):
            replica = self.replicas[index]
            if replica.stalled < 48:
                continue
            fresh = self.fresh_assembly(occupied)
            if fresh is not None:
                replica.smiles = fresh
                replica.stalled = 0
                occupied.add(fresh)
                hot_restarts += 1
        stats["hot_restarts"] = hot_restarts
        stats["trace_unique"] = len(trace)
        assert stats["moves"] == TOTAL_MOVES
        return list(trace.values()), dict(stats)

    def select_trace(self, trace: List[TraceRow]) -> Tuple[List[str], Dict[str, Any]]:
        unique = {row.smiles: row for row in trace if row.smiles not in self.attempted}
        fallback = 0
        # A bounded generated-only completion path; no corpus molecule can enter it.
        occupied = set(self.attempted) | set(unique)
        for _ in range(320):
            if len(unique) >= BATCH_SIZE:
                break
            fresh = self.fresh_assembly(occupied, attempts=8)
            if fresh is None:
                continue
            occupied.add(fresh)
            unique[fresh] = TraceRow(fresh, 12 + fallback % 4, False, ACTION_ADD)
            fallback += 1
        if len(unique) < BATCH_SIZE:
            raise RuntimeError("bounded MARS trace could not produce ten candidates")
        rows = list(unique.values())
        eis = self.posterior.expected_improvements([row.smiles for row in rows])
        order = np.argsort(eis)
        ranks = np.empty(len(rows), dtype=float)
        ranks[order] = np.linspace(0.0, 1.0, len(rows))
        ecfp = np.stack([self.posterior.fp(row.smiles, "ecfp") for row in rows])
        selected: List[int] = []
        while len(selected) < BATCH_SIZE:
            best_index, best_value = -1, -float("inf")
            for index in range(len(rows)):
                if index in selected:
                    continue
                if not selected:
                    value = ranks[index]
                else:
                    similarity = tanimoto_matrix(ecfp[index:index + 1], ecfp[selected])[0]
                    diversity = 1.0 - float(np.max(similarity))
                    value = 0.76 * ranks[index] + 0.24 * diversity
                if value > best_value:
                    best_index, best_value = index, value
            selected.append(best_index)
        chosen = [rows[index] for index in selected]
        baseline = max(score for _, score in self.observations)
        for row in chosen:
            self.attempted.add(row.smiles)
            self.emitted_source[row.smiles] = row.source
            self.emitted_baseline[row.smiles] = baseline
        return [row.smiles for row in chosen], {
            "fallback_generated": fallback,
            "candidate_pool": len(rows),
            "selected_ei_mean": float(np.mean(eis[selected])),
            "selected_ei_max": float(np.max(eis[selected])),
            "selected_sources": dict(collections.Counter(str(row.source) for row in chosen)),
        }

    def suggest(self) -> List[str]:
        self.initialize_replicas()
        policy_steps = self.adapt_policy()
        self.posterior.fit(self.observations)
        self.assign_draws()
        allocation = self.allocations()
        trace, stats = self.run_trace(allocation)
        chosen, selection = self.select_trace(trace)
        stats.update(selection)
        stats["policy_replay_steps"] = policy_steps
        stats["base_moves"] = NUM_REPLICAS * BASE_MOVES
        stats["ucb_moves"] = EXTRA_MOVES
        stats["replica_allocations"] = allocation.tolist()
        stats["gp_weights"] = [round(float(value), 5) for value in self.posterior.weights]
        for key, value in stats.items():
            if isinstance(value, (int, float)) and key not in ("selected_ei_mean", "selected_ei_max"):
                self.cumulative[key] += value
        stats["generation_stats_cumulative"] = dict(self.cumulative)
        stats["event"] = "generation_stats"
        stats["round"] = self.round
        jlog(stats)
        return chosen

    def observe(self, accepted: Sequence[Dict[str, Any]]) -> None:
        new_rows: List[Tuple[str, float]] = []
        for entry in accepted:
            text = entry.get("canonical_smiles") or entry.get("smiles") or ""
            canonical = canonicalize(text, proposal=False)
            if canonical is None:
                continue
            score = float(entry["score"])
            new_rows.append((canonical, score))
        self.posterior.prequential(new_rows)
        for canonical, score in new_rows:
            self.by_smiles[canonical] = score
            self.observations.append((canonical, score))
            source = self.emitted_source.get(canonical)
            if source is not None:
                baseline = self.emitted_baseline.get(canonical, score)
                robust = max(float(np.std([v for _, v in self.observations])), 0.05)
                reward = max(0.0, score - baseline) / robust
                self.source_pulls[source] += 1.0
                self.source_reward[source] += min(reward, 5.0)
        self.round += 1


# ---------------------------------------------------------------------------
# Unlabeled preparation
# ---------------------------------------------------------------------------

DEFAULT_FRAGMENTS = (
    "[*]C", "[*]CC", "[*]CCC", "[*]C(C)C", "[*]N", "[*]O", "[*]S",
    "[*]C#N", "[*]C(=O)O", "[*]C(=O)N", "[*]c1ccccc1", "[*]c1ccncc1",
    "[*]C1CCCCC1", "[*]C1CCNCC1", "[*]OC", "[*]NC",
)


def corpus_reservoir(path: str, seed: int, capacity: int = 14000) -> List[str]:
    rng = random.Random(seed)
    rows: List[str] = []
    seen = 0
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip().split()[0] if line.strip() else ""
            canonical = canonicalize(text)
            if canonical is None:
                continue
            seen += 1
            if len(rows) < capacity:
                rows.append(canonical)
            else:
                index = rng.randrange(seen)
                if index < capacity:
                    rows[index] = canonical
    return rows


def preparation_examples(corpus: Sequence[str], fragments: Sequence[str], seed: int):
    vocab = frozenset(fragments)
    index = {value: i for i, value in enumerate(fragments)}
    rng = random.Random(seed)
    candidates = list(corpus)
    rng.shuffle(candidates)
    rows: List[Tuple[str, int, int]] = []
    for text in candidates:
        mol = Chem.MolFromSmiles(text)
        if mol is None:
            continue
        deletions = deletion_candidates(mol, vocab)
        if not deletions:
            continue
        for deletion in rng.sample(deletions, min(2, len(deletions))):
            fragment_index = index[deletion.fragment]
            # Reverse demonstrations teach assembly; full graphs teach removal/replacement.
            rows.append((deletion.product, ACTION_ADD, fragment_index))
            rows.append((text, ACTION_DELETE, fragment_index))
            rows.append((text, ACTION_REPLACE, fragment_index))
        if len(rows) >= 9000:
            break
    return rows


def train_policy(model: EditPolicy, examples, device: torch.device, seed: int) -> None:
    if not examples:
        return
    rng = random.Random(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=1e-5)
    model.train()
    for epoch in range(4):
        rng.shuffle(examples)
        losses = []
        for offset in range(0, len(examples), 96):
            chunk = examples[offset: offset + 96]
            texts = [row[0] for row in chunk]
            atoms, edges, kinds, owners, count = batch_graphs(texts, device)
            action_logits, fragment_logits = model(atoms, edges, kinds, owners, count)
            actions = torch.tensor([row[1] for row in chunk], dtype=torch.long, device=device)
            fragments = torch.tensor([row[2] for row in chunk], dtype=torch.long, device=device)
            loss = torch.nn.functional.cross_entropy(action_logits, actions)
            loss = loss + torch.nn.functional.cross_entropy(fragment_logits, fragments)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        jlog({"event": "prepare_epoch", "epoch": epoch, "loss": round(float(np.mean(losses)), 5)})
    model.eval()


def run_prepare(args) -> int:
    if args.device != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("prepare requires CUDA")
    seed_all(args.seed)
    device = torch.device("cuda:0")
    corpus = corpus_reservoir(args.corpus, args.seed)
    counts = collections.Counter()
    for text in corpus:
        counts.update(extract_fragments(text))
    for fragment in DEFAULT_FRAGMENTS:
        mol = Chem.MolFromSmiles(fragment)
        normalized = None if mol is None else _normal_fragment(mol)
        if normalized is not None:
            counts[normalized] += 3
    fragments = [value for value, _ in counts.most_common(MAX_VOCAB)]
    if len(fragments) < 8:
        raise RuntimeError("insufficient fragment vocabulary")
    raw = np.asarray([counts[value] for value in fragments], dtype=float) ** 0.65
    probabilities = raw / raw.sum()
    examples = preparation_examples(corpus, fragments, args.seed + 17)
    model = EditPolicy(len(fragments)).to(device)
    train_policy(model, examples, device, args.seed)
    artifact = Path(args.artifact_dir)
    artifact.mkdir(parents=True, exist_ok=True)
    (artifact / "fragments.json").write_text(json.dumps({
        "fragments": fragments,
        "probabilities": probabilities.tolist(),
        "corpus_molecules_retained": 0,
    }, separators=(",", ":")))
    model.cpu()
    torch.save(model.state_dict(), artifact / "edit_policy.pt")
    jlog({"event": "prepare_complete", "fragments": len(fragments), "examples": len(examples), "corpus_retained": 0})
    return 0


# ---------------------------------------------------------------------------
# JSONL interface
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
    seed_all(seed)
    device = str(initial.get("device") or args.device)
    artifact_dir = str(initial.get("artifact_dir") or args.artifact_dir)
    optimizer = MARSOptimizer(artifact_dir, device, seed)
    for row in initial.get("initial_observations", []):
        optimizer.add_initial(row["smiles"], float(row["score"]))
    remaining = int(initial.get("budget_remaining", 290))
    waiting = 0.0
    while True:
        if remaining > 0:
            suggestions = optimizer.suggest()
            if len(suggestions) != BATCH_SIZE or len(set(suggestions)) != BATCH_SIZE:
                raise RuntimeError("proposal batch invariant violated")
            sys.stdout.write(json.dumps({"type": "suggest", "smiles": suggestions}, separators=(",", ":")) + "\n")
            sys.stdout.flush()
        began = time.monotonic()
        line = sys.stdin.readline()
        waiting += time.monotonic() - began
        if not line:
            break
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            break
        if message.get("type") == "stop":
            jlog({
                "event": "final", "rounds": optimizer.round,
                "waiting_s": round(waiting, 2),
                "wall_s": round(time.monotonic() - optimizer.start, 2),
                "evaluations_used": message.get("evaluations_used"),
                "final_best": message.get("final_best"),
                "generation_stats_cumulative": dict(optimizer.cumulative),
            })
            break
        if message.get("type") != "observe":
            break
        optimizer.observe(message.get("accepted", []))
        remaining = int(message.get("budget_remaining", 0))
    sys.stdout.flush()
    sys.stderr.flush()
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="adaptive MARS fragment-edit molecular MCMC")
    commands = parser.add_subparsers(dest="mode", required=True)
    prepare = commands.add_parser("prepare")
    prepare.add_argument("--corpus", required=True)
    prepare.add_argument("--artifact-dir", required=True)
    prepare.add_argument("--seed", type=int, required=True)
    prepare.add_argument("--device", choices=("cpu", "cuda"), required=True)
    run = commands.add_parser("run")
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
