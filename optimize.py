#!/usr/bin/env python3
"""Genetic-GFN with protected prefix exploration and feedback prescreening.

The reusable artifact is a character-token SMILES GRU trained only on the
unlabelled corpus.  At optimization time, terminal trajectory balance is
trained by oracle-rank-weighted off-policy replay.  Five proposals in every
batch come from rank-only Graph-GA, so genetically refined molecules are also
distilled by the terminal replay.  The other five are sampled de novo from the
SMILES policy.

An auxiliary head sees detached prefix representations and learns
inverse-square-root state and edge visit-count pseudoflows.  Its optimizer has
no access to scores and no parameter shared with the terminal reward flow.  At
sampling time its coefficient is exactly 0.5 * (1 - accepted / 200), clipped
at zero.  Thus it can diversify early constructive paths without changing the
terminal balance target or its gradients.

Each lane retains an expanded de novo pool.  A task-local ensemble of
complementary-fingerprint Tanimoto Gaussian processes is refit after each
accepted batch, weighted by prequential predictive likelihood, and uses
uncertainty-aware expected improvement plus fingerprint diversity to select
exactly five molecules per lane.

Mechanisms are adapted from the official Genetic-GFN implementation
(https://github.com/hyeonahkimm/genetic_gfn) and official GAFlowNet
implementation (https://github.com/ling-pan/GAFN) to the 300-call protocol.
Corpus molecules are never stored as or used as a proposal pool.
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
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import BRICS, rdFingerprintGenerator
from torch import nn


RDLogger.DisableLog("rdApp.*")

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
SPECIAL_TOKENS = ("<pad>", "<bos>", "<eos>")
TOKEN_RE = re.compile(r"(\[[^\]]+\]|Br|Cl|Si|Se|se|@@|%\d{2}|.)")
DUMMY_RE = re.compile(r"\[(?:1)?\*\]")
MAX_LEN = 128
MAX_HEAVY_ATOMS = 80
PREPARED_ROWS = 120_000
PREPARED_STEPS = 1_000
PREPARED_BATCH = 160
MODEL_DIM = 128
MODEL_HIDDEN = 256
MODEL_LAYERS = 2
GRAPH_SLOTS = 5
POLICY_SLOTS = 5
POLICY_POOL_SIZE = 32
GRAPH_POOL_SIZE = 48
FINGERPRINT_SIZE = 1024
GP_NOISE = 0.06
RANK_COEFFICIENT = 0.01
TERMINAL_BETA = 8.0
HASH_MASK = (1 << 64) - 1
HASH_OFFSET = 1469598103934665603
HASH_PRIME = 1099511628211

FINGERPRINT_GENERATORS = (
    rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=FINGERPRINT_SIZE),
    rdFingerprintGenerator.GetMorganGenerator(radius=3, fpSize=FINGERPRINT_SIZE),
    rdFingerprintGenerator.GetRDKitFPGenerator(fpSize=FINGERPRINT_SIZE),
    rdFingerprintGenerator.GetAtomPairGenerator(fpSize=FINGERPRINT_SIZE),
)


def log(message: str) -> None:
    sys.stderr.write(message + "\n")
    sys.stderr.flush()


def log_json(payload: Dict[str, Any]) -> None:
    sys.stderr.write(json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n")
    sys.stderr.flush()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def configure_cuda(device_name: str) -> torch.device:
    if device_name != "cuda":
        raise ValueError("this optimizer requires the campaign CUDA device")
    if not torch.cuda.is_available():
        raise RuntimeError("the assigned CUDA device is unavailable")
    torch.cuda.set_device(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    try:
        torch.set_num_threads(max(1, int(os.environ.get("HACO_CPU_CORES", "1"))))
    except Exception:
        pass
    return torch.device("cuda:0")


def tokenize(smiles: str) -> Optional[List[str]]:
    tokens = TOKEN_RE.findall(smiles)
    return tokens if "".join(tokens) == smiles else None


def canonicalize(smiles: str) -> Optional[str]:
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        heavy = mol.GetNumHeavyAtoms()
        if heavy < 3 or heavy > MAX_HEAVY_ATOMS:
            return None
        if len(Chem.GetMolFrags(mol)) != 1:
            return None
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    except Exception:
        return None


def fingerprint_views(smiles: str) -> Tuple[np.ndarray, ...]:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("cannot fingerprint an invalid molecule")
    rows: List[np.ndarray] = []
    for generator in FINGERPRINT_GENERATORS:
        row = np.zeros(FINGERPRINT_SIZE, dtype=np.float64)
        DataStructs.ConvertToNumpyArray(generator.GetFingerprint(mol), row)
        rows.append(row)
    return tuple(rows)


def tanimoto_kernel(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    intersections = left @ right.T
    denominator = (
        left.sum(axis=1, keepdims=True)
        + right.sum(axis=1, keepdims=True).T
        - intersections
    )
    return intersections / np.maximum(denominator, 1.0)


class Vocabulary:
    def __init__(self, tokens: Sequence[str]):
        self.tokens = list(tokens)
        if tuple(self.tokens[: len(SPECIAL_TOKENS)]) != SPECIAL_TOKENS:
            raise ValueError("prepared vocabulary has an invalid special-token prefix")
        self.index = {token: idx for idx, token in enumerate(self.tokens)}

    def encode(self, smiles: str) -> Optional[List[int]]:
        pieces = tokenize(smiles)
        if pieces is None:
            return None
        try:
            values = [BOS_ID] + [self.index[piece] for piece in pieces] + [EOS_ID]
        except KeyError:
            return None
        return values if len(values) <= MAX_LEN else None

    def decode(self, values: Sequence[int]) -> Optional[str]:
        pieces: List[str] = []
        for value in values:
            value = int(value)
            if value == BOS_ID and not pieces:
                continue
            if value == EOS_ID:
                break
            if value == PAD_ID or value < len(SPECIAL_TOKENS) or value >= len(self.tokens):
                return None
            pieces.append(self.tokens[value])
        return "".join(pieces) if pieces else None

    def __len__(self) -> int:
        return len(self.tokens)


class SmilesFlow(nn.Module):
    """SMILES policy plus score-isolated auxiliary state/edge flow heads."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int = MODEL_DIM,
        hidden_dim: int = MODEL_HIDDEN,
        layers: int = MODEL_LAYERS,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD_ID)
        self.gru = nn.GRU(
            embedding_dim,
            hidden_dim,
            num_layers=layers,
            dropout=0.08 if layers > 1 else 0.0,
            batch_first=True,
        )
        self.policy = nn.Linear(hidden_dim, vocab_size)
        self.aux_state = nn.Sequential(
            nn.Linear(hidden_dim, 128), nn.SiLU(), nn.Linear(128, 1)
        )
        self.aux_edge = nn.Sequential(
            nn.Linear(hidden_dim, 128), nn.SiLU(), nn.Linear(128, vocab_size)
        )
        # A zero final layer makes the untrained intrinsic flow action-neutral.
        nn.init.zeros_(self.aux_state[-1].weight)
        nn.init.zeros_(self.aux_state[-1].bias)
        nn.init.zeros_(self.aux_edge[-1].weight)
        nn.init.zeros_(self.aux_edge[-1].bias)

    def encode(self, token_ids, hidden=None):
        return self.gru(self.embedding(token_ids), hidden)

    def forward(self, token_ids, hidden=None):
        features, hidden = self.encode(token_ids, hidden)
        return self.policy(features), features, hidden

    def terminal_parameters(self) -> Iterable[nn.Parameter]:
        yield from self.embedding.parameters()
        yield from self.gru.parameters()
        yield from self.policy.parameters()

    def intrinsic_parameters(self) -> Iterable[nn.Parameter]:
        yield from self.aux_state.parameters()
        yield from self.aux_edge.parameters()


def pad_encoded(rows: Sequence[Sequence[int]], device: torch.device):
    width = max(len(row) for row in rows)
    result = torch.full((len(rows), width), PAD_ID, dtype=torch.long, device=device)
    for index, row in enumerate(rows):
        result[index, : len(row)] = torch.as_tensor(row, dtype=torch.long, device=device)
    return result


def sequence_log_likelihood(model: SmilesFlow, sequences):
    inputs = sequences[:, :-1]
    targets = sequences[:, 1:]
    logits, _, _ = model(inputs)
    token_log_probs = F.log_softmax(logits.float(), dim=-1)
    chosen = token_log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    mask = targets.ne(PAD_ID)
    return (chosen * mask).sum(dim=1), mask.sum(dim=1).clamp_min(1)


def reservoir_and_vocabulary(corpus: str, seed: int):
    """Scan the unlabeled corpus once, retaining only a training reservoir."""
    rng = random.Random(seed + 104729)
    counter: collections.Counter[str] = collections.Counter()
    reservoir: List[str] = []
    eligible = 0
    with open(corpus, "r", encoding="utf-8") as handle:
        for line in handle:
            smiles = line.strip()
            pieces = tokenize(smiles)
            if not smiles or pieces is None or len(pieces) + 2 > MAX_LEN:
                continue
            counter.update(pieces)
            eligible += 1
            if len(reservoir) < PREPARED_ROWS:
                reservoir.append(smiles)
            else:
                replacement = rng.randrange(eligible)
                if replacement < PREPARED_ROWS:
                    reservoir[replacement] = smiles
    forced = (
        "C", "N", "O", "S", "P", "F", "Cl", "Br", "c", "n", "o", "s",
        "(", ")", "=", "#", "-", "/", "\\", ".",
        "1", "2", "3", "4", "5", "6", "7", "8", "9",
    )
    vocabulary = list(SPECIAL_TOKENS)
    for token in forced:
        if token not in vocabulary:
            vocabulary.append(token)
    for token, _ in sorted(counter.items(), key=lambda pair: (-pair[1], pair[0])):
        if token not in vocabulary:
            vocabulary.append(token)
    return reservoir, vocabulary, eligible


def prepare_mode(args) -> int:
    started = time.monotonic()
    seed_everything(int(args.seed))
    device = configure_cuda(args.device)
    artifact_dir = Path(args.artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    smiles_rows, vocab_tokens, eligible = reservoir_and_vocabulary(args.corpus, int(args.seed))
    vocabulary = Vocabulary(vocab_tokens)
    encoded = [vocabulary.encode(smiles) for smiles in smiles_rows]
    encoded = [row for row in encoded if row is not None]
    if len(encoded) < 1_000:
        raise RuntimeError("too few unlabeled SMILES were available for preparation")
    data = np.zeros((len(encoded), MAX_LEN), dtype=np.int16)
    for index, row in enumerate(encoded):
        data[index, : len(row)] = np.asarray(row, dtype=np.int16)

    model = SmilesFlow(len(vocabulary)).to(device)
    optimizer = torch.optim.AdamW(
        list(model.terminal_parameters()), lr=1.0e-3, weight_decay=1.0e-5
    )
    rng = np.random.default_rng(int(args.seed) + 17)
    model.train()
    running = 0.0
    for step in range(PREPARED_STEPS):
        indices = rng.integers(0, len(data), size=PREPARED_BATCH)
        batch = torch.as_tensor(data[indices].astype(np.int64), device=device)
        logits, _, _ = model(batch[:, :-1])
        loss = F.cross_entropy(
            logits.reshape(-1, len(vocabulary)).float(),
            batch[:, 1:].reshape(-1),
            ignore_index=PAD_ID,
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(model.terminal_parameters()), 2.0)
        optimizer.step()
        running += float(loss.detach())
        if (step + 1) % 250 == 0:
            log(
                "prepare: step=%d mean_nll=%.4f elapsed=%.1fs"
                % (step + 1, running / 250.0, time.monotonic() - started)
            )
            running = 0.0

    payload = {
        "format_version": 1,
        "vocabulary": vocabulary.tokens,
        "embedding_dim": MODEL_DIM,
        "hidden_dim": MODEL_HIDDEN,
        "layers": MODEL_LAYERS,
        "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
    }
    torch.save(payload, artifact_dir / "smiles_flow.pt")
    metadata = {
        "format_version": 1,
        "seed": int(args.seed),
        "eligible_unlabeled_rows": int(eligible),
        "training_rows": len(encoded),
        "training_steps": PREPARED_STEPS,
        "vocabulary_size": len(vocabulary),
    }
    (artifact_dir / "metadata.json").write_text(
        json.dumps(metadata, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    log(
        "prepare: complete rows=%d vocab=%d elapsed=%.1fs device=cuda:0"
        % (len(encoded), len(vocabulary), time.monotonic() - started)
    )
    return 0


# ---------------------------------------------------------------------------
# Molecular-graph crossover and mutation
# ---------------------------------------------------------------------------


def single_cut_fragments(mol, rng: random.Random) -> List[str]:
    candidates = [
        bond
        for bond in mol.GetBonds()
        if not bond.IsInRing()
        and bond.GetBondType() == Chem.BondType.SINGLE
        and bond.GetBeginAtom().GetAtomicNum() > 1
        and bond.GetEndAtom().GetAtomicNum() > 1
    ]
    if not candidates:
        return []
    brics_pairs = {tuple(sorted(spec[0])) for spec in BRICS.FindBRICSBonds(mol)}
    preferred = [
        bond
        for bond in candidates
        if tuple(sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))) in brics_pairs
    ]
    bond = rng.choice(preferred or candidates)
    try:
        fragmented = Chem.FragmentOnBonds(
            mol, [bond.GetIdx()], addDummies=True, dummyLabels=[(1, 1)]
        )
        output: List[str] = []
        for fragment in Chem.GetMolFrags(fragmented, asMols=True, sanitizeFrags=True):
            text = Chem.MolToSmiles(fragment, canonical=True, isomericSmiles=True)
            text = DUMMY_RE.sub("[1*]", text)
            if len(DUMMY_RE.findall(text)) == 1 and fragment.GetNumHeavyAtoms() >= 2:
                output.append(text)
        return output
    except Exception:
        return []


def join_cut_fragments(first: str, second: str) -> Optional[str]:
    try:
        combined = Chem.MolFromSmiles(first + "." + second)
        if combined is None:
            return None
        dummy_indices = [
            atom.GetIdx() for atom in combined.GetAtoms() if atom.GetAtomicNum() == 0
        ]
        if len(dummy_indices) != 2:
            return None
        ends: List[Tuple[int, Any]] = []
        for dummy_index in dummy_indices:
            atom = combined.GetAtomWithIdx(dummy_index)
            neighbors = list(atom.GetNeighbors())
            if len(neighbors) != 1:
                return None
            neighbor = neighbors[0]
            bond = combined.GetBondBetweenAtoms(dummy_index, neighbor.GetIdx())
            ends.append((neighbor.GetIdx(), bond.GetBondType()))
        if ends[0][0] == ends[1][0]:
            return None
        editable = Chem.RWMol(combined)
        editable.AddBond(ends[0][0], ends[1][0], Chem.BondType.SINGLE)
        for index in sorted(dummy_indices, reverse=True):
            editable.RemoveAtom(index)
        child = editable.GetMol()
        Chem.SanitizeMol(child)
        return canonicalize(Chem.MolToSmiles(child, isomericSmiles=True))
    except Exception:
        return None


def graph_crossover(first: str, second: str, rng: random.Random) -> Optional[str]:
    first_mol = Chem.MolFromSmiles(first)
    second_mol = Chem.MolFromSmiles(second)
    if first_mol is None or second_mol is None:
        return None
    for _ in range(16):
        left = single_cut_fragments(first_mol, rng)
        right = single_cut_fragments(second_mol, rng)
        if not left or not right:
            return None
        child = join_cut_fragments(rng.choice(left), rng.choice(right))
        if child is not None and child not in (first, second):
            return child
    return None


def graph_mutation(smiles: str, rng: random.Random) -> Optional[str]:
    parent = Chem.MolFromSmiles(smiles)
    if parent is None:
        return None
    for _ in range(36):
        editable = Chem.RWMol(parent)
        operation = rng.randrange(6)
        try:
            if operation == 0:
                choices = [
                    atom.GetIdx()
                    for atom in editable.GetAtoms()
                    if atom.GetAtomicNum() > 1 and not atom.GetIsAromatic()
                ]
                if not choices:
                    continue
                atom = editable.GetAtomWithIdx(rng.choice(choices))
                atom.SetAtomicNum(rng.choice((6, 6, 7, 8, 9, 16, 17)))
                atom.SetFormalCharge(0)
            elif operation == 1:
                choices = [
                    atom.GetIdx()
                    for atom in editable.GetAtoms()
                    if atom.GetAtomicNum() in (6, 7, 8, 16)
                ]
                if not choices:
                    continue
                new_index = editable.AddAtom(Chem.Atom(rng.choice((6, 6, 7, 8, 9))))
                editable.AddBond(rng.choice(choices), new_index, Chem.BondType.SINGLE)
            elif operation == 2:
                choices = [
                    atom.GetIdx()
                    for atom in editable.GetAtoms()
                    if atom.GetDegree() == 1
                    and not atom.IsInRing()
                    and atom.GetAtomicNum() > 1
                ]
                if not choices or editable.GetNumAtoms() <= 5:
                    continue
                editable.RemoveAtom(rng.choice(choices))
            elif operation == 3:
                choices = [
                    bond
                    for bond in editable.GetBonds()
                    if not bond.IsInRing() and not bond.GetIsAromatic()
                ]
                if not choices:
                    continue
                bond = rng.choice(choices)
                replacement = (
                    Chem.BondType.DOUBLE
                    if bond.GetBondType() == Chem.BondType.SINGLE
                    else Chem.BondType.SINGLE
                )
                bond.SetBondType(replacement)
            elif operation == 4:
                choices = [
                    bond
                    for bond in editable.GetBonds()
                    if not bond.IsInRing() and bond.GetBondType() == Chem.BondType.SINGLE
                ]
                if not choices:
                    continue
                bond = rng.choice(choices)
                begin, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
                editable.RemoveBond(begin, end)
                middle = editable.AddAtom(Chem.Atom(rng.choice((6, 6, 7, 8))))
                editable.AddBond(begin, middle, Chem.BondType.SINGLE)
                editable.AddBond(middle, end, Chem.BondType.SINGLE)
            else:
                choices = [
                    atom.GetIdx()
                    for atom in editable.GetAtoms()
                    if atom.GetAtomicNum() in (6, 7)
                ]
                if not choices:
                    continue
                first_new = editable.AddAtom(Chem.Atom(6))
                second_new = editable.AddAtom(Chem.Atom(rng.choice((6, 7, 8))))
                editable.AddBond(rng.choice(choices), first_new, Chem.BondType.SINGLE)
                editable.AddBond(first_new, second_new, Chem.BondType.SINGLE)
            child_mol = editable.GetMol()
            Chem.SanitizeMol(child_mol)
            child = canonicalize(Chem.MolToSmiles(child_mol, isomericSmiles=True))
            if child is not None and child != smiles:
                return child
        except Exception:
            continue
    return None


@dataclass
class Observation:
    smiles: str
    score: float
    source: str


class GeneticFlowOptimizer:
    def __init__(self, artifact_dir: str, device_name: str, seed: int) -> None:
        self.started = time.monotonic()
        self.seed = int(seed)
        seed_everything(self.seed)
        self.device = configure_cuda(device_name)
        checkpoint = torch.load(
            Path(artifact_dir) / "smiles_flow.pt",
            map_location=self.device,
            weights_only=True,
        )
        if int(checkpoint.get("format_version", -1)) != 1:
            raise ValueError("unsupported prepared SMILES-flow artifact")
        self.vocabulary = Vocabulary(checkpoint["vocabulary"])
        model_args = (
            len(self.vocabulary),
            int(checkpoint["embedding_dim"]),
            int(checkpoint["hidden_dim"]),
            int(checkpoint["layers"]),
        )
        self.model = SmilesFlow(*model_args).to(self.device)
        self.model.load_state_dict(checkpoint["state_dict"])
        self.prior = SmilesFlow(*model_args).to(self.device)
        self.prior.load_state_dict(checkpoint["state_dict"])
        self.prior.eval()
        for parameter in self.prior.parameters():
            parameter.requires_grad_(False)

        self.log_z = nn.Parameter(torch.tensor([30.0], device=self.device))
        self.terminal_optimizer = torch.optim.AdamW(
            [
                {"params": list(self.model.terminal_parameters()), "lr": 2.5e-4},
                {"params": [self.log_z], "lr": 2.0e-2},
            ],
            weight_decay=1.0e-6,
        )
        self.intrinsic_optimizer = torch.optim.Adam(
            list(self.model.intrinsic_parameters()), lr=1.0e-3
        )
        self.rng = random.Random(self.seed + 23)
        self.np_rng = np.random.default_rng(self.seed + 29)
        self.observations: List[Observation] = []
        self.by_smiles: Dict[str, Observation] = {}
        self.seen: set[str] = set()
        self.emitted: set[str] = set()
        self.emitted_source: Dict[str, str] = {}
        self.state_visits: collections.Counter[int] = collections.Counter()
        self.edge_visits: collections.Counter[int] = collections.Counter()
        self.accepted_proposals = 0
        self.round = 0
        self.fallback_cursor = 0
        self.auxiliary_ready = False
        self.local_invalid = 0
        self.local_duplicate = 0
        self.fingerprint_cache: Dict[str, Tuple[np.ndarray, ...]] = {}
        self.gp_models: List[Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]] = []
        self.surrogate_log_weights = np.zeros(len(FINGERPRINT_GENERATORS), dtype=np.float64)
        self.surrogate_weights = np.full(
            len(FINGERPRINT_GENERATORS), 1.0 / len(FINGERPRINT_GENERATORS)
        )

    def add_observation(self, smiles: str, score: float, source: str) -> None:
        canonical = canonicalize(smiles)
        if canonical is None or canonical in self.by_smiles:
            return
        observation = Observation(canonical, float(score), source)
        self.observations.append(observation)
        self.by_smiles[canonical] = observation
        self.seen.add(canonical)

    @property
    def intrinsic_coefficient(self) -> float:
        return 0.5 * max(0.0, 1.0 - self.accepted_proposals / 200.0)

    def ranked_observations(self) -> List[Observation]:
        return sorted(self.observations, key=lambda item: (-item.score, item.smiles))

    def choose_rank_parent(self) -> Observation:
        ranked = self.ranked_observations()
        count = len(ranked)
        weights = [1.0 / (RANK_COEFFICIENT * count + rank) for rank in range(count)]
        return self.rng.choices(ranked, weights=weights, k=1)[0]

    def fingerprints(self, smiles: str) -> Tuple[np.ndarray, ...]:
        cached = self.fingerprint_cache.get(smiles)
        if cached is None:
            cached = fingerprint_views(smiles)
            self.fingerprint_cache[smiles] = cached
        return cached

    def fit_surrogate(self) -> None:
        """Refit complementary Tanimoto-GP views to this task's archive."""
        if not self.observations:
            self.gp_models = []
            return
        scores = np.asarray([row.score for row in self.observations], dtype=np.float64)
        center = float(scores.mean())
        scale = max(float(scores.std()), 0.05)
        targets = (scores - center) / scale
        cached = [self.fingerprints(row.smiles) for row in self.observations]
        models: List[Tuple[np.ndarray, np.ndarray, np.ndarray, float, float]] = []
        for view in range(len(FINGERPRINT_GENERATORS)):
            train = np.stack([row[view] for row in cached])
            kernel = tanimoto_kernel(train, train)
            kernel.flat[:: len(train) + 1] += GP_NOISE
            try:
                factor = np.linalg.cholesky(kernel)
            except np.linalg.LinAlgError:
                kernel.flat[:: len(train) + 1] += 1.0e-4
                factor = np.linalg.cholesky(kernel)
            alpha = np.linalg.solve(factor.T, np.linalg.solve(factor, targets))
            models.append((train, factor, alpha, center, scale))
        self.gp_models = models

    def predict_surrogate_views(
        self, smiles: Sequence[str], include_noise: bool = False
    ) -> Tuple[np.ndarray, np.ndarray, Tuple[np.ndarray, ...]]:
        cached = [self.fingerprints(item) for item in smiles]
        candidate_views = tuple(
            np.stack([row[view] for row in cached])
            for view in range(len(FINGERPRINT_GENERATORS))
        )
        means: List[np.ndarray] = []
        variances: List[np.ndarray] = []
        for view, (train, factor, alpha, center, scale) in enumerate(self.gp_models):
            cross = tanimoto_kernel(candidate_views[view], train)
            standardized_mean = cross @ alpha
            projected = np.linalg.solve(factor, cross.T)
            standardized_variance = np.maximum(
                1.0 - np.square(projected).sum(axis=0), 1.0e-8
            )
            if include_noise:
                standardized_variance += GP_NOISE
            means.append(center + scale * standardized_mean)
            variances.append(scale * scale * standardized_variance)
        return np.stack(means), np.stack(variances), candidate_views

    def update_prequential_weights(
        self, smiles: Sequence[str], scores: Sequence[float]
    ) -> None:
        if not self.gp_models or not smiles:
            return
        means, variances, _ = self.predict_surrogate_views(smiles, include_noise=True)
        targets = np.asarray(scores, dtype=np.float64)[None, :]
        log_density = -0.5 * (
            np.square(targets - means) / np.maximum(variances, 1.0e-10)
            + np.log(2.0 * math.pi * np.maximum(variances, 1.0e-10))
        )
        self.surrogate_log_weights += np.clip(log_density.mean(axis=1), -12.0, 4.0)
        shifted = self.surrogate_log_weights - self.surrogate_log_weights.max()
        likelihood = np.exp(np.clip(shifted, -40.0, 0.0))
        self.surrogate_weights = likelihood / likelihood.sum()

    def select_with_surrogate(self, candidates: Sequence[str], count: int) -> List[str]:
        """Greedily combine ensemble EI with complementary-view diversity."""
        if len(candidates) <= count or not self.gp_models:
            return list(candidates[:count])
        means, variances, candidate_views = self.predict_surrogate_views(candidates)
        weights = self.surrogate_weights[:, None]
        ensemble_mean = (weights * means).sum(axis=0)
        ensemble_variance = np.maximum(
            (weights * (variances + np.square(means))).sum(axis=0)
            - np.square(ensemble_mean),
            1.0e-10,
        )
        standard_deviation = np.sqrt(ensemble_variance)
        incumbent = max(row.score for row in self.observations)
        z_score = (ensemble_mean - incumbent) / standard_deviation
        cdf = 0.5 * (
            1.0
            + np.asarray(
                [math.erf(float(value) / math.sqrt(2.0)) for value in z_score]
            )
        )
        density = np.exp(-0.5 * np.square(z_score)) / math.sqrt(2.0 * math.pi)
        improvement = np.maximum(
            (ensemble_mean - incumbent) * cdf + standard_deviation * density,
            1.0e-14,
        )
        similarities = [tanimoto_kernel(view, view) for view in candidate_views]
        selected: List[int] = []
        available = set(range(len(candidates)))
        while len(selected) < count:
            best_index = -1
            best_utility = -1.0
            for index in sorted(available):
                diversity = 1.0
                if selected:
                    maximum_similarity = max(
                        float(np.mean([matrix[index, chosen] for matrix in similarities]))
                        for chosen in selected
                    )
                    diversity = 1.0 - maximum_similarity
                utility = float(improvement[index]) * (0.65 + 0.35 * diversity)
                if utility > best_utility:
                    best_index, best_utility = index, utility
            selected.append(best_index)
            available.remove(best_index)
        return [candidates[index] for index in selected]

    def train_terminal_flow(self, steps: int) -> None:
        ranked = self.ranked_observations()
        eligible: List[Tuple[List[int], float, float]] = []
        denominator = max(1, len(ranked) - 1)
        for rank, observation in enumerate(ranked):
            encoded = self.vocabulary.encode(observation.smiles)
            if encoded is None:
                continue
            rank_reward = 1.0 - rank / denominator
            weight = 1.0 / (RANK_COEFFICIENT * len(ranked) + rank)
            eligible.append((encoded, rank_reward, weight))
        if not eligible:
            return
        probabilities = np.asarray([row[2] for row in eligible], dtype=np.float64)
        probabilities /= probabilities.sum()
        self.model.train()
        for _ in range(int(steps)):
            sample_count = min(48, max(16, len(eligible) * 2))
            indices = self.np_rng.choice(
                len(eligible), size=sample_count, replace=True, p=probabilities
            )
            rows = [eligible[int(index)][0] for index in indices]
            rewards = torch.as_tensor(
                [eligible[int(index)][1] for index in indices],
                dtype=torch.float32,
                device=self.device,
            )
            batch = pad_encoded(rows, self.device)
            agent_ll, lengths = sequence_log_likelihood(self.model, batch)
            with torch.no_grad():
                prior_ll, _ = sequence_log_likelihood(self.prior, batch)
            terminal_target = TERMINAL_BETA * rewards
            balance = self.log_z + agent_ll - terminal_target
            prior_anchor = ((agent_ll - prior_ll) / lengths.float()).pow(2).mean()
            loss = balance.pow(2).mean() + 0.05 * prior_anchor
            self.terminal_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(self.model.terminal_parameters()), 2.0)
            torch.nn.utils.clip_grad_norm_([self.log_z], 5.0)
            self.terminal_optimizer.step()
            with torch.no_grad():
                self.log_z.clamp_(0.0, 100.0)
        self.model.eval()

    @staticmethod
    def mix_hash(prefix_hash: int, token: int) -> int:
        return ((prefix_hash ^ (int(token) + 1)) * HASH_PRIME) & HASH_MASK

    @staticmethod
    def edge_hash(prefix_hash: int, token: int) -> int:
        value = prefix_hash ^ ((int(token) + 0x9E3779B9) * 0x9E3779B97F4A7C15)
        return value & HASH_MASK

    def trajectory_count_keys(self, row: Sequence[int]):
        prefix_hash = self.mix_hash(HASH_OFFSET, int(row[0]))
        state_keys = [prefix_hash]
        edge_keys: List[int] = []
        for token in row[1:]:
            edge_key = self.edge_hash(prefix_hash, int(token))
            edge_keys.append(edge_key)
            prefix_hash = self.mix_hash(prefix_hash, int(token))
            state_keys.append(prefix_hash)
        return state_keys, edge_keys

    def train_intrinsic_flow(self, trajectories: Sequence[Sequence[int]]) -> None:
        rows: List[List[int]] = []
        state_key_rows: List[List[int]] = []
        edge_key_rows: List[List[int]] = []
        for trajectory in trajectories:
            row = [int(value) for value in trajectory]
            if len(row) < 2 or row[0] != BOS_ID or row[-1] != EOS_ID:
                continue
            states, edges = self.trajectory_count_keys(row)
            rows.append(row)
            state_key_rows.append(states)
            edge_key_rows.append(edges)
        if not rows:
            return

        # Freeze this visit batch's post-update pseudoflow target.  Repeated
        # occurrences of a prefix/edge therefore share the same current count.
        for keys in state_key_rows:
            self.state_visits.update(keys)
        for keys in edge_key_rows:
            self.edge_visits.update(keys)
        state_targets = [
            [1.0 / math.sqrt(self.state_visits[key]) for key in keys]
            for keys in state_key_rows
        ]
        edge_targets = [
            [1.0 / math.sqrt(self.edge_visits[key]) for key in keys]
            for keys in edge_key_rows
        ]

        order = self.np_rng.permutation(len(rows))
        self.model.eval()
        state_loss_sum = 0.0
        edge_loss_sum = 0.0
        batches = 0
        for start in range(0, len(order), 32):
            selection = [int(value) for value in order[start : start + 32]]
            chosen_rows = [rows[index] for index in selection]
            sequences = pad_encoded(chosen_rows, self.device)
            width = sequences.shape[1]
            state_target = torch.zeros(
                (len(selection), width), dtype=torch.float32, device=self.device
            )
            state_mask = torch.zeros(
                (len(selection), width), dtype=torch.bool, device=self.device
            )
            edge_target = torch.zeros(
                (len(selection), max(1, width - 1)),
                dtype=torch.float32,
                device=self.device,
            )
            edge_mask = torch.zeros(
                (len(selection), max(1, width - 1)),
                dtype=torch.bool,
                device=self.device,
            )
            for batch_index, row_index in enumerate(selection):
                n_states = len(state_targets[row_index])
                n_edges = len(edge_targets[row_index])
                state_target[batch_index, :n_states] = torch.as_tensor(
                    state_targets[row_index], device=self.device
                )
                state_mask[batch_index, :n_states] = True
                edge_target[batch_index, :n_edges] = torch.as_tensor(
                    edge_targets[row_index], device=self.device
                )
                edge_mask[batch_index, :n_edges] = True
            # Detaching here is the terminal-flow protection boundary.
            with torch.no_grad():
                features, _ = self.model.encode(sequences)
            detached = features.detach()
            predicted_states = F.softplus(self.model.aux_state(detached).squeeze(-1))
            state_loss = F.mse_loss(
                predicted_states[state_mask], state_target[state_mask]
            )
            edge_logits = self.model.aux_edge(detached[:, :-1])
            actions = sequences[:, 1:]
            predicted_edges = F.softplus(
                edge_logits.gather(-1, actions.unsqueeze(-1)).squeeze(-1)
            )
            edge_loss = F.mse_loss(
                predicted_edges[edge_mask[:, : predicted_edges.shape[1]]],
                edge_target[:, : predicted_edges.shape[1]][
                    edge_mask[:, : predicted_edges.shape[1]]
                ],
            )
            loss = state_loss + edge_loss
            self.intrinsic_optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(self.model.intrinsic_parameters()), 2.0)
            self.intrinsic_optimizer.step()
            state_loss_sum += float(state_loss.detach())
            edge_loss_sum += float(edge_loss.detach())
            batches += 1
        self.auxiliary_ready = True
        log_json(
            {
                "event": "intrinsic_prefix_flow",
                "round": self.round,
                "trajectories": len(rows),
                "states": sum(len(row) for row in state_targets),
                "edges": sum(len(row) for row in edge_targets),
                "state_loss": round(state_loss_sum / max(1, batches), 6),
                "edge_loss": round(edge_loss_sum / max(1, batches), 6),
                "coefficient": round(self.intrinsic_coefficient, 6),
                "accepted_proposals": self.accepted_proposals,
            }
        )

    @torch.no_grad()
    def sample_policy(self, count: int, coefficient: float) -> List[List[int]]:
        self.model.eval()
        sequences = torch.full(
            (count, 1), BOS_ID, dtype=torch.long, device=self.device
        )
        last = sequences
        hidden = None
        finished = torch.zeros(count, dtype=torch.bool, device=self.device)
        for step in range(MAX_LEN - 1):
            logits, features, hidden = self.model(last, hidden)
            action_logits = logits[:, -1].float()
            action_logits[:, PAD_ID] = -1.0e9
            action_logits[:, BOS_ID] = -1.0e9
            if step < 4:
                action_logits[:, EOS_ID] = -1.0e9
            if step == 0:
                for token in ("(", ")", "=", "#", "-", "/", "\\"):
                    token_id = self.vocabulary.index.get(token)
                    if token_id is not None:
                        action_logits[:, token_id] = -1.0e9
                for token in "123456789":
                    token_id = self.vocabulary.index.get(token)
                    if token_id is not None:
                        action_logits[:, token_id] = -1.0e9
            if coefficient > 0.0 and self.auxiliary_ready:
                predicted = F.softplus(self.model.aux_edge(features[:, -1]).float())
                center = predicted.mean(dim=-1, keepdim=True)
                scale = predicted.std(dim=-1, keepdim=True).clamp_min(1.0e-4)
                intrinsic = ((predicted - center) / scale).clamp(-3.0, 3.0)
                prefix_flow = F.softplus(
                    self.model.aux_state(features[:, -1]).float()
                )
                prefix_scale = (
                    prefix_flow / prefix_flow.mean().clamp_min(1.0e-4)
                ).clamp(0.5, 1.5)
                action_logits = (
                    action_logits
                    + float(coefficient) * prefix_scale * intrinsic
                )
            temperature = 0.92 + 0.10 * float(coefficient)
            probabilities = F.softmax(action_logits / temperature, dim=-1)
            action = torch.multinomial(probabilities, num_samples=1)
            action = torch.where(
                finished[:, None],
                torch.full_like(action, EOS_ID),
                action,
            )
            sequences = torch.cat((sequences, action), dim=1)
            finished |= action[:, 0].eq(EOS_ID)
            last = action
            if bool(finished.all()):
                break
        rows: List[List[int]] = []
        for row in sequences.detach().cpu().tolist():
            if EOS_ID in row[1:]:
                row = row[: row.index(EOS_ID, 1) + 1]
            else:
                row = row[: MAX_LEN - 1] + [EOS_ID]
            rows.append(row)
        return rows

    def encode_generated(self, smiles: str) -> Optional[List[int]]:
        return self.vocabulary.encode(smiles)

    def generate_policy_lane(self, blocked: set[str]):
        proposals: List[str] = []
        trajectories: List[List[int]] = []
        for _ in range(4):
            sampled = self.sample_policy(96, self.intrinsic_coefficient)
            trajectories.extend(sampled)
            for row in sampled:
                raw = self.vocabulary.decode(row)
                canonical = canonicalize(raw) if raw is not None else None
                if canonical is None:
                    self.local_invalid += 1
                    continue
                if canonical in blocked or canonical in proposals:
                    self.local_duplicate += 1
                    continue
                proposals.append(canonical)
                if len(proposals) == POLICY_POOL_SIZE:
                    return proposals, trajectories
        # A model sample can be repaired at graph level without selecting corpus rows.
        for _ in range(240):
            parent = self.choose_rank_parent()
            child = graph_mutation(parent.smiles, self.rng)
            if child is None or child in blocked or child in proposals:
                continue
            proposals.append(child)
            encoded = self.encode_generated(child)
            if encoded is not None:
                trajectories.append(encoded)
            if len(proposals) == POLICY_POOL_SIZE:
                return proposals, trajectories
        self.fill_constructed(proposals, blocked, POLICY_POOL_SIZE, trajectories)
        return proposals, trajectories

    def generate_graph_lane(self, blocked: set[str]):
        proposals: List[str] = []
        trajectories: List[List[int]] = []
        for _ in range(600):
            first = self.choose_rank_parent()
            second = self.choose_rank_parent()
            child: Optional[str] = None
            if len(self.observations) >= 2 and self.rng.random() < 0.82:
                child = graph_crossover(first.smiles, second.smiles, self.rng)
            if child is None:
                child = first.smiles
            if self.rng.random() < 0.90 or child == first.smiles:
                mutated = graph_mutation(child, self.rng)
                if mutated is not None:
                    child = mutated
            child = canonicalize(child)
            if child is None:
                self.local_invalid += 1
                continue
            encoded = self.encode_generated(child)
            if encoded is not None:
                trajectories.append(encoded)
            if child in blocked or child in proposals:
                self.local_duplicate += 1
                continue
            proposals.append(child)
            if len(proposals) == GRAPH_POOL_SIZE:
                return proposals, trajectories
        self.fill_constructed(proposals, blocked, GRAPH_POOL_SIZE, trajectories)
        return proposals, trajectories

    def constructed_smiles(self) -> Optional[str]:
        suffixes = (
            "", "O", "N", "F", "Cl", "C#N", "C(=O)O", "C(=O)N",
            "c1ccccc1", "Oc1ccccc1", "Nc1ccncc1", "C1CCCCC1",
        )
        index = self.fallback_cursor
        self.fallback_cursor += 1
        chain = 3 + (index // len(suffixes)) % 32
        return canonicalize("C" * chain + suffixes[index % len(suffixes)])

    def fill_constructed(
        self,
        proposals: List[str],
        blocked: set[str],
        target: int,
        trajectories: List[List[int]],
    ) -> None:
        for _ in range(2_000):
            candidate = self.constructed_smiles()
            if candidate is None or candidate in blocked or candidate in proposals:
                continue
            proposals.append(candidate)
            encoded = self.encode_generated(candidate)
            if encoded is not None:
                trajectories.append(encoded)
            if len(proposals) == target:
                return
        raise RuntimeError("could not construct a complete unique proposal lane")

    def propose(self) -> List[str]:
        # Bootstrap the count-only head before the first oracle-facing policy batch.
        if not self.auxiliary_ready:
            scout_trajectories = self.sample_policy(96, 0.0)
            self.train_intrinsic_flow(scout_trajectories)
        blocked = self.seen | self.emitted
        policy_pool, policy_trajectories = self.generate_policy_lane(blocked)
        graph_blocked = blocked | set(policy_pool)
        graph_pool, graph_trajectories = self.generate_graph_lane(graph_blocked)
        self.train_intrinsic_flow(policy_trajectories + graph_trajectories)
        policy = self.select_with_surrogate(policy_pool, POLICY_SLOTS)
        graph = self.select_with_surrogate(graph_pool, GRAPH_SLOTS)
        suggestions = policy + graph
        if len(policy) != POLICY_SLOTS or len(graph) != GRAPH_SLOTS or len(suggestions) != 10:
            raise RuntimeError("proposal lane allocation did not produce five plus five")
        if len(set(suggestions)) != 10 or any(canonicalize(item) != item for item in suggestions):
            raise RuntimeError("proposal batch failed local canonical uniqueness checks")
        for index, smiles in enumerate(suggestions):
            source = "prefix_flow_policy" if index < POLICY_SLOTS else "rank_graph_ga"
            self.emitted.add(smiles)
            self.emitted_source[smiles] = source
        log_json(
            {
                "event": "suggest",
                "round": self.round,
                "policy_slots": POLICY_SLOTS,
                "rank_graph_ga_slots": GRAPH_SLOTS,
                "policy_pool": len(policy_pool),
                "rank_graph_ga_pool": len(graph_pool),
                "surrogate_weights": [
                    round(float(value), 6) for value in self.surrogate_weights
                ],
                "intrinsic_coefficient": round(self.intrinsic_coefficient, 6),
                "accepted_proposals": self.accepted_proposals,
                "local_invalid_total": self.local_invalid,
                "local_duplicate_total": self.local_duplicate,
            }
        )
        return suggestions

    def observe(self, message: Dict[str, Any]) -> None:
        accepted = message.get("accepted", [])
        new_rows: List[Tuple[str, float, str]] = []
        for entry in accepted:
            canonical = canonicalize(
                str(entry.get("canonical_smiles") or entry.get("smiles") or "")
            )
            if canonical is None:
                continue
            source = self.emitted_source.get(canonical, "feedback")
            if canonical not in self.by_smiles:
                new_rows.append((canonical, float(entry["score"]), source))
        self.update_prequential_weights(
            [row[0] for row in new_rows], [row[1] for row in new_rows]
        )
        for canonical, score, source in new_rows:
            self.add_observation(canonical, score, source)
        self.fit_surrogate()
        self.accepted_proposals += len(accepted)
        self.round += 1
        self.train_terminal_flow(steps=10)
        log_json(
            {
                "event": "observe",
                "round": self.round,
                "accepted": len(accepted),
                "accepted_proposals": self.accepted_proposals,
                "intrinsic_coefficient_next": round(self.intrinsic_coefficient, 6),
                "archive": len(self.observations),
                "log_z": round(float(self.log_z.detach()), 5),
                "surrogate_weights": [
                    round(float(value), 6) for value in self.surrogate_weights
                ],
            }
        )


def run_mode(args) -> int:
    first_line = sys.stdin.readline()
    if not first_line:
        return 0
    initial = json.loads(first_line)
    if initial.get("type") != "init" or int(initial.get("protocol_version", -1)) != 1:
        raise ValueError("expected protocol-version-1 init message")
    seed = int(initial.get("seed", 0))
    artifact_dir = str(initial.get("artifact_dir") or args.artifact_dir)
    device_name = str(initial.get("device") or args.device)
    optimizer = GeneticFlowOptimizer(artifact_dir, device_name, seed)
    for entry in initial.get("initial_observations", []):
        optimizer.add_observation(str(entry["smiles"]), float(entry["score"]), "initial")
    optimizer.fit_surrogate()
    optimizer.train_terminal_flow(steps=24)
    remaining = int(initial.get("budget_remaining", 0))
    log(
        "run: initialized observations=%d remaining=%d device=cuda:0"
        % (len(optimizer.observations), remaining)
    )
    while True:
        if remaining > 0:
            suggestions = optimizer.propose()
            sys.stdout.write(
                json.dumps({"type": "suggest", "smiles": suggestions}, separators=(",", ":"))
                + "\n"
            )
            sys.stdout.flush()
        line = sys.stdin.readline()
        if not line:
            raise RuntimeError("evaluator input closed before stop")
        message = json.loads(line)
        message_type = message.get("type")
        if message_type == "stop":
            log_json(
                {
                    "event": "stop",
                    "rounds": optimizer.round,
                    "accepted_proposals": optimizer.accepted_proposals,
                    "evaluations_used": message.get("evaluations_used"),
                    "final_best": message.get("final_best"),
                    "elapsed_seconds": round(time.monotonic() - optimizer.started, 2),
                }
            )
            break
        if message_type != "observe":
            raise ValueError("expected observe or stop message")
        optimizer.observe(message)
        remaining = int(message.get("budget_remaining", 0))
    sys.stdout.flush()
    sys.stderr.flush()
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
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
    args = parser.parse_args(argv)
    if args.mode == "prepare":
        return prepare_mode(args)
    return run_mode(args)


if __name__ == "__main__":
    raise SystemExit(main())
