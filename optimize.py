#!/usr/bin/env python3
"""Mol-GA with discounted dynamic-Thompson graph-operator scheduling.

The implementation follows the small-population, quantile-parent Mol-GA loop
and adapts Dynamic Thompson Sampling (arXiv:2004.10874) to seven molecular
graph operators.  It constructs molecules only from scored parents; the
unlabelled corpus is never used as a finite proposal pool.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import BRICS

RDLogger.DisableLog("rdApp.*")

BATCH_SIZE = 10
POPULATION_SIZE = 64
DISCOUNT = 0.90
UNIFORM_FLOOR = 0.15
MAX_HEAVY_ATOMS = 70
ARMS = (
    "ring_crossover",
    "nonring_crossover",
    "atom_mutation",
    "bond_mutation",
    "insertion_mutation",
    "deletion_mutation",
    "fragment_mutation",
)


def log_event(**payload: Any) -> None:
    sys.stderr.write(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")
    sys.stderr.flush()


def canonicalize(smiles: str) -> Optional[str]:
    try:
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            return None
        return canonicalize_mol(molecule)
    except Exception:
        return None


def canonicalize_mol(molecule) -> Optional[str]:
    """Sanitize and enforce a modest connected molecular-graph envelope."""
    try:
        Chem.SanitizeMol(molecule)
        if len(Chem.GetMolFrags(molecule)) != 1:
            return None
        heavy = molecule.GetNumHeavyAtoms()
        if heavy < 3 or heavy > MAX_HEAVY_ATOMS:
            return None
        if any(atom.GetAtomicNum() == 0 for atom in molecule.GetAtoms()):
            return None
        if any(atom.GetNumRadicalElectrons() for atom in molecule.GetAtoms()):
            return None
        text = Chem.MolToSmiles(
            molecule, canonical=True, isomericSmiles=True
        )
        check = Chem.MolFromSmiles(text)
        if check is None or len(Chem.GetMolFrags(check)) != 1:
            return None
        return Chem.MolToSmiles(check, canonical=True, isomericSmiles=True)
    except Exception:
        return None


def _copy_mol(molecule):
    return Chem.Mol(molecule)


def _cuttable_bonds(molecule, kind: str) -> list[Any]:
    bonds = [
        bond
        for bond in molecule.GetBonds()
        if not bond.IsInRing()
        and not bond.GetIsAromatic()
        and bond.GetBondType() == Chem.BondType.SINGLE
        and bond.GetBeginAtom().GetAtomicNum() > 1
        and bond.GetEndAtom().GetAtomicNum() > 1
    ]
    if kind == "ring":
        return [
            bond
            for bond in bonds
            if bond.GetBeginAtom().IsInRing() or bond.GetEndAtom().IsInRing()
        ]
    if kind == "nonring":
        return [
            bond
            for bond in bonds
            if not bond.GetBeginAtom().IsInRing()
            and not bond.GetEndAtom().IsInRing()
        ]
    if kind == "brics":
        try:
            brics_pairs = {
                tuple(sorted(pair)) for pair, _labels in BRICS.FindBRICSBonds(molecule)
            }
        except Exception:
            brics_pairs = set()
        preferred = [
            bond
            for bond in bonds
            if tuple(
                sorted((bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()))
            )
            in brics_pairs
        ]
        return preferred or bonds
    return bonds


def _cut_fragments(molecule, bond) -> list[Any]:
    """Split one acyclic bond and return the two one-port graph fragments."""
    try:
        broken = Chem.FragmentOnBonds(
            molecule,
            [bond.GetIdx()],
            addDummies=True,
            dummyLabels=[(1, 1)],
        )
        pieces = list(
            Chem.GetMolFrags(broken, asMols=True, sanitizeFrags=True)
        )
        if len(pieces) != 2:
            return []
        for piece in pieces:
            dummies = [
                atom for atom in piece.GetAtoms() if atom.GetAtomicNum() == 0
            ]
            if len(dummies) != 1 or len(list(dummies[0].GetNeighbors())) != 1:
                return []
        return pieces
    except Exception:
        return []


def _join_fragments(first, second) -> Optional[str]:
    """Reconnect two one-port fragments with a robust single graph edge."""
    try:
        combined = Chem.CombineMols(first, second)
        dummy_indices = [
            atom.GetIdx()
            for atom in combined.GetAtoms()
            if atom.GetAtomicNum() == 0
        ]
        if len(dummy_indices) != 2:
            return None
        ends: list[int] = []
        for dummy_index in dummy_indices:
            neighbors = list(combined.GetAtomWithIdx(dummy_index).GetNeighbors())
            if len(neighbors) != 1:
                return None
            ends.append(neighbors[0].GetIdx())
        if ends[0] == ends[1] or combined.GetBondBetweenAtoms(*ends) is not None:
            return None
        editable = Chem.RWMol(combined)
        editable.AddBond(ends[0], ends[1], Chem.BondType.SINGLE)
        for index in sorted(dummy_indices, reverse=True):
            editable.RemoveAtom(index)
        return canonicalize_mol(editable.GetMol())
    except Exception:
        return None


def _close_one_ring(smiles: str, rng: random.Random) -> Optional[str]:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        return None
    distances = Chem.GetDistanceMatrix(molecule)
    pairs: list[tuple[int, int]] = []
    for left in range(molecule.GetNumAtoms()):
        a = molecule.GetAtomWithIdx(left)
        if a.GetAtomicNum() not in (6, 7, 8, 15, 16) or a.GetIsAromatic():
            continue
        for right in range(left + 1, molecule.GetNumAtoms()):
            b = molecule.GetAtomWithIdx(right)
            if b.GetAtomicNum() not in (6, 7, 8, 15, 16) or b.GetIsAromatic():
                continue
            if molecule.GetBondBetweenAtoms(left, right) is not None:
                continue
            if 3 <= int(distances[left, right]) <= 6:
                pairs.append((left, right))
    rng.shuffle(pairs)
    for left, right in pairs[:32]:
        try:
            editable = Chem.RWMol(molecule)
            editable.AddBond(left, right, Chem.BondType.SINGLE)
            child = canonicalize_mol(editable.GetMol())
            if child is not None:
                return child
        except Exception:
            continue
    return None


def crossover(
    first: str, second: str, ring_lane: bool, rng: random.Random
) -> Optional[str]:
    """Exchange ring-bearing or wholly acyclic branches between two parents."""
    first_mol = Chem.MolFromSmiles(first)
    second_mol = Chem.MolFromSmiles(second)
    if first_mol is None or second_mol is None:
        return None
    kind = "ring" if ring_lane else "nonring"
    left_bonds = _cuttable_bonds(first_mol, kind)
    right_bonds = _cuttable_bonds(second_mol, kind)
    used_ring_context = bool(left_bonds and right_bonds and ring_lane)
    if not left_bonds:
        left_bonds = _cuttable_bonds(first_mol, "any")
    if not right_bonds:
        right_bonds = _cuttable_bonds(second_mol, "any")
    if not left_bonds or not right_bonds:
        return None
    left = _cut_fragments(first_mol, rng.choice(left_bonds))
    right = _cut_fragments(second_mol, rng.choice(right_bonds))
    if not left or not right:
        return None
    rng.shuffle(left)
    rng.shuffle(right)
    for left_piece in left:
        for right_piece in right:
            child = _join_fragments(left_piece, right_piece)
            if child is None or child in (first, second):
                continue
            if not ring_lane:
                return child
            child_mol = Chem.MolFromSmiles(child)
            if child_mol is not None and child_mol.GetRingInfo().NumRings() > 0:
                return child
            if not used_ring_context:
                closed = _close_one_ring(child, rng)
                if closed is not None:
                    return closed
    return None


def atom_mutation(smiles: str, rng: random.Random) -> Optional[str]:
    parent = Chem.MolFromSmiles(smiles)
    if parent is None:
        return None
    choices = [atom.GetIdx() for atom in parent.GetAtoms() if atom.GetAtomicNum() > 1]
    if not choices:
        return None
    for _ in range(12):
        editable = Chem.RWMol(parent)
        atom = editable.GetAtomWithIdx(rng.choice(choices))
        elements = (6, 7) if atom.GetIsAromatic() else (6, 6, 7, 8, 9, 16, 17)
        replacements = [number for number in elements if number != atom.GetAtomicNum()]
        if not replacements:
            continue
        try:
            atom.SetAtomicNum(rng.choice(replacements))
            atom.SetFormalCharge(0)
            atom.SetNumExplicitHs(0)
            atom.SetNoImplicit(False)
            child = canonicalize_mol(editable.GetMol())
            if child is not None and child != smiles:
                return child
        except Exception:
            continue
    return None


def bond_mutation(smiles: str, rng: random.Random) -> Optional[str]:
    parent = Chem.MolFromSmiles(smiles)
    if parent is None:
        return None
    bonds = [
        bond
        for bond in parent.GetBonds()
        if not bond.IsInRing()
        and not bond.GetIsAromatic()
        and bond.GetBondType() in (Chem.BondType.SINGLE, Chem.BondType.DOUBLE)
        and bond.GetBeginAtom().GetAtomicNum() > 1
        and bond.GetEndAtom().GetAtomicNum() > 1
    ]
    rng.shuffle(bonds)
    for bond in bonds[:24]:
        try:
            editable = Chem.RWMol(parent)
            target = editable.GetBondWithIdx(bond.GetIdx())
            target.SetBondType(
                Chem.BondType.DOUBLE
                if target.GetBondType() == Chem.BondType.SINGLE
                else Chem.BondType.SINGLE
            )
            child = canonicalize_mol(editable.GetMol())
            if child is not None and child != smiles:
                return child
        except Exception:
            continue
    return None


def insertion_mutation(smiles: str, rng: random.Random) -> Optional[str]:
    parent = Chem.MolFromSmiles(smiles)
    if parent is None:
        return None
    bonds = _cuttable_bonds(parent, "any")
    rng.shuffle(bonds)
    for bond in bonds[:24]:
        for atomic_number in rng.sample([6, 6, 7, 8], 4):
            try:
                editable = Chem.RWMol(parent)
                begin, end = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
                editable.RemoveBond(begin, end)
                middle = editable.AddAtom(Chem.Atom(atomic_number))
                editable.AddBond(begin, middle, Chem.BondType.SINGLE)
                editable.AddBond(middle, end, Chem.BondType.SINGLE)
                child = canonicalize_mol(editable.GetMol())
                if child is not None and child != smiles:
                    return child
            except Exception:
                continue
    return None


def deletion_mutation(smiles: str, rng: random.Random) -> Optional[str]:
    parent = Chem.MolFromSmiles(smiles)
    if parent is None or parent.GetNumHeavyAtoms() <= 4:
        return None
    candidates = [
        atom.GetIdx()
        for atom in parent.GetAtoms()
        if not atom.IsInRing()
        and atom.GetAtomicNum() > 1
        and atom.GetDegree() in (1, 2)
        and all(
            bond.GetBondType() == Chem.BondType.SINGLE and not bond.GetIsAromatic()
            for bond in atom.GetBonds()
        )
    ]
    rng.shuffle(candidates)
    for index in candidates[:32]:
        try:
            editable = Chem.RWMol(parent)
            neighbors = [atom.GetIdx() for atom in editable.GetAtomWithIdx(index).GetNeighbors()]
            if len(neighbors) == 2:
                if editable.GetBondBetweenAtoms(neighbors[0], neighbors[1]) is not None:
                    continue
                editable.AddBond(neighbors[0], neighbors[1], Chem.BondType.SINGLE)
            editable.RemoveAtom(index)
            child = canonicalize_mol(editable.GetMol())
            if child is not None and child != smiles:
                return child
        except Exception:
            continue
    return None


def fragment_mutation(first: str, second: str, rng: random.Random) -> Optional[str]:
    """Keep the first parent's largest core and transplant a second-parent fragment."""
    first_mol = Chem.MolFromSmiles(first)
    second_mol = Chem.MolFromSmiles(second)
    if first_mol is None or second_mol is None:
        return None
    first_bonds = _cuttable_bonds(first_mol, "brics")
    second_bonds = _cuttable_bonds(second_mol, "brics")
    if not first_bonds or not second_bonds:
        return None
    first_pieces = _cut_fragments(first_mol, rng.choice(first_bonds))
    second_pieces = _cut_fragments(second_mol, rng.choice(second_bonds))
    if not first_pieces or not second_pieces:
        return None
    core = max(first_pieces, key=lambda mol: mol.GetNumHeavyAtoms())
    donors = sorted(second_pieces, key=lambda mol: mol.GetNumHeavyAtoms())
    donor = donors[0] if rng.random() < 0.75 else rng.choice(donors)
    child = _join_fragments(core, donor)
    return child if child not in (first, second) else None


@dataclass(frozen=True)
class Member:
    smiles: str
    score: float


@dataclass(frozen=True)
class Pending:
    arm: int
    best_parent_score: float


class DynamicThompsonMolGA:
    def __init__(self, seed: int, initial_observations: Sequence[dict[str, Any]]) -> None:
        self.seed = int(seed)
        random.seed(self.seed)
        np.random.seed(self.seed)
        self.rng = random.Random(self.seed)
        self.np_rng = np.random.default_rng(self.seed)
        self.alpha = np.ones(len(ARMS), dtype=np.float64)
        self.beta = np.ones(len(ARMS), dtype=np.float64)
        self.population: list[Member] = []
        self.seen: set[str] = set()
        self.emitted: set[str] = set()
        self.pending: dict[str, Pending] = {}
        self.round_index = 0
        self.started = time.monotonic()
        for row in initial_observations:
            smiles = canonicalize(str(row["smiles"]))
            if smiles is None:
                continue
            member = Member(smiles, float(row["score"]))
            self.population.append(member)
            self.seen.add(smiles)
        self._greedy_update([])
        if not self.population:
            raise ValueError("init contained no valid molecular observations")

    def _greedy_update(self, additions: Sequence[Member]) -> None:
        by_smiles = {member.smiles: member for member in self.population}
        for member in additions:
            previous = by_smiles.get(member.smiles)
            if previous is None or member.score > previous.score:
                by_smiles[member.smiles] = member
        self.population = sorted(
            by_smiles.values(), key=lambda item: (-item.score, item.smiles)
        )[:POPULATION_SIZE]

    def _parent_pool(self) -> list[Member]:
        count = max(1, int(math.ceil(len(self.population) / 2.0)))
        return self.population[:count]

    def _parents(self) -> tuple[Member, Member]:
        pool = self._parent_pool()
        first = self.rng.choice(pool)
        alternatives = [member for member in pool if member.smiles != first.smiles]
        second = self.rng.choice(alternatives or pool)
        return first, second

    def _operator(self, arm: int, first: Member, second: Member) -> Optional[str]:
        name = ARMS[arm]
        if name == "ring_crossover":
            return crossover(first.smiles, second.smiles, True, self.rng)
        if name == "nonring_crossover":
            return crossover(first.smiles, second.smiles, False, self.rng)
        if name == "atom_mutation":
            return atom_mutation(first.smiles, self.rng)
        if name == "bond_mutation":
            return bond_mutation(first.smiles, self.rng)
        if name == "insertion_mutation":
            return insertion_mutation(first.smiles, self.rng)
        if name == "deletion_mutation":
            return deletion_mutation(first.smiles, self.rng)
        return fragment_mutation(first.smiles, second.smiles, self.rng)

    def _one_child(self, arm: int, blocked: set[str]) -> tuple[str, Pending]:
        uses_two_parents = arm in (0, 1, 6)
        for _ in range(600):
            first, second = self._parents()
            child = self._operator(arm, first, second)
            if child is None or child in blocked:
                continue
            best_parent = max(first.score, second.score) if uses_two_parents else first.score
            return child, Pending(arm=arm, best_parent_score=best_parent)
        raise RuntimeError(f"{ARMS[arm]} could not generate a unique valid child")

    def _thompson_probabilities(self) -> np.ndarray:
        draws = self.np_rng.beta(
            np.maximum(self.alpha, 1.0e-6), np.maximum(self.beta, 1.0e-6)
        )
        total = float(draws.sum())
        learned = draws / total if total > 0.0 else np.full(len(ARMS), 1.0 / len(ARMS))
        return (1.0 - UNIFORM_FLOOR) * learned + UNIFORM_FLOOR / len(ARMS)

    def propose(self) -> list[str]:
        probabilities = self._thompson_probabilities()
        forced_arm = self.round_index % len(ARMS)
        scheduled = [forced_arm]
        scheduled.extend(
            int(value)
            for value in self.np_rng.choice(
                len(ARMS), size=BATCH_SIZE - 1, replace=True, p=probabilities
            )
        )
        suggestions: list[str] = []
        batch_pending: dict[str, Pending] = {}
        blocked = self.seen | self.emitted
        for arm in scheduled:
            child, pending = self._one_child(arm, blocked | set(suggestions))
            suggestions.append(child)
            batch_pending[child] = pending
        if len(suggestions) != BATCH_SIZE or len(set(suggestions)) != BATCH_SIZE:
            raise RuntimeError("operator scheduler did not produce exactly ten unique molecules")
        if any(canonicalize(smiles) != smiles for smiles in suggestions):
            raise RuntimeError("local graph validation failed before suggestion")
        self.pending = batch_pending
        self.emitted.update(suggestions)
        log_event(
            event="suggest",
            round=self.round_index,
            forced_arm=ARMS[forced_arm],
            scheduled=[ARMS[index] for index in scheduled],
            probabilities=[round(float(value), 6) for value in probabilities],
            population=len(self.population),
        )
        return suggestions

    @staticmethod
    def _percentile(value: float, values: Sequence[float]) -> float:
        if not values:
            return 0.5
        below = sum(other < value for other in values)
        equal = sum(other == value for other in values)
        return (below + 0.5 * equal) / len(values)

    def observe(self, message: dict[str, Any]) -> None:
        accepted_rows = list(message.get("accepted", []))
        pre_population = list(self.population)
        pre_scores = [member.score for member in pre_population]
        additions: list[Member] = []
        credited = np.zeros(len(ARMS), dtype=np.int64)
        gains = np.zeros(len(ARMS), dtype=np.float64)
        if accepted_rows:
            self.alpha *= DISCOUNT
            self.beta *= DISCOUNT
        for row in accepted_rows:
            smiles = canonicalize(
                str(row.get("canonical_smiles") or row.get("smiles") or "")
            )
            if smiles is None:
                continue
            score = float(row["score"])
            pending = self.pending.get(smiles)
            if pending is not None:
                augmented = pre_scores + [score]
                child_rank = self._percentile(score, augmented)
                parent_rank = self._percentile(pending.best_parent_score, augmented)
                gain = min(1.0, max(0.0, child_rank - parent_rank))
                self.alpha[pending.arm] += gain
                self.beta[pending.arm] += 1.0 - gain
                credited[pending.arm] += 1
                gains[pending.arm] += gain
            additions.append(Member(smiles, score))
            self.seen.add(smiles)
        self._greedy_update(additions)
        self.pending = {}
        self.round_index += 1
        log_event(
            event="observe",
            round=self.round_index,
            accepted=len(additions),
            credited=credited.tolist(),
            rank_gains=[round(float(value), 6) for value in gains],
            alpha=[round(float(value), 6) for value in self.alpha],
            beta=[round(float(value), 6) for value in self.beta],
            population=len(self.population),
        )


def prepare_mode(args: argparse.Namespace) -> int:
    """No learned prior is required; publish a tiny deterministic artifact."""
    random.seed(int(args.seed))
    np.random.seed(int(args.seed))
    artifact_dir = Path(args.artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "method": "discounted-dynamic-thompson-mol-ga",
        "seed": int(args.seed),
        "device": str(args.device),
    }
    (artifact_dir / "method.json").write_text(
        json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    log_event(event="prepare", device=args.device, artifact="method.json")
    return 0


def _write_suggestion(smiles: Sequence[str]) -> None:
    sys.stdout.write(
        json.dumps({"type": "suggest", "smiles": list(smiles)}, separators=(",", ":"))
        + "\n"
    )
    sys.stdout.flush()


def run_mode(args: argparse.Namespace) -> int:
    first_line = sys.stdin.readline()
    if not first_line:
        return 0
    initial = json.loads(first_line)
    if initial.get("type") != "init" or int(initial.get("protocol_version", -1)) != 1:
        raise ValueError("expected protocol-version-1 init message")
    seed = int(initial.get("seed", 0))
    optimizer = DynamicThompsonMolGA(seed, initial.get("initial_observations", []))
    remaining = int(initial.get("budget_remaining", 0))
    log_event(
        event="init",
        observations=len(optimizer.population),
        budget_remaining=remaining,
        device=str(initial.get("device") or args.device),
    )
    while True:
        if remaining > 0:
            _write_suggestion(optimizer.propose())
        line = sys.stdin.readline()
        if not line:
            raise RuntimeError("evaluator input closed before stop")
        message = json.loads(line)
        message_type = message.get("type")
        if message_type == "stop":
            log_event(
                event="stop",
                rounds=optimizer.round_index,
                evaluations_used=message.get("evaluations_used"),
                elapsed_seconds=round(time.monotonic() - optimizer.started, 3),
            )
            return 0
        if message_type != "observe":
            raise ValueError("expected observe or stop message")
        optimizer.observe(message)
        remaining = int(message.get("budget_remaining", 0))


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)

    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--corpus", required=True)
    prepare.add_argument("--artifact-dir", required=True)
    prepare.add_argument("--seed", required=True, type=int)
    prepare.add_argument("--device", required=True, choices=("cuda",))

    run = subparsers.add_parser("run")
    run.add_argument("--artifact-dir", required=True)
    run.add_argument("--device", required=True, choices=("cuda",))

    args = parser.parse_args(argv)
    return prepare_mode(args) if args.mode == "prepare" else run_mode(args)


if __name__ == "__main__":
    raise SystemExit(main())
