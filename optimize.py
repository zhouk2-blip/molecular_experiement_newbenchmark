#!/usr/bin/env python3
"""Permutation-invariant GraphEBM with task-local reward-energy composition.

Preparation learns a compact molecular graph energy from unlabeled GuacaMol
atom/bond tensors by persistent contrastive divergence.  The model's pooled
soft-graph embedding is frozen at optimization time.  Each task independently
fits a conjugate Bayesian linear rank head, draws six reward heads for six
fresh-noise Langevin islands, and retains two prior-only islands.  All 192
particles undergo 32 projected annealed Langevin steps; only sanitized unseen
de novo terminal graphs enter sampled-upper-tail and Morgan-logdet selection.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from torch import nn


RDLogger.DisableLog("rdApp.*")

MAX_NODES = 40
MIN_GEN_NODES = 6
MAX_GEN_NODES = 30
BATCH_SIZE = 10
N_ISLANDS = 8
GUIDED_ISLANDS = 6
PARTICLES_PER_ISLAND = 24
N_PARTICLES = N_ISLANDS * PARTICLES_PER_ISLAND
LANGEVIN_STEPS = 32
EMBED_DIM = 64
HIDDEN_DIM = 64
MESSAGE_LAYERS = 3
PREP_GRAPHS = 12000
PREP_STEPS = 420
PREP_BATCH = 64
PERSISTENT_CHAINS = 192
CD_STEPS = 4
UTILITY_DRAWS = 16

# PAD plus common GuacaMol heavy atoms and an explicit unknown bucket.  Unknown
# atoms are embeddable for task feedback but are never decoded by the generator.
ATOM_NUMBERS = (0, 6, 7, 8, 9, 15, 16, 17, 35, 53, 5, 14, -1)
ATOM_TO_ID = {number: index for index, number in enumerate(ATOM_NUMBERS)}
UNK_ATOM_ID = len(ATOM_NUMBERS) - 1
ATOM_DIM = len(ATOM_NUMBERS)
BOND_DIM = 4  # none, single, double, triple (aromatic inputs are kekulized)
BOND_ORDERS = (0.0, 1.0, 2.0, 3.0)
ATOM_VALENCE = (0.0, 4.0, 3.0, 2.0, 1.0, 3.0, 2.0, 1.0, 1.0, 1.0, 3.0, 4.0, 4.0)
INTERIOR_ATOM_IDS = (1, 2, 3, 6)  # C, N, O, S
ENDPOINT_ATOM_IDS = (1, 2, 3, 4, 6, 7, 8)  # plus F, Cl, Br
DECODE_VALENCE = {
    1: 4,
    2: 3,
    3: 2,
    4: 1,
    6: 2,
    7: 1,
    8: 1,
}


def log(message: str) -> None:
    sys.stderr.write(message + "\n")
    sys.stderr.flush()


def jlog(payload: Dict[str, Any]) -> None:
    sys.stderr.write(json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n")
    sys.stderr.flush()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(name: str) -> torch.device:
    if name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        return torch.device("cuda:0")
    return torch.device("cpu")


def canonicalize(smiles: str) -> Optional[str]:
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or len(Chem.GetMolFrags(mol)) != 1:
            return None
        heavy = mol.GetNumHeavyAtoms()
        if heavy < 4 or heavy > MAX_NODES:
            return None
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    except Exception:
        return None


def molecule_to_graph(
    smiles: str, permutation: Optional[np.ndarray] = None
) -> Optional[Tuple[np.ndarray, np.ndarray, int]]:
    """Encode one molecule as fixed-width atom and symmetric bond one-hots."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        mol = Chem.RemoveHs(mol)
        count = mol.GetNumAtoms()
        if count < 1 or count > MAX_NODES or len(Chem.GetMolFrags(mol)) != 1:
            return None
        work = Chem.Mol(mol)
        try:
            Chem.Kekulize(work, clearAromaticFlags=True)
        except Exception:
            work = Chem.Mol(mol)
        atom_ids = np.asarray(
            [ATOM_TO_ID.get(atom.GetAtomicNum(), UNK_ATOM_ID) for atom in work.GetAtoms()],
            dtype=np.int64,
        )
        if permutation is None:
            permutation = np.arange(count, dtype=np.int64)
        else:
            permutation = np.asarray(permutation, dtype=np.int64)
            if len(permutation) != count:
                return None
        inverse = np.empty(count, dtype=np.int64)
        inverse[permutation] = np.arange(count, dtype=np.int64)
        atom_ids = atom_ids[permutation]
        padded_atoms = np.zeros(MAX_NODES, dtype=np.int64)
        padded_atoms[:count] = atom_ids
        bond_ids = np.zeros((MAX_NODES, MAX_NODES), dtype=np.int64)
        for bond in work.GetBonds():
            left = int(inverse[bond.GetBeginAtomIdx()])
            right = int(inverse[bond.GetEndAtomIdx()])
            kind = bond.GetBondType()
            if kind == Chem.BondType.DOUBLE:
                value = 2
            elif kind == Chem.BondType.TRIPLE:
                value = 3
            else:
                value = 1
            bond_ids[left, right] = value
            bond_ids[right, left] = value
        atom_one_hot = np.eye(ATOM_DIM, dtype=np.float32)[padded_atoms]
        bond_one_hot = np.eye(BOND_DIM, dtype=np.float32)[bond_ids]
        return atom_one_hot, bond_one_hot, count
    except Exception:
        return None


class GraphEBM(nn.Module):
    """A compact permutation-equivariant message passer with invariant energy."""

    def __init__(
        self,
        atom_dim: int = ATOM_DIM,
        hidden_dim: int = HIDDEN_DIM,
        embedding_dim: int = EMBED_DIM,
        layers: int = MESSAGE_LAYERS,
    ) -> None:
        super().__init__()
        self.atom_dim = int(atom_dim)
        self.hidden_dim = int(hidden_dim)
        self.embedding_dim = int(embedding_dim)
        self.atom_input = nn.Linear(atom_dim, hidden_dim)
        self.updates = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(2 * hidden_dim, 2 * hidden_dim),
                    nn.SiLU(),
                    nn.Linear(2 * hidden_dim, hidden_dim),
                )
                for _ in range(layers)
            ]
        )
        self.norms = nn.ModuleList([nn.LayerNorm(hidden_dim) for _ in range(layers)])
        self.embedding_net = nn.Sequential(
            nn.Linear(3 * hidden_dim + 2, 2 * hidden_dim),
            nn.SiLU(),
            nn.Linear(2 * hidden_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
        )
        self.energy_net = nn.Sequential(
            nn.Linear(embedding_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.SiLU(),
            nn.Linear(hidden_dim // 2, 1),
        )
        self.register_buffer(
            "bond_orders", torch.tensor(BOND_ORDERS, dtype=torch.float32)
        )

    def soft_embedding(self, atoms: torch.Tensor, bonds: torch.Tensor) -> torch.Tensor:
        node_weight = (1.0 - atoms[..., 0]).clamp(0.0, 1.0)
        h = self.atom_input(atoms)
        adjacency = (bonds * self.bond_orders).sum(dim=-1)
        eye = torch.eye(adjacency.shape[1], device=adjacency.device, dtype=torch.bool)
        adjacency = adjacency.masked_fill(eye.unsqueeze(0), 0.0)
        adjacency = adjacency * node_weight.unsqueeze(1) * node_weight.unsqueeze(2)
        degree = adjacency.sum(dim=-1, keepdim=True).clamp_min(1.0)
        for update, norm in zip(self.updates, self.norms):
            message = torch.bmm(adjacency, h) / degree
            h = norm(h + update(torch.cat((h, message), dim=-1)))
        weight = node_weight.unsqueeze(-1)
        count = node_weight.sum(dim=1, keepdim=True).clamp_min(1.0)
        mean = (h * weight).sum(dim=1) / count
        second = ((h * h) * weight).sum(dim=1) / count
        masked = h.masked_fill(weight <= 1e-4, -1e4)
        maximum = masked.max(dim=1).values
        maximum = torch.where(count > 0.5, maximum, torch.zeros_like(maximum))
        edge_count = adjacency.sum(dim=(1, 2), keepdim=False).unsqueeze(1) * 0.5
        graph_stats = torch.cat(
            (
                count / float(MAX_NODES),
                edge_count / float(MAX_NODES * MAX_NODES),
            ),
            dim=1,
        )
        return self.embedding_net(torch.cat((mean, torch.sqrt(second + 1e-6), maximum, graph_stats), dim=1))

    def forward(
        self, atoms: torch.Tensor, bonds: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        embedding = self.soft_embedding(atoms, bonds)
        return self.energy_net(embedding).squeeze(-1), embedding


def active_mask(counts: torch.Tensor, orders: torch.Tensor) -> torch.Tensor:
    batch = counts.shape[0]
    mask = torch.zeros((batch, MAX_NODES), dtype=torch.bool, device=counts.device)
    ranks = torch.arange(MAX_NODES, device=counts.device).unsqueeze(0)
    active_by_rank = ranks < counts.unsqueeze(1)
    mask.scatter_(1, orders, active_by_rank)
    return mask


def project_relaxed(
    atom_logits: torch.Tensor,
    bond_logits: torch.Tensor,
    counts: torch.Tensor,
    orders: torch.Tensor,
) -> None:
    """Stepwise atom-count, symmetry, connectivity, and soft-valence projection."""
    with torch.no_grad():
        atom_logits.clamp_(-9.0, 9.0)
        bond_logits.clamp_(-9.0, 9.0)
        active = active_mask(counts, orders)
        atom_logits[..., 0].masked_fill_(active, -7.0)
        atom_logits[..., 0].masked_fill_(~active, 7.0)
        atom_logits[..., 1:].masked_fill_((~active).unsqueeze(-1), -7.0)

        disallowed_interior = [
            index for index in range(1, ATOM_DIM) if index not in INTERIOR_ATOM_IDS
        ]
        ranks = torch.arange(MAX_NODES, device=counts.device).unsqueeze(0)
        internal_by_rank = (ranks >= 1) & (ranks < (counts - 1).unsqueeze(1))
        internal = torch.zeros_like(active)
        internal.scatter_(1, orders, internal_by_rank)
        for atom_id in disallowed_interior:
            atom_logits[..., atom_id].masked_fill_(internal, -7.0)

        bond_logits.copy_(0.5 * (bond_logits + bond_logits.transpose(1, 2)))
        valid_pair = active.unsqueeze(1) & active.unsqueeze(2)
        diagonal = torch.eye(MAX_NODES, dtype=torch.bool, device=bond_logits.device)
        valid_pair &= ~diagonal.unsqueeze(0)
        bond_logits[..., 0].masked_fill_(~valid_pair, 7.0)
        bond_logits[..., 1:].masked_fill_((~valid_pair).unsqueeze(-1), -7.0)

        # Every relaxed graph contains a random spanning path throughout the
        # dynamics, so no energy/reward gradient can disconnect a particle.
        edge_ranks = torch.arange(MAX_NODES - 1, device=counts.device).unsqueeze(0)
        path_valid = edge_ranks < (counts - 1).unsqueeze(1)
        batch_indices = torch.arange(len(counts), device=counts.device).unsqueeze(1)
        batch_indices = batch_indices.expand(-1, MAX_NODES - 1)[path_valid]
        left = orders[:, :-1][path_valid]
        right = orders[:, 1:][path_valid]
        none_values = bond_logits[batch_indices, left, right, 0]
        single_values = bond_logits[batch_indices, left, right, 1]
        bond_logits[batch_indices, left, right, 0] = torch.minimum(
            none_values, torch.full_like(none_values, -3.5)
        )
        bond_logits[batch_indices, right, left, 0] = bond_logits[
            batch_indices, left, right, 0
        ]
        bond_logits[batch_indices, left, right, 1] = torch.maximum(
            single_values, torch.full_like(single_values, 3.5)
        )
        bond_logits[batch_indices, right, left, 1] = bond_logits[
            batch_indices, left, right, 1
        ]

        atom_prob = torch.softmax(atom_logits, dim=-1)
        bond_prob = torch.softmax(bond_logits, dim=-1)
        capacities = (
            atom_prob
            * torch.tensor(ATOM_VALENCE, device=atom_logits.device, dtype=atom_logits.dtype)
        ).sum(dim=-1).clamp_min(1.0)
        expected_order = (
            bond_prob
            * torch.tensor(BOND_ORDERS, device=bond_logits.device, dtype=bond_logits.dtype)
        ).sum(dim=-1)
        expected_valence = expected_order.sum(dim=-1)
        excess = torch.clamp(expected_valence / capacities, min=1.0)
        penalty = 0.65 * torch.log(excess)
        bond_logits[..., 1:] -= 0.5 * (
            penalty.unsqueeze(2).unsqueeze(-1)
            + penalty.unsqueeze(1).unsqueeze(-1)
        )
        bond_logits.copy_(0.5 * (bond_logits + bond_logits.transpose(1, 2)))


def fresh_logits(
    counts: torch.Tensor,
    orders: torch.Tensor,
    atom_log_prior: torch.Tensor,
    bond_log_prior: torch.Tensor,
    generator: torch.Generator,
) -> Tuple[torch.Tensor, torch.Tensor]:
    batch = len(counts)
    device = counts.device
    atoms = atom_log_prior.view(1, 1, -1).expand(batch, MAX_NODES, -1).clone()
    bonds = bond_log_prior.view(1, 1, 1, -1).expand(
        batch, MAX_NODES, MAX_NODES, -1
    ).clone()
    atoms += 1.25 * torch.randn(
        atoms.shape, generator=generator, device=device, dtype=atoms.dtype
    )
    bonds += 1.25 * torch.randn(
        bonds.shape, generator=generator, device=device, dtype=bonds.dtype
    )
    project_relaxed(atoms, bonds, counts, orders)
    return atoms, bonds


def collect_unlabeled_graphs(
    corpus_path: str, seed: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed + 991)
    atoms: List[np.ndarray] = []
    bonds: List[np.ndarray] = []
    counts: List[int] = []
    with open(corpus_path, "r", encoding="utf-8") as handle:
        for line_index, line in enumerate(handle):
            smiles = line.strip()
            if not smiles:
                continue
            graph = molecule_to_graph(smiles)
            if graph is None:
                continue
            atom, bond, count = graph
            # A deterministic permutation is an explicit implementation check
            # that no canonical atom index can leak into the invariant energy.
            permutation = rng.permutation(count)
            graph = molecule_to_graph(smiles, permutation)
            if graph is None:
                continue
            atom, bond, count = graph
            atoms.append(atom.astype(np.uint8))
            bonds.append(bond.astype(np.uint8))
            counts.append(count)
            if len(atoms) >= PREP_GRAPHS:
                break
    if len(atoms) < 1000:
        raise RuntimeError("too few unlabeled molecular graphs for GraphEBM preparation")
    return np.stack(atoms), np.stack(bonds), np.asarray(counts, dtype=np.int64)


def empirical_priors(
    atoms: np.ndarray, bonds: np.ndarray, counts: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    atom_counts = atoms.sum(axis=(0, 1)).astype(np.float64) + 1.0
    # Active atoms, rather than PAD slots, define the categorical atom prior.
    atom_counts[0] = max(1.0, 0.02 * float(counts.sum()))
    atom_prior = atom_counts / atom_counts.sum()
    active_bonds = np.zeros(BOND_DIM, dtype=np.float64)
    for row, count in enumerate(counts):
        matrix = bonds[row, :count, :count]
        active_bonds += matrix.sum(axis=(0, 1))
    active_bonds += 1.0
    bond_prior = active_bonds / active_bonds.sum()
    return np.log(atom_prior + 1e-8), np.log(bond_prior + 1e-8)


def random_counts_orders(
    count_values: np.ndarray,
    batch: int,
    rng: np.random.Generator,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    clipped = np.clip(count_values, MIN_GEN_NODES, MAX_GEN_NODES)
    chosen = rng.choice(clipped, size=batch, replace=True)
    order_rows = np.stack([rng.permutation(MAX_NODES) for _ in range(batch)])
    return (
        torch.tensor(chosen, dtype=torch.long, device=device),
        torch.tensor(order_rows, dtype=torch.long, device=device),
    )


def run_prepare(args: argparse.Namespace) -> int:
    seed_everything(int(args.seed))
    device = choose_device(str(args.device))
    os.makedirs(args.artifact_dir, exist_ok=True)
    began = time.monotonic()
    atom_data, bond_data, count_data = collect_unlabeled_graphs(args.corpus, int(args.seed))
    atom_log_prior_np, bond_log_prior_np = empirical_priors(
        atom_data, bond_data, count_data
    )
    model = GraphEBM().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.0e-4, weight_decay=1e-5)
    rng = np.random.default_rng(int(args.seed) + 17011)
    generator = torch.Generator(device=device.type)
    generator.manual_seed(int(args.seed) + 29021)
    count_tensor, order_tensor = random_counts_orders(
        count_data, PERSISTENT_CHAINS, rng, device
    )
    atom_prior = torch.tensor(atom_log_prior_np, dtype=torch.float32, device=device)
    bond_prior = torch.tensor(bond_log_prior_np, dtype=torch.float32, device=device)
    negative_atoms, negative_bonds = fresh_logits(
        count_tensor, order_tensor, atom_prior, bond_prior, generator
    )
    model.train()
    for step in range(PREP_STEPS):
        # Persistent chains receive small fresh-noise restarts but are otherwise
        # carried across updates, implementing bounded persistent CD.
        reset_count = max(1, PERSISTENT_CHAINS // 20)
        reset = rng.choice(PERSISTENT_CHAINS, size=reset_count, replace=False)
        reset_counts, reset_orders = random_counts_orders(count_data, reset_count, rng, device)
        reset_atoms, reset_bonds = fresh_logits(
            reset_counts, reset_orders, atom_prior, bond_prior, generator
        )
        reset_tensor = torch.tensor(reset, dtype=torch.long, device=device)
        negative_atoms[reset_tensor] = reset_atoms
        negative_bonds[reset_tensor] = reset_bonds
        count_tensor[reset_tensor] = reset_counts
        order_tensor[reset_tensor] = reset_orders

        for _ in range(CD_STEPS):
            atom_variable = negative_atoms.detach().requires_grad_(True)
            bond_variable = negative_bonds.detach().requires_grad_(True)
            energy, _embedding = model(
                torch.softmax(atom_variable, dim=-1),
                torch.softmax(bond_variable, dim=-1),
            )
            atom_grad, bond_grad = torch.autograd.grad(
                energy.sum(), (atom_variable, bond_variable)
            )
            with torch.no_grad():
                negative_atoms = atom_variable - 0.055 * torch.nan_to_num(atom_grad).clamp(-5.0, 5.0)
                negative_bonds = bond_variable - 0.055 * torch.nan_to_num(bond_grad).clamp(-5.0, 5.0)
                negative_atoms += math.sqrt(0.055) * torch.randn(
                    negative_atoms.shape,
                    generator=generator,
                    device=device,
                    dtype=negative_atoms.dtype,
                )
                negative_bonds += math.sqrt(0.055) * torch.randn(
                    negative_bonds.shape,
                    generator=generator,
                    device=device,
                    dtype=negative_bonds.dtype,
                )
                project_relaxed(
                    negative_atoms, negative_bonds, count_tensor, order_tensor
                )

        indices = rng.integers(0, len(atom_data), size=PREP_BATCH)
        positive_atoms = torch.tensor(
            atom_data[indices], dtype=torch.float32, device=device
        )
        positive_bonds = torch.tensor(
            bond_data[indices], dtype=torch.float32, device=device
        )
        negative_atom_prob = torch.softmax(negative_atoms.detach(), dim=-1)
        negative_bond_prob = torch.softmax(negative_bonds.detach(), dim=-1)
        positive_energy, _ = model(positive_atoms, positive_bonds)
        negative_energy, _ = model(negative_atom_prob, negative_bond_prob)
        loss = positive_energy.mean() - negative_energy.mean()
        loss = loss + 0.001 * (
            positive_energy.square().mean() + negative_energy.square().mean()
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        if step % 100 == 0 or step == PREP_STEPS - 1:
            jlog(
                {
                    "event": "graphebm_prepare",
                    "step": step,
                    "graphs": int(len(atom_data)),
                    "positive_energy": round(float(positive_energy.mean().detach()), 6),
                    "negative_energy": round(float(negative_energy.mean().detach()), 6),
                    "loss": round(float(loss.detach()), 6),
                }
            )

    model.eval()
    torch.save(
        {key: value.detach().cpu() for key, value in model.state_dict().items()},
        os.path.join(args.artifact_dir, "graphebm.pt"),
    )
    histogram = collections.Counter(int(value) for value in count_data)
    config = {
        "schema_version": 1,
        "atom_numbers": list(ATOM_NUMBERS),
        "max_nodes": MAX_NODES,
        "hidden_dim": HIDDEN_DIM,
        "embedding_dim": EMBED_DIM,
        "message_layers": MESSAGE_LAYERS,
        "atom_log_prior": atom_log_prior_np.tolist(),
        "bond_log_prior": bond_log_prior_np.tolist(),
        "count_histogram": {str(key): int(value) for key, value in sorted(histogram.items())},
        "training_graphs": int(len(atom_data)),
        "training_steps": PREP_STEPS,
        "persistent_chains": PERSISTENT_CHAINS,
    }
    with open(os.path.join(args.artifact_dir, "config.json"), "w", encoding="utf-8") as handle:
        json.dump(config, handle, sort_keys=True)
    jlog(
        {
            "event": "prepare_complete",
            "graphs": int(len(atom_data)),
            "parameters": int(sum(value.numel() for value in model.parameters())),
            "elapsed_s": round(time.monotonic() - began, 2),
            "device": str(device),
        }
    )
    return 0


@dataclass
class Observation:
    smiles: str
    score: float


@dataclass
class TerminalCandidate:
    smiles: str
    island: int
    embedding: Optional[np.ndarray] = None
    utility: float = 0.0


def tie_ranks(scores: Sequence[float]) -> np.ndarray:
    values = np.asarray(scores, dtype=np.float64)
    if not len(values):
        return values
    order = np.argsort(values, kind="mergesort")
    ranks = np.zeros(len(values), dtype=np.float64)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (0.5 * (start + end - 1) + 0.5) / len(values)
        start = end
    return ranks


class GraphParticleOptimizer:
    def __init__(self, artifact_dir: str, device_name: str, seed: int) -> None:
        self.started = time.monotonic()
        self.seed = int(seed)
        seed_everything(self.seed)
        self.device = choose_device(device_name)
        with open(os.path.join(artifact_dir, "config.json"), "r", encoding="utf-8") as handle:
            self.config = json.load(handle)
        self.model = GraphEBM(
            atom_dim=len(self.config["atom_numbers"]),
            hidden_dim=int(self.config["hidden_dim"]),
            embedding_dim=int(self.config["embedding_dim"]),
            layers=int(self.config["message_layers"]),
        ).to(self.device)
        state = torch.load(
            os.path.join(artifact_dir, "graphebm.pt"),
            map_location="cpu",
            weights_only=True,
        )
        self.model.load_state_dict(state)
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.atom_prior = torch.tensor(
            self.config["atom_log_prior"], dtype=torch.float32, device=self.device
        )
        self.bond_prior = torch.tensor(
            self.config["bond_log_prior"], dtype=torch.float32, device=self.device
        )
        counts: List[int] = []
        for key, value in self.config["count_histogram"].items():
            counts.extend([int(key)] * int(value))
        self.count_values = np.asarray(counts, dtype=np.int64)
        self.rng = random.Random(self.seed + 4103)
        self.np_rng = np.random.default_rng(self.seed + 7207)
        self.torch_generator = torch.Generator(device=self.device.type)
        self.torch_generator.manual_seed(self.seed + 11117)
        self.observations: List[Observation] = []
        self.by_smiles: Dict[str, Observation] = {}
        self.seen: set = set()
        self.embedding_cache: Dict[str, np.ndarray] = {}
        self.fp_cache: Dict[str, Any] = {}
        self.round = 0
        self.generation_counter: collections.Counter = collections.Counter()
        self.posterior_mean = np.zeros(EMBED_DIM + 1, dtype=np.float64)
        self.posterior_mean[-1] = 0.5
        self.posterior_cov = np.eye(EMBED_DIM + 1, dtype=np.float64)

    def add_observation(self, smiles: str, score: float) -> None:
        canonical = canonicalize(smiles)
        if canonical is None or canonical in self.by_smiles:
            return
        row = Observation(canonical, float(score))
        self.observations.append(row)
        self.by_smiles[canonical] = row
        self.seen.add(canonical)

    def _embed_graph_arrays(
        self, graphs: Sequence[Tuple[np.ndarray, np.ndarray, int]]
    ) -> np.ndarray:
        output: List[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(graphs), 128):
                chunk = graphs[start : start + 128]
                atoms = torch.tensor(
                    np.stack([row[0] for row in chunk]),
                    dtype=torch.float32,
                    device=self.device,
                )
                bonds = torch.tensor(
                    np.stack([row[1] for row in chunk]),
                    dtype=torch.float32,
                    device=self.device,
                )
                embedding = self.model.soft_embedding(atoms, bonds)
                output.append(embedding.detach().cpu().numpy().astype(np.float64))
        return np.concatenate(output, axis=0) if output else np.zeros((0, EMBED_DIM))

    def embeddings_for(self, smiles: Sequence[str]) -> np.ndarray:
        missing: List[str] = []
        graphs: List[Tuple[np.ndarray, np.ndarray, int]] = []
        for value in smiles:
            if value in self.embedding_cache:
                continue
            graph = molecule_to_graph(value)
            if graph is None:
                # Canonical run candidates and all fixed initials fit MAX_NODES;
                # this defensive vector still keeps every score in the head.
                self.embedding_cache[value] = np.zeros(EMBED_DIM, dtype=np.float64)
            else:
                missing.append(value)
                graphs.append(graph)
        if graphs:
            embedded = self._embed_graph_arrays(graphs)
            for value, vector in zip(missing, embedded):
                self.embedding_cache[value] = vector
        return np.stack([self.embedding_cache[value] for value in smiles])

    def fit_rank_head(self) -> None:
        if not self.observations:
            return
        smiles = [row.smiles for row in self.observations]
        embeddings = self.embeddings_for(smiles)
        design = np.concatenate(
            (embeddings, np.ones((len(embeddings), 1), dtype=np.float64)), axis=1
        )
        target = tie_ranks([row.score for row in self.observations])
        dimension = design.shape[1]
        prior_precision = np.eye(dimension, dtype=np.float64) * 2.0
        prior_precision[-1, -1] = 0.25
        prior_mean = np.zeros(dimension, dtype=np.float64)
        prior_mean[-1] = 0.5
        noise_variance = 0.08 ** 2
        precision = prior_precision + design.T @ design / noise_variance
        rhs = prior_precision @ prior_mean + design.T @ target / noise_variance
        try:
            covariance = np.linalg.inv(precision)
            mean = covariance @ rhs
        except np.linalg.LinAlgError:
            covariance = np.linalg.pinv(precision)
            mean = covariance @ rhs
        covariance = 0.5 * (covariance + covariance.T)
        covariance += np.eye(dimension) * 1e-9
        self.posterior_mean = mean
        self.posterior_cov = covariance
        jlog(
            {
                "event": "bayesian_rank_head",
                "round": self.round,
                "records": len(self.observations),
                "rank_min": round(float(target.min()), 6),
                "rank_max": round(float(target.max()), 6),
                "posterior_trace": round(float(np.trace(covariance)), 6),
            }
        )

    def sample_heads(self, count: int) -> np.ndarray:
        try:
            return self.np_rng.multivariate_normal(
                self.posterior_mean,
                self.posterior_cov,
                size=count,
                check_valid="ignore",
            )
        except np.linalg.LinAlgError:
            diagonal = np.sqrt(np.maximum(np.diag(self.posterior_cov), 1e-9))
            return self.posterior_mean + self.np_rng.normal(size=(count, len(diagonal))) * diagonal

    def sample_particles(
        self,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
        counts, orders = random_counts_orders(
            self.count_values, N_PARTICLES, self.np_rng, self.device
        )
        atom_logits, bond_logits = fresh_logits(
            counts,
            orders,
            self.atom_prior,
            self.bond_prior,
            self.torch_generator,
        )
        guided_heads = self.sample_heads(GUIDED_ISLANDS)
        island_heads = np.zeros((N_ISLANDS, EMBED_DIM + 1), dtype=np.float64)
        island_heads[:GUIDED_ISLANDS] = guided_heads
        particle_islands = np.repeat(np.arange(N_ISLANDS), PARTICLES_PER_ISLAND)
        particle_heads = torch.tensor(
            island_heads[particle_islands], dtype=torch.float32, device=self.device
        )
        first_energy = 0.0
        last_energy = 0.0
        first_reward = 0.0
        last_reward = 0.0
        for step in range(LANGEVIN_STEPS):
            atom_variable = atom_logits.detach().requires_grad_(True)
            bond_variable = bond_logits.detach().requires_grad_(True)
            atom_prob = torch.softmax(atom_variable, dim=-1)
            bond_prob = torch.softmax(bond_variable, dim=-1)
            prior_energy, embedding = self.model(atom_prob, bond_prob)
            features = torch.cat(
                (
                    embedding,
                    torch.ones((N_PARTICLES, 1), device=self.device),
                ),
                dim=1,
            )
            reward = (features * particle_heads).sum(dim=1)
            energy_scale = prior_energy.detach().std().clamp_min(0.25)
            guide_scale = 0.35 + 2.15 * step / max(1, LANGEVIN_STEPS - 1)
            composed = prior_energy / energy_scale - guide_scale * reward
            atom_grad, bond_grad = torch.autograd.grad(
                composed.sum(), (atom_variable, bond_variable)
            )
            if step == 0:
                first_energy = float(prior_energy.mean().detach())
                first_reward = float(reward[: GUIDED_ISLANDS * PARTICLES_PER_ISLAND].mean().detach())
            if step == LANGEVIN_STEPS - 1:
                last_energy = float(prior_energy.mean().detach())
                last_reward = float(reward[: GUIDED_ISLANDS * PARTICLES_PER_ISLAND].mean().detach())
            fraction = step / max(1, LANGEVIN_STEPS - 1)
            step_size = 0.11 * ((0.018 / 0.11) ** fraction)
            temperature = 1.0 * ((0.06 / 1.0) ** fraction)
            noise_scale = math.sqrt(2.0 * step_size * temperature)
            with torch.no_grad():
                atom_logits = atom_variable - step_size * torch.nan_to_num(atom_grad).clamp(-6.0, 6.0)
                bond_logits = bond_variable - step_size * torch.nan_to_num(bond_grad).clamp(-6.0, 6.0)
                atom_logits += noise_scale * torch.randn(
                    atom_logits.shape,
                    generator=self.torch_generator,
                    device=self.device,
                    dtype=atom_logits.dtype,
                )
                bond_logits += noise_scale * torch.randn(
                    bond_logits.shape,
                    generator=self.torch_generator,
                    device=self.device,
                    dtype=bond_logits.dtype,
                )
                project_relaxed(atom_logits, bond_logits, counts, orders)
        jlog(
            {
                "event": "projected_langevin",
                "round": self.round + 1,
                "particles": N_PARTICLES,
                "islands": N_ISLANDS,
                "guided_islands": GUIDED_ISLANDS,
                "prior_islands": N_ISLANDS - GUIDED_ISLANDS,
                "steps": LANGEVIN_STEPS,
                "energy_start": round(first_energy, 6),
                "energy_end": round(last_energy, 6),
                "guided_reward_start": round(first_reward, 6),
                "guided_reward_end": round(last_reward, 6),
            }
        )
        return atom_logits, bond_logits, counts, orders, particle_islands

    @staticmethod
    def _build_smiles(
        atom_ids: Sequence[int], edge_orders: Dict[Tuple[int, int], int]
    ) -> Optional[str]:
        try:
            editable = Chem.RWMol()
            for atom_id in atom_ids:
                editable.AddAtom(Chem.Atom(int(ATOM_NUMBERS[atom_id])))
            types = {
                1: Chem.BondType.SINGLE,
                2: Chem.BondType.DOUBLE,
                3: Chem.BondType.TRIPLE,
            }
            for (left, right), order in edge_orders.items():
                editable.AddBond(int(left), int(right), types[int(order)])
            mol = editable.GetMol()
            Chem.SanitizeMol(mol)
            return canonicalize(Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True))
        except Exception:
            return None

    def decode_particle(
        self,
        atom_logits: np.ndarray,
        bond_logits: np.ndarray,
        count: int,
        order: np.ndarray,
    ) -> Optional[str]:
        path_nodes = [int(value) for value in order[:count]]
        atom_ids: List[int] = []
        for path_index, node in enumerate(path_nodes):
            allowed = (
                ENDPOINT_ATOM_IDS
                if path_index in (0, count - 1)
                else INTERIOR_ATOM_IDS
            )
            atom_ids.append(max(allowed, key=lambda value: float(atom_logits[node, value])))
        capacities = [DECODE_VALENCE[value] for value in atom_ids]
        degrees = [0] * count
        edges: Dict[Tuple[int, int], int] = {}
        for index in range(count - 1):
            edges[(index, index + 1)] = 1
            degrees[index] += 1
            degrees[index + 1] += 1

        # Upgrade path bonds only when the relaxed particle clearly favors it.
        upgrades: List[Tuple[float, int]] = []
        for index in range(count - 1):
            left_node, right_node = path_nodes[index], path_nodes[index + 1]
            score = float(
                bond_logits[left_node, right_node, 2]
                - bond_logits[left_node, right_node, 1]
            )
            upgrades.append((score, index))
        for score, index in sorted(upgrades, reverse=True):
            if score <= 0.55:
                break
            if degrees[index] < capacities[index] and degrees[index + 1] < capacities[index + 1]:
                edges[(index, index + 1)] = 2
                degrees[index] += 1
                degrees[index + 1] += 1

        # Add high-confidence chords while respecting neutral integer valence.
        chords: List[Tuple[float, int, int]] = []
        for left in range(count):
            for right in range(left + 2, count):
                if (left, right) in edges:
                    continue
                left_node, right_node = path_nodes[left], path_nodes[right]
                score = float(
                    bond_logits[left_node, right_node, 1]
                    - bond_logits[left_node, right_node, 0]
                )
                chords.append((score, left, right))
        added = 0
        for score, left, right in sorted(chords, reverse=True):
            if score <= 0.85 or added >= max(1, count // 5):
                break
            if degrees[left] >= capacities[left] or degrees[right] >= capacities[right]:
                continue
            edges[(left, right)] = 1
            degrees[left] += 1
            degrees[right] += 1
            added += 1

        smiles = self._build_smiles(atom_ids, edges)
        if smiles is not None:
            return smiles
        # The connected single-bond path is a guaranteed bounded projection if
        # an ambitious double bond or chord produced an RDKit edge case.
        path_edges = {(index, index + 1): 1 for index in range(count - 1)}
        return self._build_smiles(atom_ids, path_edges)

    def random_fallback(self) -> Optional[str]:
        count = self.rng.randint(MIN_GEN_NODES, 24)
        atom_ids = []
        for index in range(count):
            allowed = ENDPOINT_ATOM_IDS if index in (0, count - 1) else INTERIOR_ATOM_IDS
            weights = [8.0 if value == 1 else 2.0 if value == 2 else 1.0 for value in allowed]
            atom_ids.append(self.rng.choices(allowed, weights=weights, k=1)[0])
        edges = {(index, index + 1): 1 for index in range(count - 1)}
        return self._build_smiles(atom_ids, edges)

    def fingerprint(self, smiles: str):
        if smiles not in self.fp_cache:
            mol = Chem.MolFromSmiles(smiles)
            self.fp_cache[smiles] = (
                AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024)
                if mol is not None
                else None
            )
        return self.fp_cache[smiles]

    def logdet_select(self, pool: Sequence[TerminalCandidate]) -> List[TerminalCandidate]:
        utilities = np.asarray([row.utility for row in pool], dtype=np.float64)
        order = np.argsort(utilities, kind="mergesort")
        utility_rank = np.zeros(len(pool), dtype=np.float64)
        utility_rank[order] = (np.arange(len(pool)) + 1.0) / (len(pool) + 1.0)
        fingerprints = [self.fingerprint(row.smiles) for row in pool]
        kernel = np.eye(len(pool), dtype=np.float64)
        for index, fp in enumerate(fingerprints):
            if fp is None:
                continue
            similarities = DataStructs.BulkTanimotoSimilarity(fp, fingerprints[index + 1 :])
            for offset, value in enumerate(similarities, start=index + 1):
                kernel[index, offset] = float(value)
                kernel[offset, index] = float(value)
        selected: List[int] = []
        remaining = list(range(len(pool)))
        current_logdet = 0.0
        while remaining and len(selected) < BATCH_SIZE:
            best_index = remaining[0]
            best_score = -float("inf")
            best_logdet = current_logdet
            for candidate in remaining:
                trial = selected + [candidate]
                submatrix = kernel[np.ix_(trial, trial)] + np.eye(len(trial)) * 1e-5
                sign, trial_logdet = np.linalg.slogdet(submatrix)
                if sign <= 0:
                    trial_logdet = -100.0
                increment = float(trial_logdet - current_logdet)
                score = float(utility_rank[candidate]) + 0.18 * increment
                score += self.rng.random() * 1e-12
                if score > best_score:
                    best_score = score
                    best_index = candidate
                    best_logdet = float(trial_logdet)
            selected.append(best_index)
            remaining.remove(best_index)
            current_logdet = best_logdet
        jlog(
            {
                "event": "upper_tail_logdet_selection",
                "round": self.round + 1,
                "pool": len(pool),
                "selected": len(selected),
                "logdet": round(current_logdet, 6),
                "utility_min": round(float(utilities.min()), 6),
                "utility_max": round(float(utilities.max()), 6),
            }
        )
        return [pool[index] for index in selected]

    def propose(self) -> List[str]:
        began = time.monotonic()
        self.fit_rank_head()
        atom_logits, bond_logits, counts, orders, islands = self.sample_particles()
        atom_rows = atom_logits.detach().cpu().numpy()
        bond_rows = bond_logits.detach().cpu().numpy()
        count_rows = counts.detach().cpu().numpy()
        order_rows = orders.detach().cpu().numpy()
        pool: List[TerminalCandidate] = []
        local_seen: set = set()
        invalid = 0
        duplicate = 0
        for index in range(N_PARTICLES):
            smiles = self.decode_particle(
                atom_rows[index],
                bond_rows[index],
                int(count_rows[index]),
                order_rows[index],
            )
            canonical = canonicalize(smiles or "")
            if canonical is None:
                invalid += 1
                continue
            if canonical in self.seen or canonical in local_seen:
                duplicate += 1
                continue
            local_seen.add(canonical)
            pool.append(TerminalCandidate(canonical, int(islands[index])))

        fallback = 0
        attempts = 0
        while len(pool) < BATCH_SIZE and attempts < 4000:
            attempts += 1
            canonical = canonicalize(self.random_fallback() or "")
            if canonical is None or canonical in self.seen or canonical in local_seen:
                continue
            local_seen.add(canonical)
            pool.append(TerminalCandidate(canonical, -1))
            fallback += 1
        if len(pool) < BATCH_SIZE:
            raise RuntimeError("could not construct ten sanitized unseen de novo graphs")

        embeddings = self.embeddings_for([row.smiles for row in pool])
        utility_heads = self.sample_heads(UTILITY_DRAWS)
        design = np.concatenate(
            (embeddings, np.ones((len(embeddings), 1), dtype=np.float64)), axis=1
        )
        predictions = design @ utility_heads.T
        upper_tail = np.quantile(predictions, 0.80, axis=1)
        for row, embedding, utility in zip(pool, embeddings, upper_tail):
            row.embedding = embedding
            row.utility = float(utility)
        selected = self.logdet_select(pool)
        if len(selected) != BATCH_SIZE:
            raise RuntimeError("logdet selection did not return ten candidates")
        for row in selected:
            self.seen.add(row.smiles)

        selected_islands = collections.Counter(
            "fallback" if row.island < 0 else ("guided" if row.island < GUIDED_ISLANDS else "prior")
            for row in selected
        )
        pool_islands = collections.Counter(
            "fallback" if row.island < 0 else ("guided" if row.island < GUIDED_ISLANDS else "prior")
            for row in pool
        )
        self.generation_counter["particles"] += N_PARTICLES
        self.generation_counter["valid_terminals"] += len(pool) - fallback
        self.generation_counter["invalid_terminals"] += invalid
        self.generation_counter["duplicate_terminals"] += duplicate
        self.generation_counter["fallback"] += fallback
        jlog(
            {
                "event": "generation",
                "round": self.round + 1,
                "particles": N_PARTICLES,
                "steps": LANGEVIN_STEPS,
                "valid_terminals": len(pool) - fallback,
                "invalid_terminals": invalid,
                "duplicate_terminals": duplicate,
                "pool": len(pool),
                "pool_islands": dict(pool_islands),
                "selected_islands": dict(selected_islands),
                "fallback": fallback,
                "cumulative": {key: int(value) for key, value in sorted(self.generation_counter.items())},
                "batch_s": round(time.monotonic() - began, 2),
                "elapsed_s": round(time.monotonic() - self.started, 2),
            }
        )
        return [row.smiles for row in selected]

    def observe(self, accepted: Sequence[Dict[str, Any]]) -> None:
        for entry in accepted:
            smiles = entry.get("canonical_smiles") or entry.get("smiles", "")
            self.add_observation(str(smiles), float(entry["score"]))
        self.round += 1


def run_loop(args: argparse.Namespace) -> int:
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
    device = str(initial.get("device") or args.device)
    artifact_dir = str(initial.get("artifact_dir") or args.artifact_dir)
    optimizer = GraphParticleOptimizer(artifact_dir, device, seed)
    for entry in initial.get("initial_observations", []):
        optimizer.add_observation(str(entry["smiles"]), float(entry["score"]))
    remaining = int(initial.get("budget_remaining", 290))
    waiting_seconds = 0.0
    log(
        "run: device=%s initial=%d remaining=%d"
        % (device, len(optimizer.observations), remaining)
    )
    while True:
        if remaining > 0:
            suggestions = optimizer.propose()
            sys.stdout.write(
                json.dumps(
                    {"type": "suggest", "smiles": suggestions}, separators=(",", ":")
                )
                + "\n"
            )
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
                    "evaluations_used": message.get("evaluations_used"),
                    "final_best": message.get("final_best"),
                }
            )
            break
        if kind != "observe":
            break
        optimizer.observe(message.get("accepted", []))
        remaining = int(message.get("budget_remaining", 0))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Permutation-invariant GraphEBM reward-energy graph particles"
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
    if args.mode == "prepare":
        return run_prepare(args)
    return run_loop(args)


if __name__ == "__main__":
    raise SystemExit(main())
