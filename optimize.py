#!/usr/bin/env python3
"""COWBOYS with a frozen MolCLR representation in a fixed additive GP."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import selfies as sf
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from torch import Tensor, nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence


RDLogger.DisableLog("rdApp.*")

PAD = 0
BOS = 1
EOS = 2
UNK = 3
SPECIAL_TOKENS = ("<pad>", "<bos>", "<eos>", "<unk>")

MAX_SEQUENCE_LENGTH = 82
LATENT_DIM = 64
VAE_EMBEDDING_DIM = 128
VAE_HIDDEN_DIM = 256
PREP_RESERVOIR_SIZE = 180_000
VAE_TRAIN_SIZE = 150_000
VAE_EPOCHS = 3
VAE_BATCH_SIZE = 512

MOLCLR_TRAIN_SIZE = 40_000
MOLCLR_STEPS = 700
MOLCLR_BATCH_SIZE = 128
MOLCLR_LAYERS = 3
MOLCLR_HIDDEN_DIM = 128
MOLCLR_FEATURE_DIM = 128
MOLCLR_PROJECTION_DIM = 64
MOLCLR_TEMPERATURE = 0.1

FINGERPRINT_DIM = 2048
N_CHAINS = 24
MIN_PCN_STEPS = 40
MAX_PCN_STEPS = 100
MAX_REJUVENATION_STEPS = 100
TARGET_POOL_SIZE = 192
GP_NOISE = 0.10


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(max(1, min(6, os.cpu_count() or 1)))
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = True


def cuda_device(public_device: str) -> torch.device:
    if public_device != "cuda":
        raise ValueError("this optimizer requires --device cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("the assigned CUDA device is unavailable")
    return torch.device("cuda:0")


class SelfiesVAE(nn.Module):
    """Compact sequence VAE whose standard-normal latent is the pCN prior."""

    def __init__(
        self,
        vocab_size: int,
        latent_dim: int = LATENT_DIM,
        embedding_dim: int = VAE_EMBEDDING_DIM,
        hidden_dim: int = VAE_HIDDEN_DIM,
        max_length: int = MAX_SEQUENCE_LENGTH,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.latent_dim = int(latent_dim)
        self.embedding_dim = int(embedding_dim)
        self.hidden_dim = int(hidden_dim)
        self.max_length = int(max_length)

        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=PAD)
        self.encoder = nn.GRU(
            embedding_dim,
            hidden_dim,
            batch_first=True,
            bidirectional=True,
        )
        self.to_mu = nn.Linear(2 * hidden_dim, latent_dim)
        self.to_logvar = nn.Linear(2 * hidden_dim, latent_dim)
        self.decoder_initial = nn.Linear(latent_dim, hidden_dim)
        self.decoder = nn.GRU(
            embedding_dim + latent_dim,
            hidden_dim,
            batch_first=True,
        )
        self.output = nn.Linear(hidden_dim, vocab_size)

    def encode(self, tokens: Tensor) -> tuple[Tensor, Tensor]:
        lengths = (tokens != PAD).sum(dim=1).clamp(min=1).detach().cpu()
        embedded = self.embedding(tokens)
        packed = pack_padded_sequence(
            embedded,
            lengths,
            batch_first=True,
            enforce_sorted=False,
        )
        _, hidden = self.encoder(packed)
        state = torch.cat((hidden[-2], hidden[-1]), dim=-1)
        return self.to_mu(state), self.to_logvar(state).clamp(-8.0, 6.0)

    def decode_teacher(self, latent: Tensor, decoder_tokens: Tensor) -> Tensor:
        embedded = self.embedding(decoder_tokens)
        context = latent[:, None, :].expand(-1, decoder_tokens.shape[1], -1)
        hidden = torch.tanh(self.decoder_initial(latent))[None, :, :]
        decoded, _ = self.decoder(torch.cat((embedded, context), dim=-1), hidden)
        return self.output(decoded)

    def forward(self, tokens: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        mu, logvar = self.encode(tokens)
        latent = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        logits = self.decode_teacher(latent, tokens[:, :-1])
        return logits, mu, logvar

    @torch.inference_mode()
    def decode_latents(
        self,
        latent: Tensor,
        index_to_token: Sequence[str],
        *,
        stochastic: bool,
        temperature: float = 0.82,
    ) -> list[str | None]:
        batch_size = latent.shape[0]
        hidden = torch.tanh(self.decoder_initial(latent))[None, :, :]
        previous = torch.full(
            (batch_size,), BOS, dtype=torch.long, device=latent.device
        )
        finished = torch.zeros(batch_size, dtype=torch.bool, device=latent.device)
        generated: list[Tensor] = []

        for step in range(self.max_length - 2):
            embedded = self.embedding(previous)[:, None, :]
            decoded, hidden = self.decoder(
                torch.cat((embedded, latent[:, None, :]), dim=-1), hidden
            )
            logits = self.output(decoded[:, 0, :])
            logits[:, PAD] = -torch.inf
            logits[:, BOS] = -torch.inf
            logits[:, UNK] = -torch.inf
            if step < 3:
                logits[:, EOS] = -torch.inf
            if stochastic:
                width = min(10, logits.shape[-1])
                values, indices = torch.topk(
                    logits / max(temperature, 0.2), width, dim=-1
                )
                draw = torch.multinomial(torch.softmax(values, dim=-1), 1)
                following = indices.gather(1, draw).squeeze(1)
            else:
                following = logits.argmax(dim=-1)
            following = torch.where(
                finished, torch.full_like(following, EOS), following
            )
            generated.append(following)
            finished |= following == EOS
            previous = following
            if bool(finished.all()):
                break

        token_matrix = torch.stack(generated, dim=1).cpu().tolist()
        decoded_smiles: list[str | None] = []
        for row in token_matrix:
            pieces: list[str] = []
            for index in row:
                if index == EOS:
                    break
                if len(SPECIAL_TOKENS) <= index < len(index_to_token):
                    pieces.append(index_to_token[index])
            if not pieces:
                decoded_smiles.append(None)
                continue
            try:
                decoded_smiles.append(sf.decoder("".join(pieces)))
            except Exception:
                decoded_smiles.append(None)
        return decoded_smiles


@dataclass(frozen=True)
class MoleculeGraph:
    atoms: np.ndarray
    edges: np.ndarray
    edge_attributes: np.ndarray


def bond_type_index(bond: Chem.Bond) -> int:
    bond_type = bond.GetBondType()
    if bond_type == Chem.rdchem.BondType.SINGLE:
        return 0
    if bond_type == Chem.rdchem.BondType.DOUBLE:
        return 1
    if bond_type == Chem.rdchem.BondType.TRIPLE:
        return 2
    return 3


def bond_direction_index(bond: Chem.Bond) -> int:
    direction = bond.GetBondDir()
    if direction == Chem.rdchem.BondDir.ENDUPRIGHT:
        return 1
    if direction == Chem.rdchem.BondDir.ENDDOWNRIGHT:
        return 2
    return 0


def molecule_to_graph(molecule: Chem.Mol) -> MoleculeGraph:
    atoms = np.empty((molecule.GetNumAtoms(), 2), dtype=np.int64)
    for index, atom in enumerate(molecule.GetAtoms()):
        atoms[index, 0] = min(117, max(0, atom.GetAtomicNum() - 1))
        atoms[index, 1] = min(3, max(0, int(atom.GetChiralTag())))

    edges: list[tuple[int, int]] = []
    edge_attributes: list[tuple[int, int]] = []
    for bond in molecule.GetBonds():
        first = bond.GetBeginAtomIdx()
        second = bond.GetEndAtomIdx()
        attributes = (bond_type_index(bond), bond_direction_index(bond))
        edges.extend(((first, second), (second, first)))
        edge_attributes.extend((attributes, attributes))
    if edges:
        edge_array = np.asarray(edges, dtype=np.int64).T
        attribute_array = np.asarray(edge_attributes, dtype=np.int64)
    else:
        edge_array = np.empty((2, 0), dtype=np.int64)
        attribute_array = np.empty((0, 2), dtype=np.int64)
    return MoleculeGraph(atoms, edge_array, attribute_array)


def node_mask_view(
    graph: MoleculeGraph, rng: np.random.Generator
) -> MoleculeGraph:
    atoms = graph.atoms.copy()
    node_count = len(atoms)
    mask_count = max(1, int(math.floor(0.25 * node_count)))
    masked = rng.choice(node_count, size=mask_count, replace=False)
    atoms[masked, 0] = 118
    atoms[masked, 1] = 0

    edges = graph.edges
    attributes = graph.edge_attributes
    bond_count = edges.shape[1] // 2
    remove_count = int(math.floor(0.25 * bond_count))
    if remove_count > 0:
        removed_bonds = rng.choice(bond_count, size=remove_count, replace=False)
        keep = np.ones(edges.shape[1], dtype=bool)
        keep[2 * removed_bonds] = False
        keep[2 * removed_bonds + 1] = False
        edges = edges[:, keep]
        attributes = attributes[keep]
    return MoleculeGraph(atoms, edges, attributes)


def subgraph_view(
    graph: MoleculeGraph, rng: np.random.Generator
) -> MoleculeGraph:
    atoms = graph.atoms.copy()
    node_count = len(atoms)
    if node_count <= 1:
        atoms[0, 0] = 118
        atoms[0, 1] = 0
        return MoleculeGraph(atoms, graph.edges, graph.edge_attributes)

    remove_count = min(node_count - 1, max(1, int(math.floor(0.25 * node_count))))
    neighbors: list[list[int]] = [[] for _ in range(node_count)]
    for first, second in graph.edges.T.tolist():
        neighbors[int(first)].append(int(second))
    center = int(rng.integers(0, node_count))
    queue = [center]
    removed: list[int] = []
    queued = {center}
    while len(removed) < remove_count:
        if not queue:
            remaining = [i for i in range(node_count) if i not in queued]
            if not remaining:
                break
            chosen = int(rng.choice(remaining))
            queue.append(chosen)
            queued.add(chosen)
        current = queue.pop(0)
        removed.append(current)
        shuffled = list(neighbors[current])
        rng.shuffle(shuffled)
        for neighbor in shuffled:
            if neighbor not in queued:
                queue.append(neighbor)
                queued.add(neighbor)

    removed_array = np.asarray(removed, dtype=np.int64)
    atoms[removed_array, 0] = 118
    atoms[removed_array, 1] = 0
    removed_mask = np.zeros(node_count, dtype=bool)
    removed_mask[removed_array] = True
    keep = ~(
        removed_mask[graph.edges[0]] | removed_mask[graph.edges[1]]
    )
    return MoleculeGraph(
        atoms,
        graph.edges[:, keep],
        graph.edge_attributes[keep],
    )


def batch_graphs(
    graphs: Sequence[MoleculeGraph],
    device: torch.device,
    *,
    augmentation: str | None = None,
    rng: np.random.Generator | None = None,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    if not graphs:
        raise ValueError("cannot batch an empty graph sequence")
    if augmentation is not None and rng is None:
        raise ValueError("graph augmentation requires an RNG")

    atom_parts: list[np.ndarray] = []
    edge_parts: list[np.ndarray] = []
    attribute_parts: list[np.ndarray] = []
    batch_parts: list[np.ndarray] = []
    offset = 0
    for graph_index, original in enumerate(graphs):
        if augmentation == "node":
            graph = node_mask_view(original, rng)  # type: ignore[arg-type]
        elif augmentation == "subgraph":
            graph = subgraph_view(original, rng)  # type: ignore[arg-type]
        elif augmentation is None:
            graph = original
        else:
            raise ValueError(f"unknown graph augmentation: {augmentation}")
        atom_parts.append(graph.atoms)
        batch_parts.append(
            np.full(len(graph.atoms), graph_index, dtype=np.int64)
        )
        if graph.edges.shape[1]:
            edge_parts.append(graph.edges + offset)
            attribute_parts.append(graph.edge_attributes)
        offset += len(graph.atoms)

    atoms = torch.as_tensor(
        np.concatenate(atom_parts), dtype=torch.long, device=device
    )
    assignments = torch.as_tensor(
        np.concatenate(batch_parts), dtype=torch.long, device=device
    )
    if edge_parts:
        edges = torch.as_tensor(
            np.concatenate(edge_parts, axis=1), dtype=torch.long, device=device
        )
        edge_attributes = torch.as_tensor(
            np.concatenate(attribute_parts), dtype=torch.long, device=device
        )
    else:
        edges = torch.empty((2, 0), dtype=torch.long, device=device)
        edge_attributes = torch.empty((0, 2), dtype=torch.long, device=device)
    return atoms, edges, edge_attributes, assignments


class GINEConv(nn.Module):
    """Dependency-free equivalent of MolCLR's edge-aware GIN layer."""

    def __init__(self, hidden_dim: int) -> None:
        super().__init__()
        self.edge_type_embedding = nn.Embedding(5, hidden_dim)
        self.edge_direction_embedding = nn.Embedding(3, hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, 2 * hidden_dim),
            nn.ReLU(),
            nn.Linear(2 * hidden_dim, hidden_dim),
        )
        nn.init.xavier_uniform_(self.edge_type_embedding.weight)
        nn.init.xavier_uniform_(self.edge_direction_embedding.weight)

    def forward(
        self, hidden: Tensor, edges: Tensor, edge_attributes: Tensor
    ) -> Tensor:
        node_count = hidden.shape[0]
        self_indices = torch.arange(node_count, device=hidden.device)
        self_edges = torch.stack((self_indices, self_indices))
        self_attributes = torch.zeros(
            (node_count, 2), dtype=torch.long, device=hidden.device
        )
        self_attributes[:, 0] = 4
        all_edges = torch.cat((edges, self_edges), dim=1)
        all_attributes = torch.cat((edge_attributes, self_attributes), dim=0)
        edge_embedding = self.edge_type_embedding(all_attributes[:, 0])
        edge_embedding = edge_embedding + self.edge_direction_embedding(
            all_attributes[:, 1]
        )
        edge_embedding = edge_embedding.to(dtype=hidden.dtype)
        messages = hidden[all_edges[0]] + edge_embedding
        aggregated = torch.zeros_like(hidden)
        aggregated.index_add_(0, all_edges[1], messages)
        return self.mlp(aggregated)


class MolCLRGin(nn.Module):
    """Compact MolCLR GIN with mean graph pooling and an NT-Xent head."""

    def __init__(
        self,
        layers: int = MOLCLR_LAYERS,
        hidden_dim: int = MOLCLR_HIDDEN_DIM,
        feature_dim: int = MOLCLR_FEATURE_DIM,
        projection_dim: int = MOLCLR_PROJECTION_DIM,
    ) -> None:
        super().__init__()
        self.layers = int(layers)
        self.hidden_dim = int(hidden_dim)
        self.feature_dim = int(feature_dim)
        self.projection_dim = int(projection_dim)
        self.atom_embedding = nn.Embedding(119, hidden_dim)
        self.chirality_embedding = nn.Embedding(4, hidden_dim)
        nn.init.xavier_uniform_(self.atom_embedding.weight)
        nn.init.xavier_uniform_(self.chirality_embedding.weight)
        self.convolutions = nn.ModuleList(
            [GINEConv(hidden_dim) for _ in range(layers)]
        )
        self.normalizations = nn.ModuleList(
            [nn.BatchNorm1d(hidden_dim) for _ in range(layers)]
        )
        self.feature_projection = nn.Linear(hidden_dim, feature_dim)
        self.contrastive_projection = nn.Sequential(
            nn.Linear(feature_dim, feature_dim),
            nn.ReLU(inplace=True),
            nn.Linear(feature_dim, projection_dim),
        )

    def forward(
        self,
        atoms: Tensor,
        edges: Tensor,
        edge_attributes: Tensor,
        assignments: Tensor,
    ) -> tuple[Tensor, Tensor]:
        hidden = self.atom_embedding(atoms[:, 0])
        hidden = hidden + self.chirality_embedding(atoms[:, 1])
        for layer, (convolution, normalization) in enumerate(
            zip(self.convolutions, self.normalizations)
        ):
            hidden = normalization(
                convolution(hidden, edges, edge_attributes)
            )
            if layer + 1 < self.layers:
                hidden = F.relu(hidden)

        graph_count = int(assignments.max().item()) + 1
        pooled = torch.zeros(
            (graph_count, hidden.shape[1]),
            dtype=hidden.dtype,
            device=hidden.device,
        )
        pooled.index_add_(0, assignments, hidden)
        counts = torch.bincount(assignments, minlength=graph_count).clamp_min(1)
        pooled = pooled / counts[:, None]
        features = self.feature_projection(pooled)
        projected = self.contrastive_projection(features)
        return features, projected


def nt_xent_loss(first: Tensor, second: Tensor, temperature: float) -> Tensor:
    batch_size = first.shape[0]
    representations = torch.cat(
        (F.normalize(first, dim=1), F.normalize(second, dim=1)), dim=0
    )
    similarities = representations @ representations.T
    similarities = similarities / temperature
    similarities.fill_diagonal_(-torch.inf)
    targets = torch.arange(2 * batch_size, device=representations.device)
    targets = (targets + batch_size) % (2 * batch_size)
    return F.cross_entropy(similarities, targets)


def reservoir_sample(path: Path, size: int, rng: random.Random) -> list[str]:
    reservoir: list[str] = []
    seen = 0
    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            smiles = raw.strip()
            if not smiles:
                continue
            seen += 1
            if len(reservoir) < size:
                reservoir.append(smiles)
            else:
                replacement = rng.randrange(seen)
                if replacement < size:
                    reservoir[replacement] = smiles
    if not reservoir:
        raise RuntimeError("the unlabeled corpus is empty")
    return reservoir


def selfies_tokenize(smiles: str) -> list[str] | None:
    try:
        encoded = sf.encoder(smiles)
        tokens = list(sf.split_selfies(encoded))
    except Exception:
        return None
    if not 2 <= len(tokens) <= MAX_SEQUENCE_LENGTH - 2:
        return None
    return tokens


def train_selfies_vae(
    tokenized: Sequence[Sequence[str]],
    counts: Counter[str],
    device: torch.device,
    seed: int,
) -> tuple[dict[str, Tensor], dict[str, object]]:
    ordered_tokens = sorted(counts, key=lambda item: (-counts[item], item))
    index_to_token = list(SPECIAL_TOKENS) + ordered_tokens
    token_to_index = {
        token: index for index, token in enumerate(index_to_token)
    }
    sequences = np.full(
        (len(tokenized), MAX_SEQUENCE_LENGTH), PAD, dtype=np.int64
    )
    for row, tokens in enumerate(tokenized):
        indices = [token_to_index.get(token, UNK) for token in tokens]
        sequence = [BOS, *indices[: MAX_SEQUENCE_LENGTH - 2], EOS]
        sequences[row, : len(sequence)] = sequence

    model = SelfiesVAE(vocab_size=len(index_to_token)).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=1.5e-3, weight_decay=1e-5
    )
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    order_rng = np.random.default_rng(seed)
    total_steps = VAE_EPOCHS * math.ceil(len(sequences) / VAE_BATCH_SIZE)
    step = 0
    model.train()
    for epoch in range(VAE_EPOCHS):
        permutation = order_rng.permutation(len(sequences))
        running_loss = 0.0
        batches = 0
        for start in range(0, len(sequences), VAE_BATCH_SIZE):
            indices = permutation[start : start + VAE_BATCH_SIZE]
            batch = torch.as_tensor(sequences[indices], device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits, mu, logvar = model(batch)
                reconstruction = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    batch[:, 1:].reshape(-1),
                    ignore_index=PAD,
                )
                kl = -0.5 * torch.mean(
                    torch.sum(
                        1.0 + logvar - mu.square() - logvar.exp(), dim=1
                    )
                    / LATENT_DIM
                )
                annealing = min(1.0, 4.0 * (step + 1) / max(1, total_steps))
                loss = reconstruction + (0.05 * annealing) * kl
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            step += 1
            running_loss += float(loss.detach())
            batches += 1
        log(
            f"SELFIES-VAE epoch {epoch + 1}/{VAE_EPOCHS}: "
            f"loss={running_loss / max(1, batches):.5f}"
        )

    state = {
        name: value.detach().cpu() for name, value in model.state_dict().items()
    }
    configuration: dict[str, object] = {
        "schema_version": 1,
        "model": "selfies-sequence-vae",
        "index_to_token": index_to_token,
        "max_length": MAX_SEQUENCE_LENGTH,
        "latent_dim": LATENT_DIM,
        "embedding_dim": VAE_EMBEDDING_DIM,
        "hidden_dim": VAE_HIDDEN_DIM,
        "training_molecules": len(sequences),
        "seed": seed,
    }
    del model, optimizer, scaler, sequences
    torch.cuda.empty_cache()
    return state, configuration


def train_molclr(
    graphs: Sequence[MoleculeGraph],
    device: torch.device,
    seed: int,
) -> tuple[dict[str, Tensor], dict[str, object]]:
    model = MolCLRGin().to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=5e-4, weight_decay=1e-5
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=MOLCLR_STEPS
    )
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    rng = np.random.default_rng(seed + 1701)
    model.train()
    running_loss = 0.0
    for step in range(MOLCLR_STEPS):
        indices = rng.integers(0, len(graphs), size=MOLCLR_BATCH_SIZE)
        selected = [graphs[int(index)] for index in indices]
        node_view = batch_graphs(
            selected, device, augmentation="node", rng=rng
        )
        subgraph = batch_graphs(
            selected, device, augmentation="subgraph", rng=rng
        )
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            _, node_projection = model(*node_view)
            _, subgraph_projection = model(*subgraph)
        loss = nt_xent_loss(
            node_projection.float(),
            subgraph_projection.float(),
            MOLCLR_TEMPERATURE,
        )
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        running_loss += float(loss.detach())
        if (step + 1) % 100 == 0:
            log(
                f"MolCLR NT-Xent step {step + 1}/{MOLCLR_STEPS}: "
                f"loss={running_loss / 100.0:.5f}"
            )
            running_loss = 0.0

    model.eval()
    calibration_graphs = list(graphs[: min(4096, len(graphs))])
    embedding_parts: list[np.ndarray] = []
    with torch.inference_mode():
        for start in range(0, len(calibration_graphs), 256):
            batch = batch_graphs(
                calibration_graphs[start : start + 256], device
            )
            embeddings, _ = model(*batch)
            embedding_parts.append(embeddings.float().cpu().numpy())
    embeddings = np.concatenate(embedding_parts).astype(np.float32, copy=False)
    embedding_mean = embeddings.mean(axis=0)
    embedding_scale = embeddings.std(axis=0)
    embedding_scale = np.maximum(embedding_scale, 1e-3)
    standardized = (embeddings - embedding_mean) / embedding_scale
    pair_count = min(16_384, max(2048, 4 * len(standardized)))
    first = rng.integers(0, len(standardized), size=pair_count)
    second = rng.integers(0, len(standardized), size=pair_count)
    distances = np.sqrt(
        np.square(standardized[first] - standardized[second]).sum(axis=1)
    )
    positive_distances = distances[distances > 1e-6]
    if len(positive_distances):
        rbf_lengthscale = max(0.5, float(np.median(positive_distances)))
    else:
        rbf_lengthscale = 1.0

    state = {
        name: value.detach().cpu() for name, value in model.state_dict().items()
    }
    configuration: dict[str, object] = {
        "schema_version": 1,
        "model": "compact-molclr-gin",
        "layers": MOLCLR_LAYERS,
        "hidden_dim": MOLCLR_HIDDEN_DIM,
        "feature_dim": MOLCLR_FEATURE_DIM,
        "projection_dim": MOLCLR_PROJECTION_DIM,
        "temperature": MOLCLR_TEMPERATURE,
        "training_molecules": len(graphs),
        "training_steps": MOLCLR_STEPS,
        "augmentations": ["node-mask", "connected-subgraph-mask"],
        "embedding_mean": [float(item) for item in embedding_mean],
        "embedding_scale": [float(item) for item in embedding_scale],
        "rbf_lengthscale": rbf_lengthscale,
        "kernel_weights": {"morgan_count_tanimoto": 0.5, "molclr_rbf": 0.5},
        "seed": seed,
    }
    del model, optimizer, scaler, embeddings, standardized
    torch.cuda.empty_cache()
    return state, configuration


def prepare(
    corpus: Path, artifact_dir: Path, seed: int, public_device: str
) -> int:
    device = cuda_device(public_device)
    seed_everything(seed)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    log("sampling the unlabeled corpus for VAE and MolCLR pretraining")
    sampled_smiles = reservoir_sample(corpus, PREP_RESERVOIR_SIZE, rng)

    tokenized: list[list[str]] = []
    counts: Counter[str] = Counter()
    for smiles in sampled_smiles:
        tokens = selfies_tokenize(smiles)
        if tokens is None:
            continue
        tokenized.append(tokens)
        counts.update(tokens)
    if len(tokenized) < 10_000:
        raise RuntimeError("too few corpus molecules can be represented as SELFIES")
    rng.shuffle(tokenized)
    tokenized = tokenized[:VAE_TRAIN_SIZE]

    graphs: list[MoleculeGraph] = []
    for smiles in sampled_smiles:
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            continue
        if not 3 <= molecule.GetNumHeavyAtoms() <= 50:
            continue
        graphs.append(molecule_to_graph(molecule))
        if len(graphs) >= MOLCLR_TRAIN_SIZE:
            break
    if len(graphs) < 10_000:
        raise RuntimeError("too few corpus molecules can be converted to graphs")

    vae_state, vae_configuration = train_selfies_vae(
        tokenized, counts, device, seed
    )
    molclr_state, molclr_configuration = train_molclr(graphs, device, seed)

    torch.save(vae_state, artifact_dir / "selfies_vae.pt")
    torch.save(molclr_state, artifact_dir / "molclr_gin.pt")
    (artifact_dir / "vae_config.json").write_text(
        json.dumps(vae_configuration, sort_keys=True, separators=(",", ":"))
        + "\n",
        encoding="utf-8",
    )
    (artifact_dir / "molclr_config.json").write_text(
        json.dumps(molclr_configuration, sort_keys=True, separators=(",", ":"))
        + "\n",
        encoding="utf-8",
    )
    (artifact_dir / "training.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "seed": seed,
                "vae_training_molecules": len(tokenized),
                "molclr_training_molecules": len(graphs),
                "molclr_objective": "NT-Xent",
                "unlabeled_only": True,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n",
        encoding="utf-8",
    )
    log(
        f"prepared SELFIES-VAE on {len(tokenized)} and MolCLR GIN on "
        f"{len(graphs)} unlabeled molecules"
    )
    return 0


def canonical_molecule(
    smiles: str | None, *, generated: bool
) -> tuple[str, Chem.Mol] | None:
    if not smiles or "." in smiles:
        return None
    try:
        molecule = Chem.MolFromSmiles(smiles)
    except Exception:
        return None
    if molecule is None:
        return None
    if generated:
        heavy_atoms = molecule.GetNumHeavyAtoms()
        if not 3 <= heavy_atoms <= 40:
            return None
        if abs(Chem.GetFormalCharge(molecule)) > 2:
            return None
    canonical = Chem.MolToSmiles(
        molecule, canonical=True, isomericSmiles=True
    )
    return canonical, molecule


@dataclass(frozen=True)
class FeatureBatch:
    fingerprints: Tensor
    deep_embeddings: Tensor

    def subset(self, indices: Sequence[int] | Tensor) -> "FeatureBatch":
        return FeatureBatch(
            self.fingerprints[indices], self.deep_embeddings[indices]
        )

    @staticmethod
    def concatenate(
        first: "FeatureBatch", second: "FeatureBatch"
    ) -> "FeatureBatch":
        return FeatureBatch(
            torch.cat((first.fingerprints, second.fingerprints), dim=0),
            torch.cat((first.deep_embeddings, second.deep_embeddings), dim=0),
        )


class MolecularFeatureCache:
    """Frozen Morgan-count and corpus-scaled MolCLR representations."""

    def __init__(
        self,
        encoder: MolCLRGin,
        embedding_mean: Tensor,
        embedding_scale: Tensor,
        device: torch.device,
    ) -> None:
        self.encoder = encoder
        self.embedding_mean = embedding_mean
        self.embedding_scale = embedding_scale
        self.device = device
        self.morgan = rdFingerprintGenerator.GetMorganGenerator(
            radius=3,
            fpSize=FINGERPRINT_DIM,
            includeChirality=True,
        )
        self.cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def populate(self, smiles: Sequence[str]) -> None:
        missing = list(dict.fromkeys(item for item in smiles if item not in self.cache))
        if not missing:
            return
        molecules: list[Chem.Mol] = []
        graphs: list[MoleculeGraph] = []
        for item in missing:
            molecule = Chem.MolFromSmiles(item)
            if molecule is None:
                raise ValueError("cannot represent an invalid molecule")
            molecules.append(molecule)
            graphs.append(molecule_to_graph(molecule))

        embedding_parts: list[np.ndarray] = []
        with torch.inference_mode():
            for start in range(0, len(graphs), 128):
                graph_batch = batch_graphs(graphs[start : start + 128], self.device)
                embeddings, _ = self.encoder(*graph_batch)
                scaled = (embeddings.float() - self.embedding_mean) / self.embedding_scale
                scaled = scaled.clamp(-8.0, 8.0)
                embedding_parts.append(scaled.cpu().numpy())
        deep = np.concatenate(embedding_parts).astype(np.float32, copy=False)
        for item, molecule, embedding in zip(missing, molecules, deep):
            fingerprint = self.morgan.GetCountFingerprintAsNumPy(molecule)
            fingerprint = np.asarray(fingerprint, dtype=np.float32)
            self.cache[item] = (fingerprint, embedding.copy())

    def batch(self, smiles: Sequence[str]) -> FeatureBatch:
        self.populate(smiles)
        fingerprints = np.stack([self.cache[item][0] for item in smiles])
        embeddings = np.stack([self.cache[item][1] for item in smiles])
        return FeatureBatch(
            torch.as_tensor(fingerprints, dtype=torch.float32, device=self.device),
            torch.as_tensor(embeddings, dtype=torch.float32, device=self.device),
        )


def fixed_additive_kernel(
    first: FeatureBatch,
    second: FeatureBatch,
    rbf_lengthscale: float,
) -> Tensor:
    fingerprint_dot = first.fingerprints @ second.fingerprints.T
    first_norm = first.fingerprints.square().sum(dim=1, keepdim=True)
    second_norm = second.fingerprints.square().sum(dim=1, keepdim=True).T
    denominator = (first_norm + second_norm - fingerprint_dot).clamp_min(1e-8)
    tanimoto = fingerprint_dot / denominator

    scaled_first = first.deep_embeddings / rbf_lengthscale
    scaled_second = second.deep_embeddings / rbf_lengthscale
    squared_distance = (
        scaled_first.square().sum(dim=1, keepdim=True)
        + scaled_second.square().sum(dim=1, keepdim=True).T
        - 2.0 * (scaled_first @ scaled_second.T)
    ).clamp_min(0.0)
    rbf = torch.exp(-0.5 * squared_distance)

    raw = 0.5 * tanimoto + 0.5 * rbf
    tanimoto_first_diagonal = (first_norm[:, 0] > 0).to(raw.dtype)
    tanimoto_second_diagonal = (second_norm[0] > 0).to(raw.dtype)
    first_diagonal = 0.5 * tanimoto_first_diagonal + 0.5
    second_diagonal = 0.5 * tanimoto_second_diagonal + 0.5
    normalization = torch.sqrt(
        first_diagonal[:, None] * second_diagonal[None, :]
    ).clamp_min(1e-8)
    return raw / normalization


class FixedAdditiveGP:
    """Exact GP with the immutable 50/50 normalized structure kernel."""

    def __init__(
        self,
        train_features: FeatureBatch,
        targets: np.ndarray,
        rbf_lengthscale: float,
        noise: float = GP_NOISE,
    ) -> None:
        if len(targets) != train_features.fingerprints.shape[0]:
            raise ValueError("GP feature and target counts do not match")
        self.train_features = train_features
        self.raw_targets = np.asarray(targets, dtype=np.float32).copy()
        self.rbf_lengthscale = float(rbf_lengthscale)
        self.noise = float(noise)
        self.target_mean = float(np.mean(self.raw_targets))
        self.target_scale = max(float(np.std(self.raw_targets)), 0.05)
        normalized = torch.as_tensor(
            (self.raw_targets - self.target_mean) / self.target_scale,
            dtype=torch.float32,
            device=train_features.fingerprints.device,
        )

        kernel = fixed_additive_kernel(
            train_features, train_features, self.rbf_lengthscale
        )
        identity = torch.eye(
            len(self.raw_targets),
            dtype=kernel.dtype,
            device=kernel.device,
        )
        jitter = 1e-5
        factor: Tensor | None = None
        for _ in range(8):
            candidate, info = torch.linalg.cholesky_ex(
                kernel + (self.noise**2 + jitter) * identity
            )
            if int(info.item()) == 0:
                factor = candidate
                break
            jitter *= 10.0
        if factor is None:
            raise RuntimeError("could not stabilize the exact additive GP")
        self.factor = factor
        self.alpha = torch.cholesky_solve(
            normalized[:, None], factor
        )[:, 0]

    def posterior(self, query: FeatureBatch) -> tuple[Tensor, Tensor]:
        cross = fixed_additive_kernel(
            query, self.train_features, self.rbf_lengthscale
        )
        normalized_mean = cross @ self.alpha
        solved = torch.linalg.solve_triangular(
            self.factor, cross.T, upper=False
        )
        diagonal = torch.diagonal(
            fixed_additive_kernel(query, query, self.rbf_lengthscale)
        )
        normalized_variance = (
            diagonal - solved.square().sum(dim=0)
        ).clamp_min(1e-6)
        mean = self.target_mean + self.target_scale * normalized_mean
        standard_deviation = self.target_scale * torch.sqrt(normalized_variance)
        return mean, standard_deviation.clamp_min(1e-5)

    def log_probability_improvement(
        self, query: FeatureBatch, best_f: float
    ) -> Tensor:
        mean, standard_deviation = self.posterior(query)
        standardized = (mean - float(best_f)) / standard_deviation
        return torch.special.log_ndtr(standardized).clamp(-80.0, 0.0)

    def log_expected_improvement(
        self, query: FeatureBatch, best_f: float
    ) -> tuple[Tensor, Tensor]:
        mean, standard_deviation = self.posterior(query)
        sigma = standard_deviation.double()
        standardized = (mean.double() - float(best_f)) / sigma
        log_density = -0.5 * standardized.square() - 0.5 * math.log(
            2.0 * math.pi
        )
        log_cdf = torch.special.log_ndtr(standardized)

        # In the negative tail the two ordinary EI terms nearly cancel.  This
        # algebraic LogEI form retains that small positive difference.
        mills_ratio = torch.exp(log_cdf - log_density)
        negative_log_ei = (
            torch.log(sigma)
            + log_density
            + torch.log1p(
                (standardized * mills_ratio).clamp(min=-1.0 + 1e-15)
            )
        )
        cdf = torch.exp(log_cdf)
        density = torch.exp(log_density)
        ordinary_ei = sigma * (
            standardized * cdf + density
        )
        ordinary_log_ei = torch.log(ordinary_ei.clamp_min(1e-300))
        log_ei = torch.where(
            standardized < -1.0, negative_log_ei, ordinary_log_ei
        )
        return log_ei.to(mean.dtype), mean


def encode_smiles_batch(
    model: SelfiesVAE,
    smiles: Sequence[str],
    token_to_index: dict[str, int],
    device: torch.device,
) -> Tensor:
    matrix = np.full((len(smiles), model.max_length), PAD, dtype=np.int64)
    for row, item in enumerate(smiles):
        tokens = selfies_tokenize(item) or []
        indices = [token_to_index.get(token, UNK) for token in tokens]
        sequence = [BOS, *indices[: model.max_length - 2], EOS]
        matrix[row, : len(sequence)] = sequence
    token_tensor = torch.as_tensor(matrix, dtype=torch.long, device=device)
    with torch.inference_mode():
        means, _ = model.encode(token_tensor)
    return means.clamp(-4.0, 4.0)


class MolCLRCowboys:
    """One task-local COWBOYS feedback loop over frozen unlabeled models."""

    def __init__(
        self,
        vae: SelfiesVAE,
        index_to_token: Sequence[str],
        feature_cache: MolecularFeatureCache,
        rbf_lengthscale: float,
        device: torch.device,
        initial_observations: Sequence[dict[str, object]],
    ) -> None:
        self.vae = vae
        self.index_to_token = list(index_to_token)
        self.token_to_index = {
            token: index for index, token in enumerate(self.index_to_token)
        }
        self.feature_cache = feature_cache
        self.rbf_lengthscale = float(rbf_lengthscale)
        self.device = device
        self.smiles: list[str] = []
        self.scores: list[float] = []
        self.seen: set[str] = set()
        for observation in initial_observations:
            parsed = canonical_molecule(
                str(observation["smiles"]), generated=False
            )
            if parsed is None:
                raise ValueError("an initial molecule is invalid")
            canonical, _ = parsed
            if canonical in self.seen:
                raise ValueError("initial molecules are not unique")
            self.smiles.append(canonical)
            self.scores.append(float(observation["score"]))
            self.seen.add(canonical)
        if len(self.smiles) != 10:
            raise ValueError("exactly ten initial observations are required")

        self.feature_cache.populate(self.smiles)
        self.gp: FixedAdditiveGP | None = None
        self.log_pi_cache: dict[str, float] = {}
        self.chain_latents: Tensor | None = None
        self.chain_smiles: list[str | None] = []
        self.chain_betas: Tensor | None = None
        self.pending_batch: set[str] = set()
        self.batch_number = 0

    def fit_gp(self) -> None:
        features = self.feature_cache.batch(self.smiles)
        self.gp = FixedAdditiveGP(
            features,
            np.asarray(self.scores, dtype=np.float32),
            self.rbf_lengthscale,
        )
        self.log_pi_cache = {}

    def decode_and_canonicalize(
        self, latent: Tensor, *, stochastic: bool
    ) -> list[str | None]:
        decoded = self.vae.decode_latents(
            latent,
            self.index_to_token,
            stochastic=stochastic,
        )
        canonical: list[str | None] = []
        for item in decoded:
            parsed = canonical_molecule(item, generated=True)
            canonical.append(parsed[0] if parsed is not None else None)
        return canonical

    def log_pi_states(self, states: Sequence[str | None]) -> np.ndarray:
        if self.gp is None:
            raise RuntimeError("the task GP has not been fit")
        unique = list(dict.fromkeys(item for item in states if item is not None))
        missing = [item for item in unique if item not in self.log_pi_cache]
        if missing:
            features = self.feature_cache.batch(missing)
            values = self.gp.log_probability_improvement(
                features, max(self.scores)
            )
            for item, value in zip(missing, values.detach().cpu().tolist()):
                self.log_pi_cache[item] = float(value)
        return np.asarray(
            [
                self.log_pi_cache.get(item, -80.0)
                if item is not None
                else -80.0
                for item in states
            ],
            dtype=np.float64,
        )

    def initialize_chains(self) -> None:
        ranked = np.argsort(np.asarray(self.scores))[::-1]
        anchors = [
            self.smiles[int(ranked[index % len(ranked)])]
            for index in range(N_CHAINS)
        ]
        latent = encode_smiles_batch(
            self.vae, anchors, self.token_to_index, self.device
        )
        latent = latent + 0.04 * torch.randn_like(latent)
        states = self.decode_and_canonicalize(latent, stochastic=False)
        self.chain_latents = latent
        self.chain_smiles = states
        self.chain_betas = torch.full(
            (N_CHAINS, 1), 0.18, dtype=torch.float32, device=self.device
        )

    def pcn_pool(self) -> tuple[list[str], int, float]:
        if self.chain_latents is None:
            self.initialize_chains()
        if self.chain_latents is None or self.chain_betas is None:
            raise RuntimeError("pCN chain initialization failed")
        latent = self.chain_latents
        betas = self.chain_betas
        current_states = list(self.chain_smiles)
        current_log_pi = self.log_pi_states(current_states)
        pool: dict[str, float] = {}
        for state, value in zip(current_states, current_log_pi):
            if state is not None and state not in self.seen:
                pool[state] = float(value)

        accepted_total = 0
        proposed_total = 0
        steps = 0
        step_limit = MAX_PCN_STEPS + MAX_REJUVENATION_STEPS
        while steps < step_limit:
            if steps >= MAX_PCN_STEPS:
                exploration_floor = min(
                    0.94, 0.55 + 0.004 * (steps - MAX_PCN_STEPS)
                )
                proposal_betas = torch.maximum(
                    betas, torch.full_like(betas, exploration_floor)
                )
            else:
                proposal_betas = betas
            proposal_latent = (
                torch.sqrt(1.0 - proposal_betas.square()) * latent
                + proposal_betas * torch.randn_like(latent)
            )
            proposal_states = self.decode_and_canonicalize(
                proposal_latent, stochastic=True
            )
            proposal_log_pi = self.log_pi_states(proposal_states)
            log_ratio = np.minimum(proposal_log_pi - current_log_pi, 0.0)
            random_logs = np.log(
                np.random.random(N_CHAINS).clip(1e-12, 1.0)
            )
            accept_numpy = random_logs < log_ratio
            accept = torch.as_tensor(accept_numpy, device=self.device)
            latent = torch.where(accept[:, None], proposal_latent, latent)
            accepted_total += int(accept_numpy.sum())
            proposed_total += N_CHAINS
            for chain, accepted in enumerate(accept_numpy):
                if not accepted:
                    continue
                current_log_pi[chain] = proposal_log_pi[chain]
                current_states[chain] = proposal_states[chain]
                candidate = proposal_states[chain]
                if candidate is not None and candidate not in self.seen:
                    pool[candidate] = max(
                        pool.get(candidate, -math.inf),
                        float(proposal_log_pi[chain]),
                    )

            acceptance_probability = np.exp(log_ratio)
            gain = 0.5 * ((steps + 1) ** -0.6)
            update = torch.as_tensor(
                acceptance_probability - 0.234,
                dtype=torch.float32,
                device=self.device,
            )[:, None]
            betas = torch.exp(torch.log(betas) + gain * update).clamp(0.03, 0.90)
            steps += 1
            if steps >= MIN_PCN_STEPS and len(pool) >= TARGET_POOL_SIZE:
                break

        self.chain_latents = latent.detach()
        self.chain_smiles = current_states
        self.chain_betas = betas.detach()
        if len(pool) < 10:
            raise RuntimeError("pCN generation could not produce ten novel molecules")
        acceptance_rate = accepted_total / max(1, proposed_total)
        return list(pool), steps, acceptance_rate

    def greedy_fantasized_logei(
        self, candidates: Sequence[str]
    ) -> tuple[list[str], list[float]]:
        if self.gp is None:
            raise RuntimeError("the task GP has not been fit")
        candidate_features = self.feature_cache.batch(candidates)
        remaining = list(range(len(candidates)))
        selected: list[int] = []
        selected_logei: list[float] = []
        fantasy_gp = self.gp
        fantasy_best = float(max(self.scores))

        for _ in range(10):
            query = candidate_features.subset(remaining)
            log_ei, means = fantasy_gp.log_expected_improvement(
                query, fantasy_best
            )
            local_index = int(torch.argmax(log_ei).item())
            chosen = remaining.pop(local_index)
            fantasy_value = float(
                np.clip(float(means[local_index].detach().cpu()), 0.0, 1.0)
            )
            selected.append(chosen)
            selected_logei.append(float(log_ei[local_index].detach().cpu()))

            chosen_features = candidate_features.subset([chosen])
            augmented_features = FeatureBatch.concatenate(
                fantasy_gp.train_features, chosen_features
            )
            augmented_targets = np.concatenate(
                (
                    fantasy_gp.raw_targets,
                    np.asarray([fantasy_value], dtype=np.float32),
                )
            )
            fantasy_gp = FixedAdditiveGP(
                augmented_features,
                augmented_targets,
                self.rbf_lengthscale,
            )
            fantasy_best = max(fantasy_best, fantasy_value)

        return [candidates[index] for index in selected], selected_logei

    def suggest(self) -> list[str]:
        self.fit_gp()
        candidates, pcn_steps, acceptance_rate = self.pcn_pool()
        batch, log_ei = self.greedy_fantasized_logei(candidates)
        if len(batch) != 10 or len(set(batch)) != 10:
            raise RuntimeError("internal batch construction failed")
        if any(item in self.seen for item in batch):
            raise RuntimeError("internal duplicate escaped filtering")
        for item in batch:
            parsed = canonical_molecule(item, generated=True)
            if parsed is None or parsed[0] != item:
                raise RuntimeError("internal noncanonical proposal escaped filtering")

        self.pending_batch = set(batch)
        self.seen.update(batch)
        self.batch_number += 1
        beta_mean = float(self.chain_betas.mean()) if self.chain_betas is not None else 0.0
        log(
            f"batch={self.batch_number} observed={len(self.smiles)} "
            f"pcn_pool={len(candidates)} steps={pcn_steps} "
            f"acceptance={acceptance_rate:.3f} beta={beta_mean:.3f} "
            f"fantasized_logei_best={max(log_ei):.4f}"
        )
        return batch

    def observe(self, message: dict[str, object]) -> None:
        accepted = message.get("accepted")
        if not isinstance(accepted, list):
            raise ValueError("observe.accepted must be a list")

        for record in accepted:
            if not isinstance(record, dict):
                raise ValueError("accepted records must be objects")
            submitted = str(record.get("smiles", ""))
            canonical = str(record.get("canonical_smiles", ""))
            if submitted not in self.pending_batch:
                raise ValueError("an accepted molecule was not in the pending batch")
            parsed = canonical_molecule(canonical, generated=False)
            if parsed is None:
                raise ValueError("the evaluator accepted an invalid molecule")
            canonical = parsed[0]
            self.smiles.append(canonical)
            self.scores.append(float(record["score"]))
            self.seen.add(canonical)

        self.pending_batch = set()


def load_pretrained_models(
    artifact_dir: Path, device: torch.device
) -> tuple[
    SelfiesVAE,
    list[str],
    MolecularFeatureCache,
    float,
]:
    vae_configuration = json.loads(
        (artifact_dir / "vae_config.json").read_text(encoding="utf-8")
    )
    index_to_token = [
        str(item) for item in vae_configuration["index_to_token"]
    ]
    vae = SelfiesVAE(
        vocab_size=len(index_to_token),
        latent_dim=int(vae_configuration["latent_dim"]),
        embedding_dim=int(vae_configuration["embedding_dim"]),
        hidden_dim=int(vae_configuration["hidden_dim"]),
        max_length=int(vae_configuration["max_length"]),
    )
    vae_state = torch.load(
        artifact_dir / "selfies_vae.pt",
        map_location=device,
        weights_only=True,
    )
    vae.load_state_dict(vae_state)
    vae.to(device)
    vae.eval()
    vae.requires_grad_(False)

    molclr_configuration = json.loads(
        (artifact_dir / "molclr_config.json").read_text(encoding="utf-8")
    )
    encoder = MolCLRGin(
        layers=int(molclr_configuration["layers"]),
        hidden_dim=int(molclr_configuration["hidden_dim"]),
        feature_dim=int(molclr_configuration["feature_dim"]),
        projection_dim=int(molclr_configuration["projection_dim"]),
    )
    encoder_state = torch.load(
        artifact_dir / "molclr_gin.pt",
        map_location=device,
        weights_only=True,
    )
    encoder.load_state_dict(encoder_state)
    encoder.to(device)
    encoder.eval()
    encoder.requires_grad_(False)
    embedding_mean = torch.as_tensor(
        molclr_configuration["embedding_mean"],
        dtype=torch.float32,
        device=device,
    )
    embedding_scale = torch.as_tensor(
        molclr_configuration["embedding_scale"],
        dtype=torch.float32,
        device=device,
    )
    feature_cache = MolecularFeatureCache(
        encoder, embedding_mean, embedding_scale, device
    )
    rbf_lengthscale = float(molclr_configuration["rbf_lengthscale"])
    return vae, index_to_token, feature_cache, rbf_lengthscale


def read_message() -> dict[str, object] | None:
    line = sys.stdin.readline()
    if line == "":
        return None
    message = json.loads(line)
    if not isinstance(message, dict):
        raise ValueError("protocol messages must be JSON objects")
    return message


def write_suggestion(smiles: Sequence[str]) -> None:
    sys.stdout.write(
        json.dumps(
            {"type": "suggest", "smiles": list(smiles)},
            separators=(",", ":"),
        )
        + "\n"
    )
    sys.stdout.flush()


def run(artifact_dir: Path, public_device: str) -> int:
    device = cuda_device(public_device)
    initialization = read_message()
    if initialization is None or initialization.get("type") != "init":
        raise ValueError("the first protocol message must be init")
    if int(initialization.get("protocol_version", -1)) != 1:
        raise ValueError("unsupported protocol version")
    seed = int(initialization["seed"])
    seed_everything(seed)
    vae, index_to_token, feature_cache, rbf_lengthscale = (
        load_pretrained_models(artifact_dir, device)
    )
    observations = initialization.get("initial_observations")
    if not isinstance(observations, list):
        raise ValueError("init.initial_observations must be a list")
    optimizer = MolCLRCowboys(
        vae,
        index_to_token,
        feature_cache,
        rbf_lengthscale,
        device,
        observations,
    )
    if int(initialization.get("budget_remaining", 0)) > 0:
        write_suggestion(optimizer.suggest())

    while True:
        message = read_message()
        if message is None:
            raise RuntimeError("input ended before stop")
        message_type = message.get("type")
        if message_type == "stop":
            return 0
        if message_type != "observe":
            raise ValueError("expected observe or stop")
        optimizer.observe(message)
        if int(message.get("budget_remaining", 0)) > 0:
            write_suggestion(optimizer.suggest())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)
    prepare_parser = subparsers.add_parser("prepare")
    prepare_parser.add_argument("--corpus", type=Path, required=True)
    prepare_parser.add_argument("--artifact-dir", type=Path, required=True)
    prepare_parser.add_argument("--seed", type=int, required=True)
    prepare_parser.add_argument("--device", choices=("cuda",), required=True)
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument("--artifact-dir", type=Path, required=True)
    run_parser.add_argument("--device", choices=("cuda",), required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.mode == "prepare":
        return prepare(args.corpus, args.artifact_dir, args.seed, args.device)
    if args.mode == "run":
        return run(args.artifact_dir, args.device)
    raise AssertionError("unreachable CLI mode")


if __name__ == "__main__":
    raise SystemExit(main())
