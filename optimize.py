#!/usr/bin/env python3
"""COWBOYS-style SELFIES latent optimization with adaptive fingerprint GPs."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Sequence

import numpy as np
import selfies as sf
import torch
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Avalon import pyAvalonTools
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Pharm2D import Generate, Gobbi_Pharm2D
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
EMBEDDING_DIM = 128
HIDDEN_DIM = 256
PREP_RESERVOIR_SIZE = 180_000
PREP_TRAIN_SIZE = 150_000
PREP_EPOCHS = 3
PREP_BATCH_SIZE = 512

FINGERPRINT_SIZE = 1024
FINGERPRINT_NAMES = ("ecfp", "fcfp", "avalon", "pharmacophore", "map", "boc")
N_CHAINS = 24
MIN_PCN_STEPS = 36
MAX_PCN_STEPS = 96
TARGET_POOL_SIZE = 160
LOCAL_NEIGHBOR_COUNT = 16


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def cuda_device(public_device: str) -> torch.device:
    if public_device != "cuda":
        raise ValueError("this optimizer requires --device cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("the assigned CUDA device is unavailable")
    return torch.device("cuda:0")


class SelfiesVAE(nn.Module):
    """A compact sequence VAE with a standard-normal latent prior."""

    def __init__(
        self,
        vocab_size: int,
        latent_dim: int = LATENT_DIM,
        embedding_dim: int = EMBEDDING_DIM,
        hidden_dim: int = HIDDEN_DIM,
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
        mu = self.to_mu(state)
        logvar = self.to_logvar(state).clamp(-8.0, 6.0)
        return mu, logvar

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
            context = latent[:, None, :]
            decoded, hidden = self.decoder(
                torch.cat((embedded, context), dim=-1), hidden
            )
            logits = self.output(decoded[:, 0, :])
            logits[:, PAD] = -torch.inf
            logits[:, BOS] = -torch.inf
            logits[:, UNK] = -torch.inf
            if step < 3:
                logits[:, EOS] = -torch.inf
            if stochastic:
                probabilities = torch.softmax(logits / temperature, dim=-1)
                following = torch.multinomial(probabilities, 1).squeeze(1)
            else:
                following = logits.argmax(dim=-1)
            following = torch.where(finished, torch.full_like(following, EOS), following)
            generated.append(following)
            finished |= following == EOS
            previous = following
            if bool(finished.all()):
                break

        token_matrix = torch.stack(generated, dim=1).cpu().tolist()
        output: list[str | None] = []
        for row in token_matrix:
            pieces: list[str] = []
            for index in row:
                if index == EOS:
                    break
                if index >= len(index_to_token) or index < len(SPECIAL_TOKENS):
                    continue
                pieces.append(index_to_token[index])
            if not pieces:
                output.append(None)
                continue
            try:
                output.append(sf.decoder("".join(pieces)))
            except Exception:
                output.append(None)
        return output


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


def prepare(corpus: Path, artifact_dir: Path, seed: int, public_device: str) -> int:
    device = cuda_device(public_device)
    seed_everything(seed)
    torch.set_num_threads(max(1, min(6, os.cpu_count() or 1)))
    artifact_dir.mkdir(parents=True, exist_ok=True)

    rng = random.Random(seed)
    log("sampling the unlabeled corpus for SELFIES-VAE training")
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
    tokenized = tokenized[:PREP_TRAIN_SIZE]

    ordered_tokens = sorted(counts, key=lambda item: (-counts[item], item))
    index_to_token = list(SPECIAL_TOKENS) + ordered_tokens
    token_to_index = {token: index for index, token in enumerate(index_to_token)}
    sequences = np.full(
        (len(tokenized), MAX_SEQUENCE_LENGTH), PAD, dtype=np.int64
    )
    for row, tokens in enumerate(tokenized):
        indices = [token_to_index.get(token, UNK) for token in tokens]
        sequence = [BOS, *indices, EOS]
        sequences[row, : len(sequence)] = sequence

    model = SelfiesVAE(vocab_size=len(index_to_token)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=1e-5)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    permutation_rng = np.random.default_rng(seed)
    total_steps = PREP_EPOCHS * math.ceil(len(sequences) / PREP_BATCH_SIZE)
    step = 0
    model.train()
    for epoch in range(PREP_EPOCHS):
        permutation = permutation_rng.permutation(len(sequences))
        running_loss = 0.0
        batches = 0
        for start in range(0, len(sequences), PREP_BATCH_SIZE):
            indices = permutation[start : start + PREP_BATCH_SIZE]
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
                    torch.sum(1.0 + logvar - mu.square() - logvar.exp(), dim=1)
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
            f"SELFIES-VAE epoch {epoch + 1}/{PREP_EPOCHS}: "
            f"loss={running_loss / max(1, batches):.5f}"
        )

    state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    torch.save(state, artifact_dir / "selfies_vae.pt")
    configuration = {
        "schema_version": 1,
        "model": "selfies-sequence-vae",
        "index_to_token": index_to_token,
        "max_length": MAX_SEQUENCE_LENGTH,
        "latent_dim": LATENT_DIM,
        "embedding_dim": EMBEDDING_DIM,
        "hidden_dim": HIDDEN_DIM,
        "training_molecules": len(sequences),
        "seed": seed,
    }
    (artifact_dir / "vae_config.json").write_text(
        json.dumps(configuration, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    log(f"prepared SELFIES-VAE from {len(sequences)} unlabeled molecules")
    return 0


def canonical_molecule(smiles: str | None) -> tuple[str, Chem.Mol] | None:
    if not smiles or "." in smiles:
        return None
    try:
        molecule = Chem.MolFromSmiles(smiles)
    except Exception:
        return None
    if molecule is None:
        return None
    heavy_atoms = molecule.GetNumHeavyAtoms()
    if not 3 <= heavy_atoms <= 40:
        return None
    if abs(Chem.GetFormalCharge(molecule)) > 2:
        return None
    canonical = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
    return canonical, molecule


def bit_vector_to_numpy(bit_vector, size: int) -> np.ndarray:
    output = np.zeros(size, dtype=np.float32)
    DataStructs.ConvertToNumpyArray(bit_vector, output)
    return output


def rooted_environment(molecule: Chem.Mol, atom_index: int, radius: int) -> str:
    bonds = list(Chem.FindAtomEnvironmentOfRadiusN(molecule, radius, atom_index))
    atoms = {atom_index}
    for bond_index in bonds:
        bond = molecule.GetBondWithIdx(int(bond_index))
        atoms.add(bond.GetBeginAtomIdx())
        atoms.add(bond.GetEndAtomIdx())
    return Chem.MolFragmentToSmiles(
        molecule,
        atomsToUse=sorted(atoms),
        bondsToUse=bonds,
        rootedAtAtom=atom_index,
        canonical=True,
        isomericSmiles=True,
    )


def map_fingerprint(molecule: Chem.Mol, size: int) -> np.ndarray:
    """Fold canonical circular-substructure atom-pair shingles into MAP bits."""

    atom_count = molecule.GetNumAtoms()
    output = np.zeros(size, dtype=np.float32)
    if atom_count < 2:
        return output
    distances = Chem.GetDistanceMatrix(molecule)
    environments = {
        radius: [rooted_environment(molecule, atom, radius) for atom in range(atom_count)]
        for radius in (1, 2)
    }
    for first in range(atom_count):
        for second in range(first + 1, atom_count):
            distance = int(distances[first, second])
            for radius in (1, 2):
                left, right = sorted(
                    (environments[radius][first], environments[radius][second]),
                    key=lambda item: (len(item), item),
                )
                shingle = f"{left}|{distance}|{right}".encode("utf-8")
                digest = hashlib.sha256(shingle).digest()
                output[int.from_bytes(digest[:4], "little") % size] = 1.0
    return output


class Fingerprinter:
    """The six structure views used by the online GP ensemble."""

    def __init__(self, size: int = FINGERPRINT_SIZE) -> None:
        self.size = size
        self.ecfp = rdFingerprintGenerator.GetMorganGenerator(
            radius=2,
            fpSize=size,
            includeChirality=True,
        )
        self.fcfp = rdFingerprintGenerator.GetMorganGenerator(
            radius=2,
            fpSize=size,
            includeChirality=True,
            atomInvariantsGenerator=rdFingerprintGenerator.GetMorganFeatureAtomInvGen(),
        )
        self.cache: dict[str, tuple[np.ndarray, ...]] = {}

    def one(self, smiles: str, molecule: Chem.Mol | None = None) -> tuple[np.ndarray, ...]:
        cached = self.cache.get(smiles)
        if cached is not None:
            return cached
        if molecule is None:
            molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            raise ValueError("cannot fingerprint an invalid molecule")

        ecfp = self.ecfp.GetCountFingerprintAsNumPy(molecule).astype(
            np.float32, copy=False
        )
        fcfp = self.fcfp.GetCountFingerprintAsNumPy(molecule).astype(
            np.float32, copy=False
        )
        avalon = bit_vector_to_numpy(
            pyAvalonTools.GetAvalonFP(molecule, nBits=self.size), self.size
        )
        pharmacophore = np.zeros(self.size, dtype=np.float32)
        pharmacophore_sparse = Generate.Gen2DFingerprint(
            molecule, Gobbi_Pharm2D.factory
        )
        for bit in pharmacophore_sparse.GetOnBits():
            pharmacophore[int(bit) % self.size] = 1.0
        map_view = map_fingerprint(molecule, self.size)
        boc = np.zeros(self.size, dtype=np.float32)
        for character in smiles:
            boc[ord(character) % self.size] += 1.0
        result = (ecfp, fcfp, avalon, pharmacophore, map_view, boc)
        self.cache[smiles] = result
        return result

    def batch(self, smiles: Sequence[str]) -> tuple[np.ndarray, ...]:
        views = [self.one(item) for item in smiles]
        return tuple(
            np.stack([molecule_views[index] for molecule_views in views])
            for index in range(len(FINGERPRINT_NAMES))
        )


def tanimoto_kernel(first: Tensor, second: Tensor) -> Tensor:
    intersection = first @ second.transpose(0, 1)
    first_norm = first.square().sum(dim=1, keepdim=True)
    second_norm = second.square().sum(dim=1, keepdim=True).transpose(0, 1)
    denominator = (first_norm + second_norm - intersection).clamp_min(1e-8)
    return intersection / denominator


class ExactTanimotoGP:
    """Small-data exact GP used independently for one fingerprint view."""

    def __init__(self, train_x: Tensor, train_y: np.ndarray) -> None:
        self.train_x = train_x
        raw_mean = float(np.mean(train_y))
        raw_scale = max(float(np.std(train_y)), 0.075)
        self.raw_mean = raw_mean
        self.raw_scale = raw_scale
        raw_targets = torch.as_tensor(
            train_y,
            dtype=torch.float32,
            device=train_x.device,
        )
        normalized = torch.as_tensor(
            (train_y - raw_mean) / raw_scale,
            dtype=torch.float32,
            device=train_x.device,
        )
        self.noise = 0.12
        kernel = tanimoto_kernel(train_x, train_x)
        identity = torch.eye(len(train_x), dtype=torch.float32, device=train_x.device)
        jitter = 1e-5
        for _ in range(7):
            factor, info = torch.linalg.cholesky_ex(
                kernel + (self.noise**2 + jitter) * identity
            )
            if int(info.max()) == 0:
                break
            jitter *= 10.0
        else:
            raise RuntimeError("could not stabilize a Tanimoto GP")
        self.factor = factor
        self.alpha = torch.cholesky_solve(normalized[:, None], factor)[:, 0]

        # The diagonal of K^-1 gives every observation's exact leave-one-out
        # predictive distribution without fitting n additional GPs.  These
        # pointwise likelihoods become a local competence map for this view;
        # unlike a cumulative batch likelihood, their scale does not grow with
        # the number of completed oracle batches.
        precision_diagonal = torch.diagonal(
            torch.cholesky_inverse(factor)
        ).clamp_min(1e-8)
        loo_normalized_mean = normalized - self.alpha / precision_diagonal
        loo_mean = self.raw_mean + self.raw_scale * loo_normalized_mean
        loo_variance = (
            (self.raw_scale**2) / precision_diagonal
        ).clamp_min(1e-8) + 1e-5
        self.loo_log_likelihood = (
            -0.5
            * (
                torch.log(2.0 * math.pi * loo_variance)
                + (raw_targets - loo_mean).square() / loo_variance
            )
        ).clamp(min=-25.0, max=5.0)

    def predict(self, query: Tensor) -> tuple[Tensor, Tensor]:
        cross = tanimoto_kernel(query, self.train_x)
        return self._predict_from_cross(cross)

    def _predict_from_cross(self, cross: Tensor) -> tuple[Tensor, Tensor]:
        normalized_mean = cross @ self.alpha
        solved = torch.linalg.solve_triangular(
            self.factor, cross.transpose(0, 1), upper=False
        )
        normalized_variance = (1.0 - solved.square().sum(dim=0)).clamp_min(1e-5)
        mean = self.raw_mean + self.raw_scale * normalized_mean
        observation_variance = self.raw_scale**2 * (
            normalized_variance + self.noise**2
        ) + 1e-5
        return mean, observation_variance

    def predict_with_local_evidence(
        self, query: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Predict scores and local LOO evidence around each query structure."""

        cross = tanimoto_kernel(query, self.train_x)
        mean, variance = self._predict_from_cross(cross)
        neighbor_count = min(LOCAL_NEIGHBOR_COUNT, self.train_x.shape[0])
        similarities, indices = torch.topk(
            cross, k=neighbor_count, dim=1, largest=True, sorted=False
        )
        neighbor_weights = similarities.square()
        weight_mass = neighbor_weights.sum(dim=1, keepdim=True)
        normalized_weights = neighbor_weights / weight_mass.clamp_min(1e-8)
        local_evidence = (
            normalized_weights * self.loo_log_likelihood[indices]
        ).sum(dim=1)
        global_evidence = self.loo_log_likelihood.mean().expand_as(local_evidence)
        local_evidence = torch.where(
            weight_mass[:, 0] > 1e-8,
            local_evidence,
            global_evidence,
        )
        return mean, variance, local_evidence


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
        indices = indices[: model.max_length - 2]
        sequence = [BOS, *indices, EOS]
        matrix[row, : len(sequence)] = sequence
    tensor = torch.as_tensor(matrix, dtype=torch.long, device=device)
    with torch.inference_mode():
        means, _ = model.encode(tensor)
    return means


class AdaptiveCowboys:
    """Task-local feedback loop over a fixed, unlabeled SELFIES prior."""

    def __init__(
        self,
        model: SelfiesVAE,
        index_to_token: Sequence[str],
        device: torch.device,
        initial_observations: Sequence[dict[str, object]],
    ) -> None:
        self.model = model
        self.index_to_token = list(index_to_token)
        self.token_to_index = {
            token: index for index, token in enumerate(self.index_to_token)
        }
        self.device = device
        self.fingerprinter = Fingerprinter()
        self.smiles: list[str] = []
        self.scores: list[float] = []
        self.seen: set[str] = set()
        for observation in initial_observations:
            parsed = canonical_molecule(str(observation["smiles"]))
            if parsed is None:
                raise ValueError("an initial molecule is invalid")
            canonical, molecule = parsed
            if canonical in self.seen:
                raise ValueError("initial molecules are not unique")
            self.smiles.append(canonical)
            self.scores.append(float(observation["score"]))
            self.seen.add(canonical)
            self.fingerprinter.one(canonical, molecule)
        if len(self.smiles) != 10:
            raise ValueError("exactly ten initial observations are required")

        self.models: list[ExactTanimotoGP] = []
        self.candidate_score_cache: dict[str, tuple[float, np.ndarray]] = {}
        self.pending_batch: set[str] = set()
        self.batch_number = 0

    def fit_models(self) -> None:
        feature_views = self.fingerprinter.batch(self.smiles)
        targets = np.asarray(self.scores, dtype=np.float32)
        self.models = []
        for features in feature_views:
            tensor = torch.as_tensor(features, dtype=torch.float32, device=self.device)
            self.models.append(ExactTanimotoGP(tensor, targets))
        # The surrogate changes only after an observed batch. Avoid repeating
        # the same six-GP prediction for decoder states revisited within pCN.
        self.candidate_score_cache = {}

    def score_candidates(
        self, candidates: Sequence[str]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Score candidates with a local likelihood-gated six-GP mixture."""

        if not candidates:
            return (
                np.empty(0, dtype=np.float64),
                np.empty((0, len(FINGERPRINT_NAMES)), dtype=np.float64),
                np.empty((0, FINGERPRINT_SIZE), dtype=np.float32),
                np.empty((0, len(FINGERPRINT_NAMES)), dtype=np.float64),
            )
        feature_views = self.fingerprinter.batch(candidates)
        best = float(max(self.scores))
        log_pis: list[Tensor] = []
        local_evidence: list[Tensor] = []
        for model, features in zip(self.models, feature_views):
            tensor = torch.as_tensor(features, dtype=torch.float32, device=self.device)
            mean, variance, evidence = model.predict_with_local_evidence(tensor)
            standardized = (mean - best - 0.002) / torch.sqrt(variance)
            log_pi = torch.special.log_ndtr(standardized).clamp(min=-60.0, max=0.0)
            log_pis.append(log_pi)
            local_evidence.append(evidence)

        stacked_log_pi = torch.stack(log_pis, dim=1)
        stacked_evidence = torch.stack(local_evidence, dim=1)
        local_log_gates = torch.log_softmax(stacked_evidence, dim=1)
        expert_log_targets = stacked_log_pi + local_log_gates
        ensemble_log_pi = torch.logsumexp(expert_log_targets, dim=1)
        return (
            ensemble_log_pi.detach().cpu().numpy().astype(np.float64),
            expert_log_targets.detach().cpu().numpy().astype(np.float64),
            feature_views[0],
            local_log_gates.exp().detach().cpu().numpy().astype(np.float64),
        )

    def decode_and_canonicalize(
        self, latent: Tensor, *, stochastic: bool
    ) -> list[str | None]:
        decoded = self.model.decode_latents(
            latent,
            self.index_to_token,
            stochastic=stochastic,
        )
        canonical: list[str | None] = []
        for smiles in decoded:
            parsed = canonical_molecule(smiles)
            canonical.append(parsed[0] if parsed is not None else None)
        return canonical

    def score_chain_states(
        self,
        states: Sequence[str | None],
        expert_indices: np.ndarray,
    ) -> np.ndarray:
        if len(states) != len(expert_indices):
            raise ValueError("each pCN state must have one fingerprint expert")
        unique = sorted({item for item in states if item is not None})
        missing = [item for item in unique if item not in self.candidate_score_cache]
        if missing:
            scores, expert_scores, _, _ = self.score_candidates(missing)
            for item, score, per_expert in zip(missing, scores, expert_scores):
                self.candidate_score_cache[item] = (
                    float(score),
                    per_expert.copy(),
                )

        output = np.full(len(states), -60.0, dtype=np.float64)
        for index, (item, expert) in enumerate(zip(states, expert_indices)):
            cached = self.candidate_score_cache.get(item) if item is not None else None
            if cached is not None:
                output[index] = cached[1][int(expert)]
        return output

    def pcn_pool(self) -> dict[str, float]:
        expert_count = len(FINGERPRINT_NAMES)
        if N_CHAINS % expert_count != 0:
            raise RuntimeError("pCN chains must divide evenly across fingerprint experts")
        # Every structure GP owns an equal subpopulation.  Its chains move on
        # that expert's locally gated LogPI surface rather than all chains
        # sharing one globally averaged surface.
        expert_indices = np.arange(N_CHAINS, dtype=np.int64) % expert_count
        ranked = np.argsort(np.asarray(self.scores))[::-1]
        anchors = [self.smiles[int(ranked[index % len(ranked)])] for index in range(N_CHAINS)]
        latent = encode_smiles_batch(
            self.model, anchors, self.token_to_index, self.device
        )
        latent = latent + 0.04 * torch.randn_like(latent)
        current_smiles = self.decode_and_canonicalize(latent, stochastic=False)
        current_scores = self.score_chain_states(current_smiles, expert_indices)
        betas = torch.full(
            (N_CHAINS, 1), 0.18, dtype=torch.float32, device=self.device
        )
        pool: dict[str, float] = {}

        for step in range(MAX_PCN_STEPS):
            noise = torch.randn_like(latent)
            proposal_latent = torch.sqrt(1.0 - betas.square()) * latent + betas * noise
            proposal_smiles = self.decode_and_canonicalize(
                proposal_latent, stochastic=False
            )
            proposal_scores = self.score_chain_states(
                proposal_smiles, expert_indices
            )
            log_ratio = np.minimum(proposal_scores - current_scores, 0.0)
            random_logs = np.log(np.random.random(N_CHAINS).clip(1e-12, 1.0))
            accept_numpy = random_logs < log_ratio
            accept = torch.as_tensor(accept_numpy, device=self.device)
            latent = torch.where(accept[:, None], proposal_latent, latent)
            for chain, accepted in enumerate(accept_numpy):
                if not accepted:
                    continue
                current_scores[chain] = proposal_scores[chain]
                current_smiles[chain] = proposal_smiles[chain]
                candidate = proposal_smiles[chain]
                if candidate is not None and candidate not in self.seen:
                    mixture_score = self.candidate_score_cache[candidate][0]
                    pool[candidate] = max(
                        pool.get(candidate, -math.inf), mixture_score
                    )

            acceptance_probability = np.exp(log_ratio)
            gain = 0.5 * ((step + 1) ** -0.6)
            beta_update = torch.as_tensor(
                acceptance_probability - 0.234,
                dtype=torch.float32,
                device=self.device,
            )[:, None]
            betas = torch.exp(torch.log(betas) + gain * beta_update).clamp(0.03, 0.85)
            if step + 1 >= MIN_PCN_STEPS and len(pool) >= TARGET_POOL_SIZE:
                break

        # A stochastic decoder draw is part of the VAE generative prior. These
        # extra pCN transitions prevent a locally flat decoder from starving a
        # fixed-size batch while retaining the same GP-conditioned accept/reject rule.
        enrichment_steps = 0
        while len(pool) < max(48, TARGET_POOL_SIZE // 2) and enrichment_steps < 120:
            exploration_beta = torch.maximum(
                betas, torch.full_like(betas, min(0.92, 0.42 + enrichment_steps / 240.0))
            )
            proposal_latent = (
                torch.sqrt(1.0 - exploration_beta.square()) * latent
                + exploration_beta * torch.randn_like(latent)
            )
            proposal_smiles = self.decode_and_canonicalize(
                proposal_latent, stochastic=True
            )
            proposal_scores = self.score_chain_states(
                proposal_smiles, expert_indices
            )
            log_ratio = np.minimum(proposal_scores - current_scores, 0.0)
            accept_numpy = (
                np.log(np.random.random(N_CHAINS).clip(1e-12, 1.0)) < log_ratio
            )
            accept = torch.as_tensor(accept_numpy, device=self.device)
            latent = torch.where(accept[:, None], proposal_latent, latent)
            for chain, accepted in enumerate(accept_numpy):
                if not accepted:
                    continue
                current_scores[chain] = proposal_scores[chain]
                current_smiles[chain] = proposal_smiles[chain]
                candidate = proposal_smiles[chain]
                if candidate is not None and candidate not in self.seen:
                    mixture_score = self.candidate_score_cache[candidate][0]
                    pool[candidate] = max(
                        pool.get(candidate, -math.inf), mixture_score
                    )
            enrichment_steps += 1

        if len(pool) < 10:
            raise RuntimeError("pCN generation could not produce ten novel molecules")
        return pool

    @staticmethod
    def tanimoto_rows(first: np.ndarray, second: np.ndarray) -> np.ndarray:
        intersections = first @ second.T
        first_norm = np.square(first).sum(axis=1, keepdims=True)
        second_norm = np.square(second).sum(axis=1, keepdims=True).T
        return intersections / np.maximum(first_norm + second_norm - intersections, 1e-8)

    def select_diverse_batch(
        self,
        candidates: Sequence[str],
        scores: np.ndarray,
        ecfp: np.ndarray,
    ) -> list[int]:
        remaining = list(np.argsort(scores)[::-1][: min(96, len(scores))])
        selected: list[int] = []
        while len(selected) < 10:
            if not selected:
                chosen = remaining[0]
            else:
                similarities = self.tanimoto_rows(
                    ecfp[remaining], ecfp[selected]
                ).max(axis=1)
                utilities = scores[remaining] - 0.18 * similarities
                chosen = remaining[int(np.argmax(utilities))]
            selected.append(chosen)
            remaining.remove(chosen)
        return selected

    def suggest(self) -> list[str]:
        self.fit_models()
        pool = self.pcn_pool()
        candidates = list(pool)
        scores, _, ecfp, local_gates = self.score_candidates(candidates)
        selected_indices = self.select_diverse_batch(candidates, scores, ecfp)
        batch = [candidates[index] for index in selected_indices]
        if len(batch) != 10 or len(set(batch)) != 10:
            raise RuntimeError("internal batch construction failed")
        if any(item in self.seen for item in batch):
            raise RuntimeError("internal duplicate escaped filtering")

        self.pending_batch = set(batch)
        self.seen.update(batch)
        self.batch_number += 1
        gate_mass = local_gates.mean(axis=0)
        gate_text = ",".join(
            f"{name}={weight:.3f}"
            for name, weight in zip(FINGERPRINT_NAMES, gate_mass)
        )
        log(
            f"batch={self.batch_number} observed={len(self.smiles)} "
            f"pool={len(candidates)} local_gate_mass[{gate_text}]"
        )
        return batch

    def observe(self, message: dict[str, object]) -> None:
        accepted = message.get("accepted")
        if not isinstance(accepted, list):
            raise ValueError("observe.accepted must be a list")

        new_observations: list[tuple[str, float]] = []
        for record in accepted:
            if not isinstance(record, dict):
                raise ValueError("accepted records must be objects")
            submitted = str(record.get("smiles", ""))
            canonical = str(record.get("canonical_smiles", ""))
            score = float(record["score"])
            if submitted not in self.pending_batch:
                raise ValueError("an accepted molecule was not in the pending batch")
            new_observations.append((canonical, score))

        if new_observations:
            for canonical, score in new_observations:
                self.smiles.append(canonical)
                self.scores.append(score)
                self.seen.add(canonical)
                self.fingerprinter.one(canonical)

        self.pending_batch = set()


def load_model(
    artifact_dir: Path, device: torch.device
) -> tuple[SelfiesVAE, list[str]]:
    configuration = json.loads(
        (artifact_dir / "vae_config.json").read_text(encoding="utf-8")
    )
    index_to_token = [str(item) for item in configuration["index_to_token"]]
    model = SelfiesVAE(
        vocab_size=len(index_to_token),
        latent_dim=int(configuration["latent_dim"]),
        embedding_dim=int(configuration["embedding_dim"]),
        hidden_dim=int(configuration["hidden_dim"]),
        max_length=int(configuration["max_length"]),
    )
    state = torch.load(
        artifact_dir / "selfies_vae.pt", map_location=device, weights_only=True
    )
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model, index_to_token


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
    torch.set_num_threads(max(1, min(6, os.cpu_count() or 1)))
    initialization = read_message()
    if initialization is None or initialization.get("type") != "init":
        raise ValueError("the first protocol message must be init")
    if int(initialization.get("protocol_version", -1)) != 1:
        raise ValueError("unsupported protocol version")
    seed = int(initialization["seed"])
    seed_everything(seed)
    model, index_to_token = load_model(artifact_dir, device)
    observations = initialization.get("initial_observations")
    if not isinstance(observations, list):
        raise ValueError("init.initial_observations must be a list")
    optimizer = AdaptiveCowboys(model, index_to_token, device, observations)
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
