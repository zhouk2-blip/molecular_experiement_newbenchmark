#!/usr/bin/env python3
"""COWBOYS generation tilted by direct joint qLogEI batch density."""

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
from typing import Any, Iterable, Sequence

import numpy as np
import selfies as sf
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from scipy.special import log_ndtr, logsumexp
from torch import Tensor, nn
from torch.nn import functional as F


RDLogger.DisableLog("rdApp.*")

PAD = "<pad>"
BOS = "<bos>"
EOS = "<eos>"
UNK = "<unk>"
MASK = "<mask>"

FINGERPRINT_SIZE = 1024
PROPOSAL_BATCH_SIZE = 10
LATENT_DIM = 64
PCN_CHAINS = 8
PCN_STEPS = 28
PCN_DECODER_DRAWS = 4
PCN_DECODER_TEMPERATURE = 0.82
SEED_SUPPORT_TARGET = 64
SEED_SUPPORT_ROUNDS = 12
MAX_HEAVY_ATOMS = 40
QLOGEI_MC_SAMPLES = 64
QLOGEI_RELU_TAU = 0.01
QLOGEI_TIE_TOL = 0.02
LOCAL_GATE_NEIGHBORS = 24

MORGAN_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(
    radius=2,
    fpSize=FINGERPRINT_SIZE,
    includeChirality=True,
)
FINGERPRINT_VIEW_NAMES = (
    "morgan_radius_2",
    "morgan_radius_3",
    "feature_morgan_radius_2",
    "rdkit_path",
    "atom_pair",
)
FINGERPRINT_GENERATORS = (
    MORGAN_GENERATOR,
    rdFingerprintGenerator.GetMorganGenerator(
        radius=3,
        fpSize=FINGERPRINT_SIZE,
        includeChirality=True,
    ),
    rdFingerprintGenerator.GetMorganGenerator(
        radius=2,
        fpSize=FINGERPRINT_SIZE,
        includeChirality=True,
        atomInvariantsGenerator=(
            rdFingerprintGenerator.GetMorganFeatureAtomInvGen()
        ),
    ),
    rdFingerprintGenerator.GetRDKitFPGenerator(
        maxPath=7,
        fpSize=FINGERPRINT_SIZE,
    ),
    rdFingerprintGenerator.GetAtomPairGenerator(
        fpSize=FINGERPRINT_SIZE,
        includeChirality=True,
    ),
)
PRIMARY_FINGERPRINT_VIEW = 0


def diagnostic(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def seed_all(seed: int) -> None:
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
        raise ValueError("this candidate requires --device cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return torch.device("cuda:0")


class SelfiesVAE(nn.Module):
    """A structure-aware sequence VAE supplying a standard-normal prior."""

    def __init__(
        self,
        vocab_size: int,
        embedding_dim: int,
        hidden_dim: int,
        latent_dim: int,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        self.encoder = nn.GRU(embedding_dim, hidden_dim, batch_first=True)
        self.to_mu = nn.Linear(hidden_dim, latent_dim)
        self.to_logvar = nn.Linear(hidden_dim, latent_dim)
        self.latent_to_hidden = nn.Linear(latent_dim, hidden_dim)
        # Supplying z at every token prevents the autoregressive decoder from
        # forgetting it after the initial hidden state has been overwritten.
        self.decoder = nn.GRU(
            embedding_dim + latent_dim, hidden_dim, batch_first=True
        )
        self.output = nn.Linear(hidden_dim, vocab_size)
        self.fingerprint_head = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.SiLU(),
            nn.Linear(256, FINGERPRINT_SIZE),
        )
        self.latent_dim = int(latent_dim)

    def conditioned_tokens(self, token_ids: Tensor, latent: Tensor) -> Tensor:
        embedded = self.embedding(token_ids)
        if embedded.ndim == 2:
            return torch.cat((embedded, latent), dim=-1)
        persistent = latent[:, None, :].expand(-1, embedded.shape[1], -1)
        return torch.cat((embedded, persistent), dim=-1)

    def encode(
        self, sequences: Tensor, lengths: Tensor
    ) -> tuple[Tensor, Tensor]:
        embedded = self.embedding(sequences)
        encoded, _ = self.encoder(embedded)
        gather_at = (lengths - 1).clamp_min(0).view(-1, 1, 1)
        gather_at = gather_at.expand(-1, 1, encoded.shape[-1])
        last = encoded.gather(1, gather_at).squeeze(1)
        return self.to_mu(last), self.to_logvar(last).clamp(-8.0, 6.0)

    def forward(
        self,
        sequences: Tensor,
        lengths: Tensor,
        decoder_inputs: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        mu, logvar = self.encode(sequences, lengths)
        latent = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        hidden = torch.tanh(self.latent_to_hidden(latent)).unsqueeze(0)
        if decoder_inputs is None:
            decoder_inputs = sequences[:, :-1]
        conditioned = self.conditioned_tokens(decoder_inputs, latent)
        decoded, _ = self.decoder(conditioned, hidden)
        return self.output(decoded), mu, logvar, self.fingerprint_head(mu)

    @torch.inference_mode()
    def decode_ids(
        self,
        latent: Tensor,
        max_len: int,
        bos_id: int,
        eos_id: int,
        banned_ids: Iterable[int],
        *,
        stochastic: bool = False,
        temperature: float = 1.0,
    ) -> list[list[int]]:
        batch_size = int(latent.shape[0])
        hidden = torch.tanh(self.latent_to_hidden(latent)).unsqueeze(0)
        current = torch.full(
            (batch_size,), bos_id, dtype=torch.long, device=latent.device
        )
        finished = torch.zeros(batch_size, dtype=torch.bool, device=latent.device)
        generated: list[Tensor] = []
        banned = list(banned_ids)
        for step in range(max_len - 1):
            decoded, hidden = self.decoder(
                self.conditioned_tokens(current, latent)[:, None, :], hidden
            )
            logits = self.output(decoded[:, 0, :])
            logits[:, banned] = -torch.inf
            if step < 2:
                logits[:, eos_id] = -torch.inf
            if stochastic:
                width = min(16, int(logits.shape[-1]))
                values, indices = torch.topk(
                    logits / max(float(temperature), 0.2), width, dim=-1
                )
                choice = torch.multinomial(
                    torch.softmax(values, dim=-1), 1
                ).squeeze(1)
                following = indices.gather(1, choice[:, None]).squeeze(1)
            else:
                following = logits.argmax(dim=-1)
            following = torch.where(
                finished, torch.full_like(following, eos_id), following
            )
            generated.append(following)
            finished |= following == eos_id
            current = following
            if bool(finished.all()):
                break

        matrix = torch.stack(generated, dim=1).cpu().numpy()
        output: list[list[int]] = []
        for row in matrix:
            token_ids: list[int] = []
            for value in row.tolist():
                if value == eos_id:
                    break
                token_ids.append(int(value))
            output.append(token_ids)
        return output


def masked_prefix_inputs(
    sequences: Tensor,
    lengths: Tensor,
    mask_id: int,
) -> tuple[Tensor, float]:
    """Replace a random teacher-forced prefix with MASK on most examples."""

    inputs = sequences[:, :-1].clone()
    batch_size, width = inputs.shape
    content_lengths = (lengths - 2).clamp_min(1)
    fractions = 0.25 + 0.65 * torch.rand(batch_size, device=sequences.device)
    prefix_lengths = torch.ceil(content_lengths * fractions).to(torch.long)
    positions = torch.arange(width, device=sequences.device)[None, :]
    selected_rows = torch.rand(batch_size, device=sequences.device) < 0.75
    prefix_mask = (
        selected_rows[:, None]
        & (positions >= 1)
        & (positions <= prefix_lengths[:, None])
        & (positions < (lengths - 1)[:, None])
    )
    inputs[prefix_mask] = int(mask_id)
    return inputs, float(prefix_mask.float().mean().item())


def reservoir_smiles(corpus: Path, limit: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    reservoir: list[str] = []
    seen = 0
    with corpus.open("r", encoding="utf-8") as handle:
        for raw in handle:
            smiles = raw.strip()
            if not smiles:
                continue
            seen += 1
            if len(reservoir) < limit:
                reservoir.append(smiles)
            else:
                replacement = rng.randrange(seen)
                if replacement < limit:
                    reservoir[replacement] = smiles
    if not reservoir:
        raise RuntimeError("the unlabeled corpus is empty")
    return reservoir


def prepare_mode(
    corpus: Path, artifact_dir: Path, seed: int, device_name: str
) -> None:
    seed_all(seed)
    device = cuda_device(device_name)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    sampled = reservoir_smiles(corpus, 50_000, seed)
    tokenized: list[list[str]] = []
    corpus_fingerprints: list[np.ndarray] = []
    frequencies: Counter[str] = Counter()
    for smiles in sampled:
        try:
            tokens = list(sf.split_selfies(sf.encoder(smiles)))
            molecule = Chem.MolFromSmiles(smiles)
        except Exception:
            continue
        if not tokens or molecule is None:
            continue
        tokenized.append(tokens)
        corpus_fingerprints.append(
            MORGAN_GENERATOR.GetFingerprintAsNumPy(molecule).astype(
                np.uint8, copy=False
            )
        )
        frequencies.update(tokens)
    if len(tokenized) < 1_000:
        raise RuntimeError("too few corpus molecules could be SELFIES encoded")

    token_lengths = np.asarray(
        [len(tokens) for tokens in tokenized], dtype=np.int32
    )
    max_len = int(np.quantile(token_lengths, 0.99)) + 2
    max_len = min(80, max(32, max_len))
    retained = [
        index
        for index, tokens in enumerate(tokenized)
        if len(tokens) <= max_len - 2
    ]
    tokenized = [tokenized[index] for index in retained]
    fingerprint_matrix = np.stack(
        [corpus_fingerprints[index] for index in retained]
    )
    vocab = [PAD, BOS, EOS, UNK, MASK] + sorted(frequencies)
    token_to_id = {token: index for index, token in enumerate(vocab)}

    matrix = np.full(
        (len(tokenized), max_len), token_to_id[PAD], dtype=np.int64
    )
    lengths = np.empty(len(tokenized), dtype=np.int64)
    for row, tokens in enumerate(tokenized):
        ids = [token_to_id[BOS]]
        ids.extend(token_to_id.get(token, token_to_id[UNK]) for token in tokens)
        ids.append(token_to_id[EOS])
        matrix[row, : len(ids)] = ids
        lengths[row] = len(ids)

    config = {
        "vocab_size": len(vocab),
        "embedding_dim": 128,
        "hidden_dim": 256,
        "latent_dim": LATENT_DIM,
        "max_len": max_len,
    }
    model = SelfiesVAE(
        config["vocab_size"],
        config["embedding_dim"],
        config["hidden_dim"],
        config["latent_dim"],
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=2.0e-3, weight_decay=1.0e-5
    )
    rng = np.random.default_rng(seed)
    batch_size = 256
    batches_per_epoch = max(1, math.ceil(len(matrix) / batch_size))
    train_steps = max(1_000, min(1_500, 8 * batches_per_epoch))
    model.train()
    for step in range(train_steps):
        indices = rng.integers(0, len(matrix), size=batch_size)
        sequences = torch.as_tensor(
            matrix[indices], dtype=torch.long, device=device
        )
        batch_lengths = torch.as_tensor(
            lengths[indices], dtype=torch.long, device=device
        )
        fingerprint_targets = torch.as_tensor(
            fingerprint_matrix[indices], dtype=torch.float32, device=device
        )
        decoder_inputs, masked_fraction = masked_prefix_inputs(
            sequences, batch_lengths, token_to_id[MASK]
        )
        logits, mu, logvar, fingerprint_logits = model(
            sequences, batch_lengths, decoder_inputs
        )
        reconstruction = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            sequences[:, 1:].reshape(-1),
            ignore_index=token_to_id[PAD],
        )
        kl = -0.5 * torch.mean(
            torch.sum(1.0 + logvar - mu.square() - logvar.exp(), dim=1)
        )
        positive_fraction = fingerprint_targets.mean().clamp(0.01, 0.25)
        positive_weight = ((1.0 - positive_fraction) / positive_fraction).clamp(
            1.0, 24.0
        )
        fingerprint_bce = F.binary_cross_entropy_with_logits(
            fingerprint_logits,
            fingerprint_targets,
            pos_weight=positive_weight.expand(FINGERPRINT_SIZE),
        )
        fingerprint_probabilities = torch.sigmoid(fingerprint_logits)
        fingerprint_intersection = (
            fingerprint_probabilities * fingerprint_targets
        ).sum(dim=1)
        fingerprint_union = (
            fingerprint_probabilities.sum(dim=1)
            + fingerprint_targets.sum(dim=1)
            - fingerprint_intersection
        ).clamp_min(1.0e-6)
        fingerprint_tanimoto_loss = 1.0 - (
            fingerprint_intersection / fingerprint_union
        ).mean()
        fingerprint_loss = (
            0.5 * fingerprint_bce + 0.5 * fingerprint_tanimoto_loss
        )
        beta = 0.005 + 0.045 * min(1.0, step / 600.0)
        loss = reconstruction + beta * kl + 0.10 * fingerprint_loss
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        if (step + 1) % 250 == 0:
            diagnostic(
                f"vae step={step + 1}/{train_steps} "
                f"reconstruction={reconstruction.item():.4f} "
                f"kl={kl.item():.4f} fingerprint={fingerprint_loss.item():.4f} "
                f"masked_prefix={masked_fraction:.3f}"
            )

    state = {
        name: value.detach().cpu() for name, value in model.state_dict().items()
    }
    torch.save(
        {"config": config, "state_dict": state},
        artifact_dir / "selfies_vae.pt",
    )
    (artifact_dir / "vocab.json").write_text(
        json.dumps(vocab, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    (artifact_dir / "training.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "seed": seed,
                "corpus_examples": len(tokenized),
                "training_steps": train_steps,
                "max_len": max_len,
                "masked_prefix_denoising": True,
                "morgan_fingerprint_auxiliary": True,
                "persistent_latent_conditioning": True,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n",
        encoding="utf-8",
    )
    diagnostic(
        f"prepared frozen SELFIES-VAE from {len(tokenized)} unlabeled molecules"
    )


def parse_molecule(
    smiles: str, *, proposal_bounds: bool
) -> tuple[str, Chem.Mol] | None:
    try:
        molecule = Chem.MolFromSmiles(smiles)
    except Exception:
        return None
    if molecule is None or molecule.GetNumHeavyAtoms() < 2:
        return None
    if proposal_bounds and molecule.GetNumHeavyAtoms() > MAX_HEAVY_ATOMS:
        return None
    canonical = Chem.MolToSmiles(
        molecule, canonical=True, isomericSmiles=True
    )
    return canonical, molecule


def fingerprint_views(molecule: Chem.Mol) -> np.ndarray:
    """Complementary count fingerprints for locally gated Tanimoto GPs."""

    return np.stack(
        [
            np.asarray(
                generator.GetCountFingerprintAsNumPy(molecule),
                dtype=np.float64,
            )
            for generator in FINGERPRINT_GENERATORS
        ]
    )


def fingerprint_similarity(left: np.ndarray, right: np.ndarray) -> float:
    intersection = float(np.dot(left, right))
    union = float(
        np.dot(left, left) + np.dot(right, right) - intersection
    )
    return intersection / max(union, 1.0e-12)


@dataclass(frozen=True)
class LatentScout:
    latent: Tensor
    smiles: str
    features: np.ndarray
    component: str
    anchor_rank: int = -1
    anchor_similarity: float = 0.0


@dataclass(frozen=True)
class DecoderOutcome:
    """One canonical, candidate-valid draw from a decoder coordinate."""

    smiles: str
    features: np.ndarray


@dataclass
class CoordinateBatchState:
    """A valid molecular batch together with its latent decoder supports."""

    latents: Tensor
    smiles: list[str]
    features: np.ndarray
    decoder_supports: list[list[DecoderOutcome]]


def tanimoto_kernel(left: Tensor, right: Tensor) -> Tensor:
    intersections = left @ right.T
    left_counts = left.square().sum(dim=1, keepdim=True)
    right_counts = right.square().sum(dim=1, keepdim=True).T
    unions = (left_counts + right_counts - intersections).clamp_min(1.0e-12)
    return intersections / unions


class TanimotoGP:
    """One exact task-local GP in a complementary fingerprint view."""

    def __init__(self, view_name: str) -> None:
        self.view_name = view_name
        self.device = torch.device("cpu")
        self.train_x = torch.empty(0, FINGERPRINT_SIZE, dtype=torch.float64)
        self.cholesky = torch.empty(0, 0, dtype=torch.float64)
        self.alpha = torch.empty(0, 1, dtype=torch.float64)
        self.noise = 0.03
        self.target_mean = 0.0
        self.target_scale = 1.0
        self.best_standardized = 0.0
        self.loo_log_likelihood = np.empty(0, dtype=np.float64)

    @classmethod
    def fit(
        cls,
        features: np.ndarray,
        targets: np.ndarray,
        device: torch.device,
        view_name: str,
    ) -> "TanimotoGP":
        result = cls(view_name)
        result.device = device
        result.train_x = torch.as_tensor(
            features, dtype=torch.float64, device=device
        )
        result.target_mean = float(targets.mean())
        result.target_scale = max(float(targets.std()), 0.05)
        standardized = (targets - result.target_mean) / result.target_scale
        result.best_standardized = float(standardized.max())
        y = torch.as_tensor(
            standardized, dtype=torch.float64, device=device
        )[:, None]
        gram = tanimoto_kernel(result.train_x, result.train_x)
        identity = torch.eye(len(targets), dtype=torch.float64, device=device)

        best: tuple[float, float, Tensor, Tensor] | None = None
        for noise in (0.015, 0.04, 0.10):
            jitter = float(noise)
            for _ in range(5):
                covariance = gram + jitter * identity
                chol, info = torch.linalg.cholesky_ex(covariance)
                if int(info.max().item()) == 0:
                    alpha = torch.cholesky_solve(y, chol)
                    negative_log_likelihood = float(
                        (
                            0.5 * (y.T @ alpha).squeeze()
                            + torch.log(torch.diagonal(chol)).sum()
                            + 0.5 * len(targets) * math.log(2.0 * math.pi)
                        ).item()
                    )
                    candidate = (
                        negative_log_likelihood,
                        jitter,
                        chol,
                        alpha,
                    )
                    if best is None or candidate[0] < best[0]:
                        best = candidate
                    break
                jitter *= 10.0
        if best is None:
            raise RuntimeError("Tanimoto GP covariance was not positive definite")
        _, result.noise, result.cholesky, result.alpha = best
        precision_diagonal = torch.diagonal(
            torch.cholesky_inverse(result.cholesky)
        ).clamp_min(1.0e-12)
        loo_variance = precision_diagonal.reciprocal()
        loo_residual = result.alpha.squeeze(1) / precision_diagonal
        result.loo_log_likelihood = (
            -0.5
            * (
                loo_residual.square() / loo_variance
                + torch.log(2.0 * math.pi * loo_variance)
            )
        ).detach().cpu().numpy()
        diagnostic(
            f"tanimoto_gp view={view_name} labels={len(targets)} "
            f"noise={result.noise:.4f} "
            f"best={float(targets.max()):.6f}"
        )
        return result

    def predict_joint(
        self, features: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        query = torch.as_tensor(features, dtype=torch.float64, device=self.device)
        cross = tanimoto_kernel(query, self.train_x)
        mean = (cross @ self.alpha).squeeze(1)
        solved = torch.linalg.solve_triangular(
            self.cholesky, cross.T, upper=False
        )
        covariance = tanimoto_kernel(query, query) - solved.T @ solved
        covariance = 0.5 * (covariance + covariance.T)
        old_diagonal = torch.diagonal(covariance)
        safe_diagonal = old_diagonal.clamp_min(1.0e-9)
        covariance = covariance - torch.diag(old_diagonal) + torch.diag(
            safe_diagonal
        )
        return (
            mean.detach().cpu().numpy(),
            covariance.detach().cpu().numpy(),
            cross.detach().cpu().numpy(),
        )

    def predict_marginals_with_similarity(
        self, features: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        query = torch.as_tensor(features, dtype=torch.float64, device=self.device)
        cross = tanimoto_kernel(query, self.train_x)
        mean = (cross @ self.alpha).squeeze(1)
        solved = torch.linalg.solve_triangular(
            self.cholesky, cross.T, upper=False
        )
        variance = (1.0 - solved.square().sum(dim=0)).clamp_min(1.0e-9)
        return (
            mean.detach().cpu().numpy(),
            variance.detach().cpu().numpy(),
            cross.detach().cpu().numpy(),
        )

    def predict_marginals(
        self, features: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        means, variances, _ = self.predict_marginals_with_similarity(features)
        return means, variances

    def predictive_log_likelihood(
        self, features: np.ndarray, targets: np.ndarray
    ) -> np.ndarray:
        """Score newly returned labels under the preceding GP posterior."""

        means, variances = self.predict_marginals(features)
        standardized = (targets - self.target_mean) / self.target_scale
        observation_variance = np.maximum(variances + self.noise, 1.0e-9)
        residual = standardized - means
        return -0.5 * (
            residual * residual / observation_variance
            + np.log(2.0 * math.pi * observation_variance)
        )


class LocalTanimotoMixture:
    """Prequential, candidate-local mixture of complementary Tanimoto GPs."""

    def __init__(
        self,
        models: list[TanimotoGP],
        calibration_log_weights: np.ndarray,
        prequential_count: int,
    ) -> None:
        self.models = models
        self.calibration_log_weights = calibration_log_weights
        self.prequential_count = int(prequential_count)
        self.best_standardized = models[0].best_standardized

    @classmethod
    def fit(
        cls,
        features: np.ndarray,
        targets: np.ndarray,
        device: torch.device,
        prequential_scores: np.ndarray,
    ) -> "LocalTanimotoMixture":
        if features.ndim != 3 or features.shape[1] != len(
            FINGERPRINT_VIEW_NAMES
        ):
            raise ValueError("multi-fingerprint training tensor has wrong shape")
        models = [
            TanimotoGP.fit(
                features[:, view, :],
                targets,
                device,
                view_name,
            )
            for view, view_name in enumerate(FINGERPRINT_VIEW_NAMES)
        ]
        scores = np.asarray(prequential_scores, dtype=np.float64).copy()
        if scores.shape != (len(targets), len(models)):
            raise ValueError("prequential score matrix has wrong shape")
        prequential_count = int(np.isfinite(scores).all(axis=1).sum())
        for view, model in enumerate(models):
            missing = ~np.isfinite(scores[:, view])
            scores[missing, view] = model.loo_log_likelihood[missing]

        # Bounded proper-score evidence prevents one surprising label from
        # globally eliminating a structural view. Each observation instead
        # contributes relative evidence that can be retrieved in its local
        # candidate neighborhood.
        scores = np.clip(scores, -30.0, 5.0)
        calibration_log_weights = scores - logsumexp(
            scores, axis=1, keepdims=True
        )
        return cls(models, calibration_log_weights, prequential_count)

    def prequential_log_scores(
        self, features: np.ndarray, targets: np.ndarray
    ) -> np.ndarray:
        return np.stack(
            [
                model.predictive_log_likelihood(
                    features[:, view, :], targets
                )
                for view, model in enumerate(self.models)
            ],
            axis=1,
        )

    def candidate_log_weights_from_similarities(
        self, similarities: Sequence[np.ndarray]
    ) -> np.ndarray:
        if len(similarities) != len(self.models):
            raise ValueError("one similarity matrix is required per GP view")
        query_count = int(similarities[0].shape[0])
        view_count = len(self.models)
        evidence = np.empty((query_count, view_count), dtype=np.float64)
        uniform_log_weight = -math.log(view_count)
        for view, matrix in enumerate(similarities):
            values = np.asarray(matrix, dtype=np.float64)
            if values.shape[0] != query_count:
                raise ValueError("inconsistent mixture query count")
            neighbors = min(LOCAL_GATE_NEIGHBORS, values.shape[1])
            ordering = np.argsort(-values, axis=1)[:, :neighbors]
            nearest = np.take_along_axis(values, ordering, axis=1)
            weights = np.square(np.maximum(nearest, 0.0) + 1.0e-6)
            local_scores = self.calibration_log_weights[ordering, view]
            local_evidence = (weights * local_scores).sum(axis=1) / np.maximum(
                weights.sum(axis=1), 1.0e-12
            )
            coverage = np.clip(nearest[:, 0], 0.0, 1.0)
            evidence[:, view] = (
                coverage * local_evidence
                + (1.0 - coverage) * uniform_log_weight
            )
        return evidence - logsumexp(evidence, axis=1, keepdims=True)

    def batch_log_weights_from_similarities(
        self, similarities: Sequence[np.ndarray]
    ) -> np.ndarray:
        candidate_weights = self.candidate_log_weights_from_similarities(
            similarities
        )
        return logsumexp(candidate_weights, axis=0) - math.log(
            len(candidate_weights)
        )

    def posterior_log_pi(self, features: np.ndarray) -> np.ndarray:
        component_log_pi: list[np.ndarray] = []
        similarities: list[np.ndarray] = []
        for view, model in enumerate(self.models):
            means, variances, similarity = (
                model.predict_marginals_with_similarity(features[:, view, :])
            )
            deviations = np.sqrt(np.maximum(variances, 1.0e-12))
            component_log_pi.append(
                np.asarray(
                    log_ndtr(
                        (means - model.best_standardized) / deviations
                    ),
                    dtype=np.float64,
                )
            )
            similarities.append(similarity)
        local_weights = self.candidate_log_weights_from_similarities(
            similarities
        )
        return logsumexp(
            local_weights + np.stack(component_log_pi, axis=1), axis=1
        )


class BatchDensity:
    """Log acquisition density multiplying the Gaussian VAE prior."""

    name = "batch_density"

    def score(self, features: np.ndarray) -> float:
        raise NotImplementedError


class QLogEIDensity(BatchDensity):
    """Locally gated mixture qLogEI under full joint GP posteriors.

    This follows the log-space improvement construction in BoTorch's
    qLogExpectedImprovement. Each component retains its exact joint posterior;
    candidate-neighborhood predictive evidence mixes component EI values.
    """

    name = "joint_qlogei"

    def __init__(
        self,
        gp: LocalTanimotoMixture,
        rng: np.random.Generator,
    ) -> None:
        self.gp = gp
        half = QLOGEI_MC_SAMPLES // 2
        base = rng.standard_normal((half, PROPOSAL_BATCH_SIZE))
        # Antithetic, fixed draws are reused for every Metropolis comparison in
        # one feedback round. This is the common-random-number coupling.
        self.normal_draws = np.concatenate((base, -base), axis=0)

    @staticmethod
    def _log_softplus(values: np.ndarray) -> np.ndarray:
        """Stable log(softplus(x)) for extreme improvement tails."""

        values = np.asarray(values, dtype=np.float64)
        output = np.empty_like(values)
        high = values > 30.0
        low = values < -30.0
        middle = ~(high | low)
        output[high] = np.log(values[high])
        output[low] = values[low]
        output[middle] = np.log(np.logaddexp(0.0, values[middle]))
        return output

    @staticmethod
    def _factor(covariance: np.ndarray) -> np.ndarray:
        covariance = np.asarray(covariance, dtype=np.float64)
        covariance = 0.5 * (covariance + covariance.T)
        identity = np.eye(len(covariance), dtype=np.float64)
        jitter = 1.0e-9
        for _ in range(7):
            try:
                return np.linalg.cholesky(covariance + jitter * identity)
            except np.linalg.LinAlgError:
                jitter *= 10.0
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        return eigenvectors @ np.diag(
            np.sqrt(np.maximum(eigenvalues, 1.0e-9))
        )

    def component_scores(
        self, features: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        if len(features) == 0:
            return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
        component_values: list[float] = []
        similarities: list[np.ndarray] = []
        normals = self.normal_draws[:, : len(features)]
        for view, model in enumerate(self.gp.models):
            means, covariance, similarity = model.predict_joint(
                features[:, view, :]
            )
            factor = self._factor(covariance)
            posterior_draws = means[None, :] + normals @ factor.T
            improvements = (
                np.max(posterior_draws, axis=1)
                - model.best_standardized
            )
            scaled = improvements / QLOGEI_RELU_TAU
            log_improvements = (
                math.log(QLOGEI_RELU_TAU) + self._log_softplus(scaled)
            )
            component_values.append(
                float(
                    logsumexp(log_improvements)
                    - math.log(len(log_improvements))
                )
            )
            similarities.append(similarity)
        component_array = np.asarray(component_values, dtype=np.float64)
        log_weights = self.gp.batch_log_weights_from_similarities(similarities)
        return component_array, log_weights

    def score(self, features: np.ndarray) -> float:
        component_values, log_weights = self.component_scores(features)
        if not len(component_values):
            return -math.inf
        value = float(logsumexp(component_values + log_weights))
        return value if math.isfinite(value) else -math.inf


class LogPIDensity(BatchDensity):
    """Candidate-local mixture LogPI used only when qLogEI is tied."""

    name = "tail_tied_logpi"

    def __init__(self, gp: LocalTanimotoMixture) -> None:
        self.gp = gp

    def score(self, features: np.ndarray) -> float:
        return float(self.gp.posterior_log_pi(features).sum())


class CowboysQLogEIOptimizer:
    """Online Tanimoto-GP COWBOYS with direct joint-qLogEI pCN states."""

    def __init__(self, artifact_dir: Path, device: torch.device, seed: int) -> None:
        payload = torch.load(
            artifact_dir / "selfies_vae.pt",
            map_location=device,
            weights_only=False,
        )
        config = payload["config"]
        self.vocab: list[str] = json.loads(
            (artifact_dir / "vocab.json").read_text(encoding="utf-8")
        )
        self.token_to_id = {
            token: index for index, token in enumerate(self.vocab)
        }
        self.model = SelfiesVAE(
            config["vocab_size"],
            config["embedding_dim"],
            config["hidden_dim"],
            config["latent_dim"],
        ).to(device)
        self.model.load_state_dict(payload["state_dict"])
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)
        self.max_len = int(config["max_len"])
        self.device = device
        self.rng = np.random.default_rng(seed)
        self.history_smiles: list[str] = []
        self.history_scores: list[float] = []
        self.history_prequential_scores: list[np.ndarray] = []
        self.observed: set[str] = set()
        self.attempted: set[str] = set()
        self.feature_cache: dict[str, np.ndarray] = {}
        self.active_ensemble: LocalTanimotoMixture | None = None
        self.batch_index = 0
        self.generation_totals: Counter[str] = Counter()

    def feature(
        self, smiles: str, *, proposal_bounds: bool = False
    ) -> tuple[str, np.ndarray] | None:
        parsed = parse_molecule(smiles, proposal_bounds=proposal_bounds)
        if parsed is None:
            return None
        canonical, molecule = parsed
        if canonical not in self.feature_cache:
            self.feature_cache[canonical] = fingerprint_views(molecule)
        return canonical, self.feature_cache[canonical]

    def add_observations(self, observations: Iterable[dict[str, Any]]) -> None:
        for item in observations:
            raw = item.get("canonical_smiles", item.get("smiles", ""))
            parsed = self.feature(str(raw), proposal_bounds=False)
            if parsed is None:
                continue
            canonical, values = parsed
            score = float(item["score"])
            if canonical in self.observed or not math.isfinite(score):
                continue
            if self.active_ensemble is None:
                prequential_scores = np.full(
                    len(FINGERPRINT_VIEW_NAMES), np.nan, dtype=np.float64
                )
            else:
                prequential_scores = self.active_ensemble.prequential_log_scores(
                    values[None, :, :],
                    np.asarray([score], dtype=np.float64),
                )[0]
            self.observed.add(canonical)
            self.attempted.add(canonical)
            self.history_smiles.append(canonical)
            self.history_scores.append(score)
            self.history_prequential_scores.append(prequential_scores)

    def smiles_to_tensor(
        self, smiles: Sequence[str]
    ) -> tuple[Tensor, Tensor]:
        pad_id = self.token_to_id[PAD]
        matrix = np.full(
            (len(smiles), self.max_len), pad_id, dtype=np.int64
        )
        lengths = np.empty(len(smiles), dtype=np.int64)
        for row, molecule in enumerate(smiles):
            try:
                tokens = list(sf.split_selfies(sf.encoder(molecule)))
            except Exception:
                tokens = []
            token_ids = [self.token_to_id[BOS]]
            token_ids.extend(
                self.token_to_id.get(token, self.token_to_id[UNK])
                for token in tokens[: self.max_len - 2]
            )
            token_ids.append(self.token_to_id[EOS])
            matrix[row, : len(token_ids)] = token_ids
            lengths[row] = len(token_ids)
        return (
            torch.as_tensor(matrix, dtype=torch.long, device=self.device),
            torch.as_tensor(lengths, dtype=torch.long, device=self.device),
        )

    @torch.no_grad()
    def encode_smiles(self, smiles: Sequence[str]) -> Tensor:
        sequences, lengths = self.smiles_to_tensor(smiles)
        means, _ = self.model.encode(sequences, lengths)
        return means

    def decode_latents(
        self,
        latents: Tensor,
        *,
        stochastic: bool = False,
        temperature: float = 1.0,
    ) -> tuple[list[str | None], list[np.ndarray | None]]:
        token_rows = self.model.decode_ids(
            latents,
            self.max_len,
            self.token_to_id[BOS],
            self.token_to_id[EOS],
            (
                self.token_to_id[PAD],
                self.token_to_id[BOS],
                self.token_to_id[UNK],
                self.token_to_id[MASK],
            ),
            stochastic=stochastic,
            temperature=temperature,
        )
        smiles_output: list[str | None] = []
        feature_output: list[np.ndarray | None] = []
        for row in token_rows:
            selfies_string = "".join(self.vocab[index] for index in row)
            try:
                smiles = sf.decoder(selfies_string)
            except Exception:
                smiles = ""
            parsed = self.feature(smiles, proposal_bounds=True)
            if parsed is None:
                smiles_output.append(None)
                feature_output.append(None)
            else:
                canonical, values = parsed
                smiles_output.append(canonical)
                feature_output.append(values)
        return smiles_output, feature_output

    def generated_seed_support(
        self,
    ) -> tuple[list[LatentScout], dict[str, int | float | str]]:
        """Decode fresh valid latent/output pairs without an elite gate."""

        targets = np.asarray(self.history_scores, dtype=np.float64)
        ordering = np.argsort(targets)[::-1]
        elite_smiles = [
            self.history_smiles[index]
            for index in ordering[: min(12, len(ordering))]
        ]
        elite_features = [self.feature_cache[item] for item in elite_smiles]
        elite_latents = self.encode_smiles(elite_smiles).detach()
        records: dict[str, LatentScout] = {}
        stats: dict[str, int | float | str] = {
            "fresh_decode_attempts": 0,
            "fresh_valid_decoder_draws": 0,
            "fresh_valid_unseen": 0,
            "fresh_elite_valid_unseen": 0,
            "fresh_prior_valid_unseen": 0,
            "seed_support_rounds": 0,
        }

        for round_index in range(SEED_SUPPORT_ROUNDS):
            anchored_count = 128 if len(elite_latents) else 0
            prior_count = 256 - anchored_count
            latent_blocks: list[Tensor] = []
            provenance: list[tuple[str, int]] = []
            if anchored_count:
                anchor_indices = (
                    torch.arange(anchored_count, device=self.device)
                    + round_index * anchored_count
                ) % len(elite_latents)
                anchors = elite_latents[anchor_indices]
                beta = min(0.10 + 0.045 * round_index, 0.58)
                anchored = (
                    math.sqrt(max(1.0 - beta * beta, 0.0)) * anchors
                    + beta * torch.randn_like(anchors)
                )
                latent_blocks.append(anchored)
                provenance.extend(
                    ("elite", int(index))
                    for index in anchor_indices.detach().cpu().tolist()
                )
            if prior_count:
                latent_blocks.append(
                    torch.randn(
                        (prior_count, self.model.latent_dim),
                        device=self.device,
                    )
                )
                provenance.extend(("prior", -1) for _ in range(prior_count))

            latents = torch.cat(latent_blocks, dim=0)
            smiles_rows, feature_rows = self.decode_latents(
                latents,
                stochastic=True,
                temperature=min(0.72 + 0.025 * round_index, 0.92),
            )
            stats["seed_support_rounds"] = round_index + 1
            stats["fresh_decode_attempts"] = int(
                stats["fresh_decode_attempts"]
            ) + len(smiles_rows)
            for row, (smiles, values) in enumerate(
                zip(smiles_rows, feature_rows)
            ):
                if smiles is None or values is None:
                    continue
                stats["fresh_valid_decoder_draws"] = int(
                    stats["fresh_valid_decoder_draws"]
                ) + 1
                if smiles in self.attempted:
                    continue
                component, anchor_rank = provenance[row]
                similarity = (
                    fingerprint_similarity(
                        values[PRIMARY_FINGERPRINT_VIEW],
                        elite_features[anchor_rank][PRIMARY_FINGERPRINT_VIEW],
                    )
                    if anchor_rank >= 0
                    else 0.0
                )
                scout = LatentScout(
                    latent=latents[row].detach().clone(),
                    smiles=smiles,
                    features=values,
                    component=component,
                    anchor_rank=anchor_rank,
                    anchor_similarity=similarity,
                )
                previous = records.get(smiles)
                if previous is None or (
                    component == "elite"
                    and (
                        previous.component != "elite"
                        or similarity > previous.anchor_similarity
                    )
                ):
                    records[smiles] = scout
            if len(records) >= SEED_SUPPORT_TARGET:
                break

        pool = list(records.values())
        stats["fresh_valid_unseen"] = len(pool)
        stats["fresh_elite_valid_unseen"] = sum(
            entry.component == "elite" for entry in pool
        )
        stats["fresh_prior_valid_unseen"] = sum(
            entry.component == "prior" for entry in pool
        )
        return pool, stats

    def initial_batch_states(
        self,
        pool: Sequence[LatentScout],
        gp: LocalTanimotoMixture,
        density: BatchDensity,
    ) -> list[CoordinateBatchState]:
        """Construct valid random starts; acquisition acts only through pCN."""

        del gp, density
        if len(pool) < PROPOSAL_BATCH_SIZE:
            return []
        states: list[CoordinateBatchState] = []
        for _ in range(PCN_CHAINS):
            selected = self.rng.choice(
                len(pool), size=PROPOSAL_BATCH_SIZE, replace=False
            )
            entries = [pool[int(index)] for index in selected]
            states.append(
                CoordinateBatchState(
                    latents=torch.stack([entry.latent for entry in entries]),
                    smiles=[entry.smiles for entry in entries],
                    features=np.stack([entry.features for entry in entries]),
                    decoder_supports=[[] for _ in entries],
                )
            )
        return states

    def complete_initial_decoder_supports(
        self, states: Sequence[CoordinateBatchState]
    ) -> tuple[int, int]:
        """Draw fixed-size stochastic supports for starting coordinates."""

        requests: list[tuple[int, int]] = []
        latent_rows: list[Tensor] = []
        for chain, state in enumerate(states):
            for coordinate in range(PROPOSAL_BATCH_SIZE):
                for _ in range(PCN_DECODER_DRAWS):
                    requests.append((chain, coordinate))
                    latent_rows.append(state.latents[coordinate])
        if not latent_rows:
            return 0, 0
        smiles_rows, feature_rows = self.decode_latents(
            torch.stack(latent_rows),
            stochastic=True,
            temperature=PCN_DECODER_TEMPERATURE,
        )
        valid = 0
        for request, smiles, values in zip(
            requests, smiles_rows, feature_rows
        ):
            if (
                smiles is None
                or values is None
                or smiles in self.attempted
            ):
                continue
            chain, coordinate = request
            states[chain].decoder_supports[coordinate].append(
                DecoderOutcome(smiles, values)
            )
            valid += 1
        return len(requests), valid

    def conditional_decoder_scores(
        self,
        state: CoordinateBatchState,
        coordinate: int,
        outcomes: Sequence[DecoderOutcome],
        gp: LocalTanimotoMixture,
        density: BatchDensity,
    ) -> tuple[list[DecoderOutcome], np.ndarray]:
        """Score decoder draws in the complete ten-coordinate batch context."""

        del gp
        context_names = set(state.smiles)
        context_names.discard(state.smiles[coordinate])
        eligible = [
            outcome
            for outcome in outcomes
            if outcome.smiles not in self.attempted
            and outcome.smiles not in context_names
        ]
        if not eligible:
            return [], np.empty(0, dtype=np.float64)

        scores = np.empty(len(eligible), dtype=np.float64)
        for row, outcome in enumerate(eligible):
            replaced = state.features.copy()
            replaced[coordinate] = outcome.features
            scores[row] = density.score(replaced)
        return eligible, scores

    @staticmethod
    def decoder_log_mean_target(scores: np.ndarray) -> float:
        """MC log-mean-exp with invalid draws retained as zero target mass."""

        if not len(scores):
            return -math.inf
        return float(logsumexp(scores) - math.log(PCN_DECODER_DRAWS))

    def emergency_prior_batch(
        self, gp: LocalTanimotoMixture
    ) -> list[str]:
        """Protocol-safe beta=1 pCN fallback from the frozen VAE prior."""

        records: dict[str, np.ndarray] = {}
        for attempt in range(16):
            # beta=1 is an independence pCN transition and therefore exactly
            # preserves the standard-normal VAE prior.
            latents = torch.randn(
                (256, self.model.latent_dim), device=self.device
            )
            smiles_rows, feature_rows = self.decode_latents(
                latents,
                stochastic=True,
                temperature=min(0.82 + 0.02 * attempt, 1.04),
            )
            for smiles, values in zip(smiles_rows, feature_rows):
                if (
                    smiles is None
                    or values is None
                    or smiles in self.attempted
                    or smiles in records
                ):
                    continue
                records[smiles] = values
            if len(records) >= 64:
                break
        if len(records) < PROPOSAL_BATCH_SIZE:
            raise RuntimeError(
                "frozen SELFIES-VAE could not construct ten unique valid molecules"
            )

        names = list(records)
        features = np.stack([records[name] for name in names])
        log_pi = gp.posterior_log_pi(features)
        chosen = np.argsort(log_pi)[-PROPOSAL_BATCH_SIZE:]
        return [names[int(index)] for index in chosen]

    def emit_generation_stats(
        self, stats: dict[str, int | float | str]
    ) -> None:
        self.batch_index += 1
        for key, value in stats.items():
            if isinstance(value, int) and not isinstance(value, bool):
                self.generation_totals[key] += value
        diagnostic(
            "generation_stats="
            + json.dumps(
                {
                    "batch_index": self.batch_index,
                    "batch": stats,
                    "cumulative": dict(sorted(self.generation_totals.items())),
                },
                sort_keys=True,
                separators=(",", ":"),
            )
        )

    def suggest(self) -> list[str]:
        training_features = np.stack(
            [self.feature_cache[smiles] for smiles in self.history_smiles]
        )
        targets = np.asarray(self.history_scores, dtype=np.float64)
        prequential_scores = np.stack(self.history_prequential_scores)
        # Every suggest follows an observation, so this is an exact refit after
        # each accepted ten-molecule feedback batch, including initialization.
        gp = LocalTanimotoMixture.fit(
            training_features,
            targets,
            self.device,
            prequential_scores,
        )
        self.active_ensemble = gp

        seed_support, generation_stats = self.generated_seed_support()
        generation_stats["gp_views"] = ",".join(FINGERPRINT_VIEW_NAMES)
        generation_stats["gp_prequential_points"] = float(
            gp.prequential_count
        )
        if len(seed_support) < PROPOSAL_BATCH_SIZE:
            chosen = self.emergency_prior_batch(gp)
            self.attempted.update(chosen)
            generation_stats["path"] = "protocol_prior_pcn_fallback"
            self.emit_generation_stats(generation_stats)
            return chosen

        qlogei = QLogEIDensity(gp, self.rng)
        states = self.initial_batch_states(seed_support, gp, qlogei)
        if not states:
            chosen = self.emergency_prior_batch(gp)
            self.attempted.update(chosen)
            generation_stats["path"] = "protocol_state_fallback"
            self.emit_generation_stats(generation_stats)
            return chosen

        seed_qlogei = np.asarray(
            [qlogei.score(state.features) for state in states],
            dtype=np.float64,
        )
        finite_seed = seed_qlogei[np.isfinite(seed_qlogei)]
        qlogei_spread = (
            float(np.ptp(finite_seed)) if len(finite_seed) >= 2 else 0.0
        )
        tails_tied = len(finite_seed) < 2 or qlogei_spread <= QLOGEI_TIE_TOL
        density: BatchDensity
        if tails_tied:
            # Only a genuinely unresolved improvement tail activates the
            # original COWBOYS LogPI likelihood; pCN still generates the batch.
            density = LogPIDensity(gp)
            states = self.initial_batch_states(seed_support, gp, density)
            generation_stats["path"] = "tail_tied_logpi_prior_coordinate_pcn"
        else:
            density = qlogei
            generation_stats["path"] = "direct_joint_qlogei_coordinate_pcn"

        initial_draws, initial_valid = self.complete_initial_decoder_supports(
            states
        )
        mc_decoder_draws = initial_draws
        mc_valid_decoder_draws = initial_valid
        generation_stats["initial_valid_states"] = len(states)
        generation_stats["qlogei_mc_samples"] = QLOGEI_MC_SAMPLES
        generation_stats["qlogei_seed_spread"] = qlogei_spread
        generation_stats["qlogei_tails_tied"] = int(tails_tied)

        records: dict[tuple[str, ...], float] = {}

        def archive(state: CoordinateBatchState) -> None:
            canonical = tuple(state.smiles)
            if (
                len(canonical) != PROPOSAL_BATCH_SIZE
                or len(set(canonical)) != PROPOSAL_BATCH_SIZE
                or any(item in self.attempted for item in canonical)
            ):
                return
            score = density.score(state.features)
            previous = records.get(canonical)
            if previous is None or score > previous:
                records[canonical] = score

        betas = np.linspace(0.07, 0.30, PCN_CHAINS, dtype=np.float64)
        accepted_total = 0
        proposed_total = 0
        infeasible_coordinate_rejections = 0
        marginalized_log_targets: list[float] = []

        for step_index in range(PCN_STEPS):
            coordinates: list[int] = []
            proposal_latents: list[Tensor] = []
            decoder_rows: list[Tensor] = []
            for chain, state in enumerate(states):
                coordinate = (step_index + chain) % PROPOSAL_BATCH_SIZE
                beta = float(betas[chain])
                latent = (
                    math.sqrt(max(1.0 - beta * beta, 0.0))
                    * state.latents[coordinate]
                    + beta * torch.randn_like(state.latents[coordinate])
                )
                coordinates.append(coordinate)
                proposal_latents.append(latent)
                decoder_rows.extend(latent for _ in range(PCN_DECODER_DRAWS))

            proposal_smiles, proposal_features = self.decode_latents(
                torch.stack(decoder_rows),
                stochastic=True,
                temperature=PCN_DECODER_TEMPERATURE,
            )
            mc_decoder_draws += len(decoder_rows)
            accepted = np.zeros(PCN_CHAINS, dtype=bool)
            for chain, state in enumerate(states):
                coordinate = coordinates[chain]
                lower = chain * PCN_DECODER_DRAWS
                upper = lower + PCN_DECODER_DRAWS
                proposal_support: list[DecoderOutcome] = []
                for smiles, values in zip(
                    proposal_smiles[lower:upper],
                    proposal_features[lower:upper],
                ):
                    if smiles is None or values is None:
                        continue
                    proposal_support.append(DecoderOutcome(smiles, values))
                mc_valid_decoder_draws += len(proposal_support)

                _, current_scores = self.conditional_decoder_scores(
                    state,
                    coordinate,
                    state.decoder_supports[coordinate],
                    gp,
                    density,
                )
                eligible, proposal_scores = self.conditional_decoder_scores(
                    state,
                    coordinate,
                    proposal_support,
                    gp,
                    density,
                )
                current_target = self.decoder_log_mean_target(current_scores)
                proposal_target = self.decoder_log_mean_target(proposal_scores)
                if math.isfinite(current_target):
                    marginalized_log_targets.append(current_target)
                if math.isfinite(proposal_target):
                    marginalized_log_targets.append(proposal_target)
                proposed_total += 1
                if not math.isfinite(proposal_target):
                    infeasible_coordinate_rejections += 1
                    continue

                log_uniform = math.log(max(float(self.rng.random()), 1.0e-300))
                if log_uniform >= proposal_target - current_target:
                    continue

                log_normalizer = float(logsumexp(proposal_scores))
                weights = np.exp(proposal_scores - log_normalizer)
                selected_row = int(
                    self.rng.choice(len(eligible), p=weights / weights.sum())
                )
                selected = eligible[selected_row]
                state.latents[coordinate] = proposal_latents[chain]
                state.smiles[coordinate] = selected.smiles
                state.features[coordinate] = selected.features
                state.decoder_supports[coordinate] = proposal_support
                accepted[chain] = True
                accepted_total += 1

            learning_rate = 0.30 * ((step_index + 1) ** -0.6)
            betas = np.clip(
                betas
                * np.exp(learning_rate * (accepted.astype(float) - 0.25)),
                0.025,
                0.65,
            )
            for state in states:
                archive(state)

        if not records:
            chosen = self.emergency_prior_batch(gp)
            generation_stats["path"] = "protocol_empty_trace_fallback"
        else:
            chosen = list(max(records.items(), key=lambda item: item[1])[0])

        if len(chosen) != PROPOSAL_BATCH_SIZE or len(set(chosen)) != len(chosen):
            raise RuntimeError(
                "joint qLogEI pCN failed to construct a unique batch of ten"
            )
        self.attempted.update(chosen)
        selected_features = np.stack(
            [self.feature_cache[item] for item in chosen]
        )
        selected_log_pi = gp.posterior_log_pi(selected_features)
        component_qlogei, component_log_weights = qlogei.component_scores(
            selected_features
        )
        component_weights = np.exp(component_log_weights)
        generation_stats["mc_decoder_draws"] = mc_decoder_draws
        generation_stats["mc_valid_decoder_draws"] = mc_valid_decoder_draws
        generation_stats["pcn_state_evaluations"] = (
            PCN_CHAINS * (PCN_STEPS + 1)
        )
        generation_stats["pcn_coordinate_proposals"] = proposed_total
        generation_stats["pcn_accepted_coordinates"] = accepted_total
        generation_stats["pcn_infeasible_coordinate_rejections"] = (
            infeasible_coordinate_rejections
        )
        generation_stats["pcn_trace_batches"] = len(records)
        generation_stats["pcn_acceptance"] = (
            accepted_total / max(proposed_total, 1)
        )
        generation_stats["selected_qlogei"] = qlogei.score(selected_features)
        generation_stats["selected_logpi_sum"] = float(selected_log_pi.sum())
        generation_stats["selected_gp_weights"] = ",".join(
            f"{name}:{component_weights[index]:.4f}"
            for index, name in enumerate(FINGERPRINT_VIEW_NAMES)
        )
        generation_stats["selected_gp_dominant_view"] = (
            FINGERPRINT_VIEW_NAMES[int(np.argmax(component_weights))]
        )
        generation_stats["selected_component_qlogei_min"] = float(
            component_qlogei.min()
        )
        generation_stats["selected_component_qlogei_max"] = float(
            component_qlogei.max()
        )
        if marginalized_log_targets:
            generation_stats["mc_log_target_min"] = float(
                min(marginalized_log_targets)
            )
            generation_stats["mc_log_target_max"] = float(
                max(marginalized_log_targets)
            )
        self.emit_generation_stats(generation_stats)
        diagnostic(
            f"joint_qlogei_coordinate_pcn labels={len(targets)} "
            f"seed_support={len(seed_support)} "
            f"trace_batches={len(records)} "
            f"tails_tied={int(tails_tied)} "
            f"acceptance={accepted_total / max(proposed_total, 1):.3f}"
        )
        return chosen


def read_message() -> dict[str, Any] | None:
    line = sys.stdin.readline()
    if not line:
        return None
    payload = json.loads(line)
    if not isinstance(payload, dict):
        raise ValueError("protocol message must be a JSON object")
    return payload


def send_suggestions(smiles: list[str]) -> None:
    sys.stdout.write(
        json.dumps(
            {"type": "suggest", "smiles": smiles}, separators=(",", ":")
        )
        + "\n"
    )
    sys.stdout.flush()


def run_mode(artifact_dir: Path, device_name: str) -> None:
    first = read_message()
    if first is None or first.get("type") != "init":
        raise ValueError("first protocol message must be init")
    seed = int(first.get("seed", 0))
    seed_all(seed)
    device = cuda_device(device_name)
    optimizer = CowboysQLogEIOptimizer(artifact_dir, device, seed)
    initial = first.get("initial_observations")
    if not isinstance(initial, list):
        raise ValueError("init.initial_observations must be a list")
    optimizer.add_observations(initial)
    remaining = int(first.get("budget_remaining", 0))

    while remaining > 0:
        suggestions = optimizer.suggest()
        if (
            len(suggestions) != PROPOSAL_BATCH_SIZE
            or len(set(suggestions)) != PROPOSAL_BATCH_SIZE
        ):
            raise RuntimeError("optimizer failed to construct a unique batch of ten")
        send_suggestions(suggestions)
        response = read_message()
        if response is None:
            raise RuntimeError("evaluator closed before stop")
        if response.get("type") == "stop":
            return
        if response.get("type") != "observe":
            raise ValueError("expected observe or stop")
        accepted = response.get("accepted", [])
        if not isinstance(accepted, list):
            raise ValueError("observe.accepted must be a list")
        optimizer.add_observations(accepted)
        remaining = int(response.get("budget_remaining", 0))

    stop = read_message()
    if stop is None or stop.get("type") != "stop":
        raise ValueError("expected stop after budget exhaustion")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)
    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--corpus", type=Path, required=True)
    prepare.add_argument("--artifact-dir", type=Path, required=True)
    prepare.add_argument("--seed", type=int, required=True)
    prepare.add_argument("--device", choices=("cuda",), required=True)
    run = subparsers.add_parser("run")
    run.add_argument("--artifact-dir", type=Path, required=True)
    run.add_argument("--device", choices=("cuda",), required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.mode == "prepare":
        prepare_mode(args.corpus, args.artifact_dir, args.seed, args.device)
    else:
        run_mode(args.artifact_dir, args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
