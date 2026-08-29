#!/usr/bin/env python3
"""COWBOYS latent BO with locally balanced multiple-try pCN chains."""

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

PROPOSAL_BATCH_SIZE = 10
CHAIN_COUNT = 10
LATENT_DIM = 64
FINGERPRINT_SIZE = 2048
MORGAN_RADIUS = 3
MULTIPLE_TRIES = 4
MAIN_TRANSITIONS = 8
PCN_BETA = 0.20
FILL_TRANSITIONS = 32
FILL_BETA = 1.0
DECODER_TEMPERATURE = 0.82
INITIALIZATION_ATTEMPTS = 64
COMPETITIVE_PI_RATIO = 0.5
TRACE_RESERVE_LIMIT = 512
DIRECT_FALLBACK_ROUNDS = 32
DIRECT_FALLBACK_BATCH_SIZE = 64

# The absolute value of a standard normal lies below one with this probability.
# Using that coverage makes the conformal residual quantile a direct
# multiplicative correction to the GP's nominal one-standard-deviation scale.
CONFORMAL_ONE_SIGMA_COVERAGE = 0.6826894921370859
CONFORMAL_MIN_RESIDUALS = PROPOSAL_BATCH_SIZE
CONFORMAL_MIN_LOCAL_ESS = 2.0

MORGAN_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(
    radius=MORGAN_RADIUS,
    fpSize=FINGERPRINT_SIZE,
    includeChirality=False,
)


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
        raise ValueError("this optimizer requires --device cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return torch.device("cuda:0")


class SelfiesVAE(nn.Module):
    """Sequence VAE whose 64-dimensional standard normal is the pCN prior."""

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
        self.decoder = nn.GRU(
            embedding_dim + latent_dim,
            hidden_dim,
            batch_first=True,
        )
        self.output = nn.Linear(hidden_dim, vocab_size)
        self.latent_dim = int(latent_dim)

    def encode(self, sequences: Tensor, lengths: Tensor) -> tuple[Tensor, Tensor]:
        embedded = self.embedding(sequences)
        encoded, _ = self.encoder(embedded)
        gather_at = (lengths - 1).clamp_min(0).view(-1, 1, 1)
        gather_at = gather_at.expand(-1, 1, encoded.shape[-1])
        last = encoded.gather(1, gather_at).squeeze(1)
        return self.to_mu(last), self.to_logvar(last).clamp(-8.0, 6.0)

    def conditioned_tokens(self, token_ids: Tensor, latent: Tensor) -> Tensor:
        embedded = self.embedding(token_ids)
        if embedded.ndim == 2:
            return torch.cat((embedded, latent), dim=-1)
        repeated = latent[:, None, :].expand(-1, embedded.shape[1], -1)
        return torch.cat((embedded, repeated), dim=-1)

    def forward(
        self,
        sequences: Tensor,
        lengths: Tensor,
    ) -> tuple[Tensor, Tensor, Tensor]:
        mean, log_variance = self.encode(sequences, lengths)
        latent = mean + torch.exp(0.5 * log_variance) * torch.randn_like(mean)
        hidden = torch.tanh(self.latent_to_hidden(latent)).unsqueeze(0)
        decoder_input = self.conditioned_tokens(sequences[:, :-1], latent)
        decoded, _ = self.decoder(decoder_input, hidden)
        return self.output(decoded), mean, log_variance

    @torch.inference_mode()
    def decode_ids(
        self,
        latent: Tensor,
        max_len: int,
        bos_id: int,
        eos_id: int,
        banned_ids: Iterable[int],
        temperature: float,
    ) -> list[list[int]]:
        batch_size = int(latent.shape[0])
        hidden = torch.tanh(self.latent_to_hidden(latent)).unsqueeze(0)
        current = torch.full(
            (batch_size,),
            bos_id,
            dtype=torch.long,
            device=latent.device,
        )
        finished = torch.zeros(batch_size, dtype=torch.bool, device=latent.device)
        generated: list[Tensor] = []
        banned = list(banned_ids)
        for step in range(max_len - 1):
            decoder_input = self.conditioned_tokens(current, latent)[:, None, :]
            decoded, hidden = self.decoder(decoder_input, hidden)
            logits = self.output(decoded[:, 0, :])
            logits[:, banned] = -torch.inf
            if step < 2:
                logits[:, eos_id] = -torch.inf
            width = min(16, int(logits.shape[-1]))
            top_values, top_indices = torch.topk(
                logits / max(float(temperature), 0.2),
                width,
                dim=-1,
            )
            selected = torch.multinomial(
                torch.softmax(top_values, dim=-1),
                1,
            ).squeeze(1)
            following = top_indices.gather(1, selected[:, None]).squeeze(1)
            following = torch.where(
                finished,
                torch.full_like(following, eos_id),
                following,
            )
            generated.append(following)
            finished |= following == eos_id
            current = following
            if bool(finished.all()):
                break

        matrix = torch.stack(generated, dim=1).cpu().numpy()
        rows: list[list[int]] = []
        for row in matrix:
            tokens: list[int] = []
            for raw_token in row.tolist():
                token = int(raw_token)
                if token == eos_id:
                    break
                tokens.append(token)
            rows.append(tokens)
        return rows


def reservoir_smiles(corpus: Path, limit: int, seed: int) -> list[str]:
    """Select a deterministic training reservoir from the unlabeled corpus."""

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
                continue
            replacement = rng.randrange(seen)
            if replacement < limit:
                reservoir[replacement] = smiles
    if not reservoir:
        raise RuntimeError("the unlabeled corpus is empty")
    return reservoir


def prepare_mode(
    corpus: Path,
    artifact_dir: Path,
    seed: int,
    device_name: str,
) -> None:
    seed_all(seed)
    device = cuda_device(device_name)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    sampled = reservoir_smiles(corpus, 50_000, seed)
    tokenized: list[list[str]] = []
    frequencies: Counter[str] = Counter()
    for smiles in sampled:
        try:
            encoded = sf.encoder(smiles)
            tokens = list(sf.split_selfies(encoded))
        except Exception:
            continue
        if not tokens:
            continue
        tokenized.append(tokens)
        frequencies.update(tokens)
    if len(tokenized) < 1_000:
        raise RuntimeError("too few corpus molecules could be SELFIES encoded")

    token_lengths = np.asarray(
        [len(tokens) for tokens in tokenized],
        dtype=np.int32,
    )
    max_len = int(np.quantile(token_lengths, 0.99)) + 2
    max_len = min(80, max(32, max_len))
    tokenized = [tokens for tokens in tokenized if len(tokens) <= max_len - 2]
    vocab = [PAD, BOS, EOS, UNK] + sorted(frequencies)
    token_to_id = {token: index for index, token in enumerate(vocab)}

    matrix = np.full(
        (len(tokenized), max_len),
        token_to_id[PAD],
        dtype=np.int64,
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
        model.parameters(),
        lr=2.0e-3,
        weight_decay=1.0e-5,
    )
    rng = np.random.default_rng(seed)
    batch_size = 256
    batches_per_epoch = max(1, math.ceil(len(matrix) / batch_size))
    train_steps = max(1_000, min(1_500, 8 * batches_per_epoch))
    model.train()
    for step in range(train_steps):
        indices = rng.integers(0, len(matrix), size=batch_size)
        sequences = torch.as_tensor(
            matrix[indices],
            dtype=torch.long,
            device=device,
        )
        batch_lengths = torch.as_tensor(
            lengths[indices],
            dtype=torch.long,
            device=device,
        )
        logits, mean, log_variance = model(sequences, batch_lengths)
        reconstruction = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            sequences[:, 1:].reshape(-1),
            ignore_index=token_to_id[PAD],
        )
        kl = -0.5 * torch.mean(
            torch.sum(
                1.0
                + log_variance
                - mean.square()
                - log_variance.exp(),
                dim=1,
            )
        )
        beta = 0.005 + 0.045 * min(1.0, step / 600.0)
        loss = reconstruction + beta * kl
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        if (step + 1) % 250 == 0:
            diagnostic(
                f"vae step={step + 1}/{train_steps} "
                f"reconstruction={reconstruction.item():.4f} "
                f"kl={kl.item():.4f}"
            )

    state = {
        name: value.detach().cpu()
        for name, value in model.state_dict().items()
    }
    torch.save(
        {"config": config, "state_dict": state},
        artifact_dir / "selfies_vae.pt",
    )
    (artifact_dir / "vocab.json").write_text(
        json.dumps(vocab, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    (artifact_dir / "training.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "seed": seed,
                "corpus_examples": len(tokenized),
                "training_steps": train_steps,
                "max_len": max_len,
                "latent_dim": LATENT_DIM,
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


def parse_molecule(smiles: str) -> tuple[str, Chem.Mol] | None:
    try:
        molecule = Chem.MolFromSmiles(smiles)
    except Exception:
        return None
    if molecule is None:
        return None
    canonical = Chem.MolToSmiles(
        molecule,
        canonical=True,
        isomericSmiles=True,
    )
    if not canonical:
        return None
    return canonical, molecule


def morgan_count_fingerprint(molecule: Chem.Mol) -> np.ndarray:
    values = MORGAN_GENERATOR.GetCountFingerprintAsNumPy(molecule)
    return np.asarray(values, dtype=np.float64)


def tanimoto_kernel(left: Tensor, right: Tensor) -> Tensor:
    intersections = left @ right.T
    left_norm = left.square().sum(dim=1, keepdim=True)
    right_norm = right.square().sum(dim=1, keepdim=True).T
    unions = (left_norm + right_norm - intersections).clamp_min(1.0e-12)
    return intersections / unions


def weighted_quantile(
    values: np.ndarray,
    weights: np.ndarray,
    quantile: float,
) -> float:
    """Return a deterministic weighted empirical quantile."""

    if values.ndim != 1 or weights.shape != values.shape or len(values) == 0:
        raise ValueError("weighted quantile requires aligned nonempty vectors")
    finite = np.isfinite(values) & np.isfinite(weights) & (weights > 0.0)
    if not bool(finite.any()):
        raise ValueError("weighted quantile has no positive finite mass")
    retained_values = values[finite]
    retained_weights = weights[finite]
    order = np.argsort(retained_values, kind="stable")
    ordered_values = retained_values[order]
    cumulative = np.cumsum(retained_weights[order], dtype=np.float64)
    target = min(max(float(quantile), 0.0), 1.0) * float(cumulative[-1])
    index = int(np.searchsorted(cumulative, target, side="left"))
    return float(ordered_values[min(index, len(ordered_values) - 1)])


class ZeroPotential:
    """The only GP cold-start fallback: exact zero potential."""

    def __init__(self, reason: str) -> None:
        self.reason = reason

    def values(self, features: np.ndarray) -> np.ndarray:
        return np.zeros(int(len(features)), dtype=np.float64)


class TanimotoGP:
    """Exact Tanimoto GP with candidate-local LOO-conformal LogPI."""

    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.train_x = torch.empty(0, FINGERPRINT_SIZE, dtype=torch.float64)
        self.cholesky = torch.empty(0, 0, dtype=torch.float64)
        self.alpha = torch.empty(0, 1, dtype=torch.float64)
        self.noise = 0.03
        self.target_mean = 0.0
        self.target_scale = 1.0
        self.best_standardized = 0.0
        self.loo_absolute_residuals = np.empty(0, dtype=np.float64)
        self.conformal_quantile_level = CONFORMAL_ONE_SIGMA_COVERAGE
        self.global_conformal_scale = 1.0
        self.calibration_mode = "unit-sparse"
        self.calibration_queries = 0
        self.calibration_local_queries = 0
        self.calibration_global_fallback_queries = 0
        self.calibration_scale_sum = 0.0
        self.calibration_scale_min = math.inf
        self.calibration_scale_max = 0.0

    @classmethod
    def fit(
        cls,
        features: np.ndarray,
        targets: np.ndarray,
        device: torch.device,
    ) -> "TanimotoGP":
        if features.shape != (len(targets), FINGERPRINT_SIZE):
            raise ValueError("GP feature matrix has the wrong shape")
        if len(targets) < 2:
            raise ValueError("the task-local GP needs at least two labels")
        fitted = cls()
        fitted.device = device
        fitted.train_x = torch.as_tensor(
            features,
            dtype=torch.float64,
            device=device,
        )
        fitted.target_mean = float(targets.mean())
        fitted.target_scale = max(float(targets.std()), 0.05)
        standardized = (targets - fitted.target_mean) / fitted.target_scale
        fitted.best_standardized = float(standardized.max())
        target_tensor = torch.as_tensor(
            standardized,
            dtype=torch.float64,
            device=device,
        )[:, None]
        gram = tanimoto_kernel(fitted.train_x, fitted.train_x)
        identity = torch.eye(
            len(targets),
            dtype=torch.float64,
            device=device,
        )

        best: tuple[float, float, Tensor, Tensor] | None = None
        for base_noise in (0.01, 0.03, 0.08):
            jitter = float(base_noise)
            for _ in range(5):
                covariance = gram + jitter * identity
                cholesky, info = torch.linalg.cholesky_ex(covariance)
                if int(info.max().item()) == 0:
                    alpha = torch.cholesky_solve(target_tensor, cholesky)
                    negative_log_likelihood = float(
                        (
                            0.5 * (target_tensor.T @ alpha).squeeze()
                            + torch.log(torch.diagonal(cholesky)).sum()
                            + 0.5 * len(targets) * math.log(2.0 * math.pi)
                        ).item()
                    )
                    candidate = (
                        negative_log_likelihood,
                        jitter,
                        cholesky,
                        alpha,
                    )
                    if best is None or candidate[0] < best[0]:
                        best = candidate
                    break
                jitter *= 10.0
        if best is None:
            raise RuntimeError("Tanimoto GP covariance was not positive definite")
        _, fitted.noise, fitted.cholesky, fitted.alpha = best

        # For C = K + noise*I and alpha = C^-1 y, exact fixed-hyperparameter
        # leave-one-out residuals standardized by their LOO predictive standard
        # deviation are alpha_i / sqrt((C^-1)_ii).  They expose task-local GP
        # misspecification without spending or sharing any oracle labels.
        precision_diagonal = torch.diagonal(
            torch.cholesky_inverse(fitted.cholesky)
        ).clamp_min(torch.finfo(torch.float64).eps)
        loo_residuals = (
            fitted.alpha.squeeze(1) / torch.sqrt(precision_diagonal)
        )
        fitted.loo_absolute_residuals = np.asarray(
            loo_residuals.abs().detach().cpu().numpy(),
            dtype=np.float64,
        )
        finite_residuals = fitted.loo_absolute_residuals[
            np.isfinite(fitted.loo_absolute_residuals)
        ]
        if len(finite_residuals) >= CONFORMAL_MIN_RESIDUALS:
            # The finite-sample conformal rank is rounded upward.  A single
            # unit-scale pseudo-observation shrinks sparse task fits toward the
            # GP's nominal calibration while vanishing as feedback accumulates.
            fitted.conformal_quantile_level = min(
                1.0,
                math.ceil(
                    (len(finite_residuals) + 1)
                    * CONFORMAL_ONE_SIGMA_COVERAGE
                )
                / len(finite_residuals),
            )
            empirical_scale = weighted_quantile(
                finite_residuals,
                np.ones(len(finite_residuals), dtype=np.float64),
                fitted.conformal_quantile_level,
            )
            resolution_floor = 1.0 / math.sqrt(len(finite_residuals) + 1.0)
            empirical_scale = max(empirical_scale, resolution_floor)
            fitted.global_conformal_scale = math.sqrt(
                (
                    len(finite_residuals) * empirical_scale * empirical_scale
                    + 1.0
                )
                / (len(finite_residuals) + 1.0)
            )
            fitted.calibration_mode = "candidate-local-loo-conformal"
        else:
            fitted.global_conformal_scale = 1.0
            fitted.calibration_mode = "unit-sparse"
        return fitted

    def candidate_conformal_scales(self, cross: Tensor) -> np.ndarray:
        """Scale GP uncertainty by local analytic-LOO nonconformity."""

        query_count = int(cross.shape[0])
        global_scale = max(
            float(self.global_conformal_scale),
            np.finfo(np.float64).eps,
        )
        if (
            self.calibration_mode != "candidate-local-loo-conformal"
            or len(self.loo_absolute_residuals) < CONFORMAL_MIN_RESIDUALS
        ):
            self.calibration_global_fallback_queries += query_count
            return np.full(query_count, global_scale, dtype=np.float64)

        similarities = np.asarray(
            cross.detach().cpu().numpy(),
            dtype=np.float64,
        )
        scales = np.full(query_count, global_scale, dtype=np.float64)
        resolution_floor = 1.0 / math.sqrt(
            len(self.loo_absolute_residuals) + 1.0
        )
        global_prior_mass = math.sqrt(len(self.loo_absolute_residuals))

        for row, weights in enumerate(similarities):
            weights = np.maximum(weights, 0.0)
            weight_sum = float(weights.sum())
            squared_weight_sum = float(np.square(weights).sum())
            if weight_sum <= 0.0 or squared_weight_sum <= 0.0:
                self.calibration_global_fallback_queries += 1
                continue
            effective_sample_size = (
                weight_sum * weight_sum / squared_weight_sum
            )
            if effective_sample_size < CONFORMAL_MIN_LOCAL_ESS:
                self.calibration_global_fallback_queries += 1
                continue
            local_scale = weighted_quantile(
                self.loo_absolute_residuals,
                weights,
                self.conformal_quantile_level,
            )
            local_scale = max(local_scale, resolution_floor)
            # Shrink the local conformal scale toward the better-supported
            # global task scale according to its Tanimoto effective sample size.
            local_fraction = effective_sample_size / (
                effective_sample_size + global_prior_mass
            )
            scales[row] = math.exp(
                local_fraction * math.log(local_scale)
                + (1.0 - local_fraction) * math.log(global_scale)
            )
            self.calibration_local_queries += 1
        return scales

    def calibration_summary(self) -> dict[str, int | float | str]:
        count = max(self.calibration_queries, 1)
        minimum = (
            self.calibration_scale_min
            if math.isfinite(self.calibration_scale_min)
            else self.global_conformal_scale
        )
        return {
            "conformal_mode": self.calibration_mode,
            "conformal_loo_residuals": len(self.loo_absolute_residuals),
            "conformal_quantile_level": float(self.conformal_quantile_level),
            "conformal_global_scale": float(self.global_conformal_scale),
            "conformal_query_count": self.calibration_queries,
            "conformal_local_query_count": self.calibration_local_queries,
            "conformal_global_fallback_count": (
                self.calibration_global_fallback_queries
            ),
            "conformal_scale_min": float(minimum),
            "conformal_scale_max": float(self.calibration_scale_max),
            "conformal_scale_mean": float(self.calibration_scale_sum / count),
        }

    @torch.inference_mode()
    def values(self, features: np.ndarray) -> np.ndarray:
        if len(features) == 0:
            return np.empty(0, dtype=np.float64)
        query = torch.as_tensor(
            features,
            dtype=torch.float64,
            device=self.device,
        )
        cross = tanimoto_kernel(query, self.train_x)
        mean = (cross @ self.alpha).squeeze(1)
        solved = torch.linalg.solve_triangular(
            self.cholesky,
            cross.T,
            upper=False,
        )
        variance = (1.0 - solved.square().sum(dim=0)).clamp_min(1.0e-9)
        conformal_scales = self.candidate_conformal_scales(cross)
        conformal_scale_tensor = torch.as_tensor(
            conformal_scales,
            dtype=torch.float64,
            device=self.device,
        )
        improvement = (
            (mean - self.best_standardized)
            / (torch.sqrt(variance) * conformal_scale_tensor)
        )
        self.calibration_queries += len(conformal_scales)
        self.calibration_scale_sum += float(conformal_scales.sum())
        self.calibration_scale_min = min(
            self.calibration_scale_min,
            float(conformal_scales.min()),
        )
        self.calibration_scale_max = max(
            self.calibration_scale_max,
            float(conformal_scales.max()),
        )
        log_pi = np.asarray(
            log_ndtr(improvement.detach().cpu().numpy()),
            dtype=np.float64,
        )
        return np.nan_to_num(
            log_pi,
            nan=-1.0e12,
            neginf=-1.0e12,
            posinf=0.0,
        )


@dataclass
class ChainState:
    latent: Tensor
    smiles: str
    features: np.ndarray
    phi: float


@dataclass
class TraceCandidate:
    """One canonical molecule decoded anywhere in the current MTM trace."""

    smiles: str
    features: np.ndarray
    phi: float


@dataclass
class TransitionStats:
    forward_valid: int = 0
    reverse_valid: int = 0
    all_invalid: int = 0
    selected: int = 0
    accepted: int = 0

    def add(self, other: "TransitionStats") -> None:
        self.forward_valid += other.forward_valid
        self.reverse_valid += other.reverse_valid
        self.all_invalid += other.all_invalid
        self.selected += other.selected
        self.accepted += other.accepted


class MultipleTryCowboys:
    """Ten persistent locally balanced MTM chains under one frozen potential."""

    def __init__(
        self,
        artifact_dir: Path,
        device: torch.device,
        seed: int,
    ) -> None:
        payload = torch.load(
            artifact_dir / "selfies_vae.pt",
            map_location=device,
            weights_only=True,
        )
        config = payload["config"]
        if int(config["latent_dim"]) != LATENT_DIM:
            raise RuntimeError("prepared VAE does not have a 64-dimensional latent")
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
        self.observed: set[str] = set()
        self.attempted: set[str] = set()
        self.feature_cache: dict[str, np.ndarray] = {}
        self.chains: list[ChainState] = []
        self.trace_reserve: list[str] = []
        self.generation_totals: Counter[str] = Counter()
        self.potential: TanimotoGP | ZeroPotential | None = None
        self.potential_mode = "unfitted"
        self.batch_index = 0

    def feature(self, smiles: str) -> tuple[str, np.ndarray] | None:
        parsed = parse_molecule(smiles)
        if parsed is None:
            return None
        canonical, molecule = parsed
        if canonical not in self.feature_cache:
            self.feature_cache[canonical] = morgan_count_fingerprint(molecule)
        return canonical, self.feature_cache[canonical]

    def add_observations(self, observations: Iterable[dict[str, Any]]) -> None:
        for item in observations:
            raw = item.get("canonical_smiles", item.get("smiles", ""))
            parsed = self.feature(str(raw))
            if parsed is None:
                continue
            canonical, _ = parsed
            score = float(item["score"])
            if canonical in self.observed or not math.isfinite(score):
                continue
            self.observed.add(canonical)
            self.attempted.add(canonical)
            self.history_smiles.append(canonical)
            self.history_scores.append(score)

    def refit_potential(self) -> None:
        if len(self.history_scores) < 2:
            raise RuntimeError("fewer than two task-local observations were supplied")
        targets = np.asarray(self.history_scores, dtype=np.float64)
        if bool(np.all(targets == targets[0])):
            self.potential = ZeroPotential("tied-targets")
            self.potential_mode = "zero-tied"
            diagnostic(
                f"tanimoto_gp labels={len(targets)} potential=zero reason=tied"
            )
            return
        training_features = np.stack(
            [self.feature_cache[smiles] for smiles in self.history_smiles]
        )
        try:
            fitted = TanimotoGP.fit(training_features, targets, self.device)
        except Exception as exc:
            self.potential = ZeroPotential("failed-gp-cold-start")
            self.potential_mode = "zero-failed"
            diagnostic(
                f"tanimoto_gp labels={len(targets)} potential=zero "
                f"reason=fit-failed error={type(exc).__name__}"
            )
            return
        self.potential = fitted
        self.potential_mode = "candidate-local-loo-conformal-logpi"
        diagnostic(
            f"tanimoto_gp labels={len(targets)} noise={fitted.noise:.4f} "
            f"incumbent={float(targets.max()):.6f} "
            f"potential={self.potential_mode} "
            f"loo_residuals={len(fitted.loo_absolute_residuals)} "
            f"global_conformal_scale={fitted.global_conformal_scale:.6f}"
        )

    def decode_latents(
        self,
        latents: Tensor,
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
            ),
            DECODER_TEMPERATURE,
        )
        smiles_output: list[str | None] = []
        feature_output: list[np.ndarray | None] = []
        for row in token_rows:
            selfies_string = "".join(self.vocab[index] for index in row)
            try:
                smiles = sf.decoder(selfies_string)
            except Exception:
                smiles = ""
            parsed = self.feature(smiles)
            if parsed is None:
                smiles_output.append(None)
                feature_output.append(None)
                continue
            canonical, features = parsed
            smiles_output.append(canonical)
            feature_output.append(features)
        return smiles_output, feature_output

    def decode_with_potential(
        self,
        latents: Tensor,
    ) -> tuple[list[str | None], list[np.ndarray | None], np.ndarray]:
        if self.potential is None:
            raise RuntimeError("the task-local potential has not been fitted")
        smiles, features = self.decode_latents(latents)
        phi = np.full(len(smiles), -np.inf, dtype=np.float64)
        valid_indices = [
            index
            for index, (candidate, fingerprint) in enumerate(zip(smiles, features))
            if candidate is not None and fingerprint is not None
        ]
        if valid_indices:
            matrix = np.stack([features[index] for index in valid_indices])
            values = self.potential.values(matrix)
            phi[np.asarray(valid_indices, dtype=np.int64)] = values
        return smiles, features, phi

    def initialize_chains(self) -> None:
        if self.potential is None:
            raise RuntimeError("cannot initialize chains before fitting the potential")
        states: list[ChainState | None] = [None] * CHAIN_COUNT
        for _ in range(INITIALIZATION_ATTEMPTS):
            missing = [index for index, state in enumerate(states) if state is None]
            if not missing:
                break
            latents = torch.randn(
                (len(missing), LATENT_DIM),
                dtype=torch.float32,
                device=self.device,
            )
            smiles, features, phi = self.decode_with_potential(latents)
            for local_index, chain_index in enumerate(missing):
                candidate = smiles[local_index]
                fingerprint = features[local_index]
                if candidate is None or fingerprint is None:
                    continue
                states[chain_index] = ChainState(
                    latent=latents[local_index].detach().clone(),
                    smiles=candidate,
                    features=fingerprint,
                    phi=float(phi[local_index]),
                )
        if any(state is None for state in states):
            raise RuntimeError("SELFIES-VAE could not initialize ten valid chains")
        self.chains = [state for state in states if state is not None]
        if len(self.chains) != CHAIN_COUNT:
            raise RuntimeError("persistent-chain initialization has the wrong size")
        diagnostic(
            f"chains_initialized count={len(self.chains)} "
            f"unique={len({state.smiles for state in self.chains})}"
        )

    def refresh_chain_potentials(self) -> None:
        if self.potential is None:
            raise RuntimeError("cannot refresh chains without a potential")
        if not self.chains:
            return
        matrix = np.stack([state.features for state in self.chains])
        values = self.potential.values(matrix)
        for state, value in zip(self.chains, values):
            state.phi = float(value)

    def choose_trial(self, log_weights: np.ndarray) -> tuple[int, float] | None:
        finite = np.isfinite(log_weights)
        if not bool(finite.any()):
            return None
        normalization = float(logsumexp(log_weights))
        probabilities = np.exp(log_weights - normalization)
        probabilities = probabilities / probabilities.sum()
        choice = int(self.rng.choice(len(log_weights), p=probabilities))
        return choice, normalization

    def capture_trace(
        self,
        pool: dict[str, TraceCandidate],
        smiles: Sequence[str | None],
        features: Sequence[np.ndarray | None],
        phi: np.ndarray,
    ) -> None:
        """Deduplicate valid trace decodes without changing MTM multiplicity."""

        for candidate, fingerprint, value in zip(smiles, features, phi):
            if candidate is None or fingerprint is None:
                continue
            score = float(value)
            if not math.isfinite(score):
                continue
            if candidate in self.observed or candidate in self.attempted:
                continue
            previous = pool.get(candidate)
            if previous is None or score > previous.phi:
                pool[candidate] = TraceCandidate(
                    smiles=candidate,
                    features=fingerprint,
                    phi=score,
                )

    def mtm_step(
        self,
        chain_indices: Sequence[int],
        beta: float,
        trace_pool: dict[str, TraceCandidate],
    ) -> tuple[dict[int, str], TransitionStats]:
        """Advance exact K=4 MTM transitions and retain their decoded trace."""

        if len(chain_indices) == 0:
            return {}, TransitionStats()
        if not 0.0 < beta <= 1.0:
            raise ValueError("pCN beta must lie in (0, 1]")
        indices = [int(index) for index in chain_indices]
        current_latents = torch.stack(
            [self.chains[index].latent for index in indices]
        )
        current_phi = np.asarray(
            [self.chains[index].phi for index in indices],
            dtype=np.float64,
        )
        contraction = math.sqrt(max(0.0, 1.0 - beta * beta))
        forward_latents = (
            contraction * current_latents[:, None, :]
            + beta
            * torch.randn(
                (len(indices), MULTIPLE_TRIES, LATENT_DIM),
                dtype=current_latents.dtype,
                device=self.device,
            )
        )
        flat_forward = forward_latents.reshape(-1, LATENT_DIM)
        forward_smiles, forward_features, flat_forward_phi = (
            self.decode_with_potential(flat_forward)
        )
        self.capture_trace(
            trace_pool,
            forward_smiles,
            forward_features,
            flat_forward_phi,
        )
        forward_phi = flat_forward_phi.reshape(len(indices), MULTIPLE_TRIES)
        forward_weights = 0.5 * (forward_phi - current_phi[:, None])

        stats = TransitionStats(
            forward_valid=int(np.isfinite(forward_phi).sum())
        )
        selected_rows: list[int] = []
        selected_columns: list[int] = []
        forward_lse: list[float] = []
        for row in range(len(indices)):
            selection = self.choose_trial(forward_weights[row])
            if selection is None:
                stats.all_invalid += 1
                continue
            column, normalization = selection
            selected_rows.append(row)
            selected_columns.append(column)
            forward_lse.append(normalization)
        stats.selected = len(selected_rows)
        if not selected_rows:
            return {}, stats

        selected_latents = torch.stack(
            [
                forward_latents[row, column]
                for row, column in zip(selected_rows, selected_columns)
            ]
        )
        selected_phi = np.asarray(
            [
                forward_phi[row, column]
                for row, column in zip(selected_rows, selected_columns)
            ],
            dtype=np.float64,
        )
        reverse_latents = (
            contraction * selected_latents[:, None, :]
            + beta
            * torch.randn(
                (len(selected_rows), MULTIPLE_TRIES - 1, LATENT_DIM),
                dtype=selected_latents.dtype,
                device=self.device,
            )
        )
        reverse_smiles, reverse_features, flat_reverse_phi = (
            self.decode_with_potential(
                reverse_latents.reshape(-1, LATENT_DIM)
            )
        )
        self.capture_trace(
            trace_pool,
            reverse_smiles,
            reverse_features,
            flat_reverse_phi,
        )
        reverse_phi = flat_reverse_phi.reshape(
            len(selected_rows), MULTIPLE_TRIES - 1
        )
        stats.reverse_valid = int(np.isfinite(reverse_phi).sum())

        accepted_states: dict[int, str] = {}
        for active_index, (row, column) in enumerate(
            zip(selected_rows, selected_columns)
        ):
            # The three independently decoded reverse references retain every
            # occurrence.  Appending x as the fourth element likewise retains
            # multiplicity if a reference decodes to the same canonical state.
            reverse_weights = np.empty(MULTIPLE_TRIES, dtype=np.float64)
            reverse_weights[:-1] = 0.5 * (
                reverse_phi[active_index] - selected_phi[active_index]
            )
            reverse_weights[-1] = 0.5 * (
                current_phi[row] - selected_phi[active_index]
            )
            reverse_lse = float(logsumexp(reverse_weights))
            log_alpha = min(0.0, forward_lse[active_index] - reverse_lse)
            log_uniform = math.log(
                max(float(self.rng.random()), np.finfo(np.float64).tiny)
            )
            if log_uniform >= log_alpha:
                continue

            flat_index = row * MULTIPLE_TRIES + column
            candidate = forward_smiles[flat_index]
            fingerprint = forward_features[flat_index]
            if candidate is None or fingerprint is None:
                raise RuntimeError("an invalid selected MTM state was accepted")
            chain_index = indices[row]
            self.chains[chain_index] = ChainState(
                latent=selected_latents[active_index].detach().clone(),
                smiles=candidate,
                features=fingerprint,
                phi=float(selected_phi[active_index]),
            )
            accepted_states[chain_index] = candidate
            stats.accepted += 1
        return accepted_states, stats

    def merge_reserve(
        self,
        pool: dict[str, TraceCandidate],
    ) -> set[str]:
        """Rescore bounded de novo reserves under the latest GP before use."""

        if self.potential is None:
            raise RuntimeError("cannot rescore reserves without a potential")
        candidates = [
            smiles
            for smiles in self.trace_reserve
            if smiles not in self.observed
            and smiles not in self.attempted
            and smiles not in pool
        ]
        if not candidates:
            return set()
        matrix = np.stack([self.feature_cache[smiles] for smiles in candidates])
        values = self.potential.values(matrix)
        before = set(pool)
        self.capture_trace(
            pool,
            candidates,
            [self.feature_cache[smiles] for smiles in candidates],
            values,
        )
        return set(pool).difference(before)

    def direct_de_novo_fallback(
        self,
        pool: dict[str, TraceCandidate],
    ) -> tuple[int, int, set[str]]:
        """Bounded prior decoding used only if MTM traces and reserves are short."""

        draws = 0
        valid = 0
        before = set(pool)
        for _ in range(DIRECT_FALLBACK_ROUNDS):
            if len(pool) >= PROPOSAL_BATCH_SIZE:
                break
            latents = torch.randn(
                (DIRECT_FALLBACK_BATCH_SIZE, LATENT_DIM),
                dtype=torch.float32,
                device=self.device,
            )
            smiles, features, phi = self.decode_with_potential(latents)
            draws += len(smiles)
            valid += sum(
                candidate is not None and fingerprint is not None
                for candidate, fingerprint in zip(smiles, features)
            )
            self.capture_trace(pool, smiles, features, phi)
        return draws, valid, set(pool).difference(before)

    def select_quality_diverse(
        self,
        pool: dict[str, TraceCandidate],
        count: int,
    ) -> list[str]:
        """Select by LogPI first, then repel sequentially within its frontier."""

        if len(pool) < count:
            raise RuntimeError("too few unseen trace molecules for acquisition")
        candidates = sorted(
            pool.values(),
            key=lambda candidate: candidate.phi,
            reverse=True,
        )
        fingerprints = np.stack(
            [candidate.features for candidate in candidates]
        )
        norms = np.einsum("ij,ij->i", fingerprints, fingerprints)
        phi = np.asarray(
            [candidate.phi for candidate in candidates],
            dtype=np.float64,
        )
        available = np.ones(len(candidates), dtype=bool)
        max_similarity = np.zeros(len(candidates), dtype=np.float64)
        selected: list[int] = []
        # ``phi`` is LogPI, so this frontier retains candidates whose PI is at
        # least half of the best remaining candidate before applying repulsion.
        log_competitive_ratio = math.log(COMPETITIVE_PI_RATIO)

        for _ in range(count):
            ordered = np.flatnonzero(available)
            remaining_needed = count - len(selected)
            best_phi = float(phi[ordered[0]])
            competitive = ordered[
                phi[ordered] >= best_phi + log_competitive_ratio
            ]
            if len(competitive) < remaining_needed:
                competitive = ordered[:remaining_needed]

            if not selected:
                chosen = int(competitive[0])
            else:
                frontier_similarity = max_similarity[competitive]
                least_similarity = float(frontier_similarity.min())
                tied = competitive[
                    frontier_similarity <= least_similarity + 1.0e-12
                ]
                # ``competitive`` inherits the descending LogPI order, so the
                # stable first tie is always the highest-quality molecule.
                chosen = int(tied[0])

            selected.append(chosen)
            available[chosen] = False
            intersections = fingerprints @ fingerprints[chosen]
            unions = (
                norms + norms[chosen] - intersections
            ).clip(min=1.0e-12)
            similarities = intersections / unions
            max_similarity = np.maximum(max_similarity, similarities)

        return [candidates[index].smiles for index in selected]

    def update_trace_reserve(
        self,
        pool: dict[str, TraceCandidate],
    ) -> None:
        """Keep a bounded chain-agnostic reserve, always rescored when ranked."""

        if self.potential is None:
            raise RuntimeError("cannot update reserves without a potential")
        candidates = list(
            dict.fromkeys(
                self.trace_reserve + list(pool)
            )
        )
        candidates = [
            smiles
            for smiles in candidates
            if smiles not in self.observed and smiles not in self.attempted
        ]
        if not candidates:
            self.trace_reserve = []
            return
        matrix = np.stack([self.feature_cache[smiles] for smiles in candidates])
        values = self.potential.values(matrix)
        ranking = np.argsort(-values, kind="stable")
        self.trace_reserve = [
            candidates[int(index)]
            for index in ranking[:TRACE_RESERVE_LIMIT]
        ]

    def emit_generation_stats(
        self,
        batch_stats: dict[str, int | float | str],
    ) -> None:
        cumulative_keys = (
            "main_forward_valid",
            "main_reverse_valid",
            "main_all_invalid",
            "main_selected",
            "main_accepted",
            "main_trace_unique",
            "fallback_steps",
            "fallback_forward_valid",
            "fallback_reverse_valid",
            "fallback_all_invalid",
            "fallback_selected",
            "fallback_accepted",
            "current_trace_unique",
            "reserve_added",
            "direct_draws",
            "direct_valid",
            "selection_pool_unique",
            "reserve_selected",
            "direct_selected",
            "conformal_query_count",
            "conformal_local_query_count",
            "conformal_global_fallback_count",
            "emitted",
        )
        self.generation_totals["batches"] += 1
        for key in cumulative_keys:
            self.generation_totals[key] += int(batch_stats[key])
        payload = dict(batch_stats)
        payload["event"] = "generation_stats"
        payload["batch"] = self.batch_index
        payload["generation_stats_cumulative"] = dict(
            self.generation_totals
        )
        diagnostic(json.dumps(payload, sort_keys=True, separators=(",", ":")))

    def suggest(self) -> list[str]:
        if self.potential is None:
            raise RuntimeError("suggest called before the task-local GP refit")
        if not self.chains:
            self.initialize_chains()
        self.refresh_chain_potentials()

        trace_pool: dict[str, TraceCandidate] = {}
        main_stats = TransitionStats()
        for _ in range(MAIN_TRANSITIONS):
            _, step_stats = self.mtm_step(
                range(CHAIN_COUNT),
                PCN_BETA,
                trace_pool,
            )
            main_stats.add(step_stats)
        main_trace_unique = len(trace_pool)

        fill_stats = TransitionStats()
        fill_steps = 0
        for _ in range(FILL_TRANSITIONS):
            if len(trace_pool) >= PROPOSAL_BATCH_SIZE:
                break
            _, step_stats = self.mtm_step(
                range(CHAIN_COUNT),
                FILL_BETA,
                trace_pool,
            )
            fill_stats.add(step_stats)
            fill_steps += 1

        current_trace_unique = len(trace_pool)
        reserve_added: set[str] = set()
        if len(trace_pool) < PROPOSAL_BATCH_SIZE:
            reserve_added = self.merge_reserve(trace_pool)
        direct_draws = 0
        direct_valid = 0
        direct_added: set[str] = set()
        if len(trace_pool) < PROPOSAL_BATCH_SIZE:
            direct_draws, direct_valid, direct_added = (
                self.direct_de_novo_fallback(trace_pool)
            )
        if len(trace_pool) < PROPOSAL_BATCH_SIZE:
            raise RuntimeError(
                "bounded de novo generation could not fill ten unique proposals"
            )
        suggestions = self.select_quality_diverse(
            trace_pool,
            PROPOSAL_BATCH_SIZE,
        )
        if len(suggestions) != PROPOSAL_BATCH_SIZE:
            raise RuntimeError("suggestion batch is not exactly ten molecules")
        if len(set(suggestions)) != PROPOSAL_BATCH_SIZE:
            raise RuntimeError("suggestion batch contains a local duplicate")
        if any(candidate in self.attempted for candidate in suggestions):
            raise RuntimeError("suggestion batch contains an attempted molecule")
        self.attempted.update(suggestions)
        self.update_trace_reserve(trace_pool)

        selected_phi = np.asarray(
            [trace_pool[smiles].phi for smiles in suggestions],
            dtype=np.float64,
        )
        if isinstance(self.potential, TanimotoGP):
            calibration_stats = self.potential.calibration_summary()
        else:
            calibration_stats = {
                "conformal_mode": self.potential_mode,
                "conformal_loo_residuals": 0,
                "conformal_quantile_level": 0.0,
                "conformal_global_scale": 1.0,
                "conformal_query_count": 0,
                "conformal_local_query_count": 0,
                "conformal_global_fallback_count": 0,
                "conformal_scale_min": 1.0,
                "conformal_scale_max": 1.0,
                "conformal_scale_mean": 1.0,
            }
        if direct_added:
            generation_path = "mtm_trace_direct_fallback"
        elif reserve_added:
            generation_path = "mtm_trace_reserve_fallback"
        elif fill_steps:
            generation_path = "extended_mtm_trace"
        else:
            generation_path = "mtm_trace_quality_diverse"
        batch_stats: dict[str, int | float | str] = {
            "path": generation_path,
            "main_forward_valid": main_stats.forward_valid,
            "main_reverse_valid": main_stats.reverse_valid,
            "main_all_invalid": main_stats.all_invalid,
            "main_selected": main_stats.selected,
            "main_accepted": main_stats.accepted,
            "main_trace_unique": main_trace_unique,
            "fallback_steps": fill_steps,
            "fallback_forward_valid": fill_stats.forward_valid,
            "fallback_reverse_valid": fill_stats.reverse_valid,
            "fallback_all_invalid": fill_stats.all_invalid,
            "fallback_selected": fill_stats.selected,
            "fallback_accepted": fill_stats.accepted,
            "current_trace_unique": current_trace_unique,
            "reserve_added": len(reserve_added),
            "direct_draws": direct_draws,
            "direct_valid": direct_valid,
            "selection_pool_unique": len(trace_pool),
            "reserve_selected": sum(
                smiles in reserve_added for smiles in suggestions
            ),
            "direct_selected": sum(
                smiles in direct_added for smiles in suggestions
            ),
            "selected_logpi_max": float(selected_phi.max()),
            "selected_logpi_min": float(selected_phi.min()),
            "emitted": len(suggestions),
        }
        batch_stats.update(calibration_stats)

        diagnostic(
            f"multiple_try_pcn batch={self.batch_index} "
            f"labels={len(self.history_scores)} potential={self.potential_mode} "
            f"main_steps={MAIN_TRANSITIONS} K={MULTIPLE_TRIES} beta={PCN_BETA:.2f} "
            f"main_accept={main_stats.accepted}/{main_stats.selected} "
            f"main_forward_valid={main_stats.forward_valid} "
            f"main_reverse_valid={main_stats.reverse_valid} "
            f"main_all_invalid={main_stats.all_invalid} "
            f"trace_unique={main_trace_unique} "
            f"fill_steps={fill_steps}/{FILL_TRANSITIONS} "
            f"fill_accept={fill_stats.accepted}/{fill_stats.selected} "
            f"selection_pool={len(trace_pool)}"
        )
        self.emit_generation_stats(batch_stats)
        self.batch_index += 1
        return suggestions


def read_message() -> dict[str, Any] | None:
    line = sys.stdin.readline()
    if line == "":
        return None
    payload = json.loads(line)
    if not isinstance(payload, dict):
        raise RuntimeError("protocol message must be a JSON object")
    return payload


def send_suggestions(smiles: Sequence[str]) -> None:
    sys.stdout.write(
        json.dumps(
            {"type": "suggest", "smiles": list(smiles)},
            separators=(",", ":"),
        )
        + "\n"
    )
    sys.stdout.flush()


def run_mode(artifact_dir: Path, device_name: str) -> None:
    initial = read_message()
    if initial is None or initial.get("type") != "init":
        raise RuntimeError("run mode expected an init message")
    if int(initial.get("protocol_version", -1)) != 1:
        raise RuntimeError("unsupported protocol version")
    seed = int(initial["seed"])
    seed_all(seed)
    device = cuda_device(device_name)
    optimizer = MultipleTryCowboys(artifact_dir, device, seed)
    optimizer.add_observations(initial.get("initial_observations", []))
    optimizer.refit_potential()

    if int(initial.get("budget_remaining", 0)) > 0:
        send_suggestions(optimizer.suggest())

    while True:
        message = read_message()
        if message is None:
            raise RuntimeError("protocol input ended before stop")
        message_type = message.get("type")
        if message_type == "stop":
            return
        if message_type != "observe":
            raise RuntimeError("run mode expected observe or stop")
        optimizer.add_observations(message.get("accepted", []))
        optimizer.refit_potential()
        if int(message.get("budget_remaining", 0)) > 0:
            send_suggestions(optimizer.suggest())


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
