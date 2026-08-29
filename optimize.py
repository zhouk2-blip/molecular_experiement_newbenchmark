#!/usr/bin/env python3
"""COWBOYS SELFIES-VAE pCN optimization with LOO-gated power warps."""

from __future__ import annotations

import argparse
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
EMBEDDING_DIM = 128
HIDDEN_DIM = 256
PREP_RESERVOIR_SIZE = 180_000
PREP_TRAIN_SIZE = 150_000
PREP_EPOCHS = 3
PREP_BATCH_SIZE = 512

FINGERPRINT_SIZE = 2048
MIN_WARP_OBSERVATIONS = 16
N_CHAINS = 24
MIN_PCN_STEPS = 42
MAX_PCN_STEPS = 108
TARGET_POOL_SIZE = 160
INVALID_LOG_POTENTIAL = -1e300


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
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
    if not 3 <= heavy_atoms <= 72:
        return None
    if abs(Chem.GetFormalCharge(molecule)) > 2:
        return None
    canonical = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
    return canonical, molecule


class MorganCountFingerprinter:
    """Cached radius-two Morgan-count features for the exact Tanimoto GP."""

    def __init__(self, size: int = FINGERPRINT_SIZE) -> None:
        self.size = int(size)
        self.generator = rdFingerprintGenerator.GetMorganGenerator(
            radius=2,
            fpSize=self.size,
            includeChirality=True,
        )
        # Counts are integral at this size, so float32 storage is exact while
        # the GP still promotes each fitted/query matrix to float64 on CUDA.
        self.cache: dict[str, np.ndarray] = {}

    def one(
        self, smiles: str, molecule: Chem.Mol | None = None
    ) -> np.ndarray:
        cached = self.cache.get(smiles)
        if cached is not None:
            return cached
        if molecule is None:
            molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            raise ValueError("cannot fingerprint an invalid molecule")
        fingerprint = self.generator.GetCountFingerprintAsNumPy(molecule).astype(
            np.float32, copy=False
        )
        self.cache[smiles] = fingerprint
        return fingerprint

    def batch(self, smiles: Sequence[str]) -> np.ndarray:
        return np.stack([self.one(item) for item in smiles])


def tanimoto_kernel(first: Tensor, second: Tensor) -> Tensor:
    """Generalized Tanimoto kernel for nonnegative count fingerprints."""

    intersection = first @ second.transpose(0, 1)
    first_norm = first.square().sum(dim=1, keepdim=True)
    second_norm = second.square().sum(dim=1, keepdim=True).transpose(0, 1)
    denominator = (first_norm + second_norm - intersection).clamp_min(1e-12)
    return intersection / denominator


class OutcomeWarp:
    """Monotone identity, Yeo-Johnson, or Box-Cox outcome map."""

    def __init__(self, kind: str, power: float = 1.0) -> None:
        if kind not in {"identity", "yeo-johnson", "box-cox"}:
            raise ValueError(f"unknown outcome warp {kind}")
        self.kind = kind
        self.power = float(power)

    def transform(self, values: np.ndarray) -> np.ndarray:
        y = np.asarray(values, dtype=np.float64)
        if self.kind == "identity":
            return y.copy()

        power = self.power
        transformed = np.empty_like(y)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            if self.kind == "box-cox":
                if np.any(y <= 0.0):
                    return np.full_like(y, np.nan)
                if abs(power) < 1e-7:
                    transformed[:] = np.log(y)
                else:
                    transformed[:] = np.expm1(power * np.log(y)) / power
                return transformed

            nonnegative = y >= 0.0
            if abs(power) < 1e-7:
                transformed[nonnegative] = np.log1p(y[nonnegative])
            else:
                transformed[nonnegative] = (
                    np.expm1(power * np.log1p(y[nonnegative])) / power
                )
            negative = ~nonnegative
            complement = 2.0 - power
            if abs(complement) < 1e-7:
                transformed[negative] = -np.log1p(-y[negative])
            else:
                transformed[negative] = -(
                    np.expm1(complement * np.log1p(-y[negative]))
                    / complement
                )
        return transformed

    def inverse(self, values: np.ndarray) -> np.ndarray:
        transformed = np.asarray(values, dtype=np.float64)
        if self.kind == "identity":
            return transformed.copy()

        power = self.power
        output = np.empty_like(transformed)
        with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
            if self.kind == "box-cox":
                if abs(power) < 1e-7:
                    output[:] = np.exp(transformed)
                else:
                    base = 1.0 + power * transformed
                    output[:] = np.power(base, 1.0 / power)
                return output

            nonnegative = transformed >= 0.0
            if abs(power) < 1e-7:
                output[nonnegative] = np.expm1(transformed[nonnegative])
            else:
                base = 1.0 + power * transformed[nonnegative]
                output[nonnegative] = np.power(base, 1.0 / power) - 1.0
            negative = ~nonnegative
            complement = 2.0 - power
            if abs(complement) < 1e-7:
                output[negative] = 1.0 - np.exp(-transformed[negative])
            else:
                base = 1.0 - complement * transformed[negative]
                output[negative] = 1.0 - np.power(
                    base, 1.0 / complement
                )
        return output

    def log_abs_jacobian(self, values: np.ndarray) -> np.ndarray:
        y = np.asarray(values, dtype=np.float64)
        if self.kind == "identity":
            return np.zeros_like(y)
        if self.kind == "box-cox":
            if np.any(y <= 0.0):
                return np.full_like(y, np.nan)
            return (self.power - 1.0) * np.log(y)
        output = np.empty_like(y)
        nonnegative = y >= 0.0
        output[nonnegative] = (self.power - 1.0) * np.log1p(y[nonnegative])
        output[~nonnegative] = (1.0 - self.power) * np.log1p(-y[~nonnegative])
        return output

    def well_conditioned(self, values: np.ndarray) -> bool:
        transformed = self.transform(values)
        log_jacobian = self.log_abs_jacobian(values)
        if not np.all(np.isfinite(transformed)):
            return False
        if not np.all(np.isfinite(log_jacobian)):
            return False
        if float(np.max(np.abs(log_jacobian), initial=0.0)) > 60.0:
            return False
        spread = float(np.ptp(transformed))
        if not 1e-10 < spread < 1e6:
            return False
        reconstructed = self.inverse(transformed)
        return bool(
            np.all(np.isfinite(reconstructed))
            and np.allclose(reconstructed, values, rtol=2e-7, atol=2e-9)
        )

    @property
    def label(self) -> str:
        if self.kind == "identity":
            return "identity"
        return f"{self.kind}(lambda={self.power:.4f})"


def fit_profile_power_warp(
    kind: str, outcomes: np.ndarray
) -> OutcomeWarp | None:
    """Fit one guarded power parameter by transformed Gaussian likelihood."""

    y = np.asarray(outcomes, dtype=np.float64)
    if kind == "box-cox" and not bool(np.all(y > 0.0)):
        return None

    def profile_score(power: float) -> float:
        warp = OutcomeWarp(kind, power)
        if not warp.well_conditioned(y):
            return -math.inf
        transformed = warp.transform(y)
        variance = float(np.mean(np.square(transformed - transformed.mean())))
        if not math.isfinite(variance) or variance <= 1e-12:
            return -math.inf
        jacobian = float(warp.log_abs_jacobian(y).sum())
        return -0.5 * len(y) * math.log(variance) + jacobian

    powers = np.linspace(-2.0, 2.0, 33)
    scores = np.asarray([profile_score(float(power)) for power in powers])
    if not np.isfinite(scores).any():
        return None
    best_power = float(powers[int(np.nanargmax(scores))])
    best_score = float(np.nanmax(scores))
    for radius in (0.25, 0.05, 0.01):
        lower = max(-2.0, best_power - radius)
        upper = min(2.0, best_power + radius)
        local_powers = np.linspace(lower, upper, 21)
        for power in local_powers:
            score = profile_score(float(power))
            if score > best_score:
                best_score = score
                best_power = float(power)
    result = OutcomeWarp(kind, best_power)
    return result if result.well_conditioned(y) else None


class ExactWarpedTanimotoGP:
    """Exact GP fit in one fixed, invertible outcome coordinate system."""

    NOISE_LEVELS = (0.025, 0.05, 0.10, 0.20)

    def __init__(
        self,
        train_x: Tensor,
        raw_outcomes: np.ndarray,
        warp: OutcomeWarp,
    ) -> None:
        self.train_x = train_x
        self.warp = warp
        transformed = warp.transform(raw_outcomes)
        if not np.all(np.isfinite(transformed)):
            raise ValueError("outcome transform is non-finite")
        self.outcome_mean = float(np.mean(transformed))
        self.outcome_scale = max(float(np.std(transformed)), 1e-6)
        normalized_numpy = (
            transformed - self.outcome_mean
        ) / self.outcome_scale
        normalized = torch.as_tensor(
            normalized_numpy,
            dtype=torch.float64,
            device=train_x.device,
        )
        kernel = tanimoto_kernel(train_x, train_x)
        identity = torch.eye(
            len(train_x), dtype=torch.float64, device=train_x.device
        )

        best_nll = math.inf
        best_factor: Tensor | None = None
        best_alpha: Tensor | None = None
        best_noise = 0.10
        for noise in self.NOISE_LEVELS:
            jitter = 1e-9
            factor: Tensor | None = None
            for _ in range(7):
                candidate, info = torch.linalg.cholesky_ex(
                    kernel + (noise * noise + jitter) * identity
                )
                if int(info.max()) == 0:
                    factor = candidate
                    break
                jitter *= 10.0
            if factor is None:
                continue
            diagonal = torch.diagonal(factor)
            diagonal_ratio = float(
                (diagonal.max() / diagonal.min().clamp_min(1e-15)).detach()
            )
            if not math.isfinite(diagonal_ratio) or diagonal_ratio > 1e7:
                continue
            alpha = torch.cholesky_solve(normalized[:, None], factor)[:, 0]
            nll = float(
                (
                    0.5 * torch.dot(normalized, alpha)
                    + torch.log(diagonal).sum()
                    + 0.5 * len(train_x) * math.log(2.0 * math.pi)
                ).detach()
            )
            if math.isfinite(nll) and nll < best_nll:
                best_nll = nll
                best_factor = factor
                best_alpha = alpha
                best_noise = noise
        if best_factor is None or best_alpha is None:
            raise RuntimeError("could not obtain a well-conditioned exact GP fit")

        self.factor = best_factor
        self.alpha = best_alpha
        self.noise = float(best_noise)

        precision = torch.cholesky_inverse(self.factor)
        precision_diagonal = torch.diagonal(precision).clamp_min(1e-15)
        loo_variance_standard = precision_diagonal.reciprocal()
        loo_residual_standard = self.alpha / precision_diagonal
        loo_variance_warped = (
            self.outcome_scale * self.outcome_scale * loo_variance_standard
        ).clamp_min(1e-18)
        loo_residual_warped = self.outcome_scale * loo_residual_standard
        loo_log_density = -0.5 * (
            torch.log(2.0 * math.pi * loo_variance_warped)
            + loo_residual_warped.square() / loo_variance_warped
        )
        jacobian = torch.as_tensor(
            warp.log_abs_jacobian(raw_outcomes),
            dtype=torch.float64,
            device=train_x.device,
        )
        self.loo_log_density = float((loo_log_density + jacobian).sum().detach())
        if not math.isfinite(self.loo_log_density):
            raise RuntimeError("non-finite analytic LOO predictive density")

        self.gate_gain = 0.0
        self.gate_penalty = 0.0
        self.fallback_reason = ""

    def standardized_outcome(self, raw_value: float) -> float:
        transformed = float(
            self.warp.transform(np.asarray([raw_value], dtype=np.float64))[0]
        )
        return (transformed - self.outcome_mean) / self.outcome_scale

    def predict_standardized(self, query: Tensor) -> tuple[Tensor, Tensor]:
        cross = tanimoto_kernel(query, self.train_x)
        mean = cross @ self.alpha
        solved = torch.linalg.solve_triangular(
            self.factor, cross.transpose(0, 1), upper=False
        )
        latent_variance = (
            1.0 - solved.square().sum(dim=0)
        ).clamp_min(1e-10)
        return mean, latent_variance


def fit_warp_gated_gp(
    train_x: Tensor, outcomes: np.ndarray
) -> ExactWarpedTanimotoGP:
    """Choose a warp only through penalized, Jacobian-corrected analytic LOO."""

    y = np.asarray(outcomes, dtype=np.float64)
    identity = ExactWarpedTanimotoGP(
        train_x, y, OutcomeWarp("identity")
    )
    identity.gate_penalty = 0.5 * math.log(len(y))

    unique_count = int(np.unique(np.round(y, decimals=10)).size)
    if len(y) < MIN_WARP_OBSERVATIONS:
        identity.fallback_reason = "sparse-feedback"
        return identity
    if unique_count < 4 or float(np.ptp(y)) <= 1e-7:
        identity.fallback_reason = "tied-feedback"
        return identity

    alternatives: list[ExactWarpedTanimotoGP] = []
    for kind in ("yeo-johnson", "box-cox"):
        fitted_warp = fit_profile_power_warp(kind, y)
        if fitted_warp is None:
            continue
        try:
            alternatives.append(
                ExactWarpedTanimotoGP(train_x, y, fitted_warp)
            )
        except (RuntimeError, ValueError):
            continue
    if not alternatives:
        identity.fallback_reason = "ill-conditioned-power-fits"
        return identity

    best = max(alternatives, key=lambda model: model.loo_log_density)
    penalty = 0.5 * math.log(len(y))
    gain = best.loo_log_density - identity.loo_log_density
    if not math.isfinite(gain) or gain <= penalty:
        identity.gate_gain = float(gain) if math.isfinite(gain) else 0.0
        identity.gate_penalty = penalty
        identity.fallback_reason = "loo-gate"
        return identity
    best.gate_gain = gain
    best.gate_penalty = penalty
    return best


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


class WarpedCowboys:
    """Independent task-local COWBOYS loop over the frozen SELFIES prior."""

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
        self.fingerprinter = MorganCountFingerprinter()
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
            score = float(observation["score"])
            if not math.isfinite(score):
                raise ValueError("an initial score is non-finite")
            self.smiles.append(canonical)
            self.scores.append(score)
            self.seen.add(canonical)
            self.fingerprinter.one(canonical, molecule)
        if len(self.smiles) != 10:
            raise ValueError("exactly ten initial observations are required")

        self.gp: ExactWarpedTanimotoGP | None = None
        self.pending_batch: set[str] = set()
        self.batch_number = 0

    def fit_model(self) -> None:
        features = torch.as_tensor(
            self.fingerprinter.batch(self.smiles),
            dtype=torch.float64,
            device=self.device,
        )
        outcomes = np.asarray(self.scores, dtype=np.float64)
        self.gp = fit_warp_gated_gp(features, outcomes)

    def score_candidates(self, candidates: Sequence[str]) -> np.ndarray:
        if not candidates:
            return np.empty(0, dtype=np.float64)
        if self.gp is None:
            raise RuntimeError("the GP has not been fitted")
        features = torch.as_tensor(
            self.fingerprinter.batch(candidates),
            dtype=torch.float64,
            device=self.device,
        )
        mean, latent_variance = self.gp.predict_standardized(features)
        # The incumbent is mapped through the exact same fitted warp and
        # normalization as every training outcome. This is the PI threshold;
        # no rank remapping or mismatched raw-score margin is introduced.
        incumbent = self.gp.standardized_outcome(float(max(self.scores)))
        standardized = (mean - incumbent) / torch.sqrt(latent_variance)
        log_pi = torch.special.log_ndtr(standardized)
        log_pi = torch.nan_to_num(
            log_pi, nan=-1e300, neginf=-1e300, posinf=0.0
        )
        return log_pi.detach().cpu().numpy().astype(np.float64)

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

    def score_chain_states(self, states: Sequence[str | None]) -> np.ndarray:
        unique = sorted({item for item in states if item is not None})
        score_by_smiles: dict[str, float] = {}
        if unique:
            scores = self.score_candidates(unique)
            score_by_smiles = dict(zip(unique, scores.tolist()))
        return np.asarray(
            [
                score_by_smiles.get(item, INVALID_LOG_POTENTIAL)
                for item in states
            ],
            dtype=np.float64,
        )

    def add_pool_items(
        self,
        pool: dict[str, float],
        molecules: Sequence[str | None],
        potentials: np.ndarray,
    ) -> None:
        for molecule, potential in zip(molecules, potentials):
            if molecule is None or molecule in self.seen:
                continue
            value = float(potential)
            if not math.isfinite(value):
                continue
            pool[molecule] = max(pool.get(molecule, -math.inf), value)

    def pcn_pool(self) -> dict[str, float]:
        ranked = np.argsort(np.asarray(self.scores))[::-1]
        anchors = [
            self.smiles[int(ranked[index % len(ranked)])]
            for index in range(N_CHAINS)
        ]
        latent = encode_smiles_batch(
            self.model, anchors, self.token_to_index, self.device
        )
        # Initial states may be arbitrary; each subsequent proposal is the
        # Gaussian-prior-reversible pCN map. Fixed per-chain step sizes retain
        # the prior-preserving proposal kernel.
        latent = (
            math.sqrt(1.0 - 0.08**2) * latent
            + 0.08 * torch.randn_like(latent)
        )
        current_smiles = self.decode_and_canonicalize(
            latent, stochastic=False
        )
        current_potential = self.score_chain_states(current_smiles)
        betas = torch.linspace(
            0.10,
            0.55,
            N_CHAINS,
            dtype=torch.float32,
            device=self.device,
        )[:, None]
        pool: dict[str, float] = {}
        self.add_pool_items(pool, current_smiles, current_potential)

        for step in range(MAX_PCN_STEPS):
            proposal_latent = (
                torch.sqrt(1.0 - betas.square()) * latent
                + betas * torch.randn_like(latent)
            )
            proposal_smiles = self.decode_and_canonicalize(
                proposal_latent, stochastic=False
            )
            proposal_potential = self.score_chain_states(proposal_smiles)
            log_acceptance = np.minimum(
                proposal_potential - current_potential, 0.0
            )
            random_logs = np.log(
                np.random.random(N_CHAINS).clip(1e-300, 1.0)
            )
            accepted_numpy = random_logs < log_acceptance
            accepted = torch.as_tensor(
                accepted_numpy, dtype=torch.bool, device=self.device
            )
            latent = torch.where(accepted[:, None], proposal_latent, latent)
            for chain, is_accepted in enumerate(accepted_numpy):
                if is_accepted:
                    current_smiles[chain] = proposal_smiles[chain]
                    current_potential[chain] = proposal_potential[chain]
            self.add_pool_items(pool, current_smiles, current_potential)

            # Decoder draws are de novo realizations from accepted pCN latent
            # states. They enrich the proposal set but never alter the exact
            # LogPI Metropolis state or acceptance ratio.
            if step % 3 == 2:
                decoded_draws = self.decode_and_canonicalize(
                    latent, stochastic=True
                )
                decoded_potential = self.score_chain_states(decoded_draws)
                self.add_pool_items(pool, decoded_draws, decoded_potential)

            if step + 1 >= MIN_PCN_STEPS and len(pool) >= TARGET_POOL_SIZE:
                break

        # A high-step pCN continuation is a bounded recovery path for a
        # locally repetitive decoder. It remains prior-reversible and uses the
        # same tail-stable LogPI potential.
        recovery_steps = 0
        recovery_beta = 0.85
        while len(pool) < 10 and recovery_steps < 160:
            proposal_latent = (
                math.sqrt(1.0 - recovery_beta**2) * latent
                + recovery_beta * torch.randn_like(latent)
            )
            proposal_smiles = self.decode_and_canonicalize(
                proposal_latent, stochastic=False
            )
            proposal_potential = self.score_chain_states(proposal_smiles)
            log_acceptance = np.minimum(
                proposal_potential - current_potential, 0.0
            )
            accepted_numpy = (
                np.log(np.random.random(N_CHAINS).clip(1e-300, 1.0))
                < log_acceptance
            )
            accepted = torch.as_tensor(
                accepted_numpy, dtype=torch.bool, device=self.device
            )
            latent = torch.where(accepted[:, None], proposal_latent, latent)
            for chain, is_accepted in enumerate(accepted_numpy):
                if is_accepted:
                    current_smiles[chain] = proposal_smiles[chain]
                    current_potential[chain] = proposal_potential[chain]
            self.add_pool_items(pool, current_smiles, current_potential)
            decoded_draws = self.decode_and_canonicalize(
                latent, stochastic=True
            )
            decoded_potential = self.score_chain_states(decoded_draws)
            self.add_pool_items(pool, decoded_draws, decoded_potential)
            recovery_steps += 1

        if len(pool) < 10:
            raise RuntimeError("pCN generation could not produce ten novel molecules")
        return pool

    def suggest(self) -> list[str]:
        # Called only after initialization or observe, so every accepted batch
        # triggers a fresh exact GP and a fresh three-way warp decision.
        self.fit_model()
        if self.gp is None:
            raise RuntimeError("internal GP fit failed")
        pool = self.pcn_pool()
        ordered = sorted(
            pool,
            key=lambda molecule: (pool[molecule], molecule),
            reverse=True,
        )
        batch = ordered[:10]
        if len(batch) != 10 or len(set(batch)) != 10:
            raise RuntimeError("internal batch construction failed")
        if any(item in self.seen for item in batch):
            raise RuntimeError("internal duplicate escaped filtering")

        self.pending_batch = set(batch)
        self.seen.update(batch)
        self.batch_number += 1
        fallback = (
            f" fallback={self.gp.fallback_reason}"
            if self.gp.fallback_reason
            else ""
        )
        log(
            f"batch={self.batch_number} observed={len(self.smiles)} "
            f"pool={len(pool)} warp={self.gp.warp.label} "
            f"loo_gain={self.gp.gate_gain:.3f} "
            f"penalty={self.gp.gate_penalty:.3f}{fallback}"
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
            reported = str(
                record.get("canonical_smiles", record.get("smiles", ""))
            )
            parsed = canonical_molecule(reported)
            if parsed is None:
                raise ValueError("an accepted molecule is invalid")
            canonical, molecule = parsed
            if canonical not in self.pending_batch:
                raise ValueError("an accepted molecule was not in the pending batch")
            score = float(record["score"])
            if not math.isfinite(score):
                raise ValueError("an accepted score is non-finite")
            new_observations.append((canonical, score))
            self.fingerprinter.one(canonical, molecule)

        for canonical, score in new_observations:
            self.smiles.append(canonical)
            self.scores.append(score)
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
    for parameter in model.parameters():
        parameter.requires_grad_(False)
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
    optimizer = WarpedCowboys(model, index_to_token, device, observations)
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
