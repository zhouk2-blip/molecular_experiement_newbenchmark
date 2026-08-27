#!/usr/bin/env python3
"""COWBOYS generation tilted by a coupled batch-GIBBON density."""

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
FRESH_POOL_TARGET = 64
FRESH_POOL_ROUNDS = 12
INITIAL_BATCH_TRIALS = 8
MAX_HEAVY_ATOMS = 40
MAX_VALUE_SAMPLES = 5

MORGAN_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(
    radius=2,
    fpSize=FINGERPRINT_SIZE,
    includeChirality=True,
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


def fingerprint(molecule: Chem.Mol) -> np.ndarray:
    values = MORGAN_GENERATOR.GetFingerprintAsNumPy(molecule)
    return np.asarray(values, dtype=np.float64)


def fingerprint_similarity(left: np.ndarray, right: np.ndarray) -> float:
    intersection = float(np.dot(left, right))
    union = float(left.sum() + right.sum() - intersection)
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
    """Exact task-local GP over binary molecular fingerprints."""

    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.train_x = torch.empty(0, FINGERPRINT_SIZE, dtype=torch.float64)
        self.cholesky = torch.empty(0, 0, dtype=torch.float64)
        self.alpha = torch.empty(0, 1, dtype=torch.float64)
        self.noise = 0.03
        self.target_mean = 0.0
        self.target_scale = 1.0
        self.best_standardized = 0.0

    @classmethod
    def fit(
        cls,
        features: np.ndarray,
        targets: np.ndarray,
        device: torch.device,
    ) -> "TanimotoGP":
        result = cls()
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
        diagnostic(
            f"tanimoto_gp labels={len(targets)} noise={result.noise:.4f} "
            f"best={float(targets.max()):.6f}"
        )
        return result

    def predict(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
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
        return mean.detach().cpu().numpy(), covariance.detach().cpu().numpy()

    def predict_marginals(
        self, features: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        query = torch.as_tensor(features, dtype=torch.float64, device=self.device)
        cross = tanimoto_kernel(query, self.train_x)
        mean = (cross @ self.alpha).squeeze(1)
        solved = torch.linalg.solve_triangular(
            self.cholesky, cross.T, upper=False
        )
        variance = (1.0 - solved.square().sum(dim=0)).clamp_min(1.0e-9)
        return mean.detach().cpu().numpy(), variance.detach().cpu().numpy()


def gumbel_quantile(probability: float) -> float:
    return -math.log(-math.log(probability))


def sample_gumbel_maxima(
    gp: TanimotoGP,
    scout_features: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw exactly five maxima from the MES/GIBBON Gumbel approximation."""

    means, variances = gp.predict_marginals(scout_features)
    deviations = np.sqrt(np.maximum(variances, 1.0e-9))

    def log_max_cdf(value: float) -> float:
        standardized = (value - means) / deviations
        return float(np.sum(log_ndtr(standardized)))

    def solve_quantile(probability: float) -> float:
        target = math.log(probability)
        lower = min(
            float(np.min(means - 8.0 * deviations)),
            gp.best_standardized - 8.0,
        )
        upper = max(
            float(np.max(means + 8.0 * deviations)),
            gp.best_standardized + 8.0,
        )
        for _ in range(80):
            midpoint = 0.5 * (lower + upper)
            if log_max_cdf(midpoint) < target:
                lower = midpoint
            else:
                upper = midpoint
        return 0.5 * (lower + upper)

    q25 = solve_quantile(0.25)
    q75 = solve_quantile(0.75)
    denominator = gumbel_quantile(0.75) - gumbel_quantile(0.25)
    scale = max((q75 - q25) / denominator, 0.02)
    location = q25 - scale * gumbel_quantile(0.25)
    uniforms = np.clip(rng.random(MAX_VALUE_SAMPLES), 1.0e-9, 1.0 - 1.0e-9)
    samples = location - scale * np.log(-np.log(uniforms))
    return np.maximum(samples, gp.best_standardized + 1.0e-4)


class GibbonDensity:
    """Closed-form batch GIBBON under one fitted Tanimoto GP."""

    def __init__(self, gp: TanimotoGP, maximum_samples: np.ndarray) -> None:
        if len(maximum_samples) != MAX_VALUE_SAMPLES:
            raise ValueError("GIBBON requires exactly five maximum samples")
        self.gp = gp
        self.maximum_samples = np.asarray(maximum_samples, dtype=np.float64)

    def score(self, features: np.ndarray) -> float:
        means, latent_covariance = self.gp.predict(features)
        latent_variances = np.maximum(np.diag(latent_covariance), 1.0e-9)
        observation_covariance = latent_covariance + self.gp.noise * np.eye(
            len(features), dtype=np.float64
        )
        observation_variances = np.maximum(
            np.diag(observation_covariance), 1.0e-12
        )
        scales = np.sqrt(observation_variances)
        correlation = observation_covariance / np.outer(scales, scales)
        correlation = 0.5 * (correlation + correlation.T)
        np.fill_diagonal(correlation, 1.0)
        sign, log_determinant = np.linalg.slogdet(
            correlation + 1.0e-9 * np.eye(len(features))
        )
        if sign <= 0 or not math.isfinite(float(log_determinant)):
            eigenvalues = np.linalg.eigvalsh(correlation)
            log_determinant = float(
                np.log(np.maximum(eigenvalues, 1.0e-12)).sum()
            )

        latent_deviations = np.sqrt(latent_variances)
        rho_squared = np.clip(
            latent_variances / observation_variances, 0.0, 1.0 - 1.0e-10
        )
        gamma = (
            self.maximum_samples[:, None] - means[None, :]
        ) / latent_deviations[None, :]
        gamma = np.clip(gamma, -10.0, 12.0)
        log_phi = -0.5 * np.square(gamma) - 0.5 * math.log(2.0 * math.pi)
        mills_ratio = np.exp(
            np.clip(log_phi - log_ndtr(gamma), -30.0, 30.0)
        )
        entropy_fraction = 1.0 - rho_squared[None, :] * mills_ratio * (
            gamma + mills_ratio
        )
        entropy_fraction = np.clip(entropy_fraction, 1.0e-12, 1.0)
        information_quality = -0.5 * float(np.log(entropy_fraction).mean(axis=0).sum())
        return information_quality + 0.5 * float(log_determinant)


class CowboysGibbonOptimizer:
    """Online Tanimoto-GP COWBOYS with coupled pCN batch states."""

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
        self.observed: set[str] = set()
        self.attempted: set[str] = set()
        self.feature_cache: dict[str, np.ndarray] = {}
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
            self.feature_cache[canonical] = fingerprint(molecule)
        return canonical, self.feature_cache[canonical]

    def add_observations(self, observations: Iterable[dict[str, Any]]) -> None:
        for item in observations:
            raw = item.get("canonical_smiles", item.get("smiles", ""))
            parsed = self.feature(str(raw), proposal_bounds=False)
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

    def reconstruction_aligned_latents(
        self,
        smiles: Sequence[str],
        target_features: Sequence[np.ndarray],
    ) -> tuple[
        Tensor,
        list[str | None],
        list[np.ndarray | None],
        np.ndarray,
        int,
    ]:
        """Fingerprint-refine encodings and retain the best decoded state."""

        if not smiles:
            empty = torch.empty(
                (0, self.model.latent_dim),
                dtype=torch.float32,
                device=self.device,
            )
            return empty, [], [], np.empty(0, dtype=np.float64), 0

        means = self.encode_smiles(smiles).detach()
        targets = torch.as_tensor(
            np.stack(target_features), dtype=means.dtype, device=self.device
        )
        refined = means.clone().requires_grad_(True)
        latent_optimizer = torch.optim.Adam([refined], lr=0.06)
        with torch.enable_grad():
            for _ in range(18):
                probabilities = torch.sigmoid(
                    self.model.fingerprint_head(refined)
                )
                intersection = (probabilities * targets).sum(dim=1)
                union = (
                    probabilities.sum(dim=1)
                    + targets.sum(dim=1)
                    - intersection
                ).clamp_min(1.0e-6)
                structural_loss = 1.0 - (intersection / union).mean()
                anchor_loss = (refined - means).square().mean()
                prior_loss = refined.square().mean()
                alignment_loss = (
                    structural_loss + 0.025 * anchor_loss + 0.002 * prior_loss
                )
                latent_optimizer.zero_grad(set_to_none=True)
                alignment_loss.backward()
                latent_optimizer.step()
                with torch.no_grad():
                    refined.clamp_(-4.0, 4.0)

        refined = refined.detach()
        candidates = torch.stack(
            (means, 0.5 * (means + refined), refined), dim=1
        )
        flat_candidates = candidates.reshape(-1, means.shape[-1])
        decoded_smiles, decoded_features = self.decode_latents(flat_candidates)
        chosen_latents: list[Tensor] = []
        chosen_smiles: list[str | None] = []
        chosen_features: list[np.ndarray | None] = []
        similarities = np.zeros(len(smiles), dtype=np.float64)
        exact_reconstructions = 0
        for row, target_smiles in enumerate(smiles):
            best_offset = 0
            best_quality = -1.0
            best_similarity = 0.0
            for offset in range(3):
                index = 3 * row + offset
                candidate_smiles = decoded_smiles[index]
                candidate_features = decoded_features[index]
                if candidate_smiles is None or candidate_features is None:
                    continue
                similarity = fingerprint_similarity(
                    candidate_features, target_features[row]
                )
                exact_bonus = 2.0 if candidate_smiles == target_smiles else 0.0
                quality = exact_bonus + similarity
                if quality > best_quality:
                    best_quality = quality
                    best_similarity = similarity
                    best_offset = offset
            selected_index = 3 * row + best_offset
            selected_smiles = decoded_smiles[selected_index]
            selected_features = decoded_features[selected_index]
            chosen_latents.append(candidates[row, best_offset].detach().clone())
            chosen_smiles.append(selected_smiles)
            chosen_features.append(selected_features)
            similarities[row] = best_similarity
            if selected_smiles == target_smiles:
                exact_reconstructions += 1

        return (
            torch.stack(chosen_latents),
            chosen_smiles,
            chosen_features,
            similarities,
            exact_reconstructions,
        )

    @staticmethod
    def posterior_log_pi(gp: TanimotoGP, features: np.ndarray) -> np.ndarray:
        """Tail-stable posterior log probability of beating the incumbent."""

        means, variances = gp.predict_marginals(features)
        deviations = np.sqrt(np.maximum(variances, 1.0e-12))
        standardized_improvement = (
            means - gp.best_standardized
        ) / deviations
        return np.asarray(log_ndtr(standardized_improvement), dtype=np.float64)

    @classmethod
    def batch_log_target(
        cls,
        gp: TanimotoGP,
        density: GibbonDensity,
        features: np.ndarray,
    ) -> float:
        """COWBOYS LogPI plus the full GIBBON batch-information term."""

        log_pi = cls.posterior_log_pi(gp, features)
        return float(log_pi.sum() + density.score(features))

    def generated_fresh_pool(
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
            "fresh_pool_rounds": 0,
        }

        for round_index in range(FRESH_POOL_ROUNDS):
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
            stats["fresh_pool_rounds"] = round_index + 1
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
                    fingerprint_similarity(values, elite_features[anchor_rank])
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
            if len(records) >= FRESH_POOL_TARGET:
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
        gp: TanimotoGP,
        density: GibbonDensity,
    ) -> list[CoordinateBatchState]:
        """Construct fresh valid states selected by the same joint target."""

        if len(pool) < PROPOSAL_BATCH_SIZE:
            return []
        pool_features = np.stack([entry.features for entry in pool])
        log_pi = self.posterior_log_pi(gp, pool_features)
        deterministic = np.argsort(log_pi)[-PROPOSAL_BATCH_SIZE:]
        states: list[CoordinateBatchState] = []
        for chain in range(PCN_CHAINS):
            candidate_rows: list[np.ndarray] = []
            if chain == 0:
                candidate_rows.append(deterministic)
            for _ in range(INITIAL_BATCH_TRIALS):
                randomized_utility = log_pi + self.rng.gumbel(size=len(pool))
                candidate_rows.append(
                    np.argsort(randomized_utility)[-PROPOSAL_BATCH_SIZE:]
                )
            selected = max(
                candidate_rows,
                key=lambda indices: self.batch_log_target(
                    gp, density, pool_features[indices]
                ),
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
        """Draw fixed-size MC supports at the target decoder temperature."""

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
        gp: TanimotoGP,
        density: GibbonDensity,
    ) -> tuple[list[DecoderOutcome], np.ndarray]:
        """Score canonical draws by LogPI plus conditional joint information."""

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

        context_features = np.delete(state.features, coordinate, axis=0)
        context_gibbon = density.score(context_features)
        candidate_features = np.stack(
            [outcome.features for outcome in eligible]
        )
        candidate_log_pi = self.posterior_log_pi(gp, candidate_features)
        scores = np.empty(len(eligible), dtype=np.float64)
        for row, outcome in enumerate(eligible):
            replaced = state.features.copy()
            replaced[coordinate] = outcome.features
            conditional_gibbon = density.score(replaced) - context_gibbon
            scores[row] = candidate_log_pi[row] + conditional_gibbon
        return eligible, scores

    @staticmethod
    def decoder_log_mean_target(scores: np.ndarray) -> float:
        """MC log-mean-exp with invalid draws retained as zero target mass."""

        if not len(scores):
            return -math.inf
        return float(logsumexp(scores) - math.log(PCN_DECODER_DRAWS))

    def emergency_prior_batch(
        self, gp: TanimotoGP
    ) -> list[str]:
        """Protocol fallback using the beta=1 pCN transition, never retrieval."""

        records: dict[str, np.ndarray] = {}
        for attempt in range(16):
            latents = torch.randn(
                (256, self.model.latent_dim), device=self.device
            )
            smiles_rows, feature_rows = self.decode_latents(
                latents,
                stochastic=attempt >= 4,
                temperature=0.82 + 0.02 * min(attempt, 8),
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
            if len(records) >= 48:
                break
        if len(records) < PROPOSAL_BATCH_SIZE:
            raise RuntimeError(
                "frozen SELFIES-VAE could not construct ten unique valid molecules"
            )

        names = list(records)
        features = np.stack([records[name] for name in names])
        maxima = sample_gumbel_maxima(gp, features, self.rng)
        density = GibbonDensity(gp, maxima)
        chosen_indices: list[int] = []
        available = list(range(len(names)))
        while len(chosen_indices) < PROPOSAL_BATCH_SIZE:
            shortlist = available[:96]
            best_index = max(
                shortlist,
                key=lambda candidate: self.batch_log_target(
                    gp,
                    density,
                    features[[*chosen_indices, candidate]],
                ),
            )
            chosen_indices.append(best_index)
            available.remove(best_index)
        return [names[index] for index in chosen_indices]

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
        gp = TanimotoGP.fit(training_features, targets, self.device)

        pool, generation_stats = self.generated_fresh_pool()
        if len(pool) < PROPOSAL_BATCH_SIZE:
            chosen = self.emergency_prior_batch(gp)
            self.attempted.update(chosen)
            generation_stats["path"] = "fresh_support_fallback"
            self.emit_generation_stats(generation_stats)
            diagnostic(
                f"decoder_marginalized_fallback labels={len(targets)} "
                f"fresh_support={len(pool)}"
            )
            return chosen

        scout_features = np.stack([entry.features for entry in pool])
        maximum_samples = sample_gumbel_maxima(
            gp, scout_features, self.rng
        )
        density = GibbonDensity(gp, maximum_samples)
        states = self.initial_batch_states(pool, gp, density)
        if not states:
            chosen = self.emergency_prior_batch(gp)
            self.attempted.update(chosen)
            generation_stats["path"] = "fresh_state_fallback"
            self.emit_generation_stats(generation_stats)
            return chosen

        initial_draws, initial_valid = self.complete_initial_decoder_supports(
            states
        )
        mc_decoder_draws = initial_draws
        mc_valid_decoder_draws = initial_valid
        generation_stats["initial_valid_states"] = len(states)

        records: dict[tuple[str, ...], float] = {}

        def archive(state: CoordinateBatchState) -> None:
            canonical = tuple(state.smiles)
            if (
                len(canonical) != PROPOSAL_BATCH_SIZE
                or len(set(canonical)) != PROPOSAL_BATCH_SIZE
                or any(item in self.attempted for item in canonical)
            ):
                return
            score = self.batch_log_target(gp, density, state.features)
            previous = records.get(canonical)
            if previous is None or score > previous:
                records[canonical] = score

        for state in states:
            archive(state)

        betas = np.linspace(0.07, 0.30, PCN_CHAINS, dtype=np.float64)
        accepted_total = 0
        proposed_total = 0
        infeasible_coordinate_rejections = 0
        marginal_log_targets: list[float] = []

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
                    marginal_log_targets.append(current_target)
                if math.isfinite(proposal_target):
                    marginal_log_targets.append(proposal_target)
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
            generation_stats["path"] = "empty_trace_fallback"
        else:
            chosen = list(max(records.items(), key=lambda item: item[1])[0])
            generation_stats["path"] = (
                "decoder_marginalized_logpi_gibbon_coordinate_pcn"
            )

        if len(chosen) != PROPOSAL_BATCH_SIZE or len(set(chosen)) != len(chosen):
            raise RuntimeError("GIBBON pCN failed to construct a unique batch of ten")
        self.attempted.update(chosen)
        selected_features = np.stack([self.feature_cache[item] for item in chosen])
        selected_log_pi = self.posterior_log_pi(gp, selected_features)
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
        generation_stats["selected_logpi_sum"] = float(selected_log_pi.sum())
        generation_stats["selected_logpi_min"] = float(selected_log_pi.min())
        generation_stats["selected_gibbon_score"] = density.score(
            selected_features
        )
        if marginal_log_targets:
            generation_stats["mc_log_target_min"] = float(
                min(marginal_log_targets)
            )
            generation_stats["mc_log_target_max"] = float(
                max(marginal_log_targets)
            )
        self.emit_generation_stats(generation_stats)
        diagnostic(
            f"decoder_marginalized_gibbon_pcn labels={len(targets)} "
            f"scouts={len(pool)} "
            f"trace_batches={len(records)} "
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
    optimizer = CowboysGibbonOptimizer(artifact_dir, device, seed)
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
