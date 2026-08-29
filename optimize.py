#!/usr/bin/env python3
"""COWBOYS latent BO with Thompson-maximizing pCN and k-DPP batches."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import selfies as sf
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from scipy.special import erfcx, ndtr
from torch import Tensor, nn
from torch.nn import functional as F


RDLogger.DisableLog("rdApp.*")

PAD = "<pad>"
BOS = "<bos>"
EOS = "<eos>"
UNK = "<unk>"
MASK = "<mask>"

PROPOSAL_BATCH_SIZE = 10
FINGERPRINT_SIZE = 2048
LATENT_DIM = 64
MAX_HEAVY_ATOMS = 45

# Each feedback round starts independent posterior-function traces.  The top
# few visited states of every trace form the Thompson proposal population.
PCN_CHAIN_COUNT = 20
PCN_STEPS = 16
PCN_TRACE_KEEP = 5
PCN_TEMPERATURE = 0.38
PCN_DECODER_TEMPERATURE = 0.82
THOMPSON_POOL_LIMIT = 96
THOMPSON_POOL_TARGET = 48

# The final state is a fixed-size set and every transition is a symmetric
# member/nonmember swap, so the log determinant difference is the full MH
# ratio for the quality-weighted k-DPP target.
SET_SWAP_STEPS = 640
QUALITY_LOG_WEIGHT = 0.65

# A Thompson proposal is credible for the downstream set sampler when its
# incumbent-relative EI is within one order of magnitude of the strongest EI
# in the current pool.  The relaxed floor keeps enough alternatives for
# negative dependence to operate, while the cap prevents a nearly flat EI tail
# from restoring the parent's covariance-dominated 96-molecule state space.
LOG_EI_CREDIBLE_RATIO = 0.10
LOG_EI_FEASIBLE_MIN = 2 * PROPOSAL_BATCH_SIZE
LOG_EI_FEASIBLE_MAX = THOMPSON_POOL_TARGET
LOG_EI_QUALITY_FLOOR = -6.0

MORGAN_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(
    radius=3,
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
        raise ValueError("this optimizer requires --device cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return torch.device("cuda:0")


class SelfiesVAE(nn.Module):
    """Compact SELFIES VAE whose standard-normal latent is the pCN prior."""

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
        # Repeating z at every decoding step makes nearby pCN states continue
        # to influence the complete molecule rather than only its first token.
        self.decoder = nn.GRU(
            embedding_dim + latent_dim,
            hidden_dim,
            batch_first=True,
        )
        self.output = nn.Linear(hidden_dim, vocab_size)
        self.fingerprint_head = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.SiLU(),
            nn.Linear(256, FINGERPRINT_SIZE),
        )
        self.latent_dim = int(latent_dim)

    def encode(
        self, sequences: Tensor, lengths: Tensor
    ) -> tuple[Tensor, Tensor]:
        embedded = self.embedding(sequences)
        encoded, _ = self.encoder(embedded)
        gather_at = (lengths - 1).clamp_min(0).view(-1, 1, 1)
        gather_at = gather_at.expand(-1, 1, encoded.shape[-1])
        final = encoded.gather(1, gather_at).squeeze(1)
        return self.to_mu(final), self.to_logvar(final).clamp(-8.0, 6.0)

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
        decoder_inputs: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        mean, log_variance = self.encode(sequences, lengths)
        latent = mean + torch.exp(0.5 * log_variance) * torch.randn_like(mean)
        hidden = torch.tanh(self.latent_to_hidden(latent)).unsqueeze(0)
        if decoder_inputs is None:
            decoder_inputs = sequences[:, :-1]
        decoded, _ = self.decoder(
            self.conditioned_tokens(decoder_inputs, latent), hidden
        )
        return (
            self.output(decoded),
            mean,
            log_variance,
            self.fingerprint_head(mean),
        )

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
            (batch_size,), bos_id, dtype=torch.long, device=latent.device
        )
        finished = torch.zeros(batch_size, dtype=torch.bool, device=latent.device)
        generated: list[Tensor] = []
        banned = list(banned_ids)
        for step in range(max_len - 1):
            conditioned = self.conditioned_tokens(current, latent)[:, None, :]
            decoded, hidden = self.decoder(conditioned, hidden)
            logits = self.output(decoded[:, 0, :])
            logits[:, banned] = -torch.inf
            if step < 2:
                logits[:, eos_id] = -torch.inf
            width = min(16, int(logits.shape[-1]))
            values, indices = torch.topk(
                logits / max(float(temperature), 0.2), width, dim=-1
            )
            choice = torch.multinomial(
                torch.softmax(values, dim=-1), 1
            ).squeeze(1)
            following = indices.gather(1, choice[:, None]).squeeze(1)
            following = torch.where(
                finished, torch.full_like(following, eos_id), following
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


def masked_prefix_inputs(
    sequences: Tensor, lengths: Tensor, mask_id: int
) -> tuple[Tensor, float]:
    """Make the latent useful by hiding variable teacher-forced prefixes."""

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
    """Sample an unlabeled training reservoir without publishing molecules."""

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
    max_len = min(80, max(32, int(np.quantile(token_lengths, 0.99)) + 2))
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
        logits, mean, log_variance, fingerprint_logits = model(
            sequences, batch_lengths, decoder_inputs
        )
        reconstruction = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            sequences[:, 1:].reshape(-1),
            ignore_index=token_to_id[PAD],
        )
        kl = -0.5 * torch.mean(
            torch.sum(
                1.0 + log_variance - mean.square() - log_variance.exp(), dim=1
            )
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
        intersection = (
            fingerprint_probabilities * fingerprint_targets
        ).sum(dim=1)
        union = (
            fingerprint_probabilities.sum(dim=1)
            + fingerprint_targets.sum(dim=1)
            - intersection
        ).clamp_min(1.0e-6)
        fingerprint_tanimoto = 1.0 - (intersection / union).mean()
        fingerprint_loss = 0.5 * fingerprint_bce + 0.5 * fingerprint_tanimoto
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
    """Hashed Morgan counts retain repeated environments for Tanimoto."""

    return np.asarray(
        MORGAN_GENERATOR.GetCountFingerprintAsNumPy(molecule),
        dtype=np.float64,
    )


def tanimoto_numpy(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left_2d = np.atleast_2d(np.asarray(left, dtype=np.float64))
    right_2d = np.atleast_2d(np.asarray(right, dtype=np.float64))
    intersections = left_2d @ right_2d.T
    left_counts = np.square(left_2d).sum(axis=1, keepdims=True)
    right_counts = np.square(right_2d).sum(axis=1, keepdims=True).T
    unions = np.maximum(left_counts + right_counts - intersections, 1.0e-12)
    return intersections / unions


def tanimoto_torch(left: Tensor, right: Tensor) -> Tensor:
    intersections = left @ right.T
    left_counts = left.square().sum(dim=1, keepdim=True)
    right_counts = right.square().sum(dim=1, keepdim=True).T
    unions = (left_counts + right_counts - intersections).clamp_min(1.0e-12)
    return intersections / unions


def log1mexp(values: np.ndarray) -> np.ndarray:
    """Accurately compute log(1 - exp(x)) for finite x < 0."""

    values = np.asarray(values, dtype=np.float64)
    output = np.empty_like(values)
    cutoff = -math.log(2.0)
    far = values < cutoff
    output[far] = np.log1p(-np.exp(values[far]))
    output[~far] = np.log(-np.expm1(values[~far]))
    return output


def incumbent_log_expected_improvement(
    means: np.ndarray,
    variances: np.ndarray,
    incumbent: float,
) -> np.ndarray:
    """Tail-stable analytic LogEI in the GP's standardized target space.

    For standardized improvement ``u``, EI / sigma is
    ``phi(u) + u Phi(u)``.  Direct evaluation cancels in the negative tail, so
    that branch is rearranged with the scaled complementary error function.
    The extreme-tail asymptote also avoids rounding ``log(1 - exp(w))`` to
    negative infinity.
    """

    mean_values = np.asarray(means, dtype=np.float64)
    variance_values = np.asarray(variances, dtype=np.float64)
    deviations = np.sqrt(np.maximum(variance_values, 1.0e-12))
    standardized = (mean_values - float(incumbent)) / deviations
    log_phi = -0.5 * np.square(standardized) - 0.5 * math.log(2.0 * math.pi)
    log_scaled_ei = np.empty_like(standardized)

    upper = standardized > -1.0
    if np.any(upper):
        values = standardized[upper]
        scaled_ei = np.exp(log_phi[upper]) + values * ndtr(values)
        log_scaled_ei[upper] = np.log(
            np.maximum(scaled_ei, np.finfo(np.float64).tiny)
        )

    lower = ~upper
    moderate = lower & (standardized > -1.0e6)
    if np.any(moderate):
        values = standardized[moderate]
        # log(|u| Phi(u) / phi(u)); this remains accurate where separately
        # evaluating Phi and phi would underflow or catastrophically cancel.
        ratio_log = np.log(
            erfcx(-values / math.sqrt(2.0)) * np.abs(values)
        ) + 0.5 * math.log(math.pi / 2.0)
        ratio_log = np.minimum(
            ratio_log, -np.finfo(np.float64).eps
        )
        log_scaled_ei[moderate] = log_phi[moderate] + log1mexp(
            ratio_log
        )

    extreme = lower & ~moderate
    if np.any(extreme):
        values = standardized[extreme]
        log_scaled_ei[extreme] = (
            log_phi[extreme] - 2.0 * np.log(np.abs(values))
        )

    return np.log(deviations) + log_scaled_ei


class TanimotoGP:
    """Exact, task-local GP over Morgan-count Tanimoto similarities."""

    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.train_x = torch.empty(0, FINGERPRINT_SIZE, dtype=torch.float64)
        self.cholesky = torch.empty(0, 0, dtype=torch.float64)
        self.alpha = torch.empty(0, 1, dtype=torch.float64)
        self.noise_variance = 0.03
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
        response = torch.as_tensor(
            standardized, dtype=torch.float64, device=device
        )[:, None]
        gram = tanimoto_torch(result.train_x, result.train_x)
        identity = torch.eye(len(targets), dtype=torch.float64, device=device)

        best: tuple[float, float, Tensor, Tensor] | None = None
        for proposed_noise in (0.01, 0.025, 0.06, 0.15):
            noise = float(proposed_noise)
            for _ in range(6):
                covariance = gram + noise * identity
                cholesky, info = torch.linalg.cholesky_ex(covariance)
                if int(info.max().item()) == 0:
                    alpha = torch.cholesky_solve(response, cholesky)
                    negative_log_likelihood = float(
                        (
                            0.5 * (response.T @ alpha).squeeze()
                            + torch.log(torch.diagonal(cholesky)).sum()
                            + 0.5 * len(targets) * math.log(2.0 * math.pi)
                        ).item()
                    )
                    candidate = (
                        negative_log_likelihood,
                        noise,
                        cholesky,
                        alpha,
                    )
                    if best is None or candidate[0] < best[0]:
                        best = candidate
                    break
                noise *= 10.0
        if best is None:
            raise RuntimeError("Tanimoto GP covariance was not positive definite")
        _, result.noise_variance, result.cholesky, result.alpha = best
        diagnostic(
            f"tanimoto_gp labels={len(targets)} "
            f"noise_variance={result.noise_variance:.4f} "
            f"best={float(targets.max()):.6f}"
        )
        return result

    def posterior_details(
        self, features: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return mean, marginal variance, and L^-1 k(X,x)."""

        query = torch.as_tensor(features, dtype=torch.float64, device=self.device)
        cross = tanimoto_torch(query, self.train_x)
        means = (cross @ self.alpha).squeeze(1)
        projections = torch.linalg.solve_triangular(
            self.cholesky, cross.T, upper=False
        ).T
        variances = (1.0 - projections.square().sum(dim=1)).clamp_min(1.0e-9)
        return (
            means.detach().cpu().numpy(),
            variances.detach().cpu().numpy(),
            projections.detach().cpu().numpy(),
        )

    def posterior(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        query = torch.as_tensor(features, dtype=torch.float64, device=self.device)
        cross = tanimoto_torch(query, self.train_x)
        means = (cross @ self.alpha).squeeze(1)
        projections = torch.linalg.solve_triangular(
            self.cholesky, cross.T, upper=False
        ).T
        covariance = tanimoto_torch(query, query) - projections @ projections.T
        covariance = 0.5 * (covariance + covariance.T)
        diagonal = torch.diagonal(covariance)
        covariance = covariance - torch.diag(diagonal) + torch.diag(
            diagonal.clamp_min(1.0e-9)
        )
        return means.detach().cpu().numpy(), covariance.detach().cpu().numpy()


@dataclass(frozen=True)
class ThompsonCandidate:
    smiles: str
    features: np.ndarray
    draw_value: float
    chain: int


class FrozenPosteriorDraw:
    """One coherent GP posterior-function draw, revealed sequentially.

    Conditional Gaussian sampling gives a molecule the same value whenever a
    trace revisits it and preserves exact finite-dimensional GP marginals over
    every molecular state visited by this pCN chain.
    """

    def __init__(self, seed: int) -> None:
        self.rng = np.random.default_rng(seed)
        self.features: list[np.ndarray] = []
        self.projections: list[np.ndarray] = []
        self.means: list[float] = []
        self.values: list[float] = []
        self.cholesky = np.empty((0, 0), dtype=np.float64)
        self.by_smiles: dict[str, float] = {}

    def reveal(
        self,
        smiles: str,
        features: np.ndarray,
        mean: float,
        variance: float,
        projection: np.ndarray,
    ) -> float:
        existing = self.by_smiles.get(smiles)
        if existing is not None:
            return existing

        variance = max(float(variance), 1.0e-9)
        jitter = 1.0e-8
        count = len(self.features)
        if count == 0:
            conditional_mean = float(mean)
            conditional_variance = variance + jitter
            root = math.sqrt(conditional_variance)
            updated = np.asarray([[root]], dtype=np.float64)
        else:
            feature_matrix = np.stack(self.features)
            projection_matrix = np.stack(self.projections)
            posterior_cross = (
                tanimoto_numpy(features, feature_matrix).reshape(-1)
                - np.asarray(projection) @ projection_matrix.T
            )
            whitened_cross = np.linalg.solve(self.cholesky, posterior_cross)
            whitened_residual = np.linalg.solve(
                self.cholesky,
                np.asarray(self.values) - np.asarray(self.means),
            )
            conditional_mean = float(
                mean + whitened_cross @ whitened_residual
            )
            conditional_variance = max(
                variance + jitter - float(whitened_cross @ whitened_cross),
                1.0e-10,
            )
            updated = np.zeros((count + 1, count + 1), dtype=np.float64)
            updated[:count, :count] = self.cholesky
            updated[count, :count] = whitened_cross
            updated[count, count] = math.sqrt(conditional_variance)

        value = conditional_mean + math.sqrt(conditional_variance) * float(
            self.rng.standard_normal()
        )
        self.features.append(np.asarray(features, dtype=np.float64))
        self.projections.append(np.asarray(projection, dtype=np.float64))
        self.means.append(float(mean))
        self.values.append(float(value))
        self.cholesky = updated
        self.by_smiles[smiles] = float(value)
        return float(value)


@dataclass
class PCNChain:
    latent: Tensor
    smiles: str
    features: np.ndarray
    value: float
    beta: float
    draw: FrozenPosteriorDraw
    trace: dict[str, ThompsonCandidate] = field(default_factory=dict)

    def archive(self, chain_index: int, attempted: set[str]) -> None:
        if self.smiles in attempted:
            return
        candidate = ThompsonCandidate(
            self.smiles, self.features, self.value, chain_index
        )
        previous = self.trace.get(self.smiles)
        if previous is None or candidate.draw_value > previous.draw_value:
            self.trace[self.smiles] = candidate


class CowboysKDPPOptimizer:
    """Fresh Thompson pCN maximizers followed by a regularized k-DPP."""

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
            ids = [self.token_to_id[BOS]]
            ids.extend(
                self.token_to_id.get(token, self.token_to_id[UNK])
                for token in tokens[: self.max_len - 2]
            )
            ids.append(self.token_to_id[EOS])
            matrix[row, : len(ids)] = ids
            lengths[row] = len(ids)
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
        self, latents: Tensor, temperature: float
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
            temperature,
        )
        smiles_rows: list[str | None] = []
        feature_rows: list[np.ndarray | None] = []
        for token_ids in token_rows:
            selfies_string = "".join(self.vocab[index] for index in token_ids)
            try:
                raw_smiles = sf.decoder(selfies_string)
            except Exception:
                raw_smiles = ""
            parsed = self.feature(raw_smiles, proposal_bounds=True)
            if parsed is None:
                smiles_rows.append(None)
                feature_rows.append(None)
            else:
                canonical, values = parsed
                smiles_rows.append(canonical)
                feature_rows.append(values)
        return smiles_rows, feature_rows

    def _initial_latents(self) -> Tensor:
        targets = np.asarray(self.history_scores, dtype=np.float64)
        ordering = np.argsort(targets)[::-1]
        elite_names = [
            self.history_smiles[index]
            for index in ordering[: min(12, len(ordering))]
        ]
        elite_latents = self.encode_smiles(elite_names)
        rows: list[Tensor] = []
        for chain_index in range(PCN_CHAIN_COUNT):
            if chain_index < len(elite_latents):
                anchor = elite_latents[chain_index % len(elite_latents)]
                refresh = 0.20 + 0.03 * (chain_index % 6)
                rows.append(
                    math.sqrt(1.0 - refresh * refresh) * anchor
                    + refresh * torch.randn_like(anchor)
                )
            else:
                rows.append(
                    torch.randn(self.model.latent_dim, device=self.device)
                )
        return torch.stack(rows)

    def _valid_chain_starts(
        self,
    ) -> tuple[Tensor, list[str], list[np.ndarray], int]:
        latents = self._initial_latents()
        names, features = self.decode_latents(
            latents, PCN_DECODER_TEMPERATURE
        )
        retries = 0
        for retry in range(8):
            missing = [
                index
                for index, (name, values) in enumerate(zip(names, features))
                if name is None or values is None
            ]
            if not missing:
                break
            replacement = torch.randn(
                (len(missing), self.model.latent_dim), device=self.device
            )
            replacement_names, replacement_features = self.decode_latents(
                replacement, min(0.82 + 0.025 * retry, 1.0)
            )
            for local, chain_index in enumerate(missing):
                latents[chain_index] = replacement[local]
                names[chain_index] = replacement_names[local]
                features[chain_index] = replacement_features[local]
            retries += len(missing)
        if any(name is None or values is None for name, values in zip(names, features)):
            raise RuntimeError("SELFIES-VAE could not initialize valid pCN chains")
        return (
            latents,
            [str(name) for name in names],
            [np.asarray(values) for values in features],
            retries,
        )

    def thompson_pcn_pool(
        self, gp: TanimotoGP
    ) -> tuple[list[ThompsonCandidate], dict[str, int | float | str]]:
        """Find approximate maxima of independent frozen posterior draws."""

        latents, names, feature_rows, initialization_retries = (
            self._valid_chain_starts()
        )
        feature_matrix = np.stack(feature_rows)
        means, variances, projections = gp.posterior_details(feature_matrix)
        chains: list[PCNChain] = []
        starting_betas = np.linspace(0.10, 0.52, PCN_CHAIN_COUNT)
        for index in range(PCN_CHAIN_COUNT):
            draw = FrozenPosteriorDraw(
                int(self.rng.integers(0, np.iinfo(np.int64).max))
            )
            value = draw.reveal(
                names[index],
                feature_rows[index],
                float(means[index]),
                float(variances[index]),
                projections[index],
            )
            chain = PCNChain(
                latent=latents[index].detach().clone(),
                smiles=names[index],
                features=feature_rows[index],
                value=value,
                beta=float(starting_betas[index]),
                draw=draw,
            )
            chain.archive(index, self.attempted)
            chains.append(chain)

        valid_proposals = 0
        accepted_proposals = 0
        duplicate_trace_proposals = 0
        for step in range(PCN_STEPS):
            proposed_latents = torch.stack(
                [
                    math.sqrt(max(1.0 - chain.beta * chain.beta, 0.0))
                    * chain.latent
                    + chain.beta * torch.randn_like(chain.latent)
                    for chain in chains
                ]
            )
            proposed_names, proposed_features = self.decode_latents(
                proposed_latents,
                min(PCN_DECODER_TEMPERATURE + 0.008 * step, 0.95),
            )
            valid_indices = [
                index
                for index, (name, values) in enumerate(
                    zip(proposed_names, proposed_features)
                )
                if name is not None and values is not None
            ]
            detail_by_index: dict[int, tuple[float, float, np.ndarray]] = {}
            if valid_indices:
                valid_matrix = np.stack(
                    [proposed_features[index] for index in valid_indices]
                )
                step_means, step_variances, step_projections = (
                    gp.posterior_details(valid_matrix)
                )
                for local, chain_index in enumerate(valid_indices):
                    detail_by_index[chain_index] = (
                        float(step_means[local]),
                        float(step_variances[local]),
                        step_projections[local],
                    )

            for index, chain in enumerate(chains):
                name = proposed_names[index]
                values = proposed_features[index]
                accepted = False
                if name is not None and values is not None:
                    valid_proposals += 1
                    if name in chain.draw.by_smiles:
                        duplicate_trace_proposals += 1
                    mean, variance, projection = detail_by_index[index]
                    proposed_value = chain.draw.reveal(
                        name, values, mean, variance, projection
                    )
                    chain.trace.setdefault(
                        name,
                        ThompsonCandidate(name, values, proposed_value, index),
                    )
                    log_ratio = (proposed_value - chain.value) / PCN_TEMPERATURE
                    if math.log(max(float(self.rng.random()), 1.0e-300)) < min(
                        0.0, log_ratio
                    ):
                        chain.latent = proposed_latents[index].detach().clone()
                        chain.smiles = name
                        chain.features = values
                        chain.value = proposed_value
                        accepted = True
                        accepted_proposals += 1
                        chain.archive(index, self.attempted)

                learning_rate = 0.20 * ((step + 1) ** -0.6)
                chain.beta = float(
                    np.clip(
                        chain.beta
                        * math.exp(learning_rate * (float(accepted) - 0.234)),
                        0.04,
                        0.70,
                    )
                )

        # Keeping only trace-local high values makes every pool member an
        # approximate maximizer of its chain's single frozen function draw.
        combined: dict[str, ThompsonCandidate] = {}
        for chain in chains:
            eligible = [
                candidate
                for candidate in chain.trace.values()
                if candidate.smiles not in self.attempted
            ]
            eligible.sort(key=lambda candidate: candidate.draw_value, reverse=True)
            for candidate in eligible[:PCN_TRACE_KEEP]:
                previous = combined.get(candidate.smiles)
                if previous is None or candidate.draw_value > previous.draw_value:
                    combined[candidate.smiles] = candidate

        pool = sorted(
            combined.values(),
            key=lambda candidate: candidate.draw_value,
            reverse=True,
        )[:THOMPSON_POOL_LIMIT]
        stats: dict[str, int | float | str] = {
            "path": "frozen_thompson_pcn_to_logei_feasible_regularized_kdpp",
            "pcn_chains": PCN_CHAIN_COUNT,
            "pcn_steps": PCN_STEPS,
            "pcn_initialization_retries": initialization_retries,
            "pcn_valid_proposals": valid_proposals,
            "pcn_accepted_proposals": accepted_proposals,
            "pcn_trace_revisits": duplicate_trace_proposals,
            "pcn_acceptance": accepted_proposals / max(valid_proposals, 1),
            "thompson_approximate_maxima": len(pool),
        }
        return pool, stats

    def supplement_pool(
        self,
        gp: TanimotoGP,
        pool: Sequence[ThompsonCandidate],
    ) -> tuple[list[ThompsonCandidate], int]:
        """Use beta=1 fresh pCN traces if the main traces decode narrowly."""

        combined = {candidate.smiles: candidate for candidate in pool}
        draws = 0
        for round_index in range(16):
            if len(combined) >= THOMPSON_POOL_TARGET:
                break
            latent_count = 128
            # beta=1 is an independent pCN transition that exactly refreshes
            # the standard-normal VAE prior; no corpus molecule is selected.
            latents = torch.randn(
                (latent_count, self.model.latent_dim), device=self.device
            )
            names, feature_rows = self.decode_latents(
                latents, min(0.84 + 0.015 * round_index, 1.02)
            )
            records: dict[str, np.ndarray] = {}
            for name, values in zip(names, feature_rows):
                draws += 1
                if (
                    name is None
                    or values is None
                    or name in self.attempted
                    or name in combined
                    or name in records
                ):
                    continue
                records[name] = values
            if not records:
                continue
            fresh_names = list(records)
            fresh_features = np.stack([records[name] for name in fresh_names])
            means, variances, _ = gp.posterior_details(fresh_features)
            sampled = means + np.sqrt(np.maximum(variances, 1.0e-9)) * (
                self.rng.standard_normal(len(fresh_names))
            )
            for index, name in enumerate(fresh_names):
                combined[name] = ThompsonCandidate(
                    name,
                    records[name],
                    float(sampled[index]),
                    PCN_CHAIN_COUNT + round_index,
                )

        output = sorted(
            combined.values(),
            key=lambda candidate: candidate.draw_value,
            reverse=True,
        )[:THOMPSON_POOL_LIMIT]
        if len(output) < PROPOSAL_BATCH_SIZE:
            raise RuntimeError(
                "SELFIES-VAE could not construct ten unique unseen molecules"
            )
        return output, draws

    @staticmethod
    def stable_logdet(matrix: np.ndarray) -> float:
        symmetric = 0.5 * (matrix + matrix.T)
        identity = np.eye(len(symmetric), dtype=np.float64)
        jitter = 0.0
        for _ in range(8):
            try:
                cholesky = np.linalg.cholesky(symmetric + jitter * identity)
                return float(2.0 * np.log(np.diag(cholesky)).sum())
            except np.linalg.LinAlgError:
                jitter = 1.0e-10 if jitter == 0.0 else jitter * 10.0
        eigenvalues = np.linalg.eigvalsh(symmetric)
        return float(np.log(np.maximum(eigenvalues, 1.0e-10)).sum())

    def sample_kdpp_set(
        self,
        gp: TanimotoGP,
        pool: Sequence[ThompsonCandidate],
    ) -> tuple[list[str], dict[str, int | float]]:
        """Filter by incumbent LogEI, then sample Q(I + sigma^-2 Kpost)Q."""

        source_pool_size = len(pool)
        features = np.stack([candidate.features for candidate in pool])
        posterior_means, source_covariance = gp.posterior(features)
        source_covariance = 0.5 * (
            source_covariance + source_covariance.T
        )
        source_variances = np.maximum(
            np.diag(source_covariance), 1.0e-12
        )
        source_log_ei = incumbent_log_expected_improvement(
            posterior_means,
            source_variances,
            gp.best_standardized,
        )
        if not np.all(np.isfinite(source_log_ei)):
            raise RuntimeError("incumbent-relative LogEI was not finite")

        # Independent frozen Thompson values are useful for constructing the
        # proposal pool but are not comparable across chains.  A common GP and
        # incumbent make these LogEI values comparable before covariance volume
        # is allowed to choose a negatively dependent batch.
        ordering = np.argsort(-source_log_ei, kind="stable")
        best_log_ei = float(source_log_ei[int(ordering[0])])
        credible_cutoff = best_log_ei + math.log(LOG_EI_CREDIBLE_RATIO)
        credible = ordering[
            source_log_ei[ordering] >= credible_cutoff
        ]
        credible_count = int(len(credible))
        minimum_size = min(LOG_EI_FEASIBLE_MIN, source_pool_size)
        if credible_count < minimum_size:
            # Relax feasibility in LogEI order only far enough to keep swaps
            # and the regularized k-DPP's negative dependence operational.
            feasible_indices = ordering[:minimum_size]
            fallback_added = minimum_size - credible_count
        else:
            feasible_indices = credible
            fallback_added = 0
        if len(feasible_indices) > LOG_EI_FEASIBLE_MAX:
            feasible_indices = feasible_indices[:LOG_EI_FEASIBLE_MAX]
        capped_count = max(0, credible_count - len(feasible_indices))

        pool = [pool[int(index)] for index in feasible_indices]
        posterior_covariance = source_covariance[
            np.ix_(feasible_indices, feasible_indices)
        ]
        log_ei = source_log_ei[feasible_indices]
        sigma_squared = max(float(gp.noise_variance), 1.0e-4)
        # This is the regularized mutual-information kernel named in the
        # intent.  Its principal determinants reward posterior volume while
        # the identity keeps every fixed-size state strictly positive.
        mutual_information = (
            np.eye(len(pool), dtype=np.float64)
            + posterior_covariance / sigma_squared
        )

        # A common shift cancels for a fixed-cardinality DPP, so anchoring at
        # the best LogEI is numerically safe without self-centering the pool.
        # The floor applies only to relaxed fallback members and keeps them
        # available to the diversity sampler instead of making swaps singular.
        log_quality = QUALITY_LOG_WEIGHT * np.clip(
            log_ei - float(log_ei.max()), LOG_EI_QUALITY_FLOOR, 0.0
        )

        def log_target(indices: np.ndarray) -> tuple[float, float]:
            volume = self.stable_logdet(
                mutual_information[np.ix_(indices, indices)]
            )
            quality = float(2.0 * log_quality[indices].sum())
            return quality + volume, volume

        ordering = np.argsort(log_quality)[::-1]
        current = np.asarray(ordering[:PROPOSAL_BATCH_SIZE], dtype=np.int64)
        current_target, current_volume = log_target(current)
        accepted = 0
        uphill = 0

        for _ in range(SET_SWAP_STEPS):
            occupied = set(int(index) for index in current.tolist())
            outside = [index for index in range(len(pool)) if index not in occupied]
            if not outside:
                break
            position = int(self.rng.integers(0, PROPOSAL_BATCH_SIZE))
            replacement = int(outside[int(self.rng.integers(0, len(outside)))])
            proposed = current.copy()
            proposed[position] = replacement
            proposed_target, proposed_volume = log_target(proposed)
            difference = proposed_target - current_target
            if math.log(max(float(self.rng.random()), 1.0e-300)) < min(
                0.0, difference
            ):
                current = proposed
                current_target = proposed_target
                current_volume = proposed_volume
                accepted += 1
                if difference >= 0.0:
                    uphill += 1

        # The terminal state is an actual draw from the accepted MH trajectory;
        # selecting the highest-density state visited would instead turn this
        # fixed-cardinality k-DPP sampler into a MAP optimizer.
        selected = [pool[int(index)].smiles for index in current]
        if len(selected) != PROPOSAL_BATCH_SIZE or len(set(selected)) != len(selected):
            raise RuntimeError("k-DPP set-swap chain did not return a unique set")
        selected_covariance = posterior_covariance[np.ix_(current, current)]
        selected_log_ei = log_ei[current]
        upper = selected_covariance[np.triu_indices(PROPOSAL_BATCH_SIZE, k=1)]
        return selected, {
            "logei_source_pool_size": source_pool_size,
            "logei_credible_count": credible_count,
            "logei_feasible_pool_size": len(pool),
            "logei_fallback_added": fallback_added,
            "logei_capped_count": capped_count,
            "logei_best": best_log_ei,
            "logei_credible_cutoff": credible_cutoff,
            "selected_logei_min": float(selected_log_ei.min()),
            "selected_logei_mean": float(selected_log_ei.mean()),
            "selected_logei_max": float(selected_log_ei.max()),
            "kdpp_pool_size": len(pool),
            "kdpp_swap_steps": SET_SWAP_STEPS,
            "kdpp_accepted_swaps": accepted,
            "kdpp_uphill_swaps": uphill,
            "kdpp_acceptance": accepted / max(SET_SWAP_STEPS, 1),
            "kdpp_log_target": current_target,
            "kdpp_log_mi_volume": current_volume,
            "kdpp_sigma_squared": sigma_squared,
            "selected_mean_posterior_covariance": float(upper.mean()),
        }

    def emit_stats(self, stats: dict[str, int | float | str]) -> None:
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
            [self.feature_cache[name] for name in self.history_smiles]
        )
        targets = np.asarray(self.history_scores, dtype=np.float64)
        # suggest is called only after initialization or returned feedback, so
        # this is an exact refit after every accepted batch.
        gp = TanimotoGP.fit(training_features, targets, self.device)
        pool, stats = self.thompson_pcn_pool(gp)
        pool, supplemental_draws = self.supplement_pool(gp, pool)
        stats["beta_one_supplemental_draws"] = supplemental_draws
        stats["thompson_pool_after_supplement"] = len(pool)
        selected, kdpp_stats = self.sample_kdpp_set(gp, pool)
        stats.update(kdpp_stats)
        self.attempted.update(selected)
        self.emit_stats(stats)
        diagnostic(
            f"thompson_kdpp labels={len(targets)} pool={len(pool)} "
            f"accepted_swaps={int(kdpp_stats['kdpp_accepted_swaps'])}"
        )
        return selected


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
    optimizer = CowboysKDPPOptimizer(artifact_dir, device, seed)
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
            raise RuntimeError("feedback channel closed before stop")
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
