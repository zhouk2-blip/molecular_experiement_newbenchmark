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
from scipy.special import log_ndtr
from torch import Tensor, nn
from torch.nn import functional as F


RDLogger.DisableLog("rdApp.*")

PAD = "<pad>"
BOS = "<bos>"
EOS = "<eos>"
UNK = "<unk>"

FINGERPRINT_SIZE = 1024
PROPOSAL_BATCH_SIZE = 10
LATENT_DIM = 64
PCN_STEPS = 28
MAX_HEAVY_ATOMS = 40
MAX_VALUE_SAMPLES = 5
STOCHASTIC_SUPPORT_SIZE = 64
STALL_LIMIT = 4
REJUVENATION_TRIES = 16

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
    """A compact sequence VAE supplying a frozen standard-normal prior."""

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
        self.decoder = nn.GRU(embedding_dim, hidden_dim, batch_first=True)
        self.output = nn.Linear(hidden_dim, vocab_size)
        self.latent_dim = int(latent_dim)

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
        self, sequences: Tensor, lengths: Tensor
    ) -> tuple[Tensor, Tensor, Tensor]:
        mu, logvar = self.encode(sequences, lengths)
        latent = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        hidden = torch.tanh(self.latent_to_hidden(latent)).unsqueeze(0)
        decoded, _ = self.decoder(self.embedding(sequences[:, :-1]), hidden)
        return self.output(decoded), mu, logvar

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
                self.embedding(current)[:, None, :], hidden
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
    frequencies: Counter[str] = Counter()
    for smiles in sampled:
        try:
            tokens = list(sf.split_selfies(sf.encoder(smiles)))
        except Exception:
            continue
        if not tokens:
            continue
        tokenized.append(tokens)
        frequencies.update(tokens)
    if len(tokenized) < 1_000:
        raise RuntimeError("too few corpus molecules could be SELFIES encoded")

    token_lengths = np.asarray(
        [len(tokens) for tokens in tokenized], dtype=np.int32
    )
    max_len = int(np.quantile(token_lengths, 0.99)) + 2
    max_len = min(80, max(32, max_len))
    tokenized = [tokens for tokens in tokenized if len(tokens) <= max_len - 2]
    vocab = [PAD, BOS, EOS, UNK] + sorted(frequencies)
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
        logits, mu, logvar = model(sequences, batch_lengths)
        reconstruction = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            sequences[:, 1:].reshape(-1),
            ignore_index=token_to_id[PAD],
        )
        kl = -0.5 * torch.mean(
            torch.sum(1.0 + logvar - mu.square() - logvar.exp(), dim=1)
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
                f"reconstruction={reconstruction.item():.4f} kl={kl.item():.4f}"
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


@dataclass
class AugmentedBatchState:
    """Persistent pCN state over latents and their sampled decoder outcomes."""

    latents: Tensor
    smiles: list[str]
    features: np.ndarray
    score: float
    betas: np.ndarray
    stalls: np.ndarray

    def snapshot(self) -> "AugmentedBatchState":
        return AugmentedBatchState(
            latents=self.latents.detach().clone(),
            smiles=list(self.smiles),
            features=self.features.copy(),
            score=float(self.score),
            betas=self.betas.copy(),
            stalls=self.stalls.copy(),
        )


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
        self.batch_state: AugmentedBatchState | None = None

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

    @torch.inference_mode()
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

    def elite_latents(self) -> Tensor:
        targets = np.asarray(self.history_scores, dtype=np.float64)
        ordering = np.argsort(targets)[::-1]
        elite_smiles = [
            self.history_smiles[index]
            for index in ordering[: min(16, len(ordering))]
        ]
        return self.encode_smiles(elite_smiles)

    def generated_stochastic_support(
        self,
    ) -> list[tuple[Tensor, str, np.ndarray]]:
        """Make maximum-value support without gating the persistent chain."""

        elite_latents = self.elite_latents()
        anchor_bank = elite_latents
        if self.batch_state is not None:
            anchor_bank = torch.cat(
                (self.batch_state.latents.detach(), elite_latents), dim=0
            )
        records: dict[str, tuple[Tensor, np.ndarray]] = {}

        for round_index in range(8):
            count = 128
            anchors = anchor_bank[
                torch.arange(count, device=self.device) % len(anchor_bank)
            ]
            beta_value = min(0.20 + 0.10 * round_index, 1.0)
            beta = torch.full(
                (count, 1), beta_value, dtype=anchors.dtype, device=self.device
            )
            latents = torch.sqrt(1.0 - beta.square()) * anchors
            latents = latents + beta * torch.randn_like(anchors)
            if round_index >= 4:
                latents[: count // 3] = torch.randn_like(
                    latents[: count // 3]
                )
            smiles_rows, feature_rows = self.decode_latents(
                latents,
                stochastic=True,
                temperature=0.84 + 0.02 * round_index,
            )
            for row, (smiles, values) in enumerate(
                zip(smiles_rows, feature_rows)
            ):
                if (
                    smiles is None
                    or values is None
                    or smiles in self.attempted
                    or smiles in records
                ):
                    continue
                records[smiles] = (latents[row].detach().clone(), values)
            if len(records) >= STOCHASTIC_SUPPORT_SIZE:
                break

        return [
            (latent, smiles, values)
            for smiles, (latent, values) in records.items()
        ]

    def initialize_batch_state(
        self,
        support: Sequence[tuple[Tensor, str, np.ndarray]],
        density: GibbonDensity,
    ) -> AugmentedBatchState | None:
        if len(support) < PROPOSAL_BATCH_SIZE:
            return None
        indices = self.rng.choice(
            len(support), size=PROPOSAL_BATCH_SIZE, replace=False
        )
        entries = [support[int(index)] for index in indices]
        features = np.stack([entry[2] for entry in entries])
        return AugmentedBatchState(
            latents=torch.stack([entry[0] for entry in entries]),
            smiles=[entry[1] for entry in entries],
            features=features,
            score=density.score(features),
            betas=np.linspace(0.07, 0.28, PROPOSAL_BATCH_SIZE),
            stalls=np.zeros(PROPOSAL_BATCH_SIZE, dtype=np.int32),
        )

    def propose_augmented_state(
        self,
        state: AugmentedBatchState,
        members: Sequence[int],
        density: GibbonDensity,
        *,
        beta_override: float | None = None,
    ) -> AugmentedBatchState | None:
        """Propose a joint-state move under the VAE prior and decoder law."""

        unique_members = np.asarray(sorted(set(int(item) for item in members)))
        if len(unique_members) == 0:
            return None
        member_tensor = torch.as_tensor(
            unique_members, dtype=torch.long, device=self.device
        )
        if beta_override is None:
            beta_values = state.betas[unique_members].copy()
            stalled = state.stalls[unique_members] >= STALL_LIMIT
            beta_values[stalled] = 1.0
        else:
            beta_values = np.full(
                len(unique_members), float(beta_override), dtype=np.float64
            )
        beta_values = np.clip(beta_values, 0.025, 1.0)
        beta = torch.as_tensor(
            beta_values,
            dtype=state.latents.dtype,
            device=self.device,
        )[:, None]
        current_latents = state.latents[member_tensor]
        proposed_latents = torch.sqrt(1.0 - beta.square()) * current_latents
        proposed_latents = proposed_latents + beta * torch.randn_like(
            current_latents
        )
        decoded_smiles, decoded_features = self.decode_latents(
            proposed_latents,
            stochastic=True,
            temperature=0.96 if bool(np.any(beta_values >= 0.999)) else 0.88,
        )
        if any(item is None for item in decoded_smiles) or any(
            item is None for item in decoded_features
        ):
            return None

        proposal = state.snapshot()
        proposal.latents[member_tensor] = proposed_latents
        changed = False
        for offset, member in enumerate(unique_members.tolist()):
            smiles = str(decoded_smiles[offset])
            values = decoded_features[offset]
            if values is None:
                return None
            changed |= smiles != state.smiles[member]
            proposal.smiles[member] = smiles
            proposal.features[member] = values
        if not changed:
            return None
        if len(set(proposal.smiles)) != PROPOSAL_BATCH_SIZE:
            return None
        if any(smiles in self.attempted for smiles in proposal.smiles):
            return None
        proposal.score = density.score(proposal.features)
        return proposal

    def rejuvenate_consumed(
        self,
        state: AugmentedBatchState,
        density: GibbonDensity,
    ) -> tuple[AugmentedBatchState | None, int]:
        """Replace consumed members using acquisition-weighted pCN proposals."""

        consumed = np.asarray(
            [
                index
                for index, smiles in enumerate(state.smiles)
                if smiles in self.attempted
            ],
            dtype=np.int64,
        )
        if len(consumed) == 0:
            return state, 0

        proposals: list[AugmentedBatchState] = []
        for attempt in range(REJUVENATION_TRIES):
            beta = min(0.20 + 0.06 * attempt, 1.0)
            proposal = self.propose_augmented_state(
                state,
                consumed,
                density,
                beta_override=beta,
            )
            if proposal is not None:
                proposals.append(proposal)
        if not proposals:
            return None, 0

        # Multiple-try resampling is the acceptance step for a state whose
        # consumed decoder outcomes have zero mass under the new feasible set.
        # All candidates are prior-preserving pCN/decoder draws; GIBBON weights
        # which full correlated batch becomes the next persistent state.
        scores = np.asarray([proposal.score for proposal in proposals])
        log_weights = 2.0 * (scores - float(scores.max()))
        weights = np.exp(np.clip(log_weights, -50.0, 0.0))
        weights /= weights.sum()
        chosen = proposals[
            int(self.rng.choice(len(proposals), p=weights))
        ]
        chosen.stalls[consumed] = 0
        return chosen, len(proposals)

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
                stochastic=True,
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
                key=lambda candidate: density.score(
                    features[[*chosen_indices, candidate]]
                ),
            )
            chosen_indices.append(best_index)
            available.remove(best_index)
        return [names[index] for index in chosen_indices]

    def suggest(self) -> list[str]:
        training_features = np.stack(
            [self.feature_cache[smiles] for smiles in self.history_smiles]
        )
        targets = np.asarray(self.history_scores, dtype=np.float64)
        gp = TanimotoGP.fit(training_features, targets, self.device)

        support = self.generated_stochastic_support()
        maximum_support = training_features
        if support:
            maximum_support = np.concatenate(
                (maximum_support, np.stack([entry[2] for entry in support])),
                axis=0,
            )
        if self.batch_state is not None:
            fresh_persistent = [
                self.batch_state.features[index]
                for index, smiles in enumerate(self.batch_state.smiles)
                if smiles not in self.attempted
            ]
            if fresh_persistent:
                maximum_support = np.concatenate(
                    (maximum_support, np.stack(fresh_persistent)), axis=0
                )
        maximum_samples = sample_gumbel_maxima(
            gp, maximum_support, self.rng
        )
        density = GibbonDensity(gp, maximum_samples)

        rejuvenation_candidates = 0
        if self.batch_state is None:
            current = self.initialize_batch_state(support, density)
        else:
            # Feedback changes the GP and maximum distribution, so the exact
            # retained decoder outcomes are re-scored before any new move.
            current = self.batch_state.snapshot()
            current.score = density.score(current.features)
            current, rejuvenation_candidates = self.rejuvenate_consumed(
                current, density
            )
        if current is None:
            current = self.initialize_batch_state(support, density)
        if current is None:
            chosen = self.emergency_prior_batch(gp)
            self.attempted.update(chosen)
            self.batch_state = None
            diagnostic(
                f"gibbon exceptional_fallback labels={len(targets)} "
                f"stochastic_support={len(support)}"
            )
            return chosen

        best = current.snapshot()
        accepted_total = 0
        proposed_total = 0

        for step_index in range(PCN_STEPS):
            stalled = np.flatnonzero(current.stalls >= STALL_LIMIT)
            if step_index % 7 == 0:
                members = np.arange(PROPOSAL_BATCH_SIZE)
            else:
                selected: list[int] = []
                if len(stalled):
                    shuffled = self.rng.permutation(stalled)
                    selected.extend(
                        int(item) for item in shuffled[: min(3, len(shuffled))]
                    )
                remaining = [
                    index
                    for index in range(PROPOSAL_BATCH_SIZE)
                    if index not in selected
                ]
                if len(selected) < 3:
                    extra = self.rng.choice(
                        remaining, size=3 - len(selected), replace=False
                    )
                    selected.extend(int(item) for item in extra)
                members = np.asarray(selected, dtype=np.int64)

            proposal = self.propose_augmented_state(
                current, members, density
            )
            proposed_total += 1
            learning_rate = 0.30 * ((step_index + 1) ** -0.6)
            if proposal is None:
                current.stalls[members] += 1
                current.betas[members] = np.clip(
                    current.betas[members]
                    * math.exp(learning_rate * (0.0 - 0.25)),
                    0.025,
                    0.65,
                )
                continue

            log_uniform = math.log(
                max(float(self.rng.random()), 1.0e-300)
            )
            accepted = log_uniform < 2.0 * (proposal.score - current.score)
            adaptation = math.exp(
                learning_rate * ((1.0 if accepted else 0.0) - 0.25)
            )
            if accepted:
                accepted_total += 1
                for member in members:
                    if proposal.smiles[int(member)] != current.smiles[int(member)]:
                        proposal.stalls[int(member)] = 0
                    else:
                        proposal.stalls[int(member)] = (
                            current.stalls[int(member)] + 1
                        )
                proposal.betas[members] = np.clip(
                    current.betas[members] * adaptation, 0.025, 0.65
                )
                current = proposal
                if current.score > best.score:
                    best = current.snapshot()
            else:
                current.stalls[members] += 1
                current.betas[members] = np.clip(
                    current.betas[members] * adaptation, 0.025, 0.65
                )

        chosen = list(best.smiles)

        if len(chosen) != PROPOSAL_BATCH_SIZE or len(set(chosen)) != len(chosen):
            raise RuntimeError("GIBBON pCN failed to construct a unique batch of ten")
        if any(smiles in self.attempted for smiles in chosen):
            raise RuntimeError("GIBBON pCN selected an already attempted molecule")
        # Keep the actual Markov state (including per-member stalls) rather
        # than resetting persistence to the best trace state selected below.
        self.batch_state = current.snapshot()
        self.attempted.update(chosen)
        diagnostic(
            f"persistent_gibbon_pcn labels={len(targets)} "
            f"stochastic_support={len(support)} "
            f"rejuvenation_candidates={rejuvenation_candidates} "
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
