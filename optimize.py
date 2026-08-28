#!/usr/bin/env python3
"""COWBOYS with a full-information GP-Hedge portfolio of pCN generators."""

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
MASK = "<mask>"

FINGERPRINT_SIZE = 1024
PROPOSAL_BATCH_SIZE = 10
LATENT_DIM = 64
PCN_CHAINS = 16
PCN_STEPS = 32
PCN_DECODER_TEMPERATURE = 0.82
SEED_SUPPORT_TARGET = 64
SEED_SUPPORT_ROUNDS = 12
MAX_HEAVY_ATOMS = 40
ARM_NAMES = ("logpi", "ei", "gp_ucb")
LOGPI_RESERVED_SLOTS = 2
HEDGE_ETA = 0.75
TARGET_ACCEPTANCE = 0.234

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
    # The task-local COWBOYS surrogate uses hashed Morgan counts rather than
    # bits so repeated local environments remain visible to the exact GP.
    values = MORGAN_GENERATOR.GetCountFingerprintAsNumPy(molecule)
    return np.asarray(values, dtype=np.float64)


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


def tanimoto_kernel(left: Tensor, right: Tensor) -> Tensor:
    intersections = left @ right.T
    left_counts = left.square().sum(dim=1, keepdim=True)
    right_counts = right.square().sum(dim=1, keepdim=True).T
    unions = (left_counts + right_counts - intersections).clamp_min(1.0e-12)
    return intersections / unions


class TanimotoGP:
    """Exact task-local GP over hashed Morgan-count fingerprints."""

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


class CowboysGPHedgeOptimizer:
    """Task-local Tanimoto-GP COWBOYS with three independent pCN arms."""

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

        # Each acquisition owns a persistent, independently transitioned pCN
        # population. GP-Hedge state is cleanly task-local because this object
        # is reconstructed for every objective session.
        self.arm_states: dict[str, list[LatentScout]] = {
            arm: [] for arm in ARM_NAMES
        }
        self.arm_betas: dict[str, np.ndarray] = {
            arm: np.linspace(0.07, 0.30, PCN_CHAINS, dtype=np.float64)
            for arm in ARM_NAMES
        }
        self.hedge_credits = np.zeros(len(ARM_NAMES), dtype=np.float64)
        self.hedge_updates = 0
        self.pending_nominees: dict[str, list[LatentScout]] | None = None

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

    @staticmethod
    def posterior_log_pi(gp: TanimotoGP, features: np.ndarray) -> np.ndarray:
        """Numerically stable log probability of incumbent improvement."""

        means, variances = gp.predict_marginals(features)
        deviations = np.sqrt(np.maximum(variances, 1.0e-12))
        z = (means - gp.best_standardized) / deviations
        values = np.asarray(log_ndtr(z), dtype=np.float64)
        return np.nan_to_num(
            values, nan=-1.0e12, neginf=-1.0e12, posinf=0.0
        )

    @staticmethod
    def posterior_log_ei(gp: TanimotoGP, features: np.ndarray) -> np.ndarray:
        """Tail-stable analytic log expected improvement.

        The negative-tail branch evaluates phi(z) - |z| Phi(z) without
        subtracting nearly equal probability-space numbers.
        """

        means, variances = gp.predict_marginals(features)
        deviations = np.sqrt(np.maximum(variances, 1.0e-12))
        z = (means - gp.best_standardized) / deviations
        log_phi = -0.5 * z * z - 0.5 * math.log(2.0 * math.pi)
        log_cdf = np.asarray(log_ndtr(z), dtype=np.float64)
        output = np.empty_like(z, dtype=np.float64)

        ordinary = z > -1.0
        scaled_ei = (
            np.exp(log_phi[ordinary])
            + z[ordinary] * np.exp(log_cdf[ordinary])
        )
        output[ordinary] = (
            np.log(deviations[ordinary])
            + np.log(np.maximum(scaled_ei, 1.0e-300))
        )

        negative = ~ordinary
        if bool(np.any(negative)):
            log_ratio = (
                np.log(-z[negative])
                + log_cdf[negative]
                - log_phi[negative]
            )
            # Analytically this ratio is strictly below one. The clamp only
            # protects the subtraction from floating-point roundoff.
            log_ratio = np.minimum(log_ratio, -1.0e-15)
            log_remainder = np.log(-np.expm1(log_ratio))
            output[negative] = (
                np.log(deviations[negative])
                + log_phi[negative]
                + log_remainder
            )
        return np.nan_to_num(
            output, nan=-1.0e12, neginf=-1.0e12, posinf=1.0e6
        )

    def arm_log_target(
        self, arm: str, gp: TanimotoGP, features: np.ndarray
    ) -> np.ndarray:
        """Return the acquisition log potential used by one pCN arm."""

        if arm == "logpi":
            return self.posterior_log_pi(gp, features)
        if arm == "ei":
            return self.posterior_log_ei(gp, features)
        if arm == "gp_ucb":
            means, variances = gp.predict_marginals(features)
            deviations = np.sqrt(np.maximum(variances, 1.0e-12))
            time_index = self.batch_index + 1
            kappa = math.sqrt(
                2.0
                * math.log(
                    ((time_index + 1) ** 2)
                    * math.pi
                    * math.pi
                    / 0.6
                )
            )
            # UCB need not be positive: it enters as a log-density tilt, so
            # additive constants cancel in every Metropolis comparison.
            values = 2.0 * (means + kappa * deviations)
            return np.nan_to_num(
                values, nan=-1.0e12, neginf=-1.0e12, posinf=1.0e6
            )
        raise ValueError(f"unknown acquisition arm: {arm}")

    def generated_seed_support(
        self,
    ) -> tuple[list[LatentScout], dict[str, int | float | str]]:
        """Decode fresh de novo latent/output pairs for arm initialization."""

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

    def initial_arm_states(
        self,
        arm: str,
        gp: TanimotoGP,
        seed_support: Sequence[LatentScout],
    ) -> list[LatentScout]:
        """Warm-start one arm without sharing its writable chain state."""

        combined: dict[str, LatentScout] = {}
        for scout in self.arm_states[arm]:
            if scout.smiles not in self.attempted:
                combined[scout.smiles] = scout
        order = self.rng.permutation(len(seed_support))
        for index in order:
            scout = seed_support[int(index)]
            if scout.smiles not in self.attempted:
                combined.setdefault(scout.smiles, scout)
        candidates = list(combined.values())
        if not candidates:
            return []
        values = self.arm_log_target(
            arm, gp, np.stack([entry.features for entry in candidates])
        )
        ranking = np.argsort(values)[::-1][:PCN_CHAINS]
        return [
            LatentScout(
                latent=candidates[int(index)].latent.detach().clone(),
                smiles=candidates[int(index)].smiles,
                features=candidates[int(index)].features,
                component=f"{arm}_initial",
            )
            for index in ranking
        ]

    def run_arm_pcn(
        self,
        arm: str,
        gp: TanimotoGP,
        seed_support: Sequence[LatentScout],
    ) -> tuple[list[LatentScout], dict[str, int | float | str]]:
        """Generate one arm's saved nominees with independent pCN chains."""

        states = self.initial_arm_states(arm, gp, seed_support)
        if len(states) < PROPOSAL_BATCH_SIZE:
            return [], {
                f"{arm}_chains": len(states),
                f"{arm}_proposals": 0,
                f"{arm}_accepted": 0,
            }

        count = len(states)
        betas = self.arm_betas[arm][:count].copy()
        current_features = np.stack([state.features for state in states])
        current_targets = self.arm_log_target(arm, gp, current_features)
        archive: dict[str, tuple[float, LatentScout]] = {}

        def archive_state(state: LatentScout, score: float) -> None:
            if state.smiles in self.attempted or not math.isfinite(float(score)):
                return
            previous = archive.get(state.smiles)
            if previous is None or float(score) > previous[0]:
                archive[state.smiles] = (float(score), state)

        for state, score in zip(states, current_targets):
            archive_state(state, float(score))

        proposed_total = 0
        accepted_total = 0
        invalid_total = 0
        collision_total = 0
        occupied = {state.smiles for state in states}

        for step_index in range(PCN_STEPS):
            latent_rows = []
            for chain, state in enumerate(states):
                beta = float(betas[chain])
                latent_rows.append(
                    math.sqrt(max(1.0 - beta * beta, 0.0)) * state.latent
                    + beta * torch.randn_like(state.latent)
                )
            proposal_latents = torch.stack(latent_rows)
            proposal_smiles, proposal_features = self.decode_latents(
                proposal_latents,
                stochastic=True,
                temperature=PCN_DECODER_TEMPERATURE,
            )
            valid_rows = [
                row
                for row, (smiles, values) in enumerate(
                    zip(proposal_smiles, proposal_features)
                )
                if smiles is not None and values is not None
            ]
            proposal_targets = np.full(count, -math.inf, dtype=np.float64)
            if valid_rows:
                proposal_targets[valid_rows] = self.arm_log_target(
                    arm,
                    gp,
                    np.stack(
                        [
                            proposal_features[row]
                            for row in valid_rows
                            if proposal_features[row] is not None
                        ]
                    ),
                )

            accepted = np.zeros(count, dtype=bool)
            for chain in range(count):
                proposed_total += 1
                smiles = proposal_smiles[chain]
                values = proposal_features[chain]
                if (
                    smiles is None
                    or values is None
                    or smiles in self.attempted
                    or not math.isfinite(float(proposal_targets[chain]))
                ):
                    invalid_total += 1
                    continue
                old_name = states[chain].smiles
                if smiles != old_name and smiles in occupied:
                    collision_total += 1
                    continue
                log_uniform = math.log(
                    max(float(self.rng.random()), 1.0e-300)
                )
                if log_uniform >= min(
                    0.0, float(proposal_targets[chain] - current_targets[chain])
                ):
                    continue

                occupied.discard(old_name)
                occupied.add(smiles)
                replacement = LatentScout(
                    latent=proposal_latents[chain].detach().clone(),
                    smiles=smiles,
                    features=values,
                    component=f"{arm}_pcn",
                )
                states[chain] = replacement
                current_targets[chain] = proposal_targets[chain]
                accepted[chain] = True
                accepted_total += 1
                archive_state(replacement, float(proposal_targets[chain]))

            learning_rate = 0.30 * ((step_index + 1) ** -0.6)
            betas = np.clip(
                betas
                * np.exp(
                    learning_rate
                    * (accepted.astype(np.float64) - TARGET_ACCEPTANCE)
                ),
                0.025,
                0.65,
            )

        # Starts are themselves states of their respective direct pCN chains.
        # If a very sticky target produced fewer than ten accepted identities,
        # those valid states retain the method's prior-times-acquisition target.
        ranked = sorted(
            archive.values(), key=lambda item: item[0], reverse=True
        )
        nominees = [entry for _, entry in ranked[:PROPOSAL_BATCH_SIZE]]
        persistent = [entry for _, entry in ranked[:PCN_CHAINS]]
        self.arm_states[arm] = persistent
        updated_betas = self.arm_betas[arm].copy()
        updated_betas[:count] = betas
        self.arm_betas[arm] = updated_betas

        stats: dict[str, int | float | str] = {
            f"{arm}_chains": count,
            f"{arm}_proposals": proposed_total,
            f"{arm}_accepted": accepted_total,
            f"{arm}_invalid": invalid_total,
            f"{arm}_collisions": collision_total,
            f"{arm}_trace_unique": len(archive),
            f"{arm}_acceptance": accepted_total / max(proposed_total, 1),
            f"{arm}_target_min": float(np.min(current_targets)),
            f"{arm}_target_max": float(np.max(current_targets)),
        }
        return nominees, stats

    def update_hedge_credits(
        self,
        gp: TanimotoGP,
        stats: dict[str, int | float | str],
    ) -> None:
        """Credit every arm from posterior means at all prior nominees."""

        if self.pending_nominees is None:
            stats["hedge_update"] = "initial_uniform"
            return

        raw_gains = np.empty(len(ARM_NAMES), dtype=np.float64)
        for index, arm in enumerate(ARM_NAMES):
            nominees = self.pending_nominees.get(arm, [])
            if not nominees:
                raw_gains[index] = 0.0
                continue
            features = np.stack([entry.features for entry in nominees])
            posterior_means, _ = gp.predict_marginals(features)
            # All arm slates have ten members, so their mean is the
            # full-information GP-Hedge gain up to a common constant factor.
            raw_gains[index] = float(np.mean(posterior_means))

        centered = raw_gains - float(np.mean(raw_gains))
        scale = max(float(np.std(raw_gains)), 0.10)
        increments = np.clip(centered / scale, -2.0, 2.0)
        self.hedge_credits += increments
        self.hedge_updates += 1
        self.pending_nominees = None
        stats["hedge_update"] = "full_information_posterior_mean"
        stats["hedge_raw_gains"] = ",".join(
            f"{value:.6g}" for value in raw_gains
        )
        stats["hedge_increments"] = ",".join(
            f"{value:.6g}" for value in increments
        )

    def hedge_probabilities(self) -> np.ndarray:
        logits = HEDGE_ETA * self.hedge_credits
        logits -= float(np.max(logits))
        weights = np.exp(logits)
        return weights / float(weights.sum())

    def emergency_prior_batch(
        self,
        gp: TanimotoGP,
        *,
        blocked: set[str] | None = None,
        count: int = PROPOSAL_BATCH_SIZE,
    ) -> list[str]:
        """Protocol-safe beta=1 pCN fallback from the frozen VAE prior."""

        forbidden = set() if blocked is None else set(blocked)
        records: dict[str, np.ndarray] = {}
        for attempt in range(20):
            latents = torch.randn(
                (256, self.model.latent_dim), device=self.device
            )
            smiles_rows, feature_rows = self.decode_latents(
                latents,
                stochastic=True,
                temperature=min(0.82 + 0.02 * attempt, 1.08),
            )
            for smiles, values in zip(smiles_rows, feature_rows):
                if (
                    smiles is None
                    or values is None
                    or smiles in self.attempted
                    or smiles in forbidden
                    or smiles in records
                ):
                    continue
                records[smiles] = values
            if len(records) >= max(64, count):
                break
        if len(records) < count:
            raise RuntimeError(
                "frozen SELFIES-VAE could not construct enough unique molecules"
            )

        names = list(records)
        features = np.stack([records[name] for name in names])
        log_pi = self.posterior_log_pi(gp, features)
        chosen = np.argsort(log_pi)[-count:][::-1]
        return [names[int(index)] for index in chosen]

    def allocate_portfolio(
        self,
        gp: TanimotoGP,
        nominees: dict[str, list[LatentScout]],
        stats: dict[str, int | float | str],
    ) -> list[str]:
        """Reserve LogPI's floor, then sample remaining quotas by GP-Hedge."""

        if len(nominees["logpi"]) < LOGPI_RESERVED_SLOTS:
            raise RuntimeError("LogPI pCN arm could not satisfy its slot floor")
        probabilities = self.hedge_probabilities()
        queues = {arm: list(entries) for arm, entries in nominees.items()}
        chosen: list[str] = []
        allocations: Counter[str] = Counter()

        def take(arm: str) -> bool:
            while queues[arm]:
                candidate = queues[arm].pop(0)
                if (
                    candidate.smiles in self.attempted
                    or candidate.smiles in chosen
                ):
                    continue
                chosen.append(candidate.smiles)
                allocations[arm] += 1
                return True
            return False

        for _ in range(LOGPI_RESERVED_SLOTS):
            if not take("logpi"):
                raise RuntimeError("LogPI pCN slot floor became unavailable")

        draws = self.rng.choice(
            len(ARM_NAMES),
            size=PROPOSAL_BATCH_SIZE - LOGPI_RESERVED_SLOTS,
            replace=True,
            p=probabilities,
        )
        fallback_order = [
            ARM_NAMES[int(index)]
            for index in np.argsort(probabilities)[::-1]
        ]
        for draw in draws:
            selected_arm = ARM_NAMES[int(draw)]
            if take(selected_arm):
                continue
            if not any(take(arm) for arm in fallback_order):
                break

        while len(chosen) < PROPOSAL_BATCH_SIZE:
            progressed = any(take(arm) for arm in fallback_order)
            if not progressed:
                break
        if len(chosen) < PROPOSAL_BATCH_SIZE:
            chosen.extend(
                self.emergency_prior_batch(
                    gp,
                    blocked=set(chosen),
                    count=PROPOSAL_BATCH_SIZE - len(chosen),
                )
            )
            allocations["prior_fallback"] += (
                PROPOSAL_BATCH_SIZE - sum(allocations.values())
            )

        if (
            len(chosen) != PROPOSAL_BATCH_SIZE
            or len(set(chosen)) != PROPOSAL_BATCH_SIZE
        ):
            raise RuntimeError(
                "GP-Hedge pCN portfolio failed to construct ten unique molecules"
            )
        stats["hedge_probabilities"] = ",".join(
            f"{arm}:{probabilities[index]:.6f}"
            for index, arm in enumerate(ARM_NAMES)
        )
        stats["hedge_credits"] = ",".join(
            f"{arm}:{self.hedge_credits[index]:.6f}"
            for index, arm in enumerate(ARM_NAMES)
        )
        stats["hedge_allocations"] = ",".join(
            f"{arm}:{allocations[arm]}"
            for arm in (*ARM_NAMES, "prior_fallback")
        )
        stats["logpi_reserved_slots"] = LOGPI_RESERVED_SLOTS
        return chosen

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
        # The GP is refit after initialization and after every accepted batch.
        gp = TanimotoGP.fit(training_features, targets, self.device)
        generation_stats: dict[str, int | float | str] = {
            "labels": len(targets),
            "path": "gp_hedge_three_arm_direct_pcn",
        }
        self.update_hedge_credits(gp, generation_stats)

        seed_support, seed_stats = self.generated_seed_support()
        generation_stats.update(seed_stats)
        if len(seed_support) < PROPOSAL_BATCH_SIZE:
            chosen = self.emergency_prior_batch(gp)
            self.pending_nominees = None
            self.attempted.update(chosen)
            generation_stats["path"] = "protocol_prior_pcn_fallback"
            self.emit_generation_stats(generation_stats)
            return chosen

        arm_nominees: dict[str, list[LatentScout]] = {}
        for arm in ARM_NAMES:
            entries, arm_stats = self.run_arm_pcn(arm, gp, seed_support)
            generation_stats.update(arm_stats)
            if len(entries) < PROPOSAL_BATCH_SIZE:
                raise RuntimeError(
                    f"{arm} pCN arm produced fewer than ten nominees"
                )
            arm_nominees[arm] = entries

        chosen = self.allocate_portfolio(
            gp, arm_nominees, generation_stats
        )
        # Save every arm's complete slate before seeing this batch's labels.
        # On the next feedback round the refitted GP credits all thirty
        # nominees, including the twenty that were not submitted.
        self.pending_nominees = {
            arm: list(entries) for arm, entries in arm_nominees.items()
        }
        self.attempted.update(chosen)
        self.emit_generation_stats(generation_stats)
        diagnostic(
            f"gp_hedge_pcn labels={len(targets)} "
            f"hedge_updates={self.hedge_updates} "
            f"credits={self.hedge_credits.tolist()}"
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
    optimizer = CowboysGPHedgeOptimizer(artifact_dir, device, seed)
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
