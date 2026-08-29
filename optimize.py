#!/usr/bin/env python3
"""COWBOYS SELFIES-VAE pCN generation tilted by parallel knowledge gradient."""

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
from torch import Tensor, nn
from torch.nn import functional as F


RDLogger.DisableLog("rdApp.*")

PAD = "<pad>"
BOS = "<bos>"
EOS = "<eos>"
UNK = "<unk>"

PROPOSAL_BATCH_SIZE = 10
LATENT_DIM = 64
FINGERPRINT_SIZE = 2048
MAX_HEAVY_ATOMS = 45

INNER_SUPPORT_SIZE = 96
FANTASY_COUNT = 16
GENERATED_POOL_TARGET = 256
GENERATED_POOL_MINIMUM = INNER_SUPPORT_SIZE + PROPOSAL_BATCH_SIZE
GENERATION_BLOCK_SIZE = 512
GENERATION_MAX_ROUNDS = 20

PCN_CHAINS = 6
PCN_STEPS = 36
PCN_DECODER_TEMPERATURE = 0.84
KG_EXPONENTIAL_TILT = 8.0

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
    """A compact SELFIES VAE with a standard-normal 64D latent prior."""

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
        self.to_mean = nn.Linear(hidden_dim, latent_dim)
        self.to_log_variance = nn.Linear(hidden_dim, latent_dim)
        self.latent_to_hidden = nn.Linear(latent_dim, hidden_dim)
        # Keeping z in every decoder input makes local pCN motion visible at
        # every SELFIES position instead of only in the initial hidden state.
        self.decoder = nn.GRU(
            embedding_dim + latent_dim,
            hidden_dim,
            batch_first=True,
        )
        self.output = nn.Linear(hidden_dim, vocab_size)
        self.latent_dim = int(latent_dim)

    def encode(
        self,
        sequences: Tensor,
        lengths: Tensor,
    ) -> tuple[Tensor, Tensor]:
        embedded = self.embedding(sequences)
        encoded, _ = self.encoder(embedded)
        final_positions = (lengths - 1).clamp_min(0).view(-1, 1, 1)
        final_positions = final_positions.expand(-1, 1, encoded.shape[-1])
        final_hidden = encoded.gather(1, final_positions).squeeze(1)
        mean = self.to_mean(final_hidden)
        log_variance = self.to_log_variance(final_hidden).clamp(-8.0, 6.0)
        return mean, log_variance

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
        finished = torch.zeros(
            batch_size,
            dtype=torch.bool,
            device=latent.device,
        )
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
            choices = torch.multinomial(
                torch.softmax(top_values, dim=-1),
                1,
            ).squeeze(1)
            following = top_indices.gather(1, choices[:, None]).squeeze(1)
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
        result: list[list[int]] = []
        for row in matrix:
            tokens: list[int] = []
            for raw_token in row.tolist():
                token = int(raw_token)
                if token == eos_id:
                    break
                tokens.append(token)
            result.append(tokens)
        return result


def reservoir_smiles(corpus: Path, limit: int, seed: int) -> list[str]:
    """Build a deterministic unlabeled training reservoir in memory."""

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
        [len(tokens) for tokens in tokenized],
        dtype=np.int32,
    )
    max_len = int(np.quantile(token_lengths, 0.99)) + 2
    max_len = min(80, max(32, max_len))
    tokenized = [
        tokens for tokens in tokenized if len(tokens) <= max_len - 2
    ]
    vocab = [PAD, BOS, EOS, UNK] + sorted(frequencies)
    token_to_id = {token: index for index, token in enumerate(vocab)}

    matrix = np.full(
        (len(tokenized), max_len),
        token_to_id[PAD],
        dtype=np.int64,
    )
    lengths = np.empty(len(tokenized), dtype=np.int64)
    for row, tokens in enumerate(tokenized):
        token_ids = [token_to_id[BOS]]
        token_ids.extend(
            token_to_id.get(token, token_to_id[UNK]) for token in tokens
        )
        token_ids.append(token_to_id[EOS])
        matrix[row, : len(token_ids)] = token_ids
        lengths[row] = len(token_ids)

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
                "standard_normal_prior": True,
                "persistent_latent_conditioning": True,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n",
        encoding="utf-8",
    )
    diagnostic(
        f"prepared frozen 64D SELFIES-VAE from {len(tokenized)} "
        "unlabeled corpus molecules"
    )


def parse_molecule(
    smiles: str,
    *,
    proposal_bounds: bool,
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
        molecule,
        canonical=True,
        isomericSmiles=True,
    )
    return canonical, molecule


def fingerprint(molecule: Chem.Mol) -> np.ndarray:
    """Radius-2 hashed Morgan counts for the structure-space GP."""

    values = MORGAN_GENERATOR.GetCountFingerprintAsNumPy(molecule)
    return np.asarray(values, dtype=np.float32)


def tanimoto_kernel(left: Tensor, right: Tensor) -> Tensor:
    intersections = left @ right.T
    left_norms = left.square().sum(dim=1, keepdim=True)
    right_norms = right.square().sum(dim=1, keepdim=True).T
    unions = (left_norms + right_norms - intersections).clamp_min(1.0e-12)
    return intersections / unions


class ExactTanimotoGP:
    """An exact, task-local GP over radius-2 Morgan count fingerprints."""

    def __init__(self) -> None:
        self.device = torch.device("cpu")
        self.train_x = torch.empty(0, FINGERPRINT_SIZE, dtype=torch.float64)
        self.cholesky = torch.empty(0, 0, dtype=torch.float64)
        self.alpha = torch.empty(0, 1, dtype=torch.float64)
        self.noise = 0.03
        self.target_mean = 0.0
        self.target_scale = 1.0

    @classmethod
    def fit(
        cls,
        features: np.ndarray,
        targets: np.ndarray,
        device: torch.device,
    ) -> "ExactTanimotoGP":
        if len(features) != len(targets) or not len(targets):
            raise ValueError("the GP requires a nonempty aligned history")
        result = cls()
        result.device = device
        result.train_x = torch.as_tensor(
            features,
            dtype=torch.float64,
            device=device,
        )
        result.target_mean = float(targets.mean())
        result.target_scale = max(float(targets.std()), 0.05)
        standardized = (targets - result.target_mean) / result.target_scale
        y = torch.as_tensor(
            standardized,
            dtype=torch.float64,
            device=device,
        )[:, None]
        gram = tanimoto_kernel(result.train_x, result.train_x)
        identity = torch.eye(len(targets), dtype=torch.float64, device=device)

        best: tuple[float, float, Tensor, Tensor] | None = None
        for nominal_noise in (0.01, 0.03, 0.08):
            noise = float(nominal_noise)
            for _ in range(6):
                covariance = gram + noise * identity
                cholesky, info = torch.linalg.cholesky_ex(covariance)
                if int(info.max().item()) == 0:
                    alpha = torch.cholesky_solve(y, cholesky)
                    negative_log_likelihood = float(
                        (
                            0.5 * (y.T @ alpha).squeeze()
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
        _, result.noise, result.cholesky, result.alpha = best
        diagnostic(
            f"tanimoto_gp labels={len(targets)} noise={result.noise:.4f} "
            f"best={float(targets.max()):.6f}"
        )
        return result

    def _query_terms(self, features: np.ndarray) -> tuple[Tensor, Tensor, Tensor]:
        query = torch.as_tensor(
            features,
            dtype=torch.float64,
            device=self.device,
        )
        cross = tanimoto_kernel(query, self.train_x)
        mean = (cross @ self.alpha).squeeze(1)
        whitened = torch.linalg.solve_triangular(
            self.cholesky,
            cross.T,
            upper=False,
        )
        return query, mean, whitened

    def predict_marginals(
        self,
        features: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        query, mean, whitened = self._query_terms(features)
        prior_diagonal = torch.diagonal(tanimoto_kernel(query, query))
        variance = (
            prior_diagonal - whitened.square().sum(dim=0)
        ).clamp_min(1.0e-9)
        return (
            mean.detach().cpu().numpy(),
            variance.detach().cpu().numpy(),
        )


def stable_cholesky(matrix: Tensor) -> Tensor:
    symmetric = 0.5 * (matrix + matrix.T)
    identity = torch.eye(
        len(symmetric),
        dtype=symmetric.dtype,
        device=symmetric.device,
    )
    jitter = 1.0e-10
    for _ in range(9):
        factor, info = torch.linalg.cholesky_ex(symmetric + jitter * identity)
        if int(info.max().item()) == 0:
            return factor
        jitter *= 10.0
    eigenvalues, eigenvectors = torch.linalg.eigh(symmetric)
    repaired = (
        eigenvectors
        @ torch.diag(eigenvalues.clamp_min(1.0e-7))
        @ eigenvectors.T
    )
    return torch.linalg.cholesky(repaired + 1.0e-8 * identity)


class ParallelKnowledgeGradient:
    """Incumbent-grounded realized-value qKG with common-random fantasies."""

    def __init__(
        self,
        gp: ExactTanimotoGP,
        support_features: np.ndarray,
        incumbent_score: float,
        rng: np.random.Generator,
    ) -> None:
        if len(support_features) != INNER_SUPPORT_SIZE:
            raise ValueError("parallel KG requires exactly 96 support molecules")
        self.gp = gp
        self.support, self.support_mean, self.support_whitened = gp._query_terms(
            support_features
        )
        self.incumbent = float(
            (incumbent_score - gp.target_mean) / gp.target_scale
        )
        if not math.isfinite(self.incumbent):
            raise ValueError("parallel KG requires a finite incumbent")
        # The pre-observation utility includes both what has actually been
        # attained and the best recommendation on the generated support.  The
        # same two alternatives, plus the realized candidate outcomes, enter
        # every post-observation fantasy below.
        self.current_value = max(
            self.incumbent,
            float(self.support_mean.max().item()),
        )
        base_normals = rng.standard_normal(
            (FANTASY_COUNT // 2, PROPOSAL_BATCH_SIZE)
        )
        antithetic = np.concatenate((base_normals, -base_normals), axis=0)
        self.normal_draws = torch.as_tensor(
            antithetic,
            dtype=torch.float64,
            device=gp.device,
        )
        self.evaluations = 0

    @torch.inference_mode()
    def score(self, features: np.ndarray) -> float:
        if len(features) != PROPOSAL_BATCH_SIZE:
            raise ValueError("parallel KG is defined on a ten-molecule batch")
        candidate, candidate_mean, candidate_whitened = self.gp._query_terms(
            features
        )
        candidate_covariance = (
            tanimoto_kernel(candidate, candidate)
            - candidate_whitened.T @ candidate_whitened
        )
        candidate_covariance = 0.5 * (
            candidate_covariance + candidate_covariance.T
        )
        observation_covariance = candidate_covariance + self.gp.noise * torch.eye(
            PROPOSAL_BATCH_SIZE,
            dtype=torch.float64,
            device=self.gp.device,
        )
        fantasy_factor = stable_cholesky(observation_covariance)

        support_candidate_covariance = (
            tanimoto_kernel(self.support, candidate)
            - self.support_whitened.T @ candidate_whitened
        )
        # If y = mu + L z, conditioning gives
        # mu_new(S) = mu(S) + Cov(S,X) L^{-T} z.  Solving this way avoids
        # explicitly forming an inverse and exactly matches the discrete qKG
        # fantasy update for the current exact GP.
        transferred = torch.linalg.solve_triangular(
            fantasy_factor,
            support_candidate_covariance.T,
            upper=False,
        )
        updated_support_means = (
            self.support_mean[None, :]
            + self.normal_draws @ transferred
        )
        # The old utility ended at the updated support maximum.  That rewards
        # information about a freshly regenerated support even when none of
        # the ten molecules charged to the oracle is itself competitive.  Use
        # the same observation fantasies for all three realizable outcomes:
        # keep the observed incumbent, take a new best directly from this
        # candidate batch, or retain the one-step updated recommendation.
        candidate_outcomes = (
            candidate_mean[None, :]
            + self.normal_draws @ fantasy_factor.T
        )
        incumbent_values = torch.full(
            (FANTASY_COUNT,),
            self.incumbent,
            dtype=torch.float64,
            device=self.gp.device,
        )
        fantasy_values = torch.maximum(
            incumbent_values,
            torch.maximum(
                candidate_outcomes.max(dim=1).values,
                updated_support_means.max(dim=1).values,
            ),
        )
        future_value = fantasy_values.mean()
        value = float((future_value - self.current_value).item())
        self.evaluations += 1
        if not math.isfinite(value):
            raise RuntimeError("parallel KG produced a non-finite value")
        return value


@dataclass(frozen=True)
class GeneratedPoint:
    latent: Tensor
    smiles: str
    features: np.ndarray
    source: str


@dataclass
class JointState:
    latents: Tensor
    smiles: list[str]
    features: np.ndarray
    kg: float


class CowboysParallelKGOptimizer:
    """Frozen-VAE COWBOYS with qKG-tilted coordinate pCN batches."""

    def __init__(
        self,
        artifact_dir: Path,
        device: torch.device,
        seed: int,
    ) -> None:
        payload = torch.load(
            artifact_dir / "selfies_vae.pt",
            map_location=device,
            weights_only=False,
        )
        config = payload["config"]
        if int(config["latent_dim"]) != LATENT_DIM:
            raise ValueError("prepared SELFIES-VAE does not have 64 latent dimensions")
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
        self,
        smiles: str,
        *,
        proposal_bounds: bool,
        remember: bool,
    ) -> tuple[str, np.ndarray] | None:
        parsed = parse_molecule(smiles, proposal_bounds=proposal_bounds)
        if parsed is None:
            return None
        canonical, molecule = parsed
        values = self.feature_cache.get(canonical)
        if values is None:
            values = fingerprint(molecule)
            if remember:
                self.feature_cache[canonical] = values
        return canonical, values

    def add_observations(self, observations: Iterable[dict[str, Any]]) -> None:
        for item in observations:
            raw = item.get("canonical_smiles", item.get("smiles", ""))
            parsed = self.feature(
                str(raw),
                proposal_bounds=False,
                remember=True,
            )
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
        self,
        smiles: Sequence[str],
    ) -> tuple[Tensor, Tensor]:
        matrix = np.full(
            (len(smiles), self.max_len),
            self.token_to_id[PAD],
            dtype=np.int64,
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
        mean, _ = self.model.encode(sequences, lengths)
        return mean

    def decode_latents(
        self,
        latents: Tensor,
        *,
        temperature: float,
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
            temperature,
        )
        smiles_output: list[str | None] = []
        feature_output: list[np.ndarray | None] = []
        for token_ids in token_rows:
            selfies_string = "".join(self.vocab[index] for index in token_ids)
            try:
                smiles = sf.decoder(selfies_string)
            except Exception:
                smiles = ""
            parsed = self.feature(
                smiles,
                proposal_bounds=True,
                remember=False,
            )
            if parsed is None:
                smiles_output.append(None)
                feature_output.append(None)
            else:
                canonical, values = parsed
                smiles_output.append(canonical)
                feature_output.append(values)
        return smiles_output, feature_output

    def fresh_generated_pool(
        self,
    ) -> tuple[list[GeneratedPoint], dict[str, int | float | str]]:
        """Regenerate unseen VAE/prior-pCN decodes for one feedback round."""

        targets = np.asarray(self.history_scores, dtype=np.float64)
        ordering = np.argsort(targets)[::-1]
        elite_smiles = [
            self.history_smiles[int(index)]
            for index in ordering[: min(12, len(ordering))]
        ]
        elite_latents = (
            self.encode_smiles(elite_smiles).detach()
            if elite_smiles
            else torch.empty((0, LATENT_DIM), device=self.device)
        )
        records: dict[str, GeneratedPoint] = {}
        stats: dict[str, int | float | str] = {
            "generated_decode_attempts": 0,
            "generated_valid_decodes": 0,
            "generated_unseen_unique": 0,
            "generated_elite_pcn": 0,
            "generated_prior_pcn": 0,
            "generation_rounds": 0,
        }

        for round_index in range(GENERATION_MAX_ROUNDS):
            anchored_count = GENERATION_BLOCK_SIZE // 2 if len(elite_latents) else 0
            prior_count = GENERATION_BLOCK_SIZE - anchored_count
            latent_blocks: list[Tensor] = []
            sources: list[str] = []
            if anchored_count:
                anchor_indices = (
                    torch.arange(anchored_count, device=self.device)
                    + round_index * anchored_count
                ) % len(elite_latents)
                anchors = elite_latents[anchor_indices]
                beta = min(0.12 + 0.045 * round_index, 0.78)
                latent_blocks.append(
                    math.sqrt(max(1.0 - beta * beta, 0.0)) * anchors
                    + beta * torch.randn_like(anchors)
                )
                sources.extend("elite_pcn" for _ in range(anchored_count))
            if prior_count:
                # beta=1 is an independence pCN draw from the frozen VAE prior.
                latent_blocks.append(
                    torch.randn(
                        (prior_count, LATENT_DIM),
                        device=self.device,
                    )
                )
                sources.extend("prior_pcn" for _ in range(prior_count))

            latents = torch.cat(latent_blocks, dim=0)
            smiles_rows, feature_rows = self.decode_latents(
                latents,
                temperature=min(0.72 + 0.025 * round_index, 1.04),
            )
            stats["generation_rounds"] = round_index + 1
            stats["generated_decode_attempts"] = int(
                stats["generated_decode_attempts"]
            ) + len(smiles_rows)
            for row, (smiles, values) in enumerate(
                zip(smiles_rows, feature_rows)
            ):
                if smiles is None or values is None:
                    continue
                stats["generated_valid_decodes"] = int(
                    stats["generated_valid_decodes"]
                ) + 1
                if smiles in self.attempted or smiles in records:
                    continue
                source = sources[row]
                records[smiles] = GeneratedPoint(
                    latent=latents[row].detach().clone(),
                    smiles=smiles,
                    features=values,
                    source=source,
                )
                key = (
                    "generated_elite_pcn"
                    if source == "elite_pcn"
                    else "generated_prior_pcn"
                )
                stats[key] = int(stats[key]) + 1
            if len(records) >= GENERATED_POOL_TARGET:
                break

        pool = list(records.values())
        stats["generated_unseen_unique"] = len(pool)
        if len(pool) < GENERATED_POOL_MINIMUM:
            raise RuntimeError(
                "frozen SELFIES-VAE could not regenerate 96 support and ten "
                "state molecules within the bounded decode budget"
            )
        return pool, stats

    def select_inner_support(
        self,
        pool: Sequence[GeneratedPoint],
        gp: ExactTanimotoGP,
    ) -> tuple[list[GeneratedPoint], list[GeneratedPoint]]:
        """Choose a fresh 96-point discrete inner-max support."""

        features = np.stack([point.features for point in pool])
        means, variances = gp.predict_marginals(features)
        deviations = np.sqrt(np.maximum(variances, 1.0e-12))
        selected: list[int] = []
        selected_set: set[int] = set()
        # Equal blocks at four optimism levels cover both the incumbent's
        # posterior-mean neighborhood and places a fantasy could make optimal.
        for optimism in (0.0, 0.5, 1.5, 3.0):
            order = np.argsort(means + optimism * deviations)[::-1]
            added = 0
            for raw_index in order:
                index = int(raw_index)
                if index in selected_set:
                    continue
                selected.append(index)
                selected_set.add(index)
                added += 1
                if added == INNER_SUPPORT_SIZE // 4:
                    break
        if len(selected) < INNER_SUPPORT_SIZE:
            order = np.argsort(means + deviations)[::-1]
            for raw_index in order:
                index = int(raw_index)
                if index in selected_set:
                    continue
                selected.append(index)
                selected_set.add(index)
                if len(selected) == INNER_SUPPORT_SIZE:
                    break
        if len(selected) != INNER_SUPPORT_SIZE:
            raise RuntimeError("could not form the exact 96-molecule KG support")
        support = [pool[index] for index in selected]
        # The inner support is a recommendation domain, not a consumed pool.
        # Its molecules remain unseen and may also seed the qKG batch, as in
        # the reference qKG union of sampled points and discrete inner points.
        seed_pool = list(pool)
        if len(seed_pool) < PROPOSAL_BATCH_SIZE:
            raise RuntimeError("too few generated molecules remain for joint pCN")
        return support, seed_pool

    def initial_joint_states(
        self,
        seed_pool: Sequence[GeneratedPoint],
        kg: ParallelKnowledgeGradient,
    ) -> list[JointState]:
        states: list[JointState] = []
        for _ in range(PCN_CHAINS):
            selected = self.rng.choice(
                len(seed_pool),
                size=PROPOSAL_BATCH_SIZE,
                replace=False,
            )
            points = [seed_pool[int(index)] for index in selected]
            features = np.stack([point.features for point in points])
            states.append(
                JointState(
                    latents=torch.stack([point.latent for point in points]),
                    smiles=[point.smiles for point in points],
                    features=features,
                    kg=kg.score(features),
                )
            )
        return states

    def emit_generation_stats(
        self,
        stats: dict[str, int | float | str],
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
        # suggest is called only after init or observe, so this is a complete
        # exact task-local refit after every accepted feedback batch.
        gp = ExactTanimotoGP.fit(training_features, targets, self.device)

        generated_pool, stats = self.fresh_generated_pool()
        support, seed_pool = self.select_inner_support(generated_pool, gp)
        support_features = np.stack([point.features for point in support])
        kg = ParallelKnowledgeGradient(
            gp,
            support_features,
            float(targets.max()),
            self.rng,
        )
        states = self.initial_joint_states(seed_pool, kg)

        trace: dict[tuple[str, ...], float] = {}

        def archive(state: JointState) -> None:
            names = tuple(state.smiles)
            if (
                len(names) != PROPOSAL_BATCH_SIZE
                or len(set(names)) != PROPOSAL_BATCH_SIZE
                or any(name in self.attempted for name in names)
            ):
                return
            previous = trace.get(names)
            if previous is None or state.kg > previous:
                trace[names] = state.kg

        for state in states:
            archive(state)

        betas = np.linspace(0.08, 0.34, PCN_CHAINS, dtype=np.float64)
        proposed = 0
        valid_proposed = 0
        accepted_total = 0
        duplicate_rejections = 0
        invalid_rejections = 0

        for step_index in range(PCN_STEPS):
            coordinates: list[int] = []
            proposal_latents: list[Tensor] = []
            for chain, state in enumerate(states):
                coordinate = (step_index + chain) % PROPOSAL_BATCH_SIZE
                beta = float(betas[chain])
                proposal = (
                    math.sqrt(max(1.0 - beta * beta, 0.0))
                    * state.latents[coordinate]
                    + beta * torch.randn_like(state.latents[coordinate])
                )
                coordinates.append(coordinate)
                proposal_latents.append(proposal)

            proposal_smiles, proposal_features = self.decode_latents(
                torch.stack(proposal_latents),
                temperature=PCN_DECODER_TEMPERATURE,
            )
            accepted = np.zeros(PCN_CHAINS, dtype=bool)
            for chain, state in enumerate(states):
                proposed += 1
                smiles = proposal_smiles[chain]
                values = proposal_features[chain]
                if smiles is None or values is None:
                    invalid_rejections += 1
                    continue
                coordinate = coordinates[chain]
                occupied = set(state.smiles)
                occupied.discard(state.smiles[coordinate])
                if (
                    smiles in self.attempted
                    or smiles in occupied
                ):
                    duplicate_rejections += 1
                    continue
                valid_proposed += 1
                candidate_features = state.features.copy()
                candidate_features[coordinate] = values
                candidate_kg = kg.score(candidate_features)
                log_ratio = KG_EXPONENTIAL_TILT * (candidate_kg - state.kg)
                log_uniform = math.log(max(float(self.rng.random()), 1.0e-300))
                if log_uniform >= min(0.0, log_ratio):
                    continue
                state.latents[coordinate] = proposal_latents[chain]
                state.smiles[coordinate] = smiles
                state.features[coordinate] = values
                state.kg = candidate_kg
                accepted[chain] = True
                accepted_total += 1

            learning_rate = 0.35 * ((step_index + 1) ** -0.6)
            betas = np.clip(
                betas
                * np.exp(learning_rate * (accepted.astype(float) - 0.234)),
                0.025,
                0.70,
            )
            for state in states:
                archive(state)

        if not trace:
            raise RuntimeError("qKG-tilted pCN produced no valid ten-state trace")
        chosen_tuple, selected_kg = max(trace.items(), key=lambda item: item[1])
        chosen = list(chosen_tuple)
        if (
            len(chosen) != PROPOSAL_BATCH_SIZE
            or len(set(chosen)) != PROPOSAL_BATCH_SIZE
            or any(name in self.attempted for name in chosen)
        ):
            raise RuntimeError("qKG-tilted pCN failed to form a unique batch of ten")
        self.attempted.update(chosen)

        stats["path"] = (
            "incumbent_grounded_realized_value_parallel_kg_coordinate_pcn"
        )
        stats["inner_support_size"] = INNER_SUPPORT_SIZE
        stats["fantasies"] = FANTASY_COUNT
        stats["antithetic_pairs"] = FANTASY_COUNT // 2
        stats["common_random_numbers"] = 1
        stats["joint_state_size"] = PROPOSAL_BATCH_SIZE
        stats["pcn_chains"] = PCN_CHAINS
        stats["pcn_steps"] = PCN_STEPS
        stats["pcn_coordinate_proposals"] = proposed
        stats["pcn_valid_coordinate_proposals"] = valid_proposed
        stats["pcn_accepted_coordinates"] = accepted_total
        stats["pcn_duplicate_coordinate_rejections"] = duplicate_rejections
        stats["pcn_invalid_coordinate_rejections"] = invalid_rejections
        stats["pcn_trace_batches"] = len(trace)
        stats["pcn_acceptance"] = accepted_total / max(proposed, 1)
        stats["kg_evaluations"] = kg.evaluations
        stats["selected_parallel_kg"] = float(selected_kg)
        stats["selected_realized_value_qkg"] = float(selected_kg)
        stats["qkg_incumbent_in_fantasy_max"] = 1
        stats["qkg_candidate_outcomes_in_fantasy_max"] = 1
        stats["qkg_updated_support_in_fantasy_max"] = 1
        stats["qkg_incumbent_standardized"] = float(kg.incumbent)
        stats["qkg_current_value"] = float(kg.current_value)
        stats["kg_exponential_tilt"] = KG_EXPONENTIAL_TILT
        self.emit_generation_stats(stats)
        diagnostic(
            f"realized_value_parallel_kg_pcn labels={len(targets)} "
            f"support=96 fantasies=16 "
            f"trace_batches={len(trace)} "
            f"acceptance={accepted_total / max(proposed, 1):.3f}"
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
            {"type": "suggest", "smiles": smiles},
            separators=(",", ":"),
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
    optimizer = CowboysParallelKGOptimizer(artifact_dir, device, seed)
    initial = first.get("initial_observations")
    if not isinstance(initial, list):
        raise ValueError("init.initial_observations must be a list")
    optimizer.add_observations(initial)
    remaining = int(first.get("budget_remaining", 0))

    while True:
        if remaining <= 0:
            terminal = read_message()
            if terminal is None or terminal.get("type") != "stop":
                raise ValueError("expected stop after budget exhaustion")
            return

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
