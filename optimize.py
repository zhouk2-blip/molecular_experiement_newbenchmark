#!/usr/bin/env python3
"""Adaptive fingerprint trust-region COWBOYS molecular optimization.

An unlabeled SELFIES sequence VAE supplies a fixed standard-normal molecular
prior.  At run time, four fingerprint-diverse scored elites center adaptive
Morgan-count Tanimoto trust regions.  Each region fits its own exact Tanimoto
GP and owns persistent pCN chains targeting local log probability of
improvement.  Accepted, unseen decoder states form de novo candidate sets; a
fresh posterior Thompson draw across all regional sets allocates every batch.

The COWBOYS loop follows the official ROTLSC implementation:
https://github.com/henrymoss/ROTLSC/blob/main/cowboys.py
The multi-region allocation and success/failure updates follow official TuRBO-m:
https://github.com/uber-research/TuRBO/blob/master/turbo/turbo_m.py
Corpus molecules are used only for unsupervised VAE preparation and are never
retained as, retrieved as, or selected from a proposal pool.
"""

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
PREP_EPOCHS = 4
PREP_BATCH_SIZE = 512

FINGERPRINT_SIZE = 2048
FINGERPRINT_RADIUS = 3
N_REGIONS = 4
CHAINS_PER_REGION = 6
INITIAL_REGION_RADIUS = 0.40
MIN_REGION_RADIUS = 0.10
MAX_REGION_RADIUS = 0.80
SUCCESS_TOLERANCE = 2
FAILURE_TOLERANCE = 3
MIN_PCN_STEPS = 32
MAX_PCN_STEPS = 72
PCN_POOL_TARGET = 28
COLLAPSE_POOL_SIZE = 4
THOMPSON_POOL_LIMIT = 48
PROPOSAL_BATCH_SIZE = 10
MAX_HEAVY_ATOMS = 48

MORGAN_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(
    radius=FINGERPRINT_RADIUS,
    fpSize=FINGERPRINT_SIZE,
    includeChirality=True,
)


def diagnostic(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    cores = max(1, min(6, int(os.environ.get("HACO_CPU_CORES", "6"))))
    torch.set_num_threads(cores)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = True


def cuda_device(public_device: str) -> torch.device:
    if public_device != "cuda":
        raise ValueError("this candidate requires --device cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("the assigned CUDA device is unavailable")
    return torch.device("cuda:0")


class SelfiesVAE(nn.Module):
    """Compact sequence VAE whose decoder is the de novo molecular prior."""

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
        return self.to_mu(state), self.to_logvar(state).clamp(-8.0, 6.0)

    def decode_teacher(self, latent: Tensor, decoder_tokens: Tensor) -> Tensor:
        embedded = self.embedding(decoder_tokens)
        context = latent[:, None, :].expand(-1, decoder_tokens.shape[1], -1)
        hidden = torch.tanh(self.decoder_initial(latent))[None, :, :]
        decoded, _ = self.decoder(torch.cat((embedded, context), dim=-1), hidden)
        return self.output(decoded)

    def forward(self, tokens: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        mean, log_variance = self.encode(tokens)
        latent = mean + torch.randn_like(mean) * torch.exp(0.5 * log_variance)
        logits = self.decode_teacher(latent, tokens[:, :-1])
        return logits, mean, log_variance

    @torch.inference_mode()
    def decode_latents(
        self,
        latent: Tensor,
        index_to_token: Sequence[str],
        *,
        stochastic: bool,
        temperature: float = 0.85,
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
                width = min(14, logits.shape[1])
                values, indices = torch.topk(
                    logits / max(float(temperature), 0.25), width, dim=1
                )
                local = torch.multinomial(torch.softmax(values, dim=1), 1)
                following = indices.gather(1, local).squeeze(1)
            else:
                following = logits.argmax(dim=1)
            following = torch.where(
                finished, torch.full_like(following, EOS), following
            )
            generated.append(following)
            finished |= following == EOS
            previous = following
            if bool(finished.all()):
                break

        rows = torch.stack(generated, dim=1).cpu().tolist()
        decoded_smiles: list[str | None] = []
        for row in rows:
            pieces: list[str] = []
            for token_id in row:
                if token_id == EOS:
                    break
                if len(SPECIAL_TOKENS) <= token_id < len(index_to_token):
                    pieces.append(index_to_token[token_id])
            if not pieces:
                decoded_smiles.append(None)
                continue
            try:
                decoded_smiles.append(sf.decoder("".join(pieces)))
            except Exception:
                decoded_smiles.append(None)
        return decoded_smiles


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


def selfies_tokens(smiles: str) -> list[str] | None:
    try:
        tokens = list(sf.split_selfies(sf.encoder(smiles)))
    except Exception:
        return None
    if not 2 <= len(tokens) <= MAX_SEQUENCE_LENGTH - 2:
        return None
    return tokens


def prepare_mode(
    corpus: Path, artifact_dir: Path, seed: int, public_device: str
) -> int:
    """Learn only an unlabeled SELFIES prior and publish it in artifact_dir."""

    device = cuda_device(public_device)
    seed_everything(seed)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    diagnostic("prepare: sampling unlabeled corpus for SELFIES-VAE")
    sampled = reservoir_sample(corpus, PREP_RESERVOIR_SIZE, rng)
    tokenized: list[list[str]] = []
    counts: Counter[str] = Counter()
    for smiles in sampled:
        tokens = selfies_tokens(smiles)
        if tokens is None:
            continue
        tokenized.append(tokens)
        counts.update(tokens)
    if len(tokenized) < 10_000:
        raise RuntimeError("too few corpus molecules can be represented as SELFIES")
    rng.shuffle(tokenized)
    tokenized = tokenized[:PREP_TRAIN_SIZE]

    ordered_tokens = sorted(counts, key=lambda token: (-counts[token], token))
    index_to_token = list(SPECIAL_TOKENS) + ordered_tokens
    token_to_index = {token: index for index, token in enumerate(index_to_token)}
    sequences = np.full(
        (len(tokenized), MAX_SEQUENCE_LENGTH), PAD, dtype=np.int64
    )
    for row, tokens in enumerate(tokenized):
        ids = [token_to_index.get(token, UNK) for token in tokens]
        sequence = [BOS, *ids, EOS]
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
                logits, mean, log_variance = model(batch)
                reconstruction = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    batch[:, 1:].reshape(-1),
                    ignore_index=PAD,
                )
                kl = -0.5 * torch.mean(
                    torch.sum(
                        1.0 + log_variance - mean.square() - log_variance.exp(),
                        dim=1,
                    )
                    / LATENT_DIM
                )
                annealing = min(1.0, 4.0 * (step + 1) / max(1, total_steps))
                loss = reconstruction + 0.04 * annealing * kl
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
            running_loss += float(loss.detach())
            batches += 1
            step += 1
        diagnostic(
            f"prepare: epoch={epoch + 1}/{PREP_EPOCHS} "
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
        "training_steps": step,
        "seed": int(seed),
    }
    (artifact_dir / "vae_config.json").write_text(
        json.dumps(configuration, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    diagnostic(
        f"prepare: complete molecules={len(sequences)} steps={step} device=cuda:0"
    )
    return 0


def canonical_molecule(smiles: str | None) -> tuple[str, Chem.Mol] | None:
    """Return a stable evaluator-compatible canonical identity."""

    if not smiles or "." in smiles:
        return None
    text = str(smiles)
    molecule: Chem.Mol | None = None
    try:
        for _ in range(3):
            molecule = Chem.MolFromSmiles(text)
            if molecule is None:
                return None
            canonical = Chem.MolToSmiles(
                molecule, canonical=True, isomericSmiles=True
            )
            if canonical == text:
                break
            text = canonical
        molecule = Chem.MolFromSmiles(text)
    except Exception:
        return None
    if molecule is None or len(Chem.GetMolFrags(molecule)) != 1:
        return None
    heavy_atoms = molecule.GetNumHeavyAtoms()
    if not 3 <= heavy_atoms <= MAX_HEAVY_ATOMS:
        return None
    if abs(Chem.GetFormalCharge(molecule)) > 2:
        return None
    canonical = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
    return canonical, molecule


def morgan_count_fingerprint(molecule: Chem.Mol) -> np.ndarray:
    return MORGAN_GENERATOR.GetCountFingerprintAsNumPy(molecule).astype(
        np.float32, copy=False
    )


def tanimoto_numpy(first: np.ndarray, second: np.ndarray) -> np.ndarray:
    first_rows = np.atleast_2d(first).astype(np.float32, copy=False)
    second_rows = np.atleast_2d(second).astype(np.float32, copy=False)
    intersection = first_rows @ second_rows.T
    first_norm = np.square(first_rows).sum(axis=1, keepdims=True)
    second_norm = np.square(second_rows).sum(axis=1, keepdims=True).T
    denominator = np.maximum(first_norm + second_norm - intersection, 1e-8)
    return intersection / denominator


def tanimoto_tensor(first: Tensor, second: Tensor) -> Tensor:
    intersection = first @ second.transpose(0, 1)
    first_norm = first.square().sum(dim=1, keepdim=True)
    second_norm = second.square().sum(dim=1, keepdim=True).transpose(0, 1)
    denominator = (first_norm + second_norm - intersection).clamp_min(1e-8)
    return intersection / denominator


class LocalExactTanimotoGP:
    """Exact GP on the scored observations inside one fingerprint region."""

    def __init__(
        self,
        train_features: np.ndarray,
        train_scores: np.ndarray,
        incumbent: float,
        device: torch.device,
    ) -> None:
        if len(train_features) == 0 or len(train_features) != len(train_scores):
            raise ValueError("a local GP requires matching nonempty training arrays")
        self.device = device
        self.train_x = torch.as_tensor(
            train_features, dtype=torch.float32, device=device
        )
        self.raw_mean = float(np.mean(train_scores))
        self.raw_scale = max(float(np.std(train_scores)), 0.06)
        self.incumbent = float(incumbent)
        normalized = torch.as_tensor(
            (train_scores - self.raw_mean) / self.raw_scale,
            dtype=torch.float32,
            device=device,
        )
        self.noise = 0.10
        kernel = tanimoto_tensor(self.train_x, self.train_x)
        identity = torch.eye(len(self.train_x), dtype=torch.float32, device=device)
        jitter = 1e-5
        for _ in range(8):
            factor, info = torch.linalg.cholesky_ex(
                kernel + (self.noise**2 + jitter) * identity
            )
            if int(info.max()) == 0:
                break
            jitter *= 10.0
        else:
            raise RuntimeError("could not stabilize a local Tanimoto GP")
        self.factor = factor
        self.alpha = torch.cholesky_solve(normalized[:, None], factor)[:, 0]

    def _predict_tensor(self, query: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        cross = tanimoto_tensor(query, self.train_x)
        normalized_mean = cross @ self.alpha
        solved = torch.linalg.solve_triangular(
            self.factor, cross.transpose(0, 1), upper=False
        )
        normalized_variance = (1.0 - solved.square().sum(dim=0)).clamp_min(1e-5)
        mean = self.raw_mean + self.raw_scale * normalized_mean
        variance = self.raw_scale**2 * normalized_variance + 1e-5
        return mean, variance, solved

    def predict(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        query = torch.as_tensor(features, dtype=torch.float32, device=self.device)
        mean, variance, _ = self._predict_tensor(query)
        return (
            mean.detach().cpu().numpy().astype(np.float64),
            variance.detach().cpu().numpy().astype(np.float64),
        )

    def log_probability_improvement(
        self, features: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        query = torch.as_tensor(features, dtype=torch.float32, device=self.device)
        mean, variance, _ = self._predict_tensor(query)
        threshold = self.incumbent + 1e-4
        standardized = (mean - threshold) / variance.sqrt()
        log_pi = torch.special.log_ndtr(standardized).clamp(min=-60.0, max=0.0)
        return (
            log_pi.detach().cpu().numpy().astype(np.float64),
            mean.detach().cpu().numpy().astype(np.float64),
            variance.detach().cpu().numpy().astype(np.float64),
        )

    def posterior_draws(self, features: np.ndarray, draws: int) -> np.ndarray:
        query = torch.as_tensor(features, dtype=torch.float32, device=self.device)
        mean, _, solved = self._predict_tensor(query)
        prior = tanimoto_tensor(query, query)
        covariance = self.raw_scale**2 * (
            prior - solved.transpose(0, 1) @ solved
        )
        covariance = 0.5 * (covariance + covariance.transpose(0, 1))
        identity = torch.eye(len(query), dtype=torch.float32, device=self.device)
        jitter = 1e-5
        for _ in range(7):
            factor, info = torch.linalg.cholesky_ex(covariance + jitter * identity)
            if int(info.max()) == 0:
                noise = torch.randn(
                    (len(query), draws), dtype=torch.float32, device=self.device
                )
                samples = mean[:, None] + factor @ noise
                return samples.detach().cpu().numpy().astype(np.float64)
            jitter *= 10.0
        # A diagonal exact-marginal draw is a stable fallback for numerically
        # duplicate fingerprints; it is still drawn from this GP's marginals.
        marginal = torch.diagonal(covariance).clamp_min(1e-6).sqrt()
        samples = mean[:, None] + marginal[:, None] * torch.randn(
            (len(query), draws), dtype=torch.float32, device=self.device
        )
        return samples.detach().cpu().numpy().astype(np.float64)


@dataclass
class RegionState:
    index: int
    center_smiles: str
    center_score: float
    center_fingerprint: np.ndarray
    radius: float
    latents: Tensor
    betas: np.ndarray
    successes: int = 0
    failures: int = 0
    restarts: int = 0


@dataclass
class GeneratedCandidate:
    smiles: str
    region: int
    latent: Tensor
    log_pi: float
    distance: float


class AdaptiveTrustRegionCOWBOYS:
    """Four persistent local-LogPI pCN samplers with TuRBO allocation."""

    def __init__(
        self,
        model: SelfiesVAE,
        index_to_token: Sequence[str],
        device: torch.device,
        seed: int,
        initial_observations: Sequence[dict[str, Any]],
    ) -> None:
        self.model = model
        self.model.eval()
        self.index_to_token = list(index_to_token)
        self.token_to_index = {
            token: index for index, token in enumerate(self.index_to_token)
        }
        self.device = device
        self.rng = np.random.default_rng(seed + 1709)
        self.history_smiles: list[str] = []
        self.history_scores: list[float] = []
        self.history_index: dict[str, int] = {}
        self.fingerprint_cache: dict[str, np.ndarray] = {}
        self.seen: set[str] = set()
        self.pending: dict[str, GeneratedCandidate] = {}
        self.pending_baselines: dict[int, float] = {}
        self.batch_number = 0

        for observation in initial_observations:
            parsed = canonical_molecule(str(observation.get("smiles", "")))
            if parsed is None:
                raise ValueError("an initial observation contains an invalid molecule")
            canonical, molecule = parsed
            score = float(observation["score"])
            if canonical in self.history_index or not math.isfinite(score):
                raise ValueError("initial observations must be finite and unique")
            self.history_index[canonical] = len(self.history_smiles)
            self.history_smiles.append(canonical)
            self.history_scores.append(score)
            self.fingerprint_cache[canonical] = morgan_count_fingerprint(molecule)
            self.seen.add(canonical)
        if len(self.history_smiles) != 10:
            raise ValueError("exactly ten initial observations are required")

        centers = self._select_initial_centers()
        self.regions = [
            self._new_region(index, center_index)
            for index, center_index in enumerate(centers)
        ]

    def _fingerprint(self, smiles: str) -> np.ndarray:
        cached = self.fingerprint_cache.get(smiles)
        if cached is not None:
            return cached
        parsed = canonical_molecule(smiles)
        if parsed is None:
            raise ValueError("cannot fingerprint an invalid molecule")
        canonical, molecule = parsed
        fingerprint = morgan_count_fingerprint(molecule)
        self.fingerprint_cache[canonical] = fingerprint
        if canonical != smiles:
            self.fingerprint_cache[smiles] = fingerprint
        return fingerprint

    def _select_initial_centers(self) -> list[int]:
        scores = np.asarray(self.history_scores, dtype=np.float64)
        ranking = list(np.argsort(scores)[::-1])
        elite = ranking[: min(len(ranking), max(2 * N_REGIONS, N_REGIONS))]
        selected = [int(elite[0])]
        fingerprints = np.stack(
            [self._fingerprint(smiles) for smiles in self.history_smiles]
        )
        while len(selected) < N_REGIONS:
            best_index = -1
            best_utility = -math.inf
            for rank_position, candidate in enumerate(elite):
                candidate = int(candidate)
                if candidate in selected:
                    continue
                similarity = tanimoto_numpy(
                    fingerprints[candidate], fingerprints[selected]
                ).max()
                distance = 1.0 - float(similarity)
                rank_bonus = 1.0 - rank_position / max(1, len(elite) - 1)
                utility = distance + 0.12 * rank_bonus
                if utility > best_utility:
                    best_utility = utility
                    best_index = candidate
            if best_index < 0:
                for candidate in ranking:
                    if int(candidate) not in selected:
                        best_index = int(candidate)
                        break
            selected.append(best_index)
        return selected

    def _tokens_for_smiles(self, smiles: Sequence[str]) -> Tensor:
        matrix = np.full(
            (len(smiles), self.model.max_length), PAD, dtype=np.int64
        )
        for row, molecule in enumerate(smiles):
            tokens = selfies_tokens(molecule) or []
            ids = [self.token_to_index.get(token, UNK) for token in tokens]
            ids = ids[: self.model.max_length - 2]
            sequence = [BOS, *ids, EOS]
            matrix[row, : len(sequence)] = sequence
        return torch.as_tensor(matrix, dtype=torch.long, device=self.device)

    @torch.inference_mode()
    def _encode_smiles(self, smiles: Sequence[str]) -> Tensor:
        means, _ = self.model.encode(self._tokens_for_smiles(smiles))
        return means

    def _seed_region_chains(self, center_smiles: str) -> tuple[Tensor, np.ndarray]:
        anchor = self._encode_smiles([center_smiles]).repeat(CHAINS_PER_REGION, 1)
        scales = torch.linspace(
            0.03,
            0.18,
            CHAINS_PER_REGION,
            dtype=anchor.dtype,
            device=self.device,
        )[:, None]
        latents = torch.sqrt(1.0 - scales.square()) * anchor
        latents = latents + scales * torch.randn_like(anchor)
        betas = np.linspace(0.08, 0.34, CHAINS_PER_REGION, dtype=np.float64)
        return latents, betas

    def _new_region(self, index: int, history_index: int) -> RegionState:
        smiles = self.history_smiles[history_index]
        latents, betas = self._seed_region_chains(smiles)
        return RegionState(
            index=index,
            center_smiles=smiles,
            center_score=float(self.history_scores[history_index]),
            center_fingerprint=self._fingerprint(smiles).copy(),
            radius=INITIAL_REGION_RADIUS,
            latents=latents,
            betas=betas,
        )

    def _distant_scored_elite(self, region_index: int) -> int:
        scores = np.asarray(self.history_scores, dtype=np.float64)
        ranking = list(np.argsort(scores)[::-1])
        elite_count = min(len(ranking), max(12, int(math.ceil(0.40 * len(ranking)))))
        elite = [int(index) for index in ranking[:elite_count]]
        other_centers = [
            region.center_fingerprint
            for region in self.regions
            if region.index != region_index
        ]
        other_smiles = {
            region.center_smiles
            for region in self.regions
            if region.index != region_index
        }
        low = float(scores.min())
        span = max(float(scores.max() - low), 1e-8)
        best = elite[0]
        best_utility = -math.inf
        for candidate in elite:
            smiles = self.history_smiles[candidate]
            if smiles in other_smiles and len(elite) > N_REGIONS:
                continue
            fingerprint = self._fingerprint(smiles)
            if other_centers:
                similarity = tanimoto_numpy(
                    fingerprint, np.stack(other_centers)
                ).max()
                distance = 1.0 - float(similarity)
            else:
                distance = 1.0
            score_quality = (float(scores[candidate]) - low) / span
            utility = distance + 0.18 * score_quality
            if utility > best_utility:
                best_utility = utility
                best = candidate
        return int(best)

    def _restart_region(self, region_index: int, reason: str) -> None:
        region = self.regions[region_index]
        chosen = self._distant_scored_elite(region_index)
        center = self.history_smiles[chosen]
        latents, betas = self._seed_region_chains(center)
        region.center_smiles = center
        region.center_score = float(self.history_scores[chosen])
        region.center_fingerprint = self._fingerprint(center).copy()
        region.radius = INITIAL_REGION_RADIUS
        region.latents = latents
        region.betas = betas
        region.successes = 0
        region.failures = 0
        region.restarts += 1
        diagnostic(
            f"region={region_index} restart={region.restarts} reason={reason} "
            f"radius={region.radius:.2f} center_score={region.center_score:.6f}"
        )

    def _fit_region_gp(self, region: RegionState) -> LocalExactTanimotoGP:
        all_features = np.stack(
            [self._fingerprint(smiles) for smiles in self.history_smiles]
        )
        similarity = tanimoto_numpy(
            all_features, region.center_fingerprint[None, :]
        )[:, 0]
        distances = 1.0 - similarity
        local_indices = np.flatnonzero(distances <= region.radius + 1e-8)
        if len(local_indices) == 0:
            local_indices = np.asarray(
                [self.history_index[region.center_smiles]], dtype=np.int64
            )
        local_scores = np.asarray(self.history_scores, dtype=np.float64)[local_indices]
        incumbent = max(region.center_score, float(local_scores.max()))
        return LocalExactTanimotoGP(
            all_features[local_indices], local_scores, incumbent, self.device
        )

    def _fit_all_regions(self) -> list[LocalExactTanimotoGP]:
        return [self._fit_region_gp(region) for region in self.regions]

    def _decode_and_canonicalize(
        self, latents: Tensor, *, stochastic: bool, temperature: float
    ) -> list[str | None]:
        decoded = self.model.decode_latents(
            latents,
            self.index_to_token,
            stochastic=stochastic,
            temperature=temperature,
        )
        output: list[str | None] = []
        for smiles in decoded:
            parsed = canonical_molecule(smiles)
            if parsed is None:
                output.append(None)
                continue
            canonical, molecule = parsed
            if canonical not in self.fingerprint_cache:
                self.fingerprint_cache[canonical] = morgan_count_fingerprint(molecule)
            output.append(canonical)
        return output

    def _state_targets(
        self,
        smiles: Sequence[str | None],
        owners: np.ndarray,
        gps: Sequence[LocalExactTanimotoGP],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        targets = np.full(len(smiles), -90.0, dtype=np.float64)
        distances = np.full(len(smiles), np.inf, dtype=np.float64)
        inside = np.zeros(len(smiles), dtype=bool)
        for region_index in sorted(set(owners.tolist())):
            positions = [
                index
                for index, owner in enumerate(owners)
                if int(owner) == region_index and smiles[index] is not None
            ]
            if not positions:
                continue
            features = np.stack(
                [self._fingerprint(str(smiles[index])) for index in positions]
            )
            region = self.regions[region_index]
            similarities = tanimoto_numpy(
                features, region.center_fingerprint[None, :]
            )[:, 0]
            local_distances = 1.0 - similarities
            for position, distance in zip(positions, local_distances):
                distances[position] = float(distance)
                if distance > region.radius + 1e-8:
                    targets[position] = -72.0 - 18.0 * float(
                        distance - region.radius
                    )
            local_mask = local_distances <= region.radius + 1e-8
            if bool(local_mask.any()):
                local_positions = np.asarray(positions, dtype=np.int64)[local_mask]
                log_pi, _, _ = gps[region_index].log_probability_improvement(
                    features[local_mask]
                )
                targets[local_positions] = log_pi
                inside[local_positions] = True
        return targets, distances, inside

    def _sample_pcn_pools(
        self,
        gps: Sequence[LocalExactTanimotoGP],
        region_indices: Sequence[int],
        *,
        target_size: int = PCN_POOL_TARGET,
        max_steps: int = MAX_PCN_STEPS,
    ) -> tuple[dict[int, dict[str, GeneratedCandidate]], dict[int, int]]:
        active = [int(index) for index in region_indices]
        owners = np.repeat(np.asarray(active, dtype=np.int64), CHAINS_PER_REGION)
        latents = torch.cat([self.regions[index].latents for index in active], dim=0)
        betas = np.concatenate([self.regions[index].betas for index in active])
        current_smiles = self._decode_and_canonicalize(
            latents, stochastic=False, temperature=0.80
        )
        current_targets, _, _ = self._state_targets(current_smiles, owners, gps)
        pools: dict[int, dict[str, GeneratedCandidate]] = {
            index: {} for index in active
        }
        local_unique: dict[int, set[str]] = {index: set() for index in active}
        chain_accepts = np.zeros(len(latents), dtype=np.int64)

        for step in range(max_steps):
            beta_tensor = torch.as_tensor(
                betas, dtype=latents.dtype, device=self.device
            )[:, None]
            proposal = torch.sqrt(1.0 - beta_tensor.square()) * latents
            proposal = proposal + beta_tensor * torch.randn_like(latents)
            stochastic = step >= 3
            temperature = min(1.02, 0.78 + 0.0035 * step)
            proposal_smiles = self._decode_and_canonicalize(
                proposal, stochastic=stochastic, temperature=temperature
            )
            proposal_targets, distances, proposal_inside = self._state_targets(
                proposal_smiles, owners, gps
            )
            log_ratio = np.minimum(proposal_targets - current_targets, 0.0)
            log_uniform = np.log(self.rng.random(len(latents)).clip(1e-300, 1.0))
            accepted = log_uniform < log_ratio
            if bool(accepted.any()):
                accepted_tensor = torch.as_tensor(accepted, device=self.device)
                latents[accepted_tensor] = proposal[accepted_tensor]
                for chain in np.flatnonzero(accepted):
                    chain = int(chain)
                    chain_accepts[chain] += 1
                    current_smiles[chain] = proposal_smiles[chain]
                    current_targets[chain] = proposal_targets[chain]
                    candidate_smiles = proposal_smiles[chain]
                    if not proposal_inside[chain] or candidate_smiles is None:
                        continue
                    region_index = int(owners[chain])
                    local_unique[region_index].add(candidate_smiles)
                    if step < 5 or candidate_smiles in self.seen:
                        continue
                    candidate = GeneratedCandidate(
                        smiles=candidate_smiles,
                        region=region_index,
                        latent=proposal[chain].detach().clone(),
                        log_pi=float(proposal_targets[chain]),
                        distance=float(distances[chain]),
                    )
                    previous = pools[region_index].get(candidate_smiles)
                    if previous is None or candidate.log_pi > previous.log_pi:
                        pools[region_index][candidate_smiles] = candidate

            acceptance_probability = np.exp(log_ratio)
            adaptation = (
                0.45
                * ((step + 1) ** -0.6)
                * (acceptance_probability - 0.234)
            )
            betas = np.clip(betas * np.exp(adaptation), 0.025, 0.85)
            if step + 1 >= MIN_PCN_STEPS and all(
                len(pools[index]) >= target_size for index in active
            ):
                break

        offset = 0
        for region_index in active:
            following = offset + CHAINS_PER_REGION
            self.regions[region_index].latents = latents[offset:following].clone()
            self.regions[region_index].betas = betas[offset:following].copy()
            offset = following

        trace_sizes = {index: len(local_unique[index]) for index in active}
        acceptance_text = []
        offset = 0
        for region_index in active:
            following = offset + CHAINS_PER_REGION
            rate = float(chain_accepts[offset:following].sum()) / max(
                1, CHAINS_PER_REGION * max_steps
            )
            acceptance_text.append(
                f"r{region_index}:pool={len(pools[region_index])},"
                f"trace={trace_sizes[region_index]},accept={rate:.3f}"
            )
            offset = following
        diagnostic("pCN " + " ".join(acceptance_text))
        return pools, trace_sizes

    @staticmethod
    def _merge_pools(
        destination: dict[int, dict[str, GeneratedCandidate]],
        source: dict[int, dict[str, GeneratedCandidate]],
    ) -> None:
        for region_index, candidates in source.items():
            target = destination.setdefault(region_index, {})
            for smiles, candidate in candidates.items():
                previous = target.get(smiles)
                if previous is None or candidate.log_pi > previous.log_pi:
                    target[smiles] = candidate

    @staticmethod
    def _unique_pool_size(
        pools: dict[int, dict[str, GeneratedCandidate]]
    ) -> int:
        return len(
            {
                smiles
                for candidates in pools.values()
                for smiles in candidates
            }
        )

    def _thompson_allocate(
        self,
        pools: dict[int, dict[str, GeneratedCandidate]],
        gps: Sequence[LocalExactTanimotoGP],
    ) -> list[GeneratedCandidate]:
        entries: dict[int, list[GeneratedCandidate]] = {}
        draws_by_region: dict[int, np.ndarray] = {}
        for region_index in range(N_REGIONS):
            ordered = sorted(
                pools.get(region_index, {}).values(),
                key=lambda candidate: candidate.log_pi,
                reverse=True,
            )[:THOMPSON_POOL_LIMIT]
            if not ordered:
                continue
            features = np.stack(
                [self._fingerprint(candidate.smiles) for candidate in ordered]
            )
            entries[region_index] = ordered
            draws_by_region[region_index] = gps[region_index].posterior_draws(
                features, PROPOSAL_BATCH_SIZE
            )

        selected: list[GeneratedCandidate] = []
        selected_smiles: set[str] = set()
        for batch_slot in range(PROPOSAL_BATCH_SIZE):
            best_candidate: GeneratedCandidate | None = None
            best_value = -math.inf
            for region_index, region_entries in entries.items():
                samples = draws_by_region[region_index]
                for candidate_index, candidate in enumerate(region_entries):
                    if candidate.smiles in selected_smiles:
                        continue
                    value = float(samples[candidate_index, batch_slot])
                    if value > best_value:
                        best_value = value
                        best_candidate = candidate
            if best_candidate is None:
                break
            selected.append(best_candidate)
            selected_smiles.add(best_candidate.smiles)
        return selected

    def suggest(self) -> list[str]:
        gps = self._fit_all_regions()
        pools, traces = self._sample_pcn_pools(gps, range(N_REGIONS))

        collapsed = [
            region_index
            for region_index in range(N_REGIONS)
            if len(pools[region_index]) < COLLAPSE_POOL_SIZE
            or traces[region_index] < COLLAPSE_POOL_SIZE
        ]
        if collapsed:
            for region_index in collapsed:
                self._restart_region(region_index, "local-chain-collapse")
            gps = self._fit_all_regions()
            replacements, _ = self._sample_pcn_pools(
                gps, collapsed, target_size=PCN_POOL_TARGET
            )
            for region_index in collapsed:
                pools[region_index] = replacements[region_index]

        # Continue pCN movement until the Thompson allocator has at least ten
        # distinct accepted local chain states.  There is deliberately no
        # corpus/library fallback and no early termination path.
        extension = 0
        while self._unique_pool_size(pools) < PROPOSAL_BATCH_SIZE:
            extension += 1
            if extension % 3 == 0:
                weakest = min(range(N_REGIONS), key=lambda index: len(pools[index]))
                self._restart_region(weakest, "pool-starvation")
                gps = self._fit_all_regions()
                pools[weakest] = {}
            extra, _ = self._sample_pcn_pools(
                gps,
                range(N_REGIONS),
                target_size=12,
                max_steps=96,
            )
            self._merge_pools(pools, extra)

        selected = self._thompson_allocate(pools, gps)
        while len(selected) < PROPOSAL_BATCH_SIZE:
            extra, _ = self._sample_pcn_pools(
                gps,
                range(N_REGIONS),
                target_size=16,
                max_steps=96,
            )
            self._merge_pools(pools, extra)
            selected = self._thompson_allocate(pools, gps)

        smiles = [candidate.smiles for candidate in selected]
        if len(smiles) != PROPOSAL_BATCH_SIZE or len(set(smiles)) != len(smiles):
            raise RuntimeError("internal Thompson allocation did not make ten uniques")
        if any(candidate in self.seen for candidate in smiles):
            raise RuntimeError("an attempted molecule escaped de novo novelty filtering")

        self.pending = {candidate.smiles: candidate for candidate in selected}
        allocated_regions = {candidate.region for candidate in selected}
        self.pending_baselines = {
            index: self.regions[index].center_score for index in allocated_regions
        }
        self.seen.update(smiles)
        self.batch_number += 1
        allocation = Counter(candidate.region for candidate in selected)
        region_text = " ".join(
            f"r{index}:n={allocation.get(index, 0)},radius={self.regions[index].radius:.2f}"
            for index in range(N_REGIONS)
        )
        diagnostic(
            f"batch={self.batch_number} labels={len(self.history_smiles)} "
            f"unique_pool={self._unique_pool_size(pools)} {region_text}"
        )
        return smiles

    def _record_observation(self, smiles: str, score: float) -> None:
        if smiles in self.history_index:
            return
        self.history_index[smiles] = len(self.history_smiles)
        self.history_smiles.append(smiles)
        self.history_scores.append(float(score))
        self._fingerprint(smiles)
        self.seen.add(smiles)

    def _ensure_diverse_regions(self) -> None:
        restarted: set[int] = set()
        for first in range(N_REGIONS):
            for second in range(first + 1, N_REGIONS):
                if first in restarted or second in restarted:
                    continue
                similarity = float(
                    tanimoto_numpy(
                        self.regions[first].center_fingerprint,
                        self.regions[second].center_fingerprint,
                    )[0, 0]
                )
                if 1.0 - similarity >= 0.08:
                    continue
                loser = (
                    first
                    if self.regions[first].center_score
                    <= self.regions[second].center_score
                    else second
                )
                self._restart_region(loser, "overlapping-region-collapse")
                restarted.add(loser)

    def observe(self, message: dict[str, Any]) -> None:
        accepted = message.get("accepted")
        if not isinstance(accepted, list):
            raise ValueError("observe.accepted must be a list")

        regional_results: dict[
            int, list[tuple[str, float, GeneratedCandidate]]
        ] = {}
        for record in accepted:
            if not isinstance(record, dict):
                raise ValueError("accepted records must be JSON objects")
            submitted = str(record.get("smiles", ""))
            reported = str(record.get("canonical_smiles", submitted))
            parsed = canonical_molecule(reported)
            if parsed is None:
                raise ValueError("the evaluator accepted an invalid molecule")
            canonical, molecule = parsed
            self.fingerprint_cache.setdefault(
                canonical, morgan_count_fingerprint(molecule)
            )
            score = float(record["score"])
            if not math.isfinite(score):
                raise ValueError("an accepted score is not finite")
            candidate = self.pending.get(submitted) or self.pending.get(canonical)
            if candidate is None:
                # Reconcile a rare additional evaluator canonicalization pass
                # without treating a valid accepted molecule as a protocol bug.
                for pending_smiles, pending_candidate in self.pending.items():
                    pending_parsed = canonical_molecule(pending_smiles)
                    if pending_parsed is not None and pending_parsed[0] == canonical:
                        candidate = pending_candidate
                        break
            if candidate is None:
                distances = [
                    1.0
                    - float(
                        tanimoto_numpy(
                            self._fingerprint(canonical), region.center_fingerprint
                        )[0, 0]
                    )
                    for region in self.regions
                ]
                nearest = int(np.argmin(distances))
                candidate = GeneratedCandidate(
                    canonical,
                    nearest,
                    self.regions[nearest].latents[0].detach().clone(),
                    -60.0,
                    distances[nearest],
                )
            self._record_observation(canonical, score)
            regional_results.setdefault(candidate.region, []).append(
                (canonical, score, candidate)
            )

        for region_index, results in regional_results.items():
            region = self.regions[region_index]
            baseline = self.pending_baselines.get(region_index, region.center_score)
            best_smiles, best_score, best_candidate = max(
                results, key=lambda item: item[1]
            )
            tolerance = max(1e-6, 1e-3 * abs(float(baseline)))
            improved = best_score > baseline + tolerance
            if improved:
                region.successes += 1
                region.failures = 0
                region.center_smiles = best_smiles
                region.center_score = float(best_score)
                region.center_fingerprint = self._fingerprint(best_smiles).copy()
                # Preserve all chains while returning one chain to the exact
                # accepted latent that produced the new regional center.
                region.latents[0] = best_candidate.latent.to(self.device)
                if region.successes >= SUCCESS_TOLERANCE:
                    region.radius = min(MAX_REGION_RADIUS, 2.0 * region.radius)
                    region.successes = 0
            else:
                region.successes = 0
                region.failures += 1
                if region.failures >= FAILURE_TOLERANCE:
                    was_minimum = region.radius <= MIN_REGION_RADIUS + 1e-12
                    region.radius = max(MIN_REGION_RADIUS, 0.5 * region.radius)
                    region.failures = 0
                    if was_minimum:
                        self._restart_region(region_index, "minimum-radius-collapse")

        self._ensure_diverse_regions()
        self.pending = {}
        self.pending_baselines = {}


def load_artifact(
    artifact_dir: Path, device: torch.device
) -> tuple[SelfiesVAE, list[str]]:
    configuration = json.loads(
        (artifact_dir / "vae_config.json").read_text(encoding="utf-8")
    )
    index_to_token = [str(token) for token in configuration["index_to_token"]]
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


def read_message() -> dict[str, Any] | None:
    line = sys.stdin.readline()
    if line == "":
        return None
    message = json.loads(line)
    if not isinstance(message, dict):
        raise ValueError("protocol messages must be JSON objects")
    return message


def send_suggestion(smiles: Sequence[str]) -> None:
    sys.stdout.write(
        json.dumps(
            {"type": "suggest", "smiles": list(smiles)}, separators=(",", ":")
        )
        + "\n"
    )
    sys.stdout.flush()


def run_mode(artifact_dir: Path, public_device: str) -> int:
    initialization = read_message()
    if initialization is None or initialization.get("type") != "init":
        raise ValueError("the first protocol message must be init")
    if int(initialization.get("protocol_version", -1)) != 1:
        raise ValueError("unsupported protocol version")
    seed = int(initialization.get("seed", 0))
    seed_everything(seed)
    device = cuda_device(public_device)
    model, index_to_token = load_artifact(artifact_dir, device)
    observations = initialization.get("initial_observations")
    if not isinstance(observations, list):
        raise ValueError("init.initial_observations must be a list")
    optimizer = AdaptiveTrustRegionCOWBOYS(
        model, index_to_token, device, seed, observations
    )

    if int(initialization.get("budget_remaining", 0)) > 0:
        send_suggestion(optimizer.suggest())
    while True:
        message = read_message()
        if message is None:
            raise RuntimeError("protocol input ended before stop")
        message_type = message.get("type")
        if message_type == "stop":
            return 0
        if message_type != "observe":
            raise ValueError("expected observe or stop")
        optimizer.observe(message)
        if int(message.get("budget_remaining", 0)) > 0:
            send_suggestion(optimizer.suggest())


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


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.mode == "prepare":
        return prepare_mode(args.corpus, args.artifact_dir, args.seed, args.device)
    if args.mode == "run":
        return run_mode(args.artifact_dir, args.device)
    raise AssertionError("unreachable CLI mode")


if __name__ == "__main__":
    raise SystemExit(main())
