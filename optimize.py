#!/usr/bin/env python3
"""Evidence-gated pseudo-label SeqFlow optimization.

The reusable artifact contains a compact causal coupling flow trained only on
unlabelled SELFIES.  During an objective session, every surrogate fit uses only
true oracle observations.  Unlabelled corpus rows can enter three small flow
updates as representation regularizers, but can never enter the surrogate data
or the proposal pool.  Proposals are newly decoded TACS perturbations of scored
anchors and are selected with sparse-GP Thompson samples.

The coupling design follows the official NFBO SeqFlow implementation and its
token-adaptive trust-region sampler (https://github.com/mlvlab/NFBO).  The
strictly gated, inverse-rank pseudo weighting adapts the mechanism in the
official PG-LBO implementation (https://github.com/TaicaiChen/PG-LBO) to the
small fixed-budget protocol.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import gpytorch
import numpy as np
import selfies as sf
import torch
from gpytorch.constraints import GreaterThan
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from scipy.stats import rankdata, spearmanr
from torch import nn
from torch.nn import functional as F


RDLogger.DisableLog("rdApp.*")

# Representation and preparation sizes are deliberately compact.  The full
# corpus is streamed to form a deterministic reservoir; only token ids and the
# corpus-trained state are published.
PAD = "<pad>"
EOS = "<eos>"
MAX_LEN = 96
EMBED_DIM = 32
FEATURE_DIM = 48
FLOW_LAYERS = 4
FLOW_HIDDEN = 96
PREPARE_ROWS = 30_000
PREFIX_ROWS = 512
PRETRAIN_STEPS = 260
PRETRAIN_BATCH = 256

BATCH_SIZE = 10
MAX_INDUCING = 32
GP_INITIAL_STEPS = 32
GP_UPDATE_STEPS = 18
ACQ_REFIT_STEPS = 14
CORPUS_FRESH = 256
PSEUDO_BATCH = 64
MIN_DISTINCT_RANKS = 8
MAX_TIE_FRACTION = 0.5
MIN_CONFIDENT_ORDERINGS = 32
AUXILIARY_CAP = 0.10
ADAPT_STEPS = 3
CANDIDATE_POOL = 176
GENERATION_CHUNK = 192
MAX_GENERATION_PASSES = 12
LOG_2PI = math.log(2.0 * math.pi)


def log(message: str) -> None:
    sys.stderr.write(message + "\n")
    sys.stderr.flush()


def log_json(payload: dict[str, Any]) -> None:
    sys.stderr.write(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")
    sys.stderr.flush()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def cuda_device(device_name: str) -> torch.device:
    if device_name != "cuda":
        raise ValueError("this campaign requires --device cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("the assigned CUDA device is unavailable")
    return torch.device("cuda:0")


def canonicalize(smiles: str) -> Optional[str]:
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or mol.GetNumHeavyAtoms() == 0:
            return None
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    except Exception:
        return None


def smiles_tokens(smiles: str) -> Optional[list[str]]:
    canonical = canonicalize(smiles)
    if canonical is None:
        return None
    try:
        encoded = sf.encoder(canonical)
        tokens = list(sf.split_selfies(encoded))
    except Exception:
        return None
    if not tokens or len(tokens) + 1 > MAX_LEN:
        return None
    return tokens


def build_vocabulary(encoded_rows: Sequence[Sequence[str]]) -> list[str]:
    alphabet = set(sf.get_semantic_robust_alphabet())
    for row in encoded_rows:
        alphabet.update(row)
    alphabet.discard(PAD)
    alphabet.discard(EOS)
    return [PAD, EOS] + sorted(alphabet)


def tokens_to_ids(tokens: Sequence[str], token_to_id: dict[str, int]) -> Optional[np.ndarray]:
    if len(tokens) + 1 > MAX_LEN or any(token not in token_to_id for token in tokens):
        return None
    row = np.zeros(MAX_LEN, dtype=np.int16)
    for index, token in enumerate(tokens):
        row[index] = token_to_id[token]
    row[len(tokens)] = token_to_id[EOS]
    return row


def smiles_to_ids(smiles: str, token_to_id: dict[str, int]) -> Optional[np.ndarray]:
    tokens = smiles_tokens(smiles)
    return None if tokens is None else tokens_to_ids(tokens, token_to_id)


def ids_to_smiles(ids: Sequence[int], vocabulary: Sequence[str]) -> Optional[str]:
    tokens: list[str] = []
    for raw in ids:
        token = vocabulary[int(raw)]
        if token == EOS:
            break
        if token != PAD:
            tokens.append(token)
    if not tokens:
        return None
    try:
        decoded = sf.decoder("".join(tokens))
    except Exception:
        return None
    return canonicalize(decoded)


def unit_vectors(count: int, dimension: int, seed: int) -> torch.Tensor:
    """Return deterministic, distinct, fixed unit token vectors."""
    generator = np.random.default_rng(seed)
    vectors = generator.normal(size=(count, dimension)).astype(np.float32)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True).clip(min=1e-8)
    similarities = vectors @ vectors.T
    np.fill_diagonal(similarities, -1.0)
    if count > 1 and float(similarities.max()) >= 1.0 - 1e-6:
        raise RuntimeError("token vectors are not distinct")
    return torch.from_numpy(vectors)


def feature_projection(length: int, dimension: int, output: int, seed: int) -> torch.Tensor:
    generator = np.random.default_rng(seed)
    matrix = generator.normal(size=(length * dimension, output)).astype(np.float32)
    matrix /= np.linalg.norm(matrix, axis=0, keepdims=True).clip(min=1e-8)
    return torch.from_numpy(matrix)


class CausalAffineCoupling(nn.Module):
    """An invertible coupling layer with a causal token conditioner.

    Scale and shift depend on the unchanged embedding coordinates at the
    current and two preceding token positions.  Alternating coordinate masks
    and time reversal give every coordinate bidirectional sequence context
    while retaining a parallel exact inverse.
    """

    def __init__(self, dimension: int, hidden: int, parity: int) -> None:
        super().__init__()
        mask = ((torch.arange(dimension) + parity) % 2 == 0).float()
        self.register_buffer("mask", mask.view(1, 1, dimension))
        self.reverse_time = bool(parity % 2)
        self.causal = nn.Conv1d(dimension, hidden, kernel_size=3, padding=0)
        self.output = nn.Conv1d(hidden, 2 * dimension, kernel_size=1)
        nn.init.kaiming_uniform_(self.causal.weight, a=math.sqrt(5.0))
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def parameters_for(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        working = torch.flip(values, dims=(1,)) if self.reverse_time else values
        conditioned = working * self.mask
        hidden = self.causal(F.pad(conditioned.transpose(1, 2), (2, 0)))
        hidden = F.silu(hidden)
        raw_scale, shift = self.output(hidden).transpose(1, 2).chunk(2, dim=-1)
        inverse_mask = 1.0 - self.mask
        scale = 0.45 * torch.tanh(raw_scale) * inverse_mask
        shift = shift * inverse_mask
        if self.reverse_time:
            scale = torch.flip(scale, dims=(1,))
            shift = torch.flip(shift, dims=(1,))
        return scale, shift

    def forward(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        scale, shift = self.parameters_for(values)
        inverse_mask = 1.0 - self.mask
        transformed = values * self.mask + inverse_mask * (values * torch.exp(scale) + shift)
        return transformed, scale.sum(dim=(1, 2))

    def inverse(self, values: torch.Tensor) -> torch.Tensor:
        # Unchanged coordinates are identical in data and latent space, so the
        # conditioner produces exactly the same parameters in either direction.
        scale, shift = self.parameters_for(values)
        inverse_mask = 1.0 - self.mask
        return values * self.mask + inverse_mask * ((values - shift) * torch.exp(-scale))


class SeqFlow(nn.Module):
    """Compact autoregressive coupling flow with a nearest-vector left inverse."""

    def __init__(
        self,
        vectors: torch.Tensor,
        projection: torch.Tensor,
        layers: int = FLOW_LAYERS,
        hidden: int = FLOW_HIDDEN,
    ) -> None:
        super().__init__()
        self.register_buffer("token_vectors", F.normalize(vectors.float(), dim=-1))
        self.register_buffer("feature_projection", projection.float())
        self.layers = nn.ModuleList(
            CausalAffineCoupling(vectors.shape[1], hidden, index)
            for index in range(layers)
        )

    @property
    def embedding_dimension(self) -> int:
        return int(self.token_vectors.shape[1])

    def embed(self, ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(ids.long(), self.token_vectors)

    def encode_vectors(self, values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        log_det = values.new_zeros(values.shape[0])
        latent = values
        for layer in self.layers:
            latent, change = layer(latent)
            log_det = log_det + change
        return latent, log_det

    def decode_latents(self, latent: torch.Tensor) -> torch.Tensor:
        values = latent
        for layer in reversed(self.layers):
            values = layer.inverse(values)
        return values

    def encode_ids(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.encode_vectors(self.embed(ids))

    def nearest_ids(self, values: torch.Tensor) -> torch.Tensor:
        normalized = F.normalize(values, dim=-1)
        similarities = torch.einsum("bld,vd->blv", normalized, self.token_vectors)
        return similarities.argmax(dim=-1)

    def decode_ids(self, latent: torch.Tensor) -> torch.Tensor:
        return self.nearest_ids(self.decode_latents(latent))

    def sequence_nll(self, ids: torch.Tensor, noise: float = 0.0) -> torch.Tensor:
        values = self.embed(ids)
        if noise > 0.0:
            values = values + noise * torch.randn_like(values)
        latent, log_det = self.encode_vectors(values)
        gaussian = 0.5 * (latent.square() + LOG_2PI).sum(dim=(1, 2))
        normalizer = float(latent.shape[1] * latent.shape[2])
        return (gaussian - log_det) / normalizer

    def features(self, ids: torch.Tensor) -> torch.Tensor:
        latent, _ = self.encode_ids(ids)
        return latent.flatten(start_dim=1) @ self.feature_projection


class SparseVariationalRankGP(gpytorch.models.ApproximateGP):
    def __init__(self, inducing_points: torch.Tensor) -> None:
        variational_distribution = gpytorch.variational.CholeskyVariationalDistribution(
            inducing_points.shape[0]
        )
        strategy = gpytorch.variational.VariationalStrategy(
            self,
            inducing_points.clone(),
            variational_distribution,
            learn_inducing_locations=True,
        )
        super().__init__(strategy)
        self.mean_module = gpytorch.means.ConstantMean()
        self.covar_module = gpytorch.kernels.ScaleKernel(gpytorch.kernels.RBFKernel())

    def forward(self, inputs: torch.Tensor) -> gpytorch.distributions.MultivariateNormal:
        mean = self.mean_module(inputs)
        covariance = self.covar_module(inputs)
        return gpytorch.distributions.MultivariateNormal(mean, covariance)


@dataclass
class GPBundle:
    model: SparseVariationalRankGP
    likelihood: gpytorch.likelihoods.GaussianLikelihood
    center: torch.Tensor
    scale: torch.Tensor
    train_features: torch.Tensor
    train_targets: torch.Tensor

    def normalize(self, features: torch.Tensor) -> torch.Tensor:
        return (features - self.center) / self.scale


def rank_normalize(scores: Sequence[float]) -> np.ndarray:
    if len(scores) <= 1:
        return np.zeros(len(scores), dtype=np.float32)
    ranks = rankdata(np.asarray(scores, dtype=np.float64), method="average")
    return ((ranks - 1.0) / (len(scores) - 1.0)).astype(np.float32)


def inducing_indices(features: torch.Tensor, targets: torch.Tensor, count: int) -> torch.Tensor:
    """Score-stratified true observations seed the sparse variational support."""
    n_rows = features.shape[0]
    if count >= n_rows:
        return torch.arange(n_rows, device=features.device)
    ordered = torch.argsort(targets)
    positions = torch.linspace(0, n_rows - 1, count, device=features.device).round().long()
    chosen = ordered[positions]
    if torch.unique(chosen).numel() != count:
        chosen = ordered[:count]
    return chosen


def fit_sparse_gp(
    features: torch.Tensor,
    targets: torch.Tensor,
    steps: int,
) -> GPBundle:
    """Fit an RBF sparse variational GP to true observations only."""
    detached_x = features.detach()
    detached_y = targets.detach()
    center = detached_x.mean(dim=0, keepdim=True)
    scale = detached_x.std(dim=0, unbiased=False, keepdim=True).clamp_min(0.05)
    normalized = (detached_x - center) / scale
    index = inducing_indices(normalized, detached_y, min(MAX_INDUCING, len(detached_y)))
    model = SparseVariationalRankGP(normalized[index]).to(features.device)
    likelihood = gpytorch.likelihoods.GaussianLikelihood(
        noise_constraint=GreaterThan(1e-4)
    ).to(features.device)
    likelihood.initialize(noise=0.04)
    model.mean_module.initialize(constant=float(detached_y.mean()))
    model.train()
    likelihood.train()
    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(likelihood.parameters()), lr=0.035
    )
    objective = gpytorch.mlls.VariationalELBO(
        likelihood, model, num_data=len(detached_y)
    )
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        output = model(normalized)
        loss = -objective(output, detached_y)
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite sparse GP loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
    model.eval()
    likelihood.eval()
    return GPBundle(model, likelihood, center, scale, normalized, detached_y)


def gp_prediction(
    bundle: GPBundle,
    features: torch.Tensor,
    include_noise: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    normalized = bundle.normalize(features)
    distribution = bundle.model(normalized)
    if include_noise:
        distribution = bundle.likelihood(distribution)
    return distribution.mean, distribution.variance.clamp_min(1e-8)


def loo_rank_correlation(bundle: GPBundle) -> float:
    """Exact RBF-kernel LOO diagnostic using learned sparse-GP hyperparameters."""
    x = bundle.train_features.detach()
    y = bundle.train_targets.detach()
    if len(y) < 3 or torch.unique(y).numel() < 2:
        return -1.0
    with torch.no_grad():
        lengthscale = bundle.model.covar_module.base_kernel.lengthscale.detach().reshape(-1)[0]
        outputscale = bundle.model.covar_module.outputscale.detach().reshape(-1)[0]
        noise = bundle.likelihood.noise.detach().reshape(-1)[0]
        distances = torch.cdist(x, x).square()
        covariance = outputscale * torch.exp(-0.5 * distances / lengthscale.square().clamp_min(1e-8))
        covariance = covariance + (noise + 1e-5) * torch.eye(len(y), device=x.device)
        try:
            chol = torch.linalg.cholesky(covariance)
            inverse = torch.cholesky_inverse(chol)
            alpha = torch.cholesky_solve(y[:, None], chol).squeeze(1)
            prediction = y - alpha / torch.diagonal(inverse).clamp_min(1e-8)
        except RuntimeError:
            return -1.0
    statistic = spearmanr(
        prediction.detach().cpu().numpy(), y.detach().cpu().numpy()
    ).statistic
    return float(statistic) if np.isfinite(statistic) else -1.0


def confident_ordering_count(means: torch.Tensor, variances: torch.Tensor) -> int:
    if len(means) < 2:
        return 0
    mean_delta = (means[:, None] - means[None, :]).abs()
    uncertainty = torch.sqrt(variances[:, None] + variances[None, :])
    confident = torch.triu(mean_delta > uncertainty, diagonal=1)
    return int(confident.sum().item())


class FreshCorpus:
    """Draw non-proposal, without-replacement corpus minibatches for adaptation."""

    def __init__(self, rows: np.ndarray, seed: int) -> None:
        self.rows = rows
        self.rng = np.random.default_rng(seed)
        self.order = self.rng.permutation(len(rows))
        self.cursor = 0

    def draw(self, count: int) -> np.ndarray:
        if self.cursor + count > len(self.order):
            self.order = self.rng.permutation(len(self.rows))
            self.cursor = 0
        index = self.order[self.cursor : self.cursor + count]
        self.cursor += count
        return np.asarray(self.rows[index], dtype=np.int64)


def inverse_rank_weights(means: torch.Tensor) -> torch.Tensor:
    order = torch.argsort(means, descending=True)
    ranks = torch.empty_like(order, dtype=means.dtype)
    ranks[order] = torch.arange(1, len(means) + 1, device=means.device, dtype=means.dtype)
    weights = 1.0 / (0.1 * len(means) + ranks)
    return weights * (len(weights) / weights.sum())


def freeze_bundle(bundle: GPBundle) -> None:
    for parameter in bundle.model.parameters():
        parameter.requires_grad_(False)
    for parameter in bundle.likelihood.parameters():
        parameter.requires_grad_(False)


@dataclass
class GateEvidence:
    enabled: bool
    distinct_ranks: int
    tie_fraction: float
    loo_correlation: float
    confident_orderings: int
    pseudo_ids: Optional[torch.Tensor]
    pseudo_weights: Optional[torch.Tensor]


def evaluate_auxiliary_gate(
    model: SeqFlow,
    bundle: GPBundle,
    scores: Sequence[float],
    corpus: FreshCorpus,
    device: torch.device,
) -> GateEvidence:
    distinct = len(set(float(value) for value in scores))
    tie_fraction = 1.0 - distinct / max(1, len(scores))
    loo = loo_rank_correlation(bundle)
    base_gate = (
        distinct >= MIN_DISTINCT_RANKS
        and tie_fraction < MAX_TIE_FRACTION
        and loo > 0.0
    )
    if not base_gate:
        return GateEvidence(False, distinct, tie_fraction, loo, 0, None, None)

    # This is the only path by which corpus rows enter online learning.  They
    # remain token arrays and are never handed to generation or GP fitting.
    fresh = torch.as_tensor(corpus.draw(CORPUS_FRESH), device=device, dtype=torch.long)
    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        features = model.features(fresh)
        means, variances = gp_prediction(bundle, features, include_noise=True)
        low_variance = torch.argsort(variances)[: min(PSEUDO_BATCH, len(fresh))]
        pseudo_ids = fresh[low_variance]
        pseudo_means = means[low_variance]
        pseudo_variances = variances[low_variance]
        orderings = confident_ordering_count(pseudo_means, pseudo_variances)
        weights = inverse_rank_weights(pseudo_means)
    enabled = orderings >= MIN_CONFIDENT_ORDERINGS
    if not enabled:
        return GateEvidence(False, distinct, tie_fraction, loo, orderings, None, None)
    return GateEvidence(
        True,
        distinct,
        tie_fraction,
        loo,
        orderings,
        pseudo_ids,
        weights,
    )


def adapt_seqflow(
    model: SeqFlow,
    true_ids: torch.Tensor,
    rank_targets: torch.Tensor,
    scores: Sequence[float],
    bundle: GPBundle,
    corpus: FreshCorpus,
    device: torch.device,
) -> GateEvidence:
    """Run exactly three true-dominant flow steps with strictly gated auxiliaries."""
    evidence = evaluate_auxiliary_gate(model, bundle, scores, corpus, device)
    freeze_bundle(bundle)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=4e-5, weight_decay=1e-6)
    true_weights = torch.softmax(rank_targets / 0.18, dim=0) * len(rank_targets)
    last_true = 0.0
    last_pseudo = 0.0
    last_guidance = 0.0

    for _ in range(ADAPT_STEPS):
        optimizer.zero_grad(set_to_none=True)
        true_per_row = model.sequence_nll(true_ids, noise=0.012)
        true_loss = (true_per_row * true_weights).sum() / true_weights.sum()

        # Branching, rather than multiplying by a Boolean, makes both terms
        # exactly zero whenever any pre-registered evidence check fails.
        if evidence.enabled:
            assert evidence.pseudo_ids is not None
            assert evidence.pseudo_weights is not None
            pseudo_per_row = model.sequence_nll(evidence.pseudo_ids, noise=0.008)
            pseudo_raw = (
                pseudo_per_row * evidence.pseudo_weights
            ).sum() / evidence.pseudo_weights.sum()
            pseudo_raw = pseudo_raw.clamp_min(0.0)

            true_features = model.features(true_ids)
            true_prediction, _ = gp_prediction(bundle, true_features, include_noise=False)
            pseudo_features = model.features(evidence.pseudo_ids)
            _, pseudo_variance = gp_prediction(bundle, pseudo_features, include_noise=False)
            guidance_raw = F.mse_loss(true_prediction, rank_targets) + 0.25 * pseudo_variance.mean()
            auxiliary_raw = pseudo_raw + guidance_raw
            cap = AUXILIARY_CAP * true_loss.detach().clamp_min(1e-8)
            auxiliary_scale = torch.clamp(
                cap / auxiliary_raw.detach().clamp_min(1e-8), max=1.0
            )
            pseudo_term = auxiliary_scale * pseudo_raw
            guidance_term = auxiliary_scale * guidance_raw
        else:
            pseudo_term = true_loss.new_zeros(())
            guidance_term = true_loss.new_zeros(())

        loss = true_loss + pseudo_term + guidance_term
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite SeqFlow adaptation loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        last_true = float(true_loss.detach())
        last_pseudo = float(pseudo_term.detach())
        last_guidance = float(guidance_term.detach())

    model.eval()
    log_json(
        {
            "event": "seqflow_update",
            "steps": ADAPT_STEPS,
            "aux_enabled": evidence.enabled,
            "distinct_ranks": evidence.distinct_ranks,
            "tie_fraction": round(evidence.tie_fraction, 6),
            "loo_rank_correlation": round(evidence.loo_correlation, 6),
            "confident_pseudo_orderings": evidence.confident_orderings,
            "true_loss": round(last_true, 7),
            "pseudo_auxiliary": round(last_pseudo, 7),
            "gp_guidance_auxiliary": round(last_guidance, 7),
            "auxiliary_cap": AUXILIARY_CAP,
        }
    )
    return evidence


def deterministic_reservoir(corpus_path: Path, seed: int) -> tuple[list[str], int]:
    rng = random.Random(seed)
    prefix: list[str] = []
    reservoir: list[str] = []
    total = 0
    tail_capacity = PREPARE_ROWS - PREFIX_ROWS
    with corpus_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            smiles = line.strip()
            if not smiles:
                continue
            if total < PREFIX_ROWS:
                prefix.append(smiles)
            else:
                tail_seen = total - PREFIX_ROWS
                if len(reservoir) < tail_capacity:
                    reservoir.append(smiles)
                else:
                    replacement = rng.randrange(tail_seen + 1)
                    if replacement < tail_capacity:
                        reservoir[replacement] = smiles
            total += 1
    return prefix + reservoir, total


def prepare_mode(corpus_path: Path, artifact_dir: Path, seed: int, device_name: str) -> int:
    seed_everything(seed)
    device = cuda_device(device_name)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    raw_rows, total_rows = deterministic_reservoir(corpus_path, seed + 101)

    encoded_rows: list[list[str]] = []
    for smiles in raw_rows:
        tokens = smiles_tokens(smiles)
        if tokens is not None:
            encoded_rows.append(tokens)
    if len(encoded_rows) < 1_000:
        raise RuntimeError("too few corpus rows could be SELFIES encoded")

    vocabulary = build_vocabulary(encoded_rows)
    token_to_id = {token: index for index, token in enumerate(vocabulary)}
    encoded_ids = [tokens_to_ids(tokens, token_to_id) for tokens in encoded_rows]
    rows = np.stack([row for row in encoded_ids if row is not None]).astype(np.int16)

    embedding_seed = seed + 1709
    projection_seed = seed + 2713
    vectors = unit_vectors(len(vocabulary), EMBED_DIM, embedding_seed)
    projection = feature_projection(MAX_LEN, EMBED_DIM, FEATURE_DIM, projection_seed)
    model = SeqFlow(vectors, projection).to(device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=7e-4, weight_decay=1e-6)
    rng = np.random.default_rng(seed + 313)
    for step in range(PRETRAIN_STEPS):
        index = rng.integers(0, len(rows), size=min(PRETRAIN_BATCH, len(rows)))
        batch = torch.as_tensor(rows[index].astype(np.int64), device=device)
        optimizer.zero_grad(set_to_none=True)
        loss = model.sequence_nll(batch, noise=0.025).mean()
        if not torch.isfinite(loss):
            raise RuntimeError("non-finite corpus pretraining loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if (step + 1) % 65 == 0:
            log(f"prepare SeqFlow step={step + 1} loss={float(loss.detach()):.6f}")

    model.eval()
    with torch.no_grad():
        check = torch.as_tensor(rows[:32].astype(np.int64), device=device)
        latent, _ = model.encode_ids(check)
        recovered = model.decode_ids(latent)
        if not torch.equal(check, recovered):
            raise RuntimeError("nearest-embedding left-inverse check failed")

    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    torch.save(state, artifact_dir / "seqflow_state.pt")
    np.save(artifact_dir / "corpus_tokens.npy", rows, allow_pickle=False)
    metadata = {
        "schema_version": 1,
        "seed": seed,
        "embedding_seed": embedding_seed,
        "projection_seed": projection_seed,
        "max_len": MAX_LEN,
        "embedding_dimension": EMBED_DIM,
        "feature_dimension": FEATURE_DIM,
        "flow_layers": FLOW_LAYERS,
        "flow_hidden": FLOW_HIDDEN,
        "corpus_rows_streamed": total_rows,
        "corpus_rows_pretrained": int(len(rows)),
        "vocabulary": vocabulary,
    }
    (artifact_dir / "metadata.json").write_text(
        json.dumps(metadata, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    log(
        f"prepared corpus-only SeqFlow rows={len(rows)} vocab={len(vocabulary)} "
        f"device={device}"
    )
    return 0


def load_artifact(
    artifact_dir: Path, device: torch.device
) -> tuple[SeqFlow, list[str], dict[str, int], np.ndarray]:
    metadata = json.loads((artifact_dir / "metadata.json").read_text(encoding="utf-8"))
    if (
        metadata.get("schema_version") != 1
        or int(metadata.get("max_len", -1)) != MAX_LEN
        or int(metadata.get("embedding_dimension", -1)) != EMBED_DIM
        or int(metadata.get("feature_dimension", -1)) != FEATURE_DIM
    ):
        raise RuntimeError("incompatible prepared artifact")
    vocabulary = list(metadata["vocabulary"])
    vectors = unit_vectors(len(vocabulary), EMBED_DIM, int(metadata["embedding_seed"]))
    projection = feature_projection(
        MAX_LEN, EMBED_DIM, FEATURE_DIM, int(metadata["projection_seed"])
    )
    model = SeqFlow(vectors, projection).to(device)
    state = torch.load(
        artifact_dir / "seqflow_state.pt", map_location=device, weights_only=True
    )
    model.load_state_dict(state, strict=True)
    model.eval()
    corpus_rows = np.load(artifact_dir / "corpus_tokens.npy", mmap_mode="r")
    token_to_id = {token: index for index, token in enumerate(vocabulary)}
    return model, vocabulary, token_to_id, corpus_rows


def fingerprint(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024)


class ObjectiveOptimizer:
    def __init__(self, artifact_dir: Path, seed: int, device: torch.device) -> None:
        self.device = device
        self.seed = seed
        self.rng = random.Random(seed + 7)
        self.np_rng = np.random.default_rng(seed + 11)
        self.model, self.vocabulary, self.token_to_id, corpus_rows = load_artifact(
            artifact_dir, device
        )
        self.corpus = FreshCorpus(corpus_rows, seed + 19)
        self.smiles: list[str] = []
        self.scores: list[float] = []
        self.ids: list[np.ndarray] = []
        self.seen: set[str] = set()
        self.emitted: set[str] = set()
        self.bundle: Optional[GPBundle] = None
        self.pmi = np.zeros(len(self.vocabulary), dtype=np.float32)
        self.trust_radius = 0.90
        self.successes = 0
        self.failures = 0
        self.best = -math.inf
        self.update_count = 0
        self.forced_counter = 0

    def encode_observation(self, smiles: str) -> tuple[str, np.ndarray]:
        canonical = canonicalize(smiles)
        if canonical is None:
            raise RuntimeError("evaluator supplied an invalid observation")
        ids = smiles_to_ids(canonical, self.token_to_id)
        if ids is None:
            raise RuntimeError("observation cannot be represented by prepared SELFIES vocabulary")
        return canonical, ids

    def add_observations(self, observations: Sequence[dict[str, Any]], initial: bool) -> None:
        previous_best = self.best
        new_scores: list[float] = []
        for observation in observations:
            source = observation.get("canonical_smiles", observation.get("smiles"))
            canonical, ids = self.encode_observation(str(source))
            score = float(observation["score"])
            if canonical in self.seen:
                continue
            self.seen.add(canonical)
            self.emitted.add(canonical)
            self.smiles.append(canonical)
            self.scores.append(score)
            self.ids.append(ids)
            new_scores.append(score)
            self.best = max(self.best, score)

        if not initial and new_scores:
            if max(new_scores) > previous_best:
                self.successes += 1
                self.failures = 0
            else:
                self.failures += 1
                self.successes = 0
            if self.successes >= 2:
                self.trust_radius = min(1.80, self.trust_radius * 1.25)
                self.successes = 0
            elif self.failures >= 2:
                self.trust_radius = max(0.42, self.trust_radius * 0.80)
                self.failures = 0

        if new_scores:
            self.update_models()

    def true_tensors(self) -> tuple[torch.Tensor, torch.Tensor]:
        ids = torch.as_tensor(np.stack(self.ids).astype(np.int64), device=self.device)
        ranks = torch.as_tensor(rank_normalize(self.scores), device=self.device)
        return ids, ranks

    def update_pmi(self, rank_targets: torch.Tensor) -> None:
        ranks = rank_targets.detach().cpu().numpy()
        elite_mask = ranks >= np.quantile(ranks, 0.75)
        n_elite = max(1, int(elite_mask.sum()))
        all_presence = np.zeros(len(self.vocabulary), dtype=np.float64)
        elite_presence = np.zeros(len(self.vocabulary), dtype=np.float64)
        for row, elite in zip(self.ids, elite_mask):
            present = np.unique(row[(row != self.token_to_id[PAD]) & (row != self.token_to_id[EOS])])
            all_presence[present] += 1.0
            if elite:
                elite_presence[present] += 1.0
        p_all = (all_presence + 1.0) / (len(self.ids) + 2.0)
        p_elite = (elite_presence + 0.5) / (n_elite + 1.0)
        self.pmi = np.clip(np.log(p_elite / p_all), -1.5, 2.0).astype(np.float32)
        self.pmi[self.token_to_id[PAD]] = 0.5
        self.pmi[self.token_to_id[EOS]] = 0.5

    def update_models(self) -> None:
        true_ids, ranks = self.true_tensors()
        self.model.eval()
        with torch.no_grad():
            before_features = self.model.features(true_ids)
        gp_steps = GP_INITIAL_STEPS if self.update_count == 0 else GP_UPDATE_STEPS
        guidance_gp = fit_sparse_gp(before_features, ranks, gp_steps)
        evidence = adapt_seqflow(
            self.model,
            true_ids,
            ranks,
            self.scores,
            guidance_gp,
            self.corpus,
            self.device,
        )
        # Representation parameters have just moved.  The acquisition GP is
        # therefore refit on freshly encoded TRUE rows; pseudo rows still never
        # become observations.
        with torch.no_grad():
            acquisition_features = self.model.features(true_ids)
        self.bundle = fit_sparse_gp(acquisition_features, ranks, ACQ_REFIT_STEPS)
        self.update_pmi(ranks)
        self.update_count += 1
        log_json(
            {
                "event": "model_update",
                "true_observations": len(self.scores),
                "inducing_points": min(MAX_INDUCING, len(self.scores)),
                "aux_enabled": evidence.enabled,
                "trust_radius": round(self.trust_radius, 6),
            }
        )

    def anchor_probabilities(self) -> np.ndarray:
        ranks = rank_normalize(self.scores).astype(np.float64)
        logits = (ranks - ranks.max()) / 0.16
        weights = np.exp(logits)
        return weights / weights.sum()

    def active_length(self, row: np.ndarray) -> int:
        eos = np.flatnonzero(row == self.token_to_id[EOS])
        return int(eos[0] + 1) if len(eos) else MAX_LEN

    def mutation_probabilities(self, anchor_rows: np.ndarray, pass_index: int) -> np.ndarray:
        base = min(0.55, 0.10 + 0.045 * pass_index + 0.10 * self.trust_radius)
        importance = np.maximum(self.pmi[anchor_rows], 0.0)
        probabilities = base * np.exp(-0.75 * importance)
        probabilities = np.clip(probabilities, 0.025, 0.62)
        for row_index, row in enumerate(anchor_rows):
            active = self.active_length(row)
            probabilities[row_index, min(MAX_LEN, active + 6) :] = 0.0
        return probabilities

    def latent_tacs_ids(self, count: int, pass_index: int) -> np.ndarray:
        anchor_index = self.np_rng.choice(
            len(self.ids), size=count, replace=True, p=self.anchor_probabilities()
        )
        anchor_rows = np.stack([self.ids[int(index)] for index in anchor_index])
        ids_tensor = torch.as_tensor(anchor_rows.astype(np.int64), device=self.device)
        with torch.no_grad():
            anchor_latent, _ = self.model.encode_ids(ids_tensor)
        probabilities = self.mutation_probabilities(anchor_rows, pass_index)
        mask = self.np_rng.random(probabilities.shape) < probabilities
        for row_index, row in enumerate(anchor_rows):
            active = max(1, min(MAX_LEN, self.active_length(row) + 5))
            if not mask[row_index, :active].any():
                position_weights = np.exp(
                    -0.75 * np.maximum(self.pmi[row[:active]], 0.0)
                )
                position_weights /= position_weights.sum()
                chosen = int(self.np_rng.choice(active, p=position_weights))
                mask[row_index, chosen] = True
        perturb_mask = torch.as_tensor(mask, device=self.device).unsqueeze(-1)
        scale = self.trust_radius * (0.80 + 0.30 * min(pass_index, 5))
        noise = torch.randn_like(anchor_latent) * scale
        candidate_latent = torch.where(perturb_mask, anchor_latent + noise, anchor_latent)
        with torch.no_grad():
            decoded = self.model.decode_ids(candidate_latent)
        return decoded.detach().cpu().numpy().astype(np.int16)

    def forced_tacs_ids(self, count: int) -> np.ndarray:
        """High-conversion token-targeted latent steps, still decoded by SeqFlow."""
        atom_tokens = [
            token for token in ("[C]", "[N]", "[O]", "[F]", "[Cl]", "[=C]", "[=N]")
            if token in self.token_to_id
        ]
        output: list[np.ndarray] = []
        probabilities = self.anchor_probabilities()
        for _ in range(count):
            anchor_index = int(self.np_rng.choice(len(self.ids), p=probabilities))
            source = self.ids[anchor_index].copy()
            active = max(1, min(MAX_LEN - 1, self.active_length(source)))
            position = (self.forced_counter * 7 + anchor_index * 3) % active
            token = atom_tokens[self.forced_counter % len(atom_tokens)]
            source[position] = self.token_to_id[token]
            if self.forced_counter % 3 == 0 and active < MAX_LEN:
                # Replace the current terminator, then move it one slot right;
                # writing after an unchanged EOS would not alter the decode.
                source[active - 1] = self.token_to_id[
                    atom_tokens[(self.forced_counter // 3) % len(atom_tokens)]
                ]
                source[active] = self.token_to_id[EOS]
            self.forced_counter += 1
            output.append(source)
        target = torch.as_tensor(np.stack(output).astype(np.int64), device=self.device)
        with torch.no_grad():
            target_latent, _ = self.model.encode_ids(target)
            decoded = self.model.decode_ids(target_latent)
        return decoded.detach().cpu().numpy().astype(np.int16)

    def add_decodes_to_pool(
        self,
        decoded_rows: np.ndarray,
        pool: dict[str, np.ndarray],
    ) -> int:
        accepted = 0
        for row in decoded_rows:
            smiles = ids_to_smiles(row, self.vocabulary)
            if smiles is None or smiles in self.seen or smiles in self.emitted or smiles in pool:
                continue
            encoded = smiles_to_ids(smiles, self.token_to_id)
            if encoded is None:
                continue
            pool[smiles] = encoded
            accepted += 1
            if len(pool) >= CANDIDATE_POOL:
                break
        return accepted

    def generate_pool(self) -> dict[str, np.ndarray]:
        pool: dict[str, np.ndarray] = {}
        for pass_index in range(MAX_GENERATION_PASSES):
            decoded = self.latent_tacs_ids(GENERATION_CHUNK, pass_index)
            self.add_decodes_to_pool(decoded, pool)
            if len(pool) >= CANDIDATE_POOL:
                break
        forced_round = 0
        while len(pool) < BATCH_SIZE and forced_round < 20:
            decoded = self.forced_tacs_ids(GENERATION_CHUNK)
            self.add_decodes_to_pool(decoded, pool)
            forced_round += 1
        if len(pool) < BATCH_SIZE:
            raise RuntimeError("de novo SeqFlow could not fill a valid unique batch")
        return pool

    def thompson_select(self, pool: dict[str, np.ndarray]) -> list[str]:
        if self.bundle is None:
            raise RuntimeError("surrogate is unavailable")
        smiles = list(pool)
        rows = np.stack([pool[item] for item in smiles]).astype(np.int64)
        ids = torch.as_tensor(rows, device=self.device)
        self.model.eval()
        self.bundle.model.eval()
        with torch.no_grad(), gpytorch.settings.fast_pred_var():
            features = self.model.features(ids)
            posterior = self.bundle.model(self.bundle.normalize(features))
            samples = posterior.rsample(torch.Size([max(16, BATCH_SIZE)]))
        sample_values = samples.detach().cpu().numpy()
        fps = [fingerprint(item) for item in smiles]
        chosen: list[int] = []
        for batch_index in range(BATCH_SIZE):
            values = sample_values[batch_index % len(sample_values)].copy()
            if chosen:
                for candidate_index, fp in enumerate(fps):
                    if candidate_index in chosen or fp is None:
                        values[candidate_index] = -np.inf
                        continue
                    similarity = max(
                        DataStructs.TanimotoSimilarity(fp, fps[old])
                        for old in chosen
                        if fps[old] is not None
                    )
                    values[candidate_index] -= 0.08 * similarity
            values[chosen] = -np.inf
            selected = int(np.argmax(values))
            chosen.append(selected)
        result = [smiles[index] for index in chosen]
        if len(result) != BATCH_SIZE or len(set(result)) != BATCH_SIZE:
            raise RuntimeError("Thompson selection did not produce ten unique molecules")
        return result

    def suggest(self) -> list[str]:
        pool = self.generate_pool()
        suggestions = self.thompson_select(pool)
        self.emitted.update(suggestions)
        log_json(
            {
                "event": "suggest",
                "pool": len(pool),
                "batch": len(suggestions),
                "observations": len(self.scores),
                "trust_radius": round(self.trust_radius, 6),
                "source": "new_seqflow_decodes_only",
            }
        )
        return suggestions


def send_suggestion(smiles: Sequence[str]) -> None:
    if len(smiles) != BATCH_SIZE or len(set(smiles)) != BATCH_SIZE:
        raise RuntimeError("suggestion batch must contain ten unique molecules")
    sys.stdout.write(json.dumps({"type": "suggest", "smiles": list(smiles)}) + "\n")
    sys.stdout.flush()


def run_mode(artifact_dir: Path, device_name: str) -> int:
    device = cuda_device(device_name)
    optimizer: Optional[ObjectiveOptimizer] = None
    for line in sys.stdin:
        if not line.strip():
            continue
        message = json.loads(line)
        kind = message.get("type")
        if kind == "stop":
            return 0
        if kind == "init":
            if optimizer is not None or int(message.get("protocol_version", -1)) != 1:
                raise RuntimeError("invalid init message")
            seed = int(message["seed"])
            seed_everything(seed)
            optimizer = ObjectiveOptimizer(artifact_dir, seed, device)
            optimizer.add_observations(message["initial_observations"], initial=True)
            send_suggestion(optimizer.suggest())
            continue
        if kind == "observe":
            if optimizer is None:
                raise RuntimeError("observe received before init")
            accepted = message.get("accepted", [])
            optimizer.add_observations(accepted, initial=False)
            if int(message.get("budget_remaining", 0)) > 0:
                send_suggestion(optimizer.suggest())
            continue
        raise RuntimeError(f"unknown protocol message type: {kind!r}")
    raise RuntimeError("stdin closed before stop")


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


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.mode == "prepare":
        return prepare_mode(args.corpus, args.artifact_dir, args.seed, args.device)
    if args.mode == "run":
        return run_mode(args.artifact_dir, args.device)
    raise AssertionError("unreachable")


if __name__ == "__main__":
    raise SystemExit(main())
