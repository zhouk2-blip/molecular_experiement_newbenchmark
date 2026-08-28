#!/usr/bin/env python3
"""De novo Bayesian SELFIES PUCT with exact-GP terminal acquisition."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import selfies as sf
import torch
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from torch import nn


SCHEMA_VERSION = 1
MODEL_FILENAME = "selfies_transformer.pt"
METADATA_FILENAME = "selfies_transformer.json"

PAD_TOKEN = "<pad>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"
SPECIAL_TOKENS = (PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN)

# The architecture and search budget are fixed by the bound research intent.
D_MODEL = 256
N_HEADS = 8
N_LAYERS = 4
D_FF = 768
DROPOUT = 0.10
MAX_SELFIES_TOKENS = 80
TRAIN_SAMPLE_SIZE = 180_000
TRAIN_EPOCHS = 2
TRAIN_BATCH_SIZE = 384

N_TREES = 10
N_GUIDED_TREES = 8
SEARCH_CYCLES = 400
MAX_PREFIX_EXPANSIONS = 4096
PUCT_C = 0.30
PW_C = 2.0
PW_ALPHA = 0.5
PW_BETA = 1.0
MIN_TERMINAL_TOKENS = 5
ROLLOUTS_PER_TREE = 24
ROLLOUT_TOP_P = 0.995

SURROGATE_FP_SIZE = 1024
N_SURROGATE_VIEWS = 6
SURROGATE_BATCH_SIZE = 10
# Preserve the parent's two novelty-guided and two prior-only search sources.
EXPLORATION_SOURCE_IDS = (6, 7, 8, 9)


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def configure_host_threads() -> None:
    requested = int(os.environ.get("HACO_CPU_CORES", "6"))
    threads = max(1, min(6, requested))
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def require_cuda(device_name: str) -> torch.device:
    if device_name != "cuda":
        raise ValueError("this optimizer requires the campaign CUDA device")
    if not torch.cuda.is_available():
        raise RuntimeError("the assigned CUDA device is unavailable")
    torch.set_float32_matmul_precision("high")
    return torch.device("cuda:0")


class CausalSelfiesTransformer(nn.Module):
    """Compact causal transformer used as an immutable SELFIES rollout prior."""

    def __init__(
        self,
        vocab_size: int,
        pad_id: int,
        max_positions: int,
        d_model: int = D_MODEL,
        n_heads: int = N_HEADS,
        n_layers: int = N_LAYERS,
        d_ff: int = D_FF,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.pad_id = int(pad_id)
        self.max_positions = int(max_positions)
        self.d_model = int(d_model)
        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.position_embedding = nn.Embedding(max_positions, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_ff,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=n_layers,
            enable_nested_tensor=False,
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        causal = torch.triu(
            torch.ones(max_positions, max_positions, dtype=torch.bool), diagonal=1
        )
        self.register_buffer("causal_mask", causal, persistent=False)
        self.apply(self._initialize)

    @staticmethod
    def _initialize(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if isinstance(module, nn.Linear) and module.bias is not None:
            nn.init.zeros_(module.bias)

    def forward(
        self, token_ids: torch.Tensor, padding_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        length = int(token_ids.shape[1])
        if length > self.max_positions:
            raise ValueError("token sequence exceeds the prepared context length")
        positions = torch.arange(length, device=token_ids.device).unsqueeze(0)
        hidden = self.token_embedding(token_ids) * math.sqrt(self.d_model)
        hidden = self.dropout(hidden + self.position_embedding(positions))
        hidden = self.encoder(
            hidden,
            mask=self.causal_mask[:length, :length],
            src_key_padding_mask=padding_mask,
        )
        hidden = self.final_norm(hidden)
        return self.lm_head(hidden), hidden


def reservoir_sample_smiles(
    corpus: Path, limit: int, rng: random.Random
) -> tuple[list[str], int]:
    reservoir: list[str] = []
    count = 0
    with corpus.open("r", encoding="utf-8") as handle:
        for raw in handle:
            smiles = raw.strip()
            if not smiles:
                continue
            if count < limit:
                reservoir.append(smiles)
            else:
                replacement = rng.randrange(count + 1)
                if replacement < limit:
                    reservoir[replacement] = smiles
            count += 1
    return reservoir, count


def smiles_to_selfies_tokens(smiles: str) -> list[str] | None:
    try:
        encoded = sf.encoder(smiles)
        tokens = list(sf.split_selfies(encoded))
    except Exception:
        return None
    return tokens if tokens else None


def build_training_sequences(
    sampled_smiles: Iterable[str],
) -> tuple[list[list[str]], list[str], dict[str, float]]:
    sequences: list[list[str]] = []
    alphabet: set[str] = set()
    observed_lengths: list[int] = []
    for smiles in sampled_smiles:
        tokens = smiles_to_selfies_tokens(smiles)
        if tokens is None:
            continue
        alphabet.update(tokens)
        observed_lengths.append(len(tokens))
        if 2 <= len(tokens) <= MAX_SELFIES_TOKENS:
            sequences.append(tokens)
    if not sequences or not alphabet:
        raise RuntimeError("the unlabeled corpus yielded no trainable SELFIES")
    lengths = np.asarray(observed_lengths, dtype=float)
    stats = {
        "mean": float(np.mean(lengths)),
        "std": float(np.std(lengths)),
        "q10": float(np.quantile(lengths, 0.10)),
        "q50": float(np.quantile(lengths, 0.50)),
        "q90": float(np.quantile(lengths, 0.90)),
    }
    return sequences, sorted(alphabet), stats


def training_array(
    sequences: Sequence[Sequence[str]], token_to_id: dict[str, int]
) -> np.ndarray:
    pad_id = token_to_id[PAD_TOKEN]
    bos_id = token_to_id[BOS_TOKEN]
    eos_id = token_to_id[EOS_TOKEN]
    result = np.full(
        (len(sequences), MAX_SELFIES_TOKENS + 2),
        pad_id,
        dtype=np.int16,
    )
    for row, tokens in enumerate(sequences):
        ids = [token_to_id[token] for token in tokens]
        encoded = [bos_id, *ids, eos_id]
        result[row, : len(encoded)] = encoded
    return result


def train_rollout_prior(
    data: np.ndarray,
    model: CausalSelfiesTransformer,
    device: torch.device,
    pad_id: int,
    seed: int,
) -> None:
    model.to(device)
    model.train()
    cpu_data = torch.from_numpy(data)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=3.0e-4, weight_decay=0.02, betas=(0.9, 0.98)
    )
    batches_per_epoch = math.ceil(len(cpu_data) / TRAIN_BATCH_SIZE)
    total_steps = max(1, TRAIN_EPOCHS * batches_per_epoch)
    warmup_steps = max(20, int(0.06 * total_steps))
    shuffle_rng = torch.Generator(device="cpu")
    shuffle_rng.manual_seed(seed + 17)
    use_bfloat16 = torch.cuda.is_bf16_supported()
    step = 0
    for epoch in range(TRAIN_EPOCHS):
        permutation = torch.randperm(len(cpu_data), generator=shuffle_rng)
        running_loss = 0.0
        reported = 0
        for start in range(0, len(cpu_data), TRAIN_BATCH_SIZE):
            indices = permutation[start : start + TRAIN_BATCH_SIZE]
            batch = cpu_data.index_select(0, indices)
            active_columns = int((batch != pad_id).sum(dim=1).max().item())
            batch = batch[:, :active_columns].to(device=device, dtype=torch.long)
            inputs = batch[:, :-1]
            targets = batch[:, 1:]
            padding_mask = inputs.eq(pad_id)
            if step < warmup_steps:
                multiplier = float(step + 1) / warmup_steps
            else:
                progress = float(step - warmup_steps) / max(
                    1, total_steps - warmup_steps
                )
                multiplier = 0.5 * (1.0 + math.cos(math.pi * progress))
            learning_rate = 3.0e-4 * max(0.05, multiplier)
            for group in optimizer.param_groups:
                group["lr"] = learning_rate
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type="cuda", dtype=torch.bfloat16, enabled=use_bfloat16
            ):
                logits, _ = model(inputs, padding_mask)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    targets.reshape(-1),
                    ignore_index=pad_id,
                    label_smoothing=0.01,
                )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            running_loss += float(loss.detach())
            reported += 1
            step += 1
            if step % 100 == 0:
                log(
                    f"prepare step={step}/{total_steps} "
                    f"loss={running_loss / max(1, reported):.4f}"
                )
                running_loss = 0.0
                reported = 0
        log(f"prepare epoch={epoch + 1}/{TRAIN_EPOCHS} complete")


def prepare(corpus: Path, artifact_dir: Path, seed: int, device_name: str) -> None:
    configure_host_threads()
    seed_everything(seed)
    device = require_cuda(device_name)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    sample, corpus_count = reservoir_sample_smiles(
        corpus, TRAIN_SAMPLE_SIZE, random.Random(seed + 11)
    )
    sequences, alphabet, length_stats = build_training_sequences(sample)
    vocabulary = [*SPECIAL_TOKENS, *alphabet]
    if len(vocabulary) >= np.iinfo(np.int16).max:
        raise RuntimeError("SELFIES vocabulary is unexpectedly large")
    token_to_id = {token: index for index, token in enumerate(vocabulary)}
    data = training_array(sequences, token_to_id)
    configuration = {
        "vocab_size": len(vocabulary),
        "pad_id": token_to_id[PAD_TOKEN],
        "max_positions": MAX_SELFIES_TOKENS + 1,
        "d_model": D_MODEL,
        "n_heads": N_HEADS,
        "n_layers": N_LAYERS,
        "d_ff": D_FF,
        "dropout": DROPOUT,
    }
    model = CausalSelfiesTransformer(**configuration)
    log(
        f"prepare corpus_lines={corpus_count} sampled={len(sample)} "
        f"trainable={len(sequences)} vocab={len(vocabulary)}"
    )
    train_rollout_prior(data, model, device, token_to_id[PAD_TOKEN], seed)
    model.to("cpu")
    state = {key: value.detach().contiguous() for key, value in model.state_dict().items()}
    torch.save(state, artifact_dir / MODEL_FILENAME)
    metadata = {
        "schema_version": SCHEMA_VERSION,
        "model": configuration,
        "vocabulary": vocabulary,
        "special_tokens": {
            "pad": PAD_TOKEN,
            "bos": BOS_TOKEN,
            "eos": EOS_TOKEN,
            "unk": UNK_TOKEN,
        },
        "training": {
            "corpus_lines_seen": corpus_count,
            "reservoir_size": len(sample),
            "sequence_count": len(sequences),
            "epochs": TRAIN_EPOCHS,
            "seed": seed,
            "length_statistics": length_stats,
        },
    }
    (artifact_dir / METADATA_FILENAME).write_text(
        json.dumps(metadata, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    log("prepare complete")


class PrefixValuePosterior:
    """Conjugate two-target Bayesian linear model over frozen prefix states."""

    def __init__(
        self, embedding_dim: int, device: torch.device | str = "cpu"
    ) -> None:
        self.embedding_dim = int(embedding_dim)
        self.feature_dim = self.embedding_dim + 1
        self.device = torch.device(device)
        self.precision = (
            torch.eye(self.feature_dim, dtype=torch.float64, device=self.device) * 4.0
        )
        self.precision[0, 0] = 1.0
        self.rhs = torch.zeros(
            (self.feature_dim, 2), dtype=torch.float64, device=self.device
        )
        # Weak prior: median rank and a low probability of an incumbent gain.
        self.rhs[0] = torch.tensor(
            [0.5, 0.1], dtype=torch.float64, device=self.device
        )
        self.mean = torch.zeros(
            (self.feature_dim, 2), dtype=torch.float64, device=self.device
        )
        self.cholesky = torch.linalg.cholesky(self.precision)
        self.label_count = 0
        self.prefix_count = 0

    def _features(self, hidden: torch.Tensor) -> torch.Tensor:
        values = hidden.detach().to(device=self.device, dtype=torch.float64)
        values = values / math.sqrt(self.embedding_dim)
        return torch.cat(
            [
                torch.ones(
                    (len(values), 1), dtype=torch.float64, device=self.device
                ),
                values,
            ],
            dim=1,
        )

    def update(self, hidden_prefixes: torch.Tensor, target: tuple[float, float]) -> None:
        if len(hidden_prefixes) == 0:
            return
        features = self._features(hidden_prefixes)
        weight = 1.0 / len(features)
        target_tensor = torch.tensor(
            target, dtype=torch.float64, device=self.device
        ).view(1, 2)
        self.precision.add_(features.T @ features, alpha=weight)
        self.rhs.add_(features.T @ target_tensor.expand(len(features), -1), alpha=weight)
        self.label_count += 1
        self.prefix_count += len(features)

    def refit(self) -> None:
        jitter = (
            torch.eye(self.feature_dim, dtype=torch.float64, device=self.device)
            * 1.0e-8
        )
        self.cholesky = torch.linalg.cholesky(self.precision + jitter)
        self.mean = torch.cholesky_solve(self.rhs, self.cholesky)

    def draw(self, count: int, generator: torch.Generator) -> torch.Tensor:
        self.refit()
        noise = torch.randn(
            (self.feature_dim, count * 2),
            dtype=torch.float64,
            device=self.device,
            generator=generator,
        )
        deviations = torch.linalg.solve_triangular(
            self.cholesky.T, noise, upper=True
        )
        deviations = deviations.reshape(self.feature_dim, count, 2).permute(1, 0, 2)
        # Known observation noise gives Thompson variation that contracts with data.
        samples = self.mean.unsqueeze(0) + 0.28 * deviations
        return samples.to(dtype=torch.float32)


@dataclass
class ExactTanimotoGPState:
    """Factorized exact GP posterior for one molecular fingerprint view."""

    mean: torch.Tensor
    signal_variance: torch.Tensor
    noise_variance: torch.Tensor
    cholesky: torch.Tensor
    alpha: torch.Tensor


class MultiFingerprintTanimotoGP:
    """Online exact-GP ensemble over six complementary structure views."""

    def __init__(self, device: torch.device) -> None:
        self.device = device
        feature_invariants = rdFingerprintGenerator.GetMorganFeatureAtomInvGen()
        self.generators = (
            rdFingerprintGenerator.GetMorganGenerator(
                radius=2,
                fpSize=SURROGATE_FP_SIZE,
                includeChirality=True,
            ),
            rdFingerprintGenerator.GetMorganGenerator(
                radius=3,
                fpSize=SURROGATE_FP_SIZE,
                includeChirality=True,
            ),
            rdFingerprintGenerator.GetMorganGenerator(
                radius=2,
                fpSize=SURROGATE_FP_SIZE,
                atomInvariantsGenerator=feature_invariants,
            ),
            rdFingerprintGenerator.GetRDKitFPGenerator(
                minPath=1,
                maxPath=7,
                fpSize=SURROGATE_FP_SIZE,
            ),
            rdFingerprintGenerator.GetAtomPairGenerator(
                fpSize=SURROGATE_FP_SIZE,
                includeChirality=True,
            ),
            rdFingerprintGenerator.GetTopologicalTorsionGenerator(
                fpSize=SURROGATE_FP_SIZE,
                includeChirality=True,
            ),
        )
        if len(self.generators) != N_SURROGATE_VIEWS:
            raise RuntimeError("surrogate fingerprint-view invariant failed")
        empty = torch.empty(
            (0, SURROGATE_FP_SIZE), dtype=torch.float64, device=self.device
        )
        self.train_views = [empty.clone() for _ in self.generators]
        self.train_kernels = [
            torch.empty((0, 0), dtype=torch.float64, device=self.device)
            for _ in self.generators
        ]
        self.scores = torch.empty(0, dtype=torch.float64, device=self.device)
        self.states: list[ExactTanimotoGPState | None] = [
            None for _ in self.generators
        ]
        self.heldout_log_likelihood = torch.zeros(
            N_SURROGATE_VIEWS, dtype=torch.float64, device=self.device
        )
        self.heldout_count = torch.zeros(
            N_SURROGATE_VIEWS, dtype=torch.float64, device=self.device
        )

    def _fingerprint_views(self, smiles_batch: Sequence[str]) -> list[torch.Tensor]:
        arrays = [
            np.zeros(
                (len(smiles_batch), SURROGATE_FP_SIZE), dtype=np.float64
            )
            for _ in self.generators
        ]
        for row, smiles in enumerate(smiles_batch):
            molecule = Chem.MolFromSmiles(smiles)
            if molecule is None:
                raise RuntimeError("surrogate received an invalid canonical molecule")
            for view_index, generator in enumerate(self.generators):
                fingerprint = generator.GetFingerprint(molecule)
                DataStructs.ConvertToNumpyArray(
                    fingerprint, arrays[view_index][row]
                )
        return [
            torch.from_numpy(array).to(device=self.device)
            for array in arrays
        ]

    @staticmethod
    def _tanimoto(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
        intersections = left @ right.T
        denominator = (
            left.sum(dim=1, keepdim=True)
            + right.sum(dim=1).unsqueeze(0)
            - intersections
        )
        return torch.where(
            denominator > 0.0,
            intersections / denominator.clamp_min(1.0),
            torch.ones_like(denominator),
        )

    @staticmethod
    def _log_predictive_density(
        targets: torch.Tensor,
        means: torch.Tensor,
        variances: torch.Tensor,
    ) -> torch.Tensor:
        safe_variance = variances.clamp_min(1.0e-10)
        values = -0.5 * (
            (targets - means).square() / safe_variance
            + torch.log(2.0 * math.pi * safe_variance)
        )
        # One surprising observation must not permanently eliminate a view.
        return values.clamp(min=-20.0, max=5.0)

    def _predict_view(
        self,
        view_index: int,
        candidates: torch.Tensor,
        include_noise: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        state = self.states[view_index]
        if state is None:
            raise RuntimeError("surrogate prediction requested before fitting")
        similarities = self._tanimoto(candidates, self.train_views[view_index])
        cross_covariance = state.signal_variance * similarities
        means = state.mean + cross_covariance @ state.alpha
        solved = torch.linalg.solve_triangular(
            state.cholesky,
            cross_covariance.T,
            upper=False,
        )
        variances = state.signal_variance - solved.square().sum(dim=0)
        if include_noise:
            variances = variances + state.noise_variance
        return means.clamp(0.0, 1.0), variances.clamp_min(1.0e-10)

    def _fit(self) -> None:
        if len(self.scores) == 0:
            return
        mean = self.scores.mean()
        residual = self.scores - mean
        empirical_std = residual.square().mean().sqrt()
        signal_std = empirical_std.clamp(min=0.03, max=0.35)
        noise_std = torch.maximum(
            torch.tensor(0.01, dtype=torch.float64, device=self.device),
            0.12 * signal_std,
        )
        signal_variance = signal_std.square()
        noise_variance = noise_std.square()
        identity = torch.eye(
            len(self.scores), dtype=torch.float64, device=self.device
        )
        fitted: list[ExactTanimotoGPState] = []
        for kernel in self.train_kernels:
            covariance = signal_variance * kernel + noise_variance * identity
            cholesky = torch.linalg.cholesky(covariance + 1.0e-10 * identity)
            alpha = torch.cholesky_solve(
                residual.unsqueeze(1), cholesky
            ).squeeze(1)
            fitted.append(
                ExactTanimotoGPState(
                    mean=mean,
                    signal_variance=signal_variance,
                    noise_variance=noise_variance,
                    cholesky=cholesky,
                    alpha=alpha,
                )
            )
        self.states = fitted

    def _initialize_loo_evidence(self) -> None:
        for view_index, state in enumerate(self.states):
            if state is None:
                continue
            inverse_diagonal = torch.diagonal(
                torch.cholesky_inverse(state.cholesky)
            ).clamp_min(1.0e-12)
            loo_variance = inverse_diagonal.reciprocal()
            loo_mean = self.scores - state.alpha / inverse_diagonal
            evidence = self._log_predictive_density(
                self.scores,
                loo_mean.clamp(0.0, 1.0),
                loo_variance,
            )
            self.heldout_log_likelihood[view_index] += evidence.sum()
            self.heldout_count[view_index] += len(evidence)

    def observe(self, smiles_batch: Sequence[str], score_batch: Sequence[float]) -> None:
        if len(smiles_batch) != len(score_batch):
            raise ValueError("surrogate observation cardinality mismatch")
        if not smiles_batch:
            return
        with torch.inference_mode():
            new_views = self._fingerprint_views(smiles_batch)
            new_scores = torch.tensor(
                score_batch, dtype=torch.float64, device=self.device
            )
            previous_count = len(self.scores)
            if previous_count:
                for view_index, view in enumerate(new_views):
                    means, variances = self._predict_view(
                        view_index, view, include_noise=True
                    )
                    evidence = self._log_predictive_density(
                        new_scores, means, variances
                    )
                    self.heldout_log_likelihood[view_index] += evidence.sum()
                    self.heldout_count[view_index] += len(evidence)
            for view_index, new_view in enumerate(new_views):
                old_view = self.train_views[view_index]
                if previous_count:
                    cross = self._tanimoto(old_view, new_view)
                    new_kernel = self._tanimoto(new_view, new_view)
                    old_kernel = self.train_kernels[view_index]
                    top = torch.cat((old_kernel, cross), dim=1)
                    bottom = torch.cat((cross.T, new_kernel), dim=1)
                    self.train_kernels[view_index] = torch.cat(
                        (top, bottom), dim=0
                    )
                    self.train_views[view_index] = torch.cat(
                        (old_view, new_view), dim=0
                    )
                else:
                    self.train_views[view_index] = new_view
                    self.train_kernels[view_index] = self._tanimoto(
                        new_view, new_view
                    )
            self.scores = torch.cat((self.scores, new_scores), dim=0)
            self._fit()
            if not previous_count:
                self._initialize_loo_evidence()

    def ensemble_weights(self) -> torch.Tensor:
        mean_log_likelihood = self.heldout_log_likelihood / self.heldout_count.clamp_min(
            1.0
        )
        predictive_weights = torch.softmax(
            mean_log_likelihood - mean_log_likelihood.max(), dim=0
        )
        # Retain a small Bayesian model-averaging prior so no view is irreversible.
        return 0.90 * predictive_weights + 0.10 / N_SURROGATE_VIEWS

    def select_batch(
        self,
        candidates: Sequence[GeneratedCandidate],
        source_membership: Sequence[set[int]],
        batch_size: int,
    ) -> tuple[list[GeneratedCandidate], dict[str, Any]]:
        if len(candidates) != len(source_membership):
            raise ValueError("candidate source-membership mismatch")
        if len(candidates) < batch_size:
            raise RuntimeError("surrogate terminal union is too small")
        if any(state is None for state in self.states):
            raise RuntimeError("surrogate acquisition requested before fitting")
        with torch.inference_mode():
            candidate_views = self._fingerprint_views(
                [candidate.smiles for candidate in candidates]
            )
            weights = self.ensemble_weights()
            incumbent = self.scores.max()
            expected_improvements: list[torch.Tensor] = []
            for view_index, view in enumerate(candidate_views):
                means, variances = self._predict_view(
                    view_index, view, include_noise=False
                )
                standard_deviation = variances.sqrt().clamp_min(1.0e-8)
                standardized = (means - incumbent) / standard_deviation
                cdf = 0.5 * (
                    1.0 + torch.erf(standardized / math.sqrt(2.0))
                )
                density = torch.exp(-0.5 * standardized.square()) / math.sqrt(
                    2.0 * math.pi
                )
                expected_improvements.append(
                    (means - incumbent) * cdf + standard_deviation * density
                )
            base_acquisition = torch.stack(expected_improvements, dim=0)
            base_acquisition = (
                weights.unsqueeze(1) * base_acquisition.clamp_min(0.0)
            ).sum(dim=0)
            local_penalty = torch.ones(
                len(candidates), dtype=torch.float64, device=self.device
            )
            remaining = torch.ones(
                len(candidates), dtype=torch.bool, device=self.device
            )
            chosen_indices: list[int] = []

            def choose(eligible_indices: Sequence[int]) -> None:
                if not eligible_indices:
                    return
                index_tensor = torch.tensor(
                    eligible_indices, dtype=torch.long, device=self.device
                )
                scores = base_acquisition[index_tensor] * local_penalty[index_tensor]
                chosen = int(index_tensor[int(torch.argmax(scores).item())].item())
                chosen_indices.append(chosen)
                remaining[chosen] = False
                weighted_similarity = torch.zeros(
                    len(candidates), dtype=torch.float64, device=self.device
                )
                for view_index, view in enumerate(candidate_views):
                    similarities = self._tanimoto(
                        view, view[chosen : chosen + 1]
                    ).squeeze(1)
                    weighted_similarity += weights[view_index] * similarities
                # Greedy local penalization uses the closest selected structure.
                exclusion = (1.0 - weighted_similarity).clamp_min(0.02)
                local_penalty.copy_(torch.minimum(local_penalty, exclusion))

            # The four exploration sources retain one oracle-call path; all
            # other calls compete globally instead of inheriting one per lane.
            for source in EXPLORATION_SOURCE_IDS:
                eligible = [
                    index
                    for index, memberships in enumerate(source_membership)
                    if bool(remaining[index].item()) and source in memberships
                ]
                choose(eligible)
            while len(chosen_indices) < batch_size:
                eligible = torch.nonzero(remaining, as_tuple=False).flatten().tolist()
                if not eligible:
                    break
                choose(eligible)
            if len(chosen_indices) != batch_size:
                raise RuntimeError("surrogate could not select a complete batch")
            selected = [candidates[index] for index in chosen_indices]
            statistics = {
                "weights": weights.cpu().tolist(),
                "candidate_count": len(candidates),
                "selected_sources": [
                    sorted(source_membership[index]) for index in chosen_indices
                ],
                "exploration_source_coverage": sum(
                    any(
                        source in source_membership[index]
                        for index in chosen_indices
                    )
                    for source in EXPLORATION_SOURCE_IDS
                ),
                "maximum_ei": float(base_acquisition.max().item()),
            }
            return selected, statistics


@dataclass
class TreeNode:
    tokens: tuple[int, ...]
    prior: float = 1.0
    parent: TreeNode | None = None
    children: dict[int, TreeNode] = field(default_factory=dict)
    action_order: list[int] | None = None
    action_priors: dict[int, float] = field(default_factory=dict)
    action_cursor: int = 0
    visits: int = 0
    value_sum: float = 0.0
    best_value: float = 0.0
    terminal: bool = False
    closed: bool = False

    @property
    def value(self) -> float:
        if self.visits == 0:
            return 0.5
        average = self.value_sum / self.visits
        return 0.5 * average + 0.5 * self.best_value


class ProgressiveWideningTree:
    def __init__(
        self,
        tree_index: int,
        guided: bool,
        eos_id: int,
        max_tokens: int,
        seed: int,
    ) -> None:
        self.tree_index = int(tree_index)
        self.guided = bool(guided)
        self.eos_id = int(eos_id)
        self.max_tokens = int(max_tokens)
        self.rng = np.random.default_rng(seed)
        self.root = TreeNode(tokens=())

    def _widening_limit(self, node: TreeNode) -> int:
        visits = max(1, node.visits)
        return max(1, int(PW_C * visits**PW_ALPHA + PW_BETA))

    def select_leaf(self) -> tuple[list[TreeNode], TreeNode]:
        node = self.root
        path = [node]
        while True:
            if node.terminal or node.action_order is None:
                return path, node
            limit = self._widening_limit(node)
            can_widen = (
                node.action_cursor < len(node.action_order)
                and len(node.children) < limit
            )
            active_children = [child for child in node.children.values() if not child.closed]
            if can_widen or not active_children:
                while node.action_cursor < len(node.action_order):
                    action = node.action_order[node.action_cursor]
                    node.action_cursor += 1
                    if action in node.children:
                        continue
                    tokens = (*node.tokens, action)
                    child = TreeNode(
                        tokens=tokens,
                        prior=node.action_priors[action],
                        parent=node,
                        terminal=(
                            action == self.eos_id or len(tokens) >= self.max_tokens
                        ),
                    )
                    node.children[action] = child
                    path.append(child)
                    return path, child
                if not active_children:
                    node.closed = node is not self.root
                    return path, node
            root_scale = math.sqrt(max(1, node.visits))
            best_child: TreeNode | None = None
            best_score = -float("inf")
            for child in active_children:
                exploration = PUCT_C * child.prior * root_scale / (1 + child.visits)
                score = child.value + exploration + 1.0e-9 * float(self.rng.random())
                if score > best_score:
                    best_child = child
                    best_score = score
            if best_child is None:
                return path, node
            node = best_child
            path.append(node)

    def install_actions(self, node: TreeNode, probabilities: np.ndarray) -> None:
        if node.terminal:
            node.closed = True
            return
        candidates: list[tuple[int, float, float]] = []
        for action, probability in enumerate(probabilities.tolist()):
            if probability <= 0.0:
                continue
            gumbel = float(self.rng.gumbel())
            priority = math.log(max(probability, 1.0e-12)) + 0.12 * gumbel
            candidates.append((action, float(probability), priority))
        candidates.sort(key=lambda item: item[2], reverse=True)
        node.action_order = [item[0] for item in candidates]
        node.action_priors = {item[0]: item[1] for item in candidates}

    @staticmethod
    def backpropagate(path: Sequence[TreeNode], value: float) -> None:
        bounded = min(1.0, max(0.0, float(value)))
        for node in path:
            node.visits += 1
            node.value_sum += bounded
            node.best_value = max(node.best_value, bounded)

    def sample_anchor(self) -> tuple[int, ...]:
        node = self.root
        depth = 0
        while node.children and depth < self.max_tokens:
            children = list(node.children.values())
            visits = np.asarray([child.visits + 0.25 for child in children], dtype=float)
            priors = np.asarray([max(child.prior, 1.0e-9) for child in children])
            temperature = 0.70 if self.guided else 1.0
            weights = visits ** (1.0 / temperature) * priors**0.15
            weights /= weights.sum()
            node = children[int(self.rng.choice(len(children), p=weights))]
            depth += 1
            if node.terminal:
                break
            if depth >= 2 and self.rng.random() < 0.12:
                break
        return node.tokens


@dataclass
class GeneratedCandidate:
    source: int
    smiles: str
    token_ids: tuple[int, ...]
    prior_quality: float
    predicted_value: float
    fingerprint: Any


class SelfiesPUCTOptimizer:
    def __init__(self, artifact_dir: Path, seed: int, device_name: str) -> None:
        configure_host_threads()
        seed_everything(seed)
        self.device = require_cuda(device_name)
        metadata = json.loads(
            (artifact_dir / METADATA_FILENAME).read_text(encoding="utf-8")
        )
        if int(metadata.get("schema_version", -1)) != SCHEMA_VERSION:
            raise RuntimeError("unsupported prepared artifact schema")
        self.vocabulary = [str(item) for item in metadata["vocabulary"]]
        self.token_to_id = {
            token: index for index, token in enumerate(self.vocabulary)
        }
        self.pad_id = self.token_to_id[PAD_TOKEN]
        self.bos_id = self.token_to_id[BOS_TOKEN]
        self.eos_id = self.token_to_id[EOS_TOKEN]
        self.unk_id = self.token_to_id[UNK_TOKEN]
        self.max_tokens = int(metadata["model"]["max_positions"]) - 1
        self.model = CausalSelfiesTransformer(**metadata["model"])
        state = torch.load(
            artifact_dir / MODEL_FILENAME,
            map_location="cpu",
            weights_only=True,
        )
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval()
        self.use_bfloat16 = torch.cuda.is_bf16_supported()
        self.posterior = PrefixValuePosterior(self.model.d_model, self.device)
        self.surrogate = MultiFingerprintTanimotoGP(self.device)
        self.score_history: list[float] = []
        self.seen: set[str] = set()
        self.novelty_fingerprints: list[Any] = []
        self.fp_generator = rdFingerprintGenerator.GetMorganGenerator(
            radius=2, fpSize=2048
        )
        self.seed = int(seed)
        self.round_index = 0
        self.numpy_rng = np.random.default_rng(seed + 101)
        self.posterior_rng = torch.Generator(device=self.device)
        self.posterior_rng.manual_seed(seed + 211)
        self.cuda_rng = torch.Generator(device=self.device)
        self.cuda_rng.manual_seed(seed + 307)
        invalid = {self.pad_id, self.bos_id, self.unk_id}
        self.invalid_action_ids = sorted(invalid)
        self.current_draws: torch.Tensor | None = None
        self.fallback_prior_count = 0
        self.fallback_constructed_count = 0

    def _encode_smiles(self, smiles: str) -> tuple[int, ...] | None:
        tokens = smiles_to_selfies_tokens(smiles)
        if tokens is None:
            return None
        ids = [self.token_to_id.get(token, self.unk_id) for token in tokens]
        return tuple(ids[: self.max_tokens]) if ids else None

    def _canonicalize_smiles(self, smiles: str) -> tuple[str, Any] | None:
        try:
            molecule = Chem.MolFromSmiles(smiles)
            if molecule is None:
                return None
            Chem.SanitizeMol(molecule)
            if len(Chem.GetMolFrags(molecule)) != 1:
                return None
            heavy_atoms = molecule.GetNumHeavyAtoms()
            if not 4 <= heavy_atoms <= 70:
                return None
            if any(atom.GetNumRadicalElectrons() for atom in molecule.GetAtoms()):
                return None
            canonical = Chem.MolToSmiles(
                molecule, canonical=True, isomericSmiles=True
            )
            fingerprint = self.fp_generator.GetFingerprint(molecule)
        except Exception:
            return None
        return canonical, fingerprint

    def _decode_tokens(self, token_ids: Sequence[int]) -> tuple[str, Any] | None:
        symbols: list[str] = []
        for token_id in token_ids:
            if token_id == self.eos_id:
                break
            if token_id in (self.pad_id, self.bos_id, self.unk_id):
                continue
            symbols.append(self.vocabulary[token_id])
        if not symbols:
            return None
        try:
            smiles = sf.decoder("".join(symbols))
        except Exception:
            return None
        return self._canonicalize_smiles(smiles)

    def _add_seen(self, smiles: str) -> str | None:
        canonicalized = self._canonicalize_smiles(smiles)
        if canonicalized is None:
            return None
        canonical, fingerprint = canonicalized
        if canonical not in self.seen:
            self.seen.add(canonical)
            self.novelty_fingerprints.append(fingerprint)
        return canonical

    @torch.inference_mode()
    def _model_batch(
        self, prefixes: Sequence[Sequence[int]]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not prefixes:
            return (
                torch.empty((0, self.model.d_model), device=self.device),
                torch.empty((0, len(self.vocabulary)), device=self.device),
            )
        clipped = []
        for prefix in prefixes:
            tokens = tuple(prefix[: self.max_tokens])
            if self.eos_id in tokens:
                tokens = tokens[: tokens.index(self.eos_id)]
            clipped.append(tokens)
        lengths = [len(prefix) for prefix in clipped]
        width = max(lengths) + 1
        inputs = torch.full(
            (len(clipped), width),
            self.pad_id,
            dtype=torch.long,
            device=self.device,
        )
        inputs[:, 0] = self.bos_id
        for row, prefix in enumerate(clipped):
            if prefix:
                inputs[row, 1 : len(prefix) + 1] = torch.tensor(
                    prefix, dtype=torch.long, device=self.device
                )
        padding_mask = inputs.eq(self.pad_id)
        with torch.autocast(
            device_type="cuda", dtype=torch.bfloat16, enabled=self.use_bfloat16
        ):
            logits, hidden = self.model(inputs, padding_mask)
        rows = torch.arange(len(clipped), device=self.device)
        positions = torch.tensor(lengths, device=self.device)
        return hidden[rows, positions].float(), logits[rows, positions].float()

    @torch.inference_mode()
    def _all_prefix_hidden(
        self, token_sequences: Sequence[Sequence[int]]
    ) -> list[torch.Tensor]:
        if not token_sequences:
            return []
        clipped = [tuple(tokens[: self.max_tokens]) for tokens in token_sequences]
        lengths = [len(tokens) for tokens in clipped]
        width = max(lengths) + 1
        inputs = torch.full(
            (len(clipped), width),
            self.pad_id,
            dtype=torch.long,
            device=self.device,
        )
        inputs[:, 0] = self.bos_id
        for row, tokens in enumerate(clipped):
            if tokens:
                inputs[row, 1 : len(tokens) + 1] = torch.tensor(
                    tokens, dtype=torch.long, device=self.device
                )
        padding_mask = inputs.eq(self.pad_id)
        with torch.autocast(
            device_type="cuda", dtype=torch.bfloat16, enabled=self.use_bfloat16
        ):
            _, hidden = self.model(inputs, padding_mask)
        return [hidden[row, 1 : length + 1].float() for row, length in enumerate(lengths)]

    def _prequential_target(self, score: float) -> tuple[float, float]:
        if not self.score_history:
            return 0.5, 0.5
        history = np.asarray(self.score_history, dtype=float)
        less = float(np.sum(history < score))
        tied = float(np.sum(history == score))
        rank = (less + 0.5 * tied) / len(history)
        improvement = float(score > float(np.max(history)) + 1.0e-12)
        return float(rank), improvement

    def observe_scored(self, observations: Sequence[dict[str, Any]]) -> None:
        encoded: list[tuple[int, ...]] = []
        targets: list[tuple[float, float]] = []
        surrogate_smiles: list[str] = []
        surrogate_scores: list[float] = []
        for observation in observations:
            smiles = str(observation.get("canonical_smiles", observation["smiles"]))
            score = float(observation["score"])
            target = self._prequential_target(score)
            self.score_history.append(score)
            canonical = self._add_seen(smiles)
            if canonical is None:
                raise RuntimeError("oracle returned an invalid accepted molecule")
            surrogate_smiles.append(canonical)
            surrogate_scores.append(score)
            token_ids = self._encode_smiles(canonical)
            if token_ids:
                encoded.append(token_ids)
                targets.append(target)
        hidden_batches = self._all_prefix_hidden(encoded)
        for hidden, target in zip(hidden_batches, targets):
            self.posterior.update(hidden, target)
        self.posterior.refit()
        self.surrogate.observe(surrogate_smiles, surrogate_scores)

    def _augmented_features(self, hidden: torch.Tensor) -> torch.Tensor:
        normalized = hidden / math.sqrt(self.model.d_model)
        return torch.cat(
            [torch.ones((len(hidden), 1), device=hidden.device), normalized], dim=1
        )

    def _action_probabilities(
        self, logits: torch.Tensor, prefix_lengths: Sequence[int]
    ) -> np.ndarray:
        masked = logits.clone()
        masked[:, self.invalid_action_ids] = -torch.inf
        for row, length in enumerate(prefix_lengths):
            if length < MIN_TERMINAL_TOKENS:
                masked[row, self.eos_id] = -torch.inf
        probabilities = torch.softmax(masked, dim=-1)
        return probabilities.cpu().numpy()

    def _run_search(
        self, draws: torch.Tensor
    ) -> tuple[list[ProgressiveWideningTree], int]:
        trees = [
            ProgressiveWideningTree(
                tree_index=index,
                guided=index < N_GUIDED_TREES,
                eos_id=self.eos_id,
                max_tokens=self.max_tokens,
                seed=self.seed + 10_003 * (self.round_index + 1) + 997 * index,
            )
            for index in range(N_TREES)
        ]
        expansions = 0
        for _ in range(SEARCH_CYCLES):
            selected = [tree.select_leaf() for tree in trees]
            leaves = [item[1] for item in selected]
            hidden, logits = self._model_batch([leaf.tokens for leaf in leaves])
            features = self._augmented_features(hidden)
            assigned_draws = torch.zeros(
                (N_TREES, self.posterior.feature_dim, 2),
                dtype=torch.float32,
                device=self.device,
            )
            assigned_draws[:N_GUIDED_TREES] = draws
            predictions = torch.einsum("bd,bdk->bk", features, assigned_draws)
            predictions = predictions.clamp(0.0, 1.0)
            values = 0.75 * predictions[:, 0] + 0.25 * predictions[:, 1]
            values[N_GUIDED_TREES:] = 0.5
            probabilities = self._action_probabilities(
                logits, [len(leaf.tokens) for leaf in leaves]
            )
            for index, (path, leaf) in enumerate(selected):
                if leaf.terminal:
                    leaf.closed = True
                else:
                    trees[index].install_actions(leaf, probabilities[index])
                trees[index].backpropagate(path, float(values[index].item()))
                expansions += 1
        if expansions > MAX_PREFIX_EXPANSIONS:
            raise RuntimeError("prefix expansion cap exceeded")
        return trees, expansions

    @torch.inference_mode()
    def _neural_rollouts(
        self,
        requests: Sequence[tuple[int, tuple[int, ...], float]],
        top_p: float = ROLLOUT_TOP_P,
    ) -> list[tuple[int, tuple[int, ...], float]]:
        sequences = [list(request[1][: self.max_tokens]) for request in requests]
        sources = [int(request[0]) for request in requests]
        temperatures = [float(request[2]) for request in requests]
        log_probabilities = [0.0 for _ in requests]
        sampled_counts = [0 for _ in requests]
        done = [self.eos_id in sequence or len(sequence) >= self.max_tokens for sequence in sequences]
        for _ in range(self.max_tokens + 1):
            active = [index for index, finished in enumerate(done) if not finished]
            if not active:
                break
            prefixes = [sequences[index] for index in active]
            _, logits = self._model_batch(prefixes)
            temperature_tensor = torch.tensor(
                [temperatures[index] for index in active],
                dtype=torch.float32,
                device=self.device,
            ).unsqueeze(1)
            logits = logits / temperature_tensor
            logits[:, self.invalid_action_ids] = -torch.inf
            for row, request_index in enumerate(active):
                if len(sequences[request_index]) < MIN_TERMINAL_TOKENS:
                    logits[row, self.eos_id] = -torch.inf
            probabilities = torch.softmax(logits, dim=-1)
            sorted_probabilities, sorted_indices = torch.sort(
                probabilities, dim=-1, descending=True
            )
            cumulative = torch.cumsum(sorted_probabilities, dim=-1)
            remove = cumulative - sorted_probabilities >= top_p
            filtered = sorted_probabilities.masked_fill(remove, 0.0)
            filtered /= filtered.sum(dim=-1, keepdim=True).clamp_min(1.0e-12)
            sampled_rank = torch.multinomial(
                filtered, num_samples=1, generator=self.cuda_rng
            )
            sampled_tokens = sorted_indices.gather(1, sampled_rank).squeeze(1)
            original_probability = probabilities.gather(
                1, sampled_tokens.unsqueeze(1)
            ).squeeze(1)
            sampled_tokens_cpu = sampled_tokens.cpu().tolist()
            probabilities_cpu = original_probability.cpu().tolist()
            for row, request_index in enumerate(active):
                token_id = int(sampled_tokens_cpu[row])
                sequences[request_index].append(token_id)
                log_probabilities[request_index] += math.log(
                    max(float(probabilities_cpu[row]), 1.0e-12)
                )
                sampled_counts[request_index] += 1
                if token_id == self.eos_id or len(sequences[request_index]) >= self.max_tokens:
                    done[request_index] = True
        results = []
        for source, sequence, total_logp, count in zip(
            sources, sequences, log_probabilities, sampled_counts
        ):
            average_logp = total_logp / max(1, count)
            results.append((source, tuple(sequence), average_logp))
        return results

    def _score_generated(
        self,
        generated: Sequence[tuple[int, tuple[int, ...], float]],
        draws: torch.Tensor,
    ) -> list[GeneratedCandidate]:
        provisional: list[tuple[int, tuple[int, ...], float, str, Any]] = []
        local_seen: set[tuple[int, str]] = set()
        for source, tokens, average_logp in generated:
            decoded = self._decode_tokens(tokens)
            if decoded is None:
                continue
            smiles, fingerprint = decoded
            if smiles in self.seen or (source, smiles) in local_seen:
                continue
            local_seen.add((source, smiles))
            provisional.append((source, tokens, average_logp, smiles, fingerprint))
        if not provisional:
            return []
        hidden, _ = self._model_batch([item[1] for item in provisional])
        features = self._augmented_features(hidden)
        candidates: list[GeneratedCandidate] = []
        for row, (source, tokens, average_logp, smiles, fingerprint) in enumerate(provisional):
            if source < N_GUIDED_TREES:
                targets = features[row] @ draws[source]
                targets = targets.clamp(0.0, 1.0)
                predicted = float((0.75 * targets[0] + 0.25 * targets[1]).item())
            else:
                predicted = 0.5
            prior_quality = math.exp(max(-20.0, min(0.0, average_logp)))
            candidates.append(
                GeneratedCandidate(
                    source=source,
                    smiles=smiles,
                    token_ids=tokens,
                    prior_quality=prior_quality,
                    predicted_value=predicted,
                    fingerprint=fingerprint,
                )
            )
        return candidates

    def _candidate_pools(
        self,
        trees: Sequence[ProgressiveWideningTree],
        draws: torch.Tensor,
    ) -> list[list[GeneratedCandidate]]:
        requests: list[tuple[int, tuple[int, ...], float]] = []
        for tree in trees:
            temperature = 0.90 if tree.guided else 1.03
            for _ in range(ROLLOUTS_PER_TREE):
                requests.append((tree.tree_index, tree.sample_anchor(), temperature))
        generated = self._neural_rollouts(requests)
        candidates = self._score_generated(generated, draws)
        pools: list[list[GeneratedCandidate]] = [[] for _ in range(N_TREES)]
        for candidate in candidates:
            pools[candidate.source].append(candidate)
        # A second tree-native rollout wave repairs only sparse lanes.
        sparse = [index for index, pool in enumerate(pools) if len(pool) < 3]
        if sparse:
            extra_requests: list[tuple[int, tuple[int, ...], float]] = []
            for index in sparse:
                tree = trees[index]
                temperature = 0.95 if tree.guided else 1.08
                for _ in range(32):
                    extra_requests.append((index, tree.sample_anchor(), temperature))
            for candidate in self._score_generated(
                self._neural_rollouts(extra_requests, top_p=0.998), draws
            ):
                known = {item.smiles for item in pools[candidate.source]}
                if candidate.smiles not in known:
                    pools[candidate.source].append(candidate)
        return pools

    def _novelty(
        self, fingerprint: Any, selected_fingerprints: Sequence[Any]
    ) -> float:
        references = [*self.novelty_fingerprints, *selected_fingerprints]
        if not references:
            return 1.0
        similarities = DataStructs.BulkTanimotoSimilarity(fingerprint, references)
        return 1.0 - max(float(value) for value in similarities)

    @staticmethod
    def _terminal_union(
        pools: Sequence[Sequence[GeneratedCandidate]],
    ) -> tuple[list[GeneratedCandidate], list[set[int]]]:
        union: list[GeneratedCandidate] = []
        source_membership: list[set[int]] = []
        index_by_smiles: dict[str, int] = {}
        for source, pool in enumerate(pools):
            for candidate in pool:
                known_index = index_by_smiles.get(candidate.smiles)
                if known_index is not None:
                    source_membership[known_index].add(source)
                    continue
                index_by_smiles[candidate.smiles] = len(union)
                union.append(candidate)
                source_membership.append({source})
        return union, source_membership

    def _prior_fill(
        self,
        needed: int,
        draws: torch.Tensor,
        chosen_smiles: set[str],
        selected_fingerprints: list[Any],
    ) -> list[GeneratedCandidate]:
        result: list[GeneratedCandidate] = []
        for attempt in range(12):
            if len(result) >= needed:
                break
            requests = [
                (
                    N_GUIDED_TREES + (index % 2),
                    (),
                    min(1.25, 1.08 + 0.015 * attempt),
                )
                for index in range(128)
            ]
            candidates = self._score_generated(
                self._neural_rollouts(requests, top_p=0.999), draws
            )
            while candidates and len(result) < needed:
                candidate = max(
                    (
                        item
                        for item in candidates
                        if item.smiles not in chosen_smiles
                    ),
                    key=lambda item: self._novelty(
                        item.fingerprint, selected_fingerprints
                    ),
                    default=None,
                )
                if candidate is None:
                    break
                result.append(candidate)
                chosen_smiles.add(candidate.smiles)
                selected_fingerprints.append(candidate.fingerprint)
                candidates = [item for item in candidates if item.smiles != candidate.smiles]
        self.fallback_prior_count += len(result)
        return result

    def _constructed_fill(
        self,
        needed: int,
        chosen_smiles: set[str],
        selected_fingerprints: list[Any],
    ) -> list[GeneratedCandidate]:
        # Last-resort protocol safety remains a fresh SELFIES token construction.
        preferred = [
            token
            for token in ("[C]", "[N]", "[O]", "[=C]", "[S]", "[F]", "[Cl]")
            if token in self.token_to_id
        ]
        if not preferred:
            preferred = [
                token
                for token in self.vocabulary
                if token.startswith("[") and "Ring" not in token and "Branch" not in token
            ]
        atom_ids = [self.token_to_id[token] for token in preferred]
        result: list[GeneratedCandidate] = []
        for _ in range(20_000):
            if len(result) >= needed:
                break
            length = int(self.numpy_rng.integers(7, 28))
            tokens = tuple(int(self.numpy_rng.choice(atom_ids)) for _ in range(length))
            decoded = self._decode_tokens(tokens)
            if decoded is None:
                continue
            smiles, fingerprint = decoded
            if smiles in self.seen or smiles in chosen_smiles:
                continue
            candidate = GeneratedCandidate(
                source=N_GUIDED_TREES,
                smiles=smiles,
                token_ids=tokens,
                prior_quality=0.0,
                predicted_value=0.5,
                fingerprint=fingerprint,
            )
            result.append(candidate)
            chosen_smiles.add(smiles)
            selected_fingerprints.append(fingerprint)
        if len(result) != needed:
            raise RuntimeError("could not construct a complete unique de novo batch")
        self.fallback_constructed_count += len(result)
        return result

    def suggest(self) -> list[str]:
        draws = self.posterior.draw(N_GUIDED_TREES, self.posterior_rng).to(self.device)
        self.current_draws = draws
        trees, expansions = self._run_search(draws)
        pools = self._candidate_pools(trees, draws)
        terminal_union, source_membership = self._terminal_union(pools)
        if len(terminal_union) < SURROGATE_BATCH_SIZE:
            chosen_smiles = {candidate.smiles for candidate in terminal_union}
            selected_fingerprints = [
                candidate.fingerprint for candidate in terminal_union
            ]
            needed = SURROGATE_BATCH_SIZE - len(terminal_union)
            fillers = self._prior_fill(
                needed, draws, chosen_smiles, selected_fingerprints
            )
            if len(fillers) < needed:
                fillers.extend(
                    self._constructed_fill(
                        needed - len(fillers),
                        chosen_smiles,
                        selected_fingerprints,
                    )
                )
            for candidate in fillers:
                terminal_union.append(candidate)
                source_membership.append({candidate.source})
        selected, surrogate_stats = self.surrogate.select_batch(
            terminal_union,
            source_membership,
            SURROGATE_BATCH_SIZE,
        )
        batch = [candidate.smiles for candidate in selected]
        if len(batch) != 10 or len(set(batch)) != 10:
            raise RuntimeError("internal batch cardinality invariant failed")
        for smiles in batch:
            canonical = self._add_seen(smiles)
            if canonical is None:
                raise RuntimeError("a locally validated proposal became invalid")
        pool_sizes = ",".join(str(len(pool)) for pool in pools)
        gp_weights = ",".join(
            f"{float(weight):.3f}" for weight in surrogate_stats["weights"]
        )
        selected_sources = ";".join(
            "+".join(str(source) for source in memberships)
            for memberships in surrogate_stats["selected_sources"]
        )
        log(
            f"round={self.round_index} expansions={expansions}/{MAX_PREFIX_EXPANSIONS} "
            f"guided_trees=8 prior_trees=2 "
            f"exploration_source_coverage="
            f"{surrogate_stats['exploration_source_coverage']} "
            f"posterior_labels={self.posterior.label_count} "
            f"prefix_backups={self.posterior.prefix_count} pools={pool_sizes} "
            f"terminal_union={surrogate_stats['candidate_count']} "
            f"gp_labels={len(self.surrogate.scores)} gp_weights={gp_weights} "
            f"maximum_ei={surrogate_stats['maximum_ei']:.6g} "
            f"selected_sources={selected_sources} "
            f"prior_fill_total={self.fallback_prior_count} "
            f"constructed_fill_total={self.fallback_constructed_count}"
        )
        self.round_index += 1
        return batch


def emit(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def read_message() -> dict[str, Any] | None:
    line = sys.stdin.readline()
    if not line:
        return None
    message = json.loads(line)
    if not isinstance(message, dict):
        raise ValueError("protocol message must be a JSON object")
    return message


def run(artifact_dir: Path, device_name: str) -> None:
    first = read_message()
    if first is None or first.get("type") != "init":
        raise RuntimeError("the first protocol message must be init")
    if int(first.get("protocol_version", -1)) != 1:
        raise RuntimeError("unsupported protocol version")
    seed = int(first["seed"])
    optimizer = SelfiesPUCTOptimizer(artifact_dir, seed, device_name)
    initial = first.get("initial_observations")
    if not isinstance(initial, list) or not initial:
        raise RuntimeError("init must contain labeled initial observations")
    optimizer.observe_scored(initial)
    if int(first.get("budget_remaining", 0)) > 0:
        emit({"type": "suggest", "smiles": optimizer.suggest()})
    while True:
        message = read_message()
        if message is None:
            raise RuntimeError("protocol input closed before stop")
        message_type = message.get("type")
        if message_type == "stop":
            return
        if message_type != "observe":
            raise RuntimeError("expected observe or stop")
        accepted = message.get("accepted", [])
        if not isinstance(accepted, list):
            raise RuntimeError("observe.accepted must be a list")
        if accepted:
            optimizer.observe_scored(accepted)
        if int(message.get("budget_remaining", 0)) > 0:
            emit({"type": "suggest", "smiles": optimizer.suggest()})


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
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
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    RDLogger.DisableLog("rdApp.*")
    args = parse_args(argv)
    if args.mode == "prepare":
        prepare(args.corpus, args.artifact_dir, args.seed, args.device)
    else:
        run(args.artifact_dir, args.device)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
