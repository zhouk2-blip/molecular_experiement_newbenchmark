#!/usr/bin/env python3
"""COWBOYS latent BO with an ESS-resampled twisted-SMC population."""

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
FINGERPRINT_SIZE = 2048
LATENT_DIM = 64
PARTICLE_COUNT = 128
ESS_RESAMPLE_FRACTION = 0.50
TEMPERING_ESS_FRACTION = 0.75
MAX_TEMPERING_STAGES = 24
MIN_TEMPERING_INCREMENT = 0.02
PROTECTED_LINEAGE_COUNT = 32
PCN_REJUVENATION_STEPS = 3
PCN_BETA = 0.20
DECODER_TEMPERATURE = 0.82
MAX_HEAVY_ATOMS = 45
INITIALIZATION_ROUNDS = 16
COMPLETION_ROUNDS = 16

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
    """Compact sequence VAE whose standard-normal latent is the pCN prior."""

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
        # Repeating z at every autoregressive step keeps short pCN moves
        # observable in decoded structure instead of letting the GRU forget z.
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
            choice = torch.multinomial(
                torch.softmax(top_values, dim=-1),
                1,
            ).squeeze(1)
            following = top_indices.gather(1, choice[:, None]).squeeze(1)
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
        output: list[list[int]] = []
        for row in matrix:
            tokens: list[int] = []
            for raw_token in row.tolist():
                token = int(raw_token)
                if token == eos_id:
                    break
                tokens.append(token)
            output.append(tokens)
        return output


def reservoir_smiles(corpus: Path, limit: int, seed: int) -> list[str]:
    """Make a deterministic unlabeled training reservoir without publishing it."""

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
        ids = [token_to_id[BOS]]
        ids.extend(
            token_to_id.get(token, token_to_id[UNK]) for token in tokens
        )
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
    if len(Chem.GetMolFrags(molecule)) != 1:
        return None
    if proposal_bounds and molecule.GetNumHeavyAtoms() > MAX_HEAVY_ATOMS:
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


class TanimotoGP:
    """Exact task-local GP using the COWBOYS Morgan-Tanimoto structure view."""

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
                            + 0.5
                            * len(targets)
                            * math.log(2.0 * math.pi)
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
        diagnostic(
            f"tanimoto_gp labels={len(targets)} noise={fitted.noise:.4f} "
            f"incumbent={float(targets.max()):.6f}"
        )
        return fitted

    def log_probability_of_improvement(self, features: np.ndarray) -> np.ndarray:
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
        standardized_improvement = (
            mean - self.best_standardized
        ) / torch.sqrt(variance)
        values = standardized_improvement.detach().cpu().numpy()
        log_pi = np.asarray(log_ndtr(values), dtype=np.float64)
        return np.nan_to_num(
            log_pi,
            nan=-1.0e12,
            neginf=-1.0e12,
            posinf=0.0,
        )


@dataclass(frozen=True)
class TemperedLogPITarget:
    """Geometric bridge between consecutive task-local GP likelihood tilts."""

    previous_gp: TanimotoGP | None
    current_gp: TanimotoGP
    temperature: float

    def log_probability_of_improvement(
        self,
        features: np.ndarray,
    ) -> np.ndarray:
        current = self.current_gp.log_probability_of_improvement(features)
        if self.previous_gp is None:
            return self.temperature * current
        previous = self.previous_gp.log_probability_of_improvement(features)
        return previous + self.temperature * (current - previous)


@dataclass
class CandidateRecord:
    smiles: str
    log_pi: float
    visits: int = 1


class TwistedSMCCowboys:
    """Persistent population COWBOYS with observation-twisted SMC updates."""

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

        self.latents: Tensor | None = None
        self.particle_smiles: list[str] = []
        self.particle_features = np.empty(
            (0, FINGERPRINT_SIZE),
            dtype=np.float64,
        )
        self.previous_log_pi = np.zeros(PARTICLE_COUNT, dtype=np.float64)
        self.previous_gp: TanimotoGP | None = None
        self.log_weights = np.full(
            PARTICLE_COUNT,
            -math.log(PARTICLE_COUNT),
            dtype=np.float64,
        )
        self.lineages = np.arange(PARTICLE_COUNT, dtype=np.int64)
        self.batch_index = 0
        self.total_tempering_stages = 0
        self.total_resamples = 0
        self.total_pcn_accepted = 0
        self.total_pcn_valid = 0
        self.total_completion_draws = 0

    def feature(
        self,
        smiles: str,
        *,
        proposal_bounds: bool,
    ) -> tuple[str, np.ndarray] | None:
        parsed = parse_molecule(smiles, proposal_bounds=proposal_bounds)
        if parsed is None:
            return None
        canonical, molecule = parsed
        if canonical not in self.feature_cache:
            self.feature_cache[canonical] = morgan_count_fingerprint(molecule)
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
            parsed = self.feature(smiles, proposal_bounds=True)
            if parsed is None:
                smiles_output.append(None)
                feature_output.append(None)
                continue
            canonical, features = parsed
            smiles_output.append(canonical)
            feature_output.append(features)
        return smiles_output, feature_output

    def initialize_particles(self) -> None:
        latent_rows: list[Tensor] = []
        smiles_rows: list[str] = []
        feature_rows: list[np.ndarray] = []
        decoded_total = 0
        for _ in range(INITIALIZATION_ROUNDS):
            latents = torch.randn(
                (256, self.model.latent_dim),
                dtype=torch.float32,
                device=self.device,
            )
            decoded_smiles, decoded_features = self.decode_latents(latents)
            decoded_total += len(decoded_smiles)
            for index, (smiles, features) in enumerate(
                zip(decoded_smiles, decoded_features)
            ):
                if smiles is None or features is None:
                    continue
                latent_rows.append(latents[index].detach().clone())
                smiles_rows.append(smiles)
                feature_rows.append(features)
                if len(latent_rows) == PARTICLE_COUNT:
                    break
            if len(latent_rows) == PARTICLE_COUNT:
                break
        if len(latent_rows) != PARTICLE_COUNT:
            raise RuntimeError(
                "SELFIES-VAE could not initialize 128 valid latent particles"
            )
        self.latents = torch.stack(latent_rows)
        self.particle_smiles = smiles_rows
        self.particle_features = np.stack(feature_rows)
        self.previous_log_pi = np.zeros(PARTICLE_COUNT, dtype=np.float64)
        self.previous_gp = None
        self.log_weights.fill(-math.log(PARTICLE_COUNT))
        self.lineages = np.arange(PARTICLE_COUNT, dtype=np.int64)
        diagnostic(
            f"smc_initialized particles={PARTICLE_COUNT} "
            f"decoder_draws={decoded_total} "
            f"unique={len(set(smiles_rows))}"
        )

    def fit_gp(self) -> TanimotoGP:
        if len(self.history_scores) < 2:
            raise RuntimeError("at least two task-local observations are required")
        training_features = np.stack(
            [self.feature_cache[smiles] for smiles in self.history_smiles]
        )
        targets = np.asarray(self.history_scores, dtype=np.float64)
        return TanimotoGP.fit(training_features, targets, self.device)

    def systematic_draw(
        self,
        probabilities: np.ndarray,
        count: int,
    ) -> np.ndarray:
        """Draw a deterministic-size systematic sample using the task RNG."""

        if count <= 0:
            return np.empty(0, dtype=np.int64)
        values = np.asarray(probabilities, dtype=np.float64)
        total = float(values.sum())
        if not math.isfinite(total) or total <= 0.0:
            values = np.full(len(values), 1.0 / len(values), dtype=np.float64)
        else:
            values = values / total
        positions = (
            self.rng.random() / count
            + np.arange(count, dtype=np.float64) / count
        )
        cumulative = np.cumsum(values)
        cumulative[-1] = 1.0
        return np.searchsorted(cumulative, positions, side="right")

    def normalize_log_weights(
        self,
        log_weights: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        normalization = float(logsumexp(log_weights))
        if not math.isfinite(normalization):
            normalized = np.full(
                PARTICLE_COUNT,
                -math.log(PARTICLE_COUNT),
                dtype=np.float64,
            )
        else:
            normalized = np.asarray(
                log_weights - normalization,
                dtype=np.float64,
            )
        probabilities = np.exp(normalized)
        total = float(probabilities.sum())
        if not math.isfinite(total) or total <= 0.0:
            probabilities = np.full(
                PARTICLE_COUNT,
                1.0 / PARTICLE_COUNT,
                dtype=np.float64,
            )
            normalized = np.log(probabilities)
        else:
            probabilities /= total
            normalized = np.log(np.clip(probabilities, 1.0e-300, 1.0))
        ess = float(1.0 / np.square(probabilities).sum())
        return normalized, probabilities, ess

    def choose_next_temperature(
        self,
        temperature: float,
        incremental_log_pi: np.ndarray,
    ) -> float:
        """Take the largest bridge step that retains useful weighted ESS."""

        _, _, current_ess = self.normalize_log_weights(self.log_weights)
        target_ess = max(
            ESS_RESAMPLE_FRACTION * PARTICLE_COUNT,
            TEMPERING_ESS_FRACTION * current_ess,
        )

        def projected_ess(next_temperature: float) -> float:
            _, _, value = self.normalize_log_weights(
                self.log_weights
                + (next_temperature - temperature) * incremental_log_pi
            )
            return value

        if projected_ess(1.0) >= target_ess:
            return 1.0

        lower = temperature
        upper = 1.0
        for _ in range(32):
            midpoint = 0.5 * (lower + upper)
            if projected_ess(midpoint) >= target_ess:
                lower = midpoint
            else:
                upper = midpoint
        minimum_progress = min(
            1.0,
            temperature + MIN_TEMPERING_INCREMENT,
        )
        return max(lower, minimum_progress)

    def lineage_residual_resample(
        self,
        probabilities: np.ndarray,
    ) -> np.ndarray:
        """Residual-resample while reserving one child for strong lineages."""

        lineage_ids = sorted(int(value) for value in np.unique(self.lineages))
        members = {
            lineage: np.flatnonzero(self.lineages == lineage)
            for lineage in lineage_ids
        }
        masses = np.asarray(
            [float(probabilities[members[lineage]].sum()) for lineage in lineage_ids],
            dtype=np.float64,
        )
        mass_total = float(masses.sum())
        if not math.isfinite(mass_total) or mass_total <= 0.0:
            masses.fill(1.0 / len(masses))
        else:
            masses /= mass_total

        protected_count = min(PROTECTED_LINEAGE_COUNT, len(lineage_ids))
        ranked_lineages = sorted(
            range(len(lineage_ids)),
            key=lambda index: (-float(masses[index]), lineage_ids[index]),
        )
        protected = np.zeros(len(lineage_ids), dtype=np.int64)
        protected[ranked_lineages[:protected_count]] = 1

        remaining = PARTICLE_COUNT - int(protected.sum())
        residual_mass = np.maximum(
            masses - protected.astype(np.float64) / PARTICLE_COUNT,
            0.0,
        )
        if float(residual_mass.sum()) <= 0.0:
            residual_mass = masses.copy()
        residual_mass /= residual_mass.sum()
        expected = remaining * residual_mass
        offspring_counts = protected + np.floor(expected).astype(np.int64)
        residual_count = PARTICLE_COUNT - int(offspring_counts.sum())
        if residual_count > 0:
            residual = expected - np.floor(expected)
            if float(residual.sum()) <= 0.0:
                residual = residual_mass
            residual_draws = self.systematic_draw(residual, residual_count)
            offspring_counts += np.bincount(
                residual_draws,
                minlength=len(lineage_ids),
            )

        selected: list[int] = []
        for lineage_index, count in enumerate(offspring_counts.tolist()):
            if count <= 0:
                continue
            candidates = members[lineage_ids[lineage_index]]
            conditional = probabilities[candidates]
            if float(conditional.sum()) <= 0.0:
                conditional = np.full(
                    len(candidates),
                    1.0 / len(candidates),
                    dtype=np.float64,
                )
            local = self.systematic_draw(conditional, int(count))
            selected.extend(int(candidates[index]) for index in local)

        if len(selected) != PARTICLE_COUNT:
            raise RuntimeError("lineage residual resampling changed population size")
        indices = np.asarray(selected, dtype=np.int64)
        return indices[self.rng.permutation(PARTICLE_COUNT)]

    def resample_population(self, indices: np.ndarray) -> None:
        if self.latents is None:
            raise RuntimeError("particle population is not initialized")
        if len(indices) != PARTICLE_COUNT:
            raise RuntimeError("resampling requires one index per particle")
        tensor_indices = torch.as_tensor(
            indices,
            dtype=torch.long,
            device=self.device,
        )
        self.latents = self.latents.index_select(0, tensor_indices).clone()
        self.particle_smiles = [self.particle_smiles[index] for index in indices]
        self.particle_features = self.particle_features[indices].copy()
        self.lineages = self.lineages[indices].copy()
        self.log_weights.fill(-math.log(PARTICLE_COUNT))

    def consider_population(
        self,
        registry: dict[str, CandidateRecord],
        log_pi: np.ndarray,
    ) -> None:
        for smiles, score in zip(self.particle_smiles, log_pi):
            if smiles in self.attempted:
                continue
            value = float(score)
            current = registry.get(smiles)
            if current is None:
                registry[smiles] = CandidateRecord(smiles, value)
            else:
                current.log_pi = max(current.log_pi, value)
                current.visits += 1

    def pcn_step(
        self,
        gp: TanimotoGP | TemperedLogPITarget,
        current_log_pi: np.ndarray,
    ) -> tuple[np.ndarray, int, int]:
        if self.latents is None:
            raise RuntimeError("particle population is not initialized")
        innovations = torch.randn_like(self.latents)
        proposals = (
            math.sqrt(1.0 - PCN_BETA**2) * self.latents
            + PCN_BETA * innovations
        )
        proposal_smiles, proposal_features = self.decode_latents(proposals)
        valid_indices = [
            index
            for index, (smiles, features) in enumerate(
                zip(proposal_smiles, proposal_features)
            )
            if smiles is not None and features is not None
        ]
        if not valid_indices:
            return current_log_pi, 0, 0

        valid_feature_matrix = np.stack(
            [proposal_features[index] for index in valid_indices]
        )
        proposal_log_pi = gp.log_probability_of_improvement(
            valid_feature_matrix
        )
        accepted_indices: list[int] = []
        accepted_values: list[float] = []
        log_uniforms = np.log(
            np.clip(self.rng.random(len(valid_indices)), 1.0e-300, 1.0)
        )
        for local_index, particle_index in enumerate(valid_indices):
            log_ratio = min(
                0.0,
                float(proposal_log_pi[local_index] - current_log_pi[particle_index]),
            )
            if float(log_uniforms[local_index]) < log_ratio:
                accepted_indices.append(particle_index)
                accepted_values.append(float(proposal_log_pi[local_index]))

        if accepted_indices:
            tensor_indices = torch.as_tensor(
                accepted_indices,
                dtype=torch.long,
                device=self.device,
            )
            self.latents[tensor_indices] = proposals[tensor_indices]
            for particle_index, value in zip(
                accepted_indices,
                accepted_values,
            ):
                smiles = proposal_smiles[particle_index]
                features = proposal_features[particle_index]
                if smiles is None or features is None:
                    raise RuntimeError("accepted pCN state lost its decoded molecule")
                self.particle_smiles[particle_index] = smiles
                self.particle_features[particle_index] = features
                current_log_pi[particle_index] = value
        return current_log_pi, len(accepted_indices), len(valid_indices)

    def complete_registry(
        self,
        registry: dict[str, CandidateRecord],
        gp: TanimotoGP,
    ) -> int:
        """Bounded de novo prior completion used only for protocol safety."""

        decoder_draws = 0
        for _ in range(COMPLETION_ROUNDS):
            if len(registry) >= PROPOSAL_BATCH_SIZE:
                break
            latents = torch.randn(
                (256, self.model.latent_dim),
                dtype=torch.float32,
                device=self.device,
            )
            smiles_rows, feature_rows = self.decode_latents(latents)
            decoder_draws += len(smiles_rows)
            valid = [
                (smiles, features)
                for smiles, features in zip(smiles_rows, feature_rows)
                if smiles is not None
                and features is not None
                and smiles not in self.attempted
            ]
            if not valid:
                continue
            scores = gp.log_probability_of_improvement(
                np.stack([features for _, features in valid])
            )
            for (smiles, _), score in zip(valid, scores):
                current = registry.get(smiles)
                if current is None:
                    registry[smiles] = CandidateRecord(smiles, float(score))
                else:
                    current.log_pi = max(current.log_pi, float(score))
                    current.visits += 1
        return decoder_draws

    def suggest(self) -> list[str]:
        gp = self.fit_gp()
        if self.latents is None:
            self.initialize_particles()
        if self.latents is None:
            raise RuntimeError("particle initialization failed")

        old_log_pi = self.previous_log_pi.copy()
        new_log_pi = gp.log_probability_of_improvement(
            self.particle_features
        )
        registry: dict[str, CandidateRecord] = {}
        self.consider_population(registry, new_log_pi)
        temperature = 0.0
        tempering_stages = 0
        resample_count = 0
        accepted_total = 0
        valid_total = 0
        minimum_ess = float(PARTICLE_COUNT)

        while temperature < 1.0 - 1.0e-12:
            incremental = np.clip(
                new_log_pi - old_log_pi,
                -1.0e9,
                1.0e9,
            )
            if tempering_stages + 1 >= MAX_TEMPERING_STAGES:
                next_temperature = 1.0
            else:
                next_temperature = self.choose_next_temperature(
                    temperature,
                    incremental,
                )
            next_temperature = min(1.0, max(next_temperature, temperature))
            if next_temperature <= temperature:
                raise RuntimeError("adaptive tempering failed to advance")

            updated_log_weights = self.log_weights + (
                next_temperature - temperature
            ) * incremental
            normalized, probabilities, ess = self.normalize_log_weights(
                updated_log_weights
            )
            minimum_ess = min(minimum_ess, ess)
            self.log_weights = normalized
            needs_resampling = (
                next_temperature < 1.0 - 1.0e-12
                or ess < ESS_RESAMPLE_FRACTION * PARTICLE_COUNT
            )
            if needs_resampling:
                indices = self.lineage_residual_resample(probabilities)
                self.resample_population(indices)
                old_log_pi = old_log_pi[indices].copy()
                new_log_pi = new_log_pi[indices].copy()
                resample_count += 1

            bridge = TemperedLogPITarget(
                self.previous_gp,
                gp,
                next_temperature,
            )
            current_log_pi = old_log_pi + next_temperature * (
                new_log_pi - old_log_pi
            )
            for _ in range(PCN_REJUVENATION_STEPS):
                current_log_pi, accepted, valid = self.pcn_step(
                    bridge,
                    current_log_pi,
                )
                accepted_total += accepted
                valid_total += valid
                full_log_pi = gp.log_probability_of_improvement(
                    self.particle_features
                )
                self.consider_population(registry, full_log_pi)

            new_log_pi = gp.log_probability_of_improvement(
                self.particle_features
            )
            if self.previous_gp is None:
                old_log_pi = np.zeros(PARTICLE_COUNT, dtype=np.float64)
            else:
                old_log_pi = self.previous_gp.log_probability_of_improvement(
                    self.particle_features
                )
            temperature = next_temperature
            tempering_stages += 1

        self.previous_log_pi = new_log_pi.copy()
        self.previous_gp = gp
        completion_draws = self.complete_registry(registry, gp)
        if len(registry) < PROPOSAL_BATCH_SIZE:
            raise RuntimeError(
                "twisted-SMC population could not construct ten unseen molecules"
            )

        ranked = sorted(
            registry.values(),
            key=lambda record: (
                record.log_pi,
                record.visits,
                record.smiles,
            ),
            reverse=True,
        )
        suggestions = [
            record.smiles for record in ranked[:PROPOSAL_BATCH_SIZE]
        ]
        if len(suggestions) != PROPOSAL_BATCH_SIZE:
            raise RuntimeError("suggestion batch is not exactly ten molecules")
        if len(set(suggestions)) != PROPOSAL_BATCH_SIZE:
            raise RuntimeError("suggestion batch contains a local duplicate")
        if any(smiles in self.attempted for smiles in suggestions):
            raise RuntimeError("suggestion batch contains an attempted molecule")
        self.attempted.update(suggestions)

        _, _, final_ess = self.normalize_log_weights(self.log_weights)
        self.total_tempering_stages += tempering_stages
        self.total_resamples += resample_count
        self.total_pcn_accepted += accepted_total
        self.total_pcn_valid += valid_total
        self.total_completion_draws += completion_draws
        diagnostic(
            f"twisted_smc batch={self.batch_index} labels={len(self.history_scores)} "
            f"ess={final_ess:.2f}/{PARTICLE_COUNT} min_ess={minimum_ess:.2f} "
            f"tempering_stages={tempering_stages} resampled={int(resample_count > 0)} "
            f"resamples={resample_count} "
            f"lineages={len(set(self.lineages.tolist()))} "
            f"pcn={accepted_total}/{valid_total} pool={len(registry)} "
            f"completion_draws={completion_draws} "
            f"cumulative_stages={self.total_tempering_stages} "
            f"cumulative_resamples={self.total_resamples} "
            f"cumulative_pcn={self.total_pcn_accepted}/{self.total_pcn_valid} "
            f"cumulative_completion_draws={self.total_completion_draws}"
        )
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
    optimizer = TwistedSMCCowboys(artifact_dir, device, seed)
    optimizer.add_observations(initial.get("initial_observations", []))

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
