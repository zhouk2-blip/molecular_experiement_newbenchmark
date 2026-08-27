#!/usr/bin/env python3
"""Potential-aware multi-anchor COWBOYS optimizer.

Preparation trains a task-agnostic SELFIES variational autoencoder on the
unlabelled molecular corpus.  At run time an exact Tanimoto-kernel Gaussian
process remains entirely in molecular structure space, while decoder inversion
aligns observed structures with the VAE latent space used only for generation.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import selfies as sf
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from scipy.special import log_ndtr, ndtr
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader, TensorDataset


PAD = "<pad>"
BOS = "<bos>"
EOS = "<eos>"
UNK = "<unk>"
SPECIAL_TOKENS = (PAD, BOS, EOS, UNK)

MAX_SEQUENCE_LENGTH = 96
TRAINING_MOLECULES = 120_000
TRAINING_EPOCHS = 8
TRAINING_BATCH_SIZE = 512
LATENT_DIM = 128
EMBED_DIM = 128
ENCODER_HIDDEN = 256
DECODER_HIDDEN = 384
FINGERPRINT_DIM = 2048
FINGERPRINT_RADIUS = 3
ANCHOR_COUNT = 4
CHAINS_PER_ANCHOR = 3
PCN_MIN_STEPS = 40
PCN_MAX_STEPS = 140
PCN_TARGET_ACCEPTANCE = 0.234


def log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(max(1, min(6, os.cpu_count() or 1)))
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True


def cuda_device(requested: str) -> torch.device:
    if requested != "cuda":
        raise ValueError("this optimizer requires the assigned CUDA device")
    if not torch.cuda.is_available():
        raise RuntimeError("the assigned CUDA device is not visible")
    return torch.device("cuda:0")


class SelfiesVAE(nn.Module):
    """Sequence VAE with a smooth, parallel categorical SELFIES decoder."""

    def __init__(
        self,
        vocab_size: int,
        pad_id: int,
        max_length: int = MAX_SEQUENCE_LENGTH,
        latent_dim: int = LATENT_DIM,
        embed_dim: int = EMBED_DIM,
        encoder_hidden: int = ENCODER_HIDDEN,
        decoder_hidden: int = DECODER_HIDDEN,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.pad_id = int(pad_id)
        self.max_length = int(max_length)
        self.latent_dim = int(latent_dim)

        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=pad_id)
        self.encoder = nn.GRU(
            embed_dim,
            encoder_hidden,
            batch_first=True,
            bidirectional=True,
        )
        self.to_mu = nn.Linear(2 * encoder_hidden, latent_dim)
        self.to_logvar = nn.Linear(2 * encoder_hidden, latent_dim)

        self.latent_projection = nn.Linear(latent_dim, decoder_hidden)
        self.position_embedding = nn.Parameter(
            torch.empty(max_length, decoder_hidden)
        )
        self.decoder_blocks = nn.ModuleList(
            [
                nn.Sequential(
                    nn.LayerNorm(decoder_hidden),
                    nn.Linear(decoder_hidden, 2 * decoder_hidden),
                    nn.GELU(),
                    nn.Linear(2 * decoder_hidden, decoder_hidden),
                )
                for _ in range(2)
            ]
        )
        self.output = nn.Sequential(
            nn.LayerNorm(decoder_hidden), nn.Linear(decoder_hidden, vocab_size)
        )
        nn.init.normal_(self.position_embedding, mean=0.0, std=0.02)

    def encode(
        self, token_ids: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embedded = self.embedding(token_ids)
        packed = pack_padded_sequence(
            embedded,
            lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, hidden = self.encoder(packed)
        state = torch.cat((hidden[-2], hidden[-1]), dim=-1)
        return self.to_mu(state), self.to_logvar(state).clamp(-8.0, 8.0)

    def decode_logits(self, latent: torch.Tensor) -> torch.Tensor:
        hidden = self.latent_projection(latent)[:, None, :]
        hidden = hidden + self.position_embedding[None, :, :]
        for block in self.decoder_blocks:
            hidden = hidden + block(hidden)
        return self.output(hidden)

    def forward(
        self, token_ids: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(token_ids, lengths)
        latent = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decode_logits(latent), mu, logvar


def iter_training_selfies(
    corpus: Path,
    limit: int,
    max_length: int,
) -> list[list[str]]:
    sequences: list[list[str]] = []
    with corpus.open("r", encoding="utf-8") as handle:
        for line in handle:
            smiles = line.strip().split()[0] if line.strip() else ""
            if not smiles:
                continue
            try:
                encoded = sf.encoder(smiles)
                tokens = list(sf.split_selfies(encoded))
            except (sf.EncoderError, ValueError, IndexError):
                continue
            if not tokens or len(tokens) + 1 > max_length:
                continue
            sequences.append(tokens)
            if len(sequences) % 25_000 == 0:
                log(f"prepare: encoded {len(sequences)} molecules")
            if len(sequences) >= limit:
                break
    if len(sequences) < 1_000:
        raise RuntimeError("the unlabelled corpus yielded too few SELFIES sequences")
    return sequences


def build_training_tensor(
    sequences: Sequence[Sequence[str]], vocab: Sequence[str], max_length: int
) -> tuple[torch.Tensor, torch.Tensor]:
    token_to_id = {token: index for index, token in enumerate(vocab)}
    pad_id = token_to_id[PAD]
    eos_id = token_to_id[EOS]
    data = torch.full(
        (len(sequences), max_length), pad_id, dtype=torch.long
    )
    lengths = torch.empty(len(sequences), dtype=torch.long)
    for row, tokens in enumerate(sequences):
        ids = [token_to_id.get(token, token_to_id[UNK]) for token in tokens]
        ids.append(eos_id)
        data[row, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        lengths[row] = len(ids)
    return data, lengths


def train_vae(
    token_ids: torch.Tensor,
    lengths: torch.Tensor,
    vocab: Sequence[str],
    device: torch.device,
    seed: int,
) -> SelfiesVAE:
    pad_id = vocab.index(PAD)
    model = SelfiesVAE(vocab_size=len(vocab), pad_id=pad_id).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1e-5)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    loader = DataLoader(
        TensorDataset(token_ids, lengths),
        batch_size=TRAINING_BATCH_SIZE,
        shuffle=True,
        generator=generator,
        num_workers=0,
        pin_memory=True,
        drop_last=False,
    )
    total_steps = max(1, TRAINING_EPOCHS * len(loader))
    step = 0
    model.train()
    for epoch in range(TRAINING_EPOCHS):
        running = 0.0
        for batch_tokens, batch_lengths in loader:
            batch_tokens = batch_tokens.to(device, non_blocking=True)
            batch_lengths = batch_lengths.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits, mu, logvar = model(batch_tokens, batch_lengths)
            element_loss = F.cross_entropy(
                logits.transpose(1, 2), batch_tokens, reduction="none"
            )
            weights = torch.where(
                batch_tokens.eq(pad_id),
                torch.full_like(element_loss, 0.05),
                torch.ones_like(element_loss),
            )
            reconstruction = (element_loss * weights).sum() / weights.sum()
            kl = -0.5 * (
                1.0 + logvar - mu.square() - logvar.exp()
            ).sum(dim=1).mean() / model.latent_dim
            anneal = min(1.0, step / max(1.0, 0.30 * total_steps))
            loss = reconstruction + (0.03 * anneal) * kl
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            running += float(loss.detach())
            step += 1
        log(
            f"prepare: epoch {epoch + 1}/{TRAINING_EPOCHS} "
            f"loss={running / max(1, len(loader)):.5f}"
        )
    model.eval()
    return model


def prepare_mode(args: argparse.Namespace) -> int:
    seed_everything(args.seed)
    RDLogger.DisableLog("rdApp.*")
    device = cuda_device(args.device)
    artifact_dir = args.artifact_dir
    artifact_dir.mkdir(parents=True, exist_ok=True)

    sequences = iter_training_selfies(
        args.corpus, TRAINING_MOLECULES, MAX_SEQUENCE_LENGTH
    )
    alphabet = sorted({token for sequence in sequences for token in sequence})
    vocab = list(SPECIAL_TOKENS) + alphabet
    token_ids, lengths = build_training_tensor(
        sequences, vocab, MAX_SEQUENCE_LENGTH
    )
    model = train_vae(token_ids, lengths, vocab, device, args.seed)

    config = {
        "schema_version": 1,
        "vocab": vocab,
        "max_length": MAX_SEQUENCE_LENGTH,
        "latent_dim": LATENT_DIM,
        "embed_dim": EMBED_DIM,
        "encoder_hidden": ENCODER_HIDDEN,
        "decoder_hidden": DECODER_HIDDEN,
        "training_molecules": len(sequences),
        "preparation_seed": int(args.seed),
    }
    config_tmp = artifact_dir / "vae_config.json.tmp"
    config_path = artifact_dir / "vae_config.json"
    config_tmp.write_text(
        json.dumps(config, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    os.replace(config_tmp, config_path)

    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    model_tmp = artifact_dir / "selfies_vae.pt.tmp"
    model_path = artifact_dir / "selfies_vae.pt"
    torch.save(state, model_tmp)
    os.replace(model_tmp, model_path)
    log(f"prepare: trained SELFIES-VAE on {len(sequences)} unlabelled molecules")
    return 0


def canonicalize(smiles: str) -> tuple[str, Chem.Mol] | None:
    try:
        molecule = Chem.MolFromSmiles(smiles)
    except Exception:
        return None
    if molecule is None or molecule.GetNumHeavyAtoms() < 3:
        return None
    if molecule.GetNumHeavyAtoms() > 72:
        return None
    canonical = Chem.MolToSmiles(
        molecule, canonical=True, isomericSmiles=True
    )
    if not canonical or "." in canonical:
        return None
    return canonical, molecule


def fingerprint_from_mol(molecule: Chem.Mol) -> np.ndarray:
    sparse = rdMolDescriptors.GetHashedMorganFingerprint(
        molecule,
        FINGERPRINT_RADIUS,
        nBits=FINGERPRINT_DIM,
        useChirality=False,
        useBondTypes=True,
    )
    vector = np.zeros(FINGERPRINT_DIM, dtype=np.float64)
    for index, count in sparse.GetNonzeroElements().items():
        vector[int(index)] = float(count)
    return vector


def fingerprint(smiles: str) -> np.ndarray | None:
    result = canonicalize(smiles)
    return None if result is None else fingerprint_from_mol(result[1])


def tanimoto(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left = np.atleast_2d(left).astype(np.float64, copy=False)
    right = np.atleast_2d(right).astype(np.float64, copy=False)
    numerator = left @ right.T
    left_norm = np.square(left).sum(axis=1)[:, None]
    right_norm = np.square(right).sum(axis=1)[None, :]
    denominator = left_norm + right_norm - numerator
    return np.divide(
        numerator,
        np.maximum(denominator, 1e-12),
        out=np.zeros_like(numerator),
        where=denominator > 1e-12,
    )


class TanimotoGP:
    """Small-data exact GP with a structure-space count-Tanimoto kernel."""

    def __init__(self) -> None:
        self.train_x = np.empty((0, FINGERPRINT_DIM), dtype=np.float64)
        self.mean = 0.0
        self.scale = 1.0
        self.noise = 0.01
        self.cholesky = np.empty((0, 0), dtype=np.float64)
        self.alpha = np.empty(0, dtype=np.float64)

    def fit(self, features: np.ndarray, scores: np.ndarray) -> None:
        self.train_x = np.asarray(features, dtype=np.float64)
        values = np.asarray(scores, dtype=np.float64).reshape(-1)
        self.mean = float(values.mean())
        self.scale = max(float(values.std()), 0.05)
        targets = (values - self.mean) / self.scale
        base = tanimoto(self.train_x, self.train_x)
        identity = np.eye(len(values), dtype=np.float64)

        best: tuple[float, float, np.ndarray, np.ndarray] | None = None
        for noise in (0.001, 0.003, 0.01, 0.03, 0.08):
            try:
                chol = np.linalg.cholesky(base + (noise + 1e-8) * identity)
                solved = np.linalg.solve(chol.T, np.linalg.solve(chol, targets))
            except np.linalg.LinAlgError:
                continue
            log_det = 2.0 * np.log(np.diag(chol)).sum()
            objective = -0.5 * float(targets @ solved) - 0.5 * log_det
            if best is None or objective > best[0]:
                best = (objective, noise, chol, solved)
        if best is None:
            noise = 0.1
            chol = np.linalg.cholesky(base + noise * identity)
            solved = np.linalg.solve(chol.T, np.linalg.solve(chol, targets))
            best = (0.0, noise, chol, solved)
        _, self.noise, self.cholesky, self.alpha = best

    def predict(self, features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        query = np.atleast_2d(features).astype(np.float64, copy=False)
        cross = tanimoto(query, self.train_x)
        normalized_mean = cross @ self.alpha
        projected = np.linalg.solve(self.cholesky, cross.T)
        normalized_variance = np.maximum(
            1.0 - np.square(projected).sum(axis=0), 1e-8
        )
        mean = self.mean + self.scale * normalized_mean
        deviation = self.scale * np.sqrt(normalized_variance)
        return mean, deviation

    def log_probability_above(
        self, features: np.ndarray, threshold: float
    ) -> np.ndarray:
        mean, deviation = self.predict(features)
        z_value = (mean - float(threshold)) / np.maximum(deviation, 1e-8)
        return log_ndtr(z_value)

    def expected_improvement(
        self, features: np.ndarray, threshold: float
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        mean, deviation = self.predict(features)
        safe = np.maximum(deviation, 1e-8)
        z_value = (mean - float(threshold)) / safe
        improvement = (
            (mean - float(threshold)) * ndtr(z_value)
            + safe * np.exp(-0.5 * np.square(z_value)) / math.sqrt(2.0 * math.pi)
        )
        return np.maximum(improvement, 0.0), mean, deviation


class SelfiesCodec:
    def __init__(
        self,
        model: SelfiesVAE,
        vocab: Sequence[str],
        device: torch.device,
    ) -> None:
        self.model = model
        self.vocab = list(vocab)
        self.token_to_id = {token: index for index, token in enumerate(vocab)}
        self.pad_id = self.token_to_id[PAD]
        self.bos_id = self.token_to_id[BOS]
        self.eos_id = self.token_to_id[EOS]
        self.unk_id = self.token_to_id[UNK]
        self.device = device

    def encode_smiles(
        self, smiles_values: Sequence[str]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        matrix = torch.full(
            (len(smiles_values), self.model.max_length),
            self.pad_id,
            dtype=torch.long,
        )
        lengths = torch.empty(len(smiles_values), dtype=torch.long)
        for row, smiles in enumerate(smiles_values):
            try:
                tokens = list(sf.split_selfies(sf.encoder(smiles)))
            except (sf.EncoderError, ValueError, IndexError):
                tokens = []
            tokens = tokens[: self.model.max_length - 1]
            ids = [self.token_to_id.get(token, self.unk_id) for token in tokens]
            ids.append(self.eos_id)
            matrix[row, : len(ids)] = torch.tensor(ids, dtype=torch.long)
            lengths[row] = len(ids)
        return matrix, lengths

    def invert(self, smiles_values: Sequence[str], steps: int = 500) -> np.ndarray:
        if not smiles_values:
            return np.empty((0, self.model.latent_dim), dtype=np.float32)
        tokens, lengths = self.encode_smiles(smiles_values)
        tokens = tokens.to(self.device)
        lengths = lengths.to(self.device)
        with torch.no_grad():
            initial, _ = self.model.encode(tokens, lengths)
        latent = nn.Parameter(initial.detach().clone())
        optimizer = torch.optim.Adam([latent], lr=0.1)
        mask = tokens.ne(self.pad_id)
        best_latent = latent.detach().clone()
        best_accuracy = torch.full(
            (len(smiles_values),), -1.0, dtype=torch.float32, device=self.device
        )
        exact = torch.zeros(
            len(smiles_values), dtype=torch.bool, device=self.device
        )
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            logits = self.model.decode_logits(latent)
            losses = F.cross_entropy(
                logits.transpose(1, 2), tokens, reduction="none"
            )
            per_row = (losses * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)
            prediction = logits.argmax(dim=-1)
            accuracy = (
                prediction.eq(tokens).logical_and(mask).sum(dim=1)
                / mask.sum(dim=1).clamp_min(1)
            )
            improved = accuracy > best_accuracy
            best_latent[improved] = latent.detach()[improved]
            best_accuracy = torch.maximum(best_accuracy, accuracy.detach())
            exact = exact.logical_or(accuracy.eq(1.0))
            if bool(exact.all()):
                break
            active = (~exact).float()
            loss = (
                (per_row * active).sum() / active.sum().clamp_min(1.0)
                + 1e-4 * latent.square().mean()
            )
            loss.backward()
            optimizer.step()
        log(
            f"run: decoder inversion exact={int(exact.sum())}/{len(smiles_values)} "
            f"mean_token_accuracy={float(best_accuracy.mean()):.4f}"
        )
        return best_latent.detach().cpu().numpy().astype(np.float32)

    def decode(
        self,
        latent: torch.Tensor,
        *,
        stochastic: bool = False,
        temperature: float = 0.8,
        chunk_size: int = 512,
    ) -> list[str | None]:
        decoded: list[str | None] = []
        for start in range(0, len(latent), chunk_size):
            current = latent[start : start + chunk_size].to(self.device)
            with torch.no_grad():
                logits = self.model.decode_logits(current)
                logits[..., self.bos_id] = -1e9
                logits[..., self.unk_id] = -1e9
                if stochastic:
                    probabilities = torch.softmax(logits / temperature, dim=-1)
                    ids = torch.multinomial(
                        probabilities.reshape(-1, probabilities.shape[-1]), 1
                    ).reshape(probabilities.shape[:-1])
                else:
                    ids = logits.argmax(dim=-1)
            for row in ids.detach().cpu().tolist():
                tokens: list[str] = []
                for token_id in row:
                    if token_id in (self.pad_id, self.eos_id):
                        break
                    if token_id in (self.bos_id, self.unk_id):
                        continue
                    tokens.append(self.vocab[token_id])
                try:
                    smiles = sf.decoder("".join(tokens)) if tokens else None
                except (sf.DecoderError, ValueError, IndexError):
                    smiles = None
                decoded.append(smiles)
        return decoded


@dataclass
class Observation:
    smiles: str
    score: float
    latent: np.ndarray
    fingerprint: np.ndarray


@dataclass
class GeneratedCandidate:
    smiles: str
    latent: np.ndarray
    fingerprint: np.ndarray
    improvement: float
    mean: float
    deviation: float
    anchor: int


class MultiAnchorCOWBOYS:
    def __init__(
        self,
        codec: SelfiesCodec,
        initial_observations: Sequence[dict[str, Any]],
        seed: int,
    ) -> None:
        self.codec = codec
        self.device = codec.device
        self.rng = np.random.default_rng(seed)
        self.gp = TanimotoGP()
        self.observations: list[Observation] = []
        self.evaluated: set[str] = set()
        self.blocked: set[str] = set()
        self.pending: dict[str, np.ndarray] = {}
        self.chain_betas = np.full(
            ANCHOR_COUNT * CHAINS_PER_ANCHOR, 0.1, dtype=np.float64
        )

        canonical_smiles: list[str] = []
        scores: list[float] = []
        molecules: list[Chem.Mol] = []
        for item in initial_observations:
            result = canonicalize(str(item["smiles"]))
            if result is None or result[0] in self.evaluated:
                raise ValueError("initial observations must be valid and unique")
            canonical_smiles.append(result[0])
            molecules.append(result[1])
            scores.append(float(item["score"]))
            self.evaluated.add(result[0])
            self.blocked.add(result[0])
        if len(canonical_smiles) < ANCHOR_COUNT:
            raise ValueError("there are too few initial observations for four anchors")

        inverted = self.codec.invert(canonical_smiles)
        for smiles, score, latent, molecule in zip(
            canonical_smiles, scores, inverted, molecules
        ):
            self.observations.append(
                Observation(
                    smiles=smiles,
                    score=score,
                    latent=latent,
                    fingerprint=fingerprint_from_mol(molecule),
                )
            )
        self.refit_gp()

    @property
    def best_score(self) -> float:
        return max(observation.score for observation in self.observations)

    def refit_gp(self) -> None:
        features = np.stack(
            [observation.fingerprint for observation in self.observations]
        )
        scores = np.asarray(
            [observation.score for observation in self.observations],
            dtype=np.float64,
        )
        self.gp.fit(features, scores)
        log(
            f"run: refit structure GP n={len(scores)} noise={self.gp.noise:.4g} "
            f"best={scores.max():.6f}"
        )

    def observe(self, message: dict[str, Any]) -> None:
        accepted = list(message.get("accepted", []))
        missing_smiles: list[str] = []
        resolved: list[tuple[str, float, Chem.Mol, np.ndarray | None]] = []
        for item in accepted:
            result = canonicalize(str(item.get("canonical_smiles", item["smiles"])))
            if result is None:
                continue
            canonical, molecule = result
            latent = self.pending.pop(canonical, None)
            if latent is None:
                latent = self.pending.pop(str(item["smiles"]), None)
            resolved.append((canonical, float(item["score"]), molecule, latent))
            if latent is None:
                missing_smiles.append(canonical)

        recovered: dict[str, np.ndarray] = {}
        if missing_smiles:
            values = self.codec.invert(missing_smiles, steps=300)
            recovered = dict(zip(missing_smiles, values))
        for canonical, score, molecule, latent in resolved:
            if canonical in self.evaluated:
                continue
            if latent is None:
                latent = recovered[canonical]
            self.observations.append(
                Observation(
                    smiles=canonical,
                    score=score,
                    latent=np.asarray(latent, dtype=np.float32),
                    fingerprint=fingerprint_from_mol(molecule),
                )
            )
            self.evaluated.add(canonical)
            self.blocked.add(canonical)
        self.refit_gp()
        rejected = message.get("rejected", [])
        if rejected:
            log(f"run: evaluator rejected {len(rejected)} proposals")

    def select_anchors(self) -> list[int]:
        count = len(self.observations)
        probes_per_observation = 3
        base = np.repeat(
            np.stack([item.latent for item in self.observations]),
            probes_per_observation,
            axis=0,
        )
        beta = 0.18
        noise = self.rng.normal(size=base.shape).astype(np.float32)
        probes = math.sqrt(1.0 - beta * beta) * base + beta * noise
        decoded = self.codec.decode(torch.from_numpy(probes).to(self.device))

        probe_features: list[np.ndarray] = []
        feature_positions: list[int] = []
        for index, smiles in enumerate(decoded):
            value = fingerprint(smiles) if smiles is not None else None
            if value is not None:
                feature_positions.append(index)
                probe_features.append(value)
        potential = np.asarray(
            [item.score for item in self.observations], dtype=np.float64
        )
        if probe_features:
            mean, deviation = self.gp.predict(np.stack(probe_features))
            thompson = mean + deviation * self.rng.normal(size=len(mean))
            grouped: list[list[float]] = [[] for _ in range(count)]
            for position, draw in zip(feature_positions, thompson):
                grouped[position // probes_per_observation].append(float(draw))
            for index, values in enumerate(grouped):
                if values:
                    potential[index] = max(values)

        observed_scores = np.asarray(
            [item.score for item in self.observations], dtype=np.float64
        )
        utility = observed_scores + 0.45 * np.clip(potential, 0.0, 1.0)
        observed_features = np.stack(
            [item.fingerprint for item in self.observations]
        )
        selected: list[int] = []
        available = set(range(count))
        while len(selected) < ANCHOR_COUNT:
            best_index = -1
            best_value = -float("inf")
            for index in available:
                similarity = (
                    float(
                        tanimoto(
                            observed_features[index], observed_features[selected]
                        ).max()
                    )
                    if selected
                    else 0.0
                )
                adjusted = float(utility[index]) - 0.30 * similarity
                if adjusted > best_value:
                    best_value = adjusted
                    best_index = index
            selected.append(best_index)
            available.remove(best_index)
        log(
            "run: anchors="
            + ",".join(
                f"{index}:{self.observations[index].score:.4f}" for index in selected
            )
        )
        return selected

    def _candidate_from_values(
        self,
        smiles: str,
        latent: np.ndarray,
        feature: np.ndarray,
        anchor: int,
    ) -> GeneratedCandidate:
        improvement, mean, deviation = self.gp.expected_improvement(
            feature[None, :], self.best_score
        )
        return GeneratedCandidate(
            smiles=smiles,
            latent=np.asarray(latent, dtype=np.float32),
            fingerprint=feature,
            improvement=float(improvement[0]),
            mean=float(mean[0]),
            deviation=float(deviation[0]),
            anchor=int(anchor),
        )

    def run_pcn_chains(
        self, anchor_indices: Sequence[int]
    ) -> dict[str, GeneratedCandidate]:
        anchor_for_chain = np.repeat(
            np.arange(ANCHOR_COUNT), CHAINS_PER_ANCHOR
        )
        observation_for_chain = [
            self.observations[anchor_indices[index]] for index in anchor_for_chain
        ]
        current_latent = torch.from_numpy(
            np.stack([item.latent for item in observation_for_chain])
        ).to(self.device)
        current_features = np.stack(
            [item.fingerprint for item in observation_for_chain]
        )
        threshold = self.best_score
        current_log_likelihood = self.gp.log_probability_above(
            current_features, threshold
        )
        pool: dict[str, GeneratedCandidate] = {}

        for step in range(PCN_MAX_STEPS):
            beta_tensor = torch.from_numpy(self.chain_betas.astype(np.float32)).to(
                self.device
            )[:, None]
            proposal_latent = (
                torch.sqrt(1.0 - beta_tensor.square()) * current_latent
                + beta_tensor * torch.randn_like(current_latent)
            )
            decoded = self.codec.decode(proposal_latent)
            proposal_log_likelihood = np.full(
                len(decoded), -np.inf, dtype=np.float64
            )
            proposal_features: list[np.ndarray | None] = [None] * len(decoded)
            canonical_values: list[str | None] = [None] * len(decoded)
            valid_indices: list[int] = []
            valid_features: list[np.ndarray] = []
            for index, smiles in enumerate(decoded):
                result = canonicalize(smiles) if smiles is not None else None
                if result is None:
                    continue
                canonical, molecule = result
                feature = fingerprint_from_mol(molecule)
                canonical_values[index] = canonical
                proposal_features[index] = feature
                valid_indices.append(index)
                valid_features.append(feature)
            if valid_features:
                values = self.gp.log_probability_above(
                    np.stack(valid_features), threshold
                )
                proposal_log_likelihood[valid_indices] = values

            difference = proposal_log_likelihood - current_log_likelihood
            acceptance_probability = np.exp(np.minimum(difference, 0.0))
            acceptance_probability[~np.isfinite(acceptance_probability)] = 0.0
            accepted = self.rng.random(len(decoded)) < acceptance_probability
            accepted &= np.asarray([value is not None for value in canonical_values])
            accepted_indices = np.flatnonzero(accepted)
            if len(accepted_indices):
                accepted_tensor = torch.from_numpy(accepted_indices).to(
                    self.device, dtype=torch.long
                )
                current_latent[accepted_tensor] = proposal_latent[accepted_tensor]
                current_log_likelihood[accepted_indices] = proposal_log_likelihood[
                    accepted_indices
                ]
                for index in accepted_indices:
                    feature = proposal_features[index]
                    canonical = canonical_values[index]
                    if feature is None or canonical is None:
                        continue
                    current_features[index] = feature
                    if canonical in self.blocked:
                        continue
                    candidate = self._candidate_from_values(
                        canonical,
                        proposal_latent[index].detach().cpu().numpy(),
                        feature,
                        int(anchor_for_chain[index]),
                    )
                    previous = pool.get(canonical)
                    if previous is None or candidate.improvement > previous.improvement:
                        pool[canonical] = candidate

            gain = 0.5 * ((step + 1) ** -0.6)
            self.chain_betas = np.clip(
                np.exp(
                    np.log(np.maximum(self.chain_betas, 1e-8))
                    + gain * (acceptance_probability - PCN_TARGET_ACCEPTANCE)
                ),
                1e-4,
                0.95,
            )
            if (step + 1) % 50 == 0:
                threshold *= 0.95
                current_log_likelihood = self.gp.log_probability_above(
                    current_features, threshold
                )
            if step + 1 >= PCN_MIN_STEPS and len(pool) >= 96:
                break
        log(
            f"run: pCN pool={len(pool)} beta_mean={self.chain_betas.mean():.4f}"
        )
        return pool

    def augment_generated_pool(
        self,
        pool: dict[str, GeneratedCandidate],
        anchor_indices: Sequence[int],
        target: int = 160,
    ) -> None:
        anchors = np.stack(
            [self.observations[index].latent for index in anchor_indices]
        ).astype(np.float32)
        previous_size = len(pool)
        for round_index in range(30):
            if len(pool) >= target:
                break
            batch_size = 256
            anchor_labels = self.rng.integers(0, ANCHOR_COUNT, size=batch_size)
            base = anchors[anchor_labels]
            beta = self.rng.uniform(0.12, 0.88, size=(batch_size, 1)).astype(
                np.float32
            )
            noise = self.rng.normal(size=base.shape).astype(np.float32)
            latent = np.sqrt(1.0 - np.square(beta)) * base + beta * noise
            prior_count = batch_size // 4
            latent[-prior_count:] = self.rng.normal(
                size=(prior_count, latent.shape[1])
            ).astype(np.float32)
            anchor_labels[-prior_count:] = -1
            stochastic = round_index >= 2 or (
                round_index > 0 and len(pool) == previous_size
            )
            decoded = self.codec.decode(
                torch.from_numpy(latent).to(self.device),
                stochastic=stochastic,
                temperature=0.72 + 0.01 * min(round_index, 12),
            )
            valid: list[tuple[int, str, np.ndarray]] = []
            for index, smiles in enumerate(decoded):
                result = canonicalize(smiles) if smiles is not None else None
                if result is None:
                    continue
                canonical, molecule = result
                if canonical in self.blocked or canonical in pool:
                    continue
                valid.append((index, canonical, fingerprint_from_mol(molecule)))
            if valid:
                features = np.stack([item[2] for item in valid])
                improvement, mean, deviation = self.gp.expected_improvement(
                    features, self.best_score
                )
                for offset, (index, canonical, feature) in enumerate(valid):
                    pool[canonical] = GeneratedCandidate(
                        smiles=canonical,
                        latent=latent[index].copy(),
                        fingerprint=feature,
                        improvement=float(improvement[offset]),
                        mean=float(mean[offset]),
                        deviation=float(deviation[offset]),
                        anchor=int(anchor_labels[index]),
                    )
            previous_size = len(pool)
        log(f"run: generated acquisition pool={len(pool)}")

    def choose_batch(
        self, pool: dict[str, GeneratedCandidate]
    ) -> list[GeneratedCandidate]:
        candidates = list(pool.values())
        if len(candidates) < 10:
            raise RuntimeError("VAE generation could not fill a unique batch")
        acquisition = np.asarray(
            [
                item.improvement + 0.05 * item.deviation + 0.01 * item.mean
                for item in candidates
            ],
            dtype=np.float64,
        )
        span = float(np.ptp(acquisition))
        normalized = (
            (acquisition - acquisition.min()) / span
            if span > 1e-12
            else np.zeros_like(acquisition)
        )
        selected: list[int] = []

        for anchor in range(ANCHOR_COUNT):
            choices = [
                index
                for index, item in enumerate(candidates)
                if item.anchor == anchor and index not in selected
            ]
            if choices:
                selected.append(max(choices, key=lambda index: normalized[index]))

        while len(selected) < 10:
            best_index = -1
            best_value = -float("inf")
            for index, candidate in enumerate(candidates):
                if index in selected:
                    continue
                similarity = (
                    float(
                        tanimoto(
                            candidate.fingerprint,
                            np.stack(
                                [candidates[item].fingerprint for item in selected]
                            ),
                        ).max()
                    )
                    if selected
                    else 0.0
                )
                score = float(normalized[index]) - 0.22 * similarity
                if score > best_value:
                    best_value = score
                    best_index = index
            selected.append(best_index)
        return [candidates[index] for index in selected]

    def propose(self) -> list[str]:
        anchors = self.select_anchors()
        pool = self.run_pcn_chains(anchors)
        self.augment_generated_pool(pool, anchors)
        batch = self.choose_batch(pool)
        for candidate in batch:
            self.blocked.add(candidate.smiles)
            self.pending[candidate.smiles] = candidate.latent.copy()
        log(
            f"run: proposing batch best_posterior_mean="
            f"{max(item.mean for item in batch):.6f}"
        )
        return [candidate.smiles for candidate in batch]


def load_prepared_model(
    artifact_dir: Path, device: torch.device
) -> tuple[SelfiesVAE, list[str]]:
    config = json.loads(
        (artifact_dir / "vae_config.json").read_text(encoding="utf-8")
    )
    vocab = list(config["vocab"])
    model = SelfiesVAE(
        vocab_size=len(vocab),
        pad_id=vocab.index(PAD),
        max_length=int(config["max_length"]),
        latent_dim=int(config["latent_dim"]),
        embed_dim=int(config["embed_dim"]),
        encoder_hidden=int(config["encoder_hidden"]),
        decoder_hidden=int(config["decoder_hidden"]),
    )
    state = torch.load(
        artifact_dir / "selfies_vae.pt", map_location="cpu", weights_only=True
    )
    model.load_state_dict(state)
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, vocab


def emit(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n")
    sys.stdout.flush()


def run_mode(args: argparse.Namespace) -> int:
    RDLogger.DisableLog("rdApp.*")
    device = cuda_device(args.device)
    optimizer: MultiAnchorCOWBOYS | None = None
    for line in sys.stdin:
        if not line.strip():
            continue
        message = json.loads(line)
        kind = message.get("type")
        if kind == "init":
            if optimizer is not None:
                raise RuntimeError("received more than one initialization message")
            seed = int(message["seed"])
            seed_everything(seed)
            if message.get("device") != "cuda":
                raise RuntimeError("initialization did not expose the assigned device")
            model, vocab = load_prepared_model(args.artifact_dir, device)
            codec = SelfiesCodec(model, vocab, device)
            optimizer = MultiAnchorCOWBOYS(
                codec, message["initial_observations"], seed
            )
            emit({"type": "suggest", "smiles": optimizer.propose()})
        elif kind == "observe":
            if optimizer is None:
                raise RuntimeError("received observations before initialization")
            optimizer.observe(message)
            if int(message.get("budget_remaining", 0)) > 0:
                emit({"type": "suggest", "smiles": optimizer.propose()})
        elif kind == "stop":
            return 0
        else:
            raise RuntimeError("received an unsupported protocol message")
    return 0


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


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.mode == "prepare":
        return prepare_mode(args)
    if args.mode == "run":
        return run_mode(args)
    raise AssertionError("unreachable mode")


if __name__ == "__main__":
    raise SystemExit(main())
