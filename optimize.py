#!/usr/bin/env python3
"""Decoder-inverted, potential-aware COWBOYS molecular optimizer.

Preparation learns only a task-agnostic SELFIES variational autoencoder from
the supplied unlabeled corpus.  During an objective session the score model is
an exact Gaussian process over count Morgan fingerprints with a Tanimoto
kernel; molecular generation remains wholly in the VAE latent space.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import selfies as sf
import torch
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
from torch import Tensor, nn
from torch.nn.utils.rnn import pack_padded_sequence
from torch.utils.data import DataLoader, Dataset


RDLogger.DisableLog("rdApp.*")

ARTIFACT_SCHEMA = 1
MODEL_FILENAME = "selfies_vae.pt"
CONFIG_FILENAME = "selfies_vae.json"

PAD_TOKEN = "<pad>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"
UNK_TOKEN = "<unk>"
SPECIAL_TOKENS = (PAD_TOKEN, BOS_TOKEN, EOS_TOKEN, UNK_TOKEN)

MAX_SEQUENCE_LENGTH = 96
PREPARE_SAMPLE_SIZE = 180_000
PINNED_CORPUS_PREFIX = 4_096
PREPARE_EPOCHS = 10
PREPARE_BATCH_SIZE = 512

EMBEDDING_DIM = 192
ENCODER_HIDDEN_DIM = 256
DECODER_HIDDEN_DIM = 384
DECODER_LAYERS = 2
LATENT_DIM = 64

FINGERPRINT_DIM = 2_048
FINGERPRINT_RADIUS = 3
PILOT_STEPS = 6
ANCHOR_COUNT = 5
MAIN_CHAIN_COUNT = 24
MIN_PCN_STEPS = 64
MAX_PCN_STEPS = 112
PCN_POOL_TARGET = 240
TARGET_ACCEPTANCE = 0.234


def diagnostic(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.set_float32_matmul_precision("high")


def cuda_device(requested: str) -> torch.device:
    if requested != "cuda":
        raise ValueError("this optimizer requires the assigned CUDA device")
    if not torch.cuda.is_available():
        raise RuntimeError("the assigned logical CUDA device is unavailable")
    return torch.device("cuda:0")


def canonicalize(smiles: str) -> str | None:
    try:
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            return None
        Chem.SanitizeMol(molecule)
        if molecule.GetNumHeavyAtoms() == 0:
            return None
        return Chem.MolToSmiles(
            molecule,
            canonical=True,
            isomericSmiles=True,
        )
    except Exception:
        return None


def selfies_tokens(smiles: str) -> list[str] | None:
    try:
        encoded = sf.encoder(smiles)
        if encoded is None:
            return None
        tokens = list(sf.split_selfies(encoded))
        return tokens or None
    except Exception:
        return None


class TokenSequenceDataset(Dataset[list[int]]):
    def __init__(self, sequences: list[list[int]]) -> None:
        self.sequences = sequences

    def __len__(self) -> int:
        return len(self.sequences)

    def __getitem__(self, index: int) -> list[int]:
        return self.sequences[index]


@dataclass(frozen=True)
class Vocabulary:
    symbols: tuple[str, ...]

    @property
    def token_to_id(self) -> dict[str, int]:
        return {token: index for index, token in enumerate(self.symbols)}

    @property
    def pad_id(self) -> int:
        return self.symbols.index(PAD_TOKEN)

    @property
    def bos_id(self) -> int:
        return self.symbols.index(BOS_TOKEN)

    @property
    def eos_id(self) -> int:
        return self.symbols.index(EOS_TOKEN)

    @property
    def unk_id(self) -> int:
        return self.symbols.index(UNK_TOKEN)

    def encode_tokens(self, tokens: Sequence[str]) -> list[int]:
        mapping = self.token_to_id
        return [mapping.get(token, self.unk_id) for token in tokens]


def collate_token_sequences(
    rows: Sequence[list[int]],
    vocabulary: Vocabulary,
) -> tuple[Tensor, Tensor]:
    lengths = torch.tensor([len(row) + 2 for row in rows], dtype=torch.long)
    width = int(lengths.max().item())
    batch = torch.full(
        (len(rows), width),
        vocabulary.pad_id,
        dtype=torch.long,
    )
    batch[:, 0] = vocabulary.bos_id
    for row_index, row in enumerate(rows):
        if row:
            batch[row_index, 1 : len(row) + 1] = torch.tensor(
                row,
                dtype=torch.long,
            )
        batch[row_index, len(row) + 1] = vocabulary.eos_id
    return batch, lengths


class SelfiesVAE(nn.Module):
    """Sequence VAE whose decoder is differentiable with respect to latent z."""

    def __init__(
        self,
        vocabulary_size: int,
        pad_id: int,
        bos_id: int,
        eos_id: int,
        unk_id: int,
        embedding_dim: int = EMBEDDING_DIM,
        encoder_hidden_dim: int = ENCODER_HIDDEN_DIM,
        decoder_hidden_dim: int = DECODER_HIDDEN_DIM,
        decoder_layers: int = DECODER_LAYERS,
        latent_dim: int = LATENT_DIM,
    ) -> None:
        super().__init__()
        self.vocabulary_size = vocabulary_size
        self.pad_id = pad_id
        self.bos_id = bos_id
        self.eos_id = eos_id
        self.unk_id = unk_id
        self.embedding_dim = embedding_dim
        self.encoder_hidden_dim = encoder_hidden_dim
        self.decoder_hidden_dim = decoder_hidden_dim
        self.decoder_layers = decoder_layers
        self.latent_dim = latent_dim

        self.embedding = nn.Embedding(
            vocabulary_size,
            embedding_dim,
            padding_idx=pad_id,
        )
        self.encoder = nn.GRU(
            input_size=embedding_dim,
            hidden_size=encoder_hidden_dim,
            num_layers=1,
            batch_first=True,
            bidirectional=True,
        )
        self.to_mean = nn.Linear(2 * encoder_hidden_dim, latent_dim)
        self.to_log_variance = nn.Linear(2 * encoder_hidden_dim, latent_dim)
        self.latent_to_hidden = nn.Linear(
            latent_dim,
            decoder_layers * decoder_hidden_dim,
        )
        self.decoder = nn.GRU(
            input_size=embedding_dim + latent_dim,
            hidden_size=decoder_hidden_dim,
            num_layers=decoder_layers,
            batch_first=True,
        )
        self.to_token = nn.Linear(decoder_hidden_dim, vocabulary_size)

    def encode(self, token_ids: Tensor, lengths: Tensor) -> tuple[Tensor, Tensor]:
        embedded = self.embedding(token_ids)
        packed = pack_padded_sequence(
            embedded,
            lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        _, hidden = self.encoder(packed)
        representation = torch.cat((hidden[-2], hidden[-1]), dim=-1)
        mean = self.to_mean(representation)
        log_variance = self.to_log_variance(representation).clamp(-8.0, 5.0)
        return mean, log_variance

    def initial_decoder_hidden(self, latent: Tensor) -> Tensor:
        hidden = torch.tanh(self.latent_to_hidden(latent))
        hidden = hidden.view(
            latent.shape[0],
            self.decoder_layers,
            self.decoder_hidden_dim,
        )
        return hidden.transpose(0, 1).contiguous()

    def teacher_logits(
        self,
        latent: Tensor,
        input_ids: Tensor,
        token_dropout: float = 0.0,
    ) -> Tensor:
        decoder_input = input_ids
        if self.training and token_dropout > 0.0:
            replaceable = (
                (decoder_input != self.pad_id)
                & (decoder_input != self.bos_id)
                & (decoder_input != self.eos_id)
            )
            dropped = torch.rand_like(decoder_input, dtype=torch.float32)
            decoder_input = decoder_input.clone()
            decoder_input[replaceable & (dropped < token_dropout)] = self.unk_id
        embedded = self.embedding(decoder_input)
        expanded_latent = latent[:, None, :].expand(-1, embedded.shape[1], -1)
        conditioned = torch.cat((embedded, expanded_latent), dim=-1)
        decoded, _ = self.decoder(
            conditioned,
            self.initial_decoder_hidden(latent),
        )
        return self.to_token(decoded)

    def forward(
        self,
        token_ids: Tensor,
        lengths: Tensor,
        token_dropout: float,
    ) -> tuple[Tensor, Tensor, Tensor]:
        mean, log_variance = self.encode(token_ids, lengths)
        noise = torch.randn_like(mean)
        latent = mean + noise * torch.exp(0.5 * log_variance)
        logits = self.teacher_logits(latent, token_ids[:, :-1], token_dropout)
        return logits, mean, log_variance

    @torch.no_grad()
    def greedy_token_ids(
        self,
        latent: Tensor,
        max_steps: int = MAX_SEQUENCE_LENGTH - 1,
    ) -> Tensor:
        batch_size = latent.shape[0]
        hidden = self.initial_decoder_hidden(latent)
        current = torch.full(
            (batch_size, 1),
            self.bos_id,
            dtype=torch.long,
            device=latent.device,
        )
        finished = torch.zeros(batch_size, dtype=torch.bool, device=latent.device)
        generated: list[Tensor] = []
        for _ in range(max_steps):
            embedded = self.embedding(current)
            conditioned = torch.cat((embedded, latent[:, None, :]), dim=-1)
            output, hidden = self.decoder(conditioned, hidden)
            next_token = self.to_token(output[:, -1]).argmax(dim=-1)
            next_token = torch.where(
                finished,
                torch.full_like(next_token, self.pad_id),
                next_token,
            )
            generated.append(next_token)
            finished |= next_token == self.eos_id
            current = next_token[:, None]
            if bool(finished.all()):
                break
        if not generated:
            return torch.empty(
                (batch_size, 0),
                dtype=torch.long,
                device=latent.device,
            )
        return torch.stack(generated, dim=1)


def collect_training_sequences(
    corpus: Path,
    seed: int,
) -> tuple[list[list[str]], int]:
    """Reservoir sample raw corpus lines without publishing a proposal pool."""

    rng = random.Random(seed + 17_491)
    pinned: list[str] = []
    reservoir: list[str] = []
    eligible_after_prefix = 0
    total_nonempty = 0
    reservoir_capacity = max(1, PREPARE_SAMPLE_SIZE - PINNED_CORPUS_PREFIX)

    with corpus.open("r", encoding="utf-8") as handle:
        for line in handle:
            smiles = line.strip()
            if not smiles:
                continue
            total_nonempty += 1
            if len(smiles) > 220:
                continue
            if len(pinned) < PINNED_CORPUS_PREFIX:
                pinned.append(smiles)
                continue
            eligible_after_prefix += 1
            if len(reservoir) < reservoir_capacity:
                reservoir.append(smiles)
            else:
                replacement = rng.randrange(eligible_after_prefix)
                if replacement < reservoir_capacity:
                    reservoir[replacement] = smiles

    tokenized: list[list[str]] = []
    for smiles in pinned + reservoir:
        tokens = selfies_tokens(smiles)
        if tokens is None or len(tokens) + 2 > MAX_SEQUENCE_LENGTH:
            continue
        tokenized.append(tokens)
    if len(tokenized) < 10_000:
        raise RuntimeError("too few corpus molecules were encodable as SELFIES")
    return tokenized, total_nonempty


def build_vocabulary(tokenized: Sequence[Sequence[str]]) -> Vocabulary:
    alphabet = set(sf.get_semantic_robust_alphabet())
    for row in tokenized:
        alphabet.update(row)
    alphabet.difference_update(SPECIAL_TOKENS)
    return Vocabulary(SPECIAL_TOKENS + tuple(sorted(alphabet)))


def model_parameters_from_config(config: dict[str, object]) -> dict[str, int]:
    architecture = config["architecture"]
    if not isinstance(architecture, dict):
        raise ValueError("invalid VAE architecture metadata")
    return {
        "embedding_dim": int(architecture["embedding_dim"]),
        "encoder_hidden_dim": int(architecture["encoder_hidden_dim"]),
        "decoder_hidden_dim": int(architecture["decoder_hidden_dim"]),
        "decoder_layers": int(architecture["decoder_layers"]),
        "latent_dim": int(architecture["latent_dim"]),
    }


def instantiate_model(
    vocabulary: Vocabulary,
    parameters: dict[str, int] | None = None,
) -> SelfiesVAE:
    parameters = parameters or {
        "embedding_dim": EMBEDDING_DIM,
        "encoder_hidden_dim": ENCODER_HIDDEN_DIM,
        "decoder_hidden_dim": DECODER_HIDDEN_DIM,
        "decoder_layers": DECODER_LAYERS,
        "latent_dim": LATENT_DIM,
    }
    return SelfiesVAE(
        vocabulary_size=len(vocabulary.symbols),
        pad_id=vocabulary.pad_id,
        bos_id=vocabulary.bos_id,
        eos_id=vocabulary.eos_id,
        unk_id=vocabulary.unk_id,
        **parameters,
    )


def train_vae(
    model: SelfiesVAE,
    sequences: list[list[int]],
    vocabulary: Vocabulary,
    device: torch.device,
    seed: int,
) -> None:
    dataset = TokenSequenceDataset(sequences)
    loader_generator = torch.Generator()
    loader_generator.manual_seed(seed + 1_003)
    loader = DataLoader(
        dataset,
        batch_size=PREPARE_BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=True,
        generator=loader_generator,
        collate_fn=lambda rows: collate_token_sequences(rows, vocabulary),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=2.0e-3,
        betas=(0.9, 0.98),
        weight_decay=1.0e-5,
    )
    scaler = torch.cuda.amp.GradScaler(enabled=True)
    model.train()

    for epoch in range(PREPARE_EPOCHS):
        total_reconstruction = 0.0
        total_kl = 0.0
        total_tokens = 0
        kl_weight = 0.022 * min(1.0, (epoch + 1) / 6.0)
        for token_ids, lengths in loader:
            token_ids = token_ids.to(device, non_blocking=True)
            targets = token_ids[:, 1:]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits, mean, log_variance = model(
                    token_ids,
                    lengths,
                    token_dropout=0.12,
                )
                reconstruction = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    targets.reshape(-1),
                    ignore_index=vocabulary.pad_id,
                    label_smoothing=0.005,
                )
                kl = -0.5 * (
                    1.0 + log_variance - mean.square() - log_variance.exp()
                ).sum(dim=-1).mean() / model.latent_dim
                loss = reconstruction + kl_weight * kl
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            scaler.step(optimizer)
            scaler.update()

            non_padding = int((targets != vocabulary.pad_id).sum().item())
            total_reconstruction += float(reconstruction.detach()) * non_padding
            total_kl += float(kl.detach()) * token_ids.shape[0]
            total_tokens += non_padding
        diagnostic(
            "prepare epoch="
            f"{epoch + 1}/{PREPARE_EPOCHS} "
            f"reconstruction={total_reconstruction / max(1, total_tokens):.5f} "
            f"kl={total_kl / max(1, len(dataset)):.5f}"
        )


def prepare_mode(args: argparse.Namespace) -> int:
    seed_everything(args.seed)
    device = cuda_device(args.device)
    artifact_dir = Path(args.artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    corpus = Path(args.corpus)

    diagnostic("prepare: sampling unlabeled corpus for SELFIES-VAE training")
    tokenized, corpus_count = collect_training_sequences(corpus, args.seed)
    vocabulary = build_vocabulary(tokenized)
    sequences = [vocabulary.encode_tokens(row) for row in tokenized]
    model = instantiate_model(vocabulary).to(device)
    diagnostic(
        f"prepare: training on {len(sequences)} sequences; "
        f"vocabulary={len(vocabulary.symbols)} latent_dim={model.latent_dim}"
    )
    train_vae(model, sequences, vocabulary, device, args.seed)

    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    torch.save(state, artifact_dir / MODEL_FILENAME)
    config = {
        "schema_version": ARTIFACT_SCHEMA,
        "symbols": list(vocabulary.symbols),
        "max_sequence_length": MAX_SEQUENCE_LENGTH,
        "architecture": {
            "embedding_dim": model.embedding_dim,
            "encoder_hidden_dim": model.encoder_hidden_dim,
            "decoder_hidden_dim": model.decoder_hidden_dim,
            "decoder_layers": model.decoder_layers,
            "latent_dim": model.latent_dim,
        },
        "training": {
            "seed": int(args.seed),
            "corpus_nonempty": corpus_count,
            "sample_size": len(sequences),
            "epochs": PREPARE_EPOCHS,
        },
    }
    (artifact_dir / CONFIG_FILENAME).write_text(
        json.dumps(config, sort_keys=True, separators=(",", ":")) + "\n",
        encoding="utf-8",
    )
    diagnostic("prepare: reusable VAE artifact written")
    return 0


def load_artifact(
    artifact_dir: Path,
    device: torch.device,
) -> tuple[SelfiesVAE, Vocabulary, int]:
    config = json.loads((artifact_dir / CONFIG_FILENAME).read_text(encoding="utf-8"))
    if int(config.get("schema_version", -1)) != ARTIFACT_SCHEMA:
        raise ValueError("unsupported VAE artifact schema")
    symbols = config.get("symbols")
    if not isinstance(symbols, list) or not all(isinstance(x, str) for x in symbols):
        raise ValueError("invalid VAE vocabulary artifact")
    vocabulary = Vocabulary(tuple(symbols))
    model = instantiate_model(
        vocabulary,
        model_parameters_from_config(config),
    )
    state = torch.load(
        artifact_dir / MODEL_FILENAME,
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    model.decoder.train()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    max_length = int(config["max_sequence_length"])
    return model, vocabulary, max_length


def target_tensor(
    smiles_rows: Sequence[str],
    vocabulary: Vocabulary,
) -> tuple[Tensor, Tensor]:
    encoded: list[list[int]] = []
    for smiles in smiles_rows:
        tokens = selfies_tokens(smiles)
        if tokens is None:
            raise ValueError("a scored molecule could not be encoded as SELFIES")
        ids = vocabulary.encode_tokens(tokens)
        if vocabulary.unk_id in ids:
            raise ValueError("a scored molecule contains a token outside the VAE vocabulary")
        encoded.append(ids)
    return collate_token_sequences(encoded, vocabulary)


def decoded_ids_to_smiles(
    rows: Tensor,
    vocabulary: Vocabulary,
) -> list[str | None]:
    ids = rows.detach().cpu().tolist()
    output: list[str | None] = []
    for row in ids:
        symbols: list[str] = []
        failed = False
        for token_id in row:
            token = vocabulary.symbols[int(token_id)]
            if token == EOS_TOKEN:
                break
            if token in (PAD_TOKEN, BOS_TOKEN):
                continue
            if token == UNK_TOKEN:
                failed = True
                break
            symbols.append(token)
        if failed or not symbols:
            output.append(None)
            continue
        try:
            raw = sf.decoder("".join(symbols))
        except Exception:
            output.append(None)
            continue
        output.append(canonicalize(raw))
    return output


@torch.no_grad()
def decode_latents(
    model: SelfiesVAE,
    vocabulary: Vocabulary,
    latent: Tensor,
    max_steps: int,
) -> list[str | None]:
    token_ids = model.greedy_token_ids(latent, max_steps=max_steps)
    return decoded_ids_to_smiles(token_ids, vocabulary)


def morgan_count_fingerprint(smiles: str) -> np.ndarray:
    molecule = Chem.MolFromSmiles(smiles)
    if molecule is None:
        raise ValueError("cannot fingerprint an invalid molecule")
    sparse = rdMolDescriptors.GetMorganFingerprint(
        molecule,
        radius=FINGERPRINT_RADIUS,
        useCounts=True,
        useChirality=True,
    )
    result = np.zeros(FINGERPRINT_DIM, dtype=np.float32)
    for feature, count in sparse.GetNonzeroElements().items():
        result[int(feature) % FINGERPRINT_DIM] += float(count)
    return result


def fingerprint_rows(smiles_rows: Sequence[str]) -> np.ndarray:
    return np.stack([morgan_count_fingerprint(smiles) for smiles in smiles_rows])


def tanimoto_tensor(left: Tensor, right: Tensor) -> Tensor:
    dot = left @ right.transpose(-1, -2)
    left_norm = left.square().sum(dim=-1, keepdim=True)
    right_norm = right.square().sum(dim=-1).unsqueeze(0)
    denominator = (left_norm + right_norm - dot).clamp_min(1.0e-12)
    return dot / denominator


def tanimoto_numpy(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    dot = left @ right.T
    left_norm = np.square(left).sum(axis=1, keepdims=True)
    right_norm = np.square(right).sum(axis=1)[None, :]
    denominator = np.maximum(left_norm + right_norm - dot, 1.0e-12)
    return dot / denominator


class TanimotoStructureGP:
    """Exact GP with the count-fingerprint Tanimoto covariance."""

    def __init__(
        self,
        fingerprints: np.ndarray,
        scores: np.ndarray,
        device: torch.device,
    ) -> None:
        self.device = device
        self.train_x = torch.as_tensor(
            fingerprints,
            dtype=torch.float32,
            device=device,
        )
        raw_y = torch.as_tensor(scores, dtype=torch.float32, device=device)
        self.score_mean = float(raw_y.mean())
        score_std = float(raw_y.std(unbiased=False))
        self.score_std = max(score_std, 0.03)
        normalized_y = (raw_y - self.score_mean) / self.score_std
        self.best_normalized = float(
            (float(raw_y.max()) - self.score_mean) / self.score_std
        )

        base_kernel = tanimoto_tensor(self.train_x, self.train_x)
        base_kernel = 0.5 * (base_kernel + base_kernel.T)
        identity = torch.eye(len(raw_y), dtype=torch.float32, device=device)
        eigenvalues, eigenvectors = torch.linalg.eigh(base_kernel + 1.0e-5 * identity)
        eigenvalues = eigenvalues.clamp_min(1.0e-7).detach()
        projected = (eigenvectors.T @ normalized_y).detach()

        log_scale = torch.tensor(0.0, device=device, requires_grad=True)
        log_noise = torch.tensor(math.log(0.035), device=device, requires_grad=True)
        optimizer = torch.optim.Adam((log_scale, log_noise), lr=0.08)
        for _ in range(36):
            optimizer.zero_grad(set_to_none=True)
            scale = log_scale.exp()
            noise = log_noise.exp()
            spectrum = scale * eigenvalues + noise
            negative_log_likelihood = 0.5 * (
                (projected.square() / spectrum).sum()
                + spectrum.log().sum()
                + len(raw_y) * math.log(2.0 * math.pi)
            )
            negative_log_likelihood.backward()
            optimizer.step()
            with torch.no_grad():
                log_scale.clamp_(math.log(0.05), math.log(8.0))
                log_noise.clamp_(math.log(1.0e-4), math.log(0.25))

        self.output_scale = float(log_scale.detach().exp())
        self.noise = float(log_noise.detach().exp())
        covariance = self.output_scale * base_kernel + self.noise * identity
        jitter = 1.0e-5
        for _ in range(6):
            factor, info = torch.linalg.cholesky_ex(covariance + jitter * identity)
            if int(info.max()) == 0:
                self.cholesky = factor
                break
            jitter *= 10.0
        else:
            raise RuntimeError("the Tanimoto GP covariance is not positive definite")
        self.alpha = torch.cholesky_solve(
            normalized_y[:, None],
            self.cholesky,
        ).squeeze(-1)

    @torch.no_grad()
    def predict(self, fingerprints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if len(fingerprints) == 0:
            return np.empty(0, dtype=np.float32), np.empty(0, dtype=np.float32)
        all_means: list[Tensor] = []
        all_standard_deviations: list[Tensor] = []
        for start in range(0, len(fingerprints), 1_024):
            batch = torch.as_tensor(
                fingerprints[start : start + 1_024],
                dtype=torch.float32,
                device=self.device,
            )
            cross = self.output_scale * tanimoto_tensor(self.train_x, batch)
            mean = cross.T @ self.alpha
            solved = torch.linalg.solve_triangular(
                self.cholesky,
                cross,
                upper=False,
            )
            variance = self.output_scale - solved.square().sum(dim=0)
            all_means.append(mean)
            all_standard_deviations.append(variance.clamp_min(1.0e-7).sqrt())
        means = torch.cat(all_means).cpu().numpy()
        standard_deviations = torch.cat(all_standard_deviations).cpu().numpy()
        return means, standard_deviations

    def log_probability_improvement(self, fingerprints: np.ndarray) -> np.ndarray:
        mean, standard_deviation = self.predict(fingerprints)
        if len(mean) == 0:
            return np.empty(0, dtype=np.float32)
        z_value = torch.as_tensor(
            (mean - self.best_normalized) / np.maximum(standard_deviation, 1.0e-6),
            dtype=torch.float32,
            device=self.device,
        )
        return torch.special.log_ndtr(z_value).clamp(-80.0, 0.0).cpu().numpy()


@dataclass
class Observation:
    smiles: str
    score: float
    latent: Tensor
    fingerprint: np.ndarray


@dataclass
class Proposal:
    smiles: str
    latent: Tensor
    fingerprint: np.ndarray
    log_probability_improvement: float


class DecoderInverter:
    def __init__(
        self,
        model: SelfiesVAE,
        vocabulary: Vocabulary,
        max_steps: int,
        device: torch.device,
    ) -> None:
        self.model = model
        self.vocabulary = vocabulary
        self.max_steps = max_steps
        self.device = device

    def reconstructs(self, smiles: str, latent: Tensor) -> bool:
        decoded = decode_latents(
            self.model,
            self.vocabulary,
            latent.reshape(1, -1).to(self.device),
            self.max_steps,
        )[0]
        return decoded == smiles

    def invert(
        self,
        smiles_rows: Sequence[str],
        known_latents: dict[str, Tensor] | None = None,
    ) -> list[Tensor]:
        """Find latents whose free-running decoder exactly recovers each molecule."""

        known_latents = known_latents or {}
        results: list[Tensor | None] = [None] * len(smiles_rows)
        unresolved_indices: list[int] = []
        for index, smiles in enumerate(smiles_rows):
            known = known_latents.get(smiles)
            if known is not None and self.reconstructs(smiles, known):
                results[index] = known.detach().to(self.device).clone()
            else:
                unresolved_indices.append(index)
        if not unresolved_indices:
            return [value for value in results if value is not None]

        unresolved_smiles = [smiles_rows[index] for index in unresolved_indices]
        token_ids, lengths = target_tensor(unresolved_smiles, self.vocabulary)
        token_ids = token_ids.to(self.device)
        targets = token_ids[:, 1:]
        mask = targets != self.vocabulary.pad_id
        with torch.no_grad():
            initial, _ = self.model.encode(token_ids, lengths)

        active_count = len(unresolved_indices)
        final_latents: list[Tensor | None] = [None] * active_count
        best_latents = initial.detach().clone()
        best_losses = torch.full(
            (active_count,),
            float("inf"),
            dtype=torch.float32,
            device=self.device,
        )
        active = torch.ones(active_count, dtype=torch.bool, device=self.device)
        latent = nn.Parameter(initial.detach().clone())
        optimizer = torch.optim.Adam((latent,), lr=0.10)

        for step in range(1_000):
            optimizer.zero_grad(set_to_none=True)
            logits = self.model.teacher_logits(latent, token_ids[:, :-1])
            element_losses = F.cross_entropy(
                logits.transpose(1, 2),
                targets,
                reduction="none",
            )
            per_row_loss = (element_losses * mask).sum(dim=1) / mask.sum(dim=1)
            with torch.no_grad():
                improved = per_row_loss < best_losses
                best_losses[improved] = per_row_loss[improved]
                best_latents[improved] = latent.detach()[improved]
                predicted = logits.argmax(dim=-1)
                exact = ((predicted == targets) | ~mask).all(dim=1) & active
                for local_index in torch.where(exact)[0].tolist():
                    candidate = latent.detach()[local_index].clone()
                    target_smiles = unresolved_smiles[local_index]
                    if self.reconstructs(target_smiles, candidate):
                        final_latents[local_index] = candidate
                        active[local_index] = False
            if not bool(active.any()):
                break
            loss = per_row_loss[active].sum()
            loss.backward()
            torch.nn.utils.clip_grad_norm_((latent,), max_norm=20.0)
            optimizer.step()
            if step == 599:
                for group in optimizer.param_groups:
                    group["lr"] = 0.035

        unresolved_after_first = [
            index for index, value in enumerate(final_latents) if value is None
        ]
        for local_index in unresolved_after_first:
            target_ids = token_ids[local_index : local_index + 1]
            target = targets[local_index : local_index + 1]
            target_mask = mask[local_index : local_index + 1]
            target_smiles = unresolved_smiles[local_index]
            seed_latent = best_latents[local_index : local_index + 1]
            solved: Tensor | None = None
            for restart in range(3):
                jitter = 0.02 * restart * torch.randn_like(seed_latent)
                candidate_parameter = nn.Parameter(seed_latent.detach().clone() + jitter)
                retry_optimizer = torch.optim.Adam((candidate_parameter,), lr=0.045)
                for _ in range(500):
                    retry_optimizer.zero_grad(set_to_none=True)
                    logits = self.model.teacher_logits(
                        candidate_parameter,
                        target_ids[:, :-1],
                    )
                    predicted = logits.argmax(dim=-1)
                    if bool(((predicted == target) | ~target_mask).all()):
                        candidate = candidate_parameter.detach()[0].clone()
                        if self.reconstructs(target_smiles, candidate):
                            solved = candidate
                            break
                    loss = (
                        F.cross_entropy(
                            logits.transpose(1, 2),
                            target,
                            reduction="none",
                        )
                        * target_mask
                    ).sum() / target_mask.sum()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_((candidate_parameter,), 20.0)
                    retry_optimizer.step()
                if solved is not None:
                    break
            if solved is None:
                raise RuntimeError(
                    "decoder inversion did not reach exact reconstruction for a scored molecule"
                )
            final_latents[local_index] = solved

        for local_index, original_index in enumerate(unresolved_indices):
            value = final_latents[local_index]
            if value is None:
                raise RuntimeError("decoder inversion failed without a latent")
            results[original_index] = value
        if any(value is None for value in results):
            raise RuntimeError("decoder inversion produced an incomplete result")
        return [value for value in results if value is not None]


def percentile_ranks(values: np.ndarray) -> np.ndarray:
    if len(values) <= 1:
        return np.ones(len(values), dtype=np.float32)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float32)
    sorted_values = values[order]
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and bool(
            np.isclose(sorted_values[stop], sorted_values[start], rtol=1.0e-6, atol=1.0e-7)
        ):
            stop += 1
        ranks[order[start:stop]] = 0.5 * float(start + stop - 1)
        start = stop
    return ranks / float(len(values) - 1)


def chain_allocation(potentials: np.ndarray, total_chains: int) -> np.ndarray:
    count = len(potentials)
    allocation = np.ones(count, dtype=np.int64)
    remaining = total_chains - count
    if remaining <= 0:
        return allocation
    centered = (potentials - float(np.max(potentials))) / 0.16
    weights = np.exp(np.clip(centered, -20.0, 0.0))
    weights /= weights.sum()
    fractional = weights * remaining
    allocation += np.floor(fractional).astype(np.int64)
    leftovers = total_chains - int(allocation.sum())
    if leftovers:
        priority = np.argsort(-(fractional - np.floor(fractional)), kind="mergesort")
        allocation[priority[:leftovers]] += 1
    return allocation


class MolecularOptimizer:
    def __init__(
        self,
        model: SelfiesVAE,
        vocabulary: Vocabulary,
        max_steps: int,
        device: torch.device,
        seed: int,
    ) -> None:
        self.model = model
        self.vocabulary = vocabulary
        self.max_steps = max_steps
        self.device = device
        self.seed = seed
        self.inverter = DecoderInverter(model, vocabulary, max_steps, device)
        self.observations: list[Observation] = []
        self.seen: set[str] = set()
        self.pending_latents: dict[str, Tensor] = {}
        self.blocked: set[str] = set()
        self.gp: TanimotoStructureGP | None = None

    def initialize(self, initial_observations: Sequence[dict[str, object]]) -> None:
        smiles_rows: list[str] = []
        scores: list[float] = []
        for row in initial_observations:
            canonical = canonicalize(str(row["smiles"]))
            if canonical is None:
                raise ValueError("an initial molecule is invalid")
            smiles_rows.append(canonical)
            scores.append(float(row["score"]))
        latents = self.inverter.invert(smiles_rows)
        fingerprints = fingerprint_rows(smiles_rows)
        for smiles, score, latent, fingerprint in zip(
            smiles_rows,
            scores,
            latents,
            fingerprints,
        ):
            self.observations.append(
                Observation(smiles, score, latent.detach().clone(), fingerprint)
            )
            self.seen.add(smiles)
        self.refit_gp()
        diagnostic(f"run: exactly inverted {len(smiles_rows)} initial observations")

    def refit_gp(self) -> None:
        fingerprints = np.stack([row.fingerprint for row in self.observations])
        scores = np.asarray([row.score for row in self.observations], dtype=np.float32)
        self.gp = TanimotoStructureGP(fingerprints, scores, self.device)
        diagnostic(
            f"run: refit Tanimoto GP n={len(scores)} best={float(scores.max()):.6f}"
        )

    def observe(self, message: dict[str, object]) -> None:
        accepted = message.get("accepted", [])
        rejected = message.get("rejected", [])
        if not isinstance(accepted, list) or not isinstance(rejected, list):
            raise ValueError("invalid observe payload")

        smiles_rows: list[str] = []
        scores: list[float] = []
        known: dict[str, Tensor] = {}
        for row in accepted:
            if not isinstance(row, dict):
                raise ValueError("invalid accepted observation")
            canonical = canonicalize(str(row.get("canonical_smiles", row["smiles"])))
            if canonical is None:
                raise ValueError("an accepted molecule is invalid")
            smiles_rows.append(canonical)
            scores.append(float(row["score"]))
            if canonical in self.pending_latents:
                known[canonical] = self.pending_latents[canonical]

        if smiles_rows:
            latents = self.inverter.invert(smiles_rows, known)
            fingerprints = fingerprint_rows(smiles_rows)
            for smiles, score, latent, fingerprint in zip(
                smiles_rows,
                scores,
                latents,
                fingerprints,
            ):
                if smiles in self.seen:
                    continue
                self.observations.append(
                    Observation(smiles, score, latent.detach().clone(), fingerprint)
                )
                self.seen.add(smiles)

        for row in rejected:
            if not isinstance(row, dict):
                continue
            canonical = canonicalize(str(row.get("smiles", "")))
            if canonical is not None:
                self.blocked.add(canonical)
        self.pending_latents.clear()
        self.refit_gp()
        diagnostic(
            f"run: observation batch accepted={len(smiles_rows)} "
            f"rejected={len(rejected)}; all scored molecules have exact inverses"
        )

    def evaluate_latents(
        self,
        latent: Tensor,
    ) -> tuple[list[str | None], list[np.ndarray | None], np.ndarray]:
        if self.gp is None:
            raise RuntimeError("the structure GP is not fitted")
        decoded = decode_latents(
            self.model,
            self.vocabulary,
            latent,
            self.max_steps,
        )
        fingerprints: list[np.ndarray | None] = [None] * len(decoded)
        valid_indices: list[int] = []
        valid_fingerprints: list[np.ndarray] = []
        for index, smiles in enumerate(decoded):
            if smiles is None:
                continue
            fingerprint = morgan_count_fingerprint(smiles)
            fingerprints[index] = fingerprint
            valid_indices.append(index)
            valid_fingerprints.append(fingerprint)
        log_pi = np.full(len(decoded), -80.0, dtype=np.float32)
        if valid_fingerprints:
            values = self.gp.log_probability_improvement(np.stack(valid_fingerprints))
            log_pi[np.asarray(valid_indices)] = values
        return decoded, fingerprints, log_pi

    def add_pool_candidates(
        self,
        pool: dict[str, Proposal],
        latent: Tensor,
        decoded: Sequence[str | None],
        fingerprints: Sequence[np.ndarray | None],
        log_pi: np.ndarray,
    ) -> None:
        excluded = self.seen | self.blocked
        for index, smiles in enumerate(decoded):
            fingerprint = fingerprints[index]
            if smiles is None or fingerprint is None or smiles in excluded:
                continue
            value = float(log_pi[index])
            current = pool.get(smiles)
            if current is None or value > current.log_probability_improvement:
                pool[smiles] = Proposal(
                    smiles=smiles,
                    latent=latent[index].detach().clone(),
                    fingerprint=fingerprint,
                    log_probability_improvement=value,
                )

    def pilot_anchor_potentials(
        self,
        pool: dict[str, Proposal],
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.gp is None:
            raise RuntimeError("the structure GP is not fitted")
        latent = torch.stack([row.latent for row in self.observations]).to(self.device)
        observation_fingerprints = np.stack(
            [row.fingerprint for row in self.observations]
        )
        current_log_pi = self.gp.log_probability_improvement(observation_fingerprints)
        best_reachable = current_log_pi.copy()
        beta = 0.18

        for _ in range(PILOT_STEPS):
            proposal_latent = (
                math.sqrt(1.0 - beta * beta) * latent
                + beta * torch.randn_like(latent)
            )
            decoded, fingerprints, proposed_log_pi = self.evaluate_latents(
                proposal_latent
            )
            self.add_pool_candidates(
                pool,
                proposal_latent,
                decoded,
                fingerprints,
                proposed_log_pi,
            )
            log_uniform = np.log(
                np.maximum(
                    np.random.random(len(self.observations)).astype(np.float32),
                    1.0e-12,
                )
            )
            accepted = log_uniform < np.minimum(0.0, proposed_log_pi - current_log_pi)
            accepted_tensor = torch.as_tensor(
                accepted,
                dtype=torch.bool,
                device=self.device,
            )
            latent[accepted_tensor] = proposal_latent[accepted_tensor]
            current_log_pi[accepted] = proposed_log_pi[accepted]
            best_reachable = np.maximum(best_reachable, proposed_log_pi)

        scores = np.asarray([row.score for row in self.observations], dtype=np.float32)
        potential = 0.50 * percentile_ranks(scores) + 0.50 * percentile_ranks(
            best_reachable
        )
        return potential, best_reachable

    def choose_anchors(self, potential: np.ndarray) -> np.ndarray:
        count = min(ANCHOR_COUNT, len(self.observations))
        fingerprints = np.stack([row.fingerprint for row in self.observations])
        chosen: list[int] = []
        remaining = set(range(len(self.observations)))
        while len(chosen) < count:
            best_index = -1
            best_utility = -float("inf")
            for index in sorted(remaining):
                diversity = 1.0
                if chosen:
                    similarities = tanimoto_numpy(
                        fingerprints[index : index + 1],
                        fingerprints[np.asarray(chosen)],
                    )
                    diversity = 1.0 - float(similarities.max())
                utility = float(potential[index]) + 0.10 * diversity
                if utility > best_utility:
                    best_index = index
                    best_utility = utility
            chosen.append(best_index)
            remaining.remove(best_index)
        return np.asarray(chosen, dtype=np.int64)

    def run_main_chains(
        self,
        anchor_indices: np.ndarray,
        potential: np.ndarray,
        pool: dict[str, Proposal],
    ) -> None:
        if self.gp is None:
            raise RuntimeError("the structure GP is not fitted")
        selected_potential = potential[anchor_indices]
        allocation = chain_allocation(selected_potential, MAIN_CHAIN_COUNT)
        chain_observation_indices = np.concatenate(
            [
                np.repeat(anchor_index, repeats)
                for anchor_index, repeats in zip(anchor_indices, allocation)
            ]
        )
        latent = torch.stack(
            [self.observations[int(index)].latent for index in chain_observation_indices]
        ).to(self.device)
        current_fingerprints = np.stack(
            [
                self.observations[int(index)].fingerprint
                for index in chain_observation_indices
            ]
        )
        current_log_pi = self.gp.log_probability_improvement(current_fingerprints)
        betas = torch.full(
            (MAIN_CHAIN_COUNT, 1),
            0.10,
            dtype=torch.float32,
            device=self.device,
        )

        for step in range(MAX_PCN_STEPS):
            proposal_latent = (
                torch.sqrt(1.0 - betas.square()) * latent
                + betas * torch.randn_like(latent)
            )
            decoded, fingerprints, proposed_log_pi = self.evaluate_latents(
                proposal_latent
            )
            self.add_pool_candidates(
                pool,
                proposal_latent,
                decoded,
                fingerprints,
                proposed_log_pi,
            )
            difference = np.minimum(0.0, proposed_log_pi - current_log_pi)
            random_values = np.maximum(
                np.random.random(MAIN_CHAIN_COUNT).astype(np.float32),
                1.0e-12,
            )
            accepted = np.log(random_values) < difference
            accepted_tensor = torch.as_tensor(
                accepted,
                dtype=torch.bool,
                device=self.device,
            )
            latent[accepted_tensor] = proposal_latent[accepted_tensor]
            current_log_pi[accepted] = proposed_log_pi[accepted]

            acceptance_probability = torch.as_tensor(
                np.exp(difference),
                dtype=torch.float32,
                device=self.device,
            )[:, None]
            gain = 0.5 * float((step + 1) ** -0.6)
            log_betas = torch.log(betas) + gain * (
                acceptance_probability - TARGET_ACCEPTANCE
            )
            betas = torch.exp(log_betas).clamp(0.015, 0.75)
            if step + 1 >= MIN_PCN_STEPS and len(pool) >= PCN_POOL_TARGET:
                break

        diagnostic(
            "run: potential-aware anchors="
            f"{anchor_indices.tolist()} allocation={allocation.tolist()} "
            f"pcn_pool={len(pool)}"
        )

    def expand_with_independent_pcn(
        self,
        pool: dict[str, Proposal],
        minimum_size: int,
    ) -> None:
        """Use the beta=1 endpoint of pCN if local chains lack unique decodes."""

        attempts = 0
        while len(pool) < minimum_size and attempts < 16:
            latent = torch.randn(
                (128, self.model.latent_dim),
                dtype=torch.float32,
                device=self.device,
            )
            decoded, fingerprints, log_pi = self.evaluate_latents(latent)
            self.add_pool_candidates(pool, latent, decoded, fingerprints, log_pi)
            attempts += 1

    def select_batch(self, pool: dict[str, Proposal]) -> list[Proposal]:
        candidates = list(pool.values())
        if len(candidates) < 10:
            raise RuntimeError("VAE pCN generation did not produce ten unique molecules")
        acquisitions = np.asarray(
            [row.log_probability_improvement for row in candidates],
            dtype=np.float32,
        )
        acquisition_ranks = percentile_ranks(acquisitions)
        fingerprints = np.stack([row.fingerprint for row in candidates])
        selected: list[int] = []
        remaining = set(range(len(candidates)))
        while len(selected) < 10:
            best_index = -1
            best_utility = -float("inf")
            for index in sorted(remaining):
                diversity = 1.0
                if selected:
                    similarities = tanimoto_numpy(
                        fingerprints[index : index + 1],
                        fingerprints[np.asarray(selected)],
                    )
                    diversity = 1.0 - float(similarities.max())
                utility = 0.88 * float(acquisition_ranks[index]) + 0.12 * diversity
                if utility > best_utility or (
                    utility == best_utility and index < best_index
                ):
                    best_index = index
                    best_utility = utility
            selected.append(best_index)
            remaining.remove(best_index)
        return [candidates[index] for index in selected]

    def suggest(self) -> list[str]:
        pool: dict[str, Proposal] = {}
        potential, _ = self.pilot_anchor_potentials(pool)
        anchor_indices = self.choose_anchors(potential)
        self.run_main_chains(anchor_indices, potential, pool)
        self.expand_with_independent_pcn(pool, PCN_POOL_TARGET)
        selected = self.select_batch(pool)

        smiles_rows: list[str] = []
        self.pending_latents.clear()
        for proposal in selected:
            if proposal.smiles in self.seen or proposal.smiles in smiles_rows:
                raise RuntimeError("internal duplicate survived batch selection")
            if not self.inverter.reconstructs(proposal.smiles, proposal.latent):
                raise RuntimeError("a selected VAE latent does not reconstruct its molecule")
            smiles_rows.append(proposal.smiles)
            self.pending_latents[proposal.smiles] = proposal.latent.detach().clone()
        if len(smiles_rows) != 10:
            raise RuntimeError("the generated proposal batch is not exactly ten")
        diagnostic(
            f"run: proposing 10 decoder-generated molecules from {len(pool)} pCN states"
        )
        return smiles_rows


def emit(payload: dict[str, object]) -> None:
    sys.stdout.write(json.dumps(payload, separators=(",", ":"), allow_nan=False) + "\n")
    sys.stdout.flush()


def run_mode(args: argparse.Namespace) -> int:
    device = cuda_device(args.device)
    model, vocabulary, max_steps = load_artifact(Path(args.artifact_dir), device)
    optimizer: MolecularOptimizer | None = None

    for line in sys.stdin:
        if not line.strip():
            continue
        message = json.loads(line)
        if not isinstance(message, dict):
            raise ValueError("protocol input must be a JSON object")
        message_type = message.get("type")
        if message_type == "init":
            if int(message.get("protocol_version", -1)) != 1:
                raise ValueError("unsupported protocol version")
            seed = int(message["seed"])
            seed_everything(seed)
            optimizer = MolecularOptimizer(
                model,
                vocabulary,
                max_steps,
                device,
                seed,
            )
            initial = message.get("initial_observations")
            if not isinstance(initial, list) or len(initial) != 10:
                raise ValueError("init must contain ten observations")
            optimizer.initialize(initial)
            emit({"type": "suggest", "smiles": optimizer.suggest()})
        elif message_type == "observe":
            if optimizer is None:
                raise ValueError("observe arrived before init")
            optimizer.observe(message)
            if int(message.get("budget_remaining", 0)) > 0:
                emit({"type": "suggest", "smiles": optimizer.suggest()})
        elif message_type == "stop":
            return 0
        else:
            raise ValueError("unknown protocol message type")
    raise RuntimeError("protocol input closed before stop")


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
        return prepare_mode(args)
    if args.mode == "run":
        return run_mode(args)
    raise AssertionError("unreachable CLI mode")


if __name__ == "__main__":
    raise SystemExit(main())
