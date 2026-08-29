#!/usr/bin/env python3
"""InvBO-style SELFIES latent BO with failure-expanded BAxUS subspaces.

Preparation trains a task-agnostic 128-dimensional SELFIES VAE using only the
supplied unlabeled corpus.  Each objective process then exactly inverts its own
scored molecules, fits a standardized-score Matérn-5/2 GP in a deterministic
nested sign embedding, and decodes only newly generated latent points.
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
PREPARE_SAMPLE_SIZE = 140_000
PINNED_CORPUS_PREFIX = 4_096
PREPARE_EPOCHS = 7
PREPARE_BATCH_SIZE = 512

EMBEDDING_DIM = 160
ENCODER_HIDDEN_DIM = 224
DECODER_HIDDEN_DIM = 320
DECODER_LAYERS = 2
LATENT_DIM = 128

SUBSPACE_DIMENSIONS = (4, 8, 16, 32, 64, 128)
ANCHOR_COUNT = 3
INITIAL_RADIUS = 0.8
SPLIT_RADIUS = 0.10
FAILURES_TO_SHRINK = 2
SUBSPACE_DECODE_CAP = 1_536
UNCONDITIONAL_DECODE_CAP = 4_096
DECODE_BATCH_SIZE = 256
ANCHOR_PROBES = 24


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
            batch[row_index, 1 : len(row) + 1] = torch.tensor(row, dtype=torch.long)
        batch[row_index, len(row) + 1] = vocabulary.eos_id
    return batch, lengths


class SelfiesVAE(nn.Module):
    """Compact sequence VAE differentiable with respect to its latent input."""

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
            embedding_dim,
            encoder_hidden_dim,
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
            embedding_dim + latent_dim,
            decoder_hidden_dim,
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
        latent = mean + torch.randn_like(mean) * torch.exp(0.5 * log_variance)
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
            logits = self.to_token(output[:, -1])
            logits[:, self.pad_id] = -torch.inf
            logits[:, self.bos_id] = -torch.inf
            logits[:, self.unk_id] = -torch.inf
            next_token = logits.argmax(dim=-1)
            next_token = torch.where(
                finished,
                torch.full_like(next_token, self.eos_id),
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
    """Reservoir-sample corpus strings without retaining a proposal library."""

    rng = random.Random(seed + 17_491)
    pinned: list[str] = []
    reservoir: list[str] = []
    eligible_after_prefix = 0
    total_nonempty = 0
    capacity = max(1, PREPARE_SAMPLE_SIZE - PINNED_CORPUS_PREFIX)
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
            if len(reservoir) < capacity:
                reservoir.append(smiles)
            else:
                replacement = rng.randrange(eligible_after_prefix)
                if replacement < capacity:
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
    architecture = config.get("architecture")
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
        kl_weight = 0.018 * min(1.0, (epoch + 1) / 5.0)
        for token_ids, lengths in loader:
            token_ids = token_ids.to(device, non_blocking=True)
            targets = token_ids[:, 1:]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                logits, mean, log_variance = model(
                    token_ids,
                    lengths,
                    token_dropout=0.10,
                )
                reconstruction = F.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]),
                    targets.reshape(-1),
                    ignore_index=vocabulary.pad_id,
                    label_smoothing=0.004,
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
            "prepare "
            f"epoch={epoch + 1}/{PREPARE_EPOCHS} "
            f"reconstruction={total_reconstruction / max(1, total_tokens):.5f} "
            f"kl={total_kl / max(1, len(dataset)):.5f}"
        )


def prepare_mode(args: argparse.Namespace) -> int:
    seed_everything(args.seed)
    device = cuda_device(args.device)
    artifact_dir = Path(args.artifact_dir)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    diagnostic("prepare: sampling unlabeled corpus for task-agnostic SELFIES VAE")
    tokenized, corpus_count = collect_training_sequences(Path(args.corpus), args.seed)
    vocabulary = build_vocabulary(tokenized)
    sequences = [vocabulary.encode_tokens(row) for row in tokenized]
    model = instantiate_model(vocabulary).to(device)
    diagnostic(
        f"prepare: training sequences={len(sequences)} "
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
    diagnostic("prepare: reusable unlabeled artifact written")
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
    model = instantiate_model(vocabulary, model_parameters_from_config(config))
    if model.latent_dim != LATENT_DIM:
        raise ValueError("the prepared VAE does not have the required 128-D latent")
    state = torch.load(
        artifact_dir / MODEL_FILENAME,
        map_location="cpu",
        weights_only=True,
    )
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    # cuDNN requires the recurrent module to remain in training mode for the
    # latent-only backward pass; the GRU has no dropout and its weights freeze.
    model.decoder.train()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, vocabulary, int(config["max_sequence_length"])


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
            raise ValueError("a scored molecule contains an unknown SELFIES token")
        if len(ids) + 2 > MAX_SEQUENCE_LENGTH:
            raise ValueError("a scored molecule exceeds the VAE sequence limit")
        encoded.append(ids)
    return collate_token_sequences(encoded, vocabulary)


def decoded_ids_to_smiles(
    rows: Tensor,
    vocabulary: Vocabulary,
) -> list[str | None]:
    output: list[str | None] = []
    for row in rows.detach().cpu().tolist():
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
    rows = model.greedy_token_ids(latent, max_steps=max_steps)
    return decoded_ids_to_smiles(rows, vocabulary)


class DecoderInverter:
    """InvBO latent refinement with exact free-running reconstruction checks."""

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
    ) -> tuple[list[Tensor], int, int]:
        known_latents = known_latents or {}
        results: list[Tensor | None] = [None] * len(smiles_rows)
        unresolved_indices: list[int] = []
        reused = 0
        for index, smiles in enumerate(smiles_rows):
            known = known_latents.get(smiles)
            if known is not None and self.reconstructs(smiles, known):
                results[index] = known.detach().to(self.device).clone()
                reused += 1
            else:
                unresolved_indices.append(index)
        if not unresolved_indices:
            return [value for value in results if value is not None], reused, 0

        unresolved_smiles = [smiles_rows[index] for index in unresolved_indices]
        token_ids, lengths = target_tensor(unresolved_smiles, self.vocabulary)
        token_ids = token_ids.to(self.device)
        targets = token_ids[:, 1:]
        mask = targets != self.vocabulary.pad_id
        with torch.no_grad():
            initial, _ = self.model.encode(token_ids, lengths)

        count = len(unresolved_indices)
        final_latents: list[Tensor | None] = [None] * count
        best_latents = initial.detach().clone()
        best_losses = torch.full(
            (count,),
            float("inf"),
            dtype=torch.float32,
            device=self.device,
        )
        active = torch.ones(count, dtype=torch.bool, device=self.device)
        latent = nn.Parameter(initial.detach().clone())
        optimizer = torch.optim.Adam((latent,), lr=0.10)

        for step in range(900):
            optimizer.zero_grad(set_to_none=True)
            logits = self.model.teacher_logits(latent, token_ids[:, :-1])
            losses = F.cross_entropy(
                logits.transpose(1, 2),
                targets,
                reduction="none",
            )
            per_row = (losses * mask).sum(dim=1) / mask.sum(dim=1)
            with torch.no_grad():
                improved = per_row < best_losses
                best_losses[improved] = per_row[improved]
                best_latents[improved] = latent.detach()[improved]
                predicted = logits.argmax(dim=-1)
                teacher_exact = ((predicted == targets) | ~mask).all(dim=1) & active
                for local_index in torch.where(teacher_exact)[0].tolist():
                    candidate = latent.detach()[local_index].clone()
                    if self.reconstructs(unresolved_smiles[local_index], candidate):
                        final_latents[local_index] = candidate
                        active[local_index] = False
            if not bool(active.any()):
                break
            per_row[active].sum().backward()
            torch.nn.utils.clip_grad_norm_((latent,), max_norm=20.0)
            optimizer.step()
            if step == 549:
                for group in optimizer.param_groups:
                    group["lr"] = 0.035

        for local_index, solved in enumerate(final_latents):
            if solved is not None:
                continue
            target_ids = token_ids[local_index : local_index + 1]
            target = targets[local_index : local_index + 1]
            target_mask = mask[local_index : local_index + 1]
            target_smiles = unresolved_smiles[local_index]
            seed_latent = best_latents[local_index : local_index + 1]
            for restart in range(4):
                candidate_parameter = nn.Parameter(
                    seed_latent.detach().clone()
                    + 0.015 * restart * torch.randn_like(seed_latent)
                )
                retry_optimizer = torch.optim.Adam((candidate_parameter,), lr=0.045)
                for _ in range(450):
                    retry_optimizer.zero_grad(set_to_none=True)
                    logits = self.model.teacher_logits(
                        candidate_parameter,
                        target_ids[:, :-1],
                    )
                    predicted = logits.argmax(dim=-1)
                    if bool(((predicted == target) | ~target_mask).all()):
                        candidate = candidate_parameter.detach()[0].clone()
                        if self.reconstructs(target_smiles, candidate):
                            final_latents[local_index] = candidate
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
                if final_latents[local_index] is not None:
                    break
            if final_latents[local_index] is None:
                raise RuntimeError(
                    "decoder inversion did not exactly reconstruct a scored molecule"
                )

        for local_index, original_index in enumerate(unresolved_indices):
            value = final_latents[local_index]
            if value is None:
                raise RuntimeError("decoder inversion returned an incomplete result")
            results[original_index] = value
        if any(value is None for value in results):
            raise RuntimeError("decoder inversion returned an incomplete result")
        return [value for value in results if value is not None], reused, count


class NestedSignEmbedding:
    """Seeded BAxUS buckets; doubling the target dimension only splits buckets."""

    def __init__(self, ambient_dim: int, seed: int) -> None:
        if ambient_dim != LATENT_DIM:
            raise ValueError("the sign embedding requires the 128-D latent")
        rng = np.random.default_rng(seed + 83_171)
        permutation = rng.permutation(ambient_dim)
        ranks = np.empty(ambient_dim, dtype=np.int64)
        ranks[permutation] = np.arange(ambient_dim, dtype=np.int64)
        self.ranks = ranks
        self.signs = rng.choice(np.asarray([-1.0, 1.0]), size=ambient_dim)
        self.ambient_dim = ambient_dim
        self._cache: dict[tuple[int, str], Tensor] = {}

    def matrix(self, target_dim: int, device: torch.device) -> Tensor:
        key = (target_dim, str(device))
        cached = self._cache.get(key)
        if cached is not None:
            return cached
        if target_dim not in SUBSPACE_DIMENSIONS:
            raise ValueError("invalid nested-subspace dimension")
        buckets = self.ranks % target_dim
        counts = np.bincount(buckets, minlength=target_dim).astype(np.float32)
        matrix = np.zeros((self.ambient_dim, target_dim), dtype=np.float32)
        indices = np.arange(self.ambient_dim)
        matrix[indices, buckets] = self.signs / np.sqrt(counts[buckets])
        tensor = torch.as_tensor(matrix, dtype=torch.float32, device=device)
        self._cache[key] = tensor
        return tensor


def matern_five_halves(left: Tensor, right: Tensor, lengthscale: float) -> Tensor:
    distance = torch.cdist(left / lengthscale, right / lengthscale)
    scaled = math.sqrt(5.0) * distance
    return (1.0 + scaled + scaled.square() / 3.0) * torch.exp(-scaled)


class MaternSubspaceGP:
    """Exact standardized-score Matérn-5/2 GP in the active BAxUS space."""

    def __init__(self, raw_x: Tensor, scores: np.ndarray, device: torch.device) -> None:
        self.device = device
        self.raw_mean = raw_x.mean(dim=0)
        raw_scale = raw_x.std(dim=0, unbiased=False)
        self.raw_scale = raw_scale.clamp_min(0.20)
        self.train_x = (raw_x - self.raw_mean) / self.raw_scale
        raw_y = torch.as_tensor(scores, dtype=torch.float32, device=device)
        self.score_mean = float(raw_y.mean())
        self.score_std = max(float(raw_y.std(unbiased=False)), 0.02)
        train_y = (raw_y - self.score_mean) / self.score_std
        self.train_y = train_y

        if len(raw_x) > 1:
            distances = torch.pdist(self.train_x)
            positive = distances[distances > 1.0e-6]
            base = float(positive.median()) if len(positive) else 1.0
        else:
            base = 1.0
        base = max(0.20, min(base, 8.0))
        candidate_scales = [base * factor for factor in (0.35, 0.60, 1.0, 1.70, 3.0)]
        identity = torch.eye(len(raw_x), dtype=torch.float32, device=device)
        noise_variance = 0.0016
        best: tuple[float, float, Tensor] | None = None
        for lengthscale in candidate_scales:
            covariance = matern_five_halves(
                self.train_x,
                self.train_x,
                lengthscale,
            ) + noise_variance * identity
            factor, info = torch.linalg.cholesky_ex(covariance + 1.0e-5 * identity)
            if int(info.max()) != 0:
                continue
            alpha = torch.cholesky_solve(train_y[:, None], factor).squeeze(-1)
            nll = 0.5 * (
                train_y.dot(alpha)
                + 2.0 * torch.log(torch.diagonal(factor)).sum()
                + len(raw_x) * math.log(2.0 * math.pi)
            )
            value = float(nll)
            if best is None or value < best[0]:
                best = (value, lengthscale, factor)
        if best is None:
            raise RuntimeError("Matérn GP factorization failed")
        self.lengthscale = float(best[1])
        self.cholesky = best[2]
        self.alpha = torch.cholesky_solve(
            train_y[:, None],
            self.cholesky,
        ).squeeze(-1)

    def normalize_x(self, raw_x: Tensor) -> Tensor:
        return (raw_x - self.raw_mean) / self.raw_scale

    @torch.no_grad()
    def predict(self, raw_x: Tensor) -> tuple[Tensor, Tensor]:
        if len(raw_x) == 0:
            empty = torch.empty(0, dtype=torch.float32, device=self.device)
            return empty, empty
        normalized = self.normalize_x(raw_x)
        means: list[Tensor] = []
        deviations: list[Tensor] = []
        for start in range(0, len(normalized), 2_048):
            batch = normalized[start : start + 2_048]
            cross = matern_five_halves(self.train_x, batch, self.lengthscale)
            mean = cross.T @ self.alpha
            solved = torch.linalg.solve_triangular(
                self.cholesky,
                cross,
                upper=False,
            )
            variance = 1.0 - solved.square().sum(dim=0)
            means.append(mean)
            deviations.append(variance.clamp_min(1.0e-7).sqrt())
        return torch.cat(means), torch.cat(deviations)

    @torch.no_grad()
    def make_thompson_draw(self, feature_count: int = 384) -> "ThompsonDraw":
        """Create one coherent decoupled random-feature posterior draw."""

        dimension = self.train_x.shape[1]
        # A Matérn-5/2 spectrum is a multivariate Student-t law with five
        # degrees of freedom.  The exact-kernel correction makes the draw
        # interpolate the standardized observations through this GP's factor.
        normal = torch.randn(
            feature_count,
            dimension,
            dtype=torch.float32,
            device=self.device,
        )
        chi_square = torch.randn(
            feature_count,
            5,
            dtype=torch.float32,
            device=self.device,
        ).square().sum(dim=1)
        frequencies = (
            normal
            * math.sqrt(5.0)
            / self.lengthscale
            / torch.sqrt(chi_square[:, None] / 5.0).clamp_min(0.15)
        )
        phases = 2.0 * math.pi * torch.rand(
            feature_count,
            dtype=torch.float32,
            device=self.device,
        )
        weights = torch.randn(
            feature_count,
            dtype=torch.float32,
            device=self.device,
        )
        scale = math.sqrt(2.0 / feature_count)
        train_features = scale * torch.cos(
            self.train_x @ frequencies.T + phases[None, :]
        )
        prior_train = train_features @ weights
        correction = torch.cholesky_solve(
            (self.train_y - prior_train)[:, None],
            self.cholesky,
        ).squeeze(-1)
        return ThompsonDraw(
            gp=self,
            frequencies=frequencies,
            phases=phases,
            weights=weights,
            correction=correction,
            feature_scale=scale,
        )


@dataclass
class ThompsonDraw:
    gp: MaternSubspaceGP
    frequencies: Tensor
    phases: Tensor
    weights: Tensor
    correction: Tensor
    feature_scale: float

    @torch.no_grad()
    def values(self, raw_x: Tensor) -> Tensor:
        normalized = self.gp.normalize_x(raw_x)
        output: list[Tensor] = []
        for start in range(0, len(normalized), 2_048):
            batch = normalized[start : start + 2_048]
            features = self.feature_scale * torch.cos(
                batch @ self.frequencies.T + self.phases[None, :]
            )
            prior = features @ self.weights
            cross = matern_five_halves(
                self.gp.train_x,
                batch,
                self.gp.lengthscale,
            )
            output.append(prior + cross.T @ self.correction)
        return torch.cat(output)


def percentile_ranks(values: np.ndarray) -> np.ndarray:
    if len(values) <= 1:
        return np.ones(len(values), dtype=np.float32)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float32)
    sorted_values = values[order]
    start = 0
    while start < len(values):
        stop = start + 1
        while stop < len(values) and np.isclose(
            sorted_values[stop],
            sorted_values[start],
            rtol=1.0e-7,
            atol=1.0e-8,
        ):
            stop += 1
        ranks[order[start:stop]] = 0.5 * (start + stop - 1)
        start = stop
    return ranks / float(len(values) - 1)


@dataclass
class Observation:
    smiles: str
    score: float
    latent: Tensor


@dataclass
class Proposal:
    smiles: str
    latent: Tensor
    thompson_value: float
    source: str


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
        self.embedding = NestedSignEmbedding(LATENT_DIM, seed)
        self.observations: list[Observation] = []
        self.seen: set[str] = set()
        self.blocked: set[str] = set()
        self.pending_latents: dict[str, Tensor] = {}
        self.dimension_index = 0
        self.radius = INITIAL_RADIUS
        self.failure_batches = 0
        self.batch_index = 0
        self.best_before_suggest = -float("inf")
        self.gp: MaternSubspaceGP | None = None

    @property
    def target_dim(self) -> int:
        return SUBSPACE_DIMENSIONS[self.dimension_index]

    def projection_matrix(self) -> Tensor:
        return self.embedding.matrix(self.target_dim, self.device)

    def latent_rows(self) -> Tensor:
        return torch.stack([row.latent for row in self.observations]).to(self.device)

    def score_rows(self) -> np.ndarray:
        return np.asarray([row.score for row in self.observations], dtype=np.float32)

    def initialize(self, initial_observations: Sequence[dict[str, object]]) -> None:
        smiles_rows: list[str] = []
        scores: list[float] = []
        for row in initial_observations:
            canonical = canonicalize(str(row["smiles"]))
            if canonical is None:
                raise ValueError("an initial molecule is invalid")
            smiles_rows.append(canonical)
            scores.append(float(row["score"]))
        if len(smiles_rows) != 10 or len(set(smiles_rows)) != 10:
            raise ValueError("the objective must start from ten unique molecules")
        latents, reused, optimized = self.inverter.invert(smiles_rows)
        for smiles, score, latent in zip(smiles_rows, scores, latents):
            if not self.inverter.reconstructs(smiles, latent):
                raise RuntimeError("initial inversion failed its round-trip check")
            self.observations.append(Observation(smiles, score, latent.detach().clone()))
            self.seen.add(smiles)
        self.refit_gp()
        diagnostic(
            "run: inversion "
            f"batch=initial total={len(smiles_rows)} reused={reused} "
            f"optimized={optimized} exact={len(smiles_rows)} fidelity=1.000000"
        )

    def refit_gp(self) -> None:
        raw_x = self.latent_rows() @ self.projection_matrix()
        scores = self.score_rows()
        self.gp = MaternSubspaceGP(raw_x, scores, self.device)
        diagnostic(
            "run: gp_fit "
            f"n={len(scores)} subspace_dim={self.target_dim} "
            f"radius={self.radius:.6f} lengthscale={self.gp.lengthscale:.6f} "
            f"score_mean={float(scores.mean()):.6f} "
            f"score_std={float(scores.std()):.6f}"
        )

    def update_trust_region(self, accepted_scores: Sequence[float]) -> None:
        if not accepted_scores:
            return
        previous = self.best_before_suggest
        current = max(float(max(accepted_scores)), float(self.score_rows().max()))
        improved = current > previous + 1.0e-12
        old_radius = self.radius
        old_dim = self.target_dim
        transition = "success_hold"
        if improved:
            self.failure_batches = 0
        else:
            self.failure_batches += 1
            transition = "failure_hold"
            if self.failure_batches >= FAILURES_TO_SHRINK:
                self.radius *= 0.5
                self.failure_batches = 0
                transition = "radius_halved"
                if self.radius < SPLIT_RADIUS:
                    if self.dimension_index + 1 < len(SUBSPACE_DIMENSIONS):
                        self.dimension_index += 1
                        self.radius = INITIAL_RADIUS
                        transition = "embedding_split"
                    else:
                        self.radius = SPLIT_RADIUS
                        transition = "full_dimension_radius_floor"
        diagnostic(
            "run: trust_transition "
            f"batch={self.batch_index} improved={str(improved).lower()} "
            f"action={transition} dim={old_dim}->{self.target_dim} "
            f"radius={old_radius:.6f}->{self.radius:.6f} "
            f"failure_batches={self.failure_batches}"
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
        latents: list[Tensor] = []
        reused = 0
        optimized = 0
        if smiles_rows:
            latents, reused, optimized = self.inverter.invert(smiles_rows, known)
            for smiles, score, latent in zip(smiles_rows, scores, latents):
                if not self.inverter.reconstructs(smiles, latent):
                    raise RuntimeError("accepted inversion failed its round-trip check")
                if smiles not in self.seen:
                    self.observations.append(
                        Observation(smiles, score, latent.detach().clone())
                    )
                    self.seen.add(smiles)
        for row in rejected:
            if not isinstance(row, dict):
                continue
            canonical = canonicalize(str(row.get("smiles", "")))
            if canonical is not None:
                self.blocked.add(canonical)
        self.update_trust_region(scores)
        self.pending_latents.clear()
        self.refit_gp()
        exact = len(smiles_rows)
        diagnostic(
            "run: inversion "
            f"batch={self.batch_index} total={exact} reused={reused} "
            f"optimized={optimized} exact={exact} fidelity=1.000000 "
            f"rejected={len(rejected)}"
        )

    def choose_anchors(self) -> tuple[list[int], np.ndarray]:
        if self.gp is None:
            raise RuntimeError("the subspace GP is not fitted")
        latent = self.latent_rows()
        raw_x = latent @ self.projection_matrix()
        probe_offsets = (
            2.0
            * torch.rand(
                len(latent),
                ANCHOR_PROBES,
                self.target_dim,
                dtype=torch.float32,
                device=self.device,
            )
            - 1.0
        ) * self.radius
        probes = raw_x[:, None, :] + probe_offsets
        means, deviations = self.gp.predict(probes.reshape(-1, self.target_dim))
        reachable = (means + 1.5 * deviations).reshape(len(latent), ANCHOR_PROBES)
        reachable = reachable.max(dim=1).values.detach().cpu().numpy()
        scores = self.score_rows()
        utility = 0.60 * percentile_ranks(scores) + 0.40 * percentile_ranks(reachable)
        incumbent = int(np.argmax(scores))
        chosen = [incumbent]
        normalized_latent = F.normalize(latent, dim=1)
        while len(chosen) < min(ANCHOR_COUNT, len(self.observations)):
            best_index = -1
            best_value = -float("inf")
            for index in range(len(self.observations)):
                if index in chosen:
                    continue
                similarity = float(
                    (normalized_latent[index] @ normalized_latent[chosen].T).max()
                )
                value = float(utility[index]) + 0.08 * (1.0 - similarity)
                if value > best_value:
                    best_value = value
                    best_index = index
            if best_index < 0:
                break
            chosen.append(best_index)
        diagnostic(
            "run: anchors "
            f"batch={self.batch_index} indices={chosen} "
            f"scores={[round(float(scores[i]), 6) for i in chosen]} "
            f"reachable={[round(float(reachable[i]), 6) for i in chosen]} "
            f"utilities={[round(float(utility[i]), 6) for i in chosen]}"
        )
        return chosen, reachable

    def decode_in_batches(self, latent: Tensor) -> list[str | None]:
        decoded: list[str | None] = []
        for start in range(0, len(latent), DECODE_BATCH_SIZE):
            decoded.extend(
                decode_latents(
                    self.model,
                    self.vocabulary,
                    latent[start : start + DECODE_BATCH_SIZE],
                    self.max_steps,
                )
            )
        return decoded

    def thompson_values(
        self,
        latent: Tensor,
        draw: ThompsonDraw,
    ) -> np.ndarray:
        raw_x = latent @ self.projection_matrix()
        return draw.values(raw_x).detach().cpu().numpy()

    def add_decoded_pool(
        self,
        pool: dict[str, Proposal],
        latent: Tensor,
        decoded: Sequence[str | None],
        values: np.ndarray,
        source: str,
    ) -> tuple[int, int]:
        valid = 0
        novel = 0
        excluded = self.seen | self.blocked
        for index, smiles in enumerate(decoded):
            if smiles is None:
                continue
            valid += 1
            if smiles in excluded:
                continue
            novel += 1
            value = float(values[index])
            current = pool.get(smiles)
            if current is None or value > current.thompson_value:
                pool[smiles] = Proposal(
                    smiles=smiles,
                    latent=latent[index].detach().clone(),
                    thompson_value=value,
                    source=source,
                )
        return valid, novel

    def individually_redecode(
        self,
        pool: dict[str, Proposal],
        selected: list[Proposal],
    ) -> list[Proposal]:
        used = self.seen | self.blocked | {row.smiles for row in selected}
        retained = list(selected)
        ordered = sorted(
            pool.values(),
            key=lambda row: (-row.thompson_value, row.smiles),
        )
        for proposal in ordered:
            if len(retained) >= 10:
                break
            exact_smiles = decode_latents(
                self.model,
                self.vocabulary,
                proposal.latent.reshape(1, -1),
                self.max_steps,
            )[0]
            if exact_smiles is None or exact_smiles in used:
                continue
            retained.append(
                Proposal(
                    smiles=exact_smiles,
                    latent=proposal.latent.detach().clone(),
                    thompson_value=proposal.thompson_value,
                    source=proposal.source,
                )
            )
            used.add(exact_smiles)
        return retained

    def expand_starved_scope(self, exact_local_yield: int) -> bool:
        """Persistently open and refit the next BAxUS scope after starvation."""

        if exact_local_yield >= 10:
            return False
        if self.dimension_index + 1 >= len(SUBSPACE_DIMENSIONS):
            diagnostic(
                "run: starvation_transition "
                f"batch={self.batch_index} exact_local_yield={exact_local_yield} "
                f"action=full_dimension_fill dim={self.target_dim}->{self.target_dim} "
                f"radius={self.radius:.6f}->{self.radius:.6f} persistent=true"
            )
            return False

        old_dim = self.target_dim
        old_radius = self.radius
        self.dimension_index += 1
        self.radius = INITIAL_RADIUS
        self.failure_batches = 0
        diagnostic(
            "run: starvation_transition "
            f"batch={self.batch_index} exact_local_yield={exact_local_yield} "
            f"action=embedding_split_refit_regenerate "
            f"dim={old_dim}->{self.target_dim} "
            f"radius={old_radius:.6f}->{self.radius:.6f} persistent=true"
        )
        self.refit_gp()
        return True

    def generate_local_scope(
        self,
    ) -> tuple[
        dict[str, Proposal],
        list[Proposal],
        ThompsonDraw,
        int,
        int,
    ]:
        """Decode one bounded local pool in the currently active BAxUS scope."""

        if self.gp is None:
            raise RuntimeError("the subspace GP is not fitted")
        thompson_draw = self.gp.make_thompson_draw()
        anchors, _ = self.choose_anchors()
        matrix = self.projection_matrix()
        per_anchor = SUBSPACE_DECODE_CAP // len(anchors)
        latent_parts: list[Tensor] = []
        for index in anchors:
            offsets = (
                2.0
                * torch.rand(
                    per_anchor,
                    self.target_dim,
                    dtype=torch.float32,
                    device=self.device,
                )
                - 1.0
            ) * self.radius
            anchor = self.observations[index].latent.to(self.device)
            latent_parts.append(anchor[None, :] + offsets @ matrix.T)
        subspace_latent = torch.cat(latent_parts, dim=0)
        if len(subspace_latent) != SUBSPACE_DECODE_CAP:
            raise RuntimeError("the subspace decode cap was not allocated exactly")
        decoded = self.decode_in_batches(subspace_latent)
        values = self.thompson_values(subspace_latent, thompson_draw)
        pool: dict[str, Proposal] = {}
        valid, novel = self.add_decoded_pool(
            pool,
            subspace_latent,
            decoded,
            values,
            "subspace",
        )
        # Single-latent decoding is the submission-time round-trip criterion.
        # Its exact yield, rather than the optimistic batched decoder count,
        # therefore controls whether this scope has enough local support.
        selected = self.individually_redecode(pool, [])
        diagnostic(
            "run: scope_generation "
            f"batch={self.batch_index} dim={self.target_dim} "
            f"radius={self.radius:.6f} attempts={SUBSPACE_DECODE_CAP} "
            f"valid={valid} novel={novel} canonical_unique={len(pool)} "
            f"exact_local_yield={len(selected)}"
        )
        return pool, selected, thompson_draw, valid, novel

    def suggest(self) -> list[str]:
        if self.gp is None:
            raise RuntimeError("the subspace GP is not fitted")
        self.batch_index += 1
        self.best_before_suggest = float(self.score_rows().max())
        scope_dimensions: list[int] = []
        total_subspace_valid = 0
        total_subspace_novel = 0
        starvation_expansions = 0
        while True:
            scope_dimensions.append(self.target_dim)
            pool, selected, thompson_draw, valid, novel = (
                self.generate_local_scope()
            )
            total_subspace_valid += valid
            total_subspace_novel += novel
            if not self.expand_starved_scope(len(selected)):
                break
            starvation_expansions += 1

        subspace_unique = len(pool)
        exact_local_yield = len(selected)
        unconditional_attempts = 0
        unconditional_valid = 0
        unconditional_novel = 0
        while len(selected) < 10 and unconditional_attempts < UNCONDITIONAL_DECODE_CAP:
            count = min(DECODE_BATCH_SIZE, UNCONDITIONAL_DECODE_CAP - unconditional_attempts)
            fresh = torch.randn(
                count,
                LATENT_DIM,
                dtype=torch.float32,
                device=self.device,
            )
            fresh_decoded = self.decode_in_batches(fresh)
            fresh_values = self.thompson_values(fresh, thompson_draw)
            batch_valid, batch_novel = self.add_decoded_pool(
                pool,
                fresh,
                fresh_decoded,
                fresh_values,
                "unconditional",
            )
            unconditional_attempts += count
            unconditional_valid += batch_valid
            unconditional_novel += batch_novel
            selected = self.individually_redecode(pool, [])
        if len(selected) != 10:
            raise RuntimeError(
                "bounded VAE generation could not produce ten unique molecules"
            )
        self.pending_latents = {
            row.smiles: row.latent.detach().clone() for row in selected
        }
        if not all(
            self.inverter.reconstructs(row.smiles, row.latent) for row in selected
        ):
            raise RuntimeError("a submitted latent failed exact round-trip reconstruction")
        selected_values = np.asarray(
            [row.thompson_value for row in selected],
            dtype=np.float32,
        )
        diagnostic(
            "run: generation_pool "
            f"batch={self.batch_index} "
            f"subspace_attempts={SUBSPACE_DECODE_CAP * len(scope_dimensions)} "
            f"subspace_valid={total_subspace_valid} "
            f"subspace_novel={total_subspace_novel} "
            f"subspace_unique={subspace_unique} "
            f"exact_local_yield={exact_local_yield} "
            f"scope_dimensions={scope_dimensions} "
            f"starvation_expansions={starvation_expansions} "
            f"total_unique={len(pool)} unconditional_attempts={unconditional_attempts} "
            f"unconditional_valid={unconditional_valid} "
            f"unconditional_novel={unconditional_novel} selected=10"
        )
        diagnostic(
            "run: gp_selection "
            f"batch={self.batch_index} dim={self.target_dim} "
            f"radius={self.radius:.6f} "
            f"ts_min={float(selected_values.min()):.6f} "
            f"ts_mean={float(selected_values.mean()):.6f} "
            f"ts_max={float(selected_values.max()):.6f} "
            f"sources={[row.source for row in selected]}"
        )
        return [row.smiles for row in selected]


def emit(payload: dict[str, object]) -> None:
    sys.stdout.write(json.dumps(payload, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def run_mode(args: argparse.Namespace) -> int:
    device = cuda_device(args.device)
    initialized = False
    optimizer: MolecularOptimizer | None = None
    for raw_line in sys.stdin:
        if not raw_line.strip():
            continue
        message = json.loads(raw_line)
        message_type = message.get("type")
        if message_type == "init":
            if initialized:
                raise ValueError("received more than one init message")
            if int(message.get("protocol_version", -1)) != 1:
                raise ValueError("unsupported protocol version")
            if message.get("device") != "cuda":
                raise ValueError("the objective did not expose the CUDA lease")
            seed = int(message["seed"])
            seed_everything(seed)
            model, vocabulary, max_steps = load_artifact(
                Path(args.artifact_dir),
                device,
            )
            optimizer = MolecularOptimizer(
                model,
                vocabulary,
                max_steps,
                device,
                seed,
            )
            initial = message.get("initial_observations")
            if not isinstance(initial, list):
                raise ValueError("init.initial_observations must be a list")
            optimizer.initialize(initial)
            initialized = True
            emit({"type": "suggest", "smiles": optimizer.suggest()})
        elif message_type == "observe":
            if optimizer is None:
                raise ValueError("received observe before init")
            optimizer.observe(message)
            if int(message.get("budget_remaining", 0)) > 0:
                emit({"type": "suggest", "smiles": optimizer.suggest()})
        elif message_type == "stop":
            if not initialized:
                raise ValueError("received stop before init")
            return 0
        else:
            raise ValueError("received an unknown protocol message")
    if initialized:
        raise RuntimeError("input ended before the evaluator sent stop")
    raise RuntimeError("input ended before init")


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


def main() -> int:
    args = build_parser().parse_args()
    if args.mode == "prepare":
        return prepare_mode(args)
    if args.mode == "run":
        return run_mode(args)
    raise ValueError("unknown CLI mode")


if __name__ == "__main__":
    raise SystemExit(main())
