#!/usr/bin/env python3
"""De novo molecular optimization with a SELFIES VQ-VAE and CMA-ME.

The implementation follows the selected research pair literally:

* ``prepare`` learns an eight-slot, 128-entry vector-quantized SELFIES
  autoencoder from the unlabeled corpus.  It also learns aggregate
  autoregressive code/token priors and the five interior corpus quantiles for
  MolLogP and FractionCSP3.  No molecule row is persisted in the artifact.
* Every objective starts from a clean 6 x 6 MAP-Elites archive populated only
  by its ten supplied scored observations.  Four diagonal CMA emitters are
  centered on scored archive members.
* A deterministic UCB scheduler assigns all ten positions of every proposal
  batch.  The assigned emitters perturb codebook embeddings, snap all eight
  slots back to the learned code lattice, and decode SELFIES de novo.
* Returned scores are converted to tie-aware ranks and combined with
  normalized archive-cell improvement.  The resulting utility is told only to
  the emitter which generated that molecule, closing a source-attributed
  ask/tell loop after every batch.
* Stalled or underfilled emitters are restarted a bounded number of times from
  the learned aggregate code prior.  A final aggregate SELFIES Markov-prior
  rescue is also learned in ``prepare``; it constructs new strings and never
  retrieves or ranks corpus rows.

Method references:
  https://arxiv.org/abs/1711.00937
  https://github.com/google-deepmind/sonnet/blob/v2/sonnet/src/nets/vqvae.py
  https://arxiv.org/abs/1912.02400
  https://github.com/icaros-usc/pyribs
"""
from __future__ import annotations

import argparse
import collections
import dataclasses
import json
import math
import os
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import selfies as sf
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, rdMolDescriptors


RDLogger.DisableLog("rdApp.*")

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3
SPECIAL_TOKENS = ("<pad>", "<bos>", "<eos>", "<unk>")

BATCH_SIZE = 10
N_CODE_SLOTS = 8
N_CODES = 128
MAX_SELFIES_TOKENS = 96
MAX_SEQUENCE = MAX_SELFIES_TOKENS + 1  # terminal EOS is part of the target
N_ARCHIVE_BINS = 6
N_EMITTERS = 4

TOKEN_DIM = 96
ENCODER_HIDDEN = 128
CODE_DIM = 32
DECODER_HIDDEN = 256
CONTEXT_DIM = 64

CUDA_CORPUS_ROWS = 180_000
CPU_CORPUS_ROWS = 12_000
DESCRIPTOR_ROWS = 50_000
CUDA_TRAIN_STEPS = 9_000
CPU_TRAIN_STEPS = 400
CUDA_TRAIN_BATCH = 256
CPU_TRAIN_BATCH = 32

MIN_HEAVY_ATOMS = 4
MAX_HEAVY_ATOMS = 64
MIN_DECODE_TOKENS = 4
DECODE_TOP_K = 16
MAX_CMA_PASSES = 7
TRIALS_PER_SLOT = 10
MAX_TOKEN_RESCUE = 4_000
UCB_EXPLORATION = 0.45


def log(message: str) -> None:
    sys.stderr.write(message + "\n")
    sys.stderr.flush()


def jlog(payload: Dict[str, Any]) -> None:
    sys.stderr.write(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")
    sys.stderr.flush()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch, "use_deterministic_algorithms"):
        try:
            torch.use_deterministic_algorithms(False)
        except Exception:
            pass


def resolve_device(requested: str) -> torch.device:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but logical cuda:0 is unavailable")
        return torch.device("cuda:0")
    return torch.device("cpu")


def canonicalize(smiles: str) -> Optional[str]:
    try:
        molecule = Chem.MolFromSmiles(str(smiles))
        if molecule is None:
            return None
        if len(Chem.GetMolFrags(molecule)) != 1:
            return None
        Chem.SanitizeMol(molecule)
        return Chem.MolToSmiles(
            molecule, canonical=True, isomericSmiles=True
        )
    except Exception:
        return None


def proposal_canonical(smiles: str) -> Optional[str]:
    canonical = canonicalize(smiles)
    if canonical is None:
        return None
    molecule = Chem.MolFromSmiles(canonical)
    if molecule is None:
        return None
    heavy = molecule.GetNumHeavyAtoms()
    if heavy < MIN_HEAVY_ATOMS or heavy > MAX_HEAVY_ATOMS:
        return None
    if any(atom.GetNumRadicalElectrons() for atom in molecule.GetAtoms()):
        return None
    if abs(sum(atom.GetFormalCharge() for atom in molecule.GetAtoms())) > 2:
        return None
    return canonical


def behavior_descriptors(smiles: str) -> Optional[Tuple[float, float]]:
    try:
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            return None
        return (
            float(Crippen.MolLogP(molecule)),
            float(rdMolDescriptors.CalcFractionCSP3(molecule)),
        )
    except Exception:
        return None


def smiles_to_selfies_tokens(smiles: str) -> Optional[List[str]]:
    try:
        encoded = sf.encoder(smiles)
        tokens = list(sf.split_selfies(encoded))
    except Exception:
        return None
    if not tokens or len(tokens) > MAX_SELFIES_TOKENS:
        return None
    return tokens


def reservoir_corpus(path: str, limit: int, seed: int) -> List[str]:
    """Take an order-independent deterministic reservoir without retaining a pool."""
    rng = random.Random(seed)
    rows: List[str] = []
    seen = 0
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            smiles = line.strip()
            if not smiles or "." in smiles:
                continue
            seen += 1
            if len(rows) < limit:
                rows.append(smiles)
            else:
                position = rng.randrange(seen)
                if position < limit:
                    rows[position] = smiles
    rng.shuffle(rows)
    return rows


def strictly_increasing_quantiles(values: Sequence[float]) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    if array.size == 0:
        raise RuntimeError("descriptor preparation produced no finite values")
    edges = np.quantile(array, np.arange(1, N_ARCHIVE_BINS) / N_ARCHIVE_BINS)
    scale = max(1.0, float(np.max(array) - np.min(array)))
    gap = 1e-7 * scale
    for index in range(1, len(edges)):
        if edges[index] <= edges[index - 1]:
            edges[index] = edges[index - 1] + gap
    return edges.astype(np.float32)


def make_vocab(sample: Sequence[str]) -> List[str]:
    alphabet = set(sf.get_semantic_robust_alphabet())
    alphabet.discard("[nop]")
    for smiles in sample[: min(25_000, len(sample))]:
        tokens = smiles_to_selfies_tokens(smiles)
        if tokens:
            alphabet.update(tokens)
    return list(SPECIAL_TOKENS) + sorted(alphabet)


def normalize_transition_rows(counts: np.ndarray, allowed: np.ndarray) -> np.ndarray:
    result = np.zeros_like(counts, dtype=np.float64)
    result[:, allowed] = counts[:, allowed] + 0.05
    totals = result.sum(axis=1, keepdims=True)
    result /= np.maximum(totals, 1e-12)
    return result.astype(np.float32)


def build_unlabeled_dataset(
    rows: Sequence[str], vocab: Sequence[str]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    token_to_id = {token: index for index, token in enumerate(vocab)}
    encoded_rows: List[np.ndarray] = []
    transition_counts = np.zeros((len(vocab), len(vocab)), dtype=np.float64)
    logp_values: List[float] = []
    csp3_values: List[float] = []

    for smiles in rows:
        tokens = smiles_to_selfies_tokens(smiles)
        if tokens is None:
            continue
        ids = [token_to_id.get(token, UNK_ID) for token in tokens]
        if any(value == UNK_ID for value in ids):
            continue
        target = np.zeros(MAX_SEQUENCE, dtype=np.uint16)
        sequence = ids + [EOS_ID]
        target[: len(sequence)] = np.asarray(sequence, dtype=np.uint16)
        encoded_rows.append(target)

        previous = BOS_ID
        for value in sequence:
            transition_counts[previous, value] += 1.0
            previous = value

        if len(logp_values) < DESCRIPTOR_ROWS:
            descriptor = behavior_descriptors(smiles)
            if descriptor is not None and all(math.isfinite(x) for x in descriptor):
                logp_values.append(descriptor[0])
                csp3_values.append(descriptor[1])

    if len(encoded_rows) < 32:
        raise RuntimeError("unlabeled corpus produced too few encodable SELFIES")
    data = np.stack(encoded_rows, axis=0)
    allowed = np.asarray([EOS_ID] + list(range(len(SPECIAL_TOKENS), len(vocab))))
    token_prior = normalize_transition_rows(transition_counts, allowed)
    return (
        data,
        token_prior,
        strictly_increasing_quantiles(logp_values),
        strictly_increasing_quantiles(csp3_values),
    )


class SequenceVQVAE(nn.Module):
    """Eight-slot vector-quantized sequence autoencoder."""

    def __init__(
        self,
        vocab_size: int,
        token_dim: int = TOKEN_DIM,
        encoder_hidden: int = ENCODER_HIDDEN,
        code_dim: int = CODE_DIM,
        decoder_hidden: int = DECODER_HIDDEN,
        context_dim: int = CONTEXT_DIM,
        code_slots: int = N_CODE_SLOTS,
        n_codes: int = N_CODES,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.code_slots = int(code_slots)
        self.n_codes = int(n_codes)
        self.code_dim = int(code_dim)
        self.decoder_hidden = int(decoder_hidden)
        self.embedding = nn.Embedding(vocab_size, token_dim, padding_idx=PAD_ID)
        self.encoder = nn.GRU(
            token_dim,
            encoder_hidden,
            batch_first=True,
            bidirectional=True,
        )
        self.encoder_projection = nn.Sequential(
            nn.LayerNorm(2 * encoder_hidden),
            nn.Linear(2 * encoder_hidden, code_dim),
        )
        self.codebook = nn.Parameter(torch.empty(n_codes, code_dim))
        nn.init.normal_(self.codebook, std=0.35)
        flattened = code_slots * code_dim
        self.context_projection = nn.Sequential(
            nn.Linear(flattened, context_dim),
            nn.Tanh(),
        )
        self.hidden_projection = nn.Sequential(
            nn.Linear(flattened, decoder_hidden),
            nn.Tanh(),
        )
        self.decoder = nn.GRU(
            token_dim + context_dim,
            decoder_hidden,
            batch_first=True,
        )
        self.output = nn.Linear(decoder_hidden, vocab_size)

    def encode_continuous(
        self, target: torch.Tensor, lengths: torch.Tensor
    ) -> torch.Tensor:
        embedded = self.embedding(target)
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded,
            lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_output, _ = self.encoder(packed)
        output, _ = nn.utils.rnn.pad_packed_sequence(
            packed_output, batch_first=True, total_length=target.shape[1]
        )
        positions = torch.arange(target.shape[1], device=target.device)[None, :]
        slot_index = torch.div(
            positions * self.code_slots,
            lengths[:, None].clamp_min(1),
            rounding_mode="floor",
        ).clamp_max(self.code_slots - 1)
        valid = positions < lengths[:, None]
        assignment = F.one_hot(slot_index, self.code_slots).to(output.dtype)
        assignment = assignment * valid[:, :, None].to(output.dtype)
        pooled = torch.einsum("bls,blh->bsh", assignment, output)
        counts = assignment.sum(dim=1).clamp_min(1.0)[:, :, None]
        return self.encoder_projection(pooled / counts)

    def quantize(
        self, continuous: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        flat = continuous.reshape(-1, self.code_dim).float()
        codebook = self.codebook.float()
        distances = (
            flat.square().sum(dim=1, keepdim=True)
            - 2.0 * flat @ codebook.t()
            + codebook.square().sum(dim=1)[None, :]
        )
        indices = distances.argmin(dim=1).reshape(
            continuous.shape[0], self.code_slots
        )
        quantized = F.embedding(indices, self.codebook)
        return quantized, indices

    def decode_teacher(
        self, latent: torch.Tensor, decoder_input: torch.Tensor
    ) -> torch.Tensor:
        flattened = latent.reshape(latent.shape[0], -1)
        context = self.context_projection(flattened)
        hidden = self.hidden_projection(flattened)[None, :, :]
        token_embedding = self.embedding(decoder_input)
        repeated_context = context[:, None, :].expand(
            -1, decoder_input.shape[1], -1
        )
        output, _ = self.decoder(
            torch.cat((token_embedding, repeated_context), dim=-1), hidden
        )
        return self.output(output)

    def forward(
        self, target: torch.Tensor, lengths: torch.Tensor, use_quantizer: bool
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        continuous = self.encode_continuous(target, lengths)
        quantized, indices = self.quantize(continuous)
        if use_quantizer:
            latent = continuous + (quantized - continuous).detach()
            codebook_loss = F.mse_loss(quantized, continuous.detach())
            commitment_loss = F.mse_loss(continuous, quantized.detach())
            vq_loss = codebook_loss + 0.25 * commitment_loss
        else:
            latent = continuous
            vq_loss = continuous.new_zeros(())
        decoder_input = torch.full_like(target, PAD_ID)
        decoder_input[:, 0] = BOS_ID
        decoder_input[:, 1:] = target[:, :-1]
        logits = self.decode_teacher(latent, decoder_input)
        return logits, vq_loss, indices

    @torch.inference_mode()
    def encode_indices(
        self, target: torch.Tensor, lengths: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        continuous = self.encode_continuous(target, lengths)
        quantized, indices = self.quantize(continuous)
        return quantized, indices

    @torch.inference_mode()
    def sample_from_codes(
        self,
        codes: torch.Tensor,
        generator: torch.Generator,
        temperature: float = 0.9,
        top_k: int = DECODE_TOP_K,
        max_tokens: int = MAX_SELFIES_TOKENS,
    ) -> List[List[int]]:
        latent = F.embedding(codes, self.codebook)
        flattened = latent.reshape(latent.shape[0], -1)
        context = self.context_projection(flattened)
        hidden = self.hidden_projection(flattened)[None, :, :]
        current = torch.full(
            (codes.shape[0],), BOS_ID, dtype=torch.long, device=codes.device
        )
        finished = torch.zeros(codes.shape[0], dtype=torch.bool, device=codes.device)
        rows: List[List[int]] = [[] for _ in range(codes.shape[0])]
        for position in range(max_tokens):
            token = self.embedding(current)[:, None, :]
            decoder_input = torch.cat((token, context[:, None, :]), dim=-1)
            output, hidden = self.decoder(decoder_input, hidden)
            logits = self.output(output[:, 0, :]).float()
            logits[:, PAD_ID] = -torch.inf
            logits[:, BOS_ID] = -torch.inf
            logits[:, UNK_ID] = -torch.inf
            if position < MIN_DECODE_TOKENS:
                logits[:, EOS_ID] = -torch.inf
            logits = logits / max(0.2, float(temperature))
            if 0 < top_k < logits.shape[1]:
                threshold = torch.topk(logits, top_k, dim=1).values[:, -1, None]
                logits = torch.where(
                    logits >= threshold, logits, torch.full_like(logits, -torch.inf)
                )
            probabilities = torch.softmax(logits, dim=1)
            sampled = torch.multinomial(
                probabilities, 1, generator=generator
            )[:, 0]
            sampled = torch.where(finished, torch.full_like(sampled, EOS_ID), sampled)
            for row_index, value in enumerate(sampled.detach().cpu().tolist()):
                if not finished[row_index] and value != EOS_ID:
                    rows[row_index].append(int(value))
            finished = finished | (sampled == EOS_ID)
            current = sampled
            if bool(finished.all()):
                break
        return rows


def initialize_codebook(
    model: SequenceVQVAE, target: torch.Tensor, lengths: torch.Tensor
) -> None:
    with torch.no_grad():
        values = model.encode_continuous(target, lengths).reshape(-1, model.code_dim)
        if values.shape[0] < model.n_codes:
            repeats = math.ceil(model.n_codes / max(1, values.shape[0]))
            values = values.repeat(repeats, 1)
        positions = torch.linspace(
            0, values.shape[0] - 1, model.n_codes, device=values.device
        ).long()
        model.codebook.copy_(values[positions].to(model.codebook.dtype))


def learn_code_prior(
    model: SequenceVQVAE,
    data: torch.Tensor,
    device: torch.device,
    limit: int = 100_000,
) -> np.ndarray:
    counts = np.full(
        (N_CODE_SLOTS, N_CODES + 1, N_CODES), 0.05, dtype=np.float64
    )
    count = min(limit, data.shape[0])
    model.eval()
    for start in range(0, count, 1024):
        target = data[start : min(count, start + 1024)].long().to(device)
        lengths = (target != PAD_ID).sum(dim=1).clamp_min(1)
        _, indices = model.encode_indices(target, lengths)
        array = indices.detach().cpu().numpy()
        for slot in range(N_CODE_SLOTS):
            previous = (
                np.full(array.shape[0], N_CODES, dtype=np.int64)
                if slot == 0
                else array[:, slot - 1]
            )
            np.add.at(counts[slot], (previous, array[:, slot]), 1.0)
    counts /= counts.sum(axis=2, keepdims=True)
    return counts.astype(np.float32)


def run_prepare(args: argparse.Namespace) -> int:
    started = time.monotonic()
    seed_everything(int(args.seed))
    device = resolve_device(args.device)
    artifact = Path(args.artifact_dir)
    artifact.mkdir(parents=True, exist_ok=True)
    cores = max(1, min(6, int(os.environ.get("HACO_CPU_CORES", "6"))))
    torch.set_num_threads(cores)

    row_limit = CUDA_CORPUS_ROWS if device.type == "cuda" else CPU_CORPUS_ROWS
    rows = reservoir_corpus(args.corpus, row_limit, int(args.seed) + 17)
    vocab = make_vocab(rows)
    data_np, token_prior, logp_edges, csp3_edges = build_unlabeled_dataset(
        rows, vocab
    )
    del rows
    # PyTorch does not implement advanced indexing for uint16 CPU tensors.
    # Keep the reusable training matrix as long integers; at the configured
    # corpus size this remains well inside the 16 GB host-memory profile.
    data = torch.from_numpy(data_np.astype(np.int64, copy=False))
    log(
        "prepare: device=%s rows=%d vocab=%d archive=6x6"
        % (device, data.shape[0], len(vocab))
    )

    model = SequenceVQVAE(len(vocab)).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=5e-4, betas=(0.9, 0.98), weight_decay=1e-4
    )
    max_steps = CUDA_TRAIN_STEPS if device.type == "cuda" else CPU_TRAIN_STEPS
    batch_size = CUDA_TRAIN_BATCH if device.type == "cuda" else CPU_TRAIN_BATCH
    warmup = min(300, max(40, max_steps // 8))
    deadline = started + (3_180.0 if device.type == "cuda" else 1_200.0)
    generator = torch.Generator().manual_seed(int(args.seed) + 29)
    usage = torch.zeros(N_CODES, dtype=torch.long)
    running_reconstruction = 0.0
    running_vq = 0.0
    completed = 0
    model.train()

    while completed < max_steps:
        if completed % 25 == 0 and time.monotonic() >= deadline:
            break
        indices = torch.randint(
            0, data.shape[0], (batch_size,), generator=generator
        )
        target = data[indices].long().to(device)
        lengths = (target != PAD_ID).sum(dim=1).clamp_min(1)
        if completed == warmup:
            initialize_codebook(model, target, lengths)
        quantized = completed >= warmup
        progress = completed / max(1, max_steps)
        learning_rate = 5e-4 * (
            0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * progress))
        )
        if completed < 200:
            learning_rate *= (completed + 1) / 200.0
        for group in optimizer.param_groups:
            group["lr"] = learning_rate

        # Keep recurrent kernels in FP32.  The model is small for an A40, and
        # avoiding autocast-specific cuDNN RNN modes makes preparation robust.
        logits, vq_loss, code_indices = model(target, lengths, quantized)
        reconstruction = F.cross_entropy(
            logits.float().transpose(1, 2), target, ignore_index=PAD_ID
        )
        loss = reconstruction + vq_loss.float()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if quantized:
            usage += torch.bincount(
                code_indices.detach().cpu().reshape(-1), minlength=N_CODES
            )
        completed += 1
        running_reconstruction += float(reconstruction.detach())
        running_vq += float(vq_loss.detach())

        if quantized and completed % 500 == 0:
            dead = torch.nonzero(usage < 2, as_tuple=False).reshape(-1)
            if dead.numel():
                with torch.no_grad():
                    continuous = model.encode_continuous(target, lengths).reshape(
                        -1, CODE_DIM
                    )
                    chosen = torch.arange(dead.numel(), device=device) % continuous.shape[0]
                    model.codebook[dead.to(device)] = continuous[chosen]
            usage.zero_()
        if completed % 250 == 0:
            log(
                "prepare: step=%d reconstruction=%.4f vq=%.4f elapsed=%.1f"
                % (
                    completed,
                    running_reconstruction / 250.0,
                    running_vq / 250.0,
                    time.monotonic() - started,
                )
            )
            running_reconstruction = 0.0
            running_vq = 0.0

    if completed <= warmup:
        sample = data[: min(batch_size, data.shape[0])].long().to(device)
        initialize_codebook(model, sample, (sample != PAD_ID).sum(dim=1).clamp_min(1))

    model.eval()
    code_prior = learn_code_prior(model, data, device)
    state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    torch.save(state, artifact / "vqvae.pt")
    np.savez_compressed(
        artifact / "priors.npz",
        code_prior=code_prior,
        token_prior=token_prior,
        logp_edges=logp_edges,
        csp3_edges=csp3_edges,
    )
    with (artifact / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "schema_version": 1,
                "vocab": vocab,
                "code_slots": N_CODE_SLOTS,
                "n_codes": N_CODES,
                "code_dim": CODE_DIM,
                "archive_bins": N_ARCHIVE_BINS,
                "train_rows": int(data.shape[0]),
                "train_steps": int(completed),
                "seed": int(args.seed),
            },
            handle,
            sort_keys=True,
        )
    log(
        "prepare: wrote aggregate artifact rows=%d steps=%d elapsed=%.1f"
        % (data.shape[0], completed, time.monotonic() - started)
    )
    return 0


@dataclasses.dataclass
class Observation:
    smiles: str
    score: float
    vector: np.ndarray
    codes: np.ndarray
    cell: Tuple[int, int]


@dataclasses.dataclass
class ArchiveEntry:
    smiles: str
    score: float
    vector: np.ndarray
    codes: np.ndarray
    cell: Tuple[int, int]


@dataclasses.dataclass
class ProposalRecord:
    emitter: int
    vector: np.ndarray
    codes: np.ndarray
    source: str


class DescriptorArchive:
    def __init__(self, logp_edges: np.ndarray, csp3_edges: np.ndarray) -> None:
        self.logp_edges = np.asarray(logp_edges, dtype=np.float64)
        self.csp3_edges = np.asarray(csp3_edges, dtype=np.float64)
        self.grid: Dict[Tuple[int, int], ArchiveEntry] = {}

    def locate(self, smiles: str) -> Optional[Tuple[int, int]]:
        descriptor = behavior_descriptors(smiles)
        if descriptor is None:
            return None
        return (
            int(np.clip(np.searchsorted(self.logp_edges, descriptor[0]), 0, 5)),
            int(np.clip(np.searchsorted(self.csp3_edges, descriptor[1]), 0, 5)),
        )

    def insert(
        self,
        smiles: str,
        score: float,
        vector: np.ndarray,
        codes: np.ndarray,
        score_span: float,
    ) -> Tuple[Tuple[int, int], float, bool]:
        cell = self.locate(smiles)
        if cell is None:
            cell = (0, 0)
        previous = self.grid.get(cell)
        inserted = previous is None or score > previous.score
        if previous is None:
            improvement = 1.0
        elif score > previous.score:
            improvement = min(1.0, (score - previous.score) / max(0.05, score_span))
        else:
            improvement = 0.0
        if inserted:
            self.grid[cell] = ArchiveEntry(
                smiles, float(score), vector.copy(), codes.copy(), cell
            )
        return cell, float(improvement), inserted

    def entries(self) -> List[ArchiveEntry]:
        return list(self.grid.values())


class DiagonalCMAEmitter:
    def __init__(
        self,
        identifier: int,
        mean: np.ndarray,
        base_variance: np.ndarray,
        anchor_cell: Tuple[int, int],
    ) -> None:
        self.identifier = int(identifier)
        self.mean = np.asarray(mean, dtype=np.float64).copy()
        self.base_variance = np.asarray(base_variance, dtype=np.float64).copy()
        self.variance = self.base_variance.copy()
        self.path = np.zeros_like(self.mean)
        self.sigma = 1.15
        self.anchor_cell = anchor_cell
        self.pulls = 0
        self.reward_sum = 0.0
        self.archive_wins = 0
        self.stale_batches = 0
        self.restarts = 0

    @property
    def mean_reward(self) -> float:
        return self.reward_sum / max(1, self.pulls)

    def ask(
        self, count: int, rng: np.random.Generator, exploration: float = 1.0
    ) -> np.ndarray:
        noise = np.clip(rng.normal(size=(count, self.mean.size)), -3.5, 3.5)
        scale = self.sigma * float(exploration) * np.sqrt(self.variance)[None, :]
        return self.mean[None, :] + noise * scale

    def tell(
        self,
        vectors: Sequence[np.ndarray],
        rewards: Sequence[float],
        archive_wins: int,
        winning_cells: Sequence[Tuple[int, int]],
    ) -> None:
        if len(vectors) == 0:
            return
        array = np.asarray(vectors, dtype=np.float64)
        reward = np.asarray(rewards, dtype=np.float64)
        order = np.argsort(-reward)
        selected = order[: max(1, math.ceil(len(order) / 2))]
        raw_weights = np.log(len(selected) + 0.5) - np.log(
            np.arange(1, len(selected) + 1)
        )
        raw_weights = np.maximum(raw_weights, 0.05)
        weights = raw_weights / raw_weights.sum()
        old_mean = self.mean.copy()
        target = np.sum(array[selected] * weights[:, None], axis=0)
        mean_step = target - old_mean
        self.mean = old_mean + 0.45 * mean_step

        normalized = mean_step / (
            self.sigma * np.sqrt(self.variance) + 1e-8
        )
        self.path = 0.7 * self.path + math.sqrt(0.3 * 1.7) * normalized
        deviations = (array[selected] - old_mean[None, :]) / max(self.sigma, 1e-6)
        empirical = np.sum(weights[:, None] * np.square(deviations), axis=0)
        self.variance = np.clip(
            0.82 * self.variance + 0.18 * empirical,
            0.04 * self.base_variance,
            9.0 * self.base_variance,
        )
        previous_mean_reward = self.mean_reward
        batch_reward = float(reward.mean())
        success = 1.0 if batch_reward > previous_mean_reward else 0.0
        self.sigma = float(
            np.clip(self.sigma * math.exp(0.14 * (success - 0.24)), 0.35, 2.8)
        )
        self.pulls += len(reward)
        self.reward_sum += float(reward.sum())
        self.archive_wins += int(archive_wins)
        if archive_wins:
            self.stale_batches = 0
            if winning_cells:
                self.anchor_cell = winning_cells[0]
        else:
            self.stale_batches += 1

    def restart(
        self,
        mean: np.ndarray,
        anchor_cell: Tuple[int, int],
        prior: bool,
    ) -> None:
        self.mean = np.asarray(mean, dtype=np.float64).copy()
        self.variance = self.base_variance.copy()
        self.path.fill(0.0)
        self.sigma = 1.35 if prior else 1.05
        self.anchor_cell = anchor_cell
        # A restart changes the arm's proposal distribution, so stale reward
        # evidence must not suppress the scheduler's mandatory re-evaluation.
        self.pulls = 0
        self.reward_sum = 0.0
        self.archive_wins = 0
        self.stale_batches = 0
        self.restarts += 1


class UCBScheduler:
    def __init__(self, emitters: Sequence[DiagonalCMAEmitter]) -> None:
        self.emitters = list(emitters)

    def allocate(self, count: int) -> Tuple[List[int], List[float]]:
        provisional = [0] * len(self.emitters)
        allocation: List[int] = []
        initial_indices: List[float] = []
        total = sum(emitter.pulls for emitter in self.emitters)
        for position in range(count):
            values: List[float] = []
            for index, emitter in enumerate(self.emitters):
                effective = emitter.pulls + provisional[index]
                if effective == 0:
                    value = 1_000_000.0 - index
                else:
                    value = emitter.mean_reward + UCB_EXPLORATION * math.sqrt(
                        math.log(total + position + 2.0) / effective
                    )
                    value += 0.015 / (1.0 + provisional[index])
                values.append(value)
            if position == 0:
                initial_indices = values.copy()
            chosen = max(range(len(values)), key=lambda idx: (values[idx], -idx))
            provisional[chosen] += 1
            allocation.append(chosen)
        return allocation, initial_indices


def midrank_quantiles(scores: Sequence[float]) -> Dict[float, float]:
    counts = collections.Counter(float(value) for value in scores)
    result: Dict[float, float] = {}
    below = 0
    total = max(1, len(scores))
    for score in sorted(counts):
        result[score] = (below + 0.5 * counts[score]) / total
        below += counts[score]
    return result


class MolecularOptimizer:
    def __init__(self, artifact_dir: str, device_name: str, seed: int) -> None:
        self.started = time.monotonic()
        self.device = resolve_device(device_name)
        seed_everything(seed)
        self.seed = int(seed)
        self.rng = np.random.default_rng(seed + 101)
        self.py_rng = random.Random(seed + 103)
        generator_device = "cuda" if self.device.type == "cuda" else "cpu"
        self.torch_generator = torch.Generator(device=generator_device)
        self.torch_generator.manual_seed(seed + 107)

        artifact = Path(artifact_dir)
        with (artifact / "config.json").open("r", encoding="utf-8") as handle:
            self.config = json.load(handle)
        self.vocab = list(self.config["vocab"])
        self.token_to_id = {token: index for index, token in enumerate(self.vocab)}
        self.model = SequenceVQVAE(len(self.vocab))
        try:
            state = torch.load(
                artifact / "vqvae.pt", map_location="cpu", weights_only=True
            )
        except TypeError:  # compatibility with older torch builds
            state = torch.load(artifact / "vqvae.pt", map_location="cpu")
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()
        priors = np.load(artifact / "priors.npz", allow_pickle=False)
        self.code_prior = np.asarray(priors["code_prior"], dtype=np.float64)
        self.token_prior = np.asarray(priors["token_prior"], dtype=np.float64)
        self.archive = DescriptorArchive(
            np.asarray(priors["logp_edges"]), np.asarray(priors["csp3_edges"])
        )
        self.codebook = self.model.codebook.detach().cpu().numpy().astype(np.float64)
        code_variance = np.var(self.codebook, axis=0) + 2e-3
        self.base_variance = np.tile(code_variance, N_CODE_SLOTS)

        self.observations: List[Observation] = []
        self.by_smiles: Dict[str, Observation] = {}
        self.seen: set[str] = set()
        self.pending: Dict[str, ProposalRecord] = {}
        self.emitters: List[DiagonalCMAEmitter] = []
        self.scheduler: Optional[UCBScheduler] = None
        self.round_index = 0
        self.cumulative = collections.Counter()

    def encode_token_rows(
        self, smiles_values: Sequence[str]
    ) -> Tuple[List[Optional[np.ndarray]], List[Optional[np.ndarray]]]:
        rows: List[np.ndarray] = []
        row_positions: List[int] = []
        vectors: List[Optional[np.ndarray]] = [None] * len(smiles_values)
        codes_out: List[Optional[np.ndarray]] = [None] * len(smiles_values)
        for index, smiles in enumerate(smiles_values):
            tokens = smiles_to_selfies_tokens(smiles)
            if tokens is None:
                continue
            ids = [self.token_to_id.get(token, UNK_ID) for token in tokens]
            target = np.zeros(MAX_SEQUENCE, dtype=np.int64)
            sequence = ids[:MAX_SELFIES_TOKENS] + [EOS_ID]
            target[: len(sequence)] = sequence
            rows.append(target)
            row_positions.append(index)
        if not rows:
            return vectors, codes_out
        target_t = torch.from_numpy(np.stack(rows)).long().to(self.device)
        lengths = (target_t != PAD_ID).sum(dim=1).clamp_min(1)
        with torch.inference_mode():
            quantized, codes = self.model.encode_indices(target_t, lengths)
        flat = quantized.detach().cpu().numpy().reshape(len(rows), -1)
        code_array = codes.detach().cpu().numpy()
        for source, destination in enumerate(row_positions):
            vectors[destination] = flat[source].astype(np.float64)
            codes_out[destination] = code_array[source].astype(np.int64)
        return vectors, codes_out

    def sample_prior_codes(self, count: int) -> np.ndarray:
        result = np.zeros((count, N_CODE_SLOTS), dtype=np.int64)
        for row in range(count):
            previous = N_CODES
            for slot in range(N_CODE_SLOTS):
                probabilities = self.code_prior[slot, previous]
                result[row, slot] = int(
                    self.rng.choice(N_CODES, p=probabilities / probabilities.sum())
                )
                previous = int(result[row, slot])
        return result

    def vectors_for_codes(self, codes: np.ndarray) -> np.ndarray:
        return self.codebook[np.asarray(codes, dtype=np.int64)].reshape(
            len(codes), -1
        )

    def snap_vectors(self, vectors: np.ndarray) -> np.ndarray:
        shaped = np.asarray(vectors, dtype=np.float64).reshape(
            -1, N_CODE_SLOTS, CODE_DIM
        )
        distances = (
            np.square(shaped[:, :, None, :]).sum(axis=3)
            - 2.0 * np.einsum("nsd,kd->nsk", shaped, self.codebook)
            + np.square(self.codebook).sum(axis=1)[None, None, :]
        )
        return distances.argmin(axis=2).astype(np.int64)

    def decode_codes(
        self, codes: np.ndarray, temperature: float
    ) -> List[Optional[str]]:
        tensor = torch.from_numpy(np.asarray(codes, dtype=np.int64)).to(self.device)
        token_rows = self.model.sample_from_codes(
            tensor,
            self.torch_generator,
            temperature=temperature,
            top_k=DECODE_TOP_K,
        )
        decoded: List[Optional[str]] = []
        for ids in token_rows:
            try:
                text = "".join(
                    self.vocab[value]
                    for value in ids
                    if len(SPECIAL_TOKENS) <= value < len(self.vocab)
                )
                smiles = sf.decoder(text)
            except Exception:
                smiles = ""
            decoded.append(proposal_canonical(smiles))
        return decoded

    def sample_token_prior_smiles(self) -> Optional[str]:
        previous = BOS_ID
        ids: List[int] = []
        for position in range(MAX_SELFIES_TOKENS):
            probabilities = self.token_prior[previous].copy()
            probabilities[PAD_ID] = 0.0
            probabilities[BOS_ID] = 0.0
            probabilities[UNK_ID] = 0.0
            if position < MIN_DECODE_TOKENS:
                probabilities[EOS_ID] = 0.0
            total = probabilities.sum()
            if total <= 0:
                return None
            value = int(self.rng.choice(len(self.vocab), p=probabilities / total))
            if value == EOS_ID:
                break
            ids.append(value)
            previous = value
        try:
            text = "".join(self.vocab[value] for value in ids)
            return proposal_canonical(sf.decoder(text))
        except Exception:
            return None

    def add_initial_observations(self, rows: Sequence[Dict[str, Any]]) -> None:
        canonical_rows: List[Tuple[str, float]] = []
        for row in rows:
            canonical = canonicalize(str(row.get("smiles", "")))
            if canonical is not None:
                canonical_rows.append((canonical, float(row["score"])))
        vectors, codes = self.encode_token_rows([row[0] for row in canonical_rows])
        for index, (smiles, score) in enumerate(canonical_rows):
            vector = vectors[index]
            code = codes[index]
            if vector is None or code is None:
                prior_code = self.sample_prior_codes(1)[0]
                vector = self.vectors_for_codes(prior_code[None, :])[0]
                code = prior_code
            span = max(
                0.05,
                max((item.score for item in self.observations), default=score)
                - min((item.score for item in self.observations), default=score),
            )
            cell, _, _ = self.archive.insert(
                smiles, score, vector, code, span
            )
            observation = Observation(smiles, score, vector, code, cell)
            self.observations.append(observation)
            self.by_smiles[smiles] = observation
            self.seen.add(smiles)
        self.initialize_emitters()

    def initialize_emitters(self) -> None:
        ranked = sorted(self.observations, key=lambda item: (-item.score, item.smiles))
        chosen: List[Observation] = []
        while ranked and len(chosen) < N_EMITTERS:
            if not chosen:
                selected = ranked.pop(0)
            else:
                selected = max(
                    ranked,
                    key=lambda item: (
                        min(
                            abs(item.cell[0] - other.cell[0])
                            + abs(item.cell[1] - other.cell[1])
                            for other in chosen
                        ),
                        item.score,
                        item.smiles,
                    ),
                )
                ranked.remove(selected)
            chosen.append(selected)
        while len(chosen) < N_EMITTERS:
            if self.observations:
                chosen.append(self.observations[len(chosen) % len(self.observations)])
            else:
                break
        self.emitters = [
            DiagonalCMAEmitter(index, row.vector, self.base_variance, row.cell)
            for index, row in enumerate(chosen[:N_EMITTERS])
        ]
        while len(self.emitters) < N_EMITTERS:
            codes = self.sample_prior_codes(1)
            vector = self.vectors_for_codes(codes)[0]
            self.emitters.append(
                DiagonalCMAEmitter(
                    len(self.emitters), vector, self.base_variance, (0, 0)
                )
            )
        self.scheduler = UCBScheduler(self.emitters)
        jlog(
            {
                "event": "initialized",
                "observations": len(self.observations),
                "archive_cells": len(self.archive.grid),
                "emitter_cells": [list(value.anchor_cell) for value in self.emitters],
                "mechanism": "vqvae-cma-me-ucb",
            }
        )

    def restart_from_archive(self, emitter: DiagonalCMAEmitter) -> bool:
        entries = self.archive.entries()
        if not entries:
            return False
        alternatives = [entry for entry in entries if entry.cell != emitter.anchor_cell]
        if alternatives:
            entries = alternatives
        other_cells = [
            other.anchor_cell for other in self.emitters if other.identifier != emitter.identifier
        ]
        scores = [entry.score for entry in entries]
        lo, hi = min(scores), max(scores)
        scale = max(1e-8, hi - lo)

        def priority(entry: ArchiveEntry) -> Tuple[float, float, str]:
            distance = min(
                (
                    abs(entry.cell[0] - cell[0]) + abs(entry.cell[1] - cell[1])
                    for cell in other_cells
                ),
                default=10,
            )
            quality = (entry.score - lo) / scale
            return 0.55 * quality + 0.45 * distance / 10.0, entry.score, entry.smiles

        chosen = max(entries, key=priority)
        emitter.restart(chosen.vector, chosen.cell, prior=False)
        return True

    def restart_from_prior(self, emitter: DiagonalCMAEmitter) -> None:
        codes = self.sample_prior_codes(1)
        vector = self.vectors_for_codes(codes)[0]
        emitter.restart(vector, (-1, -1), prior=True)

    def refresh_stalled_emitters(self) -> int:
        count = 0
        for emitter in self.emitters:
            if emitter.stale_batches >= 3:
                if not self.restart_from_archive(emitter):
                    self.restart_from_prior(emitter)
                count += 1
        return count

    def propose(self) -> List[str]:
        began = time.monotonic()
        if self.scheduler is None:
            raise RuntimeError("emitters were not initialized")
        stale_restarts = self.refresh_stalled_emitters()
        assignments, ucb_indices = self.scheduler.allocate(BATCH_SIZE)
        output: List[Optional[str]] = [None] * BATCH_SIZE
        records: List[Optional[ProposalRecord]] = [None] * BATCH_SIZE
        unresolved = list(range(BATCH_SIZE))
        raw = invalid = duplicate = 0
        prior_restarts = 0
        snapped_changes = 0

        for phase in range(MAX_CMA_PASSES):
            if not unresolved:
                break
            vectors: List[np.ndarray] = []
            owners: List[int] = []
            for position in unresolved:
                emitter = self.emitters[assignments[position]]
                trials = emitter.ask(
                    TRIALS_PER_SLOT,
                    self.rng,
                    exploration=1.0 + 0.18 * phase,
                )
                vectors.extend(trials)
                owners.extend([position] * len(trials))
            vector_array = np.asarray(vectors, dtype=np.float64)
            code_array = self.snap_vectors(vector_array)
            for row_index, position in enumerate(owners):
                mean_codes = self.snap_vectors(
                    self.emitters[assignments[position]].mean[None, :]
                )[0]
                snapped_changes += int(np.any(code_array[row_index] != mean_codes))
            decoded = self.decode_codes(
                code_array, temperature=0.78 + 0.08 * phase
            )
            accepted_positions: set[int] = set()
            for row_index, position in enumerate(owners):
                if position in accepted_positions or output[position] is not None:
                    continue
                raw += 1
                candidate = decoded[row_index]
                if candidate is None:
                    invalid += 1
                    continue
                if candidate in self.seen or candidate in output:
                    duplicate += 1
                    continue
                output[position] = candidate
                records[position] = ProposalRecord(
                    assignments[position],
                    vector_array[row_index].copy(),
                    code_array[row_index].copy(),
                    "cma_decode",
                )
                accepted_positions.add(position)
            unresolved = [index for index, value in enumerate(output) if value is None]
            if phase == 2 and unresolved:
                for emitter_id in sorted({assignments[index] for index in unresolved}):
                    self.restart_from_prior(self.emitters[emitter_id])
                    prior_restarts += 1

        # Aggregate code-prior decodes remain attributed to the scheduled emitter.
        for position in list(unresolved):
            accepted = False
            for attempt in range(8):
                codes = self.sample_prior_codes(32)
                vectors = self.vectors_for_codes(codes)
                decoded = self.decode_codes(codes, temperature=0.9 + 0.05 * attempt)
                for row_index, candidate in enumerate(decoded):
                    raw += 1
                    if candidate is None:
                        invalid += 1
                        continue
                    if candidate in self.seen or candidate in output:
                        duplicate += 1
                        continue
                    output[position] = candidate
                    records[position] = ProposalRecord(
                        assignments[position],
                        vectors[row_index].copy(),
                        codes[row_index].copy(),
                        "code_prior_restart",
                    )
                    accepted = True
                    break
                if accepted:
                    break
        unresolved = [index for index, value in enumerate(output) if value is None]

        # Protocol rescue from an aggregate transition prior; no corpus row exists
        # in the artifact, and accepted strings are re-encoded onto the VQ lattice.
        rescue_attempts = 0
        while unresolved and rescue_attempts < MAX_TOKEN_RESCUE:
            rescue_attempts += 1
            candidate = self.sample_token_prior_smiles()
            raw += 1
            if candidate is None:
                invalid += 1
                continue
            if candidate in self.seen or candidate in output:
                duplicate += 1
                continue
            position = unresolved.pop(0)
            vectors, codes = self.encode_token_rows([candidate])
            if vectors[0] is None or codes[0] is None:
                invalid += 1
                unresolved.insert(0, position)
                continue
            output[position] = candidate
            records[position] = ProposalRecord(
                assignments[position],
                vectors[0],
                codes[0],
                "token_prior_restart",
            )

        if any(value is None for value in output) or any(value is None for value in records):
            raise RuntimeError("bounded VQ and aggregate-prior generation could not fill a batch")

        batch = [str(value) for value in output]
        for smiles, record in zip(batch, records):
            assert record is not None
            self.seen.add(smiles)
            self.pending[smiles] = record
        self.cumulative.update(
            raw=raw,
            invalid=invalid,
            duplicate=duplicate,
            emitted=len(batch),
            prior_restarts=prior_restarts,
            stale_restarts=stale_restarts,
        )
        jlog(
            {
                "event": "ask",
                "batch": self.round_index + 1,
                "allocation": dict(collections.Counter(assignments)),
                "ucb": [round(value, 6) for value in ucb_indices],
                "archive_cells": len(self.archive.grid),
                "raw": raw,
                "invalid": invalid,
                "duplicate": duplicate,
                "snapped_code_changes": snapped_changes,
                "prior_restarts": prior_restarts,
                "stale_restarts": stale_restarts,
                "sources": dict(
                    collections.Counter(record.source for record in records if record)
                ),
                "elapsed_s": round(time.monotonic() - began, 3),
                "cumulative": {key: int(value) for key, value in self.cumulative.items()},
            }
        )
        return batch

    def observe(self, accepted: Sequence[Dict[str, Any]]) -> None:
        parsed: List[Tuple[str, float, ProposalRecord]] = []
        for row in accepted:
            raw = str(row.get("smiles", ""))
            canonical = canonicalize(str(row.get("canonical_smiles") or raw))
            submitted = canonicalize(raw)
            if canonical is None:
                continue
            record = self.pending.pop(canonical, None)
            if record is None and submitted is not None:
                record = self.pending.pop(submitted, None)
            if record is None:
                continue
            parsed.append((canonical, float(row["score"]), record))

        all_scores = [item.score for item in self.observations] + [row[1] for row in parsed]
        rank_lookup = midrank_quantiles(all_scores)
        score_span = max(0.05, max(all_scores, default=1.0) - min(all_scores, default=0.0))
        by_emitter: Dict[int, List[Tuple[np.ndarray, float, bool, Tuple[int, int]]]] = {
            index: [] for index in range(N_EMITTERS)
        }
        inserted_total = 0
        new_cells = 0

        for smiles, score, record in parsed:
            previous_cell = self.archive.locate(smiles)
            was_occupied = previous_cell in self.archive.grid if previous_cell is not None else False
            cell, improvement, inserted = self.archive.insert(
                smiles, score, record.vector, record.codes, score_span
            )
            inserted_total += int(inserted)
            new_cells += int(inserted and not was_occupied)
            utility = 0.80 * rank_lookup[score] + 0.20 * improvement
            by_emitter[record.emitter].append(
                (record.vector, utility, inserted, cell)
            )
            observation = Observation(
                smiles, score, record.vector.copy(), record.codes.copy(), cell
            )
            self.observations.append(observation)
            self.by_smiles[smiles] = observation

        update_counts: Dict[int, int] = {}
        for emitter_id, rows in by_emitter.items():
            if not rows:
                continue
            vectors = [row[0] for row in rows]
            rewards = [row[1] for row in rows]
            winning_cells = [row[3] for row in rows if row[2]]
            self.emitters[emitter_id].tell(
                vectors,
                rewards,
                len(winning_cells),
                winning_cells,
            )
            update_counts[emitter_id] = len(rows)

        self.round_index += 1
        jlog(
            {
                "event": "tell",
                "batch": self.round_index,
                "accepted": len(parsed),
                "archive_cells": len(self.archive.grid),
                "archive_insertions": inserted_total,
                "new_cells": new_cells,
                "updates": update_counts,
                "emitters": [
                    {
                        "id": emitter.identifier,
                        "pulls": emitter.pulls,
                        "mean_reward": round(emitter.mean_reward, 6),
                        "sigma": round(emitter.sigma, 6),
                        "stale": emitter.stale_batches,
                        "wins": emitter.archive_wins,
                        "restarts": emitter.restarts,
                        "cell": list(emitter.anchor_cell),
                    }
                    for emitter in self.emitters
                ],
            }
        )


def run_loop(args: argparse.Namespace) -> int:
    first = sys.stdin.readline()
    if not first:
        return 0
    try:
        initial = json.loads(first)
    except json.JSONDecodeError:
        return 0
    if initial.get("type") != "init":
        return 0
    seed = int(initial.get("seed", 0))
    device = str(initial.get("device") or args.device)
    artifact = str(initial.get("artifact_dir") or args.artifact_dir)
    optimizer = MolecularOptimizer(artifact, device, seed)
    optimizer.add_initial_observations(initial.get("initial_observations", []))
    remaining = int(initial.get("budget_remaining", 290))
    waiting_seconds = 0.0
    log(
        "run: device=%s initial=%d remaining=%d pair=vqvae-cma-me"
        % (device, len(optimizer.observations), remaining)
    )

    while True:
        if remaining > 0:
            batch = optimizer.propose()
            if len(batch) != BATCH_SIZE:
                raise RuntimeError("optimizer did not construct exactly ten proposals")
            sys.stdout.write(
                json.dumps({"type": "suggest", "smiles": batch}, separators=(",", ":"))
                + "\n"
            )
            sys.stdout.flush()
        waiting = time.monotonic()
        line = sys.stdin.readline()
        waiting_seconds += time.monotonic() - waiting
        if not line:
            break
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            break
        kind = message.get("type")
        if kind == "stop":
            jlog(
                {
                    "event": "final",
                    "batches": optimizer.round_index,
                    "archive_cells": len(optimizer.archive.grid),
                    "waiting_s": round(waiting_seconds, 3),
                    "wall_s": round(time.monotonic() - optimizer.started, 3),
                    "evaluations_used": message.get("evaluations_used"),
                    "final_best": message.get("final_best"),
                }
            )
            break
        if kind != "observe":
            break
        optimizer.observe(message.get("accepted", []))
        remaining = int(message.get("budget_remaining", 0))
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="SELFIES VQ-VAE with bandit-scheduled diagonal CMA-ME"
    )
    subparsers = parser.add_subparsers(dest="mode", required=True)
    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--corpus", required=True)
    prepare.add_argument("--artifact-dir", required=True)
    prepare.add_argument("--seed", type=int, required=True)
    prepare.add_argument("--device", choices=("cpu", "cuda"), required=True)
    run = subparsers.add_parser("run")
    run.add_argument("--artifact-dir", required=True)
    run.add_argument("--device", choices=("cpu", "cuda"), required=True)
    args = parser.parse_args(argv)
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if args.mode == "prepare":
        return run_prepare(args)
    return run_loop(args)


if __name__ == "__main__":
    raise SystemExit(main())
