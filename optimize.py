#!/usr/bin/env python3
"""Saturn augmented-memory optimization with beam-enumerated self-conditioning.

``prepare`` trains a compact, causal selective-state-space (SMILES-Mamba)
language model only on the unlabeled corpus.  ``run`` starts a fresh task-local
agent from that frozen prior, applies Saturn's prior-anchored augmented-
likelihood objective to empirical-rank-weighted elite memory and randomized
SMILES after every feedback batch, and mines reward-bearing substructures from
an 18-token, width-32 beam.  Seven proposals are accepted through the motif
filter and three are ungated de novo explorers whenever the observed evidence
supports a motif; tied or sparse evidence activates a fully ungated fallback.

The implementation follows the mechanisms in the official Saturn and
Augmented Memory repositories:
https://github.com/schwallergroup/saturn
https://github.com/schwallergroup/augmented_memory

Corpus molecules are training examples only.  They are never retained as a
proposal pool, and every proposal is freshly decoded from a SMILES-Mamba.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from rdkit import Chem, RDLogger


RDLogger.DisableLog("rdApp.*")

PAD_ID = 0
BOS_ID = 1
EOS_ID = 2
UNK_ID = 3
SPECIAL_TOKENS = ("<pad>", "<bos>", "<eos>", "<unk>")
TOKEN_RE = re.compile(
    r"(\[[^\[\]]+\]|Br|Cl|Si|Se|Na|Li|Ca|Mg|Al|@@?|%\d{2}|.)"
)
MAX_SEQUENCE = 96
MAX_HEAVY_ATOMS = 72
SUGGESTION_SIZE = 10
BEAM_WIDTH = 32
BEAM_TOKENS = 18
MOTIF_TARGET = 7
EXPLORER_TARGET = 3


def log(message: str) -> None:
    sys.stderr.write(message + "\n")
    sys.stderr.flush()


def log_event(**payload: object) -> None:
    sys.stderr.write(json.dumps(payload, sort_keys=True, separators=(",", ":")) + "\n")
    sys.stderr.flush()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    try:
        torch.set_num_threads(max(1, int(os.environ.get("HACO_CPU_CORES", "1"))))
    except Exception:
        pass
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True


def selected_device(name: str) -> torch.device:
    if name != "cuda":
        raise ValueError("this campaign requires --device cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required but is not visible")
    return torch.device("cuda:0")


def tokenize(smiles: str) -> List[str]:
    tokens = TOKEN_RE.findall(smiles)
    return tokens if "".join(tokens) == smiles else []


def canonicalize(smiles: str) -> Optional[str]:
    try:
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            return None
        heavy = molecule.GetNumHeavyAtoms()
        if heavy < 3 or heavy > MAX_HEAVY_ATOMS:
            return None
        if len(Chem.GetMolFrags(molecule)) != 1:
            return None
        return Chem.MolToSmiles(
            molecule, canonical=True, isomericSmiles=True
        )
    except Exception:
        return None


class Vocabulary:
    def __init__(self, tokens: Sequence[str]):
        self.tokens = list(tokens)
        if tuple(self.tokens[: len(SPECIAL_TOKENS)]) != SPECIAL_TOKENS:
            raise ValueError("invalid vocabulary special-token prefix")
        self.index = {token: idx for idx, token in enumerate(self.tokens)}

    def __len__(self) -> int:
        return len(self.tokens)

    def encode(self, smiles: str) -> List[int]:
        pieces = tokenize(smiles)
        if not pieces:
            return []
        values = [BOS_ID]
        values.extend(self.index.get(piece, UNK_ID) for piece in pieces)
        values.append(EOS_ID)
        return values if len(values) <= MAX_SEQUENCE else []

    def decode(self, values: Sequence[int]) -> str:
        pieces: List[str] = []
        for value in values:
            value = int(value)
            if value == EOS_ID:
                break
            if value < len(SPECIAL_TOKENS) or value >= len(self.tokens):
                return ""
            pieces.append(self.tokens[value])
        return "".join(pieces)


class SelectiveSSMBlock(nn.Module):
    """A compact Mamba-style gated causal convolution plus selective SSM."""

    def __init__(self, model_dim: int, inner_dim: int, kernel_size: int = 4):
        super().__init__()
        self.model_dim = int(model_dim)
        self.inner_dim = int(inner_dim)
        self.kernel_size = int(kernel_size)
        self.norm = nn.LayerNorm(model_dim)
        self.input_projection = nn.Linear(model_dim, 2 * inner_dim)
        self.causal_conv = nn.Conv1d(
            inner_dim,
            inner_dim,
            kernel_size,
            groups=inner_dim,
            padding=kernel_size - 1,
        )
        self.delta_projection = nn.Linear(inner_dim, inner_dim)
        self.input_selector = nn.Linear(inner_dim, inner_dim)
        self.output_selector = nn.Linear(inner_dim, inner_dim)
        rates = torch.linspace(0.08, 0.8, inner_dim)
        self.log_rate = nn.Parameter(torch.log(torch.expm1(rates)))
        self.delta_bias = nn.Parameter(torch.full((inner_dim,), -3.0))
        self.skip = nn.Parameter(torch.ones(inner_dim))
        self.output_projection = nn.Linear(inner_dim, model_dim)

    def _selective_scan(self, signal: torch.Tensor) -> torch.Tensor:
        delta = F.softplus(self.delta_projection(signal) + self.delta_bias)
        rate = F.softplus(self.log_rate)[None, None, :]
        log_decay = -(delta * rate).clamp(min=1.0e-4, max=0.25)

        # For h_t = a_t h_(t-1) + b_t, the associative closed form is
        # h_t = prod(a_1..a_t) * sum_j b_j/prod(a_1..a_j).  Computing this
        # in fp32 keeps the small model stable under bfloat16 autocasting.
        prefix = torch.cumsum(log_decay.float(), dim=1)
        decay = torch.exp(log_decay.float())
        selected_input = torch.tanh(self.input_selector(signal).float())
        drive = (1.0 - decay) * selected_input * signal.float()
        state = torch.exp(prefix) * torch.cumsum(
            torch.exp(-prefix) * drive, dim=1
        )
        selected_output = torch.tanh(self.output_selector(signal).float())
        return (
            selected_output * state + self.skip.float()[None, None, :] * signal.float()
        ).to(signal.dtype)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        residual = inputs
        projected = self.input_projection(self.norm(inputs))
        signal, gate = projected.chunk(2, dim=-1)
        convolved = self.causal_conv(signal.transpose(1, 2))
        signal = F.silu(convolved[:, :, : inputs.shape[1]].transpose(1, 2))
        scanned = self._selective_scan(signal)
        return residual + self.output_projection(scanned * F.silu(gate))

    def initial_cache(
        self, batch_size: int, device: torch.device, dtype: torch.dtype
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        convolution = torch.zeros(
            batch_size, self.inner_dim, self.kernel_size, device=device, dtype=dtype
        )
        state = torch.zeros(
            batch_size, self.inner_dim, device=device, dtype=torch.float32
        )
        return convolution, state

    def step(
        self,
        inputs: torch.Tensor,
        cache: Tuple[torch.Tensor, torch.Tensor],
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        residual = inputs
        projected = self.input_projection(self.norm(inputs))
        signal, gate = projected.chunk(2, dim=-1)
        convolution, state = cache
        convolution = torch.cat((convolution[:, :, 1:], signal.unsqueeze(-1)), dim=-1)
        weights = self.causal_conv.weight[:, 0, :]
        convolved = (convolution * weights[None, :, :]).sum(dim=-1)
        if self.causal_conv.bias is not None:
            convolved = convolved + self.causal_conv.bias
        signal = F.silu(convolved)
        delta = F.softplus(self.delta_projection(signal) + self.delta_bias)
        rate = F.softplus(self.log_rate)[None, :]
        decay = torch.exp(-(delta.float() * rate.float()).clamp(1.0e-4, 0.25))
        selected_input = torch.tanh(self.input_selector(signal).float())
        state = decay * state + (1.0 - decay) * selected_input * signal.float()
        selected_output = torch.tanh(self.output_selector(signal).float())
        scanned = (
            selected_output * state + self.skip.float()[None, :] * signal.float()
        ).to(signal.dtype)
        output = residual + self.output_projection(scanned * F.silu(gate))
        return output, (convolution, state)


class SmilesMamba(nn.Module):
    def __init__(
        self,
        vocabulary_size: int,
        model_dim: int = 160,
        inner_dim: int = 320,
        layers: int = 4,
    ):
        super().__init__()
        self.vocabulary_size = int(vocabulary_size)
        self.model_dim = int(model_dim)
        self.inner_dim = int(inner_dim)
        self.layer_count = int(layers)
        self.embedding = nn.Embedding(vocabulary_size, model_dim)
        self.blocks = nn.ModuleList(
            [SelectiveSSMBlock(model_dim, inner_dim) for _ in range(layers)]
        )
        self.final_norm = nn.LayerNorm(model_dim)
        self.lm_head = nn.Linear(model_dim, vocabulary_size, bias=False)
        self.lm_head.weight = self.embedding.weight
        self.apply(self._initialize_module)

    @staticmethod
    def _initialize_module(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Conv1d)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        hidden = self.embedding(token_ids)
        for block in self.blocks:
            hidden = block(hidden)
        return self.lm_head(self.final_norm(hidden))

    def initial_cache(
        self, batch_size: int, device: torch.device
    ) -> List[Tuple[torch.Tensor, torch.Tensor]]:
        dtype = self.embedding.weight.dtype
        return [
            block.initial_cache(batch_size, device, dtype) for block in self.blocks
        ]

    def step(
        self,
        token_ids: torch.Tensor,
        caches: List[Tuple[torch.Tensor, torch.Tensor]],
    ) -> Tuple[torch.Tensor, List[Tuple[torch.Tensor, torch.Tensor]]]:
        hidden = self.embedding(token_ids)
        updated: List[Tuple[torch.Tensor, torch.Tensor]] = []
        for block, cache in zip(self.blocks, caches):
            hidden, next_cache = block.step(hidden, cache)
            updated.append(next_cache)
        logits = self.lm_head(self.final_norm(hidden))
        return logits, updated


def build_vocabulary(corpus: str, scan_limit: int = 300_000) -> List[str]:
    counts: Dict[str, int] = {}
    scanned = 0
    with open(corpus, "r", encoding="utf-8") as handle:
        for line in handle:
            smiles = line.strip()
            if not smiles:
                continue
            pieces = tokenize(smiles)
            if pieces and len(pieces) + 2 <= MAX_SEQUENCE:
                for piece in pieces:
                    counts[piece] = counts.get(piece, 0) + 1
            scanned += 1
            if scanned >= scan_limit:
                break
    ordered = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return list(SPECIAL_TOKENS) + [
        token for token, count in ordered if count >= 2
    ][:252]


def corpus_training_rows(
    corpus: str, vocabulary: Vocabulary, maximum_rows: int = 220_000
) -> Tuple[np.ndarray, int]:
    rows = np.zeros((maximum_rows, MAX_SEQUENCE), dtype=np.uint16)
    kept = 0
    maximum_generation = 48
    with open(corpus, "r", encoding="utf-8") as handle:
        for line in handle:
            smiles = line.strip()
            if not smiles:
                continue
            encoded = vocabulary.encode(smiles)
            if not encoded:
                continue
            rows[kept, : len(encoded)] = np.asarray(encoded, dtype=np.uint16)
            maximum_generation = max(maximum_generation, len(encoded) - 1)
            kept += 1
            if kept >= maximum_rows:
                break
    if kept < 10_000:
        raise RuntimeError("too few corpus sequences for SMILES-Mamba preparation")
    return rows[:kept].copy(), min(MAX_SEQUENCE - 1, maximum_generation)


def run_prepare(args: argparse.Namespace) -> int:
    seed_everything(int(args.seed))
    device = selected_device(args.device)
    artifact = Path(args.artifact_dir)
    artifact.mkdir(parents=True, exist_ok=True)
    log("prepare: training compact corpus-only SMILES-Mamba on cuda:0")

    vocabulary_tokens = build_vocabulary(args.corpus)
    vocabulary = Vocabulary(vocabulary_tokens)
    rows, maximum_generation = corpus_training_rows(args.corpus, vocabulary)
    host_rows = torch.from_numpy(rows.astype(np.int64, copy=False))
    del rows

    model_dim = 160
    inner_dim = 320
    layers = 4
    model = SmilesMamba(
        len(vocabulary), model_dim=model_dim, inner_dim=inner_dim, layers=layers
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=3.0e-4, betas=(0.9, 0.98), weight_decay=0.01
    )
    host_generator = torch.Generator().manual_seed(int(args.seed) + 101)
    batch_size = 256
    training_steps = 2200
    warmup_steps = 200
    model.train()
    running_loss = torch.zeros((), dtype=torch.float32, device=device)

    for step in range(training_steps):
        indices = torch.randint(
            0, len(host_rows), (batch_size,), generator=host_generator
        )
        batch = host_rows[indices].to(device, non_blocking=False)
        inputs = batch[:, :-1]
        targets = batch[:, 1:]
        progress = float(step + 1) / float(training_steps)
        learning_rate = 3.0e-4 * min(1.0, (step + 1) / warmup_steps)
        learning_rate *= 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
        for group in optimizer.param_groups:
            group["lr"] = learning_rate
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(inputs)
            loss = F.cross_entropy(
                logits.transpose(1, 2), targets, ignore_index=PAD_ID
            )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        running_loss = running_loss + loss.detach().float()
        if (step + 1) % 200 == 0:
            log(
                "prepare: step=%d/%d loss=%.4f"
                % (step + 1, training_steps, float(running_loss) / 200.0)
            )
            running_loss.zero_()

    state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    torch.save(state, artifact / "smiles_mamba.pt")
    with (artifact / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "schema_version": 1,
                "vocabulary": vocabulary_tokens,
                "model_dim": model_dim,
                "inner_dim": inner_dim,
                "layers": layers,
                "maximum_generation": maximum_generation,
                "training_rows": len(host_rows),
                "training_steps": training_steps,
                "seed": int(args.seed),
            },
            handle,
            sort_keys=True,
            separators=(",", ":"),
        )
    log("prepare: complete")
    return 0


def batch_token_ids(
    smiles: Sequence[str], vocabulary: Vocabulary, device: torch.device
) -> Tuple[Optional[torch.Tensor], List[int]]:
    encodings: List[List[int]] = []
    retained: List[int] = []
    for index, value in enumerate(smiles):
        encoded = vocabulary.encode(value)
        if len(encoded) >= 3:
            encodings.append(encoded)
            retained.append(index)
    if not encodings:
        return None, []
    width = max(len(row) for row in encodings)
    batch = torch.full(
        (len(encodings), width), PAD_ID, dtype=torch.long, device=device
    )
    for row, values in enumerate(encodings):
        batch[row, : len(values)] = torch.tensor(
            values, dtype=torch.long, device=device
        )
    return batch, retained


def sequence_log_likelihood(model: SmilesMamba, token_ids: torch.Tensor) -> torch.Tensor:
    inputs = token_ids[:, :-1]
    targets = token_ids[:, 1:]
    logits = model(inputs)
    token_log_probabilities = F.log_softmax(logits.float(), dim=-1)
    gathered = token_log_probabilities.gather(
        -1, targets.unsqueeze(-1)
    ).squeeze(-1)
    mask = targets != PAD_ID
    return (gathered * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)


def empirical_ranks(values: Sequence[float]) -> List[float]:
    count = len(values)
    if count <= 1:
        return [1.0] * count
    order = sorted(range(count), key=lambda idx: (float(values[idx]), idx))
    ranks = [0.0] * count
    cursor = 0
    while cursor < count:
        end = cursor + 1
        while end < count and abs(values[order[end]] - values[order[cursor]]) <= 1.0e-12:
            end += 1
        average_position = 0.5 * (cursor + end - 1)
        value = average_position / float(count - 1)
        for position in range(cursor, end):
            ranks[order[position]] = value
        cursor = end
    return ranks


def randomized_smiles(smiles: str, rng: random.Random) -> str:
    try:
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None or molecule.GetNumAtoms() == 0:
            return smiles
        root = rng.randrange(molecule.GetNumAtoms())
        return Chem.MolToSmiles(
            molecule,
            canonical=False,
            isomericSmiles=True,
            rootedAtAtom=root,
        )
    except Exception:
        return smiles


@dataclass
class Motif:
    smiles: str
    molecule: Chem.Mol
    score: float
    matching_observations: Tuple[int, ...]


class SaturnOptimizer:
    def __init__(self, artifact_dir: str, seed: int, device_name: str):
        seed_everything(seed)
        self.seed = int(seed)
        self.rng = random.Random(seed + 211)
        self.device = selected_device(device_name)
        artifact = Path(artifact_dir)
        with (artifact / "config.json").open("r", encoding="utf-8") as handle:
            config = json.load(handle)
        self.vocabulary = Vocabulary(config["vocabulary"])
        self.maximum_generation = min(
            MAX_SEQUENCE - 1, max(48, int(config["maximum_generation"]))
        )
        constructor = dict(
            vocabulary_size=len(self.vocabulary),
            model_dim=int(config["model_dim"]),
            inner_dim=int(config["inner_dim"]),
            layers=int(config["layers"]),
        )
        state = torch.load(
            artifact / "smiles_mamba.pt", map_location="cpu", weights_only=True
        )
        self.prior = SmilesMamba(**constructor)
        self.agent = SmilesMamba(**constructor)
        self.prior.load_state_dict(state)
        self.agent.load_state_dict(state)
        self.prior.to(self.device).eval()
        self.agent.to(self.device)
        for parameter in self.prior.parameters():
            parameter.requires_grad_(False)
        self.optimizer = torch.optim.AdamW(
            self.agent.parameters(), lr=1.5e-4, weight_decay=1.0e-5
        )
        self.observations: Dict[str, float] = {}
        self.blocked: set[str] = set()
        self.batch_index = 0
        self.torch_generator = torch.Generator(device=self.device)
        self.torch_generator.manual_seed(seed + 307)

    def add_observations(self, entries: Iterable[Dict[str, object]]) -> int:
        added = 0
        for entry in entries:
            raw = str(entry.get("canonical_smiles") or entry.get("smiles") or "")
            canonical = canonicalize(raw)
            if canonical is None:
                continue
            score = float(entry.get("score", 0.0))
            if not math.isfinite(score):
                continue
            if canonical not in self.observations:
                added += 1
            self.observations[canonical] = score
        return added

    def _ranked_memory(self) -> Tuple[List[str], List[float]]:
        entries = list(self.observations.items())
        if not entries:
            return [], []
        all_ranks = empirical_ranks([score for _, score in entries])
        ranked = sorted(
            ((smiles, all_ranks[idx], score) for idx, (smiles, score) in enumerate(entries)),
            key=lambda row: (-row[2], row[0]),
        )
        memory_size = min(64, max(4, int(math.ceil(0.35 * len(ranked)))))
        memory = ranked[:memory_size]
        return [row[0] for row in memory], [row[1] for row in memory]

    def update_agent(self, steps: int = 6) -> int:
        memory, rank_weights = self._ranked_memory()
        if not memory:
            return 0
        self.agent.train()
        completed = 0
        for _ in range(steps):
            sample_count = min(32, len(memory))
            selected = [self.rng.randrange(len(memory)) for _ in range(sample_count)]
            augmented = [randomized_smiles(memory[index], self.rng) for index in selected]
            weights = [rank_weights[index] for index in selected]
            token_ids, retained = batch_token_ids(
                augmented, self.vocabulary, self.device
            )
            if token_ids is None:
                continue
            rank_tensor = torch.tensor(
                [weights[index] for index in retained],
                dtype=torch.float32,
                device=self.device,
            )
            with torch.no_grad(), torch.autocast(
                device_type="cuda", dtype=torch.bfloat16
            ):
                prior_likelihood = sequence_log_likelihood(self.prior, token_ids)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                agent_likelihood = sequence_log_likelihood(self.agent, token_ids)
                augmented_target = prior_likelihood.detach() + 3.0 * rank_tensor
                loss = torch.square(augmented_target - agent_likelihood).mean()
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.agent.parameters(), 1.0)
            self.optimizer.step()
            completed += 1
        self.agent.eval()
        log_event(
            event="saturn_update",
            batch=self.batch_index,
            observations=len(self.observations),
            elite_memory=len(memory),
            randomized_smiles=True,
            prior_anchored=True,
            steps=completed,
        )
        return completed

    @torch.no_grad()
    def _beam_prefixes(self) -> List[Tuple[List[int], float]]:
        self.agent.eval()
        beams: List[Tuple[List[int], float]] = [([BOS_ID], 0.0)]
        forbidden = (PAD_ID, BOS_ID, EOS_ID, UNK_ID)
        for _ in range(BEAM_TOKENS):
            width = len(beams[0][0])
            token_ids = torch.tensor(
                [values for values, _ in beams],
                dtype=torch.long,
                device=self.device,
            )
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = self.agent(token_ids)[:, width - 1, :].float()
            logits[:, list(forbidden)] = -torch.inf
            log_probabilities = F.log_softmax(logits, dim=-1)
            top_values, top_indices = torch.topk(
                log_probabilities, k=min(4, len(self.vocabulary) - len(forbidden)), dim=-1
            )
            top_values_cpu = top_values.cpu().tolist()
            top_indices_cpu = top_indices.cpu().tolist()
            candidates: List[Tuple[List[int], float]] = []
            for beam_index, (values, score) in enumerate(beams):
                for branch in range(len(top_indices_cpu[beam_index])):
                    token = int(top_indices_cpu[beam_index][branch])
                    branch_score = float(top_values_cpu[beam_index][branch])
                    candidates.append((values + [token], score + branch_score))
            candidates.sort(key=lambda row: (-row[1], row[0]))
            beams = candidates[:BEAM_WIDTH]
        return [(values[1:], score / BEAM_TOKENS) for values, score in beams]

    def _beam_substructures(self) -> Dict[str, float]:
        candidates: Dict[str, float] = {}
        for token_ids, beam_score in self._beam_prefixes():
            for endpoint in range(3, len(token_ids) + 1):
                text = self.vocabulary.decode(token_ids[:endpoint])
                if not text or "." in text:
                    continue
                try:
                    molecule = Chem.MolFromSmiles(text)
                    if molecule is None:
                        continue
                    heavy = molecule.GetNumHeavyAtoms()
                    if heavy < 3 or heavy > 12:
                        continue
                    canonical = Chem.MolToSmiles(
                        molecule, canonical=True, isomericSmiles=False
                    )
                    previous = candidates.get(canonical)
                    if previous is None or beam_score > previous:
                        candidates[canonical] = beam_score
                except Exception:
                    continue
        return candidates

    def mine_motifs(self) -> Tuple[List[Motif], str]:
        entries = list(self.observations.items())
        if len(entries) < 4:
            return [], "sparse_observations"
        values = [score for _, score in entries]
        if max(values) - min(values) <= 1.0e-12:
            return [], "tied_scores"
        ranks = empirical_ranks(values)
        top_count = max(2, int(math.ceil(0.25 * len(entries))))
        top_indices = set(
            sorted(range(len(entries)), key=lambda idx: (-values[idx], entries[idx][0]))[
                :top_count
            ]
        )
        observed_molecules = [Chem.MolFromSmiles(smiles) for smiles, _ in entries]
        ranked_motifs: List[Motif] = []
        for smiles, beam_score in self._beam_substructures().items():
            motif_molecule = Chem.MolFromSmiles(smiles)
            if motif_molecule is None:
                continue
            matches = tuple(
                index
                for index, molecule in enumerate(observed_molecules)
                if molecule is not None and molecule.HasSubstructMatch(motif_molecule)
            )
            top_matches = sum(index in top_indices for index in matches)
            if top_matches < 2:
                continue
            top_rate = top_matches / float(top_count)
            all_rate = len(matches) / float(len(entries))
            enrichment = top_rate - all_rate
            mean_rank = sum(ranks[index] for index in matches) / float(len(matches))
            if top_rate < 0.5 or enrichment < 0.12 or mean_rank < 0.6:
                continue
            heavy = motif_molecule.GetNumHeavyAtoms()
            score = enrichment + 0.25 * mean_rank + 0.015 * heavy + 0.02 * beam_score
            ranked_motifs.append(
                Motif(smiles, motif_molecule, score, matches)
            )
        ranked_motifs.sort(key=lambda motif: (-motif.score, motif.smiles))

        selected: List[Motif] = []
        signatures: set[Tuple[int, ...]] = set()
        for motif in ranked_motifs:
            if motif.matching_observations in signatures:
                continue
            signatures.add(motif.matching_observations)
            selected.append(motif)
            if len(selected) == 4:
                break
        if not selected:
            return [], "sparse_enrichment"
        return selected, "enriched_top_quartile"

    @torch.no_grad()
    def sample_strings(
        self,
        model: SmilesMamba,
        count: int,
        temperature: float,
    ) -> List[str]:
        model.eval()
        caches = model.initial_cache(count, self.device)
        current = torch.full(
            (count,), BOS_ID, dtype=torch.long, device=self.device
        )
        generated: List[List[int]] = [[] for _ in range(count)]
        finished = torch.zeros(count, dtype=torch.bool, device=self.device)
        forbidden = [PAD_ID, BOS_ID, UNK_ID]

        for position in range(self.maximum_generation):
            logits, caches = model.step(current, caches)
            logits = logits.float() / max(0.4, float(temperature))
            logits[:, forbidden] = -torch.inf
            if position < 4:
                logits[:, EOS_ID] = -torch.inf
            top_count = min(48, logits.shape[1] - len(forbidden))
            top_values, top_indices = torch.topk(logits, k=top_count, dim=-1)
            probabilities = F.softmax(top_values, dim=-1)
            sampled = torch.multinomial(
                probabilities, 1, generator=self.torch_generator
            ).squeeze(1)
            next_tokens = top_indices.gather(1, sampled[:, None]).squeeze(1)
            active = ~finished
            token_rows = torch.stack((active.long(), next_tokens), dim=1).cpu().tolist()
            for row, (is_active, token) in enumerate(token_rows):
                if not is_active:
                    continue
                if token == EOS_ID:
                    pass
                else:
                    generated[row].append(token)
            finished = finished | (next_tokens == EOS_ID)
            current = torch.where(finished, torch.full_like(next_tokens, EOS_ID), next_tokens)
            if all((not is_active) or token == EOS_ID for is_active, token in token_rows):
                break
        return [self.vocabulary.decode(values) for values in generated]

    def _collect(
        self,
        model: SmilesMamba,
        needed: int,
        excluded: set[str],
        motifs: Optional[Sequence[Motif]],
        maximum_rounds: int,
    ) -> List[str]:
        collected: List[str] = []
        local = set(excluded)
        temperatures = (0.78, 0.90, 1.02, 1.12)
        for round_index in range(maximum_rounds):
            sample_count = 192 if motifs else 96
            raw_samples = self.sample_strings(
                model,
                sample_count,
                temperatures[round_index % len(temperatures)],
            )
            for raw in raw_samples:
                canonical = canonicalize(raw)
                if canonical is None or canonical in local:
                    continue
                if motifs:
                    molecule = Chem.MolFromSmiles(canonical)
                    if molecule is None or not any(
                        molecule.HasSubstructMatch(motif.molecule) for motif in motifs
                    ):
                        continue
                local.add(canonical)
                collected.append(canonical)
                if len(collected) >= needed:
                    return collected
        return collected

    def propose(self) -> List[str]:
        excluded = set(self.observations) | self.blocked
        motifs, evidence = self.mine_motifs()
        explorers = self._collect(
            self.agent,
            EXPLORER_TARGET,
            excluded,
            motifs=None,
            maximum_rounds=8,
        )
        if len(explorers) < EXPLORER_TARGET:
            explorers.extend(
                self._collect(
                    self.prior,
                    EXPLORER_TARGET - len(explorers),
                    excluded | set(explorers),
                    motifs=None,
                    maximum_rounds=12,
                )
            )
        if len(explorers) < EXPLORER_TARGET:
            raise RuntimeError("SMILES-Mamba could not produce three valid explorers")

        gated: List[str] = []
        fallback = not bool(motifs)
        if motifs:
            gated = self._collect(
                self.agent,
                MOTIF_TARGET,
                excluded | set(explorers),
                motifs=motifs,
                maximum_rounds=12,
            )
            if len(gated) < MOTIF_TARGET:
                fallback = True
                evidence = "sparse_conditioned_samples"
                gated = []

        if fallback:
            ungated_needed = SUGGESTION_SIZE - len(explorers)
            gated = self._collect(
                self.agent,
                ungated_needed,
                excluded | set(explorers),
                motifs=None,
                maximum_rounds=16,
            )
            if len(gated) < ungated_needed:
                gated.extend(
                    self._collect(
                        self.prior,
                        ungated_needed - len(gated),
                        excluded | set(explorers) | set(gated),
                        motifs=None,
                        maximum_rounds=16,
                    )
                )
        if len(gated) + len(explorers) != SUGGESTION_SIZE:
            raise RuntimeError("SMILES-Mamba could not fill a valid unique batch")

        proposals = gated + explorers
        self.rng.shuffle(proposals)
        log_event(
            event="beam_conditioned_proposal",
            batch=self.batch_index,
            beam_width=BEAM_WIDTH,
            beam_tokens=BEAM_TOKENS,
            motif_count=len(motifs),
            motif_smiles=[motif.smiles for motif in motifs],
            evidence=evidence,
            conditioned=0 if fallback else MOTIF_TARGET,
            explorers=EXPLORER_TARGET if not fallback else SUGGESTION_SIZE,
            fully_ungated_fallback=fallback,
        )
        return proposals


def emit_suggestion(smiles: Sequence[str]) -> None:
    if len(smiles) != SUGGESTION_SIZE:
        raise RuntimeError("internal suggestion batch is not exactly ten")
    sys.stdout.write(
        json.dumps({"type": "suggest", "smiles": list(smiles)}, separators=(",", ":"))
        + "\n"
    )
    sys.stdout.flush()


def run_protocol(args: argparse.Namespace) -> int:
    optimizer: Optional[SaturnOptimizer] = None
    for line in sys.stdin:
        if not line.strip():
            continue
        message = json.loads(line)
        message_type = message.get("type")
        if message_type == "init":
            if optimizer is not None:
                raise RuntimeError("received more than one init message")
            optimizer = SaturnOptimizer(
                args.artifact_dir,
                int(message.get("seed", 0)),
                args.device,
            )
            optimizer.add_observations(message.get("initial_observations", []))
            optimizer.update_agent(steps=8)
            if int(message.get("budget_remaining", 0)) > 0:
                emit_suggestion(optimizer.propose())
        elif message_type == "observe":
            if optimizer is None:
                raise RuntimeError("observe received before init")
            optimizer.batch_index += 1
            optimizer.add_observations(message.get("accepted", []))
            for rejected in message.get("rejected", []):
                if rejected.get("reason") == "duplicate":
                    canonical = canonicalize(str(rejected.get("smiles", "")))
                    if canonical is not None:
                        optimizer.blocked.add(canonical)
            optimizer.update_agent(steps=6)
            if int(message.get("budget_remaining", 0)) > 0:
                emit_suggestion(optimizer.propose())
        elif message_type == "stop":
            return 0
        else:
            raise RuntimeError("unexpected protocol message")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="mode", required=True)

    prepare = subparsers.add_parser("prepare")
    prepare.add_argument("--corpus", required=True)
    prepare.add_argument("--artifact-dir", required=True)
    prepare.add_argument("--seed", required=True, type=int)
    prepare.add_argument("--device", required=True, choices=("cuda",))

    run = subparsers.add_parser("run")
    run.add_argument("--artifact-dir", required=True)
    run.add_argument("--device", required=True, choices=("cuda",))
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.mode == "prepare":
        return run_prepare(args)
    if args.mode == "run":
        return run_protocol(args)
    raise RuntimeError("unsupported mode")


if __name__ == "__main__":
    raise SystemExit(main())
