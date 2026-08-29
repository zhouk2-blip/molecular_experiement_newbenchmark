#!/usr/bin/env python3
"""COWBOYS-style hurdle-GP optimization of a frozen SELFIES VAE.

``prepare`` learns only a task-agnostic SELFIES sequence VAE from the supplied
unlabelled corpus.  During ``run`` its prior is explored with pCN transitions.
The pCN potential is the product of (i) a Laplace-approximated Bernoulli
Tanimoto GP probability that the score is strictly positive and (ii) expected
improvement from an independent Tanimoto GP fitted only to positive scores.
Until both gate classes have been observed the gate is deliberately neutral.

The implementation adapts the prior-preserving pCN construction from the
official COWBOYS code: https://github.com/aspuru-guzik-group/COWBOYS
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import selfies as sf
import torch
import torch.nn.functional as F
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from scipy.special import ndtr
from torch import nn


RDLogger.DisableLog("rdApp.*")

PAD, BOS, EOS = 0, 1, 2
SPECIAL = ("<pad>", "<bos>", "<eos>")
MAX_TOKENS = 64
LATENT_DIM = 32
EMBED_DIM = 64
HIDDEN_DIM = 160
PREP_ROWS = 50000
PREP_STEPS = 320
PREP_BATCH = 192
WALKERS = 80
PCN_STEPS = 5
PCN_BETA = 0.32
POOL_TARGET = 96
FP_BITS = 1024
GP_NOISE = 0.08


def log(message: str) -> None:
    sys.stderr.write(message + "\n")
    sys.stderr.flush()


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def cuda_device(name: str) -> torch.device:
    if name != "cuda":
        raise ValueError("the campaign supplies the required CUDA device")
    if not torch.cuda.is_available():
        raise RuntimeError("logical cuda:0 is unavailable")
    torch.cuda.set_device(0)
    try:
        torch.set_num_threads(max(1, int(os.environ.get("HACO_CPU_CORES", "1"))))
    except Exception:
        pass
    return torch.device("cuda:0")


def canonicalize(smiles: str) -> Optional[str]:
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None or mol.GetNumHeavyAtoms() < 2 or mol.GetNumHeavyAtoms() > 80:
            return None
        if len(Chem.GetMolFrags(mol)) != 1:
            return None
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    except Exception:
        return None


class Vocabulary:
    def __init__(self, tokens: Sequence[str]):
        self.tokens = list(tokens)
        if tuple(self.tokens[:3]) != SPECIAL:
            raise ValueError("invalid prepared vocabulary")
        self.lookup = {token: index for index, token in enumerate(self.tokens)}

    def encode_smiles(self, smiles: str) -> Optional[list[int]]:
        try:
            encoded = sf.encoder(smiles)
            pieces = list(sf.split_selfies(encoded))
            row = [BOS] + [self.lookup[piece] for piece in pieces] + [EOS]
            return row if len(row) <= MAX_TOKENS else None
        except Exception:
            return None

    def decode_ids(self, ids: Sequence[int]) -> Optional[str]:
        pieces: list[str] = []
        for raw in ids:
            value = int(raw)
            if value == EOS:
                break
            if value < 3 or value >= len(self.tokens):
                continue
            pieces.append(self.tokens[value])
        if not pieces:
            return None
        try:
            return sf.decoder("".join(pieces))
        except Exception:
            return None

    def __len__(self) -> int:
        return len(self.tokens)


class SelfiesVAE(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.embedding = nn.Embedding(vocab_size, EMBED_DIM, padding_idx=PAD)
        self.encoder = nn.GRU(EMBED_DIM, HIDDEN_DIM, batch_first=True)
        self.to_mu = nn.Linear(HIDDEN_DIM, LATENT_DIM)
        self.to_logvar = nn.Linear(HIDDEN_DIM, LATENT_DIM)
        self.to_hidden = nn.Linear(LATENT_DIM, HIDDEN_DIM)
        self.decoder = nn.GRU(EMBED_DIM, HIDDEN_DIM, batch_first=True)
        self.output = nn.Linear(HIDDEN_DIM, vocab_size)

    def encode(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lengths = tokens.ne(PAD).sum(1).clamp_min(1).cpu()
        embedded = self.embedding(tokens)
        packed = nn.utils.rnn.pack_padded_sequence(
            embedded, lengths, batch_first=True, enforce_sorted=False
        )
        _, hidden = self.encoder(packed)
        state = hidden[-1]
        return self.to_mu(state), self.to_logvar(state).clamp(-8.0, 6.0)

    def decode_teacher(self, inputs: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
        hidden = torch.tanh(self.to_hidden(z)).unsqueeze(0)
        states, _ = self.decoder(self.embedding(inputs), hidden)
        return self.output(states)

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(tokens)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        return self.decode_teacher(tokens[:, :-1], z), mu, logvar

    @torch.inference_mode()
    def sample_ids(
        self, z: torch.Tensor, generator: torch.Generator, temperature: float = 0.9
    ) -> torch.Tensor:
        count = z.shape[0]
        hidden = torch.tanh(self.to_hidden(z)).unsqueeze(0)
        current = torch.full((count, 1), BOS, dtype=torch.long, device=z.device)
        rows = torch.full(
            (count, MAX_TOKENS - 1), EOS, dtype=torch.long, device=z.device
        )
        alive = torch.ones(count, dtype=torch.bool, device=z.device)
        for position in range(MAX_TOKENS - 1):
            states, hidden = self.decoder(self.embedding(current), hidden)
            logits = self.output(states[:, -1]).float() / max(0.35, temperature)
            logits[:, PAD] = -torch.inf
            logits[:, BOS] = -torch.inf
            probs = torch.softmax(logits, dim=-1)
            chosen = torch.multinomial(probs, 1, generator=generator).squeeze(1)
            chosen = torch.where(alive, chosen, torch.full_like(chosen, EOS))
            rows[:, position] = chosen
            alive &= chosen.ne(EOS)
            current = chosen.unsqueeze(1)
            if not bool(alive.any()):
                break
        return rows


def collect_corpus(corpus: str, seed: int) -> tuple[list[str], list[str]]:
    rng = random.Random(seed + 7919)
    reservoir: list[str] = []
    alphabet: set[str] = set()
    eligible = 0
    with open(corpus, "r", encoding="utf-8") as handle:
        for line in handle:
            smiles = line.strip()
            if not smiles:
                continue
            try:
                pieces = list(sf.split_selfies(sf.encoder(smiles)))
            except Exception:
                continue
            if not pieces or len(pieces) + 2 > MAX_TOKENS:
                continue
            alphabet.update(pieces)
            eligible += 1
            if len(reservoir) < PREP_ROWS:
                reservoir.append(smiles)
            else:
                replacement = rng.randrange(eligible)
                if replacement < PREP_ROWS:
                    reservoir[replacement] = smiles
    return reservoir, list(SPECIAL) + sorted(alphabet)


def padded(rows: Sequence[Sequence[int]], device: torch.device) -> torch.Tensor:
    width = max(len(row) for row in rows)
    result = torch.full((len(rows), width), PAD, dtype=torch.long, device=device)
    for index, row in enumerate(rows):
        result[index, : len(row)] = torch.as_tensor(row, device=device)
    return result


def prepare_mode(args: argparse.Namespace) -> int:
    seed_all(int(args.seed))
    device = cuda_device(args.device)
    artifact = Path(args.artifact_dir)
    artifact.mkdir(parents=True, exist_ok=True)
    smiles, tokens = collect_corpus(args.corpus, int(args.seed))
    vocab = Vocabulary(tokens)
    encoded = [vocab.encode_smiles(item) for item in smiles]
    encoded = [item for item in encoded if item is not None]
    if len(encoded) < 1000:
        raise RuntimeError("too few encodable unlabeled corpus molecules")
    data = np.full((len(encoded), MAX_TOKENS), PAD, dtype=np.int16)
    for index, row in enumerate(encoded):
        data[index, : len(row)] = np.asarray(row, dtype=np.int16)

    model = SelfiesVAE(len(vocab)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-5)
    rng = np.random.default_rng(int(args.seed) + 17)
    model.train()
    for step in range(PREP_STEPS):
        indices = rng.integers(0, len(data), size=PREP_BATCH)
        batch = torch.as_tensor(data[indices].astype(np.int64), device=device)
        logits, mu, logvar = model(batch)
        reconstruction = F.cross_entropy(
            logits.reshape(-1, len(vocab)),
            batch[:, 1:].reshape(-1),
            ignore_index=PAD,
        )
        kl = -0.5 * (1.0 + logvar - mu.square() - logvar.exp()).sum(1).mean()
        loss = reconstruction + min(0.08, 0.08 * (step + 1) / 100.0) * kl / LATENT_DIM
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        optimizer.step()
        if (step + 1) % 80 == 0:
            log(f"prepare step={step + 1} loss={float(loss):.4f}")

    torch.save(
        {
            "format": 1,
            "tokens": vocab.tokens,
            "state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        },
        artifact / "selfies_vae.pt",
    )
    (artifact / "metadata.json").write_text(
        json.dumps(
            {"format": 1, "seed": int(args.seed), "rows": len(encoded), "steps": PREP_STEPS},
            sort_keys=True,
        )
        + "\n",
        encoding="utf-8",
    )
    log(f"prepare complete rows={len(encoded)} vocab={len(vocab)} device=cuda:0")
    return 0


def fingerprint(smiles: str):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("cannot fingerprint invalid molecule")
    return AllChem.GetHashedMorganFingerprint(mol, 2, nBits=FP_BITS)


def tanimoto_matrix(left: Sequence[Any], right: Sequence[Any]) -> np.ndarray:
    matrix = np.empty((len(left), len(right)), dtype=np.float64)
    for row, fp in enumerate(left):
        matrix[row] = DataStructs.BulkTanimotoSimilarity(fp, list(right))
    return matrix


def stable_solve(matrix: np.ndarray, rhs: np.ndarray) -> np.ndarray:
    jitter = 1e-7
    for _ in range(6):
        try:
            chol = np.linalg.cholesky(matrix + jitter * np.eye(matrix.shape[0]))
            return np.linalg.solve(chol.T, np.linalg.solve(chol, rhs))
        except np.linalg.LinAlgError:
            jitter *= 10.0
    return np.linalg.lstsq(matrix + jitter * np.eye(matrix.shape[0]), rhs, rcond=None)[0]


class HurdleTanimotoGP:
    """Separate Bernoulli feasibility and conditional-positive magnitude GPs."""

    def __init__(self, smiles: Sequence[str], scores: Sequence[float]):
        self.fps = [fingerprint(item) for item in smiles]
        self.scores = np.asarray(scores, dtype=np.float64)
        self.binary = (self.scores > 0.0).astype(np.float64)
        self.gate_active = bool(np.any(self.binary == 0.0) and np.any(self.binary == 1.0))
        self.K = tanimoto_matrix(self.fps, self.fps)
        self.class_a: Optional[np.ndarray] = None
        self.class_w: Optional[np.ndarray] = None
        self.class_B: Optional[np.ndarray] = None
        if self.gate_active:
            self._fit_bernoulli()

        positive = np.flatnonzero(self.binary == 1.0)
        self.pos_fps = [self.fps[int(index)] for index in positive]
        self.pos_values = self.scores[positive]
        self.pos_mean = float(np.mean(self.pos_values)) if len(positive) else 0.0
        scale = float(np.std(self.pos_values)) if len(positive) else 1.0
        self.pos_scale = max(scale, 0.03)
        self.pos_alpha: Optional[np.ndarray] = None
        self.pos_inverse: Optional[np.ndarray] = None
        if len(positive):
            kernel = self.K[np.ix_(positive, positive)]
            covariance = kernel + GP_NOISE**2 * np.eye(len(positive))
            self.pos_inverse = stable_solve(covariance, np.eye(len(positive)))
            standardized = (self.pos_values - self.pos_mean) / self.pos_scale
            self.pos_alpha = self.pos_inverse @ standardized

    def _fit_bernoulli(self) -> None:
        f = np.zeros(len(self.binary), dtype=np.float64)
        eye = np.eye(len(f))
        for _ in range(12):
            probability = 1.0 / (1.0 + np.exp(-np.clip(f, -30.0, 30.0)))
            w = np.maximum(probability * (1.0 - probability), 1e-6)
            sqrt_w = np.sqrt(w)
            B = eye + (sqrt_w[:, None] * self.K) * sqrt_w[None, :]
            b = w * f + self.binary - probability
            correction = sqrt_w * stable_solve(B, sqrt_w * (self.K @ b))
            a = b - correction
            next_f = self.K @ a
            if float(np.max(np.abs(next_f - f))) < 1e-6:
                f = next_f
                break
            f = next_f
        probability = 1.0 / (1.0 + np.exp(-np.clip(f, -30.0, 30.0)))
        self.class_w = np.maximum(probability * (1.0 - probability), 1e-6)
        sqrt_w = np.sqrt(self.class_w)
        self.class_B = eye + (sqrt_w[:, None] * self.K) * sqrt_w[None, :]
        self.class_a = self.binary - probability

    def acquisition(self, smiles: Sequence[str]) -> np.ndarray:
        if not smiles:
            return np.empty(0, dtype=np.float64)
        test = [fingerprint(item) for item in smiles]
        cross = tanimoto_matrix(self.fps, test)
        if self.gate_active and self.class_a is not None:
            latent_mean = cross.T @ self.class_a
            sqrt_w = np.sqrt(self.class_w)
            weighted = sqrt_w[:, None] * cross
            solved = stable_solve(self.class_B, weighted)
            latent_var = np.maximum(1.0 - np.sum(weighted * solved, axis=0), 1e-8)
            gate = 1.0 / (
                1.0 + np.exp(-latent_mean / np.sqrt(1.0 + math.pi * latent_var / 8.0))
            )
        else:
            gate = np.ones(len(smiles), dtype=np.float64)

        if self.pos_alpha is None or self.pos_inverse is None:
            conditional_ei = np.ones(len(smiles), dtype=np.float64)
        else:
            pos_cross = tanimoto_matrix(self.pos_fps, test)
            mean = self.pos_mean + self.pos_scale * (pos_cross.T @ self.pos_alpha)
            variance = np.maximum(
                1.0 - np.sum(pos_cross * (self.pos_inverse @ pos_cross), axis=0), 1e-10
            )
            sigma = self.pos_scale * np.sqrt(variance)
            incumbent = float(np.max(self.pos_values))
            gain = mean - incumbent
            z = gain / np.maximum(sigma, 1e-12)
            conditional_ei = gain * ndtr(z) + sigma * np.exp(-0.5 * z * z) / math.sqrt(
                2.0 * math.pi
            )
            conditional_ei = np.maximum(conditional_ei, 1e-12)
        return np.maximum(gate * conditional_ei, 1e-12)


class Optimizer:
    def __init__(self, artifact_dir: str, seed: int, device_name: str):
        seed_all(seed)
        self.seed = int(seed)
        self.device = cuda_device(device_name)
        payload = torch.load(
            Path(artifact_dir) / "selfies_vae.pt", map_location="cpu", weights_only=False
        )
        self.vocab = Vocabulary(payload["tokens"])
        self.model = SelfiesVAE(len(self.vocab)).to(self.device)
        self.model.load_state_dict(payload["state_dict"])
        self.model.eval()
        self.rng = np.random.default_rng(seed + 104729)
        self.torch_rng = torch.Generator(device=self.device)
        self.torch_rng.manual_seed(seed + 65537)
        self.smiles: list[str] = []
        self.scores: list[float] = []
        self.seen: set[str] = set()
        self.batch_number = 0

    def observe(self, rows: Sequence[dict[str, Any]]) -> None:
        for row in rows:
            raw = str(row.get("canonical_smiles", row["smiles"]))
            canonical = canonicalize(raw)
            if canonical is None or canonical in self.seen:
                continue
            self.seen.add(canonical)
            self.smiles.append(canonical)
            self.scores.append(float(row["score"]))

    def decode(self, latent: torch.Tensor, temperature: float = 0.9) -> list[Optional[str]]:
        ids = self.model.sample_ids(latent, self.torch_rng, temperature).cpu().numpy()
        result: list[Optional[str]] = []
        for row in ids:
            decoded = self.vocab.decode_ids(row)
            result.append(canonicalize(decoded) if decoded else None)
        return result

    def _p_cn_pool(self, surrogate: HurdleTanimotoGP) -> dict[str, float]:
        z = torch.randn((WALKERS, LATENT_DIM), generator=self.torch_rng, device=self.device)
        current_smiles = self.decode(z, 0.92)
        current_value = np.full(WALKERS, 1e-12, dtype=np.float64)
        valid_indices = [index for index, item in enumerate(current_smiles) if item is not None]
        if valid_indices:
            values = surrogate.acquisition([current_smiles[index] for index in valid_indices])
            current_value[valid_indices] = values
        pool: dict[str, float] = {}
        for _ in range(PCN_STEPS):
            noise = torch.randn(z.shape, generator=self.torch_rng, device=self.device)
            proposal_z = math.sqrt(1.0 - PCN_BETA**2) * z + PCN_BETA * noise
            proposal_smiles = self.decode(proposal_z, 0.88)
            proposal_value = np.full(WALKERS, 1e-12, dtype=np.float64)
            valid = [index for index, item in enumerate(proposal_smiles) if item is not None]
            if valid:
                values = surrogate.acquisition([proposal_smiles[index] for index in valid])
                proposal_value[valid] = values
            log_ratio = np.log(proposal_value) - np.log(current_value)
            accept = np.log(self.rng.random(WALKERS)) < np.minimum(0.0, log_ratio)
            mask = torch.as_tensor(accept, device=self.device).unsqueeze(1)
            z = torch.where(mask, proposal_z, z)
            for index in range(WALKERS):
                if accept[index]:
                    current_smiles[index] = proposal_smiles[index]
                    current_value[index] = proposal_value[index]
                item = current_smiles[index]
                if item is not None and item not in self.seen:
                    pool[item] = max(pool.get(item, 0.0), float(current_value[index]))
            if len(pool) >= POOL_TARGET:
                break
        return pool

    def _random_selfies_fill(self, output: list[str]) -> None:
        """Unbounded de novo SELFIES grammar fallback, never corpus retrieval."""
        usable = [token for token in self.vocab.tokens[3:] if token not in ("[nop]",)]
        attempts = 0
        while len(output) < 10 and attempts < 5000:
            attempts += 1
            length = int(self.rng.integers(3, 28))
            pieces = [usable[int(self.rng.integers(0, len(usable)))] for _ in range(length)]
            try:
                candidate = canonicalize(sf.decoder("".join(pieces)))
            except Exception:
                candidate = None
            if candidate and candidate not in self.seen and candidate not in output:
                output.append(candidate)

        # A SELFIES-valid constructive tail makes the protocol total even if a
        # weak VAE collapses. Length and heteroatom positions are generated,
        # not selected from a finite molecular library.
        nonce = self.batch_number * 10000
        while len(output) < 10:
            nonce += 1
            carbons = 3 + nonce % 37
            position = 1 + (nonce // 37) % max(1, carbons - 1)
            chain = ["[C]"] * carbons
            chain[position] = "[O]" if nonce % 2 else "[N]"
            candidate = canonicalize(sf.decoder("".join(chain)))
            if candidate and candidate not in self.seen and candidate not in output:
                output.append(candidate)

    def suggest(self) -> list[str]:
        surrogate = HurdleTanimotoGP(self.smiles, self.scores)
        pool = self._p_cn_pool(surrogate)
        ranked = sorted(pool, key=lambda item: (-pool[item], item))
        output: list[str] = []
        # Greedy Tanimoto diversity among high hurdle-EI pCN endpoints.
        fps: list[Any] = []
        for candidate in ranked:
            fp = fingerprint(candidate)
            if fps and max(DataStructs.BulkTanimotoSimilarity(fp, fps)) > 0.92:
                continue
            output.append(candidate)
            fps.append(fp)
            if len(output) == 10:
                break
        if len(output) < 10:
            for candidate in ranked:
                if candidate not in output:
                    output.append(candidate)
                if len(output) == 10:
                    break
        self._random_selfies_fill(output)
        self.batch_number += 1
        log(
            "batch=%d observations=%d gate_active=%s positives=%d pcn_pool=%d"
            % (
                self.batch_number,
                len(self.smiles),
                surrogate.gate_active,
                int(np.sum(np.asarray(self.scores) > 0.0)),
                len(pool),
            )
        )
        return output[:10]


def run_mode(args: argparse.Namespace) -> int:
    optimizer: Optional[Optimizer] = None
    for line in sys.stdin:
        if not line.strip():
            continue
        message = json.loads(line)
        kind = message.get("type")
        if kind == "stop":
            return 0
        if kind == "init":
            optimizer = Optimizer(
                message["artifact_dir"], int(message["seed"]), message["device"]
            )
            optimizer.observe(message["initial_observations"])
            suggestions = optimizer.suggest()
        elif kind == "observe":
            if optimizer is None:
                raise RuntimeError("observe received before init")
            optimizer.observe(message.get("accepted", []))
            if int(message.get("budget_remaining", 0)) <= 0:
                continue
            suggestions = optimizer.suggest()
        else:
            raise ValueError(f"unknown protocol message: {kind!r}")
        sys.stdout.write(json.dumps({"type": "suggest", "smiles": suggestions}) + "\n")
        sys.stdout.flush()
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="mode", required=True)
    prepare = sub.add_parser("prepare")
    prepare.add_argument("--corpus", required=True)
    prepare.add_argument("--artifact-dir", required=True)
    prepare.add_argument("--seed", type=int, required=True)
    prepare.add_argument("--device", required=True)
    run = sub.add_parser("run")
    run.add_argument("--artifact-dir", required=True)
    run.add_argument("--device", required=True)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.mode == "prepare":
        return prepare_mode(args)
    return run_mode(args)


if __name__ == "__main__":
    raise SystemExit(main())
