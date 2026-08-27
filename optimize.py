#!/usr/bin/env python3
"""COWBOYS with a BARK posterior over fragment/descriptor tree kernels."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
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
from rdkit.Chem import BRICS, Crippen, Descriptors, Lipinski, rdMolDescriptors
from torch import nn
from torch.nn import functional as F


RDLogger.DisableLog("rdApp.*")

PAD = "<pad>"
BOS = "<bos>"
EOS = "<eos>"
UNK = "<unk>"
FRAGMENT_DIM = 256
DESCRIPTOR_DIM = 12
INELIGIBLE_LOG_TARGET = -math.inf
PROPOSAL_BATCH_SIZE = 10
BATCH_PCN_CHAINS = 4
BATCH_PCN_STEPS = 42
DECODER_DRAWS = 4
DECODER_TEMPERATURE = 0.85
SCOUT_POOL_TARGET = 48
SCOUT_POOL_ROUNDS = 6
SCOUT_ROUND_SIZE = 160
INITIAL_BATCH_TRIALS = 8
MAX_VALUE_SAMPLES = 5


def diagnostic(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(6)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = True


def cuda_device(public_device: str) -> torch.device:
    if public_device != "cuda":
        raise ValueError("this candidate requires --device cuda")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    return torch.device("cuda:0")


def metropolis_accept(
    log_uniform: np.ndarray,
    proposal_log_target: np.ndarray,
    current_log_target: np.ndarray,
    proposal_eligible: np.ndarray,
) -> np.ndarray:
    """Apply an MH test without imposing a finite floor on the log target.

    Invalid or already-attempted states use negative infinity, while every
    eligible state keeps its full finite LogPI.  This distinction makes a
    finite eligible proposal an automatic replacement for an ineligible
    current state without allowing an ineligible proposal into a chain.
    """
    if not (
        log_uniform.shape
        == proposal_log_target.shape
        == current_log_target.shape
        == proposal_eligible.shape
    ):
        raise ValueError("MH arrays must have identical shapes")
    proposal_valid = proposal_eligible & np.isfinite(proposal_log_target)
    accepted = proposal_valid & np.isneginf(current_log_target)
    comparable = proposal_valid & np.isfinite(current_log_target)
    accepted[comparable] = log_uniform[comparable] < (
        proposal_log_target[comparable] - current_log_target[comparable]
    )
    return accepted


class SelfiesVAE(nn.Module):
    """Small sequence VAE whose decoder supplies the COWBOYS prior."""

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
        self.decoder = nn.GRU(embedding_dim, hidden_dim, batch_first=True)
        self.output = nn.Linear(hidden_dim, vocab_size)
        self.latent_dim = latent_dim

    def encode(
        self, sequences: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        embedded = self.embedding(sequences)
        encoded, _ = self.encoder(embedded)
        gather_at = (lengths - 1).clamp_min(0).view(-1, 1, 1)
        gather_at = gather_at.expand(-1, 1, encoded.shape[-1])
        last = encoded.gather(1, gather_at).squeeze(1)
        return self.to_mu(last), self.to_logvar(last).clamp(-8.0, 6.0)

    def forward(
        self, sequences: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mu, logvar = self.encode(sequences, lengths)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        hidden = torch.tanh(self.latent_to_hidden(z)).unsqueeze(0)
        decoded, _ = self.decoder(self.embedding(sequences[:, :-1]), hidden)
        return self.output(decoded), mu, logvar

    @torch.inference_mode()
    def decode_ids(
        self,
        z: torch.Tensor,
        max_len: int,
        bos_id: int,
        eos_id: int,
        banned_ids: Iterable[int],
        stochastic: bool = False,
        temperature: float = 1.0,
    ) -> list[list[int]]:
        batch = z.shape[0]
        hidden = torch.tanh(self.latent_to_hidden(z)).unsqueeze(0)
        current = torch.full((batch,), bos_id, dtype=torch.long, device=z.device)
        finished = torch.zeros(batch, dtype=torch.bool, device=z.device)
        generated: list[torch.Tensor] = []
        banned = list(banned_ids)
        for step in range(max_len - 1):
            decoded, hidden = self.decoder(self.embedding(current)[:, None, :], hidden)
            logits = self.output(decoded[:, 0, :])
            logits[:, banned] = -torch.inf
            if step < 2:
                logits[:, eos_id] = -torch.inf
            if stochastic:
                width = min(12, logits.shape[-1])
                values, indices = torch.topk(logits / max(temperature, 0.2), width, dim=-1)
                choice = torch.multinomial(torch.softmax(values, dim=-1), 1).squeeze(1)
                nxt = indices.gather(1, choice[:, None]).squeeze(1)
            else:
                nxt = logits.argmax(dim=-1)
            nxt = torch.where(finished, torch.full_like(nxt, eos_id), nxt)
            generated.append(nxt)
            finished = finished | (nxt == eos_id)
            current = nxt
        matrix = torch.stack(generated, dim=1).cpu().numpy()
        output: list[list[int]] = []
        for row in matrix:
            tokens: list[int] = []
            for value in row.tolist():
                if value == eos_id:
                    break
                tokens.append(int(value))
            output.append(tokens)
        return output


def reservoir_smiles(corpus: Path, limit: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    reservoir: list[str] = []
    with corpus.open("r", encoding="utf-8") as handle:
        for index, raw in enumerate(handle):
            smiles = raw.strip()
            if not smiles:
                continue
            if len(reservoir) < limit:
                reservoir.append(smiles)
            else:
                replacement = rng.randrange(index + 1)
                if replacement < limit:
                    reservoir[replacement] = smiles
    return reservoir


def prepare_mode(corpus: Path, artifact_dir: Path, seed: int, device_name: str) -> None:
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

    token_lengths = np.asarray([len(tokens) for tokens in tokenized], dtype=np.int32)
    max_len = int(np.quantile(token_lengths, 0.99)) + 2
    max_len = min(80, max(32, max_len))
    tokenized = [tokens for tokens in tokenized if len(tokens) <= max_len - 2]
    vocab = [PAD, BOS, EOS, UNK] + sorted(frequencies)
    token_to_id = {token: index for index, token in enumerate(vocab)}

    matrix = np.full((len(tokenized), max_len), token_to_id[PAD], dtype=np.int64)
    lengths = np.empty(len(tokenized), dtype=np.int64)
    for row, tokens in enumerate(tokenized):
        ids = [token_to_id[BOS]] + [token_to_id.get(t, token_to_id[UNK]) for t in tokens]
        ids.append(token_to_id[EOS])
        matrix[row, : len(ids)] = ids
        lengths[row] = len(ids)

    config = {
        "vocab_size": len(vocab),
        "embedding_dim": 128,
        "hidden_dim": 256,
        "latent_dim": 64,
        "max_len": max_len,
    }
    model = SelfiesVAE(
        config["vocab_size"],
        config["embedding_dim"],
        config["hidden_dim"],
        config["latent_dim"],
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2.0e-3, weight_decay=1.0e-5)
    rng = np.random.default_rng(seed)
    batch_size = 256
    batches_per_epoch = max(1, math.ceil(len(matrix) / batch_size))
    train_steps = max(1_000, min(1_500, 8 * batches_per_epoch))
    model.train()
    for step in range(train_steps):
        indices = rng.integers(0, len(matrix), size=batch_size)
        sequences = torch.as_tensor(matrix[indices], dtype=torch.long, device=device)
        batch_lengths = torch.as_tensor(lengths[indices], dtype=torch.long, device=device)
        logits, mu, logvar = model(sequences, batch_lengths)
        reconstruction = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            sequences[:, 1:].reshape(-1),
            ignore_index=token_to_id[PAD],
        )
        kl = -0.5 * torch.mean(torch.sum(1.0 + logvar - mu.square() - logvar.exp(), dim=1))
        beta = 0.005 + 0.045 * min(1.0, step / 600.0)
        loss = reconstruction + beta * kl
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        if (step + 1) % 250 == 0:
            diagnostic(
                f"vae step={step + 1}/{train_steps} reconstruction={reconstruction.item():.4f} "
                f"kl={kl.item():.4f}"
            )

    state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    torch.save({"config": config, "state_dict": state}, artifact_dir / "selfies_vae.pt")
    (artifact_dir / "vocab.json").write_text(
        json.dumps(vocab, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    (artifact_dir / "training.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "seed": seed,
                "corpus_examples": len(tokenized),
                "training_steps": train_steps,
                "max_len": max_len,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n",
        encoding="utf-8",
    )
    diagnostic(f"prepared SELFIES-VAE from {len(tokenized)} unlabeled molecules")


def canonicalize(smiles: str) -> tuple[str, Chem.Mol] | None:
    try:
        molecule = Chem.MolFromSmiles(smiles)
    except Exception:
        return None
    if molecule is None or molecule.GetNumHeavyAtoms() < 2:
        return None
    canonical = Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)
    return canonical, molecule


def molecule_features(molecule: Chem.Mol) -> np.ndarray:
    values = np.zeros(FRAGMENT_DIM + DESCRIPTOR_DIM, dtype=np.float64)
    try:
        fragments = BRICS.BRICSDecompose(molecule, returnMols=False)
    except Exception:
        fragments = {Chem.MolToSmiles(molecule, canonical=True)}
    for fragment in fragments:
        digest = hashlib.blake2b(str(fragment).encode("utf-8"), digest_size=8).digest()
        values[int.from_bytes(digest, "little") % FRAGMENT_DIM] = 1.0
    descriptor_values = np.asarray(
        [
            Descriptors.MolWt(molecule),
            Crippen.MolLogP(molecule),
            rdMolDescriptors.CalcTPSA(molecule),
            Lipinski.NumHDonors(molecule),
            Lipinski.NumHAcceptors(molecule),
            Lipinski.NumRotatableBonds(molecule),
            Lipinski.NumAromaticRings(molecule),
            Lipinski.RingCount(molecule),
            rdMolDescriptors.CalcFractionCSP3(molecule),
            molecule.GetNumHeavyAtoms(),
            Lipinski.NHOHCount(molecule),
            Lipinski.NOCount(molecule),
        ],
        dtype=np.float64,
    )
    values[FRAGMENT_DIM:] = np.nan_to_num(descriptor_values, nan=0.0, posinf=1e3, neginf=-1e3)
    return values


@dataclass(frozen=True)
class LatentScout:
    """One valid, unseen canonical decoder output tied to its latent."""

    latent: torch.Tensor
    smiles: str
    features: np.ndarray


@dataclass(frozen=True)
class DecoderOutcome:
    """One canonical, candidate-valid draw from a decoder coordinate."""

    smiles: str
    features: np.ndarray


@dataclass
class CoordinateBatchState:
    """Persistent ten-coordinate latent state and its fixed MC supports."""

    latents: torch.Tensor
    smiles: list[str]
    features: np.ndarray
    decoder_supports: list[list[DecoderOutcome]]


# A tree is either None (a leaf) or (feature, threshold, left, right).
Tree = Any


def tree_signature(tree: Tree) -> tuple[Any, ...]:
    if tree is None:
        return ("leaf",)
    feature, threshold, left, right = tree
    return (
        int(feature),
        round(float(threshold), 8),
        tree_signature(left),
        tree_signature(right),
    )


def leaf_ids(tree: Tree, features: np.ndarray) -> np.ndarray:
    output = np.zeros(features.shape[0], dtype=np.int32)

    def descend(node: Tree, rows: np.ndarray, leaf_code: int) -> None:
        if len(rows) == 0:
            return
        if node is None:
            output[rows] = leaf_code
            return
        feature, threshold, left, right = node
        goes_left = features[rows, int(feature)] <= float(threshold)
        descend(left, rows[goes_left], leaf_code * 2 + 1)
        descend(right, rows[~goes_left], leaf_code * 2 + 2)

    descend(tree, np.arange(features.shape[0]), 0)
    return output


def feature_relevance(features: np.ndarray, targets: np.ndarray) -> np.ndarray:
    centered_y = targets - targets.mean()
    centered_x = features - features.mean(axis=0, keepdims=True)
    numerator = np.abs(centered_x.T @ centered_y)
    denominator = np.sqrt(np.sum(np.square(centered_x), axis=0) * np.sum(np.square(centered_y)))
    relevance = np.divide(numerator, denominator + 1e-12)
    relevance[~np.isfinite(relevance)] = 0.0
    return relevance


def build_tree_bank(
    features: np.ndarray, targets: np.ndarray, rng: np.random.Generator, size: int = 48
) -> list[Tree]:
    relevance = feature_relevance(features, targets)
    varying = np.flatnonzero(np.ptp(features, axis=0) > 1e-10)
    if len(varying) == 0:
        return [None]
    weights = relevance[varying] + 0.03
    weights = weights / weights.sum()

    def split_threshold(rows: np.ndarray, feature: int) -> float | None:
        unique = np.unique(features[rows, feature])
        if len(unique) < 2:
            return None
        if len(unique) > 24:
            quantiles = np.quantile(unique, np.linspace(0.1, 0.9, 9))
            unique = np.unique(quantiles)
        cut = int(rng.integers(1, len(unique)))
        return float((unique[cut - 1] + unique[cut]) / 2.0)

    def grow(rows: np.ndarray, depth: int, force: bool = False) -> Tree:
        # The alpha=0.95, beta=2 depth prior is the official BARK default.
        split_probability = 0.95 / ((1.0 + depth) ** 2.0)
        if depth >= 3 or len(rows) < 6 or (not force and rng.random() > split_probability):
            return None
        for _ in range(16):
            feature = int(rng.choice(varying, p=weights))
            threshold = split_threshold(rows, feature)
            if threshold is None:
                continue
            mask = features[rows, feature] <= threshold
            if mask.sum() < 2 or (~mask).sum() < 2:
                continue
            return (
                feature,
                threshold,
                grow(rows[mask], depth + 1),
                grow(rows[~mask], depth + 1),
            )
        return None

    bank: list[Tree] = [None]
    signatures = {tree_signature(None)}
    # Ensure the best marginal fragment/descriptor splits are represented.
    for feature in varying[np.argsort(relevance[varying])[-12:]]:
        threshold = split_threshold(np.arange(len(features)), int(feature))
        if threshold is not None:
            tree = (int(feature), threshold, None, None)
            signature = tree_signature(tree)
            if signature not in signatures:
                bank.append(tree)
                signatures.add(signature)
    attempts = 0
    while len(bank) < size and attempts < size * 30:
        attempts += 1
        tree = grow(np.arange(len(features)), 0, force=True)
        signature = tree_signature(tree)
        if signature not in signatures:
            bank.append(tree)
            signatures.add(signature)
    return bank


class BarkPosterior:
    """MCMC samples of GP kernels induced by shallow tree agreement."""

    def __init__(self) -> None:
        self.trees: list[Tree] = []
        self.train_leaf_ids: np.ndarray | None = None
        self.samples: list[tuple[np.ndarray, torch.Tensor, torch.Tensor]] = []
        self.descriptor_mean = np.zeros(DESCRIPTOR_DIM)
        self.descriptor_scale = np.ones(DESCRIPTOR_DIM)
        self.target_mean = 0.0
        self.target_scale = 1.0
        self.best_target = 0.0
        self.best_standardized = 0.0
        self.noise = 0.05
        self.device = torch.device("cpu")

    @classmethod
    def fit(
        cls,
        raw_features: np.ndarray,
        targets: np.ndarray,
        rng: np.random.Generator,
        device: torch.device,
    ) -> "BarkPosterior":
        result = cls()
        result.device = device
        result.descriptor_mean = raw_features[:, FRAGMENT_DIM:].mean(axis=0)
        result.descriptor_scale = raw_features[:, FRAGMENT_DIM:].std(axis=0)
        result.descriptor_scale[result.descriptor_scale < 1e-8] = 1.0
        features = raw_features.copy()
        features[:, FRAGMENT_DIM:] = (
            features[:, FRAGMENT_DIM:] - result.descriptor_mean
        ) / result.descriptor_scale
        result.target_mean = float(targets.mean())
        result.target_scale = max(float(targets.std()), 0.05)
        standardized_y = (targets - result.target_mean) / result.target_scale
        result.best_target = float(targets.max())
        result.best_standardized = (
            result.best_target - result.target_mean
        ) / result.target_scale

        result.trees = build_tree_bank(features, standardized_y, rng)
        result.train_leaf_ids = np.stack(
            [leaf_ids(tree, features) for tree in result.trees], axis=0
        )
        leaf_tensor = torch.as_tensor(result.train_leaf_ids, device=device)
        agreements = (leaf_tensor[:, :, None] == leaf_tensor[:, None, :]).to(torch.float64)
        y_tensor = torch.as_tensor(standardized_y, dtype=torch.float64, device=device)[:, None]
        identity = torch.eye(len(targets), dtype=torch.float64, device=device)
        noise = 0.03 + 0.20 / max(len(targets), 10)
        result.noise = noise

        def factor(gram: torch.Tensor) -> tuple[float, torch.Tensor, torch.Tensor]:
            jitter = noise
            for _ in range(5):
                covariance = gram + jitter * identity
                chol, info = torch.linalg.cholesky_ex(covariance)
                if int(info.max().item()) == 0:
                    alpha = torch.cholesky_solve(y_tensor, chol)
                    log_likelihood = (
                        -0.5 * (y_tensor.T @ alpha).squeeze()
                        - torch.log(torch.diagonal(chol)).sum()
                        - 0.5 * len(targets) * math.log(2.0 * math.pi)
                    )
                    return float(log_likelihood.item()), chol, alpha
                jitter *= 10.0
            raise RuntimeError("BARK kernel was not positive definite")

        forest_size = 12
        state = rng.integers(0, len(result.trees), size=forest_size, dtype=np.int64)
        gram = agreements[state].mean(dim=0)
        current_lp, current_chol, current_alpha = factor(gram)
        warmup = 20
        num_samples = 5
        steps_per_sample = 5
        total_steps = warmup + num_samples * steps_per_sample
        accepted = 0
        for step in range(total_steps):
            position = int(rng.integers(0, forest_size))
            replacement = int(rng.integers(0, len(result.trees)))
            proposal = state.copy()
            proposal[position] = replacement
            proposal_gram = gram + (
                agreements[replacement] - agreements[int(state[position])]
            ) / forest_size
            proposal_lp, proposal_chol, proposal_alpha = factor(proposal_gram)
            if math.log(max(float(rng.random()), 1e-300)) < proposal_lp - current_lp:
                state = proposal
                gram = proposal_gram
                current_lp = proposal_lp
                current_chol = proposal_chol
                current_alpha = proposal_alpha
                accepted += 1
            if step >= warmup and (step - warmup + 1) % steps_per_sample == 0:
                result.samples.append(
                    (state.copy(), current_chol.clone(), current_alpha.clone())
                )
        diagnostic(
            f"BARK labels={len(targets)} trees={len(result.trees)} "
            f"mcmc_acceptance={accepted / total_steps:.3f}"
        )
        return result

    def normalize_features(self, raw_features: np.ndarray) -> np.ndarray:
        features = raw_features.copy()
        features[:, FRAGMENT_DIM:] = (
            features[:, FRAGMENT_DIM:] - self.descriptor_mean
        ) / self.descriptor_scale
        return features

    def standardized_posterior_moments(
        self, raw_features: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Moment-match the fully Bayesian BARK posterior at joint queries.

        LogPI below continues to average the five sampled posteriors in the
        log domain.  The joint moment match is used only by the conditional
        GIBBON contribution, where both within-forest correlation and
        between-forest structure uncertainty must remain visible.
        """
        if self.train_leaf_ids is None or not self.samples:
            raise RuntimeError("BARK posterior is not fitted")
        features = self.normalize_features(raw_features)
        candidate_leaf_ids = np.stack(
            [leaf_ids(tree, features) for tree in self.trees], axis=0
        )
        sample_means: list[torch.Tensor] = []
        sample_covariances: list[torch.Tensor] = []
        query_count = len(features)
        for forest, chol, alpha in self.samples:
            cross = np.zeros(
                (query_count, self.train_leaf_ids.shape[1]), dtype=np.float64
            )
            query_gram = np.zeros((query_count, query_count), dtype=np.float64)
            for tree_index in forest:
                tree_leaves = candidate_leaf_ids[int(tree_index)]
                cross += (
                    tree_leaves[:, None]
                    == self.train_leaf_ids[int(tree_index), None, :]
                )
                query_gram += tree_leaves[:, None] == tree_leaves[None, :]
            cross /= len(forest)
            query_gram /= len(forest)
            kernel = torch.as_tensor(
                cross, dtype=torch.float64, device=self.device
            )
            prior = torch.as_tensor(
                query_gram, dtype=torch.float64, device=self.device
            )
            mean = (kernel @ alpha).squeeze(1)
            solved = torch.linalg.solve_triangular(chol, kernel.T, upper=False)
            covariance = prior - solved.T @ solved
            covariance = 0.5 * (covariance + covariance.T)
            sample_means.append(mean)
            sample_covariances.append(covariance)

        means = torch.stack(sample_means)
        mean = means.mean(dim=0)
        second_moment = torch.stack(
            [
                covariance + sample_mean[:, None] * sample_mean[None, :]
                for sample_mean, covariance in zip(means, sample_covariances)
            ]
        ).mean(dim=0)
        covariance = second_moment - mean[:, None] * mean[None, :]
        covariance = 0.5 * (covariance + covariance.T)
        diagonal = torch.diagonal(covariance)
        covariance = covariance - torch.diag(diagonal) + torch.diag(
            diagonal.clamp_min(1e-9)
        )
        return mean.cpu().numpy(), covariance.cpu().numpy()

    def log_probability_of_improvement(self, raw_features: np.ndarray) -> np.ndarray:
        if self.train_leaf_ids is None or not self.samples:
            raise RuntimeError("BARK posterior is not fitted")
        features = self.normalize_features(raw_features)
        candidate_leaf_ids = np.stack(
            [leaf_ids(tree, features) for tree in self.trees], axis=0
        )
        log_probabilities: list[torch.Tensor] = []
        for forest, chol, alpha in self.samples:
            cross = np.zeros((len(features), self.train_leaf_ids.shape[1]), dtype=np.float64)
            for tree_index in forest:
                cross += (
                    candidate_leaf_ids[int(tree_index), :, None]
                    == self.train_leaf_ids[int(tree_index), None, :]
                )
            cross /= len(forest)
            kernel = torch.as_tensor(cross, dtype=torch.float64, device=self.device)
            standardized_mean = (kernel @ alpha).squeeze(1)
            solved = torch.linalg.solve_triangular(chol, kernel.T, upper=False)
            standardized_variance = (1.0 - solved.square().sum(dim=0)).clamp_min(1e-8)
            # Evaluate PI in the oracle's raw target units.  log_ndtr remains
            # ordered deep into the Gaussian tail where 0.5 * (1 + erf(.))
            # cancels to zero, and log-sum-exp averages posterior samples
            # without introducing a shared probability floor.
            raw_mean = self.target_mean + self.target_scale * standardized_mean
            raw_stddev = self.target_scale * standardized_variance.sqrt()
            z_value = (raw_mean - self.best_target - 0.01) / raw_stddev
            log_probabilities.append(torch.special.log_ndtr(z_value))
        posterior_log_pi = torch.logsumexp(
            torch.stack(log_probabilities), dim=0
        ) - math.log(len(log_probabilities))
        return posterior_log_pi.cpu().numpy()


def stable_log_ndtr(values: np.ndarray) -> np.ndarray:
    """Numerically stable standard-normal log CDF without probability floors."""
    array = np.asarray(values, dtype=np.float64)
    output = np.empty_like(array)
    for index, raw_value in enumerate(array.flat):
        value = float(raw_value)
        if value >= -10.0:
            output.flat[index] = math.log(
                0.5 * math.erfc(-value / math.sqrt(2.0))
            )
            continue
        inverse_square = 1.0 / (value * value)
        correction = (
            1.0
            - inverse_square
            + 3.0 * inverse_square**2
            - 15.0 * inverse_square**3
            + 105.0 * inverse_square**4
        )
        output.flat[index] = (
            -0.5 * value * value
            - math.log(-value)
            - 0.5 * math.log(2.0 * math.pi)
            + math.log(max(correction, 1e-12))
        )
    return output


def numpy_logsumexp(values: np.ndarray) -> float:
    """Scalar log-sum-exp that preserves an all-ineligible negative infinity."""
    array = np.asarray(values, dtype=np.float64)
    if not len(array):
        return -math.inf
    maximum = float(np.max(array))
    if not math.isfinite(maximum):
        return maximum
    return maximum + math.log(float(np.exp(array - maximum).sum()))


def gumbel_quantile(probability: float) -> float:
    return -math.log(-math.log(probability))


def sample_bark_maxima(
    posterior: BarkPosterior,
    scout_features: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Draw five max-value samples from BARK's scout-posterior marginals."""
    means, covariance = posterior.standardized_posterior_moments(scout_features)
    deviations = np.sqrt(np.maximum(np.diag(covariance), 1e-9))

    def log_max_cdf(value: float) -> float:
        standardized = (value - means) / deviations
        return float(stable_log_ndtr(standardized).sum())

    def solve_quantile(probability: float) -> float:
        target = math.log(probability)
        lower = min(
            float(np.min(means - 8.0 * deviations)),
            posterior.best_standardized - 8.0,
        )
        upper = max(
            float(np.max(means + 8.0 * deviations)),
            posterior.best_standardized + 8.0,
        )
        for _ in range(72):
            midpoint = 0.5 * (lower + upper)
            if log_max_cdf(midpoint) < target:
                lower = midpoint
            else:
                upper = midpoint
        return 0.5 * (lower + upper)

    q25 = solve_quantile(0.25)
    q75 = solve_quantile(0.75)
    denominator = gumbel_quantile(0.75) - gumbel_quantile(0.25)
    scale = max((q75 - q25) / denominator, 0.02)
    location = q25 - scale * gumbel_quantile(0.25)
    uniforms = np.clip(rng.random(MAX_VALUE_SAMPLES), 1e-9, 1.0 - 1e-9)
    samples = location - scale * np.log(-np.log(uniforms))
    return np.maximum(samples, posterior.best_standardized + 1e-4)


class BarkBatchInformation:
    """Conditional max-value information and correlation under BARK."""

    def __init__(
        self, posterior: BarkPosterior, maximum_samples: np.ndarray
    ) -> None:
        if len(maximum_samples) != MAX_VALUE_SAMPLES:
            raise ValueError("BARK batch information requires five maxima")
        self.posterior = posterior
        self.maximum_samples = np.asarray(maximum_samples, dtype=np.float64)

    @staticmethod
    def _correlation_log_determinant(correlation: np.ndarray) -> float:
        sign, log_determinant = np.linalg.slogdet(
            correlation + 1e-9 * np.eye(len(correlation), dtype=np.float64)
        )
        if sign > 0 and math.isfinite(float(log_determinant)):
            return float(log_determinant)
        eigenvalues = np.linalg.eigvalsh(correlation)
        return float(np.log(np.maximum(eigenvalues, 1e-12)).sum())

    def _components(
        self, features: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        means, latent_covariance = self.posterior.standardized_posterior_moments(
            features
        )
        latent_variances = np.maximum(np.diag(latent_covariance), 1e-9)
        observation_covariance = latent_covariance + self.posterior.noise * np.eye(
            len(features), dtype=np.float64
        )
        observation_variances = np.maximum(
            np.diag(observation_covariance), 1e-12
        )
        scales = np.sqrt(observation_variances)
        correlation = observation_covariance / np.outer(scales, scales)
        correlation = 0.5 * (correlation + correlation.T)
        np.fill_diagonal(correlation, 1.0)

        latent_deviations = np.sqrt(latent_variances)
        rho_squared = np.clip(
            latent_variances / observation_variances, 0.0, 1.0 - 1e-10
        )
        gamma = (
            self.maximum_samples[:, None] - means[None, :]
        ) / latent_deviations[None, :]
        gamma = np.clip(gamma, -10.0, 12.0)
        log_phi = -0.5 * np.square(gamma) - 0.5 * math.log(2.0 * math.pi)
        mills_ratio = np.exp(
            np.clip(log_phi - stable_log_ndtr(gamma), -30.0, 30.0)
        )
        entropy_fraction = 1.0 - rho_squared[None, :] * mills_ratio * (
            gamma + mills_ratio
        )
        entropy_fraction = np.clip(entropy_fraction, 1e-12, 1.0)
        point_information = -0.5 * np.log(entropy_fraction).mean(axis=0)
        return point_information, correlation

    def score(self, features: np.ndarray) -> float:
        point_information, correlation = self._components(features)
        return float(point_information.sum()) + 0.5 * (
            self._correlation_log_determinant(correlation)
        )

    def conditional_contributions(
        self, context_features: np.ndarray, candidate_features: np.ndarray
    ) -> np.ndarray:
        """Information gained by each candidate conditional on nine calls."""
        combined = np.concatenate((context_features, candidate_features), axis=0)
        point_information, correlation = self._components(combined)
        context_size = len(context_features)
        context_log_determinant = self._correlation_log_determinant(
            correlation[:context_size, :context_size]
        )
        contributions = np.empty(len(candidate_features), dtype=np.float64)
        context_indices = list(range(context_size))
        for row in range(len(candidate_features)):
            indices = [*context_indices, context_size + row]
            joint = correlation[np.ix_(indices, indices)]
            contributions[row] = point_information[context_size + row] + 0.5 * (
                self._correlation_log_determinant(joint)
                - context_log_determinant
            )
        return contributions


class IndependentCowboysOptimizer:
    def __init__(self, artifact_dir: Path, device: torch.device, seed: int) -> None:
        payload = torch.load(
            artifact_dir / "selfies_vae.pt", map_location=device, weights_only=False
        )
        config = payload["config"]
        self.vocab: list[str] = json.loads(
            (artifact_dir / "vocab.json").read_text(encoding="utf-8")
        )
        self.token_to_id = {token: index for index, token in enumerate(self.vocab)}
        self.model = SelfiesVAE(
            config["vocab_size"],
            config["embedding_dim"],
            config["hidden_dim"],
            config["latent_dim"],
        ).to(device)
        self.model.load_state_dict(payload["state_dict"])
        self.model.eval()
        self.max_len = int(config["max_len"])
        self.device = device
        self.rng = np.random.default_rng(seed)
        self.history_smiles: list[str] = []
        self.history_scores: list[float] = []
        self.observed: set[str] = set()
        self.attempted: set[str] = set()
        self.feature_cache: dict[str, np.ndarray] = {}
        self.posterior: BarkPosterior | None = None
        # The pCN state is persistent across oracle batches.  A state consists
        # of both a latent and one stochastic decoder draw; retaining both is
        # important because rejecting a joint proposal must retain the decoded
        # molecule whose acquisition value defined the current state.
        self.chain_latents: torch.Tensor | None = None
        self.chain_smiles: list[str | None] = []
        self.chain_scores = np.empty(0, dtype=np.float64)
        self.chain_betas = np.empty(0, dtype=np.float64)
        self.chain_stalls = np.empty(0, dtype=np.int32)
        self.batch_index = 0

    def feature(self, smiles: str) -> tuple[str, np.ndarray] | None:
        parsed = canonicalize(smiles)
        if parsed is None:
            return None
        canonical, molecule = parsed
        if canonical not in self.feature_cache:
            self.feature_cache[canonical] = molecule_features(molecule)
        return canonical, self.feature_cache[canonical]

    def add_observations(self, observations: Iterable[dict[str, Any]]) -> None:
        for item in observations:
            parsed = self.feature(str(item["smiles"]))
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

    def smiles_to_tensor(self, smiles: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        pad_id = self.token_to_id[PAD]
        matrix = np.full((len(smiles), self.max_len), pad_id, dtype=np.int64)
        lengths = np.empty(len(smiles), dtype=np.int64)
        for row, molecule in enumerate(smiles):
            try:
                tokens = list(sf.split_selfies(sf.encoder(molecule)))
            except Exception:
                tokens = []
            token_ids = [self.token_to_id[BOS]]
            token_ids.extend(
                self.token_to_id.get(token, self.token_to_id[UNK])
                for token in tokens[: self.max_len - 2]
            )
            token_ids.append(self.token_to_id[EOS])
            matrix[row, : len(token_ids)] = token_ids
            lengths[row] = len(token_ids)
        return (
            torch.as_tensor(matrix, dtype=torch.long, device=self.device),
            torch.as_tensor(lengths, dtype=torch.long, device=self.device),
        )

    @torch.inference_mode()
    def encode_smiles(self, smiles: list[str]) -> torch.Tensor:
        sequences, lengths = self.smiles_to_tensor(smiles)
        means, _ = self.model.encode(sequences, lengths)
        return means

    def decode_latents(
        self, latents: torch.Tensor, stochastic: bool = False, temperature: float = 1.0
    ) -> tuple[list[str | None], list[np.ndarray | None]]:
        ids = self.model.decode_ids(
            latents,
            self.max_len,
            self.token_to_id[BOS],
            self.token_to_id[EOS],
            (self.token_to_id[PAD], self.token_to_id[BOS], self.token_to_id[UNK]),
            stochastic=stochastic,
            temperature=temperature,
        )
        smiles_output: list[str | None] = []
        feature_output: list[np.ndarray | None] = []
        for row in ids:
            selfies_string = "".join(self.vocab[index] for index in row)
            try:
                smiles = sf.decoder(selfies_string)
            except Exception:
                smiles = ""
            parsed = self.feature(smiles)
            if parsed is None:
                smiles_output.append(None)
                feature_output.append(None)
            else:
                canonical, features = parsed
                smiles_output.append(canonical)
                feature_output.append(features)
        return smiles_output, feature_output

    def score_latents(
        self, latents: torch.Tensor, stochastic: bool = False, temperature: float = 1.0
    ) -> tuple[list[str | None], np.ndarray, list[np.ndarray | None]]:
        if self.posterior is None:
            raise RuntimeError("surrogate is not fitted")
        smiles, features = self.decode_latents(latents, stochastic, temperature)
        scores = np.full(len(smiles), INELIGIBLE_LOG_TARGET, dtype=np.float64)
        valid_indices = [index for index, value in enumerate(features) if value is not None]
        if valid_indices:
            feature_matrix = np.stack([features[index] for index in valid_indices])
            valid_scores = self.posterior.log_probability_of_improvement(feature_matrix)
            scores[np.asarray(valid_indices)] = valid_scores
        return smiles, scores, features

    def score_molecules(self, smiles: list[str | None]) -> np.ndarray:
        """Re-score persistent decoded states after the BARK posterior changes."""
        if self.posterior is None:
            raise RuntimeError("surrogate is not fitted")
        scores = np.full(len(smiles), INELIGIBLE_LOG_TARGET, dtype=np.float64)
        valid_indices: list[int] = []
        valid_features: list[np.ndarray] = []
        for index, molecule in enumerate(smiles):
            if molecule is None or molecule in self.attempted:
                continue
            features = self.feature_cache.get(molecule)
            if features is None:
                parsed = self.feature(molecule)
                if parsed is None:
                    continue
                _, features = parsed
            valid_indices.append(index)
            valid_features.append(features)
        if valid_indices:
            values = self.posterior.log_probability_of_improvement(np.stack(valid_features))
            scores[np.asarray(valid_indices)] = values
        return scores

    def unseen_target_scores(
        self, smiles: list[str | None], acquisition_scores: np.ndarray
    ) -> np.ndarray:
        """Restrict the chain target to molecules still eligible for evaluation."""
        scores = acquisition_scores.copy()
        for index, molecule in enumerate(smiles):
            if molecule is None or molecule in self.attempted:
                scores[index] = INELIGIBLE_LOG_TARGET
        return scores

    def initialize_chains(self, elite_latents: torch.Tensor, num_chains: int) -> None:
        """Create task-conditioned joint latent/decoder states around scored elites."""
        repeats = torch.arange(num_chains, device=self.device) % len(elite_latents)
        anchors = elite_latents[repeats]
        initial_beta = torch.linspace(
            0.16, 0.42, num_chains, dtype=anchors.dtype, device=self.device
        )[:, None]
        self.chain_latents = torch.sqrt(1.0 - initial_beta.square()) * anchors
        self.chain_latents = self.chain_latents + initial_beta * torch.randn_like(anchors)
        self.chain_smiles, scores, _ = self.score_latents(
            self.chain_latents, stochastic=True, temperature=0.85
        )
        self.chain_scores = self.unseen_target_scores(self.chain_smiles, scores)
        self.chain_betas = np.linspace(0.12, 0.52, num_chains, dtype=np.float64)
        self.chain_stalls = np.zeros(num_chains, dtype=np.int32)

    def rejuvenate_chains(self, elite_latents: torch.Tensor) -> int:
        """Offer stale chains acquisition-filtered pCN draws around current elites."""
        if self.chain_latents is None:
            raise RuntimeError("pCN population is not initialized")
        num_chains = len(self.chain_smiles)
        # Preserve most of the population.  Invalid, already-consumed, stalled,
        # and low-acquisition states receive first access to newly scored elites.
        priority = sorted(
            range(num_chains),
            key=lambda index: (
                self.chain_smiles[index] is None,
                self.chain_smiles[index] in self.attempted,
                int(self.chain_stalls[index]),
                -float(self.chain_scores[index]),
            ),
            reverse=True,
        )
        selected = np.asarray(priority[: max(1, num_chains // 4)], dtype=np.int64)
        anchor_rows = torch.as_tensor(
            (selected + self.batch_index) % len(elite_latents),
            dtype=torch.long,
            device=self.device,
        )
        anchors = elite_latents[anchor_rows]
        jump = torch.as_tensor(
            np.clip(self.chain_betas[selected], 0.22, 0.58),
            dtype=anchors.dtype,
            device=self.device,
        )[:, None]
        proposals = torch.sqrt(1.0 - jump.square()) * anchors
        proposals = proposals + jump * torch.randn_like(anchors)
        proposal_smiles, proposal_scores, _ = self.score_latents(
            proposals, stochastic=True, temperature=0.85
        )
        proposal_scores = self.unseen_target_scores(proposal_smiles, proposal_scores)
        log_uniform = np.log(np.maximum(self.rng.random(len(selected)), 1e-300))
        proposal_eligible = np.asarray(
            [
                molecule is not None and molecule not in self.attempted
                for molecule in proposal_smiles
            ],
            dtype=bool,
        )
        accepted = metropolis_accept(
            log_uniform,
            proposal_scores,
            self.chain_scores[selected],
            proposal_eligible,
        )
        for local_index in np.flatnonzero(accepted):
            chain = int(selected[int(local_index)])
            self.chain_latents[chain] = proposals[int(local_index)]
            self.chain_smiles[chain] = proposal_smiles[int(local_index)]
            self.chain_scores[chain] = proposal_scores[int(local_index)]
            self.chain_stalls[chain] = 0
        return int(accepted.sum())

    def transition_chains(
        self,
        records: dict[str, tuple[float, int]],
        steps: int,
        minimum_beta: float = 0.0,
    ) -> int:
        """Run augmented-state pCN and retain acquisition-filtered novel states."""
        if self.chain_latents is None:
            raise RuntimeError("pCN population is not initialized")
        num_chains = len(self.chain_smiles)
        accepted_total = 0
        for step in range(steps):
            active_betas = np.maximum(self.chain_betas, minimum_beta)
            beta_tensor = torch.as_tensor(
                active_betas, dtype=self.chain_latents.dtype, device=self.device
            )[:, None]
            proposal = torch.sqrt(1.0 - beta_tensor.square()) * self.chain_latents
            proposal = proposal + beta_tensor * torch.randn_like(self.chain_latents)
            # The decoder draw is part of the proposal state.  This removes the
            # greedy-decoder plateau while keeping the pCN prior-preserving move.
            proposal_smiles, proposal_scores, _ = self.score_latents(
                proposal, stochastic=True, temperature=0.85
            )
            proposal_scores = self.unseen_target_scores(proposal_smiles, proposal_scores)
            log_uniform = np.log(np.maximum(self.rng.random(num_chains), 1e-300))
            proposal_eligible = np.asarray(
                [
                    molecule is not None and molecule not in self.attempted
                    for molecule in proposal_smiles
                ],
                dtype=bool,
            )
            accepted = metropolis_accept(
                log_uniform,
                proposal_scores,
                self.chain_scores,
                proposal_eligible,
            )
            if accepted.any():
                accepted_tensor = torch.as_tensor(accepted, device=self.device)
                self.chain_latents[accepted_tensor] = proposal[accepted_tensor]
                for index in np.flatnonzero(accepted):
                    chain = int(index)
                    self.chain_smiles[chain] = proposal_smiles[chain]
                    self.chain_scores[chain] = proposal_scores[chain]
                accepted_total += int(accepted.sum())
            self.chain_stalls = np.where(accepted, 0, self.chain_stalls + 1).astype(np.int32)

            # Adapt only the normal population kernel.  Rejuvenation uses a
            # temporary lower bound on jump size without overwriting that state.
            if minimum_beta <= 0.0:
                adaptation = 0.5 * ((step + 1) ** -0.6) * (
                    accepted.astype(float) - 0.234
                )
                self.chain_betas = np.clip(
                    self.chain_betas * np.exp(adaptation), 0.03, 0.90
                )
            if step < 3:
                continue
            for chain, molecule in enumerate(self.chain_smiles):
                if molecule is None or molecule in self.attempted:
                    continue
                candidate = (float(self.chain_scores[chain]), chain)
                old = records.get(molecule)
                if old is None or candidate[0] > old[0]:
                    records[molecule] = candidate
        return accepted_total

    def suggest(self) -> list[str]:
        raw_features = np.stack([self.feature_cache[s] for s in self.history_smiles])
        targets = np.asarray(self.history_scores, dtype=np.float64)
        self.posterior = BarkPosterior.fit(raw_features, targets, self.rng, self.device)

        ranking = np.argsort(targets)[::-1]
        elite_smiles = [self.history_smiles[index] for index in ranking[: min(12, len(ranking))]]
        elite_latents = self.encode_smiles(elite_smiles)
        num_chains = 20
        rejuvenation_accepts = 0
        if self.chain_latents is None:
            self.initialize_chains(elite_latents, num_chains)
        else:
            # The BARK posterior changes after every observed batch, so scores
            # for persistent decoded states must be refreshed before MH tests.
            self.chain_scores = self.score_molecules(self.chain_smiles)
            rejuvenation_accepts = self.rejuvenate_chains(elite_latents)
        records: dict[str, tuple[float, int]] = {}
        accepted_total = self.transition_chains(records, steps=42)

        # A sparse trace is extended by acquisition-filtered, high-jump pCN
        # transitions of the same task-conditioned persistent population.  No
        # fixed-seed independent-prior candidate pool bypasses the chain target.
        rejuvenation_round = 0
        while len(records) < 40 and rejuvenation_round < 6:
            rejuvenation_round += 1
            accepted_total += self.transition_chains(
                records,
                steps=8,
                minimum_beta=min(0.84, 0.48 + 0.06 * rejuvenation_round),
            )

        if len(records) < 10:
            raise RuntimeError("SELFIES-VAE pCN could not construct ten unique valid molecules")

        ordered = sorted(records.items(), key=lambda item: item[1][0], reverse=True)
        chosen: list[str] = []
        used_chains: set[int] = set()
        for smiles, (_, chain) in ordered:
            if chain in used_chains:
                continue
            chosen.append(smiles)
            used_chains.add(chain)
            if len(chosen) == 10:
                break
        if len(chosen) < 10:
            for smiles, _ in ordered:
                if smiles not in chosen:
                    chosen.append(smiles)
                if len(chosen) == 10:
                    break
        self.attempted.update(chosen)
        self.batch_index += 1
        diagnostic(
            f"pCN labels={len(self.history_scores)} unique_trace={len(records)} "
            f"accepted={accepted_total} elite_rejuvenation={rejuvenation_accepts} "
            f"extension_rounds={rejuvenation_round} best={max(self.history_scores):.6f}"
        )
        return chosen


class CowboysOptimizer(IndependentCowboysOptimizer):
    """Tail-resolved BARK tilted persistent decoder-marginalized batches."""

    def __init__(self, artifact_dir: Path, device: torch.device, seed: int) -> None:
        super().__init__(artifact_dir, device, seed)
        self.batch_states: list[CoordinateBatchState] = []
        self.batch_betas = np.empty(
            (0, PROPOSAL_BATCH_SIZE), dtype=np.float64
        )
        self.generation_totals: Counter[str] = Counter()

    def posterior_log_pi(self, features: np.ndarray) -> np.ndarray:
        if self.posterior is None:
            raise RuntimeError("surrogate is not fitted")
        return self.posterior.log_probability_of_improvement(features)

    def batch_log_target(
        self, information: BarkBatchInformation, features: np.ndarray
    ) -> float:
        return float(
            self.posterior_log_pi(features).sum() + information.score(features)
        )

    def generated_scout_pool(
        self, elite_latents: torch.Tensor
    ) -> tuple[list[LatentScout], dict[str, int | float | str]]:
        """Create a bounded task-local scout support for maxima and initialization."""
        records: dict[str, LatentScout] = {}
        stats: dict[str, int | float | str] = {
            "scout_decode_attempts": 0,
            "scout_valid_decoder_draws": 0,
            "scout_valid_unseen": 0,
            "scout_pool_rounds": 0,
        }
        for round_index in range(SCOUT_POOL_ROUNDS):
            anchored_count = SCOUT_ROUND_SIZE // 2
            prior_count = SCOUT_ROUND_SIZE - anchored_count
            anchor_indices = (
                torch.arange(anchored_count, device=self.device)
                + round_index * anchored_count
                + self.batch_index
            ) % len(elite_latents)
            anchors = elite_latents[anchor_indices]
            beta = min(0.10 + 0.07 * round_index, 0.52)
            anchored = math.sqrt(1.0 - beta * beta) * anchors
            anchored = anchored + beta * torch.randn_like(anchors)
            prior = torch.randn(
                (prior_count, self.model.latent_dim), device=self.device
            )
            latents = torch.cat((anchored, prior), dim=0)
            smiles_rows, feature_rows = self.decode_latents(
                latents,
                stochastic=True,
                temperature=min(0.78 + 0.025 * round_index, 0.90),
            )
            stats["scout_pool_rounds"] = round_index + 1
            stats["scout_decode_attempts"] = int(
                stats["scout_decode_attempts"]
            ) + len(smiles_rows)
            for row, (smiles, features) in enumerate(
                zip(smiles_rows, feature_rows)
            ):
                if smiles is None or features is None:
                    continue
                stats["scout_valid_decoder_draws"] = int(
                    stats["scout_valid_decoder_draws"]
                ) + 1
                if smiles in self.attempted or smiles in records:
                    continue
                records[smiles] = LatentScout(
                    latents[row].detach().clone(), smiles, features
                )
            if len(records) >= SCOUT_POOL_TARGET:
                break
        stats["scout_valid_unseen"] = len(records)
        return list(records.values()), stats

    def initial_batch_states(
        self,
        pool: Sequence[LatentScout],
        information: BarkBatchInformation,
    ) -> list[CoordinateBatchState]:
        """Build valid ten-coordinate states under the same coupled target."""
        if len(pool) < PROPOSAL_BATCH_SIZE:
            return []
        features = np.stack([entry.features for entry in pool])
        log_pi = self.posterior_log_pi(features)
        deterministic = np.argsort(log_pi)[-PROPOSAL_BATCH_SIZE:]
        states: list[CoordinateBatchState] = []
        for chain in range(BATCH_PCN_CHAINS):
            candidate_rows: list[np.ndarray] = []
            if chain == 0:
                candidate_rows.append(deterministic)
            for _ in range(INITIAL_BATCH_TRIALS):
                randomized = log_pi + self.rng.gumbel(size=len(pool))
                candidate_rows.append(
                    np.argsort(randomized)[-PROPOSAL_BATCH_SIZE:]
                )
            selected = max(
                candidate_rows,
                key=lambda rows: self.batch_log_target(
                    information, features[rows]
                ),
            )
            entries = [pool[int(index)] for index in selected]
            states.append(
                CoordinateBatchState(
                    latents=torch.stack([entry.latent for entry in entries]),
                    smiles=[entry.smiles for entry in entries],
                    features=np.stack([entry.features for entry in entries]),
                    decoder_supports=[
                        [DecoderOutcome(entry.smiles, entry.features)]
                        for entry in entries
                    ],
                )
            )
        return states

    def draw_decoder_supports(
        self, latents: Sequence[torch.Tensor], draws: int
    ) -> tuple[list[list[DecoderOutcome]], int, int]:
        supports: list[list[DecoderOutcome]] = [[] for _ in latents]
        decoder_rows = [latent for latent in latents for _ in range(draws)]
        if not decoder_rows:
            return supports, 0, 0
        smiles_rows, feature_rows = self.decode_latents(
            torch.stack(decoder_rows),
            stochastic=True,
            temperature=DECODER_TEMPERATURE,
        )
        valid = 0
        for row, (smiles, features) in enumerate(
            zip(smiles_rows, feature_rows)
        ):
            if smiles is None or features is None:
                continue
            supports[row // draws].append(DecoderOutcome(smiles, features))
            valid += 1
        return supports, len(decoder_rows), valid

    def complete_initial_decoder_supports(
        self, states: Sequence[CoordinateBatchState]
    ) -> tuple[int, int]:
        coordinates = [
            state.latents[coordinate]
            for state in states
            for coordinate in range(PROPOSAL_BATCH_SIZE)
        ]
        supports, attempts, valid = self.draw_decoder_supports(
            coordinates, DECODER_DRAWS - 1
        )
        for request, extra in enumerate(supports):
            chain = request // PROPOSAL_BATCH_SIZE
            coordinate = request % PROPOSAL_BATCH_SIZE
            states[chain].decoder_supports[coordinate].extend(extra)
        return attempts, valid

    def conditional_decoder_scores(
        self,
        state: CoordinateBatchState,
        coordinate: int,
        outcomes: Sequence[DecoderOutcome],
        information: BarkBatchInformation,
    ) -> tuple[list[DecoderOutcome], np.ndarray]:
        context_names = {
            smiles
            for index, smiles in enumerate(state.smiles)
            if index != coordinate
        }
        eligible = [
            outcome
            for outcome in outcomes
            if outcome.smiles not in self.attempted
            and outcome.smiles not in context_names
        ]
        if not eligible:
            return [], np.empty(0, dtype=np.float64)
        context_features = np.delete(state.features, coordinate, axis=0)
        candidate_features = np.stack(
            [outcome.features for outcome in eligible]
        )
        log_pi = self.posterior_log_pi(candidate_features)
        conditional_information = information.conditional_contributions(
            context_features, candidate_features
        )
        return eligible, log_pi + conditional_information

    @staticmethod
    def decoder_log_mean_target(scores: np.ndarray) -> float:
        """MC log mean with invalid/ineligible draws retaining zero mass."""
        return numpy_logsumexp(scores) - math.log(DECODER_DRAWS)

    def select_outcome(
        self, outcomes: Sequence[DecoderOutcome], scores: np.ndarray
    ) -> DecoderOutcome:
        normalizer = numpy_logsumexp(scores)
        weights = np.exp(scores - normalizer)
        weights /= weights.sum()
        return outcomes[int(self.rng.choice(len(outcomes), p=weights))]

    def repair_persistent_states(
        self, information: BarkBatchInformation
    ) -> tuple[int, int, int]:
        """Repair only consumed coordinates; all other MC states persist."""
        requests: list[tuple[int, int]] = []
        latents: list[torch.Tensor] = []
        for chain, state in enumerate(self.batch_states):
            for coordinate, smiles in enumerate(state.smiles):
                duplicated = state.smiles.count(smiles) > 1
                if smiles in self.attempted or duplicated:
                    requests.append((chain, coordinate))
                    latents.append(state.latents[coordinate])
        supports, attempts, valid = self.draw_decoder_supports(
            latents, DECODER_DRAWS
        )
        repaired = 0
        for request, support in zip(requests, supports):
            chain, coordinate = request
            state = self.batch_states[chain]
            state.decoder_supports[coordinate] = support
            eligible, scores = self.conditional_decoder_scores(
                state, coordinate, support, information
            )
            if not eligible:
                continue
            selected = self.select_outcome(eligible, scores)
            state.smiles[coordinate] = selected.smiles
            state.features[coordinate] = selected.features
            repaired += 1
        return attempts, valid, repaired

    def archive_state(
        self,
        state: CoordinateBatchState,
        information: BarkBatchInformation,
        records: dict[tuple[str, ...], float],
    ) -> None:
        canonical = tuple(state.smiles)
        if (
            len(canonical) != PROPOSAL_BATCH_SIZE
            or len(set(canonical)) != PROPOSAL_BATCH_SIZE
            or any(smiles in self.attempted for smiles in canonical)
        ):
            return
        score = self.batch_log_target(information, state.features)
        previous = records.get(canonical)
        if previous is None or score > previous:
            records[canonical] = score

    def transition_batch_states(
        self,
        information: BarkBatchInformation,
        records: dict[tuple[str, ...], float],
    ) -> dict[str, Any]:
        accepted_total = 0
        proposed_total = 0
        infeasible = 0
        decoder_draws = 0
        valid_decoder_draws = 0
        marginal_targets: list[float] = []
        for state in self.batch_states:
            self.archive_state(state, information, records)

        for step in range(BATCH_PCN_STEPS):
            coordinates: list[int] = []
            proposal_latents: list[torch.Tensor] = []
            for chain, state in enumerate(self.batch_states):
                coordinate = (
                    step + chain + self.batch_index
                ) % PROPOSAL_BATCH_SIZE
                beta = float(self.batch_betas[chain, coordinate])
                proposal = math.sqrt(1.0 - beta * beta) * state.latents[
                    coordinate
                ]
                proposal = proposal + beta * torch.randn_like(proposal)
                coordinates.append(coordinate)
                proposal_latents.append(proposal)
            proposal_supports, attempts, valid = self.draw_decoder_supports(
                proposal_latents, DECODER_DRAWS
            )
            decoder_draws += attempts
            valid_decoder_draws += valid

            for chain, state in enumerate(self.batch_states):
                coordinate = coordinates[chain]
                current_eligible, current_scores = self.conditional_decoder_scores(
                    state,
                    coordinate,
                    state.decoder_supports[coordinate],
                    information,
                )
                proposal_eligible, proposal_scores = self.conditional_decoder_scores(
                    state,
                    coordinate,
                    proposal_supports[chain],
                    information,
                )
                current_target = self.decoder_log_mean_target(current_scores)
                proposal_target = self.decoder_log_mean_target(proposal_scores)
                if math.isfinite(current_target):
                    marginal_targets.append(current_target)
                if math.isfinite(proposal_target):
                    marginal_targets.append(proposal_target)
                proposed_total += 1
                if not math.isfinite(proposal_target):
                    infeasible += 1
                    accepted = False
                else:
                    accepted = bool(
                        metropolis_accept(
                            np.asarray(
                                [math.log(max(float(self.rng.random()), 1e-300))]
                            ),
                            np.asarray([proposal_target]),
                            np.asarray([current_target]),
                            np.asarray([True]),
                        )[0]
                    )
                if accepted:
                    selected = self.select_outcome(
                        proposal_eligible, proposal_scores
                    )
                    state.latents[coordinate] = proposal_latents[chain]
                    state.smiles[coordinate] = selected.smiles
                    state.features[coordinate] = selected.features
                    state.decoder_supports[coordinate] = proposal_supports[chain]
                    accepted_total += 1
                learning_rate = 0.36 * ((step + 1) ** -0.6)
                self.batch_betas[chain, coordinate] = np.clip(
                    self.batch_betas[chain, coordinate]
                    * math.exp(learning_rate * (float(accepted) - 0.234)),
                    0.025,
                    0.72,
                )
                if accepted:
                    self.archive_state(state, information, records)

        return {
            "accepted": accepted_total,
            "proposed": proposed_total,
            "infeasible": infeasible,
            "decoder_draws": decoder_draws,
            "valid_decoder_draws": valid_decoder_draws,
            "marginal_targets": marginal_targets,
        }

    def emergency_batch(
        self,
        pool: list[LatentScout],
        information: BarkBatchInformation,
    ) -> list[str]:
        """Bounded prior-pCN fallback selected by the same coupled target."""
        records = {entry.smiles: entry for entry in pool}
        for attempt in range(12):
            if len(records) >= PROPOSAL_BATCH_SIZE:
                break
            latents = torch.randn(
                (256, self.model.latent_dim), device=self.device
            )
            smiles_rows, feature_rows = self.decode_latents(
                latents,
                stochastic=True,
                temperature=min(0.82 + 0.02 * attempt, 0.96),
            )
            for row, (smiles, features) in enumerate(
                zip(smiles_rows, feature_rows)
            ):
                if (
                    smiles is None
                    or features is None
                    or smiles in self.attempted
                    or smiles in records
                ):
                    continue
                records[smiles] = LatentScout(
                    latents[row].detach().clone(), smiles, features
                )
        expanded = list(records.values())
        states = self.initial_batch_states(expanded, information)
        if not states:
            raise RuntimeError(
                "SELFIES-VAE could not construct ten unique valid molecules"
            )
        best = max(
            states,
            key=lambda state: self.batch_log_target(
                information, state.features
            ),
        )
        return list(best.smiles)

    def emit_generation_stats(
        self, stats: dict[str, int | float | str]
    ) -> None:
        self.batch_index += 1
        for key, value in stats.items():
            if isinstance(value, int) and not isinstance(value, bool):
                self.generation_totals[key] += value
        diagnostic(
            "generation_stats="
            + json.dumps(
                {
                    "batch_index": self.batch_index,
                    "batch": stats,
                    "cumulative": dict(sorted(self.generation_totals.items())),
                },
                sort_keys=True,
                separators=(",", ":"),
            )
        )

    def suggest(self) -> list[str]:
        raw_features = np.stack(
            [self.feature_cache[smiles] for smiles in self.history_smiles]
        )
        targets = np.asarray(self.history_scores, dtype=np.float64)
        self.posterior = BarkPosterior.fit(
            raw_features, targets, self.rng, self.device
        )
        ranking = np.argsort(targets)[::-1]
        elite_smiles = [
            self.history_smiles[index]
            for index in ranking[: min(12, len(ranking))]
        ]
        elite_latents = self.encode_smiles(elite_smiles)
        pool, stats = self.generated_scout_pool(elite_latents)
        maximum_support = (
            np.stack([entry.features for entry in pool])
            if pool
            else raw_features
        )
        maximum_samples = sample_bark_maxima(
            self.posterior, maximum_support, self.rng
        )
        information = BarkBatchInformation(self.posterior, maximum_samples)

        initial_draws = 0
        initial_valid = 0
        carried_states = len(self.batch_states)
        if not self.batch_states:
            self.batch_states = self.initial_batch_states(pool, information)
            if self.batch_states:
                initial_draws, initial_valid = (
                    self.complete_initial_decoder_supports(self.batch_states)
                )
                base_betas = np.linspace(
                    0.08, 0.32, len(self.batch_states), dtype=np.float64
                )
                self.batch_betas = np.repeat(
                    base_betas[:, None], PROPOSAL_BATCH_SIZE, axis=1
                )
        repair_draws, repair_valid, repaired = self.repair_persistent_states(
            information
        )
        records: dict[tuple[str, ...], float] = {}
        transition = self.transition_batch_states(information, records)

        if records:
            chosen = list(max(records.items(), key=lambda item: item[1])[0])
            path = "persistent_decoder_marginalized_conditional_bark_batch_pcn"
        else:
            chosen = self.emergency_batch(pool, information)
            path = "bounded_joint_target_fallback"
        if (
            len(chosen) != PROPOSAL_BATCH_SIZE
            or len(set(chosen)) != PROPOSAL_BATCH_SIZE
            or any(smiles in self.attempted for smiles in chosen)
        ):
            raise RuntimeError("BARK batch pCN failed to construct ten unique molecules")
        self.attempted.update(chosen)
        selected_features = np.stack(
            [self.feature_cache[smiles] for smiles in chosen]
        )
        selected_log_pi = self.posterior_log_pi(selected_features)
        marginal_targets = transition["marginal_targets"]
        stats.update(
            {
                "path": path,
                "persistent_states_carried": carried_states,
                "persistent_states_active": len(self.batch_states),
                "initial_mc_decoder_draws": initial_draws,
                "initial_mc_valid_decoder_draws": initial_valid,
                "repair_mc_decoder_draws": repair_draws,
                "repair_mc_valid_decoder_draws": repair_valid,
                "persistent_coordinates_repaired": repaired,
                "pcn_mc_decoder_draws": transition["decoder_draws"],
                "pcn_mc_valid_decoder_draws": transition[
                    "valid_decoder_draws"
                ],
                "pcn_coordinate_proposals": transition["proposed"],
                "pcn_accepted_coordinates": transition["accepted"],
                "pcn_infeasible_coordinate_rejections": transition[
                    "infeasible"
                ],
                "pcn_trace_batches": len(records),
                "pcn_acceptance": transition["accepted"]
                / max(transition["proposed"], 1),
                "selected_logpi_sum": float(selected_log_pi.sum()),
                "selected_logpi_min": float(selected_log_pi.min()),
                "selected_bark_information": information.score(
                    selected_features
                ),
                "selected_batch_target": self.batch_log_target(
                    information, selected_features
                ),
            }
        )
        if marginal_targets:
            stats["mc_log_target_min"] = float(min(marginal_targets))
            stats["mc_log_target_max"] = float(max(marginal_targets))
        self.emit_generation_stats(stats)
        diagnostic(
            f"decoder_marginalized_conditional_bark_batch_pcn "
            f"labels={len(targets)} scouts={len(pool)} "
            f"trace_batches={len(records)} "
            f"acceptance={transition['accepted'] / max(transition['proposed'], 1):.3f}"
        )
        return chosen


def read_message() -> dict[str, Any] | None:
    line = sys.stdin.readline()
    if not line:
        return None
    payload = json.loads(line)
    if not isinstance(payload, dict):
        raise ValueError("protocol message must be a JSON object")
    return payload


def send_suggestions(smiles: list[str]) -> None:
    sys.stdout.write(json.dumps({"type": "suggest", "smiles": smiles}, separators=(",", ":")) + "\n")
    sys.stdout.flush()


def run_mode(artifact_dir: Path, device_name: str) -> None:
    first = read_message()
    if first is None or first.get("type") != "init":
        raise ValueError("first protocol message must be init")
    seed = int(first.get("seed", 0))
    seed_all(seed)
    device = cuda_device(device_name)
    optimizer = CowboysOptimizer(artifact_dir, device, seed)
    initial = first.get("initial_observations")
    if not isinstance(initial, list):
        raise ValueError("init.initial_observations must be a list")
    optimizer.add_observations(initial)
    remaining = int(first.get("budget_remaining", 0))

    while remaining > 0:
        suggestions = optimizer.suggest()
        if len(suggestions) != 10 or len(set(suggestions)) != 10:
            raise RuntimeError("optimizer failed to construct a unique batch of ten")
        send_suggestions(suggestions)
        response = read_message()
        if response is None:
            raise RuntimeError("evaluator closed before stop")
        if response.get("type") == "stop":
            return
        if response.get("type") != "observe":
            raise ValueError("expected observe or stop")
        accepted = response.get("accepted", [])
        if not isinstance(accepted, list):
            raise ValueError("observe.accepted must be a list")
        optimizer.add_observations(accepted)
        remaining = int(response.get("budget_remaining", 0))

    stop = read_message()
    if stop is None or stop.get("type") != "stop":
        raise ValueError("expected stop after budget exhaustion")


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
