#!/usr/bin/env python3
"""Fully Bayesian descriptor-SAAS COWBOYS molecular optimization."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import warnings
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import selfies as sf
import torch
from rdkit import Chem, RDLogger
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdMolDescriptors
from torch import Tensor, nn
from torch.nn import functional as F


RDLogger.DisableLog("rdApp.*")
warnings.filterwarnings("ignore", message=".*not contained to the unit cube.*")
warnings.filterwarnings("ignore", message=".*Input data is not standardized.*")

PAD = "<pad>"
BOS = "<bos>"
EOS = "<eos>"
UNK = "<unk>"

PROPOSAL_BATCH_SIZE = 10
LATENT_DIM = 64
MORGAN_BITS = 128
MAX_HEAVY_ATOMS = 48
VAE_CORPUS_SIZE = 50_000
SCALER_CORPUS_SIZE = 16_000
PCN_CHAINS = 48
PCN_STEPS = 44
PCN_MAX_STEPS = 120


DescriptorFunction = Callable[[Chem.Mol], float]
DESCRIPTORS: tuple[tuple[str, DescriptorFunction], ...] = (
    ("MolWt", Descriptors.MolWt),
    ("ExactMolWt", Descriptors.ExactMolWt),
    ("MolLogP", Crippen.MolLogP),
    ("MolMR", Crippen.MolMR),
    ("TPSA", rdMolDescriptors.CalcTPSA),
    ("HeavyAtomCount", Lipinski.HeavyAtomCount),
    ("NumHeteroatoms", Lipinski.NumHeteroatoms),
    ("NumValenceElectrons", Descriptors.NumValenceElectrons),
    ("NHOHCount", Lipinski.NHOHCount),
    ("NOCount", Lipinski.NOCount),
    ("NumHAcceptors", Lipinski.NumHAcceptors),
    ("NumHDonors", Lipinski.NumHDonors),
    ("NumRotatableBonds", Lipinski.NumRotatableBonds),
    ("RingCount", Lipinski.RingCount),
    ("NumAromaticRings", Lipinski.NumAromaticRings),
    ("NumAliphaticRings", Lipinski.NumAliphaticRings),
    ("NumSaturatedRings", Lipinski.NumSaturatedRings),
    ("NumAromaticHeterocycles", Lipinski.NumAromaticHeterocycles),
    ("NumAromaticCarbocycles", Lipinski.NumAromaticCarbocycles),
    ("NumAliphaticHeterocycles", Lipinski.NumAliphaticHeterocycles),
    ("NumAliphaticCarbocycles", Lipinski.NumAliphaticCarbocycles),
    ("FractionCSP3", Lipinski.FractionCSP3),
    ("LabuteASA", rdMolDescriptors.CalcLabuteASA),
    ("BertzCT", Descriptors.BertzCT),
    ("BalabanJ", Descriptors.BalabanJ),
    ("HallKierAlpha", Descriptors.HallKierAlpha),
    ("Kappa1", Descriptors.Kappa1),
    ("Kappa2", Descriptors.Kappa2),
    ("Kappa3", Descriptors.Kappa3),
    ("Chi0n", Descriptors.Chi0n),
    ("Chi1n", Descriptors.Chi1n),
    ("Chi2n", Descriptors.Chi2n),
)
FEATURE_NAMES = [name for name, _ in DESCRIPTORS] + [
    f"morgan3_{index}" for index in range(MORGAN_BITS)
]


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
        raise RuntimeError("CUDA was requested but logical cuda:0 is unavailable")
    return torch.device("cuda:0")


class SelfiesVAE(nn.Module):
    """Compact sequence VAE defining the frozen COWBOYS generative prior."""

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
        self.latent_dim = int(latent_dim)

    def encode(self, sequences: Tensor, lengths: Tensor) -> tuple[Tensor, Tensor]:
        encoded, _ = self.encoder(self.embedding(sequences))
        gather_at = (lengths - 1).clamp_min(0).view(-1, 1, 1)
        gather_at = gather_at.expand(-1, 1, encoded.shape[-1])
        final = encoded.gather(1, gather_at).squeeze(1)
        return self.to_mu(final), self.to_logvar(final).clamp(-8.0, 6.0)

    def forward(self, sequences: Tensor, lengths: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        mean, log_variance = self.encode(sequences, lengths)
        latent = mean + torch.exp(0.5 * log_variance) * torch.randn_like(mean)
        hidden = torch.tanh(self.latent_to_hidden(latent)).unsqueeze(0)
        decoded, _ = self.decoder(self.embedding(sequences[:, :-1]), hidden)
        return self.output(decoded), mean, log_variance

    @torch.inference_mode()
    def decode_ids(
        self,
        latent: Tensor,
        max_len: int,
        bos_id: int,
        eos_id: int,
        banned_ids: Iterable[int],
        *,
        stochastic: bool,
        temperature: float,
    ) -> list[list[int]]:
        batch_size = int(latent.shape[0])
        hidden = torch.tanh(self.latent_to_hidden(latent)).unsqueeze(0)
        current = torch.full(
            (batch_size,), bos_id, dtype=torch.long, device=latent.device
        )
        finished = torch.zeros(batch_size, dtype=torch.bool, device=latent.device)
        generated: list[Tensor] = []
        banned = list(banned_ids)
        for step in range(max_len - 1):
            decoded, hidden = self.decoder(
                self.embedding(current)[:, None, :], hidden
            )
            logits = self.output(decoded[:, 0, :])
            logits[:, banned] = -torch.inf
            if step < 2:
                logits[:, eos_id] = -torch.inf
            if stochastic:
                width = min(20, int(logits.shape[-1]))
                values, indices = torch.topk(
                    logits / max(float(temperature), 0.2), width, dim=-1
                )
                local = torch.multinomial(torch.softmax(values, dim=-1), 1)
                following = indices.gather(1, local).squeeze(1)
            else:
                following = logits.argmax(dim=-1)
            following = torch.where(
                finished, torch.full_like(following, eos_id), following
            )
            generated.append(following)
            finished |= following == eos_id
            current = following
            if bool(finished.all()):
                break

        matrix = torch.stack(generated, dim=1).cpu().numpy()
        rows: list[list[int]] = []
        for row in matrix:
            values: list[int] = []
            for value in row.tolist():
                if value == eos_id:
                    break
                values.append(int(value))
            rows.append(values)
        return rows


def reservoir_smiles(corpus: Path, limit: int, seed: int) -> list[str]:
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
            else:
                replacement = rng.randrange(seen)
                if replacement < limit:
                    reservoir[replacement] = smiles
    if not reservoir:
        raise RuntimeError("the unlabeled corpus is empty")
    return reservoir


def canonical_molecule(
    smiles: str, *, proposal_bounds: bool
) -> tuple[str, Chem.Mol] | None:
    try:
        molecule = Chem.MolFromSmiles(smiles)
    except Exception:
        return None
    if molecule is None or molecule.GetNumHeavyAtoms() < 2:
        return None
    if proposal_bounds and molecule.GetNumHeavyAtoms() > MAX_HEAVY_ATOMS:
        return None
    try:
        canonical = Chem.MolToSmiles(
            molecule, canonical=True, isomericSmiles=True
        )
    except Exception:
        return None
    if not canonical:
        return None
    return canonical, molecule


def raw_molecular_features(molecule: Chem.Mol) -> np.ndarray:
    descriptor_values = np.empty(len(DESCRIPTORS), dtype=np.float64)
    for index, (_, function) in enumerate(DESCRIPTORS):
        try:
            value = float(function(molecule))
        except Exception:
            value = math.nan
        descriptor_values[index] = value if math.isfinite(value) else math.nan

    counts = np.zeros(MORGAN_BITS, dtype=np.float64)
    fingerprint = rdMolDescriptors.GetHashedMorganFingerprint(
        molecule,
        radius=3,
        nBits=MORGAN_BITS,
        useChirality=True,
        useBondTypes=True,
    )
    for index, count in fingerprint.GetNonzeroElements().items():
        counts[int(index)] = math.log1p(float(count))
    return np.concatenate((descriptor_values, counts))


def robust_scaler(rows: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    matrix = np.stack(rows)
    center = np.nanmedian(matrix, axis=0)
    lower_quartile = np.nanpercentile(matrix, 25.0, axis=0)
    upper_quartile = np.nanpercentile(matrix, 75.0, axis=0)
    lower_decile = np.nanpercentile(matrix, 10.0, axis=0)
    upper_decile = np.nanpercentile(matrix, 90.0, axis=0)
    scale = np.maximum(
        upper_quartile - lower_quartile,
        0.5 * (upper_decile - lower_decile),
    )
    center = np.where(np.isfinite(center), center, 0.0)
    scale = np.where(np.isfinite(scale) & (scale > 1.0e-6), scale, 1.0)
    return center.astype(np.float32), scale.astype(np.float32)


def prepare_mode(
    corpus: Path, artifact_dir: Path, seed: int, device_name: str
) -> None:
    seed_all(seed)
    device = cuda_device(device_name)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    sampled = reservoir_smiles(corpus, VAE_CORPUS_SIZE, seed)
    tokenized: list[list[str]] = []
    frequencies: Counter[str] = Counter()
    feature_rows: list[np.ndarray] = []
    feature_stride = max(1, len(sampled) // SCALER_CORPUS_SIZE)

    for sample_index, smiles in enumerate(sampled):
        try:
            encoded = sf.encoder(smiles)
            tokens = list(sf.split_selfies(encoded))
        except Exception:
            continue
        if not tokens:
            continue
        tokenized.append(tokens)
        frequencies.update(tokens)
        if sample_index % feature_stride == 0 and len(feature_rows) < SCALER_CORPUS_SIZE:
            parsed = canonical_molecule(smiles, proposal_bounds=False)
            if parsed is not None:
                feature_rows.append(raw_molecular_features(parsed[1]))

    if len(tokenized) < 1_000:
        raise RuntimeError("too few corpus molecules could be SELFIES encoded")
    if len(feature_rows) < 1_000:
        raise RuntimeError("too few corpus molecules supplied descriptor statistics")

    lengths_array = np.asarray([len(tokens) for tokens in tokenized], dtype=np.int32)
    max_len = int(np.quantile(lengths_array, 0.99)) + 2
    max_len = min(84, max(32, max_len))
    tokenized = [tokens for tokens in tokenized if len(tokens) <= max_len - 2]
    vocab = [PAD, BOS, EOS, UNK] + sorted(frequencies)
    token_to_id = {token: index for index, token in enumerate(vocab)}

    matrix = np.full(
        (len(tokenized), max_len), token_to_id[PAD], dtype=np.int64
    )
    sequence_lengths = np.empty(len(tokenized), dtype=np.int64)
    for row, tokens in enumerate(tokenized):
        ids = [token_to_id[BOS]]
        ids.extend(token_to_id.get(token, token_to_id[UNK]) for token in tokens)
        ids.append(token_to_id[EOS])
        matrix[row, : len(ids)] = ids
        sequence_lengths[row] = len(ids)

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
        model.parameters(), lr=2.0e-3, weight_decay=1.0e-5
    )
    rng = np.random.default_rng(seed)
    batch_size = 256
    batches_per_epoch = max(1, math.ceil(len(matrix) / batch_size))
    train_steps = max(1_000, min(1_400, 7 * batches_per_epoch))
    model.train()
    for step in range(train_steps):
        indices = rng.integers(0, len(matrix), size=batch_size)
        sequences = torch.as_tensor(matrix[indices], dtype=torch.long, device=device)
        batch_lengths = torch.as_tensor(
            sequence_lengths[indices], dtype=torch.long, device=device
        )
        logits, mean, log_variance = model(sequences, batch_lengths)
        reconstruction = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            sequences[:, 1:].reshape(-1),
            ignore_index=token_to_id[PAD],
        )
        divergence = -0.5 * torch.mean(
            torch.sum(
                1.0 + log_variance - mean.square() - log_variance.exp(), dim=1
            )
        )
        beta = 0.005 + 0.035 * min(1.0, step / 600.0)
        loss = reconstruction + beta * divergence
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        optimizer.step()
        if (step + 1) % 250 == 0:
            diagnostic(
                f"vae step={step + 1}/{train_steps} "
                f"reconstruction={reconstruction.item():.4f} kl={divergence.item():.4f}"
            )

    center, scale = robust_scaler(feature_rows)
    state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    torch.save(
        {"config": config, "state_dict": state}, artifact_dir / "selfies_vae.pt"
    )
    (artifact_dir / "vocab.json").write_text(
        json.dumps(vocab, separators=(",", ":")) + "\n", encoding="utf-8"
    )
    np.savez_compressed(
        artifact_dir / "descriptor_scaler.npz",
        center=center,
        scale=scale,
        feature_names=np.asarray(FEATURE_NAMES),
    )
    (artifact_dir / "training.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "seed": seed,
                "vae_examples": len(tokenized),
                "scaler_examples": len(feature_rows),
                "training_steps": train_steps,
                "max_len": max_len,
                "feature_count": len(FEATURE_NAMES),
                "scaling": "corpus_median_multiquantile_arctan",
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        + "\n",
        encoding="utf-8",
    )
    diagnostic(
        f"prepared SELFIES-VAE on {len(tokenized)} unlabeled molecules and "
        f"robust descriptor scaling on {len(feature_rows)} molecules"
    )


class SaasCowboysOptimizer:
    """Task-local fully Bayesian SAAS LogPI-tilted pCN optimizer."""

    def __init__(self, artifact_dir: Path, device: torch.device, seed: int) -> None:
        payload = torch.load(
            artifact_dir / "selfies_vae.pt",
            map_location=device,
            weights_only=False,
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
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

        scaler = np.load(artifact_dir / "descriptor_scaler.npz", allow_pickle=False)
        self.feature_center = np.asarray(scaler["center"], dtype=np.float64)
        self.feature_scale = np.asarray(scaler["scale"], dtype=np.float64)
        if len(self.feature_center) != len(FEATURE_NAMES):
            raise RuntimeError("descriptor scaler does not match the optimizer")

        self.max_len = int(config["max_len"])
        self.device = device
        self.seed = int(seed)
        self.rng = np.random.default_rng(seed)
        self.history_smiles: list[str] = []
        self.history_scores: list[float] = []
        self.observed: set[str] = set()
        self.attempted: set[str] = set()
        self.feature_cache: dict[str, np.ndarray] = {}
        self.refit_index = 0

    def scaled_features(self, molecule: Chem.Mol) -> np.ndarray:
        raw = raw_molecular_features(molecule)
        raw = np.where(np.isfinite(raw), raw, self.feature_center)
        robust_z = (raw - self.feature_center) / self.feature_scale
        robust_z = np.clip(robust_z, -12.0, 12.0)
        scaled = 0.5 + np.arctan(robust_z) / math.pi
        return np.asarray(scaled, dtype=np.float64)

    def feature(
        self, smiles: str, *, proposal_bounds: bool
    ) -> tuple[str, np.ndarray] | None:
        parsed = canonical_molecule(smiles, proposal_bounds=proposal_bounds)
        if parsed is None:
            return None
        canonical, molecule = parsed
        if canonical not in self.feature_cache:
            self.feature_cache[canonical] = self.scaled_features(molecule)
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

    def smiles_to_tensor(self, smiles: Sequence[str]) -> tuple[Tensor, Tensor]:
        matrix = np.full(
            (len(smiles), self.max_len),
            self.token_to_id[PAD],
            dtype=np.int64,
        )
        lengths = np.empty(len(smiles), dtype=np.int64)
        for row, molecule in enumerate(smiles):
            try:
                tokens = list(sf.split_selfies(sf.encoder(molecule)))
            except Exception:
                tokens = []
            ids = [self.token_to_id[BOS]]
            ids.extend(
                self.token_to_id.get(token, self.token_to_id[UNK])
                for token in tokens[: self.max_len - 2]
            )
            ids.append(self.token_to_id[EOS])
            matrix[row, : len(ids)] = ids
            lengths[row] = len(ids)
        return (
            torch.as_tensor(matrix, dtype=torch.long, device=self.device),
            torch.as_tensor(lengths, dtype=torch.long, device=self.device),
        )

    @torch.inference_mode()
    def encode_smiles(self, smiles: Sequence[str]) -> Tensor:
        sequences, lengths = self.smiles_to_tensor(smiles)
        means, _ = self.model.encode(sequences, lengths)
        return means

    def decode_latents(
        self,
        latents: Tensor,
        *,
        stochastic: bool,
        temperature: float,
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
            stochastic=stochastic,
            temperature=temperature,
        )
        smiles_rows: list[str | None] = []
        feature_rows: list[np.ndarray | None] = []
        for row in token_rows:
            selfies_string = "".join(self.vocab[index] for index in row)
            try:
                smiles = sf.decoder(selfies_string)
            except Exception:
                smiles = ""
            parsed = self.feature(smiles, proposal_bounds=True)
            if parsed is None:
                smiles_rows.append(None)
                feature_rows.append(None)
            else:
                canonical, values = parsed
                smiles_rows.append(canonical)
                feature_rows.append(values)
        return smiles_rows, feature_rows

    def fit_saas(self) -> tuple[Any, Any]:
        """Refit a NUTS-sampled SAAS Matérn-5/2 GP to all current labels."""
        import gpytorch
        import pyro
        from botorch.acquisition.analytic import LogProbabilityOfImprovement
        from botorch.fit import fit_fully_bayesian_model_nuts
        from botorch.models.fully_bayesian import SaasFullyBayesianSingleTaskGP
        from botorch.models.transforms.outcome import Standardize

        training_features = np.stack(
            [self.feature_cache[smiles] for smiles in self.history_smiles]
        )
        targets = np.asarray(self.history_scores, dtype=np.float64)
        train_x = torch.as_tensor(
            training_features, dtype=torch.float64, device=self.device
        )
        train_y = torch.as_tensor(
            targets[:, None], dtype=torch.float64, device=self.device
        )

        fit_seed = self.seed + 10_007 * self.refit_index + len(targets)
        self.refit_index += 1
        pyro.clear_param_store()
        pyro.set_rng_seed(fit_seed)
        torch.manual_seed(fit_seed)
        torch.cuda.manual_seed_all(fit_seed)

        model = SaasFullyBayesianSingleTaskGP(
            train_X=train_x,
            train_Y=train_y,
            outcome_transform=Standardize(m=1),
        )
        warmup_steps = 28 if len(targets) <= 80 else 20
        with gpytorch.settings.cholesky_jitter(double_value=1.0e-5):
            fit_fully_bayesian_model_nuts(
                model,
                max_tree_depth=3,
                warmup_steps=warmup_steps,
                num_samples=32,
                thinning=2,
                disable_progbar=True,
                jit_compile=False,
            )
        model.eval()
        acquisition = LogProbabilityOfImprovement(
            model=model,
            best_f=float(np.max(targets)),
        )
        median_lengthscale = model.median_lengthscale.detach().cpu().numpy()
        active = np.argsort(median_lengthscale)[:8].tolist()
        diagnostic(
            f"saas_nuts refit={self.refit_index} labels={len(targets)} "
            f"posterior_samples=16 active_features={active}"
        )
        return model, acquisition

    @torch.inference_mode()
    def acquisition_scores(self, features: Sequence[np.ndarray], acquisition: Any) -> np.ndarray:
        if not features:
            return np.empty(0, dtype=np.float64)
        matrix = np.stack(features)
        output: list[np.ndarray] = []
        for lower in range(0, len(matrix), 128):
            values = torch.as_tensor(
                matrix[lower : lower + 128],
                dtype=torch.float64,
                device=self.device,
            )
            scores = acquisition(values[:, None, :])
            output.append(scores.detach().cpu().double().numpy().reshape(-1))
        result = np.concatenate(output)
        return np.nan_to_num(result, nan=-1.0e12, neginf=-1.0e12, posinf=0.0)

    def evaluate_states(
        self, latents: Tensor, acquisition: Any, temperature: float
    ) -> tuple[list[str | None], list[np.ndarray | None], np.ndarray]:
        smiles, features = self.decode_latents(
            latents, stochastic=True, temperature=temperature
        )
        valid_indices = [index for index, values in enumerate(features) if values is not None]
        scores = np.full(len(smiles), -1.0e12, dtype=np.float64)
        if valid_indices:
            valid_features = [features[index] for index in valid_indices]
            valid_scores = self.acquisition_scores(
                [values for values in valid_features if values is not None], acquisition
            )
            for index, score in zip(valid_indices, valid_scores):
                scores[index] = float(score)
        return smiles, features, scores

    def initial_chain_latents(self) -> Tensor:
        scores = np.asarray(self.history_scores, dtype=np.float64)
        ordering = np.argsort(scores)[::-1]
        elite_smiles = [
            self.history_smiles[index]
            for index in ordering[: min(12, len(ordering))]
        ]
        elite_latents = self.encode_smiles(elite_smiles)
        elite_count = (3 * PCN_CHAINS) // 4
        anchors = elite_latents[
            torch.arange(elite_count, device=self.device) % len(elite_latents)
        ]
        seed_betas = torch.linspace(
            0.08,
            0.62,
            elite_count,
            dtype=anchors.dtype,
            device=self.device,
        )[:, None]
        elite_seeded = torch.sqrt(1.0 - seed_betas.square()) * anchors
        elite_seeded = elite_seeded + seed_betas * torch.randn_like(anchors)
        prior_seeded = torch.randn(
            (PCN_CHAINS - elite_count, self.model.latent_dim),
            dtype=anchors.dtype,
            device=self.device,
        )
        return torch.cat((elite_seeded, prior_seeded), dim=0)

    def pcn_trace(self, acquisition: Any) -> dict[str, tuple[float, np.ndarray]]:
        current_latents = self.initial_chain_latents()
        current_smiles, current_features, current_scores = self.evaluate_states(
            current_latents, acquisition, temperature=0.78
        )
        betas = np.linspace(0.08, 0.72, PCN_CHAINS, dtype=np.float64)
        trace: dict[str, tuple[float, np.ndarray]] = {}
        accepted_total = 0
        proposed_total = 0
        step_index = 0

        while step_index < PCN_MAX_STEPS:
            beta_values = betas.copy()
            if step_index > 0 and step_index % 10 == 0:
                beta_values[-PCN_CHAINS // 4 :] = 1.0
            beta = torch.as_tensor(
                beta_values[:, None],
                dtype=current_latents.dtype,
                device=self.device,
            )
            proposal_latents = torch.sqrt((1.0 - beta.square()).clamp_min(0.0))
            proposal_latents = proposal_latents * current_latents
            proposal_latents = proposal_latents + beta * torch.randn_like(current_latents)
            temperature = 0.76 + 0.04 * min(step_index / 30.0, 1.0)
            proposal_smiles, proposal_features, proposal_scores = self.evaluate_states(
                proposal_latents, acquisition, temperature=temperature
            )

            log_ratio = np.minimum(proposal_scores - current_scores, 0.0)
            log_uniform = np.log(np.maximum(self.rng.random(PCN_CHAINS), 1.0e-300))
            accepted = log_uniform < log_ratio
            accepted_total += int(accepted.sum())
            proposed_total += PCN_CHAINS
            if accepted.any():
                accepted_tensor = torch.as_tensor(
                    accepted, dtype=torch.bool, device=self.device
                )
                current_latents[accepted_tensor] = proposal_latents[accepted_tensor]
                for chain in np.flatnonzero(accepted):
                    chain_index = int(chain)
                    current_smiles[chain_index] = proposal_smiles[chain_index]
                    current_features[chain_index] = proposal_features[chain_index]
                    current_scores[chain_index] = proposal_scores[chain_index]

            learning_rate = 0.35 * ((step_index + 1) ** -0.6)
            betas = np.clip(
                betas * np.exp(learning_rate * (accepted.astype(float) - 0.234)),
                0.035,
                0.92,
            )

            if step_index >= 5:
                for smiles, features, score in zip(
                    current_smiles, current_features, current_scores
                ):
                    if (
                        smiles is None
                        or features is None
                        or smiles in self.attempted
                        or not math.isfinite(float(score))
                    ):
                        continue
                    previous = trace.get(smiles)
                    if previous is None or float(score) > previous[0]:
                        trace[smiles] = (float(score), features)

            step_index += 1
            if step_index >= PCN_STEPS and len(trace) >= 80:
                break

        diagnostic(
            f"saas_pcn steps={step_index} trace={len(trace)} "
            f"acceptance={accepted_total / max(proposed_total, 1):.3f}"
        )
        return trace

    def suggest(self) -> list[str]:
        if len(self.history_scores) < 2:
            raise RuntimeError("SAAS GP requires at least two observations")
        model, acquisition = self.fit_saas()
        trace = self.pcn_trace(acquisition)
        if len(trace) < PROPOSAL_BATCH_SIZE:
            raise RuntimeError(
                "SAAS-tilted SELFIES-VAE pCN could not generate ten novel molecules"
            )
        ordered = sorted(trace.items(), key=lambda item: (-item[1][0], item[0]))
        chosen = [smiles for smiles, _ in ordered[:PROPOSAL_BATCH_SIZE]]
        if len(chosen) != PROPOSAL_BATCH_SIZE or len(set(chosen)) != len(chosen):
            raise RuntimeError("optimizer failed to construct a unique batch of ten")
        self.attempted.update(chosen)
        del acquisition, model
        torch.cuda.empty_cache()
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
    sys.stdout.write(
        json.dumps({"type": "suggest", "smiles": smiles}, separators=(",", ":"))
        + "\n"
    )
    sys.stdout.flush()


def run_mode(artifact_dir: Path, device_name: str) -> None:
    first = read_message()
    if first is None or first.get("type") != "init":
        raise ValueError("first protocol message must be init")
    if int(first.get("protocol_version", 0)) != 1:
        raise ValueError("unsupported protocol version")
    seed = int(first.get("seed", 0))
    seed_all(seed)
    device = cuda_device(device_name)
    optimizer = SaasCowboysOptimizer(artifact_dir, device, seed)
    initial = first.get("initial_observations")
    if not isinstance(initial, list):
        raise ValueError("init.initial_observations must be a list")
    optimizer.add_observations(initial)
    remaining = int(first.get("budget_remaining", 0))

    while remaining > 0:
        suggestions = optimizer.suggest()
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
