#!/usr/bin/env python3
"""Refinement-based black-box molecular optimization with a uniform-source
discrete flow-matching generator over BRICS-fragmented SMILES.

Method (InVirtuoGen family, arXiv:2509.26405 / github.com/invirtuolabs/InVirtuoGen_results):

* Representation .... a molecule is broken on up to ``MAX_FRAGS - 1`` BRICS bonds;
  the broken ends carry paired isotope attachment labels ``[k*]``.  The fragment
  SMILES are ordered canonically and concatenated with an explicit separator
  token, giving a fixed-length token sequence padded with PAD.
* Generator ......... a DDiT-style transformer denoiser trained unsupervised in
  ``prepare`` as a *uniform-source* discrete flow: ``x_0`` is uniform over the
  content vocabulary (NOT an absorbing mask), the conditional path is
  ``p_t(x^i | x_0, x_1) = (1 - t) d_{x_0} + t d_{x_1}``, and the loss supervises
  the ``x_1`` prediction at *every* position with the reference weighting
  ``1 / (1 - t^2)``.  Consequently every already-placed token stays revisable at
  sampling time -- the model refines rather than completes.
* Sampler ........... the discrete-flow update of the reference implementation,
  ``p(x_{t+h}^i) = d_{x_t^i} + h / (1 - t) * (p_{1|t}(. | x_t) - d_{x_t^i})``,
  applied to *all* positions simultaneously with Gumbel noise damped by
  ``(1 - t)``.  ``ETA = 1`` keeps the sampling trajectory on the training path
  (the fraction of positions still holding source noise stays ``1 - t``), so a
  partially re-noised elite is a genuine ``x_t`` of that elite, and the final
  step re-refines every position at once.
* Proposal .......... each candidate is produced by partially RE-NOISING an
  already-scored elite back to flow time ``t`` and then re-refining ALL token
  positions simultaneously.  ``t`` is the continuous, scale-free
  exploration-radius dial (small ``t`` -> de novo, large ``t`` -> tight analog);
  it replaces every absolute score threshold.  A second proposal channel is
  TOPOLOGY-AWARE core-constrained conditioning: the clamp is a *connected*
  subgraph of the labeled top scorers -- the maximum common substructure of the
  distinguished elites when at least two of them exist, otherwise a random
  connected block of the single distinguished molecule's BRICS fragment graph --
  and the donor is re-fragmented so that NO bond internal to that core is ever
  broken, so the whole core (including the small connector fragments that a
  size-filtered fragment selection would discard) is clamped as one unit while
  the decorations around it are partially re-noised and re-refined.  Each such
  candidate is verified against the core substructure derived from the same
  labeled observations before it enters the batch, and candidates that lost the
  core are deferred rather than discarded.  A third channel draws
  unconditionally from the prior with corpus length diversity.
* Feedback .......... after every accepted batch the flow denoiser is fine-tuned
  with scale-free quantile-rank advantages (no raw score magnitude, no absolute
  epsilon) plus an unlabeled-corpus anchor term that keeps the generator on the
  drug-like manifold.  A tie-fraction guard zeroes the advantage of every label
  that is bit-identical to the modal label of a tie-saturated batch and, when
  the history carries no above-modal molecule at all, reverts sampling to
  prior-plus-length-diversity.
* Acquisition ....... every accepted batch also updates predictive-likelihood
  weights over complementary Tanimoto-kernel Gaussian processes (ECFP, FCFP,
  path, atom-pair, torsion, and MACCS views).  The next round decodes a broad
  pool from the same de novo flow channels.  Every original valid endpoint is
  protected, then the final uniform-flow categorical state is branched at its
  highest-probability compatible fragment-internal token positions.  Separator
  and paired attachment tokens never change, so the appended one-hop siblings
  are alternative terminal outcomes of the same costly trajectory rather than
  new anchors or surrogate-steered paths.  The global ensemble evaluates that
  expanded union with tail-stable LogEI and retains candidates whose posterior
  chance of improvement makes them credible incumbent improvers (with an
  explicit top-LogEI fill when fewer than ten qualify).  A quality-conditioned
  fixed-cardinality DPP over the likelihood-weighted posterior covariance then
  selects all ten calls jointly.  Thus the flow remains the proposal generator
  while score feedback directly decides which of its generated molecules are
  evaluated.
* Adaptation ........ an outer, task-agnostic endgame controller owns three
  COMPLETE optimizer processes-in-one: the exact inherited parent control and
  two origin-feedback-only shadow populations.  Models, optimizers, labeled
  observations, seen sets, GP likelihood state, archives, caches, clocks,
  Python/NumPy RNG, Torch CPU/CUDA RNG, and explicit Torch generators are never
  shared.  Normal batches are whole control LogEI/k-DPP outputs.  Only a
  record-breaking censored stagnation tail in the final sqrt-budget window can
  spend one whole unchanged shadow batch, at most once per shadow and twice in
  total, and every probe is followed by a whole control recovery batch.  The
  pristine and pre-collapse restarts jointly alter checkpoint age, archive,
  proposal mixture, re-noising, and flow depth.  A score-distribution-relative
  Tukey record jump followed by two distinct upper-cluster confirmations locks
  the attaining control configuration and cancels all probes.
* Fallback .......... if the flow cannot fill a batch, the bounded fallback is
  prior sampling from the same flow at a raised temperature; the last resort is
  attachment-typed recombination of fragments taken from the scored molecules,
  which stays inside the same fragment representation and never reranks corpus
  rows.

Generation accounting: ``raw_generated`` counts every candidate that entered the
local validation funnel and equals ``local_invalid + within_batch_duplicate +
previously_seen + prescreened_out + emitted`` exactly.  Valid candidates not
selected by the GP acquisition are ``prescreened_out``.  Sequences produced by
a sampling pass after the pool was full, and core-losing constrained candidates
that the pool never needed, never enter the funnel and are ``screened_out``, with
``total_generated = raw_generated + screened_out``; the per-batch ``core_specs``
/ ``core_kept`` / ``core_rejected`` / ``core_deferred_used`` fields keep the
constrained channel's conversion rate directly readable.
Terminal branches obey the same ledger: every enumerated sibling is either
``sibling_raw`` (entered canonical validation) or ``sibling_screened`` (its
protected baseline was unusable/unneeded or its inherited core was lost), and
``sibling_invariant_ok`` checks that partition on every batch.
"""
from __future__ import annotations

import argparse
import collections
import copy
import hashlib
import json
import math
import os
import random
import re
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.linalg import solve_triangular
from scipy.special import log_ndtr

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, BRICS, MACCSkeys, rdFMCS, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

# ---------------------------------------------------------------------------
# constants
# ---------------------------------------------------------------------------

PAD_ID = 0
SEP = "<sep>"
MAX_FRAGS = 5
BLOCK = 128
MAX_LABELS = 6
BATCH_SIZE = 10                 # fixed by the protocol
ELITE_K = 48
N_AUG = 4                       # cached fragmentations per observed molecule
ETA = 1.0                       # path-consistent discrete-flow update
SIM_CAP = 0.95                  # in-batch near-duplicate cap (Morgan-2, 1024 bit)
CORE_SIM_CAP = 0.97             # slightly looser cap for core-sharing variants
MCS_TOP = 6                     # elites entering the common-substructure search
MCS_THRESHOLD = 0.8             # fraction of those elites the core must cover
MCS_TIMEOUT = 2                 # seconds, per round (result cached)
MCS_MIN_ATOMS = 3
CORE_FRAC_LO = 0.40             # connected-block clamp: heavy-atom fraction held
CORE_FRAC_HI = 0.85
CORE_MAX_FRAC = 0.85            # never clamp (almost) the whole donor
MAX_DEFERRED = 64
MAX_PRIMARY_PASSES = 6
MAX_FALLBACK_PASSES = 4
MAX_RECOMBINATIONS = 400
PRESCREEN_POOL = 64             # broad flow pool ranked before ten oracle calls
SIBLINGS_PER_STATE = 2          # bounded alternative terminal branches per endpoint
SHADOW_POPULATIONS = 2          # one pristine and one pre-collapse restart
MAX_SHADOW_PROBES = 2           # at most one whole batch from each shadow
GP_NOISE = 0.10                 # observation variance in standardized-score space
GP_JITTER = 1e-6
GP_FINGERPRINTS = ("ecfp", "fcfp", "rdk", "atom_pair", "torsion", "maccs")
GP_CREDIBLE_PI = 0.05           # upper 95% credible bound reaches the incumbent
DPP_EIGEN_TOL = 1e-12
TOKEN_RE = re.compile(r"(\[[^\]]+\]|Br|Cl|Si|Se|se|As|@@|%\d{2}|.)")
DUMMY_RE = re.compile(r"\[(\d+)\*\]")
LAST_RESORT_TAILS = ("O", "N", "OC", "C(=O)O", "C(=O)N", "OCC", "S", "F",
                     "c1ccccc1", "C1CCCCC1", "c1ccncc1", "C#N")
FALLBACK_SOURCES = ("fallback", "recombination", "last_resort", "repeat")

PLAIN_ALIPHATIC_ATOMS = frozenset((
    "B", "C", "N", "O", "P", "S", "F", "Cl", "Br", "I", "Si", "Se", "As",
))
PLAIN_AROMATIC_ATOMS = frozenset(("b", "c", "n", "o", "p", "s", "se"))


def log(msg: str) -> None:
    sys.stderr.write(msg + "\n")
    sys.stderr.flush()


def jlog(payload: Dict[str, Any]) -> None:
    sys.stderr.write(json.dumps(payload, separators=(",", ":"), sort_keys=True) + "\n")
    sys.stderr.flush()


def normal_log_expected_improvement(gain: np.ndarray,
                                    sigma: np.ndarray) -> np.ndarray:
    """Numerically stable log E[(N(gain, sigma**2))_+].

    Direct EI evaluates ``phi(z) + z Phi(z)``.  Its two terms nearly cancel in
    the negative tail, exactly where the parent's ordinary-space calculation
    rounded plausible but very small improvements to zero.  ``log_ndtr`` keeps
    the moderate tail stable; below -8 the Mills-ratio expansion evaluates the
    positive remainder without subtraction.
    """
    gain = np.asarray(gain, dtype=np.float64)
    sigma = np.maximum(np.asarray(sigma, dtype=np.float64), 1e-15)
    z = gain / sigma
    log_phi = -0.5 * z * z - 0.5 * math.log(2.0 * math.pi)
    log_cdf = log_ndtr(z)
    log_standard = np.empty_like(z)

    positive = z > 0.0
    zero = z == 0.0
    moderate_negative = (z < 0.0) & (z >= -8.0)
    far_negative = z < -8.0

    if np.any(positive):
        zp = z[positive]
        log_standard[positive] = np.logaddexp(
            log_phi[positive], np.log(zp) + log_cdf[positive]
        )
    if np.any(zero):
        log_standard[zero] = log_phi[zero]
    if np.any(moderate_negative):
        zn = z[moderate_negative]
        # phi(z) - |z| Phi(z), expressed as log(phi) + log(1-r).
        log_ratio = np.log(-zn) + log_cdf[moderate_negative] \
            - log_phi[moderate_negative]
        log_ratio = np.minimum(log_ratio, -np.finfo(np.float64).eps)
        log_standard[moderate_negative] = (
            log_phi[moderate_negative] + np.log(-np.expm1(log_ratio))
        )
    if np.any(far_negative):
        a = -z[far_negative]
        inv2 = 1.0 / (a * a)
        # 1 - a * Mills(a) = a^-2 (1 - 3a^-2 + 15a^-4 - ...).
        # At a >= 8 the first three bracket terms are positive and accurate,
        # while avoiding subtraction of two nearly identical probabilities.
        remainder = np.maximum(1.0 - 3.0 * inv2 + 15.0 * inv2 * inv2, 1e-15)
        log_standard[far_negative] = (
            log_phi[far_negative] - 2.0 * np.log(a) + np.log(remainder)
        )
    return np.log(sigma) + log_standard


def sample_fixed_k_dpp(kernel: np.ndarray, k: int,
                       rng: np.random.Generator) -> Optional[List[int]]:
    """Draw exactly ``k`` indices from a PSD L-ensemble k-DPP.

    Eigenvectors are first selected with the elementary-symmetric-polynomial
    recurrence for a fixed-cardinality DPP, then items are sampled from their
    projection DPP.  The caller owns a dedicated seeded RNG, so this stochastic
    selector is reproducible without perturbing the generator's random stream.
    """
    matrix = np.asarray(kernel, dtype=np.float64)
    n = int(matrix.shape[0])
    if matrix.shape != (n, n) or k < 0 or k > n:
        return None
    if k == 0:
        return []
    matrix = 0.5 * (matrix + matrix.T)
    try:
        eigenvalues, eigenvectors = np.linalg.eigh(matrix)
    except np.linalg.LinAlgError:
        return None
    maximum = max(0.0, float(eigenvalues[-1]))
    if maximum <= 0.0:
        return None
    keep = eigenvalues > max(np.finfo(np.float64).eps,
                             DPP_EIGEN_TOL * maximum)
    eigenvalues = eigenvalues[keep] / maximum
    eigenvectors = eigenvectors[:, keep]
    rank = int(eigenvalues.size)
    if rank < k:
        return None

    # E[ell, j] is the elementary symmetric polynomial of degree ell in the
    # first j eigenvalues.  Scaling every eigenvalue equally leaves a k-DPP
    # unchanged and keeps this recurrence bounded.
    elementary = np.zeros((k + 1, rank + 1), dtype=np.float64)
    elementary[0, :] = 1.0
    for j in range(1, rank + 1):
        upper = min(k, j)
        for ell in range(1, upper + 1):
            elementary[ell, j] = (
                elementary[ell, j - 1]
                + eigenvalues[j - 1] * elementary[ell - 1, j - 1]
            )
    if not math.isfinite(float(elementary[k, rank])) \
            or elementary[k, rank] <= 0.0:
        return None

    chosen_eigenvectors: List[int] = []
    ell = k
    for j in range(rank, 0, -1):
        if ell == 0:
            break
        if j == ell:
            take = True
        else:
            denominator = elementary[ell, j]
            probability = (eigenvalues[j - 1]
                           * elementary[ell - 1, j - 1] / denominator) \
                if denominator > 0.0 else 0.0
            take = bool(rng.random() < min(1.0, max(0.0, probability)))
        if take:
            chosen_eigenvectors.append(j - 1)
            ell -= 1
    if ell != 0:
        return None

    vectors = eigenvectors[:, chosen_eigenvectors].copy()
    selected: List[int] = []
    while vectors.shape[1] > 0:
        probabilities = np.sum(vectors * vectors, axis=1)
        if selected:
            probabilities[np.asarray(selected, dtype=np.int64)] = 0.0
        total = float(probabilities.sum())
        if not math.isfinite(total) or total <= 1e-15:
            return None
        probabilities /= total
        item = int(rng.choice(n, p=probabilities))
        selected.append(item)

        row = vectors[item, :]
        pivot = int(np.argmax(np.abs(row)))
        if abs(float(row[pivot])) <= 1e-14:
            return None
        pivot_vector = vectors[:, pivot].copy()
        remaining = [column for column in range(vectors.shape[1]) if column != pivot]
        if not remaining:
            break
        next_vectors = vectors[:, remaining] - np.outer(
            pivot_vector, vectors[item, remaining] / row[pivot]
        )
        try:
            vectors, _ = np.linalg.qr(next_vectors, mode="reduced")
        except np.linalg.LinAlgError:
            return None
    return selected if len(selected) == k and len(set(selected)) == k else None


def greedy_dpp_fill(kernel: np.ndarray, k: int,
                    quality_order: Sequence[int]) -> List[int]:
    """Deterministic DPP-MAP fallback, then top-quality fill if rank is short."""
    matrix = np.asarray(kernel, dtype=np.float64)
    n = int(matrix.shape[0])
    residual = np.maximum(np.diag(matrix).copy(), 0.0)
    factors = np.zeros((k, n), dtype=np.float64)
    selected: List[int] = []
    for step in range(min(k, n)):
        available = residual.copy()
        if selected:
            available[np.asarray(selected, dtype=np.int64)] = -np.inf
        chosen = int(np.argmax(available))
        pivot = float(available[chosen])
        if not math.isfinite(pivot) or pivot <= 1e-14:
            break
        selected.append(chosen)
        if step + 1 >= k:
            break
        if step == 0:
            update = matrix[chosen, :] / math.sqrt(pivot)
        else:
            projection = factors[:step, chosen] @ factors[:step, :]
            update = (matrix[chosen, :] - projection) / math.sqrt(pivot)
        factors[step, :] = update
        residual = np.maximum(residual - update * update, 0.0)
    for index in quality_order:
        value = int(index)
        if value not in selected:
            selected.append(value)
        if len(selected) >= k:
            break
    return selected[:k]


def sibling_token_class(token: str) -> Optional[str]:
    """Compatibility class for a fragment-internal terminal branch.

    The lexical flow vocabulary also contains attachment labels, fragment
    separators, ring closures, branches, bonds, and stereochemical markers.  A
    one-token alternative is chemically conservative only for atom tokens of the
    same broad syntactic kind.  In particular, attachment labels and separators
    return ``None`` and therefore remain bit-identical in every sibling.
    """
    if token in PLAIN_ALIPHATIC_ATOMS:
        return "plain_aliphatic_atom"
    if token in PLAIN_AROMATIC_ATOMS:
        return "plain_aromatic_atom"
    if not (token.startswith("[") and token.endswith("]")):
        return None
    if DUMMY_RE.fullmatch(token) or "*" in token:
        return None
    body = token[1:-1]
    match = re.match(r"\d*(se|as|[bcnops]|[A-Z][a-z]?)", body)
    if match is None:
        return None
    atom = match.group(1)
    return "bracket_aromatic_atom" if atom[0].islower() else "bracket_aliphatic_atom"


# ---------------------------------------------------------------------------
# fragment codec  (adapted from in_virtuo_gen/utils/fragments.py)
# ---------------------------------------------------------------------------


def _break_bonds(mol, bonds):
    """Break the given bonds, tagging both ends with a shared isotope label."""
    em = Chem.RWMol(mol)
    label = 1
    for spec in bonds:
        ia, ib = spec[0]
        bond = mol.GetBondBetweenAtoms(ia, ib)
        if bond is None:
            continue
        btype = bond.GetBondType()
        em.RemoveBond(ia, ib)
        for idx in (ia, ib):
            atom = Chem.Atom(0)
            atom.SetIsotope(label)
            atom.SetNoImplicit(True)
            new = em.AddAtom(atom)
            em.AddBond(idx, new, btype)
        label += 1
    res = em.GetMol()
    Chem.SanitizeMol(res)
    return res


def fragment_smiles(smiles: str, rng: random.Random) -> Optional[List[Tuple[str, int, int]]]:
    """Return canonically ordered ``(fragment_smiles, n_heavy, n_dummy)`` tuples."""
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return None
        bonds = list(BRICS.FindBRICSBonds(mol))
        if bonds:
            rng.shuffle(bonds)
            res = _break_bonds(mol, bonds[: MAX_FRAGS - 1])
        else:
            res = mol
        pieces = Chem.GetMolFrags(res, asMols=True, sanitizeFrags=True)
        if not pieces or len(pieces) > MAX_FRAGS:
            return None
        raw = []
        for piece in pieces:
            smi = Chem.MolToSmiles(piece, isomericSmiles=True)
            n_dummy = sum(1 for a in piece.GetAtoms() if a.GetAtomicNum() == 0)
            raw.append((smi, piece.GetNumAtoms() - n_dummy, n_dummy))
    except Exception:
        return None
    return _canonical_order(raw)


def _canonical_order(raw: List[Tuple[str, int, int]]) -> List[Tuple[str, int, int]]:
    """Deterministic fragment order + attachment relabelling in appearance order."""
    return _relabel_sequence(sorted(raw, key=lambda item: (-item[1], -item[2], item[0])))


def _relabel_sequence(ordered: List[Tuple[str, int, int]]) -> List[Tuple[str, int, int]]:
    """Renumber attachment labels of an already ordered fragment list."""
    mapping: Dict[int, int] = {}
    out = []
    for smi, n_atoms, n_dummy in ordered:
        for match in DUMMY_RE.finditer(smi):
            key = int(match.group(1))
            if key not in mapping:
                mapping[key] = len(mapping) + 1
        relabelled = DUMMY_RE.sub(lambda m: "[%d*]" % mapping[int(m.group(1))], smi)
        out.append((relabelled, n_atoms, n_dummy))
    if mapping and max(mapping.values()) > MAX_LABELS:
        return []
    return out


def brics_bonds(mol) -> List[Any]:
    try:
        return list(BRICS.FindBRICSBonds(mol))
    except Exception:
        return []


def brics_blocks(mol, bonds: Optional[List[Any]] = None, max_bonds: int = 10):
    """BRICS fragment graph of ``mol``: (atom groups, adjacency, heavy sizes).

    Atom indices refer to the *original* molecule, so a set of blocks maps back
    to a connected atom set that can be protected from fragmentation.
    """
    bonds = brics_bonds(mol) if bonds is None else bonds
    if not bonds:
        return None
    bonds = bonds[:max_bonds]
    try:
        res = _break_bonds(mol, bonds)
        groups = Chem.GetMolFrags(res)
    except Exception:
        return None
    n_orig = mol.GetNumAtoms()
    owner: Dict[int, int] = {}
    atoms: List[set] = []
    for pos, group in enumerate(groups):
        own = {a for a in group if a < n_orig}
        atoms.append(own)
        for a in own:
            owner[a] = pos
    adj: Dict[int, set] = {}
    for spec in bonds:
        ia, ib = spec[0]
        pa, pb = owner.get(ia), owner.get(ib)
        if pa is None or pb is None or pa == pb:
            continue
        adj.setdefault(pa, set()).add(pb)
        adj.setdefault(pb, set()).add(pa)
    sizes = [len(own) for own in atoms]
    if len(atoms) < 2:
        return None
    return atoms, adj, sizes


def block_core_atoms(mol, rng: random.Random, graph=None) -> Optional[set]:
    """A random CONNECTED block of the BRICS fragment graph, as an atom set.

    Used when the labeled history distinguishes only one molecule: a contiguous
    part of that molecule (which necessarily keeps its connector bonds and their
    attachment-typed neighbours together) is held while the remainder is
    re-refined.  Different draws hold different blocks, so the constrained
    proposals of one batch stay structurally spread.
    """
    graph = brics_blocks(mol) if graph is None else graph
    if graph is None:
        return None
    atoms, adj, sizes = graph
    total = float(sum(sizes)) or 1.0
    target = (CORE_FRAC_LO + (CORE_FRAC_HI - CORE_FRAC_LO) * rng.random()) * total
    start = rng.randrange(len(atoms))
    chosen = {start}
    covered = float(sizes[start])
    frontier = [n for n in adj.get(start, ())]
    while covered < target and frontier and len(chosen) < len(atoms) - 1:
        rng.shuffle(frontier)
        nxt = frontier.pop()
        if nxt in chosen:
            continue
        chosen.add(nxt)
        covered += sizes[nxt]
        frontier.extend(n for n in adj.get(nxt, ()) if n not in chosen)
    if len(chosen) >= len(atoms):
        return None
    core: set = set()
    for pos in chosen:
        core |= atoms[pos]
    if not core or len(core) > CORE_MAX_FRAC * mol.GetNumAtoms():
        return None
    return core


def fragment_with_core(mol, core_atoms: set, rng: random.Random,
                       bonds: Optional[List[Any]] = None
                       ) -> Optional[Tuple[str, List[str]]]:
    """Fragment ``mol`` while never breaking a bond internal to ``core_atoms``.

    Boundary bonds (exactly one end in the core) are broken first, so the whole
    connected core survives as a single fragment.  Returns
    ``(core_fragment, other_fragments)`` with paired isotope labels, the core
    first, or ``None`` when the core cannot be isolated.
    """
    core = set(core_atoms)
    if not core:
        return None
    bonds = brics_bonds(mol) if bonds is None else bonds
    if not bonds:
        return None
    boundary: List[Any] = []
    outside: List[Any] = []
    for spec in bonds:
        ia, ib = spec[0]
        in_a, in_b = ia in core, ib in core
        if in_a and in_b:
            continue                     # would sever the core -- never broken
        (boundary if (in_a or in_b) else outside).append(spec)
    if not boundary:
        return None
    rng.shuffle(boundary)
    rng.shuffle(outside)
    chosen = (boundary + outside)[: MAX_FRAGS - 1]
    try:
        res = _break_bonds(mol, chosen)
        groups = Chem.GetMolFrags(res)
        pieces = Chem.GetMolFrags(res, asMols=True, sanitizeFrags=True)
    except Exception:
        return None
    if not pieces or len(pieces) < 2 or len(pieces) > MAX_FRAGS:
        return None
    n_orig = mol.GetNumAtoms()
    core_item: Optional[Tuple[str, int, int]] = None
    others: List[Tuple[str, int, int]] = []
    try:
        for group, piece in zip(groups, pieces):
            smi = Chem.MolToSmiles(piece, isomericSmiles=True)
            n_dummy = sum(1 for a in piece.GetAtoms() if a.GetAtomicNum() == 0)
            item = (smi, piece.GetNumAtoms() - n_dummy, n_dummy)
            own = {a for a in group if a < n_orig}
            if core <= own:
                core_item = item
            else:
                others.append(item)
    except Exception:
        return None
    if core_item is None or not others:
        return None
    ordered = _relabel_sequence(
        [core_item] + sorted(others, key=lambda it: (-it[1], -it[2], it[0]))
    )
    if not ordered:
        return None
    return ordered[0][0], [item[0] for item in ordered[1:]]


def core_query(mol, core_atoms: set):
    """Query molecule for the exact clamped topology, derived from observations."""
    try:
        smarts = Chem.MolFragmentToSmarts(mol, atomsToUse=sorted(core_atoms))
    except Exception:
        return None
    if not smarts:
        return None
    try:
        return Chem.MolFromSmarts(smarts)
    except Exception:
        return None


def bridge_fragments(frags: Sequence[str]) -> Optional[str]:
    """Reconnect isotope-labelled fragments into one molecule."""
    if not frags:
        return None
    if len(frags) == 1:
        if DUMMY_RE.search(frags[0]):
            return None
        mol = Chem.MolFromSmiles(frags[0])
        if mol is None:
            return None
        return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
    mol = Chem.MolFromSmiles(".".join(frags))
    if mol is None:
        return None
    labels: Dict[int, List[int]] = {}
    for atom in mol.GetAtoms():
        if atom.GetAtomicNum() == 0:
            iso = atom.GetIsotope()
            if iso <= 0:
                return None
            labels.setdefault(iso, []).append(atom.GetIdx())
    if not labels or any(len(v) != 2 for v in labels.values()):
        return None
    connections = []
    for a1, a2 in labels.values():
        n1 = [(n.GetIdx(), mol.GetBondBetweenAtoms(a1, n.GetIdx()).GetBondType())
              for n in mol.GetAtomWithIdx(a1).GetNeighbors() if n.GetAtomicNum() != 0]
        n2 = [(n.GetIdx(), mol.GetBondBetweenAtoms(a2, n.GetIdx()).GetBondType())
              for n in mol.GetAtomWithIdx(a2).GetNeighbors() if n.GetAtomicNum() != 0]
        if not n1 or not n2:
            return None
        connections.append((n1[0][0], n2[0][0], n1[0][1]))
    em = Chem.RWMol(mol)
    for a1, a2, btype in connections:
        if a1 == a2 or em.GetBondBetweenAtoms(a1, a2) is not None:
            return None
        em.AddBond(a1, a2, order=btype)
    for idx in sorted([i for pair in labels.values() for i in pair], reverse=True):
        em.RemoveAtom(idx)
    out = em.GetMol()
    try:
        Chem.SanitizeMol(out)
    except Exception:
        return None
    if len(Chem.GetMolFrags(out)) != 1:
        return None
    try:
        smi = Chem.MolToSmiles(out, canonical=True, isomericSmiles=True)
    except Exception:
        return None
    check = Chem.MolFromSmiles(smi)
    if check is None or check.GetNumHeavyAtoms() < 3:
        return None
    return Chem.MolToSmiles(check, canonical=True, isomericSmiles=True)


def fragments_to_tokens(frags: Sequence[str]) -> List[str]:
    tokens: List[str] = []
    for i, frag in enumerate(frags):
        if i:
            tokens.append(SEP)
        tokens.extend(TOKEN_RE.findall(frag))
    return tokens


def tokens_to_fragments(tokens: Sequence[str]) -> Optional[List[str]]:
    pieces: List[List[str]] = [[]]
    for tok in tokens:
        if tok == SEP:
            pieces.append([])
        else:
            pieces[-1].append(tok)
    frags = ["".join(p) for p in pieces]
    if any(not f for f in frags):
        return None
    return frags


class Vocab:
    def __init__(self, tokens: Sequence[str]):
        self.itos = list(tokens)
        self.stoi = {tok: i for i, tok in enumerate(self.itos)}
        self.size = len(self.itos)
        self.first_content = 1

    def encode(self, tokens: Sequence[str]) -> Optional[List[int]]:
        out = []
        for tok in tokens:
            idx = self.stoi.get(tok)
            if idx is None:
                return None
            out.append(idx)
        return out

    def decode(self, ids: Sequence[int]) -> List[str]:
        return [self.itos[i] for i in ids if i != PAD_ID]


def encode_molecule(smiles: str, vocab: Vocab, rng: random.Random) -> Optional[List[int]]:
    frags = fragment_smiles(smiles, rng)
    if not frags:
        return None
    tokens = fragments_to_tokens([f[0] for f in frags])
    if not tokens or len(tokens) > BLOCK:
        return None
    return vocab.encode(tokens)


def decode_sequence(ids: Sequence[int], vocab: Vocab) -> Optional[str]:
    tokens = vocab.decode(ids)
    if not tokens:
        return None
    frags = tokens_to_fragments(tokens)
    if frags is None or len(frags) > MAX_FRAGS + 1:
        return None
    for frag in frags:
        if Chem.MolFromSmiles(frag) is None:
            return None
    return bridge_fragments(frags)


def strip_labels(frag: str) -> Optional[str]:
    """Canonical label-free identity of a fragment (attachment points -> ``*``)."""
    generic = DUMMY_RE.sub("[*]", frag)
    mol = Chem.MolFromSmiles(generic)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def relabel_generic(frag: str, start: int) -> Tuple[str, int]:
    """Assign sequential attachment labels to a ``*``-form fragment."""
    counter = [start]

    def repl(_match):
        value = counter[0]
        counter[0] += 1
        return "[%d*]" % value

    return re.sub(r"\[\*\]|\*", repl, frag), counter[0]


def label_dummies(generic: str, labels: Sequence[int]) -> Optional[str]:
    """Stamp explicit attachment labels onto a ``*``-form fragment."""
    parts = generic.replace("[*]", "*").split("*")
    if len(parts) - 1 != len(labels):
        return None
    out = parts[0]
    for label, part in zip(labels, parts[1:]):
        out += "[%d*]" % label + part
    return out


def recombine_fragments(pool1: Sequence[str], pool2: Sequence[str],
                        rng: random.Random) -> Optional[str]:
    """Attachment-typed recombination of two/three observed generic fragments."""
    if not pool1:
        return None
    if pool2 and len(pool1) >= 2 and rng.random() < 0.5:
        pieces = [label_dummies(rng.choice(pool1), [1]),
                  label_dummies(rng.choice(pool2), [1, 2]),
                  label_dummies(rng.choice(pool1), [2])]
    else:
        pieces = [label_dummies(rng.choice(pool1), [1]),
                  label_dummies(rng.choice(pool1), [1])]
    if any(piece is None for piece in pieces):
        return None
    return bridge_fragments(pieces)


# ---------------------------------------------------------------------------
# corpus preprocessing helpers (module level so that fork workers can see them)
# ---------------------------------------------------------------------------

_G: Dict[str, Any] = {}


def _worker_init(vocab_tokens: List[str], seed: int) -> None:
    _G["vocab"] = Vocab(vocab_tokens)
    _G["seed"] = seed


def _worker_chunk(job: Tuple[int, List[str]]) -> bytes:
    index, lines = job
    vocab: Vocab = _G["vocab"]
    rng = random.Random(_G["seed"] * 1000003 + index)
    rows = np.zeros((len(lines), BLOCK), dtype=np.uint8)
    kept = 0
    for smi in lines:
        if "." in smi:
            continue
        ids = encode_molecule(smi, vocab, rng)
        if ids is None:
            continue
        rows[kept, : len(ids)] = np.asarray(ids, dtype=np.uint8)
        kept += 1
    return rows[:kept].tobytes()


# ---------------------------------------------------------------------------
# model
# ---------------------------------------------------------------------------


def build_torch(device: str):
    import torch

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    cores = os.environ.get("HACO_CPU_CORES", "1")
    try:
        torch.set_num_threads(max(1, int(cores)))
    except Exception:
        pass
    return torch


def make_model_classes(torch):
    import torch.nn as nn
    import torch.nn.functional as F

    class Rotary(nn.Module):
        def __init__(self, dim: int, base: int = 10000):
            super().__init__()
            inv = 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))
            self.register_buffer("inv_freq", inv, persistent=False)
            self._cached = None

        def forward(self, length: int, device, dtype):
            if self._cached is None or self._cached[0] < length or self._cached[1] != device:
                pos = torch.arange(length, device=device).float()
                freqs = torch.outer(pos, self.inv_freq.to(device))
                self._cached = (length, device, freqs.cos(), freqs.sin())
            _, _, cos, sin = self._cached
            return (cos[:length].to(dtype)[None, :, None, :],
                    sin[:length].to(dtype)[None, :, None, :])

    def apply_rotary(x, cos, sin):
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    class WeightNorm(nn.Module):
        def __init__(self, dim: int):
            super().__init__()
            self.weight = nn.Parameter(torch.ones(dim))
            self.dim = dim

        def forward(self, x):
            out = F.layer_norm(x.float(), (self.dim,))
            return (out * self.weight[None, None, :]).to(x.dtype)

    class TimeEmbed(nn.Module):
        def __init__(self, hidden: int, freq_dim: int = 128):
            super().__init__()
            self.freq_dim = freq_dim
            self.mlp = nn.Sequential(
                nn.Linear(freq_dim, hidden), nn.SiLU(), nn.Linear(hidden, hidden)
            )

        def forward(self, t):
            half = self.freq_dim // 2
            freqs = torch.exp(
                -math.log(10000.0) * torch.arange(half, device=t.device).float() / half
            )
            args = (t.float() * 1000.0)[:, None] * freqs[None]
            emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
            return self.mlp(emb)

    class Block(nn.Module):
        def __init__(self, dim: int, heads: int, cond: int, dropout: float):
            super().__init__()
            self.heads = heads
            self.head_dim = dim // heads
            self.norm1 = WeightNorm(dim)
            self.qkv = nn.Linear(dim, 3 * dim, bias=False)
            self.proj = nn.Linear(dim, dim, bias=False)
            self.norm2 = WeightNorm(dim)
            self.mlp = nn.Sequential(
                nn.Linear(dim, 4 * dim), nn.GELU(approximate="tanh"), nn.Linear(4 * dim, dim)
            )
            self.ada = nn.Linear(cond, 6 * dim)
            self.ada.weight.data.zero_()
            self.ada.bias.data.zero_()
            self.dropout = dropout

        def forward(self, x, rot, c, mask):
            b, s, d = x.shape
            shift1, scale1, gate1, shift2, scale2, gate2 = self.ada(c)[:, None].chunk(6, dim=2)
            h = self.norm1(x) * (1 + scale1) + shift1
            qkv = self.qkv(h).view(b, s, 3, self.heads, self.head_dim)
            q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
            cos, sin = rot
            q = apply_rotary(q, cos, sin)
            k = apply_rotary(k, cos, sin)
            q, k, v = (t.transpose(1, 2) for t in (q, k, v))
            att = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
            att = att.transpose(1, 2).reshape(b, s, d)
            x = x + gate1 * F.dropout(self.proj(att), self.dropout, self.training)
            h = self.norm2(x) * (1 + scale2) + shift2
            x = x + gate2 * F.dropout(self.mlp(h), self.dropout, self.training)
            return x

    class FlowNet(nn.Module):
        def __init__(self, vocab_size: int, dim: int, layers: int, heads: int,
                     cond: int = 128, dropout: float = 0.05):
            super().__init__()
            self.embed = nn.Embedding(vocab_size, dim)
            self.time = TimeEmbed(cond)
            self.rotary = Rotary(dim // heads)
            self.blocks = nn.ModuleList(
                [Block(dim, heads, cond, dropout) for _ in range(layers)]
            )
            self.norm_out = WeightNorm(dim)
            self.ada_out = nn.Linear(cond, 2 * dim)
            self.ada_out.weight.data.zero_()
            self.ada_out.bias.data.zero_()
            self.head = nn.Linear(dim, vocab_size)
            self.head.weight.data.zero_()
            self.head.bias.data.zero_()

        def forward(self, x, t, mask):
            h = self.embed(x)
            c = F.silu(self.time(t))
            rot = self.rotary(x.shape[1], x.device, h.dtype)
            attn = mask[:, None, None, :]
            for block in self.blocks:
                h = block(h, rot, c, attn)
            shift, scale = self.ada_out(c)[:, None].chunk(2, dim=2)
            h = self.norm_out(h) * (1 + scale) + shift
            return self.head(h)

    return FlowNet


def sample_path(torch, t, x0, x1):
    """Uniform-source conditional path: keep each position from the data w.p. t."""
    keep = torch.rand(x1.shape, device=x1.device) < t[:, None]
    return torch.where(keep, x1, x0), keep


def time_weight(torch, t):
    """Reference loss weighting 1 / (1 - t^2), normalized to mean one."""
    w = 1.0 / (1.0 - t * t + 0.02)
    return w / w.mean()


# ---------------------------------------------------------------------------
# prepare
# ---------------------------------------------------------------------------


def build_vocab(corpus_path: str, seed: int, scan: int = 40000) -> List[str]:
    counter: collections.Counter = collections.Counter()
    rng = random.Random(seed)
    seen = 0
    with open(corpus_path, "r", encoding="utf-8") as handle:
        for line in handle:
            smi = line.strip()
            if not smi or "." in smi:
                continue
            frags = fragment_smiles(smi, rng)
            if not frags:
                continue
            counter.update(fragments_to_tokens([f[0] for f in frags]))
            seen += 1
            if seen >= scan:
                break
    tokens = ["<pad>", SEP]
    tokens += ["[%d*]" % i for i in range(1, MAX_LABELS + 1)]
    forced = set(tokens)
    for tok, count in sorted(counter.items(), key=lambda kv: (-kv[1], kv[0])):
        if tok in forced:
            continue
        if count >= 5:
            tokens.append(tok)
    return tokens


def run_prepare(args) -> int:
    started = time.time()
    seed = int(args.seed)
    random.seed(seed)
    np.random.seed(seed)

    artifact = args.artifact_dir
    os.makedirs(artifact, exist_ok=True)
    device = args.device
    log("prepare: device=%s corpus=%s" % (device, args.corpus))

    vocab_tokens = build_vocab(args.corpus, seed)
    if len(vocab_tokens) > 255:
        vocab_tokens = vocab_tokens[:255]
    vocab = Vocab(vocab_tokens)
    log("prepare: vocab=%d tokens (%.1fs)" % (vocab.size, time.time() - started))

    with open(args.corpus, "r", encoding="utf-8") as handle:
        lines = [ln.strip() for ln in handle if ln.strip()]
    log("prepare: corpus rows=%d" % len(lines))

    max_rows = 1_300_000 if device == "cuda" else 200_000
    if len(lines) > max_rows:
        rng = random.Random(seed + 1)
        lines = rng.sample(lines, max_rows)

    cores = int(os.environ.get("HACO_CPU_CORES", "0") or 0)
    if cores <= 0:
        cores = min(8, os.cpu_count() or 1)
    workers = max(1, min(cores, 12))

    chunk = 2000
    jobs = [(i, lines[i * chunk:(i + 1) * chunk])
            for i in range((len(lines) + chunk - 1) // chunk)]
    frag_deadline = started + (800.0 if device == "cuda" else 400.0)

    blocks: List[np.ndarray] = []
    if workers > 1:
        import multiprocessing as mp

        ctx = mp.get_context("fork")
        with ctx.Pool(workers, initializer=_worker_init,
                      initargs=(vocab_tokens, seed)) as pool:
            for payload in pool.imap_unordered(_worker_chunk, jobs, chunksize=2):
                arr = np.frombuffer(payload, dtype=np.uint8).reshape(-1, BLOCK)
                if arr.size:
                    blocks.append(arr.copy())
                if time.time() > frag_deadline:
                    pool.terminate()
                    break
    else:
        _worker_init(vocab_tokens, seed)
        for job in jobs:
            arr = np.frombuffer(_worker_chunk(job), dtype=np.uint8).reshape(-1, BLOCK)
            if arr.size:
                blocks.append(arr.copy())
            if time.time() > frag_deadline:
                break

    del lines, jobs
    data = np.concatenate(blocks, axis=0) if blocks else np.zeros((0, BLOCK), np.uint8)
    del blocks
    log("prepare: fragmented %d sequences (%.1fs, %d workers)"
        % (data.shape[0], time.time() - started, workers))
    if data.shape[0] < 1000:
        raise RuntimeError("fragmentation produced too few sequences")

    lengths = (data != PAD_ID).sum(axis=1)
    hist = np.bincount(lengths, minlength=BLOCK + 1).astype(np.int64)

    rng = np.random.default_rng(seed + 7)
    anchor_idx = rng.choice(data.shape[0], size=min(40000, data.shape[0]), replace=False)
    anchor = data[anchor_idx].copy()

    torch = build_torch(device)
    torch.manual_seed(seed)
    FlowNet = make_model_classes(torch)

    if device == "cuda" and torch.cuda.is_available():
        dev = torch.device("cuda:0")
        torch.cuda.manual_seed_all(seed)
        dim, layers, heads, batch = 384, 12, 6, 192
        train_deadline = started + 3050.0
    else:
        dev = torch.device("cpu")
        dim, layers, heads, batch = 192, 4, 4, 64
        train_deadline = started + 1500.0

    model = FlowNet(vocab.size, dim, layers, heads).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    log("prepare: model dim=%d layers=%d params=%.2fM" % (dim, layers, n_params / 1e6))

    base_lr = 3e-4
    opt = torch.optim.AdamW(model.parameters(), lr=base_lr, betas=(0.9, 0.98),
                            weight_decay=0.01)
    max_steps = 40000
    warmup = 400
    use_amp = dev.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp else torch.float32

    data_t = torch.from_numpy(data)
    n_rows = data_t.shape[0]
    gen = torch.Generator().manual_seed(seed + 11)
    train_start = time.time()
    span = max(60.0, train_deadline - train_start)

    model.train()
    step = 0
    running = 0.0
    while step < max_steps:
        now = time.time()
        if step % 25 == 0 and now > train_deadline:
            break
        idx = torch.randint(0, n_rows, (batch,), generator=gen)
        x1 = data_t[idx].long().to(dev)
        token_mask = x1 != PAD_ID
        width = max(int(token_mask.sum(dim=1).max().item()), 8)
        x1 = x1[:, :width].contiguous()
        token_mask = token_mask[:, :width].contiguous()

        u0 = torch.rand(1, device=dev)
        offs = torch.arange(1, batch + 1, device=dev, dtype=torch.float32) / batch
        t = ((u0 + offs) % 1.0) * 0.98
        x0 = torch.randint(vocab.first_content, vocab.size, x1.shape, device=dev)
        xt, _ = sample_path(torch, t, x0, x1)
        xt = torch.where(token_mask, xt, torch.full_like(xt, PAD_ID))

        progress = min(1.0, (now - train_start) / span)
        cosine = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
        lr = base_lr * min(1.0, (step + 1) / warmup) * cosine
        for group in opt.param_groups:
            group["lr"] = lr
        with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
            logits = model(xt, t, token_mask)
        loss_tok = torch.nn.functional.cross_entropy(
            logits.float().transpose(1, 2), x1, reduction="none"
        )
        weight = time_weight(torch, t)
        loss = (loss_tok * token_mask.float() * weight[:, None]).sum() / token_mask.sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        running += float(loss.detach())
        step += 1
        if step % 500 == 0:
            log("prepare: step %d loss %.4f lr %.2e elapsed %.0fs"
                % (step, running / 500.0, lr, time.time() - started))
            running = 0.0

    log("prepare: trained %d steps (%.1fs)" % (step, time.time() - started))

    torch.save({k: v.cpu() for k, v in model.state_dict().items()},
               os.path.join(artifact, "model.pt"))
    np.save(os.path.join(artifact, "anchor.npy"), anchor)
    np.save(os.path.join(artifact, "length_hist.npy"), hist)
    with open(os.path.join(artifact, "config.json"), "w", encoding="utf-8") as handle:
        json.dump(
            {
                "vocab": vocab_tokens,
                "dim": dim,
                "layers": layers,
                "heads": heads,
                "block": BLOCK,
                "max_frags": MAX_FRAGS,
                "device": device,
                "train_steps": step,
                "train_rows": int(n_rows),
                "seed": seed,
            },
            handle,
        )
    log("prepare: done in %.1fs" % (time.time() - started))
    return 0


# ---------------------------------------------------------------------------
# run: optimizer
# ---------------------------------------------------------------------------


class Observation:
    __slots__ = ("smiles", "score", "encodings", "frag_keys")

    def __init__(self, smiles: str, score: float):
        self.smiles = smiles
        self.score = score
        self.encodings: List[List[int]] = []
        self.frag_keys: List[Tuple[str, int, int]] = []


class Optimizer:
    def __init__(self, artifact_dir: str, device: str, seed: int):
        self.started = time.monotonic()
        self.device_name = device
        self.seed = seed
        self.rng = random.Random(seed)
        self.np_rng = np.random.default_rng(seed)
        # Selection randomness is isolated from uniform-flow construction: the
        # new k-DPP may change future generation through its labels, but merely
        # drawing a DPP subset does not shift the generator's existing RNG stream.
        self.dpp_rng = np.random.default_rng(seed ^ 0xD33F5EED)
        self.origin_name = "control"
        self.search_profile = "control"
        self.search_archive_keys: set = set()
        # Cross-origin molecular identities are protocol exclusions only.  They
        # never become this origin's observations, labels, seen/archive state,
        # surrogate data, or feedback.
        self.protocol_forbidden: set = set()
        self.feedback_frozen = False
        self.pending_surrogate_means: Dict[str, float] = {}
        self.restart_count = 0

        self.vocab: Optional[Vocab] = None
        self.sibling_ids_by_class: Dict[str, List[int]] = {}
        self.block = BLOCK
        self.model = None
        self.torch = None
        self.dev = None
        self.opt = None
        self.anchor = None

        cfg: Optional[Dict[str, Any]] = None
        try:
            with open(os.path.join(artifact_dir, "config.json"), "r", encoding="utf-8") as fh:
                cfg = json.load(fh)
            self.vocab = Vocab(cfg["vocab"])
            self.block = int(cfg.get("block", BLOCK))
            for token_id, token in enumerate(self.vocab.itos):
                token_class = sibling_token_class(token)
                if token_class is not None:
                    self.sibling_ids_by_class.setdefault(token_class, []).append(token_id)
        except Exception as exc:            # pragma: no cover - degraded path
            cfg = None
            log("run: artifact config unavailable (%r); fragment recombination only" % (exc,))

        hist: Optional[np.ndarray]
        try:
            hist = np.load(os.path.join(artifact_dir, "length_hist.npy")).astype(np.float64)
        except Exception:
            hist = None
        if hist is None or hist.size < 13:
            hist = np.ones(self.block + 1, dtype=np.float64)
        hist = hist[: self.block + 1].copy()
        hist[:12] = 0.0
        if hist.sum() <= 0:
            hist = np.ones(self.block + 1, dtype=np.float64)
            hist[:12] = 0.0
        self.length_p = hist / hist.sum()
        self.length_v = np.arange(len(hist))

        if cfg is not None:
            try:
                self.torch = build_torch(device)
                self.torch.manual_seed(seed)
                FlowNet = make_model_classes(self.torch)
                if device == "cuda" and self.torch.cuda.is_available():
                    self.dev = self.torch.device("cuda:0")
                    self.torch.cuda.manual_seed_all(seed)
                else:
                    self.dev = self.torch.device("cpu")
                model = FlowNet(self.vocab.size, int(cfg["dim"]), int(cfg["layers"]),
                                int(cfg["heads"])).to(self.dev)
                state = self.torch.load(os.path.join(artifact_dir, "model.pt"),
                                        map_location="cpu", weights_only=True)
                model.load_state_dict(state)
                model.eval()
                self.model = model
                self.opt = self.torch.optim.AdamW(model.parameters(), lr=1e-4,
                                                  betas=(0.9, 0.98), weight_decay=0.0)
                anchor = np.load(os.path.join(artifact_dir, "anchor.npy"))
                self.anchor = self.torch.from_numpy(anchor.astype(np.int64))
            except Exception as exc:        # pragma: no cover - degraded path
                self.model = None
                self.opt = None
                self.anchor = None
                log("run: flow model unavailable (%r); fragment recombination only" % (exc,))

        self.observations: List[Observation] = []
        self.by_smiles: Dict[str, Observation] = {}
        self.seen: set = set()
        self.round = 0
        self.total_rounds = 29
        self.degenerate_last = False
        self.stagnation = 0
        self.best_top10: List[float] = []
        self.generic_cache: Dict[str, Optional[str]] = {}
        self.fp_cache: Dict[str, Any] = {}
        self.gp_fp_cache: Dict[Tuple[str, str], Optional[np.ndarray]] = {}
        self.gp_log_weights: Dict[str, float] = {
            kind: 0.0 for kind in GP_FINGERPRINTS
        }
        # These models are fitted on the observations available when a batch is
        # proposed.  ``observe`` uses that pre-batch state for genuine
        # out-of-sample predictive-likelihood weight updates, then invalidates it.
        self.gp_models: Dict[str, Dict[str, Any]] = {}
        self.gp_last_weights: Dict[str, float] = {}
        self.gp_last_ei: Tuple[float, float] = (0.0, 0.0)
        self.gp_selector_stats: Dict[str, Any] = {}
        self.mol_cache: Dict[str, Any] = {}
        self.bond_cache: Dict[str, List[Any]] = {}
        self.block_cache: Dict[str, Any] = {}
        self._mcs_key: Tuple[str, ...] = ()
        self._mcs_query = None
        self.cum: collections.Counter = collections.Counter()
        self.batch_index = 0
        self.dup_rate = 0.0
        self.optimizer_seconds = 0.0

    # -- budget helpers ----------------------------------------------------

    def elapsed(self) -> float:
        return time.monotonic() - self.started

    def pressure(self) -> int:
        el = self.elapsed()
        if el > 3050:
            return 2
        if el > 2500:
            return 1
        return 0

    def flow_steps(self) -> int:
        pressure = self.pressure()
        if self.search_profile == "pristine_restart":
            return (96, 40, 12)[pressure]
        if self.search_profile == "precollapse_restart":
            return (80, 40, 12)[pressure]
        return (64, 32, 12)[pressure]

    def pool_size(self) -> int:
        return (48, 32, 16)[self.pressure()]

    # -- isolated restart checkpoints ------------------------------------

    @classmethod
    def _checkpoint_cpu_copy(cls, value):
        if hasattr(value, "detach") and hasattr(value, "cpu"):
            return value.detach().cpu().clone()
        if isinstance(value, dict):
            return {key: cls._checkpoint_cpu_copy(item)
                    for key, item in value.items()}
        if isinstance(value, list):
            return [cls._checkpoint_cpu_copy(item) for item in value]
        if isinstance(value, tuple):
            return tuple(cls._checkpoint_cpu_copy(item) for item in value)
        return copy.deepcopy(value)

    def snapshot_checkpoint(self) -> Dict[str, Any]:
        """Model/optimizer checkpoint owned by exactly this origin."""
        model_state = None
        optimizer_state = None
        if self.model is not None:
            model_state = {
                key: tensor.detach().cpu().clone()
                for key, tensor in self.model.state_dict().items()
            }
        if self.opt is not None:
            optimizer_state = self._checkpoint_cpu_copy(self.opt.state_dict())
        return {
            "model": model_state,
            "optimizer": optimizer_state,
            "origin_round": int(self.round),
            "archive_keys": tuple(sorted(self.search_archive_keys)),
            "profile": self.search_profile,
        }

    def restore_checkpoint(self, checkpoint: Dict[str, Any]) -> bool:
        """Restore only this origin's generator and optimizer state."""
        if self.model is None or checkpoint.get("model") is None:
            return False
        self.model.load_state_dict(checkpoint["model"])
        self.model.eval()
        self.opt = self.torch.optim.AdamW(
            self.model.parameters(), lr=1e-4,
            betas=(0.9, 0.98), weight_decay=0.0,
        )
        optimizer_state = checkpoint.get("optimizer")
        if optimizer_state is not None:
            self.opt.load_state_dict(copy.deepcopy(optimizer_state))
        self.restart_count += 1
        return True

    def configure_restart(self, profile: str,
                          checkpoint: Dict[str, Any]) -> Dict[str, Any]:
        """Apply a joint checkpoint/archive/mixture/noise/depth restart."""
        if profile not in ("pristine_restart", "precollapse_restart"):
            raise ValueError("unknown restart profile")
        restored = self.restore_checkpoint(checkpoint)
        self.search_profile = profile
        usable = [observation for observation in self.observations
                  if observation.encodings]
        if profile == "pristine_restart":
            # The old unspecialized checkpoint keeps the complete initial
            # archive and relies on its prior-heavy, strongly re-noised path.
            archive = usable
        else:
            # A pre-collapse checkpoint uses a compact high-rank/diverse archive
            # so its local/constrained mixture cannot inherit an already
            # collapsed analogue series.
            ranked = sorted(usable, key=lambda observation: observation.score,
                            reverse=True)
            archive = ranked[:1]
            capacity = min(len(ranked), max(3, int(math.ceil(
                math.sqrt(max(1, len(ranked)))
            ))))
            archive_fps = [self.fingerprint(ranked[0].smiles)] if ranked else []
            while len(archive) < capacity:
                valid_fps = [fp for fp in archive_fps if fp is not None]

                def diversity_key(observation: Observation) -> Tuple[float, float]:
                    fp = self.fingerprint(observation.smiles)
                    if fp is None:
                        diversity = -1.0
                    elif not valid_fps:
                        diversity = 1.0
                    else:
                        diversity = 1.0 - max(
                            DataStructs.BulkTanimotoSimilarity(fp, valid_fps)
                        )
                    return float(diversity), observation.score

                remaining = [observation for observation in ranked
                             if observation not in archive]
                if not remaining:
                    break
                chosen = max(remaining, key=diversity_key)
                archive.append(chosen)
                archive_fps.append(self.fingerprint(chosen.smiles))
        self.search_archive_keys = {observation.smiles for observation in archive}
        self.stagnation = 0
        self.degenerate_last = False
        lo, hi = self.t_window()
        regime, elites = self.regime()
        has_core = bool(elites) and regime in ("gated", "dense") \
            and self.vocab is not None
        mixture = self.mixture(regime, has_core)
        return {
            "restored": bool(restored),
            "profile": profile,
            "checkpoint_origin_round": int(checkpoint.get("origin_round", 0)),
            "archive_size": len(self.search_archive_keys),
            "archive_keys_hash": hashlib.sha256(
                "\n".join(sorted(self.search_archive_keys)).encode("utf-8")
            ).hexdigest()[:16],
            "mixture": {key: float(value)
                        for key, value in sorted(mixture.items())},
            "t_window": [float(lo), float(hi)],
            "flow_steps": int(self.flow_steps()),
            "joint_dimensions_changed": [
                "checkpoint_age", "archive_composition", "proposal_mixture",
                "renoising_window", "refinement_depth",
            ],
            "joint_restart_invariant_ok": bool(
                restored and self.search_archive_keys
                and self.search_profile == profile
                and self.flow_steps() != (64, 32, 12)[self.pressure()]
            ),
        }

    # -- observation bookkeeping ------------------------------------------

    def add_observation(self, smiles: str, score: float) -> Observation:
        obs = self.by_smiles.get(smiles)
        if obs is not None:
            return obs
        obs = Observation(smiles, float(score))
        stable = int(hashlib.md5(smiles.encode("utf-8")).hexdigest()[:8], 16)
        det = random.Random(stable)
        frags = fragment_smiles(smiles, det)
        if frags:
            obs.frag_keys = frags
        if self.vocab is not None:
            for k in range(N_AUG):
                aug = random.Random(self.seed * 7919 + k * 104729 + stable)
                ids = encode_molecule(smiles, self.vocab, aug)
                if ids is not None and ids not in obs.encodings:
                    obs.encodings.append(ids)
        self.observations.append(obs)
        self.by_smiles[smiles] = obs
        self.seen.add(smiles)
        return obs

    def scores(self) -> List[float]:
        return [o.score for o in self.observations]

    def modal(self) -> Tuple[float, float]:
        scores = self.scores()
        if not scores:
            return 0.0, 1.0
        counts = collections.Counter(scores)
        value, count = counts.most_common(1)[0]
        return value, count / len(scores)

    # -- elite / regime logic ---------------------------------------------

    def regime(self) -> Tuple[str, List[Observation]]:
        """Return (regime, elite pool).  Purely rank/tie based -- never an epsilon."""
        usable = [o for o in self.observations if o.encodings]
        if self.search_archive_keys:
            archived = [o for o in usable if o.smiles in self.search_archive_keys]
            if archived:
                usable = archived
            archive_scores = [o.score for o in usable]
            counts = collections.Counter(archive_scores)
            modal_v, modal_n = counts.most_common(1)[0] if counts else (0.0, 0)
            tie_frac = modal_n / max(1, len(archive_scores))
        else:
            # Bit-for-bit inherited control semantics.
            modal_v, tie_frac = self.modal()
        if not usable:
            return "blind", []
        if tie_frac >= 0.5:
            above = [o for o in usable if o.score > modal_v]
            if not above:
                return "blind", usable
            above.sort(key=lambda o: o.score, reverse=True)
            return "gated", above[:ELITE_K]
        ranked = sorted(usable, key=lambda o: o.score, reverse=True)
        if len({o.score for o in ranked}) <= 1:
            return "blind", ranked
        return "dense", ranked[:ELITE_K]

    def pick_parent(self, elites: List[Observation]) -> Observation:
        weights = [1.0 / (i + 1.0) for i in range(len(elites))]
        total = sum(weights)
        draw = self.rng.random() * total
        acc = 0.0
        for obs, w in zip(elites, weights):
            acc += w
            if draw <= acc:
                return obs
        return elites[-1]

    def generic_key(self, frag: str) -> Optional[str]:
        if frag not in self.generic_cache:
            self.generic_cache[frag] = strip_labels(frag)
        return self.generic_cache[frag]

    def fingerprint(self, smiles: str):
        if smiles in self.fp_cache:
            return self.fp_cache[smiles]
        mol = Chem.MolFromSmiles(smiles)
        fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024) \
            if mol is not None else None
        self.fp_cache[smiles] = fp
        return fp

    # -- complementary-fingerprint structured GPs -----------------------

    def gp_fingerprint(self, smiles: str, kind: str) -> Optional[np.ndarray]:
        """A cached binary view used by one member of the GP ensemble."""
        key = (kind, smiles)
        if key in self.gp_fp_cache:
            return self.gp_fp_cache[key]
        mol = self.mol_for(smiles)
        fp = None
        try:
            if mol is None:
                fp = None
            elif kind == "ecfp":
                fp = AllChem.GetMorganFingerprintAsBitVect(mol, 2, nBits=1024)
            elif kind == "fcfp":
                fp = AllChem.GetMorganFingerprintAsBitVect(
                    mol, 2, nBits=1024, useFeatures=True
                )
            elif kind == "rdk":
                fp = Chem.RDKFingerprint(mol, fpSize=1024)
            elif kind == "atom_pair":
                fp = rdMolDescriptors.GetHashedAtomPairFingerprintAsBitVect(
                    mol, nBits=1024
                )
            elif kind == "torsion":
                fp = rdMolDescriptors.GetHashedTopologicalTorsionFingerprintAsBitVect(
                    mol, nBits=1024
                )
            elif kind == "maccs":
                fp = MACCSkeys.GenMACCSKeys(mol)
        except Exception:
            fp = None
        if fp is None:
            self.gp_fp_cache[key] = None
            return None
        arr = np.zeros(int(fp.GetNumBits()), dtype=np.uint8)
        try:
            DataStructs.ConvertToNumpyArray(fp, arr)
        except Exception:
            self.gp_fp_cache[key] = None
            return None
        self.gp_fp_cache[key] = arr
        return arr

    @staticmethod
    def tanimoto_matrix(left: np.ndarray, right: np.ndarray) -> np.ndarray:
        """Dense Tanimoto kernel for two binary fingerprint matrices."""
        lhs = np.asarray(left, dtype=np.float64)
        rhs = np.asarray(right, dtype=np.float64)
        intersection = lhs @ rhs.T
        denominator = (lhs.sum(axis=1)[:, None] + rhs.sum(axis=1)[None, :]
                       - intersection)
        out = np.divide(intersection, denominator,
                        out=np.zeros_like(intersection), where=denominator > 0)
        return out

    def fit_gp_models(self) -> Dict[str, Dict[str, Any]]:
        """Fit independent Tanimoto GPs on the current task-local history.

        Scores are standardized once for numerical conditioning; every model
        sees exactly the same labels and differs only in molecular view.  Model
        weights are not in-sample fit scores: they are accumulated from the
        predictive likelihood of batches that arrived after the prior fit.
        """
        if len(self.observations) < 3:
            self.gp_models = {}
            self.gp_last_weights = {}
            return self.gp_models
        scores = np.asarray(self.scores(), dtype=np.float64)
        centre = float(scores.mean())
        scale = float(scores.std())
        if not math.isfinite(scale) or scale < 1e-8:
            self.gp_models = {}
            self.gp_last_weights = {}
            return self.gp_models
        target = (scores - centre) / scale
        models: Dict[str, Dict[str, Any]] = {}
        for kind in GP_FINGERPRINTS:
            vectors = [self.gp_fingerprint(obs.smiles, kind)
                       for obs in self.observations]
            if any(vec is None for vec in vectors):
                continue
            train = np.stack(vectors, axis=0)
            kernel = self.tanimoto_matrix(train, train)
            kernel = 0.5 * (kernel + kernel.T)
            diagonal = np.diag_indices_from(kernel)
            kernel[diagonal] += GP_NOISE + GP_JITTER
            try:
                chol = np.linalg.cholesky(kernel)
                alpha = solve_triangular(
                    chol.T,
                    solve_triangular(chol, target, lower=True, check_finite=False),
                    lower=False,
                    check_finite=False,
                )
            except np.linalg.LinAlgError:
                # A second, still-small diagonal guard handles repeated
                # fingerprints without turning a single bad view into a failure
                # of the acquisition layer.
                kernel[diagonal] += 100.0 * GP_JITTER
                try:
                    chol = np.linalg.cholesky(kernel)
                    alpha = solve_triangular(
                        chol.T,
                        solve_triangular(chol, target, lower=True, check_finite=False),
                        lower=False,
                        check_finite=False,
                    )
                except np.linalg.LinAlgError:
                    continue
            models[kind] = {
                "kind": kind,
                "train": train,
                "chol": chol,
                "alpha": alpha,
                "centre": centre,
                "scale": scale,
                "noise": GP_NOISE,
            }
        self.gp_models = models
        self.gp_last_weights = self.gp_weights(models)
        return models

    def gp_weights(self, models: Optional[Dict[str, Dict[str, Any]]] = None
                   ) -> Dict[str, float]:
        """Predictive-likelihood weights with a small uniform robustness floor."""
        models = self.gp_models if models is None else models
        kinds = [kind for kind in GP_FINGERPRINTS if kind in models]
        if not kinds:
            return {}
        logs = np.asarray([self.gp_log_weights[kind] for kind in kinds],
                          dtype=np.float64)
        logs -= float(logs.max())
        raw = np.exp(np.clip(logs, -50.0, 0.0))
        raw /= max(float(raw.sum()), 1e-12)
        # Early batches are noisy.  Retaining support for every complementary
        # view is the ensemble analogue of a proper prior, not a task heuristic.
        raw = 0.9 * raw + 0.1 / len(kinds)
        return {kind: float(value) for kind, value in zip(kinds, raw)}

    def gp_predict_model(self, model: Dict[str, Any], smiles: Sequence[str]
                         ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        vectors = [self.gp_fingerprint(smi, model["kind"]) for smi in smiles]
        if any(vec is None for vec in vectors):
            return None
        test = np.stack(vectors, axis=0)
        cross = self.tanimoto_matrix(model["train"], test)
        mean_z = cross.T @ model["alpha"]
        try:
            solved = solve_triangular(model["chol"], cross, lower=True,
                                      check_finite=False)
        except (ValueError, np.linalg.LinAlgError):
            return None
        var_z = np.maximum(1e-8, 1.0 - np.sum(solved * solved, axis=0))
        mean = model["centre"] + model["scale"] * mean_z
        variance = (model["scale"] ** 2) * var_z
        return mean, variance

    def update_gp_likelihood(self, labeled: Sequence[Tuple[str, float]]) -> None:
        """Update critic weights using only genuinely held-out batch labels."""
        if not labeled or not self.gp_models:
            return
        smiles = [smi for smi, _ in labeled]
        actual = np.asarray([score for _, score in labeled], dtype=np.float64)
        for kind, model in self.gp_models.items():
            predicted = self.gp_predict_model(model, smiles)
            if predicted is None:
                continue
            mean, latent_var = predicted
            variance = latent_var + (model["scale"] ** 2) * model["noise"]
            variance = np.maximum(variance, 1e-12)
            logp = -0.5 * ((actual - mean) ** 2 / variance
                           + np.log(2.0 * math.pi * variance))
            # A batch contributes one unit of evidence, preventing its ten
            # correlated members from making a critic irreversible at once.
            evidence = float(np.mean(np.clip(logp, -20.0, 20.0)))
            self.gp_log_weights[kind] += evidence
        if self.gp_log_weights:
            offset = max(self.gp_log_weights.values())
            for kind in self.gp_log_weights:
                self.gp_log_weights[kind] -= offset

    def gp_predict_posterior(self, model: Dict[str, Any], smiles: Sequence[str]
                             ) -> Optional[Tuple[np.ndarray, np.ndarray]]:
        """Joint latent posterior mean/covariance for one fingerprint GP."""
        vectors = [self.gp_fingerprint(smi, model["kind"]) for smi in smiles]
        if any(vector is None for vector in vectors):
            return None
        test = np.stack(vectors, axis=0)
        cross = self.tanimoto_matrix(model["train"], test)
        try:
            solved = solve_triangular(model["chol"], cross, lower=True,
                                      check_finite=False)
        except (ValueError, np.linalg.LinAlgError):
            return None
        mean_z = cross.T @ model["alpha"]
        prior = self.tanimoto_matrix(test, test)
        covariance_z = prior - solved.T @ solved
        covariance_z = 0.5 * (covariance_z + covariance_z.T)
        mean = model["centre"] + model["scale"] * mean_z
        covariance = (model["scale"] ** 2) * covariance_z
        return mean, covariance

    def gp_global_logei(self, pool: Sequence[str]
                        ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray],
                                   Optional[np.ndarray]]:
        """Global likelihood-weighted LogEI, LogPI, and posterior covariance.

        Every candidate uses the same task-global six-view likelihood weights.
        Expected improvements are mixed in log space, while the covariance is
        the corresponding weighted average of the six latent GP posteriors.
        """
        models = self.fit_gp_models()
        weights = self.gp_last_weights
        if not models or not weights or not pool:
            return None, None, None
        best = max(self.scores())
        component_logei: List[np.ndarray] = []
        component_logpi: List[np.ndarray] = []
        component_covariance: List[np.ndarray] = []
        component_weight: List[float] = []
        for kind, model in models.items():
            weight = weights.get(kind, 0.0)
            if weight <= 0.0:
                continue
            posterior = self.gp_predict_posterior(model, pool)
            if posterior is None:
                continue
            mean, covariance = posterior
            variance = np.maximum(np.diag(covariance), 1e-15)
            sigma = np.sqrt(variance)
            gain = mean - best
            z = gain / sigma
            component_logei.append(normal_log_expected_improvement(gain, sigma))
            component_logpi.append(log_ndtr(z))
            component_covariance.append(covariance)
            component_weight.append(float(weight))
        if not component_weight:
            return None, None, None

        normalized = np.asarray(component_weight, dtype=np.float64)
        normalized /= max(float(normalized.sum()), 1e-15)
        log_weights = np.log(np.maximum(normalized, 1e-300))[:, None]
        logei = np.logaddexp.reduce(
            np.stack(component_logei, axis=0) + log_weights, axis=0
        )
        logpi = np.logaddexp.reduce(
            np.stack(component_logpi, axis=0) + log_weights, axis=0
        )
        covariance = np.zeros_like(component_covariance[0])
        for weight, matrix in zip(normalized, component_covariance):
            covariance += float(weight) * matrix
        covariance = 0.5 * (covariance + covariance.T)
        # Tanimoto kernels are PSD; only remove roundoff-scale negative modes.
        try:
            values, vectors = np.linalg.eigh(covariance)
            values = np.maximum(values, 0.0)
            covariance = (vectors * values[None, :]) @ vectors.T
            covariance = 0.5 * (covariance + covariance.T)
        except np.linalg.LinAlgError:
            diagonal = np.maximum(np.diag(covariance), 1e-15)
            covariance = np.diag(diagonal)
        ordinary = np.exp(np.clip(logei, -745.0, 700.0))
        self.gp_last_ei = (float(ordinary.min()), float(ordinary.max()))
        return logei, logpi, covariance

    def gp_diagnostic_mean(self, smiles: Sequence[str]) -> Optional[np.ndarray]:
        """Likelihood-weighted mean for held-out rank diagnostics only.

        This consumes the already-fitted pre-batch GP state and never changes
        candidate ordering, the credible set, LogEI, or k-DPP selection.
        """
        if not smiles or not self.gp_models or not self.gp_last_weights:
            return None
        total = np.zeros(len(smiles), dtype=np.float64)
        weight_sum = 0.0
        for kind, model in self.gp_models.items():
            weight = float(self.gp_last_weights.get(kind, 0.0))
            if weight <= 0.0:
                continue
            predicted = self.gp_predict_model(model, smiles)
            if predicted is None:
                continue
            mean, _variance = predicted
            total += weight * mean
            weight_sum += weight
        if weight_sum <= 0.0:
            return None
        return total / weight_sum

    def prescreen(self, pool: Sequence[str]) -> List[int]:
        """Select ten jointly with a credible-set, quality-weighted k-DPP."""
        self.gp_selector_stats = {
            "gp_logei_range": [0.0, 0.0],
            "gp_logei_quantiles": [0.0, 0.0, 0.0, 0.0, 0.0],
            "gp_logpi_range": [0.0, 0.0],
            "credible_set_initial": 0,
            "credible_set_size": 0,
            "credible_fallback_added": 0,
            "dpp_method": "pool_all",
            "dpp_covariance_rank": 0,
            "dpp_covariance_diag_range": [0.0, 0.0],
            "dpp_quality_range": [0.0, 0.0],
            "dpp_selected_logdet": None,
            "dpp_selected_mean_abs_correlation": 0.0,
            "dpp_selected_max_abs_correlation": 0.0,
            "dpp_selected_logei_ranks": list(range(1, len(pool) + 1)),
        }
        if len(pool) <= BATCH_SIZE:
            # Still fit: its state supplies held-out likelihood evidence when the
            # evaluator returns this batch, even if there is nothing to rank.
            self.fit_gp_models()
            return list(range(len(pool)))

        logei, logpi, covariance = self.gp_global_logei(pool)
        if logei is None or logpi is None or covariance is None:
            self.gp_selector_stats["dpp_method"] = "model_unavailable_top_pool"
            return list(range(BATCH_SIZE))

        # Keep every score finite so telemetry and ordering remain JSON-safe even
        # if a damaged model reaches this bounded selector fallback.
        logei = np.where(np.isfinite(logei), logei, -1e300)
        logpi = np.where(np.isfinite(logpi), logpi, -1e300)
        indices = np.arange(len(pool), dtype=np.int64)
        quality_order = np.lexsort((indices, -logei))
        rank = np.empty(len(pool), dtype=np.int64)
        rank[quality_order] = np.arange(1, len(pool) + 1, dtype=np.int64)

        credible = [int(value) for value in indices
                    if logpi[int(value)] >= math.log(GP_CREDIBLE_PI)]
        credible_initial = len(credible)
        credible_set = set(credible)
        for value in quality_order:
            if len(credible) >= BATCH_SIZE:
                break
            index = int(value)
            if index not in credible_set:
                credible.append(index)
                credible_set.add(index)
        # Stable global LogEI order gives deterministic matrix indexing and is
        # the explicit fallback whenever the 95% credible set is undersized.
        credible.sort(key=lambda value: (int(rank[value]), value))
        feasible = np.asarray(credible, dtype=np.int64)
        fallback_added = len(credible) - credible_initial

        feasible_logei = logei[feasible]
        relative_logei = feasible_logei - float(feasible_logei.max())
        # In an L-ensemble, diag(q) S diag(q) contributes q_i^2 to a set's
        # determinant.  sqrt(relative EI) therefore makes its quality product
        # equal the product of relative expected improvements.
        quality = np.exp(0.5 * np.clip(relative_logei, -20.0, 0.0))
        feasible_covariance = covariance[np.ix_(feasible, feasible)]
        feasible_covariance = 0.5 * (feasible_covariance
                                     + feasible_covariance.T)
        diagonal = np.maximum(np.diag(feasible_covariance), 0.0)
        covariance_scale = max(float(diagonal.max()), 1e-15)
        normalized_covariance = feasible_covariance / covariance_scale
        kernel = quality[:, None] * normalized_covariance * quality[None, :]
        kernel = 0.5 * (kernel + kernel.T)

        try:
            kernel_values = np.linalg.eigvalsh(kernel)
            kernel_maximum = max(0.0, float(kernel_values[-1]))
            kernel_rank = int(np.sum(
                kernel_values > max(np.finfo(np.float64).eps,
                                    DPP_EIGEN_TOL * kernel_maximum)
            )) if kernel_maximum > 0.0 else 0
        except np.linalg.LinAlgError:
            kernel_rank = 0

        local_selected = sample_fixed_k_dpp(
            kernel, BATCH_SIZE, self.dpp_rng
        )
        method = "seeded_exact_k_dpp"
        if local_selected is None:
            local_quality_order = np.lexsort((
                np.arange(len(feasible), dtype=np.int64), -feasible_logei
            ))
            local_selected = greedy_dpp_fill(
                kernel, BATCH_SIZE, local_quality_order
            )
            method = "deterministic_dpp_top_logei_fallback"
        if len(local_selected) != BATCH_SIZE \
                or len(set(local_selected)) != BATCH_SIZE:
            local_selected = list(range(min(BATCH_SIZE, len(feasible))))
            method = "top_logei_cardinality_fallback"
        selected = [int(feasible[value]) for value in local_selected]

        selected_covariance = feasible_covariance[np.ix_(local_selected,
                                                          local_selected)]
        selected_diagonal = np.maximum(np.diag(selected_covariance), 1e-15)
        correlation = selected_covariance / np.sqrt(
            selected_diagonal[:, None] * selected_diagonal[None, :]
        )
        off_diagonal = np.abs(correlation[np.triu_indices(BATCH_SIZE, k=1)])
        selected_kernel = kernel[np.ix_(local_selected, local_selected)]
        sign, logdet = np.linalg.slogdet(
            0.5 * (selected_kernel + selected_kernel.T)
        )

        quantiles = np.quantile(logei, [0.0, 0.1, 0.5, 0.9, 1.0])
        self.gp_selector_stats = {
            "gp_logei_range": [float(logei.min()), float(logei.max())],
            "gp_logei_quantiles": [float(value) for value in quantiles],
            "gp_logpi_range": [float(logpi.min()), float(logpi.max())],
            "credible_set_initial": int(credible_initial),
            "credible_set_size": int(len(feasible)),
            "credible_fallback_added": int(fallback_added),
            "dpp_method": method,
            "dpp_covariance_rank": int(kernel_rank),
            "dpp_covariance_diag_range": [float(diagonal.min()),
                                           float(diagonal.max())],
            "dpp_quality_range": [float(quality.min()), float(quality.max())],
            "dpp_selected_logdet": float(logdet)
            if sign > 0.0 and math.isfinite(float(logdet)) else None,
            "dpp_selected_mean_abs_correlation": float(off_diagonal.mean())
            if off_diagonal.size else 0.0,
            "dpp_selected_max_abs_correlation": float(off_diagonal.max())
            if off_diagonal.size else 0.0,
            "dpp_selected_logei_ranks": [int(rank[value]) for value in selected],
        }
        return selected

    def mol_for(self, smiles: str):
        if smiles not in self.mol_cache:
            self.mol_cache[smiles] = Chem.MolFromSmiles(smiles)
        return self.mol_cache[smiles]

    def bonds_for(self, smiles: str, mol) -> List[Any]:
        if smiles not in self.bond_cache:
            self.bond_cache[smiles] = brics_bonds(mol)
        return self.bond_cache[smiles]

    def blocks_for(self, smiles: str, mol, bonds):
        if smiles not in self.block_cache:
            self.block_cache[smiles] = brics_blocks(mol, bonds=bonds)
        return self.block_cache[smiles]

    def elite_mcs(self, elites: List[Observation]):
        """Connected common substructure of the distinguished top scorers.

        Derived from the labeled observations only, cached per elite set.  A
        maximum common substructure is connected by construction, so unlike a
        size-filtered fragment selection it cannot drop the small connector
        pieces that carry a motif across BRICS cuts.
        """
        key = tuple(o.smiles for o in elites[:MCS_TOP])
        if len(key) < 2:
            self._mcs_key = key
            self._mcs_query = None
            return None
        if key == self._mcs_key:
            return self._mcs_query
        self._mcs_key = key
        self._mcs_query = None
        try:
            mols = [self.mol_for(s) for s in key]
            mols = [m for m in mols if m is not None]
            if len(mols) >= 2:
                res = rdFMCS.FindMCS(mols, threshold=MCS_THRESHOLD,
                                     timeout=MCS_TIMEOUT, ringMatchesRingOnly=True,
                                     completeRingsOnly=False)
                if res is not None and res.smartsString and res.numAtoms >= MCS_MIN_ATOMS:
                    self._mcs_query = Chem.MolFromSmarts(res.smartsString)
        except Exception as exc:            # pragma: no cover - degraded path
            log("run: common-substructure search failed (%r)" % (exc,))
            self._mcs_query = None
        return self._mcs_query

    def core_constraint(self, elites: List[Observation]) -> Optional[Dict[str, Any]]:
        """One topology-aware clamp: a connected core of a labeled top scorer.

        The core is the elites' maximum common substructure when several are
        distinguished, otherwise a random connected block of the single
        distinguished molecule.  The donor is then re-fragmented without ever
        cutting inside the core, so the core -- connectors included -- becomes
        one clamped fragment while its decorations are re-noised and re-refined.
        """
        if self.vocab is None or not elites:
            return None
        for _ in range(3):                  # a tiny donor carries no clampable core
            spec = self._core_from_donor(elites, self.pick_parent(elites))
            if spec is not None:
                return spec
        return None

    def _core_from_donor(self, elites: List[Observation],
                         parent: Observation) -> Optional[Dict[str, Any]]:
        mol = self.mol_for(parent.smiles)
        if mol is None or mol.GetNumAtoms() < 6:
            return None
        core: Optional[set] = None
        kind = "block"
        query = self.elite_mcs(elites)
        if query is not None and self.rng.random() < 0.7:
            try:
                match = mol.GetSubstructMatch(query)
            except Exception:
                match = ()
            if (match and len(match) >= MCS_MIN_ATOMS
                    and len(match) <= CORE_MAX_FRAC * mol.GetNumAtoms()):
                core = set(match)
                kind = "mcs"
        bonds = self.bonds_for(parent.smiles, mol)
        if not bonds:
            return None
        if core is None:
            core = block_core_atoms(mol, self.rng,
                                    self.blocks_for(parent.smiles, mol, bonds))
        if not core:
            return None
        pieces = fragment_with_core(mol, core, self.rng, bonds=bonds)
        if pieces is None:
            return None
        core_frag, others = pieces
        tokens = TOKEN_RE.findall(core_frag)
        if not tokens or len(tokens) + 1 > self.block - 8:
            return None
        prompt = self.vocab.encode(tokens + [SEP])
        if prompt is None:
            return None
        tail_tokens = fragments_to_tokens(others) if others else []
        tail = self.vocab.encode(tail_tokens) if tail_tokens else None
        return {"prompt": prompt, "tail": tail, "kind": kind,
                "query": core_query(mol, core), "core_atoms": len(core)}

    def core_ok(self, smiles: str, query) -> bool:
        """Does a candidate still carry the clamped core?"""
        mol = self.mol_for(smiles)
        if mol is None:
            return False
        try:
            return bool(mol.HasSubstructMatch(query))
        except Exception:
            return True

    def recombination_pools(self) -> Tuple[List[str], List[str]]:
        """Generic fragments of the best-scoring molecules, split by attachment count."""
        ranked = sorted(self.observations, key=lambda o: o.score, reverse=True)[:48]
        pool1: List[str] = []
        pool2: List[str] = []
        for obs in ranked:
            for frag, n_atoms, n_dummy in obs.frag_keys:
                if n_atoms < 2 or n_dummy < 1 or n_dummy > 2:
                    continue
                key = self.generic_key(frag)
                if key is None:
                    continue
                if n_dummy == 1:
                    pool1.append(key)
                else:
                    pool2.append(key)
        return pool1, pool2

    # -- t schedule --------------------------------------------------------

    def t_window(self) -> Tuple[float, float]:
        p = min(1.0, self.round / max(1.0, self.total_rounds))
        if self.search_profile == "pristine_restart":
            # Old checkpoint + broad archive: deliberately re-noise much more
            # aggressively and spend additional refinement steps rebuilding.
            lo = 0.18 + 0.07 * p
            hi = 0.52 + 0.08 * p
            return max(0.12, lo), max(lo + 0.10, hi)
        if self.search_profile == "precollapse_restart":
            # The pre-collapse checkpoint protects its diverse archive and
            # searches its local basins with a longer refinement trajectory.
            lo = 0.48 + 0.08 * p
            hi = 0.82 + 0.08 * p
            return min(0.78, lo), min(0.92, max(lo + 0.10, hi))
        lo = 0.35 + 0.15 * p
        hi = 0.70 + 0.15 * p
        widen = 0.12 * min(3, self.stagnation)
        lo = max(0.15, lo - widen)
        hi = max(lo + 0.10, hi - widen)
        return lo, hi

    def sample_length(self, n: int) -> np.ndarray:
        return self.np_rng.choice(self.length_v, size=n, p=self.length_p)

    # -- flow sampling -----------------------------------------------------

    def generate(self, specs: List[Dict[str, Any]], noise: float, temperature: float):
        """Return baseline rows and aligned terminal siblings for one flow pass."""
        if self.model is None or self.vocab is None or not specs:
            return np.zeros((0, 0), dtype=np.int64), []
        try:
            return self._generate(specs, noise, temperature)
        except Exception as exc:            # pragma: no cover - degraded path
            log("run: flow sampling failed (%r); falling back to recombination" % (exc,))
            self.model = None
            return np.zeros((0, 0), dtype=np.int64), []

    def _generate(self, specs: List[Dict[str, Any]], noise: float, temperature: float):
        torch = self.torch
        F = torch.nn.functional
        b = len(specs)
        width = max(int(s["length"]) for s in specs)
        width = max(12, min(self.block, width))
        dev = self.dev
        V = self.vocab.size

        xn = self.np_rng.integers(self.vocab.first_content, V, size=(b, width),
                                  dtype=np.int64)
        initn = np.zeros((b, width), dtype=np.int64)
        clampn = np.zeros((b, width), dtype=bool)
        maskn = np.zeros((b, width), dtype=bool)
        tstartn = np.zeros(b, dtype=np.float32)

        for i, spec in enumerate(specs):
            length = max(12, min(width, int(spec["length"])))
            maskn[i, :length] = True
            n_data = 0
            data_ids = spec.get("data")
            if data_ids:
                arr = np.asarray(data_ids[:length], dtype=np.int64)
                m = int(arr.shape[0])
                keep = self.np_rng.random(m) < float(spec.get("keep_t", 0.0))
                xn[i, :m] = np.where(keep, arr, xn[i, :m])
                n_data += int(keep.sum())
            prompt = spec.get("prompt")
            if prompt:
                arr = np.asarray(prompt[:length], dtype=np.int64)
                p = int(arr.shape[0])
                xn[i, :p] = arr
                initn[i, :p] = arr
                clampn[i, :p] = True
                n_data += p
                tail = spec.get("tail_data")
                if tail:
                    seg = np.asarray(tail[: max(0, length - p)], dtype=np.int64)
                    m = int(seg.shape[0])
                    if m > 0:
                        keep = self.np_rng.random(m) < float(spec.get("tail_keep", 0.5))
                        xn[i, p:p + m] = np.where(keep, seg, xn[i, p:p + m])
                        n_data += int(keep.sum())
            tstartn[i] = min(0.92, n_data / float(length))

        xn = np.where(maskn, xn, PAD_ID)
        has_clamp = bool(clampn.any())
        x = torch.from_numpy(xn).to(dev)
        token_mask = torch.from_numpy(maskn).to(dev)
        t_start = torch.from_numpy(tstartn).to(dev)
        clamp = torch.from_numpy(clampn).to(dev) if has_clamp else None
        init = torch.from_numpy(initn).to(dev) if has_clamp else None

        steps = self.flow_steps()
        dt = (1.0 - t_start) / steps
        t = t_start.clone()
        use_amp = dev.type == "cuda"
        amp_dtype = torch.bfloat16 if use_amp else torch.float32

        # no_grad (not inference_mode): the rotary cache is populated here and is
        # reused by the fine-tuning forward, which needs ordinary autograd tensors.
        terminal_logits = None
        with torch.no_grad():
            for step in range(steps):
                with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    logits = self.model(x, t, token_mask)
                logits = logits.float()
                if step == steps - 1:
                    # These are the generator's probabilities for counterfactual
                    # outcomes of the same final categorical update.  Capture them
                    # before incidental Gumbel noise so sibling ordering reflects
                    # the learned flow rather than a second source of randomness.
                    terminal_logits = logits.detach()
                if noise > 0:
                    u = torch.rand(logits.shape, device=dev).clamp_(1e-9, 1.0 - 1e-7)
                    gum = -torch.log(-torch.log(u))
                    logits = logits + gum * noise * (1.0 - t)[:, None, None]
                if temperature != 1.0:
                    logits = logits / temperature
                probs = torch.softmax(logits, dim=-1)
                remain = (1.0 - t).clamp_min(1e-6)
                h = torch.minimum(ETA * dt, remain)
                coef = (h / remain).clamp(0.0, 1.0)[:, None, None]
                onehot = F.one_hot(x, V).float()
                mixed = (onehot + coef * (probs - onehot)).clamp_min(0.0)
                new = torch.multinomial(mixed.view(-1, V), 1).view(b, width)
                x = torch.where(token_mask, new, x)
                if clamp is not None:
                    x = torch.where(clamp, init, x)
                t = t + dt
            x = torch.where(token_mask, x, torch.full_like(x, PAD_ID))
        rows = x.cpu().numpy()
        if terminal_logits is None:
            return rows, [[] for _ in range(len(rows))]
        try:
            logits_np = terminal_logits.cpu().numpy()
            siblings = self._terminal_sibling_rows(rows, logits_np, clampn)
        except Exception as exc:             # baseline flow output stays protected
            log("run: terminal sibling enumeration failed (%r); using baseline pool" % (exc,))
            siblings = [[] for _ in range(len(rows))]
        return rows, siblings

    def _terminal_sibling_rows(self, rows: np.ndarray, logits: np.ndarray,
                               immutable: Optional[np.ndarray] = None
                               ) -> List[List[np.ndarray]]:
        """Enumerate bounded high-probability branches of final flow states.

        Each output differs from its protected baseline at one atom token.  The
        replacement comes from the same syntactic class, while fragment
        separators, paired attachment labels, ring closures, branches, bonds, and
        stereochemical markers are immutable.  Taking the highest-probability
        alternative under the pre-sampling final logits makes each row a genuine
        counterfactual terminal outcome of the existing uniform-source path; no
        oracle surrogate participates in this expansion.
        """
        output: List[List[np.ndarray]] = []
        if self.vocab is None or not self.sibling_ids_by_class:
            return [[] for _ in range(len(rows))]
        for row_index, row in enumerate(rows):
            fragment = 0
            choices: List[Tuple[float, int, int, int]] = []
            for position, raw_token_id in enumerate(row):
                token_id = int(raw_token_id)
                if token_id == PAD_ID:
                    continue
                token = self.vocab.itos[token_id]
                if token == SEP:
                    fragment += 1
                    continue
                if immutable is not None and bool(immutable[row_index, position]):
                    continue
                token_class = sibling_token_class(token)
                if token_class is None:
                    continue
                allowed = [value for value in self.sibling_ids_by_class[token_class]
                           if value != token_id]
                if not allowed:
                    continue
                local = logits[row_index, position]
                allowed_logits = local[np.asarray(allowed, dtype=np.int64)]
                alternative_offset = int(np.argmax(allowed_logits))
                alternative = int(allowed[alternative_offset])
                maximum = float(np.max(local))
                log_normalizer = maximum + math.log(
                    max(1e-30, float(np.exp(local - maximum).sum()))
                )
                log_probability = float(local[alternative]) - log_normalizer
                choices.append((log_probability, fragment, position, alternative))

            choices.sort(key=lambda value: (-value[0], value[1], value[2], value[3]))
            selected: List[Tuple[float, int, int, int]] = []
            used_fragments: set = set()
            # Prefer branches in distinct BRICS fragments, then fill the bounded
            # quota from another position when a sequence has only one fragment.
            for choice in choices:
                if choice[1] in used_fragments:
                    continue
                selected.append(choice)
                used_fragments.add(choice[1])
                if len(selected) >= SIBLINGS_PER_STATE:
                    break
            if len(selected) < SIBLINGS_PER_STATE:
                used_positions = {choice[2] for choice in selected}
                for choice in choices:
                    if choice[2] in used_positions:
                        continue
                    selected.append(choice)
                    used_positions.add(choice[2])
                    if len(selected) >= SIBLINGS_PER_STATE:
                        break

            siblings: List[np.ndarray] = []
            for _score, _fragment, position, alternative in selected:
                sibling = row.copy()
                sibling[position] = alternative
                siblings.append(sibling)
            output.append(siblings)
        return output

    # -- proposal construction --------------------------------------------

    def mixture(self, regime: str, has_core: bool) -> Dict[str, float]:
        if regime == "blind":
            return {"prior": 1.0}
        if self.search_profile == "pristine_restart":
            base = {"prior": 0.55, "renoise": 0.30, "constrained": 0.15}
        elif self.search_profile == "precollapse_restart":
            base = {"renoise": 0.45, "constrained": 0.45, "prior": 0.10}
        elif self.degenerate_last:
            base = {"prior": 0.6, "constrained": 0.25, "renoise": 0.15}
        elif regime == "gated":
            base = {"constrained": 0.55, "renoise": 0.35, "prior": 0.10}
        else:
            base = {"renoise": 0.50, "constrained": 0.30, "prior": 0.20}
        if not has_core:
            base["renoise"] = base.get("renoise", 0.0) + base.pop("constrained", 0.0)
        total = sum(base.values())
        return {k: v / total for k, v in base.items()}

    def make_specs(self, n: int, regime: str, elites: List[Observation],
                   has_core: bool, force_prior: bool) -> List[Dict[str, Any]]:
        specs: List[Dict[str, Any]] = []
        lo, hi = self.t_window()
        lengths = self.sample_length(n)
        if force_prior or regime == "blind" or not elites:
            for i in range(n):
                specs.append({"length": int(lengths[i]), "source": "prior"})
            return specs
        weights = self.mixture(regime, has_core)
        keys = list(weights.keys())
        probs = [weights[k] for k in keys]
        for i in range(n):
            source = self.rng.choices(keys, weights=probs, k=1)[0]
            if source == "prior":
                specs.append({"length": int(lengths[i]), "source": "prior"})
                continue
            if source == "constrained":
                con = self.core_constraint(elites)
                if con is not None:
                    prompt = con["prompt"]
                    tail = con["tail"] or []
                    room = len(prompt) + len(tail) + self.rng.randint(-2, 10)
                    length = min(self.block, max(room, len(prompt) + 8))
                    spec: Dict[str, Any] = {"length": length, "prompt": prompt,
                                            "source": "constrained",
                                            "core_query": con["query"],
                                            "core_kind": con["kind"]}
                    if tail:
                        spec["tail_data"] = tail
                        spec["tail_keep"] = lo + (hi - lo) * self.rng.random()
                    specs.append(spec)
                    continue
            parent = self.pick_parent(elites)
            ids = self.rng.choice(parent.encodings)
            t_keep = lo + (hi - lo) * self.rng.random()
            jitter = self.rng.randint(-6, 6)
            length = max(12, min(self.block, len(ids) + jitter))
            specs.append({"length": length, "data": ids, "keep_t": t_keep,
                          "source": "renoise"})
        return specs

    def prior_specs(self, n: int) -> List[Dict[str, Any]]:
        lengths = self.sample_length(n)
        return [{"length": int(lengths[i]), "source": "fallback"} for i in range(n)]

    # -- batch assembly ----------------------------------------------------

    def propose(self) -> List[str]:
        t_begin = time.monotonic()
        regime, elites = self.regime()
        has_core = bool(elites) and regime in ("gated", "dense") and self.vocab is not None
        force_prior = (regime == "blind")

        st: collections.Counter = collections.Counter()
        pool: List[str] = []
        pool_sources: List[str] = []
        pool_set: set = set()
        pool_fps: List[Any] = []
        sibling_queue: List[Tuple[np.ndarray, Dict[str, Any], str]] = []
        kinds: collections.Counter = collections.Counter()
        # candidates from the constrained channel that lost the clamped core are
        # deferred, not thrown away: they enter the funnel only if the broad pool
        # cannot be filled with core-preserving proposals.
        deferred: List[Tuple[str, List[np.ndarray], Dict[str, Any]]] = []
        deferred_used = 0

        def offer(smi: Optional[str], source: str, fallback: bool, cap: float,
                  allow_seen: bool = False, sibling: bool = False) -> bool:
            """Push one raw candidate through the local validation funnel."""
            st["raw"] += 1
            if fallback:
                st["fb_raw"] += 1
            if sibling:
                st["sibling_raw"] += 1
            if smi is None:
                st["invalid"] += 1
                if sibling:
                    st["sibling_invalid"] += 1
                return False
            if (smi in self.seen or smi in self.protocol_forbidden) \
                    and not allow_seen:
                st["previously_seen"] += 1
                if smi in self.protocol_forbidden and smi not in self.seen:
                    st["protocol_forbidden"] += 1
                if sibling:
                    st["sibling_seen"] += 1
                return False
            if smi in pool_set:
                st["within_batch"] += 1
                if sibling:
                    st["sibling_duplicate"] += 1
                return False
            if cap < 1.0 and pool_fps:
                fp = self.fingerprint(smi)
                if fp is not None:
                    if max(DataStructs.BulkTanimotoSimilarity(fp, pool_fps)) > cap:
                        st["within_batch"] += 1
                        st["near_duplicate"] += 1
                        if sibling:
                            st["sibling_duplicate"] += 1
                        return False
                    pool_fps.append(fp)
            elif cap < 1.0:
                fp = self.fingerprint(smi)
                if fp is not None:
                    pool_fps.append(fp)
            pool.append(smi)
            pool_sources.append(source)
            pool_set.add(smi)
            if sibling:
                st["sibling_pool"] += 1
            return True

        def queue_branches(branches: Sequence[np.ndarray], spec: Dict[str, Any],
                           source: str) -> None:
            for branch in branches:
                sibling_queue.append((branch, dict(spec), source))

        def screen_branches(count: int) -> None:
            st["screened_out"] += int(count)
            st["sibling_screened"] += int(count)

        def consume(rows, terminal_siblings, specs, fallback: bool, cap: float) -> int:
            examined = 0
            for row_index, (row, spec) in enumerate(zip(rows, specs)):
                if len(pool) >= PRESCREEN_POOL:
                    break
                examined += 1
                branches = terminal_siblings[row_index] \
                    if row_index < len(terminal_siblings) else []
                ids = [int(v) for v in row if int(v) != PAD_ID]
                smi = decode_sequence(ids, self.vocab) if self.vocab is not None else None
                query = None if fallback else spec.get("core_query")
                if query is not None and smi is not None and not self.core_ok(smi, query):
                    st["core_rejected"] += 1
                    if len(deferred) < MAX_DEFERRED:
                        deferred.append((smi, list(branches), dict(spec)))
                    else:
                        st["screened_out"] += 1
                        screen_branches(len(branches))
                    continue
                if query is not None and smi is not None:
                    st["core_kept"] += 1
                    kinds[spec.get("core_kind", "core")] += 1
                source = "fallback" if fallback else spec["source"]
                accepted = offer(smi, source, fallback,
                                 CORE_SIM_CAP if query is not None else cap)
                if accepted:
                    queue_branches(branches, spec, source)
                else:
                    screen_branches(len(branches))
            # Terminal alternatives belonging to an unexamined base row never
            # displace a protected endpoint when the original pool becomes full.
            screen_branches(sum(
                len(branches) for branches in terminal_siblings[examined:len(rows)]
            ))
            return examined

        noise = 0.3 + 0.5 * min(1.0, self.dup_rate)
        passes = 0
        for _ in range(MAX_PRIMARY_PASSES):
            if len(pool) >= PRESCREEN_POOL:
                break
            specs = self.make_specs(self.pool_size(), regime, elites, has_core,
                                    force_prior)
            st["core_specs"] += sum(1 for s in specs if s.get("core_query") is not None)
            rows, terminal_siblings = self.generate(
                specs, noise=1.0 if force_prior else noise, temperature=1.0
            )
            st["sibling_enumerated"] += sum(len(value) for value in terminal_siblings)
            passes += 1
            if len(rows) == 0:
                break
            examined = consume(rows, terminal_siblings, specs, False, SIM_CAP)
            st["screened_out"] += max(0, len(rows) - examined)
            if self.elapsed() > 3200:
                break

        # core-losing constrained candidates are still valid flow proposals: use
        # them before falling back to the unconditional prior.
        while len(pool) < PRESCREEN_POOL and deferred_used < len(deferred):
            smi, branches, origin_spec = deferred[deferred_used]
            deferred_used += 1
            accepted = offer(smi, "constrained_offcore", False, SIM_CAP)
            if accepted:
                offcore_spec = dict(origin_spec)
                offcore_spec.pop("core_query", None)
                queue_branches(branches, offcore_spec, "constrained_offcore")
            else:
                screen_branches(len(branches))

        fb_passes = 0
        while len(pool) < PRESCREEN_POOL and fb_passes < MAX_FALLBACK_PASSES:
            fb_passes += 1
            specs = self.prior_specs(self.pool_size())
            rows, terminal_siblings = self.generate(
                specs, noise=1.0, temperature=1.0 + 0.1 * fb_passes
            )
            st["sibling_enumerated"] += sum(len(value) for value in terminal_siblings)
            if len(rows) == 0:
                break
            examined = consume(rows, terminal_siblings, specs, True, 1.0)
            st["screened_out"] += max(0, len(rows) - examined)
            if self.elapsed() > 3400:
                break

        # method-compatible last resort: attachment-typed recombination of the
        # fragments carried by the scored molecules (same fragment representation,
        # constructed, never a corpus row).
        recombinations = 0
        if len(pool) < BATCH_SIZE:
            pool1, pool2 = self.recombination_pools()
            while len(pool) < BATCH_SIZE and recombinations < MAX_RECOMBINATIONS:
                recombinations += 1
                smi = recombine_fragments(pool1, pool2, self.rng) if pool1 else None
                offer(smi, "recombination", True, 1.0)
                if not pool1:
                    break

        if len(pool) < BATCH_SIZE:
            index = 0
            limit = len(LAST_RESORT_TAILS) * 28
            while len(pool) < BATCH_SIZE and index < limit:
                chain = 1 + (index // len(LAST_RESORT_TAILS)) % 14
                tail = LAST_RESORT_TAILS[index % len(LAST_RESORT_TAILS)]
                index += 1
                text = ("C" * chain + tail) if index % 2 else ("N" + "C" * chain + tail)
                mol = Chem.MolFromSmiles(text)
                smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True) \
                    if mol is not None else None
                offer(smi, "last_resort", True, 1.0)

        # absolute guarantee of a full 10-wide batch: resubmit already scored
        # molecules, which the evaluator rejects as duplicates without spending
        # budget.  Unreachable unless every generator above failed.
        if len(pool) < BATCH_SIZE:
            for obs in sorted(self.observations, key=lambda o: o.score, reverse=True):
                if len(pool) >= BATCH_SIZE:
                    break
                offer(obs.smiles, "repeat", True, 1.0, allow_seen=True)

        # Deferred baselines and their already-enumerated branches that were never
        # needed never entered the validation funnel.
        for _smi, branches, _spec in deferred[deferred_used:]:
            st["screened_out"] += 1
            screen_branches(len(branches))

        # The complete parent pool is now protected.  Only after it has been
        # assembled do counterfactual terminal branches enter the same canonical
        # validation funnel.  They are a single bounded hop: siblings are never
        # queued again or surrogate-steered during this proposal; any sibling that
        # is actually evaluated joins later feedback through the inherited path.
        protected_pool = len(pool)
        for branch, origin_spec, base_source in sibling_queue:
            ids = [int(value) for value in branch if int(value) != PAD_ID]
            smi = decode_sequence(ids, self.vocab) if self.vocab is not None else None
            query = origin_spec.get("core_query")
            if query is not None and smi is not None and not self.core_ok(smi, query):
                st["sibling_core_rejected"] += 1
                screen_branches(1)
                continue
            sibling_source = "sibling_" + base_source
            fallback_sibling = base_source in FALLBACK_SOURCES
            offer(smi, sibling_source, fallback_sibling, 1.0, sibling=True)

        selected = self.prescreen(pool)
        emitted = [pool[index] for index in selected]
        selected_sources = [pool_sources[index] for index in selected]
        diagnostic_mean = self.gp_diagnostic_mean(emitted)
        self.pending_surrogate_means = {}
        if diagnostic_mean is not None:
            self.pending_surrogate_means = {
                smiles: float(value)
                for smiles, value in zip(emitted, diagnostic_mean)
                if math.isfinite(float(value))
            }
        sources = collections.Counter(selected_sources)
        all_sources = collections.Counter(pool_sources)
        st["prescreened_out"] = max(0, len(pool) - len(emitted))
        fb_emitted = sum(
            count for src, count in sources.items()
            if src in FALLBACK_SOURCES or src.startswith("sibling_fallback")
        )
        sibling_selected = sum(
            count for src, count in sources.items() if src.startswith("sibling_")
        )
        bucket_sum = (st["invalid"] + st["within_batch"] + st["previously_seen"]
                      + st["prescreened_out"] + len(emitted))
        record = {
            "raw_generated": int(st["raw"]),
            "local_invalid": int(st["invalid"]),
            "within_batch_duplicate": int(st["within_batch"]),
            "previously_seen": int(st["previously_seen"]),
            "prescreened_out": int(st["prescreened_out"]),
            "fallback_generated": int(st["fb_raw"]),
            "emitted": int(len(emitted)),
            "screened_out": int(st["screened_out"]),
            "total_generated": int(st["raw"] + st["screened_out"]),
        }
        for key, value in record.items():
            self.cum[key] += value
        sibling_fields = (
            "sibling_enumerated", "sibling_raw", "sibling_invalid",
            "sibling_seen", "sibling_duplicate", "sibling_core_rejected",
            "sibling_screened", "sibling_pool",
        )
        for key in sibling_fields:
            self.cum[key] += int(st[key])
        self.cum["sibling_selected"] += int(sibling_selected)
        self.batch_index += 1
        # Keep the parent's adaptive flow-noise signal protected as well.  Local
        # collisions among appended siblings should not silently retune the next
        # uniform-source pass; only their oracle labels may influence later flow.
        baseline_raw = st["raw"] - st["sibling_raw"]
        baseline_duplicates = (
            st["previously_seen"] - st["sibling_seen"]
            + st["within_batch"] - st["sibling_duplicate"]
        )
        self.dup_rate = baseline_duplicates / max(1, baseline_raw)
        self.optimizer_seconds += time.monotonic() - t_begin
        jlog({
            "event": "generation_stats",
            "batch": self.batch_index,
            "population_origin": self.origin_name,
            "search_profile": self.search_profile,
            "non_pooled_selector": True,
            "origin_observations": len(self.observations),
            "origin_seen": len(self.seen),
            "protocol_forbidden_size": len(self.protocol_forbidden),
            "protocol_forbidden_rejections": int(st["protocol_forbidden"]),
            "regime": regime,
            "t_window": [round(v, 3) for v in self.t_window()],
            "flow_steps": self.flow_steps(),
            "primary_passes": passes,
            "fallback_passes": fb_passes,
            "recombinations": int(recombinations),
            "core_specs": int(st["core_specs"]),
            "core_kept": int(st["core_kept"]),
            "core_rejected": int(st["core_rejected"]),
            "core_deferred_used": int(deferred_used),
            "core_kinds": {k: int(v) for k, v in sorted(kinds.items())},
            "mcs_available": bool(self._mcs_query is not None),
            "n_elites": len(elites),
            "degenerate_previous": bool(self.degenerate_last),
            "near_duplicate": int(st["near_duplicate"]),
            "emitted_fallback": int(fb_emitted),
            "protected_pool": int(protected_pool),
            "expanded_pool": int(len(pool)),
            "sibling_enumerated": int(st["sibling_enumerated"]),
            "sibling_raw": int(st["sibling_raw"]),
            "sibling_invalid": int(st["sibling_invalid"]),
            "sibling_seen": int(st["sibling_seen"]),
            "sibling_duplicate": int(st["sibling_duplicate"]),
            "sibling_core_rejected": int(st["sibling_core_rejected"]),
            "sibling_screened": int(st["sibling_screened"]),
            "sibling_pool": int(st["sibling_pool"]),
            "sibling_selected": int(sibling_selected),
            "sibling_sources": {
                key: int(value) for key, value in sorted(sources.items())
                if key.startswith("sibling_")
            },
            "cumulative_siblings": {
                key: int(self.cum[key]) for key in sibling_fields
            } | {"sibling_selected": int(self.cum["sibling_selected"])},
            "sibling_invariant_ok": bool(
                st["sibling_enumerated"]
                == st["sibling_raw"] + st["sibling_screened"]
            ),
            "invariant_ok": bool(bucket_sum == st["raw"]),
            "prescreen_pool": int(len(pool)),
            "pool_sources": {k: int(v) for k, v in sorted(all_sources.items())},
            "sources": {k: int(v) for k, v in sorted(sources.items())},
            "gp_models": sorted(self.gp_models),
            "gp_weights": {k: round(v, 6)
                           for k, v in sorted(self.gp_last_weights.items())},
            "gp_ei_range": [round(v, 8) for v in self.gp_last_ei],
            **self.gp_selector_stats,
            "optimizer_seconds": round(self.optimizer_seconds, 2),
            "elapsed_s": round(self.elapsed(), 1),
            **record,
            "cumulative": {k: int(self.cum[k]) for k in record},
        })
        for smi in emitted:
            self.seen.add(smi)
        return emitted

    # -- feedback ----------------------------------------------------------

    def observe(self, accepted: List[Dict[str, Any]]) -> None:
        t_begin = time.monotonic()
        if self.feedback_frozen:
            # A confirmed breakthrough lock freezes the complete attaining
            # search configuration.  Real scores remain owned by the outer
            # oracle ledger, but cannot rewrite this model, surrogate, archive,
            # or clock.
            self.gp_models = {}
            jlog({
                "event": "frozen_feedback_ignored",
                "population_origin": self.origin_name,
                "accepted": len(accepted),
                "origin_observations": len(self.observations),
            })
            self.optimizer_seconds += time.monotonic() - t_begin
            return
        batch_scores = [float(a["score"]) for a in accepted]
        labeled: List[Tuple[str, float]] = []
        for entry in accepted:
            smi = entry.get("canonical_smiles") or entry["smiles"]
            canon = Chem.MolFromSmiles(smi)
            if canon is not None:
                smi = Chem.MolToSmiles(canon, canonical=True, isomericSmiles=True)
            labeled.append((smi, float(entry["score"])))

        # The fitted models predate this batch, so this is honest predictive
        # evidence for choosing among complementary molecular representations.
        self.update_gp_likelihood(labeled)
        for smi, score in labeled:
            self.add_observation(smi, score)
        self.gp_models = {}

        degenerate = False
        batch_modal: Optional[float] = None
        if batch_scores:
            counts = collections.Counter(batch_scores)
            batch_modal, modal_n = counts.most_common(1)[0]
            degenerate = (modal_n / len(batch_scores)) >= 0.6

        regime, _ = self.regime()
        # tie-fraction guard: bit-identical modal labels never carry advantage, and
        # a fully uninformative history reverts sampling to prior + length diversity.
        self.degenerate_last = bool(degenerate and regime == "blind")

        top10 = sorted(self.scores(), reverse=True)[:10]
        if self.best_top10 and top10 == self.best_top10:
            self.stagnation += 1
        else:
            self.stagnation = 0
        self.best_top10 = top10
        self.round += 1

        if self.pressure() < 2:
            self.finetune(degenerate, batch_modal)
        self.optimizer_seconds += time.monotonic() - t_begin

    def advantages(self) -> List[Tuple[Observation, float]]:
        """Scale-free quantile-rank advantage; never a raw score or an epsilon."""
        scores = self.scores()
        n = len(scores)
        if n < 2:
            return []
        modal_v, tie_frac = self.modal()
        counts = collections.Counter(scores)
        below: Dict[float, int] = {}
        acc = 0
        for value in sorted(counts.keys()):
            below[value] = acc
            acc += counts[value]
        out = []
        for obs in self.observations:
            if not obs.encodings:
                continue
            quant = (below[obs.score] + 0.5 * counts[obs.score]) / n
            adv = max(0.0, 2.0 * quant - 1.0)
            if tie_frac >= 0.6 and obs.score == modal_v:
                adv = 0.0                      # guard: bit-identical modal labels
            if adv > 0.0:
                out.append((obs, adv))
        return out

    def finetune(self, degenerate: bool, batch_modal: Optional[float]) -> None:
        if self.model is None or self.opt is None:
            return
        torch = self.torch
        weighted = self.advantages()
        if degenerate and batch_modal is not None:
            weighted = [(o, a) for o, a in weighted if o.score > batch_modal]
        if not weighted:
            jlog({"event": "finetune", "batch": self.batch_index, "steps": 0,
                  "reason": "zero_advantage",
                  "population_origin": self.origin_name,
                  "search_profile": self.search_profile})
            return
        weighted.sort(key=lambda pair: pair[1], reverse=True)
        weighted = weighted[:ELITE_K]
        mean_w = sum(a for _, a in weighted) / len(weighted)
        if mean_w <= 0:
            return
        weighted = [(o, a / mean_w) for o, a in weighted]

        steps = 8 if self.pressure() == 0 else 3
        anchor_n = 24 if self.anchor is not None else 0
        lam = 0.5
        dev = self.dev
        use_amp = dev.type == "cuda"
        amp_dtype = torch.bfloat16 if use_amp else torch.float32
        self.model.train()
        losses = 0.0
        done = 0
        try:
            for _ in range(steps):
                rows: List[List[int]] = []
                w: List[float] = []
                for obs, adv in weighted:
                    rows.append(self.rng.choice(obs.encodings))
                    w.append(adv)
                width = max(len(r) for r in rows)
                anchor_rows = None
                if anchor_n:
                    idx = self.np_rng.integers(0, self.anchor.shape[0], size=anchor_n)
                    anchor_rows = self.anchor[idx]
                    width = max(width, int((anchor_rows != PAD_ID).sum(dim=1).max().item()))
                width = max(8, min(width, self.block))
                b = len(rows) + anchor_n
                x1 = torch.zeros((b, width), dtype=torch.long)
                for i, row in enumerate(rows):
                    seg = row[:width]
                    x1[i, : len(seg)] = torch.tensor(seg, dtype=torch.long)
                if anchor_n:
                    x1[len(rows):] = anchor_rows[:, :width]
                weights = torch.tensor(w + [lam] * anchor_n, dtype=torch.float32)
                x1 = x1.to(dev)
                weights = weights.to(dev)
                token_mask = x1 != PAD_ID
                keep_any = token_mask.any(dim=1)
                if not bool(keep_any.all()):
                    x1 = x1[keep_any]
                    weights = weights[keep_any]
                    token_mask = token_mask[keep_any]
                bb = int(x1.shape[0])
                if bb == 0:
                    break
                u0 = torch.rand(1, device=dev)
                offs = torch.arange(1, bb + 1, device=dev, dtype=torch.float32) / bb
                t = ((u0 + offs) % 1.0) * 0.98
                x0 = torch.randint(self.vocab.first_content, self.vocab.size,
                                   x1.shape, device=dev)
                xt, _ = sample_path(torch, t, x0, x1)
                xt = torch.where(token_mask, xt, torch.full_like(xt, PAD_ID))
                with torch.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    logits = self.model(xt, t, token_mask)
                loss_tok = torch.nn.functional.cross_entropy(
                    logits.float().transpose(1, 2), x1, reduction="none")
                tw = time_weight(torch, t)
                per_seq = (loss_tok * token_mask.float()).sum(dim=1) / \
                    token_mask.float().sum(dim=1).clamp_min(1.0)
                loss = (per_seq * weights * tw).sum() / weights.sum().clamp_min(1e-6)
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                self.opt.step()
                losses += float(loss.detach())
                done += 1
        except Exception as exc:             # pragma: no cover - degraded path
            log("run: fine-tuning failed (%r); continuing with the frozen flow" % (exc,))
        self.model.eval()
        jlog({"event": "finetune", "batch": self.batch_index, "steps": done,
              "elites": len(weighted), "loss": round(losses / max(1, done), 4),
              "stagnation": self.stagnation,
              "population_origin": self.origin_name,
              "search_profile": self.search_profile})


# ---------------------------------------------------------------------------
# isolated online adaptation controller
# ---------------------------------------------------------------------------


class IsolatedPopulation:
    """A complete optimizer plus every process-global RNG surface it owns."""

    def __init__(self, name: str, optimizer: Optimizer, profile: str):
        self.name = str(name)
        self.optimizer = optimizer
        self.profile = str(profile)
        self.probes = 0
        self.feedback_batches = 0
        self.feedback_labels = 0
        self.routed_smiles: set = set()
        self.restart_checkpoint: Optional[Dict[str, Any]] = None
        self.restart_checkpoint_created = 0
        self.restart_config: Dict[str, Any] = {}
        self.process_rng: Dict[str, Any] = {}
        self.explicit_cpu_generator = None
        self.explicit_cuda_generator = None
        self.rng_transitions = 0
        self.explicit_generator_sync_ok = True
        self.capture_process_rng()

    @staticmethod
    def _numpy_state_copy(state) -> Tuple[Any, ...]:
        return (state[0], state[1].copy(), state[2], state[3], state[4])

    @staticmethod
    def snapshot_process_rng(torch_module) -> Dict[str, Any]:
        snapshot: Dict[str, Any] = {
            "python": copy.deepcopy(random.getstate()),
            "numpy": IsolatedPopulation._numpy_state_copy(np.random.get_state()),
            "torch_cpu": None,
            "torch_cuda": [],
        }
        if torch_module is not None:
            snapshot["torch_cpu"] = torch_module.get_rng_state().clone()
            if torch_module.cuda.is_available():
                snapshot["torch_cuda"] = [state.clone() for state in
                                           torch_module.cuda.get_rng_state_all()]
        return snapshot

    @staticmethod
    def restore_process_rng(snapshot: Dict[str, Any], torch_module) -> None:
        random.setstate(copy.deepcopy(snapshot["python"]))
        np.random.set_state(IsolatedPopulation._numpy_state_copy(
            snapshot["numpy"]
        ))
        if torch_module is not None and snapshot.get("torch_cpu") is not None:
            torch_module.set_rng_state(snapshot["torch_cpu"].clone())
            cuda_states = snapshot.get("torch_cuda", [])
            if cuda_states and torch_module.cuda.is_available():
                torch_module.cuda.set_rng_state_all(
                    [state.clone() for state in cuda_states]
                )

    @staticmethod
    def process_rng_digest(snapshot: Dict[str, Any]) -> str:
        digest = hashlib.sha256()
        digest.update(repr(snapshot["python"]).encode("utf-8"))
        numpy_state = snapshot["numpy"]
        digest.update(str(numpy_state[0]).encode("utf-8"))
        digest.update(numpy_state[1].tobytes())
        digest.update(repr(numpy_state[2:]).encode("utf-8"))
        cpu_state = snapshot.get("torch_cpu")
        if cpu_state is not None:
            digest.update(cpu_state.cpu().numpy().tobytes())
        for state in snapshot.get("torch_cuda", []):
            digest.update(state.cpu().numpy().tobytes())
        return digest.hexdigest()

    def capture_process_rng(self) -> None:
        torch_module = self.optimizer.torch
        self.process_rng = self.snapshot_process_rng(torch_module)
        if torch_module is not None and self.process_rng["torch_cpu"] is not None:
            if self.explicit_cpu_generator is None:
                self.explicit_cpu_generator = torch_module.Generator(device="cpu")
            self.explicit_cpu_generator.set_state(
                self.process_rng["torch_cpu"].clone()
            )
            cuda_states = self.process_rng.get("torch_cuda", [])
            if cuda_states and self.optimizer.dev is not None \
                    and self.optimizer.dev.type == "cuda":
                if self.explicit_cuda_generator is None:
                    self.explicit_cuda_generator = torch_module.Generator(
                        device="cuda:0"
                    )
                self.explicit_cuda_generator.set_state(cuda_states[0].clone())
        self.explicit_generator_sync_ok = self.check_explicit_generator_sync()
        self.rng_transitions += 1

    def check_explicit_generator_sync(self) -> bool:
        torch_module = self.optimizer.torch
        if torch_module is None or self.process_rng.get("torch_cpu") is None:
            return True
        if self.explicit_cpu_generator is None or not torch_module.equal(
                self.explicit_cpu_generator.get_state(),
                self.process_rng["torch_cpu"]):
            return False
        cuda_states = self.process_rng.get("torch_cuda", [])
        if cuda_states:
            if self.explicit_cuda_generator is None or not torch_module.equal(
                    self.explicit_cuda_generator.get_state(), cuda_states[0]):
                return False
        return True

    def activate_process_rng(self) -> None:
        # Explicit generators are canonical mirrors of the raw CPU/CUDA state;
        # setting both makes accidental divergence directly testable.
        torch_module = self.optimizer.torch
        snapshot = dict(self.process_rng)
        if self.explicit_cpu_generator is not None:
            snapshot["torch_cpu"] = self.explicit_cpu_generator.get_state()
        if self.explicit_cuda_generator is not None \
                and snapshot.get("torch_cuda"):
            cuda_states = list(snapshot["torch_cuda"])
            cuda_states[0] = self.explicit_cuda_generator.get_state()
            snapshot["torch_cuda"] = cuda_states
        self.restore_process_rng(snapshot, torch_module)

    def internal_rng_digest(self) -> str:
        digest = hashlib.sha256()
        digest.update(repr(self.optimizer.rng.getstate()).encode("utf-8"))
        digest.update(repr(self.optimizer.np_rng.bit_generator.state).encode("utf-8"))
        digest.update(repr(self.optimizer.dpp_rng.bit_generator.state).encode("utf-8"))
        if self.explicit_cpu_generator is not None:
            digest.update(self.explicit_cpu_generator.get_state().cpu().numpy().tobytes())
        if self.explicit_cuda_generator is not None:
            digest.update(self.explicit_cuda_generator.get_state().cpu().numpy().tobytes())
        return digest.hexdigest()


class AdaptiveRunController:
    """Task-agnostic whole-batch control/shadow routing with safety locks."""

    def __init__(self, artifact_dir: str, device: str, seed: int,
                 initial_observations: Sequence[Dict[str, Any]],
                 total_rounds: int):
        self.started = time.monotonic()
        self.seed = int(seed)
        self.total_rounds = max(1, int(total_rounds))
        self.endgame_rounds = int(math.ceil(math.sqrt(self.total_rounds)))
        self.physical_round = 0
        self.control_batches = 0
        self.control_prefix_batches = 0
        self.control_prefix_ok = True
        self.first_probe_round: Optional[int] = None
        self.total_probes = 0
        self.recovery_due = False
        self.recovery_batches = 0
        self.route_mismatches = 0
        self.rng_restore_checks = 0
        self.rng_restore_failures = 0
        self.pending_population: Optional[IsolatedPopulation] = None
        self.pending_batch: set = set()
        self.pending_was_probe = False
        self.pending_was_recovery = False
        self.last_gate: Dict[str, Any] = {}
        self.probe_history: List[Dict[str, Any]] = []
        self.route_history: List[str] = []
        self.generation_cumulative: collections.Counter = collections.Counter()
        self.global_batch_uniqueness_ok = True

        control_optimizer = Optimizer(artifact_dir, device, seed)
        control_optimizer.origin_name = "control"
        control_optimizer.search_profile = "control"
        self._add_initial(control_optimizer, initial_observations)
        control_optimizer.total_rounds = self.total_rounds
        self.control = IsolatedPopulation(
            "control", control_optimizer, "control"
        )
        parent_process_state = copy.deepcopy(self.control.process_rng)

        self.shadows: List[IsolatedPopulation] = []
        shadow_specs = (
            ("shadow_pristine", "pristine_restart", seed ^ 0x13579BDF),
            ("shadow_precollapse", "precollapse_restart", seed ^ 0x2468ACE0),
        )
        if len(shadow_specs) != SHADOW_POPULATIONS:
            raise RuntimeError("shadow population cardinality changed")
        for name, profile, shadow_seed in shadow_specs:
            random.seed(shadow_seed)
            np.random.seed(shadow_seed & 0xffffffff)
            shadow_optimizer = Optimizer(artifact_dir, device, shadow_seed)
            shadow_optimizer.origin_name = name
            shadow_optimizer.search_profile = "control"
            self._add_initial(shadow_optimizer, initial_observations)
            shadow_optimizer.total_rounds = self.total_rounds
            self.shadows.append(IsolatedPopulation(
                name, shadow_optimizer, profile
            ))

        # Return the process to the exact state captured after constructing the
        # inherited control.  All later calls save/restore this outer state too.
        IsolatedPopulation.restore_process_rng(
            parent_process_state, self.control.optimizer.torch
        )

        # Independent restart origins.  Shadow zero keeps its pristine model;
        # shadow one creates a pre-collapse checkpoint by consuming only the
        # common protocol initialization labels in its own model and optimizer.
        self.shadows[0].restart_checkpoint = \
            self.shadows[0].optimizer.snapshot_checkpoint()
        self._call_population(
            self.shadows[1],
            lambda: self.shadows[1].optimizer.finetune(False, None),
        )
        self.shadows[1].restart_checkpoint = \
            self.shadows[1].optimizer.snapshot_checkpoint()

        self.populations = [self.control] + self.shadows
        self.initial_smiles = {observation.smiles
                               for observation in self.control.optimizer.observations}
        self.global_seen = set(self.initial_smiles)
        self.origin_initial_counts = {
            population.name: len(population.optimizer.observations)
            for population in self.populations
        }
        self.origin_feedback_smiles = {
            population.name: set() for population in self.populations
        }
        initial_scores = [observation.score
                          for observation in self.control.optimizer.observations]
        self.control_score_history = list(initial_scores)
        self.all_real_scores = list(initial_scores)
        self.best_real_score = max(initial_scores) if initial_scores else -math.inf
        self.best_real_origin = "initial"

        self.completed_record_gaps: List[int] = []
        self.last_control_record_batch = 0
        self.control_record_gains: List[float] = []
        self.rank_agreement_history: List[float] = []
        self.elite_diversity_history: List[float] = []
        self.last_rank_agreement: Optional[float] = None
        self.last_elite_diversity: Optional[float] = None
        self.rank_deteriorated = False
        self.diversity_deteriorated = False

        self.provisional_lock: Optional[Dict[str, Any]] = None
        self.confirmed_lock: Optional[Dict[str, Any]] = None
        self.lock_checkpoint: Optional[Dict[str, Any]] = None
        self.lock_checkpoint_hash: Optional[str] = None
        self.lock_canceled_probes = 0
        self.non_pooled_selector_ok = True
        self.full_state_isolation_ok = self._check_full_state_isolation()

    @staticmethod
    def _add_initial(optimizer: Optimizer,
                     initial_observations: Sequence[Dict[str, Any]]) -> None:
        for entry in initial_observations:
            smiles = entry["smiles"]
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None:
                smiles = Chem.MolToSmiles(
                    mol, canonical=True, isomericSmiles=True
                )
            optimizer.add_observation(smiles, float(entry["score"]))

    def _check_full_state_isolation(self) -> bool:
        attributes = (
            "model", "opt", "vocab", "anchor", "observations", "by_smiles",
            "seen", "rng", "np_rng", "dpp_rng", "gp_log_weights",
            "gp_models", "gp_last_weights", "gp_selector_stats",
            "gp_fp_cache", "generic_cache", "fp_cache", "mol_cache",
            "bond_cache", "block_cache", "cum", "search_archive_keys",
            "protocol_forbidden", "pending_surrogate_means",
        )
        for attribute in attributes:
            values = [getattr(population.optimizer, attribute, None)
                      for population in self.populations]
            live = [value for value in values if value is not None]
            if len({id(value) for value in live}) != len(live):
                return False
        observation_ids = [
            id(observation)
            for population in self.populations
            for observation in population.optimizer.observations
        ]
        if len(set(observation_ids)) != len(observation_ids):
            return False
        process_rng_ids = [id(population.process_rng)
                           for population in self.populations]
        if len(set(process_rng_ids)) != len(process_rng_ids):
            return False
        cpu_generators = [population.explicit_cpu_generator
                          for population in self.populations
                          if population.explicit_cpu_generator is not None]
        if len({id(generator) for generator in cpu_generators}) \
                != len(cpu_generators):
            return False
        cuda_generators = [population.explicit_cuda_generator
                           for population in self.populations
                           if population.explicit_cuda_generator is not None]
        if len({id(generator) for generator in cuda_generators}) \
                != len(cuda_generators):
            return False
        return True

    def _call_population(self, population: IsolatedPopulation, function):
        torch_module = population.optimizer.torch
        outer = IsolatedPopulation.snapshot_process_rng(torch_module)
        outer_digest = IsolatedPopulation.process_rng_digest(outer)
        population.activate_process_rng()
        try:
            result = function()
        finally:
            population.capture_process_rng()
            IsolatedPopulation.restore_process_rng(outer, torch_module)
            restored = IsolatedPopulation.snapshot_process_rng(torch_module)
            restored_digest = IsolatedPopulation.process_rng_digest(restored)
            self.rng_restore_checks += 1
            if outer_digest != restored_digest \
                    or not population.explicit_generator_sync_ok:
                self.rng_restore_failures += 1
        return result

    @staticmethod
    def _canonical_labeled(accepted: Sequence[Dict[str, Any]]) \
            -> List[Tuple[str, float]]:
        labeled: List[Tuple[str, float]] = []
        for entry in accepted:
            smiles = entry.get("canonical_smiles") or entry["smiles"]
            mol = Chem.MolFromSmiles(smiles)
            if mol is not None:
                smiles = Chem.MolToSmiles(
                    mol, canonical=True, isomericSmiles=True
                )
            labeled.append((smiles, float(entry["score"])))
        return labeled

    @staticmethod
    def _pairwise_rank_agreement(predicted: Sequence[float],
                                 actual: Sequence[float]) -> Optional[float]:
        concordant = 0
        discordant = 0
        for left in range(len(actual)):
            for right in range(left + 1, len(actual)):
                observed_delta = float(actual[left]) - float(actual[right])
                predicted_delta = float(predicted[left]) - float(predicted[right])
                if observed_delta == 0.0 or predicted_delta == 0.0:
                    continue
                if observed_delta * predicted_delta > 0.0:
                    concordant += 1
                else:
                    discordant += 1
        total = concordant + discordant
        return (concordant - discordant) / total if total else None

    def _pending_rank_agreement(self, population: IsolatedPopulation,
                                labeled: Sequence[Tuple[str, float]]) \
            -> Optional[float]:
        mapping = population.optimizer.pending_surrogate_means
        usable = [(mapping[smiles], score) for smiles, score in labeled
                  if smiles in mapping]
        if len(usable) < 2:
            return None
        return self._pairwise_rank_agreement(
            [item[0] for item in usable], [item[1] for item in usable]
        )

    def _control_elite_diversity(self) -> Optional[float]:
        optimizer = self.control.optimizer
        ranked = sorted(optimizer.observations,
                        key=lambda observation: observation.score,
                        reverse=True)[:16]
        fps = [optimizer.fingerprint(observation.smiles)
               for observation in ranked]
        fps = [fp for fp in fps if fp is not None]
        if len(fps) < 2:
            return None
        distances: List[float] = []
        for index, fp in enumerate(fps):
            others = fps[:index] + fps[index + 1:]
            nearest = max(DataStructs.BulkTanimotoSimilarity(fp, others))
            distances.append(1.0 - float(nearest))
        return float(np.mean(distances))

    @staticmethod
    def _deteriorated(value: Optional[float], history: Sequence[float]) -> bool:
        if value is None or len(history) < 3:
            return False
        return bool(value < float(np.quantile(
            np.asarray(history, dtype=np.float64), 0.25
        )))

    def _probe_gate(self, budget_remaining: int) -> Dict[str, Any]:
        remaining_batches = int(math.ceil(max(0, budget_remaining) / BATCH_SIZE))
        current_gap = self.control_batches - self.last_control_record_batch
        completed_max = max(self.completed_record_gaps, default=-1)
        record_breaking_gap = current_gap > completed_max
        in_endgame = remaining_batches <= self.endgame_rounds
        recovery_available = remaining_batches >= 2
        signal_deteriorated = self.rank_deteriorated \
            or self.diversity_deteriorated
        unused_shadow = next(
            (population for population in self.shadows
             if population.probes == 0), None
        )
        allowed = bool(
            in_endgame
            and record_breaking_gap
            and signal_deteriorated
            and recovery_available
            and unused_shadow is not None
            and self.total_probes < MAX_SHADOW_PROBES
            and self.provisional_lock is None
            and self.confirmed_lock is None
            and not self.recovery_due
        )
        return {
            "remaining_batches": remaining_batches,
            "endgame_rounds": self.endgame_rounds,
            "in_endgame": bool(in_endgame),
            "censored_control_gap": int(current_gap),
            "largest_completed_control_gap": int(completed_max),
            "record_breaking_censored_gap": bool(record_breaking_gap),
            "rank_deteriorated": bool(self.rank_deteriorated),
            "diversity_deteriorated": bool(self.diversity_deteriorated),
            "signal_deteriorated": bool(signal_deteriorated),
            "recovery_batch_available": bool(recovery_available),
            "unused_shadow_available": bool(unused_shadow is not None),
            "provisional_lock_active": bool(self.provisional_lock is not None),
            "confirmed_lock_active": bool(self.confirmed_lock is not None),
            "probe_allowed": allowed,
        }

    def _prepare_population(self, population: IsolatedPopulation) -> None:
        optimizer = population.optimizer
        optimizer.protocol_forbidden = set(self.global_seen) - set(optimizer.seen)

    def _restart_shadow(self, population: IsolatedPopulation) -> None:
        if population.restart_config or population.restart_checkpoint is None:
            return
        config = self._call_population(
            population,
            lambda: population.optimizer.configure_restart(
                population.profile, population.restart_checkpoint
            ),
        )
        config["checkpoint_age_batches"] = int(
            self.physical_round - population.restart_checkpoint_created
        )
        config["origin_feedback_only"] = True
        population.restart_config = config

    def propose(self, budget_remaining: int) -> List[str]:
        if self.pending_population is not None:
            raise RuntimeError("cannot route a second batch before feedback")
        self.last_gate = self._probe_gate(budget_remaining)
        population = self.control
        was_probe = False
        was_recovery = False
        if self.recovery_due:
            population = self.control
            was_recovery = True
        elif self.last_gate["probe_allowed"]:
            population = next(
                candidate for candidate in self.shadows if candidate.probes == 0
            )
            self._restart_shadow(population)
            population.probes += 1
            self.total_probes += 1
            self.recovery_due = True
            was_probe = True
            if self.first_probe_round is None:
                self.first_probe_round = self.physical_round + 1
            self.probe_history.append({
                "physical_batch": int(self.physical_round + 1),
                "origin": population.name,
                "gate": dict(self.last_gate),
            })

        if self.first_probe_round is None and self.confirmed_lock is None:
            prefix_condition = bool(
                population is self.control
                and self.control.optimizer.round == self.control_batches
                and self.control.optimizer.search_profile == "control"
                and not self.control.optimizer.search_archive_keys
                and not self.control.optimizer.protocol_forbidden
                and not self.control.optimizer.feedback_frozen
                and self.global_seen <= self.control.optimizer.seen
                and self.total_probes == 0
                and all(shadow.feedback_batches == 0 for shadow in self.shadows)
                and self.rng_restore_failures == 0
            )
            self.control_prefix_ok = self.control_prefix_ok and prefix_condition
            if population is self.control:
                self.control_prefix_batches += 1

        self._prepare_population(population)
        origin_cumulative_before = collections.Counter(
            population.optimizer.cum
        )
        batch = self._call_population(
            population, population.optimizer.propose
        )
        origin_cumulative_after = collections.Counter(population.optimizer.cum)
        batch_generation = origin_cumulative_after - origin_cumulative_before
        self.generation_cumulative.update(batch_generation)
        globally_novel = not bool(set(batch) & self.global_seen)
        self.global_batch_uniqueness_ok = bool(
            self.global_batch_uniqueness_ok
            and len(batch) == BATCH_SIZE
            and len(set(batch)) == BATCH_SIZE
            and globally_novel
        )
        self.non_pooled_selector_ok = self.non_pooled_selector_ok and bool(
            len(batch) == BATCH_SIZE
            and len(set(batch)) == BATCH_SIZE
        )
        self.pending_population = population
        self.pending_batch = set(batch)
        self.pending_was_probe = was_probe
        self.pending_was_recovery = was_recovery
        self.route_history.append(population.name)
        self.global_seen.update(batch)
        jlog({
            "event": "adaptive_route",
            "physical_batch": self.physical_round + 1,
            "selected_origin": population.name,
            "whole_batch_probe": bool(was_probe),
            "whole_batch_recovery": bool(was_recovery),
            "batch_size": len(batch),
            "globally_novel_batch": bool(globally_novel),
            "global_batch_uniqueness_ok": bool(
                self.global_batch_uniqueness_ok
            ),
            "non_pooled_selector": True,
            "control_prefix_ok": bool(self.control_prefix_ok),
            "control_prefix_batches": int(self.control_prefix_batches),
            "probe_counts": {shadow.name: shadow.probes for shadow in self.shadows},
            "total_probes": int(self.total_probes),
            "recovery_due": bool(self.recovery_due),
            "restart_config": dict(population.restart_config),
            "gate": dict(self.last_gate),
            "full_state_isolation_ok": bool(self.full_state_isolation_ok),
            "rng_restore_failures": int(self.rng_restore_failures),
        })
        jlog({
            "event": "adaptive_generation_cumulative",
            "physical_batch": self.physical_round + 1,
            "population_origin": population.name,
            "batch": {key: int(value)
                      for key, value in sorted(batch_generation.items())},
            "cumulative": {
                key: int(value)
                for key, value in sorted(self.generation_cumulative.items())
            },
            "globally_novel_batch": bool(globally_novel),
            "global_batch_uniqueness_ok": bool(
                self.global_batch_uniqueness_ok
            ),
        })
        return batch

    def _checkpoint_hash(self, checkpoint: Dict[str, Any]) -> str:
        digest = hashlib.sha256()
        for key, tensor in sorted((checkpoint.get("model") or {}).items()):
            digest.update(key.encode("utf-8"))
            digest.update(tensor.numpy().tobytes())
        digest.update(repr(checkpoint.get("origin_round")).encode("utf-8"))
        return digest.hexdigest()

    def _confirm_breakthrough_lock(self) -> None:
        if self.provisional_lock is None or self.confirmed_lock is not None:
            return
        self.lock_checkpoint = self.control.optimizer.snapshot_checkpoint()
        self.lock_checkpoint_hash = self._checkpoint_hash(self.lock_checkpoint)
        self.control.optimizer.feedback_frozen = True
        unused = sum(shadow.probes == 0 for shadow in self.shadows)
        self.lock_canceled_probes = int(unused)
        self.confirmed_lock = {
            **self.provisional_lock,
            "confirmed_control_batch": int(self.control_batches),
            "confirmations": list(self.provisional_lock["confirmations"]),
            "checkpoint_hash": self.lock_checkpoint_hash,
        }

    def _process_control_score_stream(
            self, labeled: Sequence[Tuple[str, float]]) -> None:
        record_in_batch = False
        running_best = max(self.control_score_history) \
            if self.control_score_history else -math.inf
        for smiles, score in labeled:
            # Confirmation is deliberately subsequent to the provisional record
            # and needs two different real molecules in its separated cluster.
            if self.provisional_lock is not None \
                    and self.confirmed_lock is None \
                    and score > float(self.provisional_lock["upper_cluster_floor"]) \
                    and smiles != self.provisional_lock["record_smiles"]:
                confirmations = self.provisional_lock["confirmations"]
                if smiles not in confirmations:
                    confirmations.append(smiles)
                if len(confirmations) >= 2:
                    self._confirm_breakthrough_lock()

            if score > running_best:
                gain = float(score - running_best) if math.isfinite(running_best) \
                    else 0.0
                prior_gains = list(self.control_record_gains)
                if prior_gains and self.provisional_lock is None:
                    q1, q3 = np.quantile(
                        np.asarray(prior_gains, dtype=np.float64), [0.25, 0.75]
                    )
                    tukey_fence = float(q3 + 1.5 * (q3 - q1))
                    counts = collections.Counter(self.control_score_history)
                    if counts:
                        lower_mode, mode_count = counts.most_common(1)[0]
                    else:
                        lower_mode, mode_count = (0.0, 0)
                    dominant_mode = bool(
                        mode_count >= max(2, int(math.ceil(math.sqrt(
                            max(1, len(self.control_score_history))
                        ))))
                        and float(lower_mode) < score
                    )
                    if dominant_mode and gain > tukey_fence:
                        self.provisional_lock = {
                            "created_control_batch": int(self.control_batches),
                            "record_smiles": smiles,
                            "record_score": float(score),
                            "record_gain": gain,
                            "prior_gain_tukey_fence": tukey_fence,
                            "lower_mode": float(lower_mode),
                            "lower_mode_count": int(mode_count),
                            "upper_cluster_floor": float(
                                running_best + 0.5 * gain
                            ),
                            "confirmations": [],
                        }
                self.control_record_gains.append(gain)
                running_best = score
                record_in_batch = True
            self.control_score_history.append(float(score))

        if record_in_batch:
            gap = self.control_batches - self.last_control_record_batch
            self.completed_record_gaps.append(int(gap))
            self.last_control_record_batch = self.control_batches

    def _update_control_signals(
            self, agreement: Optional[float]) -> None:
        self.last_rank_agreement = agreement
        self.rank_deteriorated = self._deteriorated(
            agreement, self.rank_agreement_history
        )
        if agreement is not None:
            self.rank_agreement_history.append(float(agreement))
        diversity = self._control_elite_diversity()
        self.last_elite_diversity = diversity
        self.diversity_deteriorated = self._deteriorated(
            diversity, self.elite_diversity_history
        )
        if diversity is not None:
            self.elite_diversity_history.append(float(diversity))

    def _origin_feedback_only_ok(self) -> bool:
        for population in self.populations:
            observations = {observation.smiles
                            for observation in population.optimizer.observations}
            allowed = self.initial_smiles | self.origin_feedback_smiles[population.name]
            if not observations <= allowed:
                return False
        return True

    def _cross_origin_feedback_overlap(self) -> int:
        overlap = 0
        for left in range(len(self.populations)):
            left_set = self.origin_feedback_smiles[self.populations[left].name]
            for right in range(left + 1, len(self.populations)):
                right_set = self.origin_feedback_smiles[self.populations[right].name]
                overlap += len(left_set & right_set)
        return int(overlap)

    def _locked_model_intact(self) -> bool:
        if self.lock_checkpoint is None:
            return True
        current = self.control.optimizer.model
        checkpoint = self.lock_checkpoint.get("model")
        if current is None or checkpoint is None:
            return current is None and checkpoint is None
        current_state = current.state_dict()
        if current_state.keys() != checkpoint.keys():
            return False
        return all(
            self.control.optimizer.torch.equal(
                current_state[key].detach().cpu(), checkpoint[key]
            )
            for key in current_state
        )

    def observe(self, accepted: List[Dict[str, Any]]) -> None:
        if self.pending_population is None:
            return
        population = self.pending_population
        labeled = self._canonical_labeled(accepted)
        mismatch = sum(smiles not in self.pending_batch for smiles, _score in labeled)
        self.route_mismatches += int(mismatch)
        agreement = self._pending_rank_agreement(population, labeled)
        self._call_population(
            population, lambda: population.optimizer.observe(accepted)
        )
        population.feedback_batches += 1
        population.feedback_labels += len(labeled)
        population.routed_smiles.update(smiles for smiles, _score in labeled)
        self.origin_feedback_smiles[population.name].update(
            smiles for smiles, _score in labeled
        )

        for smiles, score in labeled:
            self.all_real_scores.append(float(score))
            if score > self.best_real_score:
                self.best_real_score = float(score)
                self.best_real_origin = population.name

        if population is self.control:
            self.control_batches += 1
            self._process_control_score_stream(labeled)
            self._update_control_signals(agreement)
            if self.pending_was_recovery:
                self.recovery_due = False
                self.recovery_batches += 1

        self.physical_round += 1
        self.full_state_isolation_ok = bool(
            self.full_state_isolation_ok and self._check_full_state_isolation()
        )
        full_rng_ok = bool(
            self.rng_restore_failures == 0
            and all(population.explicit_generator_sync_ok
                    for population in self.populations)
        )
        jlog({
            "event": "adaptive_feedback",
            "physical_batch": self.physical_round,
            "feedback_origin": population.name,
            "accepted": len(labeled),
            "route_mismatches": int(self.route_mismatches),
            "origin_feedback_only_ok": bool(self._origin_feedback_only_ok()),
            "cross_origin_feedback_overlap": int(
                self._cross_origin_feedback_overlap()
            ),
            "origin_observation_sizes": {
                item.name: len(item.optimizer.observations)
                for item in self.populations
            },
            "origin_feedback_batches": {
                item.name: item.feedback_batches for item in self.populations
            },
            "origin_feedback_labels": {
                item.name: item.feedback_labels for item in self.populations
            },
            "surrogate_oracle_rank_agreement": agreement,
            "control_rank_deteriorated": bool(self.rank_deteriorated),
            "control_elite_diversity": self.last_elite_diversity,
            "control_diversity_deteriorated": bool(self.diversity_deteriorated),
            "completed_record_gaps": list(self.completed_record_gaps),
            "censored_control_gap": int(
                self.control_batches - self.last_control_record_batch
            ),
            "provisional_breakthrough_lock": self.provisional_lock,
            "confirmed_breakthrough_lock": self.confirmed_lock,
            "lock_canceled_probes": int(self.lock_canceled_probes),
            "control_feedback_frozen": bool(
                self.control.optimizer.feedback_frozen
            ),
            "locked_model_intact": bool(self._locked_model_intact()),
            "probe_counts": {shadow.name: shadow.probes for shadow in self.shadows},
            "total_probes": int(self.total_probes),
            "recovery_due": bool(self.recovery_due),
            "recovery_batches": int(self.recovery_batches),
            "best_real_score": float(self.best_real_score),
            "best_real_origin": self.best_real_origin,
            "non_pooled_selector_ok": bool(self.non_pooled_selector_ok),
            "global_batch_uniqueness_ok": bool(
                self.global_batch_uniqueness_ok
            ),
            "control_prefix_ok": bool(self.control_prefix_ok),
            "full_state_isolation_ok": bool(self.full_state_isolation_ok),
            "full_rng_restoration_ok": full_rng_ok,
            "rng_restore_checks": int(self.rng_restore_checks),
            "rng_restore_failures": int(self.rng_restore_failures),
            "explicit_generator_sync": {
                item.name: bool(item.explicit_generator_sync_ok)
                for item in self.populations
            },
            "internal_rng_digests": {
                item.name: item.internal_rng_digest()[:16]
                for item in self.populations
            },
        })
        self.pending_population = None
        self.pending_batch = set()
        self.pending_was_probe = False
        self.pending_was_recovery = False

    def elapsed(self) -> float:
        return time.monotonic() - self.started

    @property
    def optimizer_seconds(self) -> float:
        return float(sum(population.optimizer.optimizer_seconds
                         for population in self.populations))

    def final_diagnostics(self) -> Dict[str, Any]:
        probe_gate_invariant_ok = bool(
            self.total_probes <= MAX_SHADOW_PROBES
            and all(shadow.probes <= 1 for shadow in self.shadows)
            and all(
                record["gate"]["in_endgame"]
                and record["gate"]["record_breaking_censored_gap"]
                and record["gate"]["signal_deteriorated"]
                and record["gate"]["recovery_batch_available"]
                for record in self.probe_history
            )
        )
        recovery_invariant_ok = bool(
            not self.recovery_due and self.recovery_batches == self.total_probes
        )
        return {
            "event": "adaptive_final",
            "physical_rounds": int(self.physical_round),
            "control_batches": int(self.control_batches),
            "control_prefix_batches": int(self.control_prefix_batches),
            "control_prefix_ok": bool(self.control_prefix_ok),
            "control_prefix_closed_by": (
                "probe" if self.first_probe_round is not None
                else "breakthrough_lock" if self.confirmed_lock is not None
                else "budget_end"
            ),
            "first_probe_round": self.first_probe_round,
            "endgame_rounds": int(self.endgame_rounds),
            "probe_counts": {shadow.name: shadow.probes for shadow in self.shadows},
            "total_probes": int(self.total_probes),
            "probe_history": list(self.probe_history),
            "probe_gate_invariant_ok": probe_gate_invariant_ok,
            "recovery_batches": int(self.recovery_batches),
            "recovery_complete": bool(not self.recovery_due),
            "control_resumed_after_every_probe": recovery_invariant_ok,
            "non_pooled_selector_ok": bool(self.non_pooled_selector_ok),
            "global_batch_uniqueness_ok": bool(
                self.global_batch_uniqueness_ok
            ),
            "origin_feedback_only_ok": bool(self._origin_feedback_only_ok()),
            "cross_origin_feedback_overlap": int(
                self._cross_origin_feedback_overlap()
            ),
            "origin_initial_counts": dict(self.origin_initial_counts),
            "origin_feedback_batches": {
                population.name: int(population.feedback_batches)
                for population in self.populations
            },
            "origin_feedback_labels": {
                population.name: int(population.feedback_labels)
                for population in self.populations
            },
            "route_history": list(self.route_history),
            "route_mismatches": int(self.route_mismatches),
            "generation_cumulative": {
                key: int(value)
                for key, value in sorted(self.generation_cumulative.items())
            },
            "full_state_isolation_ok": bool(self.full_state_isolation_ok),
            "full_rng_restoration_ok": bool(
                self.rng_restore_failures == 0
                and all(population.explicit_generator_sync_ok
                        for population in self.populations)
            ),
            "rng_restore_checks": int(self.rng_restore_checks),
            "rng_restore_failures": int(self.rng_restore_failures),
            "restart_configs": {
                shadow.name: dict(shadow.restart_config)
                for shadow in self.shadows
            },
            "provisional_breakthrough_lock": self.provisional_lock,
            "confirmed_breakthrough_lock": self.confirmed_lock,
            "lock_checkpoint_hash": self.lock_checkpoint_hash,
            "locked_model_intact": bool(self._locked_model_intact()),
            "best_real_score": float(self.best_real_score),
            "best_real_origin": self.best_real_origin,
        }


# ---------------------------------------------------------------------------
# run: protocol loop
# ---------------------------------------------------------------------------


def run_loop(args) -> int:
    reader = sys.stdin
    line = reader.readline()
    if not line:
        return 0
    init = json.loads(line)
    if init.get("type") != "init":
        return 0
    seed = int(init.get("seed", 0))
    random.seed(seed)
    np.random.seed(seed)
    device = init.get("device", args.device) or args.device
    artifact = init.get("artifact_dir") or args.artifact_dir

    budget = int(init.get("budget_remaining", 290))
    total_rounds = max(1, math.ceil(budget / BATCH_SIZE))
    controller = AdaptiveRunController(
        artifact,
        device,
        seed,
        init.get("initial_observations", []),
        total_rounds,
    )
    log("run: device=%s budget=%d observations=%d flow=%s"
        % (device, budget, len(controller.control.optimizer.observations),
           controller.control.optimizer.model is not None))

    oracle_seconds = 0.0
    while True:
        if budget > 0:
            batch = controller.propose(budget)
            if not batch:
                break
            sys.stdout.write(json.dumps({"type": "suggest", "smiles": batch},
                                        separators=(",", ":")) + "\n")
            sys.stdout.flush()
        waiting = time.monotonic()
        line = reader.readline()
        oracle_seconds += time.monotonic() - waiting
        if not line:
            break
        try:
            message = json.loads(line)
        except json.JSONDecodeError:
            break
        kind = message.get("type")
        if kind == "stop":
            jlog(controller.final_diagnostics())
            jlog({"event": "final", "rounds": controller.physical_round,
                  "optimizer_seconds": round(controller.optimizer_seconds, 1),
                  "oracle_seconds": round(oracle_seconds, 1),
                  "wall_seconds": round(controller.elapsed(), 1),
                  "evaluations_used": message.get("evaluations_used"),
                  "final_best": message.get("final_best"),
                  "best_real_score": controller.best_real_score,
                  "best_real_origin": controller.best_real_origin})
            break
        if kind == "observe":
            controller.observe(message.get("accepted", []))
            budget = int(message.get("budget_remaining", 0))
        else:
            break
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)


# ---------------------------------------------------------------------------


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="uniform-source discrete flow optimizer")
    sub = parser.add_subparsers(dest="mode", required=True)

    prep = sub.add_parser("prepare")
    prep.add_argument("--corpus", required=True)
    prep.add_argument("--artifact-dir", required=True)
    prep.add_argument("--seed", type=int, default=0)
    prep.add_argument("--device", choices=("cpu", "cuda"), default="cpu")

    runner = sub.add_parser("run")
    runner.add_argument("--artifact-dir", required=True)
    runner.add_argument("--device", choices=("cpu", "cuda"), default="cpu")

    args = parser.parse_args(argv)
    if args.device == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    if args.mode == "prepare":
        return run_prepare(args)
    return run_loop(args)


if __name__ == "__main__":
    raise SystemExit(main())
