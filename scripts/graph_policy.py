#!/usr/bin/env python3
"""Deterministic graph policy for HACO research-node selection.

New rounds use weighted quality, cross-lineage final-score exploitation, and
quality-gated lineage-load compensation. Runtime and resource fields remain
compliance diagnostics only.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation_contract import (  # noqa: E402
    EvaluationContractError,
    validate_candidate_evaluation_payload,
)
from analysis_contract import (  # noqa: E402
    AnalysisContractError,
    load_candidate_analysis,
)
from scripts.finalization_marker import (  # noqa: E402
    MarkerError,
    ready_for_policy,
)
from scripts.policy_core import PolicyCoreError  # noqa: E402
from scripts.policy_core import interventions as intervention_core  # noqa: E402
from scripts.policy_core.intents import (  # noqa: E402
    normalize_intent,
    reserved_signatures,
)
from scripts.policy_core.effects import (  # noqa: E402
    OBJECTIVE_METRIC,
    build_effect_evaluation,
    validate_effect_evaluation,
)
from scripts.policy_core.models import (  # noqa: E402
    DEFAULT_AUTONOMOUS_PROFILES,
    DEFAULT_HUMAN_FOCUS_PRECEDENCE,
    DEFAULT_LINEAGE_COMPENSATION_WEIGHTS,
    DEFAULT_LINEAGE_MIN_VAL_SCORE,
    DEFAULT_WEIGHTED_QUALITY_WEIGHTS,
    FOCUS_LIMIT,
    POLICY_VERSION,
    canonical_method,
    canonical_hash,
    default_alias_registry,
    flatten_values,
    merge_selector_tags,
    normalize_method_selector,
    normalize_token,
    selector_is_empty,
    selector_matches,
    selector_pair_text,
    normalize_policy_config,
)
from scripts.policy_core.portfolio import (  # noqa: E402
    build_snapshot,
    make_tickets,
)
SCHEMA_VERSION = 2
TERMINAL_EVALUATION_STATES = {"ok", "buggy", "retryable"}
FORBIDDEN_PARENT_STATES = {"buggy", "retryable", "running"}
REPAIR_OPERATORS = {"debug", "retry"}
TAG_FIELDS = (
    "paradigm",
    "representation",
    "proposal_mechanism",
    "learning_mechanism",
    "acquisition_mechanism",
    "change_tags",
)


class PolicyError(RuntimeError):
    """Raised when a policy transition or selection is invalid."""


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def validate_run_tag(run_tag: str) -> None:
    if not re.fullmatch(r"[A-Za-z0-9._-]+", run_tag):
        raise PolicyError(
            "run_tag may contain only letters, digits, dot, underscore, and hyphen"
        )


def discover_repo(start: Path | None = None) -> Path:
    cwd = (start or Path.cwd()).resolve()
    result = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        cwd=cwd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    if result.returncode == 0 and result.stdout.strip():
        return Path(result.stdout.strip()).resolve()
    return cwd


def read_json(path: Path, default: Any = None) -> Any:
    if not path.is_file():
        return copy.deepcopy(default)
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise PolicyError(f"invalid JSON file {path}: {exc}") from exc


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{path.name}.", dir=str(path.parent)
    )
    temporary_path = Path(temporary)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)


def atomic_write_json(path: Path, payload: Any) -> None:
    atomic_write_text(
        path, json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    )


def append_jsonl(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (
        json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        + "\n"
    ).encode("utf-8")
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(descriptor, encoded)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


class PolicyPaths:
    """Resolved paths for one campaign policy."""

    def __init__(self, repo: Path, run_tag: str) -> None:
        self.repo = repo
        self.run_tag = run_tag
        self.run = repo / "runs" / run_tag
        self.root = self.run / "policy"
        self.config = self.root / "config.json"
        self.config_hash = self.root / "config.sha256"
        self.events = self.root / "events.jsonl"
        self.state = self.root / "state.json"
        self.interventions = self.root / "interventions.jsonl"
        self.interventions_document = self.root / "interventions.md"
        self.tickets = self.root / "tickets"
        self.decisions = self.root / "decisions"
        self.round_snapshots = self.root / "round_snapshots"
        self.archive = self.root / "archive.json"
        self.checkpoints = self.root / "checkpoints"
        self.lock = self.root / ".lock"
        self.slots = repo / ".slots"
        self.method_aliases = repo / "method_aliases.json"


@contextlib.contextmanager
def policy_lock(paths: PolicyPaths) -> Iterator[None]:
    paths.root.mkdir(parents=True, exist_ok=True)
    paths.lock.touch(exist_ok=True)
    with paths.lock.open("r+", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def default_config(run_tag: str) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "policy_version": POLICY_VERSION,
        "run_tag": run_tag,
        "pareto_epsilon": 0.0001,
        "autonomous_profiles": copy.deepcopy(DEFAULT_AUTONOMOUS_PROFILES),
        "weighted_quality_weights": copy.deepcopy(
            DEFAULT_WEIGHTED_QUALITY_WEIGHTS
        ),
        "lineage_compensation_weights": copy.deepcopy(
            DEFAULT_LINEAGE_COMPENSATION_WEIGHTS
        ),
        "lineage_min_val_score": DEFAULT_LINEAGE_MIN_VAL_SCORE,
        "shortlist_size": 3,
        "human_focus_precedence": DEFAULT_HUMAN_FOCUS_PRECEDENCE,
        "method_novelty_weights": {
            "tag_distance": 0.6,
            "pair_rarity": 0.2,
            "parent_fanout_rarity": 0.2,
        },
    }


def initial_state(run_tag: str) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "run_tag": run_tag,
        "sequence": 0,
        "phase": "idle",
        "active_phase_id": None,
        "regular_round": 0,
        "super_cycle": 1,
        "tickets": {},
        "slot_reservations": {},
        "completed_nodes": [],
        "focus_runtime": {},
        "active_policy_snapshot": None,
        "last_report": None,
    }


def replay_last_state(paths: PolicyPaths, run_tag: str) -> dict[str, Any]:
    """Purpose: Rebuild regular-round policy state from durable projections.

    Input:
        paths: Campaign policy and artifact paths.
        run_tag: Campaign identifier used for an empty initial state.
    Output:
        Reconstructed state containing regular, recovery, and focus work.
    """
    state = initial_state(run_tag)
    if paths.events.is_file():
        for raw in paths.events.read_text(encoding="utf-8").splitlines():
            try:
                event = json.loads(raw)
            except json.JSONDecodeError:
                # An interrupted final append may leave one partial trailing line.
                continue
            state["sequence"] = max(
                int(state.get("sequence", 0)), int(event.get("sequence", 0))
            )
            event_type = event.get("type")
            payload = event.get("payload") or {}
            if event_type == "regular_round_started":
                round_number = int(payload["round"])
                state["phase"] = "regular"
                state["active_phase_id"] = f"round-{round_number:04d}"
                state["regular_round"] = round_number
                state["super_cycle"] = (round_number - 1) // 2 + 1
                snapshot = payload.get("policy_snapshot")
                if not isinstance(snapshot, dict):
                    raise PolicyError("regular-round event is missing its policy snapshot")
                state["active_policy_snapshot"] = snapshot
                for ticket in make_tickets(snapshot):
                    state.setdefault("tickets", {})[ticket["ticket_id"]] = ticket
            elif event_type == "regular_round_closed":
                state["phase"] = "idle"
                state["active_phase_id"] = None
                state["active_policy_snapshot"] = None
            elif event_type == "focus_anchor_bound":
                focus_id = str(payload.get("focus_id") or "")
                anchor_node = str(payload.get("anchor_node") or "")
                if focus_id and anchor_node:
                    state.setdefault("focus_runtime", {})[focus_id] = {
                        "anchor_node": anchor_node,
                        "status": "active",
                    }
            elif event_type == "ticket_completed" and payload.get("focus_anchor_node"):
                focus_id = str(payload.get("focus_id") or "")
                if focus_id:
                    state.setdefault("focus_runtime", {})[focus_id] = {
                        "anchor_node": str(payload["focus_anchor_node"]),
                        "status": "active",
                    }
    # Ticket and decision files are durable projections of compact events.
    tickets: dict[str, dict[str, Any]] = copy.deepcopy(state.get("tickets", {}))
    if paths.tickets.is_dir():
        for ticket_file in sorted(paths.tickets.glob("*.json")):
            ticket = read_json(ticket_file)
            if isinstance(ticket, dict) and ticket.get("ticket_id"):
                tickets[str(ticket["ticket_id"])] = ticket
    state["tickets"] = tickets
    state["slot_reservations"] = {
        str(ticket["slot"]): ticket_id
        for ticket_id, ticket in tickets.items()
        if ticket.get("status") == "reserved" and ticket.get("slot") is not None
    }
    state["completed_nodes"] = [
        str(ticket["completed_node"])
        for ticket in tickets.values()
        if ticket.get("completed_node")
    ]
    for ticket in tickets.values():
        decision = ticket.get("decision") or {}
        focus_id = str(decision.get("focus_id") or "")
        anchor_node = str(decision.get("focus_anchor_node") or "")
        if focus_id and anchor_node:
            state.setdefault("focus_runtime", {})[focus_id] = {
                "anchor_node": anchor_node,
                "status": "active",
            }
    checkpoint_dirs = (
        sorted(path for path in paths.checkpoints.iterdir() if path.is_dir())
        if paths.checkpoints.is_dir()
        else []
    )
    state["last_report"] = str(checkpoint_dirs[-1]) if checkpoint_dirs else None
    state.setdefault("focus_runtime", {})
    state.setdefault("active_policy_snapshot", None)
    return state


def load_policy(paths: PolicyPaths) -> tuple[dict[str, Any], dict[str, Any]]:
    """Purpose: Load and validate the current Campaign policy and state.

    Input:
        paths: Campaign policy and projection paths.
    Output:
        Immutable configuration and reconstructed current-schema state.
    """
    paths.root.mkdir(parents=True, exist_ok=True)
    for directory in (
        paths.tickets,
        paths.decisions,
        paths.round_snapshots,
        paths.checkpoints,
        paths.slots,
    ):
        directory.mkdir(parents=True, exist_ok=True)
    config = read_json(paths.config)
    if config is None:
        config = default_config(paths.run_tag)
        atomic_write_json(paths.config, config)
    if config.get("run_tag") != paths.run_tag:
        raise PolicyError("policy config run_tag mismatch")
    if config.get("schema_version") != SCHEMA_VERSION:
        raise PolicyError(f"policy config requires schema_version={SCHEMA_VERSION}")
    if config.get("policy_version") != POLICY_VERSION:
        raise PolicyError(f"policy config requires policy_version={POLICY_VERSION}")
    try:
        # Keep the normalized result: it fills in defaults the stored file omits.
        config = normalize_policy_config(config)
    except PolicyCoreError as exc:
        raise PolicyError(str(exc)) from exc
    try:
        state = read_json(paths.state)
    except PolicyError:
        state = None
    if not isinstance(state, dict):
        state = replay_last_state(paths, paths.run_tag)
        atomic_write_json(paths.state, state)
    if state.get("schema_version") != SCHEMA_VERSION:
        raise PolicyError(f"policy state requires schema_version={SCHEMA_VERSION}")
    if state.get("run_tag") != paths.run_tag:
        raise PolicyError("policy state run_tag mismatch")
    config_hash = hashlib.sha256(
        json.dumps(config, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if paths.config_hash.is_file():
        immutable_hash = paths.config_hash.read_text(encoding="utf-8").strip()
        if immutable_hash != config_hash:
            raise PolicyError(
                "policy config changed after campaign initialization; "
                "start a new run or restore the original config"
            )
    else:
        atomic_write_text(paths.config_hash, config_hash + "\n")
    recorded_hash = state.get("policy_config_hash")
    if recorded_hash and recorded_hash != config_hash:
        raise PolicyError(
            "policy config changed after campaign initialization; "
            "start a new run or restore the original config"
        )
    state["policy_config_hash"] = config_hash
    state.setdefault("focus_runtime", {})
    state.setdefault("active_policy_snapshot", None)
    return config, state


def commit_state(
    paths: PolicyPaths,
    state: dict[str, Any],
    event_type: str,
    payload: dict[str, Any] | None = None,
) -> None:
    state["sequence"] = int(state.get("sequence", 0)) + 1
    state_digest = hashlib.sha256(
        json.dumps(state, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    event = {
        "schema_version": SCHEMA_VERSION,
        "sequence": state["sequence"],
        "timestamp": utc_now(),
        "type": event_type,
        "payload": payload or {},
        "state_digest": state_digest,
    }
    append_jsonl(paths.events, event)
    atomic_write_json(paths.state, state)


def load_method_aliases(paths: PolicyPaths) -> dict[str, Any]:
    registry = read_json(paths.method_aliases, default_alias_registry())
    if not isinstance(registry, dict):
        raise PolicyError("method alias registry must be an object")
    # Build the map once for validation; matching helpers rebuild this tiny map.
    from scripts.policy_core.models import alias_map

    alias_map(registry)
    return registry


def effective_policy(
    paths: PolicyPaths,
    config: dict[str, Any],
    round_number: int,
) -> dict[str, Any]:
    """Purpose: Compile confirmed interventions for one future round.

    Input:
        paths: Campaign intervention-ledger paths.
        config: Stored graph-policy configuration.
        round_number: Round receiving the compiled policy.
    Output:
        Effective configuration, focuses, feedback, and revision metadata.
    """
    base = normalize_policy_config(config)
    try:
        return intervention_core.compiled_policy(
            base, intervention_core.read_events(paths.interventions), round_number
        )
    except PolicyCoreError as exc:
        raise PolicyError(str(exc)) from exc


def active_round_snapshot(paths: PolicyPaths, state: dict[str, Any]) -> dict[str, Any]:
    """Purpose: Load and validate the active round's immutable snapshot.

    Input:
        paths: Campaign policy and snapshot paths.
        state: Current Campaign state.
    Output:
        Current-schema snapshot, or an empty object while no snapshot exists.
    """
    snapshot = state.get("active_policy_snapshot")
    if not isinstance(snapshot, dict):
        round_number = int(state.get("regular_round", 0))
        snapshot = read_json(
            paths.round_snapshots / f"round-{round_number:04d}.json"
        )
    if snapshot is None:
        return {}
    if not isinstance(snapshot, dict):
        raise PolicyError("active round snapshot must be an object")
    if snapshot.get("schema_version") != SCHEMA_VERSION:
        raise PolicyError(f"round snapshot requires schema_version={SCHEMA_VERSION}")
    if snapshot.get("policy_version") != POLICY_VERSION:
        raise PolicyError(f"round snapshot requires policy_version={POLICY_VERSION}")
    return snapshot


def apply_due_alias_registry(paths: PolicyPaths, round_number: int) -> None:
    records = intervention_core.latest_records(
        intervention_core.read_events(paths.interventions)
    )
    applicable = [
        record
        for record in records.values()
        if record.get("status") in {"confirmed_pending", "active"}
        and int(record.get("effective_round", 0)) <= round_number
    ]
    reverted = {
        str((record.get("proposal") or {}).get("target_intervention_id") or "")
        for record in applicable
        if (record.get("proposal") or {}).get("action") == "revert_intervention"
    }
    updates = [
        record
        for record in applicable
        if (record.get("proposal") or {}).get("action") == "update_method_aliases"
    ]
    if not updates:
        return
    updates.sort(key=lambda item: int(item.get("confirmed_revision") or 0))
    active_updates = [
        record for record in updates if str(record.get("intervention_id")) not in reverted
    ]
    if active_updates:
        registry = (active_updates[-1].get("proposal") or {}).get("method_aliases")
    else:
        registry = (updates[0].get("proposal") or {}).get(
            "previous_method_aliases", default_alias_registry()
        )
    if isinstance(registry, dict):
        atomic_write_json(paths.method_aliases, registry)


def run_git(
    repo: Path, arguments: Sequence[str], *, check: bool = False
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        ["git", *arguments],
        cwd=repo,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=check,
    )


def resolve_git_sha(repo: Path, value: str | None) -> str | None:
    if not value:
        return None
    result = run_git(repo, ["rev-parse", value])
    return result.stdout.strip() if result.returncode == 0 else value


def git_blob(repo: Path, sha: str, path: str) -> bytes | None:
    result = subprocess.run(
        ["git", "show", f"{sha}:{path}"],
        cwd=repo,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return result.stdout if result.returncode == 0 else None


def commit_metadata(repo: Path, sha: str) -> dict[str, Any]:
    result = run_git(repo, ["log", "-1", "--format=%B", sha])
    if result.returncode != 0:
        return {}
    lines = result.stdout.splitlines()
    subject = lines[0] if lines else ""
    metadata: dict[str, Any] = {"subject": subject}
    if ":" in subject:
        metadata["operator"] = subject.split(":", 1)[0].strip()
    for line in lines[1:]:
        if ": " not in line:
            continue
        key, value = line.split(": ", 1)
        if key and key not in metadata:
            metadata[key] = value.strip()
    return metadata


def finite_float(value: Any) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def macro_task_value(tasks: Sequence[dict[str, Any]], key: str) -> float | None:
    values = [finite_float(task.get(key)) for task in tasks]
    if not values or any(value is None for value in values):
        return None
    return statistics.fmean(float(value) for value in values if value is not None)


def extract_metrics(
    summary: dict[str, Any], parent_card: dict[str, Any] | None = None
) -> dict[str, Any]:
    tasks = [task for task in summary.get("tasks", []) if isinstance(task, dict)]
    val_score = finite_float(summary.get("val_score"))
    sample_auc = macro_task_value(tasks, "auc")
    validity = macro_task_value(tasks, "validity")
    valid_rate = macro_task_value(tasks, "valid_rate")
    duplicate_rate = macro_task_value(tasks, "duplicate_rate")
    oracle_seconds_values = [
        finite_float(task.get("oracle_seconds")) for task in tasks
    ]
    oracle_seconds = (
        sum(float(value) for value in oracle_seconds_values if value is not None)
        if oracle_seconds_values
        and not any(value is None for value in oracle_seconds_values)
        else None
    )
    parent_score = finite_float(
        ((parent_card or {}).get("metrics") or {}).get("val_score")
    )
    parent_improvement = (
        val_score - parent_score
        if val_score is not None and parent_score is not None
        else 0.0
    )
    return {
        "val_score": val_score,
        "sample_efficiency_auc": sample_auc,
        "parent_improvement": parent_improvement,
        "parent_improvement_applicable": parent_score is not None,
        "validity": validity,
        "proposal_acceptance_efficiency": valid_rate,
        "duplicate_rate": duplicate_rate,
        "proposal_attempts": sum(int(task.get("proposal_attempts", 0)) for task in tasks),
        "accepted_attempts": sum(int(task.get("accepted_attempts", 0)) for task in tasks),
        "invalid_attempts": sum(int(task.get("invalid_attempts", 0)) for task in tasks),
        "duplicate_attempts": sum(
            int(task.get("duplicate_attempts", 0)) for task in tasks
        ),
        "budget_full_attempts": sum(
            int(task.get("budget_full_attempts", 0)) for task in tasks
        ),
        "wall_seconds": finite_float(summary.get("wall_seconds")),
        "oracle_seconds": oracle_seconds,
        "per_task": {
            str(task.get("task", f"task-{index}")): {
                "final_top1": finite_float(task.get("final_top1")),
                "auc": finite_float(task.get("auc")),
                "validity": finite_float(task.get("validity")),
                "wall_seconds": finite_float(task.get("wall_seconds")),
                "oracle_seconds": finite_float(task.get("oracle_seconds")),
            }
            for index, task in enumerate(tasks)
        },
    }


def normalize_text(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", value.lower()))


def flatten_tags(tags: Any) -> set[str]:
    flattened: set[str] = set()
    if isinstance(tags, dict):
        values: Iterable[Any] = tags.values()
    elif isinstance(tags, (list, tuple, set)):
        values = tags
    elif isinstance(tags, str):
        values = [tags]
    else:
        values = []
    for value in values:
        if isinstance(value, (list, tuple, set)):
            for item in value:
                flattened.update(normalize_text(str(item)).split())
        else:
            flattened.update(normalize_text(str(value)).split())
    return {item for item in flattened if item}


def jaccard(left: set[str], right: set[str]) -> float:
    if not left and not right:
        return 1.0
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def method_distance(left: Any, right: Any) -> float:
    return 1.0 - jaccard(flatten_tags(left), flatten_tags(right))


def candidate_fingerprint(
    repo: Path,
    sha: str,
    artifact_dir: Path,
    device: str | None,
) -> str | None:
    """Purpose: Identify one formally executed Candidate implementation.

    Input:
        repo: Git repository containing Candidate source.
        sha: Candidate commit SHA.
        artifact_dir: Finalized artifact directory.
        device: Recorded formal execution device.
    Output:
        Stable content hash, or None when required audit inputs are missing.
    """
    source = git_blob(repo, sha, "optimize.py")
    lock = artifact_dir / "requirements.lock"
    benchmark = repo / "benchmark_tasks.json"
    if source is None or not lock.is_file() or not benchmark.is_file() or not device:
        return None
    campaign = read_json(artifact_dir.parent / "campaign.json") or {}
    execution = read_json(artifact_dir / "candidate_execution.json") or {}
    candidate_identity = execution.get("candidate_identity")
    if campaign.get("schema_version") != 2:
        return None
    if (
        execution.get("formal") is not True or not isinstance(candidate_identity, dict)
    ):
        return None
    digest = hashlib.sha256()
    components = [
        ("optimize.py", source),
        ("requirements.lock", lock.read_bytes()),
        ("device", device.encode("utf-8")),
        ("benchmark_tasks.json", benchmark.read_bytes()),
    ]
    components.append(
        (
            "candidate_identity",
            json.dumps(
                candidate_identity, sort_keys=True, separators=(",", ":")
            ).encode("utf-8"),
        )
    )
    for name, content in components:
        digest.update(name.encode("utf-8") + b"\0" + content + b"\0")
    return digest.hexdigest()


def artifact_directories(paths: PolicyPaths) -> list[Path]:
    if not paths.run.is_dir():
        return []
    return sorted(
        child
        for child in paths.run.iterdir()
        if child.is_dir()
        and child.name != "policy"
        and any(
            (child / marker).is_file()
            for marker in (
                "node.json",
                "summary.json",
                "parsed.env",
                "run.log",
                "requirements.lock",
            )
        )
    )


def load_cards(paths: PolicyPaths) -> dict[str, dict[str, Any]]:
    cards: dict[str, dict[str, Any]] = {}
    for artifact in artifact_directories(paths):
        card = read_json(artifact / "node.json")
        if isinstance(card, dict):
            cards[str(card.get("node_sha") or artifact.name)] = card
    return cards


def matching_card(
    cards: dict[str, dict[str, Any]], sha: str | None
) -> dict[str, Any] | None:
    if not sha:
        return None
    for key, card in cards.items():
        if key == sha or key.startswith(sha) or sha.startswith(key):
            return card
    return None


def matching_artifact(paths: PolicyPaths, sha: str) -> Path | None:
    for artifact in artifact_directories(paths):
        if artifact.name == sha or artifact.name.startswith(sha) or sha.startswith(
            artifact.name
        ):
            return artifact
    return None


def edge_type_for_operator(operator: str) -> str:
    return {
        "debug": "repair_of",
        "retry": "retry_of",
        "draft": "research_root",
    }.get(operator, "research_parent")


def method_novelty(
    pair: str,
    tags: Any,
    parent_sha: str | None,
    cards: dict[str, dict[str, Any]],
    config: dict[str, Any],
) -> float:
    existing = list(cards.values())
    tag_distance = (
        min(method_distance(tags, card.get("method_tags", {})) for card in existing)
        if existing
        else 1.0
    )
    same_pair = sum(
        normalize_text(str(card.get("pair", ""))) == normalize_text(pair)
        for card in existing
    )
    pair_rarity = 1.0 / (1.0 + same_pair)
    child_count = sum(
        bool(parent_sha)
        and str(card.get("research_parent", "")).startswith(str(parent_sha))
        for card in existing
    )
    fanout_rarity = 1.0 / (1.0 + child_count)
    weights = config["method_novelty_weights"]
    return max(
        0.0,
        min(
            1.0,
            float(weights["tag_distance"]) * tag_distance
            + float(weights["pair_rarity"]) * pair_rarity
            + float(weights["parent_fanout_rarity"]) * fanout_rarity,
        ),
    )


def build_node_card(
    paths: PolicyPaths,
    artifact: Path,
    selection: dict[str, Any] | None,
    config: dict[str, Any],
    cards: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Purpose: Build one trusted current-schema NodeCard from final artifacts.

    Input:
        paths: Campaign repository and artifact paths.
        artifact: Finalized node artifact directory.
        selection: Persisted policy decision, when available.
        config: Effective graph-policy configuration.
        cards: Existing NodeCards used for parent and novelty metadata.
    Output:
        NodeCard with evaluation, resource, trust, and graph metadata.
    """
    campaign = read_json(paths.run / "campaign.json") or {}
    if campaign.get("schema_version") != 2:
        raise PolicyError("Campaign requires schema_version=2")
    evaluation_contract_error = None
    summary = read_json(artifact / "summary.json", {})
    if not isinstance(summary, dict):
        evaluation_contract_error = "summary must be an object"
        summary = {}
    else:
        try:
            validate_candidate_evaluation_payload(summary)
        except EvaluationContractError as exc:
            evaluation_contract_error = str(exc)
    parsed_status = ""
    parsed_env = artifact / "parsed.env"
    if parsed_env.is_file():
        for line in parsed_env.read_text(encoding="utf-8").splitlines():
            if line.startswith("status="):
                parsed_status = line.split("=", 1)[1].strip().lower()
                break
    if evaluation_contract_error is not None:
        summary = {
            "status": parsed_status or "retryable",
            "standard": False,
            "total_oracle_evaluations": 0,
            "val_score": None,
            "tasks": [],
            "wall_seconds": None,
        }
    raw_sha = artifact.name
    full_sha = resolve_git_sha(paths.repo, raw_sha) or raw_sha
    commit = commit_metadata(paths.repo, full_sha)
    selection = selection or {}
    operator = str(selection.get("operator") or commit.get("operator") or "unknown").strip()
    selected_parent = selection.get("selected_parent") or commit.get("parent")
    research_parent = (
        selection.get("research_parent")
        or selected_parent
        or commit.get("parent")
    )
    pair = str(selection.get("pair") or commit.get("pair") or "")
    tags = copy.deepcopy(selection.get("method_tags") or {})
    raw_change_tags = commit.get("change_tags")
    if raw_change_tags:
        try:
            parsed_change_tags = json.loads(str(raw_change_tags))
        except json.JSONDecodeError:
            parsed_change_tags = [
                item.strip()
                for item in str(raw_change_tags).split(",")
                if item.strip()
            ]
        if isinstance(parsed_change_tags, (list, str)):
            tags["change_tags"] = parsed_change_tags
    parent_card = matching_card(cards, str(research_parent or ""))
    method_references = copy.deepcopy(
        selection.get("method_references") or []
    )
    if not method_references and parent_card is not None:
        method_references = copy.deepcopy(
            parent_card.get("method_references") or []
        )
    # An improve node inherits its parent's references, then appends whatever
    # its bound intent cited for a mechanism borrowed from another method.
    borrowed = ((selection.get("intent") or {}).get("method_references")) or []
    seen_references = {
        (item.get("kind"), item.get("url")) for item in method_references
    }
    for reference in borrowed:
        key = (reference.get("kind"), reference.get("url"))
        if key not in seen_references:
            seen_references.add(key)
            method_references.append(copy.deepcopy(reference))
    metrics = extract_metrics(summary, parent_card)
    metrics["method_novelty"] = method_novelty(
        pair, tags, str(research_parent or "") or None, cards, config
    )
    allocation = read_json(artifact / "resource_allocation.json", {})
    usage = read_json(artifact / "resource_usage.json", {})
    if not isinstance(allocation, dict):
        allocation = {}
    if not isinstance(usage, dict):
        usage = {}
    device = str(
        selection.get("device")
        or commit.get("device")
        or allocation.get("device")
        or usage.get("device")
        or ""
    )
    execution_audit = read_json(artifact / "candidate_execution.json", {})
    trusted_execution = (
        isinstance(execution_audit, dict)
        and execution_audit.get("formal") is True
        and isinstance(execution_audit.get("candidate_identity"), dict)
    )
    fingerprint = candidate_fingerprint(
        paths.repo, full_sha, artifact, device or None
    )
    evaluation_status = str(
        parsed_status or summary.get("status") or "unknown"
    ).lower()
    if evaluation_status not in TERMINAL_EVALUATION_STATES:
        evaluation_status = "buggy" if evaluation_status in {"crash", "failure"} else evaluation_status
    card = {
        "schema_version": SCHEMA_VERSION,
        "node_sha": full_sha,
        "artifact_sha": raw_sha,
        "lifecycle_status": "finalized",
        "evaluation_status": evaluation_status,
        "standard": summary.get("standard") is True,
        "total_oracle_evaluations": int(
            summary.get("total_oracle_evaluations", 0)
        ),
        "operator": operator,
        "edge_type": str(
            selection.get("edge_type") or edge_type_for_operator(operator)
        ),
        "research_parent": research_parent,
        "target_sha": selection.get("target_sha"),
        "pair": pair,
        "method_tags": tags,
        "method_references": method_references,
        "hypothesis": str(commit.get("hypothesis") or ""),
        "finding": str(commit.get("finding") or ""),
        "selection": {
            "policy_version": selection.get("policy_version"),
            "policy_revision": selection.get("policy_revision"),
            "policy_snapshot_hash": selection.get("policy_snapshot_hash"),
            "ticket_id": selection.get("ticket_id"),
            "round": selection.get("round"),
            "super_cycle": selection.get("super_cycle"),
            "phase": selection.get("phase"),
            "ticket_role": selection.get("role"),
            "shortlist": selection.get("shortlist", []),
            "selected_parent": selected_parent,
            "reason": selection.get("selection_reason"),
            "evidence": selection.get("selection_evidence", {}),
            "human_feedback_ids": selection.get("human_feedback_ids", []),
            "human_intervention_ids": selection.get(
                "human_intervention_ids", []
            ),
            "focus_id": selection.get("focus_id"),
            "focus_anchor_node": selection.get("focus_anchor_node"),
            "intent": copy.deepcopy(selection.get("intent")),
        },
        "metrics": metrics,
        "resource_audit": {
            "device": device or None,
            "allocation": allocation,
            "usage": usage,
            "compliance_only": True,
        },
        "validation": {
            "candidate_fingerprint": fingerprint,
            "evaluation_contract_valid": evaluation_contract_error is None,
            "evaluation_contract_error": evaluation_contract_error,
            "trusted_execution": trusted_execution,
            "replica_index": 1,
            "successful_replica_count": 1 if evaluation_status == "ok" else 0,
            "val_score_std": 0.0,
            "sample_efficiency_auc_std": 0.0,
        },
        "finalized_at": utc_now(),
    }
    return card


def refresh_validation_metadata(
    paths: PolicyPaths, cards: dict[str, dict[str, Any]]
) -> None:
    groups: dict[str, list[dict[str, Any]]] = {}
    for card in cards.values():
        fingerprint = ((card.get("validation") or {}).get("candidate_fingerprint"))
        if fingerprint:
            groups.setdefault(str(fingerprint), []).append(card)
    for group in groups.values():
        successful = [
            card
            for card in group
            if card.get("evaluation_status") == "ok"
            and card.get("standard") is True
            and (card.get("validation") or {}).get("trusted_execution") is not False
            and (card.get("validation") or {}).get("evaluation_contract_valid") is not False
            and finite_float((card.get("metrics") or {}).get("val_score")) is not None
            and finite_float(
                (card.get("metrics") or {}).get("sample_efficiency_auc")
            )
            is not None
        ]
        successful.sort(key=lambda card: str(card.get("node_sha")))
        scores = [
            float((card["metrics"])["val_score"]) for card in successful
        ]
        aucs = [
            float((card["metrics"])["sample_efficiency_auc"])
            for card in successful
        ]
        score_std = statistics.pstdev(scores) if len(scores) > 1 else 0.0
        auc_std = statistics.pstdev(aucs) if len(aucs) > 1 else 0.0
        indices = {
            str(card.get("node_sha")): index + 1
            for index, card in enumerate(successful)
        }
        for card in group:
            validation = card.setdefault("validation", {})
            validation["successful_replica_count"] = len(successful)
            validation["replica_index"] = indices.get(
                str(card.get("node_sha")), 0
            )
            validation["val_score_std"] = score_std
            validation["sample_efficiency_auc_std"] = auc_std
            artifact = matching_artifact(paths, str(card.get("node_sha")))
            if artifact is not None:
                atomic_write_json(artifact / "node.json", card)


def eligible_card(card: dict[str, Any]) -> bool:
    metrics = card.get("metrics") or {}
    validation = card.get("validation") or {}
    status = str(card.get("evaluation_status", "")).lower()
    return (
        card.get("lifecycle_status") == "finalized"
        and status == "ok"
        and status not in FORBIDDEN_PARENT_STATES
        and card.get("standard") is True
        and int(card.get("total_oracle_evaluations", 0)) == 1500
        and finite_float(metrics.get("val_score")) is not None
        and finite_float(metrics.get("sample_efficiency_auc")) is not None
        and bool(validation.get("candidate_fingerprint"))
        and validation.get("evaluation_contract_valid") is not False
        and validation.get("trusted_execution") is not False
    )


def lineage_root(
    card: dict[str, Any], cards: dict[str, dict[str, Any]]
) -> str:
    current = card
    seen: set[str] = set()
    while True:
        sha = str(current.get("node_sha", ""))
        if not sha or sha in seen:
            return sha
        seen.add(sha)
        parent = matching_card(cards, str(current.get("research_parent") or ""))
        if parent is None:
            return sha
        current = parent


def build_variants(
    cards: dict[str, dict[str, Any]],
    feedback: Sequence[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    blocked_nodes: set[str] = set()
    blocked_fingerprints: set[str] = set()
    blocked_lineages: set[str] = set()
    for item in feedback or []:
        action = item.get("action")
        target = str(item.get("target", ""))
        if action == "block_node":
            blocked_nodes.add(target)
        elif action == "block_fingerprint":
            blocked_fingerprints.add(target)
        elif action == "block_lineage":
            blocked_lineages.add(target)
    groups: dict[str, list[dict[str, Any]]] = {}
    for card in cards.values():
        if not eligible_card(card):
            continue
        sha = str(card.get("node_sha"))
        fingerprint = str(
            ((card.get("validation") or {}).get("candidate_fingerprint")) or ""
        )
        root = lineage_root(card, cards)
        if (
            any(sha.startswith(item) or item.startswith(sha) for item in blocked_nodes)
            or fingerprint in blocked_fingerprints
            or root in blocked_lineages
        ):
            continue
        groups.setdefault(fingerprint, []).append(card)
    variants: list[dict[str, Any]] = []
    for fingerprint, group in groups.items():
        group.sort(
            key=lambda card: (
                card.get("operator") == "retry",
                str(card.get("node_sha")),
            )
        )
        representative = group[0]
        scores = [
            float(card["metrics"]["val_score"])
            for card in group
            if finite_float((card.get("metrics") or {}).get("val_score")) is not None
        ]
        aucs = [
            float(card["metrics"]["sample_efficiency_auc"])
            for card in group
            if finite_float(
                (card.get("metrics") or {}).get("sample_efficiency_auc")
            )
            is not None
        ]
        variants.append(
            {
                "fingerprint": fingerprint,
                "representative_sha": str(representative.get("node_sha")),
                "node_shas": [str(card.get("node_sha")) for card in group],
                "val_score": statistics.median(scores),
                "sample_efficiency_auc": statistics.median(aucs),
                "validation_count": len(group),
                "val_score_std": (
                    statistics.pstdev(scores) if len(scores) > 1 else 0.0
                ),
                "sample_efficiency_auc_std": (
                    statistics.pstdev(aucs) if len(aucs) > 1 else 0.0
                ),
                "pair": str(representative.get("pair") or ""),
                "method_tags": representative.get("method_tags") or {},
                "lineage_root": lineage_root(representative, cards),
                "representative": representative,
            }
        )
    return variants


def epsilon_dominates(
    left: dict[str, Any], right: dict[str, Any], epsilon: float
) -> bool:
    left_values = (
        float(left["val_score"]),
        float(left["sample_efficiency_auc"]),
    )
    right_values = (
        float(right["val_score"]),
        float(right["sample_efficiency_auc"]),
    )
    no_worse = all(
        left_value >= right_value - epsilon
        for left_value, right_value in zip(left_values, right_values)
    )
    strictly_better = any(
        left_value > right_value + epsilon
        for left_value, right_value in zip(left_values, right_values)
    )
    return no_worse and strictly_better


def nondominated_fronts(
    variants: Sequence[dict[str, Any]], epsilon: float
) -> list[list[dict[str, Any]]]:
    remaining = list(variants)
    fronts: list[list[dict[str, Any]]] = []
    while remaining:
        front = [
            candidate
            for candidate in remaining
            if not any(
                epsilon_dominates(other, candidate, epsilon)
                for other in remaining
                if other is not candidate
            )
        ]
        if not front:
            # Defensive fallback for malformed metrics.
            front = [min(remaining, key=lambda item: item["representative_sha"])]
        fronts.append(front)
        front_ids = {id(item) for item in front}
        remaining = [item for item in remaining if id(item) not in front_ids]
    return fronts


def hypervolume_2d(points: Sequence[tuple[float, float]]) -> float:
    area = 0.0
    best_y = 0.0
    for x_value, y_value in sorted(points, reverse=True):
        x_value = max(0.0, x_value)
        y_value = max(0.0, y_value)
        if y_value > best_y:
            area += x_value * (y_value - best_y)
            best_y = y_value
    return area


def hypervolume_contributions(front: Sequence[dict[str, Any]]) -> dict[str, float]:
    points = [
        (float(item["val_score"]), float(item["sample_efficiency_auc"]))
        for item in front
    ]
    total = hypervolume_2d(points)
    contributions: dict[str, float] = {}
    for index, item in enumerate(front):
        without = points[:index] + points[index + 1 :]
        contributions[item["fingerprint"]] = max(
            0.0, total - hypervolume_2d(without)
        )
    return contributions


def crowding_distances(front: Sequence[dict[str, Any]]) -> dict[str, float]:
    distances = {item["fingerprint"]: 0.0 for item in front}
    if len(front) <= 2:
        return {key: math.inf for key in distances}
    for objective in ("val_score", "sample_efficiency_auc"):
        ordered = sorted(front, key=lambda item: float(item[objective]))
        distances[ordered[0]["fingerprint"]] = math.inf
        distances[ordered[-1]["fingerprint"]] = math.inf
        low = float(ordered[0][objective])
        high = float(ordered[-1][objective])
        span = high - low
        if span <= 0:
            continue
        for index in range(1, len(ordered) - 1):
            key = ordered[index]["fingerprint"]
            if math.isinf(distances[key]):
                continue
            previous_value = float(ordered[index - 1][objective])
            next_value = float(ordered[index + 1][objective])
            distances[key] += (next_value - previous_value) / span
    return distances


def rank_variants(
    variants: Sequence[dict[str, Any]], epsilon: float
) -> list[dict[str, Any]]:
    ranked: list[dict[str, Any]] = []
    for rank, front in enumerate(nondominated_fronts(variants, epsilon), start=1):
        contributions = hypervolume_contributions(front)
        crowding = crowding_distances(front)
        for variant in front:
            row = copy.deepcopy(variant)
            row["pareto_front"] = rank
            row["hypervolume_contribution"] = contributions[variant["fingerprint"]]
            row["crowding_distance"] = crowding[variant["fingerprint"]]
            ranked.append(row)
    ranked.sort(
        key=lambda item: (
            int(item["pareto_front"]),
            -float(item["hypervolume_contribution"]),
            -float(item["crowding_distance"]),
            -int(item["validation_count"]),
            float(item["val_score_std"]),
            str(item["representative_sha"]),
        )
    )
    return ranked


def active_feedback(paths: PolicyPaths, regular_round: int) -> list[dict[str, Any]]:
    """Purpose: Read policy feedback frozen into one round snapshot.

    Input:
        paths: Campaign snapshot paths.
        regular_round: Round number whose feedback is requested.
    Output:
        Deep-copied structured feedback, or an empty list before round one.
    """
    snapshot = read_json(
        paths.round_snapshots / f"round-{regular_round:04d}.json", {}
    )
    if snapshot == {}:
        return []
    if not isinstance(snapshot, dict):
        raise PolicyError("round snapshot must be an object")
    if snapshot.get("schema_version") != SCHEMA_VERSION:
        raise PolicyError(f"round snapshot requires schema_version={SCHEMA_VERSION}")
    if snapshot.get("policy_version") != POLICY_VERSION:
        raise PolicyError(f"round snapshot requires policy_version={POLICY_VERSION}")
    feedback = snapshot.get("feedback", [])
    if not isinstance(feedback, list):
        raise PolicyError("round snapshot feedback must be an array")
    return copy.deepcopy(feedback)


def selected_parent_variants(
    state: dict[str, Any], variants: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    active_phase = state.get("active_phase_id")
    for ticket in state.get("tickets", {}).values():
        if ticket.get("phase_id") != active_phase:
            continue
        decision = ticket.get("decision") or {}
        fingerprint = decision.get("selected_fingerprint")
        for variant in variants:
            if variant["fingerprint"] == fingerprint:
                selected.append(variant)
                break
    return selected


def compact_variant(variant: dict[str, Any], reason: str | None = None) -> dict[str, Any]:
    payload = {
        "node_sha": variant["representative_sha"],
        "fingerprint": variant["fingerprint"],
        "val_score": variant["val_score"],
        "sample_efficiency_auc": variant["sample_efficiency_auc"],
        "validation_count": variant["validation_count"],
        "val_score_std": variant["val_score_std"],
        "pair": variant.get("pair"),
        "lineage_root": variant.get("lineage_root"),
    }
    if "pareto_front" in variant:
        payload["pareto_front"] = variant["pareto_front"]
    for key in (
        "weighted_quality",
        "historical_load",
        "provisional_active_round_reservations",
        "effective_lineage_load",
        "lineage_best_val_score",
        "maximum_eligible_lineage_load",
        "balance_bonus",
        "compensation_score",
    ):
        if key in variant:
            payload[key] = variant[key]
    if reason:
        payload["reason"] = reason
    return payload


def weighted_quality(
    variant: dict[str, Any], config: dict[str, Any]
) -> float:
    """Calculate the shared final-quality/AUC score without normalization."""
    weights = config.get(
        "weighted_quality_weights", DEFAULT_WEIGHTED_QUALITY_WEIGHTS
    )
    return (
        float(weights["val_score"]) * float(variant["val_score"])
        + float(weights["sample_efficiency_auc"])
        * float(variant["sample_efficiency_auc"])
    )


def rank_weighted_quality(
    variants: Sequence[dict[str, Any]], config: dict[str, Any]
) -> list[dict[str, Any]]:
    """Rank variants by the deterministic weighted-quality rule."""
    ranked: list[dict[str, Any]] = []
    for variant in variants:
        row = copy.deepcopy(variant)
        row["weighted_quality"] = weighted_quality(row, config)
        ranked.append(row)
    ranked.sort(
        key=lambda item: (
            -float(item["weighted_quality"]),
            -float(item["val_score"]),
            -float(item["sample_efficiency_auc"]),
            str(item["representative_sha"]),
        )
    )
    return ranked


def weighted_quality_evidence(
    variant: dict[str, Any], config: dict[str, Any]
) -> dict[str, Any]:
    weights = config.get(
        "weighted_quality_weights", DEFAULT_WEIGHTED_QUALITY_WEIGHTS
    )
    return {
        "selector": "weighted_quality",
        "val_score": float(variant["val_score"]),
        "sample_efficiency_auc": float(variant["sample_efficiency_auc"]),
        "weighted_quality_weights": {
            "val_score": float(weights["val_score"]),
            "sample_efficiency_auc": float(weights["sample_efficiency_auc"]),
        },
        "weighted_quality": weighted_quality(variant, config),
        "selected_fingerprint": variant["fingerprint"],
        "selected_lineage_root": variant["lineage_root"],
    }


def choose_pareto_parent(
    variants: Sequence[dict[str, Any]],
    config: dict[str, Any],
    state: dict[str, Any],
    feedback: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Select the highest weighted-quality composite from the configured weights."""
    del state, feedback
    ranked = rank_weighted_quality(variants, config)
    shortlist = ranked[: int(config["shortlist_size"])]
    return shortlist, shortlist[0] if shortlist else None


def selected_variant_for_role(
    state: dict[str, Any],
    variants: Sequence[dict[str, Any]],
    role: str,
) -> dict[str, Any] | None:
    """Resolve a prior active-round role reservation to its Candidate variant."""
    active_phase = state.get("active_phase_id")
    tickets = sorted(
        state.get("tickets", {}).values(),
        key=lambda ticket: (int(ticket.get("order", 0)), str(ticket.get("ticket_id", ""))),
    )
    for ticket in tickets:
        if ticket.get("phase_id") != active_phase or ticket.get("role") != role:
            continue
        decision = ticket.get("decision") or {}
        fingerprint = str(decision.get("selected_fingerprint") or "")
        selected_parent = str(decision.get("selected_parent") or "")
        for variant in variants:
            if fingerprint and variant["fingerprint"] == fingerprint:
                return variant
            if selected_parent and any(
                shas_match(selected_parent, str(sha))
                for sha in variant.get("node_shas", [])
            ):
                return variant
    return None


def choose_val_score_parent(
    variants: Sequence[dict[str, Any]],
    config: dict[str, Any],
    state: dict[str, Any],
    feedback: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Select final score outside the current round's Pareto lineage if possible."""
    del feedback
    pareto_variant = selected_variant_for_role(state, variants, "pareto")
    excluded_lineage = (
        str(pareto_variant["lineage_root"]) if pareto_variant is not None else None
    )
    outside = (
        [
            variant
            for variant in variants
            if str(variant["lineage_root"]) != excluded_lineage
        ]
        if excluded_lineage is not None
        else []
    )
    cross_lineage_fallback_required = not outside
    candidates = outside or list(variants)
    used_fingerprints = {
        item["fingerprint"] for item in selected_parent_variants(state, variants)
    }
    unused = [
        item for item in candidates if item["fingerprint"] not in used_fingerprints
    ]
    ranked = [copy.deepcopy(item) for item in (unused or candidates)]
    ranked.sort(
        key=lambda item: (
            -float(item["val_score"]),
            -float(item["sample_efficiency_auc"]),
            str(item["representative_sha"]),
        )
    )
    for item in ranked:
        item["pareto_excluded_lineage"] = excluded_lineage
        item["cross_lineage_fallback_required"] = cross_lineage_fallback_required
    shortlist = ranked[: int(config["shortlist_size"])]
    return shortlist, shortlist[0] if shortlist else None


def historical_lineage_loads(
    cards: dict[str, dict[str, Any]],
) -> dict[str, int]:
    """Count finalized research-parent expansion children by earliest root."""
    loads: Counter[str] = Counter()
    for card in sorted(cards.values(), key=lambda item: str(item.get("node_sha", ""))):
        if (
            card.get("lifecycle_status") != "finalized"
            or card.get("edge_type") != "research_parent"
            or not str(card.get("research_parent") or "")
        ):
            continue
        root = lineage_root(card, cards)
        if root:
            loads[root] += 1
    return dict(loads)


def provisional_lineage_reservations(
    state: dict[str, Any], cards: dict[str, dict[str, Any]]
) -> dict[str, int]:
    """Count active-round parent reservations not yet present as finalized children."""
    reservations: Counter[str] = Counter()
    active_phase = state.get("active_phase_id")
    tickets = sorted(
        state.get("tickets", {}).values(),
        key=lambda ticket: (int(ticket.get("order", 0)), str(ticket.get("ticket_id", ""))),
    )
    for ticket in tickets:
        if ticket.get("phase_id") != active_phase:
            continue
        decision = ticket.get("decision") or {}
        if decision.get("edge_type") != "research_parent":
            continue
        selected_parent = str(decision.get("selected_parent") or "")
        if not selected_parent:
            continue
        completed_node = str(
            ticket.get("completed_node") or decision.get("completed_node") or ""
        )
        completed_card = matching_card(cards, completed_node)
        if (
            completed_card is not None
            and completed_card.get("lifecycle_status") == "finalized"
            and completed_card.get("edge_type") == "research_parent"
        ):
            continue
        parent_card = matching_card(cards, selected_parent)
        if parent_card is None:
            continue
        root = lineage_root(parent_card, cards)
        if root:
            reservations[root] += 1
    return dict(reservations)


def choose_lineage_compensation_parent(
    variants: Sequence[dict[str, Any]],
    cards: dict[str, dict[str, Any]],
    config: dict[str, Any],
    state: dict[str, Any],
) -> tuple[list[dict[str, Any]], dict[str, Any] | None]:
    """Allocate one expansion using fixed quality-gated lineage compensation."""
    threshold = float(config["lineage_min_val_score"])
    weights = config["lineage_compensation_weights"]
    by_lineage: dict[str, list[dict[str, Any]]] = {}
    for variant in variants:
        by_lineage.setdefault(str(variant["lineage_root"]), []).append(variant)
    lineage_best = {
        root: max(float(item["val_score"]) for item in members)
        for root, members in by_lineage.items()
    }
    eligible_roots = sorted(
        root for root, best in lineage_best.items() if best > threshold
    )
    if not eligible_roots:
        return [], None

    historical = historical_lineage_loads(cards)
    provisional = provisional_lineage_reservations(state, cards)
    effective = {
        root: int(historical.get(root, 0)) + int(provisional.get(root, 0))
        for root in eligible_roots
    }
    maximum_load = max(effective.values())
    lineage_rows: list[dict[str, Any]] = []
    for root in eligible_roots:
        load = effective[root]
        balance_bonus = 1.0 - load / (1.0 + maximum_load)
        best = lineage_best[root]
        score = (
            float(weights["balance"]) * balance_bonus
            + float(weights["val_score"]) * best
        )
        lineage_rows.append(
            {
                "lineage_root": root,
                "historical_load": int(historical.get(root, 0)),
                "provisional_active_round_reservations": int(
                    provisional.get(root, 0)
                ),
                "effective_lineage_load": load,
                "lineage_best_val_score": best,
                "maximum_eligible_lineage_load": maximum_load,
                "balance_bonus": balance_bonus,
                "compensation_score": score,
            }
        )
    lineage_rows.sort(
        key=lambda item: (
            -float(item["compensation_score"]),
            -float(item["lineage_best_val_score"]),
            int(item["effective_lineage_load"]),
            str(item["lineage_root"]),
        )
    )
    chosen_lineage = lineage_rows[0]
    candidates = by_lineage[str(chosen_lineage["lineage_root"])]
    used_fingerprints = {
        item["fingerprint"] for item in selected_parent_variants(state, variants)
    }
    unused = [
        item for item in candidates if item["fingerprint"] not in used_fingerprints
    ]
    ranked = [copy.deepcopy(item) for item in (unused or candidates)]
    ranked.sort(
        key=lambda item: (
            -float(item["val_score"]),
            -float(item["sample_efficiency_auc"]),
            str(item["representative_sha"]),
        )
    )
    for item in ranked:
        item.update(chosen_lineage)
        item["lineage_compensation_weights"] = {
            "balance": float(weights["balance"]),
            "val_score": float(weights["val_score"]),
        }
    shortlist = ranked[: int(config["shortlist_size"])]
    return shortlist, shortlist[0] if shortlist else None


def lineage_compensation_evidence(
    variant: dict[str, Any], config: dict[str, Any]
) -> dict[str, Any]:
    return {
        "selector": "lineage_compensation",
        "selected_lineage_root": variant["lineage_root"],
        "historical_load": int(variant["historical_load"]),
        "provisional_active_round_reservations": int(
            variant["provisional_active_round_reservations"]
        ),
        "effective_lineage_load": int(variant["effective_lineage_load"]),
        "lineage_best_val_score": float(variant["lineage_best_val_score"]),
        "maximum_eligible_lineage_load": int(
            variant["maximum_eligible_lineage_load"]
        ),
        "balance_bonus": float(variant["balance_bonus"]),
        "lineage_compensation_weights": {
            "balance": float(config["lineage_compensation_weights"]["balance"]),
            "val_score": float(config["lineage_compensation_weights"]["val_score"]),
        },
        "lineage_min_val_score": float(config["lineage_min_val_score"]),
        "compensation_score": float(variant["compensation_score"]),
        "selected_fingerprint": variant["fingerprint"],
        "selected_candidate_sha": variant["representative_sha"],
    }


def focus_directive(
    ticket: Mapping[str, Any], config: Mapping[str, Any]
) -> dict[str, Any] | None:
    """Purpose: Deliver a ticket's human focus to the agent that must obey it.

    The brief used to live only in the intervention ledger, so every focus
    reached its agent through an unaudited manual copy. Carrying it on the
    decision makes the instruction, its precedence, and its scope reviewable.

    Input:
        ticket: Reserved Campaign ticket, focus-bound or autonomous.
        config: Normalized Campaign policy configuration.
    Output:
        Focus directive for a focus ticket, or ``None`` for autonomous tickets.
    """
    focus = ticket.get("focus") or {}
    focus_id = str(ticket.get("focus_id") or focus.get("focus_id") or "")
    if not focus_id:
        return None
    precedence = bool(
        config.get("human_focus_precedence", DEFAULT_HUMAN_FOCUS_PRECEDENCE)
    )
    return {
        "focus_id": focus_id,
        "anchor_node": focus.get("anchor_node"),
        "research_brief": str(focus.get("research_brief") or ""),
        "hypothesis_scope": focus.get("hypothesis_scope"),
        "method_selector": copy.deepcopy(focus.get("method_selector") or {}),
        "source_intervention_id": focus.get("source_intervention_id"),
        "precedence": precedence,
        "objective": OBJECTIVE_METRIC,
        "precedence_note": (
            "This human focus outranks the autonomous profile for this ticket. "
            f"Follow its research brief and scope; {OBJECTIVE_METRIC} remains the "
            "sole optimization objective and the focus may not redefine it."
            if precedence
            else "This focus is advisory; the autonomous profile takes precedence."
        ),
    }


def make_draft_decision(
    ticket: dict[str, Any],
    state: dict[str, Any],
    config: dict[str, Any],
    cards: dict[str, dict[str, Any]],
    reason: str,
) -> dict[str, Any]:
    """Purpose: Reserve a root idea constrained by current campaign methods.

    Input:
        ticket: Pending regular-round ticket.
        state: Current Campaign state.
        config: Effective policy configuration.
        cards: Existing node cards keyed by SHA.
        reason: Human-readable selection rationale.
    Output:
        Unbound draft decision for the idea-selection step.
    """
    pairs = sorted(
        {
            str(card.get("pair"))
            for card in cards.values()
            if str(card.get("pair") or "").strip()
        }
    )
    decision = {
        "schema_version": SCHEMA_VERSION,
        "policy_version": ticket.get("policy_version") or config["policy_version"],
        "policy_revision": ticket.get("policy_revision"),
        "policy_snapshot_hash": ticket.get("policy_snapshot_hash"),
        "run_tag": state["run_tag"],
        "ticket_id": ticket["ticket_id"],
        "role": ticket["role"],
        "phase": ticket["phase"],
        "round": ticket.get("round"),
        "super_cycle": ticket.get("super_cycle"),
        "operator": "draft",
        "edge_type": "research_root",
        "research_parent": None,
        "selected_parent": None,
        "selected_fingerprint": None,
        "shortlist": [],
        "selection_reason": reason,
        "requires_idea": True,
        "idea_bound": False,
        "pair": None,
        "method_tags": {},
        "idea_constraints": {
            "existing_pairs": pairs,
            "required_candidate_count": 3,
        },
        "human_feedback_ids": [],
        "human_intervention_ids": list(ticket.get("human_intervention_ids", [])),
        "focus_id": ticket.get("focus_id"),
        "focus_directive": focus_directive(ticket, config),
        "focus_method_selector": copy.deepcopy(
            ((ticket.get("focus") or {}).get("method_selector") or {})
        ),
        "requires_intent": True,
        "intent_bound": False,
        "reserved_at": utc_now(),
    }
    focus = ticket.get("focus") or {}
    if focus:
        selector = normalize_method_selector(focus.get("method_selector"))
        decision["idea_constraints"].update(
            {
                "focus_id": focus.get("focus_id"),
                "required_method_selector": selector,
                "allow_existing_pair": True,
                "candidate_distinction": "hypothesis_and_change_tags",
            }
        )
        fixed_pair = selector_pair_text(selector)
        if fixed_pair:
            decision["pair"] = fixed_pair
            decision["method_tags"] = merge_selector_tags({}, selector)
    return decision


def decision_from_variant(
    ticket: dict[str, Any],
    state: dict[str, Any],
    config: dict[str, Any],
    variant: dict[str, Any],
    shortlist: Sequence[dict[str, Any]],
    *,
    operator: str,
    edge_type: str,
    reason: str,
    human_feedback_ids: Sequence[str] = (),
    selection_evidence: dict[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "policy_version": ticket.get("policy_version") or config["policy_version"],
        "policy_revision": ticket.get("policy_revision"),
        "policy_snapshot_hash": ticket.get("policy_snapshot_hash"),
        "run_tag": state["run_tag"],
        "ticket_id": ticket["ticket_id"],
        "role": ticket["role"],
        "phase": ticket["phase"],
        "round": ticket.get("round"),
        "super_cycle": ticket.get("super_cycle"),
        "operator": operator,
        "edge_type": edge_type,
        "research_parent": variant["representative_sha"],
        "selected_parent": variant["representative_sha"],
        "selected_fingerprint": variant["fingerprint"],
        "shortlist": [compact_variant(item) for item in shortlist],
        "selection_reason": reason,
        "selection_evidence": copy.deepcopy(selection_evidence or {}),
        "requires_idea": False,
        "idea_bound": True,
        "pair": variant.get("pair"),
        "method_tags": variant.get("method_tags", {}),
        "human_feedback_ids": list(human_feedback_ids),
        "human_intervention_ids": list(ticket.get("human_intervention_ids", [])),
        "focus_id": ticket.get("focus_id"),
        "focus_directive": focus_directive(ticket, config),
        "focus_method_selector": copy.deepcopy(
            ((ticket.get("focus") or {}).get("method_selector") or {})
        ),
        "requires_intent": True,
        "intent_bound": False,
        "reserved_at": utc_now(),
    }


def card_variant(
    card: dict[str, Any], cards: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    validation = card.get("validation") or {}
    metrics = card.get("metrics") or {}
    return {
        "fingerprint": str(validation.get("candidate_fingerprint") or ""),
        "representative_sha": str(card.get("node_sha") or ""),
        "node_shas": [str(card.get("node_sha") or "")],
        "val_score": float(finite_float(metrics.get("val_score")) or 0.0),
        "sample_efficiency_auc": float(
            finite_float(metrics.get("sample_efficiency_auc")) or 0.0
        ),
        "validation_count": int(validation.get("successful_replica_count", 1)),
        "val_score_std": float(validation.get("val_score_std", 0.0)),
        "sample_efficiency_auc_std": float(
            validation.get("sample_efficiency_auc_std", 0.0)
        ),
        "pair": str(card.get("pair") or ""),
        "method_tags": copy.deepcopy(card.get("method_tags") or {}),
        "lineage_root": lineage_root(card, cards),
        "representative": card,
    }


def is_descendant_of(
    node_sha: str, anchor_sha: str, cards: dict[str, dict[str, Any]]
) -> bool:
    current = matching_card(cards, node_sha)
    seen: set[str] = set()
    while current is not None:
        sha = str(current.get("node_sha") or "")
        if shas_match(sha, anchor_sha):
            return True
        if not sha or sha in seen:
            return False
        seen.add(sha)
        current = matching_card(cards, str(current.get("research_parent") or ""))
    return False


def focus_decision(
    ticket: dict[str, Any],
    paths: PolicyPaths,
    config: dict[str, Any],
    state: dict[str, Any],
    cards: dict[str, dict[str, Any]],
    variants: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    focus = ticket.get("focus") or {}
    focus_id = str(focus.get("focus_id") or "")
    if not focus_id:
        raise PolicyError("focus ticket is missing focus_id")
    selector = normalize_method_selector(focus.get("method_selector"))
    registry = load_method_aliases(paths)
    runtime = state.setdefault("focus_runtime", {}).setdefault(
        focus_id, {"status": "active"}
    )
    anchor_ref = str(runtime.get("anchor_node") or focus.get("anchor_node") or "")
    anchor_card = matching_card(cards, anchor_ref) if anchor_ref else None
    if anchor_ref and (anchor_card is None or not eligible_card(anchor_card)):
        runtime["status"] = "blocked"
        runtime["reason"] = "focus anchor is missing or ineligible"
        fallback_ticket = copy.deepcopy(ticket)
        fallback_ticket["focus"] = None
        fallback_ticket["focus_id"] = None
        fallback_ticket["human_intervention_ids"] = []
        decision = make_draft_decision(
            fallback_ticket,
            state,
            config,
            cards,
            "focus is blocked; explicit autonomous fallback for this round",
        )
        decision["role"] = "focus_blocked_fallback"
        decision["focus_blocked"] = True
        decision["blocked_focus_id"] = focus_id
        return decision

    if anchor_card is None:
        matching = [
            variant
            for variant in variants
            if selector_matches(
                variant.get("pair"), variant.get("method_tags"), selector, registry
            )
        ]
        ranked_matching = rank_variants(matching, float(config["pareto_epsilon"]))
        if ranked_matching:
            anchor_card = matching_card(
                cards, str(ranked_matching[0]["representative_sha"])
            )
            anchor_ref = str(anchor_card.get("node_sha") if anchor_card else "")
            runtime.update({"anchor_node": anchor_ref, "status": "active"})
        else:
            return make_draft_decision(
                ticket,
                state,
                config,
                cards,
                "method-only focus has no matching eligible parent; draft a root "
                "inside the required method selector",
            )

    assert anchor_card is not None
    anchor_sha = str(anchor_card.get("node_sha"))
    runtime.update({"anchor_node": anchor_sha, "status": "active"})
    focus_variants = [
        variant
        for variant in variants
        if any(is_descendant_of(sha, anchor_sha, cards) for sha in variant["node_shas"])
        and selector_matches(
            variant.get("pair"), variant.get("method_tags"), selector, registry
        )
    ]
    ranked = rank_weighted_quality(focus_variants, config)
    if ranked:
        selected = ranked[0]
        operator = "improve"
        reason = f"focus {focus_id} improves its highest weighted-quality target"
        evidence = weighted_quality_evidence(selected, config)
        evidence.update(
            {
                "focus_id": focus_id,
                "focus_anchor_node": anchor_sha,
                "focus_method_selector": copy.deepcopy(selector),
                "selected_target": selected["representative_sha"],
                "resulting_operator": operator,
                "resulting_reason": reason,
            }
        )
        decision = decision_from_variant(
            ticket,
            state,
            config,
            selected,
            ranked[: int(config["shortlist_size"])],
            operator=operator,
            edge_type="research_parent",
            reason=reason,
            selection_evidence=evidence,
        )
    else:
        # A node+method focus starts by applying the hard method selector to its anchor.
        selected = card_variant(anchor_card, cards)
        reason = f"focus {focus_id} applies its required method selector to the anchor"
        evidence = weighted_quality_evidence(selected, config)
        evidence.update(
            {
                "focus_id": focus_id,
                "focus_anchor_node": anchor_sha,
                "focus_method_selector": copy.deepcopy(selector),
                "selected_target": selected["representative_sha"],
                "resulting_operator": "improve",
                "resulting_reason": reason,
            }
        )
        decision = decision_from_variant(
            ticket,
            state,
            config,
            selected,
            [selected],
            operator="improve",
            edge_type="research_parent",
            reason=reason,
            selection_evidence=evidence,
        )
    fixed_pair = selector_pair_text(selector)
    if fixed_pair:
        decision["pair"] = fixed_pair
    decision["method_tags"] = merge_selector_tags(
        decision.get("method_tags", {}), selector
    )
    decision["focus_anchor_node"] = anchor_sha
    decision["focus_method_selector"] = selector
    return decision


def choose_decision(
    ticket: dict[str, Any],
    paths: PolicyPaths,
    config: dict[str, Any],
    state: dict[str, Any],
) -> dict[str, Any]:
    """Purpose: Select one regular-round or recovery action deterministically.

    Input:
        ticket: Pending ticket whose role controls the selection strategy.
        paths: Campaign policy and artifact paths.
        config: Effective policy configuration.
        state: Current Campaign state and round reservations.
    Output:
        Draft, improve, validate, retry, or debug decision for the ticket.
    """
    cards = load_cards(paths)
    feedback = active_feedback(paths, int(state.get("regular_round", 0)))
    variants = build_variants(cards, feedback)
    role = ticket["role"]
    if role == "recovery":
        target = matching_card(cards, str(ticket.get("target_sha") or ""))
        if target is None:
            raise PolicyError("recovery target node card is missing")
        target_variant = {
            "fingerprint": ((target.get("validation") or {}).get(
                "candidate_fingerprint"
            )),
            "representative_sha": str(target.get("node_sha")),
            "node_shas": [str(target.get("node_sha"))],
            "val_score": finite_float((target.get("metrics") or {}).get("val_score"))
            or 0.0,
            "sample_efficiency_auc": finite_float(
                (target.get("metrics") or {}).get("sample_efficiency_auc")
            )
            or 0.0,
            "validation_count": 0,
            "val_score_std": 0.0,
            "pair": target.get("pair", ""),
            "method_tags": target.get("method_tags", {}),
            "lineage_root": lineage_root(target, cards),
        }
        operator = str(ticket["recovery_operator"])
        decision = decision_from_variant(
            ticket,
            state,
            config,
            target_variant,
            [target_variant],
            operator=operator,
            edge_type="retry_of" if operator == "retry" else "repair_of",
            reason=f"one permitted {operator} recovery of {target.get('node_sha')}",
        )
        decision["target_sha"] = target.get("node_sha")
        decision["research_parent"] = target.get("research_parent")
        if ticket.get("inherited_intent"):
            decision["intent"] = copy.deepcopy(ticket["inherited_intent"])
            decision["requires_intent"] = False
            decision["intent_bound"] = True
        return decision
    if role == "focus":
        return focus_decision(ticket, paths, config, state, cards, variants)
    if role == "novel_method":
        return make_draft_decision(
            ticket,
            state,
            config,
            cards,
            "autonomous portfolio novelty exploration",
        )
    if role == "val_score":
        shortlist, selected = choose_val_score_parent(
            variants, config, state, feedback
        )
        reason = (
            "highest val_score outside the current round's weighted-quality "
            "Pareto lineage when available, then sample-efficiency AUC and SHA"
        )
        evidence: dict[str, Any] = (
            {
                "selector": "cross_lineage_val_score",
                "val_score": float(selected["val_score"]),
                "sample_efficiency_auc": float(
                    selected["sample_efficiency_auc"]
                ),
                "selected_lineage_root": selected["lineage_root"],
                "pareto_excluded_lineage": selected.get(
                    "pareto_excluded_lineage"
                ),
                "cross_lineage_fallback_required": bool(
                    selected.get("cross_lineage_fallback_required")
                ),
                "selected_fingerprint": selected["fingerprint"],
            }
            if selected is not None
            else {}
        )
    elif role == "pareto":
        shortlist, selected = choose_pareto_parent(
            variants, config, state, feedback
        )
        quality_weights = config["weighted_quality_weights"]
        reason = (
            "compatibility role 'pareto' selects highest weighted quality: "
            f"{quality_weights['val_score']} * val_score "
            f"+ {quality_weights['sample_efficiency_auc']} * sample_efficiency_auc"
        )
        evidence = (
            weighted_quality_evidence(selected, config)
            if selected is not None
            else {}
        )
    elif role == "lineage_compensation":
        shortlist, selected = choose_lineage_compensation_parent(
            variants, cards, config, state
        )
        reason = (
            "quality-gated lineage compensation: 0.7 * low-load balance bonus "
            "+ 0.3 * lineage-best val_score"
        )
        evidence = (
            lineage_compensation_evidence(selected, config)
            if selected is not None
            else {}
        )
    else:
        raise PolicyError(f"unsupported ticket role {role!r}")
    if selected is not None:
        return decision_from_variant(
            ticket,
            state,
            config,
            selected,
            shortlist,
            operator="improve",
            edge_type="research_parent",
            reason=reason,
            selection_evidence=evidence,
        )
    fallback_reason = (
        "lineage_compensation fell back to draft because no eligible lineage "
        f"has val_score > {float(config['lineage_min_val_score']):.2f}"
        if role == "lineage_compensation"
        else f"{role} fell back to draft because no eligible research parent exists"
    )
    return make_draft_decision(
        ticket,
        state,
        config,
        cards,
        fallback_reason,
    )


def save_decision(
    paths: PolicyPaths, state: dict[str, Any], ticket: dict[str, Any], slot: int
) -> dict[str, Any]:
    decision = ticket["decision"]
    decision["slot"] = slot
    atomic_write_json(paths.decisions / f"{ticket['ticket_id']}.json", decision)
    atomic_write_json(paths.tickets / f"{ticket['ticket_id']}.json", ticket)
    atomic_write_json(paths.slots / f"slot-{slot}.selection.json", decision)
    state["slot_reservations"][str(slot)] = ticket["ticket_id"]
    return decision


def ticket_phase_complete(state: dict[str, Any]) -> bool:
    active_phase = state.get("active_phase_id")
    relevant = [
        ticket
        for ticket in state.get("tickets", {}).values()
        if ticket.get("phase_id") == active_phase
    ]
    return bool(relevant) and all(ticket.get("status") == "completed" for ticket in relevant)


def create_recovery_ticket(
    state: dict[str, Any],
    completed_ticket: dict[str, Any],
    node_sha: str,
    status: str,
) -> dict[str, Any] | None:
    if int(completed_ticket.get("recovery_depth", 0)) >= 1:
        return None
    if status not in {"buggy", "retryable"}:
        return None
    operator = "retry" if status == "retryable" else "debug"
    ticket_id = f"{completed_ticket['ticket_id']}-{operator}"
    if ticket_id in state["tickets"]:
        return state["tickets"][ticket_id]
    recovery = {
        "ticket_id": ticket_id,
        "role": "recovery",
        "order": -1,
        "phase": completed_ticket["phase"],
        "phase_id": completed_ticket["phase_id"],
        "round": completed_ticket.get("round"),
        "super_cycle": completed_ticket.get("super_cycle"),
        "status": "pending",
        "target_sha": node_sha,
        "recovery_operator": operator,
        "recovery_depth": 1,
        "origin_ticket": completed_ticket["ticket_id"],
        "focus": copy.deepcopy(completed_ticket.get("focus")),
        "focus_id": completed_ticket.get("focus_id"),
        "policy_version": completed_ticket.get("policy_version"),
        "policy_revision": completed_ticket.get("policy_revision"),
        "policy_snapshot_hash": completed_ticket.get("policy_snapshot_hash"),
        "human_intervention_ids": list(
            completed_ticket.get("human_intervention_ids", [])
        ),
        "inherited_intent": copy.deepcopy(
            (completed_ticket.get("decision") or {}).get("intent")
        ),
    }
    state["tickets"][ticket_id] = recovery
    return recovery


def write_archive(
    paths: PolicyPaths, cards: dict[str, dict[str, Any]], config: dict[str, Any]
) -> list[dict[str, Any]]:
    current_state = read_json(paths.state, {})
    feedback = active_feedback(
        paths,
        int(current_state.get("regular_round", 0))
        if isinstance(current_state, dict)
        else 0,
    )
    raw_variants = build_variants(cards, feedback)
    variants = rank_weighted_quality(raw_variants, config)
    archive: list[dict[str, Any]] = []
    for item in variants:
        archive.append(
            {
                **compact_variant(item),
                "method_tags": item.get("method_tags", {}),
            }
        )
    atomic_write_json(
        paths.archive,
        {
            "schema_version": SCHEMA_VERSION,
            "updated_at": utc_now(),
            "ranking_method": "weighted_quality",
            "weighted_quality_weights": copy.deepcopy(
                config["weighted_quality_weights"]
            ),
            "selection_metrics": ["val_score", "sample_efficiency_auc"],
            "lineage_load_is_allocation_only": True,
            "runtime_is_diagnostic_only": True,
            "variants": archive,
        },
    )
    return variants


def backfill_cards(
    paths: PolicyPaths, config: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    cards = load_cards(paths)
    for artifact in artifact_directories(paths):
        if (artifact / "node.json").is_file():
            continue
        card = build_node_card(paths, artifact, None, config, cards)
        atomic_write_json(artifact / "node.json", card)
        cards[str(card["node_sha"])] = card
    refresh_validation_metadata(paths, cards)
    return load_cards(paths)


def complete_internal(
    paths: PolicyPaths,
    config: dict[str, Any],
    state: dict[str, Any],
    slot: int,
    node_sha: str,
    *,
    record_event: bool = True,
) -> dict[str, Any]:
    ticket_id = state.get("slot_reservations", {}).get(str(slot))
    selection = read_json(paths.slots / f"slot-{slot}.selection.json")
    if selection is None and ticket_id:
        selection = read_json(paths.decisions / f"{ticket_id}.json")
    artifact = matching_artifact(paths, node_sha)
    existing_cards = load_cards(paths)
    existing_card = matching_card(existing_cards, node_sha)
    if selection is None:
        if existing_card is not None:
            return existing_card
        raise PolicyError(f"slot {slot} has no policy selection to complete")
    ticket_id = str(selection.get("ticket_id") or ticket_id or "")
    ticket = state.get("tickets", {}).get(ticket_id)
    if ticket is None:
        raise PolicyError(f"unknown ticket {ticket_id}")
    if ticket.get("status") == "completed":
        completed = matching_card(existing_cards, str(ticket.get("completed_node")))
        if completed is not None:
            return completed
    if artifact is None:
        raise PolicyError(f"node artifact directory not found for {node_sha}")
    analysis_path = artifact / "analysis.json"
    analysis = None
    if analysis_path.is_file():
        try:
            analysis = load_candidate_analysis(analysis_path)
        except AnalysisContractError as exc:
            raise PolicyError(f"invalid Candidate analysis: {exc}") from exc
    elif (((selection.get("intent") or {}).get("expected_effects"))):
        raise PolicyError("Candidate with expected effects is missing structured analysis")
    card = build_node_card(paths, artifact, selection, config, existing_cards)
    parent_card = matching_card(
        existing_cards, str(card.get("research_parent") or "")
    )
    parent_artifact = (
        matching_artifact(paths, str(parent_card.get("node_sha") or ""))
        if parent_card is not None
        else None
    )
    effects = (
        build_effect_evaluation(
            card=card,
            artifact=artifact,
            parent_artifact=parent_artifact,
            analysis=analysis,
        )
        if analysis is not None
        else None
    )
    if effects is not None:
        try:
            effects = validate_effect_evaluation(effects)
        except PolicyCoreError as exc:
            raise PolicyError(f"invalid effect evaluation: {exc}") from exc
        card["effects"] = effects
    atomic_write_json(artifact / "node.json", card)
    existing_cards[str(card["node_sha"])] = card
    refresh_validation_metadata(paths, existing_cards)
    ticket["status"] = "completed"
    ticket["completed_node"] = card["node_sha"]
    ticket["completed_at"] = utc_now()
    ticket["evaluation_status"] = card["evaluation_status"]
    ticket["decision"] = selection
    bound_focus_anchor = None
    focus_id = str(ticket.get("focus_id") or "")
    if focus_id and card["evaluation_status"] == "ok":
        runtime = state.setdefault("focus_runtime", {}).setdefault(focus_id, {})
        if not runtime.get("anchor_node"):
            runtime.update({"anchor_node": card["node_sha"], "status": "active"})
            bound_focus_anchor = card["node_sha"]
    state["slot_reservations"].pop(str(slot), None)
    if card["node_sha"] not in state["completed_nodes"]:
        state["completed_nodes"].append(card["node_sha"])
    atomic_write_json(paths.tickets / f"{ticket_id}.json", ticket)
    decision = copy.deepcopy(selection)
    decision["status"] = "completed"
    decision["completed_node"] = card["node_sha"]
    atomic_write_json(paths.decisions / f"{ticket_id}.json", decision)
    (paths.slots / f"slot-{slot}.selection.json").unlink(missing_ok=True)
    recovery = create_recovery_ticket(
        state, ticket, card["node_sha"], card["evaluation_status"]
    )
    if recovery is not None:
        atomic_write_json(
            paths.tickets / f"{recovery['ticket_id']}.json", recovery
        )
    write_archive(paths, load_cards(paths), config)
    if record_event:
        commit_state(
            paths,
            state,
            "ticket_completed",
            {
                "ticket_id": ticket_id,
                "node_sha": card["node_sha"],
                "evaluation_status": card["evaluation_status"],
                "recovery_ticket": recovery.get("ticket_id") if recovery else None,
                "focus_id": focus_id or None,
                "focus_anchor_node": bound_focus_anchor,
            },
        )
    return card


def sync_command(paths: PolicyPaths) -> dict[str, Any]:
    """Purpose: Reconcile durable Campaign projections and finalized nodes.

    Input:
        paths: Campaign policy, slot, and artifact paths.
    Output:
        Current phase, node counts, and recovered finalization identities.
    """
    with policy_lock(paths):
        config, state = load_policy(paths)
        for ticket_id, ticket in state.get("tickets", {}).items():
            projection = paths.tickets / f"{ticket_id}.json"
            if not projection.is_file():
                atomic_write_json(projection, ticket)
        snapshot = active_round_snapshot(paths, state)
        if snapshot:
            snapshot_path = paths.round_snapshots / (
                f"round-{int(snapshot.get('round', state.get('regular_round', 0))):04d}.json"
            )
            if not snapshot_path.is_file():
                atomic_write_json(snapshot_path, snapshot)
        intervention_core.render_markdown(
            paths.interventions, paths.interventions_document
        )
        cards = backfill_cards(paths, config)
        recovered: list[str] = []
        for marker in sorted(paths.slots.glob("slot-*.finalized.json")):
            payload = read_json(marker, {})
            match = re.fullmatch(r"slot-(\d+)\.finalized\.json", marker.name)
            if not match or not isinstance(payload, dict):
                continue
            slot = int(match.group(1))
            if payload.get("slot") != slot or payload.get("run_tag") != paths.run_tag:
                raise PolicyError(
                    f"Finalization Marker identity does not match {marker.name}"
                )
            try:
                if not ready_for_policy(marker, paths.repo):
                    continue
            except MarkerError as exc:
                raise PolicyError(f"invalid Finalization Marker {marker}: {exc}") from exc
            node_sha = str(payload.get("node_sha") or "")
            if not node_sha:
                continue
            complete_internal(paths, config, state, slot, node_sha)
            marker.unlink(missing_ok=True)
            recovered.append(node_sha)
        cards = backfill_cards(paths, config)
        variants = write_archive(paths, cards, config)
        commit_state(
            paths,
            state,
            "policy_synced",
            {
                "node_count": len(cards),
                "eligible_variant_count": len(variants),
                "recovered_finalizations": recovered,
            },
        )
        return {
            "run_tag": paths.run_tag,
            "phase": state["phase"],
            "regular_round": state["regular_round"],
            "node_count": len(cards),
            "eligible_variant_count": len(variants),
            "recovered_finalizations": recovered,
        }


def begin_round_command(paths: PolicyPaths) -> dict[str, Any]:
    """Purpose: Freeze and start the next four-ticket regular round.

    Input:
        paths: Campaign policy and snapshot paths.
    Output:
        New round metadata, immutable snapshot hash, and ordered tickets.
    """
    with policy_lock(paths):
        config, state = load_policy(paths)
        if state["phase"] != "idle":
            raise PolicyError(f"cannot begin round during phase {state['phase']}")
        round_number = int(state["regular_round"]) + 1
        try:
            intervention_core.activate_due(paths.interventions, round_number)
            apply_due_alias_registry(paths, round_number)
            effective = effective_policy(paths, config, round_number)
            aliases = load_method_aliases(paths)
            snapshot = build_snapshot(
                run_tag=paths.run_tag,
                round_number=round_number,
                config=effective["config"],
                focuses=effective["focuses"],
                feedback=effective["feedback"],
                applied_intervention_ids=effective["applied_intervention_ids"],
                policy_revision=effective["policy_revision"],
                alias_registry_version=str(aliases.get("version") or ""),
            )
            tickets = make_tickets(snapshot)
        except PolicyCoreError as exc:
            raise PolicyError(str(exc)) from exc
        state["phase"] = "regular"
        state["active_phase_id"] = tickets[0]["phase_id"]
        state["regular_round"] = round_number
        state["super_cycle"] = (round_number - 1) // 2 + 1
        state["active_policy_snapshot"] = snapshot
        for ticket in tickets:
            state["tickets"][ticket["ticket_id"]] = ticket
        commit_state(
            paths,
            state,
            "regular_round_started",
            {
                "round": round_number,
                "ticket_ids": [item["ticket_id"] for item in tickets],
                "policy_snapshot": snapshot,
            },
        )
        if snapshot is not None:
            atomic_write_json(
                paths.round_snapshots / f"round-{round_number:04d}.json", snapshot
            )
            intervention_core.render_markdown(
                paths.interventions, paths.interventions_document
            )
        for ticket in tickets:
            atomic_write_json(paths.tickets / f"{ticket['ticket_id']}.json", ticket)
        return {
            "phase": state["phase"],
            "round": round_number,
            "super_cycle": state["super_cycle"],
            "policy_snapshot_hash": snapshot.get("snapshot_hash"),
            "tickets": tickets,
        }


def next_command(paths: PolicyPaths, slot: int) -> dict[str, Any]:
    """Purpose: Reserve the next pending ticket for one idle build slot.

    Input:
        paths: Campaign policy, decision, and slot paths.
        slot: Non-negative build-slot number.
    Output:
        Existing reservation or newly persisted deterministic decision.
    """
    if slot < 0:
        raise PolicyError("slot must be non-negative")
    with policy_lock(paths):
        config, state = load_policy(paths)
        snapshot = active_round_snapshot(paths, state)
        snapshot_config = snapshot.get("config") if isinstance(snapshot, dict) else None
        if isinstance(snapshot_config, dict):
            config = snapshot_config
            snapshot_path = paths.round_snapshots / (
                f"round-{int(snapshot.get('round', state.get('regular_round', 0))):04d}.json"
            )
            if not snapshot_path.is_file():
                atomic_write_json(snapshot_path, snapshot)
        existing_ticket_id = state["slot_reservations"].get(str(slot))
        if existing_ticket_id:
            decision = read_json(paths.decisions / f"{existing_ticket_id}.json")
            if not isinstance(decision, dict):
                raise PolicyError("reserved decision file is missing")
            return decision
        if state["phase"] != "regular":
            raise PolicyError("no active regular round")
        active_phase = state["active_phase_id"]
        pending = [
            ticket
            for ticket in state["tickets"].values()
            if ticket.get("phase_id") == active_phase
            and ticket.get("status") == "pending"
        ]
        pending.sort(
            key=lambda ticket: (
                ticket.get("role") != "recovery",
                int(ticket.get("order", 0)),
                str(ticket["ticket_id"]),
            )
        )
        if not pending:
            raise PolicyError("active phase has no pending ticket")
        ticket = pending[0]
        decision = choose_decision(ticket, paths, config, state)
        ticket["status"] = "reserved"
        ticket["slot"] = slot
        ticket["reserved_at"] = utc_now()
        ticket["decision"] = decision
        save_decision(paths, state, ticket, slot)
        commit_state(
            paths,
            state,
            "ticket_reserved",
            {
                "ticket_id": ticket["ticket_id"],
                "slot": slot,
                "operator": decision["operator"],
                "selected_parent": decision["selected_parent"],
            },
        )
        return decision


def normalize_method_references(
    raw: Any, label: str = "idea candidate"
) -> list[dict[str, str]]:
    """Purpose: Validate and normalize references supplied by a planning agent.

    Input:
        raw: Optional list of structured references or legacy reference strings.
        label: Source description used in validation errors, so an improve
            intent does not report failures as idea-candidate failures.
    Output:
        JSON-ready reference objects with stable keys.
    """
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise PolicyError(f"{label} references must be an array")

    references: list[dict[str, str]] = []
    for index, item in enumerate(raw):
        if isinstance(item, str):
            text = item.strip()
            url_match = re.search(r"https?://[^\s)>\]}]+", text)
            if not text or url_match is None:
                raise PolicyError(
                    f"{label} reference {index} requires an http(s) URL"
                )
            references.append(
                {
                    "kind": "reference",
                    "title": text,
                    "url": url_match.group(0).rstrip(".,;"),
                    "supports": "method pair",
                }
            )
            continue
        if not isinstance(item, dict):
            raise PolicyError(f"{label} reference {index} must be an object")

        kind = str(item.get("kind") or "").strip().lower()
        title = str(item.get("title") or "").strip()
        url = str(item.get("url") or "").strip()
        supports = str(item.get("supports") or "").strip()
        if kind not in {"paper", "code"}:
            raise PolicyError(
                f"{label} reference {index} kind must be paper or code"
            )
        if not title or not supports:
            raise PolicyError(
                f"{label} reference {index} requires title and supports"
            )
        if not re.fullmatch(r"https?://\S+", url):
            raise PolicyError(
                f"{label} reference {index} requires an http(s) URL"
            )
        references.append(
            {"kind": kind, "title": title, "url": url, "supports": supports}
        )
    return references


def validate_candidate(
    candidate: dict[str, Any],
) -> tuple[str, dict[str, Any], str, list[dict[str, str]]]:
    """Purpose: Validate one idea candidate before policy ranking.

    Input:
        candidate: Structured candidate returned by the idea agent.
    Output:
        Pair, method tags, rationale, and normalized optional references.
    """
    pair = str(candidate.get("pair", "")).strip()
    tags = candidate.get("method_tags")
    rationale = str(candidate.get("sample_efficiency_rationale", "")).strip()
    if not pair:
        raise PolicyError("every idea candidate requires a non-empty pair")
    if not isinstance(tags, dict):
        raise PolicyError("every idea candidate requires method_tags object")
    if not tags.get("paradigm"):
        raise PolicyError("method_tags.paradigm is required")
    if not (tags.get("representation") or tags.get("proposal_mechanism")):
        raise PolicyError(
            "method_tags requires representation or proposal_mechanism"
        )
    if not rationale:
        raise PolicyError("sample_efficiency_rationale is required")
    references = normalize_method_references(
        candidate.get("references", candidate.get("refs"))
    )
    return pair, tags, rationale, references


def bind_idea_command(
    paths: PolicyPaths, ticket_id: str, input_path: Path
) -> dict[str, Any]:
    """Purpose: Bind the highest-ranked eligible idea to a draft ticket.

    Input:
        paths: Campaign policy and artifact paths.
        ticket_id: Reserved ticket requiring an idea.
        input_path: JSON file containing exactly three idea candidates.
    Output:
        Updated decision with a fixed pair and method tags.
    """
    with policy_lock(paths):
        config, state = load_policy(paths)
        ticket = state["tickets"].get(ticket_id)
        if ticket is None:
            raise PolicyError(f"unknown ticket {ticket_id}")
        decision = ticket.get("decision")
        if not isinstance(decision, dict) or not decision.get("requires_idea"):
            raise PolicyError("ticket does not require an idea binding")
        payload = read_json(input_path)
        candidates = payload.get("candidates") if isinstance(payload, dict) else payload
        if not isinstance(candidates, list) or len(candidates) != 3:
            raise PolicyError("idea input must contain exactly three candidates")
        cards = load_cards(paths)
        existing_pairs = {
            normalize_text(str(card.get("pair", "")))
            for card in cards.values()
            if card.get("pair")
        }
        existing_pairs.update(
            normalize_text(str((other.get("decision") or {}).get("pair", "")))
            for other in state.get("tickets", {}).values()
            if other.get("ticket_id") != ticket_id
            and str((other.get("decision") or {}).get("pair", "")).strip()
        )
        feedback = active_feedback(paths, int(state.get("regular_round", 0)))
        constraints = decision.get("idea_constraints") or {}
        required_selector = normalize_method_selector(
            constraints.get("required_method_selector")
        )
        allow_existing_pair = bool(constraints.get("allow_existing_pair"))
        registry = load_method_aliases(paths)
        scored: list[dict[str, Any]] = []
        rejection_reasons: list[str] = []
        for raw_candidate in candidates:
            if not isinstance(raw_candidate, dict):
                rejection_reasons.append("candidate is not an object")
                continue
            pair, tags, rationale, references = validate_candidate(raw_candidate)
            if not selector_matches(pair, tags, required_selector, registry):
                rejection_reasons.append(
                    f"{pair}: candidate does not satisfy the focus method selector"
                )
                continue
            if not allow_existing_pair and normalize_text(pair) in existing_pairs:
                rejection_reasons.append(f"{pair}: pair already exists")
                continue
            novelty = method_novelty(pair, tags, None, cards, config)
            adjustment = 0.0
            candidate_flat = flatten_tags(tags)
            feedback_ids: list[str] = []
            for item in feedback:
                target = normalize_text(str(item.get("target", "")))
                if target and target in candidate_flat:
                    if item.get("action") == "boost_tag":
                        adjustment += 0.01
                        feedback_ids.append(str(item.get("id", "")))
                    elif item.get("action") == "suppress_tag":
                        adjustment -= 0.01
                        feedback_ids.append(str(item.get("id", "")))
            scored.append(
                {
                    "pair": pair,
                    "method_tags": tags,
                    "sample_efficiency_rationale": rationale,
                    "method_references": references,
                    "method_novelty": novelty,
                    "feedback_adjustment": adjustment,
                    "human_feedback_ids": feedback_ids,
                }
            )
        if not scored:
            raise PolicyError(
                "no idea candidate passed policy gates: "
                + "; ".join(rejection_reasons)
            )
        scored.sort(
            key=lambda item: (
                -float(item["method_novelty"] + item["feedback_adjustment"]),
                normalize_text(item["sample_efficiency_rationale"]),
                normalize_text(item["pair"]),
            )
        )
        selected = scored[0]
        decision["pair"] = selected["pair"]
        decision["method_tags"] = selected["method_tags"]
        decision["method_references"] = selected["method_references"]
        decision["idea_candidate"] = selected
        decision["idea_bound"] = True
        decision["requires_idea"] = False
        decision["human_feedback_ids"] = selected["human_feedback_ids"]
        decision["selection_evidence"] = {
            "method_novelty": selected["method_novelty"],
        }
        decision["selection_reason"] += (
            f"; bound highest-novelty eligible idea ({selected['method_novelty']:.6f})"
        )
        ticket["decision"] = decision
        slot = int(ticket["slot"])
        save_decision(paths, state, ticket, slot)
        commit_state(
            paths,
            state,
            "idea_bound",
            {
                "ticket_id": ticket_id,
                "pair": selected["pair"],
                "method_novelty": selected["method_novelty"],
            },
        )
        return decision


def shas_match(left: str | None, right: str | None) -> bool:
    left = str(left or "")
    right = str(right or "")
    if not left and not right:
        return True
    if not left or not right:
        return False
    return left == right or left.startswith(right) or right.startswith(left)


def bind_intent_command(
    paths: PolicyPaths, ticket_id: str, input_path: Path
) -> dict[str, Any]:
    with policy_lock(paths):
        config, state = load_policy(paths)
        del config
        ticket = state.get("tickets", {}).get(ticket_id)
        if ticket is None:
            raise PolicyError(f"unknown ticket {ticket_id}")
        if ticket.get("status") != "reserved":
            raise PolicyError("intent can only be bound to a reserved ticket")
        decision = ticket.get("decision")
        if not isinstance(decision, dict):
            raise PolicyError("reserved ticket decision is missing")
        if decision.get("requires_idea") or not decision.get("idea_bound"):
            raise PolicyError("bind the draft idea before binding its research intent")
        if not decision.get("requires_intent"):
            if decision.get("intent_bound"):
                return copy.deepcopy(decision.get("intent") or {})
            raise PolicyError("ticket does not require an intent")
        raw = read_json(input_path)
        if not isinstance(raw, dict):
            raise PolicyError("intent input must be a JSON object")
        try:
            intent = normalize_intent(raw, decision)
        except PolicyCoreError as exc:
            raise PolicyError(str(exc)) from exc
        # An improve intent may borrow a mechanism from a method outside its
        # fixed pair. Carry those sources on the intent so the finalized node
        # records them next to the pair's own references. They stay out of
        # intent_signature: citations must not change duplicate detection.
        intent["method_references"] = normalize_method_references(
            raw.get("method_references"), label="research intent"
        )
        if intent["intent_signature"] in reserved_signatures(
            state.get("tickets", {}), ticket_id
        ):
            raise PolicyError(
                "duplicate parent + method + hypothesis intent is reserved"
            )
        decision["intent"] = intent
        decision["requires_intent"] = False
        decision["intent_bound"] = True
        ticket["decision"] = decision
        save_decision(paths, state, ticket, int(ticket["slot"]))
        commit_state(
            paths,
            state,
            "intent_bound",
            {
                "ticket_id": ticket_id,
                "intent_signature": intent["intent_signature"],
                "focus_id": decision.get("focus_id"),
            },
        )
        return intent


def verify_command(
    paths: PolicyPaths,
    slot: int,
    operator: str,
    parent: str | None,
    pair_file: Path | None,
) -> dict[str, Any]:
    """Purpose: Verify that slot setup matches its bound policy decision.

    Input:
        paths: Campaign policy and slot paths.
        slot: Reserved build-slot number.
        operator: Operator requested by slot setup.
        parent: Parent SHA requested by slot setup.
        pair_file: Optional file containing the exact method pair.
    Output:
        Verified ticket, operator, and parent identity.
    """
    with policy_lock(paths):
        config, state = load_policy(paths)
        del config
        ticket_id = state["slot_reservations"].get(str(slot))
        if not ticket_id:
            raise PolicyError(f"slot {slot} has no reserved policy ticket")
        decision = read_json(paths.slots / f"slot-{slot}.selection.json")
        if not isinstance(decision, dict):
            raise PolicyError("slot selection decision is missing")
        if decision.get("run_tag") != paths.run_tag:
            raise PolicyError("selection run_tag mismatch")
        if decision.get("operator") != operator:
            raise PolicyError(
                f"operator mismatch: policy={decision.get('operator')} requested={operator}"
            )
        if decision.get("requires_idea") or not decision.get("idea_bound"):
            raise PolicyError("draft ticket must bind an idea before slot setup")
        if decision.get("requires_intent") or not decision.get("intent_bound"):
            raise PolicyError("ticket must bind a unique research intent before slot setup")
        expected_parent = decision.get("selected_parent")
        if not shas_match(str(expected_parent or ""), str(parent or "")):
            raise PolicyError(
                f"parent mismatch: policy={expected_parent} requested={parent}"
            )
        if pair_file is not None:
            pair = pair_file.read_text(encoding="utf-8").strip()
            if pair != str(decision.get("pair") or "").strip():
                raise PolicyError("pair file does not match the policy decision")
        selector = normalize_method_selector(decision.get("focus_method_selector"))
        if not selector_is_empty(selector) and not selector_matches(
            decision.get("pair"),
            decision.get("method_tags"),
            selector,
            load_method_aliases(paths),
        ):
            raise PolicyError("decision no longer satisfies its hard focus selector")
        if (
            operator not in REPAIR_OPERATORS
            and expected_parent
        ):
            cards = load_cards(paths)
            parent_card = matching_card(cards, str(expected_parent))
            if parent_card is None or not eligible_card(parent_card):
                raise PolicyError("selected research parent is no longer eligible")
        return {
            "verified": True,
            "ticket_id": ticket_id,
            "operator": operator,
            "parent": expected_parent,
        }


def complete_command(paths: PolicyPaths, slot: int, node_sha: str) -> dict[str, Any]:
    with policy_lock(paths):
        config, state = load_policy(paths)
        return complete_internal(paths, config, state, slot, node_sha)


def report_rows(
    paths: PolicyPaths, config: dict[str, Any], regular_round: int
) -> list[dict[str, Any]]:
    cards = load_cards(paths)
    raw_variants = build_variants(cards, active_feedback(paths, regular_round))
    variants = rank_weighted_quality(raw_variants, config)
    rows: list[dict[str, Any]] = []
    for index, item in enumerate(variants):
        row = {
            "rank": index + 1,
            "ranking_method": "weighted_quality",
            "node_sha": item["representative_sha"],
            "pair": item.get("pair"),
            "val_score": item["val_score"],
            "sample_efficiency_auc": item["sample_efficiency_auc"],
            "validation_count": item["validation_count"],
            "val_score_std": item["val_score_std"],
            "parent_improvement": (
                item["representative"].get("metrics") or {}
            ).get("parent_improvement"),
            "validity": (item["representative"].get("metrics") or {}).get(
                "validity"
            ),
            "duplicate_rate": (
                item["representative"].get("metrics") or {}
            ).get("duplicate_rate"),
            "method_novelty": (
                item["representative"].get("metrics") or {}
            ).get("method_novelty"),
            "wall_seconds": (
                item["representative"].get("metrics") or {}
            ).get("wall_seconds"),
            "oracle_seconds": (
                item["representative"].get("metrics") or {}
            ).get("oracle_seconds"),
            "selection_reason": (
                item["representative"].get("selection") or {}
            ).get("reason"),
            "resource_compliance_only": True,
        }
        row["weighted_quality"] = item["weighted_quality"]
        rows.append(row)
    return rows


def format_number(value: Any) -> str:
    number = finite_float(value)
    return "—" if number is None else f"{number:.6g}"


def write_regular_report(
    paths: PolicyPaths,
    config: dict[str, Any],
    state: dict[str, Any],
    output_dir: Path | None = None,
) -> dict[str, Any]:
    round_number = int(state.get("regular_round", 0))
    rows = report_rows(paths, config, round_number)
    destination = output_dir or paths.checkpoints / f"round-{round_number:04d}"
    destination.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": utc_now(),
        "round": round_number,
        "ranking_method": "weighted_quality",
        "selection_metrics": ["val_score", "sample_efficiency_auc"],
        "weighted_quality_weights": copy.deepcopy(
            config["weighted_quality_weights"]
        ),
        "lineage_load_is_allocation_only": True,
        "runtime_resource_fields_are_diagnostics_only": True,
        "rows": rows,
    }
    lines = [
        f"# Graph-policy ranking after regular round {round_number}",
        "",
        "> Runtime, GPU, and oracle-time fields are compliance diagnostics, "
        "not optimization objectives.",
        "",
    ]
    lines.extend(
        [
            "| Rank | Node | Weighted quality | Val score | "
            "Sample-efficiency AUC | Validations | Δ parent | Validity | "
            "Novelty | Wall s* | Oracle s* | Pair |",
            "|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|",
        ]
    )
    for row in rows:
        common = {
            "rank": row["rank"],
            "sha": str(row["node_sha"])[:12],
            "weighted": format_number(row.get("weighted_quality")),
            "val": format_number(row["val_score"]),
            "auc": format_number(row["sample_efficiency_auc"]),
            "validations": row["validation_count"],
            "delta": format_number(row["parent_improvement"]),
            "validity": format_number(row["validity"]),
            "novelty": format_number(row["method_novelty"]),
            "wall": format_number(row["wall_seconds"]),
            "oracle": format_number(row["oracle_seconds"]),
            "pair": str(row.get("pair") or "").replace("|", "/"),
        }
        lines.append(
            (
                "| {rank} | `{sha}` | {weighted} | {val} | {auc} | "
                "{validations} | {delta} | {validity} | {novelty} | {wall} | "
                "{oracle} | {pair} |"
            ).format(**common)
        )
    lines.extend(
        [
            "",
            "\\* Compliance/diagnostic field; never used by parent ranking.",
        ]
    )
    atomic_write_text(destination / "ranking.md", "\n".join(lines) + "\n")
    phase_tickets = [
        ticket
        for ticket in state["tickets"].values()
        if ticket.get("phase") == "regular"
        and int(ticket.get("round", 0)) == round_number
    ]
    payload["ticket_selections"] = [
        {
            "ticket_id": ticket.get("ticket_id"),
            "role": ticket.get("role"),
            "operator": (ticket.get("decision") or {}).get("operator"),
            "selected_parent": (ticket.get("decision") or {}).get(
                "selected_parent"
            ),
            "selection_reason": (ticket.get("decision") or {}).get(
                "selection_reason"
            ),
            "selection_evidence": copy.deepcopy(
                (ticket.get("decision") or {}).get("selection_evidence") or {}
            ),
        }
        for ticket in sorted(
            phase_tickets,
            key=lambda item: (
                int(item.get("order", 0)),
                str(item.get("ticket_id", "")),
            ),
        )
    ]
    status_counts = Counter(
        str(ticket.get("evaluation_status", "pending")) for ticket in phase_tickets
    )
    cards = load_cards(paths)
    completed_cards = [
        card
        for ticket in phase_tickets
        if ticket.get("completed_node")
        and (
            card := matching_card(cards, str(ticket.get("completed_node")))
        )
        is not None
    ]
    findings = [
        (str(card.get("node_sha"))[:12], str(card.get("finding")))
        for card in completed_cards
        if str(card.get("finding") or "").strip()
    ]
    selected_roots = [
        lineage_root(card, cards)
        for ticket in phase_tickets
        if (ticket.get("decision") or {}).get("selected_parent")
        and (
            card := matching_card(
                cards, str((ticket.get("decision") or {}).get("selected_parent"))
            )
        )
        is not None
    ]
    applied_feedback = sorted(
        {
            feedback_id
            for ticket in phase_tickets
            for feedback_id in (ticket.get("decision") or {}).get(
                "human_feedback_ids", []
            )
            if feedback_id
        }
    )
    applied_interventions = sorted(
        {
            intervention_id
            for ticket in phase_tickets
            for intervention_id in (ticket.get("decision") or {}).get(
                "human_intervention_ids", []
            )
            if intervention_id
        }
    )
    leader = rows[0] if rows else None
    val_leader = (
        min(
            rows,
            key=lambda row: (
                -float(row["val_score"]),
                -float(row["sample_efficiency_auc"]),
                str(row["node_sha"]),
            ),
        )
        if rows
        else None
    )
    summary_lines = [
        f"# Research summary — regular round {round_number}",
        "",
        "## Primary outcomes",
        "",
        (
            f"- Weighted-quality leader: "
            f"`{str(leader['node_sha'])[:12]}` "
            f"(val={format_number(leader['val_score'])}, "
            f"AUC={format_number(leader['sample_efficiency_auc'])}, "
            f"weighted={format_number(leader['weighted_quality'])})."
            if leader
            else "- No eligible research parent exists yet."
        ),
        (
            f"- Final-score leader: `{str(val_leader['node_sha'])[:12]}` "
            f"(val={format_number(val_leader['val_score'])})."
            if val_leader
            else "- No final-score leader exists yet."
        ),
        f"- Ticket outcomes: {dict(status_counts)}.",
        "",
        "## Findings and direction concentration",
        "",
        *(
            [f"- `{sha}`: {finding}" for sha, finding in findings]
            if findings
            else ["- No persisted analyzer findings were available."]
        ),
        f"- Selected-parent lineage counts: {dict(Counter(selected_roots))}.",
        f"- Applied human feedback IDs: {applied_feedback}.",
        f"- Applied human intervention IDs: {applied_interventions}.",
        "",
        "## Policy note",
        "",
        (
            "- The compatibility role `pareto` ranks "
            f"{config['weighted_quality_weights']['val_score']} * val_score + "
            f"{config['weighted_quality_weights']['sample_efficiency_auc']} * "
            "sample-efficiency AUC; it is not Pareto-front optimization."
        ),
        "- Lineage load allocates compensation work; it is not an evaluation metric.",
        "- Runtime, device usage, and oracle latency are recorded only for "
        "compliance and diagnosis.",
    ]
    atomic_write_text(
        destination / "research_summary.md", "\n".join(summary_lines) + "\n"
    )
    atomic_write_json(destination / "ranking.json", payload)
    state["last_report"] = str(destination)
    return payload


def close_round_command(paths: PolicyPaths) -> dict[str, Any]:
    """Purpose: Finalize a completed regular round and publish its report.

    Input:
        paths: Campaign policy and artifact paths.
    Output:
        Closed round number and count of ranking rows.
    """
    with policy_lock(paths):
        config, state = load_policy(paths)
        if state["phase"] != "regular":
            raise PolicyError("no regular round is active")
        if not ticket_phase_complete(state):
            raise PolicyError("regular round still has pending or running tickets")
        round_number = int(state["regular_round"])
        snapshot = active_round_snapshot(paths, state)
        if isinstance(snapshot.get("config"), dict):
            config = snapshot["config"]
        state["phase"] = "idle"
        state["active_phase_id"] = None
        state["active_policy_snapshot"] = None
        commit_state(
            paths,
            state,
            "regular_round_closed",
            {"round": round_number},
        )
        report = write_regular_report(paths, config, state)
        atomic_write_json(paths.state, state)
        return {
            "round": round_number,
            "report_rows": len(report["rows"]),
        }


def matching_cards(
    cards: dict[str, dict[str, Any]], reference: str
) -> list[dict[str, Any]]:
    return [
        card
        for sha, card in cards.items()
        if sha == reference or sha.startswith(reference) or reference.startswith(sha)
    ]


def preview_intervention(
    paths: PolicyPaths,
    config: dict[str, Any],
    state: dict[str, Any],
    record: dict[str, Any],
) -> tuple[dict[str, Any], list[str]]:
    round_number = int(state.get("regular_round", 0)) + 1
    events = intervention_core.read_events(paths.interventions)
    before = intervention_core.compiled_policy(
        normalize_policy_config(config),
        events,
        round_number,
    )
    synthetic = copy.deepcopy(record)
    synthetic.update(
        {
            "status": "active",
            "effective_round": round_number,
            "confirmed_revision": intervention_core.current_revision(events) + 1,
        }
    )
    preview_events = [*events, {"record": synthetic}]
    errors: list[str] = []
    try:
        after = intervention_core.compiled_policy(
            normalize_policy_config(config), preview_events, round_number
        )
    except PolicyCoreError as exc:
        after = before
        errors.append(str(exc))
    proposal = record.get("proposal") or {}
    action = str(proposal.get("action") or "")
    active_focuses = {focus["focus_id"]: focus for focus in before["focuses"]}
    target_focus = str(proposal.get("target_focus_id") or "")
    if action in {"replace_focus", "shutdown_focus"} and target_focus not in active_focuses:
        errors.append(f"active focus {target_focus!r} does not exist")
    cards = load_cards(paths)
    if action in {"add_focus", "replace_focus"}:
        focus = proposal.get("focus") or {}
        anchor = str(focus.get("anchor_node") or "")
        if anchor:
            matches = matching_cards(cards, anchor)
            if len(matches) != 1:
                errors.append(
                    f"focus anchor {anchor!r} matched {len(matches)} nodes; provide a unique SHA"
                )
            elif not eligible_card(matches[0]):
                errors.append("focus anchor is not an eligible status=ok research parent")
            else:
                anchor_card = matches[0]
                for feedback in before["feedback"]:
                    target = str(feedback.get("target") or "")
                    if feedback.get("action") == "block_fingerprint" and target == str(
                        (anchor_card.get("validation") or {}).get(
                            "candidate_fingerprint"
                        )
                    ):
                        errors.append("focus anchor fingerprint is blocked")
                    if feedback.get("action") == "block_lineage" and shas_match(
                        target, lineage_root(anchor_card, cards)
                    ):
                        errors.append("focus anchor lineage is blocked")
        signature = (
            normalize_token(anchor),
            canonical_hash(normalize_method_selector(focus.get("method_selector"))),
        )
        for existing in active_focuses.values():
            if action == "replace_focus" and existing["focus_id"] == target_focus:
                continue
            existing_signature = (
                normalize_token(existing.get("anchor_node") or ""),
                canonical_hash(
                    normalize_method_selector(existing.get("method_selector"))
                ),
            )
            if signature == existing_signature and not (
                focus.get("hypothesis_scope")
                and existing.get("hypothesis_scope")
                and focus.get("hypothesis_scope") != existing.get("hypothesis_scope")
            ):
                errors.append(
                    f"focus duplicates {existing['focus_id']}; provide distinct hypothesis_scope"
                )
        blocked_nodes = {
            str(item.get("target"))
            for item in before["feedback"]
            if item.get("action") == "block_node"
        }
        if anchor and any(shas_match(anchor, blocked) for blocked in blocked_nodes):
            errors.append("focus anchor is blocked by an active policy amendment")
    if action in {
        "block_node",
        "block_fingerprint",
        "block_lineage",
        "suppress_tag",
    }:
        target = str(proposal.get("target") or "")
        for focus in active_focuses.values():
            if action == "block_node" and shas_match(
                target, str(focus.get("anchor_node") or "")
            ):
                errors.append(
                    f"amendment conflicts with {focus['focus_id']}; shut it down first"
                )
            anchor_card = matching_card(cards, str(focus.get("anchor_node") or ""))
            if anchor_card is not None and action == "block_fingerprint" and target == str(
                (anchor_card.get("validation") or {}).get("candidate_fingerprint")
            ):
                errors.append(
                    f"amendment conflicts with {focus['focus_id']}; shut it down first"
                )
            if anchor_card is not None and action == "block_lineage" and shas_match(
                target, lineage_root(anchor_card, cards)
            ):
                errors.append(
                    f"amendment conflicts with {focus['focus_id']}; shut it down first"
                )
            if action == "suppress_tag":
                selector_values = flatten_values(
                    normalize_method_selector(focus.get("method_selector"))
                )
                if normalize_token(target) in set(selector_values):
                    errors.append(
                        f"amendment conflicts with required methods of {focus['focus_id']}"
                    )
    if action == "revert_intervention":
        target = str(proposal.get("target_intervention_id") or "")
        records = intervention_core.latest_records(events)
        if target not in records or records[target].get("status") not in {
            "active",
            "confirmed_pending",
        }:
            errors.append("revert target is not an active intervention")
    diff = {
        "policy_revision_before": before["policy_revision"],
        "policy_revision_after": after["policy_revision"],
        "active_focuses_before": [item["focus_id"] for item in before["focuses"]],
        "active_focuses_after": [item["focus_id"] for item in after["focuses"]],
        "autonomous_profile_before": before["config"]["autonomous_profiles"].get(
            str(len(before["focuses"])), []
        ),
        "autonomous_profile_after": after["config"]["autonomous_profiles"].get(
            str(len(after["focuses"])), []
        ),
        "effective_round": round_number,
    }
    return diff, list(dict.fromkeys(errors))


def propose_intervention_command(
    paths: PolicyPaths,
    input_path: Path,
    *,
    author: str | None,
    session_id: str | None,
) -> dict[str, Any]:
    with policy_lock(paths):
        config, state = load_policy(paths)
        raw = read_json(input_path)
        if not isinstance(raw, dict):
            raise PolicyError("intervention proposal input must be a JSON object")
        cards = load_cards(paths)
        raw.setdefault(
            "observed_frontier",
            sorted(str(card.get("node_sha")) for card in cards.values() if eligible_card(card)),
        )
        raw.setdefault("trigger_nodes", [])
        if raw.get("action") in {"boost_tag", "suppress_tag"}:
            raw["target"] = canonical_method(
                raw.get("target"), load_method_aliases(paths)
            )
        if raw.get("action") == "update_method_aliases":
            raw.setdefault("previous_method_aliases", load_method_aliases(paths))
        try:
            record = intervention_core.propose(
                paths.interventions,
                raw,
                author=author,
                session_id=session_id,
                proposed_round=int(state.get("regular_round", 0)),
                graph_sequence=int(state.get("sequence", 0)),
            )
            diff, errors = preview_intervention(paths, config, state, record)
            if errors:
                record = intervention_core.transition(
                    paths.interventions,
                    record["intervention_id"],
                    "needs_clarification",
                    patch={"clarification_reasons": errors, "proposed_diff": diff},
                )
            else:
                record = intervention_core.transition(
                    paths.interventions,
                    record["intervention_id"],
                    "proposed",
                    patch={"proposed_diff": diff},
                    event_type="intervention_previewed",
                )
            intervention_core.render_markdown(
                paths.interventions, paths.interventions_document
            )
            return record
        except PolicyCoreError as exc:
            raise PolicyError(str(exc)) from exc


def clarify_intervention_command(
    paths: PolicyPaths, intervention_id: str, input_path: Path
) -> dict[str, Any]:
    with policy_lock(paths):
        config, state = load_policy(paths)
        patch = read_json(input_path)
        if not isinstance(patch, dict):
            raise PolicyError("clarification input must be a JSON object")
        try:
            record = intervention_core.clarify(
                paths.interventions, intervention_id, patch
            )
            diff, errors = preview_intervention(paths, config, state, record)
            status = "needs_clarification" if errors else "proposed"
            record = intervention_core.transition(
                paths.interventions,
                intervention_id,
                status,
                patch={"clarification_reasons": errors, "proposed_diff": diff},
            )
            intervention_core.render_markdown(
                paths.interventions, paths.interventions_document
            )
            return record
        except PolicyCoreError as exc:
            raise PolicyError(str(exc)) from exc


def confirm_intervention_command(
    paths: PolicyPaths, intervention_id: str
) -> dict[str, Any]:
    with policy_lock(paths):
        config, state = load_policy(paths)
        records = intervention_core.latest_records(
            intervention_core.read_events(paths.interventions)
        )
        record = records.get(intervention_id)
        if record is None:
            raise PolicyError(f"unknown intervention {intervention_id}")
        diff, errors = preview_intervention(paths, config, state, record)
        if errors:
            intervention_core.transition(
                paths.interventions,
                intervention_id,
                "needs_clarification",
                patch={"clarification_reasons": errors, "proposed_diff": diff},
            )
            raise PolicyError("intervention needs clarification: " + "; ".join(errors))
        try:
            confirmed = intervention_core.confirm(
                paths.interventions,
                intervention_id,
                effective_round=int(state.get("regular_round", 0)) + 1,
            )
            intervention_core.render_markdown(
                paths.interventions, paths.interventions_document
            )
            return confirmed
        except PolicyCoreError as exc:
            intervention_core.render_markdown(
                paths.interventions, paths.interventions_document
            )
            raise PolicyError(str(exc)) from exc


def cancel_intervention_command(
    paths: PolicyPaths, intervention_id: str
) -> dict[str, Any]:
    with policy_lock(paths):
        try:
            records = intervention_core.latest_records(
                intervention_core.read_events(paths.interventions)
            )
            record = records.get(intervention_id)
            if record is None:
                raise PolicyError(f"unknown intervention {intervention_id}")
            if record.get("status") not in {
                "proposed",
                "needs_clarification",
                "stale",
            }:
                raise PolicyError(
                    "only proposed, clarification, or stale interventions may be cancelled; "
                    "revert active policy instead"
                )
            record = intervention_core.transition(
                paths.interventions,
                intervention_id,
                "cancelled",
                event_type="intervention_cancelled",
            )
            intervention_core.render_markdown(
                paths.interventions, paths.interventions_document
            )
            return record
        except PolicyCoreError as exc:
            raise PolicyError(str(exc)) from exc


def interventions_command(paths: PolicyPaths) -> dict[str, Any]:
    with policy_lock(paths):
        config, state = load_policy(paths)
        records = intervention_core.latest_records(
            intervention_core.read_events(paths.interventions)
        )
        effective = effective_policy(
            paths, config, int(state.get("regular_round", 0)) + 1
        )
        intervention_core.render_markdown(
            paths.interventions, paths.interventions_document
        )
        return {
            "records": [records[key] for key in sorted(records)],
            "next_round_effective_policy": effective,
        }


def report_command(paths: PolicyPaths, output_dir: Path | None) -> dict[str, Any]:
    with policy_lock(paths):
        config, state = load_policy(paths)
        report = write_regular_report(paths, config, state, output_dir)
        atomic_write_json(paths.state, state)
        return {
            "round": state["regular_round"],
            "rows": len(report["rows"]),
            "output": str(output_dir or state["last_report"]),
        }


def print_json(payload: Any) -> None:
    print(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--repo",
        type=Path,
        help="Repository root; defaults to git rev-parse or the current directory.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    def command(name: str) -> argparse.ArgumentParser:
        sub = subparsers.add_parser(name)
        sub.add_argument("--run-tag", required=True)
        return sub

    command("sync")
    command("begin-round")
    next_parser = command("next")
    next_parser.add_argument("--slot", required=True, type=int)
    bind = command("bind-idea")
    bind.add_argument("--ticket", required=True)
    bind.add_argument("--input", required=True, type=Path)
    bind_intent = command("bind-intent")
    bind_intent.add_argument("--ticket", required=True)
    bind_intent.add_argument("--input", required=True, type=Path)
    verify = command("verify")
    verify.add_argument("--slot", required=True, type=int)
    verify.add_argument("--operator", required=True)
    verify.add_argument("--parent", default="")
    verify.add_argument("--pair-file", type=Path)
    complete = command("complete")
    complete.add_argument("--slot", required=True, type=int)
    complete.add_argument("--node", required=True)
    command("close-round")
    propose_intervention = command("propose-intervention")
    propose_intervention.add_argument("--input", required=True, type=Path)
    propose_intervention.add_argument("--author")
    propose_intervention.add_argument("--session-id")
    clarify_intervention = command("clarify-intervention")
    clarify_intervention.add_argument("--intervention", required=True)
    clarify_intervention.add_argument("--input", required=True, type=Path)
    confirm_intervention = command("confirm-intervention")
    confirm_intervention.add_argument("--intervention", required=True)
    cancel_intervention = command("cancel-intervention")
    cancel_intervention.add_argument("--intervention", required=True)
    command("interventions")
    report = command("report")
    report.add_argument("--output-dir", type=Path)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        validate_run_tag(args.run_tag)
        repo = discover_repo(args.repo)
        paths = PolicyPaths(repo, args.run_tag)
        if args.command == "sync":
            payload = sync_command(paths)
        elif args.command == "begin-round":
            payload = begin_round_command(paths)
        elif args.command == "next":
            payload = next_command(paths, args.slot)
        elif args.command == "bind-idea":
            payload = bind_idea_command(paths, args.ticket, args.input)
        elif args.command == "bind-intent":
            payload = bind_intent_command(paths, args.ticket, args.input)
        elif args.command == "verify":
            payload = verify_command(
                paths, args.slot, args.operator, args.parent, args.pair_file
            )
        elif args.command == "complete":
            payload = complete_command(paths, args.slot, args.node)
        elif args.command == "close-round":
            payload = close_round_command(paths)
        elif args.command == "propose-intervention":
            payload = propose_intervention_command(
                paths,
                args.input,
                author=args.author,
                session_id=args.session_id,
            )
        elif args.command == "clarify-intervention":
            payload = clarify_intervention_command(
                paths, args.intervention, args.input
            )
        elif args.command == "confirm-intervention":
            payload = confirm_intervention_command(paths, args.intervention)
        elif args.command == "cancel-intervention":
            payload = cancel_intervention_command(paths, args.intervention)
        elif args.command == "interventions":
            payload = interventions_command(paths)
        elif args.command == "report":
            payload = report_command(paths, args.output_dir)
        else:
            raise PolicyError(f"unsupported command {args.command}")
        print_json(payload)
        return 0
    except (PolicyError, PolicyCoreError, OSError, ValueError) as exc:
        parser.exit(1, f"graph_policy: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
