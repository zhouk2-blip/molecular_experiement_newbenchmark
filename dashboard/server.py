#!/usr/bin/env python3
"""Serve a read-only live view of one HACO molecular-design campaign."""
from __future__ import annotations

import argparse
import json
import math
import mimetypes
import re
import subprocess
import sys
import time
import webbrowser
from dataclasses import dataclass
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from evaluation_contract import (  # noqa: E402
    BENCHMARK_OBJECTIVES,
    EvaluationContractError,
    validate_candidate_evaluation_payload,
)

TASKS = BENCHMARK_OBJECTIVES
RUN_TAG_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")
SLOT_FILE_PATTERN = re.compile(r"^slot-(\d+)\.state$")
SCORE_PATTERN = re.compile(
    r"\[val_score=([0-9]+(?:\.[0-9]+)?(?:[eE][-+]?[0-9]+)?)\]"
)
FINAL_STATUSES = {"ok", "buggy", "retryable"}
STATIC_DIR = Path(__file__).with_name("static")


@dataclass(frozen=True)
class Check:
    """Purpose: Represent one dashboard consistency finding.

    Input:
        severity: ``error``, ``warning``, or ``info``.
        message: Human-readable finding.
        code: Stable machine-readable identifier.
    Output:
        Immutable check value serializable through ``as_dict``.
    """

    severity: str
    message: str
    code: str

    def as_dict(self) -> dict[str, str]:
        """Purpose: Convert this finding to a JSON-ready object.

        Input:
            No arguments.
        Output:
            Dictionary containing severity, message, and code.
        """
        return {
            "severity": self.severity,
            "message": self.message,
            "code": self.code,
        }


def read_json(path: Path, default: Any = None) -> Any:
    """Purpose: Read JSON without failing the entire live snapshot.

    Input:
        path: JSON file to read.
        default: Value returned for missing, malformed, or unreadable files.
    Output:
        Parsed JSON value or ``default``.
    """
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return default


def read_text(path: Path, default: str = "") -> str:
    """Purpose: Read a small UTF-8 state file safely.

    Input:
        path: Text file to read.
        default: Value returned when the file cannot be read.
    Output:
        Stripped file content or ``default``.
    """
    try:
        return path.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return default


def tail_lines(path: Path, count: int = 40) -> list[str]:
    """Purpose: Return a bounded log tail for the node inspector.

    Input:
        path: Log file path.
        count: Maximum number of physical lines.
    Output:
        At most ``count`` final lines.
    """
    if count <= 0:
        return []
    try:
        with path.open("r", encoding="utf-8", errors="replace") as handle:
            return handle.read().splitlines()[-count:]
    except OSError:
        return []


def run_command(
    command: list[str], *, cwd: Path, timeout: float = 5.0
) -> subprocess.CompletedProcess[str] | None:
    """Purpose: Run one bounded read-only subprocess.

    Input:
        command: Executable and arguments.
        cwd: Working directory.
        timeout: Maximum subprocess duration in seconds.
    Output:
        Completed process, or ``None`` when it cannot be executed.
    """
    try:
        return subprocess.run(
            command,
            cwd=cwd,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=timeout,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None


def git_output(repo: Path, arguments: list[str]) -> str:
    """Purpose: Return stdout from one successful read-only Git command.

    Input:
        repo: Repository or worktree path.
        arguments: Arguments following ``git``.
    Output:
        Stripped stdout, or an empty string on failure.
    """
    result = run_command(["git", *arguments], cwd=repo)
    if result is None or result.returncode != 0:
        return ""
    return result.stdout.strip()


def list_run_tags(repo: Path) -> list[str]:
    """Purpose: Discover campaigns that contain ``campaign.json``.

    Input:
        repo: Repository root.
    Output:
        Run tags ordered by newest campaign file first.
    """
    runs_root = repo / "runs"
    if not runs_root.is_dir():
        return []
    campaigns: list[tuple[float, str]] = []
    for child in runs_root.iterdir():
        campaign = child / "campaign.json"
        if child.is_dir() and campaign.is_file() and RUN_TAG_PATTERN.fullmatch(child.name):
            try:
                modified = campaign.stat().st_mtime
            except OSError:
                modified = 0.0
            campaigns.append((modified, child.name))
    campaigns.sort(reverse=True)
    return [tag for _, tag in campaigns]


def select_run_tag(repo: Path, requested: str | None) -> str | None:
    """Purpose: Resolve the requested or newest available campaign.

    Input:
        repo: Repository root.
        requested: Optional user-selected run tag.
    Output:
        Valid run tag, or ``None`` when no campaign exists.
    """
    if requested:
        if not RUN_TAG_PATTERN.fullmatch(requested):
            return None
        return requested
    tags = list_run_tags(repo)
    return tags[0] if tags else None


def parse_commit_fields(body: str) -> dict[str, str]:
    """Purpose: Parse stable ``key: value`` metadata from a node commit.

    Input:
        body: Full Git commit body.
    Output:
        First value observed for each HACO metadata key.
    """
    allowed = {
        "pair",
        "parent",
        "hypothesis",
        "device",
        "device_reason",
        "finding",
    }
    fields: dict[str, str] = {}
    for line in body.splitlines():
        key, separator, value = line.partition(":")
        normalized = key.strip()
        if separator and normalized in allowed and normalized not in fields:
            fields[normalized] = value.strip()
    return fields


def status_from_subject(subject: str) -> tuple[str, float | None]:
    """Purpose: Convert a HACO commit subject into dashboard status and score.

    Input:
        subject: Git commit subject.
    Output:
        Normalized status and optional validation score.
    """
    score_match = SCORE_PATTERN.search(subject)
    if score_match:
        return "ok", float(score_match.group(1))
    if "[BUGGY]" in subject:
        return "buggy", None
    if "[RETRYABLE]" in subject:
        return "retryable", None
    if "[RUNNING]" in subject:
        return "running", None
    return "unknown", None


def discover_branch_tips(repo: Path, run_tag: str) -> list[dict[str, Any]]:
    """Purpose: Read every candidate branch tip from the shared Git DAG.

    Input:
        repo: Repository root containing ``.git``.
        run_tag: Campaign branch namespace.
    Output:
        One parsed node per unique branch-tip commit.
    """
    reference_output = git_output(
        repo,
        [
            "for-each-ref",
            "--format=%(refname:short)%09%(objectname)",
            f"refs/heads/agent/{run_tag}/",
        ],
    )
    references: dict[str, list[str]] = {}
    for line in reference_output.splitlines():
        branch, separator, sha = line.partition("\t")
        if separator and sha:
            references.setdefault(sha.strip(), []).append(branch.strip())
    if not references:
        return []

    record_format = "%H%x1f%h%x1f%P%x1f%s%x1f%B%x1e"
    history = git_output(
        repo,
        ["show", "-s", f"--format={record_format}", *references.keys()],
    )
    nodes: list[dict[str, Any]] = []
    for record in history.split("\x1e"):
        record = record.strip()
        if not record:
            continue
        parts = record.split("\x1f", 4)
        if len(parts) != 5:
            continue
        sha, short_sha, git_parents, subject, body = (part.strip() for part in parts)
        fields = parse_commit_fields(body)
        status, score = status_from_subject(subject)
        operator = subject.partition(":")[0].strip().lower() or "unknown"
        nodes.append(
            {
                "id": sha,
                "short_id": short_sha,
                "branches": sorted(references.get(sha, [])),
                "parent": fields.get("parent") or None,
                "git_parents": git_parents.split(),
                "operator": operator,
                "status": status,
                "score": score,
                "subject": subject,
                **fields,
            }
        )
    return nodes


def find_artifact_dir(repo: Path, run_tag: str, sha: str) -> Path | None:
    """Purpose: Locate a finalized node directory named by a short Git SHA.

    Input:
        repo: Repository root.
        run_tag: Campaign name.
        sha: Full or abbreviated candidate SHA.
    Output:
        Matching artifact directory, or ``None``.
    """
    run_root = repo / "runs" / run_tag
    if not run_root.is_dir():
        return None
    matches = [
        child
        for child in run_root.iterdir()
        if child.is_dir()
        and len(child.name) >= 4
        and (sha.startswith(child.name) or child.name.startswith(sha))
    ]
    if not matches:
        return None
    return max(matches, key=lambda path: len(path.name))


def normalized_tasks(summary: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Purpose: Return five stable task rows in benchmark order.

    Input:
        summary: Optional evaluator summary object.
    Output:
        Task dictionaries with missing tasks represented explicitly.
    """
    raw_tasks = summary.get("tasks", []) if isinstance(summary, dict) else []
    by_name = {
        task.get("task"): task
        for task in raw_tasks
        if isinstance(task, dict) and isinstance(task.get("task"), str)
    }
    return [
        {
            "task": task_name,
            "status": "missing",
            **(by_name.get(task_name) or {}),
        }
        for task_name in TASKS
    ]


def finite_number(value: Any) -> float | None:
    """Purpose: Normalize a JSON value to a finite float.

    Input:
        value: Arbitrary JSON-compatible value.
    Output:
        Finite float or ``None``.
    """
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def validate_node(node: dict[str, Any]) -> list[Check]:
    """Purpose: Check finalized node metadata and evaluator invariants.

    Input:
        node: Dashboard node with attached artifacts.
    Output:
        Consistency findings for display in the inspector.
    """
    checks: list[Check] = []
    status = node["status"]
    artifact_dir = node.get("artifact_dir")
    summary = node.get("summary")
    if status in FINAL_STATUSES and not artifact_dir:
        checks.append(
            Check("error", "Finalized Git node has no artifact directory.", "artifact_missing")
        )
        return checks
    contract_error = node.get("evaluation_contract_error")
    if contract_error:
        checks.append(
            Check(
                "error",
                f"summary.json violates the Evaluation Contract: {contract_error}",
                "evaluation_contract",
            )
        )
        return checks
    if status != "ok":
        return checks
    if not isinstance(summary, dict):
        checks.append(Check("error", "Successful node has no summary.json.", "summary_missing"))
        return checks

    if summary.get("status") != "ok":
        checks.append(
            Check("error", "Git status is successful but summary status is not ok.", "status_mismatch")
        )
    if summary.get("standard") is not True:
        checks.append(
            Check("error", "Successful node is not marked as a standard evaluation.", "nonstandard")
        )
    if summary.get("total_oracle_evaluations") != 1500:
        checks.append(
            Check(
                "error",
                "A successful full node must contain exactly 1500 oracle evaluations.",
                "oracle_budget",
            )
        )

    summary_score = finite_number(summary.get("val_score"))
    git_score = finite_number(node.get("score"))
    if summary_score is None:
        checks.append(Check("error", "summary.json has no finite val_score.", "score_missing"))
    elif git_score is not None and abs(summary_score - git_score) > 1e-9:
        checks.append(
            Check("error", "Git subject score does not match summary.json.", "score_mismatch")
        )

    tasks = node.get("tasks") or []
    successful_scores = [
        finite_number(task.get("final_top1"))
        for task in tasks
        if task.get("status") == "ok"
    ]
    successful_scores = [score for score in successful_scores if score is not None]
    if len(successful_scores) != len(TASKS):
        checks.append(Check("error", "Not all five task results are successful.", "task_incomplete"))
    elif summary_score is not None:
        task_mean = sum(successful_scores) / len(successful_scores)
        if abs(task_mean - summary_score) > 1e-9:
            checks.append(
                Check("error", "val_score does not equal the five-task mean.", "mean_mismatch")
            )

    allocation = node.get("resource_allocation") or {}
    usage = node.get("resource_usage") or {}
    allocated_device = allocation.get("device")
    used_device = usage.get("device")
    if allocated_device and used_device and allocated_device != used_device:
        checks.append(
            Check("error", "Allocated and recorded execution devices differ.", "device_mismatch")
        )
    return checks


def attach_artifacts(repo: Path, run_tag: str, node: dict[str, Any]) -> None:
    """Purpose: Attach evaluator outputs and validation checks to one Git node.

    Input:
        repo: Repository root.
        run_tag: Campaign identifier.
        node: Mutable node dictionary.
    Output:
        Mutates ``node`` with artifact metadata, tasks, and checks.
    """
    artifact_dir = find_artifact_dir(repo, run_tag, node["id"])
    node["artifact_dir"] = str(artifact_dir.relative_to(repo)) if artifact_dir else None
    summary = read_json(artifact_dir / "summary.json", None) if artifact_dir else None
    node_card = read_json(artifact_dir / "node.json", {}) if artifact_dir else {}
    node["method_references"] = (
        node_card.get("method_references", [])
        if isinstance(node_card, dict)
        else []
    )
    card_validation = (
        node_card.get("validation", {}) if isinstance(node_card, dict) else {}
    )
    node["research_trust"] = (
        "trusted isolated result"
        if card_validation.get("trusted_execution") is True
        else "not recorded"
    )
    node["summary"] = summary
    node["evaluation_contract_error"] = None
    campaign = read_json(repo / "runs" / run_tag / "campaign.json", {})
    if artifact_dir:
        try:
            if not isinstance(campaign, dict) or campaign.get("schema_version") != 2:
                raise EvaluationContractError("Campaign requires schema_version=2")
            if not isinstance(summary, dict):
                raise EvaluationContractError("summary must be an object")
            validate_candidate_evaluation_payload(summary)
        except EvaluationContractError as exc:
            node["evaluation_contract_error"] = str(exc)
    trusted_summary = (
        summary if node["evaluation_contract_error"] is None else None
    )
    node["tasks"] = normalized_tasks(trusted_summary)
    node["resource_allocation"] = (
        read_json(artifact_dir / "resource_allocation.json", {}) if artifact_dir else {}
    )
    node["resource_usage"] = (
        read_json(artifact_dir / "resource_usage.json", {}) if artifact_dir else {}
    )
    if node.get("score") is None and isinstance(trusted_summary, dict):
        node["score"] = finite_number(trusted_summary.get("val_score"))
    node["checks"] = [check.as_dict() for check in validate_node(node)]


def slot_value(slots_root: Path, slot: int, suffix: str) -> str:
    """Purpose: Read and normalize one line-oriented slot metadata value.

    Input:
        slots_root: ``.slots`` directory.
        slot: Build-slot number.
        suffix: Metadata file suffix such as ``device``.
    Output:
        Value with an optional ``suffix:`` prefix removed.
    """
    value = read_text(slots_root / f"slot-{slot}.{suffix}")
    prefix = f"{suffix}:"
    return value[len(prefix) :].strip() if value.startswith(prefix) else value


def discover_slots(repo: Path, run_tag: str, campaign: dict[str, Any]) -> list[dict[str, Any]]:
    """Purpose: Build a live view of every configured build slot.

    Input:
        repo: Repository root.
        run_tag: Campaign identifier.
        campaign: Parsed campaign configuration.
    Output:
        Slot state, metadata, lease, and consistency checks.
    """
    slots_root = repo / ".slots"
    configured = campaign.get("build_slots", campaign.get("n_slots", 0))
    try:
        count = max(0, int(configured))
    except (TypeError, ValueError):
        count = 0
    discovered_numbers = {
        int(match.group(1))
        for path in slots_root.glob("slot-*.state")
        if (match := SLOT_FILE_PATTERN.fullmatch(path.name))
    }
    slot_numbers = sorted(set(range(count)) | discovered_numbers)
    slots: list[dict[str, Any]] = []
    for slot in slot_numbers:
        state = read_text(slots_root / f"slot-{slot}.state", "idle")
        lease = read_json(slots_root / f"slot-{slot}.lease.json", None)
        worktree = repo / ".worktrees" / f"slot-{slot}"
        node_id = git_output(worktree, ["rev-parse", "HEAD"]) if worktree.is_dir() else ""
        checks: list[Check] = []
        expects_lease = state in {"leased", "smoke_passed", "running"}
        if expects_lease and not lease:
            checks.append(Check("error", f"State {state} requires an execution lease.", "lease_missing"))
        if state in {"building", "ready", "parsed", "idle"} and lease:
            checks.append(
                Check("warning", f"State {state} still has an execution lease.", "lease_orphan")
            )
        if state != "idle" and not worktree.is_dir():
            checks.append(Check("warning", "Active slot has no worktree.", "worktree_missing"))
        device = slot_value(slots_root, slot, "device")
        if lease and device and lease.get("device") != device:
            checks.append(
                Check("error", "Device decision and lease device differ.", "slot_device_mismatch")
            )
        slots.append(
            {
                "slot": slot,
                "state": state,
                "node_id": node_id or None,
                "node_short_id": node_id[:12] if node_id else None,
                "worktree_exists": worktree.is_dir(),
                "pair": slot_value(slots_root, slot, "pair"),
                "hypothesis": slot_value(slots_root, slot, "hypothesis"),
                "device": device or None,
                "device_reason": slot_value(slots_root, slot, "device_reason"),
                "finding": slot_value(slots_root, slot, "finding"),
                "lease": lease,
                "checks": [check.as_dict() for check in checks],
            }
        )
    return slots


def resource_summary(
    campaign: dict[str, Any], slots: list[dict[str, Any]]
) -> dict[str, dict[str, Any]]:
    """Purpose: Summarize the Campaign's CUDA token pool.

    Input:
        campaign: Campaign resource configuration.
        slots: Live slot values with optional leases.
    Output:
        Capacity, usage, and owners for the CUDA pool.
    """
    profiles = campaign.get("resource_profiles") or {}
    result: dict[str, dict[str, Any]] = {}
    for device in ("cuda",):
        raw_profile = profiles.get(device) or {}
        default_capacity = len(campaign.get("gpus") or [])
        try:
            capacity = int(raw_profile.get("pool_size", default_capacity))
        except (TypeError, ValueError):
            capacity = 0
        owners = [
            {
                "slot": slot["slot"],
                "resource_id": slot["lease"].get("resource_id"),
                "gpu_id": slot["lease"].get("gpu_id"),
            }
            for slot in slots
            if isinstance(slot.get("lease"), dict)
            and slot["lease"].get("device") == device
        ]
        result[device] = {
            "capacity": capacity,
            "used": len(owners),
            "available": max(0, capacity - len(owners)),
            "profile": raw_profile,
            "owners": owners,
        }
    return result


def best_path(nodes: list[dict[str, Any]]) -> tuple[str | None, set[str]]:
    """Purpose: Find the highest-scoring node and its recorded ancestry.

    Input:
        nodes: Candidate nodes.
    Output:
        Best node ID and the IDs on its parent path.
    """
    scored = [node for node in nodes if finite_number(node.get("score")) is not None]
    if not scored:
        return None, set()
    best = max(scored, key=lambda node: float(node["score"]))
    aliases: dict[str, str] = {}
    for node in nodes:
        aliases[node["id"]] = node["id"]
        aliases[node["short_id"]] = node["id"]
    by_id = {node["id"]: node for node in nodes}
    path: set[str] = set()
    current: str | None = best["id"]
    while current and current not in path:
        path.add(current)
        parent = by_id.get(current, {}).get("parent")
        current = aliases.get(parent, parent) if parent else None
        if current not in by_id:
            break
    return best["id"], path


def normalize_parents(nodes: list[dict[str, Any]]) -> None:
    """Purpose: Resolve abbreviated parent SHAs to the dashboard node IDs.

    Input:
        nodes: Mutable candidate node dictionaries.
    Output:
        Mutates every parent to a full node ID or ``root``.
    """
    aliases: dict[str, str] = {}
    for node in nodes:
        aliases[node["id"]] = node["id"]
        aliases[node["short_id"]] = node["id"]
    for node in nodes:
        parent = node.get("parent")
        if parent:
            exact = aliases.get(parent)
            if exact is None:
                exact = next(
                    (
                        candidate["id"]
                        for candidate in nodes
                        if candidate["id"].startswith(parent)
                        or parent.startswith(candidate["short_id"])
                    ),
                    None,
                )
            node["parent"] = exact or "root"
        else:
            node["parent"] = "root"


def read_events(repo: Path, run_tag: str, count: int = 60) -> list[dict[str, Any]]:
    """Purpose: Parse recent campaign completion and subagent events.

    Input:
        repo: Repository root.
        run_tag: Campaign identifier.
        count: Maximum recent lines to return.
    Output:
        Newest-first event objects.
    """
    event_path = repo / ".slots" / "events.log"
    events: list[dict[str, Any]] = []
    for line in tail_lines(event_path, count * 3):
        if line.startswith("run_tag="):
            fields = dict(
                token.split("=", 1)
                for token in line.split()
                if "=" in token
            )
            if fields.get("run_tag") != run_tag:
                continue
            events.append({"type": "worker_complete", "raw": line, **fields})
        elif line.startswith("subagent_stop"):
            _, _, epoch = line.partition(" ")
            events.append({"type": "subagent_stop", "raw": line, "epoch": epoch})
    return list(reversed(events[-count:]))


def collect_snapshot(repo: Path, requested_run_tag: str | None) -> dict[str, Any]:
    """Purpose: Aggregate Git, slot, lease, and evaluator state for the UI.

    Input:
        repo: HACO repository root.
        requested_run_tag: Optional campaign selected by the browser.
    Output:
        Complete JSON-serializable live snapshot.
    """
    run_tags = list_run_tags(repo)
    run_tag = select_run_tag(repo, requested_run_tag)
    generated_at = datetime.now(timezone.utc).isoformat()
    if run_tag is None:
        return {
            "schema_version": 1,
            "generated_at": generated_at,
            "repo": str(repo),
            "run_tags": run_tags,
            "run_tag": None,
            "git_available": bool(git_output(repo, ["rev-parse", "--git-dir"])),
            "campaign": {},
            "overview": {
                "nodes": 0,
                "best_score": None,
                "running_nodes": 0,
                "active_leases": 0,
                "issues": 1,
            },
            "nodes": [],
            "slots": [],
            "resources": {},
            "events": [],
            "issues": [
                {
                    "severity": "info",
                    "code": "campaign_missing",
                    "message": "No runs/<run-tag>/campaign.json is available yet.",
                }
            ],
        }

    campaign = read_json(repo / "runs" / run_tag / "campaign.json", {})
    if not isinstance(campaign, dict):
        campaign = {}
    nodes = discover_branch_tips(repo, run_tag)
    normalize_parents(nodes)
    for node in nodes:
        attach_artifacts(repo, run_tag, node)
    best_id, winning_path = best_path(nodes)
    for node in nodes:
        node["on_best_path"] = node["id"] in winning_path
        node["is_best"] = node["id"] == best_id

    slots = discover_slots(repo, run_tag, campaign)
    resources = resource_summary(campaign, slots)
    issues: list[dict[str, Any]] = []
    for node in nodes:
        for check in node["checks"]:
            issues.append(
                {
                    **check,
                    "scope": "node",
                    "node_id": node["id"],
                    "label": node["short_id"],
                }
            )
    for slot in slots:
        for check in slot["checks"]:
            issues.append(
                {
                    **check,
                    "scope": "slot",
                    "slot": slot["slot"],
                    "label": f"slot-{slot['slot']}",
                }
            )
    if not git_output(repo, ["rev-parse", "--git-dir"]):
        issues.append(
            {
                "severity": "error",
                "code": "git_missing",
                "message": "Repository metadata is unavailable; the research DAG cannot be read.",
                "scope": "repository",
                "label": "git",
            }
        )

    scores = [float(node["score"]) for node in nodes if finite_number(node.get("score")) is not None]
    return {
        "schema_version": 1,
        "generated_at": generated_at,
        "repo": str(repo),
        "run_tags": run_tags,
        "run_tag": run_tag,
        "git_available": bool(git_output(repo, ["rev-parse", "--git-dir"])),
        "campaign": campaign,
        "overview": {
            "nodes": len(nodes),
            "best_score": max(scores) if scores else None,
            "running_nodes": sum(node["status"] == "running" for node in nodes),
            "active_leases": sum(bool(slot.get("lease")) for slot in slots),
            "issues": len(issues),
        },
        "best_node_id": best_id,
        "nodes": nodes,
        "slots": slots,
        "resources": resources,
        "events": read_events(repo, run_tag),
        "issues": issues,
    }


def collect_node_detail(repo: Path, run_tag: str, node_id: str) -> dict[str, Any] | None:
    """Purpose: Load bounded logs and artifacts for one selected candidate.

    Input:
        repo: Repository root.
        run_tag: Campaign identifier.
        node_id: Full or abbreviated candidate SHA.
    Output:
        Detailed node object, or ``None`` when the node is unknown.
    """
    nodes = discover_branch_tips(repo, run_tag)
    node = next(
        (
            candidate
            for candidate in nodes
            if candidate["id"] == node_id
            or candidate["id"].startswith(node_id)
            or node_id.startswith(candidate["short_id"])
        ),
        None,
    )
    if node is None:
        return None
    attach_artifacts(repo, run_tag, node)
    artifact_relative = node.get("artifact_dir")
    if artifact_relative:
        artifact = repo / artifact_relative
        node["logs"] = {
            "run": tail_lines(artifact / "run.log", 60),
            "prepare": tail_lines(artifact / "candidate_prepare.log", 30),
            "optimizer": {
                task: tail_lines(artifact / "logs" / f"{task}.log", 20)
                for task in TASKS
            },
        }
    else:
        node["logs"] = {"run": [], "prepare": [], "optimizer": {}}
    return node


class DashboardHandler(BaseHTTPRequestHandler):
    """Serve static dashboard assets and read-only campaign APIs."""

    server_version = "HACODashboard/1.0"

    @property
    def dashboard_server(self) -> "DashboardHTTPServer":
        """Purpose: Return the typed HTTP server instance.

        Input:
            No arguments.
        Output:
            Server carrying repository and run-tag configuration.
        """
        return self.server  # type: ignore[return-value]

    def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
        """Purpose: Route one browser GET request.

        Input:
            Request path and query from ``BaseHTTPRequestHandler``.
        Output:
            JSON API response or a static dashboard asset.
        """
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        if parsed.path == "/api/runs":
            self.send_json({"run_tags": list_run_tags(self.dashboard_server.repo)})
            return
        if parsed.path == "/api/state":
            requested = query.get("run_tag", [self.dashboard_server.run_tag])[0]
            self.send_json(collect_snapshot(self.dashboard_server.repo, requested))
            return
        if parsed.path == "/api/node":
            run_tag = query.get("run_tag", [self.dashboard_server.run_tag or ""])[0]
            node_id = query.get("node_id", [""])[0]
            if not RUN_TAG_PATTERN.fullmatch(run_tag) or not node_id:
                self.send_error(HTTPStatus.BAD_REQUEST, "run_tag and node_id are required")
                return
            detail = collect_node_detail(self.dashboard_server.repo, run_tag, node_id)
            if detail is None:
                self.send_error(HTTPStatus.NOT_FOUND, "candidate node not found")
                return
            self.send_json(detail)
            return
        self.send_static(parsed.path)

    def send_json(self, payload: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        """Purpose: Send one UTF-8 JSON response.

        Input:
            payload: JSON-serializable value.
            status: HTTP response status.
        Output:
            Writes headers and response bytes.
        """
        encoded = json.dumps(
            payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(encoded)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(encoded)

    def send_static(self, request_path: str) -> None:
        """Purpose: Serve a dashboard asset without path traversal.

        Input:
            request_path: URL path.
        Output:
            Static file response or HTTP error.
        """
        relative = "index.html" if request_path in {"", "/"} else unquote(request_path).lstrip("/")
        candidate = (STATIC_DIR / relative).resolve()
        try:
            candidate.relative_to(STATIC_DIR.resolve())
        except ValueError:
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        if not candidate.is_file():
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        content = candidate.read_bytes()
        content_type, _ = mimetypes.guess_type(candidate.name)
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type or "application/octet-stream")
        self.send_header("Content-Length", str(len(content)))
        self.send_header(
            "Cache-Control",
            "no-cache" if candidate.name == "index.html" else "public, max-age=60",
        )
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, format_string: str, *args: Any) -> None:
        """Purpose: Emit compact timestamped HTTP diagnostics.

        Input:
            format_string: Base handler message format.
            args: Format arguments.
        Output:
            Writes one line to stderr.
        """
        timestamp = time.strftime("%H:%M:%S")
        sys.stderr.write(f"[{timestamp}] {self.address_string()} {format_string % args}\n")


class DashboardHTTPServer(ThreadingHTTPServer):
    """Threaded server carrying immutable dashboard configuration."""

    daemon_threads = True

    def __init__(
        self,
        address: tuple[str, int],
        repo: Path,
        run_tag: str | None,
    ) -> None:
        """Purpose: Create one dashboard HTTP server.

        Input:
            address: Host and port.
            repo: HACO repository root.
            run_tag: Optional default campaign.
        Output:
            Initialized threaded HTTP server.
        """
        self.repo = repo
        self.run_tag = run_tag
        super().__init__(address, DashboardHandler)


def parse_args() -> argparse.Namespace:
    """Purpose: Parse dashboard server command-line options.

    Input:
        Process command line.
    Output:
        Parsed repository, campaign, network, and browser options.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path(__file__).parents[1])
    parser.add_argument("--run-tag")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", dest="open_browser")
    return parser.parse_args()


def main() -> int:
    """Purpose: Start the read-only HACO dashboard.

    Input:
        Command-line options from ``parse_args``.
    Output:
        Serves until interrupted and returns zero on clean shutdown.
    """
    args = parse_args()
    repo = args.repo.resolve()
    if not repo.is_dir():
        raise SystemExit(f"dashboard: repository does not exist: {repo}")
    if args.run_tag and not RUN_TAG_PATTERN.fullmatch(args.run_tag):
        raise SystemExit("dashboard: invalid run tag")
    if not 0 < args.port < 65536:
        raise SystemExit("dashboard: port must be between 1 and 65535")

    server = DashboardHTTPServer((args.host, args.port), repo, args.run_tag)
    host, port = server.server_address[:2]
    url = f"http://{host}:{port}/"
    print(f"HACO dashboard: {url}")
    print(f"Repository: {repo}")
    print("Mode: read-only; press Ctrl+C to stop")
    if args.open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        print("\nDashboard stopped.")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
