#!/usr/bin/env python3
"""Durable intent record for restart-safe slot finalization."""
from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


SCHEMA_VERSION = 1
PHASES = ("prepared", "artifact_published")


class MarkerError(RuntimeError):
    """A Finalization Marker is missing, malformed, or inconsistent."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Replace one JSON file durably without exposing partial contents."""
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, sort_keys=True, separators=(",", ":"))
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        _fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def atomic_remove(path: Path) -> None:
    path.unlink(missing_ok=True)
    _fsync_directory(path.parent)


def _fsync_directory(directory: Path) -> None:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0)
    descriptor = os.open(directory, flags)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def load_marker(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise MarkerError(f"cannot read Finalization Marker: {path}") from exc
    if not isinstance(payload, dict):
        raise MarkerError("Finalization Marker must be a JSON object")
    return _validate_marker_payload(payload)


def _validate_marker_payload(payload: dict[str, Any]) -> dict[str, Any]:
    required = {
        "schema_version": int,
        "operation": str,
        "phase": str,
        "run_tag": str,
        "slot": int,
        "node_sha": str,
        "status": str,
        "worktree": str,
        "artifact_dir": str,
        "created_at": str,
        "updated_at": str,
    }
    if set(payload) != set(required):
        raise MarkerError("Finalization Marker fields do not match schema version 1")
    for key, expected_type in required.items():
        value = payload[key]
        if not isinstance(value, expected_type) or isinstance(value, bool):
            raise MarkerError(f"Finalization Marker field has wrong type: {key}")
    if payload["schema_version"] != SCHEMA_VERSION:
        raise MarkerError("unsupported Finalization Marker schema version")
    if payload["operation"] != "slot_finalize":
        raise MarkerError("unsupported Finalization Marker operation")
    if payload["phase"] not in PHASES:
        raise MarkerError("unsupported Finalization Marker phase")
    for key in ("run_tag", "node_sha", "status", "worktree", "artifact_dir"):
        if not payload[key] or "\n" in payload[key]:
            raise MarkerError(f"Finalization Marker field is empty or multiline: {key}")
    if payload["slot"] < 0:
        raise MarkerError("Finalization Marker slot must be nonnegative")
    if not re.fullmatch(r"[A-Za-z0-9._-]+", payload["run_tag"]):
        raise MarkerError("Finalization Marker run_tag is malformed")
    if not re.fullmatch(r"[0-9a-f]{4,64}", payload["node_sha"]):
        raise MarkerError("Finalization Marker node_sha is malformed")
    if payload["status"] not in {"ok", "retryable", "crash"}:
        raise MarkerError("Finalization Marker status is malformed")
    if payload["worktree"] != f".worktrees/slot-{payload['slot']}":
        raise MarkerError("Finalization Marker worktree is not the owning slot")
    if payload["artifact_dir"] != (
        f"runs/{payload['run_tag']}/{payload['node_sha']}"
    ):
        raise MarkerError("Finalization Marker artifact target is inconsistent")
    return payload


def begin_marker(path: Path, identity: dict[str, Any]) -> dict[str, Any]:
    identity_fields = {
        "run_tag",
        "slot",
        "node_sha",
        "status",
        "worktree",
        "artifact_dir",
    }
    if set(identity) != identity_fields:
        raise MarkerError("Finalization Marker identity fields are incomplete")
    if path.exists():
        existing = load_marker(path)
        for key, value in identity.items():
            if existing.get(key) != value:
                raise MarkerError(
                    f"existing Finalization Marker disagrees on {key}"
                )
        return existing
    timestamp = utc_now()
    payload = {
        "schema_version": SCHEMA_VERSION,
        "operation": "slot_finalize",
        "phase": "prepared",
        **identity,
        "created_at": timestamp,
        "updated_at": timestamp,
    }
    _validate_marker_payload(payload)
    atomic_write_json(path, payload)
    return payload


def advance_marker(path: Path, phase: str) -> dict[str, Any]:
    payload = load_marker(path)
    current = str(payload["phase"])
    if current == phase:
        return payload
    if current != "prepared" or phase != "artifact_published":
        raise MarkerError(f"invalid Finalization Marker transition: {current} -> {phase}")
    payload["phase"] = phase
    payload["updated_at"] = utc_now()
    atomic_write_json(path, payload)
    return payload


def ready_for_policy(path: Path, repository: Path) -> bool:
    """Purpose: Check whether policy may consume a durable marker.

    Input:
        path: Current-schema Finalization Marker path.
        repository: Repository root used to resolve recorded paths.
    Output:
        True only after artifact publication and worktree removal.
    """
    payload = load_marker(path)
    worktree = repository / payload["worktree"]
    artifact = repository / payload["artifact_dir"]
    return (
        payload["phase"] == "artifact_published"
        and not worktree.exists()
        and not worktree.is_symlink()
        and artifact.is_dir()
        and not artifact.is_symlink()
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    begin = subparsers.add_parser("begin")
    begin.add_argument("path", type=Path)
    begin.add_argument("--run-tag", required=True)
    begin.add_argument("--slot", type=int, required=True)
    begin.add_argument("--node-sha", required=True)
    begin.add_argument("--status", required=True)
    begin.add_argument("--worktree", required=True)
    begin.add_argument("--artifact-dir", required=True)

    validate = subparsers.add_parser("validate")
    validate.add_argument("path", type=Path)
    validate.add_argument("--run-tag", required=True)
    validate.add_argument("--slot", type=int, required=True)

    get = subparsers.add_parser("get")
    get.add_argument("path", type=Path)
    get.add_argument("field")

    advance = subparsers.add_parser("advance")
    advance.add_argument("path", type=Path)
    advance.add_argument("phase", choices=PHASES)

    finish = subparsers.add_parser("finish")
    finish.add_argument("path", type=Path)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    try:
        if args.command == "begin":
            begin_marker(
                args.path,
                {
                    "run_tag": args.run_tag,
                    "slot": args.slot,
                    "node_sha": args.node_sha,
                    "status": args.status,
                    "worktree": args.worktree,
                    "artifact_dir": args.artifact_dir,
                },
            )
        elif args.command == "validate":
            payload = load_marker(args.path)
            if payload["run_tag"] != args.run_tag or payload["slot"] != args.slot:
                raise MarkerError("Finalization Marker belongs to another slot or Campaign")
        elif args.command == "get":
            payload = load_marker(args.path)
            if args.field not in payload:
                raise MarkerError(f"unknown Finalization Marker field: {args.field}")
            print(payload[args.field])
        elif args.command == "advance":
            advance_marker(args.path, args.phase)
        elif args.command == "finish":
            atomic_remove(args.path)
    except MarkerError as exc:
        print(f"finalization-marker: {exc}", file=os.sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
