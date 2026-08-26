#!/usr/bin/env python3
"""Atomically acquire, inspect, and release campaign execution resources."""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


RUN_TAG_PATTERN = re.compile(r"^[A-Za-z0-9._-]+$")
FORMAL_DEVICE = "cuda"
DEVICES = {FORMAL_DEVICE}
BUSY_EXIT_CODE = 75


class LeaseError(RuntimeError):
    """Resource lease state is invalid or unsafe to modify."""


def read_json(path: Path) -> dict[str, Any]:
    """Purpose: Read one JSON object from disk.

    Input:
        path: JSON file path.
    Output:
        Parsed dictionary.
    """
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise LeaseError(f"{path} must contain a JSON object")
    return payload


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    """Purpose: Replace a JSON file without exposing a partially written value.

    Input:
        path: Destination path.
        payload: Serializable JSON object.
    Output:
        Writes the complete JSON file atomically.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def validate_identity(slot: int, run_tag: str) -> None:
    """Purpose: Reject unsafe slot identifiers and path-like run tags.

    Input:
        slot: Non-negative build-slot number.
        run_tag: Campaign identifier used below runtime directories.
    Output:
        Raises LeaseError when either identifier is unsafe.
    """
    if slot < 0:
        raise LeaseError("slot must be non-negative")
    if not RUN_TAG_PATTERN.fullmatch(run_tag):
        raise LeaseError("run_tag may contain only letters, digits, dot, underscore, hyphen")


def read_device(repo: Path, slot: int) -> str:
    """Purpose: Verify the slot records the Campaign's fixed CUDA device.

    Input:
        repo: Repository root.
        slot: Build-slot number.
    Output:
        ``cuda``.
    """
    path = repo / ".slots" / f"slot-{slot}.device"
    if not path.is_file():
        raise LeaseError(f"missing fixed device record: {path}")
    device = path.read_text(encoding="utf-8").strip()
    if device.startswith("device:"):
        device = device.removeprefix("device:").strip()
    if device != FORMAL_DEVICE:
        raise LeaseError("formal nodes require device=cuda")
    return device


def normalized_profile(campaign: dict[str, Any], device: str) -> dict[str, int]:
    """Purpose: Resolve the fixed CUDA resource profile.

    Input:
        campaign: Campaign configuration object.
        device: Fixed formal execution device; must be ``cuda``.
    Output:
        Validated pool size, CPU, memory, and GPU counts.
    """
    if device != FORMAL_DEVICE:
        raise LeaseError("formal nodes require the CUDA resource profile")
    profiles = campaign.get("resource_profiles") or {}
    raw_profile = profiles.get(device) or {}
    default_pool_size = len(campaign.get("gpus") or [])
    profile = {
        "pool_size": int(raw_profile.get("pool_size", default_pool_size)),
        "cpu_cores": int(raw_profile.get("cpu_cores", 1)),
        "memory_mb": int(raw_profile.get("memory_mb", 0)),
        "gpu_count": int(raw_profile.get("gpu_count", 1)),
        "gpu_memory_mb": int(
            raw_profile.get("gpu_memory_mb", campaign.get("vram_total_mb", 0))
        ),
    }
    if profile["pool_size"] < 0:
        raise LeaseError(f"{device} pool_size must be non-negative")
    if profile["cpu_cores"] < 1:
        raise LeaseError(f"{device} cpu_cores must be positive")
    if profile["memory_mb"] < 0:
        raise LeaseError(f"{device} memory_mb must be non-negative")
    if profile["gpu_memory_mb"] < 0:
        raise LeaseError(f"{device} gpu_memory_mb must be non-negative")
    if profile["gpu_count"] != 1:
        raise LeaseError("cuda gpu_count must be 1")
    return profile


def token_path(repo: Path, run_tag: str, device: str, index: int) -> Path:
    """Purpose: Construct a bounded resource-token directory.

    Input:
        repo: Repository root.
        run_tag: Validated campaign identifier.
        device: ``cuda``.
        index: Non-negative pool index.
    Output:
        Token directory below ``.resources``.
    """
    if device not in DEVICES or index < 0:
        raise LeaseError("invalid resource token identity")
    return repo / ".resources" / run_tag / device / f"resource-{index}"


def lease_path(repo: Path, slot: int) -> Path:
    """Purpose: Locate the lease attached to one build slot.

    Input:
        repo: Repository root.
        slot: Build-slot number.
    Output:
        Lease JSON path.
    """
    return repo / ".slots" / f"slot-{slot}.lease.json"


def owner_matches(path: Path, slot: int, run_tag: str) -> bool:
    """Purpose: Verify that a token belongs to the expected build node.

    Input:
        path: Token owner JSON path.
        slot: Expected build-slot number.
        run_tag: Expected campaign identifier.
    Output:
        True only for an exact owner match.
    """
    if not path.is_file():
        return False
    owner = read_json(path)
    return owner.get("slot") == slot and owner.get("run_tag") == run_tag


def acquisition_lock_path(repo: Path, slot: int, run_tag: str) -> Path:
    """Purpose: Locate the per-build-slot acquisition mutex.

    Input:
        repo: Repository root.
        slot: Build-slot number.
        run_tag: Campaign identifier.
    Output:
        Empty directory used as an atomic mutex.
    """
    return repo / ".slots" / f"slot-{slot}.{run_tag}.acquire.lock"


def acquire_unlocked(repo: Path, slot: int, run_tag: str) -> dict[str, Any] | None:
    """Purpose: Reserve a token while the caller holds the slot mutex.

    Input:
        repo: Repository root.
        slot: Build-slot number requesting execution.
        run_tag: Campaign identifier.
    Output:
        Lease dictionary, or None when the CUDA pool is currently full.
    """
    campaign_path = repo / "runs" / run_tag / "campaign.json"
    if not campaign_path.is_file():
        raise LeaseError(f"missing campaign: {campaign_path}")
    campaign = read_json(campaign_path)
    if campaign.get("schema_version") != 2:
        raise LeaseError("formal Campaign requires schema_version=2")
    if campaign.get("available_devices") != [FORMAL_DEVICE]:
        raise LeaseError("formal Campaign must expose only the CUDA device")
    device = read_device(repo, slot)
    profile = normalized_profile(campaign, device)
    existing_path = lease_path(repo, slot)
    if existing_path.is_file():
        existing = read_json(existing_path)
        index = int(existing.get("resource_index", -1))
        owner_path = token_path(repo, run_tag, device, index) / "owner.json"
        if (
            existing.get("run_tag") == run_tag
            and existing.get("slot") == slot
            and existing.get("device") == device
            and owner_matches(owner_path, slot, run_tag)
        ):
            return existing
        raise LeaseError(f"stale or conflicting lease: {existing_path}")

    gpu_ids = [str(item) for item in campaign.get("gpus") or []]
    if profile["pool_size"] > len(gpu_ids):
        raise LeaseError("CUDA pool_size exceeds the configured GPU inventory")
    enforcement = str(campaign.get("resource_enforcement", ""))
    if enforcement != "slurm-step":
        raise LeaseError("isolated Campaigns require slurm-step enforcement")

    pool_root = repo / ".resources" / run_tag / device
    pool_root.mkdir(parents=True, exist_ok=True)
    for index in range(profile["pool_size"]):
        token = token_path(repo, run_tag, device, index)
        try:
            token.mkdir()
        except FileExistsError:
            continue
        owner_path = token / "owner.json"
        try:
            owner = {
                "run_tag": run_tag,
                "slot": slot,
                "device": device,
                "resource_index": index,
            }
            write_json_atomic(owner_path, owner)
            pool_gpu_id = gpu_ids[index] if index < len(gpu_ids) else None
            lease = {
                "schema_version": 1,
                **owner,
                "resource_id": f"{device}-{index}",
                "gpu_id": None,
                "gpu_pool_id": pool_gpu_id,
                "gpu_count": profile["gpu_count"],
                "gpu_memory_mb": profile["gpu_memory_mb"],
                "cpu_cores": profile["cpu_cores"],
                "memory_mb": profile["memory_mb"],
                "enforcement": enforcement,
                "acquired_at": datetime.now(timezone.utc).isoformat(),
            }
            write_json_atomic(existing_path, lease)
            return lease
        except Exception:
            owner_path.unlink(missing_ok=True)
            token.rmdir()
            raise
    return None


def acquire(repo: Path, slot: int, run_tag: str) -> dict[str, Any] | None:
    """Purpose: Atomically reserve one CUDA execution resource.

    Input:
        repo: Repository root.
        slot: Build-slot number requesting execution.
        run_tag: Campaign identifier.
    Output:
        Lease dictionary, or None when the CUDA pool is currently full.
    """
    validate_identity(slot, run_tag)
    mutex = acquisition_lock_path(repo, slot, run_tag)
    mutex.parent.mkdir(parents=True, exist_ok=True)
    try:
        mutex.mkdir()
    except FileExistsError as exc:
        raise LeaseError(f"lease acquisition already in progress for slot {slot}") from exc
    try:
        return acquire_unlocked(repo, slot, run_tag)
    finally:
        mutex.rmdir()


def release(repo: Path, slot: int, run_tag: str) -> bool:
    """Purpose: Release exactly the token recorded for one build slot.

    Input:
        repo: Repository root.
        slot: Build-slot number.
        run_tag: Campaign identifier.
    Output:
        True when a lease was released, otherwise False for an already-free slot.
    """
    validate_identity(slot, run_tag)
    if acquisition_lock_path(repo, slot, run_tag).exists():
        raise LeaseError(f"cannot release slot {slot} during lease acquisition")
    current_lease_path = lease_path(repo, slot)
    if not current_lease_path.is_file():
        return False
    lease = read_json(current_lease_path)
    if lease.get("slot") != slot or lease.get("run_tag") != run_tag:
        raise LeaseError(f"lease identity mismatch: {current_lease_path}")
    device = str(lease.get("device"))
    index = int(lease.get("resource_index", -1))
    token = token_path(repo, run_tag, device, index)
    owner_path = token / "owner.json"
    if token.exists() and not owner_matches(owner_path, slot, run_tag):
        raise LeaseError(f"resource token owner mismatch: {token}")
    owner_path.unlink(missing_ok=True)
    if token.exists():
        token.rmdir()
    current_lease_path.unlink()
    return True


def reconcile(repo: Path, run_tag: str) -> int:
    """Purpose: Remove pool tokens that have no matching build-slot lease.

    Input:
        repo: Repository root.
        run_tag: Campaign identifier.
    Output:
        Number of orphaned token directories removed.
    """
    validate_identity(0, run_tag)
    removed = 0
    for mutex in (repo / ".slots").glob(f"slot-*.{run_tag}.acquire.lock"):
        if mutex.is_dir():
            mutex.rmdir()
    for current_lease in (repo / ".slots").glob("slot-*.lease.json"):
        try:
            lease = read_json(current_lease)
            if lease.get("run_tag") != run_tag:
                continue
            slot = int(lease.get("slot", -1))
            device = str(lease.get("device"))
            index = int(lease.get("resource_index", -1))
            owner = token_path(repo, run_tag, device, index) / "owner.json"
            matches = owner_matches(owner, slot, run_tag)
        except (LeaseError, json.JSONDecodeError, OSError, TypeError, ValueError):
            matches = False
        if not matches:
            current_lease.unlink(missing_ok=True)
            removed += 1
    for device in sorted(DEVICES):
        pool = repo / ".resources" / run_tag / device
        if not pool.is_dir():
            continue
        for token in pool.glob("resource-*"):
            if not token.is_dir():
                continue
            suffix = token.name.removeprefix("resource-")
            if not suffix.isdigit():
                continue
            owner_path = token / "owner.json"
            try:
                owner = read_json(owner_path)
                slot = int(owner.get("slot", -1))
                expected_lease = lease_path(repo, slot)
                lease = read_json(expected_lease)
                matches = (
                    lease.get("slot") == slot
                    and lease.get("run_tag") == run_tag
                    and lease.get("device") == device
                    and int(lease.get("resource_index", -1)) == int(suffix)
                )
            except (LeaseError, json.JSONDecodeError, OSError, TypeError, ValueError):
                matches = False
            if matches:
                continue
            owner_path.unlink(missing_ok=True)
            for temporary in token.glob("owner.json.tmp-*"):
                temporary.unlink()
            token.rmdir()
            removed += 1
    return removed


def print_fields(lease: dict[str, Any]) -> None:
    """Purpose: Emit stable line-oriented fields for Bash consumers.

    Input:
        lease: Validated lease dictionary.
    Output:
        Six newline-delimited values on stdout.
    """
    values = (
        lease.get("device", ""),
        lease.get("gpu_id") or "",
        lease.get("cpu_cores", ""),
        lease.get("memory_mb", ""),
        lease.get("enforcement", ""),
        lease.get("resource_id", ""),
    )
    print("\n".join(str(value) for value in values))


def main() -> int:
    """Purpose: Provide the resource lease command-line interface.

    Input:
        Command-line action, repository, slot, and run tag.
    Output:
        Prints lease state and returns 75 only when the CUDA pool is full.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("acquire", "release", "fields", "reconcile"))
    parser.add_argument("slot", type=int)
    parser.add_argument("run_tag")
    parser.add_argument("--repo", type=Path, default=Path.cwd())
    args = parser.parse_args()
    repo = args.repo.resolve()
    try:
        if args.action == "acquire":
            lease = acquire(repo, args.slot, args.run_tag)
            if lease is None:
                print(
                    f"CUDA pool busy: slot={args.slot} "
                    f"device={read_device(repo, args.slot)}",
                    file=sys.stderr,
                )
                return BUSY_EXIT_CODE
            print(json.dumps(lease, sort_keys=True))
        elif args.action == "release":
            released = release(repo, args.slot, args.run_tag)
            print(f"released={str(released).lower()}")
        elif args.action == "reconcile":
            removed = reconcile(repo, args.run_tag)
            print(f"orphan_tokens_removed={removed}")
        else:
            path = lease_path(repo, args.slot)
            if not path.is_file():
                raise LeaseError(f"missing lease: {path}")
            lease = read_json(path)
            if lease.get("slot") != args.slot or lease.get("run_tag") != args.run_tag:
                raise LeaseError(f"lease identity mismatch: {path}")
            if lease.get("device") != read_device(repo, args.slot):
                raise LeaseError(f"lease device no longer matches slot {args.slot}")
            print_fields(lease)
    except (LeaseError, json.JSONDecodeError, OSError, TypeError, ValueError) as exc:
        parser.exit(1, f"resource_lease: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
