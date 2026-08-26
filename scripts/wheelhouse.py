#!/usr/bin/env python3
"""Publish and verify content-addressed Candidate wheelhouses."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
from pathlib import Path
from typing import Any


class WheelhouseError(RuntimeError):
    """A dependency or wheelhouse violates the Candidate build policy."""


FORBIDDEN_PACKAGES = {"poli", "poli-core", "tdc", "pytdc"}


def normalized_name(value: str) -> str:
    return re.sub(r"[-_.]+", "-", value).lower()


def wheel_package_name(filename: str) -> str:
    if not filename.endswith(".whl") or "-" not in filename:
        raise WheelhouseError(f"not a wheel filename: {filename}")
    return normalized_name(filename.split("-", 1)[0])


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + f".tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def ingest_wheels(downloads: Path, wheelhouse: Path) -> dict[str, Any]:
    """Atomically add downloaded wheels to objects/index and rewrite manifest."""
    downloads = downloads.resolve()
    wheelhouse = wheelhouse.resolve()
    source_wheels = sorted(downloads.glob("*.whl"))
    if not source_wheels:
        raise WheelhouseError("download directory contains no wheels")

    existing: dict[str, dict[str, Any]] = {}
    manifest_path = wheelhouse / "manifest.json"
    if manifest_path.is_file():
        manifest = verify_wheelhouse(wheelhouse)
        existing = {item["filename"]: item for item in manifest["wheels"]}

    (wheelhouse / "objects").mkdir(parents=True, exist_ok=True)
    (wheelhouse / "index").mkdir(parents=True, exist_ok=True)
    for source in source_wheels:
        package = wheel_package_name(source.name)
        if package in FORBIDDEN_PACKAGES:
            raise WheelhouseError(f"forbidden Candidate package: {package}")
        digest = sha256_file(source)
        size = source.stat().st_size
        item = {
            "filename": source.name,
            "sha256": digest,
            "size": size,
            "object": f"objects/{digest}/{source.name}",
        }
        prior = existing.get(source.name)
        if prior is not None and prior != item:
            raise WheelhouseError(
                f"wheel filename already maps to different content: {source.name}"
            )

        object_path = wheelhouse / item["object"]
        object_path.parent.mkdir(parents=True, exist_ok=True)
        if object_path.exists():
            if sha256_file(object_path) != digest:
                raise WheelhouseError(f"corrupt wheel object: {object_path.name}")
        else:
            temporary = object_path.with_suffix(
                object_path.suffix + f".tmp-{os.getpid()}"
            )
            shutil.copyfile(source, temporary)
            os.replace(temporary, object_path)
            object_path.chmod(0o444)

        index_path = wheelhouse / "index" / source.name
        if index_path.exists():
            if sha256_file(index_path) != digest:
                raise WheelhouseError(f"ambiguous wheel index entry: {source.name}")
        else:
            try:
                os.link(object_path, index_path)
            except OSError:
                temporary_index = index_path.with_suffix(
                    index_path.suffix + f".tmp-{os.getpid()}"
                )
                shutil.copyfile(object_path, temporary_index)
                os.replace(temporary_index, index_path)
            index_path.chmod(0o444)
        existing[source.name] = item

    manifest = {
        "schema_version": 1,
        "wheels": sorted(existing.values(), key=lambda item: item["filename"]),
    }
    write_json_atomic(manifest_path, manifest)
    return verify_wheelhouse(wheelhouse)


def verify_wheelhouse(wheelhouse: Path) -> dict[str, Any]:
    """Return the manifest only when every object and index hash is exact."""
    wheelhouse = wheelhouse.resolve()
    manifest_path = wheelhouse / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise WheelhouseError(f"could not read wheelhouse manifest: {exc}") from exc
    if not isinstance(manifest, dict) or manifest.get("schema_version") != 1:
        raise WheelhouseError("unsupported wheelhouse manifest")
    wheels = manifest.get("wheels")
    if not isinstance(wheels, list):
        raise WheelhouseError("wheelhouse manifest has no wheels list")
    filenames = []
    for item in wheels:
        if not isinstance(item, dict):
            raise WheelhouseError("wheelhouse entry must be an object")
        filename = item.get("filename")
        digest = item.get("sha256")
        relative_object = item.get("object")
        size = item.get("size")
        if (
            not isinstance(filename, str)
            or not isinstance(digest, str)
            or not re.fullmatch(r"[0-9a-f]{64}", digest)
            or relative_object != f"objects/{digest}/{filename}"
            or not isinstance(size, int)
            or size < 0
        ):
            raise WheelhouseError("invalid wheelhouse entry")
        if wheel_package_name(filename) in FORBIDDEN_PACKAGES:
            raise WheelhouseError(f"forbidden Candidate wheel: {filename}")
        for path in (wheelhouse / relative_object, wheelhouse / "index" / filename):
            if (
                not path.is_file()
                or path.stat().st_size != size
                or sha256_file(path) != digest
            ):
                raise WheelhouseError(f"wheelhouse hash mismatch: {filename}")
        filenames.append(filename)
    if len(filenames) != len(set(filenames)):
        raise WheelhouseError("wheelhouse manifest contains duplicate filenames")
    indexed = sorted(path.name for path in (wheelhouse / "index").glob("*.whl"))
    if indexed != sorted(filenames):
        raise WheelhouseError("wheelhouse index and manifest differ")
    return manifest


def verify_lock(lock: Path, wheelhouses: list[Path]) -> dict[str, Any]:
    """Prove that each exactly frozen dependency has a verified wheel."""
    available: set[str] = set()
    manifest_sha256 = []
    for wheelhouse in wheelhouses:
        manifest = verify_wheelhouse(wheelhouse)
        available.update(
            wheel_package_name(item["filename"]) for item in manifest["wheels"]
        )
        manifest_sha256.append(sha256_file(wheelhouse.resolve() / "manifest.json"))
    try:
        lines = lock.resolve().read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise WheelhouseError(f"could not read dependency lock: {exc}") from exc
    locked: set[str] = set()
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = re.fullmatch(r"([A-Za-z0-9_.-]+)==[^\s]+", stripped)
        if match is None:
            raise WheelhouseError(f"dependency lock is not exactly frozen: {stripped}")
        locked.add(normalized_name(match.group(1)))
    forbidden = sorted(locked & FORBIDDEN_PACKAGES)
    if forbidden:
        raise WheelhouseError(
            "dependency lock contains forbidden packages: " + ", ".join(forbidden)
        )
    missing = sorted(locked - available)
    if missing:
        raise WheelhouseError(
            "dependency lock packages absent from wheelhouses: " + ", ".join(missing)
        )
    return {
        "schema_version": 1,
        "locked_packages": sorted(locked),
        "wheelhouse_manifest_sha256": manifest_sha256,
    }


def validate_requirement(value: str) -> str:
    """Accept one public PEP 508 package requirement without URLs or markers."""
    try:
        from packaging.requirements import InvalidRequirement, Requirement
    except ImportError as exc:
        raise WheelhouseError("packaging is required to validate dependencies") from exc
    try:
        requirement = Requirement(value)
    except InvalidRequirement as exc:
        raise WheelhouseError(f"invalid package requirement: {value}") from exc
    package = normalized_name(requirement.name)
    if package in FORBIDDEN_PACKAGES:
        raise WheelhouseError(f"forbidden Candidate package: {package}")
    if requirement.url is not None or requirement.marker is not None:
        raise WheelhouseError("Candidate dependencies must use the public index directly")
    return str(requirement)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    ingest = subparsers.add_parser("ingest")
    ingest.add_argument("downloads", type=Path)
    ingest.add_argument("wheelhouse", type=Path)
    verify = subparsers.add_parser("verify")
    verify.add_argument("wheelhouse", type=Path)
    verify_lock_parser = subparsers.add_parser("verify-lock")
    verify_lock_parser.add_argument("lock", type=Path)
    verify_lock_parser.add_argument("wheelhouses", type=Path, nargs="+")
    validate = subparsers.add_parser("validate-requirement")
    validate.add_argument("requirement")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        if args.command == "ingest":
            payload: Any = ingest_wheels(args.downloads, args.wheelhouse)
        elif args.command == "verify":
            payload = verify_wheelhouse(args.wheelhouse)
        elif args.command == "verify-lock":
            payload = verify_lock(args.lock, args.wheelhouses)
        else:
            payload = {"requirement": validate_requirement(args.requirement)}
    except WheelhouseError as exc:
        print(f"wheelhouse: {exc}", file=os.sys.stderr)
        return 2
    print(json.dumps(payload, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
