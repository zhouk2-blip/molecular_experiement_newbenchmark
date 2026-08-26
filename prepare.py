#!/usr/bin/env python3
"""Prepare the read-only GuacaMol v1 training corpus and shared initialization.

The official file is a standardized, unlabeled ChEMBL SMILES corpus.  This
script verifies the published MD5, canonicalizes and de-duplicates it with
RDKit, then deterministically selects the first ten valid unique molecules.
No task oracle is imported or queried here.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import tempfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable

GUACAMOL_TRAIN_URL = "https://ndownloader.figshare.com/files/13612760"
GUACAMOL_TRAIN_MD5 = "05ad85d871958a05c02ab51a4fde8530"
CANONICALIZATION = (
    "RDKit MolFromSmiles; MolToSmiles(canonical=True,isomericSmiles=True)"
)


class PreparationError(RuntimeError):
    """Raised when the corpus cannot be prepared reproducibly."""


def file_digest(path: Path, algorithm: str) -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, destination: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "HACO-molecular-design/1"})
    with urllib.request.urlopen(request, timeout=60) as response, destination.open("wb") as out:
        shutil.copyfileobj(response, out, length=1024 * 1024)


def rdkit_canonicalizer() -> tuple[Callable[[str], str | None], str]:
    try:
        from rdkit import Chem, rdBase
    except ImportError as exc:
        raise PreparationError(
            "RDKit is required. Run scripts/bootstrap.sh before prepare.py."
        ) from exc

    def canonicalize(smiles: str) -> str | None:
        molecule = Chem.MolFromSmiles(smiles)
        if molecule is None:
            return None
        return Chem.MolToSmiles(molecule, canonical=True, isomericSmiles=True)

    return canonicalize, rdBase.rdkitVersion


def iter_source_smiles(path: Path) -> Iterable[str]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            # The official corpus is one SMILES per line. Accepting a first
            # whitespace-delimited column also makes fixture generation simple.
            yield stripped.split()[0]


def prepare_from_file(
    source: Path,
    out_dir: Path,
    *,
    expected_md5: str | None,
    source_url: str,
    initial_count: int,
    canonicalize: Callable[[str], str | None],
    rdkit_version: str,
) -> dict:
    if initial_count <= 0:
        raise PreparationError("initial_count must be positive")
    actual_md5 = file_digest(source, "md5")
    if expected_md5 and actual_md5.lower() != expected_md5.lower():
        raise PreparationError(
            f"source MD5 mismatch: expected {expected_md5}, got {actual_md5}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="guacamol_prepare_", dir=out_dir) as temp_name:
        temp_dir = Path(temp_name)
        corpus_tmp = temp_dir / "guacamol_v1_train.smiles"
        seen: set[str] = set()
        initial: list[str] = []
        raw_count = valid_count = 0

        with corpus_tmp.open("w", encoding="utf-8", newline="\n") as out:
            for raw_count, smiles in enumerate(iter_source_smiles(source), start=1):
                canonical = canonicalize(smiles)
                if not canonical:
                    continue
                valid_count += 1
                if canonical in seen:
                    continue
                seen.add(canonical)
                out.write(canonical + "\n")
                if len(initial) < initial_count:
                    initial.append(canonical)
                if raw_count % 100_000 == 0:
                    print(
                        f"processed={raw_count} valid={valid_count} unique={len(seen)}",
                        flush=True,
                    )

        if len(initial) != initial_count:
            raise PreparationError(
                f"only {len(initial)} valid unique molecules; need {initial_count}"
            )

        corpus_sha256 = file_digest(corpus_tmp, "sha256")
        initial_payload = {
            "schema_version": 1,
            "selection": "first_valid_unique_after_rdkit_canonicalization",
            "count": initial_count,
            "smiles": initial,
        }
        initial_tmp = temp_dir / "initial_smiles.json"
        initial_tmp.write_text(
            json.dumps(initial_payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        manifest = {
            "schema_version": 1,
            "dataset": "GuacaMol v1 standardized training SMILES",
            "source_url": source_url,
            "source_md5_expected": expected_md5,
            "source_md5_actual": actual_md5,
            "canonical_corpus_sha256": corpus_sha256,
            "canonicalization": CANONICALIZATION,
            "rdkit_version": rdkit_version,
            "raw_nonempty_lines": raw_count,
            "valid_molecules": valid_count,
            "unique_molecules": len(seen),
            "initial_count": initial_count,
            "created_at_utc": datetime.now(timezone.utc).isoformat(),
        }
        manifest_tmp = temp_dir / "manifest.json"
        manifest_tmp.write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

        destinations = {
            corpus_tmp: out_dir / corpus_tmp.name,
            initial_tmp: out_dir / initial_tmp.name,
            manifest_tmp: out_dir / manifest_tmp.name,
        }
        for src, dst in destinations.items():
            os.replace(src, dst)
            dst.chmod(0o444)
    return manifest


def outputs_are_current(out_dir: Path, expected_md5: str | None, initial_count: int) -> bool:
    corpus = out_dir / "guacamol_v1_train.smiles"
    initial = out_dir / "initial_smiles.json"
    manifest_path = out_dir / "manifest.json"
    if not all(path.is_file() and path.stat().st_size > 0 for path in (corpus, initial, manifest_path)):
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        payload = json.loads(initial.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return (
        manifest.get("source_md5_actual") == expected_md5
        and manifest.get("initial_count") == initial_count
        and payload.get("count") == initial_count
        and file_digest(corpus, "sha256") == manifest.get("canonical_corpus_sha256")
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument("--source-file", type=Path)
    parser.add_argument("--source-url", default=GUACAMOL_TRAIN_URL)
    parser.add_argument("--expected-md5")
    parser.add_argument("--initial-count", type=int, default=10)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    expected_md5 = args.expected_md5
    if args.source_file is None and expected_md5 is None:
        expected_md5 = GUACAMOL_TRAIN_MD5

    if not args.force and outputs_are_current(args.out_dir, expected_md5, args.initial_count):
        print(f"prepare: current data found in {args.out_dir}; nothing to do")
        return 0

    canonicalize, rdkit_version = rdkit_canonicalizer()
    if args.source_file is not None:
        source = args.source_file.resolve()
        if not source.is_file():
            raise PreparationError(f"source file does not exist: {source}")
        source_url = f"file://{source}"
        prepare_from_file(
            source,
            args.out_dir,
            expected_md5=expected_md5,
            source_url=source_url,
            initial_count=args.initial_count,
            canonicalize=canonicalize,
            rdkit_version=rdkit_version,
        )
    else:
        with tempfile.TemporaryDirectory(prefix="guacamol_download_") as temp_name:
            source = Path(temp_name) / "guacamol_v1_train.smiles"
            print(f"downloading {args.source_url}")
            download(args.source_url, source)
            prepare_from_file(
                source,
                args.out_dir,
                expected_md5=expected_md5,
                source_url=args.source_url,
                initial_count=args.initial_count,
                canonicalize=canonicalize,
                rdkit_version=rdkit_version,
            )

    print(f"prepare: wrote read-only corpus and initialization to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
