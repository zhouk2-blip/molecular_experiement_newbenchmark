#!/usr/bin/env python3
"""Deny-only integrity guard for the unattended molecular HACO loop."""
from __future__ import annotations

import json
import re
import sys

PROTECTED_NAMES = {
    "benchmark_tasks.json",
    "contract.md",
    "evaluate.py",
    "prepare.py",
    "program.md",
    "requirements.txt",
    "smiles_method.md",
}
PROTECTED_DIRS = {".claude", "data", "scripts", "tests"}
FORBIDDEN_CANDIDATE_TEXT = (
    r"(?:^|\n)\s*(?:from|import)\s+(?:poli|tdc)\b",
    r"zaleplon_mpo|deco_hop|drd2_docking|median_2|sitagliptin_mpo",
    r"benchmark_tasks\.json|evaluate\.py",
)


def deny(reason: str) -> None:
    sys.stderr.write(f"BLOCKED by molecular HACO guard: {reason}\n")
    raise SystemExit(2)


def normalize(path: str) -> list[str]:
    return [part for part in path.replace("\\", "/").split("/") if part]


def protected(path: str) -> bool:
    parts = normalize(path)
    return bool(parts) and (
        parts[-1] in PROTECTED_NAMES or any(part in PROTECTED_DIRS for part in parts[:-1])
    )


def editable_candidate(path: str) -> bool:
    parts = normalize(path)
    return bool(parts) and parts[-1] == "optimize.py" and ".worktrees" in parts


def validate_candidate_text(value: str) -> None:
    for pattern in FORBIDDEN_CANDIDATE_TEXT:
        if re.search(pattern, value, flags=re.IGNORECASE):
            deny("optimize.py may not contain oracle or task-specific access")


def main() -> None:
    event = json.loads(sys.stdin.read())
    tool = event.get("tool_name", "")
    inputs = event.get("tool_input") or {}

    if tool in {"Edit", "Write", "NotebookEdit", "MultiEdit"}:
        path = inputs.get("file_path") or inputs.get("notebook_path") or ""
        if protected(path):
            deny(f"protected path is read-only: {path}")
        if not editable_candidate(path):
            deny(f"operators may edit only worktree optimize.py: {path}")
        texts = [str(inputs.get("content") or inputs.get("new_string") or "")]
        for edit in inputs.get("edits") or []:
            texts.append(str(edit.get("new_string") or ""))
        validate_candidate_text("\n".join(texts))
        #validate_candidate_text(
            #str(inputs.get("content") or inputs.get("new_string") or "")
        #)

    if tool == "Bash":
        command = inputs.get("command", "") or ""
        if re.search(r"(?:^|[\n;&|])\s*git\s+push\b", command):
            deny("git push is forbidden")
        if re.search(r"(?:python\S*\s+-m\s+pip|pip\S*|uv\s+pip)\s+install\b", command):
            node_venv = re.search(
                r"(?:VIRTUAL_ENV=\S*runs/staging/\.venv|"
                r"runs/staging/\.venv/bin/(?:python|pip))",
                command,
            )
            if not node_venv:
                deny("packages may be installed only into the current node venv")
        if re.search(r">>?\s*\S*(?:benchmark_tasks\.json|evaluate\.py|prepare\.py|contract\.md|program\.md|requirements\.txt|smiles_method\.md)\b", command):
        #if re.search(r">>?\s*\S*(?:benchmark_tasks\.json|evaluate\.py|prepare\.py|contract\.md|program\.md|smiles_method\.md)\b", command):
            deny("redirect into protected file")
        if re.search(r">>?\s*(?:\S*/)?(?:\.claude|data|scripts|tests)/", command):
            deny("redirect into protected directory")
        if re.search(r">>?\s*\S*optimize\.py\b", command):
            deny("write optimize.py through Write/Edit so candidate checks can run")
        for name in PROTECTED_NAMES:
            if re.search(
                r"(?:^|[\n;&|`(])\s*(?:cp|mv|rm|chmod|sed\s+-\S*i)\s+[^\n]*"
                + re.escape(name)
                + r"\b",
                command,
            ):
                deny(f"write-capable command targets protected file: {name}")


try:
    main()
except (json.JSONDecodeError, KeyError, TypeError):
    # Fail open on hook plumbing errors so a malformed hook event cannot deadlock
    # an unattended campaign. The evaluator independently scans candidate code.
    raise SystemExit(0)
