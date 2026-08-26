#!/usr/bin/env python3
"""Validate structured Analyzer output before Candidate finalization."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping


ANALYSIS_SCHEMA_VERSION = 1
ANALYSIS_VERDICTS = {"confirmed", "refuted", "inconclusive", "failure"}
ANALYSIS_FIELDS = {
    "schema_version",
    "verdict",
    "finding",
    "possible_failure_causes",
    "applicability_conditions",
}


class AnalysisContractError(ValueError):
    """Structured Analyzer data violates its published contract."""


def _normalize_string_list(value: Any, field: str) -> list[str]:
    """Purpose: Validate one bounded list of concise Analyzer statements.

    Input:
        value: JSON-like list value.
        field: Field name used in validation errors.
    Output:
        Trimmed, non-empty, single-line strings.
    """
    if not isinstance(value, list):
        raise AnalysisContractError(f"analysis {field} must be an array")
    if len(value) > 10:
        raise AnalysisContractError(f"analysis {field} has too many entries")
    normalized: list[str] = []
    for item in value:
        if not isinstance(item, str) or not item.strip():
            raise AnalysisContractError(
                f"analysis {field} must contain non-empty strings"
            )
        text = item.strip()
        if "\n" in text or "\r" in text:
            raise AnalysisContractError(
                f"analysis {field} entries must be one line"
            )
        normalized.append(text)
    return normalized


def validate_candidate_analysis_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Purpose: Validate and canonicalize one Analyzer result.

    Input:
        payload: Parsed candidate-analysis JSON object.
    Output:
        Canonical analysis safe to persist in a finalized artifact.
    """
    value = dict(payload)
    missing = sorted(ANALYSIS_FIELDS - set(value))
    extras = sorted(set(value) - ANALYSIS_FIELDS)
    if missing:
        raise AnalysisContractError(f"analysis is missing fields: {missing}")
    if extras:
        raise AnalysisContractError(f"analysis has unknown fields: {extras}")
    if value.get("schema_version") != ANALYSIS_SCHEMA_VERSION:
        raise AnalysisContractError(
            f"analysis requires schema_version={ANALYSIS_SCHEMA_VERSION}"
        )
    verdict = str(value.get("verdict") or "")
    if verdict not in ANALYSIS_VERDICTS:
        raise AnalysisContractError(f"unsupported analysis verdict {verdict!r}")
    finding = value.get("finding")
    if not isinstance(finding, str) or not finding.strip():
        raise AnalysisContractError("analysis finding must be a non-empty string")
    finding = finding.strip()
    if "\n" in finding or "\r" in finding:
        raise AnalysisContractError("analysis finding must be one line")
    return {
        "schema_version": ANALYSIS_SCHEMA_VERSION,
        "verdict": verdict,
        "finding": finding,
        "possible_failure_causes": _normalize_string_list(
            value.get("possible_failure_causes"), "possible_failure_causes"
        ),
        "applicability_conditions": _normalize_string_list(
            value.get("applicability_conditions"), "applicability_conditions"
        ),
    }


def load_candidate_analysis(path: Path) -> dict[str, Any]:
    """Purpose: Load validated Analyzer JSON from a Candidate artifact.

    Input:
        path: Analysis JSON path.
    Output:
        Canonical validated analysis.
    """
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AnalysisContractError(f"could not read analysis {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise AnalysisContractError("analysis must be a JSON object")
    return validate_candidate_analysis_payload(payload)


def finding_line(analysis: Mapping[str, Any]) -> str:
    """Purpose: Preserve the concise finding used by commits and reports.

    Input:
        analysis: Validated candidate analysis.
    Output:
        One finding line without the slot-file prefix.
    """
    return f"{analysis['verdict']} — {analysis['finding']}"


def main() -> int:
    """Purpose: Validate one analysis file from the command line.

    Input:
        Command-line path and optional concise-finding flag.
    Output:
        Process status after validation and optional finding text.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", type=Path)
    parser.add_argument("--print-finding", action="store_true")
    args = parser.parse_args()
    try:
        analysis = load_candidate_analysis(args.analysis)
    except AnalysisContractError as exc:
        print(f"analysis-contract: {exc}", file=sys.stderr)
        return 2
    if args.print_finding:
        print(finding_line(analysis))
    else:
        print("ok")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
