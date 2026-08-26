"""Typed, schema-validated outputs for Candidate Evaluations."""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Sequence


EVALUATION_SCHEMA_VERSION = 1
STANDARD_BENCHMARK_SUITE = "POLI/PMO Hard-Five Benchmark"
BENCHMARK_OBJECTIVES = (
    "zaleplon_mpo",
    "deco_hop",
    "drd2_docking",
    "median_2",
    "sitagliptin_mpo",
)
_SCHEMA_ROOT = Path(__file__).with_name("schemas")


class EvaluationContractError(ValueError):
    """An Evaluator result violates its published data contract."""


@dataclass(frozen=True)
class ObjectiveResult:
    """One validated Objective result with status-dependent JSON fields."""

    _payload: Mapping[str, Any]

    def __post_init__(self) -> None:
        normalized = copy.deepcopy(dict(self._payload))
        validate_objective_result_payload(normalized)
        object.__setattr__(self, "_payload", MappingProxyType(normalized))

    @classmethod
    def success(
        cls,
        *,
        task: str,
        seed: int,
        oracle_calls: int,
        initial_top1: float,
        final_top1: float,
        auc: float,
        accepted_attempts: int,
        invalid_attempts: int,
        duplicate_attempts: int,
        budget_full_attempts: int,
        oracle_seconds: float,
        wall_seconds: float,
        trajectory: str,
    ) -> ObjectiveResult:
        counts = (
            accepted_attempts,
            invalid_attempts,
            duplicate_attempts,
            budget_full_attempts,
        )
        if any(not _is_nonnegative_integer(value) for value in counts):
            raise EvaluationContractError("proposal counters must be nonnegative integers")
        proposal_attempts = sum(counts)
        if proposal_attempts == 0:
            raise EvaluationContractError(
                "a successful Objective must record at least one proposal attempt"
            )
        payload = {
            "schema_version": EVALUATION_SCHEMA_VERSION,
            "status": "ok",
            "task": task,
            "seed": seed,
            "oracle_calls": oracle_calls,
            "initial_top1": initial_top1,
            "final_top1": final_top1,
            "improvement": round(final_top1 - initial_top1, 15),
            "auc": auc,
            "proposal_attempts": proposal_attempts,
            "accepted_attempts": accepted_attempts,
            "invalid_attempts": invalid_attempts,
            "duplicate_attempts": duplicate_attempts,
            "budget_full_attempts": budget_full_attempts,
            "validity": (proposal_attempts - invalid_attempts) / proposal_attempts,
            "duplicate_rate": duplicate_attempts / proposal_attempts,
            "valid_rate": accepted_attempts / proposal_attempts,
            "oracle_seconds": oracle_seconds,
            "wall_seconds": wall_seconds,
            "trajectory": trajectory,
        }
        return cls.from_dict(payload)

    @classmethod
    def failure(
        cls,
        *,
        status: str,
        error_kind: str,
        error: str,
        task: str,
        seed: int,
        oracle_calls: int,
        wall_seconds: float,
        trajectory: str,
    ) -> ObjectiveResult:
        payload = {
            "schema_version": EVALUATION_SCHEMA_VERSION,
            "status": status,
            "error_kind": error_kind,
            "error": error,
            "task": task,
            "seed": seed,
            "oracle_calls": oracle_calls,
            "wall_seconds": wall_seconds,
            "trajectory": trajectory,
        }
        return cls.from_dict(payload)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ObjectiveResult:
        return cls(payload)

    @property
    def status(self) -> str:
        return str(self._payload["status"])

    @property
    def task(self) -> str:
        return str(self._payload["task"])

    @property
    def oracle_calls(self) -> int:
        return int(self._payload["oracle_calls"])

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(dict(self._payload))


@dataclass(frozen=True)
class CandidateEvaluationResult:
    """One validated Candidate result across the complete Benchmark Suite."""

    _payload: Mapping[str, Any]

    def __post_init__(self) -> None:
        normalized = copy.deepcopy(dict(self._payload))
        validate_candidate_evaluation_payload(normalized)
        object.__setattr__(self, "_payload", MappingProxyType(normalized))

    @classmethod
    def from_objectives(
        cls,
        *,
        suite: str,
        standard: bool,
        seed: int,
        budget_per_task: int,
        initial_evaluations: int,
        objectives: Sequence[ObjectiveResult],
        wall_seconds: float,
    ) -> CandidateEvaluationResult:
        objective_payloads = [objective.to_dict() for objective in objectives]
        statuses = [objective.status for objective in objectives]
        if "retryable" in statuses:
            status = "retryable"
        elif "buggy" in statuses:
            status = "buggy"
        else:
            status = "ok"
        val_score = (
            round(
                sum(float(item["final_top1"]) for item in objective_payloads)
                / len(objective_payloads),
                15,
            )
            if status == "ok" and objective_payloads
            else None
        )
        payload = {
            "schema_version": EVALUATION_SCHEMA_VERSION,
            "suite": suite,
            "status": status,
            "standard": standard,
            "seed": seed,
            "budget_per_task": budget_per_task,
            "initial_evaluations": initial_evaluations,
            "total_oracle_evaluations": sum(
                objective.oracle_calls for objective in objectives
            ),
            "val_score": val_score,
            "tasks": objective_payloads,
            "wall_seconds": wall_seconds,
        }
        return cls.from_dict(payload)

    @classmethod
    def preflight_failure(
        cls,
        *,
        suite: str,
        status: str,
        error_kind: str,
        error: str,
        seed: int,
        budget_per_task: int,
        initial_evaluations: int,
        wall_seconds: float,
    ) -> CandidateEvaluationResult:
        payload = {
            "schema_version": EVALUATION_SCHEMA_VERSION,
            "suite": suite,
            "status": status,
            "standard": False,
            "seed": seed,
            "budget_per_task": budget_per_task,
            "initial_evaluations": initial_evaluations,
            "total_oracle_evaluations": 0,
            "val_score": None,
            "tasks": [],
            "error_kind": error_kind,
            "error": error,
            "wall_seconds": wall_seconds,
        }
        return cls.from_dict(payload)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> CandidateEvaluationResult:
        return cls(payload)

    @property
    def status(self) -> str:
        return str(self._payload["status"])

    @property
    def standard(self) -> bool:
        return bool(self._payload["standard"])

    @property
    def val_score(self) -> float | None:
        value = self._payload["val_score"]
        return float(value) if value is not None else None

    @property
    def total_oracle_evaluations(self) -> int:
        return int(self._payload["total_oracle_evaluations"])

    @property
    def objectives(self) -> tuple[ObjectiveResult, ...]:
        return tuple(
            ObjectiveResult.from_dict(item) for item in self._payload["tasks"]
        )

    def to_dict(self) -> dict[str, Any]:
        return copy.deepcopy(dict(self._payload))


def validate_objective_result_payload(payload: Mapping[str, Any]) -> None:
    """Validate one JSON-ready Objective result against schema and invariants."""
    normalized = dict(payload)
    _validate_json_schema(
        normalized,
        _load_schema("objective-result.schema.json"),
        "$",
    )
    if normalized["status"] != "ok":
        return
    if not all(
        _is_finite_number(normalized[key])
        for key in (
            "initial_top1",
            "final_top1",
            "improvement",
            "auc",
            "validity",
            "duplicate_rate",
            "valid_rate",
            "oracle_seconds",
            "wall_seconds",
        )
    ):
        raise EvaluationContractError("successful Objective metrics must be finite")
    initial = float(normalized["initial_top1"])
    final = float(normalized["final_top1"])
    if final < initial:
        raise EvaluationContractError("final_top1 cannot be lower than initial_top1")
    if not math.isclose(
        float(normalized["improvement"]), final - initial, abs_tol=1e-12
    ):
        raise EvaluationContractError("improvement does not match Top-1 values")
    counts = [
        int(normalized[key])
        for key in (
            "accepted_attempts",
            "invalid_attempts",
            "duplicate_attempts",
            "budget_full_attempts",
        )
    ]
    attempts = int(normalized["proposal_attempts"])
    if sum(counts) != attempts:
        raise EvaluationContractError("proposal counters do not sum to proposal_attempts")
    expected_rates = (
        (attempts - counts[1]) / attempts,
        counts[2] / attempts,
        counts[0] / attempts,
    )
    for key, expected in zip(
        ("validity", "duplicate_rate", "valid_rate"), expected_rates
    ):
        if not math.isclose(float(normalized[key]), expected, abs_tol=1e-12):
            raise EvaluationContractError(f"{key} does not match proposal counters")


def validate_candidate_evaluation_payload(payload: Mapping[str, Any]) -> None:
    """Validate a JSON-ready Candidate Evaluation and all Objective results."""
    normalized = dict(payload)
    _validate_json_schema(
        normalized,
        _load_schema("candidate-evaluation.schema.json"),
        "$",
    )
    has_error_kind = "error_kind" in normalized
    has_error = "error" in normalized
    if has_error_kind != has_error:
        raise EvaluationContractError(
            "Candidate preflight error_kind and error must appear together"
        )
    if has_error_kind and normalized["tasks"]:
        raise EvaluationContractError(
            "Candidate preflight errors cannot be mixed with Objective results"
        )
    if has_error_kind and (
        normalized["status"] == "ok"
        or normalized["total_oracle_evaluations"] != 0
        or normalized["val_score"] is not None
    ):
        raise EvaluationContractError(
            "Candidate preflight failure must have no score or oracle calls"
        )
    objectives = [ObjectiveResult.from_dict(item) for item in normalized["tasks"]]
    task_names = [objective.task for objective in objectives]
    expected_prefix = list(BENCHMARK_OBJECTIVES[: len(task_names)])
    if task_names != expected_prefix:
        raise EvaluationContractError(
            "Objective results must be unique and follow Benchmark Suite order"
        )
    if any(int(item["seed"]) != normalized["seed"] for item in normalized["tasks"]):
        raise EvaluationContractError("Objective seeds do not match Candidate Evaluation")
    budget = int(normalized["budget_per_task"])
    initial = int(normalized["initial_evaluations"])
    for item in normalized["tasks"]:
        calls = int(item["oracle_calls"])
        if calls > budget:
            raise EvaluationContractError("Objective oracle calls exceed its budget")
        if item["status"] == "ok":
            if calls != budget:
                raise EvaluationContractError(
                    "successful Objective did not exhaust its oracle budget"
                )
            if calls != initial + int(item["accepted_attempts"]):
                raise EvaluationContractError(
                    "accepted attempts do not match billed oracle calls"
                )
    total = sum(objective.oracle_calls for objective in objectives)
    if total != normalized["total_oracle_evaluations"]:
        raise EvaluationContractError(
            "total_oracle_evaluations does not match Objective results"
        )
    statuses = [objective.status for objective in objectives]
    expected_status = (
        "retryable"
        if "retryable" in statuses
        else "buggy"
        if "buggy" in statuses
        else "ok"
    )
    if not objectives and "error_kind" in normalized:
        expected_status = str(normalized["status"])
    if normalized["status"] != expected_status:
        raise EvaluationContractError("Candidate status does not match Objective results")
    if expected_status == "ok":
        if task_names != list(BENCHMARK_OBJECTIVES):
            raise EvaluationContractError(
                "successful Candidate Evaluation requires all five Objectives"
            )
        if not _is_finite_number(normalized["val_score"]):
            raise EvaluationContractError(
                "successful Candidate Evaluation requires a finite val_score"
            )
        expected_score = sum(
            float(item["final_top1"]) for item in normalized["tasks"]
        ) / len(BENCHMARK_OBJECTIVES)
        if not math.isclose(
            float(normalized["val_score"]), expected_score, abs_tol=1e-12
        ):
            raise EvaluationContractError(
                "val_score does not equal the five-Objective mean"
            )
    elif normalized["val_score"] is not None:
        raise EvaluationContractError(
            "partial or failed Candidate Evaluation cannot have val_score"
        )


def _load_schema(name: str) -> dict[str, Any]:
    try:
        payload = json.loads((_SCHEMA_ROOT / name).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvaluationContractError(f"could not load Evaluation schema {name}") from exc
    if not isinstance(payload, dict):
        raise EvaluationContractError(f"Evaluation schema {name} is not an object")
    return payload


def _validate_json_schema(value: Any, schema: Mapping[str, Any], path: str) -> None:
    reference = schema.get("$ref")
    if isinstance(reference, str):
        if Path(reference).name != reference:
            raise EvaluationContractError(
                f"{path} uses a non-local Evaluation schema reference"
            )
        _validate_json_schema(value, _load_schema(reference), path)
        return

    alternatives = schema.get("oneOf")
    if isinstance(alternatives, list):
        matches = 0
        for alternative in alternatives:
            try:
                _validate_json_schema(value, alternative, path)
            except EvaluationContractError:
                continue
            matches += 1
        if matches != 1:
            raise EvaluationContractError(
                f"{path} must match exactly one Evaluation schema variant"
            )
        return

    expected_type = schema.get("type")
    if expected_type is not None and not _matches_json_type(value, expected_type):
        raise EvaluationContractError(f"{path} has the wrong JSON type")
    if "const" in schema and value != schema["const"]:
        raise EvaluationContractError(f"{path} must equal {schema['const']!r}")
    if "enum" in schema and value not in schema["enum"]:
        raise EvaluationContractError(f"{path} is not an allowed value")

    if isinstance(value, dict):
        required = schema.get("required", [])
        missing = [key for key in required if key not in value]
        if missing:
            raise EvaluationContractError(f"{path} is missing fields: {missing}")
        properties = schema.get("properties", {})
        if schema.get("additionalProperties") is False:
            extras = sorted(set(value) - set(properties))
            if extras:
                raise EvaluationContractError(f"{path} has unknown fields: {extras}")
        for key, child in value.items():
            child_schema = properties.get(key)
            if isinstance(child_schema, dict):
                _validate_json_schema(child, child_schema, f"{path}.{key}")
    elif isinstance(value, list):
        minimum = schema.get("minItems")
        maximum = schema.get("maxItems")
        if isinstance(minimum, int) and len(value) < minimum:
            raise EvaluationContractError(f"{path} has too few items")
        if isinstance(maximum, int) and len(value) > maximum:
            raise EvaluationContractError(f"{path} has too many items")
        item_schema = schema.get("items")
        if isinstance(item_schema, dict):
            for index, item in enumerate(value):
                _validate_json_schema(item, item_schema, f"{path}[{index}]")
    elif isinstance(value, str):
        minimum_length = schema.get("minLength")
        if isinstance(minimum_length, int) and len(value) < minimum_length:
            raise EvaluationContractError(f"{path} is too short")

    if _is_finite_number(value):
        number = float(value)
        if "minimum" in schema and number < float(schema["minimum"]):
            raise EvaluationContractError(f"{path} is below its minimum")
        if "maximum" in schema and number > float(schema["maximum"]):
            raise EvaluationContractError(f"{path} is above its maximum")


def _matches_json_type(value: Any, expected: Any) -> bool:
    if isinstance(expected, list):
        return any(_matches_json_type(value, item) for item in expected)
    return {
        "object": isinstance(value, dict),
        "array": isinstance(value, list),
        "string": isinstance(value, str),
        "integer": isinstance(value, int) and not isinstance(value, bool),
        "number": _is_finite_number(value),
        "boolean": isinstance(value, bool),
        "null": value is None,
    }.get(str(expected), False)


def _is_finite_number(value: Any) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _is_nonnegative_integer(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path)
    parser.add_argument("--require-standard", action="store_true")
    args = parser.parse_args()
    try:
        payload = json.loads(args.summary.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise EvaluationContractError("Candidate Evaluation must be an object")
        validate_candidate_evaluation_payload(payload)
        if args.require_standard and not (
            payload["status"] == "ok"
            and payload["standard"] is True
            and payload["suite"] == STANDARD_BENCHMARK_SUITE
            and payload["seed"] == 0
            and payload["budget_per_task"] == 300
            and payload["initial_evaluations"] == 10
            and payload["total_oracle_evaluations"] == 1500
        ):
            raise EvaluationContractError(
                "Candidate Evaluation is not a successful standard Hard-Five result"
            )
    except (OSError, json.JSONDecodeError, EvaluationContractError) as exc:
        print(f"evaluation-contract: {exc}", file=sys.stderr)
        return 2
    print(payload["status"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
