"""Pre-registered effect evaluation for one completed Candidate experiment.

`val_score` is the sole optimization objective. The remaining registered
metrics are diagnostic references that may only be declared as secondary
mechanistic predictions; they never rank a research parent.
"""
from __future__ import annotations

import copy
import json
import math
import statistics
from pathlib import Path
from typing import Any, Mapping, Sequence

from .models import PolicyCoreError


EFFECTS_SCHEMA_VERSION = 1
OBJECTIVE_METRIC = "val_score"
DIAGNOSTIC_EFFECT_METRICS = (
    "sample_efficiency_auc",
    "duplicate_rate",
    "invalid_rate",
)
EXPECTED_EFFECT_METRICS = {OBJECTIVE_METRIC, *DIAGNOSTIC_EFFECT_METRICS}
EFFECT_DIRECTIONS = {"increase", "decrease"}
MECHANISM_VERDICTS = {
    "supported",
    "partially_supported",
    "refuted",
    "no_material_effect",
    "inconclusive",
    "failure",
}
OVERALL_OUTCOMES = {
    "improved",
    "not_improved",
    "no_parent_baseline",
    "inconclusive",
}


def normalize_expected_effects(raw: Any) -> list[dict[str, Any]]:
    """Purpose: Validate the measurable effects declared before an edit.

    Input:
        raw: JSON-like expected-effect array.
    Output:
        Canonical effects led by the `val_score` objective.
    """
    if not isinstance(raw, list) or not raw:
        raise PolicyCoreError("intent expected_effects must be a non-empty array")
    if len(raw) > 5:
        raise PolicyCoreError("intent expected_effects may contain at most five metrics")
    normalized: list[dict[str, Any]] = []
    seen_metrics: set[str] = set()
    for item in raw:
        if not isinstance(item, Mapping):
            raise PolicyCoreError("every expected effect must be an object")
        extras = set(item) - {"metric", "direction", "minimum_effect"}
        if extras:
            raise PolicyCoreError(f"expected effect has unknown fields: {sorted(extras)}")
        metric = str(item.get("metric") or "")
        direction = str(item.get("direction") or "")
        minimum_effect = item.get("minimum_effect")
        if metric not in EXPECTED_EFFECT_METRICS:
            raise PolicyCoreError(f"unsupported expected-effect metric {metric!r}")
        if metric in seen_metrics:
            raise PolicyCoreError(f"duplicate expected-effect metric {metric!r}")
        if direction not in EFFECT_DIRECTIONS:
            raise PolicyCoreError(f"unsupported expected-effect direction {direction!r}")
        if (
            isinstance(minimum_effect, bool)
            or not isinstance(minimum_effect, (int, float))
            or not math.isfinite(float(minimum_effect))
            or float(minimum_effect) <= 0.0
        ):
            raise PolicyCoreError("expected-effect minimum_effect must be positive")
        seen_metrics.add(metric)
        normalized.append(
            {
                "metric": metric,
                "direction": direction,
                "minimum_effect": float(minimum_effect),
            }
        )
    # The sole objective must lead so a diagnostic can never stand in for it.
    first = normalized[0]
    if first["metric"] != OBJECTIVE_METRIC or first["direction"] != "increase":
        raise PolicyCoreError(
            "the first expected effect must be val_score with direction increase"
        )
    return normalized


def _successful_tasks(summary: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Purpose: Select successful Objective payloads from one Candidate summary.

    Input:
        summary: Candidate Evaluation payload.
    Output:
        Successful task dictionaries in declared order.
    """
    return [
        dict(task)
        for task in summary.get("tasks", [])
        if isinstance(task, Mapping) and task.get("status") == "ok"
    ]


def _macro_task_metric(summary: Mapping[str, Any], field: str) -> float | None:
    """Purpose: Compute an equal-weight macro task metric when complete.

    Input:
        summary: Candidate Evaluation payload.
        field: Numeric task field to average.
    Output:
        Finite macro mean, or ``None`` for incomplete data.
    """
    tasks = _successful_tasks(summary)
    values = [task.get(field) for task in tasks]
    if not values or any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        for value in values
    ):
        return None
    return statistics.fmean(float(value) for value in values)


def _finite_float(value: Any) -> float | None:
    """Purpose: Normalize finite numeric metric values.

    Input:
        value: Arbitrary metric value.
    Output:
        Finite float or ``None``.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def metric_values(
    metric: str,
    summary: Mapping[str, Any],
    parent_summary: Mapping[str, Any] | None,
) -> tuple[float | None, float | None]:
    """Purpose: Derive comparable current and parent values for one metric.

    Input:
        metric: Registered expected-effect metric.
        summary: Current Candidate Evaluation.
        parent_summary: Parent Evaluation when the experiment has a parent.
    Output:
        Current and parent macro values, or ``None`` when comparison is unavailable.
    """
    if metric == "val_score":
        current = summary.get("val_score")
        parent = (parent_summary or {}).get("val_score")
    elif metric == "sample_efficiency_auc":
        current = _macro_task_metric(summary, "auc")
        parent = _macro_task_metric(parent_summary or {}, "auc")
    elif metric == "duplicate_rate":
        current = _macro_task_metric(summary, "duplicate_rate")
        parent = _macro_task_metric(parent_summary or {}, "duplicate_rate")
    elif metric == "invalid_rate":
        current_validity = _macro_task_metric(summary, "validity")
        parent_validity = _macro_task_metric(parent_summary or {}, "validity")
        current = None if current_validity is None else 1.0 - current_validity
        parent = None if parent_validity is None else 1.0 - parent_validity
    else:
        raise PolicyCoreError(f"unsupported expected-effect metric {metric!r}")
    return _finite_float(current), _finite_float(parent)


def _effect_outcome(
    delta: float | None, direction: str, minimum_effect: float
) -> str:
    """Purpose: Classify one observed delta against its pre-registered effect.

    Input:
        delta: Child-minus-parent metric delta.
        direction: Expected increase or decrease.
        minimum_effect: Pre-registered materiality threshold.
    Output:
        Supported, partial, refuted, neutral, or inconclusive outcome.
    """
    if delta is None:
        return "inconclusive"
    oriented = delta if direction == "increase" else -delta
    if oriented >= minimum_effect:
        return "supported"
    if oriented > 0.0:
        return "partially_supported"
    if oriented <= -minimum_effect:
        return "refuted"
    return "no_material_effect"


def _mechanism_verdict(outcomes: Sequence[str], evaluation_status: str) -> str:
    """Purpose: Combine declared effect outcomes into one experiment verdict.

    Input:
        outcomes: Per-effect trusted classifications.
        evaluation_status: Candidate terminal evaluation status.
    Output:
        Overall mechanism verdict for this experiment.
    """
    if evaluation_status != "ok":
        return "failure"
    decisive = [outcome for outcome in outcomes if outcome != "inconclusive"]
    if not decisive:
        return "inconclusive"
    if "supported" in decisive and "refuted" in decisive:
        return "partially_supported"
    if "supported" in decisive:
        return "supported" if set(decisive) == {"supported"} else "partially_supported"
    if "partially_supported" in decisive:
        return "partially_supported"
    if "refuted" in decisive:
        return "refuted"
    return "no_material_effect"


def validate_effect_evaluation(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Purpose: Check one effect evaluation before it is written to a NodeCard.

    Input:
        payload: Effect evaluation produced for a completed experiment.
    Output:
        Deep-copied payload with a known schema, verdict and outcome.
    """
    if not isinstance(payload, Mapping):
        raise PolicyCoreError("effect evaluation must be an object")
    value = copy.deepcopy(dict(payload))
    if value.get("schema_version") != EFFECTS_SCHEMA_VERSION:
        raise PolicyCoreError(
            f"effect evaluation requires schema_version={EFFECTS_SCHEMA_VERSION}"
        )
    if value.get("mechanism_verdict") not in MECHANISM_VERDICTS:
        raise PolicyCoreError(
            f"unsupported mechanism verdict {value.get('mechanism_verdict')!r}"
        )
    if value.get("overall_outcome") not in OVERALL_OUTCOMES:
        raise PolicyCoreError(
            f"unsupported overall outcome {value.get('overall_outcome')!r}"
        )
    observed = value.get("observed_effects")
    if not isinstance(observed, list) or not observed:
        raise PolicyCoreError("effect evaluation requires observed_effects")
    for item in observed:
        if not isinstance(item, Mapping):
            raise PolicyCoreError("every observed effect must be an object")
        if item.get("metric") not in EXPECTED_EFFECT_METRICS:
            raise PolicyCoreError(
                f"unsupported observed-effect metric {item.get('metric')!r}"
            )
    # Re-validating the declared effects keeps the objective-first rule enforced
    # on the persisted record, not only at bind time.
    value["expected_effects"] = normalize_expected_effects(
        value.get("expected_effects")
    )
    return value


def _load_summary(artifact: Path | None) -> Mapping[str, Any] | None:
    """Purpose: Read one finalized Candidate Evaluation payload.

    Input:
        artifact: Finalized artifact directory, when present.
    Output:
        Parsed summary mapping, or ``None`` when unavailable.
    """
    if artifact is None:
        return None
    path = artifact / "summary.json"
    if not path.is_file():
        return None
    loaded = json.loads(path.read_text(encoding="utf-8"))
    return loaded if isinstance(loaded, Mapping) else None


def build_effect_evaluation(
    *,
    card: Mapping[str, Any],
    artifact: Path,
    parent_artifact: Path | None,
    analysis: Mapping[str, Any],
) -> dict[str, Any] | None:
    """Purpose: Score one experiment against the effects it pre-registered.

    Input:
        card: Completed current NodeCard.
        artifact: Current finalized artifact directory.
        parent_artifact: Parent finalized artifact directory, when present.
        analysis: Validated structured Analyzer result.
    Output:
        Effect evaluation block, or ``None`` for nodes without a declared intent.
    """
    intent = (card.get("selection") or {}).get("intent") or {}
    if not isinstance(intent, Mapping) or not intent.get("expected_effects"):
        return None
    expected_effects = normalize_expected_effects(intent.get("expected_effects"))
    summary = _load_summary(artifact) or {}
    parent_summary = _load_summary(parent_artifact)
    observed_effects: list[dict[str, Any]] = []
    for expected in expected_effects:
        current, parent = metric_values(expected["metric"], summary, parent_summary)
        delta = current - parent if current is not None and parent is not None else None
        observed_effects.append(
            {
                **copy.deepcopy(expected),
                "current": current,
                "parent": parent,
                "delta": delta,
                "outcome": _effect_outcome(
                    delta, expected["direction"], expected["minimum_effect"]
                ),
            }
        )
    metrics = card.get("metrics") or {}
    score_delta = _finite_float(metrics.get("parent_improvement"))
    score_applicable = bool(metrics.get("parent_improvement_applicable"))
    overall_outcome = (
        "inconclusive"
        if card.get("evaluation_status") != "ok"
        else "no_parent_baseline"
        if not score_applicable
        else "improved"
        if score_delta is not None and score_delta > 0.0001
        else "not_improved"
    )
    return {
        "schema_version": EFFECTS_SCHEMA_VERSION,
        "expected_effects": expected_effects,
        "observed_effects": observed_effects,
        "overall_outcome": overall_outcome,
        "val_score_delta": score_delta if score_applicable else None,
        "mechanism_verdict": _mechanism_verdict(
            [item["outcome"] for item in observed_effects],
            str(card.get("evaluation_status") or ""),
        ),
        "analyzer_verdict": str(analysis.get("verdict") or ""),
    }
