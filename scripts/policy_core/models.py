"""Validated value objects and pure helpers for the current graph policy."""
from __future__ import annotations

import copy
import hashlib
import json
import math
import re
from typing import Any, Iterable, Mapping, Sequence, TypedDict


class PolicyCoreError(ValueError):
    """Raised when a graph-policy value or transition is invalid."""


class MethodSelector(TypedDict):
    pair: list[str]
    required_tags: dict[str, Any]


class Focus(TypedDict, total=False):
    focus_id: str
    anchor_node: str | None
    method_selector: MethodSelector
    research_brief: str
    objective_priority: str
    hypothesis_scope: str | None
    status: str
    source_intervention_id: str


class ResearchIntent(TypedDict):
    parent_node: str
    focus_id: str | None
    pair: str
    hypothesis: str
    change_tags: list[str]
    required_methods: dict[str, Any]
    intent_signature: str


POLICY_VERSION = "graph-policy-v2"
INTERVENTION_SCHEMA_VERSION = 1
ROUND_TICKET_COUNT = 4
FOCUS_LIMIT = ROUND_TICKET_COUNT
AUTONOMOUS_ROLES = {
    "pareto",
    "lineage_compensation",
    "val_score",
    "novel_method",
}
DEFAULT_AUTONOMOUS_PROFILES: dict[str, list[str]] = {
    "0": ["pareto", "val_score", "novel_method", "lineage_compensation"],
    "1": ["pareto", "novel_method", "lineage_compensation"],
    "2": ["novel_method", "lineage_compensation"],
    "3": ["lineage_compensation"],
    "4": [],
}
# `val_score` is the sole optimization objective. Sample-efficiency AUC stays a
# reported diagnostic and must not carry parent-ranking weight.
DEFAULT_WEIGHTED_QUALITY_WEIGHTS = {
    "val_score": 1.0,
    "sample_efficiency_auc": 0.0,
}
DEFAULT_LINEAGE_COMPENSATION_WEIGHTS = {
    "balance": 0.7,
    "val_score": 0.3,
}
DEFAULT_LINEAGE_MIN_VAL_SCORE = 0.35
# An active human focus outranks the autonomous profile for its own ticket.
DEFAULT_HUMAN_FOCUS_PRECEDENCE = True
INTERVENTION_ACTIONS = {
    "add_focus",
    "replace_focus",
    "shutdown_focus",
    "revert_intervention",
    "update_autonomous_profiles",
    "update_method_aliases",
    "block_node",
    "block_fingerprint",
    "block_lineage",
    "boost_tag",
    "suppress_tag",
}


def canonical_hash(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
            "utf-8"
        )
    ).hexdigest()


def normalize_token(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).casefold())


def flatten_values(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, Mapping):
        values: Iterable[Any] = value.values()
    elif isinstance(value, (list, tuple, set)):
        values = value
    else:
        values = [value]
    result: list[str] = []
    for item in values:
        if isinstance(item, (list, tuple, set, Mapping)):
            result.extend(flatten_values(item))
        else:
            token = normalize_token(item)
            if token:
                result.append(token)
    return result


def raw_values(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, Mapping):
        values: Iterable[Any] = value.values()
    elif isinstance(value, (list, tuple, set)):
        values = value
    else:
        values = [value]
    result: list[str] = []
    for item in values:
        if isinstance(item, (list, tuple, set, Mapping)):
            result.extend(raw_values(item))
        elif str(item).strip():
            result.append(str(item).strip())
    return result


def default_alias_registry() -> dict[str, Any]:
    return {
        "schema_version": 1,
        "version": "method-aliases-v1",
        "methods": {},
    }


def alias_map(registry: Mapping[str, Any] | None) -> dict[str, str]:
    aliases: dict[str, str] = {}
    methods = (registry or {}).get("methods", {})
    if not isinstance(methods, Mapping):
        raise PolicyCoreError("method alias registry methods must be an object")
    for canonical, raw_aliases in methods.items():
        canonical_token = normalize_token(canonical)
        if not canonical_token:
            raise PolicyCoreError("canonical method names cannot be empty")
        aliases[canonical_token] = canonical_token
        if not isinstance(raw_aliases, Sequence) or isinstance(raw_aliases, str):
            raise PolicyCoreError(f"aliases for {canonical} must be an array")
        for raw_alias in raw_aliases:
            alias = normalize_token(raw_alias)
            if alias and alias in aliases and aliases[alias] != canonical_token:
                raise PolicyCoreError(f"method alias {raw_alias!r} is ambiguous")
            if alias:
                aliases[alias] = canonical_token
    return aliases


def canonical_method(value: Any, registry: Mapping[str, Any] | None) -> str:
    token = normalize_token(value)
    return alias_map(registry).get(token, token)


def normalize_pair(value: Any, registry: Mapping[str, Any] | None) -> tuple[str, ...]:
    if isinstance(value, str):
        raw_parts = [value]
    elif isinstance(value, Sequence):
        raw_parts = [str(part) for part in value]
    else:
        raw_parts = []
    parts = [
        part
        for raw_part in raw_parts
        for part in re.split(r"\s*(?:\+|,|/|\band\b)\s*", raw_part)
        if part
    ]
    return tuple(sorted(filter(None, (canonical_method(part, registry) for part in parts))))


def normalize_method_selector(
    selector: Mapping[str, Any] | None,
) -> dict[str, Any]:
    selector = copy.deepcopy(dict(selector or {}))
    pair = selector.get("pair", [])
    if isinstance(pair, str):
        pair = [part.strip() for part in re.split(r"\s*(?:\+|,|/)\s*", pair) if part.strip()]
    if pair and (not isinstance(pair, list) or not all(str(item).strip() for item in pair)):
        raise PolicyCoreError("method_selector.pair must be a non-empty string array")
    required_tags = selector.get("required_tags", {})
    if not isinstance(required_tags, Mapping):
        raise PolicyCoreError("method_selector.required_tags must be an object")
    return {
        "pair": [str(item).strip() for item in pair],
        "required_tags": copy.deepcopy(dict(required_tags)),
    }


def selector_is_empty(selector: Mapping[str, Any] | None) -> bool:
    normalized = normalize_method_selector(selector)
    return not normalized["pair"] and not normalized["required_tags"]


def selector_matches(
    pair: Any,
    tags: Mapping[str, Any] | None,
    selector: Mapping[str, Any] | None,
    registry: Mapping[str, Any] | None = None,
) -> bool:
    normalized = normalize_method_selector(selector)
    required_pair = set(normalize_pair(normalized["pair"], registry))
    actual_pair = set(normalize_pair(pair, registry))
    if required_pair and not required_pair.issubset(actual_pair):
        return False
    actual_tags = tags or {}
    for field, required in normalized["required_tags"].items():
        actual = {
            canonical_method(item, registry)
            for item in flatten_values(actual_tags.get(field))
        }
        expected = {
            canonical_method(item, registry) for item in flatten_values(required)
        }
        if expected and not expected.issubset(actual):
            return False
    return True


def selector_pair_text(selector: Mapping[str, Any] | None) -> str:
    return " + ".join(normalize_method_selector(selector)["pair"])


def merge_selector_tags(
    tags: Mapping[str, Any] | None, selector: Mapping[str, Any] | None
) -> dict[str, Any]:
    merged = copy.deepcopy(dict(tags or {}))
    for field, required in normalize_method_selector(selector)["required_tags"].items():
        current = raw_values(merged.get(field))
        additions = raw_values(required)
        combined = list(dict.fromkeys(current + additions))
        merged[field] = combined[0] if len(combined) == 1 else combined
    return merged


def validate_autonomous_profiles(raw: Mapping[str, Any]) -> dict[str, list[str]]:
    """Purpose: Validate autonomous roles for each allowed human-focus count.

    Input:
        raw: Focus-count keys mapped to ordered autonomous role lists.
    Output:
        Normalized profiles whose roles plus focus tickets total one round.
    """
    if not isinstance(raw, Mapping):
        raise PolicyCoreError("autonomous_profiles must be an object")
    expected_keys = {str(value) for value in range(FOCUS_LIMIT + 1)}
    unknown_keys = sorted(set(str(key) for key in raw) - expected_keys)
    if unknown_keys:
        raise PolicyCoreError(f"unsupported autonomous profile keys: {unknown_keys}")
    profiles: dict[str, list[str]] = {}
    for focus_count in range(FOCUS_LIMIT + 1):
        key = str(focus_count)
        roles = raw.get(key)
        if not isinstance(roles, list):
            raise PolicyCoreError(f"autonomous profile {key} must be an array")
        expected = ROUND_TICKET_COUNT - focus_count
        if len(roles) != expected:
            raise PolicyCoreError(
                f"autonomous profile {key} requires {expected} roles, got {len(roles)}"
            )
        unknown = sorted(set(str(role) for role in roles) - AUTONOMOUS_ROLES)
        if unknown:
            raise PolicyCoreError(f"unsupported autonomous roles: {unknown}")
        profiles[key] = [str(role) for role in roles]
    return profiles


def validate_weight_pair(
    raw: Mapping[str, Any], *, name: str, keys: Sequence[str]
) -> dict[str, float]:
    """Validate one named, non-negative two-weight configuration."""
    if not isinstance(raw, Mapping):
        raise PolicyCoreError(f"{name} must be an object")
    expected = set(keys)
    supplied = {str(key) for key in raw}
    if supplied != expected:
        raise PolicyCoreError(f"{name} requires exactly {sorted(expected)}")
    weights: dict[str, float] = {}
    for key in keys:
        if isinstance(raw[key], bool):
            raise PolicyCoreError(f"{name}.{key} must be a finite number")
        try:
            value = float(raw[key])
        except (TypeError, ValueError) as exc:
            raise PolicyCoreError(f"{name}.{key} must be a finite number") from exc
        if not math.isfinite(value) or value < 0.0:
            raise PolicyCoreError(f"{name}.{key} must be a non-negative finite number")
        weights[key] = value
    if not math.isclose(sum(weights.values()), 1.0, rel_tol=0.0, abs_tol=1e-12):
        raise PolicyCoreError(f"{name} weights must sum to 1.0")
    return weights


def normalize_policy_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Purpose: Normalize the current graph-policy configuration.

    Input:
        config: Stored Campaign policy configuration.
    Output:
        Deep-copied configuration with validated current profile settings.
    """
    result = copy.deepcopy(dict(config))
    result["policy_version"] = POLICY_VERSION
    result["focus_limit"] = FOCUS_LIMIT
    result["autonomous_profiles"] = validate_autonomous_profiles(
        result.get("autonomous_profiles", DEFAULT_AUTONOMOUS_PROFILES)
    )
    result["weighted_quality_weights"] = validate_weight_pair(
        result.get("weighted_quality_weights", DEFAULT_WEIGHTED_QUALITY_WEIGHTS),
        name="weighted_quality_weights",
        keys=("val_score", "sample_efficiency_auc"),
    )
    result["lineage_compensation_weights"] = validate_weight_pair(
        result.get(
            "lineage_compensation_weights",
            DEFAULT_LINEAGE_COMPENSATION_WEIGHTS,
        ),
        name="lineage_compensation_weights",
        keys=("balance", "val_score"),
    )
    raw_lineage_min_val_score = result.get(
        "lineage_min_val_score", DEFAULT_LINEAGE_MIN_VAL_SCORE
    )
    if isinstance(raw_lineage_min_val_score, bool):
        raise PolicyCoreError("lineage_min_val_score must be a finite number")
    try:
        lineage_min_val_score = float(raw_lineage_min_val_score)
    except (TypeError, ValueError) as exc:
        raise PolicyCoreError("lineage_min_val_score must be a finite number") from exc
    if not math.isfinite(lineage_min_val_score) or not 0.0 <= lineage_min_val_score <= 1.0:
        raise PolicyCoreError("lineage_min_val_score must be between 0.0 and 1.0")
    result["lineage_min_val_score"] = lineage_min_val_score
    precedence = result.get(
        "human_focus_precedence", DEFAULT_HUMAN_FOCUS_PRECEDENCE
    )
    if not isinstance(precedence, bool):
        raise PolicyCoreError("human_focus_precedence must be a boolean")
    result["human_focus_precedence"] = precedence
    # The retired experience memory left this knob behind in older configs.
    result.pop("experience_exploration_rate", None)
    return result


def normalize_focus(raw: Mapping[str, Any], focus_id: str) -> dict[str, Any]:
    anchor = str(raw.get("anchor_node") or "").strip() or None
    selector = normalize_method_selector(raw.get("method_selector"))
    if anchor is None and selector_is_empty(selector):
        raise PolicyCoreError("focus requires anchor_node, method_selector, or both")
    objective = str(raw.get("objective_priority") or "pareto")
    if objective != "pareto":
        raise PolicyCoreError("graph-policy focuses currently require Pareto priority")
    return {
        "focus_id": focus_id,
        "anchor_node": anchor,
        "method_selector": selector,
        "research_brief": str(raw.get("research_brief") or "").strip(),
        "objective_priority": objective,
        "hypothesis_scope": str(raw.get("hypothesis_scope") or "").strip() or None,
        "status": "active",
    }


def validate_proposal(proposal: Mapping[str, Any]) -> dict[str, Any]:
    value = copy.deepcopy(dict(proposal))
    action = str(value.get("action") or "")
    if action not in INTERVENTION_ACTIONS:
        raise PolicyCoreError(f"unsupported intervention action {action!r}")
    value["action"] = action
    if not str(value.get("raw_instruction") or "").strip():
        raise PolicyCoreError("raw_instruction is required")
    if action in {"add_focus", "replace_focus"}:
        if not isinstance(value.get("focus"), Mapping):
            raise PolicyCoreError(f"{action} requires a focus object")
    if action in {"replace_focus", "shutdown_focus"} and not str(
        value.get("target_focus_id") or ""
    ).strip():
        raise PolicyCoreError(f"{action} requires target_focus_id")
    if action == "revert_intervention" and not str(
        value.get("target_intervention_id") or ""
    ).strip():
        raise PolicyCoreError("revert_intervention requires target_intervention_id")
    if action == "update_autonomous_profiles":
        value["autonomous_profiles"] = validate_autonomous_profiles(
            value.get("autonomous_profiles", {})
        )
    if action == "update_method_aliases":
        registry = value.get("method_aliases")
        if not isinstance(registry, Mapping):
            raise PolicyCoreError("update_method_aliases requires method_aliases object")
        alias_map(registry)
        if not str(registry.get("version") or "").strip():
            raise PolicyCoreError("method alias registry requires a version")
        value["method_aliases"] = copy.deepcopy(dict(registry))
    if action in {"block_node", "block_fingerprint", "block_lineage", "boost_tag", "suppress_tag"}:
        if not str(value.get("target") or "").strip():
            raise PolicyCoreError(f"{action} requires target")
    for field in ("trigger_nodes", "observed_frontier"):
        raw = value.get(field, [])
        if not isinstance(raw, list):
            raise PolicyCoreError(f"{field} must be an array")
        value[field] = [str(item) for item in raw]
    return value
