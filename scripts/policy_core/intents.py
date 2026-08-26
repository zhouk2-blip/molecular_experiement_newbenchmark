"""Structured research-intent reservation and duplicate detection."""
from __future__ import annotations

import copy
from typing import Any, Mapping, Sequence

from .effects import normalize_expected_effects
from .models import PolicyCoreError, canonical_hash, normalize_pair, normalize_token


def normalize_change_tags(
    raw: Any, *, require_non_empty: bool = False
) -> list[str]:
    """Purpose: Canonicalize the change tags shared by intents and slot metadata.

    Input:
        raw: JSON-like change-tag value.
        require_non_empty: Whether at least one tag is required.
    Output:
        Trimmed string tags in their declared order.
    """
    if not isinstance(raw, list):
        raise PolicyCoreError("intent change_tags must be an array")
    normalized = [str(item).strip() for item in raw]
    if any(not isinstance(item, str) or not item.strip() for item in raw):
        raise PolicyCoreError(
            "intent change_tags must contain only non-empty strings"
        )
    if require_non_empty and not normalized:
        raise PolicyCoreError("improve intent requires at least one change tag")
    return normalized


def normalize_intent(raw: Mapping[str, Any], decision: Mapping[str, Any]) -> dict[str, Any]:
    """Purpose: Validate and canonicalize one pre-edit research intent.

    Input:
        raw: Agent-planned hypothesis and change tags.
        decision: Persisted policy decision that fixes the operator and method.
    Output:
        Canonical intent with a stable duplicate-detection signature.
    """
    hypothesis = str(raw.get("hypothesis") or "").strip()
    if not hypothesis:
        raise PolicyCoreError("intent hypothesis is required")
    if "\n" in hypothesis or "\r" in hypothesis:
        raise PolicyCoreError("intent hypothesis must be one line")
    normalized_change_tags = normalize_change_tags(
        raw.get("change_tags", []),
        require_non_empty=decision.get("operator") == "improve",
    )
    expected_effects = normalize_expected_effects(raw.get("expected_effects"))
    intent = {
        "parent_node": str(decision.get("selected_parent") or ""),
        "focus_id": decision.get("focus_id"),
        "pair": str(decision.get("pair") or ""),
        "hypothesis": hypothesis,
        "change_tags": normalized_change_tags,
        "expected_effects": expected_effects,
        "required_methods": copy.deepcopy(decision.get("focus_method_selector", {})),
    }
    signature_value = {
        "parent_node": normalize_token(intent["parent_node"]),
        "pair": normalize_pair(intent["pair"], None),
        "hypothesis": normalize_token(hypothesis),
        "change_tags": sorted(
            normalize_token(item) for item in normalized_change_tags
        ),
    }
    intent["intent_signature"] = canonical_hash(signature_value)
    return intent


def validate_bound_slot_metadata(
    decision: Mapping[str, Any],
    hypothesis: str,
    change_tags: Sequence[str],
    operator: str,
) -> dict[str, Any]:
    """Purpose: Prevent slot metadata from diverging from a bound editing intent.

    Input:
        decision: Persisted slot policy decision.
        hypothesis: Hypothesis prepared for the Candidate commit.
        change_tags: Change tags prepared for the Candidate commit.
        operator: Editing operator read from the running commit subject.
    Output:
        Canonical bound hypothesis and change tags when they match exactly.
    """
    if operator not in {"draft", "improve"}:
        raise PolicyCoreError(f"unsupported editing operator {operator!r}")
    intent = decision.get("intent")
    if decision.get("intent_bound") is not True or not isinstance(intent, Mapping):
        raise PolicyCoreError("selection is missing a bound intent")
    bound_hypothesis = str(intent.get("hypothesis") or "")
    bound_tags = normalize_change_tags(
        intent.get("change_tags"), require_non_empty=operator == "improve"
    )
    actual_hypothesis = str(hypothesis).strip()
    actual_tags = normalize_change_tags(
        list(change_tags), require_non_empty=operator == "improve"
    )
    if actual_hypothesis != bound_hypothesis:
        raise PolicyCoreError("hypothesis differs from bound intent")
    if actual_tags != bound_tags:
        raise PolicyCoreError("change_tags differ from bound intent")
    return {"hypothesis": bound_hypothesis, "change_tags": bound_tags}


def reserved_signatures(tickets: Mapping[str, Mapping[str, Any]], exclude: str) -> set[str]:
    """Purpose: Collect bound intent identities that a new reservation cannot duplicate.

    Input:
        tickets: Current Campaign tickets keyed by ticket ID.
        exclude: Ticket currently attempting to bind its intent.
    Output:
        Stable intent signatures reserved by other active or completed tickets.
    """
    return {
        str(((ticket.get("decision") or {}).get("intent") or {}).get("intent_signature"))
        for ticket_id, ticket in tickets.items()
        if ticket_id != exclude
        and ticket.get("status") in {"reserved", "completed"}
        and ((ticket.get("decision") or {}).get("intent") or {}).get("intent_signature")
    }
