"""Compile one immutable four-ticket round portfolio."""
from __future__ import annotations

import copy
from typing import Any, Mapping, Sequence

from .models import (
    FOCUS_LIMIT,
    POLICY_VERSION,
    ROUND_TICKET_COUNT,
    PolicyCoreError,
    canonical_hash,
    validate_autonomous_profiles,
)


def build_snapshot(
    *,
    run_tag: str,
    round_number: int,
    config: Mapping[str, Any],
    focuses: Sequence[Mapping[str, Any]],
    feedback: Sequence[Mapping[str, Any]],
    applied_intervention_ids: Sequence[str],
    policy_revision: int,
    alias_registry_version: str,
) -> dict[str, Any]:
    """Purpose: Freeze the policy inputs that define one four-ticket round.

    Input:
        run_tag: Campaign identifier.
        round_number: One-based regular-round number.
        config: Effective graph-policy configuration.
        focuses: Zero to four persistent human focuses.
        feedback: Effective structured policy feedback.
        applied_intervention_ids: Interventions represented in the snapshot.
        policy_revision: Effective intervention-ledger revision.
        alias_registry_version: Method-alias registry identity.
    Output:
        Immutable snapshot payload with a canonical content hash.
    """
    profiles = validate_autonomous_profiles(config.get("autonomous_profiles", {}))
    focus_count = len(focuses)
    if focus_count > FOCUS_LIMIT:
        raise PolicyCoreError(f"at most {FOCUS_LIMIT} focus may be active")
    snapshot = {
        "schema_version": 2,
        "policy_version": POLICY_VERSION,
        "policy_revision": int(policy_revision),
        "run_tag": run_tag,
        "round": int(round_number),
        "config": copy.deepcopy(dict(config)),
        "autonomous_profile": profiles[str(focus_count)],
        "focuses": copy.deepcopy(list(focuses)),
        "feedback": copy.deepcopy(list(feedback)),
        "applied_intervention_ids": list(applied_intervention_ids),
        "method_alias_registry_version": alias_registry_version,
        "human_focus_precedence": bool(config.get("human_focus_precedence", True)),
    }
    snapshot["snapshot_hash"] = canonical_hash(snapshot)
    return snapshot


def make_tickets(snapshot: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Purpose: Expand one frozen snapshot into its ordered round tickets.

    Input:
        snapshot: Output from ``build_snapshot``.
    Output:
        Four pending tickets for the current snapshot schema.
    """
    round_number = int(snapshot["round"])
    phase_id = f"round-{round_number:04d}"
    specs: list[tuple[str, dict[str, Any] | None]] = []
    role_counts: dict[str, int] = {}
    for raw_role in snapshot["autonomous_profile"]:
        role = str(raw_role)
        role_counts[role] = role_counts.get(role, 0) + 1
        suffix = role_counts[role]
        specs.append((f"{role}-{suffix}", None))
    for focus in snapshot["focuses"]:
        specs.append((str(focus["focus_id"]), copy.deepcopy(dict(focus))))
    snapshot_schema = int(snapshot.get("schema_version", 0))
    if snapshot_schema != 2:
        raise PolicyCoreError(
            f"unsupported round snapshot schema_version {snapshot_schema}"
        )
    if snapshot.get("policy_version") != POLICY_VERSION:
        raise PolicyCoreError(
            f"unsupported round policy_version {snapshot.get('policy_version')!r}"
        )
    if len(specs) != ROUND_TICKET_COUNT:
        raise PolicyCoreError(
            f"round portfolio must contain {ROUND_TICKET_COUNT} tickets, "
            f"got {len(specs)}"
        )
    tickets: list[dict[str, Any]] = []
    for order, (name, focus) in enumerate(specs):
        role = "focus" if focus is not None else name.rsplit("-", 1)[0]
        ticket_id = f"r{round_number:04d}-{name}"
        tickets.append(
            {
                "ticket_id": ticket_id,
                "role": role,
                "order": order,
                "phase": "regular",
                "phase_id": phase_id,
                "round": round_number,
                "super_cycle": (round_number - 1) // 2 + 1,
                "status": "pending",
                "recovery_depth": 0,
                "focus": focus,
                "focus_id": focus.get("focus_id") if focus else None,
                "policy_version": snapshot["policy_version"],
                "policy_revision": snapshot["policy_revision"],
                "policy_snapshot_hash": snapshot["snapshot_hash"],
                "human_focus_precedence": bool(
                    snapshot.get("human_focus_precedence", True)
                ),
                "human_intervention_ids": (
                    [str(focus.get("source_intervention_id"))]
                    if focus and focus.get("source_intervention_id")
                    else []
                ),
            }
        )
    return tickets
