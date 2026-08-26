"""Append-only human-intervention ledger and policy compiler."""
from __future__ import annotations

import copy
import datetime as dt
import json
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

from .models import (
    FOCUS_LIMIT,
    INTERVENTION_SCHEMA_VERSION,
    PolicyCoreError,
    canonical_hash,
    normalize_focus,
    validate_autonomous_profiles,
    validate_proposal,
)


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def read_events(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    events: list[dict[str, Any]] = []
    content = path.read_text(encoding="utf-8")
    lines = content.splitlines()
    previous_hash: str | None = None
    for index, raw in enumerate(lines, start=1):
        try:
            event = json.loads(raw)
        except json.JSONDecodeError:
            if index == len(lines) and not content.endswith("\n"):
                continue
            raise PolicyCoreError(f"invalid intervention ledger line {index}")
        if not isinstance(event, dict):
            raise PolicyCoreError(f"intervention ledger line {index} is not an object")
        if event.get("previous_hash") != previous_hash:
            raise PolicyCoreError(
                f"intervention ledger hash chain breaks at line {index}"
            )
        supplied_hash = str(event.get("event_hash") or "")
        hash_input = copy.deepcopy(event)
        hash_input.pop("event_hash", None)
        if supplied_hash != canonical_hash(hash_input):
            raise PolicyCoreError(
                f"intervention ledger event hash is invalid at line {index}"
            )
        events.append(event)
        previous_hash = supplied_hash
    return events


def latest_records(events: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    records: dict[str, dict[str, Any]] = {}
    for event in events:
        record = event.get("record")
        if isinstance(record, Mapping) and record.get("intervention_id"):
            records[str(record["intervention_id"])] = copy.deepcopy(dict(record))
    return records


def _append(path: Path, event: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = (
        json.dumps(event, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        + "\n"
    ).encode("utf-8")
    descriptor = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    try:
        os.write(descriptor, encoded)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def repair_partial_tail(path: Path) -> None:
    if not path.is_file():
        return
    content = path.read_text(encoding="utf-8")
    if not content or content.endswith("\n"):
        return
    prefix, separator, tail = content.rpartition("\n")
    try:
        json.loads(tail)
    except json.JSONDecodeError:
        repaired = prefix + ("\n" if separator and prefix else "")
    else:
        repaired = content + "\n"
    temporary = path.with_name(f".{path.name}.repair")
    temporary.write_text(repaired, encoding="utf-8")
    os.replace(temporary, path)


def append_transition(
    path: Path, record: Mapping[str, Any], event_type: str
) -> dict[str, Any]:
    repair_partial_tail(path)
    events = read_events(path)
    sequence = int(events[-1].get("sequence", 0)) + 1 if events else 1
    previous_hash = str(events[-1].get("event_hash") or "") if events else None
    payload = {
        "schema_version": INTERVENTION_SCHEMA_VERSION,
        "sequence": sequence,
        "timestamp": utc_now(),
        "type": event_type,
        "previous_hash": previous_hash,
        "record": copy.deepcopy(dict(record)),
    }
    payload["event_hash"] = canonical_hash(payload)
    _append(path, payload)
    return payload


def current_revision(events: Sequence[Mapping[str, Any]]) -> int:
    return max(
        (
            int((event.get("record") or {}).get("confirmed_revision") or 0)
            for event in events
        ),
        default=0,
    )


def _next_id(records: Mapping[str, Any], prefix: str) -> str:
    used: list[int] = []
    for identifier in records:
        if identifier.startswith(prefix + "-"):
            try:
                used.append(int(identifier.rsplit("-", 1)[1]))
            except ValueError:
                continue
    return f"{prefix}-{max(used, default=0) + 1:04d}"


def _next_focus_id(records: Mapping[str, Mapping[str, Any]]) -> str:
    identifiers: dict[str, Any] = {}
    for record in records.values():
        proposal = record.get("proposal") or {}
        focus = proposal.get("focus") or {}
        focus_id = focus.get("focus_id")
        if focus_id:
            identifiers[str(focus_id)] = True
    return _next_id(identifiers, "focus")


def propose(
    ledger: Path,
    raw_proposal: Mapping[str, Any],
    *,
    author: str | None = None,
    session_id: str | None = None,
    proposed_round: int,
    graph_sequence: int,
) -> dict[str, Any]:
    proposal = validate_proposal(raw_proposal)
    events = read_events(ledger)
    records = latest_records(events)
    intervention_id = _next_id(records, "intervention")
    if proposal["action"] in {"add_focus", "replace_focus"}:
        raw_focus = dict(proposal["focus"])
        focus_id = str(raw_focus.get("focus_id") or _next_focus_id(records))
        proposal["focus"] = normalize_focus(raw_focus, focus_id)
    record = {
        "schema_version": INTERVENTION_SCHEMA_VERSION,
        "intervention_id": intervention_id,
        "status": "proposed",
        "created_at": utc_now(),
        "updated_at": utc_now(),
        "author": author,
        "session_id": session_id,
        "base_policy_revision": current_revision(events),
        "proposed_round": int(proposed_round),
        "graph_sequence": int(graph_sequence),
        "proposal": proposal,
    }
    append_transition(ledger, record, "intervention_proposed")
    return record


def transition(
    ledger: Path,
    intervention_id: str,
    status: str,
    *,
    patch: Mapping[str, Any] | None = None,
    event_type: str | None = None,
) -> dict[str, Any]:
    records = latest_records(read_events(ledger))
    record = records.get(intervention_id)
    if record is None:
        raise PolicyCoreError(f"unknown intervention {intervention_id}")
    updated = copy.deepcopy(record)
    updated.update(copy.deepcopy(dict(patch or {})))
    updated["status"] = status
    updated["updated_at"] = utc_now()
    append_transition(ledger, updated, event_type or f"intervention_{status}")
    return updated


def clarify(
    ledger: Path, intervention_id: str, patch: Mapping[str, Any]
) -> dict[str, Any]:
    records = latest_records(read_events(ledger))
    record = records.get(intervention_id)
    if record is None:
        raise PolicyCoreError(f"unknown intervention {intervention_id}")
    if record.get("status") not in {"needs_clarification", "proposed"}:
        raise PolicyCoreError("only proposed interventions can be clarified")
    proposal = copy.deepcopy(record["proposal"])
    proposal.update(copy.deepcopy(dict(patch)))
    proposal = validate_proposal(proposal)
    if proposal["action"] in {"add_focus", "replace_focus"}:
        current_focus = (record.get("proposal") or {}).get("focus") or {}
        raw_focus = dict(proposal["focus"])
        focus_id = str(raw_focus.get("focus_id") or current_focus.get("focus_id") or "")
        proposal["focus"] = normalize_focus(raw_focus, focus_id)
    return transition(
        ledger,
        intervention_id,
        "proposed",
        patch={"proposal": proposal, "clarification": copy.deepcopy(dict(patch))},
        event_type="intervention_clarified",
    )


def confirm(
    ledger: Path, intervention_id: str, *, effective_round: int
) -> dict[str, Any]:
    events = read_events(ledger)
    records = latest_records(events)
    record = records.get(intervention_id)
    if record is None:
        raise PolicyCoreError(f"unknown intervention {intervention_id}")
    if record.get("status") != "proposed":
        raise PolicyCoreError("only a proposed intervention can be confirmed")
    revision = current_revision(events)
    if int(record.get("base_policy_revision", 0)) != revision:
        transition(
            ledger,
            intervention_id,
            "stale",
            patch={"stale_against_revision": revision},
        )
        raise PolicyCoreError(
            f"intervention is stale against policy revision {revision}; repropose it"
        )
    return transition(
        ledger,
        intervention_id,
        "confirmed_pending",
        patch={
            "confirmed_at": utc_now(),
            "confirmed_revision": revision + 1,
            "effective_round": int(effective_round),
        },
        event_type="intervention_confirmed",
    )


def activate_due(ledger: Path, round_number: int) -> list[str]:
    activated: list[str] = []
    records = latest_records(read_events(ledger))
    for intervention_id, record in sorted(records.items()):
        if record.get("status") != "confirmed_pending":
            continue
        if int(record.get("effective_round", 0)) > round_number:
            continue
        transition(
            ledger,
            intervention_id,
            "active",
            patch={"activated_at": utc_now()},
            event_type="intervention_activated",
        )
        activated.append(intervention_id)
    return activated


def compiled_policy(
    base_config: Mapping[str, Any],
    events: Sequence[Mapping[str, Any]],
    round_number: int,
) -> dict[str, Any]:
    """Purpose: Replay confirmed interventions into one effective policy.

    Input:
        base_config: Campaign graph-policy defaults.
        events: Intervention-ledger events in append order.
        round_number: Round whose effective policy is requested.
    Output:
        Effective config, persistent focuses, feedback, and revision metadata.
    """
    records = latest_records(events)
    applicable = [
        record
        for record in records.values()
        if record.get("status") in {"confirmed_pending", "active"}
        and int(record.get("effective_round", 0)) <= round_number
    ]
    applicable.sort(
        key=lambda record: (
            int(record.get("confirmed_revision") or 0),
            str(record.get("intervention_id")),
        )
    )
    reverted = {
        str((record.get("proposal") or {}).get("target_intervention_id"))
        for record in applicable
        if (record.get("proposal") or {}).get("action") == "revert_intervention"
    }
    focuses: dict[str, dict[str, Any]] = {}
    feedback: list[dict[str, Any]] = []
    config = copy.deepcopy(dict(base_config))
    applied: list[str] = []
    for record in applicable:
        intervention_id = str(record["intervention_id"])
        proposal = record.get("proposal") or {}
        action = str(proposal.get("action"))
        if intervention_id in reverted or action == "revert_intervention":
            continue
        if action == "add_focus":
            focus = copy.deepcopy(proposal["focus"])
            focus["source_intervention_id"] = intervention_id
            focuses[str(focus["focus_id"])] = focus
        elif action == "replace_focus":
            focuses.pop(str(proposal["target_focus_id"]), None)
            focus = copy.deepcopy(proposal["focus"])
            focus["source_intervention_id"] = intervention_id
            focuses[str(focus["focus_id"])] = focus
        elif action == "shutdown_focus":
            focuses.pop(str(proposal["target_focus_id"]), None)
        elif action == "update_autonomous_profiles":
            config["autonomous_profiles"] = validate_autonomous_profiles(
                proposal["autonomous_profiles"]
            )
        elif action in {
            "block_node",
            "block_fingerprint",
            "block_lineage",
            "boost_tag",
            "suppress_tag",
        }:
            feedback.append(
                {
                    "id": intervention_id,
                    "action": action,
                    "target": str(proposal["target"]),
                }
            )
        applied.append(intervention_id)
    if len(focuses) > FOCUS_LIMIT:
        raise PolicyCoreError(f"active focus limit exceeded: {len(focuses)}")
    return {
        "config": config,
        "focuses": [focuses[key] for key in sorted(focuses)],
        "feedback": feedback,
        "applied_intervention_ids": applied,
        "policy_revision": max(
            (int(record.get("confirmed_revision") or 0) for record in applicable),
            default=0,
        ),
    }


def render_markdown(ledger: Path, destination: Path) -> None:
    events = read_events(ledger)
    records = latest_records(events)
    lines = [
        "# Human graph-policy interventions",
        "",
        "> Generated from `interventions.jsonl`; do not edit this file as runtime input.",
        "",
    ]
    for intervention_id, record in sorted(records.items()):
        proposal = record.get("proposal") or {}
        timeline = [
            event
            for event in events
            if str((event.get("record") or {}).get("intervention_id"))
            == intervention_id
        ]
        lines.extend(
            [
                f"## {intervention_id} — {record.get('status')}",
                "",
                f"- Action: `{proposal.get('action')}`",
                f"- Raw instruction: {proposal.get('raw_instruction')}",
                f"- Trigger nodes: {proposal.get('trigger_nodes', [])}",
                f"- Observed frontier: {proposal.get('observed_frontier', [])}",
                f"- Graph sequence: {record.get('graph_sequence')}",
                f"- Proposed round: {record.get('proposed_round')}",
                f"- Effective round: {record.get('effective_round')}",
                f"- Base/confirmed revision: {record.get('base_policy_revision')} / "
                f"{record.get('confirmed_revision')}",
                f"- Author/session: {record.get('author')} / {record.get('session_id')}",
                "",
                "### Timeline",
                "",
                *[
                    f"- #{event.get('sequence')} `{event.get('type')}` at "
                    f"{event.get('timestamp')} → "
                    f"`{(event.get('record') or {}).get('status')}`"
                    for event in timeline
                ],
                "",
                "### Latest structured proposal",
                "",
                "```json",
                json.dumps(proposal, indent=2, sort_keys=True, ensure_ascii=False),
                "```",
                "",
            ]
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(f".{destination.name}.tmp")
    temporary.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(temporary, destination)
