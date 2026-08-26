#!/usr/bin/env bash
# Append the operator's hypothesis and fixed Campaign device to the running node.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
N="$1"; WT=".worktrees/slot-$N"
hypothesis_file=".slots/slot-$N.hypothesis"
device_file=".slots/slot-$N.device"
device_reason_file=".slots/slot-$N.device_reason"
change_tags_file=".slots/slot-$N.change_tags.json"
selection_file=".slots/slot-$N.selection.json"
[ -s "$hypothesis_file" ] || { echo "slot_register: missing hypothesis for slot=$N" >&2; exit 1; }
[ -s "$device_file" ] || { echo "slot_register: missing device for slot=$N" >&2; exit 1; }
[ -s "$device_reason_file" ] || { echo "slot_register: missing device reason for slot=$N" >&2; exit 1; }
[ -s "$selection_file" ] || { echo "slot_register: missing policy selection for slot=$N" >&2; exit 1; }
body="$(git -C "$WT" log -1 --format='%B')"
subject="$(git -C "$WT" log -1 --format='%s')"
case "$body" in *"[RUNNING]"*) ;; *) echo "slot_register: not RUNNING"; exit 0;; esac
editing_operator=""
[[ "$subject" == draft:* ]] && editing_operator="draft"
[[ "$subject" == improve:* ]] && editing_operator="improve"
if [ -n "$editing_operator" ] && [ ! -s "$change_tags_file" ]; then
  echo "slot_register: $editing_operator requires bound change_tags JSON" >&2
  exit 1
fi
hypothesis="$(cat "$hypothesis_file")"
hypothesis="${hypothesis#hypothesis: }"
[ -n "$hypothesis" ] || { echo "slot_register: hypothesis is empty" >&2; exit 1; }
device="$(cat "$device_file")"
device="${device#device: }"
device="$(printf '%s' "$device" | tr -d '[:space:]')"
case "$device" in cuda) ;; *) echo "slot_register: formal nodes require device=cuda" >&2; exit 1;; esac
device_reason="$(cat "$device_reason_file")"
device_reason="${device_reason#device_reason: }"
[ -n "$device_reason" ] || { echo "slot_register: device reason is empty" >&2; exit 1; }

change_tags=""
if [ -s "$change_tags_file" ]; then
  change_tags="$(
    python3 -c '
import json,sys
from scripts.policy_core.intents import normalize_change_tags
d=normalize_change_tags(json.load(open(sys.argv[1])))
print(json.dumps(d,sort_keys=True,separators=(",",":")))
' "$change_tags_file"
  )"
fi

if [ -n "$editing_operator" ]; then
  mapfile -t bound_intent < <(
    python3 -c '
import json,sys
from scripts.policy_core.intents import validate_bound_slot_metadata
decision=json.load(open(sys.argv[1]))
hypothesis=open(sys.argv[2]).read().removeprefix("hypothesis: ").strip()
tags=json.load(open(sys.argv[3]))
metadata=validate_bound_slot_metadata(decision,hypothesis,tags,sys.argv[4])
print(metadata["hypothesis"])
print(json.dumps(metadata["change_tags"],sort_keys=True,separators=(",",":")))
' "$selection_file" "$hypothesis_file" "$change_tags_file" "$editing_operator"
  )
  [ "${#bound_intent[@]}" -eq 2 ] \
    || { echo "slot_register: invalid bound intent metadata" >&2; exit 1; }
  [ "$hypothesis" = "${bound_intent[0]}" ] \
    || { echo "slot_register: hypothesis differs from bound intent" >&2; exit 1; }
  [ "$change_tags" = "${bound_intent[1]}" ] \
    || { echo "slot_register: change_tags differ from bound intent" >&2; exit 1; }
fi

message=(-m "$body")
changed=false
if ! printf '%s\n' "$body" | grep -q '^hypothesis:'; then
  message+=(-m "hypothesis: $hypothesis")
  changed=true
fi
if ! printf '%s\n' "$body" | grep -q '^device:'; then
  message+=(-m "device: $device")
  changed=true
fi
if ! printf '%s\n' "$body" | grep -q '^device_reason:'; then
  message+=(-m "device_reason: $device_reason")
  changed=true
fi
if [ -n "$change_tags" ] \
  && ! printf '%s\n' "$body" | grep -q '^change_tags:'; then
  message+=(-m "change_tags: $change_tags")
  changed=true
fi
mapfile -t policy_fields < <(
  python3 -c '
import json,sys
d=json.load(open(sys.argv[1]))
shortlist=",".join(str(x.get("node_sha","")) for x in d.get("shortlist",[]))
for value in (
    d.get("policy_version",""),
    d.get("ticket_id",""),
    d.get("role",""),
    d.get("edge_type",""),
    d.get("selected_parent") or "",
    shortlist,
    d.get("selection_reason",""),
):
    print(str(value).replace("\n"," "))
' "$selection_file"
)
[ "${#policy_fields[@]}" -eq 7 ] \
  || { echo "slot_register: invalid policy selection metadata" >&2; exit 1; }
policy_keys=(
  policy_version ticket ticket_role edge_type selection_parent
  selection_shortlist selection_reason
)
for ((i=0; i<${#policy_keys[@]}; i++)); do
  key="${policy_keys[$i]}"
  value="${policy_fields[$i]}"
  if [ -n "$value" ] && ! printf '%s\n' "$body" | grep -q "^${key}:"; then
    message+=(-m "${key}: $value")
    changed=true
  fi
done
if [ "$changed" = true ]; then
  git -C "$WT" add optimize.py
  git -C "$WT" commit --amend --allow-empty "${message[@]}"
fi
state_file=".slots/slot-$N.state"
state="$(cat "$state_file" 2>/dev/null || true)"
case "$state" in
  leased|smoke_passed|running|parsed) ;;
  *) printf '%s\n' ready > "$state_file" ;;
esac
echo "slot_register ok: slot=$N device=$device"
