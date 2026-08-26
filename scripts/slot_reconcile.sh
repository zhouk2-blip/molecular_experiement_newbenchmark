#!/usr/bin/env bash
# Recover build-node and execution-lease state after an orchestrator restart.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

run_tag="$1"
n_slots="$2"
python3 scripts/resource_lease.py reconcile 0 "$run_tag"
python3 scripts/graph_policy.py sync --run-tag "$run_tag" >/dev/null

mark_retryable() {
  local slot="$1"
  local reason="$2"
  local worktree=".worktrees/slot-$slot"
  local staging="$worktree/runs/staging"
  mkdir -p "$staging"
  cat > "$staging/parsed.env" <<EOF
status=retryable
val_score=
EOF
  printf 'finding: inconclusive — %s; retry unchanged\n' "$reason" \
    > ".slots/slot-$slot.finding"
  printf '%s\n' parsed > ".slots/slot-$slot.state"
  bash scripts/resource_release.sh "$slot" "$run_tag"
  echo "slot=$slot stalled -> retryable ($reason)"
}

for ((N=0; N<n_slots; N++)); do
  WT=".worktrees/slot-$N"
  state_file=".slots/slot-$N.state"
  lease_file=".slots/slot-$N.lease.json"
  finalized_marker=".slots/slot-$N.finalized.json"
  if [ -s "$finalized_marker" ]; then
    bash scripts/slot_finalize.sh "$N" "$run_tag" recovery
    echo "slot=$N finalization resumed from durable marker"
    continue
  fi
  if [ ! -d "$WT" ]; then
    [ ! -f "$lease_file" ] || bash scripts/resource_release.sh "$N" "$run_tag"
    rm -f "$state_file"
    echo "slot=$N idle"
    continue
  fi

  if pgrep -f "${WT}.*(evaluate.py|optimize.py)" >/dev/null 2>&1; then
    echo "slot=$N running"
    continue
  fi

  state="$(cat "$state_file" 2>/dev/null || true)"
  case "$state" in
    ready)
      echo "slot=$N ready -> acquire an execution lease"
      ;;
    leased)
      if [ -f "$lease_file" ]; then
        echo "slot=$N leased -> resume smoke"
      else
        printf '%s\n' ready > "$state_file"
        echo "slot=$N lease missing -> reacquire"
      fi
      ;;
    smoke_passed)
      echo "slot=$N smoke_passed -> launch full run"
      ;;
    parsed)
      [ ! -f "$lease_file" ] || bash scripts/resource_release.sh "$N" "$run_tag"
      echo "slot=$N parsed -> analyze and finalize"
      ;;
    running)
      node_sha="$(git -C "$WT" rev-parse --short HEAD)"
      event="$(
        grep -F "run_tag=$run_tag slot=$N node=$node_sha exit=" \
          .slots/events.log 2>/dev/null | tail -1 || true
      )"
      if [ -n "$event" ]; then
        exit_code="${event##*exit=}"
        scripts/slot_parse.sh "$N" "$run_tag" "$exit_code"
        echo "slot=$N completed while unattended -> parsed"
      else
        mark_retryable "$N" "worker disappeared without a completion event"
      fi
      ;;
    building|"")
      mark_retryable "$N" "operator/build step was interrupted"
      ;;
    *)
      mark_retryable "$N" "unknown state $state"
      ;;
  esac
done
