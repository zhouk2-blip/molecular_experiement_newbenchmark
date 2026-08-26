#!/usr/bin/env bash
# Parse a full run or register a smoke failure.
# Usage: slot_parse.sh N run_tag exit_code | slot_parse.sh N run_tag --smoke
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
N="$1"; run_tag="$2"; mode="$3"; WT=".worktrees/slot-$N"; staging="$WT/runs/staging"
mkdir -p "$staging"
status="crash"; val_score=""
if [ "$mode" = --smoke ]; then
  [ -f "$WT/runs/staging-smoke/smoke.log" ] \
    && mv "$WT/runs/staging-smoke/smoke.log" "$staging/smoke.log"
  [ -f "$WT/runs/staging-smoke/resource_allocation.json" ] \
    && mv "$WT/runs/staging-smoke/resource_allocation.json" \
      "$staging/resource_allocation.json"
else
  final_line="$(tail -n 1 "$staging/run.log" 2>/dev/null || true)"
  case "$final_line" in val_score:\ *) val_score="${final_line#val_score: }" ;; esac
  summary_ok=false
  summary_valid=false
  if [ -f "$staging/summary.json" ]; then
    if python3 evaluation_contract.py "$staging/summary.json" >/dev/null 2>&1; then
      summary_valid=true
    fi
    if python3 evaluation_contract.py "$staging/summary.json" \
      --require-standard >/dev/null 2>&1; then
      summary_ok=true
    fi
  fi
  if [ "$mode" = 0 ] && [ "$summary_ok" = true ] \
    && printf '%s' "$val_score" | grep -Eq '^[0-9]+([.][0-9]+)?([eE][-+]?[0-9]+)?$'; then
    status=ok
  elif [ "$summary_valid" = true ]; then
    parsed_status="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("status",""))' "$staging/summary.json")"
    [ "$parsed_status" = retryable ] && status=retryable
  elif [ -f "$staging/summary.json" ]; then
    status=retryable
  elif [ "$mode" = 124 ] || [ "$mode" = 137 ] || [ "$mode" = 143 ]; then
    # Timeout/SIGKILL/SIGTERM without a summary is an infrastructure result.
    status=retryable
  fi
fi
cat > "$staging/parsed.env" <<EOF
status=$status
val_score=$val_score
EOF
printf '%s\n' parsed > ".slots/slot-$N.state"
bash scripts/resource_release.sh "$N" "$run_tag"
echo "slot_parse ok: slot=$N status=$status val_score=${val_score:-}"
