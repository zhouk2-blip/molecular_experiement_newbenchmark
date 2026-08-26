#!/usr/bin/env bash
# Run one candidate under an independently acquired CUDA lease.
# Usage: slot_run.sh N run_tag [--smoke]
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

N="$1"; run_tag="$2"; mode="${3:-}"; repo="$PWD"; WT=".worktrees/slot-$N"
campaign="runs/$run_tag/campaign.json"
candidate_staging="$WT/runs/staging"
candidate_py="$candidate_staging/.venv/bin/python"
evaluator_py="$repo/.evaluator-venv/bin/python"
device_file=".slots/slot-$N.device"
lease_file=".slots/slot-$N.lease.json"
[ -s "$WT/optimize.py" ] || { echo "slot_run: missing optimize.py" >&2; exit 1; }
[ -x "$candidate_py" ] || { echo "slot_run: missing Candidate venv" >&2; exit 1; }
[ -x "$evaluator_py" ] || { echo "slot_run: missing Evaluator venv" >&2; exit 1; }
[ -s "$campaign" ] || { echo "slot_run: missing campaign.json" >&2; exit 1; }
[ -s "$device_file" ] || { echo "slot_run: missing fixed CUDA device record" >&2; exit 1; }

[ -s "$lease_file" ] || bash scripts/resource_acquire.sh "$N" "$run_tag"
mapfile -t lease_fields < <(
  python3 scripts/resource_lease.py fields "$N" "$run_tag"
)
[ "${#lease_fields[@]}" -eq 6 ] \
  || { echo "slot_run: invalid execution lease" >&2; exit 1; }
device="${lease_fields[0]}"
[ "$device" = cuda ] || { echo "slot_run: formal lease must use cuda" >&2; exit 1; }
resource_id="${lease_fields[5]}"
node_timeout="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["node_timeout_seconds"])' "$campaign")"
staging="$WT/runs/staging"
[ "$mode" = --smoke ] && staging="$WT/runs/staging-smoke"
mkdir -p "$staging" "$repo/.slots" "$repo/.candidate-cache"
cp "$lease_file" "$staging/resource_allocation.json"

UV_BIN="$(command -v uv || true)"
if [ -z "$UV_BIN" ] && [ -x "${HOME}/.local/bin/uv" ]; then
  UV_BIN="${HOME}/.local/bin/uv"
fi
[ -n "$UV_BIN" ] || { echo "slot_run: uv is required" >&2; exit 1; }
VIRTUAL_ENV="$WT/runs/staging/.venv" "$UV_BIN" pip freeze > "$staging/requirements.lock"
base_wheelhouse="$repo/runs/$run_tag/wheelhouse"
node_wheelhouse="$candidate_staging/wheelhouse"
python3 scripts/wheelhouse.py verify "$base_wheelhouse" >/dev/null
package_manifest_args=(--package-manifest "$base_wheelhouse/manifest.json")
wheelhouse_args=("$base_wheelhouse")
if [ -s "$node_wheelhouse/manifest.json" ]; then
  python3 scripts/wheelhouse.py verify "$node_wheelhouse" >/dev/null
  package_manifest_args+=(--package-manifest "$node_wheelhouse/manifest.json")
  wheelhouse_args+=("$node_wheelhouse")
fi
python3 scripts/wheelhouse.py verify-lock "$staging/requirements.lock" \
  "${wheelhouse_args[@]}" >/dev/null
mapfile -t execution_fields < <(
  python3 -c '
import json,sys
campaign=json.load(open(sys.argv[1]))
if campaign.get("schema_version") != 2:
    raise SystemExit("slot_run: Campaign requires schema_version=2")
execution=campaign.get("candidate_execution", {})
device=sys.argv[2]
print(execution.get("adapter", ""))
print(execution.get("image", ""))
print(execution.get("isolation_reports", {}).get(device, ""))
' "$campaign" "$device"
)
[ "${#execution_fields[@]}" -eq 3 ] \
  || { echo "slot_run: invalid Candidate Execution configuration" >&2; exit 1; }
adapter="${execution_fields[0]}"
candidate_image="${execution_fields[1]}"
isolation_report="${execution_fields[2]}"
[ "$adapter" = apptainer ] \
  || { echo "slot_run: formal Campaign requires Apptainer" >&2; exit 1; }
[ -f "$candidate_image" ] && [ -f "$isolation_report" ] \
  || { echo "slot_run: missing image or Isolation Report" >&2; exit 1; }
session_suffix=full
[ "$mode" = --smoke ] && session_suffix=smoke
session_root="${TMPDIR:-/tmp}/haco-$run_tag-slot-$N-$session_suffix"
mkdir -p "$session_root"

command=(
  "$evaluator_py" "$repo/evaluate.py"
  --candidate "$WT/optimize.py"
  --candidate-python "$candidate_py"
  --candidate-execution apptainer
  --candidate-image "$candidate_image"
  --isolation-report "$isolation_report"
  --session-root "$session_root"
  --config "$repo/benchmark_tasks.json"
  --data-dir "$repo/data"
  --output-dir "$staging"
  --artifact-cache "$repo/.candidate-cache"
  --requirements-lock "$staging/requirements.lock"
  "${package_manifest_args[@]}"
  --device "$device"
  --seed 0
)

if [ "$mode" = --smoke ]; then
  smoke_budget="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["smoke_budget"])' "$campaign")"
  bash scripts/run_with_lease.sh "$N" "$run_tag" "$node_timeout" "${command[@]}" \
    --oracle-backend fake --budget "$smoke_budget" --allow-nonstandard-budget \
    > "$staging/smoke.log" 2>&1
  printf '%s\n' smoke_passed > ".slots/slot-$N.state"
  echo "slot_run smoke ok: slot=$N device=$device resource=$resource_id"
  exit 0
fi

printf '%s\n' running > ".slots/slot-$N.state"
node_sha="$(git -C "$WT" rev-parse --short HEAD)"
nohup bash -c '
  runner="$1"; log="$2"; events="$3"; slot="$4"; run_tag="$5"; node_sha="$6"
  limit="$7"; shift 7
  bash "$runner" "$slot" "$run_tag" "$limit" "$@" > "$log" 2>&1
  code=$?
  printf "run_tag=%s slot=%s node=%s exit=%s\n" \
    "$run_tag" "$slot" "$node_sha" "$code" >> "$events"
' _ "$repo/scripts/run_with_lease.sh" "$staging/run.log" \
  "$repo/.slots/events.log" "$N" "$run_tag" "$node_sha" "$node_timeout" \
  "${command[@]}" \
  </dev/null >/dev/null 2>&1 &

echo "slot_run launched: slot=$N device=$device resource=$resource_id candidate_python=$candidate_py"
