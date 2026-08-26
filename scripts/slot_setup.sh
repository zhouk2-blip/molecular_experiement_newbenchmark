#!/usr/bin/env bash
# Create one build worktree and node venv without reserving execution hardware.
# Usage: slot_setup.sh N parent_ref branch run_tag op pair_file [parent_sha]
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

UV_BIN="$(command -v uv || true)"
if [ -z "$UV_BIN" ] && [ -x "${HOME}/.local/bin/uv" ]; then
  UV_BIN="${HOME}/.local/bin/uv"
fi
[ -n "$UV_BIN" ] || { echo "slot_setup: uv is required" >&2; exit 1; }

N="$1"; parent_ref="$2"; branch="$3"; run_tag="$4"; op="$5"; pair_file="$6"
parent_sha="${7:-}"; WT=".worktrees/slot-$N"; campaign="runs/$run_tag/campaign.json"
[ ! -e "$WT" ] || { echo "slot_setup: occupied slot $N" >&2; exit 1; }
[ -s "$campaign" ] || { echo "slot_setup: missing campaign.json" >&2; exit 1; }
[ -s "$pair_file" ] || { echo "slot_setup: missing pair file $pair_file" >&2; exit 1; }
[ ! -e ".slots/slot-$N.lease.json" ] \
  || { echo "slot_setup: slot $N still owns an execution lease" >&2; exit 1; }
python3 scripts/graph_policy.py verify --run-tag "$run_tag" --slot "$N" \
  --operator "$op" --parent "$parent_sha" --pair-file "$pair_file" >/dev/null

# Prevent a newly assigned node from inheriting stale operator output.
mkdir -p .slots
rm -f ".slots/slot-$N.hypothesis" ".slots/slot-$N.device" \
  ".slots/slot-$N.device_reason" ".slots/slot-$N.change_tags.json" \
  ".slots/slot-$N.finding" \
  ".slots/slot-$N.state"
git worktree add -b "$branch" "$WT" "$parent_ref"
printf '%s\n' cuda > ".slots/slot-$N.device"
printf '%s\n' 'fixed by Campaign CUDA-only execution policy' \
  > ".slots/slot-$N.device_reason"
ln -s ../../data "$WT/data"
ln -s ../../.candidate-cache "$WT/.candidate-cache"
mkdir -p "$WT/runs/staging"
chmod 444 "$WT/evaluate.py" "$WT/prepare.py" "$WT/benchmark_tasks.json" \
  "$WT/candidate_execution.py" "$WT/prepared_artifact.py" \
  "$WT/evaluation_contract.py" "$WT/schemas/"*.json \
  "$WT/analysis_contract.py" \
  "$WT/scripts/finalization_marker.py" \
  "$WT/program.md" "$WT/contract.md" \
  "$WT/requirements.txt" "$WT/requirements-candidate.txt" \
  "$WT/requirements-evaluator.txt"

lock="runs/$run_tag/base.lock"; venv_source="base"
base_wheelhouse="runs/$run_tag/wheelhouse"
node_wheelhouse="$WT/runs/staging/wheelhouse"
if [ -n "$parent_sha" ]; then
  parent_short="$(git rev-parse --short "$parent_sha")"
  lock="runs/$run_tag/$parent_short/requirements.lock"
  venv_source="parent"
  parent_wheelhouse="runs/$run_tag/$parent_short/wheelhouse"
  if [ -d "$parent_wheelhouse" ]; then
    mkdir -p "$node_wheelhouse"
    cp -a "$parent_wheelhouse/." "$node_wheelhouse/"
    python3 scripts/wheelhouse.py verify "$node_wheelhouse" >/dev/null
  fi
fi
[ -s "$lock" ] || { echo "slot_setup: missing environment lock $lock" >&2; exit 1; }
python3 scripts/wheelhouse.py verify "$base_wheelhouse" >/dev/null
"$UV_BIN" venv --python 3.10 "$WT/runs/staging/.venv"
install_args=(--quiet --no-index --find-links "$base_wheelhouse/index")
wheelhouse_args=("$base_wheelhouse")
[ ! -s "$node_wheelhouse/manifest.json" ] \
  || {
    install_args+=(--find-links "$node_wheelhouse/index")
    wheelhouse_args+=("$node_wheelhouse")
  }
python3 scripts/wheelhouse.py verify-lock "$lock" "${wheelhouse_args[@]}" >/dev/null
VIRTUAL_ENV="$WT/runs/staging/.venv" "$UV_BIN" pip install \
  "${install_args[@]}" -r "$lock"

pair="$(cat "$pair_file")"
message=(-m "$op: [RUNNING]" -m "pair: $pair")
[ -n "$parent_sha" ] && message+=(-m "parent: $parent_sha")
git -C "$WT" commit --allow-empty "${message[@]}"
printf '%s\n' building > ".slots/slot-$N.state"
echo "slot_setup ok: slot=$N branch=$branch venv=$venv_source"
