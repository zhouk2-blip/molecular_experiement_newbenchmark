#!/usr/bin/env bash
# Acquire the fixed CUDA execution lease after the operator finishes building.
# Usage: resource_acquire.sh N run_tag
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

N="$1"
run_tag="$2"
mkdir -p .slots
python3 scripts/resource_lease.py acquire "$N" "$run_tag"
state_file=".slots/slot-$N.state"
state="$(cat "$state_file" 2>/dev/null || true)"
case "$state" in
  smoke_passed|running|parsed) ;;
  *) printf '%s\n' leased > "$state_file" ;;
esac
echo "resource_acquire ok: slot=$N"
