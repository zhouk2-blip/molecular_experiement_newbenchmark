#!/usr/bin/env bash
# Release the execution lease attached to one build slot. Idempotent.
# Usage: resource_release.sh N run_tag
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

N="$1"
run_tag="$2"
python3 scripts/resource_lease.py release "$N" "$run_tag"
echo "resource_release ok: slot=$N"
