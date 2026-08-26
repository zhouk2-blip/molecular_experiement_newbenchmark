#!/usr/bin/env bash
# Start the read-only HACO campaign dashboard.
# Usage: dashboard.sh [--run-tag NAME] [--host HOST] [--port PORT] [--open]
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/.." && pwd)"
python_bin="${HACO_DASHBOARD_PYTHON:-python3}"

cd "$repo_root"
exec "$python_bin" dashboard/server.py --repo "$repo_root" "$@"
