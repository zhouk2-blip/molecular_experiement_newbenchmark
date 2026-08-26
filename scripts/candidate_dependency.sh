#!/usr/bin/env bash
# Fetch public wheels without executing package code, then install offline.
# Usage: candidate_dependency.sh WORKTREE RUN_TAG 'package requirement'
set -euo pipefail
repo="$(git rev-parse --show-toplevel)"
cd "$repo"

candidate_root="$1"
run_tag="$2"
requirement="$3"
[[ "$run_tag" =~ ^[A-Za-z0-9._-]+$ ]] \
  || { echo "candidate_dependency: invalid run tag" >&2; exit 2; }
candidate_root="$(python3 -c '
import pathlib,sys
repo=pathlib.Path(sys.argv[1]).resolve()
candidate=pathlib.Path(sys.argv[2]).resolve()
relative=candidate.relative_to(repo)
if len(relative.parts) != 2 or relative.parts[0] != ".worktrees" or not relative.parts[1].startswith("slot-"):
    raise SystemExit("candidate_dependency: WORKTREE must be one .worktrees/slot-N")
print(candidate)
' "$repo" "$candidate_root")"

campaign="$repo/runs/$run_tag/campaign.json"
evaluator_py="$repo/.evaluator-venv/bin/python"
candidate_env="$candidate_root/runs/staging/.venv"
node_wheelhouse="$candidate_root/runs/staging/wheelhouse"
base_wheelhouse="$repo/runs/$run_tag/wheelhouse"
[ -s "$campaign" ] && [ -x "$evaluator_py" ] && [ -x "$candidate_env/bin/python" ] \
  || { echo "candidate_dependency: campaign or environment is missing" >&2; exit 1; }
"$evaluator_py" scripts/wheelhouse.py verify "$base_wheelhouse" >/dev/null
normalized="$($evaluator_py scripts/wheelhouse.py validate-requirement "$requirement" \
  | "$evaluator_py" -c 'import json,sys; print(json.load(sys.stdin)["requirement"])')"
torch_index="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["torch_index_url"])' "$campaign")"

download_dir="$(mktemp -d "${TMPDIR:-/tmp}/haco-wheel-fetch.XXXXXX")"
cleanup() {
  case "$download_dir" in
    "${TMPDIR:-/tmp}"/haco-wheel-fetch.*) rm -rf -- "$download_dir" ;;
  esac
}
trap cleanup EXIT

"$evaluator_py" -m pip --isolated download --quiet --only-binary=:all: \
  --index-url https://pypi.org/simple \
  --extra-index-url "$torch_index" --dest "$download_dir" "$normalized"
"$evaluator_py" scripts/wheelhouse.py ingest "$download_dir" "$node_wheelhouse" >/dev/null

UV_BIN="$(command -v uv || true)"
if [ -z "$UV_BIN" ] && [ -x "${HOME}/.local/bin/uv" ]; then
  UV_BIN="${HOME}/.local/bin/uv"
fi
[ -n "$UV_BIN" ] || { echo "candidate_dependency: uv is required" >&2; exit 1; }
VIRTUAL_ENV="$candidate_env" "$UV_BIN" pip install --quiet --no-index \
  --find-links "$base_wheelhouse/index" \
  --find-links "$node_wheelhouse/index" "$normalized"
VIRTUAL_ENV="$candidate_env" "$UV_BIN" pip freeze \
  > "$candidate_root/runs/staging/requirements.lock"
"$evaluator_py" scripts/wheelhouse.py verify-lock \
  "$candidate_root/runs/staging/requirements.lock" \
  "$base_wheelhouse" "$node_wheelhouse" >/dev/null
echo "candidate_dependency ok: $normalized"
