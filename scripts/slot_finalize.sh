#!/usr/bin/env bash
# Finalize the node, preserve artifacts, and release execution/build resources.
# Usage: slot_finalize.sh N run_tag op [parent_sha]
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
N="$1"; run_tag="$2"; op="$3"; parent_sha="${4:-}"; WT=".worktrees/slot-$N"
selection_file=".slots/slot-$N.selection.json"
finalized_marker=".slots/slot-$N.finalized.json"
marker_tool="scripts/finalization_marker.py"

resume_finalization() {
  python3 "$marker_tool" validate "$finalized_marker" \
    --run-tag "$run_tag" --slot "$N"
  local sha status artifact staging
  sha="$(python3 "$marker_tool" get "$finalized_marker" node_sha)"
  status="$(python3 "$marker_tool" get "$finalized_marker" status)"
  artifact="$(python3 "$marker_tool" get "$finalized_marker" artifact_dir)"
  staging="$WT/runs/staging"
  [ "$(python3 "$marker_tool" get "$finalized_marker" worktree)" = "$WT" ] \
    || { echo "slot_finalize: marker worktree mismatch" >&2; return 2; }
  [ "$artifact" = "runs/$run_tag/$sha" ] \
    || { echo "slot_finalize: marker artifact mismatch" >&2; return 2; }

  if [ -d "$staging" ] && [ ! -e "$artifact" ]; then
    # The reproducible lock is the artifact; the temporary environment is not.
    rm -rf -- "$staging/.venv"
    mkdir -p "runs/$run_tag"
    mv "$staging" "$artifact"
  elif [ ! -e "$staging" ] && [ -d "$artifact" ]; then
    : # The artifact move committed before the previous process stopped.
  else
    echo "slot_finalize: cannot reconcile staging and artifact directories" >&2
    return 2
  fi
  python3 "$marker_tool" advance "$finalized_marker" artifact_published
  bash scripts/resource_release.sh "$N" "$run_tag"
  [ ! -d "$WT" ] || git worktree remove --force "$WT"
  rm -f ".slots/slot-$N.pair" ".slots/slot-$N.hypothesis" \
    ".slots/slot-$N.device" ".slots/slot-$N.device_reason" \
    ".slots/slot-$N.change_tags.json" ".slots/slot-$N.finding" \
    ".slots/slot-$N.state"
  if [ -s "$selection_file" ]; then
    python3 scripts/graph_policy.py complete --run-tag "$run_tag" \
      --slot "$N" --node "$sha" >/dev/null
  else
    # Compatibility for a campaign already in flight when graph policy landed.
    python3 scripts/graph_policy.py sync --run-tag "$run_tag" >/dev/null
  fi
  python3 "$marker_tool" finish "$finalized_marker"
  echo "slot_finalize ok: slot=$N sha=$sha status=$status"
}

if [ -s "$finalized_marker" ]; then
  resume_finalization
  exit $?
fi
if [ ! -d "$WT" ]; then
  bash scripts/resource_release.sh "$N" "$run_tag"
  echo "slot=$N already final"
  exit 0
fi
staging="$WT/runs/staging"
status="crash"; val_score=""; [ -f "$staging/parsed.env" ] && . "$staging/parsed.env"
analysis="$staging/analysis.json"
[ -s "$analysis" ] \
  || { echo "slot_finalize: missing structured analysis" >&2; exit 1; }
python3 analysis_contract.py "$analysis" >/dev/null
subject="$(git -C "$WT" log -1 --format='%s')"
if [[ "$subject" == *"[RUNNING]"* ]]; then
  body="$(git -C "$WT" log -1 --format='%B')"
  pair="$(printf '%s\n' "$body" | sed -n 's/^pair: //p' | head -1)"
  hypothesis="$(printf '%s\n' "$body" | sed -n 's/^hypothesis: //p' | head -1)"
  device="$(printf '%s\n' "$body" | sed -n 's/^device: //p' | head -1)"
  device_reason="$(printf '%s\n' "$body" | sed -n 's/^device_reason: //p' | head -1)"
  change_tags="$(printf '%s\n' "$body" | sed -n 's/^change_tags: //p' | head -1)"
  finding="$(python3 analysis_contract.py "$analysis" --print-finding)"
  case "$status" in
    ok) tag="[val_score=$val_score]" ;;
    retryable) tag="[RETRYABLE]" ;;
    *) tag="[BUGGY]" ;;
  esac
  args=(-m "$op: $tag" -m "pair: $pair")
  [ -n "$parent_sha" ] && args+=(-m "parent: $parent_sha")
  [ -n "$hypothesis" ] && args+=(-m "hypothesis: $hypothesis")
  [ -n "$device" ] && args+=(-m "device: $device")
  [ -n "$device_reason" ] && args+=(-m "device_reason: $device_reason")
  [ -n "$change_tags" ] && args+=(-m "change_tags: $change_tags")
  [ -n "$finding" ] && args+=(-m "finding: $finding")
  if [ -s "$selection_file" ]; then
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
    policy_keys=(
      policy_version ticket ticket_role edge_type selection_parent
      selection_shortlist selection_reason
    )
    for ((i=0; i<${#policy_keys[@]}; i++)); do
      [ -n "${policy_fields[$i]:-}" ] \
        && args+=(-m "${policy_keys[$i]}: ${policy_fields[$i]}")
    done
  fi
  git -C "$WT" add optimize.py 2>/dev/null || true
  git -C "$WT" commit --amend --allow-empty "${args[@]}"
fi
sha="$(git -C "$WT" rev-parse --short HEAD)"
mkdir -p "runs/$run_tag"
UV_BIN="$(command -v uv || true)"
if [ -z "$UV_BIN" ] && [ -x "${HOME}/.local/bin/uv" ]; then
  UV_BIN="${HOME}/.local/bin/uv"
fi
if [ -x "$staging/.venv/bin/python" ] && [ -n "$UV_BIN" ]; then
  VIRTUAL_ENV="$staging/.venv" "$UV_BIN" pip freeze > "$staging/requirements.lock"
fi
python3 "$marker_tool" begin "$finalized_marker" \
  --run-tag "$run_tag" --slot "$N" --node-sha "$sha" --status "$status" \
  --worktree "$WT" --artifact-dir "runs/$run_tag/$sha"
resume_finalization
