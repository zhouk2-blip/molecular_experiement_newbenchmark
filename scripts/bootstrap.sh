#!/usr/bin/env bash
# Start a campaign with independent build slots and one CUDA lease per execution.
# Usage: bootstrap.sh run_tag=NAME [gpus=all|0,1,...]
#   [build_slots=auto] [slot_cpu_cores=1] [slot_memory_mb=12000]
#   [cuda_profile_cores=N] [cuda_profile_memory_mb=N]
#   [resource_enforcement=slurm-step] [smoke_budget=12]
#   candidate_image=PATH isolation_report_cuda=PATH
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

UV_BIN="$(command -v uv || true)"
if [ -z "$UV_BIN" ] && [ -x "${HOME}/.local/bin/uv" ]; then
  UV_BIN="${HOME}/.local/bin/uv"
fi
[ -n "$UV_BIN" ] || { echo "bootstrap: uv is required" >&2; exit 1; }
PYTHON_SPEC="3.10"
TORCH_INDEX="${TORCH_INDEX_URL:-https://download.pytorch.org/whl/cu121}"

run_tag=""
gpus="all"
build_slots=auto
slot_cpu_cores=1
slot_memory_mb=12000
cuda_profile_cores=""
cuda_profile_memory_mb=""
resource_enforcement=slurm-step
smoke_budget=12
candidate_image=""
isolation_report_cuda=""
for kv in "$@"; do
  case "$kv" in
    run_tag=*) run_tag="${kv#*=}" ;;
    gpus=*) gpus="${kv#*=}" ;;
    build_slots=*) build_slots="${kv#*=}" ;;
    slot_cpu_cores=*) slot_cpu_cores="${kv#*=}" ;;
    slot_memory_mb=*) slot_memory_mb="${kv#*=}" ;;
    cuda_profile_cores=*) cuda_profile_cores="${kv#*=}" ;;
    cuda_profile_memory_mb=*) cuda_profile_memory_mb="${kv#*=}" ;;
    resource_enforcement=*) resource_enforcement="${kv#*=}" ;;
    smoke_budget=*) smoke_budget="${kv#*=}" ;;
    candidate_image=*) candidate_image="${kv#*=}" ;;
    isolation_report_cuda=*) isolation_report_cuda="${kv#*=}" ;;
    *) echo "bootstrap: unknown argument $kv" >&2; exit 2 ;;
  esac
done
[[ "$run_tag" =~ ^[A-Za-z0-9._-]+$ ]] \
  || { echo "bootstrap: run_tag must use letters, digits, dot, underscore, hyphen" >&2; exit 2; }
[[ "$slot_cpu_cores" =~ ^[0-9]+$ ]] && [ "$slot_cpu_cores" -ge 1 ] \
  || { echo "bootstrap: slot_cpu_cores must be a positive integer" >&2; exit 2; }
[[ "$slot_memory_mb" =~ ^[0-9]+$ ]] && [ "$slot_memory_mb" -ge 1 ] \
  || { echo "bootstrap: slot_memory_mb must be a positive integer" >&2; exit 2; }
cuda_profile_cores="${cuda_profile_cores:-$slot_cpu_cores}"
cuda_profile_memory_mb="${cuda_profile_memory_mb:-$slot_memory_mb}"
for profile_value in "$cuda_profile_cores" "$cuda_profile_memory_mb"; do
  [[ "$profile_value" =~ ^[0-9]+$ ]] && [ "$profile_value" -ge 1 ] \
    || { echo "bootstrap: profile cores and memory must be positive integers" >&2; exit 2; }
done
[ "$resource_enforcement" = slurm-step ] \
  || { echo "bootstrap: isolated Campaigns require resource_enforcement=slurm-step" >&2; exit 2; }
[ -n "${SLURM_JOB_ID:-}" ] && command -v srun >/dev/null 2>&1 \
  || { echo "bootstrap: slurm-step requires an active Slurm allocation and srun" >&2; exit 2; }
[[ "$smoke_budget" =~ ^[0-9]+$ ]] && [ "$smoke_budget" -gt 10 ] \
  || { echo "bootstrap: smoke_budget must be an integer greater than 10" >&2; exit 2; }
[ -f "$candidate_image" ] \
  || { echo "bootstrap: candidate_image must name an Apptainer SIF" >&2; exit 2; }
[ -f "$isolation_report_cuda" ] \
  || { echo "bootstrap: isolation_report_cuda is required" >&2; exit 2; }
candidate_image="$(python3 -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).resolve())' "$candidate_image")"
isolation_report_cuda="$(python3 -c 'import pathlib,sys; print(pathlib.Path(sys.argv[1]).resolve())' "$isolation_report_cuda")"
[ "$(git branch --show-current)" = agent/root ] \
  || { echo "bootstrap: checkout agent/root first" >&2; exit 1; }
[ -z "$(git status --porcelain)" ] \
  || { echo "bootstrap: working tree must be clean" >&2; exit 1; }
if git for-each-ref --format='%(refname)' "refs/heads/agent/${run_tag}/" | grep -q .; then
  echo "bootstrap: agent/${run_tag}/* already exists" >&2; exit 1
fi
[ ! -e "runs/$run_tag" ] \
  || { echo "bootstrap: runs/$run_tag already exists" >&2; exit 1; }
campaign_root="runs/$run_tag"

if [ ! -x .evaluator-venv/bin/python ]; then
  "$UV_BIN" venv --python "$PYTHON_SPEC" .evaluator-venv
fi
VIRTUAL_ENV=.evaluator-venv "$UV_BIN" pip install --quiet \
  -r requirements-evaluator.txt
.evaluator-venv/bin/python -c \
  'import poli,tdc,rdkit,numpy'

mkdir -p "$campaign_root"
wheel_download="$(mktemp -d "${TMPDIR:-/tmp}/haco-base-wheels.XXXXXX")"
cleanup_wheel_download() {
  case "$wheel_download" in
    "${TMPDIR:-/tmp}"/haco-base-wheels.*) rm -rf -- "$wheel_download" ;;
  esac
}
trap cleanup_wheel_download EXIT
.evaluator-venv/bin/python -m pip --isolated download --quiet --only-binary=:all: \
  --index-url https://pypi.org/simple \
  --extra-index-url "$TORCH_INDEX" --dest "$wheel_download" \
  -r requirements-candidate.txt
.evaluator-venv/bin/python scripts/wheelhouse.py ingest \
  "$wheel_download" "$campaign_root/wheelhouse" >/dev/null
.evaluator-venv/bin/python scripts/wheelhouse.py verify \
  "$campaign_root/wheelhouse" >/dev/null

"$UV_BIN" venv --clear --python "$PYTHON_SPEC" .candidate-base-venv
VIRTUAL_ENV=.candidate-base-venv "$UV_BIN" pip install --quiet --no-index \
  --find-links "$campaign_root/wheelhouse/index" -r requirements-candidate.txt

VIRTUAL_ENV=.candidate-base-venv "$UV_BIN" pip freeze > "$campaign_root/base.lock"
[ -s "$campaign_root/base.lock" ] \
  || { echo "bootstrap: base.lock is empty" >&2; exit 1; }
.evaluator-venv/bin/python scripts/wheelhouse.py verify-lock \
  "$campaign_root/base.lock" "$campaign_root/wheelhouse" >/dev/null
.evaluator-venv/bin/python prepare.py

.evaluator-venv/bin/python - "$candidate_image" "$isolation_report_cuda" \
  "$cuda_profile_cores" "$cuda_profile_memory_mb" <<'PY'
import sys
import tempfile
from pathlib import Path

from candidate_execution import ApptainerAdapter

image = Path(sys.argv[1])
report = Path(sys.argv[2])
expected_profile = {
    "cpu_cores": int(sys.argv[3]),
    "memory_mb": int(sys.argv[4]),
    "gpu_count": 1,
    "python_abi": "3.10",
}
with tempfile.TemporaryDirectory(prefix="haco-report-validation-") as scratch:
    adapter = ApptainerAdapter(image, report, Path(scratch) / "cuda")
    profile = adapter.audit_record()["profile"]
    if profile["device"] != "cuda":
        raise SystemExit(
            f"Isolation Report {report} covers {profile['device']}, expected cuda"
        )
    for key, expected in expected_profile.items():
        if profile.get(key) != expected:
            raise SystemExit(
                f"Isolation Report {report} has {key}={profile.get(key)}, expected {expected}"
            )
    if profile.get("resource_enforcement") != "slurm-step":
        raise SystemExit(f"Isolation Report {report} was not probed under slurm-step")
PY

command -v nvidia-smi >/dev/null 2>&1 \
  || { echo "bootstrap: nvidia-smi is required" >&2; exit 1; }
if [ "$gpus" = all ]; then
  mapfile -t gpu_ids < <(nvidia-smi --query-gpu=index --format=csv,noheader,nounits)
  gpus="$(IFS=,; echo "${gpu_ids[*]}")"
else
  IFS=',' read -r -a gpu_ids <<< "$gpus"
fi
gpu_slots="${#gpu_ids[@]}"
[ "$gpu_slots" -ge 1 ] || { echo "bootstrap: no GPUs selected" >&2; exit 1; }
if [ "$build_slots" = auto ]; then
  build_slots="$gpu_slots"
fi
[[ "$build_slots" =~ ^[0-9]+$ ]] && [ "$build_slots" -ge 1 ] \
  || { echo "bootstrap: build_slots must be auto or a positive integer" >&2; exit 2; }
max_concurrent="$build_slots"
[ "$max_concurrent" -le "$gpu_slots" ] || max_concurrent="$gpu_slots"
required_cpus="$((max_concurrent * cuda_profile_cores))"
required_memory_mb="$((max_concurrent * cuda_profile_memory_mb))"
allocated_cpus="${SLURM_CPUS_PER_TASK:-${SLURM_CPUS_ON_NODE:-}}"
allocated_memory_mb="${SLURM_MEM_PER_NODE:-}"
if [[ "$allocated_cpus" =~ ^[0-9]+$ ]] && [ "$required_cpus" -gt "$allocated_cpus" ]; then
  echo "bootstrap: profiles require $required_cpus CPUs but Slurm exposes $allocated_cpus" >&2
  exit 1
fi
if [[ "$allocated_memory_mb" =~ ^[0-9]+$ ]] \
  && [ "$required_memory_mb" -gt "$allocated_memory_mb" ]; then
  echo "bootstrap: profiles require ${required_memory_mb}MB but Slurm exposes ${allocated_memory_mb}MB" >&2
  exit 1
fi
.evaluator-venv/bin/python - "$run_tag" "$gpus" "$build_slots" "$gpu_slots" \
  "$cuda_profile_cores" "$cuda_profile_memory_mb" "$resource_enforcement" \
  "$max_concurrent" "$smoke_budget" "$TORCH_INDEX" "$candidate_image" \
  "$isolation_report_cuda" "$campaign_root/campaign.json" <<'PY'
import json
import subprocess
import sys
from pathlib import Path

(
    run_tag,
    raw_gpus,
    build_slots,
    gpu_slots,
    cuda_profile_cores,
    cuda_profile_memory_mb,
    resource_enforcement,
    max_concurrent,
    smoke_budget,
    torch_index,
    candidate_image,
    isolation_report_cuda,
    campaign_output,
) = sys.argv[1:]
selected_gpu_ids = [item for item in raw_gpus.split(",") if item]
inventory_rows = subprocess.check_output(
    [
        "nvidia-smi",
        "--query-gpu=index,name,memory.total",
        "--format=csv,noheader,nounits",
    ],
    text=True,
).splitlines()
inventory_by_id = {}
for row in inventory_rows:
    index, name, memory_mb = (part.strip() for part in row.split(",", 2))
    inventory_by_id[index] = {
        "id": index,
        "name": name,
        "memory_mb": int(memory_mb),
    }
missing_gpu_ids = [item for item in selected_gpu_ids if item not in inventory_by_id]
if missing_gpu_ids:
    raise SystemExit(f"selected GPUs not found: {missing_gpu_ids}")
gpu_inventory = [inventory_by_id[item] for item in selected_gpu_ids]
gpu_shapes = {(item["name"], item["memory_mb"]) for item in gpu_inventory}
if len(gpu_shapes) != 1:
    raise SystemExit("selected GPUs must have identical model and memory")
vram_total_mb = min(item["memory_mb"] for item in gpu_inventory)
payload = {
    "schema_version": 2,
    "run_tag": run_tag,
    "available_devices": ["cuda"],
    "gpus": selected_gpu_ids,
    "gpu_inventory": gpu_inventory,
    "n_slots": int(build_slots),
    "build_slots": int(build_slots),
    "max_concurrent_executions": int(max_concurrent),
    "vram_total_mb": vram_total_mb,
    "resource_enforcement": resource_enforcement,
    "resource_profiles": {
        "cuda": {
            "pool_size": int(gpu_slots),
            "cpu_cores": int(cuda_profile_cores),
            "memory_mb": int(cuda_profile_memory_mb),
            "gpu_count": 1,
            "gpu_memory_mb": vram_total_mb,
        },
    },
    "smoke_budget": int(smoke_budget),
    "task_workers": 1,
    "node_timeout_seconds": 25200,
    "torch_index_url": torch_index,
    "candidate_execution": {
        "adapter": "apptainer",
        "image": candidate_image,
        "isolation_reports": {
            "cuda": isolation_report_cuda,
        },
    },
}
Path(campaign_output).write_text(
    json.dumps(payload, indent=2) + "\n", encoding="utf-8"
)
PY

python3 scripts/graph_policy.py sync --run-tag "$run_tag" >/dev/null
echo "bootstrap ok: run_tag=$run_tag build_slots=$build_slots gpu_slots=$gpu_slots enforcement=$resource_enforcement"
echo "profile: cuda=${cuda_profile_cores}cores/${cuda_profile_memory_mb}MB+1GPU"
