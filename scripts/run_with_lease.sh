#!/usr/bin/env bash
# Execute one command under the fixed resources recorded in a lease.
# Usage: run_with_lease.sh N run_tag timeout_seconds command [args...]
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

N="$1"
run_tag="$2"
limit="$3"
shift 3
[ "$#" -gt 0 ] || { echo "run_with_lease: command required" >&2; exit 2; }

mapfile -t lease_fields < <(
  python3 scripts/resource_lease.py fields "$N" "$run_tag"
)
[ "${#lease_fields[@]}" -eq 6 ] \
  || { echo "run_with_lease: invalid lease fields" >&2; exit 1; }
device="${lease_fields[0]}"
cpu_cores="${lease_fields[2]}"
memory_mb="${lease_fields[3]}"
enforcement="${lease_fields[4]}"
[ "$device" = cuda ] || { echo "run_with_lease: formal lease must use cuda" >&2; exit 1; }
[ "$enforcement" = slurm-step ] \
  || { echo "run_with_lease: formal lease requires slurm-step" >&2; exit 1; }

export HACO_CPU_CORES="$cpu_cores"
export OMP_NUM_THREADS="$cpu_cores"
export MKL_NUM_THREADS="$cpu_cores"
export OPENBLAS_NUM_THREADS="$cpu_cores"

[ -n "${SLURM_JOB_ID:-}" ] \
  || { echo "run_with_lease: slurm-step requires a Slurm allocation" >&2; exit 1; }
command -v srun >/dev/null 2>&1 \
  || { echo "run_with_lease: srun is required" >&2; exit 1; }
runner=(
  srun --exclusive --exact --nodes=1 --ntasks=1
  "--cpus-per-task=$cpu_cores" --kill-on-bad-exit=1
)
[ "$memory_mb" -gt 0 ] && runner+=("--mem=${memory_mb}M")
unset CUDA_VISIBLE_DEVICES
runner+=(--gres=gpu:1)

exec timeout "$limit" "${runner[@]}" "$@"
