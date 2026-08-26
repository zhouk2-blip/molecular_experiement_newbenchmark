#!/bin/bash -l
# GPU compute-node entry point for HACO commands.
set -euo pipefail
[ -n "${SLURM_JOB_ID:-}" ] || { echo "slurm.sh must run under Slurm" >&2; exit 1; }
cd "${SLURM_SUBMIT_DIR:?}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
command -v nvidia-smi >/dev/null 2>&1 \
  || { echo "slurm.sh: allocated node has no nvidia-smi" >&2; exit 1; }
nvidia-smi --query-gpu=index,name,memory.total --format=csv
exec "$@"
