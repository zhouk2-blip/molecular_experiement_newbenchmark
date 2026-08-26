#!/bin/bash -l
#SBATCH --job-name=haco
#SBATCH --time=12:00:00
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH --tmp=64G
#SBATCH -A adeshwal
#SBATCH -p lamche
#SBATCH --gres=gpu:a40:5
#SBATCH --mail-type=ALL
#SBATCH --mail-user=zhou2577@umn.edu

# Submit one HACO command, then run it inside the resulting MSI allocation.
# Usage: scripts/submit_msi.sh command [args...]
set -euo pipefail

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
repo_root="$(cd "$script_dir/.." && pwd)"
[ "$#" -gt 0 ] || { echo "submit_msi: command required" >&2; exit 2; }

if [ -z "${SLURM_JOB_ID:-}" ]; then
  cd "$repo_root"
  exec sbatch --parsable "$script_dir/submit_msi.sh" "$@"
fi

exec "$script_dir/slurm.sh" "$@"
