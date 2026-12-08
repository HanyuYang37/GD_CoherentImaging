#!/bin/bash
#SBATCH --account=stats
#SBATCH --job-name=gd-experiment
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=8G
#SBATCH --time=04:00:00
#SBATCH --output=runs/gd-experiment-%A_%a.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
: "${SLURM_ARRAY_TASK_ID:?Submit with an explicit --array range and concurrency limit}"
case "${1:-}" in
    calibrate|evaluate|sweep) ;;
    *) echo "Supply calibrate, evaluate or sweep as the first argument." >&2; exit 2 ;;
esac
command=$1
shift

module load cuda12.0/toolkit
source "${GD_BENCH_ACTIVATE:-$HOME/.venvs/gd-coherent-imaging/bin/activate}"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:?Missing CPU allocation}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" MKL_NUM_THREADS="$OMP_NUM_THREADS"
export BLIS_NUM_THREADS="$OMP_NUM_THREADS" NUMEXPR_NUM_THREADS="$OMP_NUM_THREADS"
export VECLIB_MAXIMUM_THREADS="$OMP_NUM_THREADS"
export OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE
export PYTHONUNBUFFERED=1
export GD_DEVICE=gpu

srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=verbose,cores \
    python -m sim.experiments "$command" "$@" --dataset-index "$SLURM_ARRAY_TASK_ID"
