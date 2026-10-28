#!/bin/bash
#SBATCH --account=stats
#SBATCH --job-name=gd-benchmark
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=benchmark-ginsburg-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
test -f sim/benchmark_figure1.py
: "${SLURM_JOB_ID:?Submit this script with sbatch}"
: "${GD_BENCH_ACTIVATE:?Set this to your Ginsburg environment activation file}"
source "$GD_BENCH_ACTIVATE"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:?Missing CPU allocation}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" MKL_NUM_THREADS="$OMP_NUM_THREADS"
export BLIS_NUM_THREADS="$OMP_NUM_THREADS" NUMEXPR_NUM_THREADS="$OMP_NUM_THREADS"
export VECLIB_MAXIMUM_THREADS="$OMP_NUM_THREADS"
export OMP_DYNAMIC=FALSE MKL_DYNAMIC=FALSE
export PYTHONUNBUFFERED=1

srun --ntasks=1 --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=cores \
    python -m sim.benchmark_figure1 --fresh-both \
    --output "results/benchmark_ginsburg/job_${SLURM_JOB_ID}"
