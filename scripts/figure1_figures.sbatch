#!/bin/bash
#SBATCH --account=stats
#SBATCH --job-name=figure1-2x3
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=figure1-2x3-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
source "${GD_BENCH_ACTIVATE:-$HOME/.venvs/gd-coherent-imaging/bin/activate}"
export GD_DEVICE=cpu MPLBACKEND=Agg
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
prefix=${1:?Missing run prefix}
if [[ ${2:-optimization} == longrun ]]; then
    python -m sim.publication_figures plot-fat-longrun --run-prefix "$prefix" \
        --output "figures/${prefix}_fat_longrun"
    exit
fi
python -m sim.publication_figures export-optimization --run-prefix "$prefix" \
    --output "results/${prefix}_figure1.json"
python -m sim.publication_figures plot-optimization --data "results/${prefix}_figure1.json" \
    --output "figures/$prefix"
