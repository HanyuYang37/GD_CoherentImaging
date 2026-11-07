#!/bin/bash
#SBATCH --account=stats
#SBATCH --job-name=gd-stat-figures
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=gd-stat-figures-%j.log

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
source "${GD_BENCH_ACTIVATE:-$HOME/.venvs/gd-coherent-imaging/bin/activate}"
export GD_DEVICE=cpu MPLBACKEND=Agg
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:?Missing CPU allocation}"
export OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS" MKL_NUM_THREADS="$OMP_NUM_THREADS"

# Forward run ID, regime, repeat count and optional output/selection arguments.
python -m sim.plot_results --phase statistical --iterations "$@"
