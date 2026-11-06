#!/bin/bash
#SBATCH --account=stats
#SBATCH --job-name=sors-figures
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=sors-figures-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"
source "${GD_BENCH_ACTIVATE:-$HOME/.venvs/gd-coherent-imaging/bin/activate}"
export GD_DEVICE=cpu MPLBACKEND=Agg
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK" OPENBLAS_NUM_THREADS="$SLURM_CPUS_PER_TASK"
phase=${1:?Missing phase}
prefix=${2:?Missing run prefix}
repeats=${3:?Missing repeat count}
if [[ $phase == statistical || $phase == preliminary ]]; then
    plot_sweep() {
        if [[ $phase == preliminary ]]; then
            python -m sim.plot_results "$@" --completed-only
        else
            python -m sim.plot_results "$@"
        fi
    }
    for mode in fixed varying; do
        plot_sweep --phase statistical --run-id "${prefix}_l" \
            --sensing-mode "$mode" --repeats "$repeats" --iterations
    done
    for axis in m k noise; do
        plot_sweep --phase statistical --run-id "${prefix}_${axis}" \
            --sensing-mode varying --repeats "$repeats" --iterations
    done
else
    python -m sim.plot_results --phase "$phase" --run-id "${prefix}_optimization"
    if [[ $phase == calibration ]]; then
        python -m sim.select_alpha --run-id "${prefix}_optimization"
    fi
fi
