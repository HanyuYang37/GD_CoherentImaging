#!/bin/bash
# Submit from the repository root after copying the updated code to Ginsburg.
set -euo pipefail
stage=${1:?Usage: bash scripts/rademacher_ginsburg.sh calibration|plot-calibration|evaluation|evaluation-fat-pgd|plot-evaluation [tall-alpha fat-alpha]}
prefix=${RUN_PREFIX:-rademacher_sigma16_20261108}
run_id=${prefix}_optimization
concurrency=${CONCURRENCY:-4}

submit() {
    local phase=$1 regime=$2 array_last=$3
    shift 3
    sbatch --job-name="rademacher-${phase}-${regime}" \
        --mem="${JOB_MEMORY:-16G}" --time="${JOB_TIME:-04:00:00}" \
        --array="0-${array_last}%${concurrency}" \
        scripts/experiment_ginsburg.sbatch "configs/ginsburg_${regime}.yaml" \
        --ensemble rademacher --phase "$phase" --run-id "$run_id" --resume "$@"
}

case "$stage" in
    calibration)
        for regime in tall fat; do
            submit calibration "$regime" 9
        done
        ;;
    plot-calibration|plot-evaluation)
        sbatch --job-name="rademacher-${stage}" \
            scripts/sors_figures.sbatch "${stage#plot-}" "$prefix" 100
        ;;
    evaluation)
        tall_alpha=${2:?Supply the selected tall PGD alpha}
        fat_alpha=${3:?Supply the selected fat PGD alpha}
        submit evaluation tall 99 --calibration-run "$run_id" --alpha "$tall_alpha"
        submit evaluation fat 99 --calibration-run "$run_id" --alpha "$fat_alpha"
        ;;
    evaluation-fat-pgd)
        calibration_run=rademacher_sigma16_fat_recal_20261109_optimization
        run_id=rademacher_sigma16_fat_pgd_20261109_optimization
        fat_alpha=$(python3 - "$calibration_run" <<'PY'
import json
import math
from pathlib import Path
import sys

run_id = sys.argv[1]
report = json.loads((Path("results/ginsburg") / run_id / "calibration/alpha_selection.json").read_text())
if report["calibration_run"] != run_id or report["criterion"] != "final_mse":
    raise SystemExit("Expected the fat recalibration report selected by final MSE")
alpha = report["selections"]["fat"]["selected_alpha"]
if not math.isfinite(alpha) or not .03125 <= alpha <= 2:
    raise SystemExit("Selected fat alpha is outside the recalibration grid")
print(repr(alpha))
PY
)
        submit evaluation fat 99 --calibration-run "$calibration_run" --alpha "$fat_alpha" \
            --alpha-grid 0.03125 2 25 --methods pgd
        ;;
    *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
