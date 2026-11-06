#!/bin/bash
# Run from the repository root. Each array element is one dataset/repeat.
set -euo pipefail
stage=${1:?Usage: bash scripts/sors_ginsburg.sh calibration|evaluation|statistical|plot-calibration|plot-evaluation|plot-statistical|plot-preliminary [tall-alpha fat-alpha]}
prefix=${RUN_PREFIX:-sors_dct_20261106}
concurrency=${CONCURRENCY:-4}
repeats=${REPEATS:-100}

submit() {
    sbatch --mem="${JOB_MEMORY:-16G}" --time="${JOB_TIME:-04:00:00}" \
        --array="0-$1%${concurrency}" scripts/experiment_ginsburg.sbatch "${@:2}"
}

case "$stage" in
    calibration)
        for regime in tall fat; do
            submit 9 "configs/sors_ginsburg_${regime}.yaml" --phase calibration \
                --run-id "${prefix}_optimization" --resume
        done
        ;;
    evaluation)
        tall_alpha=${2:?Supply the selected tall PGD alpha}
        fat_alpha=${3:?Supply the selected fat PGD alpha}
        for regime in tall fat; do
            alpha=$tall_alpha
            if [[ $regime == fat ]]; then alpha=$fat_alpha; fi
            submit 99 "configs/sors_ginsburg_${regime}.yaml" --phase evaluation \
                --run-id "${prefix}_optimization" --calibration-run "${prefix}_optimization" \
                --alpha "$alpha" --resume
        done
        ;;
    statistical)
        for regime in tall fat; do
            # L has both shared sensing and independent sensing across looks.
            for mode in fixed varying; do
                submit "$((repeats - 1))" "configs/l_sweep_${regime}.yaml" --phase statistical \
                    --run-id "${prefix}_l" --sensing-mode "$mode" --ensemble sors_dct \
                    --repeats "$repeats" --resume
            done
            for axis in m k noise; do
                submit "$((repeats - 1))" "configs/${axis}_sweep_${regime}.yaml" --phase statistical \
                    --run-id "${prefix}_${axis}" --ensemble sors_dct \
                    --repeats "$repeats" --resume
            done
        done
        ;;
    plot-calibration|plot-evaluation|plot-statistical|plot-preliminary)
        sbatch scripts/sors_figures.sbatch "${stage#plot-}" "$prefix" "$repeats"
        ;;
    *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
