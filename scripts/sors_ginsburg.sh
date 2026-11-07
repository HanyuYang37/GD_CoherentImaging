#!/bin/bash
# Run from the repository root. Each array element is one dataset/repeat.
set -euo pipefail
stage=${1:?Usage: bash scripts/sors_ginsburg.sh calibration|evaluation|statistical|plot-calibration|plot-evaluation|plot-statistical|plot-preliminary [tall-alpha fat-alpha]}
ensemble=${ENSEMBLE:-sors_dct_wor}
case "$ensemble" in
    sors_dct) default_prefix=sors_dct_20261106 ;;
    sors_dct_scaled) default_prefix=sors_dct_scaled_20261107 ;;
    sors_dct_wor) default_prefix=sors_dct_wor_20261107 ;;
    sors_dct_scaled_wor) default_prefix=sors_dct_scaled_wor_20261107 ;;
    *) echo "Unknown SORS ensemble: $ensemble" >&2; exit 2 ;;
esac
prefix=${RUN_PREFIX:-$default_prefix}
concurrency=${CONCURRENCY:-4}
repeats=${REPEATS:-100}

submit() {
    local array_last=$1
    shift
    # Refine only scaled-DCT optimization; other ensembles and sweeps retain their grids.
    if [[ $ensemble == sors_dct_scaled || $ensemble == sors_dct_scaled_wor ]]; then
        case "$1" in
            configs/sors_ginsburg_tall.yaml) set -- "$@" --alpha-grid 0.01 0.5 25 ;;
            configs/sors_ginsburg_fat.yaml) set -- "$@" --alpha-grid 0.01 2.0 25 ;;
        esac
    fi
    sbatch --mem="${JOB_MEMORY:-16G}" --time="${JOB_TIME:-04:00:00}" \
        --array="0-${array_last}%${concurrency}" scripts/experiment_ginsburg.sbatch "$@" --ensemble "$ensemble"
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
            submit "$((repeats - 1))" "configs/l_sweep_${regime}.yaml" --phase statistical \
                --run-id "${prefix}_l" --sensing-mode varying \
                --repeats "$repeats" --resume
            for axis in m k noise; do
                submit "$((repeats - 1))" "configs/${axis}_sweep_${regime}.yaml" --phase statistical \
                    --run-id "${prefix}_${axis}" \
                    --repeats "$repeats" --resume
            done
        done
        ;;
    plot-calibration|plot-evaluation|plot-statistical|plot-preliminary)
        sbatch scripts/sors_figures.sbatch "${stage#plot-}" "$prefix" "$repeats"
        ;;
    *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
