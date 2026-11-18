#!/bin/bash
# Run from the repository root; reuse the existing experiment and plotting jobs.
set -euo pipefail
stage=${1:?Usage: bash scripts/figure1_ginsburg.sh all|calibration|evaluation|plot|longrun|longrun-plot}
prefix=${RUN_PREFIX:-figure1_L4_sigma64_grid20_20261116}
concurrency=${CONCURRENCY:-4}
auto_evaluation=false
longrun=false
regimes=(tall fat)
plot_mode=optimization
case "$stage" in
    all) stage=calibration; auto_evaluation=true ;;
    longrun) stage=evaluation; longrun=true; regimes=(fat); plot_mode=longrun ;;
    longrun-plot) stage=plot; plot_mode=longrun ;;
    calibration|evaluation|plot) ;;
    *) echo "Unknown stage: $stage" >&2; exit 2 ;;
esac
if [[ ! $prefix =~ ^[a-zA-Z0-9_-]+$ ]]; then
    echo "RUN_PREFIX must contain only letters, digits, underscores and hyphens" >&2
    exit 2
fi
test -f scripts/experiment_ginsburg.sbatch
test -f scripts/sors_figures.sbatch
test -f scripts/figure1_figures.sbatch
if [[ $stage == plot ]]; then
    sbatch scripts/figure1_figures.sbatch "$prefix" "$plot_mode"
    exit
fi
config_dir=${CONFIG_DIR:-configs/$prefix}

if [[ $stage == calibration ]]; then
    mkdir -p "$config_dir"
    for matrix in gaussian rademacher sors; do
        for regime in tall fat; do
            base="configs/ginsburg_${regime}.yaml"
            if [[ $matrix == sors ]]; then base="configs/sors_ginsburg_${regime}.yaml"; fi
            target="$config_dir/${matrix}_${regime}.yaml"
            # Leave each run's configuration intact on resubmission.
            if [[ ! -e $target ]]; then
                sed -e 's/^L: .*/L: 4/' -e 's/^sigma_z2: .*/sigma_z2: 64/' "$base" > "$target"
            fi
        done
    done
else
    # Check all three selection jobs finished before submitting any evaluation.
    for matrix in gaussian rademacher sors; do
        selection="results/ginsburg/${prefix}_${matrix}_optimization/calibration/selected_alphas.sh"
        if [[ ! -f $selection ]]; then
            echo "Missing $selection; wait for the calibration/selection jobs to finish." >&2
            exit 1
        fi
        for regime in "${regimes[@]}"; do test -f "$config_dir/${matrix}_${regime}.yaml"; done
    done
fi

selection_jobs=()
evaluation_jobs=()
for matrix in gaussian rademacher sors; do
    ensemble=$matrix
    if [[ $matrix == sors ]]; then ensemble=sors_dct_scaled_wor; fi
    matrix_prefix="${prefix}_${matrix}"
    run_id="${matrix_prefix}_optimization"
    source_run_id=$run_id
    if [[ $longrun == true ]]; then run_id="${run_id}_longrun"; fi
    if [[ $stage == evaluation ]]; then
        unset TALL_ALPHA FAT_ALPHA
        source "results/ginsburg/$source_run_id/calibration/selected_alphas.sh"
        : "${FAT_ALPHA:?Missing selected fat alpha}"
        if [[ $longrun == false ]]; then : "${TALL_ALPHA:?Missing selected tall alpha}"; fi
    fi
    jobs=()
    for regime in "${regimes[@]}"; do
        extra=(--resume)
        # Give every design 20 candidates; Gaussian and Rademacher share ranges.
        if [[ $matrix == sors ]]; then
            if [[ $regime == tall ]]; then extra+=(--alpha-grid 0.01 0.5 20)
            else extra+=(--alpha-grid 0.01 2.0 20); fi
        elif [[ $regime == fat ]]; then
            extra+=(--alpha-grid 0.03125 2 20)
        else
            extra+=(--alpha-grid 0.0625 4 20)
        fi
        last=9
        if [[ $stage == evaluation ]]; then
            last=99
            alpha=$FAT_ALPHA
            if [[ $regime == tall ]]; then alpha=$TALL_ALPHA; fi
            extra+=(--calibration-run "$source_run_id" --alpha "$alpha")
        fi
        job_time=${JOB_TIME:-04:00:00}
        if [[ $longrun == true ]]; then
            extra+=(--extend-from "$source_run_id" --updates 2000)
            job_time=${JOB_TIME:-12:00:00}
        fi
        job=$(sbatch --parsable --job-name="fig1-${matrix}-${plot_mode}-${stage}-${regime}" \
            --mem="${JOB_MEMORY:-16G}" --time="$job_time" \
            --array="0-${last}%${concurrency}" scripts/experiment_ginsburg.sbatch \
            "$config_dir/${matrix}_${regime}.yaml" --ensemble "$ensemble" \
            --phase "$stage" --run-id "$run_id" "${extra[@]}")
        jobs+=("${job%%;*}")
        if [[ $stage == evaluation ]]; then evaluation_jobs+=("${job%%;*}"); fi
        echo "$matrix/$regime $stage: $job"
    done
    dependency=$(IFS=:; echo "${jobs[*]}")
    if [[ $stage == calibration ]]; then
        # The existing calibration plot job also selects alpha by final MSE.
        plot_job=$(sbatch --parsable --dependency="afterok:$dependency" \
            --job-name="fig1-${matrix}-${stage}-plots" \
            scripts/sors_figures.sbatch "$stage" "$matrix_prefix" 100)
        selection_jobs+=("${plot_job%%;*}")
        echo "$matrix $stage plots/selection: $plot_job"
    fi
done

if [[ $stage == evaluation ]]; then
    dependency=$(IFS=:; echo "${evaluation_jobs[*]}")
    sbatch --dependency="afterok:$dependency" scripts/figure1_figures.sbatch "$prefix" "$plot_mode"
fi

if [[ $auto_evaluation == true ]]; then
    dependency=$(IFS=:; echo "${selection_jobs[*]}")
    # Resolve the selected alphas only after all three selection jobs succeed.
    # This short CPU job submits evaluation arrays; it does not run experiments.
    export RUN_PREFIX="$prefix" CONCURRENCY="$concurrency" CONFIG_DIR="$config_dir"
    dispatch_job=$(sbatch --parsable --account=stats --job-name=fig1-evaluation-submit \
        --nodes=1 --ntasks=1 --cpus-per-task=1 --mem=1G --time=00:10:00 \
        --dependency="afterok:$dependency" --chdir="$PWD" --export=ALL \
        --output=fig1-evaluation-submit-%j.log \
        --wrap='bash scripts/figure1_ginsburg.sh evaluation')
    echo "Automatic evaluation submission after calibration/selection: $dispatch_job"
fi
