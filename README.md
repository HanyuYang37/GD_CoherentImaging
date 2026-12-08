# Preconditioned Gradient Descent for Coherent Imaging

This repository contains the code, configurations, numerical results, and figures for the experiments in *Minimax Optimal Coherent Imaging via Preconditioned Gradient Descent*.

## Repository structure

- `configs/` — experiment configurations
- `sim/` — simulation, plotting, and Ginsburg launcher
- `results/` — published numerical data
- `figures/` — approved publication PDFs

## Installation

Use Python 3.11 and run commands from the repository root.

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies for the desired workflow:

| Workflow                    | Command                                            |
| --------------------------- | -------------------------------------------------- |
| Figures only                | `python -m pip install -r requirements-plot.txt` |
| CPU simulations and figures | `python -m pip install -r requirements.txt`      |
| GPU simulations and figures | `python -m pip install -r requirements-gpu.txt`  |

GPU execution requires an NVIDIA GPU and CUDA 12.x. For local GPU runs, use `export GD_DEVICE=gpu`.

## Reproducing the manuscript figures

Reproduce both figures directly from the results data.

| Figure   | Input                    |
| -------- | ------------------------ |
| Figure 1 | `results/figure1.json` |
| Figure 2 | `results/figure2.json` |

```bash
python -m sim.publication_figures
```

The regenerated PDFs and PNGs are saved under `runs/reproduced_figures/`.

## Rerunning the experiments

Fresh runs generate new results using `configs/optimization.yaml` and `configs/sweeps.yaml`.

Each optimization profile uses repeat IDs 0–9 for calibration, selects the PGD step size by minimizing mean final MSE, and evaluates on independent repeat IDs 100–199. Statistical sweeps use repeat IDs 0–99.

Use one new run ID across all profiles. To resume a run in the current checkpoint format, reuse its ID with `--resume`.

### Local execution

```bash
set -e
run_id=rerun
for ensemble in gaussian rademacher sors_dct_scaled_wor; do
  for regime in tall fat; do
    for i in {0..9}; do
      python -m sim.experiments calibrate --run-id "$run_id" \
        --ensemble "$ensemble" --regime "$regime" --dataset-index "$i" --resume
    done
    python -m sim.experiments select-alpha --run-id "$run_id" \
      --ensemble "$ensemble" --regime "$regime"
    for i in {0..99}; do
      python -m sim.experiments evaluate --run-id "$run_id" \
        --ensemble "$ensemble" --regime "$regime" --dataset-index "$i" --resume
    done
    for axis in sigma_z2 L k m; do
      for i in {0..99}; do
        python -m sim.experiments sweep --run-id "$run_id" \
          --ensemble "$ensemble" --regime "$regime" --axis "$axis" --dataset-index "$i" --resume
      done
    done
  done
done
```

### Ginsburg execution

The launcher uses account `stats` and module `cuda12.0/toolkit`. The example activates `.venv/` and waits for each Slurm array to finish.

```bash
set -e
export GD_BENCH_ACTIVATE="$PWD/.venv/bin/activate"
source "$GD_BENCH_ACTIVATE"
mkdir -p runs
run_id=rerun
for ensemble in gaussian rademacher sors_dct_scaled_wor; do
  for regime in tall fat; do
    sbatch --wait --array=0-9%4 sim/experiment_ginsburg.sbatch \
      calibrate --run-id "$run_id" --ensemble "$ensemble" --regime "$regime" --resume
    python -m sim.experiments select-alpha --run-id "$run_id" \
      --ensemble "$ensemble" --regime "$regime"
    sbatch --wait --array=0-99%4 sim/experiment_ginsburg.sbatch \
      evaluate --run-id "$run_id" --ensemble "$ensemble" --regime "$regime" --resume
    for axis in sigma_z2 L k m; do
      sbatch --wait --array=0-99%4 sim/experiment_ginsburg.sbatch \
        sweep --run-id "$run_id" --ensemble "$ensemble" --regime "$regime" --axis "$axis" --resume
    done
  done
done
```

### Export and plot

Once all required profiles finish, export and plot the new results using the same run ID.

```bash
python -m sim.experiments export --run-id rerun --figure 1 --plot
python -m sim.experiments export --run-id rerun --figure 2 --plot
```

Calibration reports, repeat outputs, exported JSONs, PDFs, and PNGs are saved under `runs/rerun/`.
