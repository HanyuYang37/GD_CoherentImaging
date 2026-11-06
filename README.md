# GradientDescent_CoherentImaging_Experiment

## DCT-SORS experiments on Ginsburg

The `sors_dct` ensemble implements Definition 3.2 of the supplied
`1506.03521v2.pdf`: `A = H D`. `F` is the real orthonormal DCT-II matrix,
`H` contains iid uniform rows sampled **with replacement**, and `D` contains
iid equiprobable column signs. There is no extra `sqrt(n)` or `sqrt(n/m)`
normalization. Thus each row has squared norm one and
`E[A.T @ A] = (m/n) I`, unlike the existing unit-variance Gaussian ensemble.
The noise variances remain unchanged, so these runs also change the signal
to noise ratio relative to the Gaussian experiments.

Fixed sensing shares the whole `A` across looks; varying sensing draws new
row indices and signs for every look. Random streams for truth, sensing,
speckle, noise, and initialization retain the existing separation. Sweep
points reuse random components and nested prefixes just as before.

Repeated rows can cause rank deficiency even when `m >= n`. SORS runs use
the exact QR likelihood with covariance `R diag(s) R.T + sigma_z2 I` and
retain the orthogonal-complement contribution to the likelihood. This
avoids inverting singular `R`. Gaussian runs retain their previous path.
Alg1/Alg2 updates are unchanged; their behavior under SORS is an empirical
comparison, with no new convergence guarantee asserted.

The optimization configs retain the original dimensions, seeds, 10
calibration datasets, 100 evaluation datasets, 20 PGD step candidates,
100 updates, and four initializations. Their upper step-grid endpoints
are widened by 1024 to cover the weaker gradients of unscaled DCT sensing.
Calibration plotting also selects one fixed PGD step per regime by the
lowest mean final amplitude MSE across calibration datasets and starts
(exact ties favor the smaller alpha). Inspect the calibration curves; if
the best region lies at a grid boundary, extend the grid and recalibrate
under a new run prefix.

From the **updated repository root on Ginsburg**, using the same CUDA/CuPy
environment as the Gaussian workflow:

```bash
export GD_BENCH_ACTIVATE="$HOME/.venvs/gd-coherent-imaging/bin/activate"
export RUN_PREFIX=sors_dct_20261106
export CONCURRENCY=4
export REPEATS=100

# Independent work: calibration and the complete statistical sweeps.
bash scripts/sors_ginsburg.sh calibration
bash scripts/sors_ginsburg.sh statistical
```

`CONCURRENCY` limits running tasks **per array**, not across all arrays.
Statistical submission creates ten arrays: both regimes for fixed/varying
`L`, varying `m`, varying `k`, and varying noise variance. It reuses all
existing grids and stopping rules. Arrays request one GPU, 16 CPUs,
16 GB host RAM and four hours per repeat. Override `JOB_MEMORY` and
`JOB_TIME` if needed; the largest varying-L sensing tensor alone is about
7.37 GB, so the existing 8 GB allocation is tight. These are inherited
runtime settings with more host memory, not a measured SORS runtime bound.

After the calibration arrays finish successfully:

```bash
bash scripts/sors_ginsburg.sh plot-calibration
```

After that figure job finishes, inspect the PGD calibration curves in
`results/ginsburg/${RUN_PREFIX}_optimization/calibration/figures/` and the
candidate scores in the adjacent `alpha_selection.json`. The selected
steps are saved in `selected_alphas.sh`. Load them and submit evaluation:

```bash
source "results/ginsburg/${RUN_PREFIX}_optimization/calibration/selected_alphas.sh"
bash scripts/sors_ginsburg.sh evaluation "${TALL_ALPHA:?Set selected tall alpha}" "${FAT_ALPHA:?Set selected fat alpha}"
```

After the evaluation arrays finish, and after the statistical arrays
finish, respectively:

```bash
bash scripts/sors_ginsburg.sh plot-evaluation
bash scripts/sors_ginsburg.sh plot-statistical
```

The `plot-*` commands submit CPU figure jobs; they do not wait for or
automatically depend on the experiment jobs. Confirm successful completion
before invoking them. Plots include optimization means by start and over
starts, likelihood means, statistical MSE sweeps, and statistical iteration
diagnostics. Output roots are:

- Optimization: `results/ginsburg/${RUN_PREFIX}_optimization/`.
- Statistics: `results/ginsburg/${RUN_PREFIX}_{l,m,k,noise}/`.

Every experiment submission includes `--resume`. Repeating a submission
after its previous jobs have stopped retains completed trajectories.
Do not submit simultaneous writers for the same run/repeat. A pilot can
use `REPEATS=10`; extending to `REPEATS=100` preserves those repeats.

## Preliminary figures while sweeps are running

```bash
export RUN_PREFIX=sors_dct_20261106
export REPEATS=100
bash scripts/sors_ginsburg.sh plot-preliminary
```

This submits a CPU figure job covering every statistical sweep, including
iteration diagnostics. Each regime/mode uses a snapshot of its fully
completed repeats, including noncontiguous IDs; partial repeats are
excluded. The actual count is shown on each plot and the selected IDs
are saved in `included_repeats.json`. Output goes under
`results/ginsburg/${RUN_PREFIX}_{l,m,k,noise}/statistical/figures/preliminary/`
in timestamped subdirectories. Existing final plots and running experiment
files are untouched. An entirely empty group raises an error.

For an individual sweep, use for example:

```bash
python -m sim.plot_results --phase statistical --run-id "${RUN_PREFIX}_m" \
    --sensing-mode varying --repeats 100 --completed-only --iterations
```

The calibration selection can also be run separately, without plotting:

```bash
python -m sim.select_alpha --run-id "${RUN_PREFIX}_optimization"
```

It validates all raw calibration datasets before writing the report and
shell file, and prints the two selected values. It uses only calibration
data; evaluation data are never used for selection. `--criterion tail_loss`
instead selects the mean likelihood over the final ten recorded states,
matching the older pilot configuration's truth-free criterion.
