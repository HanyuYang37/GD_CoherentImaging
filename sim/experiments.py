"""Ginsburg calibration, optimization evaluation, and statistical-error experiments."""

import argparse
import csv
from datetime import datetime, timezone
from functools import partial
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml

from sim.data import SORS_ENSEMBLES, SORS_WITHOUT_REPLACEMENT, generate_dataset, sample_signal, sample_sensing
from sim.backend import GPU, xp, to_numpy
from sim.solvers import run_pgd
from sim.likelihood import prepare_tall_likelihood, prepare_tall_design, prefix_likelihoods, tall_loss_and_grad
from sim.likelihood import prepare_projected_design, projected_prefix_likelihoods
from sim import results
from sim.results import SWEEP_GRID_KEYS, statistical_grid, statistical_trace_name, statistical_updates
from threadpoolctl import threadpool_limits


BOUNDARY_ATOL = 1e-12  # Absolute tolerance in squared-amplitude coordinates.
CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"
PRODUCTION_ENSEMBLES = ("gaussian", "rademacher", "sors_dct_scaled_wor")
PRODUCTION_PHASES = {"calibrate": "calibration", "evaluate": "evaluation", "sweep": "statistical"}
IDENTIFIERS = ["trajectory", "phase", "repeat", "method", "initialization", "alpha"]
METRICS = list(results.METRICS)
SUMMARY_FIELDS = IDENTIFIERS + [
    "requested_updates", "recorded_states", "status", "error", "solver_seconds",
    "trace_file",
] + [f"final_{name}" for name in METRICS]


def make_initializations(config, repeat_index):
    """Return the original four float64 starts (n,), assuming valid block settings.

    Child stream 4 is separate from data.py's signal/sensing/speckle/noise
    streams 0--3. Uniform nonconstant levels are sampled directly in s-space.
    Binary experiments deliberately retain these starts, including the two
    interior starts, to change only the signal model and update projections.
    """
    n, k = config["n"], config["k"]
    lower, upper = config["x_min"]**2, config["x_max"]**2
    child = config["nonconstant_initialization"]["child_stream_index"]
    stream = np.random.SeedSequence([config["seed"], repeat_index]).spawn(child + 1)[child]
    rng = np.random.default_rng(stream)
    sizes = [block.size for block in np.array_split(np.arange(n), k)]
    return {
        "lower": np.full(n, lower, dtype=np.float64),
        "upper": np.full(n, upper, dtype=np.float64),
        "midpoint": np.full(n, (lower + upper) / 2, dtype=np.float64),
        "nonconstant": np.repeat(rng.uniform(lower, upper, k), sizes),
    }


def trajectory_metrics(trace, x_star, lower, upper):
    """Return length-T+1 metrics from s (T+1,n), with RMS change undefined at t=0."""
    states = trace["s"]
    changes = np.full(len(states), np.nan, dtype=np.float64)
    changes[1:] = np.linalg.norm(np.diff(states, axis=0), axis=1) / np.sqrt(x_star.size)
    at_bound = (np.isclose(states, lower, rtol=0, atol=BOUNDARY_ATOL)
                | np.isclose(states, upper, rtol=0, atol=BOUNDARY_ATOL))
    return {
        "amplitude_mse": np.mean((np.sqrt(states) - x_star)**2, axis=1),
        "loss": trace["loss"],
        "pg_residual": trace["pg_residual"],
        "rms_change": changes,
        "boundary_activity": np.mean(at_bound, axis=1),
    }


def record_trajectory(config, output, identifiers, s0, A, y, x_star, updates,
                      iteration_writer, summary_writer, *, prepared_tall=None, loss_grad=None):
    """Run one trajectory, save its states, and report failures.

    A (L,m,n) and y (L,m) are reused unchanged. x_star (n,) is used only
    outside run_pgd. A failed solver call exposes no partial state history.
    """
    error = ""
    start = perf_counter()
    try:
        trace = run_pgd(
            s0.copy(), A, y, sigma_z2=config["sigma_z2"], k=config["k"],
            x_min=config["x_min"], x_max=config["x_max"], T=updates,
            method=identifiers["method"], alpha=identifiers["alpha"],
            prepared_tall=prepared_tall,
            loss_grad=loss_grad,
            signal_model=config.get("signal_model", "continuous"),
        )
        # Copy completed histories once; this also waits for CUDA work to finish.
        trace = {name: to_numpy(values) for name, values in trace.items()}
    except (np.linalg.LinAlgError, FloatingPointError, ValueError, RuntimeError) as exc:
        # Retain numerical failures; do not retry or change the algorithm.
        trace = {"s": np.empty((0, config["n"])), "loss": np.empty(0),
                 "pg_residual": np.empty(0)}
        error = f"{type(exc).__name__}: {exc}"
    elapsed = perf_counter() - start
    finite = all(np.isfinite(values).all() for values in trace.values())
    status = "failed" if error else ("completed" if finite else "nonfinite")
    metrics = trajectory_metrics(trace, x_star, config["x_min"]**2, config["x_max"]**2)
    trace_file = f"trajectories/{identifiers['trajectory']}.npz"
    save_npz(output / trace_file, s=trace["s"])
    for t in range(len(trace["s"])):
        row = {**identifiers, "iteration": t}
        row.update({name: float(values[t]) for name, values in metrics.items()})
        row["rms_change"] = "" if t == 0 else row["rms_change"]
        iteration_writer.writerow(row)

    summary = {
        **identifiers, "requested_updates": updates, "recorded_states": len(trace["s"]),
        "status": status, "error": error, "solver_seconds": elapsed,
        "trace_file": trace_file,
    }
    for name, values in metrics.items():
        summary[f"final_{name}"] = float(values[-1]) if len(values) else ""
    summary_writer.writerow(summary)
    print(f"{config['regime']} {identifiers['trajectory']}: {status}, {elapsed:.2f}s", flush=True)
    return summary


def resolve_common(config, regime, ensemble):
    common = dict(config["common"])
    regimes = common.pop("regimes")
    ensembles = common.pop("ensembles")
    if regime not in regimes:
        raise ValueError(f"Unsupported regime: {regime}")
    if ensemble not in ensembles:
        raise ValueError(f"Unsupported ensemble: {ensemble}")
    return dict(common, **regimes[regime], regime=regime, ensemble=ensemble)


def resolve_optimization(config, regime, ensemble):
    resolved = resolve_common(config, regime, ensemble)
    lower, upper = config["pgd"]["bounds"][regime][ensemble]
    updates = config["updates"]
    return dict(
        resolved, seed=config["seeds"][regime],
        calibration=dict(config["calibration"], method="pgd", updates=updates,
                         alpha_grid=dict(start=lower, stop=upper, count=config["pgd"]["candidates"])),
        evaluation=dict(config["evaluation"], updates=updates, methods=[resolved["paper_method"], "pgd"]),
    )


def resolve_sweep(config, regime, axis, ensemble):
    if axis not in config["sweeps"]:
        raise ValueError(f"Unsupported sweep axis: {axis}")
    sweep = config["sweeps"][axis]
    resolved = resolve_common(config, regime, ensemble)
    resolved["seed"] = sweep["seeds"][regime]
    for key in ("repeat_start", "repeats", "max_updates", "stop_rtol", "stop_patience"):
        resolved[key] = config[key]
    del resolved[axis]

    if axis == "sigma_z2":
        grid = sweep["grid"]
        variances = np.logspace(*grid["logspace"], dtype=np.float64)
        for index, variance in grid["replace"].items():
            variances[index] = variance
        values = variances.tolist()
    elif axis == "L":
        samples = np.geomspace(*sweep["grid"]["geomspace"])
        values = np.unique(np.rint(samples).astype(np.int64)).tolist()
    elif axis == "k":
        grid = sweep["grid"]
        dimension = resolved[grid["divisors_of"]]
        values = [value for value in range(grid["start"], dimension + 1) if dimension % value == 0]
    else:
        values = sweep["grids"][regime]
        if regime == "fat":
            resolved["measurement_update_schedule"] = sweep["fat_update_caps"]
    resolved[SWEEP_GRID_KEYS[axis]] = values
    return resolved


def load_config(path, *, phase, regime, ensemble, axis=None):
    """Resolve a production phase into the flat settings used by the runners."""
    config = yaml.safe_load(Path(path).read_text())
    if phase == "statistical":
        config = resolve_sweep(config, regime, axis, ensemble)
    elif phase in ("calibration", "evaluation"):
        config = resolve_optimization(config, regime, ensemble)
        results.calibration_criterion(config)
    else:
        raise ValueError(f"Unsupported experiment phase: {phase}")

    if phase == "statistical":
        axis, values = statistical_grid(config)
        if (not values or values != sorted(set(values)) or not np.isfinite(values).all()
                or values[0] <= 0 or (axis != "sigma_z2" and any(int(v) != v for v in values))):
            raise ValueError(f"{axis} grid must contain ascending distinct positive values; dimensions must be integers")
        if axis == "k" and values[-1] > config["n"]:
            raise ValueError("Block count k cannot exceed n")
        schedule = config.get("measurement_update_schedule", [])
        if schedule:
            if (axis != "m" or any(len(row) != 2 for row in schedule)
                    or any(not np.isfinite(v) or v <= 0 or int(v) != v
                           for row in schedule for v in row)
                    or [row[0] for row in schedule] != sorted({row[0] for row in schedule})):
                raise ValueError("measurement_update_schedule requires ascending [min_m, updates] pairs")
        return config
    for stage in (config["calibration"], config["evaluation"]):
        stage["repeat_indices"] = list(range(stage["repeat_start"], stage["repeat_start"] + stage["datasets"]))
    if set(config["calibration"]["repeat_indices"]) & set(config["evaluation"]["repeat_indices"]):
        raise ValueError("Calibration and evaluation repeats overlap")
    grid = config["calibration"]["alpha_grid"]
    alphas = np.geomspace(grid["start"], grid["stop"], grid["count"])
    config["calibration"]["alpha_candidates"] = alphas.tolist()
    return config


def dataset_settings(config, run_id, phase, index, repeat, alpha):
    return dict(
        checkpoint_format=results.CHECKPOINT_FORMAT,
        configuration=config, run_id=run_id, phase=phase, dataset_index=index, repeat_index=repeat,
        selected_alpha=alpha, calibration_run=run_id if phase == "evaluation" else None,
        seed_entropy=[config["seed"], repeat],
        device="gpu" if GPU else "cpu",
        started_at_utc=datetime.now(timezone.utc).isoformat(),
    )


def resume_trajectories(output, expected, updates):
    """Retain completed CSV records, removing only unfinished trajectory records."""
    tables = {}
    for name in ("trajectories", "iterations"):
        path = output / f"{name}.csv"
        if path.exists():
            with path.open(newline="") as handle:
                lines = handle.readlines()
            if lines and not lines[-1].endswith("\n"):
                lines.pop()  # Discard a row cut off by process termination.
            tables[name] = list(csv.DictReader(lines))
        else:
            tables[name] = []

    completed = {}
    for row in tables["trajectories"]:
        # A timeout can leave a partly written final row.
        if None in row.values() or row["status"] != "completed":
            continue
        key = row["trajectory"]
        if key not in expected or key in completed:
            raise ValueError(f"Duplicate or unexpected completed trajectory: {key}")
        if int(row["recorded_states"]) != updates + 1 or not (output / row["trace_file"]).is_file():
            raise ValueError(f"Incomplete saved trajectory: {key}")
        completed[key] = row
    iterations = [row for row in tables["iterations"] if row["trajectory"] in completed]
    recorded = {key: [] for key in completed}
    for row in iterations:
        if None in row.values():
            raise ValueError(f"Incomplete metrics for completed trajectory: {row['trajectory']}")
        recorded[row["trajectory"]].append(int(row["iteration"]))
    for key, indices in recorded.items():
        if sorted(indices) != list(range(updates + 1)):
            raise ValueError(f"Missing or duplicate iterations for completed trajectory: {key}")

    if set(completed) != expected:
        # Replace each CSV atomically before appending new work; completed NPZs stay untouched.
        for name, fields, rows in (("trajectories", SUMMARY_FIELDS, completed.values()),
                                   ("iterations", IDENTIFIERS + ["iteration"] + METRICS, iterations)):
            temporary = output / f"{name}.csv.tmp"
            with temporary.open("w", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
            temporary.replace(output / f"{name}.csv")
    return set(completed)


def run_dataset(config, root, run_id, phase, index, *, alpha=None, resume=False):
    """Generate one dataset, prepare once, and record its unfinished trajectories."""
    if phase == "statistical":
        output = run_statistical_dataset(config, root, run_id, index, resume=resume)
        return results.read_json(output / "outcome.json")
    if phase == "evaluation" and alpha not in config["calibration"]["alpha_candidates"]:
        raise ValueError("Evaluation requires a selected PGD candidate")
    repeats = config[phase]["repeat_indices"]
    if not 0 <= index < len(repeats):
        raise ValueError("Dataset index outside the configured phase")
    repeat = repeats[index]
    output = results.profile_directory(root, run_id, config) / phase / f"dataset_{index:03d}"
    settings = dataset_settings(config, run_id, phase, index, repeat, alpha)
    trajectories = results.trajectory_records(config, phase, repeat, alpha)
    expected = set(trajectories)
    resuming = resume and output.exists()
    if resuming:
        saved = results.read_checkpoint_settings(output / "settings.json")
        identity = ("configuration", "run_id", "phase", "dataset_index", "repeat_index",
                    "selected_alpha", "calibration_run")
        results.check_identity(saved, {key: settings[key] for key in identity}, output)
        completed = resume_trajectories(output, expected, config[phase]["updates"])
        print(f"{config['regime']} resume: keeping {len(completed)}/{len(expected)} trajectories", flush=True)
    else:
        output.mkdir(parents=True, exist_ok=False)
        (output / "trajectories").mkdir()
        results.write_json(output / "settings.json", settings)
        completed = set()
    outcome = dict(status="running", completed=len(completed), expected=len(expected))
    if resuming:
        outcome["resume"] = {"started_at_utc": settings["started_at_utc"], "device": settings["device"]}

    def checkpoint():
        write_outcome(output, **outcome)

    if completed == expected:
        outcome["status"] = "completed"
        checkpoint()
        return outcome
    checkpoint()
    try:
        # Generate the fixed observations and the four starts once for this dataset.
        truth, A, y = generate_dataset(
            n=config["n"],
            m=config["m"],
            L=config["L"],
            k=config["k"],
            x_min=config["x_min"],
            x_max=config["x_max"],
            sigma_z2=config["sigma_z2"],
            seed=config["seed"],
            repeat_index=repeat,
            sensing_mode=config.get("sensing_mode", "varying"),
            ensemble=config.get("ensemble", "gaussian"),
            signal_model=config.get("signal_model", "continuous"),
        )
        starts = make_initializations(config, repeat)

        # Transfer once per dataset, reusing device arrays across trajectories.
        A, y = xp.asarray(A), xp.asarray(y)
        starts = {name: xp.asarray(value) for name, value in starts.items()}

        # Share the exact tall reduction across all methods, alphas and starts.
        prepared = None
        evaluate = None
        if config.get("ensemble") in SORS_ENSEMBLES:
            evaluate = observation_likelihood(config, A, y)
        elif config["regime"] == "tall":
            prepared = prepare_tall_likelihood(A, y, config["sigma_z2"])
            if not GPU:
                for array in prepared[:2]:
                    array.flags.writeable = False
        if not GPU:
            A.flags.writeable = y.flags.writeable = False

        # Run sequentially and flush each completed trajectory before moving on.
        mode = "a" if resuming else "w"
        with (output / "iterations.csv").open(mode, newline="") as iterations, \
             (output / "trajectories.csv").open(mode, newline="") as summaries:
            iteration_writer = csv.DictWriter(iterations, fieldnames=IDENTIFIERS + ["iteration"] + METRICS)
            summary_writer = csv.DictWriter(summaries, fieldnames=SUMMARY_FIELDS)
            if not resuming:
                iteration_writer.writeheader()
                summary_writer.writeheader()
            for name, identifiers in trajectories.items():
                if name in completed:
                    continue
                summary = record_trajectory(
                    config, output, identifiers, starts[identifiers["initialization"]], A, y, truth,
                    config[phase]["updates"], iteration_writer, summary_writer,
                    prepared_tall=prepared, loss_grad=evaluate,
                )
                iterations.flush()
                summaries.flush()
                if summary["status"] == "completed":
                    outcome["completed"] += 1
                checkpoint()
    except Exception as exc:
        outcome.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        checkpoint()
        raise
    outcome["status"] = "completed" if outcome["completed"] == outcome["expected"] else "failed"
    checkpoint()
    return outcome


def statistical_points(config, A, y):
    """Prepare each sweep point once and reuse its evaluator across starts."""
    axis, values = statistical_grid(config)
    if axis == "L":
        for L, evaluate in experiment_prefixes(config, A, y, values):
            yield L, A, y, evaluate
    else:
        for m in values:
            sensing, observations = A[..., :m, :], y[:, :m]
            _, evaluate = next(experiment_prefixes(config, sensing, observations, [config["L"]]))
            yield m, sensing, observations, evaluate


def experiment_prefixes(config, A, y, looks, design=None):
    if config.get("ensemble") in SORS_ENSEMBLES:
        return projected_prefix_likelihoods(A, y, config["sigma_z2"], config["k"], looks, design=design)
    return prefix_likelihoods(A, y, config["sigma_z2"], config["k"], looks)


def measurement_points(config, truth, A, latents, repeat):
    """Use the correct DCT order at each m, sharing truth, speckle and noise.

    Tall DCT order changes with m, so its matrices cannot be row prefixes
    of the largest sensing matrix. Restart the sensing stream per point;
    fat points remain nested because they share an n-row permutation.
    """
    w, z = latents
    weights = w * xp.asarray(truth)
    stream = np.random.SeedSequence([config["seed"], repeat]).spawn(2)[1]
    for m in config["measurements"]:
        point = dict(config, m=m)
        sensing = A if m == A.shape[-2] else xp.asarray(sample_sensing(
            config["n"], m, config["L"], np.random.default_rng(stream),
            sensing_mode=config["sensing_mode"], ensemble=config["ensemble"]))
        signal = ((sensing @ weights[..., None])[..., 0] if sensing.ndim == 3
                  else weights @ sensing.T)
        observations = signal + z[:, :m]
        yield m, point, truth, sensing, observations, observation_likelihood(point, sensing, observations)


def observation_likelihood(config, A, y, design=None):
    if config.get("ensemble") in SORS_ENSEMBLES:
        return next(experiment_prefixes(config, A, y, [config["L"]], design))[1]
    if design is None:
        return next(prefix_likelihoods(A, y, config["sigma_z2"], config["k"], [config["L"]]))[1]
    prepared = prepare_tall_likelihood(A, y, config["sigma_z2"], design=design)
    return partial(tall_loss_and_grad, prepared=prepared)


def noise_points(config, truth, A, latents):
    """Scale one standard-normal noise draw, keeping all other randomness fixed."""
    w, z = latents
    weights = w * xp.asarray(truth)
    signal = (A @ weights[..., None])[..., 0] if A.ndim == 3 else weights @ A.T
    sors = config.get("ensemble") in SORS_ENSEMBLES
    design = (prepare_projected_design(A) if sors else
              prepare_tall_design(A, 1.0) if A.ndim == 3 and config["m"] >= config["n"] else None)
    for variance in config["noise_variances"]:
        point = dict(config, sigma_z2=variance)
        y = signal + xp.sqrt(variance) * z
        offset_shift = (config["m"] - config["n"]) * np.log(variance)
        scaled = design if sors else None if design is None else [
            (U, R, variance * B, offset + offset_shift)
            for U, R, B, offset in design]
        yield variance, point, truth, A, y, observation_likelihood(point, A, y, scaled)


def complexity_points(config, A, latents, repeat):
    """Change block complexity while sharing A, speckle and additive noise."""
    w, z = latents
    sigma = config["sigma_z2"]
    design = (prepare_projected_design(A) if config.get("ensemble") in SORS_ENSEMBLES else
              prepare_tall_design(A, sigma) if A.ndim == 3 and config["m"] >= config["n"] else None)
    signal_stream = np.random.SeedSequence([config["seed"], repeat]).spawn(1)[0]
    for k in config["blocks"]:
        point = dict(config, k=k)
        truth = sample_signal(config["x_min"], config["x_max"], config["n"], k,
                              np.random.default_rng(signal_stream))
        weights = w * xp.asarray(truth)
        y = ((A @ weights[..., None])[..., 0] if A.ndim == 3 else weights @ A.T) + z
        yield k, point, truth, A, y, observation_likelihood(point, A, y, design)


def save_npz(path, **arrays):
    """Publish a complete NPZ only after the write finishes."""
    temporary = path.with_suffix(".npz.tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    temporary.replace(path)


def write_csv(path, rows):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def relative_changes(states):
    amplitude = np.sqrt(states)
    changes = np.full(len(states), np.nan, dtype=np.float64)
    changes[1:] = (np.linalg.norm(np.diff(amplitude, axis=0), axis=1)
                   / np.linalg.norm(amplitude[:-1], axis=1))
    return changes


def solve_trajectory(config, s0, A, y, truth, evaluate):
    """Solve from one start, then compute stopping and statistical diagnostics."""
    trace = run_pgd(
        s0, A, y, sigma_z2=config["sigma_z2"], k=config["k"],
        x_min=config["x_min"], x_max=config["x_max"],
        T=config["max_updates"], method=config["paper_method"],
        loss_grad=evaluate, stop_rtol=config["stop_rtol"],
        stop_patience=config["stop_patience"],
    )
    trace = {key: to_numpy(value) for key, value in trace.items()}
    if not all(np.isfinite(value).all() for value in trace.values()):
        raise FloatingPointError("Nonfinite trajectory")
    changes = relative_changes(trace["s"])
    patience = config["stop_patience"]
    converged = len(changes) > patience and np.all(changes[-patience:] <= config["stop_rtol"])
    trace.update(
        relative_amplitude_change=changes,
        amplitude_mse=np.mean((np.sqrt(trace["s"]) - truth)**2, axis=1),
        stop_reason="relative_change" if converged else "max_updates",
    )
    return trace


def summarize_trace(path, repeat, value, initialization, axis="L"):
    with np.load(path) as trace:
        return dict(repeat=repeat, **{axis: value}, initialization=initialization,
                    updates=len(trace["s"]) - 1, stop_reason=str(trace["stop_reason"]),
                    amplitude_mse=float(trace["amplitude_mse"][-1]),
                    loss=float(trace["loss"][-1]), pg_residual=float(trace["pg_residual"][-1]),
                    relative_amplitude_change=float(trace["relative_amplitude_change"][-1]),
                    trace_file=f"trajectories/{path.name}")


def write_outcome(output, status, completed, expected, **details):
    results.write_json(output / "outcome.json",
                       dict(status=status, completed=completed, expected=expected, **details))


def run_statistical_dataset(config, root, run_id, index, *, resume=False):
    """Run the L, m or k sweep, reusing the repeat's random components."""
    if not 0 <= index < config["repeats"]:
        raise ValueError("Repeat index outside the requested repeat count")
    repeat = config["repeat_start"] + index
    output = results.profile_directory(root, run_id, config) / f"repeat_{repeat:03d}"
    identity = dict(configuration=config, repeat=repeat, run_id=run_id)
    if resume and output.exists():
        saved = results.read_checkpoint_settings(output / "settings.json")
        results.check_identity(saved, identity, output)
    else:
        output.mkdir(parents=True, exist_ok=False)
        (output / "trajectories").mkdir()
        settings = dict(identity, checkpoint_format=results.CHECKPOINT_FORMAT,
                        device="gpu" if GPU else "cpu", seed_entropy=[config["seed"], repeat])
        results.write_json(output / "settings.json", settings)

    axis, values = statistical_grid(config)
    paths = {(value, name): output / "trajectories" / statistical_trace_name(axis, value, name)
             for value in values for name in config["initializations"]}
    completed = sum(path.exists() for path in paths.values())
    if completed == len(paths) and (output / "summary.csv").exists():
        write_outcome(output, "completed", completed, len(paths))
        return output
    write_outcome(output, "running", completed, len(paths))
    try:
        changing_basis = axis == "m" and config.get("ensemble") in SORS_WITHOUT_REPLACEMENT
        dataset = generate_dataset(
            **{key: config[key] for key in ("x_min", "x_max", "n", "seed")},
            sigma_z2=1.0 if axis == "sigma_z2" else config["sigma_z2"],
            k=max(values) if axis == "k" else config["k"],
            m=max(values) if axis == "m" else config["m"],
            L=max(values) if axis == "L" else config["L"],
            repeat_index=repeat, sensing_mode=config["sensing_mode"],
            return_latents=axis in ("k", "sigma_z2") or changing_basis,
            ensemble=config.get("ensemble", "gaussian"),
        )
        truth, A, y = dataset[:3]
        A, y = xp.asarray(A), xp.asarray(y)
        if changing_basis:
            latents = tuple(xp.asarray(value) for value in dataset[3:])
            points = measurement_points(config, truth, A, latents, repeat)
        elif axis in ("k", "sigma_z2"):
            latents = tuple(xp.asarray(value) for value in dataset[3:])
            points = (complexity_points(config, A, latents, repeat) if axis == "k"
                      else noise_points(config, truth, A, latents))
        else:
            points = ((value, config, truth, sensing, observations, evaluate)
                      for value, sensing, observations, evaluate in statistical_points(config, A, y))
        del dataset
        for value, point, point_truth, sensing, observations, evaluate in points:
            if axis == "m":
                point = dict(point, max_updates=statistical_updates(config, value))
            starts = make_initializations(point, repeat)
            starts = {name: xp.asarray(start) for name, start in starts.items()}
            for name in config["initializations"]:
                path = paths[value, name]
                if path.exists():
                    continue
                trace = solve_trajectory(point, starts[name], sensing, observations, point_truth, evaluate)
                save_npz(path, **trace)
                completed += 1
                write_outcome(output, "running", completed, len(paths))
                print(f"{config['regime']} repeat={repeat} {axis}={value} {name}: "
                      f"{len(trace['s']) - 1} updates, {trace['stop_reason']}", flush=True)

        rows = [summarize_trace(path, repeat, value, name, axis) for (value, name), path in paths.items()]
        write_csv(output / "summary.csv", rows)
    except Exception as exc:
        write_outcome(output, "failed", completed, len(paths), error=f"{type(exc).__name__}: {exc}")
        raise
    write_outcome(output, "completed", completed, len(paths))
    return output


def production_config(phase, ensemble, regime, axis=None):
    filename = "sweeps.yaml" if phase == "statistical" else "optimization.yaml"
    return load_config(CONFIG_DIR / filename, phase=phase, ensemble=ensemble, regime=regime, axis=axis)


def export_run(args):
    if args.figure == 1:
        phase, axes = "evaluation", (None,)
        load_series = results.optimization_series
    else:
        phase, axes = "statistical", SWEEP_GRID_KEYS
        load_series = results.sweep_series
    series = []
    for ensemble in PRODUCTION_ENSEMBLES:
        matrix = "sors" if ensemble == "sors_dct_scaled_wor" else ensemble
        for regime in ("tall", "fat"):
            for axis in axes:
                config = production_config(phase, ensemble, regime, axis)
                profile = results.profile_directory(args.output, args.run_id, config)
                series.extend(load_series(profile, config, args.run_id, matrix))
    directory = results.run_directory(args.output, args.run_id)
    results.export_series(directory / f"figure{args.figure}_data.json", series)
    if args.plot:
        from sim import publication_figures as figures

        with figures.plt.rc_context(figures.STYLE):
            if args.figure == 1:
                figure = figures.plot_optimization(series, figures.MATRICES)
            else:
                figure = figures.plot_design_sweeps(series)
            figures.save(figure, directory, f"figure{args.figure}_reproduced")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    descriptions = {
        "calibrate": "Run one PGD calibration dataset",
        "select-alpha": "Select PGD alpha from a completed calibration profile",
        "evaluate": "Run one independent optimization evaluation dataset",
        "sweep": "Run one paired statistical repeat",
        "export": "Export all completed profiles for a figure",
    }
    for command, description in descriptions.items():
        profile = commands.add_parser(command, help=description)
        profile.add_argument("--run-id", required=True)
        profile.add_argument("--output", type=Path, default=Path("runs"))
        if command == "export":
            profile.add_argument("--figure", type=int, choices=(1, 2), required=True)
            profile.add_argument("--plot", action="store_true", help="Render a complete figure under the run directory")
            continue
        profile.set_defaults(axis=None)
        profile.add_argument("--ensemble", choices=PRODUCTION_ENSEMBLES, required=True)
        profile.add_argument("--regime", choices=("tall", "fat"), required=True)
        if command in PRODUCTION_PHASES:
            profile.add_argument("--dataset-index", type=int, required=True)
            profile.add_argument("--resume", action="store_true")
        if command == "sweep":
            profile.add_argument("--axis", choices=SWEEP_GRID_KEYS, required=True)

    args = parser.parse_args(argv)
    try:
        results.check_run_format(args.output, args.run_id)
        if args.command == "export":
            export_run(args)
            return
        phase = PRODUCTION_PHASES.get(args.command, "calibration")
        config = production_config(phase, args.ensemble, args.regime, args.axis)
        profile = results.profile_directory(args.output, args.run_id, config)
        if args.command == "select-alpha":
            results.save_alpha_selection(profile, config, args.run_id)
            return
        alpha = results.selected_alpha(profile, config, args.run_id) if phase == "evaluation" else None
        cpus = int(os.environ["SLURM_CPUS_PER_TASK"]) if "SLURM_CPUS_PER_TASK" in os.environ else None
        with threadpool_limits(limits=cpus):
            outcome = run_dataset(config, args.output, args.run_id, phase, args.dataset_index,
                                  alpha=alpha, resume=args.resume)
        if outcome["status"] != "completed":
            raise SystemExit("Dataset incomplete; completed trajectories retained")
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
