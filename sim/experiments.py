"""Ginsburg calibration, optimization evaluation, and statistical-error experiments."""

import argparse
import csv
from functools import partial
from datetime import datetime, timezone
import json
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
from threadpoolctl import threadpool_info, threadpool_limits


BOUNDARY_ATOL = 1e-12  # Absolute tolerance in squared-amplitude coordinates.
IDENTIFIERS = ["trajectory", "phase", "repeat", "method", "initialization", "alpha"]
METRICS = ["amplitude_mse", "loss", "pg_residual", "rms_change", "boundary_activity"]
SUMMARY_FIELDS = IDENTIFIERS + [
    "requested_updates", "recorded_states", "status", "error", "solver_seconds",
    "tail_loss_mean", "trace_file", "dataset_file",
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
                      iteration_writer, summary_writer, *, prepared_tall=None, loss_grad=None,
                      prefix_trace=None):
    """Run or extend one trajectory, save its states, and report failures.

    A (L,m,n) and y (L,m) are reused unchanged. x_star (n,) is used only
    outside run_pgd. A failed solver call exposes no partial state history.
    """
    error = ""
    start = perf_counter()
    try:
        continued = len(prefix_trace["s"]) - 1 if prefix_trace is not None else 0
        if prefix_trace is not None:
            s0 = prefix_trace["s"][-1]
        trace = run_pgd(
            s0.copy(), A, y, sigma_z2=config["sigma_z2"], k=config["k"],
            x_min=config["x_min"], x_max=config["x_max"], T=updates - continued,
            method=identifiers["method"], alpha=identifiers["alpha"],
            prepared_tall=prepared_tall,
            loss_grad=loss_grad,
            signal_model=config.get("signal_model", "continuous"),
        )
        # Copy completed histories once; this also waits for CUDA work to finish.
        trace = {name: to_numpy(values) for name, values in trace.items()}
        if prefix_trace is not None:
            # Keep the saved boundary state/metrics exactly once, at their original index.
            trace = {name: np.concatenate((prefix_trace[name], values[1:]), axis=0)
                     for name, values in trace.items()}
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
        "tail_loss_mean": None, "trace_file": trace_file,  # Retain the historical CSV column.
        "dataset_file": f"datasets/repeat_{identifiers['repeat']}.npz",
    }
    for name, values in metrics.items():
        summary[f"final_{name}"] = float(values[-1]) if len(values) else ""
    summary_writer.writerow(summary)
    print(f"{config['regime']} {identifiers['trajectory']}: {status}, {elapsed:.2f}s", flush=True)
    return summary


def extension_traces(source, settings):
    """Read compatible completed source traces; missing histories are replayed from seeds."""
    if not source.exists():
        return {}
    saved = json.loads((source / "settings.json").read_text())
    config = settings["configuration"]
    old_config = saved["configuration"]
    updates = old_config["evaluation"]["updates"]
    extended = dict(old_config, evaluation=dict(old_config["evaluation"],
                                               updates=config["evaluation"]["updates"]))
    identity = ("phase", "dataset_index", "repeat_index", "selected_alpha", "calibration_run", "include_pgd_g")
    if (extended != config or updates >= config["evaluation"]["updates"]
            or saved["run_id"] != settings["extend_from"]
            or any(saved[key] != settings[key] for key in identity)):
        raise ValueError("Extension requires the original configuration, alpha and calibration reference")
    if not all((source / name).is_file() for name in ("trajectories.csv", "iterations.csv")):
        return {}
    metrics = {}
    with (source / "iterations.csv").open() as handle:
        for row in csv.DictReader(handle):
            metrics.setdefault(row["trajectory"], []).append(row)
    traces = {}
    with (source / "trajectories.csv").open() as handle:
        for row in csv.DictReader(handle):
            if None in row.values() or row["status"] != "completed":
                continue
            name = row["trajectory"]
            path = source / row["trace_file"]
            rows = metrics.get(name, [])
            if (not path.is_file()
                    or int(row["recorded_states"]) != updates + 1
                    or [int(r["iteration"]) for r in rows] != list(range(updates + 1))):
                continue
            with np.load(path) as trace:
                states = trace["s"]
            if states.shape != (updates + 1, config["n"]):
                raise ValueError(f"Invalid source state history: {path}")
            traces[name] = dict(s=states, **{key: np.array([float(r[key]) for r in rows])
                                           for key in ("loss", "pg_residual")})
    return traces


def load_config(path):
    """Load statistical settings or expand calibration/evaluation ranges and alphas."""
    config = yaml.safe_load(Path(path).read_text())
    if any(key in config for key in ("looks", "measurements", "blocks", "noise_variances")):
        axis, values = statistical_grid(config)
        if (not values or values != sorted(set(values)) or not np.isfinite(values).all()
                or values[0] <= 0 or (axis != "sigma_z2" and any(int(v) != v for v in values))):
            raise ValueError(f"{axis} grid must contain ascending distinct positive values; dimensions must be integers")
        if axis == "k" and values[-1] > config["n"]:
            raise ValueError("Block count k cannot exceed n")
        return config
    for phase in ("calibration", "evaluation"):
        stage = config[phase]
        stage["repeat_indices"] = list(range(stage["repeat_start"], stage["repeat_start"] + stage["datasets"]))
    if set(config["calibration"]["repeat_indices"]) & set(config["evaluation"]["repeat_indices"]):
        raise ValueError("Calibration and evaluation repeats overlap")
    grid = config["calibration"]["alpha_grid"]
    alphas = np.geomspace(grid["start"], grid["stop"], grid["count"])
    config["calibration"]["alpha_candidates"] = alphas.tolist()
    return config


def trajectory_pairs(config, phase, alpha=None, include_pgd_g=False):
    if phase == "calibration":
        if alpha is not None or include_pgd_g:
            raise ValueError("Calibration uses ordinary PGD and the configured alpha grid")
        return [("pgd", value) for value in config[phase]["alpha_candidates"]]
    if alpha is None or not np.isfinite(alpha) or alpha <= 0:
        raise ValueError("Evaluation requires an explicit finite positive alpha")
    if include_pgd_g and config["regime"] != "fat":
        raise ValueError("pgd_g is optional for fat evaluation only")
    methods = config[phase]["methods"] + (["pgd_g"] if include_pgd_g else [])
    return [(method, alpha if method in ("pgd", "pgd_g") else None) for method in methods]


def phase_path(root, run_id, phase, regime):
    if not run_id or Path(run_id).name != run_id or run_id in (".", ".."):
        raise ValueError("Use a simple run identifier, not a path")
    return Path(root) / run_id / phase / regime


def dataset_settings(config, run_id, phase, index, repeat, alpha, calibration_run, include_pgd_g):
    """Describe seeds and the numerical process without obscuring the experiment loop."""
    cpus = int(os.environ["SLURM_CPUS_PER_TASK"]) if "SLURM_CPUS_PER_TASK" in os.environ else None
    children = np.random.SeedSequence([config["seed"], repeat]).spawn(5)
    stream_names = ("signal", "sensing", "speckle", "noise", "initialization")
    return dict(
        configuration=config, run_id=run_id, phase=phase, dataset_index=index, repeat_index=repeat,
        selected_alpha=alpha, calibration_run=calibration_run, include_pgd_g=include_pgd_g,
        seed_entropy=[config["seed"], repeat],
        stream_seeds={name: dict(spawn_key=list(child.spawn_key), state_uint32=child.generate_state(4).tolist())
                      for name, child in zip(stream_names, children)},
        runtime=dict(pid=os.getpid(), requested_cpus=cpus, device="gpu" if GPU else "cpu",
                     affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                     loaded_thread_pools=threadpool_info(), active_threads=None,
                     note="Pool sizes are configured limits; active threads are not measured.",
                     slurm={key: value for key, value in os.environ.items() if key.startswith("SLURM_")}),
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


def run_dataset(config, root, run_id, phase, index, *, alpha=None, calibration_run=None,
                include_pgd_g=False, resume=False, extend_from=None):
    """Generate one dataset, prepare once, and record its unfinished trajectories."""
    if extend_from and (phase != "evaluation" or config["regime"] != "fat" or extend_from == run_id):
        raise ValueError("Extension requires fat evaluation and a separate destination run")
    if phase == "statistical":
        output = run_statistical_dataset(config, root, run_id, index, resume=resume)
        return json.loads((output / "outcome.json").read_text())
    # Identify the dataset and the manually specified workload before creating output.
    pairs = trajectory_pairs(config, phase, alpha, include_pgd_g)
    repeats = config[phase]["repeat_indices"]
    if not 0 <= index < len(repeats):
        raise ValueError("Dataset index outside the configured phase")
    repeat = repeats[index]
    if phase == "evaluation":
        if not calibration_run:
            raise ValueError("Evaluation requires --calibration-run")
    output = phase_path(root, run_id, phase, config["regime"]) / f"dataset_{index:03d}"
    settings = dataset_settings(
        config, run_id=run_id, phase=phase, index=index, repeat=repeat,
        alpha=alpha, calibration_run=calibration_run, include_pgd_g=include_pgd_g,
    )
    prefixes = {}
    if extend_from:
        settings["extend_from"] = extend_from
        source = phase_path(root, extend_from, phase, config["regime"]) / output.name
        prefixes = extension_traces(source, settings)
    expected = {f"{phase}_r{repeat}_{i}_{method}_{start}"
                for i, (method, _) in enumerate(pairs) for start in config["initializations"]}
    resuming = resume and output.exists()
    if resuming:
        saved = json.loads((output / "settings.json").read_text())
        identity = ("configuration", "run_id", "phase", "dataset_index", "repeat_index",
                    "selected_alpha", "calibration_run", "include_pgd_g")
        if (any(saved[key] != settings[key] for key in identity)
                or saved.get("extend_from") != extend_from):
            raise ValueError("Resume requires the original configuration, alpha and calibration reference")
        completed = resume_trajectories(output, expected, config[phase]["updates"])
        print(f"{config['regime']} resume: keeping {len(completed)}/{len(expected)} trajectories", flush=True)
    else:
        output.mkdir(parents=True, exist_ok=False)
        (output / "datasets").mkdir()
        (output / "trajectories").mkdir()
        (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
        completed = set()
    outcome = dict(status="running", completed=len(completed), expected=len(expected))
    if resuming:
        outcome["resume"] = {"started_at_utc": settings["started_at_utc"], "runtime": settings["runtime"]}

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
        dataset_file = output / f"datasets/repeat_{repeat}.npz"
        if not dataset_file.exists():
            np.savez_compressed(dataset_file, x_star=truth,
                                initializations=np.stack([starts[initialization] for initialization in config["initializations"]]))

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
            for pair_index, (method, method_alpha) in enumerate(pairs):
                for initialization in config["initializations"]:
                    identifiers = dict(trajectory=f"{phase}_r{repeat}_{pair_index}_{method}_{initialization}", phase=phase,
                                       repeat=repeat, method=method, initialization=initialization, alpha=method_alpha)
                    if identifiers["trajectory"] in completed:
                        continue
                    summary = record_trajectory(
                        config, output, identifiers, starts[initialization], A, y, truth,
                        config[phase]["updates"], iteration_writer, summary_writer,
                        prepared_tall=prepared,
                        loss_grad=evaluate,
                        prefix_trace=prefixes.get(identifiers["trajectory"]),
                    )
                    if extend_from:
                        prefix = prefixes.get(identifiers["trajectory"])
                        continued = len(prefix["s"]) - 1 if prefix is not None else 0
                        print(f"  continued from update {continued} of {extend_from}", flush=True)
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


def statistical_config(config):
    """Repeat count may grow from the pilot to the full run without changing data."""
    return {key: value for key, value in config.items() if key != "repeats"}


def statistical_grid(config):
    for axis, key in (("sigma_z2", "noise_variances"), ("k", "blocks"), ("m", "measurements"), ("L", "looks")):
        if key in config:
            return axis, config[key]


def statistical_trace_name(axis, value, start):
    point = f"{float(value):.17g}" if axis == "sigma_z2" else f"{int(value):04d}"
    return f"{axis}_{point}_{start}.npz"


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


def statistical_directory(config, root, run_id):
    return phase_path(root, run_id, "statistical", config["regime"]) / config["sensing_mode"]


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
    temporary = output / "outcome.json.tmp"
    temporary.write_text(json.dumps(dict(status=status, completed=completed,
                                         expected=expected, **details), indent=2) + "\n")
    temporary.replace(output / "outcome.json")


def run_statistical_dataset(config, root, run_id, index, *, resume=False):
    """Run the L, m or k sweep, reusing the repeat's random components."""
    if not 0 <= index < config["repeats"]:
        raise ValueError("Repeat index outside the requested repeat count")
    repeat = config["repeat_start"] + index
    output = statistical_directory(config, root, run_id) / f"repeat_{repeat:03d}"
    identity = dict(configuration=statistical_config(config), repeat=repeat, run_id=run_id)
    if resume and output.exists():
        saved = json.loads((output / "settings.json").read_text())
        if any(saved[key] != value for key, value in identity.items()):
            raise ValueError("Resume requires the original experiment settings")
    else:
        output.mkdir(parents=True, exist_ok=False)
        (output / "trajectories").mkdir()
        settings = dict(identity, device="gpu" if GPU else "cpu",
                        seed_entropy=[config["seed"], repeat],
                        slurm={key: value for key, value in os.environ.items() if key.startswith("SLURM_")})
        (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")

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
            starts = make_initializations(point, repeat)
            dataset_file = output / (f"dataset_k_{value:04d}.npz" if axis == "k" else "dataset.npz")
            if not dataset_file.exists():
                save_npz(dataset_file, x_star=point_truth,
                         initializations=np.stack([starts[name] for name in config["initializations"]]))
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

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/ginsburg"))
    parser.add_argument("--phase", choices=("calibration", "evaluation", "statistical"), required=True)
    parser.add_argument("--dataset-index", type=int, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--repeats", type=int, help="Statistical repeat count; use 100 after the pilot")
    parser.add_argument("--sensing-mode", choices=("fixed", "varying"))
    parser.add_argument("--ensemble", choices=("gaussian", "rademacher", *SORS_ENSEMBLES),
                        help="Rademacher uses iid unscaled +/-1 entries. DCT *_wor samples without replacement from order max(m,n); scaled variants preserve E[A.T A]=m I")
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--alpha-grid", type=float, nargs=3, metavar=("START", "STOP", "COUNT"),
                        help="Override the logarithmic PGD calibration grid for optimization runs")
    parser.add_argument("--calibration-run")
    parser.add_argument("--updates", type=int, help="Override the evaluation update count")
    parser.add_argument("--extend-from", help="Reuse fat evaluation histories from this run in a new run")
    parser.add_argument("--methods", nargs="+", choices=("alg1", "alg2", "pgd"),
                        help="Evaluate only the selected methods from the configuration")
    parser.add_argument("--include-pgd-g", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Continue an existing dataset, keeping completed trajectories")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.updates is not None:
        if args.phase != "evaluation" or args.updates <= 0:
            parser.error("--updates requires evaluation and a positive update count")
        config["evaluation"]["updates"] = args.updates
    if args.methods is not None:
        if (args.phase != "evaluation" or len(set(args.methods)) != len(args.methods)
                or not set(args.methods) <= set(config["evaluation"]["methods"])):
            parser.error("--methods requires evaluation and distinct configured methods")
        config["evaluation"]["methods"] = args.methods
    if args.repeats is not None:
        config["repeats"] = args.repeats
    if args.sensing_mode is not None:
        config["sensing_mode"] = args.sensing_mode
    if args.ensemble is not None:
        config["ensemble"] = args.ensemble
    if args.alpha_grid is not None:
        if args.phase == "statistical":
            parser.error("--alpha-grid applies only to calibration/evaluation")
        start, stop, count = args.alpha_grid
        if (not np.isfinite(args.alpha_grid).all() or not 0 < start < stop
                or count < 2 or not count.is_integer()):
            parser.error("--alpha-grid requires finite 0 < START < STOP and integer COUNT >= 2")
        config["calibration"]["alpha_grid"] = dict(start=start, stop=stop, count=int(count))
        config["calibration"]["alpha_candidates"] = np.geomspace(start, stop, int(count)).tolist()
    cpus = int(os.environ["SLURM_CPUS_PER_TASK"]) if "SLURM_CPUS_PER_TASK" in os.environ else None
    with threadpool_limits(limits=cpus):
        outcome = run_dataset(config, args.output, args.run_id, args.phase, args.dataset_index,
                              alpha=args.alpha, calibration_run=args.calibration_run,
                              include_pgd_g=args.include_pgd_g, resume=args.resume,
                              extend_from=args.extend_from)
    if outcome["status"] != "completed":
        raise SystemExit("Dataset incomplete; completed trajectories retained")


if __name__ == "__main__":
    main()
