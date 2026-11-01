"""Dataset-level Ginsburg calibration and evaluation with manual alpha selection."""

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml

from sim.data import generate_dataset
from sim.solvers import run_pgd
from sim.likelihood import prepare_tall_likelihood
from threadpoolctl import threadpool_info, threadpool_limits


BOUNDARY_ATOL = 1e-12  # Absolute tolerance in squared-amplitude coordinates.
IDENTIFIERS = ["trajectory", "phase", "repeat", "method", "initialization", "alpha"]
METRICS = ["amplitude_mse", "loss", "pg_residual", "rms_change", "boundary_activity"]
SUMMARY_FIELDS = IDENTIFIERS + [
    "requested_updates", "recorded_states", "status", "error", "solver_seconds",
    "tail_loss_mean", "trace_file", "dataset_file",
] + [f"final_{name}" for name in METRICS]


def make_initializations(config, repeat_index):
    """Return four feasible float64 starts (n,), assuming valid block settings.

    Child stream 4 is separate from data.py's signal/sensing/speckle/noise
    streams 0--3. Uniform nonconstant levels are sampled directly in s-space.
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
                      iteration_writer, summary_writer, *, prepared_tall=None):
    """Run one fresh trajectory, save its returned states, and report failures.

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
        )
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
    np.savez_compressed(output / trace_file, s=trace["s"])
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


def load_config(path):
    """Expand the Ginsburg YAML's dataset ranges and geometric alpha grid."""
    config = yaml.safe_load(Path(path).read_text())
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
        runtime=dict(pid=os.getpid(), requested_cpus=cpus,
                     affinity=sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
                     loaded_thread_pools=threadpool_info(), active_threads=None,
                     note="Pool sizes are configured limits; active threads are not measured.",
                     slurm={key: value for key, value in os.environ.items() if key.startswith("SLURM_")}),
        started_at_utc=datetime.now(timezone.utc).isoformat(),
    )


def run_dataset(config, root, run_id, phase, index, *, alpha=None, calibration_run=None, include_pgd_g=False):
    """Generate one dataset, prepare once, and record each assigned trajectory."""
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
    output.mkdir(parents=True, exist_ok=False)
    (output / "datasets").mkdir()
    (output / "trajectories").mkdir()
    outcome = dict(status="running", completed=0, expected=len(pairs) * len(config["initializations"]))

    def checkpoint():
        temporary = output / "outcome.json.tmp"
        temporary.write_text(json.dumps(outcome, indent=2) + "\n")
        temporary.replace(output / "outcome.json")

    settings = dataset_settings(
        config, run_id=run_id, phase=phase, index=index, repeat=repeat,
        alpha=alpha, calibration_run=calibration_run, include_pgd_g=include_pgd_g,
    )
    (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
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
        )
        starts = make_initializations(config, repeat)
        np.savez_compressed(output / f"datasets/repeat_{repeat}.npz", x_star=truth,
                            initializations=np.stack([starts[initialization] for initialization in config["initializations"]]))

        # Share the exact tall reduction across all methods, alphas and starts.
        prepared = None
        if config["regime"] == "tall":
            prepared = prepare_tall_likelihood(A, y, config["sigma_z2"])
            for array in prepared[:2]:
                array.flags.writeable = False
        A.flags.writeable = y.flags.writeable = False

        # Run sequentially and flush each completed trajectory before moving on.
        with (output / "iterations.csv").open("w", newline="") as iterations, \
             (output / "trajectories.csv").open("w", newline="") as summaries:
            iteration_writer = csv.DictWriter(iterations, fieldnames=IDENTIFIERS + ["iteration"] + METRICS)
            summary_writer = csv.DictWriter(summaries, fieldnames=SUMMARY_FIELDS)
            iteration_writer.writeheader()
            summary_writer.writeheader()
            for pair_index, (method, method_alpha) in enumerate(pairs):
                for initialization in config["initializations"]:
                    identifiers = dict(trajectory=f"{phase}_r{repeat}_{pair_index}_{method}_{initialization}", phase=phase,
                                       repeat=repeat, method=method, initialization=initialization, alpha=method_alpha)
                    summary = record_trajectory(
                        config, output, identifiers, starts[initialization], A, y, truth,
                        config[phase]["updates"], iteration_writer, summary_writer,
                        prepared_tall=prepared,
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/ginsburg"))
    parser.add_argument("--phase", choices=("calibration", "evaluation"), required=True)
    parser.add_argument("--dataset-index", type=int, required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--alpha", type=float)
    parser.add_argument("--calibration-run")
    parser.add_argument("--include-pgd-g", action="store_true")
    args = parser.parse_args()
    config = load_config(args.config)
    cpus = int(os.environ["SLURM_CPUS_PER_TASK"]) if "SLURM_CPUS_PER_TASK" in os.environ else None
    with threadpool_limits(limits=cpus):
        outcome = run_dataset(config, args.output, args.run_id, args.phase, args.dataset_index,
                              alpha=args.alpha, calibration_run=args.calibration_run, include_pgd_g=args.include_pgd_g)
    if outcome["status"] != "completed":
        raise SystemExit("Dataset incomplete; completed trajectories retained")


if __name__ == "__main__":
    main()
