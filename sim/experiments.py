"""Sequential calibration and evaluation of the configured optimization pilot."""

import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import yaml

from sim.data import generate_dataset
from sim.solvers import run_pgd


BOUNDARY_ATOL = 1e-12  # Absolute tolerance in squared-amplitude coordinates.
IDENTIFIERS = ["trajectory", "phase", "repeat", "method", "initialization", "alpha"]
METRICS = ["amplitude_mse", "loss", "pg_residual", "rms_change", "boundary_activity"]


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
                      iteration_writer, summary_writer):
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

    tail_score = None
    if status == "completed":
        tail = config["calibration"]["selection"]["last_recorded_states"]
        tail_score = float(np.mean(trace["loss"][-tail:]))
    summary = {
        **identifiers, "requested_updates": updates, "recorded_states": len(trace["s"]),
        "status": status, "error": error, "solver_seconds": elapsed,
        "tail_loss_mean": tail_score, "trace_file": trace_file,
        "dataset_file": f"datasets/repeat_{identifiers['repeat']}.npz",
    }
    for name, values in metrics.items():
        summary[f"final_{name}"] = float(values[-1]) if len(values) else ""
    summary_writer.writerow(summary)
    print(f"{config['regime']} {identifiers['trajectory']}: {status}, {elapsed:.2f}s", flush=True)
    return summary


def run_pilot(config, output):
    """Run one regime sequentially using valid settings; require a new output folder.

    Dataset NPZs contain x_star (n,) and initializations (4,n), in the configured
    order. Trajectory NPZs contain s (T+1,n), or (0,n) if the solver raised.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "datasets").mkdir()
    (output / "trajectories").mkdir()
    start = perf_counter()
    settings = {
        "configuration": config,
        "selected_alpha": None,
        "selected_alpha_is_endpoint": None,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "random_streams": {
            "entropy": "[configuration.seed, repeat_index]",
            "data": "SeedSequence(entropy).spawn(4): signal, sensing, speckle, additive noise",
            "initialization": "SeedSequence(entropy).spawn(5)[4]; default_rng; uniform squared block levels",
        },
        "boundary_activity": {"absolute_tolerance": BOUNDARY_ATOL, "relative_tolerance": 0,
                              "coordinates": "squared amplitude"},
        "undefined_initial_rms_change": "empty CSV field",
        "numpy_version": np.__version__,
    }
    (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    summaries = []
    calibration_rows = []
    data_seconds = 0.0
    calibration = config["calibration"]
    evaluation = config["evaluation"]
    selected_alpha = None
    summary_fields = IDENTIFIERS + [
        "requested_updates", "recorded_states", "status", "error", "solver_seconds",
        "tail_loss_mean", "trace_file", "dataset_file",
    ] + [f"final_{name}" for name in METRICS]

    with (output / "iterations.csv").open("w", newline="") as iteration_file, \
         (output / "trajectories.csv").open("w", newline="") as summary_file:
        iteration_writer = csv.DictWriter(iteration_file, fieldnames=IDENTIFIERS + ["iteration"] + METRICS)
        summary_writer = csv.DictWriter(summary_file, fieldnames=summary_fields)
        iteration_writer.writeheader()
        summary_writer.writeheader()
        repeats = [calibration["repeat_index"]] + evaluation["repeat_indices"]
        for repeat_index in repeats:
            phase = "calibration" if repeat_index == calibration["repeat_index"] else "evaluation"
            data_start = perf_counter()
            x_star, A, y = generate_dataset(
                **{name: config[name] for name in
                   ("x_min", "x_max", "n", "m", "L", "k", "sigma_z2", "seed")},
                repeat_index=repeat_index,
            )
            data_seconds += perf_counter() - data_start
            starts = make_initializations(config, repeat_index)
            np.savez_compressed(
                output / "datasets" / f"repeat_{repeat_index}.npz", x_star=x_star,
                initializations=np.stack([starts[name] for name in config["initializations"]]),
            )
            if phase == "calibration":
                pairs = [(calibration["method"], alpha) for alpha in calibration["alpha_candidates"]]
            else:
                pairs = [(method, selected_alpha if method in ("pgd", "pgd_g") else None)
                         for method in evaluation["methods"]]
            for pair_index, (method, alpha) in enumerate(pairs):
                candidate_runs = []
                for name in config["initializations"]:
                    identifiers = {
                        "trajectory": f"{phase}_r{repeat_index}_{pair_index}_{method}_{name}",
                        "phase": phase, "repeat": repeat_index, "method": method,
                        "initialization": name, "alpha": alpha,
                    }
                    summary = record_trajectory(
                        config, output, identifiers, starts[name], A, y, x_star,
                        config[phase]["updates"], iteration_writer, summary_writer,
                    )
                    summaries.append(summary)
                    candidate_runs.append(summary)
                    iteration_file.flush()
                    summary_file.flush()
                if phase == "calibration":
                    eligible = all(row["status"] == "completed" for row in candidate_runs)
                    score = float(np.mean([row["tail_loss_mean"] for row in candidate_runs])) if eligible else None
                    row = {"alpha": alpha, "eligible": eligible, "score": score}
                    row.update({f"score_{run['initialization']}": run["tail_loss_mean"]
                                for run in candidate_runs})
                    calibration_rows.append(row)

            if phase == "calibration":
                with (output / "calibration_scores.csv").open("w", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=list(calibration_rows[0]))
                    writer.writeheader()
                    writer.writerows(calibration_rows)
                eligible = [row for row in calibration_rows if row["eligible"]]
                if not eligible:
                    print(f"{config['regime']}: no eligible alpha; stopping this regime", flush=True)
                    break
                selected_alpha = min(eligible, key=lambda row: (row["score"], row["alpha"]))["alpha"]
                grid = calibration["alpha_candidates"]
                endpoint = selected_alpha in (min(grid), max(grid))
                settings.update(selected_alpha=selected_alpha, selected_alpha_is_endpoint=endpoint)
                (output / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
                print(f"{config['regime']}: selected alpha={selected_alpha}; grid endpoint={endpoint}", flush=True)

    outcome = {
        "status": "finished" if selected_alpha is not None else "no_eligible_alpha",
        "selected_alpha": selected_alpha,
        "wall_seconds": perf_counter() - start,
        "solver_seconds": sum(row["solver_seconds"] for row in summaries),
        "data_generation_seconds": data_seconds,
        "trajectory_counts": {
            phase: {status: sum(row["phase"] == phase and row["status"] == status for row in summaries)
                    for status in ("completed", "nonfinite", "failed")}
            for phase in ("calibration", "evaluation")
        },
    }
    (output / "outcome.json").write_text(json.dumps(outcome, indent=2) + "\n")
    print(f"{config['regime']}: {outcome}", flush=True)
    return outcome


def main():
    """Read plain YAML dictionaries and run the requested regimes sequentially."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("configs", nargs="+", type=Path)
    parser.add_argument("--output", type=Path, default=Path("results/pilot"))
    args = parser.parse_args()
    for path in args.configs:
        with path.open() as handle:
            config = yaml.safe_load(handle)
        run_pilot(config, args.output / config["regime"])


if __name__ == "__main__":
    main()
