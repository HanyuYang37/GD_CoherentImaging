"""Validate, aggregate, and export completed experiment runs."""

import csv
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np


SWEEP_GRID_KEYS = {"sigma_z2": "noise_variances", "k": "blocks", "m": "measurements", "L": "looks"}
METRICS = ("amplitude_mse", "loss", "pg_residual", "rms_change", "boundary_activity")
CHECKPOINT_FORMAT = 2


def run_directory(root, run_id):
    if not run_id or Path(run_id).name != run_id or run_id in (".", ".."):
        raise ValueError("Use a simple run identifier, not a path")
    return Path(root) / run_id


def profile_directory(root, run_id, config):
    name = f"{config['ensemble']}_{config['regime']}"
    axis, _ = statistical_grid(config)
    if axis is not None:
        name += f"_{axis}"
    return run_directory(root, run_id) / name


def statistical_grid(config):
    for axis, key in SWEEP_GRID_KEYS.items():
        if key in config:
            return axis, config[key]
    return None, None


def statistical_updates(config, value):
    updates = config["max_updates"]
    for min_m, cap in config.get("measurement_update_schedule", []):
        if value >= min_m:
            updates = cap
    return updates


def statistical_trace_name(axis, value, start):
    point = f"{float(value):.17g}" if axis == "sigma_z2" else f"{int(value):04d}"
    return f"{axis}_{point}_{start}.npz"


def trajectory_records(config, phase, repeat, alpha=None):
    """Use the same trajectory identities to write and check results."""
    if phase == "calibration":
        pairs = [("pgd", value) for value in config[phase]["alpha_candidates"]]
    else:
        pairs = [(method, alpha if method == "pgd" else None) for method in config[phase]["methods"]]
    records = {}
    for index, (method, step) in enumerate(pairs):
        for start in config["initializations"]:
            name = f"{phase}_r{repeat}_{index}_{method}_{start}"
            records[name] = dict(trajectory=name, phase=phase, repeat=repeat,
                                 method=method, initialization=start, alpha=step)
    return records


def read_json(path):
    return json.loads(path.read_text())


def read_checkpoint_settings(path):
    settings = read_json(path)
    if settings.get("checkpoint_format") != CHECKPOINT_FORMAT:
        raise ValueError(f"Incompatible checkpoint format in {path}. Use a new --run-id.")
    return settings


def check_run_format(root, run_id):
    """Reject older runs even when the requested dataset has no checkpoint yet."""
    run = run_directory(root, run_id)
    for pattern in ("*/calibration/dataset_*/settings.json",
                    "*/evaluation/dataset_*/settings.json", "*/repeat_*/settings.json"):
        sample = next(run.glob(pattern), None)
        if sample is not None:
            read_checkpoint_settings(sample)


def write_json(path, value):
    encoded = json.dumps(value, indent=2, allow_nan=False) + "\n"
    with NamedTemporaryFile(mode="w", dir=path.parent, suffix=".tmp", delete=False) as temporary:
        temporary.write(encoded)
    Path(temporary.name).replace(path)


def check_completion(directory, count):
    outcome = read_json(directory / "outcome.json")
    if (outcome["status"] != "completed" or outcome["completed"] != count
            or outcome["expected"] != count):
        raise ValueError(f"Incomplete results: {directory}")


def check_identity(record, expected, directory):
    for key, value in expected.items():
        if key not in record or record[key] != value:
            raise ValueError(f"Incompatible {key} in {directory}")


def read_optimization_curves(directory, expected, updates):
    summaries = set()
    with (directory / "trajectories.csv").open() as handle:
        for row in csv.DictReader(handle):
            name = row["trajectory"]
            if name in summaries or name not in expected:
                raise ValueError(f"Duplicate or unexpected trajectory: {directory}/{name}")
            if (row["status"] != "completed" or int(row["recorded_states"]) != updates + 1
                    or not (directory / "trajectories" / f"{name}.npz").is_file()):
                raise ValueError(f"Incomplete trajectory: {directory}/{name}")
            summaries.add(name)
    if summaries != expected.keys():
        raise ValueError(f"Missing trajectories: {directory}")

    histories = {name: {} for name in expected}
    with (directory / "iterations.csv").open() as handle:
        for row in csv.DictReader(handle):
            name = row["trajectory"]
            step = int(row["iteration"])
            if name not in histories or step in histories[name] or not 0 <= step <= updates:
                raise ValueError(f"Duplicate or unexpected iteration: {directory}/{name}")
            identity = expected[name]
            if (row["phase"] != identity["phase"] or int(row["repeat"]) != identity["repeat"]
                    or row["method"] != identity["method"]
                    or row["initialization"] != identity["initialization"]
                    or (float(row["alpha"]) if row["alpha"] else None) != identity["alpha"]):
                raise ValueError(f"Incompatible iteration identity: {directory}/{name}")
            values = [float(row[key]) for key in METRICS if step > 0 or key != "rms_change"]
            if not np.isfinite(values).all():
                raise ValueError(f"Nonfinite metrics: {directory}/{name}")
            histories[name][step] = values[:2]
    curves = {}
    for name, history in histories.items():
        if len(history) != updates + 1:
            raise ValueError(f"Missing iterations: {directory}/{name}")
        row = expected[name]
        key = row["method"], row["alpha"], row["initialization"]
        curves[key] = np.array([history[t] for t in range(updates + 1)])
    return curves


def load_datasets(profile, config, run_id, phase, alpha=None):
    """Mean metric curves across the full repeat population, by method and start."""
    directory = profile / phase
    repeats = config[phase]["repeat_indices"]
    expected_leaves = {directory / f"dataset_{i:03d}" for i in range(len(repeats))}
    if set(directory.glob("dataset_*")) != expected_leaves:
        raise ValueError(f"Missing or unexpected datasets: {directory}")
    grouped = {}
    for index, repeat in enumerate(repeats):
        leaf = directory / f"dataset_{index:03d}"
        expected = trajectory_records(config, phase, repeat, alpha)
        check_identity(read_checkpoint_settings(leaf / "settings.json"),
                       dict(configuration=config, run_id=run_id, phase=phase,
                            dataset_index=index, repeat_index=repeat, selected_alpha=alpha,
                            calibration_run=run_id if phase == "evaluation" else None), leaf)
        check_completion(leaf, len(expected))
        for key, curve in read_optimization_curves(leaf, expected, config[phase]["updates"]).items():
            grouped.setdefault(key, []).append(curve)
    return {key: np.mean(curves, axis=0) for key, curves in grouped.items()}


def calibration_criterion(config):
    criterion = config["calibration"]["criterion"]
    if criterion != "final_mse":
        raise ValueError(f"Unsupported calibration criterion: {criterion!r}. Use 'final_mse'.")
    return criterion


def select_alpha(config, means):
    """Rank tested candidates, averaging equally over datasets and starts."""
    criterion = calibration_criterion(config)
    alphas = config["calibration"]["alpha_candidates"]
    starts = config["initializations"]
    candidates = []
    for alpha in alphas:
        curves = [means["pgd", alpha, start] for start in starts]
        mse = float(np.mean([curve[-1, 0] for curve in curves]))
        if not np.isfinite(mse):
            raise ValueError(f"Nonfinite mean final amplitude MSE for alpha={alpha}")
        candidates.append(dict(alpha=alpha, mean_final_amplitude_mse=mse))
    best = min(candidates, key=lambda row: (row["mean_final_amplitude_mse"], row["alpha"]))
    return dict(selected_alpha=best["alpha"], criterion=criterion, tie_break="smaller_alpha",
                datasets=len(config["calibration"]["repeat_indices"]), initializations=starts,
                at_grid_boundary=best["alpha"] in (min(alphas), max(alphas)), candidates=candidates)


def configuration_hash(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()


def save_alpha_selection(profile, config, run_id):
    means = load_datasets(profile, config, run_id, "calibration")
    selection = select_alpha(config, means)
    criterion = selection["criterion"]
    path = profile / "calibration" / "alpha_selection.json"
    write_json(path, dict(calibration_run=run_id, criterion=criterion,
                          configuration_sha256=configuration_hash(config),
                          selections={config["regime"]: selection}))
    print(f"{config['regime']}: alpha={selection['selected_alpha']:.17g} ({criterion})")
    if selection["at_grid_boundary"]:
        print("Selected alpha is at a grid endpoint.")
    print(f"Saved {path}")


def selected_alpha(profile, config, run_id):
    directory = profile / "calibration"
    criterion = calibration_criterion(config)
    report = read_json(directory / "alpha_selection.json")
    check_identity(report, dict(calibration_run=run_id, criterion=criterion,
                                configuration_sha256=configuration_hash(config)), directory)
    check_identity(read_checkpoint_settings(directory / "dataset_000/settings.json"),
                   dict(configuration=config, run_id=run_id, phase="calibration"), directory)
    selection = report.get("selections", {}).get(config["regime"], {})
    alpha = selection.get("selected_alpha")
    candidates = [row["alpha"] for row in selection.get("candidates", [])]
    if (selection.get("criterion") != criterion or candidates != config["calibration"]["alpha_candidates"]
            or alpha not in candidates):
        raise ValueError(f"Alpha selection does not match the calibration criterion or grid: {directory}")
    return alpha


def optimization_series(profile, config, run_id, matrix):
    alpha = selected_alpha(profile, config, run_id)
    means = load_datasets(profile, config, run_id, "evaluation", alpha)
    series = []
    starts = config["initializations"]
    datasets = len(config["evaluation"]["repeat_indices"])
    for method in config["evaluation"]["methods"]:
        step = alpha if method == "pgd" else None
        values = np.mean([means[method, step, start][:, 0] for start in starts], axis=0)
        series.append(dict(kind="optimization", matrix=matrix, regime=config["regime"],
                           method=method, x=list(range(len(values))), y=values.tolist(),
                           config=config, datasets=datasets, starts=len(starts),
                           selected_alpha=step))
    return series


def sweep_series(profile, config, run_id, matrix):
    axis, grid = statistical_grid(config)
    starts = config["initializations"]
    grouped = {(value, start): [] for value in grid for start in starts}
    repeats = list(range(config["repeat_start"], config["repeat_start"] + config["repeats"]))
    expected_leaves = {profile / f"repeat_{repeat:03d}" for repeat in repeats}
    if set(profile.glob("repeat_*")) != expected_leaves:
        raise ValueError(f"Missing or unexpected sweep repeats: {profile}")
    for repeat in repeats:
        directory = profile / f"repeat_{repeat:03d}"
        check_identity(read_checkpoint_settings(directory / "settings.json"),
                       dict(configuration=config, run_id=run_id, repeat=repeat), directory)
        check_completion(directory, len(grouped))
        seen = set()
        with (directory / "summary.csv").open() as handle:
            for row in csv.DictReader(handle):
                value = float(row[axis]) if axis == "sigma_z2" else int(row[axis])
                start = row["initialization"]
                key = value, start
                if key not in grouped or key in seen or int(row["repeat"]) != repeat:
                    raise ValueError(f"Duplicate or unexpected sweep record: {directory}")
                seen.add(key)
                mse, loss, residual = (float(row[name]) for name in ("amplitude_mse", "loss", "pg_residual"))
                if not np.isfinite([mse, loss, residual]).all():
                    raise ValueError(f"Nonfinite sweep metrics: {directory}")
                trace = directory / "trajectories" / statistical_trace_name(axis, value, start)
                if not trace.is_file() or not 0 <= int(row["updates"]) <= statistical_updates(config, value):
                    raise ValueError(f"Incomplete sweep trajectory: {trace}")
                grouped[key].append(mse)
        if seen != grouped.keys():
            raise ValueError(f"Missing sweep trajectories: {directory}")
    values = [float(np.mean([np.mean(grouped[value, start]) for start in starts])) for value in grid]
    return [dict(kind="sweep", matrix=matrix, axis=axis, regime=config["regime"],
                 method=config["paper_method"], x=grid, y=values, config=config,
                 datasets=len(repeats), starts=len(starts), repeat_indices=repeats)]


def export_series(path, series):
    for row in series:
        y = np.asarray(row["y"])
        if not np.isfinite(y).all() or np.any(y <= 0):
            detail = row.get("axis", row["method"])
            raise ValueError(f"Invalid MSE values for {row['matrix']} {row['regime']} {detail}")
    write_json(path, dict(schema_version=1, series=series))
    print(f"Saved {path}")
