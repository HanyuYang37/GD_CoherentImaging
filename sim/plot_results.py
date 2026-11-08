"""Aggregate saved experiments and plot optimization or statistical-error curves."""

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, LogLocator, NullFormatter, StrMethodFormatter
import numpy as np

from sim.experiments import statistical_config, statistical_directory, statistical_grid, statistical_trace_name, write_csv


COLORS = {"lower": "#0072B2", "upper": "#D55E00",
          "midpoint": "#009E73", "nonconstant": "#AA4499"}
STYLES = {"alg1": "-", "alg2": "-", "pgd": "--", "pgd_g": ":"}
METHOD_LABELS = {"alg1": "Algorithm 1", "alg2": "Algorithm 2",
                 "pgd": "Ordinary PGD", "pgd_g": "PGD G-projection"}
METHOD_COLORS = {"alg1": "#0072B2", "alg2": "#0072B2", "pgd": "#D55E00", "pgd_g": "#AA4499"}
METRICS = ("amplitude_mse", "loss", "pg_residual", "rms_change")
LABELS = ("Mean amplitude MSE", "Mean likelihood", "Mean PG residual", "Mean RMS iterate change")


def read_iterations(path, updates, phase=None, methods=None):
    """Read complete curves keyed by (repeat, method, alpha, initialization)."""
    grouped = {}
    with Path(path).open() as handle:
        for row in csv.DictReader(handle):
            if phase is not None and row.get("phase", phase) != phase:
                continue
            if methods is not None and row["method"] not in methods:
                continue
            alpha = float(row["alpha"]) if row["alpha"] else None
            key = (int(row.get("repeat", 0)), row["method"], alpha, row["initialization"])
            iteration = int(row["iteration"])
            curve = grouped.setdefault(key, {})
            if iteration in curve:
                raise ValueError("Duplicate or unexpected iteration")
            values = [float(row[metric]) if row[metric] else np.nan for metric in METRICS]
            if not np.isfinite(values[:3]).all() or (iteration > 0 and not np.isfinite(values[3])):
                raise ValueError("Nonfinite metrics")
            curve[iteration] = values
    curves = {}
    for key, rows in grouped.items():
        if sorted(rows) != list(range(updates + 1)):
            raise ValueError("Missing or unexpected iterations")
        curves[key] = np.array([rows[t] for t in range(updates + 1)], dtype=np.float64)
    return curves


def average_curves(curves):
    """Arithmetic means across datasets, separately for each method/alpha/start."""
    grouped = {}
    for (_, method, alpha, start), values in curves.items():
        grouped.setdefault((method, alpha, start), []).append(values)
    return {key: np.mean(values, axis=0) for key, values in grouped.items()}


def trajectory_pairs(settings):
    config = settings["configuration"]
    if settings["phase"] == "calibration":
        return [("pgd", alpha) for alpha in config["calibration"]["alpha_candidates"]]
    methods = config["evaluation"]["methods"] + (["pgd_g"] if settings.get("include_pgd_g") else [])
    return [(method, settings["selected_alpha"] if method in ("pgd", "pgd_g") else None) for method in methods]


def load_datasets(directory, phase, methods=None):
    """Check dataset/trajectory completeness, then average the saved metric curves."""
    if methods is not None and (phase != "evaluation" or not methods):
        raise ValueError("Method-filtered loading requires evaluation and selected methods")
    directory = Path(directory)
    datasets, curves, common = set(), {}, None
    for leaf in sorted(directory.glob("dataset_*")):
        settings = json.loads((leaf / "settings.json").read_text())
        config = settings["configuration"]
        if settings["run_id"] != directory.parent.parent.name or config["regime"] != directory.name:
            raise ValueError("Dataset belongs to a different run or regime")
        index = settings["dataset_index"]
        repeats = config[phase]["repeat_indices"]
        if index in datasets:
            raise ValueError("Duplicate dataset")
        datasets.add(index)
        if not 0 <= index < len(repeats) or settings["repeat_index"] != repeats[index] or settings["phase"] != phase:
            raise ValueError("Unexpected dataset or phase")
        identity = {name: settings[name] for name in
                    ("configuration", "run_id", "phase", "selected_alpha", "calibration_run", "include_pgd_g")}
        if common is not None and common != identity:
            raise ValueError("Mixed configurations, runs or alpha selections")
        common = identity
        repeat = repeats[index]
        pairs = trajectory_pairs(settings)
        if methods is not None and not set(methods) <= {method for method, _ in pairs}:
            raise ValueError("Selected method is absent from the saved evaluation")
        expected = {f"{phase}_r{repeat}_{i}_{method}_{start}": (repeat, method, alpha, start)
                    for i, (method, alpha) in enumerate(pairs) for start in config["initializations"]}
        ignored = {key for key, (_, method, _, _) in expected.items()
                   if methods is not None and method not in methods}
        expected = {key: value for key, value in expected.items() if key not in ignored}
        outcome = json.loads((leaf / "outcome.json").read_text())
        if methods is None and (outcome["status"] != "completed" or outcome["completed"] != len(expected)):
            raise ValueError("Incomplete dataset")
        summaries = set()
        with (leaf / "trajectories.csv").open() as handle:
            for row in csv.DictReader(handle):
                key = row["trajectory"]
                if key in ignored:
                    continue
                if key in summaries or key not in expected:
                    raise ValueError("Duplicate or unexpected trajectory")
                summaries.add(key)
                if row["status"] != "completed" or int(row["recorded_states"]) != config[phase]["updates"] + 1 or not (leaf / row["trace_file"]).is_file():
                    raise ValueError("Incomplete trajectory")
        if summaries != set(expected):
            raise ValueError("Missing trajectories")
        saved = read_iterations(leaf / "iterations.csv", config[phase]["updates"], phase, methods)
        if set(saved) != set(expected.values()):
            raise ValueError("Missing or unexpected trajectory curves")
        curves.update(saved)
    if common is None or datasets != set(range(len(common["configuration"][phase]["repeat_indices"]))):
        raise ValueError("Missing datasets")
    settings = dict(common, status="completed", datasets=len(datasets),
                    final_iteration=common["configuration"][phase]["updates"], alpha_selection="manual")
    if methods is not None:
        config = settings["configuration"]
        settings["configuration"] = dict(config, evaluation=dict(config["evaluation"],
            methods=[method for method in config["evaluation"]["methods"] if method in methods]))
        settings["include_pgd_g"] = "pgd_g" in methods
    return dict(settings=settings, means=average_curves(curves))


def save_aggregate(result, directory):
    """Save means once, independently of where figures are rendered."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    settings, means = result["settings"], result["means"]
    with (directory / "mean_iterations.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "alpha", "initialization", "iteration", *METRICS])
        for (method, alpha, start), values in means.items():
            for t, metrics in enumerate(values):
                writer.writerow([method, alpha, start, t, *metrics[:3], "" if t == 0 else metrics[3]])
    if settings["phase"] == "calibration":
        with (directory / "final_mse_by_alpha.csv").open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["alpha", "initialization", "datasets", "final_iteration", "mean_final_amplitude_mse"])
            for (_, alpha, start), values in means.items():
                writer.writerow([alpha, start, settings["datasets"], settings["final_iteration"], values[-1, 0]])
    (directory / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")


def load_aggregate(directory):
    """Load precomputed means directly; no raw-result loading or further averaging."""
    directory = Path(directory)
    settings = json.loads((directory / "settings.json").read_text())
    if settings["status"] != "completed":
        raise ValueError("Incomplete aggregate")
    phase, config = settings["phase"], settings["configuration"]
    curves = read_iterations(directory / "mean_iterations.csv", config[phase]["updates"])
    means = {(method, alpha, start): values for (_, method, alpha, start), values in curves.items()}
    # Earlier aggregates omitted this optional-method flag from their settings.
    if "include_pgd_g" not in settings:
        settings["include_pgd_g"] = any(method == "pgd_g" for method, _, _ in means)
    expected = {(method, alpha, start) for method, alpha in trajectory_pairs(settings)
                for start in config["initializations"]}
    if set(means) != expected:
        raise ValueError("Missing or unexpected aggregate series")
    return dict(settings=settings, means=means)


def aggregate_arrays(config, root, run_id, phase):
    """Keep the existing aggregation caller interface; plotting is separate."""
    directory = Path(root) / run_id / phase / config["regime"]
    if (directory / "aggregate").exists():
        raise FileExistsError("Preserving existing aggregate")
    result = load_datasets(directory, phase)
    if result["settings"]["configuration"] != config:
        raise ValueError("Configuration does not match saved results")
    save_aggregate(result, directory / "aggregate")
    return result["means"]


def load_results(root):
    """Small historical pilot reader, returning the same means used by Ginsburg plots."""
    results = {}
    for regime in ("tall", "fat"):
        directory = Path(root) / regime
        settings = json.loads((directory / "settings.json").read_text())
        config = settings["configuration"]
        curves = read_iterations(directory / "iterations.csv", config["evaluation"]["updates"], "evaluation")
        expected = {(repeat, method, settings["selected_alpha"] if method in ("pgd", "pgd_g") else None, start)
                    for repeat in config["evaluation"]["repeat_indices"]
                    for method in config["evaluation"]["methods"] for start in config["initializations"]}
        if set(curves) != expected:
            raise ValueError("Missing or unexpected historical evaluation curves")
        settings = dict(settings, phase="evaluation", datasets=len(config["evaluation"]["repeat_indices"]))
        results[regime] = dict(settings=settings, means=average_curves(curves))
    return results


def add_legends(fig, means):
    starts = list(dict.fromkeys(start for group in means for _, _, start in group))
    methods = list(dict.fromkeys(method for group in means for method, _, _ in group))
    colors = [Line2D([], [], color=COLORS[start], label=start.capitalize()) for start in starts]
    styles = [Line2D([], [], color="#333333", linestyle=STYLES[method], label=METHOD_LABELS[method]) for method in methods]
    fig.legend(handles=colors, title="Initialization", ncol=len(starts), frameon=False,
               loc="lower left", bbox_to_anchor=(.06, .04))
    fig.legend(handles=styles, title="Method", frameon=False,
               loc="lower left", bbox_to_anchor=(.62, .025))


def label_alpha_ticks(ax, alphas):
    ticks = [alphas[0], *(tick for tick in ax.get_xticks() if alphas[0] < tick < alphas[-1]), alphas[-1]]
    ax.set_xticks(ticks, labels=[f"{tick:g}" for tick in ticks])
    ax.tick_params(axis="x", which="minor", labelbottom=False)


def plot_calibration_means(results):
    """Final PGD MSE averaged over starts, with tall and fat side by side."""
    regimes = [regime for regime in ("tall", "fat") if regime in results]
    fig, axes = plt.subplots(1, len(regimes), figsize=(7 * len(regimes), 5),
                             squeeze=False, sharey=True, layout="constrained")
    for ax, regime in zip(axes[0], regimes):
        settings, means = results[regime]["settings"], results[regime]["means"]
        config = settings["configuration"]
        alphas, starts = config["calibration"]["alpha_candidates"], config["initializations"]
        final_mse = [np.mean([means[("pgd", alpha, start)][-1, 0] for start in starts])
                     for alpha in alphas]
        ax.plot(alphas, final_mse, color="#0072B2", marker="o")
        ax.set(xscale="log", yscale="log", xlabel="Ordinary PGD alpha",
               title=f"{regime.capitalize()} — {settings['datasets']} datasets × {len(starts)} starts; "
                     f"update {config['calibration']['updates']}")
        label_alpha_ticks(ax, alphas)
    axes[0, 0].set_ylabel("Mean final amplitude MSE")
    return fig


def plot_calibration(result):
    """Final MSE by start and averaged over starts, plus iteration diagnostics."""
    settings, means = result["settings"], result["means"]
    config = settings["configuration"]
    alphas = config["calibration"]["alpha_candidates"]
    starts = config["initializations"]
    title = f"{config['regime'].capitalize()} — {settings['datasets']} datasets"
    fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
    for start in starts:
        ax.plot(alphas, [means[("pgd", alpha, start)][-1, 0] for alpha in alphas],
                color=COLORS[start], marker="o", label=start.capitalize())
    ax.set(xscale="log", yscale="log", xlabel="Ordinary PGD alpha", ylabel="Mean final amplitude MSE",
           title=title + f"; update {config['calibration']['updates']}")
    ax.legend(frameon=False)
    label_alpha_ticks(ax, alphas)
    figures = {"final_mse_vs_alpha": fig,
               "final_mse_vs_alpha_mean": plot_calibration_means({config["regime"]: result})}
    columns = min(5, len(alphas))
    rows = (len(alphas) + columns - 1) // columns
    for column, metric in enumerate(METRICS):
        fig, axes = plt.subplots(rows, columns, figsize=(3.6 * columns, 3 * rows + .7), squeeze=False, sharex=True)
        for ax, alpha in zip(axes.flat, alphas):
            for start in starts:
                values = means[("pgd", alpha, start)][:, column]
                ax.plot(np.arange(len(values)), values, color=COLORS[start], label=start.capitalize())
            ax.set(title=f"Ordinary PGD alpha={alpha:.4g}", xlabel="Update", ylabel=LABELS[column])
            if metric in ("amplitude_mse", "pg_residual"):
                ax.set_yscale("log")
        for ax in list(axes.flat)[len(alphas):]:
            ax.set_visible(False)
        fig.suptitle(title)
        fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="lower center", ncol=len(starts), frameon=False)
        fig.tight_layout(rect=(0, .06 / rows, 1, .95))
        figures[f"iterations_{metric}"] = fig
    return figures


def plot_mean(results, *, average_starts=False, metric="amplitude_mse"):
    """Plot evaluation means by start, or one arithmetic-mean curve per method."""
    column = METRICS.index(metric)
    ylabel = "Mean likelihood loss" if metric == "loss" else LABELS[column]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 6), sharey=metric != "loss")
    fig.subplots_adjust(left=.075, right=.98, bottom=.14 if average_starts else .33, top=.82, wspace=.16)
    for ax, regime in zip(axes, ("tall", "fat")):
        result = results[regime]
        settings, means = result["settings"], result["means"]
        config = settings["configuration"]
        if average_starts:
            pairs = dict.fromkeys((method, alpha) for method, alpha, _ in means)
            for method, alpha in pairs:
                values = np.mean([means[(method, alpha, start)][:, column]
                                  for start in config["initializations"]], axis=0)
                line, = ax.plot(np.arange(len(values)), values, color=METHOD_COLORS[method],
                                linestyle=STYLES[method], label=METHOD_LABELS[method])
                line.set_gid(f"{regime}|{method}|mean|{metric}")
            ax.legend(frameon=False)
        else:
            for (method, alpha, start), values in means.items():
                line, = ax.plot(np.arange(len(values)), values[:, column], color=COLORS[start], linestyle=STYLES[method])
                line.set_gid(f"{regime}|{method}|{start}|{metric}")
        title = f"{regime.capitalize()} — {settings['datasets']} datasets"
        if average_starts:
            title += f" × {len(config['initializations'])} starts"
        ax.set(xlabel="Update", yscale="log" if metric in ("amplitude_mse", "pg_residual") else "linear",
               xlim=(0, config["evaluation"]["updates"]),
               title=title + f"\nn={config['n']}, m={config['m']}")
        ax.grid(axis="y", which="major", color="#dddddd", linewidth=.6)
        ax.spines[["top", "right"]].set_visible(False)
    if metric == "amplitude_mse":
        ticks = axes[0].get_yticks()
        axes[0].yaxis.set_major_locator(FixedLocator(
            ticks[~np.isclose(ticks, 0.1, rtol=1e-12, atol=0)]))
    axes[0].set_ylabel(ylabel)
    if metric == "loss":
        axes[1].set_ylabel(ylabel)
    if not average_starts:
        add_legends(fig, [result["means"] for result in results.values()])
    return fig


def save_array_figure(fig, output, name):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for extension in ("png", "pdf"):
        fig.savefig(output / f"{name}.{extension}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def aggregate_statistical(config, root, run_id):
    """Mean MSE and standard error across repeats, separately for every start."""
    axis, values = statistical_grid(config)
    grouped = {(value, name): [] for value in values for name in config["initializations"]}
    base = statistical_directory(config, root, run_id)
    expected = len(grouped)
    expected_config = statistical_config({key: value for key, value in config.items()
                                          if key != "plot_repeat_indices"})
    for repeat in plotting_repeats(config):
        leaf = base / f"repeat_{repeat:03d}"
        settings = json.loads((leaf / "settings.json").read_text())
        differences = [key for key, value in {"repeat": repeat, "run_id": run_id}.items()
                       if settings[key] != value]
        saved_config = settings["configuration"]
        differences += [f"configuration.{key}" for key in sorted(expected_config.keys() | saved_config.keys())
                        if expected_config.get(key) != saved_config.get(key)]
        if differences:
            raise ValueError(f"Mixed experiment settings in {leaf}: {', '.join(differences)}")
        outcome = json.loads((leaf / "outcome.json").read_text())
        if outcome["status"] != "completed" or outcome["completed"] != expected:
            raise ValueError(f"Incomplete repeat: {repeat}")
        with (leaf / "summary.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        seen = set()
        for row in rows:
            value = float(row[axis]) if axis == "sigma_z2" else int(row[axis])
            key = value, row["initialization"]
            if key not in grouped or key in seen or int(row["repeat"]) != repeat:
                raise ValueError("Unexpected or duplicate summary row")
            seen.add(key)
            grouped[key].append(row)
        if seen != set(grouped):
            raise ValueError(f"Missing sweep points in repeat {repeat}")

    means = []
    for (value, name), rows in grouped.items():
        values = np.array([float(row["amplitude_mse"]) for row in rows])
        means.append(dict(**{axis: value}, initialization=name, repeats=len(rows),
                          mean_amplitude_mse=float(values.mean()),
                          se_amplitude_mse=float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else 0.0,
                          mean_updates=float(np.mean([int(row["updates"]) for row in rows])),
                          cap_count=sum(row["stop_reason"] == "max_updates" for row in rows),
                          max_pg_residual=max(float(row["pg_residual"]) for row in rows)))
    return means


def plotting_repeats(config):
    return config.get("plot_repeat_indices", list(range(
        config["repeat_start"], config["repeat_start"] + config["repeats"])))


def completed_repeats(config, root, run_id):
    """Snapshot complete repeats in the requested range; never include partials."""
    base = statistical_directory(config, root, run_id)
    expected = len(statistical_grid(config)[1]) * len(config["initializations"])
    selected = []
    for repeat in plotting_repeats(config):
        leaf = base / f"repeat_{repeat:03d}"
        path = leaf / "outcome.json"
        if not path.is_file():
            continue
        outcome = json.loads(path.read_text())
        if (outcome.get("status") == "completed" and outcome.get("completed") == expected
                and outcome.get("expected") == expected and (leaf / "summary.csv").is_file()):
            selected.append(repeat)
    if not selected:
        raise ValueError(f"No completed repeats in {base}")
    return selected


def plot_statistical(config, root, run_id, output=None, *, ax=None):
    means = aggregate_statistical(config, root, run_id)
    axis, values = statistical_grid(config)
    default = statistical_directory(config, root, run_id) / "figures" / f"repeats_{config['repeats']:03d}"
    output = Path(output) if output else default
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "mean_mse.csv", means)
    if "plot_repeat_indices" in config:
        (output / "included_repeats.json").write_text(json.dumps(dict(
            preliminary=True, run_id=run_id, regime=config["regime"],
            sensing_mode=config["sensing_mode"], repeat_indices=plotting_repeats(config),
            repeats=config["repeats"],
        ), indent=2) + "\n")
    averaged = []
    for value in values:
        errors = [row["mean_amplitude_mse"] for row in means if row[axis] == value]
        averaged.append(dict(**{axis: value}, mean_amplitude_mse=float(np.mean(errors))))
    write_csv(output / "mean_mse_over_starts.csv", averaged)
    standalone = ax is None
    if standalone:
        fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.loglog(values, [row["mean_amplitude_mse"] for row in averaged],
              color=METHOD_COLORS[config["paper_method"]], marker="o", markersize=3.5,
              label=f"Mean over {len(config['initializations'])} initializations")
    dimensions = [rf"n={config['n']}"]
    dimensions += [f"{name}={config[name]}" for name in ("m", "L", "k") if name != axis]
    if axis != "sigma_z2":
        dimensions.append(rf"\sigma_z^2={config['sigma_z2']:g}")
    title = METHOD_LABELS[config['paper_method']]
    if "plot_repeat_indices" in config:
        title = "Preliminary · " + title
    if axis == "L":
        title = f"{config['regime'].capitalize()} · " + title
    labels = {"L": "Number of looks L", "m": "Number of measurements m",
              "k": "Number of blocks k", "sigma_z2": r"Noise variance $\sigma_z^2$"}
    ax.set(xlabel=labels[axis],
           ylabel="Mean amplitude MSE",
           title=f"{title} · {config['sensing_mode']} A\n"
                 "$" + r",\ ".join(dimensions) + f"$; {config['repeats']} repeats")
    if axis == "m":
        ax.axvline(config["n"], color="gray", linestyle=":", linewidth=1, label="$m=n$")
    if axis != "L":
        ax.xaxis.set_major_locator(LogLocator(subs=(1,) if axis == "sigma_z2" else (1, 2, 5)))
        ax.xaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
        ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, which="both", alpha=.2)
    ax.legend(frameon=False)
    if standalone:
        fig.tight_layout()
        save_array_figure(fig, output, f"mse_by_{axis}")
    return output


def plot_statistical_panels(configs, root, run_id, output=None):
    config = configs[0]
    default = (Path(root) / run_id / "statistical" / "figures" / config["sensing_mode"]
               / f"repeats_{config['repeats']:03d}")
    output = Path(output) if output else default
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5), sharey=True)
    for ax, config in zip(axes, configs):
        plot_statistical(config, root, run_id, output / config["regime"], ax=ax)
    fig.tight_layout()
    save_array_figure(fig, output, f"mse_by_{statistical_grid(config)[0]}")
    return output


def statistical_iteration_means(config, root, run_id, values=None):
    """Average a fixed population; carry early-stopped traces forward explicitly."""
    aggregate_statistical(config, root, run_id)
    axis, grid = statistical_grid(config)
    selected = grid if values is None else values
    if not selected or not set(selected) <= set(grid):
        raise ValueError(f"Select {axis} values from the saved experiment grid")
    selected = [grid[grid.index(value)] for value in selected]
    metrics = ("amplitude_mse", "loss", "pg_residual")
    states = config["max_updates"] + 1
    total = config["repeats"] * len(config["initializations"])
    base = statistical_directory(config, root, run_id)
    means = {}
    for value in selected:
        sums = np.zeros((len(metrics), states))
        observed = np.zeros(states, dtype=int)
        capped = 0
        for repeat in plotting_repeats(config):
            for start in config["initializations"]:
                path = base / f"repeat_{repeat:03d}/trajectories" / statistical_trace_name(axis, value, start)
                with np.load(path) as trace:
                    curves = np.stack([trace[name] for name in metrics])
                    capped += str(trace["stop_reason"]) == "max_updates"
                length = curves.shape[1]
                if not 1 <= length <= states or not np.isfinite(curves).all():
                    raise ValueError(f"Invalid saved history: {path}")
                sums += np.pad(curves, ((0, 0), (0, states - length)), mode="edge")
                observed[:length] += 1
        means[value] = dict(zip(metrics, sums / total))
        means[value].update(observed_fraction=observed / total, cap_count=capped)
    return means


def plot_statistical_iterations(config, root, run_id, output=None, values=None):
    """Small multiples expose convergence separately at each sweep point."""
    axis, _ = statistical_grid(config)
    means = statistical_iteration_means(config, root, run_id, values)
    default = statistical_directory(config, root, run_id) / "figures" / f"repeats_{config['repeats']:03d}"
    output = Path(output) if output else default
    output.mkdir(parents=True, exist_ok=True)
    metrics = ("amplitude_mse", "loss", "pg_residual")
    rows = [dict(**{axis: value}, iteration=t,
                 **{name: float(curves[name][t]) for name in metrics},
                 observed_fraction=float(curves["observed_fraction"][t]))
            for value, curves in means.items() for t in range(config["max_updates"] + 1)]
    write_csv(output / "mean_iteration_metrics.csv", rows)
    columns = min(5, len(means))
    rows = (len(means) + columns - 1) // columns
    iterations = np.arange(config["max_updates"] + 1)
    total = config["repeats"] * len(config["initializations"])
    for metric, label in zip(metrics, ("Mean amplitude MSE", "Mean likelihood loss", "Mean PG residual")):
        fig, axes = plt.subplots(rows, columns, figsize=(3.4 * columns, 2.6 * rows + .8),
                                 squeeze=False, sharex=True)
        for ax, (value, curves) in zip(axes.flat, means.items()):
            observed = np.count_nonzero(curves["observed_fraction"] == 1)
            ax.plot(iterations[:observed], curves[metric][:observed], color="#0072B2")
            if observed < len(iterations):
                ax.plot(iterations[observed - 1:], curves[metric][observed - 1:],
                        color="#0072B2", linestyle="--")
            ax.set(title=f"{axis}={value:g}; cap: {curves['cap_count']}/{total}",
                   xlabel="Update", ylabel=label)
            if metric != "loss":
                ax.set_yscale("log")
            ax.grid(True, alpha=.2)
        for ax in list(axes.flat)[len(means):]:
            ax.set_visible(False)
        prefix = "Preliminary · " if "plot_repeat_indices" in config else ""
        fig.suptitle(f"{prefix}{METHOD_LABELS[config['paper_method']]} · {config['sensing_mode']} A · "
                     f"{config['repeats']} repeats × {len(config['initializations'])} starts\n"
                     "Dashed: some early-stopped traces held at their final value")
        fig.tight_layout(rect=(0, 0, 1, .94))
        save_array_figure(fig, output, f"iterations_{metric}")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/ginsburg"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--run-id")
    parser.add_argument("--phase", choices=("calibration", "evaluation", "statistical"), default="evaluation")
    parser.add_argument("--regime", choices=("tall", "fat", "both"), default="both")
    parser.add_argument("--repeats", type=int, default=10, help="Statistical repeats to aggregate")
    parser.add_argument("--sensing-mode", choices=("fixed", "varying"), default="fixed")
    parser.add_argument("--iterations", action="store_true", help="Also plot saved statistical iteration histories")
    parser.add_argument("--sweep-values", type=float, nargs="+", help="Select sweep values for iteration plots")
    parser.add_argument("--historical", action="store_true")
    parser.add_argument("--completed-only", action="store_true",
                        help="Preliminary statistical plots using only completed repeats")
    args = parser.parse_args()
    if args.completed_only and args.phase != "statistical":
        parser.error("--completed-only requires --phase statistical")
    if args.phase == "statistical":
        if not args.run_id or args.historical:
            parser.error("Statistical plots require --run-id and saved experiment results")
        regimes = ("tall", "fat") if args.regime == "both" else (args.regime,)
        configs = []
        for regime in regimes:
            base = args.results / args.run_id / "statistical" / regime / args.sensing_mode
            settings = sorted(base.glob("repeat_*/settings.json"))
            if not settings:
                raise FileNotFoundError(f"No statistical results in {base}")
            config = json.loads(settings[0].read_text())["configuration"]
            config["repeats"] = args.repeats
            if args.completed_only:
                selected = completed_repeats(config, args.results, args.run_id)
                config["plot_repeat_indices"] = selected
                config["repeats"] = len(selected)
                print(f"{regime}/{args.sensing_mode}: using {len(selected)} completed repeats: {selected}")
            configs.append(config)
        if args.completed_only and args.output is None:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
            args.output = (args.results / args.run_id / "statistical" / "figures"
                           / "preliminary" / stamp / args.sensing_mode)
        sweep_axes = {statistical_grid(config)[0] for config in configs}
        if len(sweep_axes) != 1:
            raise ValueError("Cannot combine different sweep axes in one figure")
        if sweep_axes != {"L"} and len(configs) == 2:
            print(plot_statistical_panels(configs, args.results, args.run_id, args.output))
        else:
            for config in configs:
                output = args.output / config["regime"] if args.output else None
                print(plot_statistical(config, args.results, args.run_id, output))
        if args.iterations:
            for config in configs:
                output = args.output / config["regime"] if args.output else None
                print(plot_statistical_iterations(config, args.results, args.run_id,
                                                  output, args.sweep_values))
        return
    if args.historical:
        if args.phase != "evaluation" or args.regime != "both":
            parser.error("Historical reading supports the two-panel evaluation figure")
        results = load_results(args.results)
        output = args.output or args.results / "figures"
    else:
        if not args.run_id or Path(args.run_id).name != args.run_id or args.run_id in (".", ".."):
            parser.error("Supply a simple --run-id")
        if args.phase == "evaluation" and args.regime != "both":
            parser.error("Evaluation plots require both tall and fat results")
        directory = args.results / args.run_id / args.phase
        output = args.output or directory / "figures"
        results = {}
        for regime in (("tall", "fat") if args.regime == "both" else (args.regime,)):
            aggregate = directory / regime / "aggregate"
            if not aggregate.exists():
                result = load_datasets(directory / regime, args.phase)
                save_aggregate(result, aggregate)
            else:
                result = load_aggregate(aggregate)
            results[regime] = result
    if args.phase == "calibration":
        for regime, result in results.items():
            for name, fig in plot_calibration(result).items():
                save_array_figure(fig, output, f"{regime}_{name}")
        if len(results) == 2:
            save_array_figure(plot_calibration_means(results), output, "final_mse_vs_alpha_mean")
    else:
        save_array_figure(plot_mean(results), output, "optimization_mean")
        save_array_figure(plot_mean(results, average_starts=True), output, "optimization_mean_over_starts")
        save_array_figure(plot_mean(results, average_starts=True, metric="loss"), output, "likelihood_mean_over_starts")
    print(f"Saved figures to {output}")


if __name__ == "__main__":
    main()
