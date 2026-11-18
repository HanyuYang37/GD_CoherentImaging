"""Export compact publication data and plot the four requested figure layouts."""

import argparse
import csv
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import string
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
from matplotlib import colors as mcolors
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from sim.experiments import statistical_grid, write_csv
from sim.plot_results import (aggregate_statistical, load_aggregate, load_datasets,
                              plotting_repeats, statistical_iteration_means)


REGIMES = ("tall", "fat")
MATRICES = ("gaussian", "rademacher", "sors")
AXES = ("sigma_z2", "L", "k", "m")


def checked_series(series):
    x, y = np.asarray(series["x"]), np.asarray(series["y"])
    if (x.ndim != 1 or y.shape != x.shape or not len(x)
            or not np.isfinite(x).all() or not np.isfinite(y).all()
            or np.any(np.diff(x) <= 0) or np.any(y <= 0)):
        raise ValueError(f"Invalid publication series: {series.get('source')}")
    return series


def verify_ensemble(config, expected):
    if config.get("ensemble", "gaussian") != expected:
        raise ValueError(f"Expected {expected}, got {config.get('ensemble', 'gaussian')}")


def export_sweep(root, run_id, matrix, ensemble, axis, regime, repeats, iterations):
    base = root/run_id/"statistical"/regime/"varying"
    settings_path = base/"repeat_000/settings.json"
    config = json.loads(settings_path.read_text())["configuration"]
    verify_ensemble(config, ensemble)
    if config["max_updates"] != 100:
        raise ValueError(f"Expected the approved 100-update base sweep: {base}")
    if config["regime"] != regime or config["sensing_mode"] != "varying":
        raise ValueError(f"Wrong regime or sensing mode: {base}")
    config = dict(config, repeats=repeats)
    if config["repeat_start"] != 0 or "plot_repeat_indices" in config:
        raise ValueError(f"Expected full repeat population starting at zero: {base}")
    saved_axis, grid = statistical_grid(config)
    if saved_axis != axis:
        raise ValueError(f"Expected {axis} sweep: {base}")
    # This validates every repeat's settings, completion and full summary grid.
    means = aggregate_statistical(config, root, run_id)
    y = [float(np.mean([r["mean_amplitude_mse"] for r in means if r[axis] == v]))
         for v in grid]
    series = checked_series(dict(kind="sweep", matrix=matrix, axis=axis,
        regime=regime, method=config["paper_method"], x=grid, y=y,
        config=config, datasets=repeats, starts=len(config["initializations"]),
        repeat_indices=plotting_repeats(config), source=str(base),
        source_settings_sha256=hashlib.sha256(settings_path.read_bytes()).hexdigest()))
    diagnostics = []
    if iterations:
        curves = statistical_iteration_means(config, root, run_id)
        for i, (value, metrics) in enumerate(curves.items()):
            if not np.isclose(metrics["amplitude_mse"][-1], y[i], rtol=1e-10, atol=1e-14):
                raise ValueError(f"Iteration/terminal mean mismatch: {base}, {value}")
            diagnostics.append(dict(matrix=matrix, axis=axis, regime=regime,
                method=config["paper_method"], value=value,
                x=list(range(len(metrics["amplitude_mse"]))),
                y=metrics["amplitude_mse"].tolist(),
                observed_fraction=metrics["observed_fraction"].tolist(), source=str(base)))
    return series, diagnostics


def optimization_result(root, run_id, regime, datasets, methods=None):
    base = root/run_id/"evaluation"/regime
    if (base/"aggregate").is_dir():
        return load_aggregate(base/"aggregate"), None
    leaves = sorted(base.glob("dataset_*"))
    if len(leaves) != datasets:
        return None, f"{base} has {len(leaves)}/{datasets} dataset directories"
    for leaf in leaves:
        outcome = leaf/"outcome.json"
        if not outcome.is_file() or (methods is None
                and json.loads(outcome.read_text()).get("status") != "completed"):
            return None, f"incomplete {leaf}"
    return load_datasets(base, "evaluation", methods=methods), None


def export_optimization(root, run_id, matrix, ensemble, datasets, pgd_overrides=None):
    series = []
    for regime in REGIMES:
        method = "alg1" if regime == "tall" else "alg2"
        retained = [method] if regime in (pgd_overrides or {}) else None
        result, missing = optimization_result(root, run_id, regime, datasets, methods=retained)
        if missing:
            return [], f"{matrix} optimization: {missing}"
        settings, means = result["settings"], result["means"]
        config = settings["configuration"]
        verify_ensemble(config, ensemble)
        if settings["datasets"] != datasets or config["evaluation"]["updates"] != 100:
            raise ValueError(f"Expected {datasets} datasets and 100 optimization updates: {run_id}/{regime}")
        for name in (method, "pgd"):
            source_run = (pgd_overrides or {}).get(regime, run_id) if name == "pgd" else run_id
            source = result
            if source_run != run_id:
                source, missing = optimization_result(root, source_run, regime, datasets)
                if missing:
                    return [], f"{matrix} PGD override: {missing}"
                other = source["settings"]["configuration"]
                verify_ensemble(other, ensemble)
                # Only the PGD step, calibration grid/reference, and evaluated methods may differ.
                keys = ("regime", "dtype", "n", "m", "L", "k", "sigma_z2", "seed",
                        "x_min", "x_max", "initializations", "nonconstant_initialization")
                if (any(config.get(k) != other.get(k) for k in keys)
                        or config.get("sensing_mode", "varying") != other.get("sensing_mode", "varying")
                        or source["settings"]["datasets"] != datasets
                        or any(config["evaluation"][k] != other["evaluation"][k]
                               for k in ("updates", "repeat_indices"))):
                    raise ValueError(f"PGD override must use the same evaluation data and updates: {source_run}")
            settings, means = source["settings"], source["means"]
            source_config = settings["configuration"]
            alpha = settings["selected_alpha"] if name == "pgd" else None
            values = np.mean([means[name, alpha, start][:, 0]
                              for start in source_config["initializations"]], axis=0)
            series.append(checked_series(dict(kind="optimization", matrix=matrix,
                regime=regime, method=name, x=list(range(len(values))), y=values.tolist(),
                config=source_config, datasets=datasets, starts=len(source_config["initializations"]),
                selected_alpha=alpha, calibration_run=settings.get("calibration_run"),
                source=str(root/source_run/"evaluation"/regime))))
    return series, None


def write_export(bundle, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as handle:
        json.dump(bundle, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"Saved {output}")


def export_optimization_data(args):
    """Export Figure 1 alone, requiring all six completed evaluations."""
    bundle = dict(schema_version=1, created_at_utc=datetime.now(timezone.utc).isoformat(),
                  source_root=str(args.results.resolve()), sources={}, series=[],
                  notes=["100 evaluation datasets, all four starts, 100 updates."])
    for matrix in MATRICES:
        ensemble = "sors_dct_scaled_wor" if matrix == "sors" else matrix
        run_id = f"{args.run_prefix}_{matrix}_optimization"
        rows, missing = export_optimization(args.results, run_id, matrix, ensemble, 100)
        if missing:
            raise ValueError(missing)
        bundle["sources"][matrix] = dict(ensemble=ensemble, optimization=run_id)
        bundle["series"].extend(rows)
        print(f"Exported {matrix} optimization", flush=True)
    write_export(bundle, args.output)


def plot_optimization_data(args):
    """Render the publication 2x3 Figure 1 without any sweep data."""
    bundle = json.loads(args.data.read_text())
    if bundle["schema_version"] != 1:
        raise ValueError("Unsupported publication data schema")
    series = [s for s in bundle["series"] if s["kind"] == "optimization"]
    if len(series) != 12:
        raise ValueError("Expected 12 optimization curves for the six Figure 1 panels")
    with plt.rc_context(STYLE):
        fig = plot_optimization(series, MATRICES)
        args.output.mkdir(parents=True, exist_ok=False)
        provenance = dict(bundle, series=series,
            optimization_export=str(args.data.resolve()),
            optimization_export_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest())
        (args.output/"plotted_data.json").write_text(json.dumps(provenance, indent=2)+"\n")
        save(fig, args.output, "figure1_optimization_2x3")
    print(f"Saved 2x3 Figure 1 to {args.output}")


def longrun_mse_summary(values):
    """Summarize the mean curve itself, including update zero in the minimum."""
    return {**{f"mse_{t}": float(values[t]) for t in (100, 200, 500, 1000, 2000)},
            "minimum_mse": float(np.min(values)), "minimum_update": int(np.argmin(values))}


def even_odd_diagnostics(states, truth):
    """Measure period-two behavior over the final 200 states, in s and amplitude units."""
    tail = states[-200:]
    one_step = np.sqrt(np.mean(np.diff(tail, axis=0)**2, axis=1))
    two_step = np.sqrt(np.mean((tail[2:] - tail[:-2])**2, axis=1))
    amplitudes = np.sqrt(tail)
    # With a 2,000-update history these are updates 1801/1802, ..., 1999/2000.
    gaps = np.sqrt(np.mean((amplitudes[1::2] - amplitudes[::2])**2, axis=1))
    mse = np.mean((amplitudes - truth)**2, axis=1)
    return dict(oscillating=bool(one_step.mean() > 1e-4 and two_step.max() < 1e-7),
                mean_one_step_rms_s=float(one_step.mean()),
                max_two_step_rms_s=float(two_step.max()),
                mean_even_odd_rms_amplitude=float(gaps.mean()),
                mean_absolute_even_odd_mse_gap=float(np.abs(mse[1::2] - mse[::2]).mean()))


def plot_longrun_curves(series, metric):
    """Log-update overview plus the complete original 0--100 window, without smoothing."""
    fig, axes = plt.subplots(2, 3, figsize=(12.6, 6.5), layout="constrained")
    for col, matrix in enumerate(MATRICES):
        rows = [s for s in series if s["matrix"] == matrix]
        for row in range(2):
            ax = axes[row, col]
            for s in rows:
                x, y = np.asarray(s["x"]), np.asarray(s[metric])
                if row == 0 and s["method"] == "alg2":
                    ax.plot(x[1:], y[1:], color=COLORS["tall"], linewidth=.5, alpha=.25)
                    for parity, label, style in ((0, "even", "-"), (1, "odd", ":")):
                        indices = x[(x > 0) & (x % 2 == parity)]
                        ax.plot(indices, y[indices], color=COLORS["tall"], linestyle=style,
                                linewidth=1.4, label=f"Algorithm 2 ({label})")
                else:
                    chosen = (x > 0) if row == 0 else (x <= 100)
                    alg2 = s["method"] == "alg2"
                    ax.plot(x[chosen], y[chosen], color=COLORS["tall" if alg2 else "fat"],
                            linestyle="-" if alg2 else "--", linewidth=1.5,
                            label="Algorithm 2" if alg2 else "Ordinary PGD")
            if row == 0:
                ax.set_xscale("log")
                ax.set_xlim(1, 2000)
                ax.set_xticks([1, 10, 100, 500, 2000], ["1", "10", "100", "500", "2000"])
                ax.axvline(100, color="0.4", linestyle="--", linewidth=.8)
                ax.set_title(NAMES[matrix])
            else:
                ax.set_xlim(0, 100)
                ax.set_title("First 100 updates", fontsize=10)
            if metric == "amplitude_mse":
                ax.set_yscale("log")
            ax.set_xlabel("Update (log scale)" if row == 0 else "Update")
            ax.spines[["top", "right"]].set_visible(False)
            ax.legend(frameon=False, fontsize=8)
            if col == 0:
                ax.set_ylabel("Mean normalized amplitude MSE" if metric == "amplitude_mse"
                              else "Mean negative log-likelihood")
    fig.suptitle("Fat regime · 100 evaluation datasets × four initializations", fontsize=12)
    return fig


def plot_fat_longrun(args):
    """Report the extended Figure 1 using the existing evaluation files and averaging."""
    series, summaries, oscillations, oscillation_summary, sources = [], [], [], [], {}
    for matrix in MATRICES:
        run_id = f"{args.run_prefix}_{matrix}_optimization_longrun"
        base = args.results / run_id / "evaluation" / "fat"
        result = load_datasets(base, "evaluation")
        settings, means = result["settings"], result["means"]
        config = settings["configuration"]
        verify_ensemble(config, "sors_dct_scaled_wor" if matrix == "sors" else matrix)
        if (settings["datasets"] != 100 or config["evaluation"]["updates"] != 2000
                or len(config["initializations"]) != 4 or config["evaluation"]["methods"] != ["alg2", "pgd"]):
            raise ValueError(f"Expected 100 datasets, four starts, both methods and 2000 updates: {base}")
        sources[matrix] = dict(path=str(base), settings=settings)
        for method in ("alg2", "pgd"):
            alpha = settings["selected_alpha"] if method == "pgd" else None
            start_means = {start: means[method, alpha, start] for start in config["initializations"]}
            mean = np.mean(list(start_means.values()), axis=0)
            series.append(dict(matrix=matrix, method=method, selected_alpha=alpha,
                               x=list(range(2001)), amplitude_mse=mean[:, 0].tolist(),
                               loss=mean[:, 1].tolist()))
            for start, values in {"all": mean, **start_means}.items():
                summaries.append(dict(matrix=matrix, method=method, initialization=start,
                                      **longrun_mse_summary(values[:, 0])))

        for leaf in sorted(base.glob("dataset_*")):
            saved = json.loads((leaf / "settings.json").read_text())
            with (leaf / "trajectories.csv").open() as handle:
                trajectories = [row for row in csv.DictReader(handle) if row["method"] == "alg2"]
            with np.load(leaf / trajectories[0]["dataset_file"]) as data:
                truth = data["x_star"]
            for row in trajectories:
                with np.load(leaf / row["trace_file"]) as trace:
                    diagnostics = even_odd_diagnostics(trace["s"], truth)
                oscillations.append(dict(matrix=matrix, dataset_index=saved["dataset_index"],
                    repeat=saved["repeat_index"], initialization=row["initialization"], **diagnostics))
        for start in ("all", *config["initializations"]):
            rows = [r for r in oscillations if r["matrix"] == matrix
                    and (start == "all" or r["initialization"] == start)]
            cycling = [r for r in rows if r["oscillating"]]
            gaps = [r["mean_even_odd_rms_amplitude"] for r in cycling]
            oscillation_summary.append(dict(matrix=matrix, initialization=start,
                trajectories=len(rows), oscillating=len(cycling), fraction=len(cycling)/len(rows),
                datasets_with_oscillations=len({r["dataset_index"] for r in cycling}),
                mean_amplitude_gap=float(np.mean(gaps)) if gaps else None,
                median_amplitude_gap=float(np.median(gaps)) if gaps else None,
                max_amplitude_gap=max(gaps) if gaps else None))
        print(f"Read {matrix}: 100 datasets, 800 trajectories", flush=True)

    notes = ["MSE = ||sqrt(s_t) - x_star||^2 / n, as in the original Figure 1; not divided by signal energy.",
             "Loss = (1/L) sum_l [logdet(Sigma_l) + y_l.T inv(Sigma_l) y_l], without 1/2 or additive constants.",
             "Curves average all 100 datasets and all four starts with equal weights; no trajectories are excluded.",
             "Minimum means the minimum of each averaged MSE curve over updates 0--2000 (first index on ties).",
             "Oscillation window: updates 1801--2000. Period-two criterion: mean one-step RMS(s) > 1e-4 and maximum two-step RMS(s) < 1e-7.",
             "Amplitude gap is mean RMS(sqrt(s_even)-sqrt(s_odd)) across the 100 adjacent odd/even pairs; summary magnitudes use oscillating trajectories only.",
             "Per-trajectory oscillation measurements include every Algorithm 2 run, even those outside the criterion.",
             "Overview x-axis is logarithmic from 1 to 2000; the second row shows all updates 0--100 on a linear axis.",
             "Original calibrated PGD stepsizes retained; no new calibration or early stopping."]
    args.output.mkdir(parents=True, exist_ok=False)
    write_export(dict(schema_version=1, sources=sources, series=series, notes=notes,
                      mse_summary=summaries, oscillation_summary=oscillation_summary),
                 args.output / "plotted_data.json")
    for name, rows in (("mse_summary", summaries), ("oscillation_summary", oscillation_summary),
                       ("oscillation_trajectories", oscillations)):
        write_csv(args.output / f"{name}.csv", rows)
    lines = notes + ["", "Mean MSE over all datasets and starts:",
                    "design       method       t=100      t=200      t=500     t=1000     t=2000       min    at update"]
    for row in summaries:
        if row["initialization"] == "all":
            values = " ".join(f"{row[f'mse_{t}']:10.6g}" for t in (100, 200, 500, 1000, 2000))
            lines.append(f"{row['matrix']:12} {row['method']:5} {values} {row['minimum_mse']:10.6g} {row['minimum_update']:6}")
    lines += ["", "Algorithm 2 oscillations (all starts; 400 trajectories per design):"]
    for row in oscillation_summary:
        if row["initialization"] == "all":
            lines.append(f"{row['matrix']}: {row['oscillating']}/{row['trajectories']} ({row['fraction']:.1%}); "
                         f"{row['datasets_with_oscillations']}/100 datasets; "
                         f"mean/median/max amplitude gap among oscillating trajectories = "
                         f"{row['mean_amplitude_gap']}, {row['median_amplitude_gap']}, {row['max_amplitude_gap']}")
    (args.output / "summary.txt").write_text("\n".join(lines) + "\n")
    with plt.rc_context(STYLE):
        for metric in ("amplitude_mse", "loss"):
            save(plot_longrun_curves(series, metric), args.output, f"fat_longrun_{metric}")
    print(f"Saved extended Figure 1 plots and reports to {args.output}")


def read_rademacher_zip(path):
    """Read and checksum the supplied zip; retain every terminal mean, without filtering."""
    series = []
    with ZipFile(path) as z:
        manifests = [n for n in z.namelist()
                     if n.endswith("/PACKAGE_MANIFEST.json") and not n.startswith("__MACOSX/")]
        if len(manifests) != 1:
            raise ValueError("Expected one Rademacher package manifest")
        prefix = manifests[0].removesuffix("PACKAGE_MANIFEST.json")
        manifest = json.loads(z.read(manifests[0]))

        def read(name):
            content = z.read(prefix+name)
            spec = manifest["files"][name]
            if len(content) != spec["bytes"] or hashlib.sha256(content).hexdigest() != spec["sha256"]:
                raise ValueError(f"Checksum mismatch: {name}")
            return content.decode()

        for sweep, axis in (("noise", "sigma_z2"), ("looks", "L"),
                            ("complexity", "k"), ("measurements", "m")):
            settings = json.loads(read(f"data/{sweep}/settings.json"))["identity"]
            rows = list(csv.DictReader(io.StringIO(read(f"data/{sweep}/aggregate.csv"))))
            expected = {(regime, method, float(value))
                        for regime, grid in settings["values"].items()
                        for method in (("alg1", "alg2", "pgd") if axis == "m" else
                                       ("alg1" if regime == "tall" else "alg2", "pgd"))
                        for value in grid}
            seen = set()
            for row in rows:
                key = row["regime"], row["method"], float(row["value"])
                if key not in expected or key in seen:
                    raise ValueError(f"Unexpected or duplicate Rademacher row: {key}")
                seen.add(key)
                if (int(row["datasets"]), int(row["starts"]), int(row["trajectories"])) != (100, 4, 400):
                    raise ValueError(f"Unexpected Rademacher population: {key}")
            if seen != expected:
                raise ValueError(f"Incomplete Rademacher {sweep} grid")
            for regime, method in (("tall", "alg1"), ("fat", "alg2")):
                group = "measurements" if axis == "m" else regime
                config = next(c for c in settings["configurations"] if c["regime"] == group)
                if config["sensing_distribution"] != "rademacher":
                    raise ValueError("Wrong sensing distribution in Rademacher zip")
                selected = sorted((r for r in rows if r["regime"] == group and r["method"] == method),
                                  key=lambda r: float(r["value"]))
                series.append(checked_series(dict(kind="sweep", matrix="rademacher",
                    axis=axis, regime=regime, method=method, config=config,
                    x=[float(r["value"]) for r in selected],
                    y=[float(r["mean_terminal_mse"]) for r in selected],
                    datasets=100, starts=4, source=f"{path}!{prefix}data/{sweep}/aggregate.csv")))
    return series



def export_data(args):
    sources = json.loads(args.sources.read_text())
    bundle = dict(schema_version=1, created_at_utc=datetime.now(timezone.utc).isoformat(),
                  source_root=str(args.results.resolve()), sources=sources,
                  series=[], iterations=[], missing=[],
                  notes=["Base statistical runs only: 100 repeats, cap 100 updates.",
                         "All initializations and all terminal outcomes are included.",
                         "Early-stopped diagnostic histories are held at their final value."])
    for matrix, source in sources.items():
        for axis, run_id in source["sweeps"].items():
            for regime in REGIMES:
                row, diagnostics = export_sweep(args.results, run_id, matrix, source["ensemble"],
                                               axis, regime, 100, args.iterations)
                bundle["series"].append(row)
                bundle["iterations"].extend(diagnostics)
                print(f"Exported {matrix} {axis} {regime}", flush=True)
        rows, missing = export_optimization(args.results, source["optimization"], matrix,
                                            source["ensemble"], 100,
                                            source.get("optimization_pgd_overrides"))
        bundle["series"].extend(rows)
        if missing:
            bundle["missing"].append(missing)
            print(missing, flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    # Refuse accidental replacement of a prior export; running experiments are never written.
    with args.output.open("x") as handle:
        json.dump(bundle, handle, indent=2, allow_nan=False)
        handle.write("\n")
    print(f"Saved {args.output}")


COLORS = {"tall": "#0072B2", "fat": "#D55E00"}
NAMES = {"gaussian": "Gaussian", "sors": "Scaled SORS-WOR", "rademacher": "Rademacher"}
TITLES = {"sigma_z2": "Noise", "L": "Looks", "k": "Signal complexity", "m": "Measurements"}
XLABELS = {"sigma_z2": r"Noise variance $\sigma_z^2$", "L": "Number of looks L",
           "k": "Number of blocks k", "m": "Number of measurements m"}
STYLE = {"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
         "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
         "legend.fontsize": 8, "pdf.fonttype": 42, "ps.fonttype": 42,
         "axes.spines.top": False, "axes.spines.right": False}


def style_axis(ax):
    ax.set_yscale("log")
    ax.grid(axis="y", which="major", color="#dddddd", linewidth=.5)
    ax.set_axisbelow(True)


def select(series, kind, matrix, **filters):
    return [s for s in series if s["kind"] == kind and s["matrix"] == matrix
            and all(s.get(k) == v for k, v in filters.items())]


def unique_series(rows, **filters):
    found = [r for r in rows if all(r[k] == v for k, v in filters.items())]
    if len(found) != 1:
        raise ValueError(f"Expected one curve for {filters}; found {len(found)}")
    return checked_series(found[0])


def plot_optimization(series, matrices, regime=None):
    regimes = REGIMES if regime is None else (regime,)
    fig, axes = plt.subplots(len(regimes), len(matrices),
                             figsize=(3.9*len(matrices), 2.9*len(regimes)),
                             squeeze=False, sharey=True, layout="constrained")
    for row, regime in enumerate(regimes):
        for col, matrix in enumerate(matrices):
            rows = select(series, "optimization", matrix)
            ax = axes[row, col]
            method = "alg1" if regime == "tall" else "alg2"
            for name, color, linestyle, label in (
                    (method, COLORS["tall"], "-", f"Algorithm {1 if regime == 'tall' else 2}"),
                    ("pgd", COLORS["fat"], "--", "Ordinary PGD")):
                s = unique_series(rows, regime=regime, method=name)
                ax.plot(s["x"], s["y"], color=color, linestyle=linestyle, linewidth=1.6, label=label)
            c = s["config"]
            letter = string.ascii_lowercase[len(matrices)*row+col]
            ax.set(title=f"({letter}) {NAMES[matrix]} · {regime.capitalize()}\n"
                         f"n={c['n']}, m={c['m']}", xlabel="Update", xlim=(s["x"][0], s["x"][-1]))
            style_axis(ax)
            ax.grid(False, which="both")
            ax.legend(frameon=False)
            if col == 0:
                ax.set_ylabel("Mean amplitude MSE")
    if len(regimes) == 1:
        fig.suptitle(f"{regime.capitalize()} regime · Optimization", fontsize=12)
    return fig


def plot_measurements(ax, s):
    x, y = np.asarray(s["x"]), np.asarray(s["y"])
    n = s["config"]["n"]
    if n not in x:
        raise ValueError("The m sweep must include m=n; no interpolated boundary values are used")
    color = COLORS[s["regime"]]
    light = tuple(.5 + .5*v for v in mcolors.to_rgb(color))
    # Both line segments meet at the observed m=n value. Its marker belongs to tall.
    for low in (True, False):
        mask = x <= n if low else x >= n
        intended = (s["method"] == "alg2") if low else (s["method"] == "alg1")
        ax.plot(x[mask], y[mask], color=color if intended else light,
                linestyle="-" if intended else "--", linewidth=1.5)
    desired = x >= n if s["method"] == "alg1" else x < n
    for intended in (False, True):
        mask = desired if intended else ~desired
        ax.plot(x[mask], y[mask], linestyle="none", marker="o" if s["method"] == "alg1" else "s",
                markersize=3, color=color if intended else light)


def plot_sweep_panel(ax, series, matrix, axis, letter):
    rows = select(series, "sweep", matrix, axis=axis)
    for regime in REGIMES:
        s = unique_series(rows, regime=regime)
        if axis == "m":
            plot_measurements(ax, s)
        else:
            ax.plot(s["x"], s["y"], color=COLORS[regime], linewidth=1.5,
                    marker="o" if regime == "tall" else "s", markersize=3,
                    label=f"{regime.capitalize()} · Algorithm {1 if regime == 'tall' else 2}")
    c = s["config"]
    context = f"n={c['n']}"
    if axis != "sigma_z2":
        context += rf", $\sigma_z^2={c['sigma_z2']:g}$"
    ax.set(xscale="log", xlabel=XLABELS[axis],
           title=f"({letter}) {NAMES[matrix]} · {TITLES[axis]}\n{context}")
    style_axis(ax)
    if axis == "m":
        ax.axvline(c["n"], color="#777777", linestyle=":", linewidth=.8)
        ax.text(c["n"], .02, " m=n", transform=ax.get_xaxis_transform(),
                va="bottom", ha="left", fontsize=8, color="#555555")
        ax.legend(handles=[
            Line2D([], [], color=COLORS["tall"], marker="o", markersize=3, label="Algorithm 1"),
            Line2D([], [], color=COLORS["fat"], marker="s", markersize=3, label="Algorithm 2"),
            Line2D([], [], color="#444444", label="Intended regime"),
            Line2D([], [], color="#999999", linestyle="--", label="Outside intended regime")],
            frameon=False, fontsize=7)
    else:
        ax.legend(frameon=False, fontsize=7)


def plot_gaussian_sweeps(series):
    fig, axes = plt.subplots(2, 2, figsize=(7.8, 6.1), layout="constrained")
    for i, (ax, axis) in enumerate(zip(axes.flat, AXES)):
        plot_sweep_panel(ax, series, "gaussian", axis, string.ascii_lowercase[i])
        ax.set_ylabel("Mean amplitude MSE")
    return fig


def plot_other_sweeps(series):
    fig, axes = plt.subplots(2, 4, figsize=(14.4, 6.2), layout="constrained")
    for row, matrix in enumerate(("sors", "rademacher")):
        for col, axis in enumerate(AXES):
            plot_sweep_panel(axes[row, col], series, matrix, axis, string.ascii_lowercase[4*row+col])
            if col == 0:
                axes[row, col].set_ylabel("Mean amplitude MSE")
    return fig


def save(fig, output, name):
    for extension in ("pdf", "png"):
        fig.savefig(output/f"{name}.{extension}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def render_iterations(rows, output):
    """Separate inspection sheets; terminal carry-forward is disclosed in their title."""
    groups = sorted({(r["matrix"], r["axis"], r["regime"]) for r in rows})
    for matrix, axis, regime in groups:
        selected = sorted([r for r in rows if (r["matrix"], r["axis"], r["regime"]) ==
                           (matrix, axis, regime)], key=lambda r: r["value"])
        columns = min(5, len(selected))
        nrows = (len(selected)+columns-1)//columns
        fig, axes = plt.subplots(nrows, columns, figsize=(3*columns, 2.3*nrows+.5),
                                 squeeze=False, layout="constrained")
        for ax, s in zip(axes.flat, selected):
            ax.plot(s["x"], s["y"], color=COLORS[regime], linewidth=1.2)
            ax.set(title=f"{axis}={s['value']:g}", xlabel="Update", ylabel="Mean amplitude MSE")
            style_axis(ax)
        for ax in list(axes.flat)[len(selected):]:
            ax.set_visible(False)
        fig.suptitle(f"{NAMES[matrix]} · {regime.capitalize()} · {TITLES[axis]}\n"
                     "All trajectories included; early-stopped histories held at terminal value", fontsize=10)
        save(fig, output, f"inspection_{matrix}_{axis}_{regime}")



def plot_figures(args):
    bundle = json.loads(args.data.read_text())
    if bundle["schema_version"] != 1:
        raise ValueError("Unsupported publication data schema")
    series = bundle["series"] + read_rademacher_zip(args.rademacher_zip)
    # Preserve source data and provenance beside the figures, including the differing noise levels.
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output/"plotted_data.json").write_text(json.dumps(dict(bundle, series=series), indent=2)+"\n")
    with plt.rc_context(STYLE):
        save(plot_optimization(series, ["gaussian"]), args.output, "figure1_gaussian_optimization")
        save(plot_gaussian_sweeps(series), args.output, "figure2_gaussian_sweeps")
        if all(len(select(series, "optimization", matrix)) == 4 for matrix in ("sors", "rademacher")):
            save(plot_optimization(series, ["sors", "rademacher"]), args.output, "figure3_other_optimization")
        else:
            print("Figure 3 pending: complete SORS-WOR and Rademacher optimization evaluations are required.")
        save(plot_other_sweeps(series), args.output, "figure4_other_sweeps")
        render_iterations(bundle["iterations"], args.output)
    for missing in bundle["missing"]:
        print(missing)
    print("Rademacher sweep-iteration histories are absent from its zip; they cannot be reconstructed.")
    print(f"Saved publication figures to {args.output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    export = commands.add_parser("export", help="Export verified means from saved experiments")
    export.add_argument("--results", type=Path, default=Path("results/ginsburg"))
    export.add_argument("--sources", type=Path, default=Path("configs/publication_sources.json"))
    export.add_argument("--output", type=Path, default=Path("results/publication_data.json"))
    export.add_argument("--iterations", action="store_true", help="Also read saved statistical MSE histories")
    export.set_defaults(func=export_data)

    optimization_export = commands.add_parser("export-optimization", help="Export Figure 1 only")
    optimization_export.add_argument("--results", type=Path, default=Path("results/ginsburg"))
    optimization_export.add_argument("--run-prefix", required=True,
                                     help="Runs must be PREFIX_MATRIX_optimization")
    optimization_export.add_argument("--output", type=Path, required=True)
    optimization_export.set_defaults(func=export_optimization_data)

    optimization_plot = commands.add_parser("plot-optimization", help="Render only the 2x3 Figure 1")
    optimization_plot.add_argument("--data", type=Path, required=True)
    optimization_plot.add_argument("--output", type=Path, required=True)
    optimization_plot.set_defaults(func=plot_optimization_data)

    longrun = commands.add_parser("plot-fat-longrun", help="Plot and report the 2000-update fat extension")
    longrun.add_argument("--results", type=Path, default=Path("results/ginsburg"))
    longrun.add_argument("--run-prefix", required=True)
    longrun.add_argument("--output", type=Path, required=True)
    longrun.set_defaults(func=plot_fat_longrun)

    plot = commands.add_parser("plot", help="Render publication figures from an exported JSON and Rademacher zip")
    plot.add_argument("--data", type=Path, required=True)
    plot.add_argument("--rademacher-zip", type=Path, required=True)
    plot.add_argument("--output", type=Path, default=Path("figures/publication"))
    plot.set_defaults(func=plot_figures)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
