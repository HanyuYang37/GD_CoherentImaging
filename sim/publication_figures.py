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

from sim.experiments import statistical_grid
from sim.plot_results import (aggregate_statistical, load_aggregate, load_datasets,
                              plotting_repeats, statistical_iteration_means)


REGIMES = ("tall", "fat")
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


def plot_optimization(series, matrices):
    fig, axes = plt.subplots(len(matrices), 2, figsize=(7.8, 2.9*len(matrices)),
                             squeeze=False, sharey=True, layout="constrained")
    for row, matrix in enumerate(matrices):
        rows = select(series, "optimization", matrix)
        for col, regime in enumerate(REGIMES):
            ax = axes[row, col]
            method = "alg1" if regime == "tall" else "alg2"
            for name, color, linestyle, label in (
                    (method, COLORS["tall"], "-", f"Algorithm {1 if regime == 'tall' else 2}"),
                    ("pgd", COLORS["fat"], "--", "Ordinary PGD")):
                s = unique_series(rows, regime=regime, method=name)
                ax.plot(s["x"], s["y"], color=color, linestyle=linestyle, linewidth=1.6, label=label)
            c = s["config"]
            letter = string.ascii_lowercase[2*row+col]
            ax.set(title=f"({letter}) {NAMES[matrix]} · {regime.capitalize()}\n"
                         f"n={c['n']}, m={c['m']}", xlabel="Update", xlim=(s["x"][0], s["x"][-1]))
            style_axis(ax)
            ax.legend(frameon=False)
            if col == 0:
                ax.set_ylabel("Mean amplitude MSE")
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

    plot = commands.add_parser("plot", help="Render publication figures from an exported JSON and Rademacher zip")
    plot.add_argument("--data", type=Path, required=True)
    plot.add_argument("--rademacher-zip", type=Path, required=True)
    plot.add_argument("--output", type=Path, default=Path("figures/publication"))
    plot.set_defaults(func=plot_figures)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
