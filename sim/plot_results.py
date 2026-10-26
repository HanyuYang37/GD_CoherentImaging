"""Plot saved evaluation CSVs only; no data generation or optimization imports."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


COLORS = {"lower": "#0072B2", "upper": "#D55E00",
          "midpoint": "#009E73", "nonconstant": "#AA4499"}
STYLES = {"alg1": "-", "alg2": "-", "pgd": "--", "pgd_g": ":"}
METRICS = ("amplitude_mse", "loss", "pg_residual", "rms_change")
ZERO_DISPLAY_FLOOR = 1e-18  # Replace exact zeros only on logarithmic diagnostics.


def load_results(root):
    """Read settings and evaluation curves, keyed by (repeat, method, start).

    Assume the saved pilot schema. Each metric and iteration array has T+1
    entries. Calibration rows are excluded before grouping or averaging.
    """
    results = {}
    for regime in ("tall", "fat"):
        directory = Path(root) / regime
        settings = json.loads((directory / "settings.json").read_text())
        grouped = {}
        with (directory / "iterations.csv").open() as handle:
            for row in csv.DictReader(handle):
                if row["phase"] == "evaluation":
                    key = (int(row["repeat"]), row["method"], row["initialization"])
                    grouped.setdefault(key, []).append(row)
        curves = {}
        for key, rows in grouped.items():
            rows.sort(key=lambda row: int(row["iteration"]))
            curves[key] = {"iteration": np.array([int(row["iteration"]) for row in rows])}
            for metric in METRICS:
                curves[key][metric] = np.array(
                    [float(row[metric]) if row[metric] else np.nan for row in rows],
                    dtype=np.float64,
                )
        results[regime] = {"settings": settings, "curves": curves}
    return results


def mean_mse(result, method, initialization):
    """Return the arithmetic mean of per-repeat MSE arrays, before log scaling."""
    repeats = result["settings"]["configuration"]["evaluation"]["repeat_indices"]
    values = [result["curves"][(repeat, method, initialization)]["amplitude_mse"]
              for repeat in repeats]
    return np.mean(values, axis=0)


def draw_curves(ax, result, metric, repeat=None, first_iteration=0, logarithmic=True):
    """Draw every saved iteration; repeat=None selects arithmetic mean MSE."""
    config = result["settings"]["configuration"]
    for method in config["evaluation"]["methods"]:
        for initialization in config["initializations"]:
            if repeat is None:
                iterations = np.arange(config["evaluation"]["updates"] + 1)
                values = mean_mse(result, method, initialization)
            else:
                curve = result["curves"][(repeat, method, initialization)]
                iterations, values = curve["iteration"], curve[metric]
            keep = iterations >= first_iteration
            displayed = values[keep]
            if logarithmic and metric != "amplitude_mse":
                displayed = np.where(displayed == 0, ZERO_DISPLAY_FLOOR, displayed)
            line, = ax.plot(iterations[keep], displayed, color=COLORS[initialization],
                            linestyle=STYLES[method], linewidth=1.65)
            line.set_gid(f"{config['regime']}|{repeat}|{method}|{initialization}|{metric}")
    ax.set_xlim(first_iteration, config["evaluation"]["updates"])
    ax.set_xticks(np.arange(first_iteration, config["evaluation"]["updates"] + 1,
                           5 if first_iteration else 20))
    ax.set_xlabel("Iteration $t$")
    if logarithmic:
        ax.set_yscale("log")
    else:
        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
    ax.grid(axis="y", which="major", color="#dddddd", linewidth=0.6)
    ax.spines[["top", "right"]].set_visible(False)


def add_legends(fig):
    """Separate initialization colors from method line styles below the panels."""
    colors = [Line2D([], [], color=color, linewidth=2, label=name.capitalize())
              for name, color in COLORS.items()]
    methods = [Line2D([], [], color="#333333", linewidth=1.8, linestyle=style, label=label)
               for style, label in (("-", "Algorithm 1 (tall) / Algorithm 2 (fat)"),
                                    ("--", "Ordinary PGD"), (":", "Projection-only ablation (fat)"))]
    fig.legend(handles=colors, title="Initialization (color)", ncol=4, frameon=False,
               loc="lower left", bbox_to_anchor=(0.065, 0.055), columnspacing=1.2)
    fig.legend(handles=methods, title="Method (line style)", frameon=False,
               loc="lower left", bbox_to_anchor=(0.57, 0.045), handlelength=3)


def panel_details(result):
    """Format dimensions and selected baseline step from the saved settings."""
    settings = result["settings"]
    config = settings["configuration"]
    return f"$n={config['n']}$, $m={config['m']}$; baseline PGD $\\alpha={settings['selected_alpha']:g}$"


def plot_mean(results):
    """Two-panel draft: mean amplitude MSE across the configured repeats."""
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.5), sharey=True)
    fig.subplots_adjust(left=0.075, right=0.98, bottom=0.28, top=0.86, wspace=0.16)
    for ax, (regime, result) in zip(axes, results.items()):
        count = len(result["settings"]["configuration"]["evaluation"]["repeat_indices"])
        draw_curves(ax, result, "amplitude_mse")
        ax.set_title(f"{regime.capitalize()} — {count} evaluation repeats\n{panel_details(result)}", pad=12)
    axes[0].set_ylabel("Mean amplitude MSE")
    add_legends(fig)
#    fig.text(0.075, 0.015, "Arithmetic mean of MSE before log scaling. All methods and starts retained.", fontsize=9)
    return fig


def plot_by_repeat(results):
    """Individual evaluation trajectories, with shared log-MSE limits per regime."""
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.2), sharey="row")
    fig.subplots_adjust(left=0.065, right=0.98, bottom=0.22, top=0.92, hspace=0.48, wspace=0.16)
    for row, (regime, result) in enumerate(results.items()):
        repeats = result["settings"]["configuration"]["evaluation"]["repeat_indices"]
        for ax, repeat in zip(axes[row], repeats):
            draw_curves(ax, result, "amplitude_mse", repeat=repeat)
            ax.set_title(f"{regime.capitalize()} — repeat {repeat}\n{panel_details(result)}", fontsize=10.5, pad=10)
        axes[row, 0].set_ylabel("Amplitude MSE")
    add_legends(fig)
    fig.text(0.065, 0.015, "Per-repeat trajectories.", fontsize=9)
    return fig


def plot_late(results):
    """Repeat 3, all iterations 80--100; exact log-axis zeros use a display floor."""
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 8.2))
    fig.subplots_adjust(left=0.075, right=0.98, bottom=0.22, top=0.92, hspace=0.48, wspace=0.30)
    columns = (("loss", "Likelihood", "$F(s^t)$"),
               ("pg_residual", "Euclidean PG residual", "PG residual"),
               ("rms_change", "RMS iterate change", "RMS change"))
    zeros = 0
    for row, (regime, result) in enumerate(results.items()):
        for ax, (metric, title, ylabel) in zip(axes[row], columns):
            draw_curves(ax, result, metric, repeat=3, first_iteration=80, logarithmic=metric != "loss")
            ax.set_title(f"{regime.capitalize()} — {title}\nRepeat 3; {panel_details(result)}", fontsize=10.5, pad=10)
            ax.set_ylabel(ylabel)
            if metric != "loss":
                zeros += sum(np.count_nonzero(curve[metric][curve["iteration"] >= 80] == 0)
                             for key, curve in result["curves"].items() if key[0] == 3)
    add_legends(fig)
    fig.text(0.075, 0.015,
             f"All iterations retained. {zeros} exact zeros displayed at {ZERO_DISPLAY_FLOOR:g}.",
             fontsize=9)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/pilot"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output if args.output is not None else args.results / "figures"
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10,
                         "axes.titlesize": 11, "axes.labelsize": 10,
                         "axes.edgecolor": "#555555", "axes.linewidth": 0.8,
                         "legend.fontsize": 9, "legend.title_fontsize": 10,
                         "pdf.fonttype": 42, "path.simplify": False})
    results = load_results(args.results)
    for name, plot in (("optimization_mean", plot_mean),
                       ("optimization_by_repeat", plot_by_repeat),
                       ("late_iteration_diagnostics", plot_late)):
        fig = plot(results)
        fig.savefig(output / f"{name}.png", dpi=300, bbox_inches="tight", facecolor="white")
        if name == "optimization_mean":
            fig.savefig(output / f"{name}.pdf", bbox_inches="tight", facecolor="white")
        plt.close(fig)
    print(f"Saved figures to {output}")


if __name__ == "__main__":
    main()
