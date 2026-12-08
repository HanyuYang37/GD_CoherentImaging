"""Reproduce both manuscript figures from the released JSON data."""

import argparse
import json
from pathlib import Path
import string

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import LogLocator, NullFormatter
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
REGIMES = ("tall", "fat")
MATRICES = ("gaussian", "rademacher", "sors")
AXES = ("sigma_z2", "L", "k", "m")


def checked_series(series):
    x, y = np.asarray(series["x"]), np.asarray(series["y"])
    if (x.ndim != 1 or y.shape != x.shape or not len(x)
            or not np.isfinite(x).all() or not np.isfinite(y).all()
            or np.any(np.diff(x) <= 0) or np.any(y <= 0)):
        detail = series.get("axis", series.get("method"))
        raise ValueError(f"Invalid publication series for {series.get('matrix')} {series.get('regime')} {detail}")
    return series


COLORS = {"tall": "#0072B2", "fat": "#D55E00"}
ALGORITHM_LABELS = {"tall": "Algorithm 1 (Tall)", "fat": "Algorithm 2 (Fat)"}
NAMES = {"gaussian": "Gaussian", "sors": "SORS-type", "rademacher": "Rademacher"}
TITLES = {"sigma_z2": "Noise", "L": "Looks", "k": "Signal complexity", "m": "Measurements"}
XLABELS = {"sigma_z2": r"Noise variance $\sigma_z^2$", "L": r"Number of looks $L$",
           "k": r"Number of blocks $k$", "m": r"Number of measurements $m$"}
STYLE = {"font.family": "serif", "font.serif": ["Times New Roman", "Times", "STIXGeneral"],
         "mathtext.fontset": "stix", "font.size": 9, "axes.titlesize": 9,
         "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
         "legend.fontsize": 8, "pdf.fonttype": 42, "ps.fonttype": 42,
         "axes.spines.top": False, "axes.spines.right": False}


def style_axis(ax, *, ygrid=False):
    ax.set_yscale("log")
    ax.minorticks_on()
    ax.grid(False, which="both")
    if ygrid:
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
    fig, axes = plt.subplots(len(REGIMES), len(matrices),
                             figsize=(3.9*len(matrices), 2.9*len(REGIMES)),
                             squeeze=False, sharey=True, layout="constrained")
    for row, regime in enumerate(REGIMES):
        for col, matrix in enumerate(matrices):
            rows = select(series, "optimization", matrix)
            ax = axes[row, col]
            method = "alg1" if regime == "tall" else "alg2"
            for name, color, linestyle, label in (
                    (method, COLORS["tall"], "-", ALGORITHM_LABELS[regime]),
                    ("pgd", COLORS["fat"], "--", "vanilla PGD")):
                s = unique_series(rows, regime=regime, method=name)
                ax.plot(s["x"], s["y"], color=color, linestyle=linestyle, linewidth=1.6, label=label)
            c = s["config"]
            letter = string.ascii_lowercase[len(matrices)*row+col]
            ax.set(title=f"({letter}) {NAMES[matrix]} · {regime.capitalize()}\n"
                         f"n={c['n']}, m={c['m']}", xlabel="Update", xlim=(s["x"][0], s["x"][-1]))
            style_axis(ax)
            ax.legend(frameon=False)
            if col == 0:
                ax.set_ylabel("Mean amplitude MSE")
    return fig


DESIGN_COLORS = {"gaussian": "#0072B2", "rademacher": "#D55E00", "sors": "#7A8B2E"}
DESIGN_MARKERS = {"gaussian": "o", "rademacher": "s", "sors": "^"}
RATE_GUIDE_STYLE = dict(color="#555555", linestyle="--", linewidth=1.6, alpha=.8)


def statistical_mse_rate(regime, *, n, m, L, k, sigma_z2):
    """Statistical terms in (2.10) and (2.19), up to a constant."""
    scale = m if regime == "tall" else n
    return ((scale + sigma_z2) / m)**2 * k * np.log(np.e * n) / (n * L)


def add_rate_guide(ax, regime, axis, config, baseline):
    # The Gaussian data are the first line, already restricted to the plotted grid.
    x, y = ax.lines[0].get_data()
    anchor = np.argmin(np.abs(x - baseline))
    lo, hi = min(x), max(x)
    if lo >= hi:
        return

    fixed = {key: config[key] for key in ("n", *AXES) if key != axis}
    guide_x = np.geomspace(lo, hi, 200)
    rate = statistical_mse_rate(regime, **fixed, **{axis: guide_x})
    anchor_rate = statistical_mse_rate(regime, **fixed, **{axis: x[anchor]})
    # A vertical offset keeps the guide visible beside the empirical curves.
    offset = 4.0
    guide_y = offset * y[anchor] * rate / anchor_rate
    ax.plot(guide_x, guide_y, zorder=1.8, **RATE_GUIDE_STYLE)


def plot_design_sweeps(series):
    """Tall/fat rows, four sweep columns, three designs overlaid per panel."""
    fig, axes = plt.subplots(len(REGIMES), len(AXES), figsize=(14.4, 6.5),
                             layout="constrained")
    for col in range(len(AXES) - 1):
        axes[1, col].sharey(axes[0, col])
    for row, regime in enumerate(REGIMES):
        gaussian = select(series, "sweep", "gaussian", regime=regime)
        baseline = unique_series(gaussian, axis="sigma_z2")["config"]
        for col, axis in enumerate(AXES):
            ax = axes[row, col]
            for index, matrix in enumerate(MATRICES):
                s = unique_series(select(series, "sweep", matrix, axis=axis), regime=regime)
                x, y = np.asarray(s["x"]), np.asarray(s["y"])
                options = dict(color=DESIGN_COLORS[matrix], marker=DESIGN_MARKERS[matrix],
                               markerfacecolor="white", markeredgewidth=.9, markersize=4,
                               linewidth=1.4)
                if axis == "m":
                    n = s["config"]["n"]
                    mask = x >= n if regime == "tall" else x <= n
                    ax.plot(x[mask], y[mask], **options, linestyle="-")
                else:
                    ax.plot(x, y, **options, linestyle=("-", "--", "-.")[index])
            c = s["config"]
            context = ", ".join(f"{key}={c[key]}" for key in ("n", "m", "L", "k") if key != axis)
            if axis != "sigma_z2":
                context += rf", $\sigma_z^2={c['sigma_z2']:g}$"
            letter = string.ascii_lowercase[len(AXES)*row+col]
            ax.set(xscale="log", xlabel=XLABELS[axis],
                   title=f"({letter}) {TITLES[axis]} · {ALGORITHM_LABELS[regime]}\n{context}")
            style_axis(ax, ygrid=True)
            ax.xaxis.set_minor_locator(LogLocator(base=10, subs=(2, 5)))
            if axis != "m" or regime != "tall":
                ax.yaxis.set_minor_locator(LogLocator(base=10, subs=(2, 5)))
            if col == 0:
                ax.set_ylabel("Mean amplitude MSE")
            if axis == "m":
                if regime == "tall":
                    ticks = [c["n"] * multiplier for multiplier in (1, 2, 4, 8)]
                    ax.set_xticks(ticks, labels=[str(tick) for tick in ticks])
                    ax.xaxis.set_minor_formatter(NullFormatter())
                ax.axvline(c["n"], color="#777777", linestyle=":", linewidth=.8)
                ax.text(c["n"], .9 if regime == "tall" else .96,
                        " m=n" if regime == "tall" else "m=n ",
                        transform=ax.get_xaxis_transform(), ha="left" if regime == "tall" else "right",
                        va="top", fontsize=8, color="#555555")
            elif axis in ("L", "k"):
                add_rate_guide(ax, regime, axis, c, baseline[axis])
    handles = [Line2D([], [], color=DESIGN_COLORS[matrix], marker=DESIGN_MARKERS[matrix],
                      markerfacecolor="white", label=NAMES[matrix]) for matrix in MATRICES]
    handles.append(Line2D([], [], label="Theoretical rate", **RATE_GUIDE_STYLE))
    fig.legend(handles=handles, loc="outside upper center", ncol=len(handles), frameon=False)
    return fig


def save(fig, output, name):
    for extension in ("pdf", "png"):
        fig.savefig(output/f"{name}.{extension}", dpi=300, bbox_inches="tight")
    plt.close(fig)


def load_series(path, kind, fields, expected):
    series = json.loads(path.read_text())["series"]
    keys = {tuple(row[field] for field in fields) for row in series if row["kind"] == kind}
    if len(series) != len(expected) or keys != expected:
        raise ValueError(f"{path} must contain exactly {len(expected)} {kind} curves")
    return series


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args(argv)

    optimization_keys = {
        (matrix, regime, method)
        for matrix in MATRICES for regime in REGIMES
        for method in ("alg1" if regime == "tall" else "alg2", "pgd")
    }
    sweep_keys = {
        (matrix, regime, axis)
        for matrix in MATRICES for regime in REGIMES for axis in AXES
    }
    optimization = load_series(
        ROOT / "results/figure1.json", "optimization",
        ("matrix", "regime", "method"), optimization_keys,
    )
    sweeps = load_series(
        ROOT / "results/figure2.json", "sweep", ("matrix", "regime", "axis"), sweep_keys,
    )

    output = ROOT / "runs/reproduced_figures"
    approved = (ROOT / "figures").resolve()
    for filename in ("figure1.pdf", "figure1.png", "figure2.pdf", "figure2.png"):
        if (output / filename).resolve().is_relative_to(approved):
            raise ValueError(f"Reproduction output points into the approved figures: {output / filename}")
    output.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(STYLE):
        save(plot_optimization(optimization, MATRICES), output, "figure1")
        save(plot_design_sweeps(sweeps), output, "figure2")
    print(f"Saved both figures as PDF and PNG in {output}")


if __name__ == "__main__":
    main()
