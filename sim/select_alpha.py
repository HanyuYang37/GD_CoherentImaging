"""Select one fixed PGD alpha per regime from complete calibration results."""

import argparse
import json
from pathlib import Path

import numpy as np

from sim.plot_results import load_datasets


def select_alpha(result, criterion="final_mse", tail_states=10):
    """Rank tested candidates, averaging equally over datasets and starts."""
    config = result["settings"]["configuration"]
    means = result["means"]
    scores = []
    for alpha in config["calibration"]["alpha_candidates"]:
        curves = [means["pgd", alpha, start] for start in config["initializations"]]
        mse = float(np.mean([curve[-1, 0] for curve in curves]))
        loss = float(np.mean([curve[-tail_states:, 1].mean() for curve in curves]))
        score = mse if criterion == "final_mse" else loss
        if not np.isfinite(score):
            raise ValueError(f"Nonfinite calibration score for alpha={alpha}")
        scores.append(dict(alpha=alpha, score=score, mean_final_amplitude_mse=mse,
                           mean_tail_loss=loss))
    best = min(scores, key=lambda row: (row["score"], row["alpha"]))
    alphas = config["calibration"]["alpha_candidates"]
    return dict(selected_alpha=best["alpha"], criterion=criterion, tie_break="smaller_alpha",
                datasets=result["settings"]["datasets"], initializations=config["initializations"],
                tail_states=min(tail_states, config["calibration"]["updates"] + 1),
                at_grid_boundary=best["alpha"] in (min(alphas), max(alphas)), candidates=scores)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/ginsburg"))
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--criterion", choices=("final_mse", "tail_loss"), default="final_mse")
    parser.add_argument("--tail-states", type=int, default=10)
    args = parser.parse_args()
    if args.tail_states < 1:
        parser.error("--tail-states must be positive")
    if Path(args.run_id).name != args.run_id or args.run_id in (".", ".."):
        parser.error("Supply a simple --run-id")
    base = args.results / args.run_id / "calibration"
    selections = {regime: select_alpha(load_datasets(base / regime, "calibration"),
                                       args.criterion, args.tail_states)
                  for regime in ("tall", "fat")}
    report = dict(calibration_run=args.run_id, criterion=args.criterion, selections=selections)
    (base / "alpha_selection.json").write_text(json.dumps(report, indent=2) + "\n")
    shell = "".join(f"export {regime.upper()}_ALPHA={selection['selected_alpha']!r}\n"
                    for regime, selection in selections.items())
    (base / "selected_alphas.sh").write_text(shell)
    for regime, selection in selections.items():
        print(f"{regime}: alpha={selection['selected_alpha']:.17g} ({args.criterion})")
        if selection["at_grid_boundary"]:
            print(f"  Selected {regime} alpha is at a grid endpoint; inspect the calibration curves.")
    print(f"Saved {base / 'alpha_selection.json'} and {base / 'selected_alphas.sh'}")


if __name__ == "__main__":
    main()
