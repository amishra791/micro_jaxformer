"""Plot final validation CE against a saved fit_chinchilla.py result.

Relative paths resolve beside this script. No refitting or raw logs required.
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fit", type=Path, default=Path("plots/chinchilla_dense_v1/fit.json"))
    parser.add_argument("--output-dir", type=Path, help="Defaults to the fit's directory")
    args = parser.parse_args()
    path = ROOT / args.fit
    report = json.loads(path.read_text())
    rows = report["runs"]
    n, d, observed = np.array([[r["N"], r["D"], r["observed"]] for r in rows]).T
    p = report["coefficients"]

    def predict(size, tokens):
        return p["E"] + p["A"] * size**(-p["alpha"]) + p["B"] * tokens**(-p["beta"])

    sizes, budgets = np.unique(n), np.unique(d)
    fig, (ax, heat) = plt.subplots(1, 2, figsize=(13, 5.8), width_ratios=[1.28, 1])
    fig.subplots_adjust(left=.07, right=.97, bottom=.19, top=.76, wspace=.32)
    fig.text(.07, .90, "How closely does the fit match validation loss?", fontsize=19, weight="bold")
    fig.text(.07, .835, f"{report['dataset']}    /    {len(n)} dense runs    /    "
             f"In-sample RMSE {report['rmse']:.4f}    /    Mean absolute error {report['mae']:.4f}",
             fontsize=11, color="#445566")
    ax.set_title("Dots show observations, lines show the fit", loc="left", pad=12, weight="bold")
    colors = plt.get_cmap("viridis")(np.linspace(.05, .83, len(sizes)))
    for size, color in zip(sizes, colors):
        mask = n == size
        x = np.geomspace(d[mask].min(), d[mask].max(), 200)
        ax.plot(x, predict(size, x), color=color, lw=2, label=f"{size:.1f}M")
        ax.scatter(d[mask], observed[mask], s=49, color=color, edgecolor="white", zorder=3)
    ax.set(xscale="log", xlabel="Training tokens (millions)", ylabel="Final validation cross-entropy")
    labels = [f"{round(x, 1):g}" for x in budgets]
    ax.set_xticks(budgets, labels)
    ax.minorticks_off()
    ax.grid(alpha=.15)
    ax.spines[["right", "top"]].set_visible(False)
    ax.legend(title="Parameters", fontsize=9, frameon=False, loc="upper right")

    # Average signed errors if the same configuration has multiple seeds.
    grid = np.full((len(sizes), len(budgets)), np.nan)
    for i, size in enumerate(sizes):
        for j, tokens in enumerate(budgets):
            mask = (n == size) & (d == tokens)
            if mask.any():
                grid[i, j] = observed[mask].mean() - predict(size, tokens)
    limit = max(np.nanmax(abs(grid)), 1e-8)
    heat.imshow(grid, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    heat.set_title("Observed loss minus fitted loss", loc="left", pad=12, weight="bold")
    heat.set_xticks(range(len(budgets)), labels)
    heat.set_yticks(range(len(sizes)), [f"{s:.1f}M" for s in sizes])
    heat.set(xlabel="Training tokens (millions)", ylabel="Total parameters")
    heat.tick_params(length=0, pad=6)
    for (i, j), value in np.ndenumerate(grid):
        if np.isfinite(value):
            heat.text(j, i, "0.000" if abs(value) < .0005 else f"{value:+.3f}", ha="center", va="center",
                      color="white" if abs(value) > .55*limit else "#182435")
    fig.text(.07, .045, "Each dot is a separate training run.   Red means the fit predicted too low a loss.   "
             "Blue means it predicted too high a loss.", fontsize=10)
    output = (ROOT / args.output_dir if args.output_dir else path.parent) / "fit_vs_observed.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
