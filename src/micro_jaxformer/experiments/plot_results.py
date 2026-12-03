
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


def load_runs(results_dir: Path) -> dict:
    runs = {}

    for run_dir in sorted(results_dir.iterdir()):
        if not run_dir.is_dir():
            continue

        train_path = run_dir / "train_metrics.jsonl"
        val_path = run_dir / "val_metrics.jsonl"

        if not train_path.exists() or not val_path.exists():
            continue

        runs[run_dir.name] = {
            "train": pd.read_json(train_path, lines=True),
            "val": pd.read_json(val_path, lines=True),
        }

    return runs


def plot_metric(
    runs,
    *,
    split,
    x_key,
    y_key,
    xlabel,
    ylabel,
    output_path,
    x_scale=1.0,
    reduce_fn=None,
):
    fig, ax = plt.subplots(figsize=(8, 5))
    plotted = False

    for name, run in runs.items():
        df = run[split]

        if x_key not in df or y_key not in df:
            continue

        df = df.dropna(subset=[x_key, y_key])
        df = df.sort_values(x_key)

        if df.empty:
            continue

        x = df[x_key].to_numpy() / x_scale

        if reduce_fn is None:
            y = df[y_key].to_numpy()
        else:
            y = df[y_key].apply(reduce_fn).to_numpy()

        ax.plot(x, y, label=name, linewidth=1.8)
        plotted = True

    if plotted:
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.2)
        ax.legend()

        fig.tight_layout()
        fig.savefig(output_path, dpi=180)

        print(f"Saved {output_path}")

    plt.close(fig)


def plot_expert_utilization(runs, output_dir):
    for name, run in runs.items():
        df = run["train"]

        if "expert_counts" not in df:
            continue

        counts = df["expert_counts"].dropna()

        if counts.empty:
            continue

        # Average expert assignment counts over
        # the last 10 logged training batches.
        counts = np.mean(
            np.stack(counts.tail(10).tolist()),
            axis=0,
        )

        fractions = counts / np.maximum(
            counts.sum(axis=-1, keepdims=True),
            1,
        )

        n_layers, n_experts = fractions.shape

        # 1.0 indicates perfectly uniform expert load.
        relative_load = fractions * n_experts

        fig, ax = plt.subplots(figsize=(10, 4))

        im = ax.imshow(
            relative_load,
            aspect="auto",
            vmin=0,
            cmap="viridis",
        )

        ax.set_xlabel("Expert index")
        ax.set_ylabel("MoE layer index")
        ax.set_title(name)

        ax.set_xticks(np.arange(n_experts))
        ax.set_yticks(np.arange(n_layers))

        fig.colorbar(
            im,
            ax=ax,
            label="Load / uniform load",
        )

        fig.tight_layout()

        output_path = output_dir / f"{name}_expert_load.png"
        fig.savefig(output_path, dpi=180)

        print(f"Saved {output_path}")

        plt.close(fig)


def main(results_dir: Path, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    runs = load_runs(results_dir)

    if not runs:
        raise ValueError(f"No experiment logs found in {results_dir}")

    print(f"Found {len(runs)} runs: {list(runs)}")

    # split, x_key, y_key, xlabel, ylabel,
    # x_scale, filename, reduction function
    specs = [
        (
            "train", "tokens_seen", "train_ce_loss",
            "Tokens (M)", "Training CE loss",
            1e6, "train_ce_loss", None,
        ),
        (
            "train", "tokens_seen", "train_total_loss",
            "Tokens (M)", "Training total loss",
            1e6, "train_total_loss", None,
        ),
        (
            "val", "tokens_seen", "val_loss",
            "Tokens (M)", "Validation CE loss",
            1e6, "val_loss", None,
        ),
        (
            "val", "tokens_seen", "val_bpb",
            "Tokens (M)", "Validation bits per byte",
            1e6, "val_bpb", None,
        ),
        (
            "train", "tokens_seen", "load_entropy",
            "Tokens (M)", "Mean normalized load entropy",
            1e6, "load_entropy", np.mean,
        ),
        (
            "train", "tokens_seen", "max_vio",
            "Tokens (M)", "Worst-layer max load violation",
            1e6, "max_load_violation", np.max,
        ),
        (
            "train", "tokens_seen", "dropped_frac",
            "Tokens (M)", "Mean dropped assignment fraction",
            1e6, "dropped_fraction", np.mean,
        ),
        (
            "train", "tokens_seen", "aux_loss",
            "Tokens (M)", "Mean auxiliary loss",
            1e6, "aux_loss", np.mean,
        ),
        (
            "train", "tokens_seen", "z_loss",
            "Tokens (M)", "Mean router z-loss",
            1e6, "z_loss", np.mean,
        ),

        # Optional metrics: skipped if not logged.
        (
            "val", "elapsed_seconds", "val_loss",
            "Elapsed time (hours)", "Validation CE loss",
            3600, "val_loss_vs_time", None,
        ),
        (
            "train", "tokens_seen", "tokens_per_sec",
            "Tokens (M)", "Tokens/sec",
            1e6, "throughput", None,
        ),
        (
            "train", "tokens_seen", "lr",
            "Tokens (M)", "Learning rate",
            1e6, "learning_rate", None,
        ),
    ]

    for spec in specs:
        split, x, y, xlabel, ylabel, scale, name, reduce = spec

        plot_metric(
            runs,
            split=split,
            x_key=x,
            y_key=y,
            xlabel=xlabel,
            ylabel=ylabel,
            x_scale=scale,
            output_path=output_dir / f"{name}.png",
            reduce_fn=reduce,
        )

    plot_expert_utilization(runs, output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    _DATA_DIR = Path(__file__).parent

    parser.add_argument(
        "--results-dir",
        type=Path,
        default=_DATA_DIR / Path("results/smoke"),
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=_DATA_DIR / Path("plots/smoke"),
    )

    args = parser.parse_args()

    main(args.results_dir, args.output_dir)
