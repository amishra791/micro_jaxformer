
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt


_DATA_DIR = Path(__file__).parent


def load_runs(results_dir: Path) -> dict:
    runs = {}

    for run_dir in sorted(results_dir.iterdir()):
        if not run_dir.is_dir():
            continue

        train_path = run_dir / "train_metrics.jsonl"
        val_path = run_dir / "val_metrics.jsonl"
        config_path = run_dir / "config.json"

        if not train_path.exists() or not val_path.exists():
            continue

        train_df = pd.read_json(train_path, lines=True)
        val_df = pd.read_json(val_path, lines=True)

        train_df = train_df.sort_values("step")
        val_df = val_df.sort_values("step")

        config = (
            json.loads(config_path.read_text())
            if config_path.exists()
            else {}
        )

        # Rebase time to the first completed validation.
        # This excludes initial training/eval compilation.
        if (
            "elapsed_seconds" in val_df
            and not val_df.empty
        ):
            t0 = val_df["elapsed_seconds"].iloc[0]

            val_df["post_warmup_seconds"] = (
                val_df["elapsed_seconds"] - t0
            )

            if "elapsed_seconds" in train_df:
                train_df["post_warmup_seconds"] = (
                    train_df["elapsed_seconds"] - t0
                )

                train_df.loc[
                    train_df["post_warmup_seconds"] < 0,
                    "post_warmup_seconds",
                ] = np.nan

        # Estimate end-to-end throughput between
        # consecutive training log entries.
        if (
            "post_warmup_seconds" in train_df
            and "tokens_seen" in train_df
        ):
            dt = train_df["elapsed_seconds"].diff()
            dn = train_df["tokens_seen"].diff()

            valid = (
                (dt > 0)
                & train_df["post_warmup_seconds"].notna()
                & train_df["post_warmup_seconds"].shift().notna()
            )

            train_df["estimated_tokens_per_sec"] = (
                dn / dt.where(valid)
            )

        runs[run_dir.name] = {
            "train": train_df,
            "val": val_df,
            "config": config,
        }

    # Assign colors once, not separately for each plot.
    cmap = plt.get_cmap("tab10")

    for i, run in enumerate(runs.values()):
        run["color"] = cmap(i % 10)

    return runs


def choose_time_unit(runs):
    max_seconds = max(
        (
            run["val"]["elapsed_seconds"].max()
            for run in runs.values()
            if "elapsed_seconds" in run["val"]
            and not run["val"].empty
        ),
        default=0,
    )

    if max_seconds >= 3600:
        return 3600, "hours"

    if max_seconds >= 60:
        return 60, "minutes"

    return 1, "seconds"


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

        ax.plot(
            x,
            y,
            label=name,
            color=run["color"],
            linewidth=1.8,
        )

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


def plot_expert_utilization(
    runs,
    output_dir,
    last_n_logs=10,
):
    heatmaps = {}

    for name, run in runs.items():
        df = run["train"]

        if "expert_counts" not in df:
            continue

        counts = df["expert_counts"].dropna()

        if counts.empty:
            continue

        counts = np.mean(
            np.stack(counts.tail(last_n_logs).tolist()),
            axis=0,
        )

        fractions = counts / np.maximum(
            counts.sum(axis=-1, keepdims=True),
            1,
        )

        n_layers, n_experts = fractions.shape

        if n_layers == 0:
            continue

        # 1.0 represents perfectly uniform load.
        relative_load = fractions * n_experts

        heatmaps[name] = relative_load

    if not heatmaps:
        return

    # Use the same color scale across all runs.
    vmax = max(
        1.0,
        max(float(x.max()) for x in heatmaps.values()),
    )

    for name, relative_load in heatmaps.items():
        n_layers, n_experts = relative_load.shape

        model_cfg = runs[name]["config"].get("model", {})
        dense_prefix = model_cfg.get(
            "n_dense_prefix_layers", 0
        )

        fig, ax = plt.subplots(
            figsize=(max(8, n_experts * 0.4), 4)
        )

        im = ax.imshow(
            relative_load,
            aspect="auto",
            vmin=0,
            vmax=vmax,
            cmap="viridis",
        )

        ax.set_xlabel("Expert index")
        ax.set_ylabel("Transformer layer index")
        ax.set_title(
            f"{name} — last {last_n_logs} logged batches"
        )

        ax.set_xticks(np.arange(n_experts))
        ax.set_yticks(np.arange(n_layers))
        ax.set_yticklabels(
            np.arange(n_layers) + dense_prefix
        )

        fig.colorbar(
            im,
            ax=ax,
            label="Load / uniform load",
        )

        fig.tight_layout()

        output_path = (
            output_dir / f"{name}_expert_load.png"
        )

        fig.savefig(output_path, dpi=180)

        print(f"Saved {output_path}")

        plt.close(fig)


def main(results_dir: Path, output_dir: Path):
    output_dir.mkdir(parents=True, exist_ok=True)

    runs = load_runs(results_dir)

    if not runs:
        raise ValueError(
            f"No experiment logs found in {results_dir}"
        )

    print(f"Found {len(runs)} runs: {list(runs)}")

    time_scale, time_unit = choose_time_unit(runs)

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
            "val", "elapsed_seconds", "val_loss",
            f"Elapsed time ({time_unit})",
            "Validation CE loss",
            time_scale, "val_loss_vs_time", None,
        ),
        (
            "val", "post_warmup_seconds", "val_loss",
            f"Post-warmup time ({time_unit})",
            "Validation CE loss",
            time_scale, "val_loss_vs_post_warmup_time",
            None,
        ),
        (
            "train", "tokens_seen",
            "estimated_tokens_per_sec",
            "Tokens (M)", "Estimated end-to-end tokens/sec",
            1e6, "estimated_throughput", None,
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

        # Optional metrics.
        (
            "train", "tokens_seen", "router_bias_max_abs",
            "Tokens (M)", "Maximum absolute router bias",
            1e6, "router_bias", np.max,
        ),
        (
            "train", "tokens_seen", "lr",
            "Tokens (M)", "Learning rate",
            1e6, "learning_rate", None,
        ),
        (
            "train", "tokens_seen", "tokens_per_sec",
            "Tokens (M)", "Measured training tokens/sec",
            1e6, "training_throughput", None,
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

    parser.add_argument(
        "--results-dir",
        type=Path,
        default="results/smoke",
    )

    parser.add_argument(
        "--output-dir",
        type=Path,
        default="plots/smoke",
    )

    args = parser.parse_args()

    main(_DATA_DIR /args.results_dir, _DATA_DIR / args.output_dir)
