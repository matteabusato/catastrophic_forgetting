#!/usr/bin/env python3
"""Plot one architecture's training metrics or compare held-out accuracy across architectures."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List


MODELS = (
    "three_layer_tanh_mlp",
    "wide_relu_mlp",
    "plain_cnn_no_skips",
    "tiny_vit_patch4",
)

ARCHITECTURE_TITLES = (
    "tanh MLP",
    "wide ReLU MLP",
    "CNN with no skip connections",
    "Tiny Vision Transformer",
)


def read_rows(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def load_runs(model_dir, seeds):
    rows_by_seed = {}
    warm_epoch_counts = set()
    for seed in seeds:
        seed_dir = model_dir / f"seed_{seed:02d}"
        curves_path = seed_dir / "curves.csv"
        if not curves_path.is_file():
            raise SystemExit(f"Missing curves for seed {seed}: {curves_path}")
        seed_rows = read_rows(curves_path)
        if not seed_rows:
            raise SystemExit(f"No metric rows found in {curves_path}")
        rows_by_seed[seed] = seed_rows
        config_path = seed_dir / "run_config.json"
        if config_path.is_file():
            config = json.loads(config_path.read_text())
            warm_epoch_counts.add(int(config["warm_epochs_half_then_full"]))
    if len(warm_epoch_counts) > 1:
        raise SystemExit(f"Seeds have inconsistent warm phase lengths: {sorted(warm_epoch_counts)}")
    return rows_by_seed, next(iter(warm_epoch_counts), 350)


def plot_panel(axis, rows_by_seed, warm_epochs, metric, title, *, comparison=False):
    def aggregate(method, phase, metric, x_transform):
        """Return common epochs and across-seed mean/std for one curve."""
        per_seed = []
        for seed_rows in rows_by_seed.values():
            curve = {
                x_transform(row): float(row[metric])
                for row in seed_rows
                if row["method"] == method and (phase is None or row["phase"] == phase)
            }
            if not curve:
                return [], [], []
            per_seed.append(curve)
        common_x = sorted(set.intersection(*(set(curve) for curve in per_seed)))
        means, stds = [], []
        for x_value in common_x:
            values = [curve[x_value] for curve in per_seed]
            mean = sum(values) / len(values)
            variance = sum((value - mean) ** 2 for value in values) / max(len(values) - 1, 1)
            means.append(mean)
            stds.append(math.sqrt(variance))
        return common_x, means, stds

    def plot_series(axis, method, phase, metric, x_transform, **kwargs):
        x_values, means, stds = aggregate(method, phase, metric, x_transform)
        if not x_values:
            if comparison:
                raise SystemExit(f"{title}: no common epochs for {kwargs['label']}")
            return
        line, = axis.plot(x_values, means, **kwargs)
        if len(rows_by_seed) > 1 and not comparison:
            lower = [mean - std for mean, std in zip(means, stds)]
            upper = [mean + std for mean, std in zip(means, stds)]
            axis.fill_between(x_values, lower, upper, color=line.get_color(), alpha=0.16, linewidth=0)

    plot_series(
        axis, "warm_start", "half_data", metric,
        lambda row: int(row["total_epoch"]),
        color="#77a9d1", linestyle="--", linewidth=1.5,
        label="Warm: half-fit phase",
    )
    plot_series(
        axis, "warm_start", "full_data", metric,
        lambda row: int(row["total_epoch"]),
        color="#1769aa", linewidth=1.7,
        label="Warm: full-fit phase",
    )
    cold_label = "Cold: full-fit phase"
    if not comparison:
        cold_label += f" (aligned at {warm_epochs})"
    plot_series(
        axis, "cold_start", None, metric,
        lambda row: int(row["total_epoch"]) + warm_epochs,
        color="#e87500", linewidth=1.7,
        label=cold_label,
    )
    axis.axvline(warm_epochs, color="gray", linestyle="--" if comparison else ":", linewidth=1.2)
    axis.set_title(title)
    axis.set_xlabel("Epochs")
    if comparison:
        axis.grid(False, which="both")
    else:
        axis.grid(True, alpha=0.25)
    axis.legend(fontsize=8, loc="lower right" if comparison else "best")


def plot_single_model(plt, model, rows_by_seed, warm_epochs):
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), constrained_layout=True)
    panels = (
        (axes[0, 0], "train_accuracy", "Training accuracy"),
        (axes[0, 1], "heldout_accuracy", "Held-out accuracy"),
        (axes[1, 0], "train_loss", "Training cross-entropy"),
        (axes[1, 1], "heldout_loss", "Held-out cross-entropy"),
    )
    for axis, metric, title in panels:
        plot_panel(axis, rows_by_seed, warm_epochs, metric, title)
    axes[0, 0].set_ylabel("Accuracy")
    axes[0, 1].set_ylabel("Accuracy")
    axes[1, 0].set_ylabel("Cross-entropy")
    axes[1, 1].set_ylabel("Cross-entropy")
    for axis in (axes[0, 0], axes[0, 1]):
        axis.set_ylim(0.0, 1.0)
    loss_upper = max(
        float(row[metric])
        for seed_rows in rows_by_seed.values()
        for row in seed_rows
        for metric in ("train_loss", "heldout_loss")
    )
    loss_upper = max(loss_upper * 1.05, 1e-6)
    loss_lower = -0.05 * loss_upper
    axes[1, 0].set_ylim(loss_lower, loss_upper)
    axes[1, 1].set_ylim(loss_lower, loss_upper)
    fig.suptitle(model)
    return fig


def plot_architecture_grid(plt, input_dir, seeds):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True, sharey=True,
                             constrained_layout=True)
    for axis, model, title in zip(axes.flat, MODELS, ARCHITECTURE_TITLES):
        rows_by_seed, warm_epochs = load_runs(input_dir / model, seeds)
        if warm_epochs != 350:
            raise SystemExit(f"{model}: expected a phase switch at epoch 350, got {warm_epochs}")
        plot_panel(axis, rows_by_seed, warm_epochs, "heldout_accuracy", title, comparison=True)
        axis.set_ylabel("Held-out accuracy")
        axis.set_ylim(-0.05, 1.05)
        axis.set_yticks([0, 0.2, 0.4, 0.6, 0.8, 1])
        axis.tick_params(labelbottom=True, labelleft=True)
    fig.suptitle("Architecture study - Held-out accuracies", fontsize=22, fontweight="bold")
    return fig


def main() -> None:
    default_input = Path(__file__).resolve().parent / "outputs" / "architecture_study"
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--model", choices=MODELS)
    selection.add_argument(
        "--all-architectures", action="store_true",
        help="Plot only held-out accuracy, one panel per architecture.",
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument(
        "--seeds", type=int, nargs="+",
        help="Plot the mean across these seeds (with a standard-deviation band in single-model plots).",
    )
    parser.add_argument(
        "--run-tag",
        help="Optional subdirectory under a single model's output directory (for example long_warm).",
    )
    parser.add_argument("--input-dir", type=Path, default=default_input)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.all_architectures and args.run_tag:
        parser.error("--run-tag requires --model")

    seeds = args.seeds
    if seeds is None and args.seed is not None:
        seeds = [args.seed]
    elif seeds is None:
        seeds = list(range(5)) if args.all_architectures else [0]

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("matplotlib is required; install it in the active environment") from exc

    if args.all_architectures:
        fig = plot_architecture_grid(plt, args.input_dir, seeds)
        default_output = args.input_dir / "heldout_accuracy_grid.png"
    else:
        model_dir = args.input_dir / args.model
        if args.run_tag:
            model_dir = model_dir / args.run_tag
        rows_by_seed, warm_epochs = load_runs(model_dir, seeds)
        fig = plot_single_model(plt, args.model, rows_by_seed, warm_epochs)
        plot_dir = model_dir / (f"seed_{seeds[0]:02d}" if len(seeds) == 1 else "multiseed")
        default_output = plot_dir / "train_heldout_metrics.png"

    output_path = args.output or default_output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    print(f"plot={output_path.resolve()}")


if __name__ == "__main__":
    main()
