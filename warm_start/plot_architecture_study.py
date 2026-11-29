#!/usr/bin/env python3
"""Plot train/held-out accuracy and loss for one or more architecture runs."""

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


def read_rows(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=MODELS, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--run-tag", default=None,
        help="Optional subdirectory under the model output directory (for example long_warm).",
    )
    parser.add_argument(
        "--seeds", type=int, nargs="+", default=None,
        help="Plot the mean and sample-standard-deviation band across these seeds.",
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    seeds = args.seeds if args.seeds is not None else [args.seed]
    model_dir = script_dir / "outputs" / "architecture_study" / args.model
    if args.run_tag:
        model_dir = model_dir / args.run_tag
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
    warm_epochs = next(iter(warm_epoch_counts), 350)
    rows = [row for seed_rows in rows_by_seed.values() for row in seed_rows]

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("matplotlib is required; install it in the active environment") from exc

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
            return
        line, = axis.plot(x_values, means, **kwargs)
        if len(seeds) > 1:
            lower = [mean - std for mean, std in zip(means, stds)]
            upper = [mean + std for mean, std in zip(means, stds)]
            axis.fill_between(x_values, lower, upper, color=line.get_color(), alpha=0.16, linewidth=0)

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=False, constrained_layout=True)
    panels = (
        (axes[0, 0], "train_accuracy", "Training accuracy"),
        (axes[0, 1], "heldout_accuracy", "Held-out accuracy"),
        (axes[1, 0], "train_loss", "Training cross-entropy"),
        (axes[1, 1], "heldout_loss", "Held-out cross-entropy"),
    )

    for axis, metric, title in panels:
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
        plot_series(
                axis, "cold_start", None, metric,
                lambda row: int(row["total_epoch"]) + warm_epochs,
                color="#e87500", linewidth=1.7,
                label=f"Cold: full-fit phase (aligned at {warm_epochs})",
            )
        axis.axvline(warm_epochs, color="gray", linestyle=":", linewidth=1.2)
        axis.set_title(title)
        axis.set_xlabel("Epochs")
        axis.grid(True, alpha=0.25)
        axis.legend(fontsize=8)

    axes[0, 0].set_ylabel("Accuracy")
    axes[0, 1].set_ylabel("Accuracy")
    axes[1, 0].set_ylabel("Cross-entropy")
    axes[1, 1].set_ylabel("Cross-entropy")
    for axis in (axes[0, 0], axes[0, 1]):
        axis.set_ylim(-0.02, 1.02)
    loss_upper = max(
        float(row[metric])
        for row in rows
        for metric in ("train_loss", "heldout_loss")
    )
    loss_upper = max(loss_upper * 1.05, 1e-6)
    loss_lower = -0.05 * loss_upper
    axes[1, 0].set_ylim(loss_lower, loss_upper)
    axes[1, 1].set_ylim(loss_lower, loss_upper)
    fig.suptitle(args.model)
    if len(seeds) == 1:
        default_output = model_dir / f"seed_{seeds[0]:02d}" / "train_heldout_metrics.png"
    else:
        default_output = model_dir / "multiseed" / "train_heldout_metrics.png"

    output_path = args.output or default_output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    print(f"plot={output_path.resolve()}")


if __name__ == "__main__":
    main()
