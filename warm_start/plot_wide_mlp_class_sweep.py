#!/usr/bin/env python3
"""Compare paired wide ReLU MLP endpoints across the CIFAR-10 class sweep."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


CLASS_COUNTS = (10, 8, 6, 4, 2)
SEEDS = range(5)
METRICS = ("train_accuracy", "train_loss", "heldout_accuracy", "heldout_loss")
ARM_KEYS = {"warm": "warm_final", "cold": "cold_final"}
ACCURACY_GAP = "warm_minus_cold_heldout_accuracy_pp"
LOSS_GAP = "warm_minus_cold_heldout_loss"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir", type=Path,
        default=Path(__file__).resolve().parent / "outputs" / "architecture_study"
        / "wide_relu_mlp" / "class_sweep",
    )
    parser.add_argument(
        "--allow-incomplete", action="store_true",
        help="Plot available seed pairs and label the sample size for each class count.",
    )
    args = parser.parse_args()

    rows_by_count = {class_count: [] for class_count in CLASS_COUNTS}
    missing = []
    for class_count in CLASS_COUNTS:
        for seed in SEEDS:
            seed_dir = args.input_dir / f"classes_{class_count}" / f"seed_{seed:02d}"
            config_path = seed_dir / "run_config.json"
            summary_path = seed_dir / "summary.json"
            missing_files = [path.name for path in (config_path, summary_path) if not path.is_file()]
            if missing_files:
                missing.append(f"{seed_dir.relative_to(args.input_dir)} ({', '.join(missing_files)})")
                continue
            config = json.loads(config_path.read_text())
            summary = json.loads(summary_path.read_text())
            class_names = config["cifar10_class_names_in_output_label_order"]
            if len(class_names) != class_count or config["seed"] != seed or summary["seed"] != seed:
                raise ValueError(f"Unexpected class count or seed in {seed_dir}")
            row = {"classes": class_count, "class_names": ", ".join(class_names), "seed": seed}
            for arm, key in ARM_KEYS.items():
                row.update({f"{arm}_{metric}": summary[key][metric] for metric in METRICS})
            row[ACCURACY_GAP] = 100 * (row["warm_heldout_accuracy"] - row["cold_heldout_accuracy"])
            row[LOSS_GAP] = row["warm_heldout_loss"] - row["cold_heldout_loss"]
            rows_by_count[class_count].append(row)

    rows = [row for group in rows_by_count.values() for row in group]
    if missing:
        missing_details = "\n  ".join(missing)
        message = f"Missing required files under {args.input_dir}:\n  {missing_details}"
        if not rows:
            parser.error(f"No completed seed pairs found. {message}")
        if not args.allow_incomplete:
            parser.error(f"{message}\nUse --allow-incomplete to plot available seed pairs.")
        print(message)

    output_dir = args.input_dir / ("multiseed_partial" if missing else "multiseed")
    output_dir.mkdir(exist_ok=True)
    csv_path = output_dir / "paired_endpoints.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    positions = np.arange(len(CLASS_COUNTS))
    tick_labels = [
        f"{class_count}\n(n={len(group)})" for class_count, group in rows_by_count.items()
    ]
    offsets = np.linspace(-0.14, 0.14, len(SEEDS))
    panels = (
        (ACCURACY_GAP, "Held-out accuracy difference (percentage points)"),
        (LOSS_GAP, "Held-out cross-entropy difference"),
    )
    for ax, (metric, ylabel) in zip(axes, panels):
        dot_x, dot_values = [], []
        mean_x, means = [], []
        sd_x, sd_means, stds = [], [], []
        for position, group in zip(positions, rows_by_count.values()):
            if not group:
                continue
            values = np.asarray([row[metric] for row in group])
            mean = values.mean()
            dot_x.extend(position + offsets[row["seed"]] for row in group)
            dot_values.extend(values)
            mean_x.append(position)
            means.append(mean)
            if len(group) > 1:
                sd_x.append(position)
                sd_means.append(mean)
                stds.append(values.std(ddof=1))
        ax.scatter(dot_x, dot_values, color="#77a6ba", s=18, label="Per-seed difference")
        ax.axhline(0, color="0.45", linewidth=1)
        ax.plot(mean_x, means, "D", color="#123c53", label="Mean")
        if stds:
            ax.errorbar(sd_x, sd_means, yerr=stds, fmt="none", color="#123c53",
                        capsize=4, label="±1 sample SD")
        ax.set(xticks=positions, xticklabels=tick_labels,
               xlabel="Number of CIFAR-10 classes", ylabel=ylabel)
    axes[0].legend(frameon=False)
    title = "Wide ReLU MLP · warm minus cold"
    if missing:
        title += " (partial sweep)"
    fig.suptitle(title)
    plot_path = output_dir / "heldout_gaps.png"
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)
    print(f"csv={csv_path}")
    print(f"plot={plot_path}")


if __name__ == "__main__":
    main()
