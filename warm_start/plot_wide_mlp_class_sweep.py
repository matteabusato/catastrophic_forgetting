#!/usr/bin/env python3
"""Compare paired wide ReLU MLP endpoints across the CIFAR-10 class sweep."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


CLASS_COUNTS = (10, 8, 6, 4, 2)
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
    args = parser.parse_args()

    rows = []
    for class_count in CLASS_COUNTS:
        for seed in range(5):
            seed_dir = args.input_dir / f"classes_{class_count}" / f"seed_{seed:02d}"
            config = json.loads((seed_dir / "run_config.json").read_text())
            summary = json.loads((seed_dir / "summary.json").read_text())
            class_names = config["cifar10_class_names_in_output_label_order"]
            if len(class_names) != class_count or config["seed"] != seed or summary["seed"] != seed:
                raise ValueError(f"Unexpected class count or seed in {seed_dir}")
            row = {"classes": class_count, "class_names": ", ".join(class_names), "seed": seed}
            for arm, key in ARM_KEYS.items():
                row.update({f"{arm}_{metric}": summary[key][metric] for metric in METRICS})
            row[ACCURACY_GAP] = 100 * (row["warm_heldout_accuracy"] - row["cold_heldout_accuracy"])
            row[LOSS_GAP] = row["warm_heldout_loss"] - row["cold_heldout_loss"]
            rows.append(row)

    output_dir = args.input_dir / "multiseed"
    output_dir.mkdir(exist_ok=True)
    csv_path = output_dir / "paired_endpoints.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout="constrained")
    positions = np.arange(len(CLASS_COUNTS))
    panels = (
        (ACCURACY_GAP, "Held-out accuracy difference (percentage points)"),
        (LOSS_GAP, "Held-out cross-entropy difference"),
    )
    for ax, (metric, ylabel) in zip(axes, panels):
        values = np.asarray([row[metric] for row in rows]).reshape(len(CLASS_COUNTS), 5)
        for seed, offset in enumerate(np.linspace(-0.14, 0.14, 5)):
            ax.scatter(positions + offset, values[:, seed], color="#77a6ba", s=18,
                       label="Per-seed difference" if seed == 0 else None)
        ax.axhline(0, color="0.45", linewidth=1)
        ax.errorbar(positions, values.mean(axis=1), yerr=values.std(axis=1, ddof=1),
                    fmt="D", color="#123c53", capsize=4, label="Mean ± 1 SD")
        ax.set(xticks=positions, xticklabels=CLASS_COUNTS,
               xlabel="Number of CIFAR-10 classes", ylabel=ylabel)
    axes[0].legend(frameon=False)
    fig.suptitle("Wide ReLU MLP · warm minus cold")
    plot_path = output_dir / "heldout_gaps.png"
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)
    print(f"csv={csv_path}")
    print(f"plot={plot_path}")


if __name__ == "__main__":
    main()
