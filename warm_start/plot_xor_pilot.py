#!/usr/bin/env python3
"""Plot Figure 1-style accuracy curves and paired endpoints for the XOR pilot."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


OUTPUT_ROOT = Path(__file__).resolve().parent / "outputs" / "xor_pilot"
PHASES = (
    ("warm_half", "Warm, half data", "#2166ac", "--"),
    ("warm_full", "Warm, full data", "#2166ac", "-"),
    ("cold_full", "Cold, full data", "#e87500", "-"),
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()

    curves = []
    endpoints = []
    for seed in range(5):
        seed_dir = args.input_dir / f"seed_{seed:02d}"
        summary = json.loads((seed_dir / "summary.json").read_text())
        if summary["seed"] != seed:
            raise ValueError(f"Unexpected seed in {seed_dir / 'summary.json'}")
        row = {"seed": seed}
        for arm in ("warm", "cold"):
            for split in ("train", "test"):
                for metric in ("accuracy", "loss"):
                    key = f"{split}_{metric}"
                    row[f"{arm}_{key}"] = summary[f"{arm}_final"][key]
        row["warm_minus_cold_test_accuracy_pp"] = summary["warm_minus_cold_test_accuracy_pp"]
        endpoints.append(row)
        with (seed_dir / "curves.csv").open(newline="") as handle:
            curves.append(list(csv.DictReader(handle)))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    panels = (("train_accuracy", "Full training set"), ("test_accuracy", "Independent test set"))
    for ax, (metric, title) in zip(axes, panels):
        for phase, label, color, linestyle in PHASES:
            phase_curves = [[row for row in rows if row["phase"] == phase] for rows in curves]
            x_by_seed = [[int(row["aligned_updates"]) for row in rows] for rows in phase_curves]
            x = x_by_seed[0]
            if not x or any(seed_x != x for seed_x in x_by_seed):
                raise ValueError(f"Missing or inconsistent evaluation updates for {phase}")
            values = 100 * np.asarray([[float(row[metric]) for row in rows] for rows in phase_curves])
            mean, std = values.mean(axis=0), values.std(axis=0, ddof=1)
            ax.plot(x, mean, color=color, linestyle=linestyle, label=label)
            ax.fill_between(x, np.maximum(0, mean - std), np.minimum(100, mean + std),
                            color=color, alpha=0.16)
        ax.axvline(0, color="0.45", linestyle=":")
        ax.set(title=title, xlabel="Optimizer updates relative to full-data start",
               ylabel="Accuracy (%)", ylim=(0, 101))
    axes[0].legend(frameon=False)
    fig.suptitle("Gaussian XOR warm-start pilot · mean ± 1 SD across 5 seeds")

    output_dir = args.input_dir / "multiseed"
    output_dir.mkdir(exist_ok=True)
    plot_path = output_dir / "train_test_accuracy.png"
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)
    csv_path = output_dir / "paired_endpoints.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(endpoints[0]))
        writer.writeheader()
        writer.writerows(endpoints)
    gaps = np.asarray([row["warm_minus_cold_test_accuracy_pp"] for row in endpoints])
    print(f"Mean warm minus cold test accuracy: {gaps.mean():+.2f} pp (SD {gaps.std(ddof=1):.2f} pp)")
    print(f"plot={plot_path}\ncsv={csv_path}")


if __name__ == "__main__":
    main()
