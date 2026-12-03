#!/usr/bin/env python3
"""Plot official-test endpoints from the earlier ResNet-18 MNIST runs.

The epoch-level evaluation values in these runs use the full MNIST training
set. This script deliberately reads only official_test_accuracy and
official_test_loss from each seed's summary.json.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np


METHODS = (
    ("warm_start", "Warm start (350 half-data + 350 full-data)", "#2166AC"),
    ("cold_start", "Cold start (350 full-data)", "#E87500"),
)
METRICS = (
    ("official_test_accuracy", "Official MNIST test accuracy", "Accuracy"),
    ("official_test_loss", "Official MNIST test cross-entropy", "Cross-entropy"),
)


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir", type=Path,
        default=script_dir / "outputs" / "resnet18_mnist",
        help="Earlier MNIST output root (not resnet18_mnist_fixed).",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    if not args.seeds:
        raise ValueError("Pass at least one seed")
    output_dir = args.output_dir or args.input_dir / "official_test_plot"
    output_dir.mkdir(parents=True, exist_ok=True)

    rows: List[Dict[str, object]] = []
    for seed in args.seeds:
        summary_path = args.input_dir / f"seed_{seed:02d}" / "summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError(f"Missing completed seed summary: {summary_path}")
        summary = json.loads(summary_path.read_text())
        for result in summary:
            method = result["method"]
            if method not in {item[0] for item in METHODS}:
                continue
            if "official_test_accuracy" not in result or "official_test_loss" not in result:
                raise ValueError(f"Missing official-test metrics in {summary_path}: {method}")
            rows.append({
                "seed": seed,
                "method": method,
                "official_test_accuracy": float(result["official_test_accuracy"]),
                "official_test_loss": float(result["official_test_loss"]),
            })

    by_seed_path = output_dir / "official_test_by_seed.csv"
    write_csv(by_seed_path, rows)

    summary_rows: List[Dict[str, object]] = []
    for metric, _, _ in METRICS:
        values_by_method = {
            method: np.asarray(
                [float(row[metric]) for row in rows if row["method"] == method],
                dtype=float,
            )
            for method, *_ in METHODS
        }
        for method, *_ in METHODS:
            values = values_by_method[method]
            if len(values) != len(args.seeds):
                raise ValueError(
                    f"Expected {len(args.seeds)} {method} values for {metric}; found {len(values)}"
                )
            summary_rows.append({
                "method": method,
                "metric": metric,
                "n_seeds": len(values),
                "mean": float(values.mean()),
                "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
            })

        warm_by_seed = {
            int(row["seed"]): float(row[metric])
            for row in rows if row["method"] == "warm_start"
        }
        cold_by_seed = {
            int(row["seed"]): float(row[metric])
            for row in rows if row["method"] == "cold_start"
        }
        paired = [warm_by_seed[seed] - cold_by_seed[seed] for seed in args.seeds]
        summary_rows.append({
            "method": "warm_minus_cold_paired",
            "metric": metric,
            "n_seeds": len(paired),
            "mean": float(np.mean(paired)),
            "std": float(np.std(paired, ddof=1)) if len(paired) > 1 else 0.0,
        })

    summary_path = output_dir / "official_test_summary.csv"
    write_csv(summary_path, summary_rows)

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    x_by_method = {"warm_start": 0, "cold_start": 1}
    rng = np.random.RandomState(24)
    for ax, (metric, title, ylabel) in zip(axes, METRICS):
        warm_by_seed = {
            int(row["seed"]): float(row[metric])
            for row in rows if row["method"] == "warm_start"
        }
        cold_by_seed = {
            int(row["seed"]): float(row[metric])
            for row in rows if row["method"] == "cold_start"
        }
        for seed in args.seeds:
            ax.plot(
                [0, 1], [warm_by_seed[seed], cold_by_seed[seed]],
                color="0.65", alpha=0.6, linewidth=0.9, zorder=1,
            )
        for method, label, color in METHODS:
            values = np.asarray([
                float(row[metric]) for row in rows if row["method"] == method
            ])
            x = x_by_method[method]
            jitter = rng.uniform(-0.035, 0.035, size=len(values))
            ax.scatter(x + jitter, values, color=color, alpha=0.8, s=40, label=label, zorder=3)
            mean = float(values.mean())
            std = float(values.std(ddof=1)) if len(values) > 1 else 0.0
            ax.errorbar(x, mean, yerr=std, fmt="D", color="black", capsize=5,
                        markersize=6, label=f"{label}: mean ± 1 SD", zorder=4)
        ax.set_xticks([0, 1], ["Warm start", "Cold start"])
        ax.set_title(title)
        ax.set_ylabel(ylabel)
        if metric == "official_test_accuracy":
            ax.set_ylim(0.0, 1.0)
        ax.grid(axis="y", alpha=0.25)
        ax.legend(fontsize=8)

    fig.suptitle(
        f"Earlier ResNet-18 MNIST runs: official-test endpoints ({len(args.seeds)} seeds)\n"
        "Only final official test metrics are plotted; full-training-set epoch evaluations are excluded",
        fontsize=13,
    )
    plot_path = output_dir / "official_test_endpoints.png"
    fig.savefig(plot_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"plot={plot_path.resolve()}")
    print(f"by_seed={by_seed_path.resolve()}")
    print(f"summary={summary_path.resolve()}")


if __name__ == "__main__":
    main()
