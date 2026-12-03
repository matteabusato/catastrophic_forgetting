#!/usr/bin/env python3
"""Aggregate and plot the CIFAR-2 perceptron and three-layer MLP runs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np


WARM_HALF_EPOCHS = 350
MODEL_DIRS = {
    "Perceptron": "cifar2_perceptron",
    "Three-layer MLP": "cifar2_three_layer_mlp",
}
METRICS = (
    ("train_accuracy", "Training accuracy", "Accuracy"),
    ("heldout_accuracy", "Held-out accuracy", "Accuracy"),
    ("train_loss", "Training cross-entropy", "Cross-entropy"),
    ("heldout_loss", "Held-out cross-entropy", "Cross-entropy"),
)
SERIES = (
    ("warm_start", "half_data", "#78A9D1", "Warm: half-fit phase", "--"),
    ("warm_start", "full_data", "#2166AC", "Warm: full-fit phase", "-"),
    ("cold_start", "full_data", "#E87500", "Cold: full-fit (aligned at 350)", "-"),
)


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", default="airplane_automobile")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument("--input-root", type=Path, default=script_dir / "outputs")
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def aligned_epoch(row: Dict[str, str]) -> int:
    epoch = int(row["epoch"])
    if row["method"] == "cold_start":
        return WARM_HALF_EPOCHS + epoch
    return epoch


def aggregate_curve(
    rows: Sequence[Dict[str, str]],
    metric: str,
    method: str,
    stage: str,
    seeds: Sequence[int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    values_by_seed: Dict[int, Dict[int, float]] = {}
    for row in rows:
        if row["method"] != method or row["stage"] != stage:
            continue
        seed = int(row["seed"])
        values_by_seed.setdefault(seed, {})[aligned_epoch(row)] = float(row[metric])

    missing = [seed for seed in seeds if seed not in values_by_seed]
    if missing:
        raise ValueError(f"Missing {method}/{stage} curves for seeds {missing}")
    epochs = sorted(set.intersection(*(set(values_by_seed[s]) for s in seeds)))
    if not epochs:
        raise ValueError(f"No common epochs for {method}/{stage}/{metric}")
    matrix = np.asarray([[values_by_seed[s][epoch] for epoch in epochs] for s in seeds])
    mean = matrix.mean(axis=0)
    std = matrix.std(axis=0, ddof=1) if len(seeds) > 1 else np.zeros_like(mean)
    return np.asarray(epochs), mean, std


def main() -> None:
    args = parse_args()
    if not args.seeds:
        raise ValueError("Pass at least one seed")

    curve_rows_by_model: Dict[str, List[Dict[str, str]]] = {}
    summary_rows: List[Dict[str, object]] = []
    for model_name, model_dir in MODEL_DIRS.items():
        run_root = args.input_root / model_dir / args.pair
        model_rows: List[Dict[str, str]] = []
        for seed in args.seeds:
            seed_dir = run_root / f"seed_{seed:02d}"
            curves_path = seed_dir / "curves.csv"
            summary_path = seed_dir / "summary_by_seed.csv"
            if not curves_path.is_file() or not summary_path.is_file():
                raise FileNotFoundError(f"Missing completed run output in {seed_dir}")
            for row in read_csv(curves_path):
                row["seed"] = str(seed)
                model_rows.append(row)
            for row in read_csv(summary_path):
                summary_rows.append({"model": model_name, "seed": seed, **row})
        curve_rows_by_model[model_name] = model_rows

    output_dir = args.output_dir or (
        args.input_root / "cifar2_simple_models" / args.pair / "multiseed"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "summary_by_seed.csv", summary_rows)

    aggregate_rows = []
    for model_name in MODEL_DIRS:
        for method in ("warm_start", "cold_start"):
            selected = [row for row in summary_rows
                        if row["model"] == model_name and row["method"] == method]
            for metric in (
                "heldout_accuracy", "heldout_loss",
                "official_test_accuracy", "official_test_loss",
            ):
                values = np.asarray([float(row[metric]) for row in selected])
                aggregate_rows.append({
                    "model": model_name,
                    "method": method,
                    "metric": metric,
                    "n_seeds": len(values),
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                })
    write_csv(output_dir / "summary_across_seeds.csv", aggregate_rows)

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 4, figsize=(19, 9), constrained_layout=True)
    for row_index, model_name in enumerate(MODEL_DIRS):
        rows = curve_rows_by_model[model_name]
        for col_index, (metric, title, ylabel) in enumerate(METRICS):
            ax = axes[row_index, col_index]
            for method, stage, color, label, linestyle in SERIES:
                x, mean, std = aggregate_curve(rows, metric, method, stage, args.seeds)
                ax.plot(x, mean, color=color, linestyle=linestyle,
                        linewidth=1.4, label=label)
                if "accuracy" in metric:
                    low = np.maximum(0.0, mean - std)
                    high = np.minimum(1.0, mean + std)
                else:
                    low = np.maximum(0.0, mean - std)
                    high = mean + std
                ax.fill_between(x, low, high, color=color, alpha=0.16, linewidth=0)
            ax.axvline(WARM_HALF_EPOCHS, color="0.5", linestyle=":", linewidth=1.2)
            ax.set_title(title)
            ax.set_xlabel("Epochs (cold curve shifted by 350)")
            ax.set_ylabel(ylabel)
            ax.set_xlim(0, 700)
            if "accuracy" in metric:
                ax.set_ylim(0.0, 1.0)
            ax.grid(alpha=0.25)
            if row_index == 0 and col_index == 0:
                ax.legend(fontsize=8)
        axes[row_index, 0].annotate(
            model_name, xy=(-0.27, 0.5), xycoords="axes fraction",
            rotation=90, va="center", ha="center", fontsize=13,
        )

    fig.suptitle(
        f"Simple models on CIFAR-10: {args.pair.replace('_', ' vs ')} ({len(args.seeds)} seeds)\n"
        "Shaded bands show ±1 seed standard deviation; held-out panels use reserved images",
        fontsize=15,
    )
    plot_path = output_dir / "multiseed_metrics.png"
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)
    print(f"plot={plot_path.resolve()}")
    print(f"summary_by_seed={(output_dir / 'summary_by_seed.csv').resolve()}")
    print(f"summary_across_seeds={(output_dir / 'summary_across_seeds.csv').resolve()}")


if __name__ == "__main__":
    main()
