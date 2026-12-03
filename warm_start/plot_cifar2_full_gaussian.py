#!/usr/bin/env python3
"""Aggregate and plot the fixed full-covariance CIFAR-2 Gaussian experiment."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np


METRICS = (
    ("train_accuracy", "Training accuracy", "Accuracy"),
    ("synthetic_heldout_accuracy", "Synthetic held-out accuracy", "Accuracy"),
    ("train_loss", "Training cross-entropy", "Cross-entropy"),
    ("synthetic_heldout_loss", "Synthetic held-out cross-entropy", "Cross-entropy"),
)
PHASE_EPOCHS = 350


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument(
        "--input-dir", type=Path,
        default=here / "outputs" / "cifar2_full_gaussian",
    )
    parser.add_argument("--output-dir", type=Path)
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


def aggregate_curve(rows, metric: str, method: str, seeds, stage: str):
    per_seed = {}
    for row in rows:
        if row["method"] != method or row["stage"] != stage:
            continue
        seed = int(row["seed"])
        epoch = int(row["stage_epoch"])
        x = epoch if stage == "half_data" else PHASE_EPOCHS + epoch
        per_seed.setdefault(seed, {})[x] = float(row[metric])
    available = [seed for seed in seeds if seed in per_seed]
    if not available:
        raise ValueError(f"No curves found for method={method} metric={metric}")
    common_x = sorted(set.intersection(*(set(per_seed[seed]) for seed in available)))
    values = np.asarray([[per_seed[seed][x] for x in common_x] for seed in available])
    mean = values.mean(axis=0)
    std = values.std(axis=0, ddof=1) if len(available) > 1 else np.zeros_like(mean)
    return np.asarray(common_x), mean, std


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir or args.input_dir / "multiseed"
    output_dir.mkdir(parents=True, exist_ok=True)
    all_rows = []
    summary_rows = []
    for seed in args.seeds:
        seed_dir = args.input_dir / f"seed_{seed:02d}"
        curve_path = seed_dir / "curves.csv"
        summary_path = seed_dir / "summary.json"
        if not curve_path.is_file() or not summary_path.is_file():
            raise FileNotFoundError(f"Missing completed seed output: {seed_dir}")
        for row in read_csv(curve_path):
            row["seed"] = str(seed)
            all_rows.append(row)
        summary = json.loads(summary_path.read_text())
        for method in ("warm_start", "cold_start"):
            summary_rows.append({"seed": seed, "method": method, **summary[method]})

    write_csv(output_dir / "summary_by_seed.csv", summary_rows)
    metric_keys = [key for key, _, _ in METRICS]
    across_seed_rows = []
    for method in ("warm_start", "cold_start"):
        method_rows = [r for r in summary_rows if r["method"] == method]
        for metric in metric_keys + ["real_cifar2_test_accuracy", "real_cifar2_test_loss"]:
            vals = np.asarray([float(r[metric]) for r in method_rows])
            across_seed_rows.append({
                "method": method,
                "metric": metric,
                "n_seeds": len(vals),
                "mean": float(vals.mean()),
                "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            })
    write_csv(output_dir / "summary_across_seeds.csv", across_seed_rows)

    title = "CIFAR-2 full empirical Gaussian: ResNet-18"
    config_path = args.input_dir / "data" / "generator_config.json"
    if config_path.is_file():
        config = json.loads(config_path.read_text())
        class_names = config.get("class_names")
        if isinstance(class_names, list) and len(class_names) == 2:
            title = (
                f"CIFAR-2 full empirical Gaussian ({class_names[0]} vs {class_names[1]}): "
                "ResNet-18"
            )

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=False, constrained_layout=True)
    series = (
        ("warm_start", "half_data", "#78A9D1", "Warm: half-data phase", "--"),
        ("warm_start", "full_data", "#2166AC", "Warm: full-data phase", "-"),
        ("cold_start", "full_data", "#E87500", "Cold: full-data from scratch (aligned at 350)", "-"),
    )
    for ax, (metric, title, ylabel) in zip(axes.flat, METRICS):
        for method, stage, color, label, linestyle in series:
            x, mean, std = aggregate_curve(all_rows, metric, method, args.seeds, stage)
            ax.plot(x, mean, color=color, label=label, linestyle=linestyle, linewidth=1.25)
            if "accuracy" in metric:
                low, high = np.maximum(0, mean - std), np.minimum(1, mean + std)
            else:
                low, high = mean - std, mean + std
            ax.fill_between(x, low, high, color=color, alpha=0.17, linewidth=0)
        ax.axvline(PHASE_EPOCHS, color="0.5", linestyle=":", linewidth=1.3)
        ax.set_title(title)
        ax.set_xlabel("Epochs")
        ax.set_ylabel(ylabel)
        ax.set_xlim(0, PHASE_EPOCHS + 700)
        if "accuracy" in metric:
            ax.set_ylim(-0.02, 1.02)
        ax.grid(alpha=0.25)
        ax.legend()
    fig.suptitle(title)
    plot_path = output_dir / "multiseed_metrics.png"
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)
    print(f"plot={plot_path.resolve()}")
    print(f"summary_by_seed={ (output_dir / 'summary_by_seed.csv').resolve() }")
    print(f"summary_across_seeds={ (output_dir / 'summary_across_seeds.csv').resolve() }")


if __name__ == "__main__":
    main()
