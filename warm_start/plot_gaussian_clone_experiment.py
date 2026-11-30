#!/usr/bin/env python3
"""Plot train, synthetic-held-out, and real-held-out metrics for Gaussian runs."""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List


METRICS = (
    ("train_accuracy", "Training accuracy", "Accuracy"),
    ("synthetic_heldout_accuracy", "Synthetic held-out accuracy", "Accuracy"),
    ("real_heldout_accuracy", "Real held-out accuracy", "Accuracy"),
    ("train_loss", "Training cross-entropy", "Cross-entropy"),
    ("synthetic_heldout_loss", "Synthetic held-out cross-entropy", "Cross-entropy"),
    ("real_heldout_loss", "Real held-out cross-entropy", "Cross-entropy"),
)
PHASE_ALIGNMENT_EPOCH = 350
COLD_RUN_EPOCHS = 700


def read_rows(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0])
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    root = script_dir / "outputs" / "synthetic_gaussian"
    rows_by_seed: Dict[int, List[Dict[str, str]]] = {}
    summaries = {}
    for seed in args.seeds:
        seed_dir = root / f"seed_{seed:02d}"
        curves_path = seed_dir / "curves.csv"
        summary_path = seed_dir / "summary.json"
        if not curves_path.is_file():
            raise SystemExit(f"Missing curve file for seed {seed}: {curves_path}")
        if not summary_path.is_file():
            raise SystemExit(f"Missing endpoint summary for seed {seed}: {summary_path}")
        rows_by_seed[seed] = read_rows(curves_path)
        summaries[seed] = json.loads(summary_path.read_text())

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("matplotlib is required; install it in the active environment") from exc

    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharex=False, constrained_layout=True)
    series = (
        ("warm_start", "half_data", "Warm: half-data phase", "#77a9d1", "--", 0),
        ("warm_start", "full_data", "Warm: full-data phase", "#1769aa", "-", 0),
        (
            "cold_start", "full_data", "Cold: full-data training (aligned at 350)",
            "#e87500", "-", PHASE_ALIGNMENT_EPOCH,
        ),
    )

    def get_curves(method: str, phase: str, metric: str):
        by_seed = {}
        for seed, seed_rows in rows_by_seed.items():
            curve = {
                int(row["total_epoch"]): float(row[metric])
                for row in seed_rows
                if row["method"] == method and row["phase"] == phase
            }
            if not curve:
                return [], [], []
            by_seed[seed] = curve
        common_epochs = sorted(set.intersection(*(set(curve) for curve in by_seed.values())))
        means, stds = [], []
        for epoch in common_epochs:
            values = [by_seed[seed][epoch] for seed in args.seeds]
            mean = sum(values) / len(values)
            variance = sum((value - mean) ** 2 for value in values) / max(len(values) - 1, 1)
            means.append(mean)
            stds.append(math.sqrt(variance))
        return common_epochs, means, stds

    for axis, (metric, title, ylabel) in zip(axes.flat, METRICS):
        for method, phase, label, color, linestyle, x_offset in series:
            epochs, means, stds = get_curves(method, phase, metric)
            if not epochs:
                continue
            plot_epochs = [epoch + x_offset for epoch in epochs]
            line, = axis.plot(
                plot_epochs, means, color=color, linestyle=linestyle, label=label
            )
            if len(args.seeds) > 1:
                axis.fill_between(
                    plot_epochs,
                    [mean - std for mean, std in zip(means, stds)],
                    [mean + std for mean, std in zip(means, stds)],
                    color=line.get_color(), alpha=0.15, linewidth=0,
                )
        axis.axvline(
            PHASE_ALIGNMENT_EPOCH, color="0.45", linestyle=":", linewidth=1.2
        )
        axis.set_title(title)
        axis.set_xlabel("Epochs")
        axis.set_ylabel(ylabel)
        axis.set_xlim(0, PHASE_ALIGNMENT_EPOCH + COLD_RUN_EPOCHS)
        axis.grid(alpha=0.25)
        axis.legend(fontsize=8)
        if metric.endswith("accuracy"):
            axis.set_ylim(-0.02, 1.02)

    summary_fields = (
        "train_loss", "train_accuracy", "synthetic_heldout_loss",
        "synthetic_heldout_accuracy", "real_heldout_loss", "real_heldout_accuracy",
    )
    by_seed_rows = []
    for seed, summary in summaries.items():
        for method_key, method_name in (
            ("warm_start_final", "warm_start"),
            ("cold_start_final", "cold_start"),
        ):
            for metric in summary_fields:
                by_seed_rows.append({
                    "seed": seed,
                    "method": method_name,
                    "metric": metric,
                    "value": summary[method_key][metric],
                })
    by_seed_path = root / "summary_by_seed.csv"
    with by_seed_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("seed", "method", "metric", "value"))
        writer.writeheader()
        writer.writerows(by_seed_rows)

    across_rows = []
    for method_name in ("warm_start", "cold_start"):
        for metric in summary_fields:
            values = [
                row["value"] for row in by_seed_rows
                if row["method"] == method_name and row["metric"] == metric
            ]
            mean = sum(values) / len(values)
            variance = sum((value - mean) ** 2 for value in values) / max(len(values) - 1, 1)
            across_rows.append({
                "method": method_name,
                "metric": metric,
                "num_seeds": len(values),
                "mean": mean,
                "std": math.sqrt(variance),
            })
    across_path = root / "summary_across_seeds.csv"
    with across_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=("method", "metric", "num_seeds", "mean", "std")
        )
        writer.writeheader()
        writer.writerows(across_rows)

    fig.suptitle("ResNet-18 on CIFAR-10 Gaussian clone")
    if args.output:
        output_path = args.output
    elif len(args.seeds) == 1:
        output_path = root / f"seed_{args.seeds[0]:02d}" / "metrics.png"
    else:
        output_path = root / "multiseed_metrics.png"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    plt.close(fig)
    print(f"plot={output_path.resolve()}")
    print(f"summary_by_seed={by_seed_path.resolve()}")
    print(f"summary_across_seeds={across_path.resolve()}")


if __name__ == "__main__":
    main()
