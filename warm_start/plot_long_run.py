#!/usr/bin/env python3
"""Plot mean and across-seed spread for long-run CIFAR-10 metrics."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Dict, List


METHODS = ("warm_start", "cold_start", "lr_rewarm")
COLORS = {
    "warm_start": "#1f5f99",
    "cold_start": "#e76f00",
    "lr_rewarm": "#2a9d8f",
}
METRICS = (
    ("train_accuracy", "Training accuracy", "Accuracy"),
    ("heldout_accuracy", "Held-out accuracy", "Accuracy"),
    ("train_loss", "Training cross-entropy", "Cross-entropy"),
    ("heldout_loss", "Held-out cross-entropy", "Cross-entropy"),
)


def read_rows(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def aggregate_complete_histories(
    input_dir: Path, baseline_dir: Path
) -> List[Dict[str, str]]:
    """Merge each continuation with its earlier run, then aggregate seeds."""
    values: Dict[tuple, Dict[str, List[float]]] = {}
    metric_names = (
        "train_accuracy", "heldout_accuracy", "train_loss", "heldout_loss"
    )

    def add_row(method: str, epoch: int, row: Dict[str, str]) -> None:
        bucket = values.setdefault((method, epoch), {m: [] for m in metric_names})
        for metric in metric_names:
            if metric in row:
                bucket[metric].append(float(row[metric]))

    seed_dirs = sorted(input_dir.glob("seed_*"))
    for continuation_seed_dir in seed_dirs:
        seed_name = continuation_seed_dir.name
        baseline_curve = baseline_dir / seed_name / "curves.csv"
        if baseline_curve.is_file():
            for row in read_rows(baseline_curve):
                method = row.get("method")
                epoch = int(row["epoch"])
                if method in ("warm_start", "cold_start"):
                    add_row(method, epoch, row)
                # LR rewarming starts from the same 350-epoch warm half-data
                # trajectory, so include that shared history for the green arm.
                if method == "warm_start" and row.get("stage") == "half_data":
                    add_row("lr_rewarm", epoch, row)

        lr_curve = baseline_dir / seed_name / "lr_rewarm" / "curves.csv"
        if lr_curve.is_file():
            for row in read_rows(lr_curve):
                add_row("lr_rewarm", int(row["epoch"]), row)

        for method in METHODS:
            continuation_curve = continuation_seed_dir / method / "curves.csv"
            if not continuation_curve.is_file():
                continue
            # The continuation counter measures full-data epochs. The x-axis
            # includes the initial half-data warm-up, shared by warm and LR.
            offset = 350 if method in ("warm_start", "lr_rewarm") else 0
            for row in read_rows(continuation_curve):
                add_row(method, int(row["full_data_epoch"]) + offset, row)

    aggregate = []
    for (method, epoch), metrics in sorted(values.items()):
        row = {"method": method, "full_data_epoch": str(epoch)}
        for metric, observations in metrics.items():
            row_mean = sum(observations) / len(observations)
            row[f"{metric}_mean"] = str(row_mean)
            std = (
                math.sqrt(sum((x - row_mean) ** 2 for x in observations) / (len(observations) - 1))
                if len(observations) > 1
                else 0.0
            )
            row[f"{metric}_std"] = str(std)
            row[f"{metric}_num_seeds"] = str(len(observations))
        aggregate.append(row)
    return aggregate


def read_endpoint_summary(path: Path) -> List[Dict[str, str]]:
    """Adapt across-seed endpoint summaries to the plotter's metric schema."""
    endpoint_rows = read_rows(path)
    metrics = {metric for metric, _, _ in METRICS}
    result = []
    for method in METHODS:
        summary = {"method": method, "full_data_epoch": "0"}
        for row in endpoint_rows:
            if row["method"] == method and row["metric"] in metrics:
                metric = row["metric"]
                summary[f"{metric}_mean"] = row["mean"]
                summary[f"{metric}_std"] = row["std"]
                summary[f"{metric}_num_seeds"] = row["num_seeds"]
        if any(key.endswith("_mean") for key in summary):
            result.append(summary)
    return result


def main() -> None:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir", type=Path, default=script_dir / "outputs" / "long_run"
    )
    parser.add_argument(
        "--baseline-dir", type=Path, default=script_dir / "outputs",
        help="Earlier per-seed Figure 1 and LR-rewarm results.",
    )
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument(
        "--train-loss-ymax", type=float, default=0.01,
        help="Upper limit for the zoomed training cross-entropy panel.",
    )
    args = parser.parse_args()

    summary_path = args.input_dir / "trajectory_summary.csv"
    endpoint_only = False
    rows = aggregate_complete_histories(args.input_dir, args.baseline_dir)
    if not rows and summary_path.is_file():
        rows = read_rows(summary_path)
    if not rows:
        endpoint_path = args.input_dir / "summary_across_seeds.csv"
        if endpoint_path.is_file():
            rows = read_endpoint_summary(endpoint_path)
            endpoint_only = True
    if not rows:
        raise SystemExit(
            f"No metric rows or summaries found under {args.input_dir}."
        )

    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise SystemExit("matplotlib is required; install it in the active environment") from exc

    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=False, constrained_layout=True)
    for axis, (metric, title, ylabel) in zip(axes.flat, METRICS):
        if endpoint_only:
            method_rows = [row for row in rows if f"{metric}_mean" in row]
            labels = [row["method"] for row in method_rows]
            means = [float(row[f"{metric}_mean"]) for row in method_rows]
            stds = [float(row[f"{metric}_std"]) for row in method_rows]
            axis.errorbar(range(len(labels)), means, yerr=stds, fmt="o", capsize=4)
            axis.set_xticks(range(len(labels)))
            axis.set_xticklabels(labels, rotation=15)
            axis.set_xlabel("Training arm at saved endpoint")
            axis.set_title(f"{title} (endpoint mean ± std)")
            axis.set_ylabel(ylabel)
            axis.grid(True, alpha=0.25)
            continue
        for method in METHODS:
            method_rows = sorted(
                (row for row in rows if row["method"] == method),
                key=lambda row: int(row["full_data_epoch"]),
            )
            if not method_rows:
                continue
            epochs = [int(row["full_data_epoch"]) for row in method_rows]
            means = [float(row[f"{metric}_mean"]) for row in method_rows]
            stds = [float(row[f"{metric}_std"]) for row in method_rows]
            color = COLORS[method]
            axis.plot(epochs, means, color=color, linewidth=0.8, label=method)
            axis.fill_between(
                epochs,
                [mean - std for mean, std in zip(means, stds)],
                [mean + std for mean, std in zip(means, stds)],
                color=color,
                alpha=0.12,
                linewidth=0,
            )
        axis.set_title(title)
        axis.set_xlabel("Total training epoch")
        axis.set_ylabel(ylabel)
        axis.set_xlim(left=0)
        axis.axvline(350, color="gray", linestyle=":", linewidth=1.3)
        axis.grid(True, alpha=0.25)
        axis.legend()

    # Keep accuracy panels on the full possible range. Zoom the training loss
    # to show small differences once the models fit the training set; leave the
    # held-out loss panel on its full range.
    for axis in (axes[0, 0], axes[0, 1]):
        axis.set_ylim(-0.02, 1.02)
    loss_upper = max(
        float(row.get(f"{metric}_mean", 0.0))
        + float(row.get(f"{metric}_std", 0.0))
        for row in rows
        for metric in ("train_loss", "heldout_loss")
        if f"{metric}_mean" in row
    )
    loss_upper = max(loss_upper * 1.05, 1e-6)
    if args.train_loss_ymax <= 0:
        raise SystemExit("--train-loss-ymax must be positive")
    axes[1, 0].set_ylim(-0.05 * args.train_loss_ymax, args.train_loss_ymax)
    axes[1, 0].set_title("Training cross-entropy (zoomed)")
    axes[1, 1].set_ylim(-0.05 * loss_upper, loss_upper)

    title = (
        "Long-run endpoint metrics across seeds"
        if endpoint_only
        else "Long-run warm, cold, and LR-rewarmed CIFAR-10 runs"
    )
    fig.suptitle(title)
    output_path = args.output or (args.input_dir / "long_run_metrics.png")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=180)
    print(f"plot={output_path.resolve()}")


if __name__ == "__main__":
    main()
