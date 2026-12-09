#!/usr/bin/env python3
"""Train one CIFAR-10 learning-rate/seed pair or plot the sweep endpoints."""

from __future__ import annotations

import argparse
import csv
import math
import os
from pathlib import Path
from statistics import mean

from run_cifar10_class_imbalance import CLASSES, EPOCHS_PER_WARM_STAGE, NUM_SEEDS, SCRIPT_DIR, run_experiment


LEARNING_RATES = (
    "0.1", "0.07", "0.05", "0.02", "0.01", "0.007", "0.005", "0.002",
    "0.001", "0.0007", "0.0005", "0.0002", "0.0001",
)
ENDPOINT_PANELS = (
    ("train_accuracy", "Training accuracy"), ("train_loss", "Training cross-entropy"),
    ("heldout_accuracy", "Held-out accuracy"), ("heldout_loss", "Held-out cross-entropy"),
)
METRICS = tuple(metric for metric, _ in ENDPOINT_PANELS)
GAP_FIELDS = (
    "warm_accuracy_gap_pp", "cold_accuracy_gap_pp",
    "warm_ce_gap", "cold_ce_gap",
    "warm_minus_cold_heldout_accuracy_pp", "warm_minus_cold_heldout_ce",
)
ENDPOINT_FIELDS = tuple(f"{arm}_{metric}" for arm in ("warm", "cold") for metric in METRICS)


def seed_directory(run_dir: Path, rate: str, seed: int) -> Path:
    return run_dir / f"lr_{rate}" / f"seed_{seed:02d}"


def read_pair(run_dir: Path, rate: str, seed: int) -> dict:
    result = {"learning_rate": rate, "seed": seed, "status": "missing"}
    curves_path = seed_directory(run_dir, rate, seed) / "curves.csv"
    if not curves_path.is_file():
        return result
    with curves_path.open(newline="") as handle:
        endpoints = {
            row["method"]: row
            for row in csv.DictReader(handle)
            if row["stage"] == "full" and row["stage_epoch"] == str(EPOCHS_PER_WARM_STAGE)
        }
    if endpoints.keys() != {"warm", "cold"}:
        result["status"] = "incomplete"
        return result

    warm, cold = ({key: float(endpoints[arm][key]) for key in METRICS} for arm in ("warm", "cold"))
    result.update({f"warm_{key}": value for key, value in warm.items()})
    result.update({f"cold_{key}": value for key, value in cold.items()})
    if not all(math.isfinite(value) for record in (warm, cold) for value in record.values()):
        result["status"] = "nonfinite"
        return result

    result.update(
        status="complete",
        warm_accuracy_gap_pp=100 * (warm["train_accuracy"] - warm["heldout_accuracy"]),
        cold_accuracy_gap_pp=100 * (cold["train_accuracy"] - cold["heldout_accuracy"]),
        warm_ce_gap=warm["heldout_loss"] - warm["train_loss"],
        cold_ce_gap=cold["heldout_loss"] - cold["train_loss"],
        warm_minus_cold_heldout_accuracy_pp=100 * (warm["heldout_accuracy"] - cold["heldout_accuracy"]),
        warm_minus_cold_heldout_ce=warm["heldout_loss"] - cold["heldout_loss"],
    )
    return result


def plot_sweep(run_dir: Path) -> None:
    if not run_dir.is_dir():
        raise SystemExit(f"Sweep directory does not exist: {run_dir}")
    rows = [read_pair(run_dir, rate, seed) for rate in LEARNING_RATES for seed in range(NUM_SEEDS)]
    summary_path = run_dir / "lr_sweep_by_seed.csv"
    with summary_path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=("learning_rate", "seed", "status", *ENDPOINT_FIELDS, *GAP_FIELDS)
        )
        writer.writeheader()
        writer.writerows(rows)

    completed = [row for row in rows if row["status"] == "complete"]
    if not completed:
        raise SystemExit(f"No finite, completed pairs to plot. See {summary_path}.")
    for rate in LEARNING_RATES:
        count = sum(row["learning_rate"] == rate for row in completed)
        print(f"lr={rate} complete_pairs={count}/{NUM_SEEDS}")

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for ax in axes.flat:
        ax.axhline(0, color="0.65", linewidth=0.8)

    def draw(ax, field, label, color):
        rates = LEARNING_RATES[::-1]
        ax.set_xscale("log")
        ax.set_xlim(float(rates[0]) / 1.12, float(rates[-1]) * 1.12)
        ax.grid(False, which="both")
        ax.scatter(
            [float(row["learning_rate"]) for row in completed],
            [row[field] for row in completed],
            color=color, alpha=0.3, s=18,
        )
        averages = []
        for rate in rates:
            values = [row[field] for row in completed if row["learning_rate"] == rate]
            averages.append(mean(values) if values else math.nan)
        ax.plot(list(map(float, rates)), averages, color=color, marker="o", label=label)

    draw(axes[0, 0], "warm_accuracy_gap_pp", "Warm start", "tab:blue")
    draw(axes[0, 0], "cold_accuracy_gap_pp", "Cold start", "tab:orange")
    draw(axes[0, 1], "warm_ce_gap", "Warm start", "tab:blue")
    draw(axes[0, 1], "cold_ce_gap", "Cold start", "tab:orange")
    draw(axes[1, 0], "warm_minus_cold_heldout_accuracy_pp", "Paired mean", "tab:purple")
    draw(axes[1, 1], "warm_minus_cold_heldout_ce", "Paired mean", "tab:purple")
    axes[0, 0].set(title="Training minus held-out accuracy", ylabel="Percentage points")
    axes[0, 1].set(title="Held-out minus training cross-entropy", ylabel="Cross-entropy")
    axes[1, 0].set(title="Warm minus cold held-out accuracy", ylabel="Percentage points")
    axes[1, 1].set(title="Warm minus cold held-out cross-entropy", ylabel="Cross-entropy")
    axes[0, 0].legend(frameon=False)
    fig.supxlabel("Adam learning rate")
    title = (
        f"CIFAR-10 ResNet-18 at full-fit epoch {EPOCHS_PER_WARM_STAGE} "
        f"({len(completed)}/{len(rows)} pairs)"
    )
    fig.suptitle(title)
    gaps_path = run_dir / "lr_sweep_gaps.png"
    fig.savefig(gaps_path, dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for ax, (metric, label) in zip(axes.flat, ENDPOINT_PANELS):
        draw(ax, f"warm_{metric}", "Warm start", "tab:blue")
        draw(ax, f"cold_{metric}", "Cold start", "tab:orange")
        ax.set_title(label)
        if "accuracy" in metric:
            ax.set_ylim(-0.03, 1.03)
    axes[0, 0].legend(frameon=False)
    fig.supxlabel("Adam learning rate")
    fig.suptitle(title)
    endpoint_path = run_dir / "lr_sweep_endpoints.png"
    fig.savefig(endpoint_path, dpi=160)
    plt.close(fig)
    print(f"summary={summary_path}\nplot={gaps_path}\nplot={endpoint_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--task-id", type=int, metavar="INDEX", help="Slurm array task ID from 0 to 64.")
    mode.add_argument("--plot-sweep", action="store_true", help="Summarize completed seed pairs.")
    parser.add_argument("--run-dir", type=Path, required=True, help="Directory shared across the sweep.")
    parser.add_argument(
        "--data-root", type=Path,
        default=Path(os.environ.get("CIFAR10_ROOT", SCRIPT_DIR / "data")),
    )
    args = parser.parse_args()
    if args.plot_sweep:
        plot_sweep(args.run_dir)
        return
    if not 0 <= args.task_id < NUM_SEEDS * len(LEARNING_RATES):
        parser.error(f"--task-id must be between 0 and {NUM_SEEDS * len(LEARNING_RATES) - 1}")
    rate_index, seed = divmod(args.task_id, NUM_SEEDS)
    rate = LEARNING_RATES[rate_index]
    run_experiment(
        seed=seed,
        data_root=args.data_root,
        output_dir=seed_directory(args.run_dir, rate, seed),
        multipliers=dict.fromkeys(CLASSES, 1.0),
        learning_rate=float(rate),
    )


if __name__ == "__main__":
    main()
