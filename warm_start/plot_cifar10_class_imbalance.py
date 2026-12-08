#!/usr/bin/env python3
"""Compare the four five-seed CIFAR-10 ResNet-18 class-imbalance arrays."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


CONDITIONS = (
    ("3279101", "Baseline (50% per class)"),
    ("3279107", "Cats 0%, dogs 100%"),
    ("3279108", "Five classes at 0%, five at 100%"),
    ("3279111", "Five classes at 25%, five at 75%"),
)
CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)
SEEDS = range(5)
EPOCHS = 350
PHASES = (("warm", "warmup"), ("warm", "full"), ("cold", "full"))
OVERALL = (
    ("train_accuracy", "Training accuracy"), ("train_loss", "Training cross-entropy"),
    ("heldout_accuracy", "Held-out accuracy"), ("heldout_loss", "Held-out cross-entropy"),
)
METRIC_KEYS = tuple(key for key, _ in OVERALL) + tuple(
    f"{split}_accuracy_{name}" for split in ("train", "heldout") for name in CLASSES
)
METRIC_INDEX = {key: index for index, key in enumerate(METRIC_KEYS)}
EPOCH_LABEL = "Epoch"


def load_seed(path: Path, seed: int) -> np.ndarray:
    """Return phase × epoch × metric values for one complete paired run."""
    with path.open(newline="") as handle:
        reader = csv.DictReader(handle)
        missing = set(METRIC_KEYS + ("seed", "method", "stage", "stage_epoch")) - set(reader.fieldnames or ())
        if missing:
            raise ValueError(f"{path} is missing columns: {', '.join(sorted(missing))}")
        rows = {}
        for row in reader:
            key = (row["method"], row["stage"], int(row["stage_epoch"]))
            if int(row["seed"]) != seed or key in rows:
                raise ValueError(f"{path} has an unexpected seed or duplicate row at {key}")
            rows[key] = [float(row[metric]) for metric in METRIC_KEYS]

    expected_keys = [(*phase, epoch) for phase in PHASES for epoch in range(1, EPOCHS + 1)]
    if rows.keys() != set(expected_keys):
        raise ValueError(f"{path} must contain epochs 1–{EPOCHS} for all three phases")
    return np.asarray([rows[key] for key in expected_keys]).reshape(len(PHASES), EPOCHS, -1)


def draw_metric(ax, values: np.ndarray, key: str) -> None:
    series = values[:, :, :, METRIC_INDEX[key]]
    warm_epochs = np.arange(1, 2 * EPOCHS + 1)
    for samples, x, label, color, style in (
        (np.concatenate((series[:, 0], series[:, 1]), axis=1),
         warm_epochs, "Warm start", "tab:blue", "-"),
        (series[:, 2], warm_epochs[EPOCHS:], "Cold start", "tab:orange", "--"),
    ):
        ax.plot(x, samples.T, color=color, alpha=0.15, linewidth=0.7, linestyle=style)
        valid = np.isfinite(samples)
        counts = valid.sum(axis=0)
        averages = np.divide(
            np.where(valid, samples, 0).sum(axis=0), counts,
            out=np.full(len(x), np.nan), where=counts > 0,
        )
        ax.plot(x, averages, color=color, linestyle=style, label=f"{label} mean")

    ax.axvline(EPOCHS, color="0.55", linewidth=0.8)
    ax.grid(False, which="both")
    ax.set_xticks(np.linspace(0, 2 * EPOCHS, 5))
    ax.set_xlim(0, 2 * EPOCHS)
    if "accuracy" in key:
        ax.set_yticks(np.linspace(0, 1, 6))
        ax.set_ylim(-0.03, 1.03)


def plot_overall(output_dir: Path, results: dict[str, np.ndarray]) -> None:
    fig, axes = plt.subplots(
        len(CONDITIONS), len(OVERALL), figsize=(15, 11),
        constrained_layout=True,
    )
    for row_axes, (job, label) in zip(axes, CONDITIONS):
        for ax, (key, _) in zip(row_axes, OVERALL):
            draw_metric(ax, results[job], key)
        row_axes[0].set_ylabel(label)
    for ax, (_, label) in zip(axes[0], OVERALL):
        ax.set_title(label)
    axes[0, 0].legend(frameon=False, loc="lower right")
    fig.supxlabel(EPOCH_LABEL)
    fig.suptitle("CIFAR-10 ResNet-18 · overall metrics across five seeds")
    fig.savefig(output_dir / "overall_metrics.png", dpi=160)
    plt.close(fig)


def plot_condition_overall(output_dir: Path, job: str, label: str, values: np.ndarray) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for ax, (key, metric_label) in zip(axes.flat, OVERALL):
        draw_metric(ax, values, key)
        ax.set_title(metric_label)
    axes[0, 0].legend(frameon=False, loc="lower right")
    fig.supxlabel(EPOCH_LABEL)
    fig.suptitle(f"Overall accuracy and loss · {label}")
    fig.savefig(output_dir / f"job_{job}_overall_metrics.png", dpi=160)
    plt.close(fig)


def plot_classes(output_dir: Path, job: str, label: str, values: np.ndarray) -> None:
    for split, title in (("train", "Training"), ("heldout", "Held-out")):
        fig, axes = plt.subplots(
            2, 5, figsize=(16, 6), constrained_layout=True,
        )
        for ax, name in zip(axes.flat, CLASSES):
            draw_metric(ax, values, f"{split}_accuracy_{name}")
            ax.set_title(name.capitalize())
        axes[0, 0].legend(frameon=False, loc="lower right")
        fig.supylabel("Accuracy")
        fig.supxlabel(EPOCH_LABEL)
        fig.suptitle(f"{title} accuracy by class · {label}")
        fig.savefig(output_dir / f"job_{job}_{split}_class_accuracy.png", dpi=160)
        plt.close(fig)


def write_endpoints(path: Path, results: dict[str, np.ndarray]) -> None:
    fields = (
        "job_id", "condition", "seed", "full_fit_epoch", "metric", "unit",
        "warm", "cold", "warm_minus_cold", "difference_unit",
    )
    with path.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(fields)
        for job, label in CONDITIONS:
            for seed in SEEDS:
                warm, cold = results[job][seed, 1:, -1, :]
                for key, warm_value, cold_value in zip(METRIC_KEYS, warm, cold):
                    accuracy = "accuracy" in key
                    difference = warm_value - cold_value
                    writer.writerow((
                        job, label, seed, EPOCHS, key,
                        "fraction" if accuracy else "cross-entropy", warm_value, cold_value,
                        difference * 100 if accuracy else difference,
                        "percentage points" if accuracy else "cross-entropy",
                    ))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    default_input = Path(__file__).resolve().parent / "outputs" / "cifar10_class_imbalance"
    parser.add_argument("--input-dir", type=Path, default=default_input, help="Parent of the job_* directories.")
    parser.add_argument("--output-dir", type=Path, help="Defaults to INPUT_DIR/comparison.")
    args = parser.parse_args()

    inputs = {
        job: [args.input_dir / f"job_{job}" / f"seed_{seed:02d}" / "curves.csv" for seed in SEEDS]
        for job, _ in CONDITIONS
    }
    missing = [str(path) for paths in inputs.values() for path in paths if not path.is_file()]
    if missing:
        parser.error("Missing seed curves:\n  " + "\n  ".join(missing))
    try:
        results = {
            job: np.stack([load_seed(path, seed) for seed, path in zip(SEEDS, paths)])
            for job, paths in inputs.items()
        }
    except ValueError as error:
        parser.error(str(error))

    output_dir = args.output_dir or args.input_dir / "comparison"
    output_dir.mkdir(parents=True, exist_ok=True)
    plot_overall(output_dir, results)
    for job, label in CONDITIONS:
        plot_condition_overall(output_dir, job, label, results[job])
        plot_classes(output_dir, job, label, results[job])
    write_endpoints(output_dir / "paired_endpoints.csv", results)
    print(f"Wrote plots and paired endpoints for 4 conditions × 5 seeds to {output_dir.resolve()}")


if __name__ == "__main__":
    main()
