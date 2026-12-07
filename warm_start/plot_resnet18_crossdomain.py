#!/usr/bin/env python3
"""Plot multiseed ResNet-18 curves from the CIFAR-2/MNIST runs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List

import numpy as np


WARM_PHASE_EPOCHS = 350
CIFAR_CLASS_NAMES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)
SERIES = (
    ("warm_start", "half_data", "#78A9D1", "--"),
    ("warm_start", "full_data", "#2166AC", "-"),
    ("cold_start", "full_data", "#E87500", "-"),
)


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=("mnist", "cifar10_two_class"), default="mnist")
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument(
        "--evaluation-kind",
        choices=("heldout", "legacy_full_train"),
        default=None,
        help=(
            "Label the per-epoch evaluation curves as held-out or legacy full-training-set. "
            "Defaults to legacy_full_train for MNIST and heldout for CIFAR-2."
        ),
    )
    parser.add_argument(
        "--input-dir", type=Path, default=None,
        help="Run root, e.g. outputs/resnet18_mnist or outputs/resnet18_mnist_fixed.",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument(
        "--heldout-accuracy-only", action="store_true",
        help="Save a standalone heldout_accuracy.png for a CIFAR-10 two-class run.",
    )
    args = parser.parse_args()
    if args.heldout_accuracy_only and (
        args.task != "cifar10_two_class" or args.evaluation_kind == "legacy_full_train"
    ):
        parser.error("--heldout-accuracy-only requires a CIFAR-10 two-class run with held-out evaluation")
    return args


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


def phase_x(row: Dict[str, str], method: str, stage: str) -> int:
    epoch = int(row["epoch"])
    if method == "warm_start" and stage == "half_data":
        return epoch
    if method == "warm_start":
        return WARM_PHASE_EPOCHS + (epoch - WARM_PHASE_EPOCHS)
    return WARM_PHASE_EPOCHS + epoch


def aggregate_curve(rows, metric: str, method: str, stage: str, seeds):
    per_seed = {}
    for row in rows:
        if row["method"] != method or row["stage"] != stage:
            continue
        seed = int(row["seed"])
        x = phase_x(row, method, stage)
        per_seed.setdefault(seed, {})[x] = float(row[metric])
    missing = [seed for seed in seeds if seed not in per_seed]
    if missing:
        raise ValueError(f"Missing {method}/{stage} curve data for seeds {missing}")
    common_x = sorted(set.intersection(*(set(per_seed[seed]) for seed in seeds)))
    values = np.asarray([[per_seed[seed][x] for x in common_x] for seed in seeds])
    mean = values.mean(axis=0)
    std = values.std(axis=0, ddof=1) if len(seeds) > 1 else np.zeros_like(mean)
    return np.asarray(common_x), mean, std


def main() -> None:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    default_roots = {
        "mnist": "resnet18_mnist",
        "cifar10_two_class": "resnet18_cifar2_fixed",
    }
    input_dir = args.input_dir or script_dir / "outputs" / default_roots[args.task]
    evaluation_kind = args.evaluation_kind or (
        "legacy_full_train" if args.task == "mnist" else "heldout"
    )
    legacy_evaluation = evaluation_kind == "legacy_full_train"
    mnist_heldout = args.task == "mnist" and not legacy_evaluation
    accuracy_only = args.heldout_accuracy_only
    output_name = "multiseed_legacy_plot" if legacy_evaluation else "multiseed_plot"
    output_dir = args.output_dir or input_dir / output_name
    output_dir.mkdir(parents=True, exist_ok=True)

    eval_prefix = "Legacy full-training-set evaluation" if legacy_evaluation else "Held-out"
    metrics = (
        ("train_accuracy", "Training accuracy", "Accuracy"),
        ("heldout_accuracy", f"{eval_prefix} accuracy", "Accuracy"),
        ("train_loss", "Training cross-entropy", "Cross-entropy"),
        ("heldout_loss", f"{eval_prefix} cross-entropy", "Cross-entropy"),
    )

    curve_rows = []
    summary_rows = []
    for seed in args.seeds:
        seed_dir = input_dir / f"seed_{seed:02d}"
        curves_path = seed_dir / "curves.csv"
        summary_path = seed_dir / "summary.json"
        if not curves_path.is_file() or (not accuracy_only and not summary_path.is_file()):
            raise FileNotFoundError(f"Missing completed run output in {seed_dir}")
        rows = read_csv(curves_path)
        for row in rows:
            row["seed"] = str(seed)
        curve_rows.extend(rows)
        if accuracy_only:
            continue
        for result in json.loads(summary_path.read_text()):
            summary_row = {
                "seed": seed,
                "method": result["method"],
                "official_test_loss": result["official_test_loss"],
                "official_test_accuracy": result["official_test_accuracy"],
            }
            summary_row[f"{evaluation_kind}_loss"] = result["final_heldout_loss"]
            summary_row[f"{evaluation_kind}_accuracy"] = result["final_heldout_accuracy"]
            summary_rows.append(summary_row)

    import matplotlib.pyplot as plt

    if accuracy_only:
        fig, ax = plt.subplots(figsize=(8, 4.5), constrained_layout=True)
        panels = [(ax, (
            "heldout_accuracy", "Held out accuracy of ResNet-18 on 2 classes", "Held-out accuracy",
        ))]
    else:
        write_csv(output_dir / "summary_by_seed.csv", summary_rows)
        fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
        if mnist_heldout:
            axes[1, 1].sharey(axes[1, 0])
        panels = zip(axes.flat, metrics)
    if mnist_heldout or accuracy_only:
        labels = ("Warm: half-fit phase", "Warm: full-fit phase", "Cold: full-fit phase")
    else:
        labels = (
            "Warm: half-data phase",
            "Warm: full-data phase",
            "Cold: full-data from scratch (aligned at 350)",
        )
    for ax, (metric, title, ylabel) in panels:
        for (method, stage, color, linestyle), label in zip(SERIES, labels):
            x, mean, std = aggregate_curve(curve_rows, metric, method, stage, args.seeds)
            ax.plot(x, mean, color=color, linestyle=linestyle, linewidth=1.25, label=label)
            if "accuracy" in metric:
                lower = np.maximum(0.0, mean - std)
                upper = np.minimum(1.0, mean + std)
            else:
                lower, upper = np.maximum(0.0, mean - std), mean + std
            ax.fill_between(x, lower, upper, color=color, alpha=0.17, linewidth=0)
        ax.axvline(WARM_PHASE_EPOCHS, color="0.5", linestyle=":", linewidth=1.3)
        ax.set_title(title)
        ax.set_xlabel("Epochs")
        ax.set_ylabel(ylabel)
        ax.set_xlim(0, 700)
        if "accuracy" in metric:
            ax.set_ylim(-0.02, 1.02)
        if mnist_heldout or accuracy_only:
            ax.grid(False, which="both")
        else:
            ax.grid(alpha=0.25)
        ax.legend()

    if accuracy_only:
        plot_path = output_dir / "heldout_accuracy.png"
        fig.savefig(plot_path, dpi=180)
        plt.close(fig)
        print(f"plot={plot_path.resolve()}")
        return

    if args.task == "cifar10_two_class":
        config_path = input_dir / "seed_00" / "run_config.json"
        if config_path.is_file():
            run_config = json.loads(config_path.read_text())
            pair_names = run_config.get("selected_cifar_class_names")
            if not pair_names:
                pair_names = [
                    CIFAR_CLASS_NAMES[class_id]
                    for class_id in run_config["selected_cifar_class_ids"]
                ]
            title_task = f"CIFAR-10: {pair_names[0]} vs {pair_names[1]}"
        else:
            title_task = "CIFAR-10 two-class"
    else:
        title_task = "MNIST"
    subtitle = (
        "Evaluation panels use the full training set; they are not held-out metrics"
        if legacy_evaluation else "Evaluation panels use the reserved held-out split"
    )
    if mnist_heldout:
        fig.suptitle("ResNet-18 on MNIST")
    else:
        fig.suptitle(f"ResNet-18 on {title_task}: five seeds\n{subtitle}")
    plot_path = output_dir / "multiseed_metrics.png"
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)
    print(f"plot={plot_path.resolve()}")
    print(f"summary_by_seed={(output_dir / 'summary_by_seed.csv').resolve()}")


if __name__ == "__main__":
    main()
