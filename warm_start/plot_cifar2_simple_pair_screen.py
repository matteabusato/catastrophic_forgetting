#!/usr/bin/env python3
"""Summarize CIFAR-2 simple-model screening runs by class pair.

The warm-versus-cold comparison is the paired final held-out accuracy
difference (warm-start minus cold-start), not the train-minus-held-out gap.
"""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


CLASS_NAMES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)
KNOWN_PAIRS = {
    "airplane_automobile", "cat_dog", "automobile_truck", "airplane_frog",
}
MODEL_DIRS = {
    "Perceptron": "cifar2_perceptron",
    "Three-layer MLP": "cifar2_three_layer_mlp",
}
SUMMARY_METRICS = (
    "train_accuracy", "heldout_accuracy", "official_test_accuracy",
    "train_loss", "heldout_loss", "official_test_loss",
)


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=here / "outputs")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=[0])
    parser.add_argument(
        "--all-pairs", action="store_true",
        help="Check all 45 pairs, including the four excluded from the unseen screen.",
    )
    return parser.parse_args()


def read_summary(path: Path) -> List[Dict[str, str]]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def mean_std(values: List[float]) -> Tuple[float, float]:
    array = np.asarray(values, dtype=float)
    return float(array.mean()), float(array.std(ddof=1)) if len(array) > 1 else 0.0


def main() -> None:
    args = parse_args()
    run_name = "all_pair_screen" if args.all_pairs else "unseen_pair_screen"
    output_dir = args.output_dir or args.input_root / "cifar2_simple_models" / run_name
    output_dir.mkdir(parents=True, exist_ok=True)

    model_records: Dict[Tuple[str, str, str], List[Dict[str, object]]] = defaultdict(list)
    comparison_records: Dict[Tuple[str, str], List[Dict[str, object]]] = defaultdict(list)
    pair_roots = args.input_root / MODEL_DIRS["Perceptron"]
    if not pair_roots.is_dir():
        raise FileNotFoundError(f"Missing run directory: {pair_roots}")

    pair_names = [f"{a}_{b}" for a, b in combinations(CLASS_NAMES, 2)]
    if not args.all_pairs:
        pair_names = [pair for pair in pair_names if pair not in KNOWN_PAIRS]
    missing = []
    for pair_name in pair_names:
        for seed in args.seeds:
            seed_name = f"seed_{seed:02d}"
            paths = {
                model_name: args.input_root / model_dir / pair_name / seed_name / "summary_by_seed.csv"
                for model_name, model_dir in MODEL_DIRS.items()
            }
            if not all(path.is_file() for path in paths.values()):
                missing.append((pair_name, seed))
                continue
            per_model_rows = {
                model_name: read_summary(path) for model_name, path in paths.items()
            }
            method_rows = {}
            for model_name, rows in per_model_rows.items():
                method_rows[model_name] = {row["method"]: row for row in rows}
            if any(
                not {"warm_start", "cold_start"}.issubset(method_rows[model_name])
                for model_name in MODEL_DIRS
            ):
                missing.append((pair_name, seed))
                continue

            for model_name in MODEL_DIRS:
                warm_acc = float(method_rows[model_name]["warm_start"]["heldout_accuracy"])
                cold_acc = float(method_rows[model_name]["cold_start"]["heldout_accuracy"])
                comparison_records[(model_name, pair_name)].append({
                    "seed": seed,
                    "warm_heldout_accuracy": warm_acc,
                    "cold_heldout_accuracy": cold_acc,
                    "warm_minus_cold_heldout_accuracy": warm_acc - cold_acc,
                })
                for method in ("warm_start", "cold_start"):
                    row = method_rows[model_name][method]
                    record: Dict[str, object] = {
                        "pair": pair_name,
                        "seed": seed,
                        "method": method,
                        "class_a": pair_name.split("_", 1)[0],
                        "class_b": pair_name.split("_", 1)[1],
                    }
                    for metric in SUMMARY_METRICS:
                        record[metric] = float(row[metric])
                    model_records[(model_name, pair_name, method)].append(record)

    aggregate_rows: List[Dict[str, object]] = []
    for (model_name, pair_name, method), records in sorted(model_records.items()):
        aggregate: Dict[str, object] = {
            "model": model_name,
            "pair": pair_name,
            "method": method,
            "n_seeds": len(records),
        }
        for metric in SUMMARY_METRICS:
            mean, std = mean_std([float(record[metric]) for record in records])
            aggregate[f"{metric}_mean"] = mean
            aggregate[f"{metric}_std"] = std
        aggregate_rows.append(aggregate)

    comparison_rows: List[Dict[str, object]] = []
    for (model_name, pair_name), records in sorted(comparison_records.items()):
        aggregate = {
            "model": model_name,
            "pair": pair_name,
            "n_seeds": len(records),
        }
        for metric in (
            "warm_heldout_accuracy",
            "cold_heldout_accuracy",
            "warm_minus_cold_heldout_accuracy",
        ):
            mean, std = mean_std([float(record[metric]) for record in records])
            aggregate[f"{metric}_mean"] = mean
            aggregate[f"{metric}_std"] = std
        comparison_rows.append(aggregate)

    if not aggregate_rows:
        raise FileNotFoundError(
            "No complete pair summaries found. Ensure both architectures "
            "have finished for the requested seeds."
        )

    summary_name = "summary_across_pairs.csv" if args.all_pairs else "summary_across_unseen_pairs.csv"
    summary_path = output_dir / summary_name
    with summary_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(aggregate_rows[0]))
        writer.writeheader()
        writer.writerows(aggregate_rows)

    comparison_path = output_dir / "warm_vs_cold_heldout_accuracy.csv"
    with comparison_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(comparison_rows[0]))
        writer.writeheader()
        writer.writerows(comparison_rows)

    complete_pairs = sorted({key[1] for key in model_records})
    # Rank pairs by the magnitude of the MLP's paired warm-minus-cold effect.
    mlp_deltas = {
        row["pair"]: abs(float(row["warm_minus_cold_heldout_accuracy_mean"]))
        for row in comparison_rows
        if row["model"] == "Three-layer MLP"
    }
    ordered_pairs = sorted(
        complete_pairs, key=lambda pair: mlp_deltas.get(pair, -np.inf), reverse=True
    )

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(18, max(12, 0.42 * len(ordered_pairs))),
                             constrained_layout=True)
    model_names = list(MODEL_DIRS)
    y = np.arange(len(ordered_pairs), dtype=float)
    styles = (("warm_start", "Warm", "#2166AC", -0.16),
              ("cold_start", "Cold", "#E87500", 0.16))

    def get_aggregate(model_name: str, pair: str, method: str):
        return next(
            (row for row in aggregate_rows if row["model"] == model_name
             and row["pair"] == pair and row["method"] == method),
            None,
        )

    for row_index, model_name in enumerate(model_names):
        acc_ax, delta_ax = axes[row_index]
        for method, label, color, offset in styles:
            acc_means, acc_stds = [], []
            for pair in ordered_pairs:
                row = get_aggregate(model_name, pair, method)
                acc_means.append(float(row["heldout_accuracy_mean"]) if row else np.nan)
                acc_stds.append(float(row["heldout_accuracy_std"]) if row else 0.0)
            acc_ax.errorbar(acc_means, y + offset, xerr=acc_stds, fmt="o", ms=4,
                            color=color, capsize=2, label=label)
        delta_means, delta_stds = [], []
        for pair in ordered_pairs:
            row = next(
                (entry for entry in comparison_rows
                 if entry["model"] == model_name and entry["pair"] == pair),
                None,
            )
            delta_means.append(
                float(row["warm_minus_cold_heldout_accuracy_mean"]) if row else np.nan
            )
            delta_stds.append(
                float(row["warm_minus_cold_heldout_accuracy_std"]) if row else 0.0
            )
        delta_ax.errorbar(delta_means, y, xerr=delta_stds, fmt="o", ms=4,
                          color="#542788", capsize=2)
        for ax in (acc_ax, delta_ax):
            ax.set_yticks(y, [pair.replace("_", " vs ") for pair in ordered_pairs])
            ax.grid(axis="x", alpha=0.25)
            ax.set_ylim(len(ordered_pairs) - 0.5, -0.5)
        acc_ax.set_xlim(0.0, 1.0)
        acc_ax.set_xlabel("Held-out accuracy")
        acc_ax.set_title(f"{model_name}: held-out accuracy")
        delta_ax.set_xlim(-1.0, 1.0)
        delta_ax.axvline(0.0, color="0.4", linewidth=1)
        delta_ax.set_xlabel("Warm-start held-out accuracy − cold-start held-out accuracy")
        delta_ax.set_title(f"{model_name}: warm vs cold final held-out accuracy")
        if row_index == 0:
            acc_ax.legend(title="Training method", loc="lower right")

    title = "CIFAR-10 class-pair screen" if args.all_pairs else "Unseen CIFAR-10 class-pair screen"
    seed_note = "error bars show ±1 sample SD" if len(args.seeds) > 1 else "one seed per pair"
    fig.suptitle(
        f"{title} ({len(ordered_pairs)}/{len(pair_names)} pairs; seeds {args.seeds})\n"
        f"Pairs sorted by absolute MLP warm-minus-cold held-out accuracy difference; {seed_note}",
        fontsize=15,
    )
    plot_path = output_dir / f"{run_name}.png"
    fig.savefig(plot_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"plot={plot_path.resolve()}")
    print(f"summary={summary_path.resolve()}")
    print(f"warm_vs_cold_summary={comparison_path.resolve()}")
    print(f"plotted_pairs={len(ordered_pairs)}/{len(pair_names)}")
    if missing:
        print(f"incomplete_pair_seed_entries={len(missing)}")
        for pair, seed in missing[:20]:
            print(f"  incomplete pair={pair} seed={seed}")


if __name__ == "__main__":
    main()
