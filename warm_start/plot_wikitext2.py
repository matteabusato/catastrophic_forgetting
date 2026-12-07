#!/usr/bin/env python3
"""Plot WikiText-2 warm/cold decoder runs from one or more seeds."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np


METRICS = (
    ("train_monitor_cross_entropy", "Training cross-entropy", "Cross-entropy"),
    ("validation_cross_entropy", "Validation cross-entropy", "Cross-entropy"),
    ("validation_perplexity", "Validation perplexity", "Perplexity"),
    ("validation_token_accuracy", "Validation token accuracy", "Accuracy"),
)
SERIES = (
    ("warm_start", "half_data", "#78A9D1", "Warm: half-fit phase", "--"),
    ("warm_start", "full_data", "#2166AC", "Warm: full-fit phase", "-"),
    ("cold_start", "full_data", "#E87500", "Cold: full-fit phase", "-"),
)


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=here / "outputs" / "wikitext2")
    parser.add_argument("--seeds", nargs="+", type=int, default=None,
                        help="Defaults to all seed_XX directories containing summaries")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--x-max", type=int, help="Show optimizer updates from 0 to this value.")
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


def discover_seeds(input_dir: Path) -> List[int]:
    seeds = []
    for seed_dir in sorted(input_dir.glob("seed_[0-9][0-9]")):
        if (seed_dir / "curves.csv").is_file() and (seed_dir / "summary.json").is_file():
            seeds.append(int(seed_dir.name.split("_")[-1]))
    return seeds


def aggregate_curve(
    rows: Sequence[Dict[str, str]], metric: str, method: str, stage: str,
    seeds: Sequence[int], transition_update: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    per_seed: Dict[int, Dict[int, float]] = {}
    for row in rows:
        if row["method"] != method or row["stage"] != stage:
            continue
        seed = int(row["seed"])
        update = int(row["update"])
        x = update + transition_update if method == "cold_start" else update
        per_seed.setdefault(seed, {})[x] = float(row[metric])
    available = [seed for seed in seeds if seed in per_seed]
    if not available:
        raise ValueError(f"No points for {method}/{stage}/{metric}")
    common_x = sorted(set.intersection(*(set(per_seed[seed]) for seed in available)))
    values = np.asarray([[per_seed[seed][x] for x in common_x] for seed in available])
    mean = values.mean(axis=0)
    std = values.std(axis=0, ddof=1) if len(available) > 1 else np.zeros_like(mean)
    return np.asarray(common_x), mean, std


def main() -> None:
    args = parse_args()
    seeds = args.seeds if args.seeds is not None else discover_seeds(args.input_dir)
    if not seeds:
        raise FileNotFoundError(f"No completed seed outputs found in {args.input_dir}")

    all_rows: List[Dict[str, str]] = []
    summary_rows: List[Dict[str, object]] = []
    transition_updates = []
    for seed in seeds:
        seed_dir = args.input_dir / f"seed_{seed:02d}"
        curves_path = seed_dir / "curves.csv"
        summary_path = seed_dir / "summary.json"
        config_path = seed_dir / "run_config.json"
        for required in (curves_path, summary_path, config_path):
            if not required.is_file():
                raise FileNotFoundError(f"Missing expected result file: {required}")
        config = json.loads(config_path.read_text())
        transition = int(config["warm_schedule"]["half_data_updates"])
        transition_updates.append(transition)
        for row in read_csv(curves_path):
            row["seed"] = str(seed)
            all_rows.append(row)
        summary = json.loads(summary_path.read_text())
        for method in ("warm_start", "cold_start"):
            item = summary[method]
            row_out: Dict[str, object] = {"seed": seed, "method": method}
            for split in ("final_validation", "final_train", "final_test"):
                for metric, value in item[split].items():
                    row_out[f"{split}_{metric}"] = value
            summary_rows.append(row_out)

    if len(set(transition_updates)) != 1:
        raise ValueError(f"Seeds have differing warm transition updates: {transition_updates}")
    transition_update = transition_updates[0]
    output_dir = args.output_dir or args.input_dir / "multiseed_plot"
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "summary_by_seed.csv", summary_rows)

    aggregate_rows = []
    summary_metrics = [key for key in summary_rows[0] if key not in ("seed", "method")]
    for method in ("warm_start", "cold_start"):
        method_rows = [row for row in summary_rows if row["method"] == method]
        for metric in summary_metrics:
            vals = np.asarray([float(row[metric]) for row in method_rows])
            aggregate_rows.append({
                "method": method, "metric": metric, "n_seeds": len(vals),
                "mean": float(vals.mean()),
                "std": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
            })
    write_csv(output_dir / "summary_across_seeds.csv", aggregate_rows)

    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 2, figsize=(14, 9), constrained_layout=True)
    for ax, (metric, title, ylabel) in zip(axes.flat, METRICS):
        for method, stage, color, label, linestyle in SERIES:
            x, mean, std = aggregate_curve(
                all_rows, metric, method, stage, seeds, transition_update
            )
            ax.plot(x, mean, color=color, linestyle=linestyle,
                    linewidth=1.35, label=label)
            low = np.maximum(0.0, mean - std)
            high = mean + std
            if metric == "validation_token_accuracy":
                high = np.minimum(1.0, high)
            ax.fill_between(x, low, high, color=color, alpha=0.17, linewidth=0)
        ax.axvline(transition_update, color="0.5", linestyle=":", linewidth=1.3)
        ax.set_title(title)
        ax.set_xlabel("Optimizer updates (cold curve shifted to transition)")
        ax.set_ylabel(ylabel)
        if args.x_max is not None:
            ax.set_xlim(0, args.x_max)
        ax.grid(False, which="both")
        ax.legend(fontsize=8)
        if metric == "validation_token_accuracy":
            ax.set_ylim(0.0, 1.0)

    fig.suptitle("Small decoder transformer on WikiText-2", fontsize=14)
    plot_path = output_dir / "multiseed_metrics.png"
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)
    print(f"plot={plot_path.resolve()}")
    print(f"summary_by_seed={(output_dir / 'summary_by_seed.csv').resolve()}")
    print(f"summary_across_seeds={(output_dir / 'summary_across_seeds.csv').resolve()}")


if __name__ == "__main__":
    main()
