#!/usr/bin/env python3
"""Plot paired final held-out accuracy gaps for the CIFAR ResNet-18 sweep."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean, stdev

import matplotlib.pyplot as plt


CLASS_COUNTS = (2, 4, 6, 8, 10)
SEEDS = range(5)
GAP = "cold_minus_warm_heldout_accuracy_pp"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-dir", type=Path,
        default=Path(__file__).resolve().parent / "outputs" / "architecture_study"
        / "resnet18" / "class_sweep",
    )
    parser.add_argument(
        "--allow-incomplete", action="store_true",
        help="Plot available seed pairs and display the sample size at each class count.",
    )
    args = parser.parse_args()

    groups = {count: [] for count in CLASS_COUNTS}
    missing = []
    for count, group in groups.items():
        for seed in SEEDS:
            seed_dir = args.input_dir / f"classes_{count}" / f"seed_{seed:02d}"
            config_path, summary_path = seed_dir / "run_config.json", seed_dir / "summary.json"
            if not config_path.is_file() or not summary_path.is_file():
                missing.append(str(seed_dir.relative_to(args.input_dir)))
                continue
            config = json.loads(config_path.read_text())
            summary = json.loads(summary_path.read_text())
            class_ids = config["cifar10_class_ids_in_output_label_order"]
            class_names = config["cifar10_class_names_in_output_label_order"]
            if (
                config["architecture"] != "resnet18" or summary["architecture"] != "resnet18"
                or config["seed"] != seed or summary["seed"] != seed
                or len(set(class_ids)) != count or len(class_ids) != count
                or len(class_names) != count
            ):
                raise ValueError(f"Unexpected architecture, class count, or seed in {seed_dir}")
            warm = summary["warm_final"]["heldout_accuracy"]
            cold = summary["cold_final"]["heldout_accuracy"]
            if not (0 <= warm <= 1 and 0 <= cold <= 1):
                raise ValueError(f"Held-out accuracies must be fractions in {seed_dir}")
            group.append({
                "classes": count,
                "seed": seed,
                "class_ids": " ".join(map(str, class_ids)),
                "class_names": ", ".join(class_names),
                "warm_heldout_accuracy": warm,
                "cold_heldout_accuracy": cold,
                GAP: 100 * (cold - warm),
            })

    rows = [row for group in groups.values() for row in group]
    if missing:
        message = f"Missing completed pairs under {args.input_dir}: {', '.join(missing)}"
        if not rows:
            parser.error(f"No completed pairs found. {message}")
        if not args.allow_incomplete:
            parser.error(f"{message}. Use --allow-incomplete for a provisional plot.")
        print(message)

    output_dir = args.input_dir / ("multiseed_partial" if missing else "multiseed")
    output_dir.mkdir(exist_ok=True)
    csv_path = output_dir / "paired_endpoints.csv"
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig, ax = plt.subplots(figsize=(7, 4.5), constrained_layout=True)
    ax.axhline(0, color="0.5", linewidth=1)
    ax.scatter(
        [row["classes"] + 0.12 * (row["seed"] - 2) for row in rows],
        [row[GAP] for row in rows],
        color="#77a6ba", label="Seed pair",
    )
    gaps_by_count = {
        count: [row[GAP] for row in group] for count, group in groups.items() if group
    }
    ax.plot(
        list(gaps_by_count), [mean(gaps) for gaps in gaps_by_count.values()],
        "D", color="#123c53", label="Mean",
    )
    with_sd = {count: gaps for count, gaps in gaps_by_count.items() if len(gaps) > 1}
    if with_sd:
        ax.errorbar(
            list(with_sd), [mean(gaps) for gaps in with_sd.values()],
            yerr=[stdev(gaps) for gaps in with_sd.values()],
            fmt="none", color="#123c53", capsize=4, label="±1 sample SD",
        )
    ax.set(
        xticks=CLASS_COUNTS,
        xticklabels=[f"{count}\n(n={len(groups[count])})" for count in CLASS_COUNTS],
        xlabel="Number of CIFAR-10 classes",
        ylabel="Cold − warm held-out accuracy (percentage points)",
        title="CIFAR ResNet-18" + (" · partial sweep" if missing else ""),
        xlim=(1.5, 10.5),
    )
    ax.legend(frameon=False)
    plot_path = output_dir / "heldout_accuracy_gap.png"
    fig.savefig(plot_path, dpi=180)
    plt.close(fig)
    print(f"csv={csv_path}")
    print(f"plot={plot_path}")


if __name__ == "__main__":
    main()
