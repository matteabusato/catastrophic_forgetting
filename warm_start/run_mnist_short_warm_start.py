#!/usr/bin/env python3
"""Train or plot a balanced, short-budget MNIST ResNet-18 warm-start experiment."""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
from pathlib import Path

import numpy as np
import torch

from replicate_figure1 import (
    NUM_SEEDS, ResNet, evaluate, make_optimizer, protocol_metadata, seed_everything, train_epoch,
)
from run_resnet18_crossdomain import load_datasets, make_loader, stratified_fit_split


DIGITS = 10
HERE = Path(__file__).resolve().parent
OUTPUT_ROOT = HERE / "outputs" / "mnist_short_warm_start"
ARMS = ("warm", "cold")
METRICS = (
    ("train_accuracy", "Training accuracy"), ("train_loss", "Training cross-entropy"),
    ("heldout_accuracy", "Held-out accuracy"), ("heldout_loss", "Held-out cross-entropy"),
)
ENDPOINT_SPLITS = (("fit", "Full fit"), ("heldout", "Held-out"), ("test", "Official test"))


def balanced_splits(targets, candidates, seed: int, fit_size: int):
    fit_pool, heldout, _ = stratified_fit_split(targets, candidates, seed)
    fit_pool = np.asarray(fit_pool)
    pool_labels = np.asarray(targets)[fit_pool]
    by_digit = [fit_pool[pool_labels == digit] for digit in range(DIGITS)]
    # An even quota per digit keeps both the full set and its half exactly balanced.
    max_size = min(len(indices) // 2 for indices in by_digit) * 2 * DIGITS
    if not 2 * DIGITS <= fit_size <= max_size or fit_size % (2 * DIGITS):
        raise ValueError(f"--fit-size must be a multiple of 20 from 20 to {max_size:,}")
    quota = fit_size // DIGITS
    fit = np.concatenate([indices[:quota] for indices in by_digit]).tolist()
    half = np.concatenate([indices[:quota // 2] for indices in by_digit]).tolist()
    return fit, half, heldout, max_size


def train_seed(args, run_dir: Path) -> None:
    seed = args.seed
    output_dir = run_dir / f"seed_{seed:02d}"
    curves = output_dir / "curves.csv"
    if curves.exists():
        raise SystemExit(f"Run already exists at {curves}. Choose a new --run-dir to rerun it.")
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # A new data root may be populated by several array tasks simultaneously.
    args.data_root.mkdir(parents=True, exist_ok=True)
    with (args.data_root / ".mnist_download.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        trainset, testset, candidates, official_test, _ = load_datasets("mnist", args.data_root)
    fit, half, heldout, max_size = balanced_splits(trainset.targets, candidates, seed, args.fit_size)
    heldout_loader = make_loader(trainset, heldout, seed + 301, device, shuffle=False)
    official_loader = make_loader(testset, official_test, seed + 302, device, shuffle=False)
    fit_eval_loader = make_loader(trainset, fit, seed + 303, device, shuffle=False)

    epochs = args.epochs
    protocol = protocol_metadata()
    fit_pool_fraction = protocol.pop("fit_fraction_of_cifar_train")
    config = {
        **protocol,
        "dataset": "MNIST",
        "fit_pool_fraction_of_official_train": fit_pool_fraction,
        "seed": seed,
        "warm_stage_epochs": epochs,
        "cold_epochs": epochs,
        "fit_examples": len(fit),
        "half_fit_examples": len(half),
        "fit_examples_per_digit": len(fit) // DIGITS,
        "half_fit_examples_per_digit": len(half) // DIGITS,
        "heldout_examples": len(heldout),
        "official_test_examples": len(official_test),
        "max_balanced_fit_examples": max_size,
        "input_adaptation": "grayscale replicated to three channels and padded to 32 × 32",
        "evaluation": "stratified held-out split each epoch, full fit and official test at endpoints",
        "device": str(device),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries = {}
    with curves.open("x", newline="") as handle:
        (output_dir / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
        fields = ("seed", "arm", "stage", "stage_epoch", "aligned_epoch", *(key for key, _ in METRICS))
        writer = csv.writer(handle)
        writer.writerow(fields)
        for arm, init_seed, phases in (
            ("warm", seed + 101, (("warmup", half, 0, seed + 401), ("full", fit, epochs, seed + 402))),
            ("cold", seed + 202, (("full", fit, epochs, seed + 403),)),
        ):
            seed_everything(init_seed)
            model = ResNet(num_classes=DIGITS).to(device)
            for stage, indices, offset, sampler_seed in phases:
                loader = make_loader(trainset, indices, sampler_seed, device, shuffle=True)
                optimizer = make_optimizer(model)
                for epoch in range(1, epochs + 1):
                    train_loss, train_acc = train_epoch(model, loader, optimizer, device)
                    heldout_loss, heldout_acc = evaluate(model, heldout_loader, device)
                    writer.writerow((
                        seed, arm, stage, epoch, offset + epoch,
                        train_acc, train_loss, heldout_acc, heldout_loss,
                    ))
                    handle.flush()
                    print(
                        f"seed={seed} {arm}/{stage} epoch={epoch}/{epochs} "
                        f"train_acc={train_acc:.4f} heldout_acc={heldout_acc:.4f}", flush=True,
                    )
            fit_loss, fit_acc = evaluate(model, fit_eval_loader, device)
            test_loss, test_acc = evaluate(model, official_loader, device)
            summaries[arm] = {
                "fit_accuracy": fit_acc, "fit_loss": fit_loss,
                "heldout_accuracy": heldout_acc, "heldout_loss": heldout_loss,
                "test_accuracy": test_acc, "test_loss": test_loss,
            }
    summary = output_dir / "summary.json"
    temporary = summary.with_suffix(".tmp")
    temporary.write_text(json.dumps(summaries, indent=2) + "\n")
    temporary.replace(summary)
    print(f"outputs={output_dir.resolve()}", flush=True)


def plot_run(run_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    runs = [run_dir / f"seed_{seed:02d}" for seed in range(NUM_SEEDS)]
    missing = [str(path) for path in runs if not (path / "summary.json").is_file()]
    if missing:
        raise SystemExit("Missing completed seed results:\n" + "\n".join(missing))

    configs, curves, endpoints = [], [], []
    for path in runs:
        configs.append(json.loads((path / "run_config.json").read_text()))
        endpoints.append(json.loads((path / "summary.json").read_text()))
        with (path / "curves.csv").open(newline="") as handle:
            curves.append(list(csv.DictReader(handle)))
    epochs = configs[0]["warm_stage_epochs"]
    fit_size = configs[0]["fit_examples"]
    if any(conf["warm_stage_epochs"] != epochs or conf["fit_examples"] != fit_size for conf in configs):
        raise SystemExit(f"Seeds in {run_dir} must use the same epoch budget and fit size")

    arm_epochs = {
        "warm": np.arange(1, 2 * epochs + 1),
        "cold": np.arange(epochs + 1, 2 * epochs + 1),
    }
    colors = {"warm": "tab:blue", "cold": "tab:orange"}
    values = {
        (metric, arm): np.asarray([
            [float(row[metric]) for row in rows if row["arm"] == arm] for rows in curves
        ])
        for metric, _ in METRICS for arm in ARMS
    }

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    for ax, (metric, title) in zip(axes.flat, METRICS):
        for arm in ARMS:
            x = arm_epochs[arm]
            samples = values[metric, arm]
            ax.plot(x, samples.T, color=colors[arm], alpha=0.18, marker=".")
            ax.plot(x, samples.mean(axis=0), color=colors[arm], marker=".", label=f"{arm.capitalize()} start mean")
        ax.axvline(epochs, color="0.55", linewidth=0.8)
        ax.set(title=title, xlim=(0, 2 * epochs))
        if "accuracy" in metric:
            ax.set_ylim(-0.03, 1.03)
    axes[0, 0].legend(frameon=False)
    fig.supxlabel("Epoch")
    fig.suptitle(f"MNIST ResNet-18 · {fit_size:,} fit examples · {epochs} epochs per phase")
    fig.savefig(run_dir / "overall_metrics.png", dpi=160)
    plt.close(fig)

    # Figure 1 layout from Ash & Adams, using MNIST's per-epoch held-out evaluation.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), constrained_layout=True)
    accuracy_metrics = [(metric, title) for metric, title in METRICS if metric.endswith("_accuracy")]
    for ax, (metric, title) in zip(axes, accuracy_metrics):
        for arm in ARMS:
            x = arm_epochs[arm]
            samples = 100 * values[metric, arm]
            average = samples.mean(axis=0)
            spread = samples.std(axis=0, ddof=1)
            ax.plot(x, average, color=colors[arm], marker=".", label=f"{arm.capitalize()} start")
            ax.fill_between(
                x, np.maximum(0, average - spread), np.minimum(100, average + spread),
                color=colors[arm], alpha=0.16,
            )
        ax.axvline(epochs, color="0.5", linestyle="--", linewidth=1)
        ax.set(
            title=title, xlabel="Epoch", ylabel="Accuracy (%)",
            xlim=(0, 2 * epochs), ylim=(-2, 102), yticks=np.arange(0, 101, 20),
        )
        ax.grid(False, which="both")
    axes[0].legend(frameon=False, loc="lower right")
    fig.suptitle(f"MNIST ResNet-18 · {fit_size:,} fit examples · mean ± SD across {NUM_SEEDS} seeds")
    fig.savefig(run_dir / "figure1_accuracy.png", dpi=160)
    plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    seeds = np.arange(NUM_SEEDS)
    with (run_dir / "paired_endpoints.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(("seed", "metric", "warm", "cold", "warm_minus_cold", "difference_unit"))
        for row, (metric, scale, unit, display) in enumerate((
            ("accuracy", 100, "percentage points", "accuracy"),
            ("loss", 1, "cross-entropy", "cross-entropy"),
        )):
            for column, (split, label) in enumerate(ENDPOINT_SPLITS):
                key = f"{split}_{metric}"
                warm = np.asarray([result["warm"][key] for result in endpoints])
                cold = np.asarray([result["cold"][key] for result in endpoints])
                differences = (warm - cold) * scale
                writer.writerows(zip(seeds, [key] * NUM_SEEDS, warm, cold, differences, [unit] * NUM_SEEDS))

                ax = axes[row, column]
                ax.axhline(0, color="0.65", linewidth=0.8)
                ax.scatter(seeds, differences, color="tab:purple")
                ax.scatter(NUM_SEEDS, differences.mean(), marker="D", color="black")
                ax.set(
                    title=f"{label} {display}", ylabel=unit.capitalize(),
                    xticks=np.arange(NUM_SEEDS + 1), xticklabels=[*map(str, seeds), "Mean"],
                )
    fig.supxlabel("Seed")
    fig.suptitle(f"MNIST warm minus cold at full-fit epoch {epochs} · {fit_size:,} fit examples")
    fig.savefig(run_dir / "paired_endpoint_gaps.png", dpi=160)
    plt.close(fig)
    print(f"plots and paired endpoints={run_dir.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, help="Epochs per phase in both arms.")
    parser.add_argument("--fit-size", type=int, help="Full-fit example count, a multiple of 20.")
    parser.add_argument("--seed", type=int, choices=range(NUM_SEEDS), default=0)
    parser.add_argument("--data-root", type=Path, default=Path(os.environ.get("MNIST_ROOT", HERE / "data")))
    parser.add_argument("--run-dir", type=Path, help="Directory containing the seed subdirectories.")
    parser.add_argument("--plot-only", action="store_true", help="Plot the five completed seeds in --run-dir.")
    args = parser.parse_args()
    if args.plot_only:
        if args.run_dir is None:
            parser.error("--plot-only requires --run-dir")
        plot_run(args.run_dir)
        return

    if args.epochs is None or args.epochs < 1:
        parser.error("--epochs must be a positive integer")
    if args.fit_size is None or args.fit_size < 20 or args.fit_size % 20:
        parser.error("--fit-size must be a positive multiple of 20")
    run_dir = args.run_dir or OUTPUT_ROOT / f"epochs_{args.epochs}_fit_{args.fit_size}"
    try:
        train_seed(args, run_dir)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
