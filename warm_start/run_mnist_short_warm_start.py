#!/usr/bin/env python3
"""Train or plot balanced, short-budget MNIST warm-start experiments."""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
from functools import partial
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
MODEL_LABELS = {"resnet18": "ResNet-18", "tanh-mlp": "3-layer tanh MLP"}
TANH_HIDDEN_WIDTHS = (128, 64)
METRICS = (
    ("train_accuracy", "Training accuracy"), ("train_loss", "Training cross-entropy"),
    ("heldout_accuracy", "Held-out accuracy"), ("heldout_loss", "Held-out cross-entropy"),
)
FIT_METRICS = (("fit_accuracy", "Full-fit accuracy"), ("fit_loss", "Full-fit cross-entropy"))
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

    warm_epochs, full_epochs = args.warmup_epochs, args.full_fit_epochs
    protocol = protocol_metadata()
    fit_pool_fraction = protocol.pop("fit_fraction_of_cifar_train")
    config = {
        **protocol,
        "dataset": "MNIST",
        "model_kind": args.model,
        "fit_pool_fraction_of_official_train": fit_pool_fraction,
        "seed": seed,
        "num_seeds": args.num_seeds,
        "warm_stage_epochs": warm_epochs,
        "warmup_epochs": warm_epochs,
        "full_fit_epochs": full_epochs,
        "cold_epochs": full_epochs,
        "fit_examples": len(fit),
        "half_fit_examples": len(half),
        "fit_examples_per_digit": len(fit) // DIGITS,
        "half_fit_examples_per_digit": len(half) // DIGITS,
        "heldout_examples": len(heldout),
        "official_test_examples": len(official_test),
        "max_balanced_fit_examples": max_size,
        "input_adaptation": "grayscale replicated to three channels and padded to 32 × 32",
        "evaluation": "held-out each epoch, common fit each full-fit epoch, official test at endpoints",
        "device": str(device),
    }
    model_factory = partial(ResNet, num_classes=DIGITS)
    if args.model == "tanh-mlp":
        from run_tanh_mlp_experiment import ThreeLayerTanhMLP

        model_factory = partial(ThreeLayerTanhMLP, hidden_widths=TANH_HIDDEN_WIDTHS)
        config.update(model=MODEL_LABELS[args.model], hidden_widths=TANH_HIDDEN_WIDTHS)
    output_dir.mkdir(parents=True, exist_ok=True)
    summaries = {}
    with curves.open("x", newline="") as handle:
        (output_dir / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
        fields = (
            "seed", "arm", "stage", "stage_epoch", "aligned_epoch",
            *(key for key, _ in (*METRICS, *FIT_METRICS)),
        )
        writer = csv.writer(handle)
        writer.writerow(fields)
        warmup = ("warmup", half, warm_epochs, 0, seed + 401)
        warm_full = ("full", fit, full_epochs, warm_epochs, seed + 402)
        cold_full = ("full", fit, full_epochs, warm_epochs, seed + 403)
        for arm, init_seed, phases in (
            ("warm", seed + 101, (warmup, warm_full)),
            ("cold", seed + 202, (cold_full,)),
        ):
            seed_everything(init_seed)
            model = model_factory().to(device)
            for stage, indices, epochs, offset, sampler_seed in phases:
                loader = make_loader(trainset, indices, sampler_seed, device, shuffle=True)
                optimizer = make_optimizer(model)
                for epoch in range(1, epochs + 1):
                    train_loss, train_acc = train_epoch(model, loader, optimizer, device)
                    heldout_loss, heldout_acc = evaluate(model, heldout_loader, device)
                    fit_loss, fit_acc = evaluate(model, fit_eval_loader, device) if stage == "full" else (None, None)
                    writer.writerow((
                        seed, arm, stage, epoch, offset + epoch,
                        train_acc, train_loss, heldout_acc, heldout_loss, fit_acc, fit_loss,
                    ))
                    handle.flush()
                    print(
                        f"seed={seed} {arm}/{stage} epoch={epoch}/{epochs} "
                        f"train_acc={train_acc:.4f} heldout_acc={heldout_acc:.4f}", flush=True,
                    )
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


def run_settings(config):
    return (
        config.get("num_seeds", NUM_SEEDS), config.get("warmup_epochs", config["warm_stage_epochs"]),
        config.get("full_fit_epochs", config["cold_epochs"]), config["fit_examples"],
        config.get("model_kind", "resnet18"),
    )


def plot_run(run_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    config_path = next(iter(sorted(run_dir.glob("seed_*/run_config.json"))), None)
    if config_path is None:
        raise SystemExit(f"No seed configs found in {run_dir}")
    settings = run_settings(json.loads(config_path.read_text()))
    num_seeds, warm_epochs, full_epochs, fit_size, model_kind = settings
    model_label = MODEL_LABELS[model_kind]
    runs = [run_dir / f"seed_{seed:02d}" for seed in range(num_seeds)]
    missing = [str(path) for path in runs if not (path / "summary.json").is_file()]
    if missing:
        raise SystemExit("Missing completed seed results:\n" + "\n".join(missing))

    configs, curves, endpoints = [], [], []
    for path in runs:
        configs.append(json.loads((path / "run_config.json").read_text()))
        endpoints.append(json.loads((path / "summary.json").read_text()))
        with (path / "curves.csv").open(newline="") as handle:
            curves.append(list(csv.DictReader(handle)))
    if any(run_settings(config) != settings for config in configs):
        raise SystemExit(f"Seeds in {run_dir} must use the same model, seed count, epoch budget, and fit size")

    total_epochs = warm_epochs + full_epochs
    arm_epochs = {
        "warm": np.arange(1, total_epochs + 1),
        "cold": np.arange(warm_epochs + 1, total_epochs + 1),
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
        ax.axvline(warm_epochs, color="0.55", linewidth=0.8)
        ax.set(title=title, xlim=(0, total_epochs))
        if "accuracy" in metric:
            ax.set_ylim(-0.03, 1.03)
    axes[0, 0].legend(frameon=False)
    fig.supxlabel("Epoch")
    fig.suptitle(f"MNIST {model_label} · {fit_size:,} fit examples · {warm_epochs} warm-up + {full_epochs} full-fit epochs")
    fig.savefig(run_dir / "overall_metrics.png", dpi=160)
    plt.close(fig)

    # Figure 1 layout from Ash & Adams, using MNIST's per-epoch held-out evaluation.
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), constrained_layout=True)
    accuracy_metrics = [(metric, title) for metric, title in METRICS if metric.endswith("_accuracy")]
    for ax, (metric, title) in zip(axes, accuracy_metrics):
        for arm in ARMS:
            x = arm_epochs[arm]
            samples = values[metric, arm]
            average = samples.mean(axis=0)
            spread = samples.std(axis=0, ddof=1) if num_seeds > 1 else np.zeros_like(average)
            ax.plot(x, average, color=colors[arm], marker=".", label=f"{arm.capitalize()} start")
            ax.fill_between(
                x, np.maximum(0, average - spread), np.minimum(1, average + spread),
                color=colors[arm], alpha=0.16,
            )
        ax.axvline(warm_epochs, color="0.5", linestyle="--", linewidth=1)
        ax.set(
            title=title, xlabel="Epoch", ylabel="Accuracy",
            xlim=(0, total_epochs), ylim=(-0.03, 1.03), yticks=np.linspace(0, 1, 6),
        )
        ax.grid(False, which="both")
    axes[0].legend(frameon=False, loc="lower right")
    fig.suptitle(f"MNIST {model_label} - {fit_size} fit examples - {num_seeds} seeds")
    fig.savefig(run_dir / "figure1_accuracy.png", dpi=160)
    plt.close(fig)

    # Older runs only evaluated the common fit set at the final checkpoint.
    if "fit_accuracy" in curves[0][0]:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.3), constrained_layout=True)
        x = np.arange(1, full_epochs + 1)
        for ax, (metric, title) in zip(axes, FIT_METRICS):
            for arm in ARMS:
                samples = np.asarray([
                    [float(row[metric]) for row in rows if row["arm"] == arm and row["stage"] == "full"]
                    for rows in curves
                ])
                ax.plot(x, samples.T, color=colors[arm], alpha=0.18)
                ax.plot(x, samples.mean(axis=0), color=colors[arm], label=f"{arm.capitalize()} start mean")
            ax.set(title=title, xlim=(0, full_epochs))
            if "accuracy" in metric:
                ax.set_ylim(-0.03, 1.03)
        axes[0].legend(frameon=False)
        fig.supxlabel("Full-fit epoch")
        fig.suptitle(f"MNIST {model_label} · evaluation on the common fit set · {fit_size:,} examples")
        fig.savefig(run_dir / "common_fit_metrics.png", dpi=160)
        plt.close(fig)

    fig, axes = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True)
    seeds = np.arange(num_seeds)
    labeled_seeds = seeds[::max(1, num_seeds // 5)]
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
                writer.writerows(zip(seeds, [key] * num_seeds, warm, cold, differences, [unit] * num_seeds))

                ax = axes[row, column]
                ax.axhline(0, color="0.65", linewidth=0.8)
                ax.scatter(seeds, differences, color="tab:purple")
                ax.scatter(num_seeds, differences.mean(), marker="D", color="black")
                ax.set(
                    title=f"{label} {display}", ylabel=unit.capitalize(),
                    xticks=[*labeled_seeds, num_seeds], xticklabels=[*map(str, labeled_seeds), "Mean"],
                )
    fig.supxlabel("Seed")
    fig.suptitle(f"MNIST {model_label} · warm minus cold at full-fit epoch {full_epochs} · {fit_size:,} fit examples")
    fig.savefig(run_dir / "paired_endpoint_gaps.png", dpi=160)
    plt.close(fig)
    print(f"plots and paired endpoints={run_dir.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, help="Set both phase lengths to the same value.")
    parser.add_argument("--warmup-epochs", type=int, help="Warm-arm epochs on the balanced half-fit set.")
    parser.add_argument("--full-fit-epochs", type=int, help="Full-fit epochs for both arms.")
    parser.add_argument("--fit-size", type=int, help="Full-fit example count, a multiple of 20.")
    parser.add_argument("--model", choices=MODEL_LABELS, default="resnet18")
    parser.add_argument("--num-seeds", type=int, default=NUM_SEEDS, help="Total seeds expected in this run.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-root", type=Path, default=Path(os.environ.get("MNIST_ROOT", HERE / "data")))
    parser.add_argument("--run-dir", type=Path, help="Directory containing the seed subdirectories.")
    parser.add_argument("--plot-only", action="store_true", help="Plot all completed seeds in --run-dir.")
    args = parser.parse_args()
    if args.plot_only:
        if args.run_dir is None:
            parser.error("--plot-only requires --run-dir")
        plot_run(args.run_dir)
        return

    if args.epochs is not None:
        if args.warmup_epochs is not None or args.full_fit_epochs is not None:
            parser.error("use --epochs or the two explicit phase lengths")
        args.warmup_epochs = args.full_fit_epochs = args.epochs
    if min(args.warmup_epochs or 0, args.full_fit_epochs or 0) < 1:
        parser.error("both phase lengths must be positive integers")
    if not 0 <= args.seed < args.num_seeds:
        parser.error("--seed must be nonnegative and smaller than --num-seeds")
    if args.fit_size is None or args.fit_size < 20 or args.fit_size % 20:
        parser.error("--fit-size must be a positive multiple of 20")
    run_name = (
        f"epochs_{args.epochs}_fit_{args.fit_size}" if args.epochs is not None else
        f"warm_{args.warmup_epochs}_full_{args.full_fit_epochs}_fit_{args.fit_size}_seeds_{args.num_seeds}"
    )
    if args.model != "resnet18":
        run_name = f"{args.model}_{run_name}"
    run_dir = args.run_dir or OUTPUT_ROOT / run_name
    try:
        train_seed(args, run_dir)
    except ValueError as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
