#!/usr/bin/env python3
"""Compare warm and cold CIFAR-10 ResNet-18 training with class-specific warm-up quotas."""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torchvision import datasets, transforms

from replicate_figure1 import (
    EPOCHS_PER_WARM_STAGE,
    FIRST_STAGE_FRACTION,
    FIT_FRACTION_OF_CIFAR_TRAIN,
    LEARNING_RATE,
    NORMALIZE_MEAN,
    NORMALIZE_STD,
    NUM_SEEDS,
    ResNet,
    WEIGHT_DECAY,
    make_loader,
    protocol_metadata,
    seed_everything,
)


CLASSES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)
SCRIPT_DIR = Path(__file__).resolve().parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        epilog="Quotas affect warm-up only. Changing one quota leaves all other quotas fixed.",
    )
    parser.add_argument("--seed", type=int, choices=range(NUM_SEEDS), default=0)
    parser.add_argument(
        "--data-root", type=Path,
        default=Path(os.environ.get("CIFAR10_ROOT", SCRIPT_DIR / "data")),
    )
    parser.add_argument("--output-dir", type=Path, help="Output directory for this seed.")
    parser.add_argument("--plot-only", action="store_true", help="Replot an existing curves.csv.")
    for name in CLASSES:
        parser.add_argument(
            f"--{name}", type=float, default=1.0, metavar="MULTIPLIER",
            help=f"Warm-up multiplier for {name} (0 to 2, default 1 uses half its fit examples).",
        )
    args = parser.parse_args()
    args.multipliers = {name: getattr(args, name) for name in CLASSES}
    for name, multiplier in args.multipliers.items():
        if not 0 <= multiplier <= 2:
            parser.error(f"--{name} must be between 0 and 2")
    if not any(args.multipliers.values()):
        parser.error("at least one class multiplier must be positive")
    if args.output_dir is None:
        output_root = SCRIPT_DIR / "outputs" / "cifar10_class_imbalance"
        args.output_dir = output_root / f"seed_{args.seed:02d}"
    return args


def make_splits(targets: np.ndarray, seed: int, multipliers: dict[str, float]):
    # Preserve the Figure 1 fit/held-out split. Its random ordering also gives
    # a reproducible, nested sample within each class as the quota changes.
    indices = np.random.RandomState(seed).permutation(len(targets))
    n_fit = int(len(targets) * FIT_FRACTION_OF_CIFAR_TRAIN)
    fit, heldout = indices[:n_fit], indices[n_fit:]
    warmup_groups = []
    for label, name in enumerate(CLASSES):
        class_fit = fit[targets[fit] == label]
        count = int(len(class_fit) * (FIRST_STAGE_FRACTION * multipliers[name]))
        warmup_groups.append(class_fit[:count])
    return fit, heldout, np.concatenate(warmup_groups)


def run_epoch(model, loader, device, prefix, optimizer=None) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    labels = torch.arange(len(CLASSES), device=device)
    class_counts = torch.zeros_like(labels)
    class_correct = torch.zeros_like(labels)
    loss_sum = torch.zeros((), device=device)
    with torch.set_grad_enabled(training):
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = F.cross_entropy(logits, targets)
            if training:
                loss.backward()
                optimizer.step()

            in_class = targets[:, None] == labels
            correct = logits.detach().argmax(dim=1) == targets
            class_counts += in_class.sum(dim=0)
            class_correct += (in_class & correct[:, None]).sum(dim=0)
            loss_sum += loss.detach() * targets.numel()

    counts = class_counts.cpu().numpy()
    correct = class_correct.cpu().numpy()
    total = int(counts.sum())
    metrics = {
        f"{prefix}_loss": loss_sum.item() / total,
        f"{prefix}_accuracy": int(correct.sum()) / total,
    }
    for name, hits, count in zip(CLASSES, correct, counts):
        metrics[f"{prefix}_accuracy_{name}"] = int(hits) / int(count) if count else float("nan")
    return metrics


def train_phase(model, optimizer, train_loader, heldout_loader, device, seed, phase):
    method, stage = phase
    warmup = stage == "warmup"
    for epoch in range(1, EPOCHS_PER_WARM_STAGE + 1):
        train = run_epoch(model, train_loader, device, "train", optimizer)
        heldout = run_epoch(model, heldout_loader, device, "heldout")
        yield {
            "seed": seed,
            "method": method,
            "stage": stage,
            "stage_epoch": epoch,
            "aligned_epoch": epoch - EPOCHS_PER_WARM_STAGE if warmup else epoch,
            "train_examples": len(train_loader.sampler),
            **train,
            **heldout,
        }


def plot_curves(output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with (output_dir / "curves.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError("curves.csv contains no completed epochs")
    warmup = [row for row in rows if row["stage"] == "warmup"]
    warm = [row for row in rows if row["method"] == "warm" and row["stage"] == "full"]
    cold = [row for row in rows if row["method"] == "cold"]

    def draw(ax, key, accuracy):
        for series, label, color, style in (
            (warmup + warm, "Warm start", "tab:blue", "-"),
            (cold, "Cold start", "tab:orange", "--"),
        ):
            xs = [int(row["aligned_epoch"]) for row in series]
            scale = 100 if accuracy else 1
            ys = [float(row[key]) * scale for row in series]
            ax.plot(xs, ys, style, label=label, color=color)
        ax.axvline(0, color="0.65", linewidth=0.8)
        ax.grid(alpha=0.22)
        if accuracy:
            ax.set_ylim(0, 102)

    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True, constrained_layout=True)
    splits = (("train", "Training"), ("heldout", "Held-out"))
    metrics = (("accuracy", "Accuracy (%)"), ("loss", "Cross-entropy"))
    for row_axes, (prefix, split) in zip(axes, splits):
        for ax, (metric, label) in zip(row_axes, metrics):
            draw(ax, f"{prefix}_{metric}", metric == "accuracy")
            ax.set(title=f"{split} {metric}", ylabel=label)
    axes[0, 0].legend()
    fig.supxlabel("Epoch relative to the start of full-data training")
    fig.savefig(output_dir / "overall_metrics.png", dpi=160)
    plt.close(fig)

    for prefix, title in splits:
        fig, axes = plt.subplots(
            2, 5, figsize=(16, 6), sharex=True, sharey=True, constrained_layout=True
        )
        for ax, name in zip(axes.flat, CLASSES):
            draw(ax, f"{prefix}_accuracy_{name}", True)
            ax.set_title(name.capitalize())
        axes[0, 0].legend(loc="best")
        fig.suptitle(f"{title} accuracy by class")
        fig.supylabel("Accuracy (%)")
        fig.supxlabel("Epoch relative to the start of full-data training")
        fig.savefig(output_dir / f"{prefix}_class_accuracy.png", dpi=160)
        plt.close(fig)


def run_experiment(
    *, seed: int, data_root: Path, output_dir: Path, multipliers: dict[str, float],
    learning_rate: float = LEARNING_RATE,
) -> None:
    curves_path = output_dir / "curves.csv"
    if curves_path.exists():
        raise SystemExit(
            f"{curves_path} already exists. Choose another --output-dir or use --plot-only."
        )

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(NORMALIZE_MEAN, NORMALIZE_STD),
    ])
    dataset = datasets.CIFAR10(root=str(data_root), train=True, download=True, transform=transform)
    targets = np.asarray(dataset.targets)
    fit, heldout, warmup = make_splits(targets, seed, multipliers)
    if not len(warmup):
        raise SystemExit("The requested multipliers produce an empty warm-up split after rounding down.")

    output_dir.mkdir(parents=True, exist_ok=True)
    config = {
        **protocol_metadata(),
        "seed": seed,
        "learning_rate": learning_rate,
        "warm_stage_epochs": EPOCHS_PER_WARM_STAGE,
        "cold_epochs": EPOCHS_PER_WARM_STAGE,
        "warmup_multipliers": multipliers,
        "warmup_examples": len(warmup),
        "baseline_warmup_fraction_per_class": FIRST_STAGE_FRACTION,
        "first_stage_fraction_of_fit_split": len(warmup) / len(fit),
        "class_counts": {
            split: dict(zip(CLASSES, np.bincount(targets[indices], minlength=len(CLASSES)).tolist()))
            for split, indices in (("fit", fit), ("heldout", heldout), ("warmup", warmup))
        },
    }
    heldout_loader = make_loader(dataset, heldout.tolist(), seed + 301, device)
    with curves_path.open("x", newline="") as handle:
        (output_dir / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")
        print(
            f"device={device} lr={learning_rate:g} warmup_class_counts={config['class_counts']['warmup']}",
            flush=True,
        )
        writer = None
        for method, init_seed, phases in (
            ("warm", seed + 101, (("warmup", warmup, seed + 401), ("full", fit, seed + 402))),
            ("cold", seed + 202, (("full", fit, seed + 403),)),
        ):
            seed_everything(init_seed)
            model = ResNet(num_classes=len(CLASSES)).to(device)
            for stage, indices, sampler_seed in phases:
                loader = make_loader(dataset, indices.tolist(), sampler_seed, device)
                # Fresh Adam at the warm-to-full transition, as in Figure 1.
                optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=WEIGHT_DECAY)
                for row in train_phase(
                    model, optimizer, loader, heldout_loader, device, seed, (method, stage)
                ):
                    if writer is None:
                        writer = csv.DictWriter(handle, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    handle.flush()
                    print(
                        f"{method}/{stage} epoch={row['stage_epoch']:03d} "
                        f"train_acc={row['train_accuracy']:.4f} heldout_acc={row['heldout_accuracy']:.4f}",
                        flush=True,
                    )

    plot_curves(output_dir)
    print(f"outputs={output_dir.resolve()}", flush=True)


def main() -> None:
    args = parse_args()
    if args.plot_only:
        plot_curves(args.output_dir)
        return
    run_experiment(
        seed=args.seed, data_root=args.data_root, output_dir=args.output_dir,
        multipliers=args.multipliers,
    )


if __name__ == "__main__":
    main()
