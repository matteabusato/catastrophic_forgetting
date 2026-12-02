#!/usr/bin/env python3
"""Run the Figure 1 ResNet-18 schedule on two-class CIFAR-10 or MNIST.

The model and optimization recipe are imported from ``replicate_figure1.py``.
For each seed, both arms use a paired, class-stratified split of the official
training set: one third is held out and the remaining two thirds are used for
fitting. The warm arm trains on half the fit split for 350 epochs, then all of
it for 350 epochs; the cold arm trains on all fit examples for 700 epochs.

MNIST images are converted to three channels and padded to 32x32 so that the
original CIFAR ResNet stem and body can be used unchanged. The official test
set is evaluated once at each arm's final checkpoint; the reserved part of
the official training set is the per-epoch held-out set.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, SubsetRandomSampler
from torchvision import datasets, transforms

from replicate_figure1 import (
    BATCH_SIZE,
    COLD_EPOCHS,
    EPOCHS_PER_WARM_STAGE,
    FIRST_STAGE_FRACTION,
    FIT_FRACTION_OF_CIFAR_TRAIN,
    LEARNING_RATE,
    NORMALIZE_MEAN,
    NORMALIZE_STD,
    WEIGHT_DECAY,
    ResNet,
    evaluate,
    make_optimizer,
    seed_everything,
    train_epoch,
)


TASKS = ("cifar10_two_class", "mnist")
CIFAR_CLASS_IDS = (0, 1)  # airplane versus automobile
CIFAR_CLASS_NAMES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)
NUM_SEEDS = 5
NUM_WORKERS = 0


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=TASKS, required=True)
    parser.add_argument("--seed", type=int, default=0, choices=range(NUM_SEEDS))
    parser.add_argument(
        "--cifar-classes", nargs=2, type=int, default=CIFAR_CLASS_IDS,
        metavar=("CLASS_A", "CLASS_B"),
        help="Two CIFAR-10 class IDs, in output-label order (default: 0 1).",
    )
    parser.add_argument(
        "--data-root", type=Path,
        default=Path(os.environ.get("WARM_START_DATA_ROOT", script_dir / "data")),
        help="Root directory for torchvision datasets.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Defaults to outputs/<task>/seed_XX.",
    )
    return parser.parse_args()


def make_transform(task: str) -> transforms.Compose:
    steps = []
    if task == "mnist":
        # Keep the CIFAR ResNet's three-channel, 32x32 input unchanged.
        steps.extend(
            [transforms.Grayscale(num_output_channels=3), transforms.Pad(2)]
        )
    steps.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(NORMALIZE_MEAN, NORMALIZE_STD),
        ]
    )
    return transforms.Compose(steps)


def load_datasets(task: str, data_root: Path, cifar_class_ids: Sequence[int] = CIFAR_CLASS_IDS):
    transform = make_transform(task)
    if task == "cifar10_two_class":
        trainset = datasets.CIFAR10(
            root=str(data_root), train=True, download=True, transform=transform
        )
        testset = datasets.CIFAR10(
            root=str(data_root), train=False, download=True, transform=transform
        )
        cifar_class_ids = tuple(int(class_id) for class_id in cifar_class_ids)
        selected = set(cifar_class_ids)
        train_targets = np.asarray(trainset.targets, dtype=np.int64)
        test_targets = np.asarray(testset.targets, dtype=np.int64)
        train_indices = np.flatnonzero(np.isin(train_targets, list(selected)))
        test_indices = np.flatnonzero(np.isin(test_targets, list(selected)))
        # The two selected original CIFAR labels must map to model outputs 0 and 1.
        class_to_label = {class_id: label for label, class_id in enumerate(cifar_class_ids)}
        trainset.targets = [class_to_label.get(int(target), -1) for target in train_targets]
        testset.targets = [class_to_label.get(int(target), -1) for target in test_targets]
        return trainset, testset, train_indices, test_indices, list(range(2))

    trainset = datasets.MNIST(
        root=str(data_root), train=True, download=True, transform=transform
    )
    testset = datasets.MNIST(
        root=str(data_root), train=False, download=True, transform=transform
    )
    train_targets = np.asarray(trainset.targets, dtype=np.int64)
    test_targets = np.asarray(testset.targets, dtype=np.int64)
    train_indices = np.arange(len(trainset), dtype=np.int64)
    test_indices = np.arange(len(testset), dtype=np.int64)
    return trainset, testset, train_indices, test_indices, list(range(10))


def stratified_fit_split(
    targets: Sequence[int], candidate_indices: Iterable[int], seed: int
) -> Tuple[List[int], List[int], List[int]]:
    """Create fit, held-out, and half-fit splits, stratified by class."""
    rng = np.random.RandomState(seed)
    fit_indices: List[int] = []
    heldout_indices: List[int] = []
    half_fit_indices: List[int] = []
    candidate_indices = np.asarray(list(candidate_indices), dtype=np.int64)
    targets_array = np.asarray(targets, dtype=np.int64)

    for label in sorted(np.unique(targets_array[candidate_indices]).tolist()):
        class_indices = candidate_indices[targets_array[candidate_indices] == label]
        class_indices = rng.permutation(class_indices)
        fit_count = int(len(class_indices) * FIT_FRACTION_OF_CIFAR_TRAIN)
        class_fit = class_indices[:fit_count]
        class_heldout = class_indices[fit_count:]
        half_count = int(len(class_fit) * FIRST_STAGE_FRACTION)
        fit_indices.extend(class_fit.tolist())
        heldout_indices.extend(class_heldout.tolist())
        half_fit_indices.extend(class_fit[:half_count].tolist())

    return fit_indices, heldout_indices, half_fit_indices


def make_loader(
    dataset,
    indices: Iterable[int],
    sampler_seed: int,
    device: torch.device,
    shuffle: bool,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(sampler_seed)
    indices = list(indices)
    if shuffle:
        dataset_for_loader = dataset
        sampler = SubsetRandomSampler(indices, generator=generator)
    else:
        # With no sampler, DataLoader would silently iterate the whole dataset,
        # ignoring the held-out/test indices supplied by the caller.
        dataset_for_loader = Subset(dataset, indices)
        sampler = None
    return DataLoader(
        dataset_for_loader,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
    )


def write_curve_row(path: Path, row: Dict[str, object], write_header: bool) -> None:
    fields = [
        "seed", "task", "method", "epoch", "stage", "train_examples",
        "train_loss", "train_accuracy", "heldout_loss", "heldout_accuracy",
        "elapsed_seconds",
    ]
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    seed: int,
    method: str,
    config: Dict[str, object],
) -> None:
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "seed": seed,
            "method": method,
            "run_config": config,
        },
        path,
    )


def run_arm(
    task: str,
    seed: int,
    method: str,
    model: torch.nn.Module,
    trainset,
    fit_indices: List[int],
    half_fit_indices: List[int],
    heldout_loader: DataLoader,
    output_dir: Path,
    device: torch.device,
    config: Dict[str, object],
) -> Dict[str, object]:
    curves_path = output_dir / "curves.csv"
    start_time = time.time()
    summary: Dict[str, object] = {"seed": seed, "task": task, "method": method}

    def train_phase(
        indices: List[int],
        epochs: int,
        stage: str,
        epoch_offset: int,
        sampler_seed: int,
        optimizer: torch.optim.Optimizer,
    ) -> None:
        loader = make_loader(trainset, indices, sampler_seed, device, shuffle=True)
        for stage_epoch in range(1, epochs + 1):
            train_loss, train_accuracy = train_epoch(model, loader, optimizer, device)
            heldout_loss, heldout_accuracy = evaluate(model, heldout_loader, device)
            row = {
                "seed": seed,
                "task": task,
                "method": method,
                "epoch": epoch_offset + stage_epoch,
                "stage": stage,
                "train_examples": len(indices),
                "train_loss": train_loss,
                "train_accuracy": train_accuracy,
                "heldout_loss": heldout_loss,
                "heldout_accuracy": heldout_accuracy,
                "elapsed_seconds": time.time() - start_time,
            }
            write_curve_row(curves_path, row, not curves_path.exists())
            summary.update(
                {
                    "final_train_loss": train_loss,
                    "final_train_accuracy": train_accuracy,
                    "final_heldout_loss": heldout_loss,
                    "final_heldout_accuracy": heldout_accuracy,
                    "final_epoch": epoch_offset + stage_epoch,
                }
            )
            print(
                f"task={task} seed={seed} method={method} "
                f"epoch={epoch_offset + stage_epoch} stage={stage} "
                f"train_acc={train_accuracy:.4f} heldout_acc={heldout_accuracy:.4f} "
                f"elapsed_s={time.time() - start_time:.1f}",
                flush=True,
            )

    if method == "warm_start":
        optimizer = make_optimizer(model)
        train_phase(
            half_fit_indices,
            EPOCHS_PER_WARM_STAGE,
            "half_data",
            0,
            seed + 401,
            optimizer,
        )
        save_checkpoint(
            output_dir / "warm_after_half.pt", model, seed, "warm_after_half", config
        )
        # Match Figure 1: reset Adam state at the transition to the full fit set.
        optimizer = make_optimizer(model)
        train_phase(
            fit_indices,
            EPOCHS_PER_WARM_STAGE,
            "full_data",
            EPOCHS_PER_WARM_STAGE,
            seed + 402,
            optimizer,
        )
        save_checkpoint(output_dir / "warm_final.pt", model, seed, "warm_start", config)
    else:
        optimizer = make_optimizer(model)
        train_phase(
            fit_indices,
            COLD_EPOCHS,
            "full_data",
            0,
            seed + 403,
            optimizer,
        )
        save_checkpoint(output_dir / "cold_final.pt", model, seed, "cold_start", config)
    return summary


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir or (
        Path(__file__).resolve().parent / "outputs" / args.task / f"seed_{args.seed:02d}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "curves.csv").exists():
        raise FileExistsError(
            f"Refusing to append to existing run: {output_dir / 'curves.csv'}. "
            "Choose a new output directory for a fresh attempt."
        )
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(args.seed)

    cifar_class_ids = tuple(args.cifar_classes)
    if args.task == "cifar10_two_class":
        if len(set(cifar_class_ids)) != 2 or any(class_id < 0 or class_id >= 10 for class_id in cifar_class_ids):
            raise ValueError("--cifar-classes must be two distinct IDs from 0 through 9")
    trainset, testset, candidate_indices, official_test_indices, labels = load_datasets(
        args.task, args.data_root, cifar_class_ids
    )
    train_targets = trainset.targets
    fit_indices, heldout_indices, half_fit_indices = stratified_fit_split(
        train_targets, candidate_indices, args.seed
    )
    heldout_loader = make_loader(trainset, heldout_indices, args.seed + 301, device, shuffle=False)
    official_test_loader = make_loader(
        testset, official_test_indices, args.seed + 302, device, shuffle=False
    )
    num_classes = len(labels)
    parameter_count = sum(p.numel() for p in ResNet(num_classes=num_classes).parameters())
    config = {
        "task": args.task,
        "dataset": "CIFAR-10" if args.task == "cifar10_two_class" else "MNIST",
        "selected_cifar_class_ids": list(cifar_class_ids) if args.task == "cifar10_two_class" else None,
        "selected_cifar_class_names": (
            [CIFAR_CLASS_NAMES[class_id] for class_id in cifar_class_ids]
            if args.task == "cifar10_two_class" else None
        ),
        "seed": args.seed,
        "architecture": "Original Ash-Adams CIFAR ResNet-18 [2,2,2,2], widths 16/32/64/128",
        "num_classes": num_classes,
        "parameter_count": parameter_count,
        "mnist_input_adaptation": (
            "grayscale replicated to 3 channels, 2-pixel padding to 32x32"
            if args.task == "mnist" else None
        ),
        "fit_examples": len(fit_indices),
        "warm_half_fit_examples": len(half_fit_indices),
        "heldout_examples": len(heldout_indices),
        "official_test_examples": len(official_test_indices),
        "fit_fraction": FIT_FRACTION_OF_CIFAR_TRAIN,
        "warm_epochs_half_then_full": EPOCHS_PER_WARM_STAGE,
        "cold_epochs_full": COLD_EPOCHS,
        "batch_size": BATCH_SIZE,
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "loss": "cross_entropy",
        "augmentation": "none",
        "normalization_mean": NORMALIZE_MEAN,
        "normalization_std": NORMALIZE_STD,
        "optimizer_state_reset_between_warm_stages": True,
        "evaluation": "reserved stratified third of official training split each epoch; official test once at final checkpoints",
        "device": str(device),
    }
    (output_dir / "run_config.json").write_text(json.dumps(config, indent=2))

    summaries = []
    for method, init_seed in (("warm_start", args.seed + 101), ("cold_start", args.seed + 202)):
        seed_everything(init_seed)
        model = ResNet(num_classes=num_classes).to(device)
        result = run_arm(
            args.task,
            args.seed,
            method,
            model,
            trainset,
            fit_indices,
            half_fit_indices,
            heldout_loader,
            output_dir,
            device,
            config,
        )
        official_loss, official_accuracy = evaluate(model, official_test_loader, device)
        result["official_test_loss"] = official_loss
        result["official_test_accuracy"] = official_accuracy
        summaries.append(result)
        print(
            f"final_test task={args.task} seed={args.seed} method={method} "
            f"loss={official_loss:.6f} accuracy={official_accuracy:.6f}",
            flush=True,
        )

    (output_dir / "summary.json").write_text(json.dumps(summaries, indent=2))
    summary_fields = list(summaries[0].keys())
    with (output_dir / "summary_by_seed.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_fields)
        writer.writeheader()
        writer.writerows(summaries)


if __name__ == "__main__":
    main()
