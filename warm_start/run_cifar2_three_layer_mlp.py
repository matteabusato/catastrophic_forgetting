#!/usr/bin/env python3
"""Compare warm and cold three-layer MLP training on two CIFAR-10 classes."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


CLASS_NAMES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)
WARM_HALF_EPOCHS = 350
WARM_FULL_EPOCHS = 350
COLD_FULL_EPOCHS = 350
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.0
FIT_FRACTION = 2.0 / 3.0
HALF_FIT_FRACTION = 0.5


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0, choices=range(5))
    parser.add_argument("--class-ids", type=int, nargs=2, default=(0, 1), metavar=("A", "B"))
    parser.add_argument("--data-root", type=Path, default=Path(os.environ.get("CIFAR10_ROOT", here / "data")))
    parser.add_argument("--output-dir", type=Path, default=None)
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class ThreeLayerMLP(nn.Module):
    """Flattened-pixel MLP with two hidden ReLU layers and two logits."""

    def __init__(self) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 32 * 32, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Linear(256, 2),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.network(images)


def make_datasets_and_splits(data_root: Path, class_ids: Sequence[int], seed: int):
    transform = transforms.Compose(
        [transforms.ToTensor(), transforms.Normalize((0.5,) * 3, (0.5,) * 3)]
    )
    trainset = datasets.CIFAR10(str(data_root), train=True, download=True, transform=transform)
    testset = datasets.CIFAR10(str(data_root), train=False, download=True, transform=transform)
    class_ids = tuple(int(value) for value in class_ids)
    if len(set(class_ids)) != 2 or any(value < 0 or value >= 10 for value in class_ids):
        raise ValueError("--class-ids must be two distinct IDs from 0 through 9")

    raw_train_targets = np.asarray(trainset.targets, dtype=np.int64)
    fit_indices: List[int] = []
    heldout_indices: List[int] = []
    half_fit_indices: List[int] = []
    rng = np.random.RandomState(seed)
    for class_id in class_ids:
        class_indices = np.flatnonzero(raw_train_targets == class_id)
        class_indices = rng.permutation(class_indices)
        fit_count = int(len(class_indices) * FIT_FRACTION)
        class_fit = class_indices[:fit_count]
        fit_indices.extend(class_fit.tolist())
        heldout_indices.extend(class_indices[fit_count:].tolist())
        half_count = int(len(class_fit) * HALF_FIT_FRACTION)
        half_fit_indices.extend(class_fit[:half_count].tolist())

    class_to_label = {class_id: label for label, class_id in enumerate(class_ids)}
    trainset.targets = [class_to_label.get(int(value), -1) for value in raw_train_targets]
    raw_test_targets = np.asarray(testset.targets, dtype=np.int64)
    test_indices = np.flatnonzero(np.isin(raw_test_targets, class_ids)).tolist()
    testset.targets = [class_to_label.get(int(value), -1) for value in raw_test_targets]
    return trainset, testset, fit_indices, heldout_indices, half_fit_indices, test_indices


def make_loader(dataset, indices: Iterable[int], seed: int, device: torch.device, shuffle: bool):
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        Subset(dataset, list(indices)),
        batch_size=BATCH_SIZE,
        shuffle=shuffle,
        generator=generator if shuffle else None,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )


def train_epoch(model, loader, optimizer, device) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = nn.functional.cross_entropy(logits, labels)
        loss.backward()
        optimizer.step()
        count = labels.numel()
        total_loss += loss.item() * count
        correct += int((logits.argmax(dim=1) == labels).sum().item())
        total += count
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, device) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss = nn.functional.cross_entropy(logits, labels)
        count = labels.numel()
        total_loss += loss.item() * count
        correct += int((logits.argmax(dim=1) == labels).sum().item())
        total += count
    return total_loss / total, correct / total


def save_checkpoint(path: Path, model: nn.Module, seed: int, method: str) -> None:
    torch.save({"model_state_dict": model.state_dict(), "seed": seed, "method": method}, path)


def main() -> None:
    args = parse_args()
    class_ids = tuple(args.class_ids)
    if len(set(class_ids)) != 2 or any(value < 0 or value >= 10 for value in class_ids):
        raise ValueError("--class-ids must be two distinct IDs from 0 through 9")
    pair_name = "_".join(CLASS_NAMES[value] for value in class_ids)
    output_dir = args.output_dir or (
        Path(__file__).resolve().parent / "outputs" / "cifar2_three_layer_mlp" / pair_name / f"seed_{args.seed:02d}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    curves_path = output_dir / "curves.csv"
    if curves_path.exists():
        raise FileExistsError(f"Refusing to overwrite existing curves: {curves_path}")

    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    trainset, testset, fit_indices, heldout_indices, half_fit_indices, test_indices = (
        make_datasets_and_splits(args.data_root, class_ids, args.seed)
    )
    heldout_loader = make_loader(trainset, heldout_indices, args.seed + 301, device, False)
    test_loader = make_loader(testset, test_indices, args.seed + 302, device, False)

    config = {
        "experiment": "two_class_cifar10_three_layer_mlp_warm_vs_cold",
        "seed": args.seed,
        "class_ids_in_output_label_order": list(class_ids),
        "class_names_in_output_label_order": [CLASS_NAMES[value] for value in class_ids],
        "architecture": "Flatten(3072) -> Linear(512) -> ReLU -> Linear(256) -> ReLU -> Linear(2)",
        "fit_examples": len(fit_indices),
        "warm_half_fit_examples": len(half_fit_indices),
        "heldout_examples": len(heldout_indices),
        "official_test_examples": len(test_indices),
        "fit_fraction_per_class": FIT_FRACTION,
        "warm_epochs_half_then_full": [WARM_HALF_EPOCHS, WARM_FULL_EPOCHS],
        "cold_full_data_epochs": COLD_FULL_EPOCHS,
        "batch_size": BATCH_SIZE,
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "loss": "cross_entropy",
        "normalization_mean_std": [0.5, 0.5, 0.5],
        "augmentation": "none",
        "warm_optimizer_reset_at_transition": True,
        "split": "seeded stratified fit/held-out split of the selected official training classes",
    }
    (output_dir / "run_config.json").write_text(json.dumps(config, indent=2))
    fieldnames = [
        "seed", "method", "epoch", "stage", "train_examples", "train_loss",
        "train_accuracy", "heldout_loss", "heldout_accuracy", "elapsed_seconds",
    ]
    summaries: List[Dict[str, object]] = []
    start = time.time()

    def run_phase(model, optimizer, method, stage, indices, epochs, epoch_offset, loader_seed):
        train_loader = make_loader(trainset, indices, loader_seed, device, True)
        final_metrics = {}
        with curves_path.open("a", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            if handle.tell() == 0:
                writer.writeheader()
            for phase_epoch in range(1, epochs + 1):
                train_loss, train_accuracy = train_epoch(model, train_loader, optimizer, device)
                heldout_loss, heldout_accuracy = evaluate(model, heldout_loader, device)
                epoch = epoch_offset + phase_epoch
                final_metrics = {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "train_accuracy": train_accuracy,
                    "heldout_loss": heldout_loss,
                    "heldout_accuracy": heldout_accuracy,
                }
                writer.writerow({
                    "seed": args.seed, "method": method, "epoch": epoch,
                    "stage": stage, "train_examples": len(indices),
                    "train_loss": train_loss, "train_accuracy": train_accuracy,
                    "heldout_loss": heldout_loss, "heldout_accuracy": heldout_accuracy,
                    "elapsed_seconds": time.time() - start,
                })
                handle.flush()
                print(
                    f"seed={args.seed} method={method} epoch={epoch} stage={stage} "
                    f"train_acc={train_accuracy:.4f} heldout_acc={heldout_accuracy:.4f}",
                    flush=True,
                )
        return final_metrics

    seed_everything(args.seed + 101)
    warm = ThreeLayerMLP().to(device)
    warm_opt = torch.optim.Adam(warm.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    warm_half = run_phase(warm, warm_opt, "warm_start", "half_data", half_fit_indices,
                          WARM_HALF_EPOCHS, 0, args.seed + 201)
    save_checkpoint(output_dir / "warm_after_half.pt", warm, args.seed, "warm_start")
    warm_opt = torch.optim.Adam(warm.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    warm_final = run_phase(warm, warm_opt, "warm_start", "full_data", fit_indices,
                           WARM_FULL_EPOCHS, WARM_HALF_EPOCHS, args.seed + 202)
    save_checkpoint(output_dir / "warm_final.pt", warm, args.seed, "warm_start")
    test_loss, test_accuracy = evaluate(warm, test_loader, device)
    summaries.append({"method": "warm_start", **warm_final,
                      "official_test_loss": test_loss, "official_test_accuracy": test_accuracy})

    seed_everything(args.seed + 303)
    cold = ThreeLayerMLP().to(device)
    cold_opt = torch.optim.Adam(cold.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    cold_final = run_phase(cold, cold_opt, "cold_start", "full_data", fit_indices,
                           COLD_FULL_EPOCHS, 0, args.seed + 403)
    save_checkpoint(output_dir / "cold_final.pt", cold, args.seed, "cold_start")
    test_loss, test_accuracy = evaluate(cold, test_loader, device)
    summaries.append({"method": "cold_start", **cold_final,
                      "official_test_loss": test_loss, "official_test_accuracy": test_accuracy})

    (output_dir / "summary.json").write_text(json.dumps(summaries, indent=2))
    with (output_dir / "summary_by_seed.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summaries[0]))
        writer.writeheader()
        writer.writerows(summaries)
    print(f"summary={output_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
