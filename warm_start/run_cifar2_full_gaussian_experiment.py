#!/usr/bin/env python3
"""Train paired warm/cold CIFAR ResNet-18 runs on a fixed two-class Gaussian clone."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from torch.utils.data import DataLoader, SubsetRandomSampler, TensorDataset
from torchvision import datasets, transforms

from replicate_figure1 import (
    BATCH_SIZE,
    EPOCHS_PER_WARM_STAGE,
    LEARNING_RATE,
    NORMALIZE_MEAN,
    NORMALIZE_STD,
    NUM_WORKERS,
    WEIGHT_DECAY,
    ResNet,
    evaluate,
    train_epoch,
)


NUM_CLASSES = 2
COLD_EPOCHS = 700
SPLIT_SEED = 72001


class RemapCIFAR10Target:
    """Map two original CIFAR-10 class IDs to the model's labels 0 and 1."""

    def __init__(self, class_ids):
        self.class_to_label = {int(class_id): label for label, class_id in enumerate(class_ids)}

    def __call__(self, target):
        return self.class_to_label[int(target)]


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=range(5))
    parser.add_argument(
        "--data-dir", type=Path,
        default=here / "outputs" / "cifar2_full_gaussian" / "data",
    )
    parser.add_argument(
        "--cifar-root", type=Path,
        default=Path(os.environ.get("CIFAR10_ROOT", here / "data")),
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=here / "outputs" / "cifar2_full_gaussian",
    )
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def make_loader(dataset, indices, seed: int, device: torch.device) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    sampler = SubsetRandomSampler(list(indices), generator=generator)
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=NUM_WORKERS,
        pin_memory=device.type == "cuda",
    )


def write_row(path: Path, row: Dict[str, object], write_header: bool = False) -> None:
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if write_header:
            writer.writeheader()
        writer.writerow(row)


def append_epoch(
    *, model, loader, optimizer, eval_loader, device, seed, method, stage,
    stage_epoch, total_epoch, train_examples, updates, curves_path, start_time,
) -> None:
    train_loss, train_accuracy = train_epoch(model, loader, optimizer, device)
    eval_loss, eval_accuracy = evaluate(model, eval_loader, device)
    row = {
        "seed": seed,
        "method": method,
        "stage": stage,
        "stage_epoch": stage_epoch,
        "epoch": total_epoch,
        "train_examples": train_examples,
        "optimizer_updates": updates,
        "learning_rate": LEARNING_RATE,
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "synthetic_heldout_loss": eval_loss,
        "synthetic_heldout_accuracy": eval_accuracy,
        "elapsed_seconds": time.time() - start_time,
    }
    write_row(curves_path, row)
    print(
        f"seed={seed} method={method} phase={stage} epoch={total_epoch} "
        f"train_acc={train_accuracy:.4f} synthetic_acc={eval_accuracy:.4f} "
        f"elapsed_s={row['elapsed_seconds']:.1f}",
        flush=True,
    )


def final_metrics(model, train_loader, synthetic_loader, real_loader, device):
    train_loss, train_accuracy = evaluate(model, train_loader, device)
    synthetic_loss, synthetic_accuracy = evaluate(model, synthetic_loader, device)
    real_loss, real_accuracy = evaluate(model, real_loader, device)
    return {
        "train_loss": train_loss,
        "train_accuracy": train_accuracy,
        "synthetic_heldout_loss": synthetic_loss,
        "synthetic_heldout_accuracy": synthetic_accuracy,
        "real_cifar2_test_loss": real_loss,
        "real_cifar2_test_accuracy": real_accuracy,
    }


def main() -> None:
    args = parse_args()
    data_path = args.data_dir / "synthetic_data.npz"
    stats_path = args.data_dir / "generator_stats.npz"
    if not data_path.is_file() or not stats_path.is_file():
        raise FileNotFoundError(
            f"Missing fixed Gaussian artifacts in {args.data_dir}; run "
            "prepare_cifar2_full_gaussian.py first."
        )
    seed_dir = args.output_dir / f"seed_{args.seed:02d}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    curves_path = seed_dir / "curves.csv"
    if curves_path.exists():
        raise FileExistsError(
            f"{curves_path} already exists. Use a new output directory to avoid "
            "mixing partial or previous runs."
        )
    curves_path.write_text(
        "seed,method,stage,stage_epoch,epoch,train_examples,optimizer_updates,"
        "learning_rate,train_loss,train_accuracy,synthetic_heldout_loss,"
        "synthetic_heldout_accuracy,elapsed_seconds\n"
    )

    with np.load(data_path) as data:
        train_images = torch.from_numpy(data["train_images"].astype(np.float32))
        train_labels = torch.from_numpy(data["train_labels"].astype(np.int64))
        held_images = torch.from_numpy(data["synthetic_heldout_images"].astype(np.float32))
        held_labels = torch.from_numpy(data["synthetic_heldout_labels"].astype(np.int64))
    with np.load(stats_path) as stats:
        class_ids = tuple(int(value) for value in stats["class_ids"])
        class_names = tuple(str(value) for value in stats["class_names"])
    if len(class_ids) != 2 or len(class_names) != 2:
        raise ValueError(f"Expected two classes in generator metadata at {stats_path}")
    synthetic_train = TensorDataset(train_images, train_labels)
    synthetic_heldout = TensorDataset(held_images, held_labels)

    # Fixed, stratified half-data subset shared by every model seed.
    split_rng = np.random.default_rng(SPLIT_SEED)
    labels_np = train_labels.numpy()
    half_indices: List[int] = []
    for class_id in range(NUM_CLASSES):
        class_indices = np.flatnonzero(labels_np == class_id)
        split_rng.shuffle(class_indices)
        half_indices.extend(class_indices[: len(class_indices) // 2].tolist())
    full_indices = np.arange(len(synthetic_train)).tolist()

    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(NORMALIZE_MEAN, NORMALIZE_STD),
    ])
    real_test = datasets.CIFAR10(
        root=str(args.cifar_root), train=False, download=True, transform=transform,
        target_transform=RemapCIFAR10Target(class_ids),
    )
    real_indices = [i for i, label in enumerate(real_test.targets) if label in class_ids]
    real_loader = make_loader(real_test, real_indices, 73001, torch.device("cpu"))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    half_loader = make_loader(synthetic_train, half_indices, args.seed + 401, device)
    full_warm_loader = make_loader(synthetic_train, full_indices, args.seed + 402, device)
    full_cold_loader = make_loader(synthetic_train, full_indices, args.seed + 403, device)
    synthetic_eval_loader = DataLoader(
        synthetic_heldout, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=device.type == "cuda",
    )
    full_train_eval_loader = DataLoader(
        synthetic_train, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=NUM_WORKERS, pin_memory=device.type == "cuda",
    )

    config = {
        "dataset": "fixed two-class full empirical CIFAR-10 Gaussian mixture",
        "classes": {str(label): name for label, name in enumerate(class_names)},
        "cifar10_class_ids_in_output_label_order": list(class_ids),
        "generator_stats": str(stats_path.resolve()),
        "synthetic_data": str(data_path.resolve()),
        "synthetic_train_size": len(synthetic_train),
        "synthetic_half_train_size": len(half_indices),
        "synthetic_heldout_size": len(synthetic_heldout),
        "real_secondary_test_size": len(real_indices),
        "real_test_used_for_gaussian_fit": False,
        "fixed_generator_and_synthetic_samples_across_model_seeds": True,
        "model": "CIFAR ResNet-18 ([2,2,2,2] blocks, original 3-channel stem, 2-logit head)",
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "batch_size": BATCH_SIZE,
        "normalization": {"mean": NORMALIZE_MEAN, "std": NORMALIZE_STD},
        "augmentation": "none",
        "warm_schedule": "350 epochs on fixed stratified half, then 350 on all synthetic training data; Adam state reset at transition",
        "cold_schedule": "700 epochs on all synthetic training data",
        "seed": args.seed,
        "data_split_seed": SPLIT_SEED,
        "evaluation": "synthetic held-out set every epoch; CIFAR-10 official test subset only at final checkpoint",
    }
    (seed_dir / "run_config.json").write_text(json.dumps(config, indent=2))

    seed_everything(args.seed + 101)
    warm = ResNet(num_classes=NUM_CLASSES).to(device)
    optimizer = torch.optim.Adam(warm.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    start = time.time()
    for epoch in range(1, EPOCHS_PER_WARM_STAGE + 1):
        append_epoch(
            model=warm, loader=half_loader, optimizer=optimizer,
            eval_loader=synthetic_eval_loader, device=device, seed=args.seed,
            method="warm_start", stage="half_data", stage_epoch=epoch,
            total_epoch=epoch, train_examples=len(half_indices),
            updates=epoch * int(np.ceil(len(half_indices) / BATCH_SIZE)),
            curves_path=curves_path, start_time=start,
        )
    torch.save({"model_state_dict": warm.state_dict(), "seed": args.seed}, seed_dir / "warm_after_half.pt")

    optimizer = torch.optim.Adam(warm.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    for epoch in range(1, EPOCHS_PER_WARM_STAGE + 1):
        append_epoch(
            model=warm, loader=full_warm_loader, optimizer=optimizer,
            eval_loader=synthetic_eval_loader, device=device, seed=args.seed,
            method="warm_start", stage="full_data", stage_epoch=epoch,
            total_epoch=EPOCHS_PER_WARM_STAGE + epoch, train_examples=len(full_indices),
            updates=(
                EPOCHS_PER_WARM_STAGE * int(np.ceil(len(half_indices) / BATCH_SIZE))
                + epoch * int(np.ceil(len(full_indices) / BATCH_SIZE))
            ),
            curves_path=curves_path, start_time=start,
        )
    torch.save({"model_state_dict": warm.state_dict(), "seed": args.seed}, seed_dir / "warm_final.pt")

    seed_everything(args.seed + 202)
    cold = ResNet(num_classes=NUM_CLASSES).to(device)
    optimizer = torch.optim.Adam(cold.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    start = time.time()
    for epoch in range(1, COLD_EPOCHS + 1):
        append_epoch(
            model=cold, loader=full_cold_loader, optimizer=optimizer,
            eval_loader=synthetic_eval_loader, device=device, seed=args.seed,
            method="cold_start", stage="full_data", stage_epoch=epoch,
            total_epoch=epoch, train_examples=len(full_indices),
            updates=epoch * int(np.ceil(len(full_indices) / BATCH_SIZE)),
            curves_path=curves_path, start_time=start,
        )
    torch.save({"model_state_dict": cold.state_dict(), "seed": args.seed}, seed_dir / "cold_final.pt")

    summaries = {}
    for method, model in (("warm_start", warm), ("cold_start", cold)):
        summaries[method] = final_metrics(
            model, full_train_eval_loader, synthetic_eval_loader, real_loader, device
        )
    (seed_dir / "summary.json").write_text(json.dumps({"seed": args.seed, **summaries}, indent=2))
    print(f"summary={seed_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
