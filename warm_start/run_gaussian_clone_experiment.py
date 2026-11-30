#!/usr/bin/env python3
"""Run the Figure 1 ResNet-18 warm/cold protocol on a CIFAR Gaussian clone.

For each CIFAR-10 class, the generator matches the mean and approximates the
pixel covariance with rank-128 PCA plus a diagonal residual. It generates new
synthetic fit and held-out samples; the untouched real held-out CIFAR split is
also evaluated after every epoch.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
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
    NUM_SEEDS,
    ResNet,
    WEIGHT_DECAY,
    evaluate,
    make_loader,
    make_optimizer,
    seed_everything,
    train_epoch,
)


NUM_CLASSES = 10
IMAGE_SHAPE = (3, 32, 32)
DEFAULT_PCA_RANK = 128


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0, choices=range(NUM_SEEDS))
    parser.add_argument(
        "--data-root", type=Path,
        default=Path(os.environ.get("CIFAR10_ROOT", script_dir / "data")),
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Defaults to outputs/synthetic_gaussian/seed_XX.",
    )
    parser.add_argument("--pca-rank", type=int, default=DEFAULT_PCA_RANK)
    return parser.parse_args()


def normalize_cifar_images(images: np.ndarray) -> np.ndarray:
    images = images.transpose(0, 3, 1, 2).astype(np.float32) / 255.0
    return (images - 0.5) / 0.5


def estimate_class_gaussians(
    images: np.ndarray,
    labels: np.ndarray,
    rank: int,
    seed: int,
) -> Dict[str, np.ndarray]:
    """Fit class means and randomized low-rank-plus-diagonal covariances."""
    flattened = images.reshape(len(images), -1)
    class_means = []
    bases = []
    eigenvalues = []
    residual_variances = []
    class_counts = []
    rng = np.random.default_rng(seed)

    for class_id in range(NUM_CLASSES):
        class_data = flattened[labels == class_id]
        if len(class_data) < rank + 2:
            raise ValueError(
                f"Class {class_id} has {len(class_data)} fit images; "
                f"need at least {rank + 2} for PCA rank {rank}."
            )
        mean = class_data.mean(axis=0, dtype=np.float64).astype(np.float32)
        centered = class_data - mean
        component_count = min(rank + 16, len(class_data) - 1, centered.shape[1])
        omega = rng.standard_normal((centered.shape[1], component_count)).astype(np.float32)
        q, _ = np.linalg.qr(centered @ omega, mode="reduced")
        for _ in range(2):
            q, _ = np.linalg.qr(centered @ (centered.T @ q), mode="reduced")
        compressed = q.T @ centered
        _, singular_values, right_vectors = np.linalg.svd(compressed, full_matrices=False)
        effective_rank = min(rank, len(singular_values))
        basis = right_vectors[:effective_rank].astype(np.float32)
        variances = (singular_values[:effective_rank] ** 2 / (len(class_data) - 1)).astype(np.float32)
        total_variance = np.sum(centered * centered, axis=0) / (len(class_data) - 1)
        captured_variance = np.sum((basis * basis) * variances[:, None], axis=0)
        residual = np.maximum(total_variance - captured_variance, 0.0).astype(np.float32)

        class_means.append(mean)
        bases.append(basis)
        eigenvalues.append(variances)
        residual_variances.append(residual)
        class_counts.append(len(class_data))
        print(
            f"fit_gaussian class={class_id} n={len(class_data)} rank={effective_rank} "
            f"captured_variance_fraction="
            f"{float(variances.sum() / max(total_variance.sum(), 1e-12)):.4f}",
            flush=True,
        )

    return {
        "means": np.stack(class_means),
        "bases": np.stack(bases),
        "eigenvalues": np.stack(eigenvalues),
        "residual_variances": np.stack(residual_variances),
        "class_probabilities": np.asarray(class_counts, dtype=np.float64) / sum(class_counts),
        "class_counts": np.asarray(class_counts, dtype=np.int64),
    }


def sample_gaussian_dataset(
    stats: Dict[str, np.ndarray],
    count: int,
    seed: int,
    chunk_size: int = 512,
) -> TensorDataset:
    """Draw fresh labeled samples from the fitted class-conditional mixture."""
    rng = np.random.default_rng(seed)
    labels = rng.choice(NUM_CLASSES, size=count, p=stats["class_probabilities"])
    features = np.empty((count, int(np.prod(IMAGE_SHAPE))), dtype=np.float32)
    for class_id in range(NUM_CLASSES):
        sample_indices = np.flatnonzero(labels == class_id)
        basis = stats["bases"][class_id]
        scale = np.sqrt(stats["eigenvalues"][class_id])
        residual_scale = np.sqrt(stats["residual_variances"][class_id])
        mean = stats["means"][class_id]
        for start in range(0, len(sample_indices), chunk_size):
            target_indices = sample_indices[start : start + chunk_size]
            n = len(target_indices)
            low_rank_noise = rng.standard_normal((n, len(scale))).astype(np.float32)
            diagonal_noise = rng.standard_normal((n, features.shape[1])).astype(np.float32)
            features[target_indices] = (
                mean
                + (low_rank_noise * scale) @ basis
                + diagonal_noise * residual_scale
            )
    image_tensor = torch.from_numpy(features.reshape(count, *IMAGE_SHAPE))
    label_tensor = torch.from_numpy(labels.astype(np.int64))
    return TensorDataset(image_tensor, label_tensor)


def evaluate_pair(
    model: torch.nn.Module,
    synthetic_loader: DataLoader,
    real_loader: DataLoader,
    device: torch.device,
) -> Dict[str, float]:
    synthetic_loss, synthetic_accuracy = evaluate(model, synthetic_loader, device)
    real_loss, real_accuracy = evaluate(model, real_loader, device)
    return {
        "synthetic_heldout_loss": synthetic_loss,
        "synthetic_heldout_accuracy": synthetic_accuracy,
        "real_heldout_loss": real_loss,
        "real_heldout_accuracy": real_accuracy,
    }


def save_checkpoint(
    path: Path,
    model: torch.nn.Module,
    seed: int,
    method: str,
    phase: str,
    config: Dict[str, object],
) -> None:
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "seed": seed,
            "method": method,
            "phase": phase,
            "protocol": config,
        },
        path,
    )


def main() -> None:
    args = parse_args()
    if args.pca_rank < 1:
        raise SystemExit("--pca-rank must be positive")

    script_dir = Path(__file__).resolve().parent
    output_dir = args.output_dir or (
        script_dir / "outputs" / "synthetic_gaussian" / f"seed_{args.seed:02d}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(args.seed)

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(NORMALIZE_MEAN, NORMALIZE_STD),
        ]
    )
    cifar = datasets.CIFAR10(
        root=str(args.data_root), train=True, download=True, transform=transform
    )
    permutation = np.random.RandomState(args.seed).permutation(len(cifar))
    fit_count = int(len(cifar) * FIT_FRACTION_OF_CIFAR_TRAIN)
    fit_indices = permutation[:fit_count]
    real_heldout_indices = permutation[fit_count:].tolist()
    fit_labels = np.asarray(cifar.targets, dtype=np.int64)[fit_indices]
    fit_images = normalize_cifar_images(cifar.data[fit_indices])

    gaussian_stats = estimate_class_gaussians(
        fit_images, fit_labels, args.pca_rank, args.seed + 501
    )
    np.savez_compressed(output_dir / "gaussian_generator_stats.npz", **gaussian_stats)

    synthetic_fit = sample_gaussian_dataset(
        gaussian_stats, fit_count, args.seed + 601
    )
    synthetic_heldout_count = len(real_heldout_indices)
    synthetic_heldout = sample_gaussian_dataset(
        gaussian_stats, synthetic_heldout_count, args.seed + 602
    )
    real_heldout_loader = make_loader(cifar, real_heldout_indices, args.seed + 301, device)
    synthetic_heldout_loader = make_loader(
        synthetic_heldout, range(synthetic_heldout_count), args.seed + 302, device
    )
    full_synthetic_eval_loader = DataLoader(
        synthetic_fit, batch_size=BATCH_SIZE, shuffle=False,
        num_workers=0, pin_memory=device.type == "cuda",
    )
    half_count = int(fit_count * FIRST_STAGE_FRACTION)
    half_indices = np.random.RandomState(args.seed + 401).permutation(fit_count)[:half_count].tolist()

    config: Dict[str, object] = {
        "experiment": "CIFAR-10 class-conditional Gaussian clone",
        "architecture": "CIFAR ResNet-18 (Ash & Adams implementation)",
        "seed": args.seed,
        "source_fit_examples": fit_count,
        "synthetic_fit_examples": fit_count,
        "synthetic_heldout_examples": synthetic_heldout_count,
        "real_heldout_examples": len(real_heldout_indices),
        "fit_split_seed": args.seed,
        "gaussian_fit_source": "this seed's CIFAR-10 fit split only",
        "gaussian_covariance": f"randomized PCA rank {args.pca_rank} plus diagonal residual",
        "gaussian_pca_seed": args.seed + 501,
        "synthetic_fit_sampling_seed": args.seed + 601,
        "synthetic_heldout_sampling_seed": args.seed + 602,
        "synthetic_values_clipped_to_pixel_range": False,
        "warm_half_data_epochs": EPOCHS_PER_WARM_STAGE,
        "warm_full_data_epochs": EPOCHS_PER_WARM_STAGE,
        "cold_full_data_epochs": COLD_EPOCHS,
        "batch_size": BATCH_SIZE,
        "optimizer": "Adam, reset between warm stages",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "loss": "cross_entropy",
        "augmentation": "none",
        "normalization_mean": NORMALIZE_MEAN,
        "normalization_std": NORMALIZE_STD,
        "device": str(device),
        "real_heldout_source": "untouched third of CIFAR-10 training split",
    }
    (output_dir / "run_config.json").write_text(json.dumps(config, indent=2))

    fields = [
        "seed", "method", "phase", "stage_epoch", "total_epoch", "train_examples",
        "optimizer_updates", "learning_rate", "train_loss", "train_accuracy",
        "synthetic_heldout_loss", "synthetic_heldout_accuracy", "real_heldout_loss",
        "real_heldout_accuracy", "elapsed_seconds",
    ]
    curves_path = output_dir / "curves.csv"
    summary: Dict[str, object] = {
        "seed": args.seed,
        "architecture": config["architecture"],
        "pca_rank": args.pca_rank,
        "synthetic_fit_examples": fit_count,
        "synthetic_heldout_examples": synthetic_heldout_count,
        "real_heldout_examples": len(real_heldout_indices),
    }

    def run_arm(
        writer: csv.DictWriter,
        handle,
        method: str,
        model_seed: int,
        stages: List[Tuple[str, int, TensorDataset, List[int], int, int]],
        checkpoints: Dict[str, str],
    ) -> Dict[str, float]:
        seed_everything(model_seed)
        model = ResNet(num_classes=NUM_CLASSES).to(device)
        arm_start = time.time()
        total_updates = 0
        for phase, epochs, train_dataset, indices, sampler_seed, epoch_offset in stages:
            loader = make_loader(train_dataset, indices, sampler_seed, device)
            optimizer = make_optimizer(model)
            for stage_epoch in range(1, epochs + 1):
                train_loss, train_accuracy = train_epoch(model, loader, optimizer, device)
                total_updates += len(loader)
                heldout = evaluate_pair(
                    model, synthetic_heldout_loader, real_heldout_loader, device
                )
                total_epoch = epoch_offset + stage_epoch
                row = {
                    "seed": args.seed,
                    "method": method,
                    "phase": phase,
                    "stage_epoch": stage_epoch,
                    "total_epoch": total_epoch,
                    "train_examples": len(indices),
                    "optimizer_updates": total_updates,
                    "learning_rate": LEARNING_RATE,
                    "train_loss": train_loss,
                    "train_accuracy": train_accuracy,
                    **heldout,
                    "elapsed_seconds": time.time() - arm_start,
                }
                writer.writerow(row)
                handle.flush()
                print(
                    f"seed={args.seed} method={method} phase={phase} epoch={total_epoch} "
                    f"train_acc={train_accuracy:.4f} "
                    f"synthetic_heldout_acc={heldout['synthetic_heldout_accuracy']:.4f} "
                    f"real_heldout_acc={heldout['real_heldout_accuracy']:.4f} "
                    f"elapsed_s={row['elapsed_seconds']:.1f}",
                    flush=True,
                )
            checkpoint_path = output_dir / checkpoints[phase]
            save_checkpoint(checkpoint_path, model, args.seed, method, phase, config)

        final_train = evaluate(model, full_synthetic_eval_loader, device)
        final_heldout = evaluate_pair(
            model, synthetic_heldout_loader, real_heldout_loader, device
        )
        final_metrics = {
            "train_loss": final_train[0],
            "train_accuracy": final_train[1],
            **final_heldout,
            "fit_reached_100_percent": final_train[1] >= 1.0,
        }
        return final_metrics

    warm_stages = [
        ("half_data", EPOCHS_PER_WARM_STAGE, synthetic_fit, half_indices, args.seed + 401, 0),
        ("full_data", EPOCHS_PER_WARM_STAGE, synthetic_fit, list(range(fit_count)), args.seed + 402, EPOCHS_PER_WARM_STAGE),
    ]
    cold_stages = [
        ("full_data", COLD_EPOCHS, synthetic_fit, list(range(fit_count)), args.seed + 403, 0),
    ]
    with curves_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        summary["warm_start_final"] = run_arm(
            writer, handle, "warm_start", args.seed + 101, warm_stages,
            {"half_data": "warm_after_half.pt", "full_data": "warm_final.pt"},
        )
        summary["cold_start_final"] = run_arm(
            writer, handle, "cold_start", args.seed + 202, cold_stages,
            {"full_data": "cold_final.pt"},
        )

    summary["warm_minus_cold_synthetic_heldout_accuracy"] = (
        summary["warm_start_final"]["synthetic_heldout_accuracy"]
        - summary["cold_start_final"]["synthetic_heldout_accuracy"]
    )
    summary["warm_minus_cold_real_heldout_accuracy"] = (
        summary["warm_start_final"]["real_heldout_accuracy"]
        - summary["cold_start_final"]["real_heldout_accuracy"]
    )
    summary["warm_minus_cold_synthetic_heldout_loss"] = (
        summary["warm_start_final"]["synthetic_heldout_loss"]
        - summary["cold_start_final"]["synthetic_heldout_loss"]
    )
    summary["warm_minus_cold_real_heldout_loss"] = (
        summary["warm_start_final"]["real_heldout_loss"]
        - summary["cold_start_final"]["real_heldout_loss"]
    )
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"summary={json.dumps(summary, sort_keys=True)}", flush=True)


if __name__ == "__main__":
    main()
