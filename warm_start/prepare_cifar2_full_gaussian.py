#!/usr/bin/env python3
"""Fit full empirical CIFAR-10 Gaussian moments for a selected class pair.

Moments are estimated once from the official CIFAR-10 training split only.
The official test split is never used here. The saved full covariance matrices
are not rank-truncated; independent fixed synthetic train and held-out samples
are drawn from the resulting two-class Gaussian mixture for reuse across all
model seeds.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
from torchvision import datasets


ALL_CLASS_NAMES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)
IMAGE_SHAPE = (3, 32, 32)
NUM_FEATURES = int(np.prod(IMAGE_SHAPE))
PIXEL_MEAN = 0.5
PIXEL_STD = 0.5
SAMPLES_PER_CLASS = 5000
SYNTHETIC_TRAIN_SIZE = 10000
SYNTHETIC_HELDOUT_SIZE = 10000
SAMPLE_SEED = 71001
HELDOUT_SAMPLE_SEED = 71002
SAMPLE_CHUNK_SIZE = 512


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root", type=Path,
        default=Path(os.environ.get("CIFAR10_ROOT", script_dir / "data")),
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=script_dir / "outputs" / "cifar2_full_gaussian" / "data",
    )
    parser.add_argument(
        "--class-ids", type=int, nargs=2, default=(0, 1), metavar=("A", "B"),
        help="Two CIFAR-10 class IDs; default: 0 1 (airplane, automobile).",
    )
    return parser.parse_args()


def normalized_flattened_images(images: np.ndarray) -> np.ndarray:
    images = images.transpose(0, 3, 1, 2).astype(np.float64) / 255.0
    images = (images - PIXEL_MEAN) / PIXEL_STD
    return images.reshape(len(images), NUM_FEATURES)


def fit_full_empirical_gaussians(
    images: np.ndarray, labels: np.ndarray, class_ids: Tuple[int, int], class_names: Tuple[str, str]
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    flattened = normalized_flattened_images(images)
    means = np.empty((2, NUM_FEATURES), dtype=np.float64)
    covariances = np.empty((2, NUM_FEATURES, NUM_FEATURES), dtype=np.float64)
    counts = np.empty(2, dtype=np.int64)

    for mixture_id, class_id in enumerate(class_ids):
        class_images = flattened[labels == class_id]
        counts[mixture_id] = len(class_images)
        if len(class_images) < NUM_FEATURES + 1:
            raise ValueError(
                f"Class {class_names[mixture_id]} has {len(class_images)} images; "
                f"full-rank sample covariance in {NUM_FEATURES} dimensions needs "
                f"at least {NUM_FEATURES + 1}."
            )
        mean = class_images.mean(axis=0)
        centered = class_images - mean
        covariance = centered.T @ centered / (len(class_images) - 1)
        covariance = (covariance + covariance.T) * 0.5
        means[mixture_id] = mean
        covariances[mixture_id] = covariance
        print(
            f"fit_moments class={class_names[mixture_id]} n={len(class_images)} "
            f"dimension={NUM_FEATURES} covariance=full_empirical",
            flush=True,
        )
    return means, covariances, counts


def factor_covariance(covariance: np.ndarray, class_name: str):
    """Return an exact full spectral factor, clipping only negative roundoff."""
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    largest = max(float(eigenvalues[-1]), 1e-30)
    minimum = float(eigenvalues[0])
    tolerance = largest * 1e-8
    if minimum < -tolerance:
        raise ValueError(
            f"{class_name} covariance has a materially negative eigenvalue "
            f"({minimum:.4e}; largest={largest:.4e}); refusing to alter it."
        )
    negative_count = int(np.count_nonzero(eigenvalues < 0.0))
    eigenvalues = np.maximum(eigenvalues, 0.0)
    factor = (eigenvectors * np.sqrt(eigenvalues)[None, :]).astype(np.float32)
    diagnostics = {
        "minimum_eigenvalue_before_roundoff_clip": minimum,
        "maximum_eigenvalue": float(eigenvalues[-1]),
        "negative_eigenvalues_clipped_as_roundoff": negative_count,
        "rank_truncation": "none",
    }
    print(
        f"factor_covariance class={class_name} min_eig={minimum:.4e} "
        f"max_eig={eigenvalues[-1]:.4e} roundoff_clipped={negative_count}",
        flush=True,
    )
    return factor, diagnostics


def sample_class(
    mean: np.ndarray, factor: np.ndarray, count: int, rng: np.random.Generator
) -> np.ndarray:
    samples = np.empty((count, NUM_FEATURES), dtype=np.float32)
    mean32 = mean.astype(np.float32)
    for start in range(0, count, SAMPLE_CHUNK_SIZE):
        end = min(start + SAMPLE_CHUNK_SIZE, count)
        noise = rng.standard_normal((end - start, NUM_FEATURES)).astype(np.float32)
        samples[start:end] = mean32 + noise @ factor.T
    return samples


def sample_mixture(
    means: np.ndarray,
    factors: List[np.ndarray],
    sample_count: int,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    class_counts = [sample_count // 2, sample_count - sample_count // 2]
    labels = np.concatenate(
        [np.full(count, class_id, dtype=np.int64) for class_id, count in enumerate(class_counts)]
    )
    rng.shuffle(labels)
    images = np.empty((sample_count, NUM_FEATURES), dtype=np.float32)
    for class_id, count in enumerate(class_counts):
        indices = np.flatnonzero(labels == class_id)
        images[indices] = sample_class(means[class_id], factors[class_id], count, rng)
    return images.reshape(sample_count, *IMAGE_SHAPE), labels


def main() -> None:
    args = parse_args()
    class_ids = tuple(args.class_ids)
    if len(set(class_ids)) != 2 or any(value < 0 or value >= 10 for value in class_ids):
        raise ValueError("--class-ids must be two distinct IDs from 0 through 9")
    class_names = tuple(ALL_CLASS_NAMES[class_id] for class_id in class_ids)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stats_path = args.output_dir / "generator_stats.npz"
    samples_path = args.output_dir / "synthetic_data.npz"
    config_path = args.output_dir / "generator_config.json"
    if any(path.exists() for path in (stats_path, samples_path, config_path)):
        raise FileExistsError(
            f"Prepared generator artifacts already exist in {args.output_dir}; "
            "choose a new output directory rather than overwrite the fixed dataset."
        )

    trainset = datasets.CIFAR10(
        root=str(args.data_root), train=True, download=True, transform=None
    )
    raw_images = np.asarray(trainset.data)
    raw_labels = np.asarray(trainset.targets, dtype=np.int64)
    selected = np.isin(raw_labels, class_ids)
    class_images = raw_images[selected]
    class_labels = raw_labels[selected]

    means, covariances, class_counts = fit_full_empirical_gaussians(
        class_images, class_labels, class_ids, class_names
    )
    factors = []
    eigendiagnostics: Dict[str, Dict[str, object]] = {}
    for mixture_id, class_name in enumerate(class_names):
        factor, diagnostics = factor_covariance(
            covariances[mixture_id], class_name
        )
        factors.append(factor)
        eigendiagnostics[class_name] = diagnostics

    train_images, train_labels = sample_mixture(
        means, factors, SYNTHETIC_TRAIN_SIZE, SAMPLE_SEED
    )
    heldout_images, heldout_labels = sample_mixture(
        means, factors, SYNTHETIC_HELDOUT_SIZE, HELDOUT_SAMPLE_SEED
    )

    np.savez_compressed(
        stats_path,
        class_ids=np.asarray(class_ids, dtype=np.int64),
        class_names=np.asarray(class_names),
        class_counts=class_counts,
        means=means,
        covariances=covariances,
        normalization_mean=np.asarray(PIXEL_MEAN),
        normalization_std=np.asarray(PIXEL_STD),
        covariance_ddof=np.asarray(1, dtype=np.int64),
    )
    np.savez_compressed(
        samples_path,
        train_images=train_images,
        train_labels=train_labels,
        synthetic_heldout_images=heldout_images,
        synthetic_heldout_labels=heldout_labels,
    )
    config = {
        "dataset_source": "official CIFAR-10 training split only; official test split excluded",
        "class_ids": list(class_ids),
        "class_names": list(class_names),
        "real_examples_per_class_used_for_moments": class_counts.tolist(),
        "feature_dimension": NUM_FEATURES,
        "covariance_estimator": "unbiased full empirical covariance X_centered.T @ X_centered / (n - 1)",
        "covariance_rank_approximation": "none",
        "covariance_factorization_for_sampling": "full eigendecomposition; only negative roundoff eigenvalues clipped to zero",
        "eigenvalue_diagnostics": eigendiagnostics,
        "normalization": {"mean": PIXEL_MEAN, "std": PIXEL_STD},
        "synthetic_train_size": SYNTHETIC_TRAIN_SIZE,
        "synthetic_heldout_size": SYNTHETIC_HELDOUT_SIZE,
        "train_sampling_seed": SAMPLE_SEED,
        "heldout_sampling_seed": HELDOUT_SAMPLE_SEED,
        "synthetic_values_clipped": False,
        "fixed_across_model_seeds": True,
    }
    config_path.write_text(json.dumps(config, indent=2))
    print(f"generator_stats={stats_path.resolve()}", flush=True)
    print(f"synthetic_data={samples_path.resolve()}", flush=True)
    print(f"generator_config={config_path.resolve()}", flush=True)


if __name__ == "__main__":
    main()
