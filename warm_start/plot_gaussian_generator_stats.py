#!/usr/bin/env python3
"""Plot CIFAR-10 class means and reconstructed Gaussian covariances.

The generator stores each class covariance as a low-rank PCA component plus a
diagonal residual. This script reconstructs the corresponding 3072x3072
covariance matrix for each class and saves a matrix heatmap figure, along with
a separate grid of the ten mean images.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import numpy as np


CLASS_NAMES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)
CHANNEL_SIZE = 32 * 32
NUM_FEATURES = 3 * CHANNEL_SIZE


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seed", type=int, default=0,
        help="Seed whose saved class-Gaussian statistics should be plotted.",
    )
    parser.add_argument(
        "--stats", type=Path, default=None,
        help="Path to gaussian_generator_stats.npz; defaults to the seed output directory.",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=None,
        help="Defaults to outputs/synthetic_gaussian/seed_XX/diagnostics.",
    )
    return parser.parse_args()


def reconstruct_covariances(stats: np.lib.npyio.NpzFile) -> List[np.ndarray]:
    means = stats["means"]
    bases = stats["bases"]
    eigenvalues = stats["eigenvalues"]
    residual_variances = stats["residual_variances"]

    if means.shape != (10, NUM_FEATURES):
        raise ValueError(f"Expected means with shape (10, {NUM_FEATURES}), got {means.shape}.")
    if bases.shape[0] != 10 or bases.shape[2] != NUM_FEATURES:
        raise ValueError(f"Unexpected PCA basis shape: {bases.shape}.")
    if eigenvalues.shape != bases.shape[:2]:
        raise ValueError(
            f"Eigenvalue shape {eigenvalues.shape} does not match basis {bases.shape}."
        )
    if residual_variances.shape != (10, NUM_FEATURES):
        raise ValueError(
            f"Expected residual variances with shape (10, {NUM_FEATURES}), "
            f"got {residual_variances.shape}."
        )

    covariances = []
    for class_id in range(10):
        basis = np.asarray(bases[class_id], dtype=np.float32)
        values = np.asarray(eigenvalues[class_id], dtype=np.float32)
        covariance = basis.T @ (values[:, None] * basis)
        covariance[np.diag_indices(NUM_FEATURES)] += residual_variances[class_id]
        # Remove tiny numerical asymmetries before display.
        covariance = (covariance + covariance.T) * 0.5
        covariances.append(covariance)
    return covariances


def plot_means(means: np.ndarray, output_path: Path) -> None:
    import matplotlib.pyplot as plt

    images = means.reshape(10, 3, 32, 32).transpose(0, 2, 3, 1)
    # The generator stats are in CIFAR's normalized pixel coordinates.
    images = np.clip(images * 0.5 + 0.5, 0.0, 1.0)
    fig, axes = plt.subplots(2, 5, figsize=(12, 5), constrained_layout=True)
    for class_id, axis in enumerate(axes.flat):
        axis.imshow(images[class_id])
        axis.set_title(CLASS_NAMES[class_id])
        axis.set_xticks([])
        axis.set_yticks([])
    fig.suptitle("CIFAR-10 class-conditional Gaussian means")
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_covariances(
    covariances: List[np.ndarray], output_path: Path, rank: int
) -> None:
    import matplotlib.pyplot as plt

    color_limit = max(float(np.max(np.abs(covariance))) for covariance in covariances)
    if not np.isfinite(color_limit) or color_limit <= 0:
        raise ValueError(f"Invalid covariance color scale: {color_limit}.")

    fig, axes = plt.subplots(2, 5, figsize=(17, 8), constrained_layout=True)
    image = None
    channel_centers = [CHANNEL_SIZE / 2, CHANNEL_SIZE * 1.5, CHANNEL_SIZE * 2.5]
    for class_id, (axis, covariance) in enumerate(zip(axes.flat, covariances)):
        image = axis.imshow(
            covariance,
            origin="upper",
            interpolation="nearest",
            cmap="coolwarm",
            vmin=-color_limit,
            vmax=color_limit,
            rasterized=True,
        )
        axis.set_title(CLASS_NAMES[class_id])
        axis.set_xticks(channel_centers)
        axis.set_xticklabels(("R", "G", "B"), fontsize=8)
        axis.set_yticks(channel_centers)
        axis.set_yticklabels(("R", "G", "B"), fontsize=8)
        axis.set_xlabel("Flattened pixel feature")
        axis.set_ylabel("Flattened pixel feature")
        for boundary in (CHANNEL_SIZE - 0.5, 2 * CHANNEL_SIZE - 0.5):
            axis.axvline(boundary, color="black", linewidth=0.35, alpha=0.55)
            axis.axhline(boundary, color="black", linewidth=0.35, alpha=0.55)

    fig.colorbar(
        image,
        ax=list(axes.flat),
        shrink=0.82,
        label="Covariance (normalized pixel units squared)",
    )
    fig.suptitle(
        f"Reconstructed class covariances (rank-{rank} PCA + diagonal residual)\n"
        "Shared color scale; feature order is R, G, B, with 1024 pixels per channel"
    )
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    seed_dir = script_dir / "outputs" / "synthetic_gaussian" / f"seed_{args.seed:02d}"
    stats_path = args.stats or seed_dir / "gaussian_generator_stats.npz"
    output_dir = args.output_dir or seed_dir / "diagnostics"
    output_dir.mkdir(parents=True, exist_ok=True)

    if not stats_path.is_file():
        raise SystemExit(f"Gaussian statistics file not found: {stats_path}")

    with np.load(stats_path, allow_pickle=False) as stats:
        means = np.asarray(stats["means"], dtype=np.float32)
        covariances = reconstruct_covariances(stats)
        rank = int(stats["bases"].shape[1])

    means_path = output_dir / f"class_means_seed_{args.seed:02d}.png"
    covariances_path = output_dir / f"class_covariances_seed_{args.seed:02d}.png"
    plot_means(means, means_path)
    plot_covariances(covariances, covariances_path, rank)
    print(f"means_plot={means_path.resolve()}")
    print(f"covariances_plot={covariances_path.resolve()}")


if __name__ == "__main__":
    main()
