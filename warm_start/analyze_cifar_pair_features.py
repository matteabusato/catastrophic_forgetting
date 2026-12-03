#!/usr/bin/env python3
"""Compare warm/cold ResNet feature spaces for the four CIFAR-10 class pairs.

The script loads each run's final checkpoint, extracts the 128-dimensional
penultimate representation for a seeded sample of the fit and reserved
held-out images, computes separation summaries, and plots a per-checkpoint PCA
view. PCA is fit on fit-split features only; held-out points are projected
into that basis. No CIFAR test images are used.
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import torch

from analyze_cifar_pair_distributions import (
    CLASS_NAMES,
    PAIRS,
    load_cifar10_training_data,
    split_pair,
)
from replicate_figure1 import ResNet


CHECKPOINT_METHODS = ("warm_start", "cold_start")
PAIR_OUTPUT_DIRS = {
    "airplane_automobile": "resnet18_cifar2_fixed",
}
NORMALIZE_MEAN = 0.5
NORMALIZE_STD = 0.5
EPSILON = 1e-12


def log(message: str) -> None:
    print(f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {message}", flush=True)


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path, default=script_dir / "outputs")
    parser.add_argument("--data-root", type=Path, default=script_dir / "data")
    parser.add_argument(
        "--output-dir", type=Path,
        default=script_dir / "outputs" / "cifar_pair_feature_space",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    parser.add_argument(
        "--max-per-class", type=int, default=500,
        help="Maximum fit and held-out images per class per checkpoint; 0 uses all.",
    )
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args()


def checkpoint_dir(input_root: Path, pair_name: str, seed: int) -> Path:
    experiment_dir = PAIR_OUTPUT_DIRS.get(pair_name, f"resnet18_cifar2_{pair_name}")
    return input_root / experiment_dir / f"seed_{seed:02d}"


def load_model(path: Path, seed: int, method: str, device: torch.device) -> ResNet:
    checkpoint = load_checkpoint(path, map_location=device)
    if int(checkpoint.get("seed", -1)) != seed:
        raise ValueError(f"Checkpoint seed mismatch in {path}")
    if checkpoint.get("method") != method:
        raise ValueError(f"Checkpoint method mismatch in {path}: {checkpoint.get('method')}")
    config = checkpoint.get("run_config", {})
    state = checkpoint.get("model_state_dict")
    if state is None:
        raise ValueError(f"No model_state_dict in {path}")
    class_count = int(config.get("num_classes", 2))
    model = ResNet(num_classes=class_count).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    return model


def load_checkpoint(path: Path, map_location):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:  # Compatibility with PyTorch versions before weights_only.
        return torch.load(path, map_location=map_location)


def select_indices(
    indices: np.ndarray,
    max_per_class: int,
    seed: int,
) -> np.ndarray:
    if max_per_class <= 0 or len(indices) <= max_per_class:
        return indices
    rng = np.random.RandomState(seed)
    return np.sort(rng.choice(indices, size=max_per_class, replace=False))


def extract_features(
    model: ResNet,
    images: np.ndarray,
    labels: np.ndarray,
    indices: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return penultimate vectors, labels, and final logits for chosen images."""
    feature_batches: List[np.ndarray] = []
    logit_batches: List[np.ndarray] = []
    target_batches: List[np.ndarray] = []

    def save_linear_input(_module, inputs):
        current_features.append(inputs[0].detach())

    hook = model.linear.register_forward_pre_hook(save_linear_input)
    current_features: List[torch.Tensor] = []
    try:
        with torch.inference_mode():
            for start in range(0, len(indices), batch_size):
                selected = indices[start:start + batch_size]
                batch = torch.from_numpy(images[selected].copy())
                batch = batch.permute(0, 3, 1, 2).to(device=device, dtype=torch.float32)
                batch = batch.div_(255.0).sub_(NORMALIZE_MEAN).div_(NORMALIZE_STD)
                logits = model(batch)
                features = current_features.pop().cpu().numpy()
                feature_batches.append(features)
                logit_batches.append(logits.cpu().numpy())
                target_batches.append(labels[selected])
    finally:
        hook.remove()
    return (
        np.concatenate(feature_batches),
        np.concatenate(target_batches),
        np.concatenate(logit_batches),
    )


def centroid_stats(
    fit_features: np.ndarray,
    fit_labels: np.ndarray,
    held_features: np.ndarray,
    held_labels: np.ndarray,
) -> Dict[str, float]:
    fit_centroids = np.stack([fit_features[fit_labels == label].mean(axis=0) for label in (0, 1)])
    held_centroids = np.stack([held_features[held_labels == label].mean(axis=0) for label in (0, 1)])

    fit_radii = [
        np.mean(np.sum((fit_features[fit_labels == label] - fit_centroids[label]) ** 2, axis=1))
        for label in (0, 1)
    ]
    held_radii = [
        np.mean(np.sum((held_features[held_labels == label] - held_centroids[label]) ** 2, axis=1))
        for label in (0, 1)
    ]
    fit_distance = float(np.linalg.norm(fit_centroids[0] - fit_centroids[1]))
    held_distance = float(np.linalg.norm(held_centroids[0] - held_centroids[1]))
    fit_within = float(np.sqrt(np.mean(fit_radii)))
    held_within = float(np.sqrt(np.mean(held_radii)))

    held_distances_to_fit_centroids = np.stack([
        np.sum((held_features - fit_centroids[label]) ** 2, axis=1) for label in (0, 1)
    ], axis=1)
    prototype_predictions = held_distances_to_fit_centroids.argmin(axis=1)
    prototype_accuracy = float(np.mean(prototype_predictions == held_labels))
    return {
        "fit_centroid_distance": fit_distance,
        "fit_within_class_rms_radius": fit_within,
        "fit_normalized_separation": fit_distance / max(fit_within, EPSILON),
        "heldout_centroid_distance": held_distance,
        "heldout_within_class_rms_radius": held_within,
        "heldout_normalized_separation": held_distance / max(held_within, EPSILON),
        "heldout_fit_centroid_accuracy": prototype_accuracy,
    }


def fit_pca_projection(fit_features: np.ndarray) -> Tuple[np.ndarray, float]:
    center = fit_features.mean(axis=0)
    centered = fit_features - center
    _u, singular_values, components = np.linalg.svd(centered, full_matrices=False)
    projection = components[:2].T
    explained = float(np.sum(singular_values[:2] ** 2) / max(np.sum(singular_values ** 2), EPSILON))
    return np.concatenate([center[None, :], projection.T]), explained


def project_features(features: np.ndarray, pca: np.ndarray) -> np.ndarray:
    center, components = pca[0], pca[1:]
    return (features - center) @ components.T


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if rows:
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def plot_seed_pca(
    seed: int,
    panels: List[Dict[str, object]],
    output_path: Path,
) -> None:
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(4, 2, figsize=(12, 18), constrained_layout=True)
    colors = ("#276FBF", "#E87500")
    for ax, panel in zip(axes.flat, panels):
        fit_xy = panel["fit_xy"]
        held_xy = panel["held_xy"]
        fit_labels = panel["fit_labels"]
        held_labels = panel["held_labels"]
        names = panel["class_names"]
        for label in (0, 1):
            ax.scatter(
                fit_xy[fit_labels == label, 0], fit_xy[fit_labels == label, 1],
                s=9, alpha=0.35, color=colors[label], marker="o",
                label=f"{names[label]} fit",
            )
            ax.scatter(
                held_xy[held_labels == label, 0], held_xy[held_labels == label, 1],
                s=13, alpha=0.55, color=colors[label], marker="x",
                label=f"{names[label]} held-out",
            )
        ax.set_title(
            f"{panel['pair'].replace('_', ' vs ')} — {panel['method']} "
            f"(PCA 1+2: {panel['explained']:.1%})"
        )
        ax.set_xlabel("PC 1")
        ax.set_ylabel("PC 2")
        ax.grid(alpha=0.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, fontsize=9)
    fig.suptitle(
        f"CIFAR-10 ResNet feature spaces, seed {seed}: fit circles, held-out crosses",
        fontsize=15,
    )
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def summarize(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    metrics = (
        "fit_centroid_distance", "fit_within_class_rms_radius",
        "fit_normalized_separation", "heldout_centroid_distance",
        "heldout_within_class_rms_radius", "heldout_normalized_separation",
        "heldout_fit_centroid_accuracy", "fit_classifier_accuracy",
        "heldout_classifier_accuracy",
    )
    summary_rows = []
    for pair_name, _ in PAIRS:
        for method in CHECKPOINT_METHODS:
            selected = [row for row in rows if row["pair"] == pair_name and row["method"] == method]
            for metric in metrics:
                values = np.asarray([float(row[metric]) for row in selected])
                summary_rows.append({
                    "pair": pair_name,
                    "method": method,
                    "metric": metric,
                    "n_seeds": len(values),
                    "mean": float(values.mean()),
                    "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                })
    return summary_rows


def main() -> None:
    args = parse_args()
    if args.batch_size < 1 or args.max_per_class < 0:
        raise ValueError("batch-size must be positive and max-per-class non-negative")
    if not args.seeds or any(seed < 0 or seed > 4 for seed in args.seeds):
        raise ValueError("seeds must be selected from 0 through 4")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(args.output_dir / ".matplotlib_cache"))
    device = torch.device(
        "cuda" if args.device == "auto" and torch.cuda.is_available()
        else "cpu" if args.device == "auto" else args.device
    )
    log(f"Loading CIFAR-10 official training split only; device={device}")
    start_time = time.time()
    images, original_targets = load_cifar10_training_data(args.data_root)
    log(f"Loaded {len(images)} images; feature cap={args.max_per_class or 'all'} per class/split")

    rows: List[Dict[str, object]] = []
    seed_panels: Dict[int, List[Dict[str, object]]] = {}
    total = len(PAIRS) * len(args.seeds) * len(CHECKPOINT_METHODS)
    finished = 0
    for pair_index, (pair_name, class_ids) in enumerate(PAIRS):
        binary_labels = fit_labels_for_images(original_targets, class_ids)
        for seed in args.seeds:
            seed_dir = checkpoint_dir(args.input_root, pair_name, seed)
            for method in CHECKPOINT_METHODS:
                checkpoint_path = seed_dir / ("warm_final.pt" if method == "warm_start" else "cold_final.pt")
                if not checkpoint_path.is_file():
                    raise FileNotFoundError(
                        f"Missing {method} checkpoint: {checkpoint_path}. "
                        "Copy the completed CIFAR-2 run outputs to --input-root first."
                    )
                checkpoint = load_checkpoint(checkpoint_path, map_location="cpu")
                config = checkpoint.get("run_config", {})
                configured_ids = config.get("selected_cifar_class_ids")
                if configured_ids is not None and list(configured_ids) != list(class_ids):
                    raise ValueError(
                        f"Checkpoint class IDs {configured_ids} do not match "
                        f"{pair_name} {list(class_ids)} in {checkpoint_path}"
                    )
                del checkpoint

                split = split_pair(original_targets, class_ids, seed)
                fit_parts, held_parts = [], []
                for class_id in class_ids:
                    fit_indices, held_indices = split[class_id]
                    selection_seed = seed * 1000 + pair_index * 100 + class_id
                    fit_indices = select_indices(fit_indices, args.max_per_class, selection_seed)
                    held_indices = select_indices(held_indices, args.max_per_class, selection_seed + 1)
                    fit_parts.append(fit_indices)
                    held_parts.append(held_indices)
                fit_indices = np.concatenate(fit_parts)
                held_indices = np.concatenate(held_parts)

                model = load_model(checkpoint_path, seed, method, device)
                fit_features, fit_labels, fit_logits = extract_features(
                    model, images, binary_labels,
                    fit_indices, args.batch_size, device,
                )
                held_features, held_labels, held_logits = extract_features(
                    model, images, binary_labels,
                    held_indices, args.batch_size, device,
                )
                # Use labels returned for the selected original CIFAR indices.
                del model

                stats = centroid_stats(fit_features, fit_labels, held_features, held_labels)
                row = {
                    "pair": pair_name,
                    "seed": seed,
                    "method": method,
                    "class_a": CLASS_NAMES[class_ids[0]],
                    "class_b": CLASS_NAMES[class_ids[1]],
                    "fit_images_per_class": min(args.max_per_class or 5000, len(split[class_ids[0]][0])),
                    "heldout_images_per_class": min(args.max_per_class or 5000, len(split[class_ids[0]][1])),
                    **stats,
                    "fit_classifier_accuracy": float(np.mean(fit_logits.argmax(axis=1) == fit_labels)),
                    "heldout_classifier_accuracy": float(np.mean(held_logits.argmax(axis=1) == held_labels)),
                }
                rows.append(row)

                pca_center_components, explained = fit_pca_projection(fit_features)
                panel = {
                    "pair": pair_name,
                    "method": method,
                    "class_names": [CLASS_NAMES[value] for value in class_ids],
                    "fit_xy": project_features(fit_features, pca_center_components),
                    "held_xy": project_features(held_features, pca_center_components),
                    "fit_labels": fit_labels,
                    "held_labels": held_labels,
                    "explained": explained,
                }
                seed_panels.setdefault(seed, []).append(panel)
                finished += 1
                log(
                    f"{finished}/{total} pair={pair_name} seed={seed} method={method} "
                    f"fit_sep={stats['fit_normalized_separation']:.3f} "
                    f"heldout_sep={stats['heldout_normalized_separation']:.3f} "
                    f"prototype_acc={stats['heldout_fit_centroid_accuracy']:.3f} "
                    f"elapsed_min={(time.time() - start_time) / 60:.1f}"
                )

    by_seed_path = args.output_dir / "feature_separation_by_seed.csv"
    summary_path = args.output_dir / "feature_separation_summary.csv"
    write_csv(by_seed_path, rows)
    write_csv(summary_path, summarize(rows))
    for seed, panels in seed_panels.items():
        plot_path = args.output_dir / f"feature_pca_seed_{seed:02d}.png"
        plot_seed_pca(seed, panels, plot_path)
        log(f"Saved {plot_path}")
    log(f"Saved {by_seed_path}")
    log(f"Saved {summary_path}")
    log(f"Finished in {(time.time() - start_time) / 60:.1f} minutes")


def fit_labels_for_images(original_targets: np.ndarray, class_ids: Sequence[int]) -> np.ndarray:
    mapping = {int(class_id): label for label, class_id in enumerate(class_ids)}
    return np.asarray([mapping.get(int(target), -1) for target in original_targets], dtype=np.int64)


if __name__ == "__main__":
    main()
