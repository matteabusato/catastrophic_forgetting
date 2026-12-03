#!/usr/bin/env python3
"""Compare CIFAR-10 image distributions for the class pairs used in the runs.

All moments are computed from CIFAR-10's official training split only. For each
pair and seed, the training images are divided using the ResNet experiment's
stratified 2/3 fit and 1/3 held-out split. The official test split is not read.
This is a CPU-only descriptive analysis; it does not fit models or full dense
3072x3072 covariance matrices.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import pickle
import tarfile
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Tuple
from urllib.request import urlopen

import numpy as np


CLASS_NAMES = (
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
)
PAIRS: Tuple[Tuple[str, Tuple[int, int]], ...] = (
    ("cat_dog", (3, 5)),
    ("automobile_truck", (1, 9)),
    ("airplane_frog", (0, 6)),
    ("airplane_automobile", (0, 1)),
)
FIT_FRACTION = 2.0 / 3.0
EPSILON = 1e-8
CIFAR10_URL = "https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz"
CIFAR10_ARCHIVE = "cifar-10-python.tar.gz"
CIFAR10_DIR = "cifar-10-batches-py"
CIFAR10_MD5 = "c58f30108f718f92721af3b95e74349a"


def log(message: str) -> None:
    timestamp = datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
    print(f"[{timestamp}] {message}", flush=True)


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root", type=Path,
        default=Path(os.environ.get("CIFAR10_ROOT", script_dir / "data")),
        help="CIFAR-10 cache/download directory (default: warm_start/data).",
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=script_dir / "outputs" / "cifar_pair_distributions",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    return parser.parse_args()


def split_pair(
    targets: np.ndarray, class_ids: Tuple[int, int], seed: int
) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    """Match the ResNet runner's seeded, class-stratified fit/held-out split."""
    rng = np.random.RandomState(seed)
    result = {}
    for class_id in class_ids:
        indices = np.flatnonzero(targets == class_id)
        indices = rng.permutation(indices)
        fit_count = int(len(indices) * FIT_FRACTION)
        result[class_id] = (indices[:fit_count], indices[fit_count:])
    return result


def image_moments(images_uint8: np.ndarray) -> Dict[str, object]:
    """Compute exact per-pixel mean and unbiased variance for one image split."""
    pixels = images_uint8.reshape(len(images_uint8), -1).astype(np.float64) / 255.0
    mean = pixels.mean(axis=0)
    variance = pixels.var(axis=0, ddof=1) if len(pixels) > 1 else np.zeros_like(mean)
    mean_image = mean.reshape(32, 32, 3)
    variance_image = variance.reshape(32, 32, 3)
    return {
        "n": len(images_uint8),
        "mean": mean,
        "variance": variance,
        "mean_image": mean_image,
        "std_image": np.sqrt(variance_image.mean(axis=2)),
        "mean_rgb": mean_image.mean(axis=(0, 1)),
        "mean_pixel_variance": float(variance.mean()),
        "total_variance": float(variance.sum()),
    }


def class_moment_row(
    pair_name: str,
    seed: int,
    class_id: int,
    fit: Dict[str, object],
    heldout: Dict[str, object],
) -> Dict[str, object]:
    fit_mean = fit["mean"]
    held_mean = heldout["mean"]
    fit_var = fit["variance"]
    held_var = heldout["variance"]
    rgb = fit["mean_rgb"]
    return {
        "pair": pair_name,
        "seed": seed,
        "class_id": class_id,
        "class_name": CLASS_NAMES[class_id],
        "fit_n": fit["n"],
        "heldout_n": heldout["n"],
        "fit_mean_r": float(rgb[0]),
        "fit_mean_g": float(rgb[1]),
        "fit_mean_b": float(rgb[2]),
        "fit_mean_pixel_variance": fit["mean_pixel_variance"],
        "fit_total_pixel_variance": fit["total_variance"],
        "heldout_mean_pixel_variance": heldout["mean_pixel_variance"],
        "fit_to_heldout_mean_rms_shift": float(np.sqrt(np.mean((fit_mean - held_mean) ** 2))),
        "fit_to_heldout_variance_relative_l1": float(
            np.mean(np.abs(fit_var - held_var) / np.maximum(np.maximum(fit_var, held_var), 1e-6))
        ),
    }


def pair_moment_row(
    pair_name: str,
    seed: int,
    class_a: int,
    class_b: int,
    fit_a: Dict[str, object],
    fit_b: Dict[str, object],
    held_a: Dict[str, object],
    held_b: Dict[str, object],
) -> Dict[str, object]:
    delta = fit_a["mean"] - fit_b["mean"]
    pooled_variance = 0.5 * (fit_a["variance"] + fit_b["variance"])
    standardized = np.abs(delta) / np.sqrt(pooled_variance + EPSILON)
    held_delta = held_a["mean"] - held_b["mean"]
    return {
        "pair": pair_name,
        "seed": seed,
        "class_a": CLASS_NAMES[class_a],
        "class_b": CLASS_NAMES[class_b],
        "fit_mean_difference_rms": float(np.sqrt(np.mean(delta**2))),
        "fit_mean_difference_l2": float(np.linalg.norm(delta)),
        "fit_mean_abs_standardized_difference": float(standardized.mean()),
        "heldout_mean_difference_rms": float(np.sqrt(np.mean(held_delta**2))),
        "fit_heldout_separation_rms_change": float(
            np.sqrt(np.mean(held_delta**2)) - np.sqrt(np.mean(delta**2))
        ),
        "fit_pooled_mean_pixel_variance": float(
            0.5 * (fit_a["mean_pixel_variance"] + fit_b["mean_pixel_variance"])
        ),
    }


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_cifar10_training_data(data_root: Path) -> Tuple[np.ndarray, np.ndarray]:
    """Load only the five official training batches, downloading if needed."""
    data_root.mkdir(parents=True, exist_ok=True)
    batch_dir = data_root / CIFAR10_DIR
    batch_paths = [batch_dir / f"data_batch_{index}" for index in range(1, 6)]
    if not all(path.is_file() for path in batch_paths):
        archive_path = data_root / CIFAR10_ARCHIVE
        if not archive_path.is_file():
            temp_path = archive_path.with_suffix(archive_path.suffix + ".part")
            log(f"Downloading official CIFAR-10 Python archive from {CIFAR10_URL}")
            digest = hashlib.md5()
            downloaded = 0
            last_reported = 0
            with urlopen(CIFAR10_URL, timeout=60) as response, temp_path.open("wb") as output:
                content_length = int(response.headers.get("Content-Length", "0"))
                while True:
                    chunk = response.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    output.write(chunk)
                    digest.update(chunk)
                    downloaded += len(chunk)
                    if downloaded - last_reported >= 16 * 1024 * 1024:
                        total_text = f"/{content_length / 1e6:.0f} MB" if content_length else ""
                        log(f"  downloaded {downloaded / 1e6:.0f} MB{total_text}")
                        last_reported = downloaded
            actual_md5 = digest.hexdigest()
            if actual_md5 != CIFAR10_MD5:
                temp_path.unlink(missing_ok=True)
                raise RuntimeError(
                    f"CIFAR-10 archive checksum mismatch: expected {CIFAR10_MD5}, "
                    f"received {actual_md5}"
                )
            temp_path.replace(archive_path)
            log(f"Download complete: {downloaded / 1e6:.1f} MB (checksum verified)")
        else:
            log(f"Using existing CIFAR-10 archive: {archive_path}")
        log(f"Extracting CIFAR-10 Python batches under {data_root}")
        with tarfile.open(archive_path, "r:gz") as archive:
            root_resolved = data_root.resolve()
            for member in archive.getmembers():
                member_path = (data_root / member.name).resolve()
                if member_path != root_resolved and root_resolved not in member_path.parents:
                    raise RuntimeError(f"Unsafe path in CIFAR-10 archive: {member.name}")
            archive.extractall(data_root)
        log("Extraction complete")

    image_batches = []
    target_batches = []
    for index, path in enumerate(batch_paths, start=1):
        with path.open("rb") as handle:
            batch = pickle.load(handle, encoding="bytes")
        batch_images = np.asarray(batch[b"data"], dtype=np.uint8)
        batch_images = batch_images.reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
        image_batches.append(batch_images)
        target_batches.append(np.asarray(batch[b"labels"], dtype=np.int64))
        log(f"Loaded CIFAR training batch {index}/5 ({len(batch_images)} images)")
    images = np.concatenate(image_batches, axis=0)
    targets = np.concatenate(target_batches, axis=0)
    del image_batches, target_batches
    return images, targets


def plot_pair_class_moments(
    moments: Dict[str, Dict[int, Dict[str, object]]], output_path: Path
) -> None:
    import matplotlib.pyplot as plt

    max_std = max(
        float(moments[pair][class_id]["std_image"].max())
        for pair, class_ids in PAIRS
        for class_id in class_ids
    )
    fig, axes = plt.subplots(len(PAIRS), 4, figsize=(10, 2.6 * len(PAIRS)), squeeze=False)
    for row, (pair_name, class_ids) in enumerate(PAIRS):
        first, second = class_ids
        pair_moments = moments[pair_name]
        axes[row, 0].imshow(pair_moments[first]["mean_image"])
        axes[row, 0].set_title(f"{CLASS_NAMES[first]} mean")
        axes[row, 1].imshow(pair_moments[second]["mean_image"])
        axes[row, 1].set_title(f"{CLASS_NAMES[second]} mean")
        axes[row, 2].imshow(pair_moments[first]["std_image"], cmap="magma", vmin=0, vmax=max_std)
        axes[row, 2].set_title(f"{CLASS_NAMES[first]} pixel std")
        axes[row, 3].imshow(pair_moments[second]["std_image"], cmap="magma", vmin=0, vmax=max_std)
        axes[row, 3].set_title(f"{CLASS_NAMES[second]} pixel std")
        axes[row, 0].set_ylabel(pair_name.replace("_", " vs "))
        for axis in axes[row]:
            axis.set_xticks([])
            axis.set_yticks([])
    fig.suptitle("CIFAR-10 class moments from each pair's seed-0 fit split")
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def plot_pair_summaries(rows: List[Dict[str, object]], output_path: Path) -> None:
    import matplotlib.pyplot as plt

    pair_names = [name for name, _ in PAIRS]
    means = []
    stds = []
    shift_means = []
    shift_stds = []
    for pair in pair_names:
        values = np.asarray([
            float(row["fit_mean_abs_standardized_difference"])
            for row in rows if row["pair"] == pair
        ])
        changes = np.asarray([
            float(row["fit_heldout_separation_rms_change"])
            for row in rows if row["pair"] == pair
        ])
        means.append(float(values.mean()))
        stds.append(float(values.std(ddof=1)) if len(values) > 1 else 0.0)
        shift_means.append(float(changes.mean()))
        shift_stds.append(float(changes.std(ddof=1)) if len(changes) > 1 else 0.0)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5), constrained_layout=True)
    x = np.arange(len(pair_names))
    axes[0].bar(x, means, yerr=stds, capsize=4, color="#4776a8")
    axes[0].set_title("Fit-split class mean separation")
    axes[0].set_ylabel("Mean absolute standardized pixel difference")
    axes[1].bar(x, shift_means, yerr=shift_stds, capsize=4, color="#d97832")
    axes[1].axhline(0, color="0.4", linewidth=1)
    axes[1].set_title("Change in separation on held-out images")
    axes[1].set_ylabel("Held-out minus fit mean-distance RMS")
    for axis in axes:
        axis.set_xticks(x, [name.replace("_", " vs ") for name in pair_names], rotation=25, ha="right")
        axis.grid(axis="y", alpha=0.25)
    fig.suptitle("CIFAR-10 pair distribution summaries across split seeds")
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if not args.seeds or any(seed < 0 for seed in args.seeds):
        raise ValueError("--seeds must contain one or more non-negative integers")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(args.output_dir / ".matplotlib_cache"))
    try:
        import matplotlib  # noqa: F401
    except ImportError as error:
        raise SystemExit("This script requires Matplotlib; install it with `python -m pip install matplotlib`.") from error
    log(f"Starting CPU-only CIFAR-10 distribution analysis; seeds={args.seeds}")
    log(f"data_root={args.data_root}; output_dir={args.output_dir}")
    log("Loading official CIFAR-10 training split only; test split will not be opened")

    start_time = time.time()
    images, targets = load_cifar10_training_data(args.data_root)
    log(f"Loaded {len(images)} training images with shape={images.shape[1:]}")

    class_rows: List[Dict[str, object]] = []
    pair_rows: List[Dict[str, object]] = []
    seed0_pair_moments: Dict[str, Dict[int, Dict[str, object]]] = {}
    total = len(PAIRS) * len(args.seeds)
    completed = 0
    for pair_name, class_ids in PAIRS:
        log(f"Pair {pair_name}: {CLASS_NAMES[class_ids[0]]} ({class_ids[0]}) vs "
            f"{CLASS_NAMES[class_ids[1]]} ({class_ids[1]})")
        for seed in args.seeds:
            completed += 1
            splits = split_pair(targets, class_ids, seed)
            pair_stats = {}
            seed0_pair_moments.setdefault(pair_name, {})
            for class_id in class_ids:
                fit_indices, held_indices = splits[class_id]
                fit_stats = image_moments(images[fit_indices])
                held_stats = image_moments(images[held_indices])
                pair_stats[class_id] = (fit_stats, held_stats)
                class_rows.append(class_moment_row(
                    pair_name, seed, class_id, fit_stats, held_stats
                ))
                if seed == 0:
                    seed0_pair_moments[pair_name][class_id] = fit_stats
                log(
                    f"  seed={seed} class={CLASS_NAMES[class_id]} "
                    f"fit={fit_stats['n']} heldout={held_stats['n']} "
                    f"fit_pixel_std={np.sqrt(fit_stats['mean_pixel_variance']):.4f}"
                )
            fit_a, held_a = pair_stats[class_ids[0]]
            fit_b, held_b = pair_stats[class_ids[1]]
            row = pair_moment_row(
                pair_name, seed, class_ids[0], class_ids[1],
                fit_a, fit_b, held_a, held_b,
            )
            pair_rows.append(row)
            log(
                f"  pair_seed_done={completed}/{total} "
                f"standardized_mean_separation={row['fit_mean_abs_standardized_difference']:.4f} "
                f"fit_to_heldout_separation_change={row['fit_heldout_separation_rms_change']:+.5f} "
                f"elapsed_min={(time.time() - start_time) / 60:.1f}"
            )

    class_csv = args.output_dir / "class_moments_by_seed.csv"
    pair_csv = args.output_dir / "pair_separation_by_seed.csv"
    write_csv(class_csv, class_rows)
    write_csv(pair_csv, pair_rows)
    log("Saved per-class and per-pair CSV summaries")

    means_path = args.output_dir / "class_means_and_pixel_std_seed00.png"
    plot_pair_class_moments(seed0_pair_moments, means_path)
    pair_plot_path = args.output_dir / "pair_separation_summary.png"
    plot_pair_summaries(pair_rows, pair_plot_path)
    log(f"Saved plot={means_path}")
    log(f"Saved plot={pair_plot_path}")
    log(f"Saved class_csv={class_csv}")
    log(f"Saved pair_csv={pair_csv}")
    log(f"Finished in {(time.time() - start_time) / 60:.1f} minutes")


if __name__ == "__main__":
    main()
