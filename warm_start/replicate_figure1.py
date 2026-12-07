#!/usr/bin/env python3
"""Reproduce the two-stage CIFAR-10 warm-start experiment in Ash & Adams Fig. 1.

Training choices are deliberately constants rather than CLI options so the run
uses the protocol recorded below. Only data/output locations are configurable.
Requires PyTorch, torchvision, NumPy, and (optionally, for the plot) matplotlib.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import time
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, SubsetRandomSampler
from torchvision import datasets, transforms


# Figure 1 / paper protocol. Do not change these for the reference run.
DATASET = "CIFAR-10"
MODEL = "CIFAR ResNet-18 (Ash & Adams implementation)"
NUM_SEEDS = 5
FIRST_STAGE_FRACTION = 0.5
FIT_FRACTION_OF_CIFAR_TRAIN = 2.0 / 3.0
EPOCHS_PER_WARM_STAGE = 350
COLD_EPOCHS = 700
PLOT_X_MAX = 700
LR_REWARM_PLOT_X_MAX = 1050
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.0
NUM_WORKERS = 0
NORMALIZE_MEAN = (0.5, 0.5, 0.5)
NORMALIZE_STD = (0.5, 0.5, 0.5)


class BasicBlock(nn.Module):
    """Basic residual block from the authors' CIFAR ResNet implementation."""

    expansion = 1

    def __init__(self, in_planes: int, planes: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != self.expansion * planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(
                    in_planes,
                    self.expansion * planes,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(self.expansion * planes),
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return F.relu(out)


class ResNet(nn.Module):
    """CIFAR ResNet-18: [2,2,2,2] basic blocks, widths 16/32/64/128."""

    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.in_planes = 16
        self.conv1 = nn.Conv2d(3, 16, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(16)
        self.layer1 = self._make_layer(16, num_blocks=2, stride=1)
        self.layer2 = self._make_layer(32, num_blocks=2, stride=2)
        self.layer3 = self._make_layer(64, num_blocks=2, stride=2)
        self.layer4 = self._make_layer(128, num_blocks=2, stride=2)
        self.linear = nn.Linear(128, num_classes)

    def _make_layer(self, planes: int, num_blocks: int, stride: int) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for block_stride in strides:
            layers.append(BasicBlock(self.in_planes, planes, block_stride))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = F.avg_pool2d(out, 4)
        out = torch.flatten(out, 1)
        return self.linear(out)


def parse_args() -> argparse.Namespace:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        type=Path,
        default=Path(os.environ.get("CIFAR10_ROOT", here / "data")),
        help="Directory for torchvision's CIFAR-10 files (downloaded if absent).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(os.environ.get("WARM_START_OUTPUT_DIR", here / "outputs")),
        help="Directory for metrics, checkpoints, and the summary plot.",
    )
    parser.add_argument(
        "--plot-only",
        action="store_true",
        help="Regenerate the figure from saved per-seed curves without training.",
    )
    parser.add_argument(
        "--include-lr-rewarm",
        action="store_true",
        help="Add the saved LR-rewarming curves to the Figure 1 plot.",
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


def make_loader(
    dataset: datasets.CIFAR10,
    indices: Iterable[int],
    generator_seed: int,
    device: torch.device,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(generator_seed)
    sampler = SubsetRandomSampler(list(indices), generator=generator)
    return DataLoader(
        dataset,
        batch_size=BATCH_SIZE,
        sampler=sampler,
        num_workers=NUM_WORKERS,
        pin_memory=(device.type == "cuda"),
    )


def train_epoch(
    model: nn.Module, loader: DataLoader, optimizer: torch.optim.Optimizer, device: torch.device
) -> Tuple[float, float]:
    model.train()
    criterion = nn.CrossEntropyLoss()
    loss_sum = 0.0
    correct = 0
    count = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        n = labels.size(0)
        loss_sum += loss.item() * n
        correct += (logits.argmax(dim=1) == labels).sum().item()
        count += n
    return loss_sum / count, correct / count


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> Tuple[float, float]:
    model.eval()
    criterion = nn.CrossEntropyLoss(reduction="sum")
    loss_sum = 0.0
    correct = 0
    count = 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        logits = model(images)
        loss_sum += criterion(logits, labels).item()
        correct += (logits.argmax(dim=1) == labels).sum().item()
        count += labels.size(0)
    return loss_sum / count, correct / count


def make_optimizer(model: nn.Module) -> torch.optim.Optimizer:
    # A new Adam instance is made for each stage, resetting its moment state.
    return torch.optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)


def save_checkpoint(path: Path, model: nn.Module, seed: int, method: str) -> None:
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "seed": seed,
            "method": method,
            "protocol": protocol_metadata(),
        },
        path,
    )


def protocol_metadata() -> Dict[str, object]:
    return {
        "dataset": DATASET,
        "model": MODEL,
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "batch_size": BATCH_SIZE,
        "loss": "cross_entropy",
        "augmentation": "none",
        "normalization_mean": NORMALIZE_MEAN,
        "normalization_std": NORMALIZE_STD,
        "fit_fraction_of_cifar_train": FIT_FRACTION_OF_CIFAR_TRAIN,
        "first_stage_fraction_of_fit_split": FIRST_STAGE_FRACTION,
        "warm_stage_epochs": EPOCHS_PER_WARM_STAGE,
        "cold_epochs": COLD_EPOCHS,
        "num_seeds": NUM_SEEDS,
        "optimizer_state_reset_between_warm_stages": True,
        "evaluation": "held-out third of CIFAR-10 training set",
    }


def run_seed(
    seed: int,
    trainset: datasets.CIFAR10,
    output_dir: Path,
    device: torch.device,
) -> List[Dict[str, object]]:
    seed_dir = output_dir / f"seed_{seed:02d}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    curves_path = seed_dir / "curves.csv"
    curves_path.write_text(
        "seed,method,epoch,stage,train_examples,train_loss,train_accuracy,heldout_loss,heldout_accuracy\n"
    )

    # Match the authors' released data protocol: hold out a random third of the
    # provided CIFAR-10 training set, then use half of the remaining fit split
    # for warm-start pretraining.
    indices = np.random.RandomState(seed).permutation(len(trainset))
    n_fit = int(len(trainset) * FIT_FRACTION_OF_CIFAR_TRAIN)
    fit_indices = indices[:n_fit].tolist()
    val_indices = indices[n_fit:].tolist()
    n_first = int(len(fit_indices) * FIRST_STAGE_FRACTION)
    first_indices = fit_indices[:n_first]

    val_loader = make_loader(trainset, val_indices, seed + 301, device)
    rows: List[Dict[str, object]] = []

    # Warm-start arm: 350 epochs on the first half, then 350 on all fit data.
    seed_everything(seed + 101)
    warm_model = ResNet(num_classes=10).to(device)
    warm_stage1_loader = make_loader(trainset, first_indices, seed + 401, device)
    optimizer = make_optimizer(warm_model)
    start_time = time.time()
    for epoch in range(1, EPOCHS_PER_WARM_STAGE + 1):
        train_loss, train_acc = train_epoch(warm_model, warm_stage1_loader, optimizer, device)
        val_loss, val_acc = evaluate(warm_model, val_loader, device)
        row = {
            "seed": seed,
            "method": "warm_start",
            "epoch": epoch,
            "stage": "half_data",
            "train_examples": len(first_indices),
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "heldout_loss": val_loss,
            "heldout_accuracy": val_acc,
        }
        rows.append(row)
        append_row(curves_path, row)
        print_row(row, start_time)

    save_checkpoint(seed_dir / "warm_after_half.pt", warm_model, seed, "warm_after_half")

    full_warm_loader = make_loader(trainset, fit_indices, seed + 402, device)
    optimizer = make_optimizer(warm_model)  # deliberately reset optimizer state
    for stage_epoch in range(1, EPOCHS_PER_WARM_STAGE + 1):
        train_loss, train_acc = train_epoch(warm_model, full_warm_loader, optimizer, device)
        val_loss, val_acc = evaluate(warm_model, val_loader, device)
        row = {
            "seed": seed,
            "method": "warm_start",
            "epoch": EPOCHS_PER_WARM_STAGE + stage_epoch,
            "stage": "full_data",
            "train_examples": len(fit_indices),
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "heldout_loss": val_loss,
            "heldout_accuracy": val_acc,
        }
        rows.append(row)
        append_row(curves_path, row)
        print_row(row, start_time)

    save_checkpoint(seed_dir / "warm_final.pt", warm_model, seed, "warm_start")

    # Cold-start arm: fresh initialization and full fit split from epoch 1.
    seed_everything(seed + 202)
    cold_model = ResNet(num_classes=10).to(device)
    cold_loader = make_loader(trainset, fit_indices, seed + 403, device)
    optimizer = make_optimizer(cold_model)
    cold_start_time = time.time()
    for epoch in range(1, COLD_EPOCHS + 1):
        train_loss, train_acc = train_epoch(cold_model, cold_loader, optimizer, device)
        val_loss, val_acc = evaluate(cold_model, val_loader, device)
        row = {
            "seed": seed,
            "method": "cold_start",
            "epoch": epoch,
            "stage": "full_data",
            "train_examples": len(fit_indices),
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "heldout_loss": val_loss,
            "heldout_accuracy": val_acc,
        }
        rows.append(row)
        append_row(curves_path, row)
        print_row(row, cold_start_time)

    save_checkpoint(seed_dir / "cold_final.pt", cold_model, seed, "cold_start")
    return rows


def print_row(row: Dict[str, object], start_time: float) -> None:
    elapsed = time.time() - start_time
    print(
        f"seed={row['seed']} method={row['method']} epoch={row['epoch']} "
        f"stage={row['stage']} train_acc={row['train_accuracy']:.4f} "
        f"heldout_acc={row['heldout_accuracy']:.4f} elapsed_s={elapsed:.1f}",
        flush=True,
    )


def write_rows(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def append_row(path: Path, row: Dict[str, object]) -> None:
    with path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row.keys()))
        writer.writerow(row)


def write_summary(output_dir: Path, all_rows: List[Dict[str, object]]) -> None:
    summaries = []
    for seed in range(NUM_SEEDS):
        seed_rows = [r for r in all_rows if r["seed"] == seed]
        if not seed_rows:
            continue
        for method in ("warm_start", "cold_start"):
            method_rows = [r for r in seed_rows if r["method"] == method]
            if not method_rows:
                continue
            final = max(method_rows, key=lambda r: int(r["epoch"]))
            summaries.append(
                {
                    "seed": seed,
                    "method": method,
                    "final_train_accuracy": final["train_accuracy"],
                    "final_heldout_accuracy": final["heldout_accuracy"],
                    "final_train_loss": final["train_loss"],
                    "final_heldout_loss": final["heldout_loss"],
                }
            )
    write_rows(output_dir / "summary_by_seed.csv", summaries)


def load_lr_rewarm_rows(output_dir: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    for seed in range(NUM_SEEDS):
        curves_path = output_dir / f"seed_{seed:02d}" / "lr_rewarm" / "curves.csv"
        if not curves_path.is_file():
            raise FileNotFoundError(
                f"Missing saved LR-rewarm curves for seed {seed}: {curves_path}"
            )
        with curves_path.open(newline="") as handle:
            for source_row in csv.DictReader(handle):
                row: Dict[str, object] = dict(source_row)
                row["method"] = "lr_rewarm"
                row["stage"] = "full_data"
                row["epoch"] = int(source_row["epoch"])
                rows.append(row)
    return rows


def load_long_run_warm_rows(output_dir: Path) -> List[Dict[str, object]]:
    """Read seed 0's warm continuation after the original two 350-epoch phases."""
    rows: List[Dict[str, object]] = []
    first_epoch = 2 * EPOCHS_PER_WARM_STAGE + 1
    expected_epochs = set(range(first_epoch, LR_REWARM_PLOT_X_MAX + 1))
    curves_path = output_dir / "long_run" / "seed_00" / "warm_start" / "curves.csv"
    missing_epochs = expected_epochs.copy()
    with curves_path.open(newline="") as handle:
        for source_row in csv.DictReader(handle):
            epoch = EPOCHS_PER_WARM_STAGE + int(source_row["full_data_epoch"])
            if epoch in expected_epochs:
                rows.append({**source_row, "seed": 0, "method": "long_run_warm",
                             "stage": "full_data", "epoch": epoch})
                missing_epochs.discard(epoch)
    if missing_epochs:
        raise ValueError(
            f"{curves_path} is missing {len(missing_epochs)} required warm continuation epochs "
            f"(first missing total epoch: {min(missing_epochs)})"
        )
    return rows


def plot_curves(
    output_dir: Path,
    rows: List[Dict[str, object]],
    include_lr_rewarm: bool = False,
) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib is unavailable; CSV metrics were saved without a plot.", flush=True)
        return

    plot_x_max = LR_REWARM_PLOT_X_MAX if include_lr_rewarm else PLOT_X_MAX
    series = [
        ("half_only", "Warm: half-fit phase", "#78A9D1", "--"),
        ("warm_continued", "Warm: full-fit phase", "#165A91", "-"),
        ("cold_start", "Cold: full-fit phase", "#E87500", "-"),
    ]
    if include_lr_rewarm:
        fig = plt.figure(figsize=(12, 6.5), constrained_layout=True)
        grid = fig.add_gridspec(2, 2, height_ratios=(2, 1))
        axes = (fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]))
        lr_ax = fig.add_subplot(grid[1, :], sharex=axes[0])
        rewarm_rows = [
            row for row in rows
            if row["method"] == "lr_rewarm"
            and EPOCHS_PER_WARM_STAGE < int(row["epoch"]) <= plot_x_max
        ]
        warm_seed0_rows = sorted(
            (row for row in rows if row["method"] == "long_run_warm" or (
                row["method"] == "warm_start" and row["stage"] == "full_data"
                and int(row["seed"]) == 0 and int(row["epoch"]) == 2 * EPOCHS_PER_WARM_STAGE
            )),
            key=lambda row: int(row["epoch"]),
        )
        series.insert(
            2,
            ("lr_rewarm", "Warm: full-fit lr rewarming", "#2A9D8F", "-"),
        )
    else:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    for ax, metric, title, ylabel in (
        (axes[0], "train_accuracy", "Training accuracy", "Accuracy"),
        (axes[1], "heldout_accuracy", "Held-out accuracy", "Accuracy"),
    ):
        for series_name, label, color, linestyle in series:
            if series_name == "half_only":
                method_rows = [
                    r for r in rows if r["method"] == "warm_start" and r["stage"] == "half_data"
                ]
            elif series_name == "warm_continued":
                method_rows = [
                    r for r in rows if r["method"] == "warm_start" and r["stage"] == "full_data"
                ]
            elif series_name == "lr_rewarm":
                method_rows = rewarm_rows
            else:
                method_rows = [r for r in rows if r["method"] == "cold_start"]
            by_seed: Dict[int, Dict[int, float]] = {}
            for row in method_rows:
                epoch = int(row["epoch"])
                if series_name == "warm_continued":
                    epoch -= EPOCHS_PER_WARM_STAGE
                by_seed.setdefault(int(row["seed"]), {})[epoch] = float(row[metric])
            common_epochs = sorted(set.intersection(*(set(v) for v in by_seed.values())))
            values = np.asarray(
                [[by_seed[seed][epoch] for epoch in common_epochs] for seed in sorted(by_seed)]
            )
            mean = values.mean(axis=0)
            std = values.std(axis=0, ddof=1) if values.shape[0] > 1 else np.zeros_like(mean)
            if series_name in ("warm_continued", "cold_start"):
                common_epochs = [epoch + EPOCHS_PER_WARM_STAGE for epoch in common_epochs]
            ax.plot(common_epochs, mean, color=color, linestyle=linestyle, label=label)
            ax.fill_between(
                common_epochs,
                np.maximum(0.0, mean - std),
                np.minimum(1.0, mean + std),
                color=color,
                alpha=0.18,
            )
        if include_lr_rewarm:
            ax.plot(
                [int(row["epoch"]) for row in warm_seed0_rows],
                [float(row[metric]) for row in warm_seed0_rows],
                color="#165A91", linestyle="--",
            )
        ax.axvline(
            EPOCHS_PER_WARM_STAGE, color="0.5", linestyle="--", linewidth=1.3
        )
        ax.set_xlabel("Epoch")
        ax.set_xlim(0, plot_x_max)
        ax.set_yticks(np.linspace(0.0, 1.0, 6))
        ax.set_ylim(-0.05, 1.05)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.grid(False, which="both")
        ax.legend(loc="lower right")
    if include_lr_rewarm:
        axes[0].text(0.02, 0.03, "Dark blue dashed: seed 0 continuation",
                     transform=axes[0].transAxes, fontsize=9)
        rates_by_epoch: Dict[int, List[float]] = {}
        for row in rewarm_rows:
            rates_by_epoch.setdefault(int(row["epoch"]), []).append(float(row["learning_rate"]))
        epochs = sorted(rates_by_epoch)
        rates = [sum(rates_by_epoch[epoch]) / len(rates_by_epoch[epoch]) for epoch in epochs]
        # Each CSV epoch records the rate used over the preceding one-epoch interval.
        lr_ax.step(
            [0, EPOCHS_PER_WARM_STAGE, *epochs],
            [LEARNING_RATE, LEARNING_RATE, *rates],
            where="pre", color="red",
        )
        lr_ax.set_xlabel("Epoch")
        lr_ax.set_ylabel("Learning rate")
        lr_ax.grid(False, which="both")
        fig.suptitle("Generalization gap under lr rewarming")
    else:
        fig.suptitle("Generalization gap - CIFAR 10 ResNet-18")
    output_name = (
        "figure1_replication_with_lr_rewarm.png"
        if include_lr_rewarm
        else "figure1_replication.png"
    )
    fig.savefig(output_dir / output_name, dpi=180)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    if args.plot_only:
        all_rows: List[Dict[str, object]] = []
        for seed in range(NUM_SEEDS):
            curves_path = args.output_dir / f"seed_{seed:02d}" / "curves.csv"
            if not curves_path.is_file():
                raise FileNotFoundError(
                    f"Missing saved curves for seed {seed}: {curves_path}"
                )
            with curves_path.open(newline="") as handle:
                all_rows.extend(csv.DictReader(handle))
        if args.include_lr_rewarm:
            all_rows.extend(load_lr_rewarm_rows(args.output_dir))
            all_rows.extend(load_long_run_warm_rows(args.output_dir))
        plot_curves(args.output_dir, all_rows, args.include_lr_rewarm)
        output_name = (
            "figure1_replication_with_lr_rewarm.png"
            if args.include_lr_rewarm
            else "figure1_replication.png"
        )
        print(f"plot={args.output_dir / output_name}", flush=True)
        return

    args.data_root.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device}", flush=True)
    print(f"protocol={json.dumps(protocol_metadata(), sort_keys=True)}", flush=True)

    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(NORMALIZE_MEAN, NORMALIZE_STD),
        ]
    )
    trainset = datasets.CIFAR10(
        root=str(args.data_root), train=True, download=True, transform=transform
    )
    all_rows: List[Dict[str, object]] = []
    for seed in range(NUM_SEEDS):
        print(f"starting seed {seed}/{NUM_SEEDS - 1}", flush=True)
        rows = run_seed(seed, trainset, args.output_dir, device)
        all_rows.extend(rows)
        write_summary(args.output_dir, all_rows)
    if args.include_lr_rewarm:
        all_rows.extend(load_lr_rewarm_rows(args.output_dir))
        all_rows.extend(load_long_run_warm_rows(args.output_dir))
    plot_curves(args.output_dir, all_rows, args.include_lr_rewarm)
    print(f"outputs={args.output_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
