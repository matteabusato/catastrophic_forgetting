#!/usr/bin/env python3
"""Compare warm and cold starts on a balanced four-mode Gaussian XOR mixture."""

import argparse
import csv
import json
from copy import deepcopy
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


OUTPUT_ROOT = Path(__file__).resolve().parent / "outputs" / "xor_pilot"
TRAIN_SIZE = 512
TEST_SIZE = 10_000
CENTERS = ((-1, -1), (1, 1), (-1, 1), (1, -1))
SIGNAL_STD = 0.6
NUISANCE_DIM = 30
HIDDEN_WIDTH = 64
BATCH_SIZE = 128
LEARNING_RATE = 1e-3


def sample_mixture(size, seed, device):
    generator = torch.Generator().manual_seed(seed)
    modes = torch.arange(len(CENTERS)).repeat_interleave(size // len(CENTERS))
    features = torch.randn(size, 2 + NUISANCE_DIM, generator=generator)
    features[:, :2] = features[:, :2] * SIGNAL_STD + torch.tensor(CENTERS)[modes]
    labels = (modes >= 2).long()
    return features.to(device), labels.to(device)


@torch.no_grad()
def metrics(model, dataset):
    features, labels = dataset
    logits = model(features)
    return {
        "accuracy": (logits.argmax(dim=1) == labels).float().mean().item(),
        "loss": F.cross_entropy(logits, labels).item(),
    }


def train_phase(model, data, train, test, phase, n_updates, eval_every, sampler_seed):
    # Each full-data arm constructs a fresh Adam and replays the same permutations.
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    generator = torch.Generator().manual_seed(sampler_seed)
    features, labels = data
    phase_offset = -n_updates if phase == "warm_half" else 0
    updates = 0
    while True:
        if updates % eval_every == 0 or updates == n_updates:
            fit = metrics(model, train)
            heldout = metrics(model, test)
            yield {
                "phase": phase,
                "phase_updates": updates,
                "aligned_updates": updates + phase_offset,
                "train_accuracy": fit["accuracy"],
                "train_loss": fit["loss"],
                "test_accuracy": heldout["accuracy"],
                "test_loss": heldout["loss"],
            }
        if updates == n_updates:
            break
        if updates % (len(labels) // BATCH_SIZE) == 0:
            batches = iter(torch.randperm(len(labels), generator=generator).split(BATCH_SIZE))
        indices = next(batches).to(features.device)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(features[indices]), labels[indices])
        loss.backward()
        optimizer.step()
        updates += 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--warm-updates", type=int, default=700)
    parser.add_argument("--full-updates", type=int, default=1400)
    parser.add_argument("--eval-every", type=int, default=50)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if args.seed < 0:
        parser.error("--seed must be nonnegative")
    if min(args.warm_updates, args.full_updates, args.eval_every) < 1:
        parser.error("update counts and evaluation interval must be positive")

    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    )
    output_dir = args.output_dir or OUTPUT_ROOT / f"seed_{args.seed:02d}"
    output_dir.mkdir(parents=True, exist_ok=True)
    if (output_dir / "summary.json").exists():
        parser.error(f"{output_dir} already contains a completed run; choose another --output-dir")

    base_seed = 10 * args.seed
    train = sample_mixture(TRAIN_SIZE, base_seed, device)
    test = sample_mixture(TEST_SIZE, base_seed + 1, device)
    split_generator = torch.Generator().manual_seed(base_seed + 2)
    half_indices = torch.randperm(TRAIN_SIZE, generator=split_generator)[:TRAIN_SIZE // 2]
    half = tuple(tensor[half_indices.to(device)] for tensor in train)

    torch.manual_seed(base_seed + 3)
    cold = nn.Sequential(
        nn.Linear(2 + NUISANCE_DIM, HIDDEN_WIDTH), nn.ReLU(), nn.Linear(HIDDEN_WIDTH, 2)
    ).to(device)
    warm = deepcopy(cold)
    config = {
        "seed": args.seed,
        "train_size": TRAIN_SIZE,
        "test_size": TEST_SIZE,
        "signal_centers": CENTERS,
        "center_labels": [0, 0, 1, 1],
        "signal_std": SIGNAL_STD,
        "nuisance_dim": NUISANCE_DIM,
        "nuisance_std": 1.0,
        "hidden_width": HIDDEN_WIDTH,
        "batch_size": BATCH_SIZE,
        "optimizer": "Adam",
        "learning_rate": LEARNING_RATE,
        "warm_updates": args.warm_updates,
        "full_updates_per_arm": args.full_updates,
        "eval_every": args.eval_every,
        "warm_half_indices": half_indices.tolist(),
        "device": str(device),
        "torch_version": str(torch.__version__),
    }
    (output_dir / "run_config.json").write_text(json.dumps(config, indent=2) + "\n")

    phases = (
        ("warm_half", warm, half, args.warm_updates, base_seed + 4),
        ("warm_full", warm, train, args.full_updates, base_seed + 5),
        ("cold_full", cold, train, args.full_updates, base_seed + 5),
    )
    endpoints = {}
    with (output_dir / "curves.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "phase", "phase_updates", "aligned_updates", "train_accuracy",
            "train_loss", "test_accuracy", "test_loss",
        ])
        writer.writeheader()
        for phase, model, data, steps, sampler_seed in phases:
            for row in train_phase(model, data, train, test, phase, steps, args.eval_every, sampler_seed):
                writer.writerow(row)
            endpoints[phase] = row
            torch.save(model.state_dict(), output_dir / f"{phase}.pt")
            print(f"seed={args.seed} phase={phase} updates={steps} "
                  f"train_accuracy={row['train_accuracy']:.4f} test_accuracy={row['test_accuracy']:.4f}",
                  flush=True)

    summary = {
        "seed": args.seed,
        "warm_final": endpoints["warm_full"],
        "cold_final": endpoints["cold_full"],
        "warm_minus_cold_test_accuracy_pp": 100 * (
            endpoints["warm_full"]["test_accuracy"] - endpoints["cold_full"]["test_accuracy"]
        ),
    }
    summary_path = output_dir / "summary.json"
    temporary_summary = summary_path.with_suffix(".tmp")
    temporary_summary.write_text(json.dumps(summary, indent=2) + "\n")
    temporary_summary.replace(summary_path)


if __name__ == "__main__":
    main()
