#!/usr/bin/env python3
"""Compare warm/cold training of a small decoder on word-level WikiText-2."""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import math
import os
import random
import shutil
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, TensorDataset


# Pin the Salesforce-hosted Hugging Face dataset revision for reproducibility.
HF_DATASET_REVISION = "b08601e04326c79dfdd32d625aee71d232d685c3"
HF_DATASET_BASE_URL = (
    "https://huggingface.co/datasets/Salesforce/wikitext/resolve/"
    f"{HF_DATASET_REVISION}/wikitext-2-v1"
)
HF_PARQUET_FILES = {
    "train": "train-00000-of-00001.parquet",
    "validation": "validation-00000-of-00001.parquet",
    "test": "test-00000-of-00001.parquet",
}
TOKEN_FILENAMES = {
    "train": "wiki.train.tokens",
    "validation": "wiki.valid.tokens",
    "test": "wiki.test.tokens",
}
SPECIALS = ("<unk>", "<eos>")
DEFAULT_UPDATES = 6000
DEFAULT_EVAL_EVERY = 250
DEFAULT_SEQUENCE_LENGTH = 128
DEFAULT_BATCH_SIZE = 32
MODEL_WIDTH = 128
MODEL_HEADS = 4
MODEL_LAYERS = 2
MODEL_FEEDFORWARD = 512
DROPOUT = 0.1
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0
HALF_SPLIT_SEED = 82001


def parse_args() -> argparse.Namespace:
    script_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True, choices=range(5))
    parser.add_argument(
        "--data-root", type=Path,
        default=Path(os.environ.get("WIKITEXT2_ROOT", script_dir / "data" / "wikitext2")),
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--total-updates", type=int, default=DEFAULT_UPDATES)
    parser.add_argument(
        "--half-data-updates", type=int, default=None,
        help="Warm half-data updates; defaults to one third of total-updates.",
    )
    parser.add_argument("--eval-every", type=int, default=DEFAULT_EVAL_EVERY)
    parser.add_argument("--sequence-length", type=int, default=DEFAULT_SEQUENCE_LENGTH)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def find_dataset_files(data_root: Path) -> Dict[str, Path] | None:
    expected = {
        "train": "wiki.train.tokens",
        "validation": "wiki.valid.tokens",
        "test": "wiki.test.tokens",
    }
    found = {}
    for split, filename in expected.items():
        direct = data_root / filename
        matches = [direct] if direct.is_file() else list(data_root.rglob(filename))
        if not matches:
            return None
        found[split] = matches[0]
    return found


def load_split_lines(data_root: Path) -> Dict[str, List[str]]:
    files = find_dataset_files(data_root)
    if files is not None:
        return {split: path.read_text(encoding="utf-8").splitlines() for split, path in files.items()}

    data_root.mkdir(parents=True, exist_ok=True)
    # Multiple Slurm seeds share the same data directory. Serialize first-time
    # download/conversion so no process reads partially written split files.
    lock_path = data_root / ".wikitext2_download.lock"
    with lock_path.open("a") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        files = find_dataset_files(data_root)
        if files is None:
            try:
                import pyarrow.parquet as parquet
            except ImportError as exc:
                raise RuntimeError(
                    "WikiText-2 is hosted as Parquet on Hugging Face; install pyarrow "
                    "in the active environment with `python -m pip install pyarrow`."
                ) from exc

            for split, parquet_name in HF_PARQUET_FILES.items():
                parquet_path = data_root / parquet_name
                if not parquet_path.is_file():
                    temp_path = data_root / f"{parquet_name}.{os.getpid()}.download"
                    url = f"{HF_DATASET_BASE_URL}/{parquet_name}"
                    print(f"downloading WikiText-2 {split} split from {url}", flush=True)
                    try:
                        with urllib.request.urlopen(url, timeout=120) as response, temp_path.open("wb") as out:
                            shutil.copyfileobj(response, out)
                        os.replace(temp_path, parquet_path)
                    finally:
                        if temp_path.exists():
                            temp_path.unlink()

                text_rows = parquet.read_table(parquet_path, columns=["text"])["text"].to_pylist()
                token_path = data_root / TOKEN_FILENAMES[split]
                temp_tokens = data_root / f"{TOKEN_FILENAMES[split]}.{os.getpid()}.tmp"
                temp_tokens.write_text("\n".join(row or "" for row in text_rows) + "\n", encoding="utf-8")
                os.replace(temp_tokens, token_path)

        files = find_dataset_files(data_root)
        if files is None:
            raise RuntimeError(f"Could not prepare all WikiText-2 splits in {data_root}")
        return {split: path.read_text(encoding="utf-8").splitlines() for split, path in files.items()}


def tokenize_lines(lines: List[str]) -> List[str]:
    """Whitespace tokenize, marking article starts with a fixed <eos> token."""
    result: List[str] = []
    for line in lines:
        text = line.strip()
        is_article_title = text.startswith("= ") and text.endswith(" =")
        if is_article_title and result:
            result.append("<eos>")
        result.extend(text.split())
    result.append("<eos>")
    return result


def build_vocabulary(train_tokens: List[str]) -> Tuple[List[str], Dict[str, int]]:
    counts = Counter(train_tokens)
    words = [word for word, _ in sorted(counts.items(), key=lambda item: (-item[1], item[0]))
             if word not in SPECIALS]
    itos = list(SPECIALS) + words
    return itos, {word: index for index, word in enumerate(itos)}


def make_windows(tokens: List[str], stoi: Dict[str, int], sequence_length: int):
    unknown = stoi["<unk>"]
    ids = np.fromiter((stoi.get(token, unknown) for token in tokens), dtype=np.int64)
    count = max(0, (len(ids) - 1) // sequence_length)
    inputs = np.empty((count, sequence_length), dtype=np.int64)
    targets = np.empty_like(inputs)
    for window in range(count):
        start = window * sequence_length
        inputs[window] = ids[start : start + sequence_length]
        targets[window] = ids[start + 1 : start + sequence_length + 1]
    if count == 0:
        raise ValueError("Not enough tokens to form one language-model sequence window.")
    return TensorDataset(torch.from_numpy(inputs), torch.from_numpy(targets))


class SmallCausalDecoder(nn.Module):
    def __init__(self, vocab_size: int, sequence_length: int):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, MODEL_WIDTH)
        self.position_embedding = nn.Embedding(sequence_length, MODEL_WIDTH)
        layer = nn.TransformerEncoderLayer(
            d_model=MODEL_WIDTH,
            nhead=MODEL_HEADS,
            dim_feedforward=MODEL_FEEDFORWARD,
            dropout=DROPOUT,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.blocks = nn.TransformerEncoder(
            layer, num_layers=MODEL_LAYERS, enable_nested_tensor=False
        )
        self.final_norm = nn.LayerNorm(MODEL_WIDTH)
        self.output_bias = nn.Parameter(torch.zeros(vocab_size))
        self.dropout = nn.Dropout(DROPOUT)
        self.sequence_length = sequence_length
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.token_embedding.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.position_embedding.weight, mean=0.0, std=0.02)
        # The encoder stack clones its first layer; initialize each clone
        # independently so all blocks do not start with identical weights.
        for module in self.blocks.modules():
            if isinstance(module, nn.MultiheadAttention):
                nn.init.xavier_uniform_(module.in_proj_weight)
                if module.in_proj_bias is not None:
                    nn.init.zeros_(module.in_proj_bias)
            elif isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.ones_(self.final_norm.weight)
        nn.init.zeros_(self.final_norm.bias)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        batch, length = tokens.shape
        positions = torch.arange(length, device=tokens.device).expand(batch, length)
        hidden = self.dropout(self.token_embedding(tokens) + self.position_embedding(positions))
        # Boolean True entries block attention to future positions.
        causal_mask = torch.triu(
            torch.ones(length, length, dtype=torch.bool, device=tokens.device), diagonal=1
        )
        hidden = self.blocks(hidden, mask=causal_mask)
        hidden = self.final_norm(hidden)
        return F.linear(hidden, self.token_embedding.weight, self.output_bias)


def make_loader(dataset, indices, batch_size: int, seed: int, shuffle: bool) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    if indices is None:
        return DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False)
    sampler = torch.utils.data.SubsetRandomSampler(list(indices), generator=generator)
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, drop_last=True)


@torch.no_grad()
def evaluate(model, loader, device) -> Dict[str, float]:
    model.eval()
    loss_sum = 0.0
    correct = 0
    token_count = 0
    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        logits = model(inputs)
        loss_sum += F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), targets.reshape(-1), reduction="sum"
        ).item()
        correct += (logits.argmax(dim=-1) == targets).sum().item()
        token_count += targets.numel()
    mean_loss = loss_sum / token_count
    return {
        "cross_entropy": mean_loss,
        "perplexity": math.exp(mean_loss),
        "token_accuracy": correct / token_count,
    }


def train_update(model, batch, optimizer, device) -> None:
    model.train()
    inputs, targets = (part.to(device, non_blocking=True) for part in batch)
    optimizer.zero_grad(set_to_none=True)
    logits = model(inputs)
    loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
    optimizer.step()


def log_eval(
    *, model, monitor_loader, validation_loader, device, seed, method, stage,
    update, total_updates, batch_size, sequence_length, curves_path, start_time,
) -> None:
    train_metrics = evaluate(model, monitor_loader, device)
    validation_metrics = evaluate(model, validation_loader, device)
    row = {
        "seed": seed,
        "method": method,
        "stage": stage,
        "update": update,
        "total_updates": total_updates,
        "tokens_processed": update * batch_size * sequence_length,
        "train_monitor_cross_entropy": train_metrics["cross_entropy"],
        "train_monitor_perplexity": train_metrics["perplexity"],
        "train_monitor_token_accuracy": train_metrics["token_accuracy"],
        "validation_cross_entropy": validation_metrics["cross_entropy"],
        "validation_perplexity": validation_metrics["perplexity"],
        "validation_token_accuracy": validation_metrics["token_accuracy"],
        "elapsed_seconds": time.time() - start_time,
    }
    with curves_path.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        writer.writerow(row)
    print(
        f"seed={seed} method={method} stage={stage} update={update}/{total_updates} "
        f"val_ce={validation_metrics['cross_entropy']:.4f} "
        f"val_ppl={validation_metrics['perplexity']:.2f} "
        f"elapsed_s={row['elapsed_seconds']:.1f}",
        flush=True,
    )


def run_arm(
    *, method: str, model: SmallCausalDecoder, initial_state, half_loader,
    full_loader, monitor_loader, validation_loader, device, args, seed_dir,
    curves_path, half_updates,
) -> Dict[str, float]:
    if method == "warm_start":
        phases = [("half_data", half_loader, half_updates),
                  ("full_data", full_loader, args.total_updates - half_updates)]
    else:
        phases = [("full_data", full_loader, args.total_updates)]

    # Reinitialize the paired model from the exact same initial weights.
    model.load_state_dict(initial_state)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    global_update = 0
    start_time = time.time()
    for phase_index, (stage, loader, phase_updates) in enumerate(phases):
        if method == "warm_start" and phase_index == 1:
            # Match the image protocol: model weights carry over, Adam state resets.
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
            )
        iterator = iter(loader)
        for _ in range(phase_updates):
            try:
                batch = next(iterator)
            except StopIteration:
                iterator = iter(loader)
                batch = next(iterator)
            train_update(model, batch, optimizer, device)
            global_update += 1
            if global_update % args.eval_every == 0 or global_update == args.total_updates:
                log_eval(
                    model=model, monitor_loader=monitor_loader,
                    validation_loader=validation_loader, device=device, seed=args.seed,
                    method=method, stage=stage, update=global_update,
                    total_updates=args.total_updates, batch_size=args.batch_size,
                    sequence_length=args.sequence_length, curves_path=curves_path,
                    start_time=start_time,
                )
        # Always record the phase boundary, even when it is off the eval cadence.
        if global_update % args.eval_every != 0 and global_update < args.total_updates:
            log_eval(
                model=model, monitor_loader=monitor_loader,
                validation_loader=validation_loader, device=device, seed=args.seed,
                method=method, stage=stage, update=global_update,
                total_updates=args.total_updates, batch_size=args.batch_size,
                sequence_length=args.sequence_length, curves_path=curves_path,
                start_time=start_time,
            )

    checkpoint = seed_dir / ("warm_final.pt" if method == "warm_start" else "cold_final.pt")
    torch.save({"model_state_dict": model.state_dict(), "seed": args.seed, "method": method}, checkpoint)
    return evaluate(model, validation_loader, device)


def main() -> None:
    args = parse_args()
    if args.total_updates < 3 or args.eval_every < 1:
        raise ValueError("total-updates must be >= 3 and eval-every must be >= 1")
    half_updates = (
        args.half_data_updates
        if args.half_data_updates is not None
        else args.total_updates // 3
    )
    if not 1 <= half_updates < args.total_updates:
        raise ValueError("half-data-updates must be between 1 and total-updates - 1")
    if args.batch_size < 1 or args.sequence_length < 2:
        raise ValueError("batch-size must be positive and sequence-length must be >= 2")
    full_updates = args.total_updates - half_updates
    script_dir = Path(__file__).resolve().parent
    output_root = args.output_dir or script_dir / "outputs" / "wikitext2"
    seed_dir = output_root / f"seed_{args.seed:02d}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    curves_path = seed_dir / "curves.csv"
    if curves_path.exists():
        raise FileExistsError(f"Existing run found at {seed_dir}; choose a new output directory.")

    split_lines = load_split_lines(args.data_root)
    split_tokens = {name: tokenize_lines(lines) for name, lines in split_lines.items()}
    itos, stoi = build_vocabulary(split_tokens["train"])
    train_data = make_windows(split_tokens["train"], stoi, args.sequence_length)
    validation_data = make_windows(split_tokens["validation"], stoi, args.sequence_length)
    test_data = make_windows(split_tokens["test"], stoi, args.sequence_length)

    half_rng = np.random.default_rng(HALF_SPLIT_SEED)
    half_count = len(train_data) // 2
    half_indices = np.sort(half_rng.permutation(len(train_data))[:half_count]).tolist()
    monitor_rng = np.random.default_rng(83001)
    monitor_count = min(512, len(train_data))
    monitor_indices = np.sort(monitor_rng.choice(len(train_data), monitor_count, replace=False)).tolist()
    monitor_data = Subset(train_data, monitor_indices)

    half_loader = make_loader(train_data, half_indices, args.batch_size, args.seed + 401, True)
    full_loader_warm = make_loader(
        train_data, list(range(len(train_data))), args.batch_size, args.seed + 402, True
    )
    full_loader_cold = make_loader(
        train_data, list(range(len(train_data))), args.batch_size, args.seed + 403, True
    )
    monitor_loader = DataLoader(monitor_data, batch_size=args.batch_size, shuffle=False)
    validation_loader = DataLoader(validation_data, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_data, batch_size=args.batch_size, shuffle=False)
    full_train_eval_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(args.seed + 100)
    template = SmallCausalDecoder(len(itos), args.sequence_length)
    initial_state = {name: tensor.detach().clone() for name, tensor in template.state_dict().items()}
    warm_model = SmallCausalDecoder(len(itos), args.sequence_length).to(device)
    cold_model = SmallCausalDecoder(len(itos), args.sequence_length).to(device)
    initial_state = {name: tensor.to(device) for name, tensor in initial_state.items()}

    config = {
        "dataset": "WikiText-2 word-level v1 (Salesforce Hugging Face Parquet)",
        "dataset_url": HF_DATASET_BASE_URL,
        "dataset_revision": HF_DATASET_REVISION,
        "tokenization": "whitespace; <eos> inserted at article-title boundaries and end of split",
        "vocabulary": "built from training split only; validation/test OOV tokens map to <unk>",
        "train_windows": len(train_data),
        "half_train_windows": len(half_indices),
        "validation_windows": len(validation_data),
        "test_windows": len(test_data),
        "sequence_length": args.sequence_length,
        "batch_size_sequences": args.batch_size,
        "model": {
            "type": "causal decoder using PyTorch TransformerEncoder with upper-triangular future-token mask",
            "layers": MODEL_LAYERS,
            "width": MODEL_WIDTH,
            "heads": MODEL_HEADS,
            "feedforward_width": MODEL_FEEDFORWARD,
            "dropout": DROPOUT,
            "tied_token_output_embeddings": True,
            "vocabulary_size": len(itos),
        },
        "optimizer": "AdamW",
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "gradient_clip_norm": GRAD_CLIP,
        "warm_schedule": {
            "half_data_updates": half_updates,
            "full_data_updates": full_updates,
            "optimizer_state_reset_at_transition": True,
            "budget_split_rationale": (
                "user-specified update split"
                if args.half_data_updates is not None
                else "one-third of updates on half the windows and two-thirds on all windows approximates equal pass counts over the two dataset sizes"
            ),
        },
        "cold_schedule": {"full_data_updates": args.total_updates},
        "update_budget_matching": "both arms process the same number of fixed-length token batches; warm training is split between half-data and full-data stages",
        "total_updates": args.total_updates,
        "tokens_per_update": args.batch_size * args.sequence_length,
        "eval_every_updates": args.eval_every,
        "evaluation": "validation every eval interval and at phase boundaries; test once after both final checkpoints",
        "seed": args.seed,
        "fixed_half_split_seed": HALF_SPLIT_SEED,
        "paired_initialization": True,
        "train_monitor_windows": monitor_count,
    }
    (seed_dir / "run_config.json").write_text(json.dumps(config, indent=2))
    (seed_dir / "vocabulary.json").write_text(json.dumps(itos))
    curves_path.write_text(
        "seed,method,stage,update,total_updates,tokens_processed,"
        "train_monitor_cross_entropy,train_monitor_perplexity,"
        "train_monitor_token_accuracy,validation_cross_entropy,"
        "validation_perplexity,validation_token_accuracy,elapsed_seconds\n"
    )

    # Each arm starts from identical weights; use separate stochastic streams.
    seed_everything(args.seed + 201)
    warm_val = run_arm(
        method="warm_start", model=warm_model, initial_state=initial_state,
        half_loader=half_loader, full_loader=full_loader_warm,
        monitor_loader=monitor_loader, validation_loader=validation_loader,
        device=device, args=args, seed_dir=seed_dir, curves_path=curves_path,
        half_updates=half_updates,
    )
    seed_everything(args.seed + 301)
    cold_val = run_arm(
        method="cold_start", model=cold_model, initial_state=initial_state,
        half_loader=half_loader, full_loader=full_loader_cold,
        monitor_loader=monitor_loader, validation_loader=validation_loader,
        device=device, args=args, seed_dir=seed_dir, curves_path=curves_path,
        half_updates=half_updates,
    )

    # Test metrics are computed only after both final checkpoints exist.
    warm_test = evaluate(warm_model, test_loader, device)
    warm_train = evaluate(warm_model, full_train_eval_loader, device)
    cold_test = evaluate(cold_model, test_loader, device)
    cold_train = evaluate(cold_model, full_train_eval_loader, device)
    summary = {
        "seed": args.seed,
        "warm_start": {"final_validation": warm_val, "final_train": warm_train, "final_test": warm_test},
        "cold_start": {"final_validation": cold_val, "final_train": cold_train, "final_test": cold_test},
    }
    (seed_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"summary={seed_dir / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
