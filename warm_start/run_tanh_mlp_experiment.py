#!/usr/bin/env python3
"""Three-layer tanh MLP CIFAR-10 warm-vs-cold experiment."""

from __future__ import annotations

import torch.nn as nn


class ThreeLayerTanhMLP(nn.Module):
    def __init__(self, hidden_widths: tuple[int, int] = (2048, 2048)) -> None:
        super().__init__()
        first, second = hidden_widths
        self.network = nn.Sequential(
            nn.Flatten(),
            nn.Linear(3 * 32 * 32, first),
            nn.Tanh(),
            nn.Linear(first, second),
            nn.Tanh(),
            nn.Linear(second, 10),
        )

    def forward(self, inputs):
        return self.network(inputs)


def main() -> None:
    from architecture_experiment_common import run_experiment

    run_experiment(
        "three_layer_tanh_mlp",
        ThreeLayerTanhMLP,
        {"hidden_widths": [2048, 2048], "activation": "tanh"},
        __file__,
    )


if __name__ == "__main__":
    main()
