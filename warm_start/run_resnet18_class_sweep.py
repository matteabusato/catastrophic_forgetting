#!/usr/bin/env python3
"""Run one original CIFAR ResNet-18 class-count and seed pair."""

from architecture_experiment_common import run_experiment
from replicate_figure1 import ResNet


def main() -> None:
    run_experiment(
        "resnet18",
        ResNet,
        {"stage_widths": [16, 32, 64, 128], "blocks_per_stage": [2, 2, 2, 2]},
        __file__,
        class_subset_model_factory=ResNet,
        class_sweep_counts=(10, 8, 6, 4, 2),
        cold_sampler_seed_offset=403,
    )


if __name__ == "__main__":
    main()
