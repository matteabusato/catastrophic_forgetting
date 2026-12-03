#!/usr/bin/env bash
# Extract and compare penultimate ResNet features from completed CIFAR pair runs.
# Run from the repository root after the five-seed checkpoints are present.
#SBATCH --job-name=ws-c2-features
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=warm-start-c2-features-%j.out
#SBATCH --error=warm-start-c2-features-%j.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"

VENV="${VENV:-$PWD/.venv}"
if [[ ! -f "$VENV/bin/activate" ]]; then
    echo "Missing $VENV; set VENV=/path/to/venv before sbatch" >&2
    exit 1
fi
source "$VENV/bin/activate"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

python -u warm_start/analyze_cifar_pair_features.py \
    --input-root warm_start/outputs \
    --data-root "${CIFAR10_ROOT:-$PWD/warm_start/data}" \
    --output-dir warm_start/outputs/cifar_pair_feature_space \
    --seeds 0 1 2 3 4 \
    --max-per-class 500 \
    --device auto
