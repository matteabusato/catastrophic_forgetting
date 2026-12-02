#!/usr/bin/env bash
#SBATCH --job-name=ws-c2-perc
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=warm-start-cifar2-perceptron-%j.out
#SBATCH --error=warm-start-cifar2-perceptron-%j.err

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
SEED="${SEED:-0}"
CLASS_A="${CLASS_A:-0}"
CLASS_B="${CLASS_B:-1}"
SEED_DIR="$(printf 'seed_%02d' "$SEED")"
PAIR_NAME="${PAIR_NAME:-${CLASS_A}_${CLASS_B}}"
OUTPUT_DIR="${OUTPUT_DIR:-warm_start/outputs/cifar2_perceptron/${PAIR_NAME}/${SEED_DIR}}"

python -u warm_start/run_cifar2_perceptron.py \
    --seed "$SEED" \
    --class-ids "$CLASS_A" "$CLASS_B" \
    --data-root "${CIFAR10_ROOT:-$PWD/warm_start/data}" \
    --output-dir "$OUTPUT_DIR"
