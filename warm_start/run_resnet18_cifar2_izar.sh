#!/usr/bin/env bash
#SBATCH --job-name=ws-r18-cifar2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=warm-start-r18-cifar2-%j.out
#SBATCH --error=warm-start-r18-cifar2-%j.err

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
SEED_DIR="$(printf 'seed_%02d' "$SEED")"
CLASS_A="${CLASS_A:-0}"
CLASS_B="${CLASS_B:-1}"
if [[ -z "${OUTPUT_DIR:-}" ]]; then
    if [[ -n "${PAIR_NAME:-}" ]]; then
        OUTPUT_DIR="warm_start/outputs/resnet18_cifar2_${PAIR_NAME}/$SEED_DIR"
    else
        OUTPUT_DIR="warm_start/outputs/resnet18_cifar2/$SEED_DIR"
    fi
fi

python -u warm_start/run_resnet18_crossdomain.py \
    --task cifar10_two_class \
    --seed "$SEED" \
    --cifar-classes "$CLASS_A" "$CLASS_B" \
    --data-root "${CIFAR10_ROOT:-$PWD/warm_start/data}" \
    --output-dir "$OUTPUT_DIR"
