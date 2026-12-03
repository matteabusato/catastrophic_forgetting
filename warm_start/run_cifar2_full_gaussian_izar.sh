#!/usr/bin/env bash
#SBATCH --job-name=ws-c2-catdog-fullg
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=warm-start-c2-catdog-fullg-%j.out
#SBATCH --error=warm-start-c2-catdog-fullg-%j.err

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

EXPERIMENT_DIR=warm_start/outputs/cifar2_cat_dog_full_gaussian
if [[ ! -f "$EXPERIMENT_DIR/data/synthetic_data.npz" ]]; then
    echo "Fixed Gaussian data is missing; submit prepare_cifar2_full_gaussian_izar.sh first." >&2
    exit 1
fi

python -u warm_start/run_cifar2_full_gaussian_experiment.py \
    --seed "$SEED" \
    --data-dir "$EXPERIMENT_DIR/data" \
    --cifar-root "${CIFAR10_ROOT:-$PWD/warm_start/data}" \
    --output-dir "$EXPERIMENT_DIR"
