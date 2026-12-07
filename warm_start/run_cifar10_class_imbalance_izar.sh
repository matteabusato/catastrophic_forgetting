#!/usr/bin/env bash
# From the repository root: sbatch warm_start/run_cifar10_class_imbalance_izar.sh --cat 0.5
# Add --array=0 before the script path to run only seed 0.
#SBATCH --job-name=ws-cifar10-imbalance
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --array=0-4
#SBATCH --output=warm-start-imbalance-%A_%a.out
#SBATCH --error=warm-start-imbalance-%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from the repository root}"

VENV="${VENV:-$PWD/.venv}"
if [[ ! -f "$VENV/bin/activate" ]]; then
    echo "Missing $VENV; set VENV=/path/to/venv before sbatch" >&2
    exit 1
fi
source "$VENV/bin/activate"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

seed="${SLURM_ARRAY_TASK_ID:?Submit this script as a Slurm array}"
seed_dir="$(printf 'seed_%02d' "$seed")"
output_root="${IMBALANCE_OUTPUT_ROOT:-$PWD/warm_start/outputs/cifar10_class_imbalance}"
output_dir="$output_root/job_${SLURM_ARRAY_JOB_ID}/$seed_dir"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/mpl-${SLURM_JOB_ID}}"

exec python -u warm_start/run_cifar10_class_imbalance.py \
    --seed "$seed" \
    --data-root "${CIFAR10_ROOT:-$PWD/warm_start/data}" \
    --output-dir "$output_dir" \
    "$@"
