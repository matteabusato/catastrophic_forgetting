#!/usr/bin/env bash
# Submit from the repository root with --warmup-epochs 10 --full-fit-epochs 40 --fit-size 1000.
#SBATCH --job-name=ws-mnist-short
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --array=0-19%5
#SBATCH --output=warm-start-mnist-short-%A_%a.out
#SBATCH --error=warm-start-mnist-short-%A_%a.err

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

output_root="${MNIST_SHORT_OUTPUT_ROOT:-$PWD/warm_start/outputs/mnist_short_warm_start}"
exec python -u warm_start/run_mnist_short_warm_start.py \
    --num-seeds "${MNIST_SHORT_NUM_SEEDS:-20}" \
    --seed "${SLURM_ARRAY_TASK_ID:?Submit this script as a Slurm array}" \
    --data-root "${MNIST_ROOT:-$PWD/warm_start/data}" \
    --run-dir "$output_root/job_${SLURM_ARRAY_JOB_ID}" \
    "$@"
