#!/usr/bin/env bash
# Submit from the repository root with sbatch warm_start/run_cifar10_lr_sweep_izar.sh
#SBATCH --job-name=ws-cifar10-lr
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --array=0-64%5
#SBATCH --output=warm-start-lr-%A_%a.out
#SBATCH --error=warm-start-lr-%A_%a.err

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
export MPLCONFIGDIR="${MPLCONFIGDIR:-${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/mpl-${SLURM_JOB_ID}}"

output_root="${LR_SWEEP_OUTPUT_ROOT:-$PWD/warm_start/outputs/cifar10_lr_sweep}"
run_dir="${LR_SWEEP_RUN_DIR:-$output_root/job_${SLURM_ARRAY_JOB_ID}}"

exec python -u warm_start/run_cifar10_lr_sweep.py \
    --task-id "${SLURM_ARRAY_TASK_ID:?Submit this script as a Slurm array}" \
    --run-dir "$run_dir" \
    --data-root "${CIFAR10_ROOT:-$PWD/warm_start/data}"
