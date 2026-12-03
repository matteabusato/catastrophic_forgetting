#!/usr/bin/env bash
# One-time generator fit. Run and finish this job before submitting seed jobs.
#SBATCH --job-name=ws-c2-catdog-fit
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=warm-start-c2-catdog-fit-%j.out
#SBATCH --error=warm-start-c2-catdog-fit-%j.err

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
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

python -u warm_start/prepare_cifar2_full_gaussian.py \
    --data-root "${CIFAR10_ROOT:-$PWD/warm_start/data}" \
    --class-ids 3 5 \
    --output-dir warm_start/outputs/cifar2_cat_dog_full_gaussian/data
