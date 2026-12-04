#!/usr/bin/env bash
#SBATCH --job-name=ws-xor-pilot
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=4G
#SBATCH --time=00:30:00
#SBATCH --array=0-4%2
#SBATCH --output=warm-start-xor-%A_%a.out
#SBATCH --error=warm-start-xor-%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"

VENV="${VENV:-$PWD/.venv}"
if [[ ! -f "$VENV/bin/activate" ]]; then
    echo "Missing $VENV; set VENV=/path/to/venv before sbatch" >&2
    exit 1
fi
source "$VENV/bin/activate"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-2}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

seed="${SLURM_ARRAY_TASK_ID:?Submit this script as a Slurm array}"
job_id="${SLURM_ARRAY_JOB_ID:?Submit this script as a Slurm array}"
seed_dir="$(printf 'seed_%02d' "$seed")"

python -u warm_start/run_xor_pilot.py \
    --seed "$seed" \
    --output-dir "warm_start/outputs/xor_pilot/job_$job_id/$seed_dir" \
    --device cuda
