#!/usr/bin/env bash
# Each array task trains both arms for one class count and one seed.
#SBATCH --job-name=ws-wide-classes
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --array=0-24%5
#SBATCH --output=warm-start-wide-classes-%A_%a.out
#SBATCH --error=warm-start-wide-classes-%A_%a.err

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

task_id="${SLURM_ARRAY_TASK_ID:?Submit this script as a Slurm array}"
if (( task_id < 0 || task_id > 24 )); then
    echo "Unexpected array task index: $task_id" >&2
    exit 1
fi

# Add automobile/truck, bird/ship, deer/airplane, then frog/horse.
class_order=(3 5 1 9 2 8 4 0 6 7)
class_count=$((2 + 2 * (task_id / 5)))
seed=$((task_id % 5))
seed_dir="$(printf 'seed_%02d' "$seed")"
output_root="warm_start/outputs/architecture_study/wide_relu_mlp/class_sweep"

set -- \
    --seed "$seed" \
    --class-ids "${class_order[@]:0:class_count}" \
    --data-root "${CIFAR10_ROOT:-$PWD/warm_start/data}" \
    --output-dir "$output_root/classes_${class_count}/$seed_dir"
if [[ "${SKIP_CHECKPOINTS:-0}" == 1 ]]; then
    set -- "$@" --skip-checkpoints
fi

python -u warm_start/run_wide_mlp_experiment.py "$@"
