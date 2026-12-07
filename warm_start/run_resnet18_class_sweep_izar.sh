#!/usr/bin/env bash
# Submit one five-seed array for the class count passed after the script path.
#SBATCH --job-name=ws-r18-classes
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --array=0-4
#SBATCH --output=warm-start-r18-classes-%A_%a.out
#SBATCH --error=warm-start-r18-classes-%A_%a.err

set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?Submit from repository root}"

case "${1:-}" in
    10|8|6|4|2) class_count="$1" ;;
    *) echo "Usage: sbatch $0 {10|8|6|4|2}" >&2; exit 2 ;;
esac
seed="${SLURM_ARRAY_TASK_ID:?Submit this script as a Slurm array}"
seed_dir="$(printf 'seed_%02d' "$seed")"
output_root="${RESNET18_SWEEP_OUTPUT_DIR:-$PWD/warm_start/outputs/architecture_study/resnet18/class_sweep}"

VENV="${VENV:-$PWD/.venv}"
if [[ ! -f "$VENV/bin/activate" ]]; then
    echo "Missing $VENV; set VENV=/path/to/venv before sbatch" >&2
    exit 1
fi
source "$VENV/bin/activate"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

set -- \
    --class-count "$class_count" \
    --seed "$seed" \
    --data-root "${CIFAR10_ROOT:-$PWD/warm_start/data}" \
    --output-dir "$output_root/classes_${class_count}/$seed_dir"
if [[ "${SAVE_CHECKPOINTS:-0}" != 1 ]]; then
    set -- "$@" --skip-checkpoints
fi

python -u warm_start/run_resnet18_class_sweep.py "$@"
