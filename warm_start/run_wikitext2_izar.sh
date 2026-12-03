#!/usr/bin/env bash
#SBATCH --job-name=ws-wikitext2
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=24:00:00
#SBATCH --output=warm-start-wikitext2-%j.out
#SBATCH --error=warm-start-wikitext2-%j.err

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
OUTPUT_DIR="${OUTPUT_DIR:-warm_start/outputs/wikitext2}"
HALF_UPDATE_ARGS=()
if [[ -n "${HALF_DATA_UPDATES:-}" ]]; then
    HALF_UPDATE_ARGS=(--half-data-updates "$HALF_DATA_UPDATES")
fi

python -u warm_start/run_wikitext2_warm_cold.py \
    --seed "$SEED" \
    --data-root "${WIKITEXT2_ROOT:-$PWD/warm_start/data/wikitext2}" \
    --output-dir "$OUTPUT_DIR" \
    --total-updates "${TOTAL_UPDATES:-6000}" \
    --eval-every "${EVAL_EVERY:-250}" \
    "${HALF_UPDATE_ARGS[@]}"
