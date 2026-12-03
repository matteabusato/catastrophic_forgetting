#!/usr/bin/env bash
# Screen all CIFAR-10 pairs not already studied, batching runs into 20 array tasks.
# Each task runs both simple architectures for seed 0 on two or three pairs.
#SBATCH --job-name=ws-c2-newpairs
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=03:30:00
#SBATCH --array=0-19%5
#SBATCH --output=warm-start-c2-newpairs-%A_%a.out
#SBATCH --error=warm-start-c2-newpairs-%A_%a.err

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

CLASS_NAMES=(airplane automobile bird cat deer dog frog horse ship truck)
PAIR_SPECS=()
for ((class_a = 0; class_a < ${#CLASS_NAMES[@]}; class_a++)); do
    for ((class_b = class_a + 1; class_b < ${#CLASS_NAMES[@]}; class_b++)); do
        pair_name="${CLASS_NAMES[$class_a]}_${CLASS_NAMES[$class_b]}"
        case "$pair_name" in
            airplane_automobile|cat_dog|automobile_truck|airplane_frog) continue ;;
        esac
        PAIR_SPECS+=("$class_a $class_b $pair_name")
    done
done

if [[ "${#PAIR_SPECS[@]}" -ne 41 ]]; then
    echo "Expected 41 unseen pairs; found ${#PAIR_SPECS[@]}" >&2
    exit 1
fi

task_id="${SLURM_ARRAY_TASK_ID:?Submit this script as its 20-task array}"
if (( task_id < 0 || task_id > 19 )); then
    echo "Unexpected array task index: $task_id" >&2
    exit 1
fi

# Balance 41 pairs across 20 tasks: task 0 gets 3 pairs; tasks 1-19 get 2.
if (( task_id == 0 )); then
    first_pair=0
    pair_count=3
else
    first_pair=$((3 + 2 * (task_id - 1)))
    pair_count=2
fi

run_pair_model() {
    local class_a="$1"
    local class_b="$2"
    local pair_name="$3"
    local model="$4"
    local output_dir
    local runner

    if [[ "$model" == "perceptron" ]]; then
        output_dir="warm_start/outputs/cifar2_perceptron/${pair_name}/seed_00"
        runner="warm_start/run_cifar2_perceptron.py"
    else
        output_dir="warm_start/outputs/cifar2_three_layer_mlp/${pair_name}/seed_00"
        runner="warm_start/run_cifar2_three_layer_mlp.py"
    fi

    echo "task=${task_id} pair=${pair_name} classes=${class_a},${class_b} model=${model} seed=0 start=$(date -Is)"
    python -u "$runner" \
        --seed 0 \
        --class-ids "$class_a" "$class_b" \
        --data-root "${CIFAR10_ROOT:-$PWD/warm_start/data}" \
        --output-dir "$output_dir"
}

for ((offset = 0; offset < pair_count; offset++)); do
    pair_index=$((first_pair + offset))
    read -r class_a class_b pair_name <<< "${PAIR_SPECS[$pair_index]}"
    run_pair_model "$class_a" "$class_b" "$pair_name" perceptron
    run_pair_model "$class_a" "$class_b" "$pair_name" mlp3
done

echo "task=${task_id} finished all assigned pairs at $(date -Is)"
