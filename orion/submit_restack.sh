#!/usr/bin/env bash
# Submit one Orion band using an existing calibrated-input grid and a fitted model.
set -euo pipefail

band=${1:?Usage: submit_restack.sh F062 previous_grid.json shared_model.json output_directory}
previous_grid=$(realpath "${2:?Supply the previous grid JSON}")
model=$(realpath "${3:?Supply the shared model JSON}")
mkdir -p "${4:?Supply a new output directory}"
output=$(realpath "$4")
code=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python=${ORION_PYTHON:-"$HOME/.conda/envs/stenv/bin/python"}
partition=${ORION_PARTITIONS:-shared,kill-shared}
export ORION_BAND=$band
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
common=(--parsable "--chdir=$output" "--partition=$partition" --ntasks=1)
capture() {
    local result
    result=$(sbatch "${common[@]}" "$@")
    printf '%s\n' "${result%%;*}"
}

register=$(capture --cpus-per-task=8 --mem=16G --time=00:40:00 \
    --job-name="orQ_${band}_wcs" --output='register_%j.log' \
    --wrap="$(printf '%q ' "$python" "$code/apply_shared_wcs.py" "$band" "$previous_grid" "$model" --workers 8)")
tiles=$(capture "--dependency=afterok:$register" --array='0-11%4' --cpus-per-task=8 --mem=40G --time=01:15:00 \
    --job-name="orQ_${band}_tiles" --output='tiles_%A_%a.log' \
    --wrap="$(printf '%q ' "$python" "$code/orion_stack.py" tiles)"' "$SLURM_ARRAY_TASK_ID"')
fit=$(capture "--dependency=afterok:$tiles" --cpus-per-task=8 --mem=36G --time=01:15:00 \
    --job-name="orQ_${band}_sky" --output='fit_%j.log' \
    --wrap="$(printf '%q ' "$python" "$code/orion_stack.py" fit)")
reduce=$(capture "--dependency=afterok:$fit" --array='0-7%4' --cpus-per-task=10 --mem=48G --time=02:00:00 \
    --job-name="orQ_${band}_reduce" --output='reduce_%A_%a.log' \
    --wrap="$(printf '%q ' "$python" "$code/orion_stack.py" reduce)"' "$SLURM_ARRAY_TASK_ID"')
assemble=$(capture "--dependency=afterok:$reduce" --cpus-per-task=4 --mem=18G --time=02:00:00 \
    --job-name="orQ_${band}_assemble" --output='assemble_%j.log' \
    --wrap="$(printf '%q ' "$python" "$code/orion_stack.py" assemble)")
printf '%s register=%s tiles=%s fit=%s reduce=%s assemble=%s\n' \
    "$band" "$register" "$tiles" "$fit" "$reduce" "$assemble" | tee "$output/jobs.txt"
