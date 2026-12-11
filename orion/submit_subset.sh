#!/usr/bin/env bash
# Refit and recombine an Orion band using an existing set of resampled tiles.
set -euo pipefail

band=${1:?Usage: submit_subset.sh F062 SOURCE_DIR OUTPUT_DIR --drop EXACT_INPUT.asdf}
source_dir=$(realpath "${2:?Supply the source band directory}")
mkdir -p "${3:?Supply a new output directory}"
out=$(realpath "$3")
shift 3
code=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python=${ORION_PYTHON:-"$HOME/.conda/envs/stenv/bin/python"}
partition=${ORION_PARTITIONS:-shared,kill-shared}
export ORION_BAND=$band
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
"${ORION_INDEX_PYTHON:-python3}" "$code/subset_resampled.py" "$source_dir" "$out" "$@"

common=(--parsable "--chdir=$out" "--partition=$partition" --ntasks=1)
capture() {
    local result
    result=$(sbatch "${common[@]}" "$@")
    printf '%s\n' "${result%%;*}"
}
fit=$(capture --cpus-per-task=8 --mem=36G --time=01:15:00 \
    --job-name="orC_${band}_sky" --output='fit_%j.log' \
    --wrap="$(printf '%q ' "$python" "$code/orion_stack.py" fit)")
reduce=$(capture "--dependency=afterok:$fit" --array='0-7%4' --cpus-per-task=10 --mem=48G --time=02:00:00 \
    --job-name="orC_${band}_reduce" --output='reduce_%A_%a.log' \
    --wrap="$(printf '%q ' "$python" "$code/orion_stack.py" reduce)"' "$SLURM_ARRAY_TASK_ID"')
assemble=$(capture "--dependency=afterok:$reduce" --cpus-per-task=4 --mem=18G --time=02:00:00 \
    --job-name="orC_${band}_assemble" --output='assemble_%j.log' \
    --wrap="$(printf '%q ' "$python" "$code/orion_stack.py" assemble)")
printf '%s fit=%s reduce=%s assemble=%s\n' "$band" "$fit" "$reduce" "$assemble" | tee "$out/jobs.txt"
