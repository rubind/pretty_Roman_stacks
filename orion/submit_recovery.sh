#!/usr/bin/env bash
# Recover one detector, then refit the sky and rebuild that Orion band.
set -euo pipefail
band=${1:?Usage: submit_recovery.sh BAND SOURCE MATCHES RESIDUAL_CSV OUTPUT TARGET_ASDF}
source_dir=$(realpath "${2:?Supply the original band directory}")
matches=$(realpath "${3:?Supply the previously accepted Gaia match lists}")
residuals=$(realpath "${4:?Supply the per-image Gaia residual table}")
mkdir -p "${5:?Supply a new output directory}"
out=$(realpath "$5")
target=${6:?Supply the exact target ASDF basename}
code=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python=${ORION_PYTHON:-"$HOME/.conda/envs/stenv/bin/python"}
partition=${ORION_PARTITIONS:-shared,kill-shared}
export ORION_BAND=$band
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
common=(--parsable "--chdir=$out" "--partition=$partition" --ntasks=1)
if [[ -n ${ORION_EXCLUDE_NODES:-} ]]; then common+=("--exclude=$ORION_EXCLUDE_NODES"); fi
capture() {
    local result
    result=$(sbatch "${common[@]}" "$@")
    printf '%s\n' "${result%%;*}"
}
recover=$(capture --cpus-per-task=2 --mem=14G --time=00:35:00 \
    --job-name="orR_${band}_wcs" --output='recover_%j.log' \
    --wrap="$(printf '%q ' "$python" "$code/recover_sibling_wcs.py" "$source_dir" "$matches" "$residuals" "$out" "$band" "$target")")
fit=$(capture "--dependency=afterok:$recover" --cpus-per-task=8 --mem=36G --time=01:15:00 \
    --job-name="orR_${band}_sky" --output='fit_%j.log' \
    --wrap="$(printf '%q ' "$python" "$code/orion_stack.py" fit)")
reduce=$(capture "--dependency=afterok:$fit" "--array=0-7%${ORION_REDUCE_CONCURRENCY:-8}" --cpus-per-task=10 --mem=48G --time=02:00:00 \
    --job-name="orR_${band}_reduce" --output='reduce_%A_%a.log' \
    --wrap="$(printf '%q ' "$python" "$code/orion_stack.py" reduce)"' "$SLURM_ARRAY_TASK_ID"')
assemble=$(capture "--dependency=afterok:$reduce" --cpus-per-task=4 --mem=18G --time=02:00:00 \
    --job-name="orR_${band}_assemble" --output='assemble_%j.log' \
    --wrap="$(printf '%q ' "$python" "$code/orion_stack.py" assemble)")
printf '%s recover=%s fit=%s reduce=%s assemble=%s\n' "$band" "$recover" "$fit" "$reduce" "$assemble" | tee "$out/jobs.txt"
