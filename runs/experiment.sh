#!/bin/bash
# Rebuild and package the fixed data-v1 recipe; never infer on the audit panel here.
# NPROC=4 bash runs/experiment.sh             # batch-matched, single-node CUDA
# bash runs/experiment.sh --plan             # offline; no install, writes, or training
set -euo pipefail

# The packaged copy is run from the tagged repository root. The source runner
# also supports invocation by path from outside the project.
if [[ ! -f pyproject.toml || ! -f runs/experiment.sh ]]; then
    cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
fi
[[ -f pyproject.toml && -f runs/experiment.sh ]] || {
    echo 'Run the packaged experiment.sh from the tagged repository root.' >&2
    exit 2
}
NPROC=${NPROC:-1}
case "$NPROC" in
    1|2|4|8) ;;
    *) echo 'NPROC must be 1, 2, 4 or 8 for the fixed global batches.' >&2; exit 2 ;;
esac
common=(--phase=safe "--ranks=$NPROC")
case "${1:-}" in
    --plan)
        [[ $# == 1 ]] || exit 2
        exec "${DATA_V1_PYTHON:-python3}" -m scripts.data_v1_experiment plan "${common[@]}"
        ;;
    '') [[ $# == 0 ]] || exit 2 ;;
    *) echo 'Usage: bash runs/experiment.sh [--plan]' >&2; exit 2 ;;
esac
if [[ -n ${RANK:-} || -n ${LOCAL_RANK:-} || -n ${WORLD_SIZE:-} ]]; then
    echo 'Launch this once per node, not under torchrun or another rank launcher.' >&2
    exit 2
fi

# Keep built sources, tokenizer, checkpoints and receipts away from other runs.
# Public catalog downloads are sufficient. No pre-existing derived cache is used.
parent=${DATA_V1_OUTPUT_ROOT:-results}
mkdir -p -- "$parent"
work=$(mktemp -d -- "$(cd -- "$parent" && pwd -P)/data-v1-safe.XXXXXXXX")
export NANOCHAT_BASE_DIR="$work/cache"
export OMP_NUM_THREADS=1
printf 'Isolated run directory: %s\n' "$work"

if [[ -n ${DATA_V1_PYTHON:-} ]]; then
    python=$DATA_V1_PYTHON   # optional existing interpreter with the locked GPU dependencies
else
    command -v uv >/dev/null || { echo 'Install uv or set DATA_V1_PYTHON to a GPU project interpreter.' >&2; exit 2; }
    export UV_PROJECT_ENVIRONMENT="$work/env"
    uv sync --locked --extra gpu
    python="$work/env/bin/python"
fi
run=("$python" -m scripts.data_v1_experiment)
common+=("--output=$work/results")

"${run[@]}" runtime "${common[@]}"
# build delegates to scripts.prepare_data and scripts.tok_train; preflight checks
# the exact SFT roster/cap before paying for the scripts.base_train stage.
"${run[@]}" build "${common[@]}" --execute
"${run[@]}" preflight "${common[@]}"
"${run[@]}" pt "${common[@]}" --execute
"${run[@]}" sft "${common[@]}" --execute
# Uses scripts.make_submission with a data card resolved from training receipts.
"${run[@]}" package "${common[@]}" "--submission=$work/submission" "--team=${DATA_V1_TEAM:-Data v1}"
printf 'Submission: %s/submission\n' "$work"
printf 'Full acceptance is separate and must wait until selection is closed.\n'
