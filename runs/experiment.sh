#!/usr/bin/env bash
# Stage C locked end-to-end experiment runner for CS-433 (W6-B + A1_code_bal + S4_1stg_Gsm485_Bal1280 + RL_J2).
# Rebuilds data, tokenizer, pretraining, 1-stage SFT, fixed RL, evaluation, and submission
# within the <=98% compute cap (B = 3.0e18 FLOPs; planned ~93.31% B).
#
# Examples:
#   NPROC=4 bash runs/experiment.sh                                             # full end-to-end on 4 GPUs
#   PT_NPROC=4 SFT_NPROC=1 RL_NPROC=1 bash runs/experiment.sh                   # canonical per-stage parallelism
#   DRY_RUN=1 PT_NPROC=4 SFT_NPROC=1 RL_NPROC=1 bash runs/experiment.sh         # print commands only
#   DATA_ONLY=1 bash runs/experiment.sh                                         # build data + tokenizer only
set -euo pipefail

# Locate repository root cleanly whether invoked directly or from a packaged copy.
if [[ ! -f pyproject.toml || ! -f runs/experiment.sh ]]; then
    cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
fi
[[ -f pyproject.toml && -f runs/experiment.sh ]] || {
    echo 'Run runs/experiment.sh from the repository root.' >&2
    exit 2
}
if [[ -n ${RANK:-} || -n ${LOCAL_RANK:-} || -n ${WORLD_SIZE:-} ]]; then
    echo 'Launch runs/experiment.sh once per node, not under torchrun or another rank launcher.' >&2
    exit 2
fi

# ---------------------------------------------------------------------------
# Parallelism & Seeds
# ---------------------------------------------------------------------------
NPROC="${NPROC:-1}"
PT_NPROC="${PT_NPROC:-$NPROC}"
SFT_NPROC="${SFT_NPROC:-$NPROC}"
RL_NPROC="${RL_NPROC:-$NPROC}"
SEED="${SEED:-42}"
DATA_SEED="${DATA_SEED:-$SEED}"

# ---------------------------------------------------------------------------
# Model
# ---------------------------------------------------------------------------
DEPTH="${DEPTH:-16}"
ASPECT_RATIO="${ASPECT_RATIO:-48}"
HEAD_DIM="${HEAD_DIM:-128}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-1024}"
N_KV_HEAD="${N_KV_HEAD:-}"
MLP_TYPE="${MLP_TYPE:-swiglu}"
ATTN_RES_BLOCKS="${ATTN_RES_BLOCKS:-8}"
WINDOW_PATTERN="${WINDOW_PATTERN:-L}"

# ---------------------------------------------------------------------------
# Pretraining
# ---------------------------------------------------------------------------
PRETRAIN_STEPS="${PRETRAIN_STEPS:-5100}"
PT_BATCH="${PT_BATCH:-${PT_BATCH_SIZE:-512}}"
PT_DEVICE_BATCH="${PT_DEVICE_BATCH:-${PT_DEVICE_BATCH_SIZE:-32}}"
PT_LOSSLESS_PACKING="${PT_LOSSLESS_PACKING:-}"
if [[ -n "$PT_LOSSLESS_PACKING" ]]; then
    case "$PT_LOSSLESS_PACKING" in
        1) PT_PACKING="${PT_PACKING:-lossless}" ;;
        0) PT_PACKING="${PT_PACKING:-bos_bestfit}" ;;
        *) echo "ERROR: PT_LOSSLESS_PACKING must be 0 or 1 (got '${PT_LOSSLESS_PACKING}')." >&2; exit 2 ;;
    esac
else
    PT_PACKING="${PT_PACKING:-lossless}"
fi
WEIGHT_DECAY="${WEIGHT_DECAY:-${PT_WEIGHT_DECAY:-0.484807}}"
PT_MATRIX_LR="${PT_MATRIX_LR:-0.02}"
PT_EMBEDDING_LR="${PT_EMBEDDING_LR:-0.3}"
PT_UNEMBEDDING_LR="${PT_UNEMBEDDING_LR:-0.008}"
PT_SCALAR_LR="${PT_SCALAR_LR:-0.5}"
PT_WARMUP_STEPS="${PT_WARMUP_STEPS:-40}"
PT_MUON_MOMENTUM_WARMUP_STEPS="${PT_MUON_MOMENTUM_WARMUP_STEPS:-400}"
WARMDOWN_RATIO="${WARMDOWN_RATIO:-${PT_WARMDOWN_RATIO:-0.65}}"
FINAL_LR_FRAC="${FINAL_LR_FRAC:-${PT_FINAL_LR_FRAC:-0.05}}"
PT_MIXTURE="${PT_MIXTURE:-fineweb_pt15:0.32,final_finemath_complement:0.285,final_finemath_checked:0.075,final_codeparrot_clean:0.32}"
_DEFAULT_FINAL_MIXTURE="fineweb_pt15:0.1,final_finemath_complement:0.38,final_finemath_checked:0.2,final_codeparrot_clean:0.32"
# Intentional unset-only defaults (`+x` / `${VAR-default}` instead of `:-`):
# passing an explicit empty string (e.g. `FINAL_MIXTURE=""` or `SFT_MIXTURE=""`)
# disables the stage knob cleanly rather than silently re-applying the default.
if [[ "${FINAL_MIXTURE+x}" == "x" ]]; then
    :
elif [[ "${PT_FINAL_MIXTURE+x}" == "x" ]]; then
    FINAL_MIXTURE="$PT_FINAL_MIXTURE"
else
    FINAL_MIXTURE="$_DEFAULT_FINAL_MIXTURE"
fi
if [[ "${FINAL_MIXTURE_START+x}" == "x" ]]; then
    :
elif [[ "${PT_FINAL_MIXTURE_START+x}" == "x" ]]; then
    FINAL_MIXTURE_START="$PT_FINAL_MIXTURE_START"
elif [[ -n "$FINAL_MIXTURE" ]]; then
    FINAL_MIXTURE_START="0.8"
else
    FINAL_MIXTURE_START=""
fi
if [[ "${ANNEAL_FINAL_LR_FRAC+x}" == "x" ]]; then
    :
elif [[ "${PT_ANNEAL_FINAL_LR_FRAC+x}" == "x" ]]; then
    ANNEAL_FINAL_LR_FRAC="$PT_ANNEAL_FINAL_LR_FRAC"
elif [[ -n "$FINAL_MIXTURE" ]]; then
    ANNEAL_FINAL_LR_FRAC="0.0"
else
    ANNEAL_FINAL_LR_FRAC=""
fi
unset _DEFAULT_FINAL_MIXTURE
PRETRAIN_SAVE_EVERY="${PRETRAIN_SAVE_EVERY:-500}"
PT_SAMPLE_EVERY="${PT_SAMPLE_EVERY:-}"
KEEP_LAST_CKPTS="${KEEP_LAST_CKPTS:-2}"
KEEP_CKPT_STEPS="${KEEP_CKPT_STEPS:-}"
PRETRAIN_RESUME_FROM_STEP="${PRETRAIN_RESUME_FROM_STEP:-auto}"

# ---------------------------------------------------------------------------
# SFT (1-stage locked Stage C recipe)
# ---------------------------------------------------------------------------
SFT_STEPS="${SFT_STEPS:-1280}"
SFT_BATCH="${SFT_BATCH:-${SFT_BATCH_SIZE:-128}}"
SFT_DEVICE_BATCH="${SFT_DEVICE_BATCH:-${SFT_DEVICE_BATCH_SIZE:-}}"
SFT_MIXTURE="${SFT_MIXTURE-final_tinygsm_qwen_full:1.9368,final_magicoder_py_qwen_purebare:2.0757,final_smoltalk_py_qwen_1def_mbpp:3.6482,final_mbpp:6.7303,final_gsm8k:6.1013}"
SFT_SOURCE="${SFT_SOURCE:-base}"
SFT_PARENT_TAG="${SFT_PARENT_TAG:-}"
SFT_PARENT_STEP="${SFT_PARENT_STEP:-}"
SFT_INIT_LR_FRAC="${SFT_INIT_LR_FRAC:-0.1}"
SFT_LOAD_OPTIMIZER="${SFT_LOAD_OPTIMIZER:-0}"
SFT_WARMUP_RATIO="${SFT_WARMUP_RATIO:-0.05}"
SFT_WARMDOWN_RATIO="${SFT_WARMDOWN_RATIO:-0.5}"
SFT_FINAL_LR_FRAC="${SFT_FINAL_LR_FRAC:-0.0}"
SFT_EMBEDDING_LR="${SFT_EMBEDDING_LR:-}"
SFT_UNEMBEDDING_LR="${SFT_UNEMBEDDING_LR:-}"
SFT_MATRIX_LR="${SFT_MATRIX_LR:-}"
SFT_WEIGHT_DECAY="${SFT_WEIGHT_DECAY:-0.1}"
SFT_MUON_MOMENTUM_WARMUP_STEPS="${SFT_MUON_MOMENTUM_WARMUP_STEPS:-300}"
SFT_DOC_MASK="${SFT_DOC_MASK:-1}"
SFT_SWA_LAST_K="${SFT_SWA_LAST_K:-0}"
SFT_SWA_START_FRAC="${SFT_SWA_START_FRAC:-}"
SFT_VAL_EVERY="${SFT_VAL_EVERY:--1}"
SFT_SAVE_EVERY="${SFT_SAVE_EVERY:--1}"

# ---------------------------------------------------------------------------
# RL
# ---------------------------------------------------------------------------
RL_MATH_TOKENS="${RL_MATH_TOKENS:-3000000}"
RL_CODE_TOKENS="${RL_CODE_TOKENS:-3000000}"
RL_SAVE_EVERY="${RL_SAVE_EVERY:-10000}"
SKIP_RL="${SKIP_RL:-0}"

# ---------------------------------------------------------------------------
# Paths, Staging & Stage Toggles
# ---------------------------------------------------------------------------
PLAN_FILE="${PLAN_FILE:-configs/plans/final_w6b_stageC.json}"
PT_DATA_CONFIG="${PT_DATA_CONFIG:-configs/data/final_pt_stageC.json}"
SFT_DATA_CONFIG="${SFT_DATA_CONFIG:-configs/data/final_sft_stageC.json}"
ALLOWLISTS_ENV="${ALLOWLISTS_ENV:-configs/allowlists/allowlists.env}"
DATA_CARD="${DATA_CARD-configs/data/data_card_stageC.json}"
TAG="${TAG:-${MODEL_TAG:-w6b_final_s${SEED}}}"
RESULTS_DIR="${RESULTS_DIR:-results/${TAG}}"
SUBMISSION_DIR="${SUBMISSION_DIR:-submission/${TAG}}"
WANDB_RUN="${WANDB_RUN:-dummy}"

SHARED_RAW_DIR="${SHARED_RAW_DIR:-}"
SHARED_TASK_DATA_DIR="${SHARED_TASK_DATA_DIR:-}"
LOCAL_STAGE_DIR="${LOCAL_STAGE_DIR-/tmp/nanochat_stage_$$}"
PERSIST_RAW_CACHE="${PERSIST_RAW_CACHE:-1}"
PERSIST_TASK_DATA_CACHE="${PERSIST_TASK_DATA_CACHE:-1}"
PREPARE_DATA_WORKERS="${PREPARE_DATA_WORKERS:-}"

DATA_ONLY="${DATA_ONLY:-0}"
SKIP_PRETRAIN="${SKIP_PRETRAIN:-0}"
SKIP_SFT="${SKIP_SFT:-0}"
SKIP_EVAL="${SKIP_EVAL:-0}"
SKIP_SUBMISSION="${SKIP_SUBMISSION:-0}"
DRY_RUN="${DRY_RUN:-0}"

export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-${HOME:-/tmp}/.cache/nanochat}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

# ---------------------------------------------------------------------------
# Input Validation
# ---------------------------------------------------------------------------
require_int() { [[ "$2" =~ ^-?[0-9]+$ ]] || { echo "ERROR: $1 must be an integer (got '$2')." >&2; exit 2; }; }
require_nonneg_int() { [[ "$2" =~ ^[0-9]+$ ]] || { echo "ERROR: $1 must be a non-negative integer (got '$2')." >&2; exit 2; }; }
require_pos_int() { [[ "$2" =~ ^[1-9][0-9]*$ ]] || { echo "ERROR: $1 must be a positive integer (got '$2')." >&2; exit 2; }; }
require_flag() { [[ "$2" == "0" || "$2" == "1" ]] || { echo "ERROR: $1 must be 0 or 1 (got '$2')." >&2; exit 2; }; }

for _v in NPROC PT_NPROC SFT_NPROC RL_NPROC; do
    case "${!_v}" in
        1|2|4|8) ;;
        *) echo "ERROR: ${_v} must be 1, 2, 4, or 8 (got '${!_v}')." >&2; exit 2 ;;
    esac
done
unset _v

require_int "SEED" "$SEED"
require_int "DATA_SEED" "$DATA_SEED"
require_pos_int "DEPTH" "$DEPTH"
require_pos_int "MAX_SEQ_LEN" "$MAX_SEQ_LEN"
require_pos_int "PRETRAIN_STEPS" "$PRETRAIN_STEPS"
require_pos_int "PT_BATCH" "$PT_BATCH"
require_pos_int "PT_DEVICE_BATCH" "$PT_DEVICE_BATCH"
require_nonneg_int "PT_WARMUP_STEPS" "$PT_WARMUP_STEPS"
require_nonneg_int "PT_MUON_MOMENTUM_WARMUP_STEPS" "$PT_MUON_MOMENTUM_WARMUP_STEPS"
require_int "PRETRAIN_SAVE_EVERY" "$PRETRAIN_SAVE_EVERY"
[[ -z "$PT_SAMPLE_EVERY" ]] || require_int "PT_SAMPLE_EVERY" "$PT_SAMPLE_EVERY"
require_nonneg_int "KEEP_LAST_CKPTS" "$KEEP_LAST_CKPTS"
[[ -z "$ASPECT_RATIO" ]] || require_pos_int "ASPECT_RATIO" "$ASPECT_RATIO"
if [[ -n "$HEAD_DIM" ]]; then
    require_pos_int "HEAD_DIM" "$HEAD_DIM"
    (( HEAD_DIM % 2 == 0 )) || { echo "ERROR: HEAD_DIM must be even (got '${HEAD_DIM}')." >&2; exit 2; }
fi
[[ -z "$N_KV_HEAD" ]] || require_pos_int "N_KV_HEAD" "$N_KV_HEAD"
[[ -z "$MLP_TYPE" || "$MLP_TYPE" == "relu2" || "$MLP_TYPE" == "swiglu" ]] || { echo "ERROR: MLP_TYPE must be relu2 or swiglu." >&2; exit 2; }
[[ -z "$ATTN_RES_BLOCKS" ]] || require_nonneg_int "ATTN_RES_BLOCKS" "$ATTN_RES_BLOCKS"
[[ -z "$WINDOW_PATTERN" || "$WINDOW_PATTERN" =~ ^[SLsl]+$ ]] || { echo "ERROR: WINDOW_PATTERN must contain only S/L." >&2; exit 2; }
[[ "$PT_PACKING" == "lossless" || "$PT_PACKING" == "bos_bestfit" ]] || { echo "ERROR: PT_PACKING must be lossless or bos_bestfit." >&2; exit 2; }
[[ "$PRETRAIN_RESUME_FROM_STEP" == "auto" ]] || require_int "PRETRAIN_RESUME_FROM_STEP" "$PRETRAIN_RESUME_FROM_STEP"
[[ -z "$KEEP_CKPT_STEPS" || "$KEEP_CKPT_STEPS" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "ERROR: invalid KEEP_CKPT_STEPS." >&2; exit 2; }

require_pos_int "SFT_STEPS" "$SFT_STEPS"
require_pos_int "SFT_BATCH" "$SFT_BATCH"
require_flag "SFT_LOAD_OPTIMIZER" "$SFT_LOAD_OPTIMIZER"
require_flag "SFT_DOC_MASK" "$SFT_DOC_MASK"
require_nonneg_int "SFT_SWA_LAST_K" "$SFT_SWA_LAST_K"
require_int "SFT_SAVE_EVERY" "$SFT_SAVE_EVERY"
require_int "SFT_VAL_EVERY" "$SFT_VAL_EVERY"
[[ -z "$SFT_MUON_MOMENTUM_WARMUP_STEPS" ]] || require_nonneg_int "SFT_MUON_MOMENTUM_WARMUP_STEPS" "$SFT_MUON_MOMENTUM_WARMUP_STEPS"
[[ "$SFT_SOURCE" == "base" || "$SFT_SOURCE" == "sft" ]] || { echo "ERROR: SFT_SOURCE must be base or sft." >&2; exit 2; }
[[ -z "$SFT_PARENT_STEP" ]] || require_pos_int "SFT_PARENT_STEP" "$SFT_PARENT_STEP"
if [[ "$DATA_ONLY" -eq 0 && "$SKIP_SFT" -eq 0 && "$SFT_SOURCE" == "sft" ]]; then
    if [[ -z "$SFT_PARENT_TAG" || "$SFT_PARENT_TAG" == "$TAG" ]]; then
        echo "ERROR: SFT_SOURCE=sft requires SFT_PARENT_TAG distinct from TAG ('${TAG}')." >&2
        exit 2
    fi
fi

require_nonneg_int "RL_MATH_TOKENS" "$RL_MATH_TOKENS"
require_nonneg_int "RL_CODE_TOKENS" "$RL_CODE_TOKENS"
require_nonneg_int "RL_SAVE_EVERY" "$RL_SAVE_EVERY"
for _flag in SKIP_RL DATA_ONLY SKIP_PRETRAIN SKIP_SFT SKIP_EVAL SKIP_SUBMISSION DRY_RUN PERSIST_RAW_CACHE PERSIST_TASK_DATA_CACHE; do
    require_flag "$_flag" "${!_flag}"
done
unset _flag
[[ -z "$PREPARE_DATA_WORKERS" ]] || require_pos_int "PREPARE_DATA_WORKERS" "$PREPARE_DATA_WORKERS"

(( PT_BATCH % (PT_DEVICE_BATCH * PT_NPROC) == 0 )) || {
    echo "ERROR: PT_BATCH (${PT_BATCH}) must be divisible by PT_DEVICE_BATCH * PT_NPROC." >&2; exit 2
}
(( SFT_BATCH % SFT_NPROC == 0 )) || {
    echo "ERROR: SFT_BATCH (${SFT_BATCH}) must be divisible by SFT_NPROC (${SFT_NPROC})." >&2; exit 2
}
SFT_PER_RANK=$(( SFT_BATCH / SFT_NPROC ))
if [[ -z "$SFT_DEVICE_BATCH" ]]; then
    SFT_DEVICE_BATCH=$(( SFT_PER_RANK < 32 ? SFT_PER_RANK : 32 ))
fi
require_pos_int "SFT_DEVICE_BATCH" "$SFT_DEVICE_BATCH"
(( SFT_PER_RANK % SFT_DEVICE_BATCH == 0 )) || {
    echo "ERROR: SFT_DEVICE_BATCH (${SFT_DEVICE_BATCH}) must divide SFT_BATCH / SFT_NPROC (${SFT_PER_RANK})." >&2; exit 2
}

if [[ ( -n "$FINAL_MIXTURE" && -z "$FINAL_MIXTURE_START" ) || ( -z "$FINAL_MIXTURE" && -n "$FINAL_MIXTURE_START" ) ]]; then
    echo "ERROR: FINAL_MIXTURE and FINAL_MIXTURE_START must either both be set or both be unset." >&2
    exit 2
fi
if [[ -n "$ANNEAL_FINAL_LR_FRAC" && -z "$FINAL_MIXTURE" ]]; then
    echo "ERROR: ANNEAL_FINAL_LR_FRAC requires FINAL_MIXTURE and FINAL_MIXTURE_START." >&2
    exit 2
fi

RL_ACTIVE=0
if [[ "$SKIP_RL" -eq 0 ]] && (( RL_MATH_TOKENS > 0 || RL_CODE_TOKENS > 0 )); then
    RL_ACTIVE=1
fi

# Auto-detect existing Python interpreter (never recreate venvs per run).
if [[ -z "${PYTHON_BIN:-}" ]]; then
    if [[ -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/bin/python" ]]; then
        PYTHON_BIN="${VIRTUAL_ENV}/bin/python"
    elif [[ -x ".venv/bin/python" ]]; then
        PYTHON_BIN=".venv/bin/python"
    else
        PYTHON_BIN="python3"
    fi
fi
TORCHRUN_BIN="$(dirname "$PYTHON_BIN")/torchrun"
[[ -x "$TORCHRUN_BIN" ]] || TORCHRUN_BIN="torchrun"

[[ -z "$FINAL_MIXTURE_START" ]] || "$PYTHON_BIN" -m scripts.runner_utils validate-final-mixture-start -- "$FINAL_MIXTURE_START" || exit 2
WEIGHT_DECAY="$WEIGHT_DECAY" WARMDOWN_RATIO="$WARMDOWN_RATIO" FINAL_LR_FRAC="$FINAL_LR_FRAC" \
    ANNEAL_FINAL_LR_FRAC="$ANNEAL_FINAL_LR_FRAC" PT_MATRIX_LR="$PT_MATRIX_LR" PT_EMBEDDING_LR="$PT_EMBEDDING_LR" \
    PT_UNEMBEDDING_LR="$PT_UNEMBEDDING_LR" PT_SCALAR_LR="$PT_SCALAR_LR" \
    SFT_INIT_LR_FRAC="$SFT_INIT_LR_FRAC" SFT_WARMUP_RATIO="$SFT_WARMUP_RATIO" \
    SFT_WARMDOWN_RATIO="$SFT_WARMDOWN_RATIO" SFT_FINAL_LR_FRAC="$SFT_FINAL_LR_FRAC" \
    SFT_EMBEDDING_LR="$SFT_EMBEDDING_LR" SFT_UNEMBEDDING_LR="$SFT_UNEMBEDDING_LR" \
    SFT_MATRIX_LR="$SFT_MATRIX_LR" SFT_WEIGHT_DECAY="$SFT_WEIGHT_DECAY" SFT_SWA_START_FRAC="$SFT_SWA_START_FRAC" \
    "$PYTHON_BIN" -m scripts.runner_utils validate-floats --from-env || exit 2

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
log() { printf '[experiment.sh %s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"; }
print_cmd() { printf '  '; printf '%q ' "$@"; printf '\n'; }
run_cmd() { print_cmd "$@"; [[ "$DRY_RUN" -eq 1 ]] && return 0; "$@"; }

run_train_module_nproc() {
    local stage_nproc="$1" module="$2"
    shift 2
    if [[ "$stage_nproc" -gt 1 ]]; then
        run_cmd "$TORCHRUN_BIN" --standalone --nproc_per_node="$stage_nproc" -m "$module" -- "$@"
    else
        run_cmd "$PYTHON_BIN" -m "$module" "$@"
    fi
}

stage_readonly_tree() {
    local src_root="$1" dst_root="$2"
    [[ -n "$src_root" && -d "$src_root" ]] || return 0
    if [[ "$DRY_RUN" -eq 1 ]]; then
        log "[DRY_RUN] leaf-symlink ${src_root} -> ${dst_root}"
        return 0
    fi
    "$PYTHON_BIN" -m scripts.runner_utils stage-readonly-tree -- "$src_root" "$dst_root"
}

sync_dir_to_base() {
    local src_dir="$1" dst_dir="$2"
    [[ -d "$src_dir" ]] || return 0
    mkdir -p "$dst_dir"
    if command -v rsync >/dev/null 2>&1; then
        rsync -rl --no-perms --no-owner --no-group --no-times "${src_dir%/}/" "${dst_dir%/}/"
    else
        cp -r "${src_dir%/}/." "${dst_dir%/}/"
    fi
}

sync_source_atomic() {
    local src_dir="$1" dst_dir="$2"
    [[ -f "${src_dir}/manifest.json" ]] || { echo "ERROR: missing ${src_dir}/manifest.json." >&2; return 1; }
    mkdir -p "$(dirname "$dst_dir")"
    local _orphan
    shopt -s nullglob
    for _orphan in "${dst_dir}".syncing.* "${dst_dir}".stale.*; do rm -rf "$_orphan"; done
    shopt -u nullglob
    local stage_dst="${dst_dir}.syncing.$$" stale_dst="${dst_dir}.stale.$$"
    rm -rf "$stage_dst" "$stale_dst"
    if ! sync_dir_to_base "$src_dir" "$stage_dst" || [[ ! -f "${stage_dst}/manifest.json" ]]; then
        rm -rf "$stage_dst"
        echo "ERROR: failed atomic sync ${src_dir} -> ${dst_dir}." >&2
        return 1
    fi
    [[ -e "$dst_dir" || -L "$dst_dir" ]] && mv "$dst_dir" "$stale_dst"
    if ! mv "$stage_dst" "$dst_dir"; then
        [[ -e "$stale_dst" && ! -e "$dst_dir" ]] && mv "$stale_dst" "$dst_dir" || true
        rm -rf "$stage_dst"
        echo "ERROR: atomic swap failed for ${dst_dir}." >&2
        return 1
    fi
    rm -rf "$stale_dst"
}

sync_new_real_files() { [[ -d "$1" ]] && "$PYTHON_BIN" -m scripts.runner_utils sync-new-real-files -- "$1" "$2" || true; }
list_config_sources() { "$PYTHON_BIN" -m scripts.runner_utils list-config-sources -- "$1" "$2"; }
source_is_up_to_date() { NANOCHAT_BASE_DIR="$1" "$PYTHON_BIN" -m scripts.runner_utils source-is-up-to-date -- "$2" "$3" "${4:-}"; }
find_highest_valid_base_ckpt() { "$PYTHON_BIN" -m scripts.runner_utils find-highest-valid-base-ckpt -- "$1" "$2" "${3:-}"; }
is_valid_sft_ckpt() { "$PYTHON_BIN" -m scripts.runner_utils is-valid-sft-ckpt -- "$1" "$2"; }
resolve_sft_mixture() { "$PYTHON_BIN" -m scripts.runner_utils resolve-sft-mixture -- "$1"; }
inspect_rl_progress() { "$PYTHON_BIN" -m scripts.runner_utils inspect-rl-progress -- "$1" "$2" "$3" "$4"; }
stage_rl_resume_source() { "$PYTHON_BIN" -m scripts.runner_utils stage-rl-resume-source -- "$1" "$2" "$3" "$4" "$5"; }

prune_base_checkpoints() {
    local ckpt_dir="$1" keep_last="$2" final_step="$3" keep_steps="${4:-}"
    if [[ "$DRY_RUN" -eq 1 ]]; then
        log "[DRY_RUN] prune intermediate base checkpoints in ${ckpt_dir} (keep_last=${keep_last}, preserve final=${final_step}, keep_steps=${keep_steps:-none} with optimizer)"
        return 0
    fi
    "$PYTHON_BIN" -m scripts.runner_utils prune-base-checkpoints -- "$ckpt_dir" "$keep_last" "$final_step" "$keep_steps"
}

# ---------------------------------------------------------------------------
# Stage 1: Budget Pre-Check
# ---------------------------------------------------------------------------
log "=== Stage 1: Budget Pre-Check (${PLAN_FILE}) ==="
"$PYTHON_BIN" -m scripts.runner_utils check-budget --print-report -- "$PLAN_FILE"

# ---------------------------------------------------------------------------
# Stage 2: Resumable Source-by-Source Data & Tokenizer Build
# ---------------------------------------------------------------------------
log "=== Stage 2: Data & Tokenizer Build (PT=${PT_DATA_CONFIG}, SFT=${SFT_DATA_CONFIG}) ==="
REAL_BASE_DIR="$NANOCHAT_BASE_DIR"
BUILD_BASE_DIR="$REAL_BASE_DIR"
CLEANUP_STAGE_DIR=""
USING_LOCAL_STAGE=0

cleanup_stage() {
    if [[ -n "$CLEANUP_STAGE_DIR" && -d "$CLEANUP_STAGE_DIR" ]]; then
        [[ -L "${CLEANUP_STAGE_DIR}/raw" ]] && rm -f "${CLEANUP_STAGE_DIR}/raw"
        rm -rf "$CLEANUP_STAGE_DIR"
    fi
}
trap cleanup_stage EXIT

PREP_EXTRA_FLAGS=()
[[ -z "$PREPARE_DATA_WORKERS" ]] || PREP_EXTRA_FLAGS+=(--num-workers "$PREPARE_DATA_WORKERS")

if [[ -n "$LOCAL_STAGE_DIR" ]]; then
    if [[ "$DRY_RUN" -eq 0 ]]; then
        mkdir -p "$LOCAL_STAGE_DIR" "$REAL_BASE_DIR"
        if [[ "$(cd "$REAL_BASE_DIR" && pwd -P)" != "$(cd "$LOCAL_STAGE_DIR" && pwd -P)" ]]; then
            BUILD_BASE_DIR="$LOCAL_STAGE_DIR"
            CLEANUP_STAGE_DIR="$BUILD_BASE_DIR"
            USING_LOCAL_STAGE=1
            sync_dir_to_base "${REAL_BASE_DIR}/tokenizer" "${BUILD_BASE_DIR}/tokenizer"
            if [[ "$PERSIST_RAW_CACHE" -eq 1 ]]; then
                mkdir -p "${REAL_BASE_DIR}/raw"
                stage_readonly_tree "$SHARED_RAW_DIR" "${REAL_BASE_DIR}/raw"
                [[ -L "${BUILD_BASE_DIR}/raw" ]] && rm -f "${BUILD_BASE_DIR}/raw" || rm -rf "${BUILD_BASE_DIR}/raw"
                ln -sfn "$(cd "${REAL_BASE_DIR}/raw" && pwd -P)" "${BUILD_BASE_DIR}/raw"
            else
                [[ -L "${BUILD_BASE_DIR}/raw" ]] && rm -f "${BUILD_BASE_DIR}/raw"
                stage_readonly_tree "${REAL_BASE_DIR}/raw" "${BUILD_BASE_DIR}/raw"
                stage_readonly_tree "$SHARED_RAW_DIR" "${BUILD_BASE_DIR}/raw"
            fi
            stage_readonly_tree "${REAL_BASE_DIR}/task_data" "${BUILD_BASE_DIR}/task_data"
            stage_readonly_tree "$SHARED_TASK_DATA_DIR" "${BUILD_BASE_DIR}/task_data"
        fi
    else
        BUILD_BASE_DIR="$LOCAL_STAGE_DIR"
        USING_LOCAL_STAGE=1
        if [[ "$PERSIST_RAW_CACHE" -eq 1 ]]; then
            stage_readonly_tree "$SHARED_RAW_DIR" "${REAL_BASE_DIR}/raw"
            log "[DRY_RUN] symlink ${BUILD_BASE_DIR}/raw -> ${REAL_BASE_DIR}/raw (persistent raw shard cache)"
        else
            stage_readonly_tree "$SHARED_RAW_DIR" "${BUILD_BASE_DIR}/raw"
        fi
        stage_readonly_tree "$SHARED_TASK_DATA_DIR" "${BUILD_BASE_DIR}/task_data"
    fi
else
    stage_readonly_tree "$SHARED_RAW_DIR" "${BUILD_BASE_DIR}/raw"
    stage_readonly_tree "$SHARED_TASK_DATA_DIR" "${BUILD_BASE_DIR}/task_data"
fi

if [[ -n "$ALLOWLISTS_ENV" && -f "$ALLOWLISTS_ENV" ]]; then
    log "Sourcing compiled allowlists: ${ALLOWLISTS_ENV}"
    # shellcheck disable=SC1090
    source "$ALLOWLISTS_ENV"
fi

if [[ ! ( -f "${REAL_BASE_DIR}/tokenizer/tokenizer.pkl" && -f "${REAL_BASE_DIR}/tokenizer/token_bytes.pt" ) \
      && ! ( -f "${BUILD_BASE_DIR}/tokenizer/tokenizer.pkl" && -f "${BUILD_BASE_DIR}/tokenizer/token_bytes.pt" ) ]]; then
    if [[ "$USING_LOCAL_STAGE" -eq 1 && "$DRY_RUN" -eq 0 ]]; then
        if source_is_up_to_date "$REAL_BASE_DIR" "pretrain" "fineweb" "configs/data/baseline.json"; then
            stage_readonly_tree "${REAL_BASE_DIR}/data/fineweb" "${BUILD_BASE_DIR}/data/fineweb"
        else
            NANOCHAT_BASE_DIR="$BUILD_BASE_DIR" run_cmd "$PYTHON_BIN" -m scripts.prepare_data --config configs/data/baseline.json --only fineweb "${PREP_EXTRA_FLAGS[@]+"${PREP_EXTRA_FLAGS[@]}"}"
            sync_source_atomic "${BUILD_BASE_DIR}/data/fineweb" "${REAL_BASE_DIR}/data/fineweb"
        fi
        NANOCHAT_BASE_DIR="$BUILD_BASE_DIR" run_cmd "$PYTHON_BIN" -m scripts.tok_train --mixture fineweb
        sync_dir_to_base "${BUILD_BASE_DIR}/tokenizer" "${REAL_BASE_DIR}/tokenizer"
        rm -rf "${BUILD_BASE_DIR}/data/fineweb" "${BUILD_BASE_DIR}/data/fineweb.building" "${BUILD_BASE_DIR}/data/fineweb.spill"
    else
        NANOCHAT_BASE_DIR="$BUILD_BASE_DIR" run_cmd "$PYTHON_BIN" -m scripts.prepare_data --config configs/data/baseline.json --only fineweb "${PREP_EXTRA_FLAGS[@]+"${PREP_EXTRA_FLAGS[@]}"}"
        NANOCHAT_BASE_DIR="$BUILD_BASE_DIR" run_cmd "$PYTHON_BIN" -m scripts.tok_train --mixture fineweb
    fi
else
    if [[ "$USING_LOCAL_STAGE" -eq 1 && "$DRY_RUN" -eq 0 && ! ( -f "${REAL_BASE_DIR}/tokenizer/tokenizer.pkl" && -f "${REAL_BASE_DIR}/tokenizer/token_bytes.pt" ) ]]; then
        sync_dir_to_base "${BUILD_BASE_DIR}/tokenizer" "${REAL_BASE_DIR}/tokenizer"
    fi
    log "Tokenizer already present at ${REAL_BASE_DIR}/tokenizer/tokenizer.pkl; skipping tok_train."
fi

build_staged_source() {
    local kind="$1" src_name="$2" cfg_path="$3"
    local rel_sub="data/${src_name}"
    [[ "$kind" == "pretrain" ]] || rel_sub="data/${kind}/${src_name}"
    if [[ "$DRY_RUN" -eq 0 ]] && source_is_up_to_date "$REAL_BASE_DIR" "$kind" "$src_name" "$cfg_path"; then
        log "[${kind}:${src_name}] already built and verified in ${REAL_BASE_DIR}/${rel_sub}; skipping."
        return 0
    fi
    [[ "$DRY_RUN" -eq 0 ]] && rm -rf "${BUILD_BASE_DIR}/${rel_sub}" "${BUILD_BASE_DIR}/${rel_sub}.building" "${BUILD_BASE_DIR}/${rel_sub}.spill"
    if [[ "$kind" == "rl" ]]; then
        NANOCHAT_BASE_DIR="$BUILD_BASE_DIR" run_cmd "$PYTHON_BIN" -m scripts.prepare_data --rl --only "$src_name" "${PREP_EXTRA_FLAGS[@]+"${PREP_EXTRA_FLAGS[@]}"}"
    else
        NANOCHAT_BASE_DIR="$BUILD_BASE_DIR" run_cmd "$PYTHON_BIN" -m scripts.prepare_data --config "$cfg_path" --only "$src_name" "${PREP_EXTRA_FLAGS[@]+"${PREP_EXTRA_FLAGS[@]}"}"
    fi
    if [[ "$DRY_RUN" -eq 0 ]]; then
        [[ "$kind" != "pretrain" && "$PERSIST_TASK_DATA_CACHE" -eq 1 ]] && sync_new_real_files "${BUILD_BASE_DIR}/task_data" "${REAL_BASE_DIR}/task_data"
        sync_source_atomic "${BUILD_BASE_DIR}/${rel_sub}" "${REAL_BASE_DIR}/${rel_sub}"
        rm -rf "${BUILD_BASE_DIR}/${rel_sub}" "${BUILD_BASE_DIR}/${rel_sub}.building" "${BUILD_BASE_DIR}/${rel_sub}.spill"
        log "[${kind}:${src_name}] synced atomically to ${REAL_BASE_DIR}/${rel_sub} and freed local stage."
    fi
}

if [[ "$USING_LOCAL_STAGE" -eq 1 ]]; then
    for _pair in "pretrain:${PT_DATA_CONFIG}" "sft:${SFT_DATA_CONFIG}"; do
        _kind="${_pair%%:*}"; _cfg="${_pair#*:}"; _sources=()
        while IFS= read -r _src; do [[ -n "$_src" ]] && _sources+=("$_src"); done < <(list_config_sources "$_cfg" "$_kind")
        if [[ "${#_sources[@]}" -eq 0 ]]; then
            NANOCHAT_BASE_DIR="$BUILD_BASE_DIR" run_cmd "$PYTHON_BIN" -m scripts.prepare_data --config "$_cfg" "${PREP_EXTRA_FLAGS[@]+"${PREP_EXTRA_FLAGS[@]}"}"
        else
            for _src in "${_sources[@]}"; do build_staged_source "$_kind" "$_src" "$_cfg"; done
        fi
    done
    if [[ "$RL_ACTIVE" -eq 1 ]]; then
        while IFS= read -r _src; do [[ -n "$_src" ]] && build_staged_source "rl" "$_src" ""; done < <(list_config_sources "" "rl")
    fi
else
    NANOCHAT_BASE_DIR="$BUILD_BASE_DIR" run_cmd "$PYTHON_BIN" -m scripts.prepare_data --config "$PT_DATA_CONFIG" "${PREP_EXTRA_FLAGS[@]+"${PREP_EXTRA_FLAGS[@]}"}"
    SFT_PREP_FLAGS=(--config "$SFT_DATA_CONFIG")
    [[ "$RL_ACTIVE" -eq 1 ]] && SFT_PREP_FLAGS+=(--rl)
    NANOCHAT_BASE_DIR="$BUILD_BASE_DIR" run_cmd "$PYTHON_BIN" -m scripts.prepare_data "${SFT_PREP_FLAGS[@]}" "${PREP_EXTRA_FLAGS[@]+"${PREP_EXTRA_FLAGS[@]}"}"
fi

export NANOCHAT_BASE_DIR="$REAL_BASE_DIR"
if [[ "$DATA_ONLY" -eq 1 ]]; then
    log "DATA_ONLY=1 requested; exiting after data & tokenizer build."
    exit 0
fi

# ---------------------------------------------------------------------------
# Stage 3: Pretraining
# ---------------------------------------------------------------------------
BASE_CKPT_DIR="${NANOCHAT_BASE_DIR}/base_checkpoints/${TAG}"
if [[ "$SKIP_PRETRAIN" -eq 1 ]]; then
    log "=== Stage 3: Pretraining skipped (SKIP_PRETRAIN=1) ==="
else
    log "=== Stage 3: Pretraining (TAG=${TAG}, steps=${PRETRAIN_STEPS}, PT_NPROC=${PT_NPROC}) ==="
    if [[ "$PRETRAIN_RESUME_FROM_STEP" == "auto" ]]; then
        RESOLVED_RESUME_STEP="$(find_highest_valid_base_ckpt "$BASE_CKPT_DIR" "$PT_NPROC" "$PRETRAIN_STEPS")"
    else
        RESOLVED_RESUME_STEP="$PRETRAIN_RESUME_FROM_STEP"
    fi
    if [[ "$RESOLVED_RESUME_STEP" -eq "$PRETRAIN_STEPS" ]]; then
        log "Valid terminal base checkpoint at step ${PRETRAIN_STEPS} found in ${BASE_CKPT_DIR}; skipping pretraining."
    else
        PT_ARGS=(
            "--depth=${DEPTH}" "--max-seq-len=${MAX_SEQ_LEN}" "--model-tag=${TAG}"
            "--mixture=${PT_MIXTURE}" "--num-iterations=${PRETRAIN_STEPS}"
            "--batch-size=${PT_BATCH}" "--device-batch-size=${PT_DEVICE_BATCH}"
            "--seed=${SEED}" "--data-seed=${DATA_SEED}"
            "--save-every=${PRETRAIN_SAVE_EVERY}" "--run=${WANDB_RUN}"
        )
        [[ "$PT_PACKING" == "lossless" ]] && PT_ARGS+=("--lossless-packing")
        [[ -n "$ASPECT_RATIO" ]] && PT_ARGS+=("--aspect-ratio=${ASPECT_RATIO}")
        [[ -n "$HEAD_DIM" ]] && PT_ARGS+=("--head-dim=${HEAD_DIM}")
        [[ -n "$N_KV_HEAD" ]] && PT_ARGS+=("--n-kv-head=${N_KV_HEAD}")
        [[ -n "$MLP_TYPE" ]] && PT_ARGS+=("--mlp-type=${MLP_TYPE}")
        [[ -n "$ATTN_RES_BLOCKS" ]] && PT_ARGS+=("--attn-res-blocks=${ATTN_RES_BLOCKS}")
        [[ -n "$WEIGHT_DECAY" ]] && PT_ARGS+=("--weight-decay=${WEIGHT_DECAY}")
        [[ -n "$PT_MATRIX_LR" ]] && PT_ARGS+=("--matrix-lr=${PT_MATRIX_LR}")
        [[ -n "$PT_EMBEDDING_LR" ]] && PT_ARGS+=("--embedding-lr=${PT_EMBEDDING_LR}")
        [[ -n "$PT_UNEMBEDDING_LR" ]] && PT_ARGS+=("--unembedding-lr=${PT_UNEMBEDDING_LR}")
        [[ -n "$PT_SCALAR_LR" ]] && PT_ARGS+=("--scalar-lr=${PT_SCALAR_LR}")
        [[ -n "$PT_WARMUP_STEPS" ]] && PT_ARGS+=("--warmup-steps=${PT_WARMUP_STEPS}")
        [[ -n "$PT_MUON_MOMENTUM_WARMUP_STEPS" ]] && PT_ARGS+=("--muon-momentum-warmup-steps=${PT_MUON_MOMENTUM_WARMUP_STEPS}")
        [[ -n "$WINDOW_PATTERN" ]] && PT_ARGS+=("--window-pattern=${WINDOW_PATTERN}")
        [[ -n "$WARMDOWN_RATIO" ]] && PT_ARGS+=("--warmdown-ratio=${WARMDOWN_RATIO}")
        [[ -n "$FINAL_LR_FRAC" ]] && PT_ARGS+=("--final-lr-frac=${FINAL_LR_FRAC}")
        [[ -n "$FINAL_MIXTURE" ]] && PT_ARGS+=("--final-mixture=${FINAL_MIXTURE}")
        [[ -n "$FINAL_MIXTURE_START" ]] && PT_ARGS+=("--final-mixture-start=${FINAL_MIXTURE_START}")
        [[ -n "$ANNEAL_FINAL_LR_FRAC" ]] && PT_ARGS+=("--anneal-final-lr-frac=${ANNEAL_FINAL_LR_FRAC}")
        [[ -n "$PT_SAMPLE_EVERY" ]] && PT_ARGS+=("--sample-every=${PT_SAMPLE_EVERY}")
        if [[ "$RESOLVED_RESUME_STEP" -gt 0 ]]; then
            log "Resuming pretraining from validated checkpoint step ${RESOLVED_RESUME_STEP}."
            PT_ARGS+=("--resume-from-step=${RESOLVED_RESUME_STEP}")
        fi
        run_train_module_nproc "$PT_NPROC" scripts.base_train "${PT_ARGS[@]}"
        prune_base_checkpoints "$BASE_CKPT_DIR" "$KEEP_LAST_CKPTS" "$PRETRAIN_STEPS" "$KEEP_CKPT_STEPS"
    fi
fi

# ---------------------------------------------------------------------------
# Stage 4: SFT
# ---------------------------------------------------------------------------
SFT_CKPT_DIR="${NANOCHAT_BASE_DIR}/chatsft_checkpoints/${TAG}"
if [[ "$SKIP_SFT" -eq 1 ]]; then
    log "=== Stage 4: SFT skipped (SKIP_SFT=1) ==="
else
    SFT_MODEL_TAG="${SFT_PARENT_TAG:-$TAG}"
    SFT_RESOLVED_PARENT_STEP="${SFT_PARENT_STEP:-}"
    [[ "$SFT_SOURCE" == "base" && -z "$SFT_RESOLVED_PARENT_STEP" ]] && SFT_RESOLVED_PARENT_STEP="$PRETRAIN_STEPS"
    log "=== Stage 4: SFT (source=${SFT_SOURCE}, parent=${SFT_MODEL_TAG}, TAG=${TAG}, steps=${SFT_STEPS}, batch=${SFT_BATCH}, device_batch=${SFT_DEVICE_BATCH}, SFT_NPROC=${SFT_NPROC}, init_lr_frac=${SFT_INIT_LR_FRAC}, load_opt=${SFT_LOAD_OPTIMIZER}) ==="
    if [[ "$DRY_RUN" -eq 0 ]] && is_valid_sft_ckpt "$SFT_CKPT_DIR" "$SFT_STEPS"; then
        log "Valid terminal SFT checkpoint at step ${SFT_STEPS} found in ${SFT_CKPT_DIR}; skipping SFT."
    else
        RESOLVED_SFT_MIXTURE="${SFT_MIXTURE:-$(resolve_sft_mixture "$SFT_DATA_CONFIG")}"
        log "Resolved SFT mixture: ${RESOLVED_SFT_MIXTURE}"
        SFT_ARGS=(
            "--source=${SFT_SOURCE}" "--model-tag=${SFT_MODEL_TAG}" "--output-tag=${TAG}"
            "--mixture=${RESOLVED_SFT_MIXTURE}" "--data-seed=${DATA_SEED}"
            "--batch-size=${SFT_BATCH}" "--device-batch-size=${SFT_DEVICE_BATCH}"
            "--num-iterations=${SFT_STEPS}" "--require-exact-steps"
            "--load-optimizer=${SFT_LOAD_OPTIMIZER}" "--init-lr-frac=${SFT_INIT_LR_FRAC}"
            "--warmup-ratio=${SFT_WARMUP_RATIO}" "--val-every=${SFT_VAL_EVERY}"
            "--save-every=${SFT_SAVE_EVERY}" "--run=${WANDB_RUN}"
        )
        [[ -n "$SFT_EMBEDDING_LR" ]] && SFT_ARGS+=("--embedding-lr=${SFT_EMBEDDING_LR}")
        [[ -n "$SFT_UNEMBEDDING_LR" ]] && SFT_ARGS+=("--unembedding-lr=${SFT_UNEMBEDDING_LR}")
        [[ -n "$SFT_MATRIX_LR" ]] && SFT_ARGS+=("--matrix-lr=${SFT_MATRIX_LR}")
        [[ -n "$SFT_WARMDOWN_RATIO" ]] && SFT_ARGS+=("--warmdown-ratio=${SFT_WARMDOWN_RATIO}")
        [[ -n "$SFT_FINAL_LR_FRAC" ]] && SFT_ARGS+=("--final-lr-frac=${SFT_FINAL_LR_FRAC}")
        [[ -n "$SFT_RESOLVED_PARENT_STEP" ]] && SFT_ARGS+=("--model-step=${SFT_RESOLVED_PARENT_STEP}")
        [[ "$SFT_LOAD_OPTIMIZER" -eq 1 ]] && SFT_ARGS+=("--require-optimizer-state")
        [[ "$SFT_DOC_MASK" -eq 1 ]] && SFT_ARGS+=("--doc-mask")
        [[ -n "$SFT_WEIGHT_DECAY" ]] && SFT_ARGS+=("--weight-decay=${SFT_WEIGHT_DECAY}")
        [[ -n "$SFT_MUON_MOMENTUM_WARMUP_STEPS" ]] && SFT_ARGS+=("--muon-momentum-warmup-steps=${SFT_MUON_MOMENTUM_WARMUP_STEPS}")
        if (( SFT_SWA_LAST_K > 0 )); then
            SFT_ARGS+=("--swa-last-k=${SFT_SWA_LAST_K}")
            [[ -n "$SFT_SWA_START_FRAC" ]] && SFT_ARGS+=("--swa-start-frac=${SFT_SWA_START_FRAC}")
        fi
        run_train_module_nproc "$SFT_NPROC" scripts.chat_sft "${SFT_ARGS[@]}"
    fi
fi

# ---------------------------------------------------------------------------
# Stage 5: Fixed RL
# ---------------------------------------------------------------------------
FINAL_SPEC="sft:${TAG}"
if [[ "$RL_ACTIVE" -eq 1 ]]; then
    RL_ROOT="${NANOCHAT_BASE_DIR}/chatrl_checkpoints"
    RL_CKPT_DIR="${RL_ROOT}/${TAG}"
    RL_RESUME_TAG="${TAG}_resume_src"
    log "=== Stage 5: RL (math=${RL_MATH_TOKENS}, code=${RL_CODE_TOKENS}, save_every=${RL_SAVE_EVERY}, RL_NPROC=${RL_NPROC}) ==="
    read -r rl_status rl_src_tag rl_step rl_rem_math rl_rem_code <<< "$(inspect_rl_progress "$RL_ROOT" "$TAG" "$RL_MATH_TOKENS" "$RL_CODE_TOKENS")"
    if [[ "$DRY_RUN" -eq 0 && "$rl_status" == "done" ]]; then
        [[ "$rl_src_tag" != "$TAG" ]] && stage_rl_resume_source "$RL_ROOT" "$rl_src_tag" "$TAG" "$rl_step" "$rl_src_tag"
        rm -rf "${RL_ROOT}/${RL_RESUME_TAG}"
        log "RL already completed at step ${rl_step} in ${RL_CKPT_DIR}; skipping RL."
    elif [[ "$DRY_RUN" -eq 0 && "$rl_status" == "resume" ]]; then
        log "Resuming RL from ${rl_src_tag} step ${rl_step} (remaining math=${rl_rem_math}, code=${rl_rem_code})."
        stage_rl_resume_source "$RL_ROOT" "$rl_src_tag" "$RL_RESUME_TAG" "$rl_step" "$TAG"
        run_train_module_nproc "$RL_NPROC" scripts.chat_rl \
            "--source=rl" "--model-tag=${RL_RESUME_TAG}" "--model-step=${rl_step}" "--output-tag=${TAG}" \
            "--math-tokens=${rl_rem_math}" "--code-tokens=${rl_rem_code}" "--save-every=${RL_SAVE_EVERY}" "--run=${WANDB_RUN}"
        rm -rf "${RL_ROOT}/${RL_RESUME_TAG}"
    else
        run_train_module_nproc "$RL_NPROC" scripts.chat_rl \
            "--source=sft" "--model-tag=${TAG}" "--model-step=${SFT_STEPS}" "--output-tag=${TAG}" \
            "--math-tokens=${RL_MATH_TOKENS}" "--code-tokens=${RL_CODE_TOKENS}" "--save-every=${RL_SAVE_EVERY}" "--run=${WANDB_RUN}"
    fi
    FINAL_SPEC="rl:${TAG}"
else
    log "=== Stage 5: RL disabled (SKIP_RL=${SKIP_RL}, math=${RL_MATH_TOKENS}, code=${RL_CODE_TOKENS}) ==="
fi

# ---------------------------------------------------------------------------
# Stage 6: Evaluation & Submission Packaging
# ---------------------------------------------------------------------------
if [[ "$SKIP_EVAL" -eq 0 ]]; then
    log "=== Stage 6a: Evaluation (${FINAL_SPEC}) ==="
    [[ "$DRY_RUN" -eq 0 ]] && mkdir -p "$RESULTS_DIR"
    run_cmd "$PYTHON_BIN" -m scripts.evaluate \
        --model "$FINAL_SPEC" --output "${RESULTS_DIR}/eval.json" --save-outputs "${RESULTS_DIR}/outputs.jsonl"
else
    log "=== Stage 6a: Evaluation skipped (SKIP_EVAL=1) ==="
fi

if [[ "$SKIP_SUBMISSION" -eq 0 ]]; then
    log "=== Stage 6b: Submission Packaging (${FINAL_SPEC} -> ${SUBMISSION_DIR}) ==="
    [[ "$DRY_RUN" -eq 0 ]] && mkdir -p "$SUBMISSION_DIR"
    SUBMISSION_ARGS=(--model "$FINAL_SPEC" --runner runs/experiment.sh --out "$SUBMISSION_DIR")
    [[ -n "$DATA_CARD" ]] && SUBMISSION_ARGS+=(--data-card "$DATA_CARD")
    run_cmd "$PYTHON_BIN" -m scripts.make_submission "${SUBMISSION_ARGS[@]}"
else
    log "=== Stage 6b: Submission skipped (SKIP_SUBMISSION=1) ==="
fi

log "Done (FINAL_SPEC=${FINAL_SPEC})."
