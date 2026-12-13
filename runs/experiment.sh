#!/usr/bin/env bash
# Stage C locked end-to-end experiment runner for CS-433 Option A (W6-B + A1_code_bal + R3_smol1def_1callS2 + J2_bal_6M).
# Rebuilds data, tokenizer, pretraining, 2-stage SFT, fixed RL, evaluation, and submission
# within the <=98% compute cap (B = 3.0e18 FLOPs; planned 93.72% B).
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
# Environment knobs & validation
# ---------------------------------------------------------------------------
NPROC="${NPROC:-1}"
PT_NPROC="${PT_NPROC:-$NPROC}"
SFT_NPROC="${SFT_NPROC:-$NPROC}"
RL_NPROC="${RL_NPROC:-$NPROC}"
for _nproc_var in NPROC PT_NPROC SFT_NPROC RL_NPROC; do
    _nproc_val="${!_nproc_var}"
    case "$_nproc_val" in
        1|2|4|8) ;;
        *) echo "ERROR: ${_nproc_var} must be 1, 2, 4, or 8 (got '${_nproc_val}')." >&2; exit 2 ;;
    esac
done
unset _nproc_var _nproc_val

SEED="${SEED:-42}"
DATA_SEED="${DATA_SEED:-$SEED}"
DEPTH="${DEPTH:-16}"
ASPECT_RATIO="${ASPECT_RATIO:-48}"
HEAD_DIM="${HEAD_DIM:-128}"
MAX_SEQ_LEN="${MAX_SEQ_LEN:-1024}"
N_KV_HEAD="${N_KV_HEAD:-}"
MLP_TYPE="${MLP_TYPE:-swiglu}"
DEPTH_READ_GATE="${DEPTH_READ_GATE:-0}"
LAPLACIAN_HEADS="${LAPLACIAN_HEADS:-}"
ATTN_RES_BLOCKS="${ATTN_RES_BLOCKS:-8}"
WEIGHT_DECAY="${WEIGHT_DECAY:-${PT_WEIGHT_DECAY:-0.484807}}"
WINDOW_PATTERN="${WINDOW_PATTERN:-L}"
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
PT_MATRIX_LR="${PT_MATRIX_LR:-0.02}"
PT_EMBEDDING_LR="${PT_EMBEDDING_LR:-0.3}"
PT_UNEMBEDDING_LR="${PT_UNEMBEDDING_LR:-0.008}"
PT_SCALAR_LR="${PT_SCALAR_LR:-0.5}"
PT_WARMUP_STEPS="${PT_WARMUP_STEPS:-40}"
PT_MUON_MOMENTUM_WARMUP_STEPS="${PT_MUON_MOMENTUM_WARMUP_STEPS:-400}"
WARMDOWN_RATIO="${WARMDOWN_RATIO:-${PT_WARMDOWN_RATIO:-0.65}}"
FINAL_LR_FRAC="${FINAL_LR_FRAC:-${PT_FINAL_LR_FRAC:-0.05}}"
PT_BATCH="${PT_BATCH:-${PT_BATCH_SIZE:-512}}"
PT_DEVICE_BATCH="${PT_DEVICE_BATCH:-${PT_DEVICE_BATCH_SIZE:-32}}"
SFT_BATCH="${SFT_BATCH:-${SFT_BATCH_SIZE:-128}}"
SFT_DEVICE_BATCH="${SFT_DEVICE_BATCH:-${SFT_DEVICE_BATCH_SIZE:-}}"
SFT_INIT_LR_FRAC="${SFT_INIT_LR_FRAC:-0.1}"
SFT_LOAD_OPTIMIZER="${SFT_LOAD_OPTIMIZER:-0}"
SFT_WARMUP_RATIO="${SFT_WARMUP_RATIO:-0.05}"
SFT_WARMDOWN_RATIO="${SFT_WARMDOWN_RATIO:-0.5}"
SFT_FINAL_LR_FRAC="${SFT_FINAL_LR_FRAC:-0.0}"
SFT_EMBEDDING_LR="${SFT_EMBEDDING_LR:-}"
SFT_UNEMBEDDING_LR="${SFT_UNEMBEDDING_LR:-}"
SFT_MATRIX_LR="${SFT_MATRIX_LR:-}"
SFT_SAVE_EVERY="${SFT_SAVE_EVERY:--1}"
SFT_VAL_EVERY="${SFT_VAL_EVERY:--1}"
SFT_SOURCE="${SFT_SOURCE:-base}"
SFT_PARENT_TAG="${SFT_PARENT_TAG:-}"
SFT_PARENT_STEP="${SFT_PARENT_STEP:-}"
SFT_ROSTER="${SFT_ROSTER:-}"
SFT_ROSTER_SHA256="${SFT_ROSTER_SHA256:-}"
SFT_DOC_MASK="${SFT_DOC_MASK:-1}"
SFT_WEIGHT_DECAY="${SFT_WEIGHT_DECAY:-0.1}"
SFT_MUON_MOMENTUM_WARMUP_STEPS="${SFT_MUON_MOMENTUM_WARMUP_STEPS:-300}"
SFT_SWA_LAST_K="${SFT_SWA_LAST_K:-0}"
SFT_SWA_START_FRAC="${SFT_SWA_START_FRAC:-}"
SFT2_STEPS="${SFT2_STEPS:-96}"
SFT2_TAG="${SFT2_TAG:-}"
SFT2_BATCH="${SFT2_BATCH:-${SFT2_BATCH_SIZE:-}}"
SFT2_DEVICE_BATCH="${SFT2_DEVICE_BATCH:-${SFT2_DEVICE_BATCH_SIZE:-}}"
SFT2_INIT_LR_FRAC="${SFT2_INIT_LR_FRAC:-0.045}"
SFT2_LOAD_OPTIMIZER="${SFT2_LOAD_OPTIMIZER:-0}"
SFT2_WARMUP_RATIO="${SFT2_WARMUP_RATIO:-0.05}"
SFT2_WARMDOWN_RATIO="${SFT2_WARMDOWN_RATIO:-0.5}"
SFT2_FINAL_LR_FRAC="${SFT2_FINAL_LR_FRAC:-0.0}"
SFT2_EMBEDDING_LR="${SFT2_EMBEDDING_LR:-}"
SFT2_UNEMBEDDING_LR="${SFT2_UNEMBEDDING_LR:-}"
SFT2_MATRIX_LR="${SFT2_MATRIX_LR:-}"
SFT2_SAVE_EVERY="${SFT2_SAVE_EVERY:--1}"
SFT2_VAL_EVERY="${SFT2_VAL_EVERY:--1}"
SFT2_SEED="${SFT2_SEED:-}"
SFT2_ROSTER="${SFT2_ROSTER:-}"
SFT2_ROSTER_SHA256="${SFT2_ROSTER_SHA256:-}"
SFT2_DOC_MASK="${SFT2_DOC_MASK:-1}"
SFT2_WEIGHT_DECAY="${SFT2_WEIGHT_DECAY:-0.05}"
SFT2_MUON_MOMENTUM_WARMUP_STEPS="${SFT2_MUON_MOMENTUM_WARMUP_STEPS:-0}"
SFT2_SWA_LAST_K="${SFT2_SWA_LAST_K:-0}"
SFT2_SWA_START_FRAC="${SFT2_SWA_START_FRAC:-}"
RL_MATH_TOKENS="${RL_MATH_TOKENS:-3000000}"
RL_CODE_TOKENS="${RL_CODE_TOKENS:-3000000}"
RL_SAVE_EVERY="${RL_SAVE_EVERY:-10000}"
SKIP_RL="${SKIP_RL:-0}"
SFT_STEPS="${SFT_STEPS:-1280}"
PRETRAIN_SAVE_EVERY="${PRETRAIN_SAVE_EVERY:-500}"
PT_SAMPLE_EVERY="${PT_SAMPLE_EVERY:-}"
KEEP_LAST_CKPTS="${KEEP_LAST_CKPTS:-2}"
KEEP_CKPT_STEPS="${KEEP_CKPT_STEPS:-}"
PRETRAIN_RESUME_FROM_STEP="${PRETRAIN_RESUME_FROM_STEP:-auto}"
PT_MIXTURE="${PT_MIXTURE:-fineweb_pt15:0.32,final_finemath_complement:0.285,final_finemath_checked:0.075,final_codeparrot_clean:0.32}"
_DEFAULT_PT_FINAL_MIXTURE="fineweb_pt15:0.1,final_finemath_complement:0.38,final_finemath_checked:0.2,final_codeparrot_clean:0.32"
if [[ "${FINAL_MIXTURE+x}" == "x" ]]; then
    : # caller explicitly set FINAL_MIXTURE (possibly empty to disable annealing)
elif [[ "${PT_FINAL_MIXTURE+x}" == "x" ]]; then
    FINAL_MIXTURE="$PT_FINAL_MIXTURE"
else
    FINAL_MIXTURE="$_DEFAULT_PT_FINAL_MIXTURE"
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
unset _DEFAULT_PT_FINAL_MIXTURE

COMPILED_DIR="${COMPILED_DIR:-}"
_DEFAULT_SFT_MIXTURE="final_tinygsm_qwen_full:1.8201,final_smoltalk_py_qwen_1def:2.194,final_magicoder_py_qwen_purebare:2.4974,final_gsm8k:7.1345,final_mbpp:7.1209"
_DEFAULT_SFT2_MIXTURE="final_tinygsm_qwen_full:0.1043,final_gsm8k:1.2945,final_gsm8k_1_2call_clean:3.214,final_gsm8k_1call_clean:5.8976,final_smoltalk_py_b2c_bare:5.5435,final_magicoder_py_qwen_purebare:0.2688,final_mbpp:3.3333"
if [[ "${SFT_MIXTURE+x}" != "x" ]]; then
    if [[ -n "$COMPILED_DIR" ]]; then
        SFT_MIXTURE=""
    else
        SFT_MIXTURE="$_DEFAULT_SFT_MIXTURE"
    fi
fi
if [[ "${SFT2_MIXTURE+x}" != "x" ]]; then
    if [[ -n "$COMPILED_DIR" ]]; then
        SFT2_MIXTURE=""
    else
        SFT2_MIXTURE="$_DEFAULT_SFT2_MIXTURE"
    fi
fi
unset _DEFAULT_SFT_MIXTURE _DEFAULT_SFT2_MIXTURE
PT_DATA_CONFIG="${PT_DATA_CONFIG:-}"
SFT_DATA_CONFIG="${SFT_DATA_CONFIG:-}"
ALLOWLISTS_ENV="${ALLOWLISTS_ENV:-}"
DATA_CARD="${DATA_CARD-configs/data/data_card_stageC.json}"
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

PLAN_FILE="${PLAN_FILE:-configs/plans/final_w6b_stageC.json}"
TAG="${TAG:-${MODEL_TAG:-w6b_final_s${SEED}}}"
RESULTS_DIR="${RESULTS_DIR:-results/${TAG}}"
SUBMISSION_DIR="${SUBMISSION_DIR:-submission/${TAG}}"
WANDB_RUN="${WANDB_RUN:-dummy}"

export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-${HOME:-/tmp}/.cache/nanochat}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"

require_int() {
    local name="$1"
    local val="$2"
    if [[ ! "$val" =~ ^-?[0-9]+$ ]]; then
        echo "ERROR: ${name} must be an integer (got '${val}')." >&2
        exit 2
    fi
}

require_nonneg_int() {
    local name="$1"
    local val="$2"
    if [[ ! "$val" =~ ^[0-9]+$ ]]; then
        echo "ERROR: ${name} must be a non-negative integer (got '${val}')." >&2
        exit 2
    fi
}

require_pos_int() {
    local name="$1"
    local val="$2"
    if [[ ! "$val" =~ ^[1-9][0-9]*$ ]]; then
        echo "ERROR: ${name} must be a positive integer (got '${val}')." >&2
        exit 2
    fi
}

require_flag() {
    local name="$1"
    local val="$2"
    case "$val" in
        0|1) ;;
        *) echo "ERROR: ${name} must be 0 or 1 (got '${val}')." >&2; exit 2 ;;
    esac
}

require_int "SEED" "$SEED"
require_int "DATA_SEED" "$DATA_SEED"
require_pos_int "DEPTH" "$DEPTH"
require_pos_int "MAX_SEQ_LEN" "$MAX_SEQ_LEN"
require_pos_int "PT_BATCH" "$PT_BATCH"
require_pos_int "PT_DEVICE_BATCH" "$PT_DEVICE_BATCH"
require_nonneg_int "PT_WARMUP_STEPS" "$PT_WARMUP_STEPS"
require_nonneg_int "PT_MUON_MOMENTUM_WARMUP_STEPS" "$PT_MUON_MOMENTUM_WARMUP_STEPS"
require_pos_int "SFT_BATCH" "$SFT_BATCH"
require_nonneg_int "RL_MATH_TOKENS" "$RL_MATH_TOKENS"
require_nonneg_int "RL_CODE_TOKENS" "$RL_CODE_TOKENS"
require_nonneg_int "RL_SAVE_EVERY" "$RL_SAVE_EVERY"
require_pos_int "SFT_STEPS" "$SFT_STEPS"
require_int "PRETRAIN_SAVE_EVERY" "$PRETRAIN_SAVE_EVERY"
if [[ -n "$PT_SAMPLE_EVERY" ]]; then
    require_int "PT_SAMPLE_EVERY" "$PT_SAMPLE_EVERY"
fi
require_nonneg_int "KEEP_LAST_CKPTS" "$KEEP_LAST_CKPTS"
require_flag "DEPTH_READ_GATE" "$DEPTH_READ_GATE"
require_flag "SFT_LOAD_OPTIMIZER" "$SFT_LOAD_OPTIMIZER"
if [[ -n "$ASPECT_RATIO" ]]; then
    require_pos_int "ASPECT_RATIO" "$ASPECT_RATIO"
fi
if [[ -n "$HEAD_DIM" ]]; then
    require_pos_int "HEAD_DIM" "$HEAD_DIM"
    if (( HEAD_DIM % 2 != 0 )); then
        echo "ERROR: HEAD_DIM must be an even positive integer (got '${HEAD_DIM}')." >&2
        exit 2
    fi
fi
if [[ -n "$N_KV_HEAD" ]]; then
    require_pos_int "N_KV_HEAD" "$N_KV_HEAD"
fi
if [[ -n "$MLP_TYPE" ]]; then
    case "$MLP_TYPE" in
        relu2|swiglu) ;;
        *) echo "ERROR: MLP_TYPE must be relu2 or swiglu (got '${MLP_TYPE}')." >&2; exit 2 ;;
    esac
fi
if [[ -n "$LAPLACIAN_HEADS" ]]; then
    require_nonneg_int "LAPLACIAN_HEADS" "$LAPLACIAN_HEADS"
fi
if [[ -n "$ATTN_RES_BLOCKS" ]]; then
    require_nonneg_int "ATTN_RES_BLOCKS" "$ATTN_RES_BLOCKS"
fi
require_int "SFT_SAVE_EVERY" "$SFT_SAVE_EVERY"
require_int "SFT_VAL_EVERY" "$SFT_VAL_EVERY"
require_flag "SFT_DOC_MASK" "$SFT_DOC_MASK"
require_nonneg_int "SFT_SWA_LAST_K" "$SFT_SWA_LAST_K"
if [[ -n "$SFT_MUON_MOMENTUM_WARMUP_STEPS" ]]; then
    require_nonneg_int "SFT_MUON_MOMENTUM_WARMUP_STEPS" "$SFT_MUON_MOMENTUM_WARMUP_STEPS"
fi
require_nonneg_int "SFT2_STEPS" "$SFT2_STEPS"
require_flag "SFT2_LOAD_OPTIMIZER" "$SFT2_LOAD_OPTIMIZER"
require_flag "SFT2_DOC_MASK" "$SFT2_DOC_MASK"
require_nonneg_int "SFT2_SWA_LAST_K" "$SFT2_SWA_LAST_K"
if [[ -n "$SFT2_MUON_MOMENTUM_WARMUP_STEPS" ]]; then
    require_nonneg_int "SFT2_MUON_MOMENTUM_WARMUP_STEPS" "$SFT2_MUON_MOMENTUM_WARMUP_STEPS"
fi
if [[ -z "$SFT2_TAG" ]]; then
    SFT2_TAG="${TAG}_sft2"
fi
if [[ -z "$SFT2_BATCH" ]]; then
    SFT2_BATCH="$SFT_BATCH"
fi
require_pos_int "SFT2_BATCH" "$SFT2_BATCH"
if [[ -z "$SFT2_SAVE_EVERY" ]]; then
    SFT2_SAVE_EVERY="$SFT_SAVE_EVERY"
fi
require_int "SFT2_SAVE_EVERY" "$SFT2_SAVE_EVERY"
require_int "SFT2_VAL_EVERY" "$SFT2_VAL_EVERY"
if [[ -z "$SFT2_SEED" ]]; then
    SFT2_SEED="$DATA_SEED"
fi
require_int "SFT2_SEED" "$SFT2_SEED"
if [[ ( -n "$SFT2_ROSTER" && -z "$SFT2_ROSTER_SHA256" ) || ( -z "$SFT2_ROSTER" && -n "$SFT2_ROSTER_SHA256" ) ]]; then
    echo "ERROR: SFT2_ROSTER and SFT2_ROSTER_SHA256 must either both be set or both be unset." >&2
    exit 2
fi
if [[ -n "$WINDOW_PATTERN" ]]; then
    if [[ ! "$WINDOW_PATTERN" =~ ^[SLsl]+$ ]]; then
        echo "ERROR: WINDOW_PATTERN must contain only S/L characters (got '${WINDOW_PATTERN}')." >&2
        exit 2
    fi
fi
case "$PT_PACKING" in
    lossless|bos_bestfit) ;;
    *) echo "ERROR: PT_PACKING must be lossless or bos_bestfit (got '${PT_PACKING}')." >&2; exit 2 ;;
esac
case "$SFT_SOURCE" in
    base|sft) ;;
    *) echo "ERROR: SFT_SOURCE must be base or sft (got '${SFT_SOURCE}')." >&2; exit 2 ;;
esac
if [[ -n "$SFT_PARENT_STEP" ]]; then
    require_pos_int "SFT_PARENT_STEP" "$SFT_PARENT_STEP"
fi
if [[ ( -n "$SFT_ROSTER" && -z "$SFT_ROSTER_SHA256" ) || ( -z "$SFT_ROSTER" && -n "$SFT_ROSTER_SHA256" ) ]]; then
    echo "ERROR: SFT_ROSTER and SFT_ROSTER_SHA256 must either both be set or both be unset." >&2
    exit 2
fi
if [[ -n "$KEEP_CKPT_STEPS" ]]; then
    if [[ ! "$KEEP_CKPT_STEPS" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
        echo "ERROR: KEEP_CKPT_STEPS must be comma-separated non-negative integers (got '${KEEP_CKPT_STEPS}')." >&2
        exit 2
    fi
fi
require_flag "SKIP_RL" "$SKIP_RL"
require_flag "DATA_ONLY" "$DATA_ONLY"
require_flag "SKIP_PRETRAIN" "$SKIP_PRETRAIN"
require_flag "SKIP_SFT" "$SKIP_SFT"
if [[ "$DATA_ONLY" -eq 0 && "$SKIP_SFT" -eq 0 && "$SFT_SOURCE" == "sft" ]]; then
    if [[ -z "$SFT_PARENT_TAG" || "$SFT_PARENT_TAG" == "$TAG" ]]; then
        echo "ERROR: SFT_SOURCE=sft requires SFT_PARENT_TAG to be set and distinct from TAG ('${TAG}') so Stage-2 checkpoints cannot be shadowed by higher-step Stage-1 checkpoints." >&2
        exit 2
    fi
fi
if (( SFT2_STEPS > 0 )) && [[ "$DATA_ONLY" -eq 0 && "$SKIP_SFT" -eq 0 ]]; then
    if [[ -z "$SFT2_TAG" || "$SFT2_TAG" == "$TAG" ]]; then
        echo "ERROR: SFT2_STEPS>0 requires SFT2_TAG to be set and distinct from TAG ('${TAG}') so Stage-2 checkpoints cannot be shadowed by higher-step Stage-1 checkpoints." >&2
        exit 2
    fi
fi
require_flag "SKIP_EVAL" "$SKIP_EVAL"
require_flag "SKIP_SUBMISSION" "$SKIP_SUBMISSION"
require_flag "DRY_RUN" "$DRY_RUN"
require_flag "PERSIST_RAW_CACHE" "$PERSIST_RAW_CACHE"
require_flag "PERSIST_TASK_DATA_CACHE" "$PERSIST_TASK_DATA_CACHE"
if [[ -n "$PREPARE_DATA_WORKERS" ]]; then
    require_pos_int "PREPARE_DATA_WORKERS" "$PREPARE_DATA_WORKERS"
fi

if (( PT_BATCH % (PT_DEVICE_BATCH * PT_NPROC) != 0 )); then
    echo "ERROR: PT_BATCH (${PT_BATCH}) must be divisible by PT_DEVICE_BATCH * PT_NPROC (${PT_DEVICE_BATCH} * ${PT_NPROC})." >&2
    exit 2
fi

if (( SFT_BATCH % SFT_NPROC != 0 )); then
    echo "ERROR: SFT_BATCH (${SFT_BATCH}) must be divisible by SFT_NPROC (${SFT_NPROC})." >&2
    exit 2
fi
SFT_PER_RANK=$(( SFT_BATCH / SFT_NPROC ))
if [[ -z "${SFT_DEVICE_BATCH:-}" ]]; then
    if (( SFT_PER_RANK < 32 )); then
        SFT_DEVICE_BATCH="$SFT_PER_RANK"
    else
        SFT_DEVICE_BATCH=32
    fi
fi
require_pos_int "SFT_DEVICE_BATCH" "$SFT_DEVICE_BATCH"
if (( SFT_PER_RANK % SFT_DEVICE_BATCH != 0 )); then
    echo "ERROR: SFT_DEVICE_BATCH (${SFT_DEVICE_BATCH}) must divide SFT_BATCH / SFT_NPROC (${SFT_PER_RANK})." >&2
    exit 2
fi

if (( SFT2_STEPS > 0 )); then
    if (( SFT2_BATCH % SFT_NPROC != 0 )); then
        echo "ERROR: SFT2_BATCH (${SFT2_BATCH}) must be divisible by SFT_NPROC (${SFT_NPROC})." >&2
        exit 2
    fi
    SFT2_PER_RANK=$(( SFT2_BATCH / SFT_NPROC ))
    if [[ -z "$SFT2_DEVICE_BATCH" ]]; then
        if (( SFT2_PER_RANK % SFT_DEVICE_BATCH == 0 )); then
            SFT2_DEVICE_BATCH="$SFT_DEVICE_BATCH"
        elif (( SFT2_PER_RANK < 32 )); then
            SFT2_DEVICE_BATCH="$SFT2_PER_RANK"
        else
            SFT2_DEVICE_BATCH=32
        fi
    fi
    require_pos_int "SFT2_DEVICE_BATCH" "$SFT2_DEVICE_BATCH"
    if (( SFT2_PER_RANK % SFT2_DEVICE_BATCH != 0 )); then
        echo "ERROR: SFT2_DEVICE_BATCH (${SFT2_DEVICE_BATCH}) must divide SFT2_BATCH / SFT_NPROC (${SFT2_PER_RANK})." >&2
        exit 2
    fi
fi

RL_ACTIVE=0
if [[ "$SKIP_RL" -eq 0 ]] && (( RL_MATH_TOKENS > 0 || RL_CODE_TOKENS > 0 )); then
    RL_ACTIVE=1
fi

PRETRAIN_STEPS="${PRETRAIN_STEPS:-5100}"
require_pos_int "PRETRAIN_STEPS" "$PRETRAIN_STEPS"

if [[ "$PRETRAIN_RESUME_FROM_STEP" != "auto" ]]; then
    require_int "PRETRAIN_RESUME_FROM_STEP" "$PRETRAIN_RESUME_FROM_STEP"
fi

if [[ ( -n "$FINAL_MIXTURE" && -z "$FINAL_MIXTURE_START" ) || ( -z "$FINAL_MIXTURE" && -n "$FINAL_MIXTURE_START" ) ]]; then
    echo "ERROR: FINAL_MIXTURE and FINAL_MIXTURE_START must either both be set or both be unset." >&2
    exit 2
fi
if [[ -n "$ANNEAL_FINAL_LR_FRAC" && -z "$FINAL_MIXTURE" ]]; then
    echo "ERROR: ANNEAL_FINAL_LR_FRAC requires FINAL_MIXTURE and FINAL_MIXTURE_START to be set." >&2
    exit 2
fi

# Auto-detect existing Python interpreter (NEVER recreate venvs per run).
if [[ -z "${PYTHON_BIN:-}" ]]; then
    if [[ -n "${DATA_V1_PYTHON:-}" ]]; then
        PYTHON_BIN="$DATA_V1_PYTHON"
    elif [[ -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/bin/python" ]]; then
        PYTHON_BIN="${VIRTUAL_ENV}/bin/python"
    elif [[ -x ".venv/bin/python" ]]; then
        PYTHON_BIN=".venv/bin/python"
    else
        PYTHON_BIN="python3"
    fi
fi
if [[ -n "$FINAL_MIXTURE_START" ]]; then
    "$PYTHON_BIN" - "$FINAL_MIXTURE_START" <<'PY' || exit 2
import math, sys
try:
    v = float(sys.argv[1])
except ValueError:
    raise SystemExit(f"ERROR: FINAL_MIXTURE_START must be a float in (0, 1) (got {sys.argv[1]!r})")
if not math.isfinite(v) or not (0.0 < v < 1.0):
    raise SystemExit(f"ERROR: FINAL_MIXTURE_START must be a float in (0, 1) (got {sys.argv[1]!r})")
PY
fi

"$PYTHON_BIN" - \
    "$WEIGHT_DECAY" "$WARMDOWN_RATIO" "$FINAL_LR_FRAC" "$ANNEAL_FINAL_LR_FRAC" \
    "$SFT_INIT_LR_FRAC" "$SFT_WARMUP_RATIO" "$SFT_WARMDOWN_RATIO" "$SFT_FINAL_LR_FRAC" \
    "$SFT_EMBEDDING_LR" "$SFT_UNEMBEDDING_LR" "$SFT_MATRIX_LR" \
    "$SFT2_INIT_LR_FRAC" "$SFT2_WARMUP_RATIO" "$SFT2_WARMDOWN_RATIO" "$SFT2_FINAL_LR_FRAC" \
    "$SFT2_EMBEDDING_LR" "$SFT2_UNEMBEDDING_LR" "$SFT2_MATRIX_LR" \
    "$SFT_WEIGHT_DECAY" "$SFT_SWA_START_FRAC" "$SFT2_WEIGHT_DECAY" "$SFT2_SWA_START_FRAC" \
    "$PT_MATRIX_LR" "$PT_EMBEDDING_LR" "$PT_UNEMBEDDING_LR" "$PT_SCALAR_LR" <<'PY' || exit 2
import math, sys

checks = [
    ("WEIGHT_DECAY", sys.argv[1], 0.0, None, False, True),
    ("WARMDOWN_RATIO", sys.argv[2], 0.0, 1.0, False, True),
    ("FINAL_LR_FRAC", sys.argv[3], 0.0, 1.0, False, True),
    ("ANNEAL_FINAL_LR_FRAC", sys.argv[4], 0.0, 1.0, False, True),
    ("SFT_INIT_LR_FRAC", sys.argv[5], 0.0, None, True, False),
    ("SFT_WARMUP_RATIO", sys.argv[6], 0.0, 1.0, False, False),
    ("SFT_WARMDOWN_RATIO", sys.argv[7], 0.0, 1.0, False, True),
    ("SFT_FINAL_LR_FRAC", sys.argv[8], 0.0, 1.0, False, True),
    ("SFT_EMBEDDING_LR", sys.argv[9], 0.0, None, True, True),
    ("SFT_UNEMBEDDING_LR", sys.argv[10], 0.0, None, True, True),
    ("SFT_MATRIX_LR", sys.argv[11], 0.0, None, True, True),
    ("SFT2_INIT_LR_FRAC", sys.argv[12], 0.0, None, True, False),
    ("SFT2_WARMUP_RATIO", sys.argv[13], 0.0, 1.0, False, False),
    ("SFT2_WARMDOWN_RATIO", sys.argv[14], 0.0, 1.0, False, True),
    ("SFT2_FINAL_LR_FRAC", sys.argv[15], 0.0, 1.0, False, True),
    ("SFT2_EMBEDDING_LR", sys.argv[16], 0.0, None, True, True),
    ("SFT2_UNEMBEDDING_LR", sys.argv[17], 0.0, None, True, True),
    ("SFT2_MATRIX_LR", sys.argv[18], 0.0, None, True, True),
    ("SFT_WEIGHT_DECAY", sys.argv[19], 0.0, None, False, True),
    ("SFT_SWA_START_FRAC", sys.argv[20], 0.0, 1.0, False, True),
    ("SFT2_WEIGHT_DECAY", sys.argv[21], 0.0, None, False, True),
    ("SFT2_SWA_START_FRAC", sys.argv[22], 0.0, 1.0, False, True),
    ("PT_MATRIX_LR", sys.argv[23], 0.0, None, True, True),
    ("PT_EMBEDDING_LR", sys.argv[24], 0.0, None, True, True),
    ("PT_UNEMBEDDING_LR", sys.argv[25], 0.0, None, True, True),
    ("PT_SCALAR_LR", sys.argv[26], 0.0, None, True, True),
]
for name, raw, lo, hi, strict_lo, optional in checks:
    if optional and raw == "":
        continue
    try:
        v = float(raw)
    except ValueError:
        raise SystemExit(f"ERROR: {name} must be a finite float (got {raw!r})")
    if not math.isfinite(v):
        raise SystemExit(f"ERROR: {name} must be finite (got {raw!r})")
    if strict_lo and not (v > lo):
        raise SystemExit(f"ERROR: {name} must be > {lo} (got {raw!r})")
    if not strict_lo and v < lo:
        raise SystemExit(f"ERROR: {name} must be >= {lo} (got {raw!r})")
    if hi is not None and v > hi:
        raise SystemExit(f"ERROR: {name} must be <= {hi} (got {raw!r})")
PY

TORCHRUN_BIN="$(dirname "$PYTHON_BIN")/torchrun"
if [[ ! -x "$TORCHRUN_BIN" ]]; then
    TORCHRUN_BIN="torchrun"
fi

if [[ -n "$COMPILED_DIR" ]]; then
    COMPILED_DIR="${COMPILED_DIR%/}"
    PT_DATA_CONFIG="${PT_DATA_CONFIG:-${COMPILED_DIR}/final_pt.json}"
    SFT_DATA_CONFIG="${SFT_DATA_CONFIG:-${COMPILED_DIR}/final_sft.json}"
    ALLOWLISTS_ENV="${ALLOWLISTS_ENV:-${COMPILED_DIR}/allowlists.env}"
else
    PT_DATA_CONFIG="${PT_DATA_CONFIG:-configs/data/final_pt_stageC.json}"
    SFT_DATA_CONFIG="${SFT_DATA_CONFIG:-configs/data/final_sft_stageC.json}"
    ALLOWLISTS_ENV="${ALLOWLISTS_ENV:-configs/allowlists/allowlists.env}"
fi

log() {
    printf '[experiment.sh %s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*"
}

print_cmd() {
    printf '  '
    printf '%q ' "$@"
    printf '\n'
}

run_cmd() {
    print_cmd "$@"
    if [[ "$DRY_RUN" -eq 1 ]]; then
        return 0
    fi
    "$@"
}

run_train_module_nproc() {
    local stage_nproc="$1"
    local module="$2"
    shift 2
    if [[ "$stage_nproc" -gt 1 ]]; then
        run_cmd "$TORCHRUN_BIN" --standalone --nproc_per_node="$stage_nproc" -m "$module" -- "$@"
    else
        run_cmd "$PYTHON_BIN" -m "$module" "$@"
    fi
}

run_train_module() {
    run_train_module_nproc "$NPROC" "$@"
}

stage_readonly_tree() {
    local src_root="$1"
    local dst_root="$2"
    [[ -n "$src_root" && -d "$src_root" ]] || return 0
    if [[ "$DRY_RUN" -eq 1 ]]; then
        log "[DRY_RUN] leaf-symlink ${src_root} -> ${dst_root}"
        return 0
    fi
    "$PYTHON_BIN" - "$src_root" "$dst_root" <<'PY'
import os
import sys
from pathlib import Path

src = Path(sys.argv[1]).resolve()
dst = Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)
if src == dst.resolve():
    sys.exit(0)
visited = set()
for root, dirs, files in os.walk(src, followlinks=True):
    try:
        st = os.stat(root)
        key = (st.st_dev, st.st_ino)
    except OSError:
        dirs[:] = []
        continue
    if key in visited:
        dirs[:] = []
        continue
    visited.add(key)
    rel = Path(root).relative_to(src)
    target_dir = dst / rel
    target_dir.mkdir(parents=True, exist_ok=True)
    for fname in files:
        src_file = Path(root) / fname
        dst_file = target_dir / fname
        if dst_file.is_symlink() and not dst_file.exists():
            dst_file.unlink()
        if not dst_file.exists() and not dst_file.is_symlink():
            os.symlink(src_file, dst_file)
PY
}

sync_dir_to_base() {
    local src_dir="$1"
    local dst_dir="$2"
    [[ -d "$src_dir" ]] || return 0
    mkdir -p "$dst_dir"
    # Avoid preserving owner/group/mode/times (-a/-p/-t), which fail with EPERM on NFSv4 root-squashed PVCs.
    if command -v rsync >/dev/null 2>&1; then
        rsync -rl --no-perms --no-owner --no-group --no-times "${src_dir%/}/" "${dst_dir%/}/"
    else
        cp -r "${src_dir%/}/." "${dst_dir%/}/"
    fi
}

sync_source_atomic() {
    local src_dir="$1"
    local dst_dir="$2"
    if [[ ! -f "${src_dir}/manifest.json" ]]; then
        echo "ERROR: refusing to sync incomplete source (missing ${src_dir}/manifest.json)." >&2
        return 1
    fi
    mkdir -p "$(dirname "$dst_dir")"
    local _orphan
    shopt -s nullglob
    for _orphan in "${dst_dir}".syncing.* "${dst_dir}".stale.*; do
        rm -rf "$_orphan"
    done
    shopt -u nullglob
    local stage_dst="${dst_dir}.syncing.$$"
    local stale_dst="${dst_dir}.stale.$$"
    rm -rf "$stage_dst" "$stale_dst"
    if ! sync_dir_to_base "$src_dir" "$stage_dst" || [[ ! -f "${stage_dst}/manifest.json" ]]; then
        rm -rf "$stage_dst"
        echo "ERROR: failed to stage atomic sync ${src_dir} -> ${dst_dir}." >&2
        return 1
    fi
    if [[ -e "$dst_dir" || -L "$dst_dir" ]]; then
        mv "$dst_dir" "$stale_dst"
    fi
    if ! mv "$stage_dst" "$dst_dir"; then
        if [[ -e "$stale_dst" && ! -e "$dst_dir" ]]; then
            mv "$stale_dst" "$dst_dir" || true
        fi
        rm -rf "$stage_dst"
        echo "ERROR: atomic swap failed for ${dst_dir}." >&2
        return 1
    fi
    rm -rf "$stale_dst"
}

sync_new_real_files() {
    local src_root="$1"
    local dst_root="$2"
    [[ -d "$src_root" ]] || return 0
    "$PYTHON_BIN" - "$src_root" "$dst_root" <<'PY'
import os
import shutil
import sys
from pathlib import Path

src = Path(sys.argv[1])
dst = Path(sys.argv[2])
dst.mkdir(parents=True, exist_ok=True)
dst_resolved = dst.resolve()
if src.resolve() == dst_resolved:
    sys.exit(0)
pid = os.getpid()

for root, dirs, files in os.walk(src, followlinks=False):
    # Do not traverse symlinked directories
    dirs[:] = [d for d in dirs if not (Path(root) / d).is_symlink()]
    rel = Path(root).relative_to(src)
    target_dir = dst_resolved / rel
    # Write manifest.json LAST in each directory so a crash mid-sync never exposes a half-copied cache.
    ordered = sorted(files, key=lambda n: (n == "manifest.json", n))
    for fname in ordered:
        if fname.endswith(".lock") or fname.endswith(".tmp") or ".tmp." in fname or ".link." in fname:
            continue
        src_file = Path(root) / fname
        if src_file.is_symlink() or not src_file.is_file():
            continue
        target_dir.mkdir(parents=True, exist_ok=True)
        dst_file = target_dir / fname
        tmp_dst = target_dir / f".{fname}.tmp.{pid}"
        try:
            # Pure copyfile (no chmod/chown/utime) to stay 100% NFSv4-safe on root-squashed PVCs.
            shutil.copyfile(src_file, tmp_dst)
            os.replace(tmp_dst, dst_file)
        except Exception:
            try:
                tmp_dst.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        for orphan in target_dir.glob(f".{fname}.tmp.*"):
            try:
                orphan.unlink(missing_ok=True)
            except OSError:
                pass
        # Replace staged real file with symlink to persistent copy so /tmp space is reclaimed immediately.
        tmp_link = src_file.with_name(f".{fname}.link.{pid}")
        try:
            tmp_link.unlink(missing_ok=True)
            os.symlink(dst_file, tmp_link)
            os.replace(tmp_link, src_file)
        except Exception:
            try:
                tmp_link.unlink(missing_ok=True)
            except OSError:
                pass
            raise
PY
}

list_config_sources() {
    local config_path="$1"
    local kind="$2"
    "$PYTHON_BIN" - "$config_path" "$kind" <<'PY'
import json
import sys
from pathlib import Path

cfg_path = sys.argv[1]
kind = sys.argv[2]
if kind == "rl":
    from nanochat.rl import PROBLEM_SOURCES
    names = list(PROBLEM_SOURCES.keys())
else:
    cfg = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
    names = list((cfg.get(kind) or {}).keys())
for n in names:
    print(n)
PY
}

source_is_up_to_date() {
    local real_base_dir="$1"
    local kind="$2"
    local name="$3"
    local config_path="${4:-}"
    NANOCHAT_BASE_DIR="$real_base_dir" "$PYTHON_BIN" - "$kind" "$name" "$config_path" <<'PY'
import json
import os
import sys
from pathlib import Path

from nanochat.datapipe import (
    PIPELINE_VERSION,
    exclude_signature,
    read_manifest,
    source_root,
    suite_signature,
)

kind = sys.argv[1]
name = sys.argv[2]
config_path = sys.argv[3]

if kind == "rl":
    from nanochat.rl import PROBLEM_SOURCES, excluded_problems
    spec = PROBLEM_SOURCES.get(name)
    exclude_sig = exclude_signature(excluded_problems(name))
else:
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    spec = (cfg.get(kind) or {}).get(name)
    exclude_sig = None

if spec is None:
    sys.exit(1)

try:
    old = read_manifest(name, kind)
except (OSError, json.JSONDecodeError, ValueError):
    sys.exit(1)
if not isinstance(old, dict):
    sys.exit(1)
def _norm_spec(d):
    if not isinstance(d, dict):
        return d
    return {k: v for k, v in d.items() if not (k == "data_flops" and v == 0)}

def _specs_equivalent(old_spec, new_spec):
    a = _norm_spec(old_spec)
    b = _norm_spec(new_spec)
    if a == b:
        return True
    if not (isinstance(a, dict) and isinstance(b, dict)):
        return False
    a_rest = {k: v for k, v in a.items() if k != "notes"}
    b_rest = {k: v for k, v in b.items() if k != "notes"}
    if a_rest != b_rest:
        return False
    na, nb = a.get("notes"), b.get("notes")
    if not (isinstance(na, str) and isinstance(nb, str)):
        return False
    import hashlib, re
    rx = re.compile(r"\(allowlist_path=([^)]+)\)")
    ma, mb = rx.search(na), rx.search(nb)
    if not (ma and mb):
        return False
    if rx.sub("(allowlist_path=<ALLOWLIST>)", na) != rx.sub("(allowlist_path=<ALLOWLIST>)", nb):
        return False
    pa, pb = Path(ma.group(1)), Path(mb.group(1))
    try:
        if not (pa.is_file() and pb.is_file()):
            return False
        ha = hashlib.sha256(pa.read_bytes()).hexdigest()
        hb = hashlib.sha256(pb.read_bytes()).hexdigest()
        return ha == hb
    except OSError:
        return False

if not _specs_equivalent(old.get("spec"), spec):
    sys.exit(1)
if old.get("pipeline_version") != PIPELINE_VERSION:
    sys.exit(1)
decontam = old.get("decontamination") or {}
if decontam.get("suites") != suite_signature(["data/val"]):
    sys.exit(1)
if decontam.get("exclude") != exclude_sig:
    sys.exit(1)

outputs = old.get("outputs")
if not isinstance(outputs, list) or not outputs:
    sys.exit(1)
root = Path(source_root(name, kind))
for item in outputs:
    if not isinstance(item, dict) or not item.get("file"):
        sys.exit(1)
    fpath = root / item["file"]
    try:
        st = fpath.stat()
    except OSError:
        sys.exit(1)
    expected_bytes = item.get("bytes")
    if not isinstance(expected_bytes, int) or st.st_size != expected_bytes:
        sys.exit(1)

sys.exit(0)
PY
}

find_highest_valid_base_ckpt() {
    local ckpt_dir="$1"
    local expected_nproc="$2"
    local max_step="${3:-}"
    "$PYTHON_BIN" - "$ckpt_dir" "$expected_nproc" "$max_step" <<'PY'
import json
import re
import sys
from pathlib import Path

ckpt_dir = Path(sys.argv[1])
expected_nproc = int(sys.argv[2])
max_step = int(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] else None

def valid_pt_file(path: Path) -> bool:
    try:
        st = path.stat()
        if st.st_size <= 0:
            return False
        with path.open("rb") as fh:
            head = fh.read(4)
        return head.startswith(b"PK\x03\x04") or head.startswith(b"\x80")
    except OSError:
        return False

if not ckpt_dir.is_dir():
    print(-1)
    sys.exit(0)

candidates = []
for meta_path in ckpt_dir.glob("meta_*.json"):
    m = re.fullmatch(r"meta_(\d+)\.json", meta_path.name)
    if m:
        step = int(m.group(1))
        if max_step is not None and step > max_step:
            continue
        candidates.append((step, meta_path))
candidates.sort(key=lambda x: x[0], reverse=True)

for step, meta_path in candidates:
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, ValueError):
        continue
    if not isinstance(meta, dict):
        continue
    if meta.get("step") != step:
        continue
    if meta.get("world_size") != expected_nproc:
        continue
    model_path = ckpt_dir / f"model_{step:06d}.pt"
    if not valid_pt_file(model_path):
        continue
    shard_prefix = f"optim_{step:06d}_rank"
    actual_shards = {p.name for p in ckpt_dir.glob(f"{shard_prefix}*.pt")}
    expected_shards = {f"{shard_prefix}{r}.pt" for r in range(expected_nproc)}
    if actual_shards != expected_shards:
        continue
    if not all(valid_pt_file(ckpt_dir / name) for name in expected_shards):
        continue
    print(step)
    sys.exit(0)

print(-1)
PY
}

prune_base_checkpoints() {
    local ckpt_dir="$1"
    local keep_last="$2"
    local final_step="$3"
    local keep_steps="${4:-}"
    if [[ "$DRY_RUN" -eq 1 ]]; then
        log "[DRY_RUN] prune intermediate base checkpoints in ${ckpt_dir} (keep_last=${keep_last}, preserve final=${final_step}, keep_steps=${keep_steps:-none} with optimizer)"
        return 0
    fi
    "$PYTHON_BIN" - "$ckpt_dir" "$keep_last" "$final_step" "$keep_steps" <<'PY'
import re
import sys
from pathlib import Path

ckpt_dir = Path(sys.argv[1])
keep_last = int(sys.argv[2])
final_step = int(sys.argv[3])
keep_steps_raw = sys.argv[4] if len(sys.argv) > 4 else ""
if not ckpt_dir.is_dir():
    sys.exit(0)

steps = set()
for p in ckpt_dir.iterdir():
    m = re.match(r"^(?:meta|model|optim)_(\d+)(?:_rank\d+)?\.(?:json|pt)$", p.name)
    if m:
        steps.add(int(m.group(1)))

ordered = sorted(steps, reverse=True)
keep = set(ordered[:keep_last])
keep.add(final_step)
for tok in keep_steps_raw.split(","):
    tok = tok.strip()
    if tok:
        keep.add(int(tok))

for p in ckpt_dir.iterdir():
    m = re.match(r"^(?:meta|model|optim)_(\d+)(?:_rank\d+)?\.(?:json|pt)$", p.name)
    if m and int(m.group(1)) not in keep:
        try:
            p.unlink()
        except OSError:
            pass
PY
}

is_valid_sft_ckpt() {
    local ckpt_dir="$1"
    local target_step="$2"
    "$PYTHON_BIN" - "$ckpt_dir" "$target_step" <<'PY'
import json
import sys
from pathlib import Path

ckpt_dir = Path(sys.argv[1])
step = int(sys.argv[2])
meta_path = ckpt_dir / f"meta_{step:06d}.json"
model_path = ckpt_dir / f"model_{step:06d}.pt"
try:
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not isinstance(meta, dict) or meta.get("step") != step:
        sys.exit(1)
    if model_path.stat().st_size <= 0:
        sys.exit(1)
    with model_path.open("rb") as fh:
        head = fh.read(4)
    if not (head.startswith(b"PK\x03\x04") or head.startswith(b"\x80")):
        sys.exit(1)
except (OSError, json.JSONDecodeError, ValueError):
    sys.exit(1)
sys.exit(0)
PY
}

resolve_sft_mixture() {
    local sft_cfg_path="$1"
    "$PYTHON_BIN" - "$sft_cfg_path" <<'PY'
import json
import sys
from pathlib import Path

cfg = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
keys = set((cfg.get("sft") or {}).keys())
parts = []
if "final_gsm8k" in keys:
    parts.append("final_gsm8k:8")
if "final_mbpp" in keys:
    parts.append("final_mbpp:8")
if "final_tinygsm_qwen" in keys:
    parts.append("final_tinygsm_qwen:@23000")
elif "final_tinygsm_clean" in keys:
    parts.append("final_tinygsm_clean:@23000")
if "final_smoltalk_py_qwen" in keys:
    parts.append("final_smoltalk_py_qwen:@11850")
elif "final_smoltalk_py_clean" in keys:
    parts.append("final_smoltalk_py_clean:@11850")
if "final_magicoder_py_qwen" in keys:
    parts.append("final_magicoder_py_qwen:@3650")
elif "final_magicoder_py_clean" in keys:
    parts.append("final_magicoder_py_clean:@3650")
if "final_metamath_qwen" in keys:
    parts.append("final_metamath_qwen:1")
elif "final_metamath_arith" in keys:
    parts.append("final_metamath_arith:1")
if not parts:
    raise SystemExit(f"No recognized SFT mixture keys in {sys.argv[1]} (found {sorted(keys)})")
print(",".join(parts))
PY
}

inspect_rl_progress() {
    local rl_root="$1"
    local tag="$2"
    local target_math="$3"
    local target_code="$4"
    "$PYTHON_BIN" - "$rl_root" "$tag" "$target_math" "$target_code" <<'PY'
import json
import re
import sys
from pathlib import Path

rl_root = Path(sys.argv[1])
tag = sys.argv[2]
target_math = float(sys.argv[3])
target_code = float(sys.argv[4])

def valid_pt_file(path: Path) -> bool:
    try:
        if path.stat().st_size <= 0:
            return False
        with path.open("rb") as fh:
            head = fh.read(4)
        return head.startswith(b"PK\x03\x04") or head.startswith(b"\x80")
    except OSError:
        return False

best = None  # ((done_total, tag_priority, step), src_tag, step, rem_math, rem_code)
for priority, cand_tag in ((1, tag), (0, f"{tag}_resume_src")):
    ckpt_dir = rl_root / cand_tag
    if not ckpt_dir.is_dir():
        continue
    for meta_path in ckpt_dir.glob("meta_*.json"):
        m = re.fullmatch(r"meta_(\d+)\.json", meta_path.name)
        if not m:
            continue
        step = int(m.group(1))
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError, ValueError):
            continue
        if not isinstance(meta, dict):
            continue
        if not valid_pt_file(ckpt_dir / f"model_{step:06d}.pt"):
            continue
        stages = ((meta.get("compute_ledger") or {}).get("stages") or [])
        done_math = sum(float(s.get("math_tokens", 0.0)) for s in stages if isinstance(s, dict) and s.get("stage") == "rl")
        done_code = sum(float(s.get("code_tokens", 0.0)) for s in stages if isinstance(s, dict) and s.get("stage") == "rl")
        rem_math = max(0, int(round(target_math - done_math)))
        rem_code = max(0, int(round(target_code - done_code)))
        score = (done_math + done_code, priority, step)
        if best is None or score > best[0]:
            best = (score, cand_tag, step, rem_math, rem_code)

if best is None:
    print(f"fresh {tag} -1 {int(target_math)} {int(target_code)}")
    sys.exit(0)

_, best_tag, best_step, rem_math, rem_code = best
if rem_math == 0 and rem_code == 0:
    print(f"done {best_tag} {best_step} 0 0")
else:
    print(f"resume {best_tag} {best_step} {rem_math} {rem_code}")
PY
}

stage_rl_resume_source() {
    local rl_root="$1"
    local src_tag="$2"
    local dst_tag="$3"
    local step="$4"
    local main_tag="$5"
    "$PYTHON_BIN" - "$rl_root" "$src_tag" "$dst_tag" "$step" "$main_tag" <<'PY'
import shutil
import sys
from pathlib import Path

rl_root = Path(sys.argv[1])
src_dir = rl_root / sys.argv[2]
dst_dir = rl_root / sys.argv[3]
step = int(sys.argv[4])
main_dir = rl_root / sys.argv[5]

model_name = f"model_{step:06d}.pt"
meta_name = f"meta_{step:06d}.json"
if src_dir.resolve() != dst_dir.resolve():
    dst_dir.mkdir(parents=True, exist_ok=True)
    for name in (model_name, meta_name):
        tmp = dst_dir / f".{name}.tmp"
        shutil.copyfile(src_dir / name, tmp)
        tmp.replace(dst_dir / name)
    for p in dst_dir.iterdir():
        if p.name not in (model_name, meta_name):
            p.unlink(missing_ok=True)

# Clear stale lower-progress checkpoints from main_dir so resumed chat_rl (which resets step=0)
# cannot be shadowed by an earlier preempted checkpoint with a higher step number.
if main_dir.is_dir() and main_dir.resolve() != dst_dir.resolve():
    for p in main_dir.iterdir():
        if p.is_file() or p.is_symlink():
            p.unlink(missing_ok=True)
PY
}

# ---------------------------------------------------------------------------
# Stage 1: Budget pre-check (<= 98% cap on default plan)
# ---------------------------------------------------------------------------
log "=== Stage 1: Budget Pre-Check (${PLAN_FILE}) ==="
"$PYTHON_BIN" -m scripts.plan_budget --plan "$PLAN_FILE"
"$PYTHON_BIN" - "$PLAN_FILE" <<'PY'
import json
import sys
from pathlib import Path
from scripts.plan_budget import cost

plan_path = Path(sys.argv[1])
plan = json.loads(plan_path.read_text(encoding="utf-8"))
report = cost(plan)
total = float(report["total"])
budget = float(report["budget"])
ratio = total / budget
if not report.get("within"):
    raise SystemExit(f"ERROR: plan {plan_path} exceeds compute budget ({ratio:.4%})")
if plan_path.as_posix().endswith(("configs/plans/final_d12.json", "configs/plans/final_w6b_stageC.json")) and ratio > 0.9805:
    raise SystemExit(f"ERROR: default plan {plan_path} exceeds 98.05% cap ({ratio:.4%})")
print(f"Budget check PASSED: {total:.3e} / {budget:.3e} ({ratio:.4%})")
PY

# ---------------------------------------------------------------------------
# Stage 2: NFS-safe Resumable Source-by-Source Data + Tokenizer Build
# ---------------------------------------------------------------------------
log "=== Stage 2: Data & Tokenizer Build (PT=${PT_DATA_CONFIG}, SFT=${SFT_DATA_CONFIG}) ==="
REAL_BASE_DIR="$NANOCHAT_BASE_DIR"
BUILD_BASE_DIR="$REAL_BASE_DIR"
CLEANUP_STAGE_DIR=""
USING_LOCAL_STAGE=0

cleanup_stage() {
    if [[ -n "$CLEANUP_STAGE_DIR" && -d "$CLEANUP_STAGE_DIR" ]]; then
        if [[ -L "${CLEANUP_STAGE_DIR}/raw" ]]; then
            rm -f "${CLEANUP_STAGE_DIR}/raw"
        fi
        rm -rf "$CLEANUP_STAGE_DIR"
    fi
}
trap cleanup_stage EXIT

PREP_EXTRA_FLAGS=()
if [[ -n "$PREPARE_DATA_WORKERS" ]]; then
    PREP_EXTRA_FLAGS+=(--num-workers "$PREPARE_DATA_WORKERS")
fi

if [[ -n "$LOCAL_STAGE_DIR" ]]; then
    if [[ "$DRY_RUN" -eq 0 ]]; then
        mkdir -p "$LOCAL_STAGE_DIR" "$REAL_BASE_DIR"
        REAL_BASE_PHYS="$(cd "$REAL_BASE_DIR" && pwd -P)"
        LOCAL_STAGE_PHYS="$(cd "$LOCAL_STAGE_DIR" && pwd -P)"
        if [[ "$REAL_BASE_PHYS" != "$LOCAL_STAGE_PHYS" ]]; then
            BUILD_BASE_DIR="$LOCAL_STAGE_DIR"
            CLEANUP_STAGE_DIR="$BUILD_BASE_DIR"
            USING_LOCAL_STAGE=1
            # Seed tiny tokenizer/ only; data/ is built and synced source-by-source so /tmp stays bounded.
            sync_dir_to_base "${REAL_BASE_DIR}/tokenizer" "${BUILD_BASE_DIR}/tokenizer"
            if [[ "$PERSIST_RAW_CACHE" -eq 1 ]]; then
                mkdir -p "${REAL_BASE_DIR}/raw"
                stage_readonly_tree "$SHARED_RAW_DIR" "${REAL_BASE_DIR}/raw"
                REAL_RAW_PHYS="$(cd "${REAL_BASE_DIR}/raw" && pwd -P)"
                if [[ -L "${BUILD_BASE_DIR}/raw" ]]; then
                    rm -f "${BUILD_BASE_DIR}/raw"
                else
                    rm -rf "${BUILD_BASE_DIR}/raw"
                fi
                ln -sfn "$REAL_RAW_PHYS" "${BUILD_BASE_DIR}/raw"
            else
                if [[ -L "${BUILD_BASE_DIR}/raw" ]]; then
                    rm -f "${BUILD_BASE_DIR}/raw"
                fi
                stage_readonly_tree "${REAL_BASE_DIR}/raw" "${BUILD_BASE_DIR}/raw"
                stage_readonly_tree "$SHARED_RAW_DIR" "${BUILD_BASE_DIR}/raw"
            fi
            # Keep task_data/ on local stage during download (FileLock-safe on NFSv4), then persist real files.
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
elif [[ -n "$COMPILED_DIR" ]]; then
    log "WARNING: ${ALLOWLISTS_ENV} not found; assuming allowlist env vars are set or deterministic fallback applies."
fi

if [[ ! ( -f "${REAL_BASE_DIR}/tokenizer/tokenizer.pkl" && -f "${REAL_BASE_DIR}/tokenizer/token_bytes.pt" ) \
      && ! ( -f "${BUILD_BASE_DIR}/tokenizer/tokenizer.pkl" && -f "${BUILD_BASE_DIR}/tokenizer/token_bytes.pt" ) ]]; then
    if [[ "$USING_LOCAL_STAGE" -eq 1 && "$DRY_RUN" -eq 0 ]]; then
        if source_is_up_to_date "$REAL_BASE_DIR" "pretrain" "fineweb" "configs/data/baseline.json"; then
            log "[pretrain:fineweb] already built in ${REAL_BASE_DIR}/data/fineweb; staging read-only for tok_train."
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
    local kind="$1"
    local src_name="$2"
    local cfg_path="$3"
    local rel_sub="data/${src_name}"
    if [[ "$kind" != "pretrain" ]]; then
        rel_sub="data/${kind}/${src_name}"
    fi
    if [[ "$DRY_RUN" -eq 0 ]] && source_is_up_to_date "$REAL_BASE_DIR" "$kind" "$src_name" "$cfg_path"; then
        log "[${kind}:${src_name}] already built and verified in ${REAL_BASE_DIR}/${rel_sub}; skipping."
        return 0
    fi
    if [[ "$DRY_RUN" -eq 0 ]]; then
        rm -rf "${BUILD_BASE_DIR}/${rel_sub}" "${BUILD_BASE_DIR}/${rel_sub}.building" "${BUILD_BASE_DIR}/${rel_sub}.spill"
    fi
    if [[ "$kind" == "rl" ]]; then
        NANOCHAT_BASE_DIR="$BUILD_BASE_DIR" run_cmd "$PYTHON_BIN" -m scripts.prepare_data --rl --only "$src_name" "${PREP_EXTRA_FLAGS[@]+"${PREP_EXTRA_FLAGS[@]}"}"
    else
        NANOCHAT_BASE_DIR="$BUILD_BASE_DIR" run_cmd "$PYTHON_BIN" -m scripts.prepare_data --config "$cfg_path" --only "$src_name" "${PREP_EXTRA_FLAGS[@]+"${PREP_EXTRA_FLAGS[@]}"}"
    fi
    if [[ "$DRY_RUN" -eq 0 ]]; then
        if [[ "$kind" != "pretrain" && "$PERSIST_TASK_DATA_CACHE" -eq 1 ]]; then
            sync_new_real_files "${BUILD_BASE_DIR}/task_data" "${REAL_BASE_DIR}/task_data"
        fi
        sync_source_atomic "${BUILD_BASE_DIR}/${rel_sub}" "${REAL_BASE_DIR}/${rel_sub}"
        rm -rf "${BUILD_BASE_DIR}/${rel_sub}" "${BUILD_BASE_DIR}/${rel_sub}.building" "${BUILD_BASE_DIR}/${rel_sub}.spill"
        log "[${kind}:${src_name}] synced atomically to ${REAL_BASE_DIR}/${rel_sub} and freed local stage."
    fi
}

if [[ "$USING_LOCAL_STAGE" -eq 1 ]]; then
    PT_SOURCES=()
    while IFS= read -r _src; do
        [[ -n "$_src" ]] && PT_SOURCES+=("$_src")
    done < <(list_config_sources "$PT_DATA_CONFIG" "pretrain")
    if [[ "${#PT_SOURCES[@]}" -eq 0 ]]; then
        NANOCHAT_BASE_DIR="$BUILD_BASE_DIR" run_cmd "$PYTHON_BIN" -m scripts.prepare_data --config "$PT_DATA_CONFIG" "${PREP_EXTRA_FLAGS[@]+"${PREP_EXTRA_FLAGS[@]}"}"
    else
        for _src in "${PT_SOURCES[@]}"; do
            build_staged_source "pretrain" "$_src" "$PT_DATA_CONFIG"
        done
    fi

    SFT_SOURCES=()
    while IFS= read -r _src; do
        [[ -n "$_src" ]] && SFT_SOURCES+=("$_src")
    done < <(list_config_sources "$SFT_DATA_CONFIG" "sft")
    if [[ "${#SFT_SOURCES[@]}" -eq 0 ]]; then
        NANOCHAT_BASE_DIR="$BUILD_BASE_DIR" run_cmd "$PYTHON_BIN" -m scripts.prepare_data --config "$SFT_DATA_CONFIG" "${PREP_EXTRA_FLAGS[@]+"${PREP_EXTRA_FLAGS[@]}"}"
    else
        for _src in "${SFT_SOURCES[@]}"; do
            build_staged_source "sft" "$_src" "$SFT_DATA_CONFIG"
        done
    fi

    if [[ "$RL_ACTIVE" -eq 1 ]]; then
        RL_SOURCES=()
        while IFS= read -r _src; do
            [[ -n "$_src" ]] && RL_SOURCES+=("$_src")
        done < <(list_config_sources "" "rl")
        for _src in "${RL_SOURCES[@]}"; do
            build_staged_source "rl" "$_src" ""
        done
    fi
else
    NANOCHAT_BASE_DIR="$BUILD_BASE_DIR" run_cmd "$PYTHON_BIN" -m scripts.prepare_data --config "$PT_DATA_CONFIG" "${PREP_EXTRA_FLAGS[@]+"${PREP_EXTRA_FLAGS[@]}"}"

    SFT_PREP_FLAGS=(--config "$SFT_DATA_CONFIG")
    if [[ "$RL_ACTIVE" -eq 1 ]]; then
        SFT_PREP_FLAGS+=(--rl)
    fi
    NANOCHAT_BASE_DIR="$BUILD_BASE_DIR" run_cmd "$PYTHON_BIN" -m scripts.prepare_data "${SFT_PREP_FLAGS[@]}" "${PREP_EXTRA_FLAGS[@]+"${PREP_EXTRA_FLAGS[@]}"}"
fi

export NANOCHAT_BASE_DIR="$REAL_BASE_DIR"

if [[ "$DATA_ONLY" -eq 1 ]]; then
    log "DATA_ONLY=1 requested; exiting after data & tokenizer build."
    exit 0
fi

# ---------------------------------------------------------------------------
# Stage 3: Pretraining (with downward checkpoint validation & pruning)
# ---------------------------------------------------------------------------
BASE_CKPT_DIR="${NANOCHAT_BASE_DIR}/base_checkpoints/${TAG}"
if [[ "$SKIP_PRETRAIN" -eq 1 ]]; then
    log "=== Stage 3: Pretraining skipped (SKIP_PRETRAIN=1) ==="
else
    log "=== Stage 3: Pretraining (TAG=${TAG}, steps=${PRETRAIN_STEPS}, PT_NPROC=${PT_NPROC}) ==="
    RESOLVED_RESUME_STEP=-1
    if [[ "$PRETRAIN_RESUME_FROM_STEP" == "auto" ]]; then
        RESOLVED_RESUME_STEP="$(find_highest_valid_base_ckpt "$BASE_CKPT_DIR" "$PT_NPROC" "$PRETRAIN_STEPS")"
    else
        RESOLVED_RESUME_STEP="$PRETRAIN_RESUME_FROM_STEP"
    fi

    if [[ "$RESOLVED_RESUME_STEP" -eq "$PRETRAIN_STEPS" ]]; then
        log "Valid terminal base checkpoint at step ${PRETRAIN_STEPS} found in ${BASE_CKPT_DIR}; skipping pretraining."
    else
        PT_ARGS=(
            "--depth=${DEPTH}"
            "--max-seq-len=${MAX_SEQ_LEN}"
            "--model-tag=${TAG}"
            "--mixture=${PT_MIXTURE}"
            "--num-iterations=${PRETRAIN_STEPS}"
            "--batch-size=${PT_BATCH}"
            "--device-batch-size=${PT_DEVICE_BATCH}"
            "--seed=${SEED}"
            "--data-seed=${DATA_SEED}"
            "--save-every=${PRETRAIN_SAVE_EVERY}"
            "--run=${WANDB_RUN}"
        )
        if [[ "$PT_PACKING" == "lossless" ]]; then
            PT_ARGS+=("--lossless-packing")
        fi
        if [[ -n "$ASPECT_RATIO" ]]; then
            PT_ARGS+=("--aspect-ratio=${ASPECT_RATIO}")
        fi
        if [[ -n "$HEAD_DIM" ]]; then
            PT_ARGS+=("--head-dim=${HEAD_DIM}")
        fi
        if [[ -n "$N_KV_HEAD" ]]; then
            PT_ARGS+=("--n-kv-head=${N_KV_HEAD}")
        fi
        if [[ -n "$MLP_TYPE" ]]; then
            PT_ARGS+=("--mlp-type=${MLP_TYPE}")
        fi
        if [[ "$DEPTH_READ_GATE" -eq 1 ]]; then
            PT_ARGS+=("--mid-depth-read")
        fi
        if [[ -n "$LAPLACIAN_HEADS" ]]; then
            PT_ARGS+=("--laplacian-heads=${LAPLACIAN_HEADS}")
        fi
        if [[ -n "$ATTN_RES_BLOCKS" ]]; then
            PT_ARGS+=("--attn-res-blocks=${ATTN_RES_BLOCKS}")
        fi
        if [[ -n "$WEIGHT_DECAY" ]]; then
            PT_ARGS+=("--weight-decay=${WEIGHT_DECAY}")
        fi
        if [[ -n "$PT_MATRIX_LR" ]]; then
            PT_ARGS+=("--matrix-lr=${PT_MATRIX_LR}")
        fi
        if [[ -n "$PT_EMBEDDING_LR" ]]; then
            PT_ARGS+=("--embedding-lr=${PT_EMBEDDING_LR}")
        fi
        if [[ -n "$PT_UNEMBEDDING_LR" ]]; then
            PT_ARGS+=("--unembedding-lr=${PT_UNEMBEDDING_LR}")
        fi
        if [[ -n "$PT_SCALAR_LR" ]]; then
            PT_ARGS+=("--scalar-lr=${PT_SCALAR_LR}")
        fi
        if [[ -n "$PT_WARMUP_STEPS" ]]; then
            PT_ARGS+=("--warmup-steps=${PT_WARMUP_STEPS}")
        fi
        if [[ -n "$PT_MUON_MOMENTUM_WARMUP_STEPS" ]]; then
            PT_ARGS+=("--muon-momentum-warmup-steps=${PT_MUON_MOMENTUM_WARMUP_STEPS}")
        fi
        if [[ -n "$WINDOW_PATTERN" ]]; then
            PT_ARGS+=("--window-pattern=${WINDOW_PATTERN}")
        fi
        if [[ -n "$WARMDOWN_RATIO" ]]; then
            PT_ARGS+=("--warmdown-ratio=${WARMDOWN_RATIO}")
        fi
        if [[ -n "$FINAL_LR_FRAC" ]]; then
            PT_ARGS+=("--final-lr-frac=${FINAL_LR_FRAC}")
        fi
        if [[ -n "$FINAL_MIXTURE" ]]; then
            PT_ARGS+=("--final-mixture=${FINAL_MIXTURE}")
        fi
        if [[ -n "$FINAL_MIXTURE_START" ]]; then
            PT_ARGS+=("--final-mixture-start=${FINAL_MIXTURE_START}")
        fi
        if [[ -n "$ANNEAL_FINAL_LR_FRAC" ]]; then
            PT_ARGS+=("--anneal-final-lr-frac=${ANNEAL_FINAL_LR_FRAC}")
        fi
        if [[ -n "$PT_SAMPLE_EVERY" ]]; then
            PT_ARGS+=("--sample-every=${PT_SAMPLE_EVERY}")
        fi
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
    log "=== Stage 4: SFT (source=${SFT_SOURCE}, parent=${SFT_MODEL_TAG}, TAG=${TAG}, steps=${SFT_STEPS}, batch=${SFT_BATCH}, device_batch=${SFT_DEVICE_BATCH}, SFT_NPROC=${SFT_NPROC}, init_lr_frac=${SFT_INIT_LR_FRAC}, load_opt=${SFT_LOAD_OPTIMIZER}) ==="
    if [[ "$DRY_RUN" -eq 0 ]] && is_valid_sft_ckpt "$SFT_CKPT_DIR" "$SFT_STEPS"; then
        log "Valid terminal SFT checkpoint at step ${SFT_STEPS} found in ${SFT_CKPT_DIR}; skipping SFT."
    else
        if [[ -n "$SFT_MIXTURE" ]]; then
            RESOLVED_SFT_MIXTURE="$SFT_MIXTURE"
        else
            RESOLVED_SFT_MIXTURE="$(resolve_sft_mixture "$SFT_DATA_CONFIG")"
        fi
        log "Resolved SFT mixture: ${RESOLVED_SFT_MIXTURE}"
        SFT_ARGS=(
            "--source=${SFT_SOURCE}"
            "--model-tag=${SFT_MODEL_TAG}"
            "--output-tag=${TAG}"
            "--mixture=${RESOLVED_SFT_MIXTURE}"
            "--data-seed=${DATA_SEED}"
            "--batch-size=${SFT_BATCH}"
            "--device-batch-size=${SFT_DEVICE_BATCH}"
            "--num-iterations=${SFT_STEPS}"
            "--require-exact-steps"
            "--load-optimizer=${SFT_LOAD_OPTIMIZER}"
            "--init-lr-frac=${SFT_INIT_LR_FRAC}"
            "--warmup-ratio=${SFT_WARMUP_RATIO}"
            "--val-every=${SFT_VAL_EVERY}"
            "--save-every=${SFT_SAVE_EVERY}"
            "--run=${WANDB_RUN}"
        )
        if [[ -n "$SFT_EMBEDDING_LR" ]]; then
            SFT_ARGS+=("--embedding-lr=${SFT_EMBEDDING_LR}")
        fi
        if [[ -n "$SFT_UNEMBEDDING_LR" ]]; then
            SFT_ARGS+=("--unembedding-lr=${SFT_UNEMBEDDING_LR}")
        fi
        if [[ -n "$SFT_MATRIX_LR" ]]; then
            SFT_ARGS+=("--matrix-lr=${SFT_MATRIX_LR}")
        fi
        if [[ -n "$SFT_WARMDOWN_RATIO" ]]; then
            SFT_ARGS+=("--warmdown-ratio=${SFT_WARMDOWN_RATIO}")
        fi
        if [[ -n "$SFT_FINAL_LR_FRAC" ]]; then
            SFT_ARGS+=("--final-lr-frac=${SFT_FINAL_LR_FRAC}")
        fi
        if [[ "$SFT_SOURCE" == "base" ]]; then
            SFT_ARGS+=("--model-step=${SFT_PARENT_STEP:-$PRETRAIN_STEPS}")
        elif [[ -n "$SFT_PARENT_STEP" ]]; then
            SFT_ARGS+=("--model-step=${SFT_PARENT_STEP}")
        fi
        if [[ "$SFT_LOAD_OPTIMIZER" -eq 1 ]]; then
            SFT_ARGS+=("--require-optimizer-state")
        fi
        if [[ -n "$SFT_ROSTER" ]]; then
            SFT_ARGS+=("--sft-roster=${SFT_ROSTER}" "--sft-roster-sha256=${SFT_ROSTER_SHA256}")
        fi
        if [[ "$SFT_DOC_MASK" -eq 1 ]]; then
            SFT_ARGS+=("--doc-mask")
        fi
        if [[ -n "$SFT_WEIGHT_DECAY" ]]; then
            SFT_ARGS+=("--weight-decay=${SFT_WEIGHT_DECAY}")
        fi
        if [[ -n "$SFT_MUON_MOMENTUM_WARMUP_STEPS" ]]; then
            SFT_ARGS+=("--muon-momentum-warmup-steps=${SFT_MUON_MOMENTUM_WARMUP_STEPS}")
        fi
        if (( SFT_SWA_LAST_K > 0 )); then
            SFT_ARGS+=("--swa-last-k=${SFT_SWA_LAST_K}")
            if [[ -n "$SFT_SWA_START_FRAC" ]]; then
                SFT_ARGS+=("--swa-start-frac=${SFT_SWA_START_FRAC}")
            fi
        fi
        run_train_module_nproc "$SFT_NPROC" scripts.chat_sft "${SFT_ARGS[@]}"
    fi
fi

# ---------------------------------------------------------------------------
# Stage 4b: Optional Stage-2 SFT (2-stage SFT when SFT2_STEPS > 0)
# ---------------------------------------------------------------------------
SFT_FINAL_TAG="$TAG"
SFT_FINAL_STEP="$SFT_STEPS"
if (( SFT2_STEPS > 0 )); then
    SFT_FINAL_TAG="$SFT2_TAG"
    SFT_FINAL_STEP="$SFT2_STEPS"
    SFT2_CKPT_DIR="${NANOCHAT_BASE_DIR}/chatsft_checkpoints/${SFT2_TAG}"
    if [[ "$SKIP_SFT" -eq 1 ]]; then
        log "=== Stage 4b: Stage-2 SFT skipped (SKIP_SFT=1) ==="
    else
        log "=== Stage 4b: Stage-2 SFT (parent=sft:${TAG}:${SFT_STEPS}, output=${SFT2_TAG}, steps=${SFT2_STEPS}, batch=${SFT2_BATCH}, device_batch=${SFT2_DEVICE_BATCH}, SFT_NPROC=${SFT_NPROC}, init_lr_frac=${SFT2_INIT_LR_FRAC}, load_opt=${SFT2_LOAD_OPTIMIZER}) ==="
        if [[ "$DRY_RUN" -eq 0 ]] && is_valid_sft_ckpt "$SFT2_CKPT_DIR" "$SFT2_STEPS"; then
            log "Valid terminal Stage-2 SFT checkpoint at step ${SFT2_STEPS} found in ${SFT2_CKPT_DIR}; skipping Stage-2 SFT."
        else
            if [[ -n "$SFT2_MIXTURE" ]]; then
                RESOLVED_SFT2_MIXTURE="$SFT2_MIXTURE"
            elif [[ -n "${RESOLVED_SFT_MIXTURE:-}" ]]; then
                RESOLVED_SFT2_MIXTURE="$RESOLVED_SFT_MIXTURE"
            elif [[ -n "$SFT_MIXTURE" ]]; then
                RESOLVED_SFT2_MIXTURE="$SFT_MIXTURE"
            else
                RESOLVED_SFT2_MIXTURE="$(resolve_sft_mixture "$SFT_DATA_CONFIG")"
            fi
            log "Resolved Stage-2 SFT mixture: ${RESOLVED_SFT2_MIXTURE}"
            SFT2_ARGS=(
                "--source=sft"
                "--model-tag=${TAG}"
                "--model-step=${SFT_STEPS}"
                "--output-tag=${SFT2_TAG}"
                "--mixture=${RESOLVED_SFT2_MIXTURE}"
                "--data-seed=${SFT2_SEED}"
                "--batch-size=${SFT2_BATCH}"
                "--device-batch-size=${SFT2_DEVICE_BATCH}"
                "--num-iterations=${SFT2_STEPS}"
                "--require-exact-steps"
                "--load-optimizer=${SFT2_LOAD_OPTIMIZER}"
                "--init-lr-frac=${SFT2_INIT_LR_FRAC}"
                "--warmup-ratio=${SFT2_WARMUP_RATIO}"
                "--val-every=${SFT2_VAL_EVERY}"
                "--save-every=${SFT2_SAVE_EVERY}"
                "--run=${WANDB_RUN}"
            )
            if [[ -n "$SFT2_EMBEDDING_LR" ]]; then
                SFT2_ARGS+=("--embedding-lr=${SFT2_EMBEDDING_LR}")
            fi
            if [[ -n "$SFT2_UNEMBEDDING_LR" ]]; then
                SFT2_ARGS+=("--unembedding-lr=${SFT2_UNEMBEDDING_LR}")
            fi
            if [[ -n "$SFT2_MATRIX_LR" ]]; then
                SFT2_ARGS+=("--matrix-lr=${SFT2_MATRIX_LR}")
            fi
            if [[ -n "$SFT2_WARMDOWN_RATIO" ]]; then
                SFT2_ARGS+=("--warmdown-ratio=${SFT2_WARMDOWN_RATIO}")
            fi
            if [[ -n "$SFT2_FINAL_LR_FRAC" ]]; then
                SFT2_ARGS+=("--final-lr-frac=${SFT2_FINAL_LR_FRAC}")
            fi
            if [[ "$SFT2_LOAD_OPTIMIZER" -eq 1 ]]; then
                SFT2_ARGS+=("--require-optimizer-state")
            fi
            if [[ -n "$SFT2_ROSTER" ]]; then
                SFT2_ARGS+=("--sft-roster=${SFT2_ROSTER}" "--sft-roster-sha256=${SFT2_ROSTER_SHA256}")
            fi
            if [[ "$SFT2_DOC_MASK" -eq 1 ]]; then
                SFT2_ARGS+=("--doc-mask")
            fi
            if [[ -n "$SFT2_WEIGHT_DECAY" ]]; then
                SFT2_ARGS+=("--weight-decay=${SFT2_WEIGHT_DECAY}")
            fi
            if [[ -n "$SFT2_MUON_MOMENTUM_WARMUP_STEPS" ]]; then
                SFT2_ARGS+=("--muon-momentum-warmup-steps=${SFT2_MUON_MOMENTUM_WARMUP_STEPS}")
            fi
            if (( SFT2_SWA_LAST_K > 0 )); then
                SFT2_ARGS+=("--swa-last-k=${SFT2_SWA_LAST_K}")
                if [[ -n "$SFT2_SWA_START_FRAC" ]]; then
                    SFT2_ARGS+=("--swa-start-frac=${SFT2_SWA_START_FRAC}")
                fi
            fi
            run_train_module_nproc "$SFT_NPROC" scripts.chat_sft "${SFT2_ARGS[@]}"
        fi
    fi
fi

# ---------------------------------------------------------------------------
# Stage 5: Optional RL
# ---------------------------------------------------------------------------
FINAL_SPEC="sft:${SFT_FINAL_TAG}"
if [[ "$RL_ACTIVE" -eq 1 ]]; then
    RL_ROOT="${NANOCHAT_BASE_DIR}/chatrl_checkpoints"
    RL_CKPT_DIR="${RL_ROOT}/${TAG}"
    RL_RESUME_TAG="${TAG}_resume_src"
    log "=== Stage 5: RL (math=${RL_MATH_TOKENS}, code=${RL_CODE_TOKENS}, save_every=${RL_SAVE_EVERY}, RL_NPROC=${RL_NPROC}) ==="
    read -r rl_status rl_src_tag rl_step rl_rem_math rl_rem_code <<< "$(inspect_rl_progress "$RL_ROOT" "$TAG" "$RL_MATH_TOKENS" "$RL_CODE_TOKENS")"
    if [[ "$DRY_RUN" -eq 0 && "$rl_status" == "done" ]]; then
        if [[ "$rl_src_tag" != "$TAG" ]]; then
            stage_rl_resume_source "$RL_ROOT" "$rl_src_tag" "$TAG" "$rl_step" "$rl_src_tag"
        fi
        rm -rf "${RL_ROOT}/${RL_RESUME_TAG}"
        log "RL already completed at step ${rl_step} in ${RL_CKPT_DIR}; skipping RL."
    elif [[ "$DRY_RUN" -eq 0 && "$rl_status" == "resume" ]]; then
        log "Resuming RL from ${rl_src_tag} step ${rl_step} (remaining math=${rl_rem_math}, code=${rl_rem_code})."
        stage_rl_resume_source "$RL_ROOT" "$rl_src_tag" "$RL_RESUME_TAG" "$rl_step" "$TAG"
        run_train_module_nproc "$RL_NPROC" scripts.chat_rl \
            "--source=rl" \
            "--model-tag=${RL_RESUME_TAG}" \
            "--model-step=${rl_step}" \
            "--output-tag=${TAG}" \
            "--math-tokens=${rl_rem_math}" \
            "--code-tokens=${rl_rem_code}" \
            "--save-every=${RL_SAVE_EVERY}" \
            "--run=${WANDB_RUN}"
        rm -rf "${RL_ROOT}/${RL_RESUME_TAG}"
    else
        run_train_module_nproc "$RL_NPROC" scripts.chat_rl \
            "--source=sft" \
            "--model-tag=${SFT_FINAL_TAG}" \
            "--model-step=${SFT_FINAL_STEP}" \
            "--output-tag=${TAG}" \
            "--math-tokens=${RL_MATH_TOKENS}" \
            "--code-tokens=${RL_CODE_TOKENS}" \
            "--save-every=${RL_SAVE_EVERY}" \
            "--run=${WANDB_RUN}"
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
    if [[ "$DRY_RUN" -eq 0 ]]; then
        mkdir -p "$RESULTS_DIR"
    fi
    run_cmd "$PYTHON_BIN" -m scripts.evaluate \
        --model "$FINAL_SPEC" \
        --output "${RESULTS_DIR}/eval.json" \
        --save-outputs "${RESULTS_DIR}/outputs.jsonl"
else
    log "=== Stage 6a: Evaluation skipped (SKIP_EVAL=1) ==="
fi

if [[ "$SKIP_SUBMISSION" -eq 0 ]]; then
    log "=== Stage 6b: Submission Packaging (${FINAL_SPEC} -> ${SUBMISSION_DIR}) ==="
    if [[ "$DRY_RUN" -eq 0 ]]; then
        mkdir -p "$SUBMISSION_DIR"
    fi
    SUBMISSION_ARGS=(
        --model "$FINAL_SPEC"
        --runner runs/experiment.sh
        --out "$SUBMISSION_DIR"
    )
    if [[ -n "$DATA_CARD" ]]; then
        SUBMISSION_ARGS+=(--data-card "$DATA_CARD")
    fi
    run_cmd "$PYTHON_BIN" -m scripts.make_submission "${SUBMISSION_ARGS[@]}"
else
    log "=== Stage 6b: Submission skipped (SKIP_SUBMISSION=1) ==="
fi

log "Done (FINAL_SPEC=${FINAL_SPEC})."
