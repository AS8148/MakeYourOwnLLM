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
    if [[ -n "${VIRTUAL_ENV:-}" && -x "${VIRTUAL_ENV}/bin/python" ]]; then
        PYTHON_BIN="${VIRTUAL_ENV}/bin/python"
    elif [[ -x ".venv/bin/python" ]]; then
        PYTHON_BIN=".venv/bin/python"
    else
        PYTHON_BIN="python3"
    fi
fi
if [[ -n "$FINAL_MIXTURE_START" ]]; then
    "$PYTHON_BIN" -m scripts.runner_utils validate-final-mixture-start -- "$FINAL_MIXTURE_START" || exit 2
fi

"$PYTHON_BIN" -m scripts.runner_utils validate-floats -- \
    "$WEIGHT_DECAY" "$WARMDOWN_RATIO" "$FINAL_LR_FRAC" "$ANNEAL_FINAL_LR_FRAC" \
    "$SFT_INIT_LR_FRAC" "$SFT_WARMUP_RATIO" "$SFT_WARMDOWN_RATIO" "$SFT_FINAL_LR_FRAC" \
    "$SFT_EMBEDDING_LR" "$SFT_UNEMBEDDING_LR" "$SFT_MATRIX_LR" \
    "$SFT2_INIT_LR_FRAC" "$SFT2_WARMUP_RATIO" "$SFT2_WARMDOWN_RATIO" "$SFT2_FINAL_LR_FRAC" \
    "$SFT2_EMBEDDING_LR" "$SFT2_UNEMBEDDING_LR" "$SFT2_MATRIX_LR" \
    "$SFT_WEIGHT_DECAY" "$SFT_SWA_START_FRAC" "$SFT2_WEIGHT_DECAY" "$SFT2_SWA_START_FRAC" \
    "$PT_MATRIX_LR" "$PT_EMBEDDING_LR" "$PT_UNEMBEDDING_LR" "$PT_SCALAR_LR" || exit 2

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
    "$PYTHON_BIN" -m scripts.runner_utils stage-readonly-tree -- "$src_root" "$dst_root"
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
    "$PYTHON_BIN" -m scripts.runner_utils sync-new-real-files -- "$src_root" "$dst_root"
}

list_config_sources() {
    local config_path="$1"
    local kind="$2"
    "$PYTHON_BIN" -m scripts.runner_utils list-config-sources -- "$config_path" "$kind"
}

source_is_up_to_date() {
    local real_base_dir="$1"
    local kind="$2"
    local name="$3"
    local config_path="${4:-}"
    NANOCHAT_BASE_DIR="$real_base_dir" "$PYTHON_BIN" -m scripts.runner_utils source-is-up-to-date -- "$kind" "$name" "$config_path"
}

find_highest_valid_base_ckpt() {
    local ckpt_dir="$1"
    local expected_nproc="$2"
    local max_step="${3:-}"
    "$PYTHON_BIN" -m scripts.runner_utils find-highest-valid-base-ckpt -- "$ckpt_dir" "$expected_nproc" "$max_step"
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
    "$PYTHON_BIN" -m scripts.runner_utils prune-base-checkpoints -- "$ckpt_dir" "$keep_last" "$final_step" "$keep_steps"
}

is_valid_sft_ckpt() {
    local ckpt_dir="$1"
    local target_step="$2"
    "$PYTHON_BIN" -m scripts.runner_utils is-valid-sft-ckpt -- "$ckpt_dir" "$target_step"
}

resolve_sft_mixture() {
    local sft_cfg_path="$1"
    "$PYTHON_BIN" -m scripts.runner_utils resolve-sft-mixture -- "$sft_cfg_path"
}

inspect_rl_progress() {
    local rl_root="$1"
    local tag="$2"
    local target_math="$3"
    local target_code="$4"
    "$PYTHON_BIN" -m scripts.runner_utils inspect-rl-progress -- "$rl_root" "$tag" "$target_math" "$target_code"
}

stage_rl_resume_source() {
    local rl_root="$1"
    local src_tag="$2"
    local dst_tag="$3"
    local step="$4"
    local main_tag="$5"
    "$PYTHON_BIN" -m scripts.runner_utils stage-rl-resume-source -- "$rl_root" "$src_tag" "$dst_tag" "$step" "$main_tag"
}

# ---------------------------------------------------------------------------
# Stage 1: Budget pre-check (<= 98% cap on default plan)
# ---------------------------------------------------------------------------
log "=== Stage 1: Budget Pre-Check (${PLAN_FILE}) ==="
"$PYTHON_BIN" -m scripts.plan_budget --plan "$PLAN_FILE"
"$PYTHON_BIN" -m scripts.runner_utils check-budget -- "$PLAN_FILE"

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
# Stage 4 / Stage 4b: Unified SFT launcher (Stage-1 and optional Stage-2 SFT)
# ---------------------------------------------------------------------------
run_sft_stage() {
    local stage_label="$1"
    local banner="$2"
    local source_kind="$3"
    local parent_tag="$4"
    local parent_step="$5"
    local output_tag="$6"
    local resolved_mixture="$7"
    local data_seed="$8"
    local batch_size="$9"
    local device_batch="${10}"
    local steps="${11}"
    local load_opt="${12}"
    local init_lr_frac="${13}"
    local warmup_ratio="${14}"
    local warmdown_ratio="${15}"
    local final_lr_frac="${16}"
    local embedding_lr="${17}"
    local unembedding_lr="${18}"
    local matrix_lr="${19}"
    local val_every="${20}"
    local save_every="${21}"
    local roster="${22}"
    local roster_sha256="${23}"
    local doc_mask="${24}"
    local weight_decay="${25}"
    local muon_warmup="${26}"
    local swa_last_k="${27}"
    local swa_start_frac="${28}"

    local ckpt_dir="${NANOCHAT_BASE_DIR}/chatsft_checkpoints/${output_tag}"
    log "$banner"
    if [[ "$DRY_RUN" -eq 0 ]] && is_valid_sft_ckpt "$ckpt_dir" "$steps"; then
        log "Valid terminal ${stage_label} checkpoint at step ${steps} found in ${ckpt_dir}; skipping ${stage_label}."
        return 0
    fi
    log "Resolved ${stage_label} mixture: ${resolved_mixture}"
    local sft_args=(
        "--source=${source_kind}"
        "--model-tag=${parent_tag}"
    )
    if [[ "$source_kind" == "sft" && "$stage_label" == "Stage-2 SFT" ]]; then
        sft_args+=("--model-step=${parent_step}")
    fi
    sft_args+=(
        "--output-tag=${output_tag}"
        "--mixture=${resolved_mixture}"
        "--data-seed=${data_seed}"
        "--batch-size=${batch_size}"
        "--device-batch-size=${device_batch}"
        "--num-iterations=${steps}"
        "--require-exact-steps"
        "--load-optimizer=${load_opt}"
        "--init-lr-frac=${init_lr_frac}"
        "--warmup-ratio=${warmup_ratio}"
        "--val-every=${val_every}"
        "--save-every=${save_every}"
        "--run=${WANDB_RUN}"
    )
    if [[ -n "$embedding_lr" ]]; then
        sft_args+=("--embedding-lr=${embedding_lr}")
    fi
    if [[ -n "$unembedding_lr" ]]; then
        sft_args+=("--unembedding-lr=${unembedding_lr}")
    fi
    if [[ -n "$matrix_lr" ]]; then
        sft_args+=("--matrix-lr=${matrix_lr}")
    fi
    if [[ -n "$warmdown_ratio" ]]; then
        sft_args+=("--warmdown-ratio=${warmdown_ratio}")
    fi
    if [[ -n "$final_lr_frac" ]]; then
        sft_args+=("--final-lr-frac=${final_lr_frac}")
    fi
    if [[ "$stage_label" == "SFT" ]]; then
        if [[ "$source_kind" == "base" ]]; then
            sft_args+=("--model-step=${parent_step}")
        elif [[ -n "$parent_step" ]]; then
            sft_args+=("--model-step=${parent_step}")
        fi
    fi
    if [[ "$load_opt" -eq 1 ]]; then
        sft_args+=("--require-optimizer-state")
    fi
    if [[ -n "$roster" ]]; then
        sft_args+=("--sft-roster=${roster}" "--sft-roster-sha256=${roster_sha256}")
    fi
    if [[ "$doc_mask" -eq 1 ]]; then
        sft_args+=("--doc-mask")
    fi
    if [[ -n "$weight_decay" ]]; then
        sft_args+=("--weight-decay=${weight_decay}")
    fi
    if [[ -n "$muon_warmup" ]]; then
        sft_args+=("--muon-momentum-warmup-steps=${muon_warmup}")
    fi
    if (( swa_last_k > 0 )); then
        sft_args+=("--swa-last-k=${swa_last_k}")
        if [[ -n "$swa_start_frac" ]]; then
            sft_args+=("--swa-start-frac=${swa_start_frac}")
        fi
    fi
    run_train_module_nproc "$SFT_NPROC" scripts.chat_sft "${sft_args[@]}"
}

SFT_CKPT_DIR="${NANOCHAT_BASE_DIR}/chatsft_checkpoints/${TAG}"
if [[ "$SKIP_SFT" -eq 1 ]]; then
    log "=== Stage 4: SFT skipped (SKIP_SFT=1) ==="
else
    SFT_MODEL_TAG="${SFT_PARENT_TAG:-$TAG}"
    if [[ "$SFT_SOURCE" == "base" ]]; then
        SFT_RESOLVED_PARENT_STEP="${SFT_PARENT_STEP:-$PRETRAIN_STEPS}"
    else
        SFT_RESOLVED_PARENT_STEP="${SFT_PARENT_STEP}"
    fi
    if [[ "$DRY_RUN" -eq 0 ]] && is_valid_sft_ckpt "$SFT_CKPT_DIR" "$SFT_STEPS"; then
        RESOLVED_SFT_MIXTURE="${SFT_MIXTURE}"
    elif [[ -n "$SFT_MIXTURE" ]]; then
        RESOLVED_SFT_MIXTURE="$SFT_MIXTURE"
    else
        RESOLVED_SFT_MIXTURE="$(resolve_sft_mixture "$SFT_DATA_CONFIG")"
    fi
    run_sft_stage \
        "SFT" \
        "=== Stage 4: SFT (source=${SFT_SOURCE}, parent=${SFT_MODEL_TAG}, TAG=${TAG}, steps=${SFT_STEPS}, batch=${SFT_BATCH}, device_batch=${SFT_DEVICE_BATCH}, SFT_NPROC=${SFT_NPROC}, init_lr_frac=${SFT_INIT_LR_FRAC}, load_opt=${SFT_LOAD_OPTIMIZER}) ===" \
        "$SFT_SOURCE" "$SFT_MODEL_TAG" "$SFT_RESOLVED_PARENT_STEP" "$TAG" "$RESOLVED_SFT_MIXTURE" \
        "$DATA_SEED" "$SFT_BATCH" "$SFT_DEVICE_BATCH" "$SFT_STEPS" "$SFT_LOAD_OPTIMIZER" \
        "$SFT_INIT_LR_FRAC" "$SFT_WARMUP_RATIO" "$SFT_WARMDOWN_RATIO" "$SFT_FINAL_LR_FRAC" \
        "$SFT_EMBEDDING_LR" "$SFT_UNEMBEDDING_LR" "$SFT_MATRIX_LR" \
        "$SFT_VAL_EVERY" "$SFT_SAVE_EVERY" "$SFT_ROSTER" "$SFT_ROSTER_SHA256" \
        "$SFT_DOC_MASK" "$SFT_WEIGHT_DECAY" "$SFT_MUON_MOMENTUM_WARMUP_STEPS" \
        "$SFT_SWA_LAST_K" "$SFT_SWA_START_FRAC"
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
        if [[ "$DRY_RUN" -eq 0 ]] && is_valid_sft_ckpt "$SFT2_CKPT_DIR" "$SFT2_STEPS"; then
            RESOLVED_SFT2_MIXTURE="${SFT2_MIXTURE}"
        elif [[ -n "$SFT2_MIXTURE" ]]; then
            RESOLVED_SFT2_MIXTURE="$SFT2_MIXTURE"
        elif [[ -n "${RESOLVED_SFT_MIXTURE:-}" ]]; then
            RESOLVED_SFT2_MIXTURE="$RESOLVED_SFT_MIXTURE"
        elif [[ -n "$SFT_MIXTURE" ]]; then
            RESOLVED_SFT2_MIXTURE="$SFT_MIXTURE"
        else
            RESOLVED_SFT2_MIXTURE="$(resolve_sft_mixture "$SFT_DATA_CONFIG")"
        fi
        run_sft_stage \
            "Stage-2 SFT" \
            "=== Stage 4b: Stage-2 SFT (parent=sft:${TAG}:${SFT_STEPS}, output=${SFT2_TAG}, steps=${SFT2_STEPS}, batch=${SFT2_BATCH}, device_batch=${SFT2_DEVICE_BATCH}, SFT_NPROC=${SFT_NPROC}, init_lr_frac=${SFT2_INIT_LR_FRAC}, load_opt=${SFT2_LOAD_OPTIMIZER}) ===" \
            "sft" "$TAG" "$SFT_STEPS" "$SFT2_TAG" "$RESOLVED_SFT2_MIXTURE" \
            "$SFT2_SEED" "$SFT2_BATCH" "$SFT2_DEVICE_BATCH" "$SFT2_STEPS" "$SFT2_LOAD_OPTIMIZER" \
            "$SFT2_INIT_LR_FRAC" "$SFT2_WARMUP_RATIO" "$SFT2_WARMDOWN_RATIO" "$SFT2_FINAL_LR_FRAC" \
            "$SFT2_EMBEDDING_LR" "$SFT2_UNEMBEDDING_LR" "$SFT2_MATRIX_LR" \
            "$SFT2_VAL_EVERY" "$SFT2_SAVE_EVERY" "$SFT2_ROSTER" "$SFT2_ROSTER_SHA256" \
            "$SFT2_DOC_MASK" "$SFT2_WEIGHT_DECAY" "$SFT2_MUON_MOMENTUM_WARMUP_STEPS" \
            "$SFT2_SWA_LAST_K" "$SFT2_SWA_START_FRAC"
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
