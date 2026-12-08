#!/usr/bin/env bash
# EPFL RCP Cluster Orchestrator for the CS433 5-Lane Qwen4-35B-A3B Pre-Packing Pipeline.
#
# Three cleanly separated phases for Run:ai / Kubernetes (EPFL RCP):
#   phase-a  CPU-only pod (0.00 GPUh): pin HF snapshot to PVC, write snapshot_active_params.json,
#            emit frozen check suites, and emit all production queues in parallel (--workers N)
#            into strictly isolated per-arm directories.
#   phase-b  Resumable 4xH200/H100 pod: stage local NVMe caches, launch runs/qwen_h100_serve.sh,
#            readiness-poll /v1/models, install ordered PID-1 SIGTERM/SIGINT drain trap, run
#            checkpointed Stages B1->B5 with --allow-cross-node-resume + --require-complete,
#            writing atomic .done sentinels ONLY when rc == 0 and remaining_unfinished_cases == 0.
#   phase-c  CPU-only pod (0.00 GPUh): compile verified allowlists, final_pt.json, final_sft.json,
#            and exact integer C_data parity report via qwen_prepack_cli.py compile.
#
# Usage:
#   bash runs/rcp_qwen_pipeline.sh phase-a [--work-dir /mnt/scratch/qwen4_v8p1] [--workers 16]
#   bash runs/rcp_qwen_pipeline.sh phase-b [--work-dir /mnt/scratch/qwen4_v8p1] [--engram-mode auto]
#   bash runs/rcp_qwen_pipeline.sh phase-c [--work-dir /mnt/scratch/qwen4_v8p1]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="${REPO_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"

# Cluster-parameterized defaults (override via env or CLI flags)
WORK_DIR="${WORK_DIR:-/mnt/scratch/qwen4_v8p1}"
NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-${HOME:-/tmp}/.cache/nanochat}"
HF_HOME="${HF_HOME:-}"
CHECKPOINT="${CHECKPOINT:-Qwen/Qwen4-35B-A3B-FP8}"
REVISION="${REVISION:-}"
SNAPSHOT_DIR="${SNAPSHOT_DIR:-}"
MODEL_DIR="${MODEL_DIR:-}"
ALLOW_MODEL_DIR_ROOT="${ALLOW_MODEL_DIR_ROOT:-0}"
TRUST_REMOTE_CODE="${TRUST_REMOTE_CODE:-0}"
ENGINE="${ENGINE:-vllm}"
ENGRAM_MODE="${ENGRAM_MODE:-auto}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
DP_SIZE="${DP_SIZE:-4}"
TP_SIZE="${TP_SIZE:-1}"
MTP_TOKENS="${MTP_TOKENS:-3}"
REASONING_PARSER="${REASONING_PARSER:-qwen4}"
THINKING_KWARG_MODE="${THINKING_KWARG_MODE:-auto}"
REASONING_EFFORT_TRUE="${REASONING_EFFORT_TRUE:-low}"
REASONING_EFFORT_FALSE="${REASONING_EFFORT_FALSE:-off}"
ACTIVE_PARAMS="${ACTIVE_PARAMS:-}"
CONCURRENCY="${CONCURRENCY:-512}"
WORKERS="${WORKERS:-16}"
N_DRAW="${N_DRAW:-1600000}"
PILOT_N="${PILOT_N:-1000}"
WALL_SECONDS="${WALL_SECONDS:-21600}"
REQUEST_TIMEOUT_SECONDS="${REQUEST_TIMEOUT_SECONDS:-240}"
GRACEFUL_DRAIN_SECONDS="${GRACEFUL_DRAIN_SECONDS:-20}"
LOCK_WAIT_SECONDS="${LOCK_WAIT_SECONDS:-95}"
FSYNC_BATCH_SIZE="${FSYNC_BATCH_SIZE:-256}"
FSYNC_INTERVAL_SECONDS="${FSYNC_INTERVAL_SECONDS:-5.0}"
SERVER_READY_TIMEOUT="${SERVER_READY_TIMEOUT:-900}"
LOCAL_CACHE_ROOT="${LOCAL_CACHE_ROOT:-/tmp/qwen4_cache_$(id -u)}"
SERVE_SCRIPT="${SERVE_SCRIPT:-${REPO_ROOT}/runs/qwen_h100_serve.sh}"
SFT_THINKING_BUDGET="${SFT_THINKING_BUDGET:-512}"
TINYGSM_THINKING_BUDGET="${TINYGSM_THINKING_BUDGET:-768}"
PYTHON_SYNTH_THINKING_BUDGET="${PYTHON_SYNTH_THINKING_BUDGET:-1024}"
PT_THINKING_BUDGET="${PT_THINKING_BUDGET:-128}"
PREFER_PT_CAPPED_THINKING="${PREFER_PT_CAPPED_THINKING:-0}"
THINKING_BUDGET_MODE="${THINKING_BUDGET_MODE:-native}"
SWEEP_MIN_VERDICT_AGREEMENT="${SWEEP_MIN_VERDICT_AGREEMENT:-0.95}"
RUNNER_PYTHON="${RUNNER_PYTHON:-python3}"
if [[ -z "${CLI_PYTHON:-}" ]]; then
    if [[ -x "${REPO_ROOT}/.venv/bin/python" ]]; then
        CLI_PYTHON="${REPO_ROOT}/.venv/bin/python"
    else
        CLI_PYTHON="python3"
    fi
fi

# Optional Lanes 1 & 2 (TinyGSM & Python-Synth) prebuilt benchmarks & candidates
TINYGSM_BENCHMARK="${TINYGSM_BENCHMARK:-}"
TINYGSM_CANDIDATES_JSONL="${TINYGSM_CANDIDATES_JSONL:-}"
PYTHON_SYNTH_BENCHMARK="${PYTHON_SYNTH_BENCHMARK:-}"
PYTHON_SYNTH_CANDIDATES_JSONL="${PYTHON_SYNTH_CANDIDATES_JSONL:-}"
INCLUDE_SFT_LANES_1_2="${INCLUDE_SFT_LANES_1_2:-1}"

usage() {
    cat <<'EOF'
Usage: bash runs/rcp_qwen_pipeline.sh <phase-a|phase-b|phase-c> [options]

Phases:
  phase-a   CPU-only prep: pin HF snapshot, emit checks, parallel-emit isolated per-arm queues
  phase-b   Resumable 4xH200/H100 scoring: serve + checkpointed Stages B1->B5 with SIGTERM drain
  phase-c   CPU-only compile: verify receipts, write allowlists, final_pt.json & final_sft.json

Options:
  --work-dir PATH                Shared PVC working directory (default: $WORK_DIR)
  --base-dir PATH                Nanochat data cache directory (default: $NANOCHAT_BASE_DIR)
  --snapshot-dir PATH            Pinned local snapshot ending in /snapshots/<40-hex-revision>
  --model-dir PATH               Direct local model dir (creates 0-byte symlink into WORK_DIR/model_pin/snapshots/<rev>)
  --checkpoint NS/MODEL          HF model identifier (default: Qwen/Qwen4-35B-A3B-FP8)
  --revision HEX40               Optional HF revision pin for snapshot_download or --model-dir
  --trust-remote-code            Enable --trust-remote-code for vLLM server & local HF tokenizer
  --engine vllm|sglang           Inference engine for phase-b (default: vllm)
  --engram-mode auto|gpu|cpu|off Engram placement for phase-b (default: auto)
  --port PORT                    Loopback server port (default: 8000)
  --dp-size N                    GPUs / DP replicas (default: 4)
  --tp-size N                    Tensor-parallel size per replica (default: 1)
  --mtp-tokens 0|1|2|3           MTP speculative depth (default: 3)
  --reasoning-parser NAME|off    Reasoning parser name or 'off' (default: qwen4)
  --thinking-kwarg-mode MODE     auto|enable_thinking|reasoning_effort (default: auto)
  --reasoning-effort-true VAL    reasoning_effort when thinking=True (default: low)
  --reasoning-effort-false VAL   reasoning_effort when thinking=False (default: off)
  --active-params N              Optional explicit active_params override for C_data metering
  --concurrency N                Fast runner concurrency (default: 512)
  --workers N                    Parallel emit-queues workers in phase-a (default: 16)
  --n-draw N                     Lane 4 uniform draw size (default: 1600000)
  --pilot-n N                    Lane 4 pilot size (default: 1000)
  --tinygsm-benchmark PATH       Optional prebuilt Lane 1 TinyGSM benchmark JSON
  --tinygsm-candidates-jsonl PATH Optional pre-extracted Lane 1 TinyGSM candidates JSONL
  --python-synth-benchmark PATH  Optional prebuilt Lane 2 Python-Synth benchmark JSON
  --python-synth-candidates-jsonl PATH Optional pre-extracted Lane 2 Python-Synth candidates JSONL
  --skip-sft-lanes-1-2           Skip auto-emitting Lanes 1 & 2 when prebuilt paths are not supplied
  --sft-thinking-budget N        Default SFT think_true reasoning budget K (0 = uncapped, default: 512)
  --tinygsm-thinking-budget N    Lane 1 TinyGSM think_true reasoning budget K (0 = uncapped, default: 768)
  --python-synth-thinking-budget N Lane 2 Python-Synth think_true reasoning budget K (0 = uncapped, default: 1024)
  --pt-thinking-budget N         PT capped-thinking A/B budget K (0 = skip PT capped arm, default: 128)
  --prefer-pt-capped-thinking    Promote PT capped thinking whenever it passes <=22h without regression
  --thinking-budget-mode MODE    auto|native|vllm-xargs|sglang-custom|off (default: native)
  --sweep-min-verdict-agreement R Stage B2 sweep verdict agreement floor (default: 0.95)
  --runner-python PATH           Python executable for qwen_fast_runner (default: python3)
  --cli-python PATH              Python executable for qwen_prepack_cli/benchmark
  -h, --help                     Show this help
EOF
}

if [[ $# -lt 1 ]]; then
    usage >&2
    exit 2
fi

PHASE="$1"
shift
case "$PHASE" in
    phase-a|phase-b|phase-c) ;;
    -h|--help) usage; exit 0 ;;
    *) echo "ERROR: unknown phase '$PHASE' (expected phase-a, phase-b, or phase-c)" >&2; usage >&2; exit 2 ;;
esac

while [[ $# -gt 0 ]]; do
    case "$1" in
        --work-dir) WORK_DIR="${2:?missing value for --work-dir}"; shift 2 ;;
        --base-dir) NANOCHAT_BASE_DIR="${2:?missing value for --base-dir}"; shift 2 ;;
        --snapshot-dir) SNAPSHOT_DIR="${2:?missing value for --snapshot-dir}"; shift 2 ;;
        --model-dir) MODEL_DIR="${2:?missing value for --model-dir}"; shift 2 ;;
        --checkpoint) CHECKPOINT="${2:?missing value for --checkpoint}"; shift 2 ;;
        --revision) REVISION="${2:?missing value for --revision}"; shift 2 ;;
        --trust-remote-code) TRUST_REMOTE_CODE=1; shift ;;
        --engine) ENGINE="${2:?missing value for --engine}"; shift 2 ;;
        --engram-mode) ENGRAM_MODE="${2:?missing value for --engram-mode}"; shift 2 ;;
        --port) PORT="${2:?missing value for --port}"; shift 2 ;;
        --dp-size) DP_SIZE="${2:?missing value for --dp-size}"; shift 2 ;;
        --tp-size) TP_SIZE="${2:?missing value for --tp-size}"; shift 2 ;;
        --mtp-tokens) MTP_TOKENS="${2:?missing value for --mtp-tokens}"; shift 2 ;;
        --reasoning-parser) REASONING_PARSER="${2:?missing value for --reasoning-parser}"; shift 2 ;;
        --thinking-kwarg-mode) THINKING_KWARG_MODE="${2:?missing value for --thinking-kwarg-mode}"; shift 2 ;;
        --reasoning-effort-true) REASONING_EFFORT_TRUE="${2:?missing value for --reasoning-effort-true}"; shift 2 ;;
        --reasoning-effort-false) REASONING_EFFORT_FALSE="${2:?missing value for --reasoning-effort-false}"; shift 2 ;;
        --active-params) ACTIVE_PARAMS="${2:?missing value for --active-params}"; shift 2 ;;
        --concurrency) CONCURRENCY="${2:?missing value for --concurrency}"; shift 2 ;;
        --workers) WORKERS="${2:?missing value for --workers}"; shift 2 ;;
        --n-draw) N_DRAW="${2:?missing value for --n-draw}"; shift 2 ;;
        --pilot-n) PILOT_N="${2:?missing value for --pilot-n}"; shift 2 ;;
        --tinygsm-benchmark) TINYGSM_BENCHMARK="${2:?missing value for --tinygsm-benchmark}"; shift 2 ;;
        --tinygsm-candidates-jsonl) TINYGSM_CANDIDATES_JSONL="${2:?missing value for --tinygsm-candidates-jsonl}"; shift 2 ;;
        --python-synth-benchmark) PYTHON_SYNTH_BENCHMARK="${2:?missing value for --python-synth-benchmark}"; shift 2 ;;
        --python-synth-candidates-jsonl) PYTHON_SYNTH_CANDIDATES_JSONL="${2:?missing value for --python-synth-candidates-jsonl}"; shift 2 ;;
        --skip-sft-lanes-1-2) INCLUDE_SFT_LANES_1_2=0; shift ;;
        --sft-thinking-budget) SFT_THINKING_BUDGET="${2:?missing value for --sft-thinking-budget}"; shift 2 ;;
        --tinygsm-thinking-budget) TINYGSM_THINKING_BUDGET="${2:?missing value for --tinygsm-thinking-budget}"; shift 2 ;;
        --python-synth-thinking-budget) PYTHON_SYNTH_THINKING_BUDGET="${2:?missing value for --python-synth-thinking-budget}"; shift 2 ;;
        --pt-thinking-budget) PT_THINKING_BUDGET="${2:?missing value for --pt-thinking-budget}"; shift 2 ;;
        --prefer-pt-capped-thinking) PREFER_PT_CAPPED_THINKING=1; shift ;;
        --thinking-budget-mode) THINKING_BUDGET_MODE="${2:?missing value for --thinking-budget-mode}"; shift 2 ;;
        --sweep-min-verdict-agreement) SWEEP_MIN_VERDICT_AGREEMENT="${2:?missing value for --sweep-min-verdict-agreement}"; shift 2 ;;
        --runner-python) RUNNER_PYTHON="${2:?missing value for --runner-python}"; shift 2 ;;
        --cli-python) CLI_PYTHON="${2:?missing value for --cli-python}"; shift 2 ;;
        -h|--help) usage; exit 0 ;;
        *) echo "ERROR: unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

export PYTHONPATH="${REPO_ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
export NANOCHAT_BASE_DIR
HF_HOME="${HF_HOME:-${WORK_DIR}/hf_cache}"

if [[ ! "$SFT_THINKING_BUDGET" =~ ^[0-9]+$ ]] || { [[ "$SFT_THINKING_BUDGET" -gt 0 ]] && [[ "$SFT_THINKING_BUDGET" -lt 16 ]]; }; then
    echo "ERROR: SFT_THINKING_BUDGET must be 0 or an integer >= 16 (got '${SFT_THINKING_BUDGET}')." >&2
    exit 2
fi
if [[ ! "$TINYGSM_THINKING_BUDGET" =~ ^[0-9]+$ ]] || { [[ "$TINYGSM_THINKING_BUDGET" -gt 0 ]] && [[ "$TINYGSM_THINKING_BUDGET" -lt 16 ]]; }; then
    echo "ERROR: TINYGSM_THINKING_BUDGET must be 0 or an integer >= 16 (got '${TINYGSM_THINKING_BUDGET}')." >&2
    exit 2
fi
if [[ ! "$PYTHON_SYNTH_THINKING_BUDGET" =~ ^[0-9]+$ ]] || { [[ "$PYTHON_SYNTH_THINKING_BUDGET" -gt 0 ]] && [[ "$PYTHON_SYNTH_THINKING_BUDGET" -lt 16 ]]; }; then
    echo "ERROR: PYTHON_SYNTH_THINKING_BUDGET must be 0 or an integer >= 16 (got '${PYTHON_SYNTH_THINKING_BUDGET}')." >&2
    exit 2
fi
if [[ ! "$PT_THINKING_BUDGET" =~ ^[0-9]+$ ]] || { [[ "$PT_THINKING_BUDGET" -gt 0 ]] && [[ "$PT_THINKING_BUDGET" -lt 16 ]]; }; then
    echo "ERROR: PT_THINKING_BUDGET must be 0 or an integer >= 16 (got '${PT_THINKING_BUDGET}')." >&2
    exit 2
fi
case "$PREFER_PT_CAPPED_THINKING" in
    0|1) ;;
    *) echo "ERROR: PREFER_PT_CAPPED_THINKING must be 0 or 1 (got '${PREFER_PT_CAPPED_THINKING}')." >&2; exit 2 ;;
esac
case "$INCLUDE_SFT_LANES_1_2" in
    0|1) ;;
    *) echo "ERROR: INCLUDE_SFT_LANES_1_2 must be 0 or 1 (got '${INCLUDE_SFT_LANES_1_2}')." >&2; exit 2 ;;
esac
case "$THINKING_BUDGET_MODE" in
    auto|native|vllm-xargs|sglang-custom|off) ;;
    *) echo "ERROR: THINKING_BUDGET_MODE must be auto, native, vllm-xargs, sglang-custom, or off (got '${THINKING_BUDGET_MODE}')." >&2; exit 2 ;;
esac
case "$THINKING_KWARG_MODE" in
    auto|enable_thinking|reasoning_effort) ;;
    *) echo "ERROR: THINKING_KWARG_MODE must be auto, enable_thinking, or reasoning_effort (got '${THINKING_KWARG_MODE}')." >&2; exit 2 ;;
esac
if [[ ! "$TP_SIZE" =~ ^[1-9][0-9]*$ ]]; then
    echo "ERROR: TP_SIZE must be a positive integer (got '${TP_SIZE}')." >&2
    exit 2
fi
case "$MTP_TOKENS" in
    0|1|2|3) ;;
    *) echo "ERROR: MTP_TOKENS must be 0, 1, 2, or 3 (got '${MTP_TOKENS}')." >&2; exit 2 ;;
esac
NUM_GPUS=$(( DP_SIZE * TP_SIZE ))

log() {
    printf '[rcp_qwen_pipeline %s] %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" >&2
}

atomic_write_sentinel() {
    local sentinel="$1"
    local payload="$2"
    mkdir -p "$(dirname "$sentinel")"
    local tmp="${sentinel}.tmp.$$"
    printf '%s\n' "$payload" > "$tmp"
    mv -f "$tmp" "$sentinel"
}

ensure_model_dir_pin() {
    if [[ -z "$MODEL_DIR" ]]; then
        return 0
    fi
    MODEL_DIR="${MODEL_DIR%/}"
    if [[ ! -d "$MODEL_DIR" || ! -f "${MODEL_DIR}/config.json" ]]; then
        echo "ERROR: --model-dir must be an existing directory containing config.json (got '${MODEL_DIR}')." >&2
        exit 2
    fi
    if [[ -z "$REVISION" ]]; then
        REVISION="$(sha256sum "${MODEL_DIR}/config.json" | awk '{print substr($1, 1, 40)}')"
    fi
    if [[ ! "$REVISION" =~ ^[0-9a-f]{40}$ ]]; then
        echo "ERROR: REVISION for --model-dir must be 40-char lowercase hex (got '${REVISION}')." >&2
        exit 2
    fi
    local real_model_dir
    real_model_dir="$(cd "$MODEL_DIR" && pwd -P)"
    mkdir -p "${WORK_DIR}/model_pin/snapshots"
    local pin_link="${WORK_DIR}/model_pin/snapshots/${REVISION}"
    ln -sfn "$real_model_dir" "$pin_link"
    SNAPSHOT_DIR="$pin_link"
    ALLOW_MODEL_DIR_ROOT=1
}

load_snapshot_pin() {
    ensure_model_dir_pin
    if [[ -z "$SNAPSHOT_DIR" && -f "${WORK_DIR}/snapshot_pin.env" ]]; then
        # shellcheck disable=SC1091
        source "${WORK_DIR}/snapshot_pin.env"
    fi
    SNAPSHOT_DIR="${SNAPSHOT_DIR%/}"
    if [[ ! "$SNAPSHOT_DIR" =~ ^/.+/snapshots/([0-9a-f]{40})$ ]]; then
        echo "ERROR: SNAPSHOT_DIR must end in /snapshots/<40-hex-revision> (got '${SNAPSHOT_DIR}')." >&2
        exit 2
    fi
    REVISION="${BASH_REMATCH[1]}"
    if [[ ! -d "$SNAPSHOT_DIR" ]]; then
        echo "ERROR: Snapshot directory does not exist: ${SNAPSHOT_DIR}" >&2
        exit 2
    fi
}

stage_local_nvme_caches() {
    export LOCAL_CACHE_ROOT
    export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${LOCAL_CACHE_ROOT}/xdg}"
    export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-${LOCAL_CACHE_ROOT}/vllm}"
    export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${LOCAL_CACHE_ROOT}/triton}"
    export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${LOCAL_CACHE_ROOT}/inductor}"
    export FLASHINFER_WORKSPACE_DIR="${FLASHINFER_WORKSPACE_DIR:-${LOCAL_CACHE_ROOT}/flashinfer}"
    export DG_JIT_CACHE_DIR="${DG_JIT_CACHE_DIR:-${LOCAL_CACHE_ROOT}/deepgemm}"
    export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-${LOCAL_CACHE_ROOT}/cuda}"
    export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-${LOCAL_CACHE_ROOT}/torch_ext}"
    export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
    export VLLM_NO_USAGE_STATS="${VLLM_NO_USAGE_STATS:-1}"
    mkdir -p \
        "$LOCAL_CACHE_ROOT" \
        "$XDG_CACHE_HOME" \
        "$VLLM_CACHE_ROOT" \
        "$TRITON_CACHE_DIR" \
        "$TORCHINDUCTOR_CACHE_DIR" \
        "$FLASHINFER_WORKSPACE_DIR" \
        "$DG_JIT_CACHE_DIR" \
        "$CUDA_CACHE_PATH" \
        "$TORCH_EXTENSIONS_DIR"
    if [[ -z "${HOME:-}" || "$HOME" == "/" || ! -w "$HOME" ]]; then
        export HOME="${LOCAL_CACHE_ROOT}/home"
        mkdir -p "$HOME"
    fi
}

# ===========================================================================
# PHASE A: CPU-only RCP pod (0.00 GPUh)
# ===========================================================================
run_phase_a() {
    log "Starting Phase A (CPU-only prep, WORKERS=${WORKERS}, WORK_DIR=${WORK_DIR})"
    mkdir -p "${WORK_DIR}/checks" "${WORK_DIR}/queues" "${WORK_DIR}/reports" "${WORK_DIR}/receipts" "${WORK_DIR}/sentinels" "${WORK_DIR}/telemetry"

    # 1. Pin HF snapshot onto PVC (or symlink --model-dir / download if SNAPSHOT_DIR not yet provided)
    ensure_model_dir_pin
    if [[ -z "$SNAPSHOT_DIR" ]]; then
        mkdir -p "$HF_HOME"
        log "Downloading/pinning HF snapshot ${CHECKPOINT} (revision=${REVISION:-main}) into ${HF_HOME}..."
        SNAPSHOT_DIR="$(
            HF_HOME="$HF_HOME" "$CLI_PYTHON" - "$CHECKPOINT" "$REVISION" <<'PY'
import sys
from pathlib import Path
from huggingface_hub import snapshot_download

repo_id = sys.argv[1]
rev = sys.argv[2] or None
path = Path(snapshot_download(repo_id=repo_id, revision=rev)).resolve()
print(str(path))
PY
        )"
    fi
    load_snapshot_pin
    cat > "${WORK_DIR}/snapshot_pin.env" <<EOF
SNAPSHOT_DIR="${SNAPSHOT_DIR}"
CHECKPOINT="${CHECKPOINT}"
REVISION="${REVISION}"
MODEL_DIR="${MODEL_DIR}"
ALLOW_MODEL_DIR_ROOT="${ALLOW_MODEL_DIR_ROOT}"
EOF

    # 2. Compute & pin exact snapshot active_params JSON via pure-stdlib _qwen_snapshot_config (or --active-params override)
    log "Writing ${WORK_DIR}/snapshot_active_params.json from ${SNAPSHOT_DIR}/config.json..."
    "$CLI_PYTHON" - "${SNAPSHOT_DIR}/config.json" "${WORK_DIR}/snapshot_active_params.json" "${ACTIVE_PARAMS}" <<'PY'
import json
import math
import sys
from hashlib import sha256
from pathlib import Path
from scripts.data_audit._qwen_snapshot_config import load_active_params_from_snapshot_config

cfg_path = Path(sys.argv[1])
out = Path(sys.argv[2])
override = sys.argv[3].strip()
if override:
    val = float(override)
    if not math.isfinite(val) or val <= 0:
        raise SystemExit(f"ERROR: --active-params must be finite positive (got {override!r})")
    info = {
        "active_params": int(round(val)),
        "source": "explicit_cli_override",
        "config_path": str(cfg_path),
        "config_sha256": sha256(cfg_path.read_bytes()).hexdigest(),
    }
else:
    info = load_active_params_from_snapshot_config(cfg_path)
out.write_text(json.dumps(info, indent=2, sort_keys=True) + "\n", encoding="utf-8")
PY

    # 3. Emit frozen check suites
    log "Emitting frozen check suites into ${WORK_DIR}/checks..."
    for lane in finemath_checked finemath_complement metamath; do
        "$CLI_PYTHON" -m scripts.data_audit.qwen_prepack_cli emit-check \
            --lane "$lane" --base-dir "$NANOCHAT_BASE_DIR" --out-dir "${WORK_DIR}/checks"
    done
    local tg_max_comp=1024
    if [[ "$TINYGSM_THINKING_BUDGET" -eq 0 ]]; then
        tg_max_comp=2048
    elif (( TINYGSM_THINKING_BUDGET + 256 > tg_max_comp )); then
        tg_max_comp=$((TINYGSM_THINKING_BUDGET + 256))
    fi
    local py_max_comp=1536
    if [[ "$PYTHON_SYNTH_THINKING_BUDGET" -eq 0 ]]; then
        py_max_comp=2048
    elif (( PYTHON_SYNTH_THINKING_BUDGET + 256 > py_max_comp )); then
        py_max_comp=$((PYTHON_SYNTH_THINKING_BUDGET + 256))
    fi

    if [[ -n "$TINYGSM_BENCHMARK" ]]; then
        if [[ ! "$TINYGSM_BENCHMARK" -ef "${WORK_DIR}/checks/tinygsm_check.json" ]]; then
            cp -f "$TINYGSM_BENCHMARK" "${WORK_DIR}/checks/tinygsm_check.json"
        fi
        "$CLI_PYTHON" -m scripts.data_audit.qwen_prepack_cli emit-check \
            --lane tinygsm --base-dir "$NANOCHAT_BASE_DIR" --out-dir "${WORK_DIR}/checks" \
            --tinygsm-benchmark "${WORK_DIR}/checks/tinygsm_check.json" \
            --max-completion-tokens "$tg_max_comp"
    elif [[ "$INCLUDE_SFT_LANES_1_2" -eq 1 ]]; then
        log "Auto-emitting canonical Lane 1 TinyGSM check suite (--workers ${WORKERS}, --max-completion-tokens ${tg_max_comp})..."
        "$CLI_PYTHON" -m scripts.data_audit.qwen_prepack_cli emit-check \
            --lane tinygsm --base-dir "$NANOCHAT_BASE_DIR" --out-dir "${WORK_DIR}/checks" \
            --workers "$WORKERS" \
            --max-completion-tokens "$tg_max_comp"
    fi
    local py_meta_fresh=0
    if [[ -n "$PYTHON_SYNTH_BENCHMARK" ]]; then
        if [[ ! "$PYTHON_SYNTH_BENCHMARK" -ef "${WORK_DIR}/checks/python_synth_check.json" ]]; then
            cp -f "$PYTHON_SYNTH_BENCHMARK" "${WORK_DIR}/checks/python_synth_check.json"
        fi
        "$CLI_PYTHON" -m scripts.data_audit.qwen_prepack_cli emit-check \
            --lane python_synth --base-dir "$NANOCHAT_BASE_DIR" --out-dir "${WORK_DIR}/checks" \
            --python-synth-benchmark "${WORK_DIR}/checks/python_synth_check.json" \
            --max-completion-tokens "$py_max_comp"
    elif [[ "$INCLUDE_SFT_LANES_1_2" -eq 1 ]]; then
        log "Auto-emitting canonical Lane 2 Python-Synth check suite + candidates (--workers ${WORKERS}, --max-completion-tokens ${py_max_comp})..."
        local py_chk_extra=()
        if [[ -z "$PYTHON_SYNTH_CANDIDATES_JSONL" ]]; then
            py_chk_extra=(--out-candidates-jsonl "${WORK_DIR}/queues/python_synth_metadata.jsonl")
        fi
        "$CLI_PYTHON" -m scripts.data_audit.qwen_prepack_cli emit-check \
            --lane python_synth --base-dir "$NANOCHAT_BASE_DIR" --out-dir "${WORK_DIR}/checks" \
            --workers "$WORKERS" \
            --max-completion-tokens "$py_max_comp" \
            "${py_chk_extra[@]+"${py_chk_extra[@]}"}"
        if [[ -z "$PYTHON_SYNTH_CANDIDATES_JSONL" ]]; then
            py_meta_fresh=1
        fi
    fi

    # 4. Emit all production queues into strictly isolated per-arm directories
    log "Emitting Lane 4 finemath_complement sharded queues (--workers ${WORKERS}, --n-draw ${N_DRAW}, --pilot-n ${PILOT_N})..."
    "$CLI_PYTHON" -m scripts.data_audit.qwen_prepack_cli emit-queues \
        --lane finemath_complement \
        --base-dir "$NANOCHAT_BASE_DIR" \
        --out-dir "${WORK_DIR}/queues/finemath_complement" \
        --n-draw "$N_DRAW" \
        --pilot-n "$PILOT_N" \
        --enable-thinking false \
        --workers "$WORKERS"

    log "Emitting Lane 3 finemath_checked production queue (--workers ${WORKERS})..."
    "$CLI_PYTHON" -m scripts.data_audit.qwen_prepack_cli emit-queues \
        --lane finemath_checked \
        --base-dir "$NANOCHAT_BASE_DIR" \
        --out-dir "${WORK_DIR}/queues/finemath_checked" \
        --enable-thinking false \
        --workers "$WORKERS"

    log "Emitting Lane 5 MetaMathQA queues into isolated per-arm directories..."
    "$CLI_PYTHON" -m scripts.data_audit.qwen_prepack_cli emit-queues \
        --lane metamath --base-dir "$NANOCHAT_BASE_DIR" \
        --out-dir "${WORK_DIR}/queues/metamath_40k_think_false" \
        --max-candidates 40000 --enable-thinking false
    "$CLI_PYTHON" -m scripts.data_audit.qwen_prepack_cli emit-queues \
        --lane metamath --base-dir "$NANOCHAT_BASE_DIR" \
        --out-dir "${WORK_DIR}/queues/metamath_40k_think_true" \
        --max-candidates 40000 --enable-thinking true
    "$CLI_PYTHON" -m scripts.data_audit.qwen_prepack_cli emit-queues \
        --lane metamath --base-dir "$NANOCHAT_BASE_DIR" \
        --out-dir "${WORK_DIR}/queues/metamath_20k_think_true" \
        --max-candidates 20000 --enable-thinking true

    if [[ -n "$TINYGSM_CANDIDATES_JSONL" ]]; then
        log "Emitting Lane 1 TinyGSM queues into tinygsm_think_{false,true}/..."
        if [[ ! "$TINYGSM_CANDIDATES_JSONL" -ef "${WORK_DIR}/queues/tinygsm_metadata.jsonl" ]]; then
            cp -f "$TINYGSM_CANDIDATES_JSONL" "${WORK_DIR}/queues/tinygsm_metadata.jsonl"
        fi
        "$CLI_PYTHON" -m scripts.data_audit.qwen_prepack_cli emit-queues \
            --lane tinygsm --base-dir "$NANOCHAT_BASE_DIR" \
            --out-dir "${WORK_DIR}/queues/tinygsm_think_false" \
            --tinygsm-candidates-jsonl "${WORK_DIR}/queues/tinygsm_metadata.jsonl" \
            --enable-thinking false
        "$CLI_PYTHON" -m scripts.data_audit.qwen_prepack_cli emit-queues \
            --lane tinygsm --base-dir "$NANOCHAT_BASE_DIR" \
            --out-dir "${WORK_DIR}/queues/tinygsm_think_true" \
            --tinygsm-candidates-jsonl "${WORK_DIR}/queues/tinygsm_metadata.jsonl" \
            --enable-thinking true \
            --max-completion-tokens "$tg_max_comp"
    elif [[ "$INCLUDE_SFT_LANES_1_2" -eq 1 ]]; then
        log "Auto-extracting Lane 1 TinyGSM candidates & emitting tinygsm_think_{false,true}/ (--workers ${WORKERS})..."
        "$CLI_PYTHON" -m scripts.data_audit.qwen_prepack_cli emit-queues \
            --lane tinygsm --base-dir "$NANOCHAT_BASE_DIR" \
            --out-dir "${WORK_DIR}/queues/tinygsm_think_false" \
            --out-candidates-jsonl "${WORK_DIR}/queues/tinygsm_metadata.jsonl" \
            --workers "$WORKERS" \
            --enable-thinking false
        "$CLI_PYTHON" -m scripts.data_audit.qwen_prepack_cli emit-queues \
            --lane tinygsm --base-dir "$NANOCHAT_BASE_DIR" \
            --out-dir "${WORK_DIR}/queues/tinygsm_think_true" \
            --tinygsm-candidates-jsonl "${WORK_DIR}/queues/tinygsm_metadata.jsonl" \
            --enable-thinking true \
            --max-completion-tokens "$tg_max_comp"
    fi

    if [[ -n "$PYTHON_SYNTH_CANDIDATES_JSONL" ]]; then
        log "Emitting Lane 2 Python-Synth queues into python_synth_think_{false,true}/..."
        if [[ ! "$PYTHON_SYNTH_CANDIDATES_JSONL" -ef "${WORK_DIR}/queues/python_synth_metadata.jsonl" ]]; then
            cp -f "$PYTHON_SYNTH_CANDIDATES_JSONL" "${WORK_DIR}/queues/python_synth_metadata.jsonl"
        fi
        "$CLI_PYTHON" -m scripts.data_audit.qwen_prepack_cli emit-queues \
            --lane python_synth --base-dir "$NANOCHAT_BASE_DIR" \
            --out-dir "${WORK_DIR}/queues/python_synth_think_false" \
            --python-synth-candidates-jsonl "${WORK_DIR}/queues/python_synth_metadata.jsonl" \
            --enable-thinking false
        "$CLI_PYTHON" -m scripts.data_audit.qwen_prepack_cli emit-queues \
            --lane python_synth --base-dir "$NANOCHAT_BASE_DIR" \
            --out-dir "${WORK_DIR}/queues/python_synth_think_true" \
            --python-synth-candidates-jsonl "${WORK_DIR}/queues/python_synth_metadata.jsonl" \
            --enable-thinking true \
            --max-completion-tokens "$py_max_comp"
    elif [[ "$INCLUDE_SFT_LANES_1_2" -eq 1 ]]; then
        if [[ "$py_meta_fresh" -ne 1 || ! -s "${WORK_DIR}/queues/python_synth_metadata.jsonl" ]]; then
            log "Auto-extracting Lane 2 Python-Synth candidates & emitting python_synth_think_false/ (--workers ${WORKERS})..."
            "$CLI_PYTHON" -m scripts.data_audit.qwen_prepack_cli emit-queues \
                --lane python_synth --base-dir "$NANOCHAT_BASE_DIR" \
                --out-dir "${WORK_DIR}/queues/python_synth_think_false" \
                --out-candidates-jsonl "${WORK_DIR}/queues/python_synth_metadata.jsonl" \
                --workers "$WORKERS" \
                --enable-thinking false
        else
            log "Emitting Lane 2 Python-Synth think_false queue from ${WORK_DIR}/queues/python_synth_metadata.jsonl..."
            "$CLI_PYTHON" -m scripts.data_audit.qwen_prepack_cli emit-queues \
                --lane python_synth --base-dir "$NANOCHAT_BASE_DIR" \
                --out-dir "${WORK_DIR}/queues/python_synth_think_false" \
                --python-synth-candidates-jsonl "${WORK_DIR}/queues/python_synth_metadata.jsonl" \
                --enable-thinking false
        fi
        "$CLI_PYTHON" -m scripts.data_audit.qwen_prepack_cli emit-queues \
            --lane python_synth --base-dir "$NANOCHAT_BASE_DIR" \
            --out-dir "${WORK_DIR}/queues/python_synth_think_true" \
            --python-synth-candidates-jsonl "${WORK_DIR}/queues/python_synth_metadata.jsonl" \
            --enable-thinking true \
            --max-completion-tokens "$py_max_comp"
    fi

    atomic_write_sentinel "${WORK_DIR}/sentinels/phase_a.done" "ok $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    log "Phase A complete."
}

# ===========================================================================
# PHASE B: Resumable 4xH200/H100 RCP pod
# ===========================================================================
SERVER_PID=""
RUNNER_PID=""
SHUTTING_DOWN=0

stop_server() {
    if [[ -n "$SERVER_PID" ]] && kill -0 "$SERVER_PID" 2>/dev/null; then
        log "Stopping inference server (pid=${SERVER_PID})..."
        kill -TERM "$SERVER_PID" 2>/dev/null || true
        wait "$SERVER_PID" 2>/dev/null || true
    fi
    SERVER_PID=""
}

handle_termination_signal() {
    if [[ "$SHUTTING_DOWN" -eq 1 ]]; then
        return
    fi
    SHUTTING_DOWN=1
    log "Received SIGTERM/SIGINT; draining runner first (up to $((GRACEFUL_DRAIN_SECONDS + 2))s)..."
    if [[ -n "$RUNNER_PID" ]] && kill -0 "$RUNNER_PID" 2>/dev/null; then
        kill -TERM "$RUNNER_PID" 2>/dev/null || true
        local waited=0
        local max_wait=$((GRACEFUL_DRAIN_SECONDS + 2))
        while kill -0 "$RUNNER_PID" 2>/dev/null && [[ "$waited" -lt "$max_wait" ]]; do
            if [[ -r "/proc/${RUNNER_PID}/stat" ]] && grep -qE '^[^)]*\) Z ' "/proc/${RUNNER_PID}/stat" 2>/dev/null; then
                wait "$RUNNER_PID" 2>/dev/null || true
                break
            fi
            sleep 1
            waited=$((waited + 1))
        done
    fi
    stop_server
    exit 143
}

wait_for_server_ready() {
    local expected_model="${CHECKPOINT}@${REVISION}"
    local url="http://${HOST}:${PORT}/v1/models"
    local start_ts now_ts body
    start_ts="$(date +%s)"
    log "Waiting up to ${SERVER_READY_TIMEOUT}s for ${url} advertising ${expected_model}..."
    while true; do
        if ! kill -0 "$SERVER_PID" 2>/dev/null; then
            echo "ERROR: Inference server exited prematurely before becoming ready." >&2
            exit 1
        fi
        if body="$(curl --noproxy '*' -sf --max-time 5 "$url" 2>/dev/null)"; then
            if "$RUNNER_PYTHON" - "$expected_model" "$body" <<'PY'
import json
import sys

expected = sys.argv[1]
payload = json.loads(sys.argv[2])
cards = payload.get("data") or []
sys.exit(0 if any(isinstance(c, dict) and c.get("id") == expected for c in cards) else 1)
PY
            then
                log "Server ready at ${url} (${expected_model})."
                return 0
            fi
        fi
        now_ts="$(date +%s)"
        if [[ $((now_ts - start_ts)) -ge "$SERVER_READY_TIMEOUT" ]]; then
            echo "ERROR: Timed out after ${SERVER_READY_TIMEOUT}s waiting for ${url}." >&2
            stop_server
            exit 1
        fi
        sleep 3 &
        wait $! 2>/dev/null || true
    done
}

run_scoring_stage() {
    local stage_name="$1"
    local queue_path="$2"
    local receipt_path="$3"
    shift 3
    local extra_flags=("$@")

    local sentinel="${WORK_DIR}/sentinels/${stage_name}.done"
    if [[ -f "$sentinel" ]]; then
        log "Stage ${stage_name} already completed (${sentinel}); skipping."
        return 0
    fi
    if [[ ! -f "$queue_path" ]]; then
        echo "ERROR: Queue file missing for stage ${stage_name}: ${queue_path}" >&2
        exit 1
    fi

    local queue_sha budget_line max_p max_c
    queue_sha="$(sha256sum "$queue_path" | awk '{print $1}')"
    budget_line="$(
        "$RUNNER_PYTHON" - "$queue_path" <<'PY'
import json, sys
p = c = 0
with open(sys.argv[1], "r", encoding="utf-8") as fh:
    for line in fh:
        if not line.strip():
            continue
        row = json.loads(line)
        p += int(row["max_prompt_tokens"])
        c += int(row["max_completion_tokens"])
print(f"{max(1, p)} {max(1, c)}")
PY
    )"
    read -r max_p max_c <<< "$budget_line"

    local telemetry_json="${WORK_DIR}/telemetry/${stage_name}.json"
    mkdir -p "$(dirname "$receipt_path")" "$(dirname "$telemetry_json")"

    local runner_compat_flags=()
    if [[ "$TRUST_REMOTE_CODE" -eq 1 ]]; then
        runner_compat_flags+=(--trust-remote-code)
    fi
    if [[ "$ALLOW_MODEL_DIR_ROOT" -eq 1 ]]; then
        runner_compat_flags+=(--allow-model-dir-root)
    fi
    if [[ "$THINKING_KWARG_MODE" != "auto" ]]; then
        runner_compat_flags+=(
            --thinking-kwarg-mode "$THINKING_KWARG_MODE"
            --reasoning-effort-true "$REASONING_EFFORT_TRUE"
            --reasoning-effort-false "$REASONING_EFFORT_FALSE"
        )
    fi
    if [[ -n "$ACTIVE_PARAMS" ]]; then
        runner_compat_flags+=(--active-params "$ACTIVE_PARAMS")
    fi

    log "Running stage ${stage_name} (queue=$(basename "$queue_path"), concurrency=${CONCURRENCY})..."
    CUDA_VISIBLE_DEVICES="" TOKENIZERS_PARALLELISM=true \
        "$RUNNER_PYTHON" -m scripts.data_audit.qwen_fast_runner \
        --queue "$queue_path" \
        --queue-sha256 "$queue_sha" \
        --receipt "$receipt_path" \
        --schema qwen-selection-v1 \
        --checkpoint "$CHECKPOINT" \
        --revision "$REVISION" \
        --endpoint "http://${HOST}:${PORT}" \
        --concurrency "$CONCURRENCY" \
        --local-tokenizer \
        --snapshot-config "${SNAPSHOT_DIR}/config.json" \
        --max-prompt-tokens "$max_p" \
        --max-completion-tokens "$max_c" \
        --wall-seconds "$WALL_SECONDS" \
        --request-timeout-seconds "$REQUEST_TIMEOUT_SECONDS" \
        --allow-cross-node-resume \
        --graceful-drain-seconds "$GRACEFUL_DRAIN_SECONDS" \
        --lock-wait-seconds "$LOCK_WAIT_SECONDS" \
        --require-complete \
        --fsync-batch-size "$FSYNC_BATCH_SIZE" \
        --fsync-interval-seconds "$FSYNC_INTERVAL_SECONDS" \
        --telemetry-out "$telemetry_json" \
        "${runner_compat_flags[@]+"${runner_compat_flags[@]}"}" \
        "${extra_flags[@]+"${extra_flags[@]}"}" &
    RUNNER_PID=$!

    local rc=0
    set +e
    wait "$RUNNER_PID"
    rc=$?
    set -e
    RUNNER_PID=""

    if [[ "$rc" -eq 143 ]]; then
        log "Stage ${stage_name} drained cleanly on preemption (rc=143); will resume on next pod."
        stop_server
        exit 143
    fi
    if [[ "$rc" -ne 0 ]]; then
        echo "ERROR: Stage ${stage_name} failed with exit code ${rc} (see ${telemetry_json})." >&2
        stop_server
        exit "$rc"
    fi

    # Write atomic .done sentinel only when rc == 0 and telemetry confirms remaining_unfinished_cases == 0.
    if "$RUNNER_PYTHON" - "$telemetry_json" <<'PY'
import json, sys

with open(sys.argv[1], "r", encoding="utf-8") as fh:
    data = json.load(fh)
rem = data.get("remaining_unfinished_cases")
drained = data.get("drained_early")
sys.exit(0 if (rem == 0 and drained is False) else 1)
PY
    then
        atomic_write_sentinel "$sentinel" "ok $(date -u +%Y-%m-%dT%H:%M:%SZ) queue_sha256=${queue_sha}"
        log "Stage ${stage_name} verified complete -> ${sentinel}"
    else
        echo "ERROR: Stage ${stage_name} exited 0 but telemetry did not confirm remaining_unfinished_cases == 0." >&2
        stop_server
        exit 2
    fi
}

read_ab_gate_arm() {
    local python_bin="$1"
    local report_path="$2"
    local none_value="${3:-skip}"
    "$python_bin" - "$report_path" "$none_value" <<'PY'
import json, sys

with open(sys.argv[1], "r", encoding="utf-8") as fh:
    data = json.load(fh)
rec = (data.get("gate") or data).get("recommended_enable_thinking")
if rec is True:
    print("true")
elif rec is False:
    print("false")
else:
    print(sys.argv[2])
PY
}

read_pt_ab_gate_decision() {
    local python_bin="$1"
    local report_path="$2"
    "$python_bin" - "$report_path" <<'PY'
import json, sys

with open(sys.argv[1], "r", encoding="utf-8") as fh:
    data = json.load(fh)
gate = data.get("gate") or data
dec = str(gate.get("decision") or "false")
budget = gate.get("recommended_thinking_budget")
print(f"{dec} {budget if type(budget) is int and budget > 0 else 0}")
PY
}

run_phase_b() {
    load_snapshot_pin
    stage_local_nvme_caches
    mkdir -p "${WORK_DIR}/receipts" "${WORK_DIR}/reports" "${WORK_DIR}/sentinels" "${WORK_DIR}/telemetry"

    trap handle_termination_signal TERM INT
    trap stop_server EXIT

    local resolved_budget_mode="$THINKING_BUDGET_MODE"
    if [[ "$resolved_budget_mode" == "auto" ]]; then
        if [[ "$ENGINE" == "vllm" ]] && command -v vllm >/dev/null 2>&1; then
            local vllm_help_probe=""
            vllm_help_probe="$(vllm serve --help 2>&1 || true)"
            if [[ "$vllm_help_probe" == *"--help=all"* ]]; then
                local vllm_help_all=""
                vllm_help_all="$(vllm serve --help=all 2>&1 || true)"
                if [[ -n "$vllm_help_all" ]]; then
                    vllm_help_probe="$vllm_help_all"
                fi
            fi
            if [[ "$vllm_help_probe" == *"--reasoning-config"* ]]; then
                resolved_budget_mode="native"
            else
                resolved_budget_mode="off"
            fi
        elif [[ "$ENGINE" == "sglang" ]]; then
            resolved_budget_mode="sglang-custom"
        else
            resolved_budget_mode="native"
        fi
    fi

    local eff_mtp="$MTP_TOKENS"
    local serve_extra=(--tp-size "$TP_SIZE" --reasoning-parser "$REASONING_PARSER")
    if [[ "$resolved_budget_mode" == "vllm-xargs" || "$resolved_budget_mode" == "sglang-custom" ]]; then
        eff_mtp=0
        serve_extra+=(--mtp-tokens 0 --thinking-budget-logits-processor)
    else
        serve_extra+=(--mtp-tokens "$MTP_TOKENS")
    fi
    if [[ "$resolved_budget_mode" == "off" ]]; then
        serve_extra+=(--reasoning-config off)
    fi
    if [[ "$TRUST_REMOTE_CODE" -eq 1 ]]; then
        serve_extra+=(--trust-remote-code)
    fi
    if [[ "$ALLOW_MODEL_DIR_ROOT" -eq 1 ]]; then
        serve_extra+=(--allow-non-snapshot-dir)
    fi

    log "Launching inference server via ${SERVE_SCRIPT} (--engine ${ENGINE}, --engram-mode ${ENGRAM_MODE}, dp=${DP_SIZE}, tp=${TP_SIZE}, mode=${resolved_budget_mode})..."
    TOKENIZERS_PARALLELISM=false bash "$SERVE_SCRIPT" \
        --engine "$ENGINE" \
        --engram-mode "$ENGRAM_MODE" \
        --snapshot-dir "$SNAPSHOT_DIR" \
        --checkpoint "$CHECKPOINT" \
        --host "$HOST" \
        --port "$PORT" \
        --dp-size "$DP_SIZE" \
        "${serve_extra[@]+"${serve_extra[@]}"}" &
    SERVER_PID=$!

    wait_for_server_ready

    local sft_budget_flags=()
    if [[ "$resolved_budget_mode" != "off" && "$SFT_THINKING_BUDGET" -gt 0 ]]; then
        sft_budget_flags=(--thinking-budget "$SFT_THINKING_BUDGET" --thinking-budget-mode "$resolved_budget_mode")
    fi
    local tinygsm_budget_flags=()
    if [[ "$resolved_budget_mode" != "off" && "$TINYGSM_THINKING_BUDGET" -gt 0 ]]; then
        tinygsm_budget_flags=(--thinking-budget "$TINYGSM_THINKING_BUDGET" --thinking-budget-mode "$resolved_budget_mode")
    fi
    local python_synth_budget_flags=()
    if [[ "$resolved_budget_mode" != "off" && "$PYTHON_SYNTH_THINKING_BUDGET" -gt 0 ]]; then
        python_synth_budget_flags=(--thinking-budget "$PYTHON_SYNTH_THINKING_BUDGET" --thinking-budget-mode "$resolved_budget_mode")
    fi
    local pt_budget_flags=()
    if [[ "$resolved_budget_mode" != "off" && "$PT_THINKING_BUDGET" -gt 0 ]]; then
        pt_budget_flags=(--thinking-budget "$PT_THINKING_BUDGET" --thinking-budget-mode "$resolved_budget_mode")
    fi

    # Stage B1: Check suites (False + capped-thinking arms) & SFT thinking A/B gates
    run_scoring_stage "b1_finemath_checked_check" \
        "${WORK_DIR}/checks/finemath_checked_check.jsonl" \
        "${WORK_DIR}/receipts/finemath_checked_check.jsonl"
    if [[ "$PT_THINKING_BUDGET" -gt 0 && -f "${WORK_DIR}/checks/finemath_checked_check_think_true.jsonl" ]]; then
        run_scoring_stage "b1_finemath_checked_check_think_true" \
            "${WORK_DIR}/checks/finemath_checked_check_think_true.jsonl" \
            "${WORK_DIR}/receipts/finemath_checked_check_think_true.jsonl" \
            "${pt_budget_flags[@]+"${pt_budget_flags[@]}"}"
    fi

    run_scoring_stage "b1_finemath_complement_check" \
        "${WORK_DIR}/checks/finemath_complement_check.jsonl" \
        "${WORK_DIR}/receipts/finemath_complement_check.jsonl"
    if [[ "$PT_THINKING_BUDGET" -gt 0 && -f "${WORK_DIR}/checks/finemath_complement_check_think_true.jsonl" ]]; then
        run_scoring_stage "b1_finemath_complement_check_think_true" \
            "${WORK_DIR}/checks/finemath_complement_check_think_true.jsonl" \
            "${WORK_DIR}/receipts/finemath_complement_check_think_true.jsonl" \
            "${pt_budget_flags[@]+"${pt_budget_flags[@]}"}"
    fi

    run_scoring_stage "b1_metamath_check_think_false" \
        "${WORK_DIR}/checks/metamath_check_think_false.jsonl" \
        "${WORK_DIR}/receipts/metamath_check_think_false.jsonl"
    run_scoring_stage "b1_metamath_check_think_true" \
        "${WORK_DIR}/checks/metamath_check_think_true.jsonl" \
        "${WORK_DIR}/receipts/metamath_check_think_true.jsonl" \
        "${sft_budget_flags[@]+"${sft_budget_flags[@]}"}"

    local bench_ap_flags=()
    if [[ -n "$ACTIVE_PARAMS" ]]; then
        bench_ap_flags=(--active-params "$ACTIVE_PARAMS")
    fi

    if [[ ! -f "${WORK_DIR}/sentinels/b1_metamath_ab_gate.done" ]]; then
        CUDA_VISIBLE_DEVICES="" "$CLI_PYTHON" -m scripts.data_audit.qwen_h100_benchmark sft-ab-gate \
            --lane metamath \
            --benchmark "${WORK_DIR}/checks/metamath_check.json" \
            --false-receipt "${WORK_DIR}/receipts/metamath_check_think_false.jsonl" \
            --true-receipt "${WORK_DIR}/receipts/metamath_check_think_true.jsonl" \
            --snapshot-config "${SNAPSHOT_DIR}/config.json" \
            "${bench_ap_flags[@]+"${bench_ap_flags[@]}"}" \
            --out "${WORK_DIR}/reports/metamath_ab_gate.json"
        atomic_write_sentinel "${WORK_DIR}/sentinels/b1_metamath_ab_gate.done" "ok"
    fi

    if [[ -f "${WORK_DIR}/checks/tinygsm_check_think_false.jsonl" ]]; then
        run_scoring_stage "b1_tinygsm_check_think_false" \
            "${WORK_DIR}/checks/tinygsm_check_think_false.jsonl" \
            "${WORK_DIR}/receipts/tinygsm_check_think_false.jsonl"
        run_scoring_stage "b1_tinygsm_check_think_true" \
            "${WORK_DIR}/checks/tinygsm_check_think_true.jsonl" \
            "${WORK_DIR}/receipts/tinygsm_check_think_true.jsonl" \
            "${tinygsm_budget_flags[@]+"${tinygsm_budget_flags[@]}"}"
        if [[ ! -f "${WORK_DIR}/sentinels/b1_tinygsm_ab_gate.done" ]]; then
            CUDA_VISIBLE_DEVICES="" "$CLI_PYTHON" -m scripts.data_audit.qwen_h100_benchmark sft-ab-gate \
                --lane tinygsm \
                --benchmark "${WORK_DIR}/checks/tinygsm_check.json" \
                --false-receipt "${WORK_DIR}/receipts/tinygsm_check_think_false.jsonl" \
                --true-receipt "${WORK_DIR}/receipts/tinygsm_check_think_true.jsonl" \
                --snapshot-config "${SNAPSHOT_DIR}/config.json" \
                "${bench_ap_flags[@]+"${bench_ap_flags[@]}"}" \
                --out "${WORK_DIR}/reports/tinygsm_ab_gate.json"
            atomic_write_sentinel "${WORK_DIR}/sentinels/b1_tinygsm_ab_gate.done" "ok"
        fi
    fi

    if [[ -f "${WORK_DIR}/checks/python_synth_check_think_false.jsonl" ]]; then
        run_scoring_stage "b1_python_synth_check_think_false" \
            "${WORK_DIR}/checks/python_synth_check_think_false.jsonl" \
            "${WORK_DIR}/receipts/python_synth_check_think_false.jsonl"
        run_scoring_stage "b1_python_synth_check_think_true" \
            "${WORK_DIR}/checks/python_synth_check_think_true.jsonl" \
            "${WORK_DIR}/receipts/python_synth_check_think_true.jsonl" \
            "${python_synth_budget_flags[@]+"${python_synth_budget_flags[@]}"}"
        if [[ ! -f "${WORK_DIR}/sentinels/b1_python_synth_ab_gate.done" ]]; then
            CUDA_VISIBLE_DEVICES="" "$CLI_PYTHON" -m scripts.data_audit.qwen_h100_benchmark sft-ab-gate \
                --lane python_synth \
                --benchmark "${WORK_DIR}/checks/python_synth_check.json" \
                --false-receipt "${WORK_DIR}/receipts/python_synth_check_think_false.jsonl" \
                --true-receipt "${WORK_DIR}/receipts/python_synth_check_think_true.jsonl" \
                --snapshot-config "${SNAPSHOT_DIR}/config.json" \
                "${bench_ap_flags[@]+"${bench_ap_flags[@]}"}" \
                --out "${WORK_DIR}/reports/python_synth_ab_gate.json"
            atomic_write_sentinel "${WORK_DIR}/sentinels/b1_python_synth_ab_gate.done" "ok"
        fi
    fi

    # Resolve EFFECTIVE_SFT_MODE (T_T_F_F, T_F_F_F, F_T_F_F, F_F_F_F) from Stage B1 SFT reports
    local tg_sft_code="T" py_sft_code="T"
    if [[ -f "${WORK_DIR}/reports/tinygsm_ab_gate.json" ]]; then
        local tg_rec
        tg_rec="$(read_ab_gate_arm "$RUNNER_PYTHON" "${WORK_DIR}/reports/tinygsm_ab_gate.json" "false")"
        tg_sft_code="$( [[ "$tg_rec" == "true" ]] && echo "T" || echo "F" )"
    fi
    if [[ -f "${WORK_DIR}/reports/python_synth_ab_gate.json" ]]; then
        local py_rec
        py_rec="$(read_ab_gate_arm "$RUNNER_PYTHON" "${WORK_DIR}/reports/python_synth_ab_gate.json" "false")"
        py_sft_code="$( [[ "$py_rec" == "true" ]] && echo "T" || echo "F" )"
    fi
    local EFFECTIVE_SFT_MODE="${tg_sft_code}_${py_sft_code}_F_F"
    log "Resolved Stage B1 EFFECTIVE_SFT_MODE=${EFFECTIVE_SFT_MODE} (SFT_THINKING_BUDGET=${SFT_THINKING_BUDGET}, PT_THINKING_BUDGET=${PT_THINKING_BUDGET})"

    # Stage B2: Hopper micro-benchmark & verdict parity sweep (scaled dynamically to CONCURRENCY & MTP)
    if [[ ! -f "${WORK_DIR}/sentinels/b2_hopper_sweep.done" ]]; then
        local sweep_c1="$CONCURRENCY"
        local sweep_c2=$(( CONCURRENCY * 2 ))
        if [[ "$sweep_c2" -gt 1024 ]]; then
            sweep_c2=1024
        fi
        local sweep_queue="${WORK_DIR}/checks/finemath_checked_check.jsonl"
        local sweep_budget_kv=""
        local sweep_extra=(--num-gpus "$NUM_GPUS" --min-verdict-agreement "$SWEEP_MIN_VERDICT_AGREEMENT")
        if [[ "$PT_THINKING_BUDGET" -gt 0 && "$resolved_budget_mode" != "off" && -f "${WORK_DIR}/checks/finemath_checked_check_think_true.jsonl" ]]; then
            local use_capped_sweep="0"
            if [[ "$PREFER_PT_CAPPED_THINKING" -eq 1 ]]; then
                use_capped_sweep="1"
            elif [[ -f "${WORK_DIR}/receipts/finemath_checked_check.jsonl" ]]; then
                use_capped_sweep="$(
                    "$RUNNER_PYTHON" - "${WORK_DIR}/receipts/finemath_checked_check.jsonl" <<'PY'
import json, sys

total = 0
bad = 0
with open(sys.argv[1], "r", encoding="utf-8") as fh:
    for line in fh:
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        if row.get("event") != "complete":
            continue
        total += 1
        if row.get("status") != "scored":
            bad += 1
print("1" if total > 0 and (bad / total) > 0.05 else "0")
PY
                )"
            fi
            if [[ "$use_capped_sweep" == "1" ]]; then
                sweep_queue="${WORK_DIR}/checks/finemath_checked_check_think_true.jsonl"
                sweep_budget_kv=",thinking_budget=${PT_THINKING_BUDGET}"
                sweep_extra+=(--thinking-budget-mode "$resolved_budget_mode")
                log "Stage B2 sweeping capped-thinking arm (${sweep_queue}, thinking_budget=${PT_THINKING_BUDGET}, mode=${resolved_budget_mode})"
            fi
        fi
        if [[ "$TRUST_REMOTE_CODE" -eq 1 ]]; then
            sweep_extra+=(--trust-remote-code)
        fi
        if [[ "$ALLOW_MODEL_DIR_ROOT" -eq 1 ]]; then
            sweep_extra+=(--allow-model-dir-root)
        fi
        if [[ "$THINKING_KWARG_MODE" != "auto" ]]; then
            sweep_extra+=(
                --thinking-kwarg-mode "$THINKING_KWARG_MODE"
                --reasoning-effort-true "$REASONING_EFFORT_TRUE"
                --reasoning-effort-false "$REASONING_EFFORT_FALSE"
            )
        fi
        if [[ -n "$ACTIVE_PARAMS" ]]; then
            sweep_extra+=(--active-params "$ACTIVE_PARAMS")
        fi
        CUDA_VISIBLE_DEVICES="" "$CLI_PYTHON" -m scripts.data_audit.qwen_h100_benchmark sweep \
            --lane finemath_audit \
            --queue "$sweep_queue" \
            --benchmark "${WORK_DIR}/checks/finemath_checked_check.json" \
            --checkpoint "$CHECKPOINT" --revision "$REVISION" \
            --endpoint "http://${HOST}:${PORT}" \
            --snapshot-config "${SNAPSHOT_DIR}/config.json" \
            --runner-python "$RUNNER_PYTHON" \
            "${sweep_extra[@]}" \
            --sweep "c${sweep_c1}:concurrency=${sweep_c1},kv=auto,mtp=${eff_mtp},structured=0,local_tok=1${sweep_budget_kv}" \
            --sweep "c${sweep_c2}:concurrency=${sweep_c2},kv=auto,mtp=${eff_mtp},structured=0,local_tok=1${sweep_budget_kv}" \
            --out "${WORK_DIR}/reports/hopper_finemath_sweep.json"
        atomic_write_sentinel "${WORK_DIR}/sentinels/b2_hopper_sweep.done" "ok"
    fi

    # Resolve live sweep throughput + MetaMath arm sizing for Stage B2.5 & Stage B3
    local rates_line meas_pre meas_dec mm_think mm_cands
    rates_line="$(
        "$RUNNER_PYTHON" - "${WORK_DIR}/reports/hopper_finemath_sweep.json" "${WORK_DIR}/reports/metamath_ab_gate.json" <<'PY'
import json, os, sys

pre, dec = 88000.0, 8800.0
if os.path.isfile(sys.argv[1]):
    with open(sys.argv[1], "r", encoding="utf-8") as fh:
        sw = json.load(fh)
    tel = sw.get("best_telemetry")
    if not isinstance(tel, dict):
        best = max(sw.get("sweep_results") or [{}], key=lambda r: float((r.get("telemetry") or {}).get("prefill_tok_s", 0.0)))
        tel = best.get("telemetry") or {}
    pre = max(1.0, float(tel.get("prefill_tok_s") or 88000.0))
    dec = max(1.0, float(tel.get("decode_tok_s") or 8800.0))
mm_think = "false"
if os.path.isfile(sys.argv[2]):
    with open(sys.argv[2], "r", encoding="utf-8") as fh:
        mm = json.load(fh)
    rec = (mm.get("gate") or mm).get("recommended_enable_thinking")
    mm_think = "true" if rec is True else "false"
mm_cands = 40000 if (mm_think == "false" or pre >= 90000.0) else 20000
print(f"{pre:.1f} {dec:.1f} {mm_think} {mm_cands}")
PY
    )"
    read -r meas_pre meas_dec mm_think mm_cands <<< "$rates_line"

    # Stage B2.5 (strictly BEFORE Stage B3 pilot!): Sequential PT A/B gate (Lane 3 -> Lane 4) + O(1)-RAM rearm-queue
    local L3_DECISION="false" L3_BUDGET=0
    local L4_DECISION="false" L4_BUDGET=0
    local L3_QUEUE_FILE="${WORK_DIR}/queues/finemath_checked/finemath_checked/finemath_checked_prod.jsonl"
    local L3_MANIFEST_FILE="${WORK_DIR}/queues/finemath_checked/finemath_checked/finemath_checked_manifest.json"
    local comp_manifest="${WORK_DIR}/queues/finemath_complement/finemath_complement/finemath_complement_shard_manifest.json"
    local comp_pilot_q="${WORK_DIR}/queues/finemath_complement/finemath_complement/finemath_complement_shard_pilot.jsonl"

    if [[ "$PT_THINKING_BUDGET" -gt 0 ]]; then
        local pt_ab_common=(
            --thinking-budget "$PT_THINKING_BUDGET"
            --prefill-tok-s "$meas_pre"
            --decode-tok-s "$meas_dec"
            --sft-mode "$EFFECTIVE_SFT_MODE"
            --lane5-candidates "$mm_cands"
            --max-wall-hours 22.0
            --num-gpus "$NUM_GPUS"
            --snapshot-config "${SNAPSHOT_DIR}/config.json"
        )
        if [[ "$resolved_budget_mode" != "off" && "$SFT_THINKING_BUDGET" -gt 0 ]]; then
            pt_ab_common+=(--sft-thinking-budget "$SFT_THINKING_BUDGET")
        fi
        if [[ -n "$ACTIVE_PARAMS" ]]; then
            pt_ab_common+=(--active-params "$ACTIVE_PARAMS")
        fi
        if [[ "$mm_think" == "true" ]]; then
            pt_ab_common+=(--lane5-enable-thinking)
        fi
        if [[ "$PREFER_PT_CAPPED_THINKING" -eq 1 ]]; then
            pt_ab_common+=(--prefer-capped-thinking)
        fi

        # 1. Lane 3 FIRST
        if [[ -f "${WORK_DIR}/checks/finemath_checked_check.json" && -f "${WORK_DIR}/receipts/finemath_checked_check_think_true.jsonl" ]]; then
            if [[ ! -f "${WORK_DIR}/sentinels/b2p5_finemath_checked_pt_ab_gate.done" ]]; then
                CUDA_VISIBLE_DEVICES="" "$CLI_PYTHON" -m scripts.data_audit.qwen_h100_benchmark pt-ab-gate \
                    --lane finemath_audit \
                    --benchmark "${WORK_DIR}/checks/finemath_checked_check.json" \
                    --false-receipt "${WORK_DIR}/receipts/finemath_checked_check.jsonl" \
                    --capped-receipt "${WORK_DIR}/receipts/finemath_checked_check_think_true.jsonl" \
                    "${pt_ab_common[@]}" \
                    --out "${WORK_DIR}/reports/finemath_checked_pt_ab_gate.json"
                atomic_write_sentinel "${WORK_DIR}/sentinels/b2p5_finemath_checked_pt_ab_gate.done" "ok"
            fi
            read -r L3_DECISION L3_BUDGET <<< "$(read_pt_ab_gate_decision "$RUNNER_PYTHON" "${WORK_DIR}/reports/finemath_checked_pt_ab_gate.json")"
            log "Stage B2.5 Lane 3 PT A/B decision: ${L3_DECISION} (budget=${L3_BUDGET})"
            if [[ "$L3_DECISION" == "capped_thinking" ]]; then
                local l3_cap_comp=$(( L3_BUDGET + 128 ))
                if [[ "$l3_cap_comp" -lt 256 ]]; then
                    l3_cap_comp=256
                fi
                if [[ ! -f "${WORK_DIR}/sentinels/b2p5_finemath_checked_rearm.done" ]]; then
                    if [[ -f "$L3_MANIFEST_FILE" ]]; then
                        CUDA_VISIBLE_DEVICES="" "$CLI_PYTHON" -m scripts.data_audit.qwen_prepack_cli rearm-queue \
                            --in-manifest "$L3_MANIFEST_FILE" \
                            --out-dir "${WORK_DIR}/queues/finemath_checked_capped" \
                            --enable-thinking true \
                            --max-completion-tokens "$l3_cap_comp" >/dev/null
                    else
                        CUDA_VISIBLE_DEVICES="" "$CLI_PYTHON" -m scripts.data_audit.qwen_prepack_cli rearm-queue \
                            --in-queue "$L3_QUEUE_FILE" \
                            --out-dir "${WORK_DIR}/queues/finemath_checked_capped" \
                            --enable-thinking true \
                            --max-completion-tokens "$l3_cap_comp" >/dev/null
                    fi
                    atomic_write_sentinel "${WORK_DIR}/sentinels/b2p5_finemath_checked_rearm.done" "ok"
                fi
                L3_QUEUE_FILE="${WORK_DIR}/queues/finemath_checked_capped/finemath_checked_prod.jsonl"
            fi
        fi

        # 2. Lane 4 SECOND (conditioned on Lane 3's decided budget!)
        if [[ -f "${WORK_DIR}/checks/finemath_complement_check.json" && -f "${WORK_DIR}/receipts/finemath_complement_check_think_true.jsonl" ]]; then
            local l4_pt_ab_extra=()
            if [[ "$L3_BUDGET" -gt 0 ]]; then
                l4_pt_ab_extra=(--lane3-thinking-budget "$L3_BUDGET")
            fi
            if [[ ! -f "${WORK_DIR}/sentinels/b2p5_finemath_complement_pt_ab_gate.done" ]]; then
                CUDA_VISIBLE_DEVICES="" "$CLI_PYTHON" -m scripts.data_audit.qwen_h100_benchmark pt-ab-gate \
                    --lane finemath_complement \
                    --benchmark "${WORK_DIR}/checks/finemath_complement_check.json" \
                    --false-receipt "${WORK_DIR}/receipts/finemath_complement_check.jsonl" \
                    --capped-receipt "${WORK_DIR}/receipts/finemath_complement_check_think_true.jsonl" \
                    "${pt_ab_common[@]}" \
                    "${l4_pt_ab_extra[@]+"${l4_pt_ab_extra[@]}"}" \
                    --out "${WORK_DIR}/reports/finemath_complement_pt_ab_gate.json"
                atomic_write_sentinel "${WORK_DIR}/sentinels/b2p5_finemath_complement_pt_ab_gate.done" "ok"
            fi
            read -r L4_DECISION L4_BUDGET <<< "$(read_pt_ab_gate_decision "$RUNNER_PYTHON" "${WORK_DIR}/reports/finemath_complement_pt_ab_gate.json")"
            log "Stage B2.5 Lane 4 PT A/B decision: ${L4_DECISION} (budget=${L4_BUDGET}, conditioned on L3_BUDGET=${L3_BUDGET})"
            if [[ "$L4_DECISION" == "capped_thinking" ]]; then
                local l4_cap_comp=$(( L4_BUDGET + 128 ))
                if [[ "$l4_cap_comp" -lt 256 ]]; then
                    l4_cap_comp=256
                fi
                if [[ ! -f "${WORK_DIR}/sentinels/b2p5_finemath_complement_rearm.done" ]]; then
                    CUDA_VISIBLE_DEVICES="" "$CLI_PYTHON" -m scripts.data_audit.qwen_prepack_cli rearm-queue \
                        --in-manifest "$comp_manifest" \
                        --out-dir "${WORK_DIR}/queues/finemath_complement_capped" \
                        --enable-thinking true \
                        --max-completion-tokens "$l4_cap_comp" >/dev/null
                    atomic_write_sentinel "${WORK_DIR}/sentinels/b2p5_finemath_complement_rearm.done" "ok"
                fi
                comp_manifest="${WORK_DIR}/queues/finemath_complement_capped/finemath_complement_shard_manifest.json"
                comp_pilot_q="${WORK_DIR}/queues/finemath_complement_capped/finemath_complement_shard_pilot.jsonl"
            fi
        fi
    fi

    # Stage B3: Lane 4 1,000-doc pilot scoring + complement-pilot decision
    local l4_budget_flags=()
    if [[ "$resolved_budget_mode" != "off" && "$L4_BUDGET" -gt 0 ]]; then
        l4_budget_flags=(--thinking-budget "$L4_BUDGET" --thinking-budget-mode "$resolved_budget_mode")
    fi
    if [[ "$L4_DECISION" == "fallback_deterministic" ]]; then
        log "Lane 4 fell back to deterministic in Stage B2.5; skipping Stage B3 pilot scoring."
        if [[ ! -f "${WORK_DIR}/sentinels/b3_complement_pilot_decision.done" ]]; then
            "$RUNNER_PYTHON" - "${WORK_DIR}/reports/complement_pilot_decision.json" "$mm_cands" <<'PY'
import json, sys

out_path, mm_cands = sys.argv[1], int(sys.argv[2])
payload = {
    "command": "complement-pilot",
    "pilot_decision": {
        "enable_lane4": False,
        "fallback_reasons": ["lane4_pt_ab_gate_fallback_deterministic"],
        "five_lane_projection": {"lane5_candidates": mm_cands},
    },
}
with open(out_path, "w", encoding="utf-8") as fh:
    json.dump(payload, fh, indent=2, sort_keys=True)
    fh.write("\n")
PY
            atomic_write_sentinel "${WORK_DIR}/sentinels/b3_complement_pilot_decision.done" "ok"
        fi
    else
        run_scoring_stage "b3_finemath_complement_pilot" \
            "$comp_pilot_q" \
            "${WORK_DIR}/receipts/finemath_complement_pilot_1k.jsonl" \
            "${l4_budget_flags[@]+"${l4_budget_flags[@]}"}"

        if [[ ! -f "${WORK_DIR}/sentinels/b3_complement_pilot_decision.done" ]]; then
            local l5_flags=(--lane5-candidates "$mm_cands")
            if [[ "$mm_think" == "true" ]]; then
                l5_flags+=(--lane5-enable-thinking)
            fi
            local pilot_budget_flags=()
            if [[ "$resolved_budget_mode" != "off" && "$SFT_THINKING_BUDGET" -gt 0 ]]; then
                pilot_budget_flags+=(--sft-thinking-budget "$SFT_THINKING_BUDGET")
            fi
            if [[ "$resolved_budget_mode" != "off" && "$L3_BUDGET" -gt 0 ]]; then
                pilot_budget_flags+=(--lane3-thinking-budget "$L3_BUDGET")
            fi
            if [[ "$resolved_budget_mode" != "off" && "$L4_BUDGET" -gt 0 ]]; then
                pilot_budget_flags+=(--lane4-thinking-budget "$L4_BUDGET")
            fi
            CUDA_VISIBLE_DEVICES="" "$CLI_PYTHON" -m scripts.data_audit.qwen_h100_benchmark complement-pilot \
                --prefill-tok-s "$meas_pre" \
                --decode-tok-s "$meas_dec" \
                --mean-bpe 1556.09 \
                --pilot-receipt "${WORK_DIR}/receipts/finemath_complement_pilot_1k.jsonl" \
                --sft-mode "$EFFECTIVE_SFT_MODE" \
                "${l5_flags[@]}" \
                "${pilot_budget_flags[@]+"${pilot_budget_flags[@]}"}" \
                --max-wall-hours 22.0 \
                --num-gpus "$NUM_GPUS" \
                --snapshot-config "${SNAPSHOT_DIR}/config.json" \
                "${bench_ap_flags[@]+"${bench_ap_flags[@]}"}" \
                --out "${WORK_DIR}/reports/complement_pilot_decision.json"
            atomic_write_sentinel "${WORK_DIR}/sentinels/b3_complement_pilot_decision.done" "ok"
        fi
    fi

    # Stage B4: Production scoring for Lanes 1, 2 (optional), 5, and 3
    if [[ -f "${WORK_DIR}/reports/tinygsm_ab_gate.json" ]]; then
        local tg_arm
        tg_arm="$(read_ab_gate_arm "$RUNNER_PYTHON" "${WORK_DIR}/reports/tinygsm_ab_gate.json" "skip")"
        if [[ "$tg_arm" != "skip" && -f "${WORK_DIR}/queues/tinygsm_think_${tg_arm}/tinygsm_prod.jsonl" ]]; then
            local tg_flags=()
            if [[ "$tg_arm" == "true" && "${#tinygsm_budget_flags[@]}" -gt 0 ]]; then
                tg_flags=("${tinygsm_budget_flags[@]}")
            fi
            run_scoring_stage "b4_tinygsm_prod" \
                "${WORK_DIR}/queues/tinygsm_think_${tg_arm}/tinygsm_prod.jsonl" \
                "${WORK_DIR}/receipts/tinygsm_prod.jsonl" \
                "${tg_flags[@]+"${tg_flags[@]}"}"
        fi
    fi

    if [[ -f "${WORK_DIR}/reports/python_synth_ab_gate.json" ]]; then
        local py_arm
        py_arm="$(read_ab_gate_arm "$RUNNER_PYTHON" "${WORK_DIR}/reports/python_synth_ab_gate.json" "skip")"
        if [[ "$py_arm" != "skip" && -f "${WORK_DIR}/queues/python_synth_think_${py_arm}/python_synth_prod.jsonl" ]]; then
            local py_flags=()
            if [[ "$py_arm" == "true" && "${#python_synth_budget_flags[@]}" -gt 0 ]]; then
                py_flags=("${python_synth_budget_flags[@]}")
            fi
            run_scoring_stage "b4_python_synth_prod" \
                "${WORK_DIR}/queues/python_synth_think_${py_arm}/python_synth_prod.jsonl" \
                "${WORK_DIR}/receipts/python_synth_prod.jsonl" \
                "${py_flags[@]+"${py_flags[@]}"}"
        fi
    fi

    local mm_choice mm_q_dir mm_q_file
    mm_choice="$(
        "$RUNNER_PYTHON" - "${WORK_DIR}/reports/metamath_ab_gate.json" "${WORK_DIR}/reports/complement_pilot_decision.json" <<'PY'
import json, sys

with open(sys.argv[1], "r", encoding="utf-8") as fh:
    mm = json.load(fh)
rec = (mm.get("gate") or mm).get("recommended_enable_thinking")
if rec is None:
    print("skip")
elif rec is False:
    print("40k_false")
else:
    with open(sys.argv[2], "r", encoding="utf-8") as fh:
        pilot = json.load(fh)
    l5 = ((pilot.get("pilot_decision") or {}).get("five_lane_projection") or {}).get("lane5_candidates", 40000)
    print("20k_true" if int(l5) <= 20500 else "40k_true")
PY
    )"
    if [[ "$mm_choice" != "skip" ]]; then
        local mm_flags=()
        case "$mm_choice" in
            40k_false)
                mm_q_dir="${WORK_DIR}/queues/metamath_40k_think_false/metamath"
                mm_q_file="${mm_q_dir}/metamath_prod_think_false.jsonl"
                ;;
            40k_true)
                mm_q_dir="${WORK_DIR}/queues/metamath_40k_think_true/metamath"
                mm_q_file="${mm_q_dir}/metamath_prod_think_true.jsonl"
                if [[ "${#sft_budget_flags[@]}" -gt 0 ]]; then
                    mm_flags=("${sft_budget_flags[@]}")
                fi
                ;;
            20k_true)
                mm_q_dir="${WORK_DIR}/queues/metamath_20k_think_true/metamath"
                mm_q_file="${mm_q_dir}/metamath_prod_think_true.jsonl"
                if [[ "${#sft_budget_flags[@]}" -gt 0 ]]; then
                    mm_flags=("${sft_budget_flags[@]}")
                fi
                ;;
        esac
        printf '%s\n' "${mm_q_dir}/metamath_metadata.jsonl" > "${WORK_DIR}/reports/metamath_selected_metadata_path.txt"
        run_scoring_stage "b4_metamath_prod" "$mm_q_file" "${WORK_DIR}/receipts/metamath_prod.jsonl" \
            "${mm_flags[@]+"${mm_flags[@]}"}"
    fi

    if [[ "$L3_DECISION" == "fallback_deterministic" ]]; then
        log "Lane 3 fell back to deterministic in Stage B2.5; skipping Stage B4 finemath_checked production scoring."
    else
        local l3_budget_flags=()
        if [[ "$resolved_budget_mode" != "off" && "$L3_BUDGET" -gt 0 ]]; then
            l3_budget_flags=(--thinking-budget "$L3_BUDGET" --thinking-budget-mode "$resolved_budget_mode")
        fi
        run_scoring_stage "b4_finemath_checked_prod" \
            "$L3_QUEUE_FILE" \
            "${WORK_DIR}/receipts/finemath_checked_prod.jsonl" \
            "${l3_budget_flags[@]+"${l3_budget_flags[@]}"}"
    fi

    # Stage B5: Lane 4 sharded production scoring (if complement-pilot enabled Lane 4)
    local enable_l4="false"
    if [[ "$L4_DECISION" != "fallback_deterministic" ]]; then
        enable_l4="$(
            "$RUNNER_PYTHON" - "${WORK_DIR}/reports/complement_pilot_decision.json" <<'PY'
import json, sys

with open(sys.argv[1], "r", encoding="utf-8") as fh:
    d = json.load(fh)
print("true" if (d.get("pilot_decision") or d).get("enable_lane4") else "false")
PY
        )"
    fi
    if [[ "$enable_l4" == "true" ]]; then
        log "Lane 4 enabled by complement-pilot (decision=${L4_DECISION}, budget=${L4_BUDGET}); executing Stage B5 sharded scoring..."
        while IFS=$'\t' read -r s_idx s_path; do
            [[ -z "$s_path" ]] && continue
            run_scoring_stage "b5_finemath_complement_shard_${s_idx}" \
                "$s_path" \
                "${WORK_DIR}/receipts/finemath_complement_shard_${s_idx}.jsonl" \
                "${l4_budget_flags[@]+"${l4_budget_flags[@]}"}"
        done < <(
            "$RUNNER_PYTHON" - "$comp_manifest" <<'PY'
import json, sys

with open(sys.argv[1], "r", encoding="utf-8") as fh:
    m = json.load(fh)
for entry in m.get("shards") or []:
    print(f"{int(entry['shard_index']):02d}\t{entry['path']}")
PY
        )
    else
        log "Lane 4 disabled by complement-pilot or Stage B2.5 fallback; skipping Stage B5."
    fi

    atomic_write_sentinel "${WORK_DIR}/sentinels/phase_b.done" "ok $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    log "Phase B complete."
}

# ===========================================================================
# PHASE C: CPU-only compile (0.00 GPUh)
# ===========================================================================
run_phase_c() {
    load_snapshot_pin
    log "Starting Phase C (compile allowlists, final_pt.json & final_sft.json)..."

    local l3_win_chk="${WORK_DIR}/receipts/finemath_checked_check.jsonl"
    local l3_ab_chk=""
    if [[ -f "${WORK_DIR}/reports/finemath_checked_pt_ab_gate.json" ]]; then
        local l3_dec _l3_b
        read -r l3_dec _l3_b <<< "$(read_pt_ab_gate_decision "$CLI_PYTHON" "${WORK_DIR}/reports/finemath_checked_pt_ab_gate.json")"
        if [[ "$l3_dec" == "capped_thinking" ]]; then
            l3_win_chk="${WORK_DIR}/receipts/finemath_checked_check_think_true.jsonl"
            l3_ab_chk="${WORK_DIR}/receipts/finemath_checked_check.jsonl"
        elif [[ -f "${WORK_DIR}/receipts/finemath_checked_check_think_true.jsonl" ]]; then
            l3_ab_chk="${WORK_DIR}/receipts/finemath_checked_check_think_true.jsonl"
        fi
    elif [[ -f "${WORK_DIR}/receipts/finemath_checked_check_think_true.jsonl" ]]; then
        l3_ab_chk="${WORK_DIR}/receipts/finemath_checked_check_think_true.jsonl"
    fi

    local l4_win_chk="${WORK_DIR}/receipts/finemath_complement_check.jsonl"
    local l4_ab_chk=""
    if [[ -f "${WORK_DIR}/reports/finemath_complement_pt_ab_gate.json" ]]; then
        local l4_dec _l4_b
        read -r l4_dec _l4_b <<< "$(read_pt_ab_gate_decision "$CLI_PYTHON" "${WORK_DIR}/reports/finemath_complement_pt_ab_gate.json")"
        if [[ "$l4_dec" == "capped_thinking" ]]; then
            l4_win_chk="${WORK_DIR}/receipts/finemath_complement_check_think_true.jsonl"
            l4_ab_chk="${WORK_DIR}/receipts/finemath_complement_check.jsonl"
        elif [[ -f "${WORK_DIR}/receipts/finemath_complement_check_think_true.jsonl" ]]; then
            l4_ab_chk="${WORK_DIR}/receipts/finemath_complement_check_think_true.jsonl"
        fi
    elif [[ -f "${WORK_DIR}/receipts/finemath_complement_check_think_true.jsonl" ]]; then
        l4_ab_chk="${WORK_DIR}/receipts/finemath_complement_check_think_true.jsonl"
    fi

    local cmd=(
        "$CLI_PYTHON" -m scripts.data_audit.qwen_prepack_cli compile
        --out-dir "${WORK_DIR}/compiled"
        --snapshot-config "${SNAPSHOT_DIR}/config.json"
        --finemath-checked-benchmark "${WORK_DIR}/checks/finemath_checked_check.json"
        --finemath-checked-check-receipt "$l3_win_chk"
        --finemath-checked-metadata "${WORK_DIR}/queues/finemath_checked/finemath_checked/finemath_checked_metadata.jsonl"
        --finemath-checked-target-tokens 458898801
        --finemath-complement-benchmark "${WORK_DIR}/checks/finemath_complement_check.json"
        --finemath-complement-check-receipt "$l4_win_chk"
        --finemath-complement-metadata "${WORK_DIR}/queues/finemath_complement/finemath_complement/finemath_complement_shard_metadata.jsonl"
        --finemath-complement-target-tokens 994280735
        --complement-pilot-report "${WORK_DIR}/reports/complement_pilot_decision.json"
    )
    if [[ -n "$ACTIVE_PARAMS" ]]; then
        cmd+=(--active-params "$ACTIVE_PARAMS")
    fi
    if [[ -n "$l3_ab_chk" && -f "$l3_ab_chk" ]]; then
        cmd+=(--finemath-checked-ab-check-receipt "$l3_ab_chk")
    fi
    if [[ -f "${WORK_DIR}/receipts/finemath_checked_prod.jsonl" ]]; then
        cmd+=(--finemath-checked-prod-receipt "${WORK_DIR}/receipts/finemath_checked_prod.jsonl")
    fi
    if [[ -n "$l4_ab_chk" && -f "$l4_ab_chk" ]]; then
        cmd+=(--finemath-complement-ab-check-receipt "$l4_ab_chk")
    fi
    if [[ -f "${WORK_DIR}/receipts/finemath_complement_pilot_1k.jsonl" ]]; then
        cmd+=(--finemath-complement-pilot-receipt "${WORK_DIR}/receipts/finemath_complement_pilot_1k.jsonl")
    fi

    shopt -s nullglob
    local r
    for r in "${WORK_DIR}"/receipts/finemath_complement_shard_*.jsonl; do
        cmd+=(--finemath-complement-prod-receipt "$r")
    done
    shopt -u nullglob

    # Wire Lane 5 MetaMathQA winner vs opposite arm
    if [[ -f "${WORK_DIR}/reports/metamath_ab_gate.json" && -f "${WORK_DIR}/receipts/metamath_prod.jsonl" ]]; then
        local mm_win mm_opp mm_meta
        mm_win="$(read_ab_gate_arm "$CLI_PYTHON" "${WORK_DIR}/reports/metamath_ab_gate.json" "false")"
        mm_opp="$( [[ "$mm_win" == "true" ]] && echo "false" || echo "true" )"
        mm_meta="$(cat "${WORK_DIR}/reports/metamath_selected_metadata_path.txt")"
        cmd+=(
            --metamath-check-benchmark "${WORK_DIR}/checks/metamath_check.json"
            --metamath-check-receipt "${WORK_DIR}/receipts/metamath_check_think_${mm_win}.jsonl"
            --metamath-ab-check-receipt "${WORK_DIR}/receipts/metamath_check_think_${mm_opp}.jsonl"
            --metamath-prod-receipt "${WORK_DIR}/receipts/metamath_prod.jsonl"
            --metamath-metadata "$mm_meta"
        )
    fi

    # Optional Lane 1 TinyGSM
    if [[ -f "${WORK_DIR}/reports/tinygsm_ab_gate.json" && -f "${WORK_DIR}/receipts/tinygsm_prod.jsonl" ]]; then
        local tg_win tg_opp
        tg_win="$(read_ab_gate_arm "$CLI_PYTHON" "${WORK_DIR}/reports/tinygsm_ab_gate.json" "false")"
        tg_opp="$( [[ "$tg_win" == "true" ]] && echo "false" || echo "true" )"
        cmd+=(
            --tinygsm-check-benchmark "${WORK_DIR}/checks/tinygsm_check.json"
            --tinygsm-check-receipt "${WORK_DIR}/receipts/tinygsm_check_think_${tg_win}.jsonl"
            --tinygsm-ab-check-receipt "${WORK_DIR}/receipts/tinygsm_check_think_${tg_opp}.jsonl"
            --tinygsm-prod-receipt "${WORK_DIR}/receipts/tinygsm_prod.jsonl"
            --tinygsm-metadata "${WORK_DIR}/queues/tinygsm_metadata.jsonl"
        )
    fi

    # Optional Lane 2 Python-Synth
    if [[ -f "${WORK_DIR}/reports/python_synth_ab_gate.json" && -f "${WORK_DIR}/receipts/python_synth_prod.jsonl" ]]; then
        local py_win py_opp
        py_win="$(read_ab_gate_arm "$CLI_PYTHON" "${WORK_DIR}/reports/python_synth_ab_gate.json" "false")"
        py_opp="$( [[ "$py_win" == "true" ]] && echo "false" || echo "true" )"
        cmd+=(
            --python-synth-check-benchmark "${WORK_DIR}/checks/python_synth_check.json"
            --python-synth-check-receipt "${WORK_DIR}/receipts/python_synth_check_think_${py_win}.jsonl"
            --python-synth-ab-check-receipt "${WORK_DIR}/receipts/python_synth_check_think_${py_opp}.jsonl"
            --python-synth-prod-receipt "${WORK_DIR}/receipts/python_synth_prod.jsonl"
            --python-synth-metadata "${WORK_DIR}/queues/python_synth_metadata.jsonl"
            --smoltalk-target 11850 --magicoder-target 3650
        )
    fi

    CUDA_VISIBLE_DEVICES="" "${cmd[@]}"
    atomic_write_sentinel "${WORK_DIR}/sentinels/phase_c.done" "ok $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    log "Phase C complete -> ${WORK_DIR}/compiled"
}

case "$PHASE" in
    phase-a) run_phase_a ;;
    phase-b) run_phase_b ;;
    phase-c) run_phase_c ;;
esac
