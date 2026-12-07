#!/usr/bin/env bash
# Production 4xH200-141GB / 4xH100-80GB (sm_90) lossless/near-lossless Qwen4-35B-A3B-FP8 launcher.
#
# Primary engine: vLLM Day-0 Qwen4 (`vllm/vllm-openai:qwen4`) in DP=4, TP=1 with:
#   - Auto H200 HBM3e Engram residency (`--engram-mode auto`: GPU-resident `{"cpu_offload":false}`
#     when min detected VRAM >= 120,000 MiB, auto-tuning MAX_NUM_SEQS=512 & MAX_NUM_BATCHED_TOKENS=32768),
#   - Shared CPU-offloaded FP8 Engram table on 80GB H100 (`{"cpu_offload":true,"dp_shared_memory":true}`,
#     20.5 GB single copy in /dev/shm),
#   - 39.7 GB/GPU weights, FlashInfer/DeepGEMM Hopper kernels, prefix caching,
#     chunked prefill, FP8 indexer KV, and lossless greedy MTP (k=3).
# Runner-up engine: SGLang Day-0 Qwen4 (`--engine sglang`) with `--no-ple-offload-embedding` (H200)
#   or `--ple-offload-embedding` (H100), FlashInfer GDN/QSA, `--qsa-indexer-dtype fp8_e4m3`, and NEXTN / DFlash2.
#
# Examples:
#   bash runs/qwen_h100_serve.sh --snapshot-dir /models/Qwen4-35B-A3B-FP8/snapshots/<40-hex-rev>
#   bash runs/qwen_h100_serve.sh --engram-mode auto --engine vllm --kv-cache-dtype auto --mtp-tokens 3 \
#       --snapshot-dir /models/Qwen4-35B-A3B-FP8/snapshots/<40-hex-rev>
#   bash runs/qwen_h100_serve.sh --engine sglang --snapshot-dir /models/.../snapshots/<40-hex-rev>
#   bash runs/qwen_h100_serve.sh --dry-run --skip-preflight \
#       --snapshot-dir /models/Qwen4-35B-A3B-FP8/snapshots/0123456789abcdef0123456789abcdef01234567

set -euo pipefail

ENGINE="vllm"
SNAPSHOT_DIR=""
CHECKPOINT="Qwen/Qwen4-35B-A3B-FP8"
REVISION_OVERRIDE=""
HOST="127.0.0.1"
PORT=8000
DP_SIZE=4
TP_SIZE=1
API_SERVER_COUNT=4
USER_SET_API_SERVER_COUNT=0
MAX_MODEL_LEN=4096
GPU_MEM_UTIL="0.92"
MAX_NUM_SEQS=256
MAX_NUM_BATCHED_TOKENS=16384
USER_SET_MAX_NUM_SEQS=0
USER_SET_MAX_BATCHED=0
KV_CACHE_DTYPE="auto"
QUANTIZATION="auto"
MTP_TOKENS=3
DFLASH2_MODEL=""
REASONING_PARSER="qwen4"
REASONING_CONFIG="auto"
RESOLVED_REASONING_CONFIG=""
RESOLVED_REASONING_CONFIG_LABEL=""
THINKING_BUDGET_LP=0
ENGRAM_MODE="auto"
RESOLVED_ENGRAM_MODE=""
TRUST_REMOTE_CODE=0
ALLOW_NON_SNAPSHOT_DIR=0
VLLM_HELP_TEXT=""
VLLM_HELP_CAPTURED=0
MIN_DETECTED_VRAM_MIB=0
MULTI_REPLICA=0
DRY_RUN=0
SKIP_PREFLIGHT=0
MIN_SHM_GB=25
MIN_SHM_GPU_GB=4
MIN_RAM_GB=48
MIN_VRAM_MIB=76000
H200_VRAM_THRESHOLD_MIB=120000
CGROUP_ROOT="${CGROUP_ROOT:-/sys/fs/cgroup}"

usage() {
    cat <<'EOF'
Usage: bash runs/qwen_h100_serve.sh --snapshot-dir <.../snapshots/<40-hex-rev>> [options]

Required:
  --snapshot-dir PATH            Pinned local HF snapshot ending in /snapshots/<40-hex-revision>

Options:
  --engine vllm|sglang           Inference engine (default: vllm)
  --engram-mode auto|gpu|cpu|off Engram table placement: auto (gpu on >=120GiB H200 FP8, cpu on 80GiB H100 or BF16), gpu, cpu, or off (default: auto)
  --checkpoint NS/MODEL          Model alias prefix (default: Qwen/Qwen4-35B-A3B-FP8)
  --revision HEX40               Optional 40-hex revision pin when using --allow-non-snapshot-dir
  --allow-non-snapshot-dir       Allow direct local model dir without /snapshots/<40-hex> (requires config.json)
  --host IP                      Bind address (default: 127.0.0.1)
  --port PORT                    Base TCP port (default: 8000)
  --dp-size N                    Data-parallel replicas (default: 4)
  --tp-size N                    Tensor-parallel size per replica (default: 1)
  --api-server-count N           vLLM frontend API server workers (default: DP_SIZE)
  --max-model-len N              Context cap (default: 4096)
  --gpu-memory-utilization F     GPU VRAM fraction (default: 0.92)
  --max-num-seqs N               Max concurrent sequences per DP rank (default: 256 cpu / 512 gpu)
  --max-num-batched-tokens N     Max batched prefill+decode tokens per rank (default: 16384 cpu / 32768 gpu)
  --kv-cache-dtype auto|nvfp4|fp8 KV cache dtype sweep knob (default: auto)
  --quantization auto|none|fp8   Explicit quantization flag (default: auto = omit)
  --mtp-tokens 0|1|2|3           Lossless MTP speculative depth; 0 disables (default: 3)
  --dflash2-model PATH           Optional SGLang DFlash2 draft model path (sglang only)
  --reasoning-parser NAME|off    Reasoning parser name or 'off' to omit (default: qwen4)
  --reasoning-config JSON|auto|off
                                 vLLM --reasoning-config JSON for native thinking_token_budget (default: auto)
  --trust-remote-code            Pass --trust-remote-code to vLLM/SGLang (auto-enabled when DRY_RUN=0 and encoding_*.py exists)
  --thinking-budget-logits-processor
                                 Enable optional Tier-3 thinking-budget logits processor (requires --mtp-tokens 0)
  --multi-replica                Launch DP_SIZE independent TP=1 processes on ports PORT..PORT+N-1
  --dry-run                      Print resolved launch command(s) without executing
  --skip-preflight               Skip nvidia-smi / RAM / /dev/shm checks (for non-GPU dry runs)
  -h, --help                     Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --engine) ENGINE="${2:?missing value for --engine}"; shift 2 ;;
        --engram-mode) ENGRAM_MODE="${2:?missing value for --engram-mode}"; shift 2 ;;
        --snapshot-dir) SNAPSHOT_DIR="${2:?missing value for --snapshot-dir}"; shift 2 ;;
        --checkpoint) CHECKPOINT="${2:?missing value for --checkpoint}"; shift 2 ;;
        --revision) REVISION_OVERRIDE="${2:?missing value for --revision}"; shift 2 ;;
        --allow-non-snapshot-dir) ALLOW_NON_SNAPSHOT_DIR=1; shift ;;
        --host) HOST="${2:?missing value for --host}"; shift 2 ;;
        --port) PORT="${2:?missing value for --port}"; shift 2 ;;
        --dp-size) DP_SIZE="${2:?missing value for --dp-size}"; shift 2 ;;
        --tp-size) TP_SIZE="${2:?missing value for --tp-size}"; shift 2 ;;
        --api-server-count) API_SERVER_COUNT="${2:?missing value for --api-server-count}"; USER_SET_API_SERVER_COUNT=1; shift 2 ;;
        --max-model-len) MAX_MODEL_LEN="${2:?missing value for --max-model-len}"; shift 2 ;;
        --gpu-memory-utilization) GPU_MEM_UTIL="${2:?missing value for --gpu-memory-utilization}"; shift 2 ;;
        --max-num-seqs) MAX_NUM_SEQS="${2:?missing value for --max-num-seqs}"; USER_SET_MAX_NUM_SEQS=1; shift 2 ;;
        --max-num-batched-tokens) MAX_NUM_BATCHED_TOKENS="${2:?missing value for --max-num-batched-tokens}"; USER_SET_MAX_BATCHED=1; shift 2 ;;
        --kv-cache-dtype) KV_CACHE_DTYPE="${2:?missing value for --kv-cache-dtype}"; shift 2 ;;
        --quantization) QUANTIZATION="${2:?missing value for --quantization}"; shift 2 ;;
        --mtp-tokens) MTP_TOKENS="${2:?missing value for --mtp-tokens}"; shift 2 ;;
        --dflash2-model) DFLASH2_MODEL="${2:?missing value for --dflash2-model}"; shift 2 ;;
        --reasoning-parser) REASONING_PARSER="${2:?missing value for --reasoning-parser}"; shift 2 ;;
        --reasoning-config) REASONING_CONFIG="${2:?missing value for --reasoning-config}"; shift 2 ;;
        --trust-remote-code) TRUST_REMOTE_CODE=1; shift ;;
        --thinking-budget-logits-processor) THINKING_BUDGET_LP=1; shift ;;
        --multi-replica) MULTI_REPLICA=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        --skip-preflight) SKIP_PREFLIGHT=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

case "$ENGINE" in
    vllm|sglang) ;;
    *) echo "ERROR: --engine must be 'vllm' or 'sglang' (got '$ENGINE')" >&2; exit 2 ;;
esac

case "$ENGRAM_MODE" in
    auto|gpu|cpu|off) ;;
    *) echo "ERROR: --engram-mode must be 'auto', 'gpu', 'cpu', or 'off' (got '$ENGRAM_MODE')" >&2; exit 2 ;;
esac

case "$KV_CACHE_DTYPE" in
    auto|nvfp4|fp8) ;;
    *) echo "ERROR: --kv-cache-dtype must be auto, nvfp4, or fp8 (got '$KV_CACHE_DTYPE')" >&2; exit 2 ;;
esac

case "$QUANTIZATION" in
    auto|none|fp8) ;;
    *) echo "ERROR: --quantization must be auto, none, or fp8 (got '$QUANTIZATION')" >&2; exit 2 ;;
esac

if [[ -z "$REASONING_PARSER" ]]; then
    echo "ERROR: --reasoning-parser must be a parser name or 'off'." >&2
    exit 2
fi

case "$MTP_TOKENS" in
    0|1|2|3) ;;
    *) echo "ERROR: --mtp-tokens must be 0, 1, 2, or 3 (got '$MTP_TOKENS')" >&2; exit 2 ;;
esac

require_positive_int() {
    local flag="$1"
    local val="$2"
    if [[ ! "$val" =~ ^[1-9][0-9]*$ ]]; then
        echo "ERROR: ${flag} must be a positive integer (got '${val}')." >&2
        exit 2
    fi
}

require_positive_int "--port" "$PORT"
require_positive_int "--dp-size" "$DP_SIZE"
require_positive_int "--tp-size" "$TP_SIZE"
if [[ "$USER_SET_API_SERVER_COUNT" -eq 0 ]]; then
    API_SERVER_COUNT="$DP_SIZE"
fi
require_positive_int "--api-server-count" "$API_SERVER_COUNT"
require_positive_int "--max-model-len" "$MAX_MODEL_LEN"
require_positive_int "--max-num-seqs" "$MAX_NUM_SEQS"
require_positive_int "--max-num-batched-tokens" "$MAX_NUM_BATCHED_TOKENS"
REQUIRED_GPUS=$(( DP_SIZE * TP_SIZE ))

if [[ -n "$DFLASH2_MODEL" && "$ENGINE" != "sglang" ]]; then
    echo "ERROR: --dflash2-model is only supported with --engine sglang." >&2
    exit 2
fi

if [[ "$THINKING_BUDGET_LP" -eq 1 && "$MTP_TOKENS" -gt 0 ]]; then
    echo "ERROR: --thinking-budget-logits-processor is incompatible with --mtp-tokens ${MTP_TOKENS} (> 0). Re-run with --mtp-tokens 0." >&2
    exit 2
fi

if [[ "$THINKING_BUDGET_LP" -eq 1 && -n "$DFLASH2_MODEL" ]]; then
    echo "ERROR: --thinking-budget-logits-processor is incompatible with --dflash2-model (speculative decoding)." >&2
    exit 2
fi

# Capture `vllm serve --help` (and `--help=all` on newer grouped vLLM CLIs) ONCE when DRY_RUN=0.
if [[ "$ENGINE" == "vllm" && "$DRY_RUN" -eq 0 ]] && command -v vllm >/dev/null 2>&1; then
    VLLM_HELP_TEXT="$(vllm serve --help 2>&1 || true)"
    if [[ "$VLLM_HELP_TEXT" == *"--help=all"* ]]; then
        VLLM_HELP_ALL="$(vllm serve --help=all 2>&1 || true)"
        if [[ -n "$VLLM_HELP_ALL" ]]; then
            VLLM_HELP_TEXT="$VLLM_HELP_ALL"
        fi
    fi
    VLLM_HELP_CAPTURED=1
fi

_vllm_supports_flag() {
    local flag="$1"
    if [[ "$DRY_RUN" -eq 1 || "$VLLM_HELP_CAPTURED" -eq 0 ]]; then
        return 0
    fi
    [[ "$VLLM_HELP_TEXT" == *"$flag"* ]]
}

DEFAULT_VLLM_REASONING_CONFIG='{"reasoning_start_str":"<think>","reasoning_end_str":"</think>"}'
if [[ "$ENGINE" == "vllm" ]]; then
    if [[ "$REASONING_CONFIG" == "off" ]]; then
        RESOLVED_REASONING_CONFIG=""
        RESOLVED_REASONING_CONFIG_LABEL="off"
    elif [[ "$REASONING_CONFIG" == "auto" ]]; then
        if [[ "$DRY_RUN" -eq 1 ]]; then
            RESOLVED_REASONING_CONFIG="$DEFAULT_VLLM_REASONING_CONFIG"
            RESOLVED_REASONING_CONFIG_LABEL="${RESOLVED_REASONING_CONFIG} (auto/dry-run)"
        elif [[ "$VLLM_HELP_CAPTURED" -eq 1 && "$VLLM_HELP_TEXT" == *"--reasoning-config"* ]]; then
            RESOLVED_REASONING_CONFIG="$DEFAULT_VLLM_REASONING_CONFIG"
            RESOLVED_REASONING_CONFIG_LABEL="${RESOLVED_REASONING_CONFIG} (auto)"
        else
            RESOLVED_REASONING_CONFIG=""
            RESOLVED_REASONING_CONFIG_LABEL="off (auto: vllm serve --help did not advertise --reasoning-config)"
        fi
    else
        if [[ "$REASONING_CONFIG" != \{*\} ]]; then
            echo "ERROR: --reasoning-config must be 'auto', 'off', or a JSON object (got '${REASONING_CONFIG}')." >&2
            exit 2
        fi
        if command -v python3 >/dev/null 2>&1; then
            if ! python3 - "$REASONING_CONFIG" <<'PY' >/dev/null 2>&1
import json, sys
obj = json.loads(sys.argv[1])
if not isinstance(obj, dict):
    sys.exit(1)
PY
            then
                echo "ERROR: --reasoning-config must be a valid JSON object (got '${REASONING_CONFIG}')." >&2
                exit 2
            fi
        fi
        RESOLVED_REASONING_CONFIG="$REASONING_CONFIG"
        RESOLVED_REASONING_CONFIG_LABEL="${RESOLVED_REASONING_CONFIG} (explicit)"
    fi
else
    if [[ "$REASONING_CONFIG" != "auto" && "$REASONING_CONFIG" != "off" ]]; then
        echo "ERROR: custom --reasoning-config JSON is only supported with --engine vllm." >&2
        exit 2
    fi
    RESOLVED_REASONING_CONFIG=""
    RESOLVED_REASONING_CONFIG_LABEL="off (sglang)"
fi

if [[ -z "$SNAPSHOT_DIR" ]]; then
    echo "ERROR: --snapshot-dir is required." >&2
    usage >&2
    exit 2
fi

# Strip trailing slash if present and validate strict /snapshots/<40-hex-revision> pin
# (or direct model directory when --allow-non-snapshot-dir is explicitly passed).
SNAPSHOT_DIR="${SNAPSHOT_DIR%/}"
REVISION=""
if [[ "$SNAPSHOT_DIR" =~ ^/.+/snapshots/([0-9a-f]{40})$ ]]; then
    REVISION="${BASH_REMATCH[1]}"
elif [[ "$ALLOW_NON_SNAPSHOT_DIR" -eq 1 && "$SNAPSHOT_DIR" == /* ]]; then
    if [[ -n "$REVISION_OVERRIDE" ]]; then
        if [[ ! "$REVISION_OVERRIDE" =~ ^[0-9a-f]{40}$ ]]; then
            echo "ERROR: --revision must be a 40-char lowercase hex digest (got '$REVISION_OVERRIDE')." >&2
            exit 2
        fi
        REVISION="$REVISION_OVERRIDE"
    fi
else
    echo "ERROR: --snapshot-dir must be an absolute path ending in /snapshots/<40-hex-revision>." >&2
    echo "       Got: $SNAPSHOT_DIR" >&2
    exit 2
fi

if [[ ! "$CHECKPOINT" =~ ^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$ ]]; then
    echo "ERROR: --checkpoint must be namespace/model (got '$CHECKPOINT')." >&2
    exit 2
fi

if [[ -n "$REVISION" ]]; then
    SERVED_MODEL="${CHECKPOINT}@${REVISION}"
else
    SERVED_MODEL="${CHECKPOINT}"
fi

if [[ "$DRY_RUN" -eq 0 && ! -d "$SNAPSHOT_DIR" ]]; then
    echo "ERROR: Snapshot directory does not exist: $SNAPSHOT_DIR" >&2
    exit 2
fi
if [[ "$DRY_RUN" -eq 0 && "$ALLOW_NON_SNAPSHOT_DIR" -eq 1 && ! -f "${SNAPSHOT_DIR}/config.json" ]]; then
    echo "ERROR: --allow-non-snapshot-dir requires ${SNAPSHOT_DIR}/config.json to exist." >&2
    exit 2
fi

# Auto-enable --trust-remote-code when launching live against snapshots containing custom encoding_*.py.
if [[ "$DRY_RUN" -eq 0 && "$TRUST_REMOTE_CODE" -eq 0 && -d "$SNAPSHOT_DIR" ]]; then
    if compgen -G "${SNAPSHOT_DIR}/encoding_*.py" >/dev/null 2>&1; then
        TRUST_REMOTE_CODE=1
    fi
fi

_trim_ws() {
    local v="$1"
    v="${v#"${v%%[![:space:]]*}"}"
    v="${v%"${v##*[![:space:]]}"}"
    printf '%s' "$v"
}

# Validate CUDA_VISIBLE_DEVICES whenever set in the environment (unified DP & multi-replica).
CUDA_DEV_LIST=()
CUDA_VISIBLE_EXPLICIT=0
validate_cuda_visible_devices() {
    if [[ -n "${CUDA_VISIBLE_DEVICES+x}" ]]; then
        local trimmed low
        trimmed="$(_trim_ws "$CUDA_VISIBLE_DEVICES")"
        low="${trimmed,,}"
        case "$low" in
            ""|"void"|"nodevfiles"|"none")
                echo "ERROR: CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES}' exposes 0 GPUs (need --dp-size ${DP_SIZE})." >&2
                exit 2
                ;;
            "all")
                CUDA_VISIBLE_EXPLICIT=0
                return 0
                ;;
        esac
        IFS=',' read -r -a CUDA_DEV_LIST <<< "$trimmed"
        local cleaned=() dev
        for dev in "${CUDA_DEV_LIST[@]}"; do
            dev="$(_trim_ws "$dev")"
            if [[ -z "$dev" ]]; then
                echo "ERROR: CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES}' contains an empty GPU entry." >&2
                exit 2
            fi
            cleaned+=("$dev")
        done
        CUDA_DEV_LIST=("${cleaned[@]}")
        if [[ "${#CUDA_DEV_LIST[@]}" -lt "$REQUIRED_GPUS" ]]; then
            echo "ERROR: CUDA_VISIBLE_DEVICES='${CUDA_VISIBLE_DEVICES}' exposes ${#CUDA_DEV_LIST[@]} GPU(s) (< required ${REQUIRED_GPUS} for --dp-size ${DP_SIZE} --tp-size ${TP_SIZE})." >&2
            exit 2
        fi
        CUDA_VISIBLE_EXPLICIT=1
    fi
}
validate_cuda_visible_devices

# Resolve explicit --engram-mode before preflight so `--engram-mode gpu --skip-preflight --dry-run` works,
# while `--engram-mode auto --skip-preflight` keeps the conservative `cpu` default when GPU VRAM is not queried.
case "$ENGRAM_MODE" in
    gpu) RESOLVED_ENGRAM_MODE="gpu" ;;
    cpu) RESOLVED_ENGRAM_MODE="cpu" ;;
    off) RESOLVED_ENGRAM_MODE="off" ;;
    auto) RESOLVED_ENGRAM_MODE="cpu" ;;
esac

_is_unquantized_bf16_or_fp16_config() {
    local cfg_path="$1"
    [[ -f "$cfg_path" ]] || return 1
    command -v python3 >/dev/null 2>&1 || return 1
    python3 - "$cfg_path" <<'PY' >/dev/null 2>&1
import json, sys
try:
    with open(sys.argv[1], "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
except Exception:
    sys.exit(1)
if not isinstance(cfg, dict):
    sys.exit(1)
tc = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
if cfg.get("quantization_config") or tc.get("quantization_config"):
    sys.exit(1)
dtype = str(cfg.get("torch_dtype") or cfg.get("dtype") or tc.get("torch_dtype") or tc.get("dtype") or "").lower()
sys.exit(0 if dtype in ("bfloat16", "bf16", "float16", "fp16") else 1)
PY
}

detect_cgroup_avail_gb() {
    # Reclaimable-aware Kubernetes cgroup v2 / v1 memory availability in GiB.
    # Echoes integer GiB when a numeric cgroup limit is active, or empty string if unlimited/unmounted.
    local cg_max="" cg_cur="" cg_file=0 cg_shmem=0 reclaimable=0 active_used=0 cg_avail=0

    # Cgroup v2
    if [[ -f "${CGROUP_ROOT}/memory.max" && -f "${CGROUP_ROOT}/memory.current" ]]; then
        cg_max="$(tr -d '[:space:]' < "${CGROUP_ROOT}/memory.max" 2>/dev/null || true)"
        if [[ "$cg_max" =~ ^[0-9]+$ ]]; then
            cg_cur="$(tr -d '[:space:]' < "${CGROUP_ROOT}/memory.current" 2>/dev/null || echo 0)"
            [[ "$cg_cur" =~ ^[0-9]+$ ]] || cg_cur=0
            if [[ -f "${CGROUP_ROOT}/memory.stat" ]]; then
                cg_file="$(awk '$1 == "file" {print $2; exit}' "${CGROUP_ROOT}/memory.stat" 2>/dev/null || echo 0)"
                cg_shmem="$(awk '$1 == "shmem" {print $2; exit}' "${CGROUP_ROOT}/memory.stat" 2>/dev/null || echo 0)"
            fi
            [[ "$cg_file" =~ ^[0-9]+$ ]] || cg_file=0
            [[ "$cg_shmem" =~ ^[0-9]+$ ]] || cg_shmem=0
            reclaimable=$(( cg_file > cg_shmem ? cg_file - cg_shmem : 0 ))
            active_used=$(( cg_cur > reclaimable ? cg_cur - reclaimable : 0 ))
            cg_avail=$(( cg_max - active_used ))
            if [[ "$cg_avail" -lt 0 ]]; then
                cg_avail=0
            elif [[ "$cg_avail" -gt "$cg_max" ]]; then
                cg_avail="$cg_max"
            fi
            echo $(( cg_avail / 1073741824 ))
            return 0
        fi
    fi

    # Cgroup v1 fallback (mounted either at ${CGROUP_ROOT}/memory or directly at ${CGROUP_ROOT})
    local v1_dir=""
    if [[ -f "${CGROUP_ROOT}/memory/memory.limit_in_bytes" && -f "${CGROUP_ROOT}/memory/memory.usage_in_bytes" ]]; then
        v1_dir="${CGROUP_ROOT}/memory"
    elif [[ -f "${CGROUP_ROOT}/memory.limit_in_bytes" && -f "${CGROUP_ROOT}/memory.usage_in_bytes" ]]; then
        v1_dir="${CGROUP_ROOT}"
    fi
    if [[ -n "$v1_dir" ]]; then
        cg_max="$(tr -d '[:space:]' < "${v1_dir}/memory.limit_in_bytes" 2>/dev/null || true)"
        if [[ "$cg_max" =~ ^[0-9]+$ ]] && [[ "$cg_max" -lt 1000000000000000 ]]; then
            cg_cur="$(tr -d '[:space:]' < "${v1_dir}/memory.usage_in_bytes" 2>/dev/null || echo 0)"
            [[ "$cg_cur" =~ ^[0-9]+$ ]] || cg_cur=0
            if [[ -f "${v1_dir}/memory.stat" ]]; then
                cg_file="$(awk '$1 == "total_cache" {print $2; exit}' "${v1_dir}/memory.stat" 2>/dev/null || echo 0)"
                cg_shmem="$(awk '$1 == "total_shmem" {print $2; exit}' "${v1_dir}/memory.stat" 2>/dev/null || echo 0)"
            fi
            [[ "$cg_file" =~ ^[0-9]+$ ]] || cg_file=0
            [[ "$cg_shmem" =~ ^[0-9]+$ ]] || cg_shmem=0
            reclaimable=$(( cg_file > cg_shmem ? cg_file - cg_shmem : 0 ))
            active_used=$(( cg_cur > reclaimable ? cg_cur - reclaimable : 0 ))
            cg_avail=$(( cg_max - active_used ))
            if [[ "$cg_avail" -lt 0 ]]; then
                cg_avail=0
            elif [[ "$cg_avail" -gt "$cg_max" ]]; then
                cg_avail="$cg_max"
            fi
            echo $(( cg_avail / 1073741824 ))
            return 0
        fi
    fi

    echo ""
}

preflight_checks() {
    echo "=== 4xH200/H100 Pre-Flight Hardware Checks ==="

    # 1. GPU detection & Engram mode resolution MUST run BEFORE RAM & /dev/shm checks
    if ! command -v nvidia-smi >/dev/null 2>&1; then
        echo "ERROR: nvidia-smi not found. Pass --skip-preflight for non-GPU dry runs." >&2
        exit 1
    fi

    local gpu_lines gpu_count idx name mem_mib power_w variant
    if [[ "$CUDA_VISIBLE_EXPLICIT" -eq 1 ]]; then
        local cuda_csv
        cuda_csv="$(IFS=,; echo "${CUDA_DEV_LIST[*]}")"
        gpu_lines="$(nvidia-smi -i "$cuda_csv" --query-gpu=index,name,memory.total,power.limit --format=csv,noheader,nounits)"
    else
        gpu_lines="$(nvidia-smi --query-gpu=index,name,memory.total,power.limit --format=csv,noheader,nounits)"
    fi
    gpu_count="$(printf '%s\n' "$gpu_lines" | grep -c . || true)"
    echo "Detected GPUs: ${gpu_count} (required: ${REQUIRED_GPUS})"
    if [[ "$gpu_count" -lt "$REQUIRED_GPUS" ]]; then
        echo "ERROR: Need at least ${REQUIRED_GPUS} GPUs, found ${gpu_count}." >&2
        exit 1
    fi

    MIN_DETECTED_VRAM_MIB=0
    while IFS=',' read -r idx name mem_mib power_w; do
        [[ -z "${idx}${name}" ]] && continue
        idx="$(echo "$idx" | xargs)"
        name="$(echo "$name" | xargs)"
        mem_mib="$(echo "$mem_mib" | xargs | cut -d'.' -f1)"
        power_w="$(echo "$power_w" | xargs | cut -d'.' -f1)"
        variant="Unknown"
        if [[ "$name" == *"H200"* ]]; then
            variant="H200 SXM (141GB HBM3e, ~4.8 TB/s)"
        elif [[ "$name" == *"H100"* ]]; then
            if [[ "$name" == *"HBM3"* || "$name" == *"SXM"* ]] || { [[ "$power_w" =~ ^[0-9]+$ ]] && [[ "$power_w" -ge 500 ]]; }; then
                variant="H100 SXM5 (80GB HBM3, ~3.35 TB/s)"
            else
                variant="H100 PCIe (80GB HBM2e, ~2.0 TB/s)"
            fi
        fi
        printf '  GPU %s: %s | %s MiB | %s W | Class: %s\n' "$idx" "$name" "$mem_mib" "${power_w:-?}" "$variant"
        if [[ ! "$mem_mib" =~ ^[0-9]+$ ]]; then
            echo "ERROR: GPU ${idx} reported non-numeric VRAM '${mem_mib}'." >&2
            exit 1
        fi
        if [[ "$mem_mib" -lt "$MIN_VRAM_MIB" ]]; then
            echo "ERROR: GPU ${idx} has ${mem_mib} MiB VRAM (< ${MIN_VRAM_MIB} MiB required for Qwen4-35B-A3B-FP8 + KV)." >&2
            exit 1
        fi
        if [[ "$MIN_DETECTED_VRAM_MIB" -eq 0 || "$mem_mib" -lt "$MIN_DETECTED_VRAM_MIB" ]]; then
            MIN_DETECTED_VRAM_MIB="$mem_mib"
        fi
    done <<< "$gpu_lines"

    if [[ "$ENGRAM_MODE" == "auto" ]]; then
        if [[ "$MIN_DETECTED_VRAM_MIB" -ge "$H200_VRAM_THRESHOLD_MIB" ]]; then
            if [[ -f "${SNAPSHOT_DIR}/config.json" ]] && _is_unquantized_bf16_or_fp16_config "${SNAPSHOT_DIR}/config.json"; then
                RESOLVED_ENGRAM_MODE="cpu"
                echo "NOTE: ${SNAPSHOT_DIR}/config.json declares unquantized BF16/FP16 weights without quantization_config; downgrading --engram-mode auto -> cpu on H200."
            else
                RESOLVED_ENGRAM_MODE="gpu"
            fi
        else
            RESOLVED_ENGRAM_MODE="cpu"
        fi
    fi
    echo "Resolved Engram mode: ${RESOLVED_ENGRAM_MODE} (requested=${ENGRAM_MODE}, min_vram=${MIN_DETECTED_VRAM_MIB} MiB)"

    # 2. Reclaimable-aware host + Kubernetes cgroup v2/v1 RAM check
    echo "--- Host Memory (free -h) ---"
    free -h || true
    local host_avail_gb cgroup_avail_gb avail_ram_gb min_ram_hard rec_ram_gb
    host_avail_gb="$(awk '/MemAvailable:/ {printf "%d", $2 / 1024 / 1024}' /proc/meminfo)"
    cgroup_avail_gb="$(detect_cgroup_avail_gb)"
    avail_ram_gb="$host_avail_gb"
    if [[ -n "$cgroup_avail_gb" && "$cgroup_avail_gb" =~ ^[0-9]+$ ]]; then
        echo "Cgroup reclaimable-aware available RAM: ${cgroup_avail_gb} GiB (host MemAvailable: ${host_avail_gb} GiB)"
        if [[ "$cgroup_avail_gb" -lt "$avail_ram_gb" ]]; then
            avail_ram_gb="$cgroup_avail_gb"
        fi
    fi

    if [[ "$RESOLVED_ENGRAM_MODE" == "gpu" || "$RESOLVED_ENGRAM_MODE" == "off" ]]; then
        min_ram_hard=24
        rec_ram_gb=48
    elif [[ "$MULTI_REPLICA" -eq 1 && "$ENGINE" == "vllm" ]]; then
        min_ram_hard=$((21 * DP_SIZE))
        rec_ram_gb=$((24 * DP_SIZE))
    else
        min_ram_hard=32
        rec_ram_gb="$MIN_RAM_GB"
    fi
    echo "Effective available RAM: ${avail_ram_gb} GiB (minimum >= ${min_ram_hard} GiB, recommended >= ${rec_ram_gb} GiB)"
    if [[ "${avail_ram_gb:-0}" -lt "$min_ram_hard" ]]; then
        echo "ERROR: Available RAM (${avail_ram_gb} GiB) < ${min_ram_hard} GiB minimum for ${RESOLVED_ENGRAM_MODE} Engram mode." >&2
        exit 1
    elif [[ "${avail_ram_gb:-0}" -lt "$rec_ram_gb" ]]; then
        echo "WARNING: Available RAM (${avail_ram_gb} GiB) < ${rec_ram_gb} GiB recommended." >&2
    fi

    # 3. /dev/shm check
    echo "--- Shared Memory (df -h /dev/shm) ---"
    df -h /dev/shm || true
    local shm_avail_gb
    shm_avail_gb="$(df -BG --output=avail /dev/shm | tail -n 1 | tr -dc '0-9')"
    if [[ "$RESOLVED_ENGRAM_MODE" == "gpu" || "$RESOLVED_ENGRAM_MODE" == "off" ]]; then
        echo "Available /dev/shm: ${shm_avail_gb} GiB (required >= ${MIN_SHM_GPU_GB} GiB for GPU-resident/off Engram IPC)"
        if [[ "${shm_avail_gb:-0}" -lt "$MIN_SHM_GPU_GB" ]]; then
            echo "ERROR: /dev/shm has only ${shm_avail_gb} GiB free (< ${MIN_SHM_GPU_GB} GiB required in ${RESOLVED_ENGRAM_MODE} Engram mode)." >&2
            echo "       In Docker use --shm-size=8g; on EPFL RCP / Run:ai pass --large-shm." >&2
            exit 1
        fi
    elif [[ "$MULTI_REPLICA" -eq 0 && "$DP_SIZE" -gt 1 && "$ENGINE" == "vllm" ]]; then
        echo "Available /dev/shm: ${shm_avail_gb} GiB (required >= ${MIN_SHM_GB} GiB for dp_shared_memory CPU Engram)"
        if [[ "${shm_avail_gb:-0}" -lt "$MIN_SHM_GB" ]]; then
            echo "ERROR: /dev/shm has only ${shm_avail_gb} GiB free (< ${MIN_SHM_GB} GiB required for dp_shared_memory Engram table)." >&2
            echo "       In Docker, relaunch container with: --shm-size=32g (or --ipc=host); on EPFL RCP / Run:ai pass: --large-shm." >&2
            exit 1
        fi
    else
        echo "Available /dev/shm: ${shm_avail_gb} GiB (dp_shared_memory not active in this mode)"
    fi

    # 4. Remind operator to check snapshot config.json active_params before metering C_data
    if [[ -f "${SNAPSHOT_DIR}/config.json" ]]; then
        echo "Snapshot config.json found: ${SNAPSHOT_DIR}/config.json"
    else
        echo "WARNING: ${SNAPSHOT_DIR}/config.json not found yet." >&2
    fi
    echo "=== Pre-Flight Passed ==="
}

if [[ "$SKIP_PREFLIGHT" -eq 0 ]]; then
    preflight_checks
else
    echo "Skipping hardware pre-flight checks (--skip-preflight)."
fi

# Auto-tune H200 GPU-resident Engram batching unless explicitly overridden by caller.
if [[ "$RESOLVED_ENGRAM_MODE" == "gpu" ]]; then
    if [[ "$USER_SET_MAX_NUM_SEQS" -eq 0 ]]; then
        MAX_NUM_SEQS=512
    fi
    if [[ "$USER_SET_MAX_BATCHED" -eq 0 ]]; then
        MAX_NUM_BATCHED_TOKENS=32768
    fi
fi

# Full local NVMe cache redirects (avoid NFS/PVC metadata storms & non-root Run:ai read-only $HOME).
export LOCAL_CACHE_ROOT="${LOCAL_CACHE_ROOT:-/tmp/qwen4_cache_$(id -u)}"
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

# Raise soft FD limit for high-concurrency DP=4 HTTP keep-alive serving.
ulimit -n 65536 2>/dev/null || ulimit -n "$(ulimit -Hn)" 2>/dev/null || true
CUR_NOFILE="$(ulimit -n 2>/dev/null || echo 0)"
REQ_NOFILE=$(( DP_SIZE * MAX_NUM_SEQS * 4 ))
if [[ "$REQ_NOFILE" -lt 8192 ]]; then
    REQ_NOFILE=8192
fi
if [[ "$CUR_NOFILE" =~ ^[0-9]+$ && "$CUR_NOFILE" -lt "$REQ_NOFILE" ]]; then
    echo "WARNING: soft FD limit (ulimit -n = ${CUR_NOFILE}) < recommended ${REQ_NOFILE} (DP_SIZE=${DP_SIZE}, MAX_NUM_SEQS=${MAX_NUM_SEQS})." >&2
fi

export VLLM_USE_DEEP_GEMM="${VLLM_USE_DEEP_GEMM:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
if [[ -n "${VLLM_BATCH_INVARIANT:-}" ]]; then
    export VLLM_BATCH_INVARIANT
fi

build_vllm_cmd() {
    local port_arg="$1"
    local dp_arg="$2"
    local api_count_arg="$3"
    local engram_cfg=""
    if [[ "$RESOLVED_ENGRAM_MODE" == "gpu" ]]; then
        engram_cfg='{"cpu_offload":false}'
    elif [[ "$RESOLVED_ENGRAM_MODE" == "cpu" ]]; then
        if [[ "$dp_arg" -eq 1 ]]; then
            engram_cfg='{"cpu_offload":true,"dp_shared_memory":false}'
        else
            engram_cfg='{"cpu_offload":true,"dp_shared_memory":true}'
        fi
    fi

    CMD=(
        vllm serve "$SNAPSHOT_DIR"
        --served-model-name "$SERVED_MODEL"
        --host "$HOST"
        --port "$port_arg"
        --data-parallel-size "$dp_arg"
        --tensor-parallel-size "$TP_SIZE"
        --api-server-count "$api_count_arg"
    )
    if _vllm_supports_flag "--language-model-only"; then
        CMD+=(--language-model-only)
    else
        CMD+=(--limit-mm-per-prompt '{"image":0,"video":0}')
    fi
    if [[ -n "$engram_cfg" ]] && _vllm_supports_flag "--engram-config"; then
        CMD+=(--engram-config "$engram_cfg")
    fi
    CMD+=(
        --max-model-len "$MAX_MODEL_LEN"
        --gpu-memory-utilization "$GPU_MEM_UTIL"
        --max-num-seqs "$MAX_NUM_SEQS"
        --max-num-batched-tokens "$MAX_NUM_BATCHED_TOKENS"
        --enable-prefix-caching
        --enable-chunked-prefill
        --kv-cache-dtype "$KV_CACHE_DTYPE"
    )
    if [[ "$QUANTIZATION" != "auto" && "$QUANTIZATION" != "none" ]]; then
        CMD+=(--quantization "$QUANTIZATION")
    fi
    if _vllm_supports_flag "--attention-config.indexer_kv_dtype" || _vllm_supports_flag "--attention-config"; then
        CMD+=(--attention-config.indexer_kv_dtype fp8)
    fi
    if _vllm_supports_flag "--disable-flashinfer-autotune"; then
        CMD+=(--disable-flashinfer-autotune)
    fi
    if [[ "$TRUST_REMOTE_CODE" -eq 1 ]]; then
        CMD+=(--trust-remote-code)
    fi
    if [[ "$REASONING_PARSER" != "off" ]]; then
        CMD+=(--reasoning-parser "$REASONING_PARSER")
    fi
    if [[ -n "$RESOLVED_REASONING_CONFIG" ]]; then
        CMD+=(--reasoning-config "$RESOLVED_REASONING_CONFIG")
    fi
    if [[ "$THINKING_BUDGET_LP" -eq 1 ]]; then
        CMD+=(--logits-processors scripts.data_audit.vllm_thinking_budget_lp:ThinkingBudgetLogitsProcessor)
    fi
    if [[ "$MTP_TOKENS" -gt 0 ]]; then
        CMD+=(
            --speculative-config
            "{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP_TOKENS},\"index_share_for_mtp_iteration\":true}"
        )
    fi
}

build_sglang_cmd() {
    local port_arg="$1"
    local dp_arg="$2"
    local sglang_kv="auto"
    local engram_flag=""
    if [[ "$RESOLVED_ENGRAM_MODE" == "gpu" ]]; then
        engram_flag="--no-ple-offload-embedding"
    elif [[ "$RESOLVED_ENGRAM_MODE" == "cpu" ]]; then
        engram_flag="--ple-offload-embedding"
    fi
    case "$KV_CACHE_DTYPE" in
        auto) sglang_kv="auto" ;;
        fp8) sglang_kv="fp8_e4m3" ;;
        nvfp4) sglang_kv="fp4_e2m1" ;;
    esac

    CMD=(
        python3 -m sglang.launch_server
        --model-path "$SNAPSHOT_DIR"
        --served-model-name "$SERVED_MODEL"
        --host "$HOST"
        --port "$port_arg"
        --dp-size "$dp_arg"
        --tp-size "$TP_SIZE"
    )
    if [[ -n "$engram_flag" ]]; then
        CMD+=("$engram_flag")
    fi
    CMD+=(
        --context-length "$MAX_MODEL_LEN"
        --mem-fraction-static "$GPU_MEM_UTIL"
        --max-running-requests "$MAX_NUM_SEQS"
        --chunked-prefill-size "$MAX_NUM_BATCHED_TOKENS"
        --kv-cache-dtype "$sglang_kv"
        --attention-backend flashinfer
        --qsa-indexer-dtype fp8_e4m3
    )
    if [[ "$QUANTIZATION" != "auto" && "$QUANTIZATION" != "none" ]]; then
        CMD+=(--quantization "$QUANTIZATION")
    fi
    if [[ "$TRUST_REMOTE_CODE" -eq 1 ]]; then
        CMD+=(--trust-remote-code)
    fi
    if [[ "$REASONING_PARSER" != "off" ]]; then
        CMD+=(--reasoning-parser "$REASONING_PARSER")
    fi
    if [[ "$THINKING_BUDGET_LP" -eq 1 ]]; then
        CMD+=(--enable-custom-logit-processor)
    fi
    if [[ -n "$DFLASH2_MODEL" ]]; then
        CMD+=(
            --speculative-algorithm DFLASH
            --speculative-draft-model-path "$DFLASH2_MODEL"
        )
    elif [[ "$MTP_TOKENS" -gt 0 ]]; then
        CMD+=(
            --speculative-algorithm NEXTN
            --speculative-num-steps "$MTP_TOKENS"
        )
    fi
}

print_cmd() {
    printf '%q ' "$@"
    printf '\n'
}

THINKING_BUDGET_LP_LABEL="off"
if [[ "$THINKING_BUDGET_LP" -eq 1 ]]; then
    if [[ "$ENGINE" == "vllm" ]]; then
        THINKING_BUDGET_LP_LABEL="enabled (vllm: scripts.data_audit.vllm_thinking_budget_lp:ThinkingBudgetLogitsProcessor)"
    else
        THINKING_BUDGET_LP_LABEL="enabled (sglang: --enable-custom-logit-processor)"
    fi
fi

echo "Engine:           ${ENGINE}"
echo "Served model:     ${SERVED_MODEL}"
echo "Snapshot dir:     ${SNAPSHOT_DIR}"
echo "Engram mode:      ${RESOLVED_ENGRAM_MODE} (requested=${ENGRAM_MODE}) | Max seqs: ${MAX_NUM_SEQS} | Max batched: ${MAX_NUM_BATCHED_TOKENS}"
echo "KV cache:         ${KV_CACHE_DTYPE} | MTP tokens: ${MTP_TOKENS} | Max len: ${MAX_MODEL_LEN}"
echo "Reasoning config: ${RESOLVED_REASONING_CONFIG_LABEL}"
echo "Thinking budget LP: ${THINKING_BUDGET_LP_LABEL}"
echo "Local caches:     LOCAL_CACHE_ROOT=${LOCAL_CACHE_ROOT} DG_JIT_CACHE_DIR=${DG_JIT_CACHE_DIR} CUDA_CACHE_PATH=${CUDA_CACHE_PATH}"

if [[ "$MULTI_REPLICA" -eq 0 ]]; then
    if [[ "$ENGINE" == "vllm" ]]; then
        build_vllm_cmd "$PORT" "$DP_SIZE" "$API_SERVER_COUNT"
    else
        build_sglang_cmd "$PORT" "$DP_SIZE"
    fi
    echo "Endpoint:     http://${HOST}:${PORT} (unified DP=${DP_SIZE}, TP=${TP_SIZE})"
    echo "Command:"
    print_cmd "${CMD[@]}"
    if [[ "$DRY_RUN" -eq 1 ]]; then
        exit 0
    fi
    exec "${CMD[@]}"
else
    echo "Mode:         Multi-replica (${DP_SIZE} independent TP=${TP_SIZE} servers on ports ${PORT}..$((PORT + DP_SIZE - 1)))"
    PIDS=()
    cleanup() {
        for pid in "${PIDS[@]:-}"; do
            kill "$pid" 2>/dev/null || true
        done
    }
    trap cleanup EXIT INT TERM

    # Respect caller-supplied CUDA_VISIBLE_DEVICES (e.g. "4,5,6,7" on an 8-GPU node) when set.
    GPU_IDS=()
    if [[ "$CUDA_VISIBLE_EXPLICIT" -eq 1 ]]; then
        GPU_IDS=("${CUDA_DEV_LIST[@]}")
    else
        for ((i = 0; i < REQUIRED_GPUS; i++)); do
            GPU_IDS+=("$i")
        done
    fi

    for ((i = 0; i < DP_SIZE; i++)); do
        replica_port=$((PORT + i))
        gpu_slice=""
        for ((t = 0; t < TP_SIZE; t++)); do
            dev="${GPU_IDS[$((i * TP_SIZE + t))]}"
            if [[ -z "$gpu_slice" ]]; then
                gpu_slice="$dev"
            else
                gpu_slice="${gpu_slice},${dev}"
            fi
        done
        if [[ "$ENGINE" == "vllm" ]]; then
            build_vllm_cmd "$replica_port" 1 1
        else
            build_sglang_cmd "$replica_port" 1
        fi
        printf 'Replica %d (CUDA_VISIBLE_DEVICES=%s, http://%s:%d):\n  ' "$i" "$gpu_slice" "$HOST" "$replica_port"
        print_cmd "${CMD[@]}"
        if [[ "$DRY_RUN" -eq 0 ]]; then
            CUDA_VISIBLE_DEVICES="$gpu_slice" "${CMD[@]}" &
            PIDS+=("$!")
        fi
    done

    if [[ "$DRY_RUN" -eq 1 ]]; then
        exit 0
    fi
    wait
fi
