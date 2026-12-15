# 4× NVIDIA H200 (141GB) / H100 (80GB) Qwen4-35B-A3B Inference Stack & 4-Lane Pre-Packing Runbook

> **Scope & Audit Guarantee:** This stack serves official **`Qwen/Qwen4-35B-A3B-FP8`** on **4× NVIDIA H200 SXM (141GB HBM3e, `sm_90`)** or **4× NVIDIA H100 (80GB SXM5 / PCIe, `sm_90`)** with **100% `qwen-selection-v1` receipt schema compatibility** across the four active Stage C pre-packing lanes (**Lane 1 TinyGSM**, **Lane 2 Python-Synth (`SmolTalk` + `Magicoder`)**, **Lane 3 FineMath Checked**, and **Lane 4 FineMath Complement**), **zero new external dependencies** in `pyproject.toml`, and **zero modifications** to §7 fixed course files.
>
> **Status:** Active 4-lane Stage C pre-packing stack; archival verification receipt preserved in [`prepack-verification-receipt.json`](./prepack-verification-receipt.json).

---

## 1. Why Consumer / Looped Stacks Are Rejected on 4× H200 / H100 (`sm_90`)

| Project / Stack | Why It Appears Fast Online | Why Rejected for CS433 on 4× H200 / H100 (`sm_90`) |
| :--- | :--- | :--- |
| **`Basalt` / `qwen4-basalt-nvfp4`** | Custom Blackwell `sm_120` NVFP4 (`FP4 E2M1`) kernels. | Hopper (`sm_90`) lacks native Blackwell FP4 tensor cores; 4-bit quantization degrades math/code check-suite boundaries. |
| **`qwengine`** | Single-stream consumer GPU engine tuned for `bs=1` latency. | Wrong regime for high-throughput `DP=4` batched scoring (`~2M` calls); lacks vLLM/SGLang continuous batching and `return_token_ids` + `prompt_token_ids` + `reasoning_tokens` audit telemetry. |
| **`yasakani`** | Aggressive low-bit quantization runtime. | Violates zero-silent-quality-loss contract and OpenAI audit-extension parity. |
| **`Looped-Qwen4-35B-A3B`** | Weight-tying recurrent depth looping. | Multiplies per-token active FLOPs (`C_data`) and slows throughput on Hopper. |

---

## 2. Production Hopper Stack, Client Runner & Unified CLI

### Serving Stack (`runs/qwen_h100_serve.sh`)
- **Primary (`--engine vllm`, `vllm/vllm-openai:qwen4`):**
  - **Model:** Official `Qwen/Qwen4-35B-A3B-FP8` (`39.7 GB` GPU weights per replica — native Hopper FP8 Tensor Cores + DeepGEMM via `VLLM_USE_DEEP_GEMM=1`).
  - **Parallelism:** `DP=4, TP=1` (`--data-parallel-size 4 --tensor-parallel-size 1 --api-server-count 4`) with OpenAI audit extensions (`prompt_token_ids`, `token_ids`, `reasoning_tokens`).
  - **Engram Configuration:** `--engram-mode auto` resolves to GPU-resident Engram on 4× H200 (141GB HBM3e) and shared CPU Engram (`dp_shared_memory: true`, requiring `>= 25 GiB` `/dev/shm`) on 4× H100 (80GB).
  - **Throughput & Budget Controls:** `--language-model-only`, `--max-model-len 4096`, `--gpu-memory-utilization 0.92`, `--enable-prefix-caching`, `--enable-chunked-prefill`, `--kv-cache-dtype auto`, `--reasoning-parser qwen4`, lossless greedy MTP (`--mtp-tokens 3`), and optional custom thinking-budget logits processor (`scripts.data_audit.vllm_thinking_budget_lp:ThinkingBudgetLogitsProcessor` when `--thinking-budget-logits-processor` is enabled with `--mtp-tokens 0`).
- **Runner-up (`--engine sglang`):** `--dp-size 4 --tp-size 1 --ple-offload-embedding --attention-backend flashinfer --qsa-indexer-dtype fp8_e4m3 --reasoning-parser qwen4`.

### Client Runner (`scripts/data_audit/qwen_fast_runner.py`) & Unified CLI (`scripts/data_audit/qwen_prepack_cli.py`)

| Operational Step | Tool | Capabilities |
| :--- | :--- | :--- |
| Check-suite emission (`emit-check`) | `qwen_prepack_cli.py` | Emits frozen check benchmarks + SHA-256-pinned JSONL queues for `tinygsm`, `python_synth`, `finemath_checked`, `finemath_complement`, or `all`. |
| Production queue emission (`emit-queues`) | `qwen_prepack_cli.py` | Streaming `<= 1 GB` RAM 64-shard uniform stratified Lane 4 emitter (`--n-draw`, `--num-shards`, `--pilot-n`) using batched exact BPE (`_BPE_BATCH_SIZE=512`), plus Lanes 1–3 emitters and `rearm-queue` for capped-thinking promotion. |
| High-throughput scoring | `qwen_fast_runner.py` | Scales to `512–2,048` in-flight requests, crash-safe `GroupCommitReceipt` (`--fsync-batch-size 128`), persistent HTTP keep-alive, `--local-tokenizer`, LPT prefix-cache batching, `--thinking-budget` live pre-flight probe, and `--structured-json` (gated to `enable_thinking=False`). |
| Artifact compilation (`compile`) | `qwen_prepack_cli.py` | Validates check gates & receipts across Lanes 1–4, enforces canonical PT token targets (`458,898,801` / `994,280,735`), writes SHA-256-pinned allowlists (committed as `.json.gz` under `configs/allowlists/`), emits Stage C data configs, and verifies exact integer `C_data` parity. |

---

## 3. Mandatory Pre-Run `config.json` Active-Parameter & `C_data` Pin

Before launching production scoring or metering `C_data`, pin the snapshot revision and verify active parameters directly from the local snapshot's `config.json`:

```bash
export SNAPSHOT_DIR="<path-to-pinned-Qwen4-35B-A3B-FP8-snapshot>"
export CHECKPOINT="Qwen/Qwen4-35B-A3B-FP8"
export REVISION="$(basename "$SNAPSHOT_DIR")"
export WORK_DIR="<work-dir>"

python3 -c '
import json
from scripts.data_audit.reviewed_sft_clean import load_active_params_from_snapshot_config
info = load_active_params_from_snapshot_config("'"$SNAPSHOT_DIR"'/config.json")
print(json.dumps(info, indent=2))
'
```

Pass `--snapshot-config "$SNAPSHOT_DIR/config.json"` to `qwen_fast_runner.py` and `qwen_prepack_cli.py compile` so every `C_data` calculation is SHA-256 bound to the exact served weights.

---

## 4. Operator Runbook (4× H200-141GB / 4× H100-80GB)

### Step 1 — Launch Server & Pre-Flight Hardware Checks

```bash
bash runs/qwen_h100_serve.sh \
  --engine vllm \
  --snapshot-dir "$SNAPSHOT_DIR" \
  --checkpoint "$CHECKPOINT" \
  --engram-mode auto \
  --kv-cache-dtype auto \
  --mtp-tokens 3 \
  --port 8000
```

`runs/qwen_h100_serve.sh` verifies `>= 4` Hopper GPUs (`>= 76,000 MiB` VRAM each), host RAM, and `/dev/shm` sizing before starting the server.

### Step 2 — Emit Check Suites & Production Queues (`qwen_prepack_cli.py`)

```bash
# Emit frozen check suites for Lanes 1-4
python3 -m scripts.data_audit.qwen_prepack_cli emit-check \
  --lane all --out-dir "$WORK_DIR/checks"

# Emit streaming production queues (exact BPE, <=1 GB RAM for 64-shard Lane 4)
python3 -m scripts.data_audit.qwen_prepack_cli emit-queues \
  --lane finemath_checked --out-dir "$WORK_DIR/queues" --enable-thinking false
python3 -m scripts.data_audit.qwen_prepack_cli emit-queues \
  --lane finemath_complement --out-dir "$WORK_DIR/queues" \
  --n-draw 1600000 --pilot-n 1000 --enable-thinking false
```

### Step 3 — Execute Scoring (`qwen_fast_runner.py`) & Capped-Thinking Safety Guards

Before dispatching any `--thinking-budget <K>` queue over HTTP, `qwen_fast_runner.py` enforces:
1. **Uniform queue invariant:** `K >= 16`, `not --structured-json`, every case has `enable_thinking=True`, and `max_completion_tokens >= K + 96`.
2. **Receipt isolation:** `thinking_budget` (and `thinking_budget_mode` when non-`native`) is recorded in the receipt start manifest only when set.
3. **Live pre-flight probe** (`_probe_thinking_budget`, skipped only with `--skip-thinking-budget-probe`): verifies HTTP 200, `finish_reason == "stop"`, bounded `reasoning_tokens`, matching `token_ids` length, and non-empty stripped `content`.

| Tier | Server Launch (`runs/qwen_h100_serve.sh`) | Runner Mode (`qwen_fast_runner.py`) | MTP (`k=3`) |
| :--- | :--- | :--- | :---: |
| **Tier 1 (Default)** | `--engine vllm --reasoning-config auto --mtp-tokens 3` | `--thinking-budget K --thinking-budget-mode native` | Enabled |
| **Tier 2 (Workaround)** | `VLLM_USE_V2_MODEL_RUNNER=0` / `--mtp-tokens 0` | `--thinking-budget K --thinking-budget-mode native` | Optional (`0`) |
| **Tier 3A (vLLM LP)** | `--engine vllm --mtp-tokens 0 --thinking-budget-logits-processor` | `--thinking-budget K --thinking-budget-mode vllm-xargs` | Disabled (`0`) |
| **Tier 3B (SGLang LP)** | `--engine sglang --mtp-tokens 0 --thinking-budget-logits-processor` | `--thinking-budget K --thinking-budget-mode sglang-custom` | Disabled (`0`) |

Run `qwen_fast_runner.py` on each emitted queue (resuming cleanly after preemption by re-running the identical command):

```bash
python3 -m scripts.data_audit.qwen_fast_runner \
  --queue "$QUEUE_JSONL" \
  --queue-sha256 "$QUEUE_SHA256" \
  --receipt "$RECEIPT_JSONL" \
  --schema qwen-selection-v1 --checkpoint "$CHECKPOINT" --revision "$REVISION" \
  --endpoint http://127.0.0.1:8000 --concurrency 512 --fsync-batch-size 128 \
  --local-tokenizer --snapshot-config "$SNAPSHOT_DIR/config.json" \
  --allow-cross-node-resume --graceful-drain-seconds 20 --lock-wait-seconds 95 \
  --require-complete --wall-seconds 21600 --request-timeout-seconds 240
```

### Step 4 — Compile Verified Allowlists & Stage C Configs (`qwen_prepack_cli.py compile`)

```bash
python3 -m scripts.data_audit.qwen_prepack_cli compile \
  --out-dir "$WORK_DIR/compiled" \
  --snapshot-config "$SNAPSHOT_DIR/config.json" \
  --tinygsm-check-benchmark "$WORK_DIR/checks/tinygsm_check.json" \
  --tinygsm-check-receipt "$WORK_DIR/receipts/tinygsm_check_winner.jsonl" \
  --tinygsm-prod-receipt "$WORK_DIR/receipts/tinygsm_prod.jsonl" \
  --tinygsm-metadata "$WORK_DIR/queues/tinygsm_metadata.jsonl" \
  --python-synth-check-benchmark "$WORK_DIR/checks/python_synth_check.json" \
  --python-synth-check-receipt "$WORK_DIR/receipts/python_synth_check_winner.jsonl" \
  --python-synth-prod-receipt "$WORK_DIR/receipts/python_synth_prod.jsonl" \
  --python-synth-metadata "$WORK_DIR/queues/python_synth_metadata.jsonl" \
  --smoltalk-target 11850 --magicoder-target 3650 \
  --finemath-checked-benchmark "$WORK_DIR/checks/finemath_checked_check.json" \
  --finemath-checked-check-receipt "$WORK_DIR/receipts/finemath_checked_check.jsonl" \
  --finemath-checked-prod-receipt "$WORK_DIR/receipts/finemath_checked_prod.jsonl" \
  --finemath-checked-metadata "$WORK_DIR/queues/finemath_checked/finemath_checked_metadata.jsonl" \
  --finemath-checked-target-tokens 458898801 \
  --finemath-complement-benchmark "$WORK_DIR/checks/finemath_complement_check.json" \
  --finemath-complement-check-receipt "$WORK_DIR/receipts/finemath_complement_check.jsonl" \
  --finemath-complement-pilot-receipt "$WORK_DIR/receipts/finemath_complement_pilot_1k.jsonl" \
  --finemath-complement-metadata "$WORK_DIR/queues/finemath_complement/finemath_complement_shard_metadata.jsonl" \
  --finemath-complement-target-tokens 994280735 \
  --complement-pilot-report "$WORK_DIR/reports/complement_pilot_decision.json" \
  $(for r in "$WORK_DIR"/receipts/finemath_complement_shard_*.jsonl; do echo --finemath-complement-prod-receipt "$r"; done)
```

---

## 5. Container / Kubernetes Deployment Notes

Separate CPU prep, GPU scoring, and CPU compilation into three independent jobs so zero GPU-hours are spent on snapshot downloads, queue generation, or allowlist compilation:

1. **CPU Prep:** Pin the Hugging Face snapshot to shared persistent storage, verify `snapshot_active_params.json`, and run `qwen_prepack_cli.py emit-check` and `emit-queues --workers 16` (zero-torch spawned workers, deterministic parity with `--workers 1`).
2. **4× H200 / 4× H100 GPU Scoring:** Launch `runs/qwen_h100_serve.sh` inside `vllm/vllm-openai:qwen4` (mount large shared memory `>= 25 GiB` on H100 for `--engram-mode auto`), run `qwen_fast_runner.py --backend http` with `CUDA_VISIBLE_DEVICES=""` and local NVMe cache directories (`XDG_CACHE_HOME`, `VLLM_CACHE_ROOT`, `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `FLASHINFER_WORKSPACE_DIR`), and persist only durable receipts and queues to shared storage.
3. **CPU Compile:** Run `qwen_prepack_cli.py compile` to verify every check gate, generate SHA-256-pinned allowlists (gzipped as `.json.gz` in `configs/allowlists/`), and assert exact integer `C_data` parity (`15,234,422,109,509,222,400` FLOPs in `configs/data/data_card_stageC.json`).
