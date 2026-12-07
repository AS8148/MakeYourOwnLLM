# 4× NVIDIA H200 (141GB) / H100 (80GB) Hyper-Optimized Qwen4-35B-A3B Inference Stack & v8.1 5-Lane Operator Runbook

> **Scope & Audit Guarantee:** This stack runs official **`Qwen/Qwen4-35B-A3B-FP8`** on **4× NVIDIA H200 SXM (141GB HBM3e, `sm_90`)** or **4× NVIDIA H100 (80GB SXM5 / PCIe, `sm_90`)** with **zero silent quality loss**, **100% `qwen-selection-v1` receipt schema compatibility** (passing `qwen_sft_selection.verified_scores` and all five v8.1 pre-packing receipt loaders, including multi-shard merged receipts for Lane 4 `FineMath COMPLEMENT` and Lane 5 `MetaMathQA` `mm:` IDs), **zero new external dependencies** in `pyproject.toml`, and **zero modifications** to §7 fixed course files or legacy `qwen_selection_worker.py`.
>
> **Status:** **APPROVED — GOAL ACHIEVED (Pass 11)** (`v8.1 — HYBRID_0FLOP_PLUS_5LANE`, receipt `cs433-v8p1-prepack-verification-receipt`). All numbers below are synchronized 100% with [prepack-verification-receipt.json](./prepack-verification-receipt.json).

---

## 1. Why Consumer / Looped Stacks Are Rejected on 4× H200 / H100 (`sm_90`)

| Project / Stack | Why It Appears Fast Online | Why Rejected for CS433 on 4× H200 / H100 (`sm_90`) |
| :--- | :--- | :--- |
| **`Basalt` / `qwen4-basalt-nvfp4`** | Custom Blackwell `sm_120` NVFP4 (`FP4 E2M1`) kernels on RTX 5090. | **Incompatible architecture + lossy 4-bit quant:** Hopper (`sm_90`) lacks native Blackwell FP4 tensor cores; software dequant erases throughput gains, and 4-bit weight quantization risks degrading subtle math/code check-suite boundaries. |
| **`qwengine`** | Single-stream consumer GPU engine tuned for low-batch latency on 1 GPU. | **Wrong regime & missing audit contract:** Targets single-user `bs=1` latency rather than high-throughput `DP=4` batched scoring (`508K–2.11M` calls); lacks vLLM/SGLang continuous batching, FP8 Hopper DeepGEMM, and verified `return_token_ids` + `prompt_token_ids` + `reasoning_tokens` audit telemetry. |
| **`yasakani`** | Community aggressive-quant / experimental runtime (2-bit/4-bit or non-Qwen4 model focus). | **Lossy / unverified model support:** Aggressive low-bit quantization violates our no-quality-loss contract and fails strict OpenAI audit-extension parity (`prompt_token_ids`, `token_ids`, exact `reasoning_tokens`). |
| **`Looped-Qwen4-35B-A3B`** | Weight-tying / recurrent depth looping trades compute for extra reasoning passes. | **1.4×–1.8× slower & breaks `C_data` FLOPs:** Looping multiplies per-token active FLOPs (`C_data`) without matching our frozen `3.8B`-active-param v8.1 budget and slows throughput on Hopper. |

---

## 2. Production Hopper Stack, Client Runner & Unified CLI

### Serving Stack (`runs/qwen_h100_serve.sh`)
- **Primary (`--engine vllm`, `vllm/vllm-openai:qwen4`):**
  - **Model:** Official `Qwen/Qwen4-35B-A3B-FP8` (`39.7 GB` GPU weights per replica — native Hopper FP8 Tensor Cores + DeepGEMM via `VLLM_USE_DEEP_GEMM=1`).
  - **Parallelism:** `DP=4, TP=1` (`--data-parallel-size 4 --tensor-parallel-size 1 --api-server-count 4`) — zero cross-GPU all-reduce overhead; mature Python frontend preserves 100% OpenAI audit extensions (`prompt_token_ids`, `token_ids`, `reasoning_tokens`).
  - **Shared Engram Offload:** `--engram-config '{"cpu_offload":true,"dp_shared_memory":true}'` places a single shared `20.5 GB` FP8 Engram table in `/dev/shm` across all 4 DP ranks (requires `>= 25 GB` `/dev/shm` — e.g. Docker `--shm-size=32g`). On **4×H200 (141GB)**, abundant HBM3e (~`4.8 TB/s`, `96K/12K` tok/s total) dramatically expands KV-cache capacity and eliminates KV preemption at concurrency `512+`.
  - **Throughput Knobs:** `--language-model-only`, `--max-model-len 4096`, `--gpu-memory-utilization 0.92`, `--max-num-seqs 256`, `--max-num-batched-tokens 16384`, `--enable-prefix-caching`, `--enable-chunked-prefill`, `--kv-cache-dtype auto` (sweep `auto` vs `fp8` vs `nvfp4`), `--attention-config.indexer_kv_dtype fp8`, `--disable-flashinfer-autotune`, `--reasoning-parser qwen4`, and lossless greedy MTP (`--speculative-config '{"method":"mtp","num_speculative_tokens":3,"index_share_for_mtp_iteration":true}'`).
- **Runner-up (`--engine sglang`, SGLang Day-0 Qwen4):**
  - `--dp-size 4 --tp-size 1 --ple-offload-embedding --attention-backend flashinfer --qsa-indexer-dtype fp8_e4m3 --reasoning-parser qwen4` with `--speculative-algorithm NEXTN --speculative-num-steps 3` (or optional `--dflash2-model <path>` for `DFlash2`).

### Client Runner (`scripts/data_audit/qwen_fast_runner.py`) & Unified CLI (`scripts/data_audit/qwen_prepack_cli.py`)
`qwen_fast_runner.py` eliminates all six throughput bottlenecks of `qwen_selection_worker.py` (while leaving `qwen_selection_worker.py` 100% untouched), recognizes `mm:` Lane 5 priority check IDs alongside `fmc:` / `fm:` / `tg:` / `py:`, and pairs directly with the new stdlib-only **`scripts/data_audit/qwen_prepack_cli.py`** (`emit-check`, streaming `<= 1 GB` RAM `emit-queues`, and `compile`):

| Operational Step | Legacy Manual Script Gap (Closed in v8.1) | Unified `qwen_prepack_cli.py` + `qwen_fast_runner.py` Remediation |
| :--- | :--- | :--- |
| Check-suite emission (`emit-check`) | Ad-hoc per-lane Python snippets to build benchmarks/queues. | Single command emits frozen benchmark JSON + SHA-256-pinned worker/fast-runner JSONL queues for any lane (`tinygsm`, `python_synth`, `finemath_checked`, `finemath_complement`, `metamath`, `all`) reproducing the **exact receipt `benchmark_sha256`** on all 3 self-built lanes (`finemath_checked`, `finemath_complement`, `metamath`). |
| Production queue emission (`emit-queues`) | Materializing `1.60M` Lane 4 docs in RAM risked OOM on 48 GiB hosts; `utf8 // 4` proxy underestimated BPE by `-20.3%` to `-21.6%`. | Streaming `<= 1 GB` RAM 64-shard uniform stratified Lane 4 emitter (`--n-draw`, `--num-shards`, `--pilot-n`) defaulting to batched **`exact_bpe=True`** (`_BPE_BATCH_SIZE=512`, `num_threads=8`: live 1-shard benchmark `67.33s` for `63,720` scanned -> `25,000` emitted + `16` pilot, `+1.33s` / `+2.0%` vs `utf8 // 4`, `940.8 MB` peak RSS; `--fast-proxy-bpe` strictly for unit tests), plus Lane 5 MetaMathQA stratified pool (`--max-candidates 40000` or `20000`). |
| High-throughput scoring (`qwen_fast_runner.py`) | Legacy worker capped at 64 in-flight, 938K `fsync`, `Connection: close`. | Scales to `512–2,048` in-flight, crash-safe `GroupCommitReceipt` (`--fsync-batch-size 128`), persistent HTTP keep-alive, verified `--local-tokenizer`, LPT prefix-cache batching, and `--structured-json` (strictly gated to `enable_thinking=False`). |
| Artifact compilation (`compile`) | Manual allowlist wiring, pilot gating, and `C_data` reconciliation. | Validates receipt check gates + `complement-pilot` JSON, meters exact Lane 4 pilot FLOPs (`--finemath-complement-pilot-receipt` / `pilot_receipt_summary.pilot_c_data_flops`) & SFT A/B opposite-arm receipts (`--*-ab-check-receipt`), enforces canonical PT targets (`458,898,801` / `994,280,735`), writes SHA-256-pinned allowlists, emits `final_pt.json` & `final_sft.json` with automatic per-lane deterministic fallback (`data_flops: 0`), and asserts exact integer `C_data` parity. |

---

## 3. Mandatory Pre-Run `config.json` Active-Parameter & `C_data` Pin

Before launching production scoring or metering `C_data`, pin the exact snapshot revision and verify active parameters from the local snapshot's `config.json` (and verify the `full_attention` Q-projection tensor shape against checkpoint metadata):

```bash
export SNAPSHOT_DIR="/models/Qwen4-35B-A3B-FP8/snapshots/<40-hex-revision>"
export CHECKPOINT="Qwen/Qwen4-35B-A3B-FP8"
export REVISION="$(basename "$SNAPSHOT_DIR")"
export WORK_DIR="/work/v8p1"

python3 -c '
import json
from scripts.data_audit.reviewed_sft_clean import load_active_params_from_snapshot_config
info = load_active_params_from_snapshot_config("'"$SNAPSHOT_DIR"'/config.json")
print(json.dumps(info, indent=2))
'
```

Pass `--snapshot-config "$SNAPSHOT_DIR/config.json"` to `qwen_fast_runner.py`, `qwen_h100_benchmark.py`, and `qwen_prepack_cli.py compile` so every `C_data` calculation is SHA-256 bound to the exact served weights rather than the `3.8B` pre-run reference estimate.

---

## 4. Operator Runbook (4× H200-141GB / 4× H100-80GB)

### Step 1 — Launch Server & Pre-Flight Hardware Checks

```bash
bash runs/qwen_h100_serve.sh \
  --engine vllm \
  --snapshot-dir "$SNAPSHOT_DIR" \
  --checkpoint "$CHECKPOINT" \
  --kv-cache-dtype auto \
  --mtp-tokens 3 \
  --port 8000
```

`runs/qwen_h100_serve.sh` validates `>= 4` Hopper GPUs (`>= 76,000 MiB` VRAM each, classifying **H200 SXM [141GB HBM3e]** vs **H100 SXM5 [80GB HBM3]** vs **H100 PCIe [80GB HBM2e]**), `>= 48 GiB` host RAM (`>= 32 GiB` hard min), and `>= 25 GiB` `/dev/shm`.

### Step 2 — Emit Frozen Check Suites & Run 5-Minute Hopper Micro-Benchmark Sweep (`qwen_prepack_cli.py` + `qwen_h100_benchmark.py`)

```bash
# 2a. Emit frozen check benchmarks + worker/fast-runner JSONL queues for PT & Lane 5
python3 -m scripts.data_audit.qwen_prepack_cli emit-check \
  --lane finemath_checked --out-dir "$WORK_DIR/checks"
python3 -m scripts.data_audit.qwen_prepack_cli emit-check \
  --lane finemath_complement --out-dir "$WORK_DIR/checks"
python3 -m scripts.data_audit.qwen_prepack_cli emit-check \
  --lane metamath --out-dir "$WORK_DIR/checks"
# (For tinygsm / python_synth, pass --benchmark <frozen_check.json> from verify_prepack_design.py)

# 2b. Micro-benchmark & 100% verdict-parity sweep on finemath_audit (174 cases)
python3 -m scripts.data_audit.qwen_h100_benchmark sweep \
  --lane finemath_audit \
  --queue "$WORK_DIR/checks/finemath_checked_check.jsonl" \
  --benchmark "$WORK_DIR/checks/finemath_checked_check.json" \
  --checkpoint "$CHECKPOINT" --revision "$REVISION" \
  --endpoint http://127.0.0.1:8000 \
  --snapshot-config "$SNAPSHOT_DIR/config.json" \
  --sweep "baseline_c128:concurrency=128,kv=auto,mtp=3,structured=0,local_tok=1" \
  --sweep "high_c256:concurrency=256,kv=auto,mtp=3,structured=0,local_tok=1" \
  --sweep "high_c512:concurrency=512,kv=auto,mtp=3,structured=0,local_tok=1" \
  --sweep "structured_c512:concurrency=512,kv=auto,mtp=3,structured=1,local_tok=1" \
  --out "$WORK_DIR/reports/hopper_finemath_sweep.json"
```

Repeat `--lane finemath_complement` (`194` cases, `sha256 c6c49ee1...`) and `--lane metamath` (`200` cases, `sha256 28ee813e...`), adopting ONLY a configuration with `all_parity_passed == true` and `check_report.passed == true`.

### Step 3 — Mandatory SFT `enable_thinking=False` vs `True` A/B Decision Gate (All 3 SFT Lanes: TinyGSM, Python-Synth, MetaMathQA)

Score `tinygsm_check` (`625` cases), `python_synth_check` (`391` cases), and `metamath_check` (`200` cases) under BOTH `enable_thinking=False` and `enable_thinking=True`, then run the automated `<= 2.0` pp decision gate on each lane:

```bash
for LANE in tinygsm python_synth metamath; do
  python3 -m scripts.data_audit.qwen_h100_benchmark sft-ab-gate \
    --lane "$LANE" \
    --benchmark "$WORK_DIR/checks/${LANE}_check.json" \
    --false-receipt "$WORK_DIR/receipts/${LANE}_check_think_false.jsonl" \
    --true-receipt "$WORK_DIR/receipts/${LANE}_check_think_true.jsonl" \
    --snapshot-config "$SNAPSHOT_DIR/config.json" \
    --out "$WORK_DIR/reports/${LANE}_ab_gate.json"
done
```

**Lane 5 (`MetaMathQA`) automatic sizing rule:**
- If `metamath` adopts `enable_thinking=False` (OR if running on **4×H200 SXM** in `True`): emit **`--max-candidates 40000`** (`<= 6`/parent across all `6,859` clean parents).
- If `metamath` requires `enable_thinking=True` on **4×H100 SXM5**: auto-cap to **`--max-candidates 20000`** (`<= 3`/parent) so 5-lane `T/T/F/F/T20k` fits cleanly within `<= 22.0h` wall!

### Step 4 — Streaming Queue Emission & Mandatory 2-Min 1,000-Doc Lane 4 `complement-pilot` (`<= 22.0h` Cap Including Lane 5!)

```bash
# 4a. Streaming <=1 GB RAM emission (default exact_bpe=True via batched tiktoken; 67.33s/shard, 940.8 MB RSS)
python3 -m scripts.data_audit.qwen_prepack_cli emit-queues \
  --lane finemath_complement --out-dir "$WORK_DIR/queues" \
  --n-draw 1600000 --pilot-n 1000 --enable-thinking false

python3 -m scripts.data_audit.qwen_prepack_cli emit-queues \
  --lane finemath_checked --out-dir "$WORK_DIR/queues" --enable-thinking false

python3 -m scripts.data_audit.qwen_prepack_cli emit-queues \
  --lane metamath --out-dir "$WORK_DIR/queues" \
  --max-candidates "$LANE5_MAX_CANDIDATES" --enable-thinking "$LANE5_ENABLE_THINKING"

# 4b. Score the 1,000-doc pilot via qwen_fast_runner, then run complement-pilot (Lane 5 included in <=22.0h cap!)
LANE5_PILOT_FLAGS=(--lane5-candidates "$LANE5_MAX_CANDIDATES")
if [[ "${LANE5_ENABLE_THINKING:-false}" == "true" ]]; then
  LANE5_PILOT_FLAGS+=(--lane5-enable-thinking)
fi
python3 -m scripts.data_audit.qwen_h100_benchmark complement-pilot \
  --prefill-tok-s "$MEASURED_PREFILL_TOK_S" \
  --decode-tok-s "$MEASURED_DECODE_TOK_S" \
  --mean-bpe 1556.09 \
  --pilot-receipt "$WORK_DIR/receipts/finemath_complement_pilot_1k.jsonl" \
  --sft-mode "$STEP3_SFT_MODE" \
  "${LANE5_PILOT_FLAGS[@]}" \
  --max-wall-hours 22.0 \
  --snapshot-config "$SNAPSHOT_DIR/config.json" \
  --out "$WORK_DIR/reports/complement_pilot_decision.json"
```

If `enable_lane4 == true` (`4×H200 SXM` or `4×H100 SXM5`) and `n_draw` differs materially from `1.60M`, re-emit Lane 4 with `--n-draw "$RECOMMENDED_N_DRAW" --pilot-n 0` (`<= 1 GB` RAM streaming). If `enable_lane4 == false` (e.g., derated PCIe node), skip Lane 4 — `compile` automatically falls back to **4-lane no-L4 (`L1+L2+L3+L5`) + v8/v8.1 0-FLOP cleanup (`data_flops: 0`)**!

### Step 5 — Execute Production Scoring (`qwen_fast_runner.py`) & Compile Allowlists/Configs (`qwen_prepack_cli.py compile`)

Run `qwen_fast_runner.py` sequentially on each emitted queue (do NOT pass `--structured-json` on any `enable_thinking=True` lane; resume cleanly after any interruption by re-running the identical command), then compile all allowlists and §7-valid data configs in one atomic step:

```bash
# Score Lane 5 MetaMathQA (40K @ False or 20K/40K @ True)
python3 -m scripts.data_audit.qwen_fast_runner \
  --queue "$WORK_DIR/queues/metamath/metamath_prod_think_${LANE5_ENABLE_THINKING}.jsonl" \
  --queue-sha256 "$METAMATH_QUEUE_SHA" \
  --receipt "$WORK_DIR/receipts/metamath_prod.jsonl" \
  --schema qwen-selection-v1 --checkpoint "$CHECKPOINT" --revision "$REVISION" \
  --endpoint http://127.0.0.1:8000 --concurrency 512 --fsync-batch-size 128 \
  --local-tokenizer --snapshot-config "$SNAPSHOT_DIR/config.json" \
  --max-prompt-tokens "$METAMATH_MAX_PROMPT" --max-completion-tokens "$METAMATH_MAX_COMP" \
  --wall-seconds 21600 --request-timeout-seconds 240

# (Run Lanes 1, 2, 3, and — if enable_lane4==true — each Lane 4 shard queue from finemath_complement_shard_manifest.json)

# Compile all verified allowlists, emit final_pt.json & final_sft.json (with auto-fallback), & prove exact C_data parity:
python3 -m scripts.data_audit.qwen_prepack_cli compile \
  --out-dir "$WORK_DIR/compiled" \
  --snapshot-config "$SNAPSHOT_DIR/config.json" \
  --tinygsm-check-benchmark "$WORK_DIR/checks/tinygsm_check.json" \
  --tinygsm-check-receipt "$WORK_DIR/receipts/tinygsm_check_winner.jsonl" \
  --tinygsm-ab-check-receipt "$WORK_DIR/receipts/tinygsm_check_opposite_arm.jsonl" \
  --tinygsm-prod-receipt "$WORK_DIR/receipts/tinygsm_prod.jsonl" \
  --tinygsm-metadata "$WORK_DIR/queues/tinygsm_metadata.jsonl" \
  --python-synth-check-benchmark "$WORK_DIR/checks/python_synth_check.json" \
  --python-synth-check-receipt "$WORK_DIR/receipts/python_synth_check_winner.jsonl" \
  --python-synth-ab-check-receipt "$WORK_DIR/receipts/python_synth_check_opposite_arm.jsonl" \
  --python-synth-prod-receipt "$WORK_DIR/receipts/python_synth_prod.jsonl" \
  --python-synth-metadata "$WORK_DIR/queues/python_synth_metadata.jsonl" \
  --smoltalk-target 11850 --magicoder-target 3650 \
  --metamath-check-benchmark "$WORK_DIR/checks/metamath_check.json" \
  --metamath-check-receipt "$WORK_DIR/receipts/metamath_check_winner.jsonl" \
  --metamath-ab-check-receipt "$WORK_DIR/receipts/metamath_check_opposite_arm.jsonl" \
  --metamath-prod-receipt "$WORK_DIR/receipts/metamath_prod.jsonl" \
  --metamath-metadata "$WORK_DIR/queues/metamath/metamath_metadata.jsonl" \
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

## 5. 4×H200 SXM vs 4×H100 SXM5 vs 4×H100 PCIe Wall-Clock & `C_data` Projections (5-Lane v8.1 vs 4-Lane No-L4 Fallback)

Generated via `python3 -m scripts.data_audit.qwen_h100_benchmark project` and verified in [prepack-verification-receipt.json](./prepack-verification-receipt.json) using exact measured v8.1 prompt BPEs (`198 / 660 / 1,175 / 1,217 / 605`, `+0.5h` net cluster setup overhead, `3.8B` pre-run reference active parameters; re-run with measured tok/s and `--snapshot-config` on the live node):

| Hardware Target (4 GPUs, DP=4) | Plan & Calls | Mode (`L1/L2/L3/L4/L5`) | Expected Wall (GPUh) | Official 70%-Derated + Cons. Wall (GPUh) | `+10%` Tok Stress (Der70+Cons.) | Mode `F/F/F(/F)/F` Der70+Cons. (GPUh) | Expected `C_data` (Listed Mode / All-`False`) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: | :---: |
| **4× H200 SXM** (`96K / 12K`, `141GB`) | **5-Lane v8.1 (`1.60M` L4, `40K` L5, `2,109,300`)** | `T/T/F/F/T40k` | **`11.16h` (`44.64`)** | **`18.12h` (`72.47`)** | **`19.13h` (`76.52`)** | **`14.81h` (`59.26`)** | `1.975e19` / `1.929e19` |
| **4× H200 SXM** (`96K / 12K`, `141GB`) | **5-Lane v8.1 Pilot (`1.547M` L4, `40K` L5, `2,056,259`)** | `T/T/F/F/T40k` | **`10.92h` (`43.67`)** | **`17.74h` (`70.98`)** | **`18.73h` (`74.92`)** | — | `1.924e19` |
| **4× H200 SXM** (`96K / 12K`, `141GB`) | 4-Lane No-L4 Fallback (`508,106`) | `T/T/F/—/F40k` | `3.53h` (`14.10`) | `6.10h` (`24.42`) | — | `3.58h` (`14.33`) | `4.281e18` / `3.936e18` |
| **4× H100 SXM5** (`88K / 8.8K`, `80GB`) | **5-Lane v8.1 (`1.60M` L4, `40K` L5, `2,109,300`)** | `T/T/F/F/F40k` | **`12.66h` (`50.64`)** | **`20.70h` (`82.82`)** | **`21.81h` (`87.24`)** | **`17.26h` (`69.06`)** | `1.964e19` / `1.929e19` |
| **4× H100 SXM5** (`88K / 8.8K`, `80GB`) | **5-Lane v8.1 (`1.60M` L4, `20K` L5, `2,089,300`)** | `T/T/F/F/T20k` | **`12.82h` (`51.27`)** | **`21.13h` (`84.51`)** | `22.23h` (`88.91`) | **`17.69h` (`70.75`, `F/F/F/F/T20k`)** | `1.959e19` / `1.925e19` |
| **4× H100 SXM5** (`88K / 8.8K`, `80GB`) | **5-Lane v8.1 Pilot (`1.547M` L4, `20K` L5, `2,036,259`)** | `T/T/F/F/T20k` | **`12.54h` (`50.16`)** | **`20.69h` (`82.77`)** | **`21.76h` (`87.05`)** | — | `1.909e19` |
| **4× H100 SXM5** (`88K / 8.8K`, `80GB`) | 4-Lane No-L4 Fallback (`508,106`) | `T/T/F/—/F40k` | `4.24h` (`16.94`) | `7.59h` (`30.34`) | — | `4.15h` (`16.58`) | `4.281e18` / `3.936e18` |
| **4× H100 PCIe (`44K / 4.4K`, `80GB`)** | 5-Lane v8.1 Pilot (`1.547M` L4, `20K` L5, `2,036,259`) | `T/T/F/F/T20k` | `24.58h` (`98.32`) | `40.89h` (`163.55`, **Auto-Fallback**) | `43.03h` | `34.01h` (`136.03`) | — |
| **4× H100 PCIe (`44K / 4.4K`, `80GB`)** | **4-Lane No-L4 Fallback (`508,106`)** | `T/T/F/—/F40k` | **`7.97h` (`31.88`)** | **`14.67h` (`58.68`)** | — | **`7.79h` (`31.16`)** | `4.281e18` / `3.936e18` |

On **4× H200 SXM (`96K/12K`, `96` H200h allowance)**, full 5-lane v8.1 scoring with **all 40,000 Lane 5 MetaMathQA candidates even in `enable_thinking=True`** (`2,109,300` calls) finishes in **`11.16h` expected (`44.64` H200h) / `18.12h` official 70%-derated+cons (`72.47` H200h <= `96.0`) / `19.13h` (`76.52` H200h) at `+10%` tokenizer expansion**! On **4× H100 SXM5 (`88K/8.8K`)**, full 5-lane v8.1 scoring fits comfortably under `<= 22.0h` wall in `T/T/F/F/F40k` (`20.70h`, `21.81h` at `+10%`) and `T/T/F/F/T20k` (`21.13h`; pilot-sized `20.69h` / `21.76h` at `+10%`), dropping to `17.26h` if all SFT lanes adopt `enable_thinking=False`. On a slower/derated **4× H100 PCIe** node, `complement-pilot` automatically falls back to **4-lane no-L4 (`L1+L2+L3+L5`, `7.97h` exp / `14.67h` der70+cons)** + v8/v8.1 0-FLOP cleanup!

---

## 5.1 Capped Thinking Budget (`--thinking-budget <K>`) & Sequential PT A/B Gate (`Stage B2.5`)

To bound runaway reasoning chains on SFT lanes (`SFT_THINKING_BUDGET=512`, `0` = uncapped) and enable short, budget-bounded reasoning on PT lanes (`PT_THINKING_BUDGET=64`, `0` = skip PT capped arm) without exceeding the `<= 22.0h` wall cap, the stack enforces per-request thinking budgets with a live pre-flight probe and sequential Lane 3 -> Lane 4 promotion gate.

### Reconciled 5-Lane Capped-Thinking Projection Table (`qwen_h100_benchmark.py project`)

Unified completion formulas:
- **SFT capped (`K`):** `exp = min(uncap_exp, round(0.75 * K) + 30)`, `cons = min(uncap_cons, K + 35)`.
- **PT capped (`K`):** `exp = K + 30`, `cons = K + 35`, `cap = max(256, K + 128)`.

| Hardware Target (4 GPUs, DP=4) | Capped-Thinking Profile (`1.60M` L4) | Mode (`L1/L2/L3/L4/L5`) | Expected Wall (GPUh) | Official 70%-Derated + Cons. Wall (GPUh) | `+10%` Tok Stress (Der70+Cons.) | Fits `<= 22.0h` | Expected `C_data` |
| :--- | :--- | :---: | ---: | ---: | ---: | :---: | ---: |
| **4× H200 SXM** (`96K / 12K`) | Uncapped SFT + `L3-F` + `L4-F` (`40K` L5) | `T/T/F/F/T40k` | `11.16h` (`44.64`) | `18.12h` (`72.47`) | `19.13h` | Yes | `1.975e19` |
| **4× H200 SXM** (`96K / 12K`) | **`SFT-C512` + `L3-F` + `L4-F` (`40K` L5)** | `T512/T512/F/F/T512-40k` | **`10.94h` (`43.75`)** | **`17.02h` (`68.07`)** | **`18.03h`** | **Yes** | `1.967e19` |
| **4× H200 SXM** (`96K / 12K`) | **`SFT-C512` + `L3-C64` + `L4-F` (`40K` L5)** | `T512/T512/C64/F/T512-40k` | **`11.36h` (`45.42`)** | **`17.49h` (`69.97`)** | **`18.51h`** | **Yes** | `1.981e19` |
| **4× H200 SXM** (`96K / 12K`) | **`SFT-C512` + `L3-C64` + `L4-C64` (`40K` L5)** | `T512/T512/C64/C64/T512-40k` | **`13.17h` (`52.69`)** | **`19.56h` (`78.23`)** | **`20.57h`** | **Yes** | `2.041e19` |
| **4× H200 SXM** (`96K / 12K`) | `SFT-C512` + `L3-C96` + `L4-C96` (`40K` L5) | `T512/T512/C96/C96/T512-40k` | `14.63h` (`58.52`) | `21.64h` (`86.57`) | `22.65h` | Yes | `2.089e19` |
| **4× H100 SXM5** (`88K / 8.8K`) | **`SFT-C512` + `L3-F` + `L4-F` (`20K` L5)** | `T512/T512/F/F/T512-20k` | **`12.52h` (`50.06`)** | **`19.72h` (`78.89`)** | **`20.82h`** | **Yes** | `1.952e19` |
| **4× H100 SXM5** (`88K / 8.8K`) | **`SFT-C512` + `L3-C64` + `L4-F` (`20K` L5)** | `T512/T512/C64/F/T512-20k` | **`13.08h` (`52.34`)** | **`20.37h` (`81.48`)** | **`21.47h`** | **Yes** | `1.966e19` |
| **4× H100 SXM5** (`88K / 8.8K`) | `SFT-C512` + `L3-C64` + `L4-C64` (`20K` L5) | `T512/T512/C64/C64/T512-20k` | `15.56h` (`62.24`) | `23.19h` (`92.74`) | `24.29h` | No (`pt-ab-gate` keeps `L4-F`) | `2.025e19` |

### Live Pre-Flight Probe (`_probe_thinking_budget`) & Queue Safety Guards

Before dispatching any `--thinking-budget <K>` queue over HTTP, `qwen_fast_runner.py` enforces:
1. **Uniform queue invariant:** `K >= 16`, `not --structured-json`, **every** case in the queue has `enable_thinking=True` (prevents operator error AND upstream vLLM `sync_batch` SWAP aliasing between budgeted and unbudgeted co-batched requests), and `max_completion_tokens >= K + 96`.
2. **Receipt isolation:** `thinking_budget` (and `thinking_budget_mode` when non-`native`) is added to the receipt start manifest ONLY when `--thinking-budget` is set, keeping backward-compatible `run_id` hashes for uncapped runs while isolating distinct budgets.
3. **1-request live pre-flight probe** (skipped only with `--skip-thinking-budget-probe`): sends a diagnostic math prompt with `probe_budget=16`, `max_completion_tokens=160`, `temperature=0`, `return_token_ids=True`, `include_reasoning=True`, capturing up to 512 bytes of non-200 HTTP error bodies verbatim, and asserts ALL of: HTTP 200, `finish_reason == "stop"`, `1 <= reasoning_tokens <= 28`, `completion_tokens > reasoning_tokens`, `len(token_ids) == completion_tokens`, non-empty `prompt_token_ids`, and non-empty stripped `content`.

### Fallback Tier Matrix

| Tier | Server Launch (`runs/qwen_h100_serve.sh`) | Runner Mode (`qwen_fast_runner.py`) | MTP (`k=3`) | When to Use |
| :--- | :--- | :--- | :---: | :--- |
| **Tier 1 (Default)** | `--engine vllm --reasoning-config auto --mtp-tokens 3` | `--thinking-budget K --thinking-budget-mode native` | **Enabled** | Primary 4×H200/H100 production mode (native vLLM `thinking_token_budget`). |
| **Tier 2 (V2 / MTP Workaround)** | `VLLM_USE_V2_MODEL_RUNNER=0` and/or `--mtp-tokens 0` with `--reasoning-config auto` | `--thinking-budget K --thinking-budget-mode native` | Optional (`0`) | If live probe reports V2 model runner / speculative rejection on native `thinking_token_budget`. |
| **Tier 3A (vLLM Custom LP)** | `--engine vllm --mtp-tokens 0 --thinking-budget-logits-processor` | `--thinking-budget K --thinking-budget-mode vllm-xargs` | **Disabled (`0`, hard-enforced)** | Fallback using prompt-suffix-aware `scripts.data_audit.vllm_thinking_budget_lp:ThinkingBudgetLogitsProcessor` (`vllm_xargs.thinking_budget`). |
| **Tier 3B (SGLang Custom LP)** | `--engine sglang --mtp-tokens 0 --thinking-budget-logits-processor` | `--thinking-budget K --thinking-budget-mode sglang-custom` | **Disabled (`0`, hard-enforced)** | SGLang fallback (`--enable-custom-logit-processor`, `custom_params.thinking_budget`). |

### Sequential PT A/B Gate (`Stage B2.5`) & `rearm-queue`

In `runs/rcp_qwen_pipeline.sh phase-b`, **Stage B2.5** runs strictly after Stage B2 (`hopper_finemath_sweep.json`) and strictly BEFORE Stage B3 (Lane 4 1,000-doc pilot):
1. Runs `qwen_h100_benchmark.py pt-ab-gate` on **Lane 3 (`finemath_audit`) FIRST** using live `(meas_pre, meas_dec)` and Stage B1's resolved `EFFECTIVE_SFT_MODE` + `SFT_THINKING_BUDGET`, then on **Lane 4 (`finemath_complement`) SECOND** passing `--lane3-thinking-budget "$L3_BUDGET"` for joint `<= 22.0h` wall conditioning.
2. Promotes a lane to `"capped_thinking"` when capped rescues a failing `False` arm within `<= 22.0h`, OR when both pass within `<= 22.0h`, headline regression `<= 2.0` pp, per-class regression `<= 7.0` pp, and (`--prefer-capped-thinking` / `PREFER_PT_CAPPED_THINKING=1` OR headline gain `>= 2.0` pp).
3. For any promoted PT lane, streams Phase A's queues/manifest in `O(1)` RAM via `qwen_prepack_cli.py rearm-queue` into isolated `queues/finemath_{checked,complement}_capped/` directories (preserving `metadata_path`/`metadata_sha256` bit-for-bit), scores the pilot & production queues with `--thinking-budget`, and wires winning vs losing check receipts into `phase-c` `compile` (`--finemath-*-ab-check-receipt`) for exact integer `C_data` parity.

---

## 6. EPFL RCP Cluster Deployment Guide

Deploy the v8.1 5-lane scoring workflow on **EPFL RCP (Run:ai / Kubernetes)** via [runs/rcp_qwen_pipeline.sh](../runs/rcp_qwen_pipeline.sh) in three cleanly separated phases so **0.00 GPUh** are wasted on HF downloads, parallel CPU queue emission, or final allowlist compilation:

### Phase A — CPU-Only Prep Pod (`0.00` GPUh, 16 CPU cores)
Pins the HF snapshot to PVC, writes `snapshot_active_params.json`, emits frozen check suites, and parallel-emits all production queues (`--workers 16`, zero-torch spawned workers, bit-for-bit identical to `--workers 1`) into isolated per-arm directories (`finemath_complement/`, `finemath_checked/`, `metamath_40k_think_false/`, `metamath_40k_think_true/`, `metamath_20k_think_true/`, plus optional `tinygsm_think_{false,true}/` and `python_synth_think_{false,true}/`):

```bash
runai submit qwen4-phase-a \
  -i <your-cpu-venv-image> \
  --cpu 16 --memory 64G \
  --pvc <pvc-name>:/mnt/scratch \
  -e WORK_DIR=/mnt/scratch/qwen4_v8p1 \
  -e NANOCHAT_BASE_DIR=/mnt/scratch/nanochat_cache \
  -e WORKERS=16 \
  -- bash /mnt/scratch/CS433-project-build-your-own-llm/runs/rcp_qwen_pipeline.sh phase-a
```

### Phase B — Resumable 4×H200 (141GB) / 4×H100 (80GB) Pod
Uses `vllm/vllm-openai:qwen4` directly (zero `torch`/`pyarrow` imports in `qwen_fast_runner.py --backend http`, `CUDA_VISIBLE_DEVICES=""` for the client process, `--allow-cross-node-resume --graceful-drain-seconds 20 --lock-wait-seconds 95 --require-complete --fsync-batch-size 256 --fsync-interval-seconds 5.0`), ordered PID-1 `SIGTERM` draining, and atomic `.done` sentinels (written ONLY when `rc == 0` and `remaining_unfinished_cases == 0`):

```bash
# 4x H200 (141GB HBM3e): --engram-mode auto resolves to GPU-resident Engram (`{"cpu_offload":false}`,
# auto-tuning --max-num-seqs 512 and --max-num-batched-tokens 32768, needing only >= 4 GiB /dev/shm).
# On 4x H100 (80GB): --engram-mode auto resolves to shared CPU Engram (`dp_shared_memory: true`),
# which REQUIRES `--large-shm` (>= 25 GiB /dev/shm) and >= 48 GiB cgroup RAM!
runai submit qwen4-phase-b \
  -i vllm/vllm-openai:qwen4 \
  -g 4 --cpu 24 --memory 96G --large-shm \
  --pvc <pvc-name>:/mnt/scratch \
  -e WORK_DIR=/mnt/scratch/qwen4_v8p1 \
  -e ENGRAM_MODE=auto \
  -e CONCURRENCY=512 \
  -e LOCAL_CACHE_ROOT=/tmp/qwen4_cache \
  -e RUNNER_PYTHON=python3 \
  -e CLI_PYTHON=/mnt/scratch/CS433-project-build-your-own-llm/.venv/bin/python \
  -- bash /mnt/scratch/CS433-project-build-your-own-llm/runs/rcp_qwen_pipeline.sh phase-b
```

### Phase C — CPU-Only Compile Pod (`0.00` GPUh)
Verifies all check-suite gates, pilot reports, and receipts, writes SHA-256-pinned allowlists, and emits `final_pt.json` & `final_sft.json` with exact integer `C_data` parity:

```bash
runai submit qwen4-phase-c \
  -i <your-cpu-venv-image> \
  --cpu 8 --memory 32G \
  --pvc <pvc-name>:/mnt/scratch \
  -e WORK_DIR=/mnt/scratch/qwen4_v8p1 \
  -- bash /mnt/scratch/CS433-project-build-your-own-llm/runs/rcp_qwen_pipeline.sh phase-c
```

### PVC vs. Local NVMe Caches & Live Stage B2/B4 Verification
- **PVC (`/mnt/scratch/qwen4_v8p1`)** stores durable state ONLY: pinned HF snapshot, emitted queues, append-only `qwen-selection-v1` receipts (protected by `--lock-wait-seconds 95` across NFSv4 lease expiry on preemption), telemetry JSONs, and atomic `.done` sentinels.
- **Local NVMe (`LOCAL_CACHE_ROOT=/tmp/qwen4_cache_$(id -u)`)** absorbs all high-IOPS compiler & kernel caches (`XDG_CACHE_HOME`, `VLLM_CACHE_ROOT`, `TRITON_CACHE_DIR`, `TORCHINDUCTOR_CACHE_DIR`, `FLASHINFER_WORKSPACE_DIR`, `DG_JIT_CACHE_DIR`, `CUDA_CACHE_PATH`, `TORCH_EXTENSIONS_DIR`, plus writable non-root `$HOME` fallback, `HF_HUB_OFFLINE=1`, `VLLM_NO_USAGE_STATS=1`).
- **Live Stage B2 / B4 Verification:** Before committing to Stage B4/B5, inspect `${WORK_DIR}/reports/hopper_finemath_sweep.json` and server logs to verify:
  1. `all_parity_passed == true` across `c512` vs `c1024` (and `cpu_offload: false` vs `true` if A/B-testing H200 HBM3e Engram residency vs CPU offload — adopt `c1024` via `CONCURRENCY=1024` only if decode/prefill tok/s rises without KV preemption or parity drift).
  2. Every completed Stage B1–B5 telemetry file under `${WORK_DIR}/telemetry/*.json` reports `remaining_unfinished_cases == 0` and `drained_early == false` alongside its matching `${WORK_DIR}/sentinels/*.done`.
