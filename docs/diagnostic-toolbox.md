# Diagnostic Toolbox (`scripts/diagnostics/`)

Run all commands from the repository root inside the project's Python environment (`uv run python -m scripts.diagnostics ...`). The diagnostic package is organized as a strict DAG rooted at [`scripts/diagnostics/_common.py`](../scripts/diagnostics/_common.py) with zero circular imports and zero modifications to fixed course files.

| Area | Subcommands | Module | Purpose |
| :--- | :--- | :--- | :--- |
| **D01 Runtime & Architecture** | `runtime`, `eval-feasibility`, `defaults-probe`, `loop-probe` | `runtime.py`, `defaults_probe.py`, `probes.py` | Bounded forward/train FLOP reconciliation, KV-cache parity, bounded A100 eval feasibility projection, teacher-forced attention/projection/logit-cap diagnostics, and repeated-pass loop stability checks |
| **D02 Exposure & Replay** | `exposure-pt`, `exposure-sft`, `exposure-match`, `replay` | `exposure.py` | Exact CPU dataloader trace for `bos_bestfit` and `--lossless-packing` PT (including annealing mixtures), packed SFT exposure breakdown, cross-run exposure matching, and determinism replay |
| **D03 Telemetry** | `telemetry` | `telemetry.py` | In-loop training telemetry recorder (`open_training_telemetry`) and post-hoc JSONL/stdout summary analyzer |
| **D04 Validation Curves** | `checkpoint-curve-freeze`, `checkpoint-curve` | `curves.py` | Stage-C-native frozen validation stream creation and multi-checkpoint per-domain BPB curves on any PT mixture JSON or alias list |
| **D05 Greedy Evaluation** | `partition`, `official-eval`, `paired-eval`, `diagnose` | `decision.py`, `diagnosis.py` | Deterministic dev/audit/full split generation, official `scripts.evaluate` launch/verification wrapper, stratified paired bootstrap comparison, and failed-item diagnosis with optional code replay |
| **D06 Fixed RL Probes** | `rl-freeze-pool`, `rl-accounting`, `rl-probe` | `rl_accounting.py`, `probes.py` | Bounded frozen RL prompt pool sampling, RL checkpoint ledger & step-credit stream accounting, and trajectory/log/receipt credit attribution |
| **D07 Release Audit** | `release-audit` | `release.py` | Stage-C-native submission package verification: all protected §7 course-file SHA-256 checks, 1-policy layout & step-filename parity, `data_manifest`/`data_card` completeness, float64-exact `data_flops` parity, runner/allowlist verification, and optional offline eval checks |

Pass `--run-id "$RUN" [--output "$EVIDENCE/<file>.json"]` before the subcommand, and use `python -m scripts.diagnostics <subcommand> --help` for full option details.

---

## D01 Runtime, Architecture & Feasibility

Verify analytic FLOP accounting with [`scripts/check_flops.py`](../scripts/check_flops.py) and compute budget allocation with [`scripts/plan_budget.py`](../scripts/plan_budget.py):

```bash
uv run python -m scripts.check_flops --depth 16 --aspect-ratio 48 --head-dim 128 \
  --mlp-type swiglu --window-pattern L --attn-res-blocks 8 --max-seq-len 256
uv run python -m scripts.plan_budget --plan configs/plans/final_w6b_stageC.json
```

Run bounded forward/train FLOP reconciliation, KV-cache parity, and decode-latency feasibility checks on a checkpoint (or synthetic geometry via `--depth`/`--aspect-ratio`/`--head-dim`):

```bash
python -m scripts.diagnostics --run-id "$RUN" --output "$EVIDENCE/runtime.json" \
  runtime --checkpoint "$MODEL_PT" --metadata "$META_JSON" --device cpu --probe-length 16

python -m scripts.diagnostics --run-id "$RUN" --output "$EVIDENCE/eval-feasibility.json" \
  eval-feasibility --checkpoint "$MODEL_PT" --metadata "$META_JSON" \
  --device cuda --batch-size 16 --prompt-len 32 --decode-steps 4
```

Inspect teacher-forced attention routing, projection RMS, and logit-cap slopes with `defaults-probe`, or repeated-pass stability with `loop-probe`:

```bash
python -m scripts.diagnostics --run-id "$RUN" --output "$EVIDENCE/defaults.json" \
  defaults-probe --checkpoint "$MODEL_PT" --metadata "$META_JSON" \
  --examples "$FROZEN_EXAMPLES" --device cpu

python -m scripts.diagnostics --run-id "$RUN" --output "$EVIDENCE/loop.json" \
  loop-probe --checkpoint "$MODEL_PT" --metadata "$META_JSON" \
  --examples "$FROZEN_TOKEN_EXAMPLES" --device cpu
```

---

## D02 Data Exposure & Replay

Trace exact pretraining or SFT token exposure on CPU before committing GPU hours. For Stage C lossless packing with annealing, pass `--lossless-packing` (hashes tensors immediately before buffer reuse):

```bash
PT_MIX="fineweb_pt15:32,final_finemath_complement:28.5,final_finemath_checked:7.5,final_codeparrot_clean:32"
PT_ANNEAL="fineweb_pt15:10,final_finemath_complement:38,final_finemath_checked:20,final_codeparrot_clean:32"

python -m scripts.diagnostics --run-id "$RUN" --output "$EVIDENCE/pt-exposure.json" \
  exposure-pt --mixture "$PT_MIX" --steps 4 \
  --lossless-packing --final-mixture "$PT_ANNEAL" \
  --final-mixture-start 0.8 --horizon 5100 \
  --seq-len 1024 --microbatch 32 --world-size 4 --accumulation 4 --data-seed 42

python -m scripts.diagnostics --run-id "$RUN" --output "$EVIDENCE/sft-exposure.json" \
  exposure-sft --mixture "$SFT_MIXTURE" --steps 4 \
  --seq-len 1024 --microbatch 32 --world-size 1 --accumulation 4 --data-seed 42
```

Compare two exposure receipts step-by-step (`exposure-match`) or verify PT dataloader determinism across two identical traces (`replay`):

```bash
python -m scripts.diagnostics --run-id "$CMP" --output "$EVIDENCE/exposure-match.json" \
  exposure-match --left "$LEFT_EXPOSURE" --right "$RIGHT_EXPOSURE"

python -m scripts.diagnostics --run-id "$RUN" --output "$EVIDENCE/replay.json" \
  replay --mixture "$PT_MIX" --steps 4 --lossless-packing
```

---

## D03 Training Telemetry

Attach bounded step telemetry to `scripts.base_train` or `scripts.chat_sft` via `--telemetry FILE --telemetry-start N --telemetry-steps M` (plus optional `--telemetry-update-elements` and `--telemetry-gradient-names`), then summarize with:

```bash
python -m scripts.diagnostics --run-id "$RUN" --output "$EVIDENCE/telemetry.json" \
  telemetry --jsonl "$EVIDENCE/steps.jsonl"

# Or parse raw trainer stdout logs (or both together):
python -m scripts.diagnostics --run-id "$RUN" --output "$EVIDENCE/stdout-telemetry.json" \
  telemetry --stdout-log "$TRAIN_LOG"
```

---

## D04 Per-Domain Validation Curves

Freeze held-out validation token streams for any PT mixture JSON or explicit `--aliases` list, then score one or more checkpoints on identical frozen streams:

```bash
python -m scripts.diagnostics --run-id "$PROBE" --output "$EVIDENCE/curve-freeze.json" \
  checkpoint-curve-freeze --mixture "$PT_MIX" \
  --seq-len 1024 --sequences-per-alias 64

python -m scripts.diagnostics --run-id "$PROBE" --output "$EVIDENCE/checkpoint-curve.json" \
  checkpoint-curve --frozen "$EVIDENCE/curve-freeze.json" \
  --checkpoint "$MODEL_PT,$META_JSON" --device cpu --batch-size 8
```

---

## D05 Greedy Evaluation & Failure Diagnosis

Split `data/val` deterministically into `development` (480), `audit` (158), and `full` (638), run/verify `scripts.evaluate` through `official-eval`, compare paired arms with stratified bootstrap (`paired-eval`), and inspect failed items (`diagnose`):

```bash
python -m scripts.diagnostics --run-id "$SPLIT" \
  partition --released data/val --out-dir "$PANELS"

python -m scripts.diagnostics --run-id "$RUN" --output "$EVIDENCE/official-eval.json" \
  official-eval --summary "$EVIDENCE/summary.json" --rows "$EVIDENCE/rows.jsonl" \
  --execute --model "$MODEL_ID" --suite "$PANELS/development"

python -m scripts.diagnostics --run-id "$CMP" --output "$EVIDENCE/paired.json" \
  paired-eval --baseline-summary "$BASE_SUMMARY" --baseline-rows "$BASE_ROWS" \
  --candidate-summary "$CAND_SUMMARY" --candidate-rows "$CAND_ROWS"

python -m scripts.diagnostics --run-id "$DIAG" --output "$EVIDENCE/diagnosis.json" \
  diagnose --summary "$EVIDENCE/summary.json" --rows "$EVIDENCE/rows.jsonl" \
  --suite "$PANELS/development" --limit 8
```

---

## D06 Fixed RL Probes & Accounting

Freeze a bounded RL prompt pool, audit an RL checkpoint ledger (with optional per-step credit JSONL), and summarize RL trajectory credit without altering `scripts/chat_rl.py`:

```bash
python -m scripts.diagnostics --run-id "$POOL_RUN" --output "$EVIDENCE/rl-frozen-pool.json" \
  rl-freeze-pool --per-source 32 --seed 42

python -m scripts.diagnostics --run-id "$RL_RUN" --output "$EVIDENCE/rl-accounting.json" \
  rl-accounting --checkpoint "$RL_MODEL_PT" --metadata "$RL_META_JSON" \
  --step-records "$RL_STEP_RECORDS_JSONL"

python -m scripts.diagnostics --run-id "$RL_RUN" --output "$EVIDENCE/rl-live-credit.json" \
  rl-probe --accounting "$EVIDENCE/rl-accounting.json" --accounting-sha256 "$RL_ACCOUNTING_SHA256"
```

---

## D07 Stage C Release Audit

Audit a packaged submission directory produced by `scripts.make_submission`:

```bash
python -m scripts.diagnostics --run-id "$RELEASE" --output "$EVIDENCE/release-audit.json" \
  release-audit --package "$PACKAGE" \
  --allowlists-env configs/allowlists/allowlists.env \
  --eval-summary "$EVAL_SUMMARY" --eval-rows "$EVAL_ROWS" --eval-wall-seconds "$WALL_SEC"
```

`release-audit` verifies:
1. All protected §7 course-fixed files match the pinned course baseline SHA-256 digests (`COURSE_REVISION`).
2. Strict 1-policy submission layout (`policy/model_*.pt`, `policy/meta_*.json` with matching step numbers matching the ledger terminal step, tokenizer files, `experiment.sh`, `data_manifest.json`, `data_card.json`, zero symlinks).
3. Complete `data_manifest.json` and `data_card.json` provenance, including float64-exact `data_flops` parity for `C_data > 2^53`.
4. Allowlist SHA-256 pins (`configs/allowlists/allowlists.env`).
5. Stage lineage FLOPs within `B = 3.0 × 10^18` FLOPs plus optional official offline evaluation summary/rows parity and `< 7,200s` wall-time check.
