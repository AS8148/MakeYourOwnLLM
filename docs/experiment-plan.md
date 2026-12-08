# Experiment Plan (Audited 9-Day Revised v8.1 Plan: Stage 0 Calibration, Clean Target-Scale Arena, Expanded RegMix, Full-Scale SFT/RL, Governance & Self-Contained Packaging)

This plan governs Step 5 execution from our live **5-lane Qwen4-35B-A3B-FP8 v8.1 (`HYBRID_0FLOP_PLUS_5LANE`)** cleaned corpus (`compiled_all/`, 5/5 lanes passing with `C_data = 14.20e18` FLOPs exact integer parity, plus uncapped `full_sft` `559.5K` Qwen blind-solve SFT pools with `C_data = 1.944e18` under a strict zero double-counting rule) through Stage 0 calibration, clean target-scale architecture selection, expanded post-architecture constrained mixture optimization, late-PT annealing + full-scale SFT/LR re-check, 3-seed final `3.0e18` runs with selective math-only RL, error analysis, and repo-self-contained submission freeze.

Match **paid positions** for mechanism-isolation studies and use **equal FLOPs** for compute-allocation selection. Greedy official math and code scores decide; language-model loss, token exposure, and telemetry explain why. The [architecture shortlist](architecture-candidates.md#candidate-shortlist) defines C0–C11 and summarizes the [2026 open-weight evidence](architecture-candidates.md#2026-open-weight-architecture-evidence). For every diagnostic check referenced below, see D01–D07 in the [diagnostic toolbox](diagnostic-toolbox.md) and the integration matrix in [§8.3](#83-complete-d01d07-operational-integration-matrix).

The execution sequence runs in six strict stages governed by the [Coordinator-Led Run Loop (§8)](#coordinator-led-run-loop):

0. **Stage 0 — Fast `C0` Calibration (BEFORE scoring Stage A):** Resolve the SFT LR × batch-size hazard, compare `--lossless-packing` vs `bos_bestfit` on the live feasible anchor (`32/28.5/7.5/32`) plus a high-FineMath probe (`20/44/12/24`, `~1.1×` rep) at `2,520` steps (`1.02e18`), and run 10–12 fast `bs=512` SFT sweeps (scale, LR, warm-start, MetaMath calculator check, code pools, TinyGSM pools comparing `clean` vs `full_sft` uncapped Qwen vs `23K` Qwen, and 2-stage SFT curriculum) to lock the winning PT packing mode and calibrated high-SNR SFT probe before scoring Stage A.
1. **Stage A — Clean Target-Scale Architecture Arena (`head_dim=128` directly, NO slow RL in R1):** Compare the 8 target-scale R1 arms (`C0, C1, C2, C3, C4, C6, C11, Alt-hd64`, defined in [architecture-candidates.md](architecture-candidates.md#candidate-shortlist)) at `5.0e17` PT FLOPs + calibrated Stage 0 SFT (no RL), then promote the top 2–3 R1 winners + `C0` + up to 1 valid composition to R2 (`1.022e18` PT = `2,520` `C0` steps, 3 paired seeds `42, 137, 271`) under strict [arena pruning rules](#seeds-splits-and-promotion-rules), scored on the frozen 480-item development panel while keeping the 158-item audit panel sealed. Run [matched-position mechanism studies](#matched-position-mechanism-studies) only when triggered by material effects or measured bottlenecks.
2. **Stage B.1 — Expanded Zero-Leakage 4-Source RegMix on `A*`:** On the Stage A winner `A*`, run an expanded 16-point D-optimal slate (`M00` × 3 seeds + `M01–M15` = 18 runs, `FM_total` up to `0.64`), fit against exact verified `supply_bpe.json` totals with `--headroom 0.667` (`<= 1.5×` controlled repetition on Qwen-curated FineMath) and `--prose-delta 0.08` (comparing `1.0×` vs `<= 1.5×` optima), and run 3-seed paired confirmation (`w*` vs anchor, plus `1.0×` vs `<= 1.5×` rep check if `w*` wraps). Zero `data/val` items are touched in Stage B.1.
3. **Stage B.2 — Late-PT Iso-Share Annealing + Full-Scale SFT/LR Re-Check:** Run 3-seed paired iso-share PT annealing (`--final-mixture --final-mixture-start 0.85`, optional WSD cooldown `warmdown-ratio 0.25 / final-lr-frac 0.0` vs stock `0.65 / 0.05`) and a full-scale `A*` PT × SFT interaction check preserving intermediate checkpoints at `85%`/`90%` `B` (NEVER pruning `step 6000`/`6500`).
4. **Stage B.3 — 3-Seed Final `3.0e18` Runs + Selective Math-Only RL:** Train 3 independent full `3.0e18` seeds (`42, 137, 271`) and—only after D06 frozen-pool credit checks and source-wide prompt-extrema deterministic FLOP bounds—test selective RL (`0/0` vs math-only `2M/0`, `5M/0` vs `2M/2M`), keeping RL only if it beats SFT on the 480-item dev panel (`<= 98%` budget cap if RL active, `<= 99.5%` if RL=0).
5. **Stage C — Error Analysis, Sealed 158-Audit, Repo-Self-Contained Packaging & A100 Qualification:** Freeze on 480-dev, run `save_answer_texts` + `count_error_types`, execute one-shot sealed 158-audit + full `data/val` (`638`), compress final used Qwen allowlists to `.txt.gz` and commit into git so `runs/experiment.sh` reproduces strictly from repo files (§9 10-pt rubric), verify fresh scratch reproduction from a clean `NANOCHAT_BASE_DIR`, and pass offline non-MIG 1×A100-80GB `batch_size=256` BF16 SDPA `scripts.evaluate --submission` qualification (`< 7,200s`, targeting `<< 2h`) under [D07](diagnostic-toolbox.md#d07-packaging-and-reporting).

---

## 1. Freeze What Is Not Being Studied, Live 5-Lane Status & Native v8.1 Launch Path

### 1.1 Course-Fixed Constraints, Plan-Revision Rule & Live 5-Lane Qwen4-FP8 Baseline (`compiled_all/` + `full_sft`)

Train from scratch on permitted catalog inputs. Keep the catalog, fixed 32K BPE tokenizer (trained on the unchanged 4-shard FineWeb tokenizer pool), token-byte map, official inference/evaluation (`scripts/evaluate.py`, `solvers/default.py`, `tasks/eval_suite.py`), optimizer implementations, and fixed RL pipeline (`scripts/chat_rl.py`, `nanochat/rl.py`) unchanged under the [course handout](../project_description_BuildYourOwnLLM.pdf) and [starter README, §8](../README.md#8-rules-on-data-models-and-evaluation). Verify protected files against the course baseline revision (including the [upstream streaming builder update](https://github.com/epfml/CS433-project-build-your-own-llm/commit/a5c7c4a7b1d650e1f2e990788f28ffd1d75088e0)). Plan strictly within the `3.0e18` lineage FLOP cap (`<= 98%` target planned spend when RL is active to absorb RL debit variance; `<= 99.5%` if RL=0); the 5% checker tolerance does **not** expand the budget. The packaged single-model submission must complete fixed greedy evaluation offline on a single non-MIG A100-80GB in under two hours (`< 7,200s`).

**Scope of controls & explicit plan-revision rule:**
- Only explicit course requirements are fixed. Starter defaults, candidate internals, permitted data choices, training/post-training settings, and the experiment sequence can all change. Holding a setting fixed for a matched comparison makes it a control for that comparison; later rounds may revisit it.
- **Revise the plan when evidence demands it:** Agents should revise this plan when executing it exposes a flaw or reveals a sounder way to run the experiments. Change hypotheses, measurements, tooling, or order of work rather than blindly following a stale procedure that no longer serves the comparison—subject always to course rules.
- **No reliance on historical scores:** Handout Table 2's `8.87%` came from FineWeb-only pretraining on released validation; a fresh run of [`runs/baseline.sh`](../runs/baseline.sh) requires its own measured row, and neither historical scores nor stock recipes supply a `C0` or hidden-suite baseline.
- **Delivered exposure vs nominal rosters:** The 4-shard **tokenizer input** is course-fixed; our PT pool (`fineweb_pt15` + Qwen-curated FineMath + clean CodeParrot) is a study choice. Because PT uses ordered per-shard shuffles and packing/cropping, and SFT mixes may repeat or pack rows, nominal fetch weights are **not** delivered token exposure—tie actual consumed positions to receipts via [D02](diagnostic-toolbox.md#d02-data-and-token-exposure). Whenever data selectors or allowlists change, build changed aliases in a separate cache and verify outputs before training; never validate a changed build against stale receipts or locks.
- **Separate four-axis accounting:** Report (1) the checkpoint's lineage FLOPs (`C_pretrain + C_SFT + C_RL`; a prefix checkpoint is charged only for the work that produced it, while later unused updates belong in exploration), (2) all executed exploration FLOPs (including failed/abandoned attempts), (3) declared `C_data` from Qwen pre-packing receipts (separate from lineage FLOPs, with **zero double-counting**), and (4) occupied GPU wall-time (training, compilation, packing, validation, RL rewards, waiting, and rebuilds).

Live **5-lane Qwen4-35B-A3B-FP8** corpus status (`$MAIN_ARM/runs/qwen4_v8p1/compiled_all/` + `full_sft`):

- **5/5 `compiled_all/` lanes passing with exact integer `C_data` parity (`14.20e18` FLOPs):**
  - Declared `compiled_all/` total `C_data = 14,197,002,145,131,724,800` FLOPs (`exact_integer_parity = true`):
    - PT lanes (`13,734,629,044,323,778,560` FLOPs): Lane 3 `final_finemath_checked` (`139,283` docs, `373,502,996` BPE tokens) and Lane 4 `final_finemath_complement` (`834,890` docs, `1,336,780,002` BPE tokens).
    - SFT lanes (`462,373,100,807,946,240` FLOPs): Lane 1 `final_tinygsm_qwen` (`23,000` selected + `69` val buffer), Lane 2 `final_smoltalk_py_qwen` (`11,850` + `35`) & `final_magicoder_py_qwen` (`3,650` + `10`), and Lane 5 `final_metamath_qwen` (`13,391` + `40`).
- **Uncapped `full_sft` Qwen SFT pools (`559.5K` rows, `C_data = 1.944e18` FLOPs) & zero double-counting rule:**
  - Uncapped blind-solve Qwen scoring across the full SFT pools (`559.5K` scored SFT items, `C_data = 1.944e18` FLOPs; e.g., `final_tinygsm_qwen_full`) lets Stage 0 compare `final_tinygsm_clean` (`~600K`) vs `final_tinygsm_qwen_full` vs `final_tinygsm_qwen` (`23K`) directly.
  - **Zero double-counting rule:** When declaring combined `C_data` in `data_card.json` and the final report, deduplicate any overlapping Qwen-scored SFT prompt IDs/receipts between `compiled_all/` SFT lanes and `full_sft` (or report disjoint incremental `C_data` strictly per unique Qwen scoring call) so zero FLOPs are double-counted across the two receipt sets while every executed Qwen call is fully disclosed.
- **Exact verified pretraining supplies (`supply_bpe.json`, total `13,754,964,279` BPE tokens):**
  - `fineweb_pt15`: `10,292,119,576` BPE tokens (15 shards)
  - `final_finemath_complement` (Lane 4 Qwen): `1,336,780,002` BPE tokens
  - `final_finemath_checked` (Lane 3 Qwen): `373,502,996` BPE tokens
  - `final_codeparrot_clean` (0-FLOP clean): `1,752,561,705` BPE tokens
- **Live feasible PT anchor (`compiled_all/final_pt_mixture.json`):** `32.0% fineweb_pt15 / 28.5% final_finemath_complement / 7.5% final_finemath_checked / 32.0% final_codeparrot_clean` (`w_0 = (0.32, 0.285, 0.075, 0.32)`). This supersedes the pre-Qwen nominal `30/26/12/32` anchor because live Qwen-curated `final_finemath_checked` (`373,502,996` tokens) caps zero-wrap `1.25×` share at `7.98%` (`FM_total <= 36.52%` and `final_codeparrot_clean <= 37.42%` at `T_PT = 3,746,562,048`; see [§5.1](#51-exact-verified-supply_bpejson-pt-supplies--why-125-hard-capped-fm_total--3652)).
- **Control (`C0`):** Unchanged `d12` graph (`12 × 768`, 6:6 heads × 128, ReLU² 3072, context `1,024`) trained on `w_0 = (0.32, 0.285, 0.075, 0.32)` with the Stage 0-locked packing mode and calibrated SFT recipe.

<a id="launch-manifests"></a>

### 1.2 Native v8.1 Launch Path, `runs/experiment.sh` Env Knobs & First Checks Before Extra Training

> **Important Operational Rule:** All v8.1 runs (Stages 0, A, B.1, B.2, and B.3) MUST launch through `runs/experiment.sh` or the **native CLI training and evaluation scripts**, NOT through legacy `scripts/experiment.py`. `scripts/experiment.py` hardcodes legacy `configs/data/focused.lock.json` and `--train-view`, which `scripts/base_train.py` explicitly forbids alongside `--consumed-receipts`/`--consumed-terminal-only` whenever `--lossless-packing`, `--data-seed`, or `--final-mixture` is active; similarly, `scripts/chat_sft.py` forbids `--train-view` and legacy `--consumed-receipts` whenever `--data-seed`, exact row counts, `--require-exact-steps`, or `--sft-exposure` is active (use `--sft-exposure` for native study SFT exposure tracking instead of `--consumed-receipts`).

`runs/experiment.sh` supports full backward-compatible env overrides for all Stage 0–B.3 ablations without breaking `C0` defaults:
- **PT & Architecture knobs (`scripts.base_train`):** `DEPTH`, `ASPECT_RATIO`, `HEAD_DIM`, `N_KV_HEAD`, `MLP_TYPE`, `DEPTH_READ_GATE` (`1` → `--mid-depth-read`), `LAPLACIAN_HEADS`, `WEIGHT_DECAY`, `WINDOW_PATTERN`, `PT_PACKING` (`lossless` default vs `bos_bestfit`), `WARMDOWN_RATIO`, `FINAL_LR_FRAC`, `FINAL_MIXTURE`, `FINAL_MIXTURE_START`, and `KEEP_CKPT_STEPS` (e.g. `"6000,6500"` so intermediate pruning never deletes milestone checkpoints).
- **SFT knobs (`scripts.chat_sft`):** `SFT_BATCH`, `SFT_STEPS`, `SFT_INIT_LR_FRAC` (default `0.8`, overridable to `0.2` etc.), `SFT_LOAD_OPTIMIZER` (default `1`; omitting `--require-optimizer-state` when `0`), `SFT_WARMUP_RATIO` (default `0.0`), `SFT_MIXTURE` (direct `--mixture` override), `SFT_SOURCE` (`base` default, or `sft` for Stage-2 polish, which requires `SFT_PARENT_TAG` to be set and distinct from `TAG`, with optional `SFT_PARENT_STEP`).

Standard native v8.1 four-stage launch sequence:

```bash
# 1. Pretraining (Stage 0-locked packing + deterministic data seed + optional end-of-PT annealing)
torchrun --standalone --nproc_per_node="${NPROC}" -m scripts.base_train -- \
  --mixture "${PT_MIXTURE}" \
  --lossless-packing --data-seed "${DATA_SEED}" --seed "${SEED}" \
  --num-iterations "${PT_STEPS}" --batch-size 512 --device-batch-size "${PT_MBS}" \
  --max-seq-len 1024 \
  --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02 --scalar-lr 0.5 \
  --weight-decay "${WD}" --warmup-steps 40 --warmdown-ratio "${WD_RATIO}" --final-lr-frac "${FINAL_LR_FRAC}" \
  --model-tag "${PT_TAG}"
# (For bos_bestfit in Stage 0, omit --lossless-packing. For Stage B.2 annealing, append:
#  --final-mixture "${PHASE2_MIX}" --final-mixture-start 0.85)

# 2. Calibrated v8.1 SFT (bs=512 calibrated LR/scale; --source sft for Stage-2 Qwen polish)
torchrun --standalone --nproc_per_node="${NPROC}" -m scripts.chat_sft -- \
  --source "${SFT_SOURCE:-base}" --model-tag "${SFT_PARENT_TAG}" --model-step "${SFT_PARENT_STEP}" \
  --output-tag "${SFT_TAG}" --mixture "${SFT_MIXTURE}" --data-seed "${SEED}" \
  --num-iterations "${SFT_STEPS}" --require-exact-steps --batch-size 512 --device-batch-size "${SFT_MBS}" \
  --max-seq-len 1024 --load-optimizer "${SFT_LOAD_OPTIMIZER}" \
  --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02 \
  --init-lr-frac "${SFT_INIT_LR_FRAC}" --warmup-ratio "${SFT_WARMUP_RATIO}" \
  --warmdown-ratio 0.5 --final-lr-frac 0.0 --val-every -1

# 3. Selective Fixed Course RL (Stage B.3 ONLY; unchanged scripts/chat_rl.py & nanochat/rl.py; NPROC divides 16)
torchrun --standalone --nproc_per_node="${RL_NPROC}" -m scripts.chat_rl -- \
  --source sft --model-tag "${SFT_TAG}" --model-step "${SFT_STEPS}" --output-tag "${RL_TAG}" \
  --math-tokens "${RL_MATH_TOKENS}" --code-tokens "${RL_CODE_TOKENS}"

# 4. Official Evaluation (480-item dev panel during selection; full data/val ONLY after freeze)
python -m scripts.evaluate --model "${MODEL_SPEC}" --suite "${EVAL_SUITE}" \
  --batch-size 256 --output "${OUT_DIR}/eval.json" --save-outputs "${OUT_DIR}/outputs.jsonl"
```

**First checks before extra training & layout qualification:**
1. **Freeze loss inputs before inspecting curves:** Lock D04 holdout streams (`$MAIN_ARM/base/dev_holdout`, `fineweb_val_bpb`) and document their limits before viewing loss curves; keep D05 greedy evaluation independent. A native validation curve stays useful for diagnosing a fixed recipe even when it is not a clean holdout.
2. **Qualify rank/microbatch layout, explicit global batch & SFT masking:** Always pass explicit `--batch-size 512` on PT (omitting it falls back to auto global batch, which picks `512/512/256` for `C0/C1/C2` at context `1024`, silently halving `C2`'s batch size and shifting LR, Muon decay, step count, and schedule). Verify `NPROC` and `device_batch_size` at the planned global batch and context. In SFT, `scripts/chat_sft.py` averages masked microbatch means (so regrouping microbatches can shift the effective objective) and can stop early when the first rank exhausts its roster (at 1 microbatch/update, prefetch can stop one step short)—keep gradient accumulation `> 1`, pass `--require-exact-steps`, and verify realized steps and masks before treating any run as a matched endpoint.
3. **Separate observer-off timing from telemetry runs:** After compilation and warmup, measure steady-state throughput over 20 consecutive unprofiled updates per window until three adjacent windows agree within `10%`, recording allocated/reserved memory peaks, data wait, kernel backend, skipped updates, step dispersion, and checkpoint save time. Keep stock last-microbatch training loss logs separate from aggregate loss sums/denominators and synchronized phase times, and never attribute backend/precision differences (e.g., FP8/Hopper vs BF16/SDPA) to the model graph.
4. **Profile compiled CUDA readout memory before proposing any readout change:** Before altering the readout or cross-entropy path, profile the unchanged `torch.compile(..., dynamic=False)` model on the target CUDA backend/dtype using synthetic token IDs and a representative `-1` SFT target mask (1 warmup pass + 1 traced pass), comparing generated kernels and allocator peaks for the BF16 projection, FP32 softcap, and loss intermediates. Propose a readout change only if the trace exposes a removable allocation/kernel, verify exact logits, loss, and gradients (including ignored `-1` targets and microbatch reduction) against stock, and never modify the official scorer or fixed RL path.
5. **Keep context `1024` as control:** [Bounded D02 replay](diagnostic-toolbox.md#bounded-pt-context-replay) showed fewer crops at `2048` but different source shares and higher attention FLOPs; keep `1024` as the control across Stages 0–C unless explicitly triggering the [optional `C0` context pair](#optional-c0-context-pair).

---

<a id="2-price-the-actual-model-and-packed-layout"></a>

## 2. Compute Pricing, Budget Caps & Target-Scale Reference Table

### 2.1 Compute Ledger Formula, D01 Verification & Budget Cap Policy (`<= 98%` RL Active; `<= 99.5%` RL=0)

Use [D01 compute and parity](diagnostic-toolbox.md#d01-compute-and-architecture-parity) on the intended backend and read charges directly from [`GPT.estimate_flops`, `num_matmul_params`, `num_scaling_params`, `estimate_prefill_flops`, and `estimate_decode_flops`](../nanochat/gpt.py). With width `d`, executed depth `n`, head width `h`, and KV width `k = h × n_kv_heads`, the two matched-matrix FFNs give `N = n(2d² + 2dk + 8d²) + 32768d + ceil(n/2) × 12 × n_kv_heads + 24` (plus `d` for `C6`'s depth-read gate; reused matrices are counted on every visit; embedding/value lookups consume memory without matmul FLOPs). Per training target, `F = 6N + 12d Σ_l min(T_model, W_l)` where `W_l` is maximum retained keys including the current token (`T_model` for full attention). Check training, prefill, and decode separately.

Verify every active graph with [`scripts/check_flops.py`](../scripts/check_flops.py): use a short context for the CPU reference because at `1,024` math SDPA can count masked pairs and push measured prefill outside `5%` (report that discrepancy separately; never inflate the causal ledger to match it). Verify production context, strict checkpoint reload, and ordinary + ragged KV-cache parity via D01 `runtime`. If evaluation memory could change whether a candidate is fundable, run optional [D01 `eval-feasibility`](diagnostic-toolbox.md#prospective-a100-feasibility-optional-before-freeze) on an A100-80GB with a declared mixed-length 256-row batch (a typed allocator OOM establishes failure for that geometry; passing still requires post-freeze D07 acceptance).

**Budget cap policy:**
- **If selective RL is kept (`RL_MATH_TOKENS + RL_CODE_TOKENS > 0`):** Plan strictly `<= 98.0%` of `B = 3.0e18` (`>= 2.0%` margin beneath `3.0e18` to absorb worst-case fixed-RL rollout debit variance under the [D06 deterministic bound](#target-scale-rl-allocation)). Example `C0` (`F = 773,851,824` FLOPs/tok) baseline with `25M` SFT + `20M` RL: `7,146` PT (`2.8993e18`, `96.64%`) + `192 × 128` SFT (`1.9475e16`, `0.65%`) + `20M` RL (`2.0894e16`, `0.70%`) = **`2.9397e18` (`97.99%`)**. If Stage 0/B.2 selects larger SFT (`150M` = `1.1608e17` = `3.87%` B, or `250M` = `1.9346e17` = `6.45%` B) and/or smaller math-only RL (`2M`–`5M`), recompute `PT_STEPS = floor((0.98 * 3.0e18 - C_SFT(F) - C_RL_bound(F)) / (524,288 * F))` and record the remainder.
- **If RL is dropped (`RL = 0`, deterministic exact ledger):** Plan up to **`<= 99.5%`** of `B = 3.0e18` (`PT_STEPS = floor((0.995 * 3.0e18 - C_SFT(F)) / (524,288 * F))`), since PT + SFT FLOPs are deterministic to the exact integer with zero rollout variance. Move the PT ceiling above `2.70e18` toward `2.95e18` only with sustained paired gains, defensible exposure, strict SFT/RL bounds, and enough wall-time reserve for fresh scratch rebuild.
- Whenever Stage A promotes a non-`C0` architecture `A*` with different `F` FLOPs/token, pass the updated `--pt-tokens (PT_STEPS * 524,288)` into `scripts/fit_mixture_regression.py fit` so supply ceilings adjust automatically.

<a id="common-optimization-recipe-and-its-scope"></a>

### 2.2 Target-Scale Architecture Reference Prices & Common Optimization Policy

For a PT cap `C`, buy `floor(C / (524,288 × F))` whole updates at context `1,024` (`524,288` positions/update; entries are ledger projections, not throughput guarantees):

| ID | Status | Depth × width; Q:KV × h; FFN | `F` / target | Neutral `--weight-decay` (eff. `0.28`) | R1 `5.0e17` steps / tok | R2 `1.022e18` steps / tok |
|---|---|---|---:|---:|---:|---:|
| [C0](architecture-candidates.md#c0) | **R1 Active** | 12 × 768; 6:6 × 128; ReLU² 3072 | 773,851,824 | `0.280000` | 1,232 / 0.646B | 2,520 / 1.321B |
| [C1](architecture-candidates.md#c1) | **R1 Active** | 16 × 640; 5:5 × 128; ReLU² 2560 | 723,520,464 | `0.511538` | 1,318 / 0.691B | 2,695 / 1.413B |
| [C2](architecture-candidates.md#c2) | **R1 Active** | 8 × 896; 7:7 × 128; ReLU² 3584 | 726,665,328 | `0.089866` | 1,312 / 0.688B | 2,683 / 1.407B |
| [C3](architecture-candidates.md#c3) | **R1 Active** | 12 × 768; 6:2 × 128; ReLU² 3072 | 717,226,992 | **`0.255999`** | 1,329 / 0.697B | 2,718 / 1.425B |
| [C4](architecture-candidates.md#c4) | **R1 Active** | 12 × 768; 6:6 × 128; SwiGLU 2048 | 773,851,824 | `0.280000` | 1,232 / 0.646B | 2,520 / 1.321B |
| [C6](architecture-candidates.md#c6) | **R1 Active** | 12 × 768; 6:6 × 128; ReLU² 3072; `--mid-depth-read` | 773,856,432 | `0.280000` | 1,232 / 0.646B | 2,519 / 1.321B |
| [C11](architecture-candidates.md#c11) | **R1 Active** | 12 × 768; 6:6 × 128; ReLU² 3072; `--laplacian-heads 3` | 773,851,824 | `0.280000` | 1,232 / 0.646B | 2,520 / 1.321B |
| `Alt-hd64` | **R1 Active** | 12 × 768; 12:12 × 64; ReLU² 3072 (`--head-dim 64`) | 773,854,416 | `0.280000` | 1,232 / 0.646B | 2,519 / 1.321B |
| `C1+hd64+kv2` | **R2 Valid Comp** | 16 × 640; 10:2 × 64; ReLU² 2560 (`+17.1%` tok vs C0) | 660,604,176 | `0.457688` | 1,443 / 0.757B | 2,952 / 1.548B |
| [C7](architecture-candidates.md#c7) (`C3+C4`) | **R2 Valid Comp** | 12 × 768; 6:2 × 128; SwiGLU 2048 | 717,226,992 | `0.255999` | 1,329 / 0.697B | 2,718 / 1.425B |

**Critical Muon weight-decay normalization rule (verified in `scripts/base_train.py`):**
`scripts/base_train.py` computes `weight_decay_scaled = args.weight_decay * sqrt(B / 524,288) * (S_ref / S_model)`, where `S = transformer_matrices + lm_head` (excluding the 24 smear weights) and `d12_ref` is constructed by `build_scaling_reference_config(model_config, aspect_ratio=args.aspect_ratio)` ([`nanochat/gpt.py`](../nanochat/gpt.py)). Because `build_scaling_reference_config` **omits `n_kv_head`**, `C3` (`6:2` GQA, `S_model = 100,663,440`) is normalized against MHA `d12` (`S_ref = 110,100,912`): passing `--weight-decay 0.28` silently runs `C3` at `0.306251` (**`+9.4%` hotter weight decay**!). Setting `--weight-decay 0.255999` for `C3`/`C7` (and `0.511538` for `C1`, `0.089866` for `C2`, `0.457688` for `C1+hd64+kv2`) holds effective initial Muon weight decay strictly at `C0`'s `0.28` across every arm. Report both the scaling denominator `S_model` and total resident parameters (e.g., `C0` `S_model = 110,100,912`, `N = 110,100,936`, total resident `286,261,730`).

**Common PT optimizer policy (`scripts/base_train.py` & `GPT.setup_optimizer`):**
Hold the stock Muon-matrix + AdamW-other-groups policy fixed across architecture arms (`--embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02 --scalar-lr 0.5 --warmup-steps 40 --warmdown-ratio 0.65 --final-lr-frac 0.05`, keeping AdamW width scaling, fixed scalar/group rules, AdamW betas/epsilon, Muon Nesterov + factored second moment `0.9` + 5 Polar Express iterations, and Muon's per-matrix shape multiplier—note `C4` SwiGLU alters matrix aspect ratios seen by Muon). At the `C0` PT plateau, pre-shape group LRs are `.008` head, `.3` token embeddings, `.15` value embeddings, `.005` residual scalars, `.5` input-mix scalars, `.2` small AdamW group, and `.02` trunk (first update is `1/40` of plateau; Muon applies cautious cosine decay whose shrinkage depends on actual LR and update sign; stock momentum ramps `0.85 → 0.97` over 400 steps then `0.97 → 0.90` in warmdown). Note that identical CLI flags produce different optimization histories across horizons (e.g., at `PT_STEPS <= 1,142`, `warmdown-ratio 0.65` begins reducing LR *inside* the 400-step momentum ramp, whereas at R1 `1,232` / R2 `2,520` / full `7,146` steps it starts after the ramp)—inspect actual traces rather than assuming horizons are interchangeable. Log resolved width/head rounding and exact optimizer group settings rather than assuming identical effective LR across shapes; do not tune individual groups or add clipping absent measured instability.

---

## 3. Stage 0 — Fast `C0` Calibration (BEFORE Scoring Stage A)

**Why Stage 0 comes first:** Scoring Stage A architectures with an uncalibrated SFT recipe risks masking real architecture differences behind SFT noise or optimizer instability.

### 3.1 Verified SFT LR × Batch-Size Hazard & Warm-Start State Mechanics

In [`scripts/chat_sft.py`](../scripts/chat_sft.py), learning rates are set directly as `base_lr * args.init_lr_frac` **without** the `sqrt(B / 524,288)` batch-size scaling applied by `scripts/base_train.py`. Consequently, running SFT at `SFT_BATCH=128` (`131,072` tokens/step) with `--init-lr-frac=0.8` runs **2× hotter** under $\sqrt{B}$ scaling (and **4× hotter** under linear scaling) than `--init-lr-frac=0.8` at `bs=512` (`524,288` tokens/step). Stage 0 standardizes SFT sweeps at `bs=512` (matching PT's `524,288` tok/step) and calibrates `--init-lr-frac` explicitly.

**SFT optimizer carryover & launch hygiene:**
- Always pass explicit `--embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02` on SFT launches (`chat_sft` saves args before inheritance, so omitting `--unembedding-lr` can fall back to `0.004` if a parent recorded `null`).
- `--load-optimizer 1` restores moments, AdamW bias-correction age, and non-LR group fields (including the tiny terminal PT Muon decay) while resetting group LRs to SFT setup values and scheduling Muon momentum (`0.85 → 0.95` over 300 steps). Warm-start optimizer shards are rank-sharded and shape-indexed: keep identical `NPROC`/rank order between base and SFT (`--require-optimizer-state` ensures missing shards fail loudly instead of silently falling back; if hardware forces a different `NPROC`, either rebuild the parent on the new layout or use `--load-optimizer 0` on **both** arms of the comparison).
- Use capped endpoint schedules (`--num-iterations` matching the intended horizon; never compare prefixes of differently cooled schedules as if only cost differed, and never treat `--save-every` as a schedule). Charge `F_model × batch_size × max_seq_len × completed_updates` including masked and padded positions, while logging assistant-masked targets, padding, truncation, and repeats separately. When diagnosing SFT instability, isolate one lever at a time (`--load-optimizer 0` vs `1` for state carryover, `--init-lr-frac` for rate-specific issues, or mixture composition)—never bundle multiple changes in one contrast.

### 3.2 Stage 0 Pretraining Probes (`cs433-main-stage0-pt.sh`)

Train 3 `C0` (`d12`) bases to **`2,520` steps (`1.022e18` FLOPs, `1.321B` tokens)** on `4` GPUs (`--batch-size 512 --seed 42 --data-seed 42`), preserving terminal checkpoints + optimizer states in `$MAIN_ARM/base/base_checkpoints/`:

1. **`stage0_c0_anchor_lossless_s42`:** Live feasible anchor (`32/28.5/7.5/32`, `compiled_all/final_pt_mixture.json`) with **`--lossless-packing`**.
2. **`stage0_c0_anchor_bestfit_s42`:** Identical anchor (`32/28.5/7.5/32`) with **`bos_bestfit`** (omit `--lossless-packing`, keeping `--data-seed 42`).
3. **`stage0_c0_hifm_lossless_s42`:** High-FineMath probe (`20/44/12/24` = `fineweb_pt15: 20, final_finemath_complement: 44, final_finemath_checked: 12, final_codeparrot_clean: 24`, `~1.1×` repetition on Qwen-curated FineMath at `3.75B` full scale) with **`--lossless-packing`**.

Compare PT `fineweb_val_bpb` + matched baseline SFT `dev_loss` / `dev_suite` / 480-dev scores across the 3 bases to lock the winning PT packing mode (`lossless` vs `bos_bestfit`) and get an early read on whether pushing `FM_total` from `36%` to `56%` lifts math before Stage B.1.

### 3.3 Stage 0 Fast SFT Calibration Sweeps (`cs433-main-stage0-sft.sh`, 10–12 Runs at `bs=512`)

Off the best Stage 0 `C0` base (`--source base --model-tag ... --model-step ...`), run 10–12 fast, resumable SFT ablations at **`--batch-size 512`** (`524,288` tok/step) with unique `--output-tag`s, assistant-only loss masking, and `--val-every -1`, evaluating every child on zero-leakage `dev_loss` (`$MAIN_ARM/base/dev_holdout`) + greedy `dev_suite` (`$MAIN_ARM/base/dev_suite`) + the 480-item dev panel (`$MAIN_ARM/base/dev_panel_480`, never touching the 158-item audit panel):

1. **SFT token scale:** `25M` (`48` steps @ `bs=512`) vs `150M` (`286` steps) vs `250M` (`477` steps).
2. **SFT initial LR fraction:** `--init-lr-frac ∈ {0.1, 0.2, 0.4, 0.8}` at `bs=512`.
3. **Optimizer warm-start:** `--load-optimizer 1` (`--warmup-ratio 0.0`, `--require-optimizer-state`) vs `--load-optimizer 0` (`--warmup-ratio 0.05`, fresh optimizer).
4. **MetaMath calculator-tool hazard:** `final_metamath_qwen` **IN vs OUT** — explicitly check per-subset calculator usage rate (`scripts/count_error_types.py`) on `arithmetic` and `gsm8k_easy`, because MetaMathQA contains **0 calculator tool calls** and can suppress calculator invocation!
5. **Code synthesis lift:** `final_smoltalk_py_qwen + final_magicoder_py_qwen` **IN vs OUT** — measure direct lift on `mbpp_easy` and `python_math`.
6. **TinyGSM pool & 2-stage SFT curriculum:** Compare `final_tinygsm_clean` (`~600K` clean pool) vs `final_tinygsm_qwen_full` (uncapped `559.5K` blind-solve Qwen pool, `C_data = 1.944e18`) vs `final_tinygsm_qwen` (`23K` top-ranked Qwen pool) vs **2-stage SFT curriculum** (`--source sft`: Stage-1 broad clean training → Stage-2 low-LR Qwen gold polish).

**Stage 0 Exit Gate:** Lock (a) the PT packing mode (`lossless` vs `bos_bestfit`) and (b) the calibrated high-SNR SFT probe recipe (scale, `--init-lr-frac`, `--load-optimizer`, source mix) before scoring any Stage A architecture arm. Record the locked Stage 0 findings and recipes cleanly before starting Stage A evaluation.

---

<a id="architecture-arena"></a>

## 4. Stage A — Clean Target-Scale Architecture Arena, Mechanism Studies & Optional Diagnostic Levers

### 4.1 Why We Skip `head_dim=32/64` Micro-Pilots & Prune `C5/C8/C9/C10`

With 4× H200 / H100 compute, a `5.0e17` FLOPs target-scale (`head_dim=128`) PT run takes well under an hour per arm, eliminating pilot-to-target transfer risk (where fixed-vocabulary embeddings, value tables, and readout dominate tiny `head_dim=32` graphs). We run R1 directly at target scale (`head_dim=128`, plus `Alt-hd64` at full `d=768` width) and prune four unpromising candidates up front:

- **`C5` & `C9` (weight-tied depth loops) — PRUNED:** Identical FLOPs/token to `C0` (`773.85M`) with strictly fewer distinct parameters (`81.8M` / `67.6M` vs `110.1M` unique matrices) and documented instability/math regressions at 100M–150M dense scale in the 1–3e18 FLOP regime.
- **`C8` (`d10`, `10×640`, `F=499.4M`) — PRUNED:** Under-parameterized (`70.1M` executed vs `110.1M`) and forces excessive corpus repetition (`~5.7B` PT tokens at `3.0e18` FLOPs, >3× over FineMath/CodeParrot supplies).
- **`C10` (`SSSL`, `W_l=257`) — PRUNED:** Backend-gated to native BF16 CUDA FA3 (PyTorch SDPA executes dense masked attention with zero real speedup) and risks dropping early problem constraints/operands in multi-step math and MBPP prompts.

### 4.2 Round 1 — 8-Arm Target-Scale Arena (`5.0e17` PT, Calibrated SFT, NO RL)

Launch via `$MAIN_ARM/jobs/cs433-main-arena-pt.sh` on the live feasible anchor (`32/28.5/7.5/32`, Stage 0-locked packing, `--seed 42 --data-seed 42`), followed by the Stage 0-calibrated SFT probe (**NO slow RL in R1**):

1. **`C0`:** `--depth=12 --aspect-ratio=64` (`1,232` steps, `wd=0.28`)
2. **`C1`:** `--depth=16 --aspect-ratio=40` (`1,318` steps, `wd=0.511538`)
3. **`C2`:** `--depth=8 --aspect-ratio=112` (`1,312` steps, `wd=0.089866`)
4. **`C3`:** `--depth=12 --aspect-ratio=64 --n-kv-head=2` (`1,329` steps, **`wd=0.255999`** — neutralizing `build_scaling_reference_config` omitting `n_kv_head`, which otherwise runs `0.28` `+9.4%` hotter)
5. **`C4`:** `--depth=12 --aspect-ratio=64 --mlp-type=swiglu` (`1,232` steps, `wd=0.28`; **smoke-test note:** use `--depth 6` rather than `--depth 4` for small smoke tests because `4 × 64 = 256` fails `n_embd % 3 == 0` and raises `ValueError`)
6. **`C6`:** `--depth=12 --aspect-ratio=64 --mid-depth-read` (`1,232` steps, `wd=0.28`)
7. **`C11`:** `--depth=12 --aspect-ratio=64 --laplacian-heads=3` (`1,232` steps, `wd=0.28`)
8. **`Alt-hd64`:** `--depth=12 --aspect-ratio=64 --head-dim=64` (`12×768`, `12:12 × 64`, `1,232` steps, `wd=0.28`)

Qualify every arm with `scripts/check_flops.py` and D01 `runtime` (strict reload + ordinary and ragged KV-cache parity) before scoring.

### 4.3 Round 2 — 3-Seed Confirmation & Valid Compositions (`1.022e18` PT = `2,520` `C0` Steps)

Promote the **top 2–3 R1 winners + `C0` control + up to 1 valid composition** to `1.022e18` PT FLOPs (`2,520` `C0` steps, equal-FLOP step counts per [§2.2](#22-target-scale-architecture-reference-prices--common-optimization-policy)) across **3 paired seeds (`42, 137, 271`)** with calibrated Stage 0 SFT:

- **Allowed valid compositions ONLY:**
  - `C1+C6` (`--depth=16 --aspect-ratio=40 --mid-depth-read`, `wd=0.511538`)
  - `C1+C11` (`--depth=16 --aspect-ratio=40 --laplacian-heads=2` or `3`, `wd=0.511538`)
  - `C1+hd64+kv2` (`--depth=16 --aspect-ratio=40 --head-dim=64 --n-kv-head=2`, `10:2 × 64`, `F=660.6M`, **`+17.1%` more tokens than `C0`**, `wd=0.457688`)
  - `C3+C6` (`--depth=12 --aspect-ratio=64 --n-kv-head=2 --mid-depth-read`, `wd=0.255999`)
  - `C6+C11` (`--depth=12 --aspect-ratio=64 --mid-depth-read --laplacian-heads=3`, `wd=0.28`)
  - `C7` = `C3+C4` (`--depth=12 --aspect-ratio=64 --n-kv-head=2 --mlp-type=swiglu`, `wd=0.255999`)
- **FORBIDDEN invalid compositions (raise `ValueError` in `GPTConfig`/`build_model_config` — NEVER launch):**
  - `C1+C3` (`n_head=5`, `n_kv_head=2` → `5 % 2 != 0`)
  - `C1+C4` (`n_embd=640` → `640 % 3 != 0` for matched-matrix SwiGLU)
  - `C3+C11` (`laplacian_heads > 0` requires `n_kv_head == n_head`, MHA only)

<a id="seeds-splits-and-promotion-rules"></a>

### 4.4 Arena Round Discipline, Pruning Rules & Selection Gates (Sealed 480/158 Split)

**Arena round completion & strict pruning rules:**
- Register every round's roster, matched controls, and comparison criteria before launching. To complete a round, every registered candidate and required control must finish PT and calibrated SFT (plus RL if registered for that stage) with comparable development scores on the common evaluator layout; mark any blocked, failed, or unscored arm as **missing** from the round.
- Between rounds, the coordinator may drop a candidate only when it has **repeatedly underperformed** in completed matched development comparisons (using multi-seed replication whenever seed or horizon variance could explain the gap), checking both aggregate macro and the math/code subset breakdown against registered criteria.
- **Never eliminate a candidate on a single weak/noisy result, a tie at floor, an unresolved ranking reversal, or a missing score.**
- Every cut requires **independent reviewer sign-off** on the evidence, with the explicit reason recorded in the next round's roster.
- **Retain required controls:** Keep any control still needed by a remaining candidate (for example, keep `C0`, `C3`, and `C4` if a four-arm `C7` study runs), even if that control is individually out of contention.

**Seeds, frozen 480/158 split & promotion rules:**
- **Seeds, native ancestry & fresh streams:** Use `--seed 42` for primary comparisons and `137, 271` for paired initialization replicates (binding distinct PT initializations to native training ancestry; a `standalone_metadata_diagnostic` from `paired-eval` does not establish separate initializations). Keep rank layout fixed within every pair. Stock `--resume-from-step` restores optimizer/step from an approximate row-group cursor—never substitute a resumed run for a fresh start in a comparison requiring an exact matched stream.
- **Frozen 480/158 split & blindness rule:** Fingerprint `data/val` (`638` items: `200` arithmetic, `147` gsm8k_easy, `200` python_math, `91` mbpp_easy). Sort each subset by `SHA256('cs433-exp-v1-audit|' + family + '|' + subset + '|' + id)` on UTF-8 bytes (breaking hash ties by ID) and seal the first `floor(n/4)` items (`50/36/50/22 = 158` items) as the untouched **audit panel**. Keep evaluation-only JSONL copies outside `data/val` with original family filenames, unmodified rows in original order, and pinned SHA-256 digests. Before freeze, inspect **only** panel membership and digests on the 158-item audit panel (**an item whose candidate outcome has been inspected is no longer blind**). During adaptation and selection, point `scripts/evaluate.py --suite` **only** at `$MAIN_ARM/base/dev_panel_480` (**480-item dev panel**), leave `--max-problems` off, and keep `--val-every -1`.
- **Single common evaluator layout:** Pin **one development evaluation layout** (device class, BF16 precision, PyTorch SDPA backend, rank count, default `batch_size=256`, unchanged official scorer) across the entire freeze set and audit pair. BF16 batched logits can differ from single-item or alternate-backend logits; never mix FA3 and SDPA scoring receipts in one `after-round`.
- **Scoring & paired uncertainty (D05):** Rank candidates by official [`aggregate_scores`](../tasks/eval_suite.py) macro (equal `25%` weight per subset). Join per-item rows strictly by `(family, subset, id)` and reject missing, extra, or duplicate records. Report every subset and family, wins/regressions on common IDs, seed-specific estimates, equal-weight multi-seed means, and 95% paired stratified item bootstrap CIs (`10,000` draws, seed `8128`, resampling within subsets and reusing identical IDs across arms and seeds). Report seed spread separately: an item bootstrap interval conditions on the trained seeds and does not quantify training-seed uncertainty or undo selection.
- **Stage A Promotion Rule for `A*`:** Promote `A*` over `C0` into Stage B **only on `>= 2/3` (preferably `3/3`) paired seed wins AND a positive 95% stratified bootstrap CI on the 480-item dev panel** (plus verified A100 evaluation memory/latency headroom).
- **Stage C Pre-registration, Tie-Breaking & Authenticated Freeze-Before-Audit:** Register checkpoints and distinct reference IDs before seeing dev scores, and freeze the eligible set before opening the 158-item audit. At final freeze, select the feasible frozen checkpoint with the highest official 480-dev macro from exact subset counts (exact ties broken by lower realized lineage FLOPs, then stable checkpoint ID; hardware requirements determine feasibility, never break ties). Authenticate the winner's preregistered distinct reference from archived attempts/results, checkpoint IDs, and metadata digests; if an optional reference is absent, ineligible, or cannot be authenticated, keep the same winner and report no paired audit—never substitute a reference or rescore the winner to authenticate one. Opening the sealed 158-audit is a one-shot confirmation check (note: one MBPP flip moves the 22-item audit MBPP score by `4.55` pts and macro by `1.14` pts) that **never** changes selection.

<a id="matched-position-mechanism-studies"></a>
<a id="anchor-only-allocation-probe"></a>

### 4.5 Mechanism-Isolation & Matched-Position vs Equal-FLOP Studies

Equal-FLOP comparisons (`C1`, `C2`, `C3`, `C1+hd64+kv2`, `C7`) buy `+6.5%` to `+17.1%` more PT tokens and cool on longer step counts, bundling architecture efficiency with data/schedule exposure. Use **equal-FLOP** runs for compute-allocation selection, and run targeted **matched-position** studies (identical `PT_STEPS`, identical seed, layout, mixture, `--data-seed`, and verified exposure/SFT masks—using `--sft-exposure` under v8.1 study SFT or legacy `--consumed-receipts` + D04 `replay` only on stock-packed runs without `--lossless-packing`/`--data-seed`/`--final-mixture`/`--require-exact-steps`) when isolating a mechanism would change a decision or claim:

- **`C3` vs `C0` matched-position study:** Trigger pricing only if equal-FLOP `C3` moves 480-dev macro (or a preregistered subset) by **`>= 1.0` point** in either direction, OR profiling documents a measured native KV memory/latency bottleneck (bound to exact `C0`/`C3` checkpoint IDs, metadata digests, hardware, dtype, backend, batch, and context—calculated cache size and D01 parity alone do not establish a bottleneck). Run `C3` at `C0`'s exact `PT_STEPS` (isolating the `6:2` GQA package without extra tokens) alongside equal-FLOP `C3` (combined extra-exposure + schedule effect), with identical PT common-prefix exposure and verified SFT mask parity. If only the equal-position pair fits, report that package estimate without claiming to separate exposure from schedule.
- **`C7` (`C3+C4`) four-arm interaction study:** Requires all four arms (`C0`, `C3`, `C4`, `C7`) trained with **identical `PT_STEPS`**, seed(s), layout, schedule, and SFT recipe (equal-FLOP `C7` steps in [§2.2](#22-target-scale-architecture-reference-prices--common-optimization-policy) are for capacity planning, **not** this four-arm interaction). Require D01 admission on all four graphs and evaluate via [D05 `factorial-eval`](diagnostic-toolbox.md#c7-four-arm-interaction): report `(C7 − C3) − (C4 − C0)`, both FFN-pair deltas (`C4 − C0`, `C7 − C3`), and `C7 − C0` using identical within-subset bootstrap draws across all four arms and seed-specific breakdowns. Counted matrix work matches within each FFN pair, not across KV widths; report realized optimizer, activation, and latency differences without attributing the interaction to GQA or SwiGLU alone. A predeclared stratum can show whether gating offsets narrow-KV losses, while selection still uses official macro. If all four arms are unaffordable, preregister `C7 − C3` at identical `PT_STEPS` as the FFN effect conditional on GQA—never call a two-arm contrast an interaction, nor use the absence of a four-arm result to rule one out.
- **`C6` (`--mid-depth-read`) mechanism checks:** Verify exact zero-gate parity against `C0` before training, then compare trained `C6` against matched-step `C0` (`C6` adds `4,608` FLOPs/position). Post-training, run the bounded [D01](diagnostic-toolbox.md#d01-compute-and-architecture-parity) `mid_depth_read` gate-activity trace on loaded `C6` recording normalized score RMS, coefficient RMS, and saturation fraction (`|tanh(score)| >= 0.95`) by phase on a frozen common stream and dev prompts. Measure wall timing with the trace off, and report gate-activity associations with paired outcomes without inferring causation.
- **`C11` (`--laplacian-heads 3`) mechanism checks:** Matrix ledger FLOPs match `C0`, so record extra pointwise subtraction work and actual wall-time separately. In D05, distinguish arithmetic and multi-entity math correctness from extraction failures, and passing code from mere syntax; discuss entity binding from qualitative inspection only (the schema has no built-in entity-binding annotation axis).
- **Unexpected-result triage:** Rule out graph, ledger, tokenizer, reload, or consumed-tensor/mask mismatch first (D01/D02/D04), then inspect bounded D03 windows around schedule transitions and D05 lost wins. Keep original results and assign every repair its own recipe ID and matched control. *(Note: if any pruned candidate `C5/C8/C9/C10` were ever re-admitted by new evidence, require D01 tied ownership / native FA3 `length 259` window proof / matched-prefix D02 tail accounting and D05 same-item composition strata before funding.)*

<a id="optional-c0-context-pair"></a>

### 4.6 Optional Diagnostic Levers (Only When Measured Failures Implicate Them — Never Bundled)

These controls remain **off** by default and are authorized only when measured diagnostics implicate them. Test one lever per matched comparison; never bundle with architecture or mixture changes:

1. **PT warmdown ratio (`0.20` vs stock `0.65`):** Motivated by diminishing loss returns beyond ~20% cooldown ([Hägele et al., §3.2 & Fig. 5](https://arxiv.org/html/2405.18392v3#S3.F5)), compare fresh `C0` `--warmdown-ratio 0.20` (or Stage B.2's `0.25`) against `0.65` at identical `PT_STEPS`, data, batch, 40-step warmup, and calibrated SFT. Because warmdown shifts when LR, LR-dependent Muon decay, and momentum decay start, capture D03 around both transition boundaries. If D03 implicates instability, test a single-lever half matrix LR (`--matrix-lr 0.01` vs `0.02`) separately—do not combine with warmdown or optimizer changes.
2. **Muon momentum ramp alignment (`--muon-momentum-warmup-steps`):** Stock Muon ramps momentum `0.85 → 0.97` over 400 steps then `0.97 → 0.90` in warmdown; on short horizons where warmdown begins before step 400, LR falls while momentum is still rising and then drops abruptly at step 400. When diagnosing short-horizon instability or schedule interactions, compare `--muon-momentum-warmup-steps 40` (aligned with LR warmup) or `0` (starting at `0.97`, no ramp) against stock `400` at fixed endpoints (`0.85/0.97/0.90`), verifying via D03 transition windows and full PT→SFT 480-dev scores (lower PT loss alone does not settle the choice; check across shapes like `C3` if interactions are suspected).
3. **Optional PT trunk AdamW comparison:** Muon+AdamW remains primary. If funded to test PT trunk AdamW (`--matrix-optimizer adamw --matrix-weight-decay 0.1 --matrix-lr <lr>`, using `betas=(0.9, 0.95)`, `eps=1e-10`, static `weight_decay=0.1` on trunk matrices only; other AdamW groups and LR schedule fixed), first calibrate 3 fresh short PT-only LR pilots (`--matrix-lr ∈ {0.0003, 0.0006, 0.0012}`, 256 steps, seed 42) choosing lowest stable frozen-stream BPB with exact ties broken by lower LR (no SFT or audit scores during calibration; never reuse pilot weights as prefixes). Then run fresh Muon vs calibrated AdamW PT at equal `PT_STEPS` with **`--load-optimizer 0` on both SFT branches** so identical fresh stock SFT optimizers compare complete PT optimizer policies without warm-start state confounds.
4. **Optional `C0` context `1024` vs `2048` pair:** Outside the primary architecture ladder; compares two complete training packages at equal planned total lineage FLOPs (`F_2048 = 887,098,032` vs `F_1024 = 773,851,824` FLOPs/tok, so `2048` buys fewer PT updates—e.g. `536 × 256 × 2048` vs `616 × 512 × 1024` at `2.53e17`—and changes packing, crops, completions, and cooldown schedule while SFT rows stay `1024` and `2048` governs ledger/inference). Qualify D01 cache parity, D02 endpoint replays, and D03 memory/throughput before committing full runs.
5. **Starter-defaults overrides (`--rope-base`, `--qk-norm`/`--no-qk-norm`, `--qk-scale`, `--attn-output-init-std`, `--mlp-output-init-std`, `--logit-softcap`):** Keep stock `C0` defaults unless a measured failure implicates one. Decide first whether the mechanism belongs in the graph; tune its value only if retained. Before scoring, register the objective, rival explanation, expected mechanism signal, and acceptable quality/resource trade-off (the ladder's 1-point spending rule is not a blanket cutoff for these trials, and annotated constraint distance is a question-text proxy, not attended token lag). Test one override per matched-position fresh pair within the same graph, preserving untouched scratch RNG draws (note: a common seed alone will not preserve untouched draws if a treatment shifts draw order), exact PT→SFT warm-start, and matched exposure/SFT masks. If a treatment changes the ledger, the first pair estimates quality at equal positions—never spend the difference on extra tokens in that pair.

| Mechanism | Stock default | Diagnostic trigger & accepted native `base_train.py` CLI overrides |
|---|---|---|
| RoPE | `--rope-base 100000` | Concrete in-context order/retrieval lag failure (after ruling out packing/fit/sharpness); test `--rope-base none` (no rotation) or `--rope-base 10000` for short-lag effects |
| Q/K norm & gain | `--qk-norm --qk-scale 1.2` (`1.44` dot gain) | Attention diffusion/concentration or token-magnitude issues; test `--qk-scale 1.0` (unit gain) at fixed norm, or `--no-qk-norm` separately (matching init logit spread is a separate treatment) |
| Output init | `--attn-output-init-std 0 --mlp-output-init-std 0` | Persistent branch-gradient delay beyond step-0 (after ruling out skips/warmup/SwiGLU); test depth-scaled normal `0.02/sqrt(2L)` on only the implicated family |
| Final-logit softcap | `--logit-softcap 15` | Consequential raw-logit saturation/margin compression or full-vocab critical-path cost; test `--logit-softcap none` (uncapped FP32) or `--logit-softcap 20` (always part of training+inference forward, never inference-only) |

Verify every starter-default trial with [D01 `defaults-probe`](diagnostic-toolbox.md#starter-defaults-probe) (relevant-token mass/lag, projection input/output RMS, raw vs effective logit compression and top-two ties on frozen tokens), [D03 `--telemetry-gradient-names`](diagnostic-toolbox.md#named-warmup-gradients) (group settings, skips, feature RMS, branch output, `rank_zero_named_gradients` through warmup), and D01 strict reload/KV-cache parity (checking regenerated rotary buffers and raw-to-effective logits). None of these probes substitutes for paired greedy 480-dev scoring.

---

<a id="data-at-each-horizon"></a>

## 5. Stage B.1 — Expanded Zero-Leakage 4-Source RegMix on `A*`

Once Stage A locks `A*`, optimize the 4-source PT mixture **strictly without touching `data/val`** (neither the 480 dev items nor the 158 audit items), using `$MAIN_ARM/base/dev_holdout` + `$MAIN_ARM/base/dev_suite` (`scripts/evaluate_dev_loss.py` + `scripts/build_dev_suite.py`).

### 5.1 Exact Verified `supply_bpe.json` PT Supplies & Why `1.25×` Hard-Capped `FM_total <= 36.52%`

At `T_PT = 3,746,562,048` (`C0` `7,146` steps; recomputed for `A*` via `--pt-tokens`), exact verified BPE supplies from `supply_bpe.json` (total `13,754,964,279` BPE tokens) are:

| Source | Exact Verified BPE Supply $S_i$ | Max Share @ `1.25×` (`headroom=1.25`) | Max Share @ `1.0×` (`headroom=1.0`) | Max Share @ `<=1.5×` rep (`headroom=0.667`) |
| :--- | ---: | ---: | ---: | ---: |
| `fineweb_pt15` | `10,292,119,576` | `100.00%` | `100.00%` | `100.00%` |
| `final_finemath_complement` (L4 Qwen) | `1,336,780,002` | `28.54%` | `35.68%` | **`53.49%`** |
| `final_finemath_checked` (L3 Qwen) | `373,502,996` | `7.98%` | `9.97%` | **`14.95%`** |
| `final_codeparrot_clean` | `1,752,561,705` | **`37.42%`** | `46.78%` | `70.13%` |
| **Combined FineMath (`FM_total`)** | **`1,710,282,998`** | **`<= 36.52%`** | **`<= 45.65%`** | **`<= 68.44%`** |
| **Total 4-Source PT Supply** | **`13,754,964,279`** | — | — | — |

Because `1.25×` zero-wrap headroom hard-capped `FM_total <= 36.52%` (and `final_codeparrot_clean <= 37.42%`, pinning the live feasible anchor at `32/28.5/7.5/32`), exploring controlled repetition up to `<= 1.5×` on high-density Qwen-curated FineMath (`--headroom 0.667`) unlocks the `40%–64%` math-heavy regime where small math/code LLMs often peak.

**D02/D04 delivered-exposure & holdout-separation discipline:** Across every mixture and horizon, track actual delivered exposure via [D02](diagnostic-toolbox.md#d02-data-and-token-exposure) (`exposure-pt`/`exposure-sft`, fetched vs packed-input vs target shares, complete vs cropped documents, unique documents, repeat onset, and `--sft-exposure` under v8.1 study SFT—note legacy `--consumed-receipts` / D04 `replay` applies only when `--lossless-packing`, `--data-seed`, `--final-mixture`, and `--require-exact-steps` are off) rather than equating mixture weights with delivered positions. Keep native validation loss curves strictly separate from clean holdout (`dev_holdout` / [cross-shard PT diagnostic](diagnostic-toolbox.md#cross-shard-pt-diagnostic)) curves, verify train/val fingerprints remain disjoint, and verify realized SFT masks before comparing endpoints.

### 5.2 Expanded 16-Point D-Optimal Slate & Dual-Headroom Fit (`1.0×` vs `<= 1.5×`)

1. **Generate expanded 16-point D-optimal slate (`M00` × 3 seeds + `M01–M15` = 18 runs):**
   ```bash
   python -m scripts.fit_mixture_regression generate-design \
     --num-points 16 --anchor-seeds 3 \
     --anchor '{"fineweb_pt15":0.32,"final_finemath_complement":0.285,"final_finemath_checked":0.075,"final_codeparrot_clean":0.32}' \
     --bounds '{"fineweb_pt15":[0.20,0.40],"final_finemath_complement":[0.16,0.48],"final_finemath_checked":[0.04,0.16],"final_codeparrot_clean":[0.16,0.40]}' \
     --output regmix/slate_expanded.json
   ```
   - `M00 = w_0 = (0.32, 0.285, 0.075, 0.32)` pinned with `n_0 = 3` seeds (`42, 137, 271`); `M01–M15` span `FW [0.20, 0.40], FM_comp [0.16, 0.48], FM_chk [0.04, 0.16], CP [0.16, 0.40]` (`FM_total` up to `0.64`).
   - Run all 18 proxy runs on `A*` with the Stage 0-locked packing + calibrated SFT recipe, scoring zero-leakage `dev_loss`, `fineweb_val_bpb`, and greedy `dev_suite`.
2. **Fit dual WLS-Ridge surrogate comparing `1.0×` (`--headroom 1.0`) vs `<= 1.5×` (`--headroom 0.667`):**
   ```bash
   # Controlled <= 1.5x repetition optimum (primary expanded fit)
   python -m scripts.fit_mixture_regression fit \
     --input regmix/runs/ --pt-tokens "${A_STAR_PT_TOKENS}" \
     --supply-bpe regmix/supply_bpe.json \
     --anchor '{"fineweb_pt15":0.32,"final_finemath_complement":0.285,"final_finemath_checked":0.075,"final_codeparrot_clean":0.32}' \
     --bounds '{"fineweb_pt15":[0.20,0.40],"final_finemath_complement":[0.16,0.48],"final_finemath_checked":[0.04,0.16],"final_codeparrot_clean":[0.16,0.40]}' \
     --headroom 0.667 --prose-delta 0.08 \
     --output-mixture regmix/predicted_opt_rep1p5.json \
     --output-report regmix/fit_report_rep1p5.json

   # Zero-wrap 1.0x reference optimum for direct comparison
   python -m scripts.fit_mixture_regression fit \
     --input regmix/runs/ --pt-tokens "${A_STAR_PT_TOKENS}" \
     --supply-bpe regmix/supply_bpe.json \
     --anchor '{"fineweb_pt15":0.32,"final_finemath_complement":0.285,"final_finemath_checked":0.075,"final_codeparrot_clean":0.32}' \
     --bounds '{"fineweb_pt15":[0.20,0.40],"final_finemath_complement":[0.16,0.48],"final_finemath_checked":[0.04,0.16],"final_codeparrot_clean":[0.16,0.40]}' \
     --headroom 1.0 --prose-delta 0.08 \
     --output-mixture regmix/predicted_opt_rep1p0.json \
     --output-report regmix/fit_report_rep1p0.json
   ```
   - Surrogate gate: `LOO R^2 >= 0.50` AND `LOO Spearman rho >= 0.65`, Model A (`10p`) vs Model B (`8p`) auto-selected by WLS LOO RMSE, `B = 2,000` heteroskedastic parametric bootstrap.
3. **Paired 3-Seed Confirmation Gate (`scripts/fit_mixture_regression.py confirm`):**
   - Run `w*` vs anchor `w_0` on **3 paired seeds (`42, 137, 271`)** at confirmation scale (`~1.02e18`), scoring zero-leakage `dev_loss`, `fineweb_val_bpb`, and greedy `dev_suite`.
   - **If `w*` wraps (`rep > 1.0×`):** ALSO include the `1.0×` optimum (`predicted_opt_rep1p0.json`) in the 3-seed paired confirmation so controlled `<= 1.5×` repetition is empirically verified to beat zero-wrap `1.0×` before adoption.
   - Promote `w*` only if all `confirm` gates pass (`3/3` paired seed wins, $\bar{\Delta} \ge \max(0.005, 2.0 \cdot \text{SE}_{\text{paired}})$, prose regression $\le +0.08$, no greedy `dev_suite` regression).

---

## 6. Stage B.2 — Late-PT Iso-Share Annealing + Full-Scale SFT/LR Re-Check

### 6.1 3-Seed Paired Iso-Share End-of-PT Annealing & Optional WSD Cooldown

1. **Compute exact iso-share Phase-1 / Phase-2 mixtures (`--final-mixture-start 0.85`):**
   ```bash
   python -m scripts.fit_mixture_regression anneal-mixtures \
     --target-mixture regmix/confirmed_target.json \
     --phase2-mixture regmix/anneal_phase2.json \
     --phase2-frac 0.15 \
     --output-phase1 regmix/anneal_phase1.json \
     --output-phase2 regmix/anneal_phase2_resolved.json \
     --output-report regmix/anneal_report.json
   ```
   Solves $w^{(1)} = (\bar{w} - 0.15 w^{(2)}) / 0.85$ so total delivered per-source tokens match $\bar{w}$ identically.
2. **3-seed paired confirmation (`42, 137, 271`):** Compare `--final-mixture ... --final-mixture-start 0.85` against constant $\bar{w}$ (plus optional WSD cooldown `--warmdown-ratio 0.25 --final-lr-frac 0.0` vs stock `0.65 / 0.05`) on zero-leakage `dev_loss` + `dev_suite`. Adopt only on passing `confirm` gates.

### 6.2 Full-Scale PT × SFT Interaction Re-Check (Preserve Steps `6000` & `6500`!)

SFT sensitivity changes between `1.02e18` (`2,520` steps) and full `2.9e18` (`~7,146` steps). Run **1 full-scale `A*` base (`seed 42`)** with **`KEEP_CKPT_STEPS="6000,6500"`** (so intermediate checkpoints at `~85%` and `~90%` of `B` are **NEVER** deleted by `KEEP_LAST_CKPTS=2`!), and re-verify off the full-scale base:
- `--init-lr-frac ∈ {0.15, 0.20, 0.30}` at `bs=512`,
- SFT token scale (`150M` vs `250M`, branching off the `step 6500`/`step 6000` or exact-budget base checkpoint so total lineage fits under `3.0e18` cleanly),
- Stage-2 Qwen gold polish (`--source sft`, low-LR polish after broad clean Stage-1 SFT).

Lock the final full-scale PT + SFT recipe before launching the remaining 2 full-scale seeds.

---

<a id="5-final-spend-execution-and-evidence"></a>
<a id="target-scale-rl-allocation"></a>

## 7. Stage B.3 & Stage C — 3-Seed Final `3.0e18` Runs, Selective Math-Only RL & Repo-Self-Contained Packaging

### 7.1 3-Seed Full `3.0e18` Training & Selective Math-Only RL Gate (Full D06 Protocol)

1. **3 independent full `3.0e18` seeds (`42, 137, 271`):** Train `A*` from scratch on the Stage B.1/B.2 confirmed PT mixture/annealing and full-scale SFT recipe across seeds `42, 137, 271` (reusing the seed `42` base if it already matches the locked Stage B.2 recipe).
2. **Pre-RL D06 frozen-pool credit check & deterministic worst-case FLOP bound (mandatory before launching any RL):**
   - **Frozen-pool credit probe (offline/isolated):** Run [D06 `rl-freeze-pool` + `rl-probe --observations`](diagnostic-toolbox.md#before-authorizing-rl-frozen-pool-credit) on the exact SFT parent in a disposable offline environment (TinyGSM checks and code rewards execute generated programs) before authorizing target-scale RL. Require at least one group per proposed domain with `reward_class: "mixed"` and `nonzero_credit_targets > 0`; omit domains without qualifying capture. Frozen-pool credit does not prove positive-LR credit during live training, and sampled reward alone never authorizes promotion.
   - **Fixed course RL mechanics:** Prepare pools once with `python -m scripts.prepare_data --rl` and run unchanged [`scripts/chat_rl.py`](../scripts/chat_rl.py) / [`nanochat/rl.py`](../nanochat/rl.py) (`16` problems globally/update, `16` samples/problem, `T=1.0`, `top_k=50`, `256`-token cap, group-mean REINFORCE, linear decay from `0.01×` baseline LRs; `NPROC` must divide `16`). Each update picks the eligible domain with the least completed fraction (math wins ties; code-only vs mixed shifts code seed `1234 + active_index`). Forced calculator tokens are masked for policy loss, and a synthetic appended `assistant_end` is not observed EOS. The LR multiplier `1 − min(1, (done_math + done_code) / (req_math + req_code))` is computed **after** debit and **before** `optimizer.step()`, so overshoot in one domain (or a single-step run that meets the total budget) can exhaust the combined LR budget and leave updates spending FLOPs at zero LR.
   - **Source-wide prompt extrema (`p_min`, `p_max`) & preflight:** Run `rl-accounting-extrema` / `rl-accounting-preflight` to render prompts with the fixed tokenizer over **every built row of each active official RL stream** *before* runtime-dependent checkability or reference execution (TinyGSM reference execution can time out on one host and pass on another, so checkable-only extrema are diagnostics, not hard bounds). Record `p_min`, `p_max`, and stream fingerprints; exclude a row only if the fixed stream provably cannot admit it.
   - **Deterministic worst-case RL step & FLOP bound (do not budget on the `1.35F` prior):**
     - Per-domain max updates: `steps_bound = ceil(requested / (256 × (p_min + 1)))` (256 rows each with `>= 1` answer or appended terminal token).
     - Per-update max debit: `256 × (p_max + 256)` tokens.
     - Per-update max FLOPs: `16 × generation_flops(model, p_max, 16, 256) + F × 256 × (p_max + 255)` FLOPs.
     - Multiply `steps_bound × flops_bound` per domain and sum across active domains. If the bound exceeds the remaining headroom under `3.0e18`, reduce requested tokens, reserve more headroom, or omit RL.
3. **Selective RL comparison & realized D06 accounting (`rl-accounting-capture` → `rl-accounting-seal` → `rl-accounting` → `rl-probe --accounting`):**
   - Test off the same SFT parent: `0 / 0` (SFT-only; budget cap **`<= 99.5%`** if chosen), math-only RL `2M / 0` and `5M / 0` (preserving MBPP if code RL hurts or plateaus), and balanced light RL `2M / 2M` (all RL-active arms strictly **`<= 98.0%`** planned lineage cap).
   - Compare **actual realized RL ledger FLOPs** (not just requested tokens); for allocation claims, compare against same-parent no-RL SFT (and, if testing extra-SFT vs RL allocation, a same-parent extra-SFT sibling priced from realized RL FLOPs). Run [D06 `rl-accounting-capture` → `rl-accounting-seal` → `rl-accounting` → `rl-probe --accounting`](diagnostic-toolbox.md#reading-saved-probes-and-actual-run-accounting) (offline/isolated for reward execution) to recompute realized debit/FLOPs from actual step lengths: log per-update domain, exact rank-summed debit, padded policy positions, generation charge, reconstructed LR, positive-LR updates, nonzero-advantage unmasked targets, and positive-LR updates with nonzero credit. If a domain logs zero positive-LR credit updates, treat it as a rollout/accounting observation rather than evidence of training value; if live credit traces are unavailable, mark credit `unknown`/`not_observed` rather than zero or inferred from mean reward.
   - **Predeclared in-cap SFT fallback & loss-leakage caveat:** Predeclare the exact in-cap `sft:tag:step` parent as the no-RL fallback; never submit over `3.0e18`; discarded RL children count as exploration. Remember that internal SFT validation overlaps fixed RL pools (435 of 1,392 stock records), so use [D04 screened masked-loss](diagnostic-toolbox.md#screened-sft-loss-after-rl) strictly as a labeled diagnostic separate from official D05 greedy evaluation.
4. **Checkpoint selection on 480-dev:** Compare SFT vs RL children across seeds on `$MAIN_ARM/base/dev_panel_480` (`scripts/evaluate.py --batch-size 256`). Keep RL **only** if it improves official macro on the 480-item dev panel while staying strictly `<= 3.0e18`.

### 7.2 Post-Eval Error Analysis (`save_answer_texts`, `count_error_types` & D05 Strata)

Before freeze (on 480-dev) and after full `data/val` scoring (for the report), decompose every math and code failure mode without manually inspecting or leaking blind problem texts:

```bash
python -m scripts.save_answer_texts \
  --model "${FINAL_MODEL}" --suite "${EVAL_SUITE}" --batch-size 256 \
  --output "${RESULTS_DIR}/final_texts.jsonl"

python -m scripts.count_error_types "${RESULTS_DIR}/final_outputs.jsonl" \
  --suite "${EVAL_SUITE}" --output "${RESULTS_DIR}/error_types.csv"
```

- **Math error taxonomy:** `over_allowance`, `correct`, `text_differs`, `no_number`, `code_block`, `number_not_final`, `no_calculator_call`, `invalid_expression`, `wrong_computation`, plus per-subset calculator usage rate and calls/answer.
- **Code error taxonomy (stdlib `ast.parse`):** `over_allowance`, `correct`, `no_code`, `syntax_error`, `missing_function`, `fails_tests`.
- **D05 `item-strata` & `diagnose`:** Predeclare supported strata (operation count, prompt length, constraint distance, conditional structure) on development only, keeping official correctness separate from extraction/syntax and metered output length under the 512-token cap. Keep any diagnostic capture labeled separately from the unchanged official scorer.

### 7.3 Sealed 158-Audit, Repo-Self-Contained Allowlists, Scratch Reproduction & A100 Qualification (D07)

Follow [D07](diagnostic-toolbox.md#d07-packaging-and-reporting) and course §§4/5.3.7/9:

1. **Freeze Receipt (before opening audit or release commit):** Lock the winning `stage:tag:step` checkpoint ID, metadata SHA-256, `data_card.json` (with exact integer `C_data` parity and zero double-counting across `compiled_all/` + `full_sft`), exact training CLI flags, and development commit **before** opening the sealed 158-item audit panel. Keep the development commit and freeze receipt unchanged.
2. **One-Shot Sealed 158-Audit & Full-Panel Original Scoring:** Run unchanged `scripts/evaluate.py --batch-size 256` once on the sealed 158-item audit panel (reporting strictly separately as an unbiased confirmation check; never re-selecting after opening) and once on full `data/val` (`638` items) for the original frozen checkpoint (reserving separate scorer jobs for original full-panel, reproduced full-panel, and offline A100 package qualification).
3. **Repo-Self-Contained Reproducibility (§9 10-pt rubric):** **Compress all final used Qwen allowlists to `.txt.gz` and commit them into git** (alongside the frozen PT/SFT configs and updated `runs/experiment.sh` defaults) in a separately pinned descendant `release_revision` (keeping the development `source_revision` unchanged) that adds/updates the runner and release artifacts without changing executable training or scoring logic, so `NPROC=... bash runs/experiment.sh` rebuilds locked data + fixed tokenizer in README order, prepares RL pools only if used, and reproduces the submitted checkpoint strictly from repository files with zero dependency on external RCP scratch paths.
4. **Fresh Scratch Reproduction from a Clean `NANOCHAT_BASE_DIR`:** Run `runs/experiment.sh` from a fresh `NANOCHAT_BASE_DIR` at the evidenced training layout (copying the chosen checkpoint never counts as reproduction). Verify locked sources/allowlists, fixed tokenizer, exact stage/parent inputs, charged positions, and lineage FLOPs (observer destinations, ledger UUIDs, and timestamps are excluded from input equality). Score the reproduced weights in a separate full-panel (`638`) run on the **archived original evaluator layout and rank count** (regardless of fresh training `NPROC`).
5. **Submission Packaging, Offline 1×A100-80GB Qualification & `release-audit`:** Package the single winning checkpoint via `scripts/make_submission.py --model ... --runner runs/experiment.sh`, then qualify the package in a dedicated run: offline `python -m scripts.evaluate --submission submission/` on **one full, non-MIG CUDA A100-80GB at `batch_size=256`, default BF16, and fixed PyTorch SDPA**, confirming completion **under `7,200s`** (targeting `<< 2h`) with `C_total <= 3.0e18`. Off-layout runs do not qualify the package (if an A100 is unavailable, report the backend used and mark A100 latency/memory/offline qualification unknown). Finalize with D07 `release-audit`.
6. **Defect Repair & Optional Next-Eligible Fallback:** Repair package or setup defects on the same winner first. D07 may authorize falling back to the next eligible arm in the frozen order **only** if predeclared and bound before audit, a separate contingent compute reserve is booked, independent stage-charge checks prove the winner is in-cap, and an independently verified `> 7,200s` deadline failure or CUDA OOM occurs on the exact A100 grader layout—without altering development ranking or the untouched 158-audit.

### 7.4 Complete Report Evidence Checklist (4-Page Core + Appendix)

The [course rubric](../project_description_BuildYourOwnLLM.pdf) assigns 30 points to performance, 30 to methodology, 15 each to analysis and report quality, and 10 to reproducibility. Keep released-suite observations strictly separate from hidden-suite performance:

- **Four-Page Core:**
  - Research question, legal constraints, hypotheses, and `C0` control.
  - Stage 0 calibration findings (PT packing `lossless` vs `bos_bestfit`, SFT LR × batch-size hazard & calibration curve, MetaMath calculator-rate check, code pools, TinyGSM `clean` vs `full_sft` uncapped Qwen vs `23K` Qwen / 2-stage SFT curriculum).
  - Equal-FLOP rungs (`5.0e17`, `1.022e18`, `3.0e18`) with model sizes, token and SFT/RL budgets, Muon weight-decay normalization (`C3` `0.255999`), Stage A 8-arm R1 + 3-seed R2 confirmation & valid compositions, matched-position mechanism studies (if triggered), scale-transfer evidence, and final choice.
  - Stage B.1 expanded zero-leakage RegMix diagnostics (16-point D-optimal slate, verified `supply_bpe.json` totals, Model A `10p` vs Model B `8p` WLS LOO metrics, `1.0×` vs `<= 1.5×` rep comparison, `--prose-delta 0.08`, `B=2,000` bootstrap, 3-seed paired confirmation) + Stage B.2 iso-share annealing & full-scale SFT/LR re-check outcomes.
  - Stage B.3 3-seed full `3.0e18` variance, selective math-only RL outcome, paired official scores by subset with 95% stratified bootstrap CIs (`10,000` draws, seed `8128`), `count_error_types` failure & calculator-utilization decomposition, decontamination findings, and negative results.
  - Separate absolute and percentage compute accounting: lineage `C_total` (`<= 98%` RL-active or `<= 99.5%` RL=0), exploration FLOPs outside lineage, exact integer `C_data` (`compiled_all/` + `full_sft` with zero double-counting), requested vs realized RL domain tokens, and GPU wall-clock runtime.
  - Sealed 158-item audit confirmation reported strictly separately from the 480-item dev panel and full `data/val` (`638` items), limitations, fresh scratch rebuild evidence, repo-self-contained `.txt.gz` allowlists, and D07 offline non-MIG 1×A100-80GB qualification receipt.
- **Appendix:**
  - Exact CLI flags, seeds, and frozen 480/158 panel manifest (`panel_sha256` & file digests).
  - Complete exploration ledger (including incomplete, failed, and discontinued runs).
  - D01 `check_flops` / parity receipts and D02 exposure traces (delivered shares, crops, repeats, masks).
  - Full D05 score ledger, D06 RL extrema / deterministic bounds / realized credit accounting, completed `data_card.json`, and D07 fresh-reproduction & `release-audit` receipt.

---

<a id="coordinator-led-run-loop"></a>

## 8. Operational Execution Governance & Full D01–D07 Integration

### 8.1 Coordinator-Led Run Loop, Pre-Launch Registration, Live Monitoring & Hold/Stop Authority

- **Pre-launch registration & independent review:** Before launching any job, register the **question**, **matched control** (exact resolved optimizer group settings, not just CLI flags), **exact endpoint**, and **what result would change the next decision**. Set wall-time, disk, and progress limits from measured phase quotes (allowing for startup, compile, validation, and checkpoint saves; charge all allocated GPUs including idle waits and round up to scheduler granularity). Have an **independent reviewer** (distinct from the launch operator) verify the command/config, course compliance, compute charges, and disk/time reserve before launching. Never launch without independent review and an active watcher.
- **Shared controls & multi-contrast rounds:** A round may register multiple contrasts at once—sharing a control only where every setting genuinely agrees across comparisons, and crossing two treatments in a factorial design when interaction is the question. Price every added arm; supporting diagnostic arms never replace a candidate on the arena roster. Record everything each contrast changes together (e.g., PT warmdown also shifts LR-dependent Muon decay and momentum decay), mark warmup, momentum, and warmdown boundaries relevant to the hypothesis, and choose bounded D03 windows before seeing loss. Live telemetry can justify stopping or inspecting a transition; it never authorizes retuning an active job or replacing the matched development readout.
- **Live monitoring cadence:** Verify startup, reported rank/batch layout, SFT optimizer load, and first progress; then monitor **at least every 5 minutes** and at every schedule transition, stage boundary, validation pass, checkpoint save, and exit. Check **disk space (raw data, built outputs, checkpoints, spill), GPU placement, and remaining wall-time every 30 minutes**.
- **Bounded D03 inspection during live runs:** When a D03 window is enabled (`--telemetry`, `<= 200` attempts from `--telemetry-start`), inspect complete JSONL lines for loss sums, target counts, optimizer calls, resolved group settings, scaler skips, slowest-rank step time, and CUDA memory. Enable `--telemetry-update-elements` only when gradient/weight-step evidence is required (rank-0 first tensor per optimizer group; keep timing separate from observer-off benchmarks); a clean bounded sample does not establish stable updates across the entire run. Summarize closed logs with D03 `telemetry --metrics` (or `--stage base_train/sft --log`).
- **Hold / stop authority & failed-attempt archival:** Observers report evidence; **only the coordinator clears a hold or authorizes the next action**, and the launch operator stays strictly within approved scope. The launch operator may **stop a job immediately** upon a verified input, layout, parent, mask, or ledger mismatch, resource limit, OOM, persistent nonfinite loss, or stalled progress (after allowing for known compile, validation, and save phases). Never retune an active job; interrupting ends the attempt cleanly rather than creating an uncontrolled pause. Archive configs, logs, receipts, and checkpoints for **every failed or incomplete attempt** and charge all executed work to exploration FLOPs (marking uncertain if the ledger cannot establish exact steps). Redo invalid attempts with fresh tags and output paths; register any change in schedule, layout, exposure, seed, or endpoint as a new comparison.

### 8.2 Verbatim 7-Step Coordinator-Led Inter-Round Loop

Close every round by reconciling its endpoints and matched controls with [D05 `paired-eval` and `after-round`](diagnostic-toolbox.md#d05-greedy-evaluation-and-uncertainty). Before the next round:

1. **Analyze.** Identify what the matched results support, which rival explanations remain and what evidence would separate them.
2. **Review the analysis.** An independent reviewer challenges the findings and recommendation.
3. **Implement the findings.** Record any changes to the plan or code and which earlier results still apply. Keep the original manifests and results.
4. **Audit the implementation.** A separate reviewer checks the changes against the analysis, controls and course rules.
5. **Optimize.** Benchmark relevant hot paths on small representative cases and check that behavior is unchanged. Review optimization changes before handing off to bug hunters.
6. **Hunt bugs independently.** Have fresh agents check the reviewed implementation. Check each confirmed fix on the affected paths and have someone independent of the fix review it.
7. **Decide what to run.** The coordinator reviews the next roster, including any cuts, and decides whether to stop, run another comparison or freeze. Get independent review before spending more or opening the audit.

Observers report evidence. Only the coordinator authorizes the next action, and the launch operator stays within the user's approved scope.

### 8.3 Complete D01–D07 Operational Integration Matrix

| Diagnostic | Core Commands / Checks | Required Stages & Decision Role |
| :--- | :--- | :--- |
| **[D01](diagnostic-toolbox.md#d01-compute-and-architecture-parity)** Compute & Arch Parity | `check_flops`, `runtime` (strict reload + ordinary & ragged KV-cache parity), `defaults-probe`, optional `eval-feasibility` on A100-80GB (mixed-length 256-row batch) | Qualify every Stage 0 / A / B architecture before scoring; verify `C6` zero-gate parity & `mid_depth_read` gate trace; verify starter-defaults overrides; pre-screen A100 eval memory if uncertain |
| **[D02](diagnostic-toolbox.md#d02-data-and-token-exposure) & [D04](diagnostic-toolbox.md#d04-replay-resume-and-validation)** Exposure & Validation | `exposure-pt`, `exposure-sft`, `replay`, `exposure-match`, `checkpoint-curve-freeze`, `checkpoint-curve`, `scripts.data_audit.pt_holdout`, `scripts.data_audit.sft_holdout`, plus native `chat_sft --sft-exposure` (note: legacy `--consumed-receipts` applies only without `--lossless-packing`/`--data-seed`/`--final-mixture`/`--require-exact-steps`) | Tie nominal mixtures to actual delivered positions (fetched vs packed vs target shares, crops, unique docs, repeat onset) across Stages 0, A, B.1, B.2; verify common prefix & SFT mask parity on matched pairs; keep holdout loss clean and separate from native/leaky curves |
| **[D03](diagnostic-toolbox.md#d03-stability-and-systems-telemetry)** Stability & Telemetry | Bounded telemetry windows (`--telemetry`, `--telemetry-start`, `--telemetry-steps <= 200`, optional `--telemetry-update-elements` & `--telemetry-gradient-names`) around warmup, momentum, and warmdown transitions; slowest-rank throughput, skipped updates, CUDA memory; `telemetry --metrics` / `telemetry --stage base_train\|sft --log` | Diagnose instability, LR/warmdown/momentum transitions, and starter-default `rank_zero_named_gradients`; always keep telemetry timing separate from observer-off throughput measurements |
| **[D05](diagnostic-toolbox.md#d05-greedy-evaluation-and-uncertainty)** Greedy Eval & Uncertainty | `partition` (frozen 480/158 split via `SHA256('cs433-exp-v1-audit\|' + family + '\|' + subset + '\|' + id)`), `official-eval` (single common evaluator layout across entire freeze set), `paired-eval` (`10,000` stratified bootstrap draws, seed `8128`), `factorial-eval`, `item-strata`, `diagnose`, `after-round` | Primary arbiter for Stage 0, Stage A (R1/R2), Stage B.3 RL gate, and Stage C freeze; 4-arm `C7` interaction via `factorial-eval`; strict freeze-before-audit rule (158-audit never alters selection) |
| **[D06](diagnostic-toolbox.md#d06-fixed-rl-probes)** Fixed RL Probes & Accounting | `rl-freeze-pool` + `rl-probe --observations` (offline/isolated credit check requiring `mixed` reward & `nonzero_credit_targets > 0`), `rl-accounting-extrema`, `rl-accounting-preflight` (source-wide `p_min`/`p_max` & deterministic FLOP bound), `rl-accounting-qualify`, `rl-accounting-capture`, `rl-accounting-seal`, `rl-accounting`, `rl-probe --accounting`, predeclared in-cap SFT fallback | Mandatory pre-launch & post-run accounting gate for Stage B.3 selective RL (`<= 98%` cap); prevents silent zero-LR overshoot and verifies realized debit/credit/ancestry |
| **[D07](diagnostic-toolbox.md#d07-packaging-and-reporting)** Packaging & Reporting | Freeze receipt before release commit, full-panel (`638`) original + fresh scratch reproduction from clean `NANOCHAT_BASE_DIR` scored on archived original evaluator layout, offline non-MIG 1×A100-80GB `batch_size=256` BF16 SDPA qualification (`< 7,200s`), `release-audit`, 4-page core + appendix checklist | Governs Stage C freeze, repo-self-contained `.txt.gz` allowlists + `runs/experiment.sh` reproduction, submission acceptance, and complete rubric-aligned final report |
