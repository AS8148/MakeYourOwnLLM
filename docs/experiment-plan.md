# Experiment Plan (Audited 9-Day Revised v8.1 Plan: Stage 0 Calibration, Clean Target-Scale Arena, Expanded RegMix, Full-Scale SFT/RL & Self-Contained Packaging)

This plan governs Step 5 execution from our live **5-lane Qwen4-35B-A3B-FP8 v8.1 (`HYBRID_0FLOP_PLUS_5LANE`)** cleaned corpus (`compiled_all/`, 5/5 lanes passing with `C_data = 14.20e18` FLOPs exact integer parity, plus full-SFT Qwen blind-solve scoring in progress) through Stage 0 calibration, clean target-scale architecture selection, expanded post-architecture constrained mixture optimization, late-PT annealing + full-scale SFT/LR re-check, 3-seed final `3.0e18` runs with selective math-only RL, error analysis, and repo-self-contained submission freeze.

The execution sequence runs in six strict stages:

0. **Stage 0 — Fast `C0` Calibration (BEFORE scoring Stage A):** Resolve the SFT LR × batch-size hazard, compare `--lossless-packing` vs `bos_bestfit` on the live feasible anchor (`32/28.5/7.5/32`) plus a high-FineMath probe (`20/44/12/24`, `~1.1×` rep) at `2,520` steps (`1.02e18`), and run 10–12 fast `bs=512` SFT sweeps (scale, LR, warm-start, MetaMath calculator check, code pools, TinyGSM pools, and 2-stage SFT curriculum) to lock the winning PT packing mode and calibrated high-SNR SFT probe before scoring Stage A.
1. **Stage A — Clean Target-Scale Architecture Arena (`head_dim=128` directly, NO slow RL in R1):** Compare the 8 target-scale R1 arms (`C0, C1, C2, C3, C4, C6, C11, Alt-hd64`, defined in [architecture-candidates.md](architecture-candidates.md#candidate-shortlist)) at `5.0e17` PT FLOPs + calibrated Stage 0 SFT (no RL), then promote the top 2–3 R1 winners + `C0` + up to 1 valid composition to R2 (`1.02e18` PT = `2,520` `C0` steps, 3 paired seeds `42, 137, 271`) scored on the frozen 480-item development panel while keeping the 158-item audit panel sealed.
2. **Stage B.1 — Expanded Zero-Leakage 4-Source RegMix on `A*`:** On the Stage A winner `A*`, run an expanded 16-point D-optimal slate (`M00` × 3 seeds + `M01–M15` = 18 runs, `FM_total` up to `0.64`), fit with `--headroom 0.667` (`<= 1.5×` controlled repetition on Qwen-curated FineMath) and `--prose-delta 0.08` (comparing `1.0×` vs `1.5×` optima), and run 3-seed paired confirmation (`w*` vs anchor, plus `1.0×` vs `<= 1.5×` rep check if `w*` wraps). Zero `data/val` items are touched in Stage B.1.
3. **Stage B.2 — Late-PT Iso-Share Annealing + Full-Scale SFT/LR Re-Check:** Run 3-seed paired iso-share PT annealing (`--final-mixture --final-mixture-start 0.85`, optional WSD cooldown `warmdown-ratio 0.25 / final-lr-frac 0.0` vs stock `0.65 / 0.05`) and a full-scale `A*` PT × SFT interaction check preserving intermediate checkpoints at `85%`/`90%` `B` (NEVER pruning `step 6000`/`6500`).
4. **Stage B.3 — 3-Seed Final `3.0e18` Runs + Selective Math-Only RL:** Train 3 independent full `3.0e18` seeds (`42, 137, 271`) and test selective RL (`0/0` vs math-only `2M/0`, `5M/0` vs `2M/2M`), keeping RL only if it beats SFT on the 480-item dev panel (`<= 98%` budget cap if RL active, `<= 99.5%` if RL=0).
5. **Stage C — Error Analysis, Sealed 158-Audit, Repo-Self-Contained Packaging & A100 Qualification:** Freeze on 480-dev, run `save_answer_texts` + `count_error_types`, execute one-shot sealed 158-audit + full `data/val` (`638`), compress final used Qwen allowlists to `.txt.gz` and commit into git so `runs/experiment.sh` reproduces strictly from repo files (§9 10-pt rubric), and pass offline 1×A100-80GB `scripts.evaluate --submission` qualification (`<< 2h`) under [D07](diagnostic-toolbox.md#d07-packaging-and-reporting).

For the diagnostic checks referenced below, see D01–D07 in the [diagnostic toolbox](diagnostic-toolbox.md).

---

## 1. Freeze What Is Not Being Studied, Live 5-Lane Status & Native v8.1 Launch Path

### 1.1 Course-Fixed Constraints & Live 5-Lane Qwen4-FP8 Baseline (`compiled_all/`)

Train from scratch on permitted catalog inputs. Keep the catalog, fixed 32K BPE tokenizer (trained on the unchanged 4-shard FineWeb tokenizer pool), token-byte map, official inference/evaluation (`scripts/evaluate.py`, `solvers/default.py`, `tasks/eval_suite.py`), optimizer implementations, and fixed RL pipeline (`scripts/chat_rl.py`, `nanochat/rl.py`) unchanged under the [course handout](../project_description_BuildYourOwnLLM.pdf) and [starter README, §8](../README.md#8-rules-on-data-models-and-evaluation). Plan strictly within the `3.0e18` lineage FLOP cap (`<= 98%` target planned spend when RL is active to absorb RL debit variance; `<= 99.5%` if RL=0); the 5% checker tolerance does not expand the budget. The packaged single-model submission must complete fixed greedy evaluation offline on a single A100-80GB in under two hours.

Live **5-lane Qwen4-35B-A3B-FP8** corpus status (`$MAIN_ARM/runs/qwen4_v8p1/compiled_all/`):

- **5/5 lanes passing with exact integer `C_data` parity (`14.20e18` FLOPs):**
  - Declared total `C_data = 14,197,002,145,131,724,800` FLOPs (`exact_integer_parity = true`):
    - PT lanes (`13,734,629,044,323,778,560` FLOPs): Lane 3 `final_finemath_checked` (`139,283` docs, `373.4M` clean BPE tokens) and Lane 4 `final_finemath_complement` (`834,890` docs, `1,334.9M` clean BPE tokens).
    - SFT lanes (`462,373,100,807,946,240` FLOPs): Lane 1 `final_tinygsm_qwen` (`23,000` selected + `69` val buffer), Lane 2 `final_smoltalk_py_qwen` (`11,850` + `35`) & `final_magicoder_py_qwen` (`3,650` + `10`), and Lane 5 `final_metamath_qwen` (`13,391` + `40`).
  - **Full-SFT Qwen scoring in progress:** Uncapped blind-solve Qwen scoring (`final_tinygsm_qwen_full` etc.) is running on the 4× H200 node in parallel so Stage 0 can compare `final_tinygsm_clean` (`~600K`) vs `final_tinygsm_qwen_full` vs `final_tinygsm_qwen` (`23K`) directly.
- **Pretraining pools & live supplies:**
  - `fineweb_pt15`: `~10.5–11.1B` BPE tokens (15 shards)
  - `final_finemath_complement` (Lane 4 Qwen): `1,334.9M` BPE tokens
  - `final_finemath_checked` (Lane 3 Qwen): `373.4M` BPE tokens
  - `final_codeparrot_clean` (0-FLOP clean): `1,778.1M` BPE tokens
- **Live feasible PT anchor (`compiled_all/final_pt_mixture.json`):** `32.0% fineweb_pt15 / 28.5% final_finemath_complement / 7.5% final_finemath_checked / 32.0% final_codeparrot_clean` (`w_0 = (0.32, 0.285, 0.075, 0.32)`). This supersedes the pre-Qwen nominal `30/26/12/32` anchor because the live Qwen-curated `final_finemath_checked` supply (`373.4M`) caps zero-wrap `1.25×` share at `7.97%` (`FM_total <= 36.55%` at `T_PT = 3.747B`).
- **Control (`C0`):** Unchanged `d12` graph (`12 × 768`, 6:6 heads × 128, ReLU² 3072, context `1,024`) trained on `w_0 = (0.32, 0.285, 0.075, 0.32)` with the Stage 0-locked packing mode and calibrated SFT recipe.

Report the checkpoint's lineage FLOPs (`C_pretrain + C_SFT + C_RL`), all executed exploration FLOPs, declared `C_data` (from the Qwen pre-packing receipts, separate from lineage budget), and occupied GPU wall-time separately.

### 1.2 Native v8.1 Launch Path & `runs/experiment.sh` Env Knobs

> **Important Operational Rule:** All v8.1 runs (Stages 0, A, B.1, B.2, and B.3) MUST launch through `runs/experiment.sh` or the **native CLI training and evaluation scripts**, NOT through legacy `scripts/experiment.py`. `scripts/experiment.py` hardcodes legacy `configs/data/focused.lock.json` and `--train-view`, which `scripts/base_train.py` explicitly forbids whenever `--lossless-packing` or `--data-seed` is active.

`runs/experiment.sh` supports full backward-compatible env overrides for all Stage 0–B.3 ablations without breaking `C0` defaults:
- **PT & Architecture knobs (`scripts.base_train`):** `DEPTH`, `ASPECT_RATIO`, `HEAD_DIM`, `N_KV_HEAD`, `MLP_TYPE`, `DEPTH_READ_GATE` (`1` → `--mid-depth-read`), `LAPLACIAN_HEADS`, `WEIGHT_DECAY`, `WINDOW_PATTERN`, `PT_PACKING` (`lossless` default vs `bos_bestfit`), `WARMDOWN_RATIO`, `FINAL_LR_FRAC`, `FINAL_MIXTURE`, `FINAL_MIXTURE_START`, and `KEEP_CKPT_STEPS` (e.g. `"6000,6500"` so intermediate pruning never deletes milestone checkpoints).
- **SFT knobs (`scripts.chat_sft`):** `SFT_BATCH`, `SFT_STEPS`, `SFT_INIT_LR_FRAC` (default `0.8`, overridable to `0.2` etc.), `SFT_LOAD_OPTIMIZER` (default `1`; omitting `--require-optimizer-state` when `0`), `SFT_WARMUP_RATIO` (default `0.0`), `SFT_MIXTURE` (direct `--mixture` override), `SFT_SOURCE` (`base` default, or `sft` for Stage-2 polish with optional `SFT_PARENT_TAG` / `SFT_PARENT_STEP`).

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

---

## 2. Compute Pricing, Budget Caps & Target-Scale Reference Table

### 2.1 Budget Cap Policy (`<= 98%` with RL Active; `<= 99.5%` if RL=0)

- **If selective RL is kept (`RL_MATH_TOKENS + RL_CODE_TOKENS > 0`):** Plan strictly `<= 98.0%` of `B = 3.0e18` (`>= 2.0%` margin beneath `3.0e18` to absorb worst-case fixed-RL rollout debit variance). Example `C0` (`F = 773,851,824` FLOPs/tok) baseline with `25M` SFT + `20M` RL: `7,146` PT (`2.8993e18`, `96.64%`) + `192 × 128` SFT (`1.9475e16`, `0.65%`) + `20M` RL (`2.0894e16`, `0.70%`) = **`2.9397e18` (`97.99%`)**. If Stage 0/B.2 selects larger SFT (`150M` = `1.1608e17` = `3.87%` B, or `250M` = `1.9346e17` = `6.45%` B) and/or smaller math-only RL (`2M`–`5M`), recompute `PT_STEPS = floor((0.98 * 3.0e18 - C_SFT(F) - C_RL_bound(F)) / (524,288 * F))`.
- **If RL is dropped (`RL = 0`, deterministic exact ledger):** Plan up to **`<= 99.5%`** of `B = 3.0e18` (`PT_STEPS = floor((0.995 * 3.0e18 - C_SFT(F)) / (524,288 * F))`), since PT + SFT FLOPs are deterministic to the exact integer with zero rollout variance.
- Whenever Stage A promotes a non-`C0` architecture `A*` with different `F` FLOPs/token, pass the updated `--pt-tokens (PT_STEPS * 524,288)` into `scripts/fit_mixture_regression.py fit` so supply ceilings adjust automatically.

### 2.2 Target-Scale Architecture Reference Prices (Active R1 Arena & Valid R2 Compositions)

Read charges from `GPT.estimate_flops`, `num_matmul_params`, and `num_scaling_params` ([`nanochat/gpt.py`](../nanochat/gpt.py)), and verify each graph with [`scripts/check_flops.py`](../scripts/check_flops.py) under [D01](diagnostic-toolbox.md#d01-compute-and-architecture-parity). For a PT cap `C`, buy `floor(C / (524,288 × F))` whole updates at context `1,024`:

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
`scripts/base_train.py` computes `weight_decay_scaled = args.weight_decay * sqrt(B / 524,288) * (S_ref / S_model)`, where `S = transformer_matrices + lm_head` and `d12_ref` is constructed by `build_scaling_reference_config(model_config, aspect_ratio=args.aspect_ratio)` ([`nanochat/gpt.py`](../nanochat/gpt.py)). Because `build_scaling_reference_config` **omits `n_kv_head`**, `C3` (`6:2` GQA, `S_model = 100,663,440`) is normalized against MHA `d12` (`S_ref = 110,100,912`): passing `--weight-decay 0.28` silently runs `C3` at `0.306251` (**`+9.4%` hotter weight decay**!). Setting `--weight-decay 0.255999` for `C3`/`C7` (and `0.511538` for `C1`, `0.089866` for `C2`, `0.457688` for `C1+hd64+kv2`) holds effective initial Muon weight decay strictly at `C0`'s `0.28` across every arm.

---

## 3. Stage 0 — Fast `C0` Calibration (BEFORE Scoring Stage A)

**Why Stage 0 comes first:** Scoring Stage A architectures with an uncalibrated SFT recipe risks masking real architecture differences behind SFT noise or optimizer instability.

### 3.1 Verified SFT LR × Batch-Size Hazard

In [`scripts/chat_sft.py`](../scripts/chat_sft.py), learning rates are set directly as `base_lr * args.init_lr_frac` **without** the `sqrt(B / 524,288)` batch-size scaling applied by `scripts/base_train.py`. Consequently, running SFT at `SFT_BATCH=128` (`131,072` tokens/step) with `--init-lr-frac=0.8` runs **2× hotter** under $\sqrt{B}$ scaling (and **4× hotter** under linear scaling) than `--init-lr-frac=0.8` at `bs=512` (`524,288` tokens/step). Stage 0 standardizes SFT sweeps at `bs=512` (matching PT's `524,288` tok/step) and calibrates `--init-lr-frac` explicitly.

### 3.2 Stage 0 Pretraining Probes (`cs433-main-stage0-pt.sh`)

Train 3 `C0` (`d12`) bases to **`2,520` steps (`1.022e18` FLOPs, `1.321B` tokens)** on `4` GPUs (`--batch-size 512 --seed 42 --data-seed 42`), preserving terminal checkpoints + optimizer states in `$MAIN_ARM/base/base_checkpoints/`:

1. **`stage0_c0_anchor_lossless_s42`:** Live feasible anchor (`32/28.5/7.5/32`, `compiled_all/final_pt_mixture.json`) with **`--lossless-packing`**.
2. **`stage0_c0_anchor_bestfit_s42`:** Identical anchor (`32/28.5/7.5/32`) with **`bos_bestfit`** (omit `--lossless-packing`, keeping `--data-seed 42`).
3. **`stage0_c0_hifm_lossless_s42`:** High-FineMath probe (`20/44/12/24` = `fineweb_pt15: 20, final_finemath_complement: 44, final_finemath_checked: 12, final_codeparrot_clean: 24`, `~1.1×` repetition on Qwen-curated FineMath at `3.75B` full scale) with **`--lossless-packing`**.

Compare PT `fineweb_val_bpb` + matched baseline SFT `dev_loss` / `dev_suite` / 480-dev scores across the 3 bases to lock the winning PT packing mode (`lossless` vs `bos_bestfit`) and get an early read on whether pushing `FM_total` from `36%` to `56%` lifts math before Stage B.1.

### 3.3 Stage 0 Fast SFT Calibration Sweeps (`cs433-main-stage0-sft.sh`, 10–12 Runs at `bs=512`)

Off the best Stage 0 `C0` base, run 10–12 fast, resumable SFT ablations at **`--batch-size 512`** (`524,288` tok/step) and evaluate every child on zero-leakage `dev_loss` (`$MAIN_ARM/base/dev_holdout`) + greedy `dev_suite` (`$MAIN_ARM/base/dev_suite`) + the 480-item dev panel (`$MAIN_ARM/base/dev_panel_480`, never touching the 158-item audit panel):

1. **SFT token scale:** `25M` (`48` steps @ `bs=512`) vs `150M` (`286` steps) vs `250M` (`477` steps).
2. **SFT initial LR fraction:** `--init-lr-frac ∈ {0.1, 0.2, 0.4, 0.8}` at `bs=512`.
3. **Optimizer warm-start:** `--load-optimizer 1` (`--warmup-ratio 0.0`, `--require-optimizer-state`) vs `--load-optimizer 0` (`--warmup-ratio 0.05`, fresh optimizer).
4. **MetaMath calculator-tool hazard:** `final_metamath_qwen` **IN vs OUT** — explicitly check per-subset calculator usage rate (`scripts/count_error_types.py`) on `arithmetic` and `gsm8k_easy`, because MetaMathQA contains **0 calculator tool calls** and can suppress calculator invocation!
5. **Code synthesis lift:** `final_smoltalk_py_qwen + final_magicoder_py_qwen` **IN vs OUT** — measure direct lift on `mbpp_easy` and `python_math`.
6. **TinyGSM pool & 2-stage SFT curriculum:** Compare `final_tinygsm_clean` (`~600K` clean pool) vs `final_tinygsm_qwen_full` (uncapped blind-solve Qwen pool, once full-SFT scoring finishes) vs `final_tinygsm_qwen` (`23K` top-ranked Qwen pool) vs **2-stage SFT curriculum** (`--source sft`: Stage-1 broad clean training → Stage-2 low-LR Qwen gold polish).

**Stage 0 Exit Gate:** Lock (a) the PT packing mode (`lossless` vs `bos_bestfit`) and (b) the calibrated high-SNR SFT probe recipe (scale, `--init-lr-frac`, `--load-optimizer`, source mix) before scoring any Stage A architecture arm.

---

## 4. Stage A — Clean Target-Scale Architecture Arena (`head_dim=128` Directly, NO Slow RL in R1)

### 4.1 Why We Skip `head_dim=32/64` Micro-Pilots & Prune `C5/C8/C9/C10`

With 4× H200 / H100 compute, a `5.0e17` FLOPs target-scale (`head_dim=128`) PT run takes well under an hour per arm, eliminating pilot-to-target transfer risk. We run R1 directly at target scale (`head_dim=128`, plus `Alt-hd64` at full `d=768` width) and prune four unpromising candidates up front:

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

Qualify every arm with `scripts/check_flops.py` and D01 strict reload / ordinary + ragged KV-cache parity before scoring.

### 4.3 Round 2 — 3-Seed Confirmation & Valid Compositions (`1.022e18` PT = `2,520` `C0` Steps)

Promote the **top 2–3 R1 winners + `C0` control + up to 1 valid composition** to `1.022e18` PT FLOPs (`2,520` `C0` steps, equal-FLOP step counts per §2.2) across **3 paired seeds (`42, 137, 271`)** with calibrated Stage 0 SFT:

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

### 4.4 Stage A Selection & Promotion Rules (Sealed 480/158 `data/val` Split)

- Fingerprint `data/val` (`638` items: `200` arithmetic, `147` gsm8k_easy, `200` python_math, `91` mbpp_easy). Sort each subset by `SHA256('cs433-exp-v1-audit|' + family + '|' + subset + '|' + id)` and seal the first `floor(n/4)` items (`50/36/50/22 = 158` items) as the untouched **audit panel**. Use ONLY `$MAIN_ARM/base/dev_panel_480` (**480-item dev panel**) during Stage A selection.
- Rank candidates by official [`aggregate_scores`](../tasks/eval_suite.py) macro (equal `25%` weight per subset) with 95% paired stratified item bootstrap CIs (`10,000` draws, seed `8128`).
- **Promotion Rule for `A*`:** Promote `A*` over `C0` **only on `>= 2/3` (preferably `3/3`) paired seed wins AND a positive 95% stratified bootstrap CI on the 480-item dev panel** (plus verified A100 evaluation memory/latency headroom). Keep the 158-item audit panel strictly sealed.

---

## 5. Stage B.1 — Expanded Zero-Leakage 4-Source RegMix on `A*`

Once Stage A locks `A*`, optimize the 4-source PT mixture **strictly without touching `data/val`** (neither the 480 dev items nor the 158 audit items), using `$MAIN_ARM/base/dev_holdout` + `$MAIN_ARM/base/dev_suite` (`scripts/evaluate_dev_loss.py` + `scripts/build_dev_suite.py`).

### 5.1 Exact Live PT Supplies & Why `1.25×` Hard-Capped `FM_total <= 36.55%`

At `T_PT = 3,746,562,048` (`C0` `7,146` steps; recomputed for `A*` via `--pt-tokens`), live Qwen-curated + clean supplies are:

| Source | Live BPE Supply $S_i$ | Max Share @ `1.25×` (`headroom=1.25`) | Max Share @ `1.0×` (`headroom=1.0`) | Max Share @ `<=1.5×` rep (`headroom=0.667`) |
| :--- | ---: | ---: | ---: | ---: |
| `fineweb_pt15` | `~10.5–11.1B` | `100%` | `100%` | `100%` |
| `final_finemath_complement` (L4 Qwen) | `1,334.9M` | `28.50%` | `35.63%` | **`53.42%`** |
| `final_finemath_checked` (L3 Qwen) | `373.4M` | `7.97%` | `9.97%` | **`14.94%`** |
| `final_codeparrot_clean` | `1,778.1M` | `37.97%` | `47.46%` | `71.15%` |
| **Combined FineMath (`FM_total`)** | **`1,708.3M`** | **`<= 36.48%` (`<= 36.55%`)** | **`<= 45.60%`** | **`<= 68.36%`** |

Because `1.25×` zero-wrap headroom hard-capped `FM_total <= 36.55%` (pinning the live feasible anchor at `32/28.5/7.5/32`), exploring controlled repetition up to `<= 1.5×` on high-density Qwen-curated FineMath (`--headroom 0.667`) unlocks the `40%–64%` math-heavy regime where small math/code LLMs often peak.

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

## 7. Stage B.3 & Stage C — 3-Seed Final `3.0e18` Runs, Selective Math-Only RL & Repo-Self-Contained Packaging

### 7.1 3-Seed Full `3.0e18` Training & Selective Math-Only RL Gate

1. **3 independent full `3.0e18` seeds (`42, 137, 271`):** Train `A*` from scratch on the Stage B.1/B.2 confirmed PT mixture/annealing and full-scale SFT recipe across seeds `42, 137, 271` (seed `42` base reused if already matching final Stage B.2 recipe).
2. **Selective RL comparison (pre-RL accounting bound mandatory):** Before launching RL, compute exact prompt length extrema (`p_min`, `p_max`) across fixed RL pools and verify deterministic worst-case RL FLOP bounds fit under `3.0e18`. Test:
   - `0 / 0` (SFT-only; budget cap **`<= 99.5%`** if chosen),
   - Math-only RL: `2M / 0` and `5M / 0` (preserving MBPP if code RL hurts or plateaus),
   - Balanced light RL: `2M / 2M` (all RL-active arms strictly **`<= 98.0%`** planned lineage cap).
3. **Checkpoint selection on 480-dev:** Compare SFT vs RL children across seeds on `$MAIN_ARM/base/dev_panel_480` (`scripts/evaluate.py --batch-size 256`). Keep RL **only** if it improves official macro on the 480-item dev panel while staying strictly `<= 3.0e18`.

### 7.2 Post-Eval Error Analysis (`save_answer_texts` & `count_error_types`)

Before freeze (on 480-dev) and after full `data/val` scoring (for the report), decompose every math and code failure mode without manually inspecting or leaking problem texts:

```bash
python -m scripts.save_answer_texts \
  --model "${FINAL_MODEL}" --suite "${EVAL_SUITE}" --batch-size 256 \
  --output "${RESULTS_DIR}/final_texts.jsonl"

python -m scripts.count_error_types "${RESULTS_DIR}/final_outputs.jsonl" \
  --suite "${EVAL_SUITE}" --output "${RESULTS_DIR}/error_types.csv"
```

- **Math error taxonomy:** `over_allowance`, `correct`, `text_differs`, `no_number`, `code_block`, `number_not_final`, `no_calculator_call`, `invalid_expression`, `wrong_computation`, plus per-subset calculator usage rate and calls/answer.
- **Code error taxonomy (stdlib `ast.parse`):** `over_allowance`, `correct`, `no_code`, `syntax_error`, `missing_function`, `fails_tests`.

### 7.3 Sealed 158-Audit, Repo-Self-Contained Allowlists & A100 Qualification (D07)

Follow [D07](diagnostic-toolbox.md#d07-packaging-and-reporting) and course §§4/5.3.7/9:

1. **Freeze Receipt:** Lock the winning checkpoint ID, metadata SHA-256, `data_card.json` (with exact integer `C_data` parity), and exact training CLI flags **before** opening the sealed 158-item audit panel.
2. **One-Shot Sealed Audit & Full Released Scoring:** Run unchanged `scripts/evaluate.py --batch-size 256` once on the sealed 158-item audit panel (reporting strictly separately as an unbiased confirmation check; never re-selecting after opening) and once on full `data/val` (`638` items).
3. **Repo-Self-Contained Reproducibility (§9 10-pt rubric):** **Compress all final used Qwen allowlists to `.txt.gz` and commit them into git** (alongside the frozen PT/SFT configs and updated `runs/experiment.sh` defaults) so `bash runs/experiment.sh` reproduces the submitted checkpoint strictly from repository files with zero dependency on external RCP scratch paths!
4. **Submission Packaging & Offline 1×A100-80GB Qualification:** Package the single winning checkpoint via `scripts/make_submission.py --model ... --runner runs/experiment.sh`, and run offline `python -m scripts.evaluate --submission submission/` on a single A100-80GB GPU to verify completion **well under 2 hours** (`<< 2h`) with `C_total <= 3.0e18`.

### 7.4 Report Evidence Checklist

The [course rubric](../project_description_BuildYourOwnLLM.pdf) assigns 30 points to performance, 30 to methodology, 15 each to analysis and report quality, and 10 to reproducibility. Include in the final report:
- Stage 0 calibration findings (packing comparison, SFT LR × batch-size hazard & calibration curve, MetaMath calculator-rate check, code pools, TinyGSM / 2-stage SFT curriculum).
- Stage A target-scale 8-arm R1 arena + 3-seed R2 confirmation & valid composition results, Muon weight-decay normalization (`C3` `0.255999`), and paired stratified bootstrap CIs on the 480-item dev panel.
- Stage B.1 expanded zero-leakage RegMix diagnostics (16-point D-optimal slate, live supplies, Model A `10p` vs Model B `8p` WLS LOO metrics, `1.0×` vs `<= 1.5×` rep comparison, prose guardrail `--prose-delta 0.08`, `B=2,000` bootstrap, and 3-seed paired confirmation) + Stage B.2 annealing & full-scale SFT/LR re-check outcomes.
- Stage B.3 3-seed full `3.0e18` variance, selective math-only RL outcome, and `count_error_types` failure + calculator-utilization decomposition by subset.
- Separate accounting of lineage `C_total` (`<= 98%` RL-active or `<= 99.5%` RL=0), exploration FLOPs outside lineage, exact integer `C_data`, realized RL domain tokens, and GPU wall-clock runtime.
- Sealed 158-item audit confirmation reported strictly separately from the 480-item dev panel and full `data/val` (`638` items), repo-self-contained `.txt.gz` allowlists, and D07 1×A100-80GB offline `scripts.evaluate --submission` qualification receipt.
