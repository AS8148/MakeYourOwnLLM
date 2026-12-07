# Experiment Plan (v8.1 Clean-Data Architecture Arena, Constrained RegMix & Final `3.0e18` Run)

This plan governs Step 5 execution from our Pass-11 approved **v8.1 (`HYBRID_0FLOP_PLUS_5LANE`)** cleaned corpus through architecture selection, post-architecture constrained mixture optimization, optional iso-share end-of-PT annealing, final `3.0e18` training, error analysis, and submission freeze.

The execution sequence runs in four strict stages:

1. **Stage A — Clean-Data Architecture Arena on the v8.1 Anchor:** Compare the shortlisted architectures (`C0–C11`, defined in [architecture-candidates.md](architecture-candidates.md#candidate-shortlist)) on the v8.1 anchor mixture (`30/26/12/32`) with `--lossless-packing`, balanced `192u` v8.1 SFT (or matched scaled arena SFT), and both fixed RL domains. Match paid positions for mechanism tests and equal FLOPs for compute allocation; score on the frozen 480-item development panel while keeping the 158-item audit panel sealed.
2. **Stage B.1 — Post-Architecture Compact Constrained 4-Source RegMix (Zero `data/val` Usage):** On the Stage A winning architecture, optimize the 4-source pretraining mixture around the `30/26/12/32` anchor using `scripts/fit_mixture_regression.py` and zero-leakage holdout `dev_loss` + `fineweb_val_bpb` (`scripts/evaluate_dev_loss.py`) + holdout greedy `dev_suite` (`scripts/build_dev_suite.py`). Zero `data/val` items are touched in Stage B.1.
3. **Stage B.2 — Optional Iso-Share End-of-PT Annealing Check:** Test late-stage math/code curriculum annealing (`base_train --final-mixture ... --final-mixture-start ...`) against the Stage B.1 constant mixture at identical total source token shares $\bar{w} = (1-\alpha)w^{(1)} + \alpha w^{(2)}$.
4. **Stage B.3 — Final `3.0e18` Run (`97.99% <= 98%` Budget), Error Analysis & Freeze:** Train the winning configuration from scratch within the `<= 98%` lineage budget (`7,146` PT + `192` SFT + `20M` RL on C0), run `scripts/save_answer_texts.py` + `scripts/count_error_types.py` error decomposition, perform the one-shot 158-item audit confirmation, score full `data/val`, and package under [D07](diagnostic-toolbox.md#d07-packaging-and-reporting).

For the diagnostic checks referenced below, see D01–D07 in the [diagnostic toolbox](diagnostic-toolbox.md).

---

## 1. Freeze What Is Not Being Studied & Native v8.1 Launch Path

### 1.1 Course-Fixed Constraints & Pass-11 v8.1 Data Baseline

Train from scratch on permitted catalog inputs. Keep the catalog, fixed 32K BPE tokenizer (trained on the unchanged 4-shard FineWeb tokenizer pool), token-byte map, official inference/evaluation (`scripts/evaluate.py`, `solvers/default.py`, `tasks/eval_suite.py`), optimizer implementations, and fixed RL pipeline (`scripts/chat_rl.py`, `nanochat/rl.py`) unchanged under the [course handout](../project_description_BuildYourOwnLLM.pdf) and [starter README, §8](../README.md#8-rules-on-data-models-and-evaluation). Plan strictly within the `3.0e18` lineage FLOP cap (`<= 98%` target planned spend so RL debit variance never threatens the cap); the 5% tolerance does not expand the budget. The packaged single-model submission must complete fixed greedy evaluation offline on a single A100-80GB in under two hours.

Our Pass-11 **v8.1** data baseline replaces the historical legacy `focused.json` (4-shard PT) and `V9` (`127u` SFT) pipelines:

- **Pretraining pools (`configs/data/final_pt.json`):** 15-shard `fineweb_pt15` (`~11.12B` raw BPE), 64-shard `final_finemath_complement` (`9.11B` clean BPE; optional Lane-4 Qwen pre-packed), 64-shard `final_finemath_checked` (`0.89B` clean BPE; optional Lane-3 Qwen pre-packed), and 10-shard `final_codeparrot_clean` (`1.78B` clean BPE). All pools use `--lossless-packing --data-seed <seed>` so zero document tails are cropped and delivered targets match mixture weights exactly.
- **Anchor PT mixture (`configs/mixtures/final_pt.json`):** `30% fineweb_pt15 / 26% final_finemath_complement / 12% final_finemath_checked / 32% final_codeparrot_clean` (`w_0 = (0.30, 0.26, 0.12, 0.32)`).
- **Balanced `192u` v8.1 SFT (`configs/data/final_sft.json`):** `192` updates × `128` sequences × `1,024` context (`25,165,824` padded tokens) compiled into a SHA-256-pinned `--sft-roster` of `111,929` occurrences (`final_gsm8k` ×8, `final_metamath_qwen`/`final_metamath_arith`, `final_tinygsm_qwen`/`final_tinygsm_clean`, `final_mbpp` ×8, `final_smoltalk_py_qwen`/`final_smoltalk_py_clean`, `final_magicoder_py_qwen`/`final_magicoder_py_clean`), delivering dead-on `49.69%` NL Math / `50.31%` Code (`25.66%` `python_math`, `24.65%` `mbpp_easy`) with zero clipped rows and zero rank-starvation rows across 8 ranks.
- **Control (`C0`):** Unchanged `d12` graph (`12 × 768`, 6:6 heads, ReLU² 3072, context `1,024`) trained on the v8.1 `30/26/12/32` anchor with `--lossless-packing`, `192u` v8.1 SFT, and fixed RL.

Report the checkpoint's lineage FLOPs (`C_pretrain + C_SFT + C_RL`), all executed exploration FLOPs, declared `C_data` (from the Qwen pre-packing receipts, separate from lineage budget), and occupied GPU wall-time separately.

### 1.2 Native v8.1 Launch Path (Why We Do Not Use Legacy `scripts/experiment.py`)

> **Important Operational Rule:** All v8.1 runs (Stages A, B.1, B.2, and B.3) MUST launch through the **native CLI training and evaluation scripts**, NOT through `scripts/experiment.py`. `scripts/experiment.py` hardcodes legacy `configs/data/focused.lock.json` and `--train-view`, which `scripts/base_train.py` explicitly forbids whenever `--lossless-packing` or `--data-seed` is active.

Standard native v8.1 four-stage launch sequence:

```bash
# 1. Pretraining (lossless packing + deterministic data seed + optional end-of-PT annealing)
torchrun --standalone --nproc_per_node="${NPROC}" -m scripts.base_train \
  --mixture configs/mixtures/final_pt.json \
  --lossless-packing --data-seed "${DATA_SEED}" --seed "${SEED}" \
  --num-iterations "${PT_STEPS}" --batch-size 512 --device-batch-size "${PT_MBS}" \
  --max-seq-len 1024 \
  --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02 --scalar-lr 0.5 \
  --warmup-steps 40 --warmdown-ratio 0.65 --final-lr-frac 0.05 \
  --model-tag "${PT_TAG}"
# (For Stage B.2 annealing, append: --final-mixture "${PHASE2_MIX}" --final-mixture-start "${SWITCH_FRAC}")

# 2. Balanced v8.1 SFT (exact SHA-256-pinned roster, warm optimizer load, inline release scoring disabled)
torchrun --standalone --nproc_per_node="${NPROC}" -m scripts.chat_sft \
  --source base --model-tag "${PT_TAG}" --model-step "${PT_STEPS}" --output-tag "${SFT_TAG}" \
  --sft-roster "${SFT_ROSTER_JSON}" --sft-roster-sha256 "${SFT_ROSTER_SHA256}" \
  --num-iterations 192 --require-exact-steps --batch-size 128 --device-batch-size "${SFT_MBS}" \
  --max-seq-len 1024 --load-optimizer 1 --require-optimizer-state \
  --embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02 \
  --init-lr-frac 0.8 --warmup-ratio 0.0 --warmdown-ratio 0.5 --final-lr-frac 0.0 \
  --val-every -1

# 3. Fixed Course RL (unchanged scripts/chat_rl.py & nanochat/rl.py; NPROC must divide 16)
torchrun --standalone --nproc_per_node="${RL_NPROC}" -m scripts.chat_rl \
  --source sft --model-tag "${SFT_TAG}" --model-step 192 --output-tag "${RL_TAG}" \
  --math-tokens 10000000 --code-tokens 10000000

# 4. Official Evaluation (480-item dev panel during selection; full data/val ONLY after freeze)
python -m scripts.evaluate --model "rl:${RL_TAG}" --suite "${EVAL_SUITE}" \
  --batch-size 256 --output "${OUT_DIR}/eval.json" --save-outputs "${OUT_DIR}/outputs.jsonl"
```

---

## 2. Compute Pricing & `97.99%` (`<= 98%`) Production Budget Plan

### 2.1 `d12` (`C0`) Production Budget Plan (`97.99% <= 98%` of `B = 3.0e18`)

For `C0` (`d12`: `N = 110,100,936` executed matmul params, `F = 773,851,824` FLOPs/token at context `1,024`), we reserve `>= 2.0%` strict margin beneath `B = 3.0e18` to absorb worst-case fixed-RL rollout debit variance and ledger reconciliation without ever risking an over-budget checkpoint:

| Stage | Schedule / Config | Charged Tokens | FLOPs | % of `B` | Notes |
| :--- | :--- | ---: | ---: | ---: | :--- |
| **Pretraining (`base_train`)** | `7,146` steps × `512` × `1,024` (`--lossless-packing`) | `3,746,562,048` (`34.03` tok/param) | `2.8993e18` | **96.64%** | Default `T_PT = 3,746,562,048` for RegMix `1.25x` zero-wrap supply ceilings. |
| **SFT (`chat_sft`)** | `192` updates × `128` × `1,024` (balanced v8.1 `--sft-roster`) | `25,165,824` | `1.9475e16` | **0.65%** | Dead-on `49.69%` Math / `50.31%` Code; `0` clipped / `0` zero-target rows. |
| **RL (`chat_rl`, fixed)** | `10M` math + `10M` code RL tokens (`1.35F` prior) | `20,000,000` | `2.0894e16` | **0.70%** | Verifiable-reward GRPO on fixed GSM8K + TinyGSM + MBPP pools. |
| **Planned Total (`C_total`)** | **`97.99% <= 98%` Cap Plan** | — | **`2.9397e18`** | **97.99%** | **`6.035e16` FLOPs (`2.01%`) safety headroom** below `3.0e18`. |

If Stage A promotes a non-C0 architecture with different `F` FLOPs/token, recompute `PT_STEPS = floor((0.98 * 3.0e18 - C_SFT(F) - C_RL_bound(F)) / (524,288 * F))` and pass the updated `--pt-tokens (PT_STEPS * 524,288)` into `scripts/fit_mixture_regression.py fit` so the `1.25x` zero-wrap supply ceilings adjust automatically!

### 2.2 Target-Scale Architecture Reference Prices (`C0–C11`)

Read charges from `GPT.estimate_flops`, `num_matmul_params`, `estimate_prefill_flops`, and `estimate_decode_flops` ([`nanochat/gpt.py`](../nanochat/gpt.py)), and verify each selected graph with [`scripts/check_flops.py`](../scripts/check_flops.py) under [D01](diagnostic-toolbox.md#d01-compute-and-architecture-parity). For a PT cap `C`, buy `floor(C / (524,288 × F))` whole updates at context `1,024`:

| ID | Depth × width; Q:KV heads; FFN | `F` / target | `2.5e17` | `5.0e17` | `1.10e18` | `1.80e18` | `2.70e18` |
|---|---|---:|---:|---:|---:|---:|---:|
| [C0](architecture-candidates.md#c0) | 12 × 768; 6:6; ReLU² 3072 | 773,851,824 | 616 / 0.323B | 1,232 / 0.646B | 2,711 / 1.421B | 4,436 / 2.326B | 6,654 / 3.489B |
| [C1](architecture-candidates.md#c1) | 16 × 640; 5:5; ReLU² 2560 | 723,520,464 | 659 / 0.346B | 1,318 / 0.691B | 2,899 / 1.520B | 4,745 / 2.488B | 7,117 / 3.731B |
| [C2](architecture-candidates.md#c2) | 8 × 896; 7:7; ReLU² 3584 | 726,665,328 | 656 / 0.344B | 1,312 / 0.688B | 2,887 / 1.514B | 4,724 / 2.477B | 7,086 / 3.715B |
| [C3](architecture-candidates.md#c3) | 12 × 768; 6:2; ReLU² 3072 | 717,226,992 | 664 / 0.348B | 1,329 / 0.697B | 2,925 / 1.534B | 4,786 / 2.509B | 7,180 / 3.764B |
| [C4](architecture-candidates.md#c4) | 12 × 768; 6:6; SwiGLU 2048 | 773,851,824 | 616 / 0.323B | 1,232 / 0.646B | 2,711 / 1.421B | 4,436 / 2.326B | 6,654 / 3.489B |
| [C5](architecture-candidates.md#c5), cond. | 12 visits × 768; 6:6; 2+(4 tied×2)+2, ReLU² 3072 | 773,851,824 | 616 / 0.323B | 1,232 / 0.646B | 2,711 / 1.421B | 4,436 / 2.326B | 6,654 / 3.489B |
| [C6](architecture-candidates.md#c6), cond. | 12 × 768; 6:6; ReLU² 3072; one depth-read gate | 773,856,432 | 616 / 0.323B | 1,232 / 0.646B | 2,711 / 1.421B | 4,436 / 2.326B | 6,654 / 3.489B |
| [C7](architecture-candidates.md#c7), cond. | 12 × 768; 6:2; SwiGLU 2048 | 717,226,992 | 664 / 0.348B | 1,329 / 0.697B | 2,925 / 1.534B | 4,786 / 2.509B | 7,180 / 3.764B |
| [C8](architecture-candidates.md#c8) | 10 × 640; 5:5; ReLU² 2560 | 499,386,264 | — | — | 4,201 / 2.203B | — | — |
| [C9](architecture-candidates.md#c9), cond. | 12 visits × 768; 6:6; 6 proj sets × 2, ReLU² 3072 | 773,851,824 | 616 / 0.323B | 1,232 / 0.646B | 2,711 / 1.421B | 4,436 / 2.326B | 6,654 / 3.489B |
| [C10](architecture-candidates.md#c10), FA3 | 12 × 768; 6:6; ReLU² 3072; SSSL (`W_l=257`) | 710,233,776 | 671 / 0.352B | 1,342 / 0.704B | 2,954 / 1.549B | 4,833 / 2.534B | 7,250 / 3.801B |
| [C11](architecture-candidates.md#c11) | 12 × 768; 6:6; ReLU² 3072; 3 Laplacian heads/layer | 773,851,824 | 616 / 0.323B | 1,232 / 0.646B | 2,711 / 1.421B | 4,436 / 2.326B | 6,654 / 3.489B |

### 2.3 Common Optimization Recipe & Starter Defaults Scope

- **Pretraining optimizer policy:** `--embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02 --scalar-lr 0.5 --warmup-steps 40 --warmdown-ratio 0.65 --final-lr-frac 0.05`. Keep Muon (matrix) + AdamW (embeddings/head/scalars) from [`GPT.setup_optimizer`](../nanochat/gpt.py). Hold effective **initial Muon weight decay** at C0's `0.28` across architectures via `--weight-decay = 0.28 × (S_model / S_ref) / sqrt(B_tokens / 524,288)` (`S = transformer_matrices + lm_head`): `0.511538` for C1, `0.089866` for C2, `0.28 × 81,789,360 / 110,100,912` for C5, `0.28 × 67,633,584 / 110,100,912` for C9, and `0.178334` for C8. For shorter mini-arena runs (`< 800` PT steps), set `--muon-momentum-warmup-steps 40` (aligned with LR warmup) so the momentum ramp finishes before cooldown.
- **SFT optimizer policy:** Warm-start from each arm's own terminal PT optimizer state (`--load-optimizer 1 --require-optimizer-state`) with `--embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02 --init-lr-frac 0.8 --warmup-ratio 0.0 --warmdown-ratio 0.5 --final-lr-frac 0.0`. Keep `--val-every -1` during training so `data/val` is never leaked during SFT.
- **Starter defaults (`gpt.py`):** Retain RoPE (`100,000`), Q/K RMSNorm + `1.2` per-side scale, zero attention/MLP output init, and final-logit softcap `15` unless a targeted mechanism diagnostic justifies an isolated paired ablation (change one mechanism at a time on matched seed, data stream, and steps).

---

## 3. Stage A — Clean-Data Architecture Arena on the v8.1 Anchor

### 3.1 Arena Protocol

1. **Common v8.1 Anchor Stream:** Every architecture candidate (`C0–C11`) trains on the exact same v8.1 `30/26/12/32` anchor (`configs/mixtures/final_pt.json`) with `--lossless-packing --data-seed 42 --seed 42` (plus paired replicates `137`, `271` for top contenders). Never mix best-fit cropping and lossless packing within a comparison.
2. **Qualify Before Launch (D01/D03):** Run `check_flops.py` and D01 strict reload / ordinary + ragged KV-cache parity on every candidate graph. C10 requires native BF16 CUDA FA3 qualification; if FA3 is unavailable for C10, mark C10 untested rather than mixing backends.
3. **Multi-Round Progression:**
   - **Round 1 (Compact Arena):** Evaluate `C0–C11` at scaled head width (`head_dim=64`, or `head_dim=32` only after calibrating against `C0`/`C9` to confirm non-floor math/code signal) with matched paid PT positions (and equal-FLOP cap comparison for `C8` and `C3`/`C10`), followed by matched balanced v8.1 SFT and both fixed RL domains (`1M` math + `1M` code tokens).
   - **Round 2 (Target-Scale Confirmation):** Promote the top 2–3 contenders plus `C0` control to target scale (`head_dim=128`, `2.5e17` -> `5.0e17` or `1.10e18` PT rung, `192u` v8.1 SFT, fixed RL). Confirm that pilot rankings transfer at target width/depth before locking the Stage A architecture winner.
4. **Selection & Promotion Rules (Sealed 480/158 `data/val` Split):**
   - Fingerprint `data/val` (`638` items: `200` arithmetic, `147` gsm8k_easy, `200` python_math, `91` mbpp_easy). Sort each subset by `SHA256('cs433-exp-v1-audit|' + family + '|' + subset + '|' + id)` and seal the first `floor(n/4)` items (`50/36/50/22 = 158` items) as the untouched **audit panel**. Use ONLY the remaining **480-item development panel** during Stage A selection.
   - Rank eligible candidates by official [`aggregate_scores`](../tasks/eval_suite.py) macro (equal `25%` weight per subset) with 95% paired stratified item bootstrap intervals (`10,000` draws, seed `8128`). Require a replicated, feasible gain on the 480-item dev panel (and verified A100 evaluation memory/latency headroom) to dethrone `C0`.

---

## 4. Stage B.1 — Post-Architecture Compact Constrained 4-Source RegMix (Zero `data/val` Usage)

Once Stage A locks the winning architecture, optimize the 4-source pretraining mixture around the v8.1 anchor `w_0 = (0.30, 0.26, 0.12, 0.32)` **strictly without touching `data/val`** (neither the 480 dev items nor the 158 audit items).

### 4.1 Zero-Leakage Holdout Materialization & Scoring

1. **Export clean holdout slices (`scripts/evaluate_dev_loss.py`):**
   ```bash
   python -m scripts.evaluate_dev_loss \
     --export-holdout "${HOLDOUT_DIR}" --suite data/val \
     --verify-train-jsonl "${NANOCHAT_BASE_DIR}/data/sft/final_gsm8k/train.jsonl" \
                          "${NANOCHAT_BASE_DIR}/data/sft/final_mbpp/train.jsonl"
   ```
   This extracts strictly `sft_partition == "holdout"` rows (guaranteed disjoint from all train aliases by `doc_key`, `problem_identity`, and `problem_family`), decontaminated against `data/val` (`NGRAM=13`, `NGRAM_SHORT=8`), filtered with exact domain quality predicates (`gsm8k_reason`, `mbpp_reason`, clean TinyGSM predicate, and `_python_synth_quality_ok`).
2. **Build zero-leakage greedy dev suite (`scripts/build_dev_suite.py`):**
   ```bash
   python -m scripts.build_dev_suite --holdout-dir "${HOLDOUT_DIR}" --out "${DEV_SUITE_DIR}"
   ```
   Produces `scripts.evaluate`-compatible `math_dev.jsonl` (`gsm8k_dev_short`, `gsm8k_dev_long`) and `code_dev.jsonl` (`python_math_dev` + raw holdout `mbpp_dev` with all hidden `test_list`, `test_setup_code`, and AST `entry_point` intact).
3. **Score every RegMix run (`scripts/evaluate_dev_loss.py`):**
   Evaluates each SFT checkpoint via batch-size-invariant single-conversation right-padded masked BPB:
   $$\text{dev\_loss} = 0.50 \cdot \text{BPB}_{\text{gsm8k}} + 0.25 \cdot \text{BPB}_{\text{tinygsm}} + 0.25 \cdot \left(0.50 \cdot \text{BPB}_{\text{mbpp}} + 0.50 \cdot \text{BPB}_{\text{python\_synth}}\right)$$
   and evaluates the paired PT checkpoint via deterministic sequential lossless prose BPB (`fineweb_val_bpb` on `fineweb_pt15/val`).

### 4.2 Compact 16-Point Fedorov D-Optimal Design & Dual WLS-Ridge Surrogate

1. **Generate the 16-point D-optimal slate (`M00–M15`):**
   ```bash
   python -m scripts.fit_mixture_regression generate-design \
     --num-points 16 --anchor-seeds 3 --output regmix/slate.json
   ```
   - `M00 = w_0 = (0.30, 0.26, 0.12, 0.32)` is pinned with **`n_0 = 3` seeds** (measuring seed noise $\hat{\sigma}_{\text{seed}}$ directly); `M01–M15` have `n_i = 1` seed each (`18` compact runs total at proxy scale, e.g. `1,000–1,200` PT steps + scaled v8.1 SFT on the Stage A winner).
   - Exploration polytope $\mathcal{P}_{\text{explore}}$ preserves the hard `fineweb_pt15 >= 0.20` prose floor.
2. **Fit dual centered-scaled WLS-Ridge surrogate & optimize over production polytope:**
   ```bash
   python -m scripts.fit_mixture_regression fit \
     --input regmix/runs/ --pt-tokens 3746562048 \
     --supply-bpe regmix/supply_bpe.json \
     --output-mixture regmix/predicted_opt.json \
     --output-report regmix/fit_report.json
   ```
   - Competes **Model A** (`10p` centered-scaled 4-source quadratic over $(z_{\text{comp}}, z_{\text{chk}}, z_{\text{cp}})$ with curvature-only ridge $P_{10} = \operatorname{diag}(0,0,0,0,1,1,1,1,1,1)$) against **Model B** (`8p` centered-scaled 3-macro + checked-ratio $r = w_{\text{chk}} / (w_{\text{comp}} + w_{\text{chk}})$ with $P_8 = \operatorname{diag}(0,0,0,0,1,1,1,1)$).
   - Fits heteroskedastic WLS with precision weights $W = \operatorname{diag}(n_i)$ and exact closed-form hat matrix $H(\lambda) = X(X^\top W X + \lambda P)^{-1} X^\top W$, auto-selecting `(model, lambda)` over $\lambda \in \{0, 10^{-3}, 10^{-2}, 0.05, 0.1, 0.3, 1.0\}$ by lowest WLS LOO RMSE.
   - **Surrogate Gate:** Require `LOO R^2 >= 0.50` AND `LOO Spearman rho >= 0.65` to trust the surrogate optimum; otherwise retain the `30/26/12/32` anchor (or best measured safe candidate).
   - **Production Polytope & Prose Guardrail:** Automatically caps each source at $w_{\max,\text{prod}}[i] = S_i / (1.25 \cdot T_{\text{PT}})$ (strict `1.25x` zero-wrap headroom), enforces hard `fineweb_pt15 >= 0.20`, and fits companion prose surface $\hat{g}_{\text{fw}}(w)$ constraining $\hat{g}_{\text{fw}}(w) \le \hat{g}_{\text{fw}}(w_0) + 0.03$.
   - **Heteroskedastic Parametric Bootstrap (`B = 2,000`):** Samples $\varepsilon_i^{(b)} \sim \mathcal{N}(0, \hat{\sigma}^2 / n_i)$ with $\hat{\sigma} = \max(\hat{\sigma}_{\text{resid,WLS}}, \hat{\sigma}_{\text{seed}})$ to report $P_{\text{boot}}(\hat{f}(\hat{w}^*) < \hat{f}(w_0))$ and 95% weight CIs.
3. **Paired 3-Seed Confirmation Gate:**
   Run `w_opt` vs `w_0` on **3 paired seeds** (`42, 137, 271`) at confirmation scale and score both zero-leakage `dev_loss` + `fineweb_val_bpb` + greedy `dev_suite`:
   ```bash
   python -m scripts.fit_mixture_regression confirm --input regmix/confirm_pairs.json --output regmix/confirm_report.json
   ```
   **Promote `w_opt` over the `30/26/12/32` anchor ONLY IF ALL gates pass:**
   - `3/3` paired seed wins ($\Delta_s = L_{\text{anchor}, s} - L_{\text{cand}, s} > 0$ on every seed);
   - $\bar{\Delta} \ge \max(0.005,\; 2.0 \cdot \text{SE}_{\text{paired}})$;
   - Prose guardrail: mean `fineweb_val_bpb` regression $\le +0.03$;
   - Dev-suite guardrail: no regression on zero-leakage greedy `dev_suite`.

---

## 5. Stage B.2 — Optional Iso-Share End-of-PT Annealing Check

If exploration budget permits after Stage B.1 confirms the target overall mixture $\bar{w}$, test whether shifting a late fraction $\alpha \in [0.10, 0.20]$ of PT updates toward higher math/code concentration (`final_finemath_checked` + `final_codeparrot_clean`) improves post-SFT performance **without changing total delivered token counts** per source:

1. **Compute exact iso-share Phase-1 / Phase-2 mixtures:**
   ```bash
   python -m scripts.fit_mixture_regression anneal-mixtures \
     --target-mixture regmix/confirmed_target.json \
     --phase2-mixture regmix/anneal_phase2.json \
     --phase2-frac 0.15 \
     --output-phase1 regmix/anneal_phase1.json \
     --output-phase2 regmix/anneal_phase2_resolved.json \
     --output-report regmix/anneal_report.json
   ```
   This solves $w^{(1)} = (\bar{w} - \alpha w^{(2)}) / (1 - \alpha)$ and proves exact zero-error iso-share reconstruction $(1 - \alpha) w^{(1)} + \alpha w^{(2)} = \bar{w}$.
2. **Paired Iso-Share Training Run:**
   Launch `scripts/base_train.py --lossless-packing --data-seed <seed> --mixture regmix/anneal_phase1.json --final-mixture regmix/anneal_phase2_resolved.json --final-mixture-start 0.85` against the constant-$\bar{w}$ control on matched seeds, followed by identical v8.1 SFT.
3. **Promotion Criterion:** Adopt annealing for Stage B.3 only if it passes the same paired `confirm` gate (`scripts/fit_mixture_regression.py confirm`) on zero-leakage `dev_loss`, `fineweb_val_bpb`, and greedy `dev_suite`. Otherwise keep the simpler constant mixture $\bar{w}$.

---

## 6. Stage B.3 — Final `3.0e18` Run, Error Analysis & Release Freeze

### 6.1 Final Scratch Run (`<= 98%` Lineage Cap) & Fixed RL Verification

1. **Pre-RL Accounting Bound:** Before launching final RL, compute exact prompt length extrema (`p_min`, `p_max`) across the fixed RL pools and verify the deterministic worst-case RL FLOP bound fits comfortably inside the `>= 2.0%` remaining cap below `3.0e18`. Predeclare the terminal `192u` SFT checkpoint as the strict in-cap fallback.
2. **Full Scratch Training:** Execute the native v8.1 4-stage pipeline from scratch on the Stage A winning architecture, Stage B.1/B.2 confirmed PT mixture/annealing (`7,146` PT steps on C0, or architecture-scaled `<= 98%` equivalent), balanced `192u` v8.1 SFT (`--sft-roster`), and fixed `10M+10M` RL (`scripts/chat_rl.py`).
3. **Checkpoint Selection:** Compare the terminal SFT checkpoint vs terminal RL child on the frozen **480-item development panel** (`scripts/evaluate.py --batch-size 256`). Keep RL only if it improves (or matches within policy) the official macro on the 480-item dev panel while remaining strictly under `3.0e18`.

### 6.2 Post-Eval Error Analysis (`save_answer_texts` & `count_error_types`)

Before final freeze (on development outputs) and after full `data/val` scoring (for the report), decompose every math and code failure mode without manually inspecting or leaking problem texts:

```bash
# 1. Capture exact greedy decoded generation texts matching scripts.evaluate batching
python -m scripts.save_answer_texts \
  --model "${FINAL_MODEL}" --suite "${EVAL_SUITE}" --batch-size 256 \
  --output "${RESULTS_DIR}/final_texts.jsonl"

# 2. Classify every answer into mutually exclusive error buckets (sums to 100% per subset)
python -m scripts.count_error_types "${RESULTS_DIR}/final_outputs.jsonl" \
  --suite "${EVAL_SUITE}" --output "${RESULTS_DIR}/error_types.csv"
```

- **Math error taxonomy (with `*texts.jsonl`):** `over_allowance`, `correct`, `text_differs`, `no_number`, `code_block`, `number_not_final`, `no_calculator_call`, `invalid_expression`, `wrong_computation`, plus per-subset calculator usage rate and calls/answer.
- **Code error taxonomy (stdlib `ast.parse`):** `over_allowance`, `correct`, `no_code`, `syntax_error`, `missing_function`, `fails_tests`.

### 6.3 Sealed Audit Confirmation, Packaging & Release Freeze (D07)

Follow [D07](diagnostic-toolbox.md#d07-packaging-and-reporting) and course §§4/5.3.7:

1. **Freeze Receipt:** Lock the winning checkpoint ID, metadata SHA-256, `data_card.json` (with exact integer 5-lane or 4-lane-no-L4 `C_data` parity), and exact training CLI flags **before** opening the 158-item audit panel.
2. **One-Shot Sealed Audit & Full Released Scoring:** Run the unchanged `scripts/evaluate.py` (`--batch-size 256`, single BF16 CUDA GPU) once on the sealed 158-item audit panel (reporting it separately as an unbiased confirmation check; never re-selecting after opening) and once on full `data/val` (`638` items).
3. **Submission Packaging & A100 Offline Qualification:** Package the single winning policy checkpoint via `scripts/make_submission.py` alongside the committed `runs/experiment.sh` and `data_card.json`. Verify clean scratch reproduction and confirm offline A100-80GB single-GPU evaluation completes well inside the 2-hour grading deadline with `C_total <= 3.0e18`.

### 6.4 Report Evidence Checklist

The [course rubric](../project_description_BuildYourOwnLLM.pdf) assigns 30 points to performance, 30 to methodology, 15 each to analysis and report quality, and 10 to reproducibility. Include in the final report:
- Exact Stage A architecture arena comparisons (`C0–C11`), pilot-to-target transfer evidence, and paired stratified bootstrap CIs on the 480-item dev panel.
- Stage B.1 zero-leakage RegMix diagnostics (16-point D-optimal slate, Model A `10p` vs Model B `8p` WLS LOO RMSE / $R^2$ / Spearman $\rho$, `1.25x` supply ceilings, prose guardrail, `B=2,000` bootstrap $P(\hat{f}(\hat{w}^*) < \hat{f}(w_0))$, and 3-seed paired confirmation table) + Stage B.2 iso-share annealing outcome (positive or negative).
- Stage B.3 `count_error_types` failure decomposition by subset (`arithmetic`, `gsm8k_easy`, `python_math`, `mbpp_easy`) and calculator-tool utilization.
- Separate accounting of lineage `C_total` (`<= 98%` planned, `<= 100%` realized), exploration FLOPs outside lineage, exact integer `C_data`, realized RL domain tokens, and GPU wall-clock runtime.
- Sealed 158-item audit confirmation reported strictly separately from the 480-item dev panel and full `data/val` (`638` items), plus D07 A100 offline qualification receipt.
