# Master Experiment Log (`main-arm`)

This document is the authoritative, ground-truth record of all data curation, pretraining, SFT, architecture-arena, and infrastructure work executed in `main-arm` for the CS433 Build Your Own LLM project. Every number below is taken directly from verified run artifacts on EPFL RCP (`/mnt/course-ee-559-project02/scratch/cs433-llm/main-arm`), local RCP snapshots, and `git log`.

---

## 1. Header & Conventions

### 1.1 Project Goal & Compute Budget
- **Goal:** Train a scratch LLM on permitted catalog sources under the fixed 32K BPE tokenizer (trained on the unchanged 4-shard FineWeb tokenizer pool) and unchanged official evaluation/RL pipeline (`scripts/evaluate.py`, `solvers/default.py`, `tasks/eval_suite.py`, `scripts/chat_rl.py`, `nanochat/rl.py`), maximizing official macro accuracy (equal `25%` weight across `math/arithmetic`, `math/gsm8k_easy`, `code/python_math`, and `code/mbpp_easy`).
- **Lineage Compute Cap:** `B = 3.0e18` FLOPs (`C_pretrain + C_SFT + C_RL`). Planning caps: **`<= 98.0%`** of `B` if selective RL is active (absorbs RL debit variance); **`<= 99.5%`** of `B` if `RL = 0` (exact deterministic ledger).
- **Offline Evaluation Qualification:** Single non-MIG `1× A100-80GB`, BF16 PyTorch SDPA, `batch_size=256`, `< 7,200s` (`< 2h`).
- **Four-Axis Accounting:** Track (1) checkpoint lineage FLOPs (`C_pretrain + C_SFT + C_RL`), (2) exploration FLOPs, (3) declared `C_data` from Qwen pre-packing receipts (separate from lineage FLOPs, **strictly zero double-counting**), and (4) occupied GPU wall-time.

### 1.2 Evaluation Policy & Data-Hygiene Guarantees
- **Active Development Metrics:**
  - **`dev480_overall`** (`$MAIN_ARM/base/dev_panel_480`, 480 items: `150` `math/arithmetic`, `111` `math/gsm8k_easy`, `150` `code/python_math`, `69` `code/mbpp_easy`) — primary selection metric, scored with BF16 SDPA `batch_size=256` and paired stratified item bootstrap (`10,000` draws, seed `8128`).
  - **`dev_suite_overall`** (`$MAIN_ARM/base/dev_suite`, 2,363 zero-leakage items, macro-averaged `25%` per subset: `226` `math/gsm8k_dev_long`, `120` `math/gsm8k_dev_short`, `17` `code/mbpp_dev`, `2,000` `code/python_math_dev`).
  - **`dev_loss`** (`$MAIN_ARM/base/dev_holdout`, 4,363 zero-leakage rows decontaminated against `data/val`; weighted `0.50` GSM8K / `0.25` TinyGSM / `0.125` MBPP / `0.125` Python-Synth).
  - **`pt_val_bpb`** (`fineweb_pt15` validation stream, 128 steps = `2,097,152` tokens; reported separately from train-mixture `val_bpb`).
- **Sealed Panels (100% Untouched):** The **158-item sealed audit panel** (`50` arithmetic, `36` gsm8k_easy, `50` python_math, `22` mbpp_easy, partitioned from `data/val` via `SHA256('cs433-exp-v1-audit|' + family + '|' + subset + '|' + id)`) and full **`data/val` (`638` items)** have **not been evaluated or inspected** by any candidate and remain strictly sealed until Stage C freeze.
- **Repository & Execution Environment:**
  - Repo branch: `main`, latest verified commit at log creation: `907e48e` (`Fix CLI incompatibilities, D02-D07 commands, and dropped safeguards in experiment plan`).
  - Plan reference: [docs/experiment-plan.md](experiment-plan.md).
  - Cluster workspace: `$MAIN_ARM = /mnt/course-ee-559-project02/scratch/cs433-llm/main-arm` on EPFL RCP. Execution topology: Stage 0 PT (`3` bases) ran sequentially on `1× NVIDIA H100 80GB HBM3` (`NPROC=1`, `device_batch_size=64`); Stage 0 SFT sweeps (`26` arms) ran on single-GPU RCP workers (`1× A100-SXM4-80GB`, `1× H100 80GB HBM3`, or `1× H200`, `NPROC=1`); Stage A R1 (`8` arms) ran across `4` parallel single-GPU workers (`1× NVIDIA H100 80GB HBM3` each, `NPROC=1`, `PT_MBS=32`, `SFT_MBS=32`).

---

## 2. Phase 1: Data Curation, Qwen4-35B-A3B-FP8 Scoring, & Pool Construction

### 2.1 5-Lane Baseline (`qwen4_v8p1`, `compiled_all/`)
- **Scoring Model Pin:** `Qwen/Qwen4-35B-A3B-FP8@aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c`, `active_params = 2,862,366,720` (`config_derived`; `2 * active_params * total_tokens` metered per call).
- **Check-Gate Verification (`5/5` Quality Check Suites Passed, `0` Quality Failures):** Every lane passed its `enable_thinking=True` quality check suite (`failures = []`), whereas `enable_thinking=False` failed multiple precision/recall gates on all 5 lanes. Lanes 1 and 2 initially failed pre-rescue quality gates and passed cleanly after rubric/gate/budget rescues (`df75439`, `0e19307`, `7e01030`). For Lane 4 (`finemath_complement`), the quality check suite passed with `0` failures (`capped_arm_passed=true`, `K=128`), while the pre-production conservative 70%-derated wall-time projection (`29.10h > 22.00h` cap; expected `20.07h`) initially flagged `decision="fallback_deterministic"` in `finemath_complement_pt_ab_gate.json` / `complement_pilot_decision.json`; Lane 4 production scoring (`1.60M` stratified draw) was then executed on Hopper and passed all post-production compilation guards in `compile_summary.json` (`check_passed=true, guards_passed=true, passed=true, guard_failures=[]`):

| Lane | Pool / Artifact | Thinking Budget | Final Gate Artifact | Quality Failures | Key Verified Pass-Gate Metrics (`enable_thinking=True`) |
|---|---|---:|---|---:|---|
| **Lane 1** | `tinygsm` (blind solve) | `768` | `rescue_l12/l1_v2/reports/tinygsm_ab_gate.json` | `0` | Planted TPR `100.0%` (`100/100`), natural wrong semantic TPR `99.0%` (`99/100`), natural correct FPR `0.0%` (`0/100`), GSM8K FPR `6.5%` (`6.0%` easy / `7.0%` hard, gap `0.01`), arith scale trap `100.0%` (`20/20`), unit-scale separation `90.0%` (`27/30`, conditional `100.0%`), convention forced answer `13.33%` (`2/15`) |
| **Lane 2** | `python_synth` (`smoltalk` + `magicoder`) | `1024` | `rescue_l12/reports/python_synth_ab_gate.json` | `0` | Planted TPR `91.0%` (`91/100`), natural unit-test fail TPR `90.32%` (`28/31`), gross functional bug TPR `92.31%` (`36/39`), clean pos FPR `8.0%` (`16/200`: SmolTalk `0.0%`, Magicoder `4.0%`, MBPP `14.0%`), length FPR gap `0.0957` |
| **Lane 3** | `finemath_checked` | `128` | `reports/finemath_checked_pt_ab_gate.json` | `0` | Planted TPR `95.31%` (`61/64`), natural neg TPR `97.14%` (`34/35`), clean pos FPR `1.33%` (`1/75`), length FPR gap `0.0312`, `finish_reason=stop` `100.0%` (`174/174`) |
| **Lane 4** | `finemath_complement` | `128` | `reports/finemath_complement_pt_ab_gate.json` *(quality passed; wall-cap proj. overridden post-pilot)* | `0` | Planted TPR `92.19%` (`59/64`), natural neg TPR `97.50%` (`39/40`), clean pos FPR `1.11%` (`1/90`), conceptual proof FPR `0.0%` (`0/30`), length FPR gap `0.0164`, `finish_reason=stop` `100.0%` (`194/194`) |
| **Lane 5** | `metamath` | `512` | `reports/metamath_ab_gate.json` | `0` | Planted TPR `100.0%` (`80/80`), natural neg TPR `100.0%` (`30/30`), clean pos FPR `1.11%` (`1/90`), AnsAug FPR `0.0%` (`0/45`), `finish_reason=stop` `100.0%` (`200/200`), unusable/abstain `0.0%` |

- **Compiled `compiled_all/` `C_data` Ledger (`compile_summary.json`, `exact_integer_parity = true`):**
  - **Declared PT `C_data`:** `13,734,629,044,323,778,560` FLOPs (`13.7346e18`; includes `pt_ab_preflight_flops = 1,999,351,704,453,120` and `lane4_pilot_flops = 6,901,280,656,588,800`).
  - **Declared Capped SFT `C_data`:** `462,373,100,807,946,240` FLOPs (`0.4624e18`; includes `sft_ab_preflight_flops = 2,710,151,782,563,840`).
  - **Declared `compiled_all/` Total `C_data`:** **`14,197,002,145,131,724,800` FLOPs (`14.1970e18`)**, matching `metered_active_flops = 14,197,002,145,131,724,800` to the exact integer.

| Lane / Compiled Pool | Type | Selected / Docs | Val Buffer | Total Allowlist Keys | Lane `data_flops` (Prod+Check) | Incremental A/B Preflight FLOPs | Declared `final_*.json` `data_flops` | Allowlist SHA-256 (prefix) |
|---|---|---:|---:|---:|---:|---:|---:|---|
| `final_finemath_checked` (L3) | PT | `139,283` | — | `139,283` | `2,703,070,699,479,367,680` | `902,172,192,276,480` (incl.) | `2,703,070,699,479,367,680` | `27189c306e6a` |
| `final_finemath_complement` (L4) | PT | `834,890` | — | `834,890` | `11,031,558,344,844,410,880` | `1,097,179,512,176,640` (incl.) + `6,901,280,656,588,800` pilot (incl.) | `11,031,558,344,844,410,880` | `efeebd3ccb45` |
| `final_tinygsm_qwen` (L1, capped) | SFT | `23,000` | `69` | `23,069` | `130,358,162,775,244,800` | `931,333,984,419,840` | `131,289,496,759,664,640` | `b203c71a3b1c` |
| `final_smoltalk_py_qwen` (L2, capped) | SFT | `11,850` | `35` | `11,885` | `137,817,964,684,482,969` | `822,831,508,606,156` | `138,640,796,193,089,125` | `ddbb476fb08f` |
| `final_magicoder_py_qwen` (L2, capped) | SFT | `3,650` | `10` | `3,660` | `43,521,462,531,941,991` | `259,841,529,033,524` | `43,781,304,060,975,515` | `128fa8692a12` |
| `final_metamath_qwen` (L5, capped, `parent_cov=0.98804`) | SFT | `13,391` | `40` | `13,431` | `147,965,359,033,712,640` | `696,144,760,504,320` | `148,661,503,794,216,960` | `0556f49edbb5` |
| `final_gsm8k` | SFT (0-FLOP, `val_frac=0.0`) | `7,122` | `1` | — | `0` | `0` | `0` | — |
| `final_mbpp` | SFT (0-FLOP, `val_frac=0.0`) | `365` | `1` | — | `0` | `0` | `0` | — |
| `final_tinygsm_clean` | SFT (0-FLOP, `val_frac=0.003`) | `609,550` | `500` | — | `0` | `0` | `0` | — |

*(Note: For PT lanes `finemath_checked` and `finemath_complement`, `compile_summary.json` already folds `ab_check_data_flops` and `pilot_data_flops` into each lane's `data_flops`, whereas for SFT lanes `final_sft.json` adds incremental `ab_check_data_flops` on top of `compile_summary.json`'s lane `data_flops`. Both sum identically to `14,197,002,145,131,724,800`.)*

### 2.2 Full-SFT Uncapped Scoring (`final_*_qwen_full`)
To avoid heavy epoch repetition from the capped `23K`/`13K` pools during `150M+` SFT runs, we scored 100% of all four synthetic SFT candidate pools with `Qwen4-35B-A3B-FP8` (`$MAIN_ARM/runs/qwen4_v8p1/full_sft/reports/full_sft_build_summary.json`, `final_sft_full.json`):

| Uncapped Full-SFT Pool | Scored Rows | Admitted Total | Train (`selected_count`) | Val Sentinel (`val_buffer_count`) | Rejected / Non-Admitted Breakdown | Declared `C_data` FLOPs (Exact Integer) | Allowlist SHA-256 (prefix) |
|---|---:|---:|---:|---:|---|---:|---|
| `final_tinygsm_qwen_full` | `610,051` | `412,295` | `411,795` | `500` | `197,756` non-corroborated (`105,144` abstain, `87,543` contradicted, `2,614` unbound convention, `2,390` unit-scale mismatch, `65` borderline); corroborated: `401,814` static + `10,481` sandbox | `1,317,370,964,931,379,200` | `768bca3a46e3` |
| `final_metamath_qwen_full` (`parent_cov=0.98877`, `6,782/6,859` parents) | `121,172` | `118,736` | `118,380` | `356` | `2,436` non-admitted (`2,425` reject: `1,137` AnsAug + `1,288` Rephrased; `11` abstain); admitted: `117,253` high + `1,483` medium | `444,441,306,438,696,960` | `ca5b9e2ef4b6` |
| `final_smoltalk_py_qwen_full` | `28,500` | `21,862` | `21,797` | `65` | `6,638` non-admitted (`6,633` reject: `5,855` spec_no, `4,541` logic_buggy, `279` rel_low [multi-label]; `5` abstain); admitted: `20,300` high + `1,562` medium | `138,640,796,193,089,125` | `6b04655f6d46` |
| `final_magicoder_py_qwen_full` | `9,000` | `6,630` | `6,611` | `19` | `2,370` non-admitted (`2,367` reject: `1,992` spec_no, `1,828` logic_buggy, `332` rel_low [multi-label]; `3` abstain); admitted: `4,955` high + `1,675` medium | `43,781,304,060,975,515` | `ff7bdbb9f0eb` |
| **Total `full_sft`** | **`768,723`** | **`559,523`** | **`558,583`** | **`940`** | **`209,200`** non-admitted (`27.21%` filtered out) | **`1,944,234,371,624,140,800`** (`1.9442e18`) | — |

*(Note: Prepared on-disk SFT manifests in `$MAIN_ARM/base/data/sft/*/manifest.json` match `full_sft_build_summary.json` row-for-row except `final_magicoder_py_qwen_full`, which has `6,610` train + `19` val on disk vs `6,611` + `19` allowlist keys due to `1` row filtered during SFT preparation.)*

> **Zero Double-Counting Prohibition (`C_data`):** The `full_sft` receipts **strictly encompass** the `compiled_all/` SFT lane receipts: `final_smoltalk_py_qwen_full` (`138,640,796,193,089,125`) and `final_magicoder_py_qwen_full` (`43,781,304,060,975,515`) reuse the exact same `37,500`-row Lane 2 production + A/B receipts (`182,422,100,254,064,640` FLOPs), and `final_tinygsm_qwen_full` / `final_metamath_qwen_full` include the exact same A/B preflight receipts (`931,333,984,419,840` and `696,144,760,504,320`), `check_true` receipts (`1,261,256,097,300,480` and `893,911,401,922,560`), and superset all capped Lane 1 / Lane 5 production rows. **NEVER sum `compiled_all/` SFT (`0.4624e18`) + `full_sft` (`1.9442e18`).** The exact deduplicated grand total across all executed Qwen PT + Full-SFT calls is:
> `13,734,629,044,323,778,560` (PT Lanes 3+4) `+` `1,944,234,371,624,140,800` (Full SFT Lanes 1+2+5) `=` **`15,678,863,415,947,919,360` FLOPs (`15.6789e18`)**.

### 2.3 Verified 4 Pretraining Pools (`supply_bpe_details.json`) & Live Anchor
All 4 PT pools were built and verified with exact BPE token counting (`exact_bpe = true`):

| PT Source | Exact BPE Tokens | Train Docs | Train Chars | Train Shards | `data_flops` | Build Fingerprint (SHA-256 prefix) | Live Anchor `w_0` |
|---|---:|---:|---:|---:|---:|---|---:|
| `fineweb_pt15` | `10,292,119,576` | `14,815,359` | `45,671,077,173` | `75` | `0` | `33b512c07b1a` | `32.0%` |
| `final_finemath_complement` (L4) | `1,336,780,002` | `833,587` | `3,823,819,593` | `5` | `11,031,558,344,844,410,880` | `8a42aa160e53` | `28.5%` |
| `final_finemath_checked` (L3) | `373,502,996` | `139,058` | `1,109,484,499` | `1` | `2,703,070,699,479,367,680` | `7adb5f9a2586` | `7.5%` |
| `final_codeparrot_clean` (0-FLOP) | `1,752,561,705` | `377,078` | `3,614,634,534` | `2` | `0` | `bd5a56b58125` | `32.0%` |
| **Total Verified PT Supply** | **`13,754,964,279`** | **`16,165,082`** | **`54,219,015,799`** | **`83`** | **`13,734,629,044,323,778,560`** | — | **`100.0%`** |

*(Reconciliation with §2.1 allowlist counts via `$MAIN_ARM/base/data/*/manifest.json`: `final_finemath_checked` `139,283` allowlist keys = `139,058` train + `218` val + `7` decontaminated; `final_finemath_complement` `834,890` allowlist keys = `833,587` train + `1,296` val + `7` decontaminated. `Train Shards` (`75 / 5 / 1 / 2`) are prepared output parquet shards built from `15 / 64 / 64 / 10` source catalog shards in `final_pt.json`.)*

### 2.4 Zero-Leakage Evaluation Suites & Sealed Audit Partition
- **`$MAIN_ARM/base/dev_holdout`** (`dev_loss`, decontaminated against `data/val`; train-disjoint check verified `7,487` train rows vs `4,363` external rows / `4,356` problems / `4,319` families):
  - `gsm8k.jsonl`: `346` rows (`weight=0.50`, sha256 `ec3c8a93b67f`), `tinygsm.jsonl`: `2,000` rows (`weight=0.25`, sha256 `88cdfb020496`), `mbpp.jsonl`: `17` rows (`weight=0.125`, sha256 `c09271aac2ee`), `python_synth.jsonl`: `2,000` rows (`weight=0.125`, sha256 `65c5042bc0a4`).
- **`$MAIN_ARM/base/dev_suite`** (`2,363` greedy items, zero `data/val` overlap): `math_dev.jsonl` (`226` `gsm8k_dev_long` + `120` `gsm8k_dev_short` = `346`), `code_dev.jsonl` (`17` `mbpp_dev` + `2,000` `python_math_dev` = `2,017`).
- **`$MAIN_ARM/base/dev_panel_480` vs Sealed 158-Audit** (`partition_rule = cs433-exp-v1-audit` on `638`-item `data/val`):
  - `math/arithmetic`: `150` dev / `50` sealed (`200` total)
  - `math/gsm8k_easy`: `111` dev / `36` sealed (`147` total)
  - `code/python_math`: `150` dev / `50` sealed (`200` total)
  - `code/mbpp_easy`: `69` dev / `22` sealed (`91` total)
  - **Totals:** `480` dev (`261` math + `219` code) | **`158` sealed audit (untouched)**.

---

## 3. Phase 2: Stage 0 — `C0` Calibration (`1.022e18` PT, 3 PT Bases & 26 SFT Arms)

### 3.1 Stage 0 Pretraining Bases (`C0` `d12`, `F = 773,851,824` FLOPs/tok, Seed 42, `bs=512`, `1× H100`, `NPROC=1`, `dbs=64`)

| PT Base Tag | PT Mixture (`FW/FM_comp/FM_chk/CP`) | Packing | Steps | PT Tokens | Exact PT FLOPs | `fineweb_val_bpb` (`pt_val_bpb`) | Train-Mix `val_bpb` | `smooth_train_loss` | PT Train Time |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `stage0_c0_anchor_lossless_s42` | `32 / 28.5 / 7.5 / 32` | `lossless` | `2,520` | `1,321,205,760` | `1.022417e18` (`1,022,417,487,255,306,240`) | **`1.1406`** (`1.140567`) | `0.9844` | `2.0591` | `2,536.22s` (`42.3m`) |
| `stage0_c0_anchor_bestfit_s42` | `32 / 28.5 / 7.5 / 32` | `bos_bestfit` | `2,520` | `1,321,205,760` | `1.022417e18` (`1,022,417,487,255,306,240`) | `1.2320` (`1.231957`) | `0.9398` | `2.4252` | `2,538.57s` (`42.3m`) |
| `stage0_c0_hifm_lossless_s42` | `20 / 44 / 12 / 24` | `lossless` | `2,520` | `1,321,205,760` | `1.022417e18` (`1,022,417,487,255,306,240`) | `1.1739` (`1.173853`) | `0.9276` | `1.8781` | `2,534.48s` (`42.2m`) |

### 3.2 Complete Stage 0 SFT Calibration Matrix (All 26 Arms, `bs=512`, `sft_sweep_summary.json`)
All 26 arms ran with `--batch-size 512` (`524,288` tok/step), `--data-seed 42`, `--embedding-lr 0.3 --unembedding-lr 0.008 --matrix-lr 0.02`, `--warmdown-ratio 0.5 --final-lr-frac 0.0` (verified in `cs433-main-stage0-sft.sh` and saved `meta_*.json`), sorted by `dev480_overall` descending. *(For 2-stage polish arms `s12`, `s15`, `s16`, the `Steps (Tok)` column shows Stage-2 steps `48` / `25.2M` tokens on top of their `286`-step / `149.9M`-token Stage-1 parent = `334` cumulative SFT steps / `175.1M` tokens.)*

**Mixture Legend:**
- **M-25-full:** `final_gsm8k:12,final_mbpp:12,final_tinygsm_qwen:1.5,final_smoltalk_py_qwen:1.5,final_magicoder_py_qwen:1.5,final_metamath_qwen:1.5`
- **M-25-nomm:** `final_gsm8k:14,final_mbpp:14,final_tinygsm_qwen:2,final_smoltalk_py_qwen:2,final_magicoder_py_qwen:2`
- **M-25-nocode:** `final_gsm8k:14,final_mbpp:14,final_tinygsm_qwen:2,final_metamath_qwen:2`
- **M-150-q23k:** `final_gsm8k:56,final_mbpp:56,final_tinygsm_qwen:8,final_smoltalk_py_qwen:8,final_magicoder_py_qwen:8,final_metamath_qwen:8`
- **M-250-q23k:** `final_gsm8k:96,final_mbpp:96,final_tinygsm_qwen:14,final_smoltalk_py_qwen:14,final_magicoder_py_qwen:14,final_metamath_qwen:14`
- **M-150-clean-mm:** `final_gsm8k:24,final_mbpp:24,final_tinygsm_clean:1,final_smoltalk_py_qwen:6,final_magicoder_py_qwen:6,final_metamath_qwen:6`
- **M-150-qfull-mm:** `final_gsm8k:24,final_mbpp:24,final_tinygsm_qwen_full:1,final_smoltalk_py_qwen:6,final_magicoder_py_qwen:6,final_metamath_qwen:6`
- **M-150-cal-clean:** `final_gsm8k:6,final_mbpp:6,final_tinygsm_clean:1,final_smoltalk_py_qwen_full:4,final_magicoder_py_qwen_full:6`
- **M-150-cal-qfull:** `final_gsm8k:6,final_mbpp:6,final_tinygsm_qwen_full:1.55,final_smoltalk_py_qwen_full:4,final_magicoder_py_qwen_full:6`
- **M-75-cal-qfull:** `final_gsm8k:12,final_mbpp:12,final_tinygsm_qwen_full:0.65,final_smoltalk_py_qwen_full:2.5,final_magicoder_py_qwen_full:3.2`
- **M-polish-nomm:** `final_gsm8k:10,final_mbpp:10,final_tinygsm_qwen:1.5,final_smoltalk_py_qwen_full:1.5,final_magicoder_py_qwen_full:1.5`

| # | Arm ID | PT Base | Src (Parent) | Mix | Steps (Tok) | LR / `lo` / `wu` | `dev480` | `arith` | `gsm8k` | `py_math` | `mbpp` | `dev_suite` | `dev_loss` | Arith Calc% | GSM8K Calc% |
|---:|---|---|---|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `s15_2stage_cal_polish_clean` | `anchor_bestfit` | `sft` (`s13`) | `M-polish-nomm` | `48` (`25.2M`) | `0.2 / 0 / 0.05` | **27.76%** | 30.00% | 16.22% | 54.67% | 10.14% | 16.66% | 0.5629 | 59.33% | 99.10% |
| 2 | `s03_25m_lr02_warm` | `anchor_bestfit` | `base` | `M-25-full` | `48` (`25.2M`) | `0.2 / 1 / 0.00` | **24.33%** | 60.67% | 7.21% | 28.00% | 1.45% | 9.31% | 0.3618 | 85.33% | 68.47% |
| 3 | `s12_2stage_qwen_polish` | `anchor_lossless` | `sft` (`s10`) | `M-25-full` | `48` (`25.2M`) | `0.1 / 0 / 0.05` | **24.27%** | 22.67% | 13.51% | 58.00% | 2.90% | 15.74% | 0.5997 | 32.00% | 36.94% |
| 4 | `s10_150m_lr02_tinygsm_clean` | `anchor_lossless` | `base` | `M-150-clean-mm` | `286` (`149.9M`) | `0.2 / 1 / 0.00` | **22.74%** | 20.67% | 13.51% | 55.33% | 1.45% | 18.15% | 0.5650 | 30.00% | 27.93% |
| 5 | `s13_150m_cal_clean_nomm` | `anchor_lossless` | `base` | `M-150-cal-clean` | `286` (`149.9M`) | `0.2 / 0 / 0.05` | **22.24%** | 12.67% | 10.81% | 55.33% | 10.14% | 16.27% | 0.3745 | 32.00% | 97.30% |
| 6 | `s07_25m_lr02_no_code_synth` | `anchor_lossless` | `base` | `M-25-nocode` | `48` (`25.2M`) | `0.2 / 1 / 0.00` | **21.69%** | 50.67% | 8.11% | 28.00% | 0.00% | 6.36% | 0.4313 | 66.00% | 76.58% |
| 7 | `s15_2stage_cal_polish_clean` | `anchor_lossless` | `sft` (`s13`) | `M-polish-nomm` | `48` (`25.2M`) | `0.2 / 0 / 0.05` | **21.68%** | 14.00% | 9.91% | 52.67% | 10.14% | 15.68% | 0.5451 | 40.67% | 97.30% |
| 8 | `s12_2stage_qwen_polish` | `anchor_bestfit` | `sft` (`s10`) | `M-25-full` | `48` (`25.2M`) | `0.1 / 0 / 0.05` | **21.62%** | 11.33% | 18.02% | 51.33% | 5.80% | 16.73% | 0.6106 | 25.33% | 30.63% |
| 9 | `s17_75m_cal_single_nomm` | `anchor_bestfit` | `base` | `M-75-cal-qfull` | `143` (`75.0M`) | `0.25 / 0 / 0.05` | **21.46%** | 18.00% | 9.91% | 50.67% | 7.25% | 13.13% | 0.5136 | 78.00% | 98.20% |
| 10 | `s16_2stage_cal_polish_qwenfull` | `anchor_lossless` | `sft` (`s14`) | `M-polish-nomm` | `48` (`25.2M`) | `0.2 / 0 / 0.05` | **21.43%** | 15.33% | 9.01% | 52.67% | 8.70% | 14.70% | 0.5514 | 36.67% | 98.20% |
| 11 | `s14_150m_cal_qwenfull_nomm` | `anchor_lossless` | `base` | `M-150-cal-qfull` | `286` (`149.9M`) | `0.2 / 0 / 0.05` | **21.18%** | 10.67% | 10.81% | 56.00% | 7.25% | 16.27% | 0.3825 | 29.33% | 96.40% |
| 12 | `s05_25m_lr02_fresh` | `anchor_lossless` | `base` | `M-25-full` | `48` (`25.2M`) | `0.2 / 0 / 0.05` | **21.11%** | 52.00% | 6.31% | 24.67% | 1.45% | 6.40% | 0.3674 | 72.67% | 87.39% |
| 13 | `s13_150m_cal_clean_nomm` | `anchor_bestfit` | `base` | `M-150-cal-clean` | `286` (`149.9M`) | `0.2 / 0 / 0.05` | **20.86%** | 15.33% | 5.41% | 54.00% | 8.70% | 15.09% | 0.3747 | 49.33% | 97.30% |
| 14 | `s02_25m_lr04_warm` | `anchor_lossless` | `base` | `M-25-full` | `48` (`25.2M`) | `0.4 / 1 / 0.00` | **20.40%** | 42.00% | 9.91% | 25.33% | 4.35% | 8.20% | 0.4281 | 69.33% | 67.57% |
| 15 | `s06_25m_lr02_no_metamath` | `anchor_lossless` | `base` | `M-25-nomm` | `48` (`25.2M`) | `0.2 / 1 / 0.00` | **20.16%** | 52.00% | 7.21% | 20.00% | 1.45% | 7.29% | 0.3916 | 80.00% | 96.40% |
| 16 | `s10_150m_lr02_tinygsm_clean` | `anchor_bestfit` | `base` | `M-150-clean-mm` | `286` (`149.9M`) | `0.2 / 1 / 0.00` | **20.14%** | 9.33% | 17.12% | 52.67% | 1.45% | 15.69% | 0.5749 | 23.33% | 27.93% |
| 17 | `s01_25m_lr08_warm` | `anchor_lossless` | `base` | `M-25-full` | `48` (`25.2M`) | `0.8 / 1 / 0.00` | **19.35%** | 38.00% | 3.60% | 30.00% | 5.80% | 10.52% | 0.4706 | 66.00% | 54.95% |
| 18 | `s03_25m_lr02_warm` | `anchor_lossless` | `base` | `M-25-full` | `48` (`25.2M`) | `0.2 / 1 / 0.00` | **19.11%** | 44.67% | 6.31% | 24.00% | 1.45% | 7.35% | 0.3721 | 74.00% | 80.18% |
| 19 | `s03_25m_lr02_warm` | `hifm_lossless` | `base` | `M-25-full` | `48` (`25.2M`) | `0.2 / 1 / 0.00` | **18.42%** | 34.00% | 6.31% | 24.67% | 8.70% | 9.37% | 0.3707 | 52.00% | 74.77% |
| 20 | `s17_75m_cal_single_nomm` | `anchor_lossless` | `base` | `M-75-cal-qfull` | `143` (`75.0M`) | `0.25 / 0 / 0.05` | **18.41%** | 18.00% | 2.70% | 41.33% | 11.59% | 11.66% | 0.4956 | 73.33% | 95.50% |
| 21 | `s17_75m_cal_single_nomm` | `hifm_lossless` | `base` | `M-75-cal-qfull` | `143` (`75.0M`) | `0.25 / 0 / 0.05` | **17.58%** | 5.33% | 5.41% | 48.00% | 11.59% | 14.07% | 0.5043 | 16.67% | 97.30% |
| 22 | `s11_150m_lr02_tinygsm_qwen_full` | `anchor_lossless` | `base` | `M-150-qfull-mm` | `286` (`149.9M`) | `0.2 / 1 / 0.00` | **17.49%** | 12.67% | 4.50% | 51.33% | 1.45% | 18.63% | 0.6067 | 22.67% | 34.23% |
| 23 | `s10_150m_lr02_tinygsm_clean` | `hifm_lossless` | `base` | `M-150-clean-mm` | `286` (`149.9M`) | `0.2 / 1 / 0.00` | **17.49%** | 7.33% | 10.81% | 46.00% | 5.80% | 16.64% | 0.5721 | 6.67% | 36.04% |
| 24 | `s09_250m_lr02_qwen23k` | `anchor_lossless` | `base` | `M-250-q23k` | `477` (`250.1M`) | `0.2 / 1 / 0.00` | **15.94%** | 18.00% | 13.51% | 29.33% | 2.90% | 9.98% | 0.8328 | 26.67% | 33.33% |
| 25 | `s08_150m_lr02_qwen23k` | `anchor_lossless` | `base` | `M-150-q23k` | `286` (`149.9M`) | `0.2 / 1 / 0.00` | **13.61%** | 17.33% | 8.11% | 24.67% | 4.35% | 9.72% | 0.7193 | 20.00% | 29.73% |
| 26 | `s04_25m_lr01_warm` | `anchor_lossless` | `base` | `M-25-full` | `48` (`25.2M`) | `0.1 / 1 / 0.00` | **10.23%** | 18.67% | 3.60% | 18.67% | 0.00% | 4.96% | 0.3755 | 34.00% | 76.58% |

### 3.3 Key Stage 0 Empirical Takeaways & Negative Results
1. **LR Calibration at `bs=512`:** On `anchor_lossless` (`25M`, warm-start), `--init-lr-frac 0.1` (`s04`, `10.23%`) severely undertrained; `0.8` (`s01`, `19.35%`, `dev_loss=0.4706`) overfit `gsm8k`/`mbpp`; `0.2` (`s03`, `dev_loss=0.3721`) and `0.4` (`s02`, `20.40%`, `dev_loss=0.4281`) formed the healthy operating region, with `0.2` selected as the stable LR baseline for `150M` runs.
2. **`final_metamath_qwen` Calculator Suppression (Confirmed Hazard):** MetaMathQA contains zero calculator tool calls. Removing MetaMathQA at `25M` (`s06` vs `s03` on `anchor_lossless`) boosted GSM8K calculator usage from `80.18%` → `96.40%`, arithmetic calculator usage from `74.00%` → `80.00%`, `math/arithmetic` from `44.67%` → `52.00%`, and `dev480` from `19.11%` → `20.16%`. At `150M`, keeping MetaMathQA (`s10`/`s11`) collapsed GSM8K calculator usage to `27.93%–36.04%`, whereas dropping MetaMathQA (`s13`/`s14`/`s15`/`s16`/`s17`) kept GSM8K calculator usage at `95.50%–99.10%`. **Decision:** Exclude MetaMathQA from SFT recipes.
3. **Fresh SFT Optimizer (`--load-optimizer 0` + `--warmup-ratio 0.05`) Wins:** In the isolated `25M` contrast on `anchor_lossless`, `s05` (`load_opt=0, wu=0.05`) beat `s03` (`load_opt=1, wu=0.0`) by `+2.00 pp` (`21.11%` vs `19.11%`, `dev_loss` `0.3674` vs `0.3721`, GSM8K calc `87.39%` vs `80.18%`). Combining fresh optimizer + warmup with dropping MetaMath, upgrading to uncapped `qwen_full` code pools, and reweighting (`s13` vs `s10` at `150M`, multi-lever bundled change) slashed `dev_loss` from `0.5650` to `0.3745` and lifted `code/mbpp_easy` from `1.45%` → `10.14%`.
4. **Code-Synth Ablation (`s07_25m_lr02_no_code_synth`) & Math-vs-Code Trade-Off:** Dropping `final_smoltalk_py_qwen + final_magicoder_py_qwen` at `25M` (`s07` vs `s03` on `anchor_lossless`) collapsed `code/mbpp_easy` (`1.45%` → `0.00%`), `code/mbpp_dev` (`5.88%` → `0.00%`), and `dev_suite` (`7.35%` → `6.36%`), and worsened `dev_loss` (`0.3721` → `0.4313`, with `python_synth` loss jumping `0.3010` → `0.6207`). Simultaneously, `math/arithmetic` rose (`44.67%` → `50.67%`) and `dev480` ticked up (`19.11%` → `21.69%`), confirming both that synthetic code pools are mandatory for MBPP/code generalization and foreshadowing the math-vs-code prompt-routing tension seen at `150M`.
5. **TinyGSM Pool Comparison (`final_tinygsm_clean` > `final_tinygsm_qwen_full` >> `final_tinygsm_qwen` `23K`):**
   - Capped `23K` (`s08` `150M`: `13.61%`, `dev_loss=0.7193`; `s09` `250M`: `15.94%`, `dev_loss=0.8328`) severely overfits from multi-epoch repetition.
   - `final_tinygsm_clean` (`609,550` train / `610,050` incl. val) consistently beat `final_tinygsm_qwen_full` (`411,795` train / `412,295` admitted) across all three matched pairs on `anchor_lossless`: `s10` `22.74%` vs `s11` `17.49%`; `s13` `22.24%` vs `s14` `21.18%` (`dev_loss` `0.3745` vs `0.3825`); and `s15` `21.68%` vs `s16` `21.43%`.
6. **`lossless` vs `bos_bestfit` PT Packing Split & High-FineMath Negative:**
   - `anchor_lossless` beat `anchor_bestfit` strongly on `fineweb_val_bpb` (`1.1406` vs `1.2320`, `-0.0914` bpb), `s10` (`22.74%` vs `20.14%`), `s12` (`24.27%` vs `21.62%`), and single-stage `s13` (`22.24%` vs `20.86%`; `dev_suite` `16.27%` vs `15.09%`).
   - Conversely, `anchor_bestfit` beat `anchor_lossless` on `s03` (`24.33%` vs `19.11%`), `s17` (`21.46%` vs `18.41%`), and 2-stage `s15` (**`27.76%`** vs `21.68%`, highest Stage 0 arm, driven by `arithmetic=30.00%`, `gsm8k_easy=16.22%`). `lossless` was locked for Stage A R1 PT on the basis of `pt_val_bpb` and single-stage `s13`/`dev_suite`, while `bos_bestfit` + 2-stage polish remains flagged for Stage B.2 re-verification.
   - `hifm_lossless` (`56%` FineMath) lost to `anchor_lossless` (`36%` FineMath) on `fineweb_val_bpb` (`1.1739` vs `1.1406`) and on all 3 matched SFT probes (`s03`: `18.42%` vs `19.11%`; `s10`: `17.49%` vs `22.74%`; `s17`: `17.58%` vs `18.41%`), confirming `w_0` (`32/28.5/7.5/32`) as the Stage A PT anchor.
7. **Critical Discovery — `final_gsm8k:6` Arithmetic Calculator Starvation:** In `s13_150m_cal_clean_nomm` (`final_gsm8k:6, final_mbpp:6, final_tinygsm_clean:1, final_smoltalk_py_qwen_full:4, final_magicoder_py_qwen_full:6`), cutting `final_gsm8k` weight down to `6` while flooding SFT with Python code (`smoltalk:4 + magicoder:6`) lifted code dramatically (`python_math` `24–28%` → `54–56%`, `mbpp_easy` `1.45%` → `8.70–10.14%`) and kept `gsm8k_easy` calc at `97.30%`, **but starved calculator invocation on plain `math/arithmetic` prompts** (`arith calc` plunged from `72.67%–85.33%` in `25M` arms down to `32.00%` on `lossless` / `49.33%` on `bestfit`, pulling `math/arithmetic` accuracy down from `44.67%–60.67%` to `12.67%–15.33%`). In 2-stage `s15` (`final_gsm8k:10`, code weights reduced to `1.5`), `anchor_bestfit` immediately recovered `arith calc` from `49.33%` → `59.33%` and `math/arithmetic` from `15.33%` → `30.00%`. This exact imbalance proved decisive in Stage A R1 below.

---

## 4. Phase 3: Stage A Round 1 — 8-Arm Architecture Arena (`5.0e17` PT, Seed 42)

### 4.1 D01 Precheck Record (`d01_precheck.json`, `8/8` Passed)
Before launching R1 training, all 8 candidate graphs passed `scripts/check_flops.py` and D01 `runtime` (`strict_reload_max_diff = 0.0`, `ordinary_kv_parity_all_ok = true`, `ragged_kv_parity_all_ok = true`, `diagnostics_runtime_status = "ok"`). `C4` also passed a `depth=6` SwiGLU smoke check (`0.00%` train/decode error, `-0.62%` prefill error).

| Arm | Geometry (`L×d; Q:KV×h; FFN/Feat`) | `F` / tok | Matrix Weights | R1 Steps | Exact R1 PT FLOPs | `wd` CLI → Eff. Muon WD | `check_flops` Rel. Err (train / prefill / decode) | `cache_shape_len16` |
|---|---|---:|---:|---:|---:|---|---|---|
| `C0` | `12×768; 6:6×128; ReLU²` | `773,851,824` | `110,100,936` | `1,232` | `499,848,549,324,816,384` | `0.280000` → `0.280000` | `0.00%` / `-0.13%` / `0.00%` | `[12, 1, 16, 6, 128]` |
| `C1` | `16×640; 5:5×128; ReLU²` | `723,520,464` | `99,615,224` | `1,318` | `499,961,021,885,054,976` | `0.511538` → `0.280000` | `0.00%` / `-0.15%` / `0.00%` | `[16, 1, 16, 5, 128]` |
| `C2` | `8×896; 7:7×128; ReLU²` | `726,665,328` | `106,430,824` | `1,312` | `499,848,267,870,240,768` | `0.089866` → `0.280001` | `0.00%` / `-0.10%` / `0.00%` | `[8, 1, 16, 7, 128]` |
| `C3` | `12×768; 6:2×128; ReLU²` | `717,226,992` | `100,663,464` | `1,329` | `499,748,528,386,473,984` | `0.255999` → `0.280000` | `0.00%` / `-0.14%` / `0.00%` | `[12, 1, 16, 2, 128]` |
| `C4` | `12×768; 6:6×128; SwiGLU` | `773,851,824` | `110,100,936` | `1,232` | `499,848,549,324,816,384` | `0.280000` → `0.280000` | `0.00%` / `-0.13%` / `0.00%` | `[12, 1, 16, 6, 128]` |
| `C6` | `12×768; 6:6×128; mid-depth-read` | `773,856,432` | `110,101,704` | `1,232` | `499,851,525,737,152,512` | `0.280000` → `0.280000` | `0.00%` / `-0.13%` / `0.00%` | `[12, 1, 16, 6, 128]` |
| `C11` | `12×768; 6:6×128; laplacian=3` | `773,851,824` | `110,100,936` | `1,232` | `499,848,549,324,816,384` | `0.280000` → `0.280000` | `0.00%` / `-0.13%` / `0.00%` | `[12, 1, 16, 6, 128]` |
| `Alt-hd64` | `12×768; 12:12×64; ReLU²` | `773,854,416` | `110,101,368` | `1,232` | `499,850,223,556,755,456` | `0.280000` → `0.280000` | `0.00%` / `-0.13%` / `0.00%` | `[12, 1, 16, 12, 64]` |

### 4.2 Preemption-Resume Integrity Audit & Telemetry Bug Fixes
- **Preemption-Resume Parity (`C0` and `C2`):** Workers `w0` (`C0`) and `w1` (`C2`) were preempted on RCP shortly after step `1000` checkpoint saves (`--save-every=500`) and resumed cleanly via `--resume-from-step=1000` (`pt_resumed_from_step = 1000`; all other 6 arms ran uninterrupted with `pt_resumed_from_step = -1`). Log comparison confirms **exact 6-decimal loss parity** across the resume boundary:
  - **`C0` (`1,232` steps):** Pre-preemption (`cs433-main-stageA-r1-w0-20261208-184847.log`) step `1000` loss = **`2.182077`**, step `1001` = `2.170940`. Post-resume (`stageA_r1/C0/pt_train.log`) step `1000` loss = **`2.182077`** (exact 6-decimal match), step `1001` = `2.170941` (`1e-6` BF16 rounding).
  - **`C2` (`1,312` steps):** Pre-preemption (`cs433-main-stageA-r1-w1-20261208-184851.log`) step `1000` loss = **`2.204074`**, step `1001` = `2.192654`. Post-resume (`stageA_r1/C2/pt_train.log`) step `1000` loss = **`2.204074`** (exact 6-decimal match), step `1001` = `2.192655` (`1e-6` BF16 rounding).
- **Telemetry Bug Fixes Applied to `arm_meta.json` & `r1_summary.json`:**
  1. Replaced last-segment wall time (`pt_last_segment_wall_seconds`: `345s` for `C0`, `396s` for `C2`) with checkpoint cumulative training time (`pt_cumulative_train_seconds` from `loop_state.total_training_time`: `1,324.60s` for `C0`, `1,277.86s` for `C2`) when computing `pt_training_seconds` and `pt_wall_tok_per_sec` (eliminating bogus ~1.8M tok/s spikes on resumed arms).
  2. Changed steady-state `tok/s` and MFU filtering to skip the first 10 logged steps of *the current process* rather than global `step < 10`, preventing resumed cold-compile steps (`step 1000`: `37,431.60ms` / `14,006 tok/s` for `C0`, `30,373.80ms` / `17,261 tok/s` for `C2`) from skewing `pt_steady_tok_per_sec_mean`/`median` and `pt_steady_mfu_median`.
  3. Added explicit `pt_resumed_from_step` to `arm_meta.json` and `r1_summary.json`.

### 4.3 Complete Stage A Round 1 Results (All 8 Arms, `r1_summary.json`)
All 8 arms ran across `4` parallel single-GPU workers (`1× NVIDIA H100 80GB HBM3` each, `NPROC=1`, `PT_MBS=32`, `SFT_MBS=32`, `bs=512`; `w0: C0,C1`, `w1: C2,C3`, `w2: C4,C6`, `w3: C11,Alt-hd64`), PT mixture `32/28.5/7.5/32`, `lossless` packing, `--seed 42 --data-seed 42`, followed by Stage 0 SFT probe `s13_150m_cal_clean_nomm` (`286` steps, `149,946,368` tokens, `bs=512`, `lr=0.2`, `load_optimizer=0`, `warmup_ratio=0.05`, `RL=0`).

#### Table 4.3a — Architecture Flags, Compute, Throughput & Language-Model / Eval Metrics

| Rank | Arm | CLI Extra Flags | `wd` CLI → Eff. | PT Steps | PT Tokens | PT FLOPs | PT Time (`s`) | Wall `tok/s` (Steady Med / MFU) | `pt_val_bpb` | SFT FLOPs | Total FLOPs (`% B`) | `dev480` | `Δ vs C0` `[95% CI]` | `dev_suite` | `dev_loss` |
|---:|---|---|---|---:|---:|---:|---:|---|---:|---:|---:|---:|---|---:|---:|
| **1** | **`C4`** | `--depth=12 --aspect-ratio=64 --mlp-type=swiglu --window-pattern=L` | `0.28` → `0.28` | `1,232` | `645,922,816` | `4.9985e17` | `1,335.39` | `483,696` (`480,048` / `37.56%`) | `1.1948` | `1.1604e17` | `6.1588e17` (`20.53%`) | **21.87%** | **`+3.90` `[+0.24, +7.59]`** | `13.87%` | `0.4066` |
| **2** | **`C1`** | `--depth=16 --aspect-ratio=40 --window-pattern=L` | `0.511538` → `0.28` | `1,318` | `691,011,584` | `4.9996e17` | `1,429.34` | `483,448` (`480,182` / `35.13%`) | **`1.1897`** | `1.0849e17` | `6.0845e17` (`20.28%`) | **21.73%** | `+3.76` `[-0.08, +7.66]` | **`16.70%`** | `0.3902` |
| **3** | **`C3`** | `--depth=12 --aspect-ratio=64 --n-kv-head=2 --window-pattern=L` | `0.255999` → `0.28` | `1,329` | `696,778,752` | `4.9975e17` | `1,304.32` | `534,208` (`531,588` / `38.55%`) | `1.1985` | `1.0755e17` | `6.0729e17` (`20.24%`) | **19.61%** | `+1.65` `[-2.22, +5.48]` | `13.18%` | **`0.3785`** |
| **4** | **`Alt-hd64`** | `--depth=12 --aspect-ratio=64 --head-dim=64 --window-pattern=L` | `0.28` → `0.28` | `1,232` | `645,922,816` | `4.9985e17` | `1,309.79` | `493,150` (`489,966` / `38.34%`) | `1.1940` | `1.1604e17` | `6.1589e17` (`20.53%`) | **18.65%** | `+0.68` `[-2.64, +4.06]` | `12.86%` | `0.3942` |
| **5** | **`C0`** *(resumed @1000)* | `--depth=12 --aspect-ratio=64 --window-pattern=L` | `0.28` → `0.28` | `1,232` | `645,922,816` | `4.9985e17` | `1,324.60` | `487,636` (`497,929` / `38.96%`) | `1.1938` | `1.1604e17` | `6.1588e17` (`20.53%`) | **17.97%** | `ref` | `12.23%` | `0.3887` |
| **6** | **`C2`** *(resumed @1000)* | `--depth=8 --aspect-ratio=112 --window-pattern=L` | `0.089866` → `0.280001` | `1,312` | `687,865,856` | `4.9985e17` | `1,277.86` | **`538,295`** (`546,056` / `40.12%`) | `1.1939` | `1.0896e17` | `6.0881e17` (`20.29%`) | **16.84%** | `-1.13` `[-4.70, +2.49]` | `14.26%` | `0.3867` |
| **7** | **`C11`** | `--depth=12 --aspect-ratio=64 --laplacian-heads=3 --window-pattern=L` | `0.28` → `0.28` | `1,232` | `645,922,816` | `4.9985e17` | `1,316.57` | `490,610` (`488,144` / `38.20%`) | `1.1933` | `1.1604e17` | `6.1588e17` (`20.53%`) | **16.05%** | `-1.92` `[-5.27, +1.34]` | `12.55%` | `0.3893` |
| **8** | **`C6`** | `--depth=12 --aspect-ratio=64 --mid-depth-read --window-pattern=L` | `0.28` → `0.28` | `1,232` | `645,922,816` | `4.9985e17` | `1,298.57` | `497,411` (`494,391` / `38.68%`) | `1.1929` | `1.1604e17` | `6.1589e17` (`20.53%`) | **13.85%** | `-4.12` `[-7.58, -0.76]` | `16.64%` | `0.3924` |

*(Peak PT GPU memory across arms: `13,315 MiB` (`C2`) and `13,684 MiB` (`C3`) up to `17,009 MiB` (`C1`). All 8 arms had `0` over-allowance outputs on `dev480` and inference wall time `24s–47s` for 480 items.)*

#### Table 4.3b — `dev480` Subset Breakdown & `math/arithmetic` Error / Calculator Diagnostics (`n=150` arithmetic, `n=111` gsm8k)

| Rank | Arm | `math/arith` | `math/gsm8k` | `code/py_math` | `code/mbpp` | `arith` `code_block` | `arith` `no_calc` | `arith` `num_not_final` | `arith` `wrong_comp` | `arith` `correct` | Arith Calc% (calls/ans) | GSM8K Calc% (calls/ans) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **1** | **`C4`** | `18.67%` | `7.21%` | `50.00%` | `11.59%` | `27` | `49` | `23` | `23` | `28` | `49.33%` (`0.947`) | `99.10%` (`3.252`) |
| **2** | **`C1`** | `14.67%` | `7.21%` | `52.00%` | **`13.04%`** | `5` | `100` | `14` | `9` | `22` | `27.33%` (`0.600`) | `99.10%` (`3.441`) |
| **3** | **`C3`** | **`23.33%`** | `8.11%` | `42.67%` | `4.35%` | `13` | `25` | `57` | `20` | `35` | **`74.00%`** (`2.127`) | `99.10%` (`3.360`) |
| **4** | **`Alt-hd64`** | `2.00%` | **`9.91%`** | **`54.00%`** | `8.70%` | **`115`** | `26` | `4` | `1` | `3` | **`3.33%`** (`0.153`) | `95.50%` (`3.216`) |
| **5** | **`C0`** | `10.00%` | `6.31%` | `52.67%` | `2.90%` | `39` | `65` | `18` | `11` | `15` | `28.00%` (`1.293`) | `100.00%` (`3.234`) |
| **6** | **`C2`** | `8.00%` | `8.11%` | `44.00%` | `7.25%` | `37` | `80` | `9` | `5` | `12` | `18.00%` (`0.780`) | `96.40%` (`3.099`) |
| **7** | **`C11`** | `6.67%` | `4.50%` | `48.67%` | `4.35%` | `31` | `72` | `23` | `14` | `10` | `31.33%` (`0.773`) | `99.10%` (`3.162`) |
| **8** | **`C6`** | `6.00%` | `3.60%` | `40.00%` | `5.80%` | **`68`** | `44` | `22` | `4` | `9` | `22.67%` (`1.207`) | `98.20%` (`3.171`) |

*(Remaining `math/arithmetic` errors are `no_number`: `Alt-hd64=1`, `C0=2`, `C2=7`, `C6=3`; `invalid_expression=0`, `over_allowance=0`, `text_differs=0` across all 8 arms.)*

### 4.4 Open Findings & Decision Hold (`status = provisional_pending_balanced_sft_reprobe_on_all_8_r1_bases`)
- **Why NO Architecture Is Cut Yet:** Under `s13_150m_cal_clean_nomm` (`final_gsm8k:6` vs `smoltalk_py:4 + magicoder_py:6`), `math/arithmetic` scores were **dominated by an SFT prompt-routing artifact** rather than architectural math capability:
  - **`Alt-hd64`** achieved **#1 `code/python_math` (`54.00%`)** and **#1 `math/gsm8k_easy` (`9.91%`)** and `#3 code/mbpp_easy` (`8.70%`), yet fell to Rank 4 (`18.65%`) solely because it emitted Python **`code_block`s on `115/150` (`76.7%`)** arithmetic prompts (`3.33%` calc use → `2.00%` accuracy).
  - **`C6`** achieved **#2 `pt_val_bpb` (`1.1929`)** and **#2 `dev_suite_overall` (`16.64%`, `mbpp_dev = 17.65%`)**, yet fell to Rank 8 (`13.85%`) with `68/150` `code_block` + `44/150` `no_calculator_call` (`22.67%` arith calc).
  - **`C1`** achieved **#1 `pt_val_bpb` (`1.1897`)**, **#1 `dev_suite_overall` (`16.70%`)**, and **#1 `code/mbpp_easy` (`13.04%`)**, despite `100/150` `no_calculator_call` (`27.33%` arith calc).
  - **`C4`** (`+3.90 pp`, 95% CI `[+0.24, +7.59]`, the only arm with strictly positive 95% CI vs `C0` under `s13`) and **`C3`** (`74.00%` arith calc, `#1 dev_loss = 0.3785`, `23.33%` arith, `mcnemar_p = 0.0029` vs `C0`) benefited strongly from higher arithmetic calculator retention (`49.33%` and `74.00%`).
- **Immediate Next Step (Before R2 Cuts):** All **8 R1 PT base checkpoints** (`stageA_r1_*_5e17_lossless_s42` at terminal step) are preserved on RCP. Per the arena pruning discipline (never eliminate on a confounded/artifactual ranking), we hold all pruning decisions and run a fast **`final_gsm8k`-balanced SFT re-probe across all 8 retained R1 bases** (zero extra PT FLOPs!) to obtain a clean, unconfounded R1 ranking before promoting `C0` + top 2–3 winners + up to 1 valid composition (`C7 = C3+C4`, or `C1+hd64+kv2` if `Alt-hd64` surges) to R2 (`1.022e18` PT, paired seeds `42, 137, 271`).

---

## 4b. Phase 3b: Stage A Round 1.5a/b — SFT Calibration (`cal1..cal8`), Fair-Chance `C5`/`C9`/`C8` PT, & Diagnostics

Before executing an 11-base balanced SFT re-probe (Phase C), Round 1.5 executed three parallel workstreams on `1× NVIDIA H100 80GB HBM3` workers: **(i)** fair-chance `5.0e17` PT admission of the three previously-pruned architectures (`C5`, `C9`, `C8`) under exact neutral Muon weight decay, **(ii)** mechanistic diagnostics (`C6` `mid_depth_read` gate saturation, `C5`/`C9` post-PT `loop-probe`, and 8-arm R1 `number_not_final` forensic audit), and **(iii)** two rounds of `C0` SFT balance calibration (`cal1..cal4` in R1.5a, `cal5..cal8` in R1.5b) with native `--sft-exposure` accounting.

### 4b.1 Fair-Chance Extra Candidates (`C5`, `C9`, `C8`) — D01 Precheck, PT Results, & `loop-probe`

#### Table 4b.1a — D01 Precheck Record (`d01_precheck_extra.json`, `3/3` Passed, `NVIDIA H100 80GB HBM3`)
All 3 extra candidates passed `scripts/check_flops.py`, D01 `runtime` (`strict_reload_max_diff = 0.0`, `ordinary_kv_parity_all_ok = true`, `ragged_kv_parity_all_ok = true`, `engine_parity_all_ok = true`, `kv_slots_ok = true`, `diagnostics_runtime_status = "ok"`), and tied-parameter optimizer ownership verification (`one_owner_per_tensor_ok = true`, `duplicate_tensor_owners = 0`, `missing_model_tensors = 0`, `extra_optimizer_tensors = 0`).

Because `scripts/base_train.py` scales initial Muon decay by `S_ref / S_model` (`S_ref = 110,100,912` for `d12` `aspect_ratio=64`), passing `--weight-decay 0.28` would silently overheat weight decay on weight-tied `C5`/`C9` and smaller-matrix `C8`. Applying exact `0.28 × (S_model / S_ref)` CLI flags (`0.208000`, `0.172000`, `0.178333`) held effective initial Muon WD strictly neutral at `0.280000` (`0.280000` / `0.279999` / `0.279999` logged in `d01_precheck_extra.json` and `r15_phaseAB_summary.json`):

| Arm | Geometry (`L×d; Q:KV×h; Feat`) | Phys. Blocks (`sources`) | `F` / tok | Stored Matrix (`S_model` / Exec. Uses) | Total Model Params | R1 Steps | Exact R1 PT FLOPs | `wd` CLI → Eff. Muon WD | `check_flops` Rel. Err (`train/prefill/decode`) | `cache_shape_len16` |
|---|---|---|---:|---|---:|---:|---:|---|---|---|
| `C5` | `12×768; 6:6×128; --shared-depth` | `8` (`0..5,2..5,10,11`) | `773,851,824` | `81,789,384` (`81,789,360` / `110,100,936`) | `257,950,178` | `1,232` | `499,848,549,324,816,384` | `0.208000` → `0.280000` | `0.00%` / `-0.13%` / `0.00%` | `[12, 1, 16, 6, 128]` |
| `C9` | `12×768; 6:6×128; --full-depth-cycle` | `6` (`0..5,0..5`) | `773,851,824` | `67,633,608` (`67,633,584` / `110,100,936`) | `243,794,402` | `1,232` | `499,848,549,324,816,384` | `0.172000` → `0.279999` | `0.00%` / `-0.13%` / `0.00%` | `[12, 1, 16, 6, 128]` |
| `C8` | `10×640; 5:5×128; ReLU²` | `10` (`0..9`) | `499,386,264` | `70,123,844` (`70,123,820` / `70,123,844`) | `195,952,986` | `1,909` | `499,818,628,632,281,088` | `0.178333` → `0.279999` | `0.00%` / `-0.14%` / `0.00%` | `[10, 1, 16, 5, 128]` |

#### Table 4b.1b — All 11 `5.0e17` PT Bases Ranked by `pt_val_bpb` (`r15_phaseAB_summary.json`)
`C5`, `C9`, and `C8` trained under the exact matched Stage A R1 PT protocol (`w_0` `32/28.5/7.5/32`, `lossless` packing, `bs=512`, `--seed 42 --data-seed 42`, `1× H100 80GB HBM3`). **`C8` claimed #1/11 on `pt_val_bpb` (`1.1849`)**, beating #2 `C1` (`1.1897`) by `-0.0048` bpb and `C0` (`1.1938`) by `-0.0089` bpb by converting its lower per-token FLOP cost (`499.4M` vs `773.9M`) into `1.001B` PT tokens (`+55.0%` tokens vs `C0`) at `700.7k` wall `tok/s` and the lowest peak memory (`11,682 MiB`):

| Rank | Arm | Round | `wd` CLI → Eff. | PT Steps | PT Tokens | PT FLOPs | PT Time (`s`) | Wall `tok/s` (Steady Med / MFU) | Peak Mem (`MiB`) | `pt_val_bpb` (Exact) |
|---:|---|---|---|---:|---:|---:|---:|---|---:|---:|
| **1** | **`C8`** | **R1.5** | `0.178333` → `0.279999` | **`1,909`** | **`1,000,865,792`** | `4.9982e17` | `1,428.45` | **`700,666`** (`701,565` / `35.42%`) | **`11,681.7`** | **`1.1849`** (`1.184867`) |
| 2 | `C1` | R1 | `0.511538` → `0.280000` | `1,318` | `691,011,584` | `4.9996e17` | `1,429.34` | `483,448` (`480,182` / `35.13%`) | `17,009.0` | `1.1897` (`1.189692`) |
| 3 | `C6` | R1 | `0.280000` → `0.280000` | `1,232` | `645,922,816` | `4.9985e17` | `1,298.57` | `497,411` (`494,391` / `38.68%`) | `16,032.1` | `1.1929` (`1.192928`) |
| 4 | `C11` | R1 | `0.280000` → `0.280000` | `1,232` | `645,922,816` | `4.9985e17` | `1,316.57` | `490,610` (`488,144` / `38.20%`) | `16,510.6` | `1.1933` (`1.193267`) |
| 5 | `C0` | R1 | `0.280000` → `0.280000` | `1,232` | `645,922,816` | `4.9985e17` | `1,324.60` | `487,636` (`497,929` / `38.96%`) | `15,941.8` | `1.1938` (`1.193784`) |
| 6 | `C2` | R1 | `0.089866` → `0.280001` | `1,312` | `687,865,856` | `4.9985e17` | `1,277.86` | `538,295` (`546,056` / `40.12%`) | `13,314.7` | `1.1939` (`1.193852`) |
| 7 | `Alt-hd64` | R1 | `0.280000` → `0.280000` | `1,232` | `645,922,816` | `4.9985e17` | `1,309.79` | `493,150` (`489,966` / `38.34%`) | `15,960.8` | `1.1940` (`1.193950`) |
| 8 | `C4` | R1 | `0.280000` → `0.280000` | `1,232` | `645,922,816` | `4.9985e17` | `1,335.39` | `483,696` (`480,048` / `37.56%`) | `15,933.0` | `1.1948` (`1.194802`) |
| 9 | `C3` | R1 | `0.255999` → `0.280000` | `1,329` | `696,778,752` | `4.9975e17` | `1,304.32` | `534,208` (`531,588` / `38.55%`) | `13,684.3` | `1.1985` (`1.198458`) |
| **10** | **`C5`** | **R1.5** | `0.208000` → `0.280000` | `1,232` | `645,922,816` | `4.9985e17` | `1,261.22` | `512,141` (`508,636` / `39.80%`) | `15,547.5` | `1.2032` (`1.203216`) |
| **11** | **`C9`** | **R1.5** | `0.172000` → `0.279999` | `1,232` | `645,922,816` | `4.9985e17` | `1,262.40` | `511,663` (`507,952` / `39.75%`) | `15,352.8` | `1.2133` (`1.213268`) |

- **Post-PT `loop-probe` (`c5_pt_loop_probe.json`, `c9_pt_loop_probe.json`, `8` frozen `dev_holdout` examples, `796` valid targets):** Both weight-tied bases passed `two_pass_stock_parity = true` (`max_abs_logit_error = 0.0`, `status = "ok"`) and demonstrated genuine second-pass NLL improvement on all 8 examples (`second_pass_effect = "improved_frozen_target_nll"`):
  - **`C5` (`stageA_r1_C5_5e17_lossless_s42:1232`):** **`ΔNLL = -0.892`** (`-0.891867`, per-example range `[-1.186, -0.483]`), `wrong → correct = 161` vs `correct → wrong = 27` (`+134` net top-1 gains), `293` argmax flips, `second_pass_delta_rms = 9.879` mean (`[9.502, 10.366]`), `max_abs_log_prob_change = 15.702`.
  - **`C9` (`stageA_r1_C9_5e17_lossless_s42:1232`):** **`ΔNLL = -2.604`** (`-2.603826`, per-example range `[-4.002, -1.661]`), `wrong → correct = 264` vs `correct → wrong = 23` (`+241` net top-1 gains), `454` argmax flips, `second_pass_delta_rms = 11.282` mean (`[10.831, 11.785]`), `max_abs_log_prob_change = 21.391`.
  - Despite active second-pass refinement, reduced unique matrix capacity (`81.8M` / `67.6M` vs `110.1M`) placed `C5` and `C9` #10/#11 on `pt_val_bpb` (`+0.0094` / `+0.0195` worse than `C0`).

### 4b.2 Mechanistic Diagnostics — `C6` Gate Saturation & R1 `number_not_final` Audit

- **`C6` `mid_depth_read` Complete Negative Saturation (`c6_gate_summary.json`):**
  - On real `dev_holdout` text (`8` examples from `loop_probe_examples.json`, **`1,447` tokens**), `C6`'s slot-10 `mid_depth_read` gate is **100% pinned at `tanh(score) == -1.000000`** (`signed_tanh_mean = -1.0`, `signed_tanh_std = 0.0`, `signed_tanh_frac_positive = 0.0`, `abs_tanh_mean = 1.0`, `abs_tanh_std = 0.0`, `abs_tanh_frac_ge_0_95 = 1.0`) in both PT and SFT checkpoints:
    - **`C6` PT** (`base:stageA_r1_C6_5e17_lossless_s42:1232`): gate weight (`[1, 768]`, `mid_depth_gate_scale = 0.036084`) **L2 norm `35.93`** (`35.928650`, `abs_max = 6.049`); real-text `score_mean = -95.285` (`std = 20.131`, `rms = 97.388`); synthetic frozen probe `[8, 128]` `frac_ge_0_95 = 1.0000` (`min = 1.0`).
    - **`C6` SFT** (`sft:stageA_r1_C6_5e17_lossless_s42_s13_150m_cal_clean_nomm:286`): gate weight **L2 norm `36.07`** (`36.069439`, `abs_max = 6.086`); real-text `score_mean = -61.214` (`std = 17.137`, `rms = 63.568`); synthetic frozen probe `[8, 128]` `frac_ge_0_95 = 0.999023` (`min = 0.94048`, `mean = 0.999914`).
    - Across all 4 D01 `runtime` phases (`train`, `prefill`, `decode`, `ragged_decode`), `coefficient_rms` locked at constant BF16 `0.2001953125` (`|0.2 × (-1.0)|`) with `saturated_fraction_at_abs_tanh_0_95 = 1.0` (`normalized_score_rms`: `58.50–66.51` PT, `34.99–38.75` SFT). Thus `C6` collapsed into a static `-0.2` residual subtraction rather than a token-adaptive gate. *(Separately, D01 `runtime` exited with `runtime_status = "failed"`, `rc = 1` on both trained checkpoints; full parity/check receipts are stored in `c6_{pt,sft}_runtime.json` on RCP.)*
- **R1 `number_not_final` Aggregate Breakdown (`r1_number_not_final_audit.json`, `dev_panel_480` across all 8 R1 arms):**
  - Total `number_not_final` errors across the 8 R1 arms: **`352`** (`170` `math/arithmetic` + `182` `math/gsm8k_easy`; per-arm totals: `C3=76` [`57/19`], `C6=50` [`22/28`], `C4=44` [`23/21`], `C0=42` [`18/24`], `C1=42` [`14/28`], `C11=41` [`23/18`], `C2=32` [`9/23`], `Alt-hd64=25` [`4/21`]).
  - **Multi-label tags:** **`237 / 352` (`67.3%`)** already had the **exact reference answer computed by the calculator** (`ref_computed_by_calculator = 237`; `115` `ref_only_in_prose_not_calc_output`), yet **`307 / 352` (`87.2%`)** emitted a `####` delimiter with a **different final number** (`hash_has_different_number_than_earlier_ref = 307`); only **`45 / 352` (`12.8%`)** lacked `####` (`missing_hash_delimiter = 45`; `50` `extracted_echoes_prompt_number`, `20` `repetitive_loop_after_answer`, `11` `no_hash_trailing_prose_or_units`).
  - **Primary mutually-exclusive patterns:** `hash_present_wrong_final_num_after_correct_intermediate = 273` (`77.6%`: `112` arith / `161` gsm8k), `hash_present_echoed_prompt_num = 34` (`9.7%`: `20/14`), `missing_hash_trailing_prose_or_extra_num = 23` (`6.5%`: `18/5`), `missing_hash_repetitive_loop = 17` (`4.8%`: `17/0`), `missing_hash_echoed_prompt_num = 5` (`1.4%`: `3/2`).

### 4b.3 `C0` SFT Balance Calibration Round 1 (`cal1..cal4`, `c0_cal_summary.json`, `0/4` Lock-Gate Pass)

To eliminate the R1 arithmetic `code_block` / `no_calculator_call` artifact before re-probing all bases, R1.5a swept `final_gsm8k` upsampling (`24×`, `48×`, `64×`) and a 2-stage polish (`cal4`) on `C0`'s R1 base (`stageA_r1_C0_5e17_lossless_s42:1232`, `bs=512`, `--load-optimizer 0 --warmup-ratio 0.05`, `--sft-exposure` enabled). **Lock-gate thresholds (`0/4` passed):** `arith_calc >= 70.0%`, `arith (cb + nc) < 40/150`, `math/arithmetic >= 30.0%`, `math/gsm8k_easy >= 6.0%`, `code/python_math >= 48.0%`, `code/mbpp_easy >= 4.0%`, `dev_loss[gsm8k] <= 0.90`.

#### Table 4b.3a — `cal1..cal4` Recipes & Exact `--sft-exposure` Shares / Realized Epochs

| Arm ID | Src (`Parent@Step`) | Steps (`Tok`) / `lr` | Mixture (`weights`) | `gsm8k` (`tok%` / `tgt%` / `ep`) | `tinygsm` (`tok%` / `tgt%` / `ep`) | `smoltalk_py` (`tok%` / `tgt%` / `ep`) | `magicoder_py` (`tok%` / `tgt%` / `ep`) | `mbpp` (`tok%` / `tgt%` / `ep`) |
|---|---|---:|---|---|---|---|---|---|
| `cal1_g24_m12_150m` | `base` (`R1 C0@1232`) | `286` (`149.9M`) / `0.20` | `gsm8k:24,mbpp:12,tinygsm_clean:1,smoltalk:4,magicoder:6` | `12.73%` / `11.76%` / `15.12` | `62.04%` / `69.23%` / `0.63` | `12.88%` / `12.58%` / `2.53` | `9.27%` / `6.14%` / `3.79` | `0.30%` / `0.28%` / `7.60` |
| `cal2_g48_m16_150m` | `base` (`R1 C0@1232`) | `286` (`149.9M`) / `0.20` | `gsm8k:48,mbpp:16,tinygsm_clean:1,smoltalk:4,magicoder:6` | `22.60%` / `21.09%` / `26.84` | `54.87%` / `61.85%` / `0.56` | `11.39%` / `11.22%` / `2.24` | `8.22%` / `5.51%` / `3.36` | `0.36%` / `0.34%` / `9.10` |
| `cal3_g64_m16_150m` | `base` (`R1 C0@1232`) | `286` (`149.9M`) / `0.20` | `gsm8k:64,mbpp:16,tinygsm_clean:1,smoltalk:4,magicoder:6` | `27.94%` / `26.23%` / `33.17` | `50.94%` / `57.78%` / `0.52` | `10.62%` / `10.54%` / `2.09` | `7.61%` / `5.12%` / `3.10` | `0.33%` / `0.32%` / `8.37` |
| `cal4_s13_25m_pol_lr012` | `sft` (`R1 C0 s13@286`) | `48` (`25.2M`) / `0.12` | `gsm8k:16,mbpp:6,tinygsm_qwen:1.5,smoltalk:1.5,magicoder:1.5` | `43.16%` / `43.49%` / `8.59` | `17.60%` / `21.43%` / `0.81` *(23K)* | `24.13%` / `25.83%` / `0.80` | `11.76%` / `8.48%` / `0.81` | `0.75%` / `0.77%` / `3.23` |

*(Padding positions accounted for `2.55%–2.78%` of charged positions across `cal1..cal4`: `4.17M`, `3.84M`, `3.83M`, `0.65M`.)*

#### Table 4b.3b — `cal1..cal4` Evaluation, `dev_loss`, & `math/arithmetic` Error Breakdown (`0/4` Lock-Gate Pass)

| Arm ID | `dev480` | `Δ vs R1 C0 s13` `[95% CI]` | `arith` | `gsm8k` | `py_math` | `mbpp` (`syn err`) | `dev_suite` | `dev_loss` (`gsm8k`) | `arith` `cb` / `nc` / `nnf` / `wc` / `cor` | Arith Calc% (calls) | GSM8K Calc% | Lock Gate |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| *R1 `C0 s13` (ref)* | *17.97%* | *ref* | *10.00%* | *6.31%* | *52.67%* | *2.90%* *(1)* | *12.23%* | *0.3887* *(0.5203)* | *39 / 65 / 18 / 11 / 15* *(+2 no_num)* | *28.00%* *(1.293)* | *100.00%* | *ref* |
| `cal4_s13_25m_pol_lr012` | **19.87%** | `+1.90` `[-1.58, +5.38]` | `15.33%` | `9.91%` | `51.33%` | `2.90%` (`9`) | `14.44%` | `0.5001` (`0.7195`) | `62 / 40 / 16 / 7 / 23` *(+2 no_num)* | `30.67%` (`0.580`) | `98.20%` | **FAIL** (`3/7`) |
| `cal3_g64_m16_150m` | **18.51%** | `+0.54` `[-2.63, +3.75]` | `8.00%` | `8.11%` | `50.67%` | `7.25%` (`8`) | `12.65%` | `0.6151` (`0.9410`) | `67 / 42 / 13 / 15 / 12` *(+1 no_num)* | `24.00%` (`0.473`) | `100.00%` | **FAIL** (`3/7`) |
| `cal2_g48_m16_150m` | **17.17%** | `-0.79` `[-4.08, +2.39]` | `8.00%` | `9.91%` | `49.33%` | `1.45%` (`5`) | `12.43%` | `0.6034` (`0.9105`) | `90 / 29 / 5 / 13 / 12` *(+1 no_num)* | `20.00%` (`0.340`) | `99.10%` | **FAIL** (`2/7`) |
| `cal1_g24_m12_150m` | **16.67%** | `-1.30` `[-4.60, +2.03]` | `4.67%` | `8.11%` | `46.67%` | `7.25%` (`6`) | `11.29%` | `0.5551` (`0.8303`) | `84 / 51 / 4 / 4 / 7` | `10.67%` (`0.153`) | `98.20%` | **FAIL** (`3/7`) |

- **Forensic Discovery (`SmolTalk-Py` vs `Magicoder-Py` Format Asymmetry):** Even with `final_gsm8k` raised to `33.17` epochs (`cal3`) or `43.16%` polish token share (`cal4`), `math/arithmetic` remained crippled by **`62–90/150` `code_block` emissions** (`arith_calc` stuck at `10.67%–30.67%`). Direct inspection of the two synthetic Python pools exposed the mechanism: **`SmolTalk-Py` (`final_smoltalk_py_qwen_full`) contains `92.2%` conversational pre-code prose** leading into fenced Python code blocks, whereas **`Magicoder-Py` (`final_magicoder_py_qwen_full`) is `99.5%` bare Python**. Because `SmolTalk-Py` trains the model to answer natural-language prompts with conversational lead-ins followed by fenced Python code blocks, its presence in SFT actively hijacked short natural-language `math/arithmetic` prompts away from calculator tool calls.

### 4b.4 `C0` SFT Balance Calibration Round 2 (`cal5..cal8`, `c0_cal_v2_summary.json`, `0/3` R1 Lock-Gate Pass)

R1.5b directly tested the `SmolTalk-Py` forensic hypothesis by removing `SmolTalk-Py` (`0` weight) across four arms (`bs=512`, `lr=0.2`, `--load-optimizer 0 --warmup-ratio 0.05`, `--sft-exposure` enabled): three R1-eligible candidates on `stageA_r1_C0_5e17_lossless_s42:1232` (`cal5` `150M` 3-lane clean, `cal6` `100M` 3-lane clean with `mbpp:24`, `cal7` `100M` with bare-Python `magicoder_py:8`) plus one **excluded PT-horizon benchmark** (`cal8`, same `150M` 3-lane recipe as `cal5` on Stage 0's `2,520`-step `1.022e18` `stage0_c0_anchor_lossless_s42` base; `eligible_for_s_bal = false`). **Revised lock-gate thresholds (`0/3` R1 passed; `cal8` also `false`):** `arith_calc >= 70.0%`, `arith (cb + nc < 40 AND cb <= 15)`, `math/arithmetic >= 30.0%`, `math/gsm8k_easy >= 6.0%`, `code/python_math >= 44.0%`, `code/mbpp_easy >= 2/69` (`2.90%`), `dev480_overall >= 23.0%`, `dev_loss[gsm8k] <= 1.15`.

#### Table 4b.4a — `cal5..cal8` Recipes & Exact `--sft-exposure` Shares / Realized Epochs

| Arm ID | Eligibility / Base (`@Step`) | Steps (`Tok`) / SFT FLOPs | Mixture (`weights`) | `gsm8k` (`tok%` / `tgt%` / `ep`) | `tinygsm_clean` (`tok%` / `tgt%` / `ep`) | `magicoder_py` (`tok%` / `tgt%` / `ep`) | `mbpp` (`tok%` / `tgt%` / `ep`) |
|---|---|---:|---|---|---|---|---|
| `cal5_dv1_clean_150m` | **R1 Elig.** (`R1 C0@1232`) | `286` (`149.9M`) / `1.160e17` | `gsm8k:128,mbpp:16,tinygsm_clean:1` | `50.80%` / `47.44%` / `60.26` | `46.31%` / `52.27%` / `0.47` | — | `0.29%` / `0.28%` / `7.47` |
| `cal6_dv1_clean_100m` | **R1 Elig.** (`R1 C0@1232`) | `191` (`100.1M`) / `7.749e16` | `gsm8k:128,mbpp:24,tinygsm_clean:1` | `50.76%` / `47.40%` / `40.20` | `46.21%` / `52.17%` / `0.31` | — | `0.44%` / `0.43%` / `7.41` |
| `cal7_dv1_mg8_100m` | **R1 Elig.** (`R1 C0@1232`) | `191` (`100.1M`) / `7.749e16` | `gsm8k:128,mbpp:24,tinygsm_clean:1,magicoder:8` | `46.34%` / `44.60%` / `36.71` | `42.28%` / `49.19%` / `0.29` | `8.40%` / `5.82%` / `2.30` | `0.40%` / `0.40%` / `6.79` |
| `cal8_s0_c0_dv1_clean_150m` | **Excl. S0 Bench** (`S0 C0@2520`) | `286` (`149.9M`) / `1.160e17` | `gsm8k:128,mbpp:16,tinygsm_clean:1` | `50.80%` / `47.44%` / `60.26` | `46.31%` / `52.27%` / `0.47` | — | `0.29%` / `0.28%` / `7.47` |

*(Padding positions accounted for `2.57%–2.60%` of charged positions across `cal5..cal8`: `3.89M`, `2.59M`, `2.58M`, `3.89M`. Cumulative PT+SFT lineage FLOPs: `cal5 = 6.159e17`, `cal6/cal7 = 5.773e17`, `cal8 = 1.138e18`.)*

#### Table 4b.4b — `cal5..cal8` Evaluation, `dev_loss`, & Newly Exposed Error Breakdown (`0/3` R1 Lock-Gate Pass)

| Arm ID | `dev480` | `Δ vs R1 C0 s13` `[95% CI]` | `arith` | `gsm8k` | `py_math` | `mbpp` (`syn err`) | `dev_suite` | `dev_loss` (`gsm8k` / `py_syn`) | `arith` `cb` / `nc` / `nnf` / `wc` / `cor` | Arith Calc% (calls) | GSM8K Calc% | Lock Gate |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| *R1 `C0 s13` (ref)* | *17.97%* | *ref* | *10.00%* | *6.31%* | *52.67%* | *2.90%* *(1)* | *12.23%* | *0.3887* *(0.520 / 0.294)* | *39 / 65 / 18 / 11 / 15* *(+2 no_num)* | *28.00%* *(1.293)* | *100.00%* | *ref* |
| `cal5_dv1_clean_150m` | **21.08%** | `+3.11` `[-0.38, +6.54]` | `28.67%` | `6.31%` | `49.33%` | `0.00%` (`14`) | `11.96%` | `0.7696` (`1.036` / `0.940`) | **`0`** / `38` / **`54`** / `15` / `43` | `72.67%` (`1.273`) | `99.10%` | **FAIL** (`5/8`) |
| `cal6_dv1_clean_100m` | **20.31%** | `+2.34` `[-1.31, +5.85]` | `30.67%` | `9.01%` | `38.67%` | `2.90%` (`13`) | `9.50%` | `0.7219` (`0.960` / `0.919`) | **`0`** / `38` / **`50`** / `14` / `46` *(+1 inv, +1 no_num)* | `70.67%` (`1.327`) | `100.00%` | **FAIL** (`6/8`) |
| `cal7_dv1_mg8_100m` | **18.06%** | `+0.09` `[-3.57, +3.73]` | `27.33%` | `8.11%` | `35.33%` | `1.45%` (`12`) | `10.47%` | `0.6473` (`0.948` / `0.493`) | **`0`** / `25` / **`45`** / `38` / `41` *(+1 inv)* | `82.67%` (`1.673`) | `96.40%` | **FAIL** (`4/8`) |
| `cal8_s0_c0_dv1_clean_150m` *(S0 `2,520`-step)* | **21.53%** | `+3.56` `[-0.18, +7.35]` *(vs S0 `s15`: `-0.15` `[-4.29, +3.89]`)* | `28.67%` | `7.21%` | `47.33%` | `2.90%` (`14`) | `13.31%` | `0.7926` (`1.088` / `0.925`) | **`0`** / `14` / **`50`** / `43` / `43` | **`89.33%`** (`1.353`) | `96.40%` | **FAIL** (`6/8`, excl.) |

- **Key Findings from `cal5..cal8`:**
  1. **`code_block` Hijacking 100% Confirmed & Eliminated (`62–90 → 0/150`):** Removing `SmolTalk-Py` drove `arith code_block` to **`0/150` on all 4 arms** — including `cal7` with `Magicoder-Py:8` (`8.40%` tok share) — surging `arith_calc` from `10.67%–30.67%` to **`70.67%–89.33%`** and lifting `math/arithmetic` by `+17.33–20.67 pp` over R1 `C0 s13` (`mcnemar_p` `3e-6` to `2.22e-4`).
  2. **Newly Exposed `number_not_final` Overwrite Ceiling (`45–54/150`):** With `code_block` eliminated, `math/arithmetic` stalled at `27.33%–30.67%` (`41–46/150`) because **`45–54/150` (`30%–36%`)** failed as `number_not_final` (`cal5: 54`, `cal6: 50`, `cal7: 45`, `cal8: 50`). Inspection revealed **`89%–96%`** of these failures had **already computed the exact answer in the calculator** before emitting extra fabricated multi-step reasoning that overwrote the final `####` value — directly linked to extreme `final_gsm8k` over-repetition (`36.71–60.26` realized epochs, `46.34%–50.80%` tok share).
  3. **`code/mbpp_easy` Collapse (`0.00%–2.90%`, `12–14` Syntax Errors) & `100M` `python_math` Drop:** Without synthetic Python (`cal5`/`cal6`/`cal8`), `dev_loss[python_synth]` jumped from `0.294` (`R1 C0 s13`) to `0.919–0.940` and `mbpp_easy` collapsed to `0.00%–2.90%` (`0–2/69`, with `12–14` syntax errors across `cal5..cal8` vs `5–9` in `cal1..cal4` and `1` in `R1 C0 s13`). Cutting SFT tokens to `100M` (`cal6`/`cal7`) also depressed `code/python_math` to `35.33%–38.67%` (`-14.00` to `-17.33 pp` vs `s13`, `mcnemar_p = 0.0019` / `0.0003`), and adding `Magicoder-Py:8` at `100M` (`cal7`) improved `dev_loss[python_synth]` (`0.493`) without rescuing `mbpp_easy` (`1.45%`, `1/69`).
  4. **PT-Horizon Control (`cal8`, `2,520`-step `lossless` → `21.53%`):** Doubling PT compute from `5.0e17` (`cal5`, `21.08%`) to `1.022e18` (`cal8`, `21.53%`) yielded only `+0.45 pp` (`-0.15 pp` vs Stage 0 `C0 lossless s15` `21.68%`, and far below Stage 0 `bestfit s15` `27.76%` and historical `data_v1` `31.58%`) while hitting the exact same `50/150` `number_not_final` overwrite and `14`-syntax-error `mbpp_easy` (`2.90%`) failure modes — proving the bottleneck is **SFT data/exposure balance**, not PT horizon.

### 4b.5 Current Program Status (`phase_c_reprobe_status = held_zero_cal_arms_passed_lock_gate`)
- **All 11 `5.0e17` PT bases preserved on disk** on RCP (`C0`, `C1`, `C2`, `C3`, `C4`, `C6`, `C11`, `Alt-hd64` from R1 + `C5`, `C9`, `C8` from R1.5; **`76G / 150G`** workspace storage used).
- **Zero architectures eliminated yet** (`r2_launch_status = "held"`).
- **Phase C (`11`-base SFT re-probe) held cleanly** (`auto_proceed_phase_c = false`, `selected_s_bal = null`) pending independent root-cause and strategy review to resolve both (1) `number_not_final` calculator-answer overwriting under heavy `final_gsm8k` repetition and (2) `code/mbpp_easy` + `code/python_math` preservation without re-introducing `SmolTalk-Py`'s conversational `code_block` hijacking.

---

## 4c. Phase 3c: Stage A Round 1.5c/d — `cal9..cal14`, Complete 11-Architecture Balanced Screen (`r15_summary.json`), & Stage 0 Packing Check

Following the R1.5a/b hold, Round 1.5c/d executed three sequential stages on `1× NVIDIA H100 80GB HBM3` workers with full native `scripts.diagnostics` receipt instrumentation (`sft_exposure.json`, `telemetry_summary.json`, `official_eval_receipt.json` strictly on `panel=development`, and `paired-eval` JSONs): **(i)** Wave 1 v3 low-budget / low-LR calibration (`cal9..cal12`), **(ii)** Wave 1 v4 `150M` lock calibration (`cal13..cal14`) plus matched Stage 0 `cal13` PT-SNR & packing checks (`S0_lossless`, `S0_bestfit`), and **(iii)** Wave 2 complete 11-architecture balanced screen under locked `cal13` plus post-SFT `loop-probe` on `C5` and `C9`.

### 4c.1 `C0` SFT Balance Calibration Round 3 (`cal9..cal12`, `c0_cal_v3_summary.json`, `0/4` Lock-Gate Pass)

Wave 1 v3 tested whether shrinking total SFT tokens (`75M` / `44M` / `25M`) and lowering `init_lr_frac` (`0.15` on `cal9..cal11`, `0.20` on `cal12`) could curb `final_gsm8k` over-repetition (`8.04–12.18` realized epochs vs `36.71–60.26` in `cal5..cal8`) while pairing `Magicoder-Py` (`cal9`/`cal10`/`cal12`) or sub-1-epoch `SmolTalk-Py:0.85` (`cal11`) on `stageA_r1_C0_5e17_lossless_s42:1232` (`bs=512`, `load_optimizer=0`, `warmup_ratio=0.05`). **Pre-registered lock-gate thresholds (`0/4` passed, `auto_proceed_wave2 = false`):** `dev480_overall >= 23.0%`, `arith_calc >= 70.0%` & `arith_cb <= 10`, `math/arithmetic >= 35.0%` & `arith_nnf <= 35`, `math/gsm8k_easy >= 6.0%` & `dev_loss[gsm8k] <= 0.80`, `code/mbpp_easy >= 3/69` (`4.34%`) & `mbpp_syn <= 8`, and arm-specific `code/python_math >= {40% (cal9/cal11), 36% (cal10), 28% (cal12)}`.

#### Table 4c.1a — `cal9..cal12` Recipes & Exact `--sft-exposure` Shares / Realized Epochs

| Arm ID | Steps (`Tok`) / `lr` | SFT FLOPs (`Total`) | Mixture (`weights`) | `gsm8k` (`tok%` / `tgt%` / `ep`) | `tinygsm_clean` (`tok%` / `tgt%` / `ep`) | `magicoder_py` (`tok%` / `tgt%` / `ep`) | `smoltalk_py` (`tok%` / `tgt%` / `ep`) | `mbpp` (`tok%` / `tgt%` / `ep`) |
|---|---:|---:|---|---|---|---|---|---|
| `cal9_75m_mg55_lr015` | `143` (`75.0M`) / `0.15` | `5.802e16` (`5.579e17`) | `gsm8k:16,mbpp:14,tinygsm_clean:0.38,magicoder:5.5` | `20.25%` / `19.58%` / `12.02` | `56.13%` / `65.57%` / `0.29` | `20.22%` / `14.04%` / `4.13` | — | `0.82%` / `0.81%` / `10.48` |
| `cal10_44m_mg34_lr015` | `84` (`44.0M`) / `0.15` | `3.408e16` (`5.339e17`) | `gsm8k:16,mbpp:14,tinygsm_clean:0.18,magicoder:3.4` | `32.91%` / `32.68%` / `11.45` | `42.96%` / `51.53%` / `0.13` | `20.28%` / `14.46%` / `2.44` | — | `1.31%` / `1.33%` / `9.88` |
| `cal11_75m_sm085_lr015` | `143` (`75.0M`) / `0.15` | `5.802e16` (`5.579e17`) | `gsm8k:16,mbpp:14,tinygsm_clean:0.36,magicoder:4.2,smoltalk:0.85` | `20.53%` / `19.62%` / `12.18` | `53.85%` / `62.15%` / `0.27` | `15.65%` / `10.75%` / `3.20` | **`6.58%` / `6.67%` / `0.65`** | `0.83%` / `0.81%` / `10.60` |
| `cal12_25m_mg20_lr020` | `48` (`25.2M`) / `0.20` | `1.947e16` (`5.193e17`) | `gsm8k:12,mbpp:14,tinygsm_clean:0.09,magicoder:2` | `40.42%` / `40.72%` / `8.04` | `35.24%` / `42.89%` / `0.06` | `19.61%` / `14.15%` / `1.34` | — | `2.17%` / `2.24%` / `9.25` |

*(Padding positions accounted for `2.54%–2.58%` of charged positions across `cal9..cal12`: `1.93M`, `1.12M`, `1.92M`, `0.64M`; assistant targets: `45.60M`, `26.08M`, `46.15M`, `14.68M`.)*

#### Table 4c.1b — `cal9..cal12` Evaluation, `dev_loss`, & `math/arithmetic` Error Breakdown (`0/4` Lock-Gate Pass)

| Arm ID | `dev480` | `Δ vs R1 C0 s13` `[95% CI]` | `arith` | `gsm8k` | `py_math` | `mbpp` (`syn err`) | `dev_suite` | `dev_loss` (`gsm8k` / `py_syn`) | `arith` `cb` / `nc` / `nnf` / `wc` / `cor` | Arith Calc% (calls) | GSM8K Calc% | Lock Gate |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| *R1 `C0 s13` (ref)* | *17.97%* | *ref* | *10.00%* | *6.31%* | *52.67%* | *2.90%* *(1)* | *12.23%* | *0.3887* *(0.520 / 0.294)* | *39 / 65 / 18 / 11 / 15* *(+2 no_num)* | *28.00%* *(1.293)* | *100.00%* | *ref* |
| `cal11_75m_sm085_lr015` | **14.30%** | `-3.67` `[-7.18, -0.20]` | `13.33%` | `5.41%` | `32.67%` | **`5.80%`** (`5`) | `7.71%` | `0.4713` (`0.668` / `0.307`) | **`1`** / `43` / `46` / `40` / `20` | `69.33%` (`1.680`) | `97.30%` | **FAIL** (`1/6`) |
| `cal12_25m_mg20_lr020` | **13.63%** | `-4.34` `[-7.97, -0.73]` | `29.33%` | `3.60%` | `18.67%` | `2.90%` (`7`) | `3.80%` | `0.4178` (`0.511` / `0.435`) | **`0`** / `18` / **`70`** / `18` / `44` | `86.67%` (`10.293`) | `98.20%` | **FAIL** (`1/6`) |
| `cal9_75m_mg55_lr015` | **12.02%** | `-5.95` `[-9.50, -2.45]` | `11.33%` | `4.50%` | `29.33%` | `2.90%` (`8`) | `7.42%` | `0.5033` (`0.672` / `0.474`) | `2` / `36` / `56` / `38` / `17` *(+1 no_num)* | `74.00%` (`1.660`) | `100.00%` | **FAIL** (`1/6`) |
| `cal10_44m_mg34_lr015` | **11.96%** | `-6.01` `[-9.55, -2.46]` | `21.33%` | `3.60%` | `20.00%` | `2.90%` (`9`) | `3.68%` | `0.4417` (`0.563` / `0.435`) | **`0`** / `43` / `46` / `28` / `32` *(+1 inv)* | `70.00%` (`3.507`) | `99.10%` | **FAIL** (`1/6`) |

- **Key Takeaways from `cal9..cal12`:**
  1. **Shrinking SFT (`75M/44M/25M`) & Lowering LR (`0.15`) Crushed `dev480` (`11.96%–14.30%`):** Every arm regressed significantly below `R1 C0 s13` (`-3.67` to `-6.01 pp`, all four 95% CIs strictly negative), with severe undertraining on `code/python_math` (`18.67%–32.67%` vs `52.67%`) and `dev_suite` (`3.68%–7.71%`).
  2. **Low `final_gsm8k` Epochs Did NOT Cure `number_not_final`:** Cutting `final_gsm8k` to `8.04–12.18` epochs still produced `46–70/150` `nnf` errors — peaking at **`70/150`** (`10.293` calc calls/answer) on `cal12` (`25M`, `8.04` ep).
  3. **Breakthrough Diagnostic (`cal11` Sub-1-Epoch `SmolTalk-Py`):** Adding `SmolTalk-Py:0.85` at **`0.65` realized epochs (`6.58%` tok share)** cleanly lifted `code/mbpp_easy` to **`5.80%` (`4/69`, `syn=5`)** — the sole arm passing the MBPP gate — and dropped `dev_loss[python_synth]` from `0.4744` (`cal9`) to `0.3068`, while keeping `arith code_block = 1/150` (`+2.28 pp` `[-0.86, +5.47]` over `cal9`). This unlocked the `150M` recipe design in `cal13..cal14`.

### 4c.2 `C0` `150M` Lock Calibration (`cal13..cal14`) & Stage 0 Packing Check (`c0_cal_v4_summary.json`)

Wave 1 v4 (`stageA_r15d_step1_150m_lock_and_stage0_check`) restored the full `150M`-token (`286`-step, `lr=0.20`) SFT horizon while combining `final_gsm8k:{128,96}` with sub-1-epoch `SmolTalk-Py:1.5` (`0.67` / `0.77` ep) and `Magicoder-Py:2` (`0.90` / `1.01` ep), and immediately ran the locked `cal13` recipe on Stage 0's two `2,520`-step `1.022e18` PT bases (`stage0_c0_anchor_lossless_s42` and `stage0_c0_anchor_bestfit_s42`; `eligible_for_s_bal = false`). **Primary thresholds:** `arith_calc >= 65%`, `arith_cb <= 10`, `math/arithmetic >= 25%`, `math/gsm8k_easy >= 5%`, `code/python_math >= 42%`, `code/mbpp_easy >= 2/69`.

#### Table 4c.2a — `cal13..cal14` & Stage 0 `cal13` Recipes and Exact `--sft-exposure` (`bs=512`, `lr=0.20`, `286` steps, `149.9M` tok)

| Arm ID | Eligibility / Parent (`@Step`) | SFT FLOPs (`Total`) | Mixture (`weights`) | `gsm8k` (`tok%` / `tgt%` / `ep`) | `tinygsm_clean` (`tok%` / `tgt%` / `ep`) | `smoltalk_py` (`tok%` / `tgt%` / `ep`) | `magicoder_py` (`tok%` / `tgt%` / `ep`) | `mbpp` (`tok%` / `tgt%` / `ep`) |
|---|---|---:|---|---|---|---|---|---|
| **`cal13_150m_g128_sm15_mg2`** | **R1 Elig. (Selected)** (`R1 C0@1232`) | `1.160e17` (`6.159e17`) | `gsm8k:128,mbpp:16,tinygsm_clean:1,smoltalk:1.5,magicoder:2` | `47.87%` / `45.12%` / `56.78` | `43.63%` / `49.71%` / `0.44` | `3.41%` / `3.40%` / `0.67` | `2.22%` / `1.50%` / `0.90` | `0.28%` / `0.28%` / `7.13` |
| `cal14_150m_g96_sm15_mg2` | **R1 Elig.** (`R1 C0@1232`) | `1.160e17` (`6.159e17`) | `gsm8k:96,mbpp:16,tinygsm_clean:1,smoltalk:1.5,magicoder:2` | `40.98%` / `38.20%` / `48.60` | `49.74%` / `56.02%` / `0.51` | `3.90%` / `3.82%` / `0.77` | `2.48%` / `1.65%` / `1.01` | `0.32%` / `0.30%` / `8.02` |
| `s0_lossless_cal13` | **Excl. S0 Check** (`S0 lossless@2520`) | `1.160e17` (`1.138e18`) | *(identical to `cal13`)* | `47.87%` / `45.12%` / `56.78` | `43.63%` / `49.71%` / `0.44` | `3.41%` / `3.40%` / `0.67` | `2.22%` / `1.50%` / `0.90` | `0.28%` / `0.28%` / `7.13` |
| `s0_bestfit_cal13` | **Excl. S0 Check** (`S0 bestfit@2520`) | `1.160e17` (`1.138e18`) | *(identical to `cal13`)* | `47.87%` / `45.12%` / `56.78` | `43.63%` / `49.71%` / `0.44` | `3.41%` / `3.40%` / `0.67` | `2.22%` / `1.50%` / `0.90` | `0.28%` / `0.28%` / `7.13` |

*(Padding positions: `3,880,987` [`2.59%`] and assistant targets `93,529,752` identically on `cal13` and both Stage 0 runs; `3,879,239` [`2.59%`] and `94,603,209` on `cal14`.)*

#### Table 4c.2b — `cal13..cal14` & Stage 0 `cal13` Evaluation, `dev_loss`, & `math/arithmetic` Error Breakdown

| Arm ID | `dev480` | `Δ vs R1 C0 s13` `[95% CI]` | `Δ vs cal13` `[95% CI]` | `arith` | `gsm8k` | `py_math` | `mbpp` (`syn err`) | `dev_suite` | `dev_loss` (`gsm8k` / `py_syn`) | `arith` `cb` / `nc` / `nnf` / `wc` / `cor` | Arith Calc% (calls) | GSM8K Calc% | Primary / Fallback |
|---|---:|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|
| *R1 `C0 s13` (ref)* | *17.97%* | *ref* | *-1.07* *[-4.43, +2.29]* | *10.00%* | *6.31%* | *52.67%* | *2.90%* *(1)* | *12.23%* | *0.3887* *(0.520 / 0.294)* | *39 / 65 / 18 / 11 / 15* *(+2 no_num)* | *28.00%* *(1.293)* | *100.00%* | *ref* |
| **`cal13_150m_g128_sm15_mg2`** | **19.04%** | `+1.07` `[-2.29, +4.43]` | `ref` | `14.00%` | `9.91%` | `49.33%` | `2.90%` (`4`) | `12.12%` | `0.6580` (`1.023` / `0.293`) | **`2`** / `38` / `51` / `36` / `21` *(+1 inv, +1 no_num)* | **`70.00%`** (`1.320`) | `99.10%` | `5/6` / **PASS (Selected)** |
| `cal14_150m_g96_sm15_mg2` | **17.64%** | `-0.32` `[-3.70, +3.07]` | `-1.39` `[-4.91, +2.08]` | `14.00%` | `9.01%` | `44.67%` | `2.90%` (`11`) | `12.04%` | `0.6450` (`0.990` / `0.291`) | **`20`** / `25` / `27` / `55` / `21` *(+2 inv)* | `68.00%` (`1.420`) | `98.20%` | `4/6` / **FAIL** |
| `s0_lossless_cal13` *(S0 `1.022e18`)* | **21.91%** | `+3.94` `[+0.36, +7.48]` | **`+2.87`** `[-1.11, +6.93]` | `27.33%` | `4.50%` | `50.00%` | `5.80%` (`4`) | `13.40%` | `0.6760` (`1.076` / `0.270`) | **`0`** / `28` / **`55`** / `26` / `41` | `79.33%` (`1.393`) | `96.40%` | `5/6` / **PASS** *(excl.)* |
| **`s0_bestfit_cal13`** *(S0 `1.022e18`)* | **23.29%** | **`+5.32`** `[+1.60, +9.09]` | **`+4.25`** `[+0.11, +8.34]` | **`32.67%`** | **`10.81%`** | `45.33%` | `4.35%` (`7`) | **`14.15%`** | `0.6727` (`1.061` / `0.269`) | `9` / `29` / **`19`** / `43` / `49` *(+1 inv)* | `75.33%` (`1.140`) | `99.10%` | **`6/6` PASS** *(excl.)* |

- **Lock Selection & Stage 0 Packing Findings:**
  1. **`cal13_150m_g128_sm15_mg2` Selected (`selection_tier = "tier2_antistall_fallback"`, `auto_proceed_step3 = true`):** `cal13` passed `5/6` primary checks (missing only `math/arithmetic >= 25%` at `14.00%`) and was the sole eligible arm passing anti-confound fallback (`cb=2`, `arith_calc=70.00%`, `py_math=49.33%`, `gsm8k=9.91%`, `mbpp=2.90%` with `syn` slashed from `14` in `cal5` → `4`, and `dev_loss[py_syn]=0.2932` matching `s13`). Lowering `gsm8k` weight from `128 → 96` (`cal14`) immediately re-triggered `cb=20` and `mbpp syn=11` (`17.64%`, `-1.39 pp` vs `cal13`).
  2. **Positive PT-Scaling SNR (`S0_lossless` vs `R1 C0` under `cal13`):** Doubling `C0` `lossless` PT compute (`5.0e17 → 1.022e18`) lifted `dev480` by **`+2.87 pp` (`19.04% → 21.91%`, 95% CI `[-1.11, +6.93]`)**, driven by `math/arithmetic` (`14.00% → 27.33%`, `+13.33 pp`, `mcnemar_p = 0.0066`), `code/mbpp_easy` (`2.90% → 5.80%`, `4/69`), and `cb=0` (`calc=79.33%`), though `nnf` persisted at `55/150` and `gsm8k_easy` dipped to `4.50%` (`5/111`, the sole primary check missed at `5/6`).
  3. **Decisive `bos_bestfit` Packing Advantage (`S0_bestfit` vs `S0_lossless`):** Under identical `cal13` SFT, **`S0_bestfit` hit `23.29%` (`6/6` primary pass; `+4.25 pp` vs `R1 C0` `[+0.11, +8.34]`; `+1.38 pp` over `S0_lossless` `[-2.68, +5.31]`, with a statistically significant math-family gain of `+5.82 pp` `[+0.12, +11.50]` vs code `-3.06 pp` `[-8.74, +2.57]`)**, lifting **`math/gsm8k_easy` from `4.50%` (`5/111`) → `10.81%` (`12/111`, `+6.31 pp`)** and `math/arithmetic` from `27.33% → 32.67%` (`49/150`) while **cutting `arith number_not_final` from `55 → 19` (`-65.5%`)** — despite worse `pt_val_bpb` (`1.2320` vs `1.1406`). Replicating Stage 0 `s15`'s bestfit margin under a clean single-stage SFT makes `bos_bestfit` vs `lossless` a first-order R2/Stage B.2 question.

### 4c.3 Complete 11-Architecture Stage A R1.5 Balanced Leaderboard (`r15_summary.json`, `5.0e17` PT, `cal13` `150M` SFT, Seed 42)

All 11 preserved `5.0e17` PT bases (`lossless`, `w_0 32/28.5/7.5/32`, seed `42`) were re-probed with locked `cal13_150m_g128_sm15_mg2` (`286` steps, `149,946,368` charged tokens, `93,529,752` assistant targets, `3,880,987` padding — **verified byte-identical `sft_exposure_summary` across all 11 architectures and both Stage 0 runs**; `0` overflow skips and `0` over-allowance outputs across all 13 runs).

#### Table 4c.3a — 11-Architecture Balanced Screen Leaderboard, Compute, & Language-Model / Eval Metrics (`r15_summary.json`)

| Rank (`R1`) | Arm | `dev480` | `Δ vs C0` `[95% CI]` *(native parity)* | `Δ vs R1 s13` `[95% CI]` | `dev_suite` | `dev_loss` (`gsm8k`) | `pt_val_bpb` | PT Steps (`PT FLOPs`) | SFT FLOPs | Total FLOPs (`% B`) |
|---:|---|---:|---|---|---:|---:|---:|---:|---:|---:|
| **1** (`#7`) | **`C11`** | **26.98%** | **`+7.94` `[+3.82, +12.14]`** | **`+10.93` `[+7.42, +14.40]`** | `12.93%` | `0.6616` (`1.039`) | `1.1933` | `1,232` (`4.9985e17`) | `1.1604e17` | `6.1588e17` (`20.53%`) |
| **2** (`#4`) | **`Alt-hd64`** | **23.90%** | **`+4.86` `[+0.80, +8.95]`** | **`+5.25` `[+1.48, +9.00]`** | **`14.46%`** | **`0.6465`** (`1.003`) | `1.1940` | `1,232` (`4.9985e17`) | `1.1604e17` | `6.1589e17` (`20.53%`) |
| **3** (`#2`) | **`C1`** | **23.25%** | **`+4.22` `[+0.25, +8.14]`** | `+1.52` `[-2.68, +5.71]` | `12.21%` | `0.6584` (`1.034`) | `1.1897` | `1,318` (`4.9996e17`) | `1.0849e17` | `6.0845e17` (`20.28%`) |
| **4** (`new`) | **`C5`** | **22.90%** | `+3.86` `[-0.16, +7.82]` | — | `12.00%` | `0.6647` (`1.045`) | `1.2032` | `1,232` (`4.9985e17`) | `1.1604e17` | `6.1588e17` (`20.53%`) |
| **5** (`new`) | **`C8`** | **21.64%** | `+2.61` `[-1.65, +6.90]` | — | `12.93%` | `0.6822` (`1.091`) | **`1.1849`** | **`1,909`** (`4.9982e17`) | **`7.4881e16`** | **`5.7470e17` (`19.16%`)** |
| **6** (`#1`) | **`C4`** | **20.21%** | `+1.18` `[-2.63, +4.87]` | `-1.65` `[-5.89, +2.38]` | `11.27%` | `0.6525` (`1.014`) | `1.1948` | `1,232` (`4.9985e17`) | `1.1604e17` | `6.1588e17` (`20.53%`) |
| **7** (`#6`) | **`C2`** | **20.19%** | `+1.16` `[-2.57, +4.85]` | `+3.35` `[-0.03, +6.75]` | `12.54%` | `0.6650` (`1.039`) | `1.1939` | `1,312` (`4.9985e17`) | `1.0896e17` | `6.0881e17` (`20.29%`) |
| **8** (`new`) | **`C9`** | **19.18%** | `+0.14` `[-3.81, +4.00]` | — | `10.14%` | `0.6667` (`1.050`) | `1.2133` | `1,232` (`4.9985e17`) | `1.1604e17` | `6.1588e17` (`20.53%`) |
| **9** (`#5`) | **`C0`** *(ctrl)* | **19.04%** | `ref` | `+1.07` `[-2.29, +4.43]` | `12.12%` | `0.6580` (`1.023`) | `1.1938` | `1,232` (`4.9985e17`) | `1.1604e17` | `6.1588e17` (`20.53%`) |
| **10** (`#8`) | **`C6`** | **17.90%** | `-1.14` `[-5.03, +2.65]` | **`+4.05` `[+0.46, +7.63]`** | `10.55%` | `0.6648` (`1.040`) | `1.1929` | `1,232` (`4.9985e17`) | `1.1604e17` | `6.1589e17` (`20.53%`) |
| **11** (`#3`) | **`C3`** | **15.88%** | `-3.16` `[-6.86, +0.50]` | **`-3.73` `[-7.37, -0.19]`** | `11.69%` | `0.6532` (`1.022`) | `1.1985` | `1,329` (`4.9975e17`) | `1.0755e17` | `6.0729e17` (`20.24%`) |
| *S0 ref* | *`S0_bestfit`* | *23.29%* | *`+4.25` `[+0.11, +8.34]`* | *—* | *14.15%* | *0.6727* *(1.061)* | *1.2320* | *2,520* *(1.0224e18)* | *1.1604e17* | *1.1385e18* *(37.95%)* |
| *S0 ref* | *`S0_lossless`* | *21.91%* | *`+2.87` `[-1.11, +6.93]`* | *—* | *13.40%* | *0.6760* *(1.076)* | *1.1406* | *2,520* *(1.0224e18)* | *1.1604e17* | *1.1385e18* *(37.95%)* |

*(SFT wall times on `1× H100` across the 11 R1.5 arms: `380s` [`C8`] to `517s` [`C1`], plus `S0_lossless = 492s` and `S0_bestfit = 524s`; total eval wall times `145s–247s` across all 13 runs. Exact `dev_suite_overall`: `C8 = 0.129316` [#2] vs `C11 = 0.129274` [#3]. Native `scripts.diagnostics paired-eval` receipts match the stratified item bootstrap above to `<= 1e-6` on `macro_delta` and `0.000000` on `macro_ci95` across all 10 non-`C0` arms and both Stage 0 references.)*

#### Table 4c.3b — 11-Architecture `dev480` Subset Breakdown & `math/arithmetic` Error / Calculator Diagnostics (`n=150` arith, `n=111` gsm8k, `n=150` py_math, `n=69` mbpp)

| Rank | Arm | `math/arith` | `math/gsm8k` | `code/py_math` | `code/mbpp` (`syn err`) | `arith` `cb` / `nc` / `nnf` / `wc` / `cor` | Arith Calc% (calls/ans) | GSM8K Calc% (calls/ans) |
|---:|---|---:|---:|---:|---:|---|---:|---:|
| **1** | **`C11`** | **`45.33%`** (`68`) | `7.21%` (`8`) | `46.67%` (`70`) | **`8.70%`** (`6`, `syn=7`) | **`0`** / `35` / `25` / `22` / **`68`** | **`76.67%`** (`1.247`) | `98.20%` (`2.847`) |
| **2** | **`Alt-hd64`** | `30.67%` (`46`) | **`9.91%`** (`11`) | **`50.67%`** (`76`) | `4.35%` (`3`, `syn=3`) | **`17`** / `40` / `16` / `30` / `46` | `58.67%` (`0.813`) | `98.20%` (`2.730`) |
| **3** | **`C1`** | `34.67%` (`52`) | `8.11%` (`9`) | `47.33%` (`71`) | `2.90%` (`2`, `syn=5`) | `1` / `47` / `23` / `27` / `52` | `66.00%` (`0.980`) | `99.10%` (`2.685`) |
| **4** | **`C5`** | `29.33%` (`44`) | **`9.91%`** (`11`) | `48.00%` (`72`) | `4.35%` (`3`, `syn=12`) | `2` / `35` / `41` / `27` / `44` | `72.67%` (`1.293`) | `96.40%` (`2.622`) |
| **5** | **`C8`** | `25.33%` (`38`) | `7.21%` (`8`) | `45.33%` (`68`) | **`8.70%`** (`6`, `syn=6`) | **`20`** / `38` / `31` / `23` / `38` | `63.33%` (`0.860`) | `98.20%` (`2.712`) |
| **6** | **`C4`** | `27.33%` (`41`) | `5.41%` (`6`) | `46.67%` (`70`) | `1.45%` (`1`, `syn=7`) | `2` / `37` / `27` / `43` / `41` | `72.67%` (`1.073`) | `97.30%` (`2.793`) |
| **7** | **`C2`** | `26.00%` (`39`) | `7.21%` (`8`) | `44.67%` (`67`) | `2.90%` (`2`, `syn=10`) | **`14`** / `61` / `17` / `12` / `39` | `43.33%` (`0.947`) | `100.00%` (`2.775`) |
| **8** | **`C9`** | `26.67%` (`40`) | `1.80%` (`2`) | `45.33%` (`68`) | `2.90%` (`2`, `syn=5`) | **`49`** / `31` / `12` / `9` / `40` | `39.33%` (`0.500`) | `96.40%` (`2.847`) |
| **9** | **`C0`** | `14.00%` (`21`) | **`9.91%`** (`11`) | `49.33%` (`74`) | `2.90%` (`2`, `syn=4`) | `2` / `38` / `51` / `36` / `21` | `70.00%` (`1.320`) | `99.10%` (`2.820`) |
| **10** | **`C6`** | `19.33%` (`29`) | **`9.91%`** (`11`) | `38.00%` (`57`) | `4.35%` (`3`, `syn=7`) | `5` / `35` / **`65`** / `15` / `29` | `70.67%` (`1.227`) | `98.20%` (`2.721`) |
| **11** | **`C3`** | `13.33%` (`20`) | `4.50%` (`5`) | `41.33%` (`62`) | `4.35%` (`3`, `syn=7`) | **`28`** / **`78`** / `8` / `16` / `20` | **`27.33%`** (`0.420`) | `99.10%` (`2.604`) |

*(Remaining `math/arithmetic` errors: `invalid_expression`: `C9=1`, `C0=1`; `no_number`: `Alt-hd64=1`, `C5=1`, `C2=7`, `C9=8`, `C0=1`, `C6=1`; `over_allowance=0` and `text_differs=0` across all 11 arms.)*

- **Post-SFT `loop-probe` on `C5` & `C9` (`c5_sft_loop_probe.json`, `c9_sft_loop_probe.json`, `8` frozen `dev_holdout` examples, `796` valid targets):** Both weight-tied checkpoints passed `two_pass_stock_parity = true` (`max_abs_logit_error = 0.0`, `status = "ok"`) and **amplified** their second-pass target-NLL gains after `cal13` SFT (`second_pass_effect = "improved_frozen_target_nll"`):
  - **`C5` SFT** (`sft:stageA_r1_C5_5e17_lossless_s42_cal13_150m_g128_sm15_mg2:286`): **`ΔNLL = -1.199`** (`-1.198713`, range `[-1.663, -0.588]`, deepened from post-PT `-0.892`), `wrong → correct = 213` vs `correct → wrong = 17` (`+196` net top-1 gains, vs `+134` post-PT), `277` argmax flips, `second_pass_delta_rms = 8.481` mean (`[8.124, 9.049]`), `max_abs_log_prob_change = 23.279`.
  - **`C9` SFT** (`sft:stageA_r1_C9_5e17_lossless_s42_cal13_150m_g128_sm15_mg2:286`): **`ΔNLL = -3.400`** (`-3.399919`, range `[-5.188, -1.895]`, deepened from post-PT `-2.604`), `wrong → correct = 375` vs `correct → wrong = 16` (`+359` net top-1 gains, vs `+241` post-PT), `467` argmax flips, `second_pass_delta_rms = 8.276` mean (`[7.785, 8.787]`), `max_abs_log_prob_change = 25.875`.
- **Headline Scientific Findings:**
  1. **Massive Rank Inversion (`R1 s13` → `R1.5 cal13`) & Three Statistically Significant Winners Over `C0` (`#9 19.04%`):**
     - **`#1 C11` (`laplacian=3`, `26.98%`, `+7.94 pp` `[+3.82, +12.14]` vs `C0`):** Jumped from **R1 `#7` (`16.05%`) → R1.5 `#1` (`26.98%`, `+10.93 pp` vs R1 `s13`)** — surpassing even `S0_bestfit` (`23.29%`) trained on `2×` PT FLOPs — via `#1 math/arithmetic` (`45.33%`, `+31.33 pp` vs `C0`, `mcnemar_p = 2.05e-9`, `cb=0`), `#1-tie code/mbpp_easy` (`8.70%`, `6/69`), and `#3 dev_suite` (`12.93%`).
     - **`#2 Alt-hd64` (`head_dim=64`, `23.90%`, `+4.86 pp` `[+0.80, +8.95]` vs `C0`):** Rose from **R1 `#4` → R1.5 `#2`** while sweeping **`#1 dev_suite` (`14.46%`)**, **`#1 dev_loss` (`0.6465`)**, **`#1 code/python_math` (`50.67%`)**, and **`#1-tie math/gsm8k_easy` (`9.91%`)** despite `17/150` residual `arith code_block`.
     - **`#3 C1` (`16×640`, `23.25%`, `+4.22 pp` `[+0.25, +8.14]` vs `C0`):** Only architecture in the top 3 across *both* R1 (`#2`, `21.73%`) and R1.5 (`#3`, `23.25%`), pairing `#2 pt_val_bpb` (`1.1897`) with `#2 math/arithmetic` (`34.67%`, `cb=1`).
     - **`#4 C5` (`--shared-depth`, `22.90%`, `+3.86 pp` `[-0.16, +7.82]`) & `#5 C8` (`10×640`, `21.64%`, `+2.61 pp` `[-1.65, +6.90]`):** Both R1.5 fair-chance admissions outranked `C0` (`#9`), `C4` (`#6`), `C2` (`#7`), `C6` (`#10`), and `C3` (`#11`). `C8` held **`#1 pt_val_bpb` (`1.1849`)**, **`#1-tie mbpp_easy` (`8.70%`, `6/69`)**, `#2 dev_suite` (`12.9316%`), and the **lowest lineage compute (`19.16% B`)** despite `20/150` residual `arith code_block`.
     - **Former R1 Leaders Reversed:** R1 `#1 C4` (`SwiGLU`) dropped to `#6` (`20.21%`) and R1 `#3 C3` (`GQA kv=2`) fell to **`#11` (`15.88%`, `-3.16 pp` vs `C0`, `-3.73 pp` vs R1 `s13`)** under severe arithmetic calculator drop (`27.33%`, `cb=28, nc=78`). Gate-saturated `C6` stayed near the bottom at `#10` (`17.90%`, `nnf=65`).
  2. **Residual Architecture-Dependent `code_block` Hijacking:** Even with `SmolTalk-Py` capped at `0.67` realized epochs (`3.41%` tok share), `math/arithmetic` `code_block` hijacking persisted unevenly across architectures: **`C9: 49`, `C3: 28`, `C8: 20`, `Alt-hd64: 17`, `C2: 14`** (vs `C11: 0`, `C1: 1`, `C0/C4/C5: 2`, `C6: 5`). Thus both `Alt-hd64` (`#2`) and `C8` (`#5`) still retain unrecovered arithmetic upside, and architecture-specific prompt-format sensitivity must be accounted for in Stage B SFT.

### 4c.4 Native Toolkit Receipts Integration & Program Status (`r2_launch_status = held_pending_inter_round_review`)

- **End-to-End Native `scripts.diagnostics` Provenance:** Every Wave 1 (`cal9..cal14`, `s0_{lossless,bestfit}_cal13`) and Wave 2 (`11`-architecture R1.5 screen) run now emits full native receipts:
  - `sft_exposure.json` (`chat_sft --sft-exposure`): exact per-lane tokens, assistant targets, realized epochs, unique conversations, and padding (verified identical across all 13 `cal13` runs).
  - `telemetry_summary.json` (`scripts.diagnostics telemetry-summary`): `status = "ok"` across all runs, `0` sampled overflow skips, warmup vs steady-state throughput and measured loss logged.
  - `official_eval_receipt.json` (`scripts.diagnostics official-eval`): executed **strictly on `panel=development`** (`$MAIN_ARM/base/dev_panel_480_official/development`, `partition` manifest `$MAIN_ARM/base/dev_panel_480_official/manifest.json`, `panel_sha256 = ceb8f2648d369e0a42609f1db6a56dda2a738e9920e810879e7d9eae7abbb867`, `status = "ok"`, `0` over-allowance outputs; the 158-item sealed audit partition remains 100% untouched).
  - `paired-eval` JSONs (`paired_eval/{wave1,wave1_v4,wave2}/paired_eval_*.json`): `status = "ok"` across all contrasts, matching stratified item bootstrap (`seed 8128`, `10,000` draws) to `<= 1e-6` on `macro_delta` and exact `0.000000` on `macro_ci95`.
  - Post-SFT `loop-probe` receipts (`c5_sft_loop_probe.json`, `c9_sft_loop_probe.json`): `status = "ok"`, `two_pass_stock_parity = true`, `max_abs_logit_error = 0.0`.
- **Current Storage & Decision Hold:**
  - **All 11 `5.0e17` R1/R1.5 PT bases + both Stage 0 PT bases (`anchor_lossless`, `anchor_bestfit`) preserved on disk** on RCP (**`88G / 150G`** workspace storage used).
  - **Stage A Round 2 launch held (`r2_launch_status = "held_pending_inter_round_review"`):** Zero irreversible architecture cuts executed yet; awaiting independent inter-round review to lock the R2 (`1.022e18` PT, paired seeds) candidate set, composition choices, and `lossless` vs `bos_bestfit` PT packing policy.

---

## 4d. Phase 4: Stage A Round 2 — Pre-R2 `S_r2` Micro-Gate (`cal15..cal17`) & 21-Run Multi-Seed Architecture Arena (`r2_summary.json`)

Following the R1.5 inter-round review, Stage A Round 2 executed in two sequential steps on `1× NVIDIA H100 80GB HBM3` workers (`NPROC=1`, `bs=512`, `PT_MBS=32`, `SFT_MBS=32`, `lossless` packing, `w_0 32/28.5/7.5/32`, `RL=0`) with full native `scripts.diagnostics` provenance receipts (`sft_exposure.json`, `telemetry_summary.json`, `official_eval_receipt.json` strictly on `panel=development` with `panel_sha256 = ceb8f2648d369e0a42609f1db6a56dda2a738e9920e810879e7d9eae7abbb867`, `paired-eval` JSONs, and automated `C5` post-PT/SFT `loop-probe` runs): **(i)** pre-launch disk hygiene plus a 6-run dual-anchor `S_r2` SFT micro-gate (`cal15..cal17`), and **(ii)** the 7-architecture × 3-paired-seed (`42, 137, 271`) `1.0224e18` PT + locked `cal13` `150M` SFT arena (`21/21` `Succeeded`, `0` preemptions).

### 4d.1 Pre-Launch Disk Hygiene & `S_r2` Micro-Gate (`cal15..cal17`, `s_r2_gate_summary.json`)

- **Pre-Launch Disk Hygiene (`88G → 60G`):** Before launching Stage A R2 on EPFL RCP (`$MAIN_ARM`), workspace storage was pruned from **`88G → 60G`** (`28G` reclaimed) by removing eliminated-arm checkpoints (`C6`, `C3`, `C9`, `C2`) and superseded R1/R1.5 SFT checkpoints while strictly preserving all logs, evaluation artifacts, Stage 0 PT bases (`anchor_lossless`, `anchor_bestfit`), and all 7 advancing R1 PT bases (`C0, C1, C4, C5, C8, C11, Alt-hd64`).
- **Dual-Anchor `S_r2` Micro-Gate Design (`6` SFT Runs, `286` Steps, `149,946,368` Charged Tokens, `lr=0.20`, `1.1604e17` SFT FLOPs):** Three lower-`gsm8k` / reduced-`smoltalk` `150M` SFT candidates (`cal15..cal17`) were evaluated on both **`S0_lossless`** (`stage0_c0_anchor_lossless_s42@2520`, `1.0224e18` PT FLOPs, total `1.1385e18`) and **`R1 Alt-hd64`** (`stageA_r1_Alt-hd64_5e17_lossless_s42@1232`, `4.9985e17` PT FLOPs, total `6.1589e17`) to test whether `dev_loss[gsm8k]` and `Alt-hd64`'s residual `arith code_block = 17` under `cal13` could be improved without hurting `dev480` or `code/mbpp_easy`. All 6 runs completed with `telemetry_status = "ok"`, `0` overflow skips, `0` over-allowance outputs, and `0` `text_differs` (`sft` wall times `481s–525s`, `eval_total` `170s–234s`).
- **Pre-Registered 3-Tier Lock Rule (`selection_tier = "tier3_cal13_fallback"`, `auto_proceed_step2 = true`):**
  - **Tier-1 strict (`0/3` passed):** `arith_code_block <= 2` on *both* anchors, `S0 dev480 >= 21.91%`, `S0 dev_loss[gsm8k] <= 0.95`, `S0 code/python_math >= 47.0%`, and `S0 code/mbpp_easy >= 4.34%` with `mbpp_syn <= 6`.
  - **Tier-2 relaxed (`0/3` passed):** `arith_code_block <= 4` on *both* anchors AND dual-anchor mean `dev480 > 22.90%` (`cal13` dual-anchor mean = `22.90%`).
  - **Tier-3 fallback (triggered):** Lock **`cal13_150m_g128_sm15_mg2`** (`final_gsm8k:128,final_mbpp:16,final_tinygsm_clean:1,final_smoltalk_py_qwen_full:1.5,final_magicoder_py_qwen_full:2`).

#### Table 4d.1a — `cal15..cal17` Recipes & Exact `--sft-exposure` Shares / Realized Epochs (`286` Steps, `149.9M` Charged Tokens, Identical Across Both Anchors)

| Candidate | Mixture (`weights`) | Assistant Targets / Padding (`%`) | `gsm8k` (`tok%` / `tgt%` / `ep`) | `tinygsm_clean` (`tok%` / `tgt%` / `ep`) | `smoltalk_py` (`tok%` / `tgt%` / `ep`) | `magicoder_py` (`tok%` / `tgt%` / `ep`) | `mbpp` (`tok%` / `tgt%` / `ep`) |
|---|---|---|---:|---:|---:|---:|---:|
| *`cal13` (ref / locked)* | *`gsm8k:128,mbpp:16,tinygsm_clean:1,smoltalk:1.5,magicoder:2`* | *`93.53M` / `3.88M` (`2.59%`)* | *`47.87%` / `45.12%` / `56.78`* | *`43.63%` / `49.71%` / `0.44`* | *`3.41%` / `3.40%` / `0.67`* | *`2.22%` / `1.50%` / `0.90`* | *`0.28%` / `0.28%` / `7.13`* |
| `cal15_150m_g32_sm0_mg4` | `gsm8k:32,mbpp:24,tinygsm_clean:1,magicoder:4` | `97.13M` / `3.86M` (`2.58%`) | `19.30%` / `17.52%` / `22.92` | `70.47%` / `77.31%` / `0.72` | — | `6.97%` / `4.53%` / `2.85` | `0.68%` / `0.64%` / `17.30` |
| `cal16_150m_g32_sm05_mg3` | `gsm8k:32,mbpp:24,tinygsm_clean:1,smoltalk:0.5,magicoder:3` | `97.65M` / `3.87M` (`2.58%`) | `19.28%` / `17.41%` / `22.90` | `70.40%` / `76.82%` / `0.72` | `1.82%` / `1.74%` / `0.36` | `5.24%` / `3.39%` / `2.14` | `0.68%` / `0.64%` / `17.29` |
| `cal17_150m_g48_sm05_mg3` | `gsm8k:48,mbpp:24,tinygsm_clean:1,smoltalk:0.5,magicoder:3` | `96.61M` / `3.82M` (`2.55%`) | `26.34%` / `24.04%` / `31.28` | `64.08%` / `70.67%` / `0.65` | `1.64%` / `1.59%` / `0.32` | `4.78%` / `3.13%` / `1.95` | `0.61%` / `0.58%` / `15.67` |

#### Table 4d.1b — Complete 6-Run `S_r2` Micro-Gate Evaluation, Error Diagnostics, & Gate Verdict (`s_r2_gate_summary.json`)

| Run (`Anchor × Candidate`) | `dev480` *(2-Anchor Mean)* | `Δ vs cal13` `[95% CI]` | `arith` | `gsm8k` | `py_math` | `mbpp` (`syn`) | `dev_suite` | `dev_loss` (`gsm8k` / `py_syn`) | `arith` `cb` / `nnf` / `no_calc` *(wc / cor)* | Arith Calc% (calls) | Gate Outcome (`Tier-1` / `Tier-2`) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---|
| *`S0_lossless × cal13` (ref)* | *21.91%* *(22.90%)* | *ref* | *27.33%* | *4.50%* | *50.00%* | *5.80%* *(4)* | *13.40%* | *0.6760* *(1.0756 / 0.2696)* | *0 / 55 / 28* *(26 / 41)* | *79.33%* *(1.393)* | *Locked via Tier-3* |
| *`Alt-hd64 × cal13` (ref)* | *23.90%* *(22.90%)* | *ref* | *30.67%* | *9.91%* | *50.67%* | *4.35%* *(3)* | *14.46%* | *0.6465* *(1.0027 / 0.2932)* | *17 / 16 / 40* *(30 / 46, +1 no_num)* | *58.67%* *(0.813)* | *Locked via Tier-3* |
| `S0_lossless × cal15` | `18.94%` (`21.39%`) | `-2.97` `[-6.83, +0.82]` | `18.67%` | `6.31%` | `49.33%` | `1.45%` (`9`) | `15.89%` | `0.6712` (`0.9400` / `0.5222`) | **`0`** / `52` / `37` *(32 / 28, +1 inv)* | `74.00%` (`1.180`) | **FAIL** (`3/5` / `1/2`: low `S0 dev480`, `mbpp`/`syn=9`, mean) |
| `Alt-hd64 × cal15` | `23.84%` (`21.39%`) | `-0.06` `[-3.99, +3.79]` | `28.00%` | `9.91%` | `56.00%` | `1.45%` (`9`) | `13.69%` | `0.6455` (`0.8885` / `0.5189`) | **`0`** / `24` / `38` *(37 / 42, +5 inv, +4 no_num)* | `72.00%` (`1.387`) | **FAIL** *(pair with `S0` above)* |
| `S0_lossless × cal16` | `23.68%` (`22.68%`) | `+1.77` `[-2.15, +5.69]` | `22.67%` | `10.81%` | `54.00%` | `7.25%` (`9`) | `13.76%` | `0.6314` (`0.9374` / `0.2808`) | `3` / `64` / `13` *(36 / 34)* | `87.33%` (`1.720`) | **FAIL** (`3/5` / `0/2`: `cb=3/15`, `syn=9`, mean) |
| `Alt-hd64 × cal16` | `21.67%` (`22.68%`) | `-2.22` `[-6.05, +1.51]` | `17.33%` | `9.91%` | `58.00%` | `1.45%` (`9`) | `15.23%` | `0.6128` (`0.8833` / `0.3051`) | `15` / `8` / `59` *(42 / 26)* | `49.33%` (`0.667`) | **FAIL** *(pair with `S0` above)* |
| `S0_lossless × cal17` | `22.29%` (`23.58%`) | `+0.38` `[-3.48, +4.24]` | `18.67%` | `10.81%` | `55.33%` | `4.35%` (`9`) | `14.63%` | `0.6547` (`0.9788` / `0.2820`) | `2` / `53` / `26` *(41 / 28)* | `78.00%` (`1.360`) | **FAIL** (`2/5` / `1/2`: `Alt cb=12`, `gsm8k` loss, `syn=9`) |
| `Alt-hd64 × cal17` | `24.88%` (`23.58%`) | `+0.98` `[-3.05, +4.88]` | `22.67%` | `12.61%` | `61.33%` | `2.90%` (`12`) | `15.28%` | `0.6297` (`0.9241` / `0.3066`) | `12` / `9` / `56` *(36 / 34, +3 no_num)* | `50.00%` (`0.753`) | **FAIL** *(pair with `S0` above)* |

- **Why `cal13` Was Retained via Tier-3 Fallback:** Removing `SmolTalk-Py` (`cal15`) zeroed `arith code_block` (`0/150` on both anchors) and lowered `dev_loss[gsm8k]` (`0.9400` / `0.8885`), but collapsed `code/mbpp_easy` (`1.45%`, `1/69`, `syn=9` on both anchors), spiked `dev_loss[py_syn]` (`0.5222` / `0.5189`), and dropped `S0_lossless dev480` to `18.94%`. Adding back minimal `SmolTalk-Py:0.5` (`0.32–0.36` ep in `cal16`/`cal17`) immediately re-triggered `Alt-hd64` `arith code_block` (`15` and `12`, violating both Tier-1 `<=2` and Tier-2 `<=4`) while inflating `S0 mbpp syn` to `9` (`> 6`) on all three candidates. Because `0/3` candidates cleared Tier-1 strict or Tier-2 relaxed gates, **Tier-3 fallback automatically locked `cal13_150m_g128_sm15_mg2`** (`auto_proceed_step2 = true`). *(Note: `native_paired_eval_vs_cal13` logged `skipped_source_revision_mismatch` against prior-revision `cal13` receipts, so `Δ vs cal13` CIs above use the matched `seed 8128`, `10,000`-draw stratified item bootstrap.)*

### 4d.2 Complete Stage A Round 2 Multi-Seed Leaderboard (`r2_summary.json`, `7` Arms × `3` Paired Seeds `42, 137, 271` = `21/21` `Succeeded`, `0` Preemptions)

All `7` advancing architectures (`C4, C11, C1, C8, C0, Alt-hd64, C5`) trained from scratch at `1.0224e18` PT FLOPs (`Alt-hd64` `2,519` steps = `1.0220e18` FLOPs; `C1` `2,695` steps = `1.0223e18`; `C8` `3,905` steps = `1.0224e18`; `C0/C4/C11/C5` `2,520` steps = `1.0224e18`) across paired seeds `42, 137, 271` (`21/21` `Succeeded`, `pt_resumed_from_step = -1` on all 21 runs, `0` preemptions), followed by locked `cal13_150m_g128_sm15_mg2` (`286` steps, `149,946,368` charged tokens; verified **byte-identical `sft_exposure_summary` across all 7 architectures within each seed**: `s42` `93.53M` targets / `3.88M` pad, `s137` `93.52M` / `3.90M`, `s271` `93.51M` / `3.90M`; `0` overflow skips, `0` over-allowance outputs, `0` `text_differs`, `pt_telemetry_status = sft_telemetry_status = "ok"` across all 21 runs).

#### Table 4d.2a — Architecture Flags, Compute, `pt_val_bpb`, Multi-Seed `dev480`, Pooled Cluster `Δ vs C0` `[95% CI]`, Family CIs, & Secondary Metrics (`r2_summary.json`)

| Rank | Arm | CLI Extra Flags | `wd` CLI → Eff. | PT Steps / Tokens / PT FLOPs | `pt_val_bpb` (`mean±std`) | `dev480` (`mean±std`) | Pooled Cluster `Δ vs C0` `[95% CI]` | Math Family `Δ` `[95% CI]` | Code Family `Δ` `[95% CI]` | Paired Wins | Per-Seed `dev480` (`s42 / s137 / s271`) | `dev_suite` (`mean±std`) | `dev_loss` (`mean±std`) |
|---:|---|---|---|---|---:|---:|---|---|---|---:|---|---:|---:|
| **1** | **`C4`** | `--depth=12 --aspect-ratio=64 --mlp-type=swiglu --window-pattern=L` | `0.28` → `0.280000` | `2,520` / `1.321B` / `1.0224e18` | `1.1420 ± 0.0009` | **`25.66% ± 1.68%`** | **`+4.31` `[+1.92, +6.63]`** | **`+7.22` `[+3.59, +10.72]`** | `+1.39` `[-1.58, +4.45]` | **`3/3`** | `25.66% / 23.98% / 27.33%` | `12.84% ± 0.84%` | `0.6766 ± 0.0054` |
| **2** | **`C11`** | `--depth=12 --aspect-ratio=64 --laplacian-heads=3 --window-pattern=L` | `0.28` → `0.280000` | `2,520` / `1.321B` / `1.0224e18` | `1.1400 ± 0.0009` | **`23.92% ± 0.74%`** | **`+2.57` `[+0.18, +4.93]`** | **`+4.37` `[+0.93, +7.90]`** | `+0.76` `[-2.44, +4.06]` | **`3/3`** | `23.51% / 23.48% / 24.77%` | `13.99% ± 1.66%` | `0.6706 ± 0.0070` |
| **3** | **`C1`** | `--depth=16 --aspect-ratio=40 --window-pattern=L` | `0.511538` → `0.280000` | `2,695` / `1.413B` / `1.0223e18` | **`1.1390 ± 0.0005`** | `22.78% ± 1.98%` | `+1.43` `[-0.83, +3.70]` | `+2.69` `[-0.73, +6.11]` | `+0.16` `[-2.76, +3.08]` | **`3/3`** | `22.83% / 20.77% / 24.72%` | `13.87% ± 1.52%` | `0.6692 ± 0.0038` |
| **4** | **`C8`** | `--depth=10 --aspect-ratio=64 --window-pattern=L` | `0.178333` → `0.279999` | **`3,905`** / **`2.047B`** / `1.0224e18` | `1.1438 ± 0.0008` | `22.42% ± 1.39%` | `+1.07` `[-1.31, +3.45]` | `+1.92` `[-1.53, +5.35]` | `+0.22` `[-3.00, +3.44]` | `2/3` | `23.84% / 22.37% / 21.06%` | `13.35% ± 0.69%` | `0.7047 ± 0.0012` |
| **5** | **`C0`** *(ctrl)* | `--depth=12 --aspect-ratio=64 --window-pattern=L` | `0.28` → `0.280000` | `2,520` / `1.321B` / `1.0224e18` | `1.1404 ± 0.0001` | `21.35% ± 2.37%` | `ref` | `ref` | `ref` | `ref` | `22.37% / 18.64% / 23.03%` | `13.99% ± 1.78%` | `0.6790 ± 0.0096` |
| **6** | **`Alt-hd64`** | `--depth=12 --aspect-ratio=64 --head-dim=64 --window-pattern=L` | `0.28` → `0.280000` | `2,519` / `1.321B` / `1.0220e18` | `1.1400 ± 0.0010` | `20.63% ± 3.54%` | `-0.72` `[-3.09, +1.63]` | `-1.18` `[-4.73, +2.43]` | `-0.26` `[-3.36, +2.83]` | `2/3` | `16.75% / 21.46% / 23.68%` | **`14.10% ± 1.17%`** | **`0.6625 ± 0.0015`** |
| **7** | **`C5`** | `--depth=12 --aspect-ratio=64 --shared-depth --window-pattern=L` | `0.208` → `0.280000` | `2,520` / `1.321B` / `1.0224e18` | `1.1507 ± 0.0003` | `18.88% ± 1.61%` | **`-2.46` `[-4.77, -0.22]`** | `-2.74` `[-6.15, +0.56]` | `-2.18` `[-5.28, +0.91]` | **`0/3`** | `20.27% / 17.12% / 19.26%` | `13.57% ± 1.68%` | `0.6873 ± 0.0037` |

*(Exact PT tokens: `C0/C4/C11/C5 = 1,321,205,760`; `Alt-hd64 = 1,320,681,472`; `C1 = 1,412,956,160`; `C8 = 2,047,344,640`. Exact `pt_val_bpb` tie-break: `Alt-hd64 = 1.139978` [#2] vs `C11 = 1.140022` [#3]; exact `dev_suite` tie-break: `C0 = 13.9925%` [#2] vs `C11 = 13.9894%` [#3]. Flattened 1,440-item stratified bootstrap `[95% CI]` vs `C0` (`seed 8128`, `10,000` draws) closely tracks the cluster-item bootstrap above: `C4 [+1.98, +6.60]`, `C11 [+0.32, +4.85]`, `C1 [-0.82, +3.66]`, `C8 [-1.24, +3.37]`, `Alt-hd64 [-2.98, +1.52]`, `C5 [-4.74, -0.18]`. Native per-seed `scripts.diagnostics paired-eval` receipts (`18/18` `status="ok"`) match per-seed bootstrap to exact `0.000000` on `macro_delta` and `macro_ci95`.)*

#### Table 4d.2b — Per-Subset Means, `math/arithmetic` Error Diagnostics (Repaired `no_calc`), `mbpp` Syntax Errors, & Efficiency / VRAM Summary (`r2_summary.json`)

| Rank | Arm | `math/arith` (`mean±std`) | `math/gsm8k` (`mean±std`) | `code/py_math` (`mean±std`) | `code/mbpp` (`mean±std`) | `arith` `cb` / `nnf` / `no_calc` (`mean`, `[s42,s137,s271]`) | Arith Calc% (`calls`) | `mbpp syn` (`mean`, `[seeds]`) | SFT / Total FLOPs (`% B`) | PT Time (`s`) & Wall / Steady `tok/s` (`MFU`) | Peak VRAM PT / SFT (`MiB`) |
|---:|---|---:|---:|---:|---:|---|---:|---:|---:|---|---:|
| **1** | **`C4`** | **`36.44% ± 1.68%`** | `9.31% ± 4.06%` | `51.56% ± 4.91%` | `5.31% ± 2.21%` | `5.3` `[7,8,1]` / `26.3` `[35,34,10]` / `41.3` `[35,32,57]` | `66.89%` (`1.04`) | `5.7` `[5,4,8]` | `1.160e17` / `1.1385e18` (`37.95%`) | `2,717.7s` · `486.1k` / `484.5k` (`37.91%`) | `15,932` / `15,941` |
| **2** | **`C11`** | `30.44% ± 1.02%` | `9.61% ± 2.75%` | `49.33% ± 2.40%` | **`6.28% ± 2.21%`** | `6.3` `[0,18,1]` / **`16.3`** `[9,23,17]` / `48.0` `[57,45,42]` | `61.78%` (`0.89`) | `5.3` `[5,7,4]` | `1.160e17` / `1.1385e18` (`37.95%`) | `2,680.3s` · `492.9k` / `491.8k` (`38.48%`) | `16,510` / `16,525` |
| **3** | **`C1`** | `29.78% ± 6.34%` | `6.91% ± 0.52%` | **`52.00% ± 0.67%`** | `2.42% ± 1.67%` | **`24.0`** `[49,20,3]` / `27.0` `[14,26,41]` / **`30.0`** `[31,34,25]` | `62.44%` (`1.00`) | `7.3` `[14,5,3]` | `1.085e17` / `1.1308e18` (`37.69%`) | `2,905.3s` · `486.3k` / `486.1k` (`35.56%`) | `17,009` / `17,011` |
| **4** | **`C8`** | `26.44% ± 6.30%` | `8.71% ± 1.38%` | `50.67% ± 2.67%` | `3.86% ± 0.84%` | `7.0` `[1,11,9]` / `19.0` `[32,10,15]` / **`61.3`** `[49,67,68]` | `51.78%` (`0.72`) | **`4.0`** `[5,3,4]` | **`7.488e16`** / **`1.0973e18`** (**`36.58%`**) | `2,901.0s` · **`705.7k`** / **`707.1k`** (`35.71%`) | **`11,680`** / **`11,684`** |
| **5** | **`C0`** | `22.00% ± 4.00%` | `9.31% ± 0.52%` | `50.22% ± 3.15%` | `3.86% ± 3.35%` | `4.7` `[2,3,9]` / `38.0` `[42,52,20]` / `46.0` `[45,50,43]` | `63.78%` (`1.34`) | `5.7` `[7,7,3]` | `1.160e17` / `1.1385e18` (`37.95%`) | `2,629.5s` · `502.5k` / `501.8k` (`39.26%`) | `15,936` / `15,949` |
| **6** | **`Alt-hd64`** | `18.44% ± 3.85%` | **`10.51% ± 2.08%`** | `50.67% ± 8.08%` | `2.90% ± 1.45%` | `7.0` `[12,4,5]` / `33.7` `[35,38,28]` / `48.3` `[56,46,43]` | `61.11%` (`1.00`) | `6.7` `[7,8,5]` | `1.160e17` / `1.1381e18` (`37.94%`) | `2,668.7s` · `494.9k` / `493.9k` (`38.65%`) | `15,961` / `15,973` |
| **7** | **`C5`** | `17.11% ± 6.68%` | `8.71% ± 2.90%` | `44.89% ± 5.55%` | `4.83% ± 0.84%` | **`1.3`** `[2,0,2]` / **`47.7`** `[66,46,31]` / `39.0` `[21,48,48]` | **`71.78%`** (`1.38`) | `8.3` `[12,8,5]` | `1.160e17` / `1.1385e18` (`37.95%`) | **`2,622.1s`** · `503.9k` / `503.6k` (**`39.41%`**) | `15,548` / `15,558` |

*(SFT wall times across all 21 runs: `348s–504s`; eval wall times: `152s–232s`. Mean `dev_loss[gsm8k]`: `Alt-hd64 1.044`, `C1 1.056`, `C11 1.069`, `C4 1.070`, `C0 1.077`, `C5 1.097`, `C8 1.129`.)*

- **`C5` Post-PT & Post-SFT `loop-probe` Summary (All 3 Seeds, `8` Frozen `dev_holdout` Examples, `796` Valid Targets):** All 6 probes (`3` PT + `3` SFT) passed `status = "ok"` and **`two_pass_stock_parity = true`** (`second_pass_effect = "improved_frozen_target_nll"`), confirming genuine second-pass refinement even as overall task accuracy trailed `C0`:
  - **Post-PT (`2,520` steps):** mean `ΔNLL = -0.842 ± 0.064` (`s42: -0.811`, `s137: -0.916`, `s271: -0.801`); `wrong → correct / correct → wrong` = `133/24` (`+109`), `160/21` (`+139`), `150/24` (`+126`) — mean **`+124.7`** net top-1 gains.
  - **Post-SFT (`cal13`, `286` steps):** mean `ΔNLL = -0.971 ± 0.075` (`s42: -1.051`, `s137: -0.904`, `s271: -0.957`); `wrong → correct / correct → wrong` = `192/23` (`+169`), `180/18` (`+162`), `174/18` (`+156`) — mean **`+162.3`** net top-1 gains.

### 4d.3 Key Stage A Round 2 Findings, Storage Provenance, & Decision Hold (`r3_launch_status = held_pending_inter_round_review`)

1. **Two Strictly Statistically Significant Architecture Winners (`C4` #1 & `C11` #2):**
   - **`#1 C4` (`SwiGLU`, `25.66% ± 1.68%`):** Beat `C0` on **`3/3` paired seeds** (`+3.29`, `+5.33`, `+4.29 pp`) with a strictly positive pooled cluster 95% CI of **`+4.31 pp [+1.92, +6.63]`** (flat-1440 `[+1.98, +6.60]`), driven by a decisive **math-family surge (`+7.22 pp [+3.59, +10.72]`; `math/arithmetic` `+14.44 pp [+8.67, +20.22]`, `36.44% ± 1.68%`)** alongside positive code-family lift (`+1.39 pp [-1.58, +4.45]`, `#2 py_math 51.56%`, `#2 mbpp 5.31%`). Reversing its single-seed R1.5 dip (`#6 20.21%` at `5.0e17`), `SwiGLU` scaled strongly into the `1.022e18` PT regime.
   - **`#2 C11` (`laplacian=3`, `23.92% ± 0.74%`):** Beat `C0` on **`3/3` paired seeds** (`+1.14`, `+4.83`, `+1.73 pp`) with a strictly positive pooled cluster 95% CI of **`+2.57 pp [+0.18, +4.93]`** (flat-1440 `[+0.32, +4.85]`; math `+4.37 pp [+0.93, +7.90]`, code `+0.76 pp [-2.44, +4.06]`), delivering **`#1 code/mbpp_easy` (`6.28% ± 2.21%`)**, the **lowest `arith number_not_final` (`16.3`)**, and the **lowest across-seed variance (`±0.74%`)** of any arm. `C11` is the only candidate finishing in the top 2 across both R1.5 (`#1`) and R2 (`#2`), making the orthogonal **`C4 + C11` (`SwiGLU + laplacian=3`)** composition a prime R3 candidate.
2. **Mixed Middle Tier (`C1` #3, `C8` #4, `Alt-hd64` #6) & Capacity / Variance Diagnostics:**
   - **`#3 C1` (`16×640`, `22.78% ± 1.98%`, `+1.43 pp [-0.83, +3.70]`, `3/3` wins):** Claimed **`#1 pt_val_bpb` (`1.1390 ± 0.0005`)**, **`#1 code/python_math` (`52.00% ± 0.67%`)**, `#2 dev_loss` (`0.6692`), and lowest `arith no_calc` (`30.0`), but was visibly held back by the arena's worst **`arith code_block` hijacking (`24.0` mean: `s42=49`, `s137=20`, `s271=3`)** and weak `mbpp` (`2.42%`) / `gsm8k` (`6.91%`).
   - **`#4 C8` (`10×640`, `22.42% ± 1.39%`, `+1.07 pp [-1.31, +3.45]`, `2/3` wins):** Retained the lowest lineage FLOPs (`36.58% B`), highest throughput (`705.7k` wall `tok/s`), lowest VRAM (`11,680 MiB`), and lowest `mbpp syn` (`4.0`), but triggered a **clear capacity-ceiling warning at `1.022e18` PT**: `pt_val_bpb` slipped from `#1` at `5.0e17` (`1.1849`) to `#6` at `1.022e18` (`1.1438 ± 0.0008`, `+0.0034` worse than `C0`), with the arena's worst `dev_loss` (`0.7047`, `gsm8k=1.129`) and highest `arith no_calc` (`61.3`, `51.78%` calc use).
   - **`#6 Alt-hd64` (`head_dim=64`, `20.63% ± 3.54%`, `-0.72 pp [-3.09, +1.63]`, `2/3` wins):** Swept **`#1 dev_suite` (`14.10% ± 1.17%`)**, **`#1 dev_loss` (`0.6625 ± 0.0015`, `gsm8k=1.044`)**, **`#1 math/gsm8k_easy` (`10.51% ± 2.08%`)**, and `#2 pt_val_bpb` (`1.1400`, `1.139978`), beating `C0` on seeds `137` (`+2.81 pp`) and `271` (`+0.65 pp`), but was dragged down by a severe `s42` outlier (`16.75%`, `-5.62 pp` vs `C0`: `py_math 42.00%`, `arith 14.00%`, `cb=12`, `no_calc=56`).
3. **Clean Falsification of `C5` (`--shared-depth`, #7):**
   - **`#7 C5` (`18.88% ± 1.61%`, `-2.46 pp [-4.77, -0.22]`, `0/3` wins):** Lost to `C0` on every seed (`-2.10`, `-1.52`, `-3.77 pp`), posted the worst `pt_val_bpb` (`1.1507`, `+0.0103` vs `C0`), worst `code/python_math` (`44.89%`, `-5.33 pp [-10.44, -0.44]`), worst `math/arithmetic` (`17.11%`), highest `arith nnf` (`47.7`), and highest `mbpp syn` (`8.3`), despite functional second-pass NLL gains on `loop-probe`. At `1.022e18` PT, weight-tied depth sharing is **cleanly falsified**.
4. **Storage Hygiene, Provenance, & Program Status:**
   - **Disk Usage (`92G / 150G`):** All **21 terminal PT and 21 terminal SFT model checkpoints** plus **7 seed-42 PT optimizer shards** (`pt_optim_retained = true` on `s42` for all 7 arms; `false` on `s137/s271`) are retained on RCP, with **`0` SFT `optim_*` shards** (`sft_optim_retained = false` on all 21 runs).
   - **Audit Integrity:** **`18/18` native per-seed `paired-eval` receipts `status = "ok"`** (exact `0.000000` match vs bootstrap), `21/21` `official_eval_receipt.json` strictly on `panel=development` (`panel_sha256 = ceb8f2648d369e0a...`; 158-item sealed audit partition remains 100% untouched).
   - **Stage A R3 Hold (`r3_launch_status = "held_pending_inter_round_review"`):** Stage A Round 3 launch is held pending independent inter-round review to decide final architecture cuts, `C4 + C11` (and any secondary) composition tests, and `lossless` vs `bos_bestfit` PT packing before Stage B.

---

## 4e. Phase 4b: Stage A R3 Pre-Launch Prep (D01 Composition Prechecks + Zero-PT-Rerun SFT Unlock Mini-Gate A/B)

Before launching any Stage A Round 3 pretraining compositions, we executed three zero-PT-rerun pre-launch gates on EPFL RCP (`repo_commit = 34f43616437f5b106cb6fd2e5be7e87a7eb6adc5`, `panel=development`, `panel_sha256 = ceb8f2648d369e0a42609f1db6a56dda2a738e9920e810879e7d9eae7abbb867`): **(i)** D01 composition prechecks (`d01_precheck_r3.json`, `4/4` PASS on `NVIDIA H200`), **(ii)** exact-step SFT roster headroom preflight (`sft_unlock_roster_preflight.json`, `5/5` PASS `>= 15.0%` headroom), and **(iii)** the 9-arm Zero-PT-Rerun SFT Unlock Mini-Gate A + Contingency 2 + Mini-Gate B suite (`sft_unlock_summary.json`, layout-matched `NVIDIA A100-SXM4-40GB`, BF16 PyTorch SDPA, `batch_size=256`, `torch 2.9.1+cu128`, `world_size=1`, `8/8` native `paired-eval` vs `B_C0` + `8/8` vs matched-HW `cal13_s42_reval`, `0` audit errors, `text_differs_count = 0`, `over_allowance_count = 0`).

### 4e.1 D01 Composition Prechecks (`d01_precheck_r3.json`, `4/4` PASS on `NVIDIA H200`)

All 4 Stage A R3 composition candidates (`C4+C11`, `C1+C11`, `C4+Alt-hd64+C11`, `C1+Alt-hd64+C11`) passed every D01 precheck (`all_passed = true`, `passed = true`, `wd_ok = true`, `check_flops_ok = true`, `kv_slots_ok = true`, `ordinary_kv_parity_all_ok = true`, `ragged_kv_parity_all_ok = true`, `engine_parity_all_ok = true`, `diagnostics_runtime_status = "ok"`, `runtime_error = null`) against the `C0` R2 FLOPs anchor (`1,022,417,487,255,306,240` FLOPs, `1.0224e18`):

#### Table 4e.1a — Stage A R3 Composition D01 Precheck Record (`d01_precheck_r3.json`, `NVIDIA H200`, `4/4` PASS)

| Candidate | Exact CLI Flags | `weight_decay_cli` → `eff_muon_wd` | `r3_steps` (`r3_pt_tokens`) | `r3_pt_flops` (`Δ vs C0`) | `check_flops` Err (`train` / `prefill` / `decode`) | `strict_reload_max_diff` | KV-Cache Shape (`len=16`, `slots`) | Optimizer Ownership (`one_owner_per_tensor_ok`, `numel`) |
|---|---|---:|---:|---:|---|---:|---|---|
| **`C4+C11`** | `--depth=12 --aspect-ratio=64 --mlp-type=swiglu --laplacian-heads=3 --window-pattern=L` | `0.28` → `0.28` | `2,520` (`1,321,205,760`) | `1,022,417,487,255,306,240` (`0.0000%`) | `0.00%` / `-0.13%` / `0.00%` | `0.0` | `[12, 1, 16, 6, 128]` (`12`) | `true` (`286,261,730`) |
| **`C1+C11`** | `--depth=16 --aspect-ratio=40 --laplacian-heads=3 --window-pattern=L` | `0.511538` → `0.28` | `2,695` (`1,412,956,160`) | `1,022,302,696,494,858,240` (`-0.0112%`) | `0.00%` / `-0.15%` / `0.00%` | `0.0` | `[16, 1, 16, 5, 128]` (`16`) | `true` (`288,358,938`) |
| **`C4+Alt-hd64+C11`** | `--depth=12 --aspect-ratio=64 --mlp-type=swiglu --head-dim=64 --laplacian-heads=6 --window-pattern=L` | `0.28` → `0.28` | `2,520` (`1,321,205,760`) | `1,022,420,911,820,636,160` (`+0.0003%`) | `0.00%` / `-0.13%` / `0.00%` | `0.0` | `[12, 1, 16, 12, 64]` (`12`) | `true` (`286,262,162`) |
| **`C1+Alt-hd64+C11`** | `--depth=16 --aspect-ratio=40 --head-dim=64 --laplacian-heads=5 --window-pattern=L` | `0.511538` → `0.28` | `2,695` (`1,412,956,160`) | `1,022,306,765,808,599,040` (`-0.0108%`) | `0.00%` / `-0.15%` / `0.00%` | `0.0` | `[16, 1, 16, 10, 64]` (`16`) | `true` (`288,359,418`) |

*(All 4 candidates verified `duplicate_tensor_owners = 0`, `missing_model_tensors = 0`, `extra_optimizer_tensors = 0`, and `model_numel == optimizer_numel`. Exact `flops_per_token` / `stored_matmul_params`: `C4+C11 = 773,851,824` / `110,100,912`; `C1+C11 = 723,520,464` / `99,615,200`; `C4+Alt-hd64+C11 = 773,854,416` / `110,101,344`; `C1+Alt-hd64+C11 = 723,523,344` / `99,615,680`.)*

### 4e.2 SFT Roster Preflight (`sft_unlock_roster_preflight.json`, `5/5` PASS `>= 15%` Headroom)

All 5 SFT Unlock mixtures passed exact-step roster headroom verification (`all_passed = true`, `min_required_headroom_pct = 15.0%`, `batch_size = 512`, `device_batch_size = 32`, `max_seq_len = 1024`, `world_size = 1`, `data_seed = 42`, `total_elapsed_seconds = 506.24s`, `0` truncated conversations across all lanes):

#### Table 4e.2a — Exact-Step SFT Roster Headroom & Realized Lane Epochs (`sft_unlock_roster_preflight.json`, `5/5` PASS)

| Mixture ID | Mixture Weights | Req. Steps (`Charged Tokens`) | Max Exact Steps (`Headroom`) | Headroom % | Realized Lane Epochs (`gsm8k` / `tinygsm`* / `smoltalk` / `magicoder` / `mbpp`) | Targets / Pad % (`Roster Rows`) |
|---|---|---:|---:|---:|---|---|
| `A1_A4_stg1_150m` | `gsm8k:8,mbpp:12,tinygsm_clean:1,smoltalk:4,magicoder:6` | `286` (`149,946,368`) | `416` (`+130`) | `45.45%` | `5.488` / `0.687` (`clean`) / `2.745` / `4.124` / `8.227` | `95,574,474` / `3.629%` (`797,754`) |
| `A1_A2_A4_stg2_sm0_25m` | `gsm8k:16,mbpp:21,tinygsm_qwen:2,magicoder:2` | `48` (`25,165,824`) | `77` (`+29`) | `60.42%` | `9.870` / `1.234` (`qwen`) / `—` / `1.233` / `12.874` | `14,498,832` / `2.553%` (`180,837`) |
| `A2_stg1_220m` | `gsm8k:12,mbpp:20,tinygsm_clean:1.2,smoltalk:4.8,magicoder:7.2` | `420` (`220,200,960`) | `505` (`+85`) | `20.24%` | `9.965` / `0.997` (`clean`) / `3.996` / `5.978` / `16.438` | `140,421,082` / `3.425%` (`976,440`) |
| `A3_full300_572steps` | `gsm8k:29,mbpp:43,tinygsm_clean:1.8,smoltalk:2.7,magicoder:7.2` | `572` (`299,892,736`) | `689` (`+117`) | `20.45%` | `24.046` / `1.493` (`clean`) / `2.237` / `5.980` / `35.164` | `195,058,160` / `2.939%` (`1,425,866`) |
| `A1_tweak_stg2_16p8m` | `gsm8k:14,mbpp:21,tinygsm_qwen:2,smoltalk:0.3,magicoder:2` | `32` (`16,777,216`) | `77` (`+45`) | `140.62%` | `5.813` / `0.826` (`qwen`) / `0.122` / `0.827` / `8.427` | `9,696,311` / `2.572%` (`173,132`) |

*(\*`tinygsm` lane uses `final_tinygsm_clean` [`609,550` rows] in `A1_A4_stg1_150m`, `A2_stg1_220m`, and `A3_full300_572steps`, and `final_tinygsm_qwen` [`23,000` rows] in Stage-2 mixtures `A1_A2_A4_stg2_sm0_25m` and `A1_tweak_stg2_16p8m`; `gsm8k`, `mbpp`, `smoltalk`, and `magicoder` denote `final_gsm8k`, `final_mbpp`, `final_smoltalk_py_qwen_full`, and `final_magicoder_py_qwen_full`. Note: `A1_tweak_stg2_16p8m` exact headroom `45/32 = 140.625%` is logged as `140.62%` via round-half-to-even in the preflight JSON.)*

### 4e.3 Zero-PT-Rerun SFT Unlock Mini-Gate A, Contingency 2, & Mini-Gate B (`sft_unlock_summary.json`)

Reusing frozen `1.022e18` seed-42 PT bases (`R2` `C4, C1, C11, C0, Alt-hd64` + `Stage 0` `S0_bestfit`) with **zero PT reruns**, Mini-Gate A evaluated three recipes on `C4` (`A1`: 2-stage `175M` `sm=0` `lo=0`, `A2`: 2-stage `245M` `sm=0` `lo=0`, `A3`: 1-stage `300M` `lo=1`) plus `A4_s0bf` (identical `A1` recipe on `S0_bestfit`; 4 Gate A arms total), followed by Contingency 2 (`A1_tweak`: Stage-2 `sm=0.3`, `32` steps, `lr=0.10`, inheriting `A1`'s `286`-step Stage-1, making 4 `C4` arms overall; Contingency 1 `A3_lo0` was not triggered). Because `0/4` `C4` arms passed the strict joint gate (`arith_code_block <= 4 AND dev_loss[gsm8k] <= 0.85`), relaxed fallback (`selection_mode = "relaxed_fallback_closest_to_joint_gate_with_lo0_and_s0bf_parity"`) selected **`A1` (`selected_s_v2 = "S_2stage_sm0_175m"`, `lo=0`, `334` steps, `175,112,192` charged tokens)** for Mini-Gate B across `C1`, `C11`, `C0`, and `Alt-hd64` (byte-identical `exposure_combined` across all 6 `S_2stage_sm0_175m` arms: `110,073,306` targets, `6,083,911` padding [`3.474%`]).

All 9 arms were evaluated on layout-matched **`NVIDIA A100-SXM4-40GB`** (`official_eval_status = "ok"`, `telemetry_status = "ok"`, `0` audit errors, `text_differs_count = 0`, `over_allowance_count = 0`; `A3` trained on `A100-SXM4-80GB` and re-evaluated on `A100-SXM4-40GB` with exact parity `0.240445` across all 4 subsets). Native `scripts.diagnostics paired-eval` passed **`8/8` `status="ok"` vs `B_C0`** and **`8/8` `status="ok"` vs matched-HW `cal13_s42_reval`** (matching `seed 8128`, `10,000`-draw stratified item bootstrap to exact `0.000000` on `macro_delta` and `macro_ci95`).

#### Table 4e.3a — Complete 9-Arm SFT Unlock Leaderboard (`sft_unlock_summary.json`, Layout-Matched `NVIDIA A100-SXM4-40GB`)

| Arm (`Base` · `Group`) | `dev480` | `arith` | `gsm8k` | `py_math` | `mbpp` | `dev_suite` | `dev_loss` (`gsm8k`) | `arith` `cb`/`nc`/`nnf`/`wc` (`calc%`) | `mbpp syn` | `Δ vs cal13` (matched-HW) `[95% CI]` | `Δ vs B_C0` (`S_v2`) `[95% CI]` |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|---|
| **`A4_s0bf`** (`S0_bf` · Gate A) | **`25.66%`** | **`26.67%`** | `12.61%` | `54.67%` | `8.70%` | `15.29%` | `0.6143` (`0.8582`) | `10` / `45` / `19` / `35` (`61.33%`) | `9` | `+2.37` `[-1.79, +6.49]` *(vs R1.5d H100)* | **`+3.69`** `[-0.72, +8.09]` |
| **`A2`** (`C4` · Gate A, `245M`) | `25.05%` | `18.67%` | `14.41%` | `61.33%` | `5.80%` | `18.26%` | `0.6640` (`0.9372`) | `9` / `61` / `21` / `31` (`52.67%`) | `7` | `-1.34` `[-5.51, +2.72]` | `+3.08` `[-0.71, +6.91]` |
| **`A1`** (`C4` · Gate A, `S_v2`) | `24.37%` | `25.33%` | `9.01%` | `57.33%` | `5.80%` | `17.53%` | `0.6243` (`0.8932`) | **`5`** / `33` / `25` / `49` (**`74.00%`**) | `6` | `-2.02` `[-6.02, +1.91]` | `+2.39` `[-1.42, +6.23]` |
| **`A3`** (`C4` · Gate A, `300M lo=1`) | `24.04%` | `16.67%` | `12.61%` | **`64.00%`** | `2.90%` | **`20.84%`** | `0.6590` (`0.9595`) | `40` / `38` / `21` / `25` (`48.00%`) | `8` | `-2.34` `[-6.60, +1.78]` | `+2.07` `[-1.70, +5.84]` |
| **`A1_tweak`** (`C4` · Cont. 2, `sm0.3`) | `22.22%` | `12.67%` | `14.41%` | `56.00%` | `5.80%` | `16.12%` | **`0.5694`** (**`0.8104`**) | `18` / `45` / `20` / `45` (`57.33%`) | `13` | **`-4.17` `[-7.94, -0.38]`** | `+0.25` `[-3.66, +4.23]` |
| **`B_C1`** (`C1` · Gate B, `S_v2`) | `23.58%` | `10.67%` | `12.61%` | `58.00%` | **`13.04%`** | `15.29%` | `0.6072` (`0.8590`) | **`95`** / `29` / `5` / `4` (`14.67%`) | **`5`** | `+0.07` `[-3.85, +3.89]` | `+1.61` `[-2.64, +5.70]` |
| **`B_C11`** (`C11` · Gate B, `S_v2`) | `22.10%` | `16.67%` | `11.71%` | `51.33%` | `8.70%` | `14.93%` | `0.5960` (`0.8498`) | **`53`** / `38` / `13` / `21` (`38.67%`) | `9` | `-2.64` `[-6.97, +1.69]` | `+0.13` `[-4.05, +4.35]` |
| **`B_C0`** (`C0` · Gate B ctrl, `S_v2`) | `21.97%` | `9.33%` | **`15.32%`** | `56.00%` | `7.25%` | `14.63%` | `0.6035` (`0.8539`) | `21` / **`98`** / `6` / `10` (`17.33%`) | `8` | `+0.11` `[-3.72, +3.90]` | `ref` |
| **`B_Alt-hd64`** (`Alt-hd64` · Gate B) | `21.86%` | `10.67%` | `14.41%` | `58.00%` | `4.35%` | `15.76%` | `0.6010` (`0.8536`) | `37` / `60` / `17` / `19` (`35.33%`) | `9` | **`+4.74` `[+0.59, +8.65]`** | `-0.12` `[-4.02, +3.71]` |

*(Exact arm IDs: `A4_s0bf_2stg_sm0_175m`, `A2_c4_2stg_sm0_245m`, `A1_c4_2stg_sm0_175m`, `A3_c4_full300_lo1`, `A1_tweak_c4_2stg_sm03_167m`, `B_C1_2stg_sm0_175m`, `B_C11_2stg_sm0_175m`, `B_C0_2stg_sm0_175m`, `B_Alt-hd64_2stg_sm0_175m`. Remaining `math/arithmetic` counts (`cor` / `inv` / `no_num`): `A4_s0bf 40/0/1`, `A2 28/0/0`, `A1 38/0/0`, `A3 25/0/1`, `A1_tweak 19/3/0`, `B_C1 16/0/1`, `B_C11 25/0/0`, `B_C0 14/0/1`, `B_Alt-hd64 16/1/0`. SFT-only / cumulative lineage FLOPs (`% B`): `A4_s0bf`/`A1`/`B_C11`/`B_C0 = 1.3551e17` / `1.1579e18` (`38.60%`); `B_Alt-hd64 = 1.3551e17` / `1.1575e18` (`38.58%`); `B_C1 = 1.2670e17` / `1.1490e18` (`38.30%`); `A1_tweak = 1.2902e17` / `1.1514e18` (`38.38%`); `A2 = 1.8988e17` / `1.2123e18` (`40.41%`); `A3 = 2.3207e17` / `1.2545e18` (`41.82%`). For `A4_s0bf`, `S0_bestfit` had no `A100-40GB` `cal13_s42_reval`, so its `native_paired_eval_vs_cal13` logged `skipped_source_revision_mismatch` (`34f43616` vs R1.5d `97b4fc48`) and the table reports its stratified bootstrap vs R1.5d H100 `s0_bestfit_cal13` [`23.29%`].)*

#### Table 4e.3b — Hardware Layout Parity: `cal13_s42_references` Matched-HW (`A100-40GB`) vs R2 / R1.5d (`H100`)

Because SFT Unlock ran on `NVIDIA A100-SXM4-40GB` while R2 `cal13` (and R1.5d `s0_bestfit_cal13`) ran on `NVIDIA H100 80GB HBM3`, all 5 lossless R2 seed-42 `cal13` checkpoints were re-evaluated under the identical `A100-40GB` layout (`cal13_s42_reval`, `matched_hw_text_differs_count = 0` on `5/5`) so every `Δ vs cal13` contrast is hardware-matched:

| Arch (`cal13 s42`) | Matched-HW `dev480` (`A100-40GB`) | R2 / R1.5d `dev480` (`H100`) | `Δ` (`A100 − H100`) | Matched-HW `arith` `cb`/`nc`/`nnf`/`wc` (`calc%`) | R2 / R1.5d H100 `arith` `cb`/`nc`/`nnf`/`wc` (`calc%`) | `mbpp syn` (`A100` / `H100`) |
|---|---:|---:|---:|---|---|---:|
| **`C4`** | `26.39%` | `25.66%` | `+0.73 pp` | `9` / `35` / `32` / `19` (`69.33%`) | `7` / `35` / `35` / `21` (`69.33%`) | `4` / `5` |
| **`C11`** | `24.74%` | `23.51%` | `+1.23 pp` | `0` / `61` / `9` / `32` (`58.67%`) | `0` / `57` / `9` / `40` (`60.67%`) | `5` / `5` |
| **`C1`** | `23.51%` | `22.83%` | `+0.68 pp` | `50` / `33` / `16` / `9` (`44.67%`) | `49` / `31` / `14` / `11` (`46.00%`) | `13` / `14` |
| **`C0`** | `21.87%` | `22.37%` | `-0.50 pp` | `3` / `48` / `40` / `22` (`62.00%`) | `2` / `45` / `42` / `25` (`66.00%`) | `8` / `7` |
| **`Alt-hd64`** | `17.11%` | `16.75%` | `+0.36 pp` | `12` / `62` / `33` / `15` (`49.33%`) | `12` / `56` / `35` / `19` (`53.33%`) | `9` / `7` |
| *`S0_bestfit` (R1.5d)* | *— (no re-eval)* | *`23.29%`* | *—* | *—* | *`9` / `29` / `19` / `43` (`75.33%`)* | *— / `7`* |

*(Hardware-layout drift across the 5 matched re-evaluations ranged from `-0.50 pp` [`C0`] to `+1.23 pp` [`C11`], preserving exact `cal13` seed-42 rank order `C4 > C11 > C1 > C0 > Alt-hd64` while demonstrating why matched-HW `cal13_s42_reval` was necessary for exact `paired-eval` comparisons.)*

### 4e.4 Key Scientific Findings, Audit Bugs Fixed, & Program Status (`r3_pt_launch_status = "held_pending_review"`)

1. **Strict Joint Gate Failure (`0/4` `C4` Arms) & Persistent Stage-1 `SmolTalk` Contamination:** Zero of the four `C4` arms passed the strict joint gate (`arith_code_block <= 4 AND dev_loss[gsm8k] <= 0.85`): `A1` came closest (`cb=5`, `dev_loss[gsm8k]=0.8932`, `arith_calc=74.00%`, `mbpp_syn=6`), while `A2` had higher `cb=9` and `dev_loss[gsm8k]=0.9372` (`calc` dropped to `52.67%`) and `A3` suffered `cb=40` (`dev_loss[gsm8k]=0.9595`). Crucially, **Stage-1 `SmolTalk:4` (`2.745` realized epochs) left deep format-hijacking carryover across architectures even after `sm=0` Stage-2 (`48` steps)**: `B_C1` exploded to `cb=95` (`calc=14.67%`), `B_C11` to `cb=53` (`38.67%`), `B_Alt-hd64` to `cb=37` (`35.33%`), and `B_C0` to `cb=21` / `nc=98` (`17.33%`). Re-introducing even minimal Stage-2 `sm=0.3` (`0.122` ep) in Contingency 2 (`A1_tweak`) achieved the best `dev_loss[gsm8k]` (`0.8104`, clearing `<= 0.85`), but more than tripled `arith cb` (`5 → 18`, `3.6×`), inflated `mbpp syn` (`6 → 13`), and **dropped `math/arithmetic` by `-12.67 pp`** (`25.33% → 12.67%`, `38/150 → 19/150`).
2. **Massive Non-Arithmetic Capability Jump from Full-Pass `TinyGSM` + Richer SFT:** Despite the arithmetic format penalty, deeper `TinyGSM` and code SFT unlocked large capability gains across all non-arithmetic benchmarks:
   - **`A3` (`full300_lo1`, `1.493` ep `tinygsm_clean`):** Achieved **`dev_suite = 20.84%`** (`+8.98 pp` over `C4 cal13` `11.86%`; `py_math_dev 53.80%`, `gsm8k_dev_short 12.50%`), **`code/python_math = 64.00%`**, and `math/gsm8k_easy = 12.61%`.
   - **`A2` (`2stg_sm0_245m`, `0.997` ep `tinygsm_clean`):** Hit **`dev_suite = 18.26%`**, **`code/python_math = 61.33%`**, and **`math/gsm8k_easy = 14.41%`** (`100.0%` GSM8K calc use) at `dev480 = 25.05%`.
   - **`B_C1` (`2stg_sm0_175m`):** Surged to **`code/mbpp_easy = 13.04%`** (`9/69`, `syn=5`, `+8.70 pp` vs matched-HW `C1 cal13` `4.35%`; code family `+7.01 pp [+1.51, +12.68]`), alongside `py_math = 58.00%` and `gsm8k_easy = 12.61%`. Across the remaining Mini-Gate B arms, `B_C0` reached `gsm8k_easy = 15.32%` (`17/111`, highest overall) and `B_Alt-hd64` gained `+4.74 pp [+0.59, +8.65]` over its matched-HW `cal13` baseline (code family `+8.00 pp [+2.10, +13.78]`, `py_math 42.00% → 58.00%`, `gsm8k 8.11% → 14.41%`).
3. **Cross-SFT Architecture Ordering Stability & Replicated `S0_bestfit` Advantage:**
   - Under identical `S_2stage_sm0_175m` (`lo=0`, `334` steps, `175.1M` tokens), the 5 lossless R2 seed-42 bases ranked **`C4 (24.37%) > C1 (23.58%) > C11 (22.10%) > C0 (21.97%) > Alt-hd64 (21.86%)`**, confirming that **`C4`, `C1`, and `C11` all beat `C0`** while **`Alt-hd64` trails `C0` in both `cal13` and `S_2stage_sm0_175m` regimes**.
   - **`A4_s0bf` (`S0_bestfit`, `25.66%`)** topped the entire 9-arm leaderboard, beating matched lossless **`B_C0` (`21.97%`) by `+3.69 pp [-0.72, +8.09]`** with a strictly positive math-family gain of **`+7.32 pp [+1.24, +13.23]`** (`math/arithmetic 26.67%` vs `9.33%`, `calc 61.33%` vs `17.33%`) while holding `mbpp_easy 8.70%` — replicating the `bos_bestfit` packing advantage for a third independent SFT regime (`s15`, `cal13`, `S_2stage_sm0_175m`).
4. **Aggregator & Re-Eval Audit Bugs Caught and Fixed (`sft-unlock-aggregate.py`, `cal13reval.sh`):**
   - Fixed the `wrong_computation` key extraction bug in `sft-unlock-aggregate.py` so `arith_wrong_computation` matches `dev480_error_types` cleanly across all arms.
   - Separated `sft_only_flops` from `pt_flops` and `cumulative_train_flops` so SFT-only vs total lineage compute is audited without conflation.
   - Re-evaluated `A3_c4_full300_lo1` (`A100-SXM4-80GB` → `A100-SXM4-40GB`) for hardware layout parity (verified exact `0.240445` match across all 4 subsets against `a100_80g_orig_dev480_overall`).
   - Added `cal13reval.sh` matched-HW `A100-40GB` text dumps and error-type extraction (`matched_hw_text_differs_count = 0` on `5/5` re-evaluated references), unlocking `8/8` native `paired-eval` receipts vs `cal13`.
   - Fixed `A1_tweak_c4_2stg_sm03_167m` to record inherited `stage1` provenance (`inherited_from = "A1_c4_2stg_sm0_175m"`) and combined 2-stage exposure/FLOPs (`318` steps, `166,723,584` tokens, `1.2902e17` SFT FLOPs).
5. **Program Status (`r3_pt_launch_status = "held_pending_review"`):** Stage A R3 PT launch remains held pending independent Step 1/2 R3 review to lock the R3 composition candidates, PT packing choice (`bos_bestfit` vs `lossless`), and a Stage-1 `SmolTalk`-controlled SFT recipe that preserves the `TinyGSM`/code gains without arithmetic `code_block` collapse.

---

## 4f. Phase 5: Stage A Round 3 — 12 Composed-Architecture Runs (4 × 3 Paired Seeds), 4 H100 `U1/U3` SFT Probes, & Exact `(C0, C4, C11, C4+C11)` `2×2` Factorial

Stage A Round 3 executed on `1× NVIDIA H100 80GB HBM3` workers (`NPROC=1`, `bs=512`, `PT_MBS=32`, `SFT_MBS=32`, `lossless` packing, `w_0 32/28.5/7.5/32`, `RL=0`, `source_revision = f76831300cfeda904e20c53372f6999b5f7b52db`, `panel=development`, `panel_sha256 = ceb8f2648d369e0a42609f1db6a56dda2a738e9920e810879e7d9eae7abbb867`) in four tightly audited components: **(i)** D01 precheck for the deeper `d14_768_swiglu_lap3` composition (`d01_precheck_r3_d14.json`) and `U1/U3` exact-step SFT roster preflight (`sft_u1u3_roster_preflight.json`), **(ii)** `4` parallel H100 `U1/U3` SFT unlock micro-probes on frozen R2 seed-42 `C1`/`C4` bases (`sft_u1u3_summary.json`), **(iii)** `12` new R3 PT+SFT runs (`4` composed architectures × `3` paired seeds `42, 137, 271`) pooled with `5` matched-H100 R2 anchors (`27` runs total under locked `cal13_150m_g128_sm15_mg2`, `init_lr_frac=0.20`, `r3_summary.json`), and **(iv)** the exact matched-position `(C0, C4, C11, C4+C11)` `2×2` factorial via `scripts.diagnostics.factorial._statistics` (`factorial_C0_C4_C11_C4C11.json`).

### 4f.1 D01 Precheck (`d01_precheck_r3_d14.json`) & `U1/U3` SFT Roster Preflight (`sft_u1u3_roster_preflight.json`)

- **D01 Precheck — `d14_768_swiglu_lap3` (`NVIDIA H100 80GB HBM3`, `all_passed = true`, `passed = true`):**
  - **Architecture & Params:** `--depth=14 --aspect-ratio=54 --head-dim=128 --mlp-type=swiglu --laplacian-heads=3 --window-pattern=L` (`n_layer=14`, `n_embd=768`, `n_head=n_kv_head=6`, `head_dim=128`, `stored_matmul_params = 124,256,760` [`124.26M`, vs `d12` ref `110,100,912`; `check_flops` executed `124,256,784`], `flops_per_token = 877,661,280`).
  - **Neutral Muon WD & Compute Anchor:** `weight_decay_cli = 0.316000 → effective_muon_wd = 0.28` (`wd_ok = true`); `r3_steps_for_1e18_anchor = 2,222` (`1,164,967,936` PT tokens, `D/S = 9.38` [exact `9.3755`]), `r3_pt_flops = 1,022,447,249,868,718,080` (`+0.0029%` vs `C0` R2 anchor `1,022,417,487,255,306,240`, `r3_steps_ok = true`).
  - **FLOPs, Reload, KV-Cache, & Ownership Parity:** `check_flops` error **`0.00%` train / `-0.13%` prefill / `0.00%` decode** (`check_flops_ok = true`); `strict_reload_max_diff = 0.0`; KV-cache shape `[14, 1, 16, 6, 128]` (`14` slots, `kv_slots_ok = true`, `ordinary_kv_parity_all_ok = ragged_kv_parity_all_ok = engine_parity_all_ok = true`); `one_owner_per_tensor_ok = true` (`model_numel = optimizer_numel = 325,583,406`, `0` duplicate/missing/extra tensors); `diagnostics_runtime_status = "ok"`, `runtime_error = null`.
- **`U1/U3` Exact-Step SFT Roster Preflight (`sft_u1u3_roster_preflight.json`, `NVIDIA H100 80GB HBM3`, `3/3` PASS `>= 15.0%` Headroom):** Verified at `batch_size = 512`, `device_batch_size = 32`, `max_seq_len = 1024`, `world_size = 1`, `data_seed = 42`, `total_elapsed_seconds = 174.68s`, `0` truncated conversations across all lanes:

#### Table 4f.1a — `U1/U3` Exact-Step SFT Roster Headroom & Realized Lane Epochs (`sft_u1u3_roster_preflight.json`, `3/3` PASS)

| Mixture ID | Mixture Weights | Req. Steps (`Charged Tokens`) | Max Exact Steps (`Headroom`) | Headroom % | Realized Lane Epochs (`gsm8k` / `tinygsm`* / `smoltalk` / `magicoder` / `mbpp`) | Targets / Pad % (`Roster Rows`) |
|---|---|---:|---:|---:|---|---|
| `U1_stg1` | `gsm8k:12,mbpp:10,tinygsm_clean:1.2,magicoder:7.5` | `360` (`188,743,680`) | `434` (`+74`) | `20.56%` | `9.947` / `0.995` (`clean`) / `—` / `6.212` / `8.236` | `121,351,891` / `3.430%` (`870,148`) |
| `U3_stg1` | `gsm8k:14,mbpp:10,tinygsm_clean:1.2,magicoder:7,smoltalk:0.8` | `360` (`188,743,680`) | `446` (`+86`) | `23.89%` | `11.274` / `0.967` (`clean`) / `0.643` / `5.641` / `8.088` | `121,487,046` / `3.305%` (`898,524`) |
| `U1_U3_stg2` | `gsm8k:14,mbpp:10,tinygsm_qwen:2,magicoder:2` | `32` (`16,777,216`) | `71` (`+39`) | `121.88%` | `6.250` / `0.884` (`qwen`) / `—` / `0.904` / `4.400` | `9,649,177` / `2.583%` (`162,578`) |

*(\*`tinygsm` lane uses `final_tinygsm_clean` [`609,550` rows] in `U1_stg1` / `U3_stg1` and `final_tinygsm_qwen` [`23,000` rows] in `U1_U3_stg2`. Combined 2-stage exposure [`392` steps, `205,520,896` charged tokens]: `U1` = `131,001,068` targets / `6,907,831` pad [`3.361%`]; `U3` = `131,136,223` targets / `6,671,206` pad [`3.246%`].)*

### 4f.2 Parallel `U1/U3` H100 SFT Unlock Micro-Probe (`sft_u1u3_summary.json`, `4/4` `NVIDIA H100 80GB HBM3`, `0/4` Full Gate Pass)

Running in parallel with R3 pretraining on frozen R2 seed-42 `C1` (`2,695` PT steps) and `C4` (`2,520` PT steps) bases, `4/4` 2-stage SFT probes (`360` stg1 steps `init_lr_frac=0.20` + `32` stg2 steps `init_lr_frac=0.12` = `392` steps, `205.5M` tokens, `load_optimizer=0`, `warmup_ratio=0.05`, `warmdown_ratio=0.50`) completed on **`NVIDIA H100 80GB HBM3`** (`complete_4_probes = true`, `official_eval_status = telemetry_status = "ok"`, `text_differs_count = 0`, `over_allowance_count = 0`, **`4/4` native `paired-eval` vs R2 `cal13` + `2/2` H2H `U3 vs U1` `status = "ok"`**, exact `0.000000` match vs bootstrap). *(Operational note: worker `w0` incurred an initial v1→v2 runner restart at `U1_C4` step 11 before completing cleanly; all 4 probes finalized with full provenance and zero audit discrepancies.)*

#### Table 4f.2a — Complete 4-Probe H100 `U1/U3` SFT Unlock Leaderboard (`sft_u1u3_summary.json`, Matched-H100 vs R2 `cal13`)

| Probe (`Recipe` · `Base`) | `dev480` | `Δ vs R2 cal13` `[95% CI]` | `arith` | `gsm8k` | `py_math` | `mbpp` (`syn`) | `dev_suite` | `dev_loss` (`gsm8k`) | `arith` `cb`/`nc`/`nnf`/`wc` (`calc%`) | Unlock Gate (`0/4` Full Pass) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---|---|
| *R2 `C1` `cal13` (H100 ref)* | *`22.83%`* | *ref* | *`30.00%`* | *`7.21%`* | *`52.67%`* | *`1.45%`* *(`14`)* | *`15.27%`* | *`0.6736`* *(`1.0640`)* | *`49` / `31` / `14` / `11`* *(`46.00%`)* | *baseline* |
| *R2 `C4` `cal13` (H100 ref)* | *`25.66%`* | *ref* | *`34.67%`* | *`5.41%`* | *`55.33%`* | *`7.25%`* *(`5`)* | *`11.86%`* | *`0.6748`* *(`1.0749`)* | *`7` / `35` / `35` / `21`* *(`69.33%`)* | *baseline* |
| **`U3_C1_s42`** (`U3` · `C1`) | **`25.08%`** | `+2.25` `[-1.59, +5.96]` | `18.00%` | `15.32%` | **`62.67%`** | `4.35%` (`9`) | `16.87%` | **`0.6146`** (`0.8896`) | **`77`** / `27` / `2` / `17` (`30.00%`) | **FAIL** (`1/5`: `mbpp` only) |
| **`U1_C4_s42`** (`U1` · `C4`) | `24.92%` | `-0.75` `[-4.92, +3.34]` | `22.00%` | **`16.22%`** | `60.00%` | `1.45%` (`13`) | `16.65%` | `0.6834` (`0.9104`) | **`1`** / `46` / `27` / `43` (`65.33%`) | **FAIL** (`1/5`: `cb` only) |
| **`U1_C1_s42`** (`U1` · `C1`) | `24.32%` | `+1.49` `[-2.47, +5.39]` | `25.33%` | `11.71%` | `57.33%` | `2.90%` (`8`) | `17.57%` | `0.6635` (**`0.8776`**) | **`2`** / `42` / `33` / `32` (`68.00%`) | **FAIL** (`1/5`: `cb` only) |
| **`U3_C4_s42`** (`U3` · `C4`) | `24.06%` | `-1.60` `[-5.87, +2.64]` | `21.33%` | `9.01%` | `58.67%` | **`7.25%`** (`10`) | **`17.97%`** | `0.6330` (`0.9195`) | `9` / `43` / `36` / `30` (`64.00%`) | **FAIL** (`1/5`: `mbpp` only) |

*(Unlock-gate criteria [`5` checks]: `arith_cb <= 2`, `arith_calc_pct >= 75.0%`, `dev_loss[gsm8k] <= 0.85`, `mbpp_easy >= 4.3%`, and `dev480 >= 26.0% [C1] / >= 28.0% [C4]`. Remaining `math/arithmetic` counts [`cor` / `inv` / `no_num`]: `U3_C1 27/0/0`, `U1_C4 33/0/0`, `U1_C1 38/1/2`, `U3_C4 32/0/0`. SFT-only / cumulative lineage FLOPs [`% B`]: `C1` probes `1.4870e17` / `1.1710e18` [`39.03%`]; `C4` probes `1.5904e17` / `1.1815e18` [`39.38%`].)*

- **Unlock-Gate Verdict & Head-to-Head `U3 vs U1` (`2/2` Native `paired-eval` `status = "ok"`):**
  - **Zero Full Passes (`0/4`, `1/5` Checks Each):** Both recipes lifted `C1` (`+2.25 pp` / `+1.49 pp`, with `U3_C1` gaining `+6.45 pp [+1.33, +11.68]` on code family) and improved `dev_suite` across all 4 probes (`16.65%–17.97%` vs `cal13` `11.86%–15.27%`), yet both trailed `C4 cal13` (`-0.75 pp` / `-1.60 pp`), yielding near-tied 2-base means (`U1`: `24.62%` [`+0.37 pp` vs `cal13`]; `U3`: `24.57%` [`+0.33 pp`]).
  - **Sharp `SmolTalk` Format-vs-Code Trade-Off:** **`U1` (`sm=0`)** cleanly killed arithmetic code-block hijacking (`cb = 1` on `C4`, `cb = 2` on `C1`, down from `49` on `C1 cal13`) and drove `C4` to **`16.22%` `gsm8k_easy`** (`18/111`, `dl[gsm8k] = 0.8776` on `C1`), but starved `mbpp_easy` (`1.45%` on `C4`, `2.90%` on `C1`; `syn = 13 / 8`). Adding minimal **`SmolTalk:0.8` (`0.643` ep) in `U3`** restored `mbpp_easy` (`7.25%` on `C4`, `4.35%` on `C1`) and pushed `C1 py_math` to **`62.67%`**, but immediately re-triggered **`cb = 77` on `C1`** (`calc = 30.00%`, `arith = 18.00%`) and `cb = 9` on `C4`. Head-to-head `U3 vs U1`: on `C1`, `+0.76 pp [-3.15, +4.60]` (code `+3.39 pp [-1.28, +8.12]`, math `-1.86 pp [-7.94, +4.19]`); on `C4`, `-0.85 pp [-4.52, +2.76]` (code `+2.23 pp` with `mbpp +5.80 pp [+0.00, +13.04]`, offset by math `-3.94 pp` and `gsm8k -7.21 pp [-13.51, -1.80]`, McNemar `p = 0.0386`). Consequently, R3 retained exact R2 `cal13` for controlled 9-arm architecture comparison.

### 4f.3 Stage A Round 3 Full 9-Arm 3-Seed H100 Leaderboard (`r3_summary.json`, `27` Matched-H100 `cal13` Runs)

All `12` new Stage A R3 pretraining runs (`4` composed architectures `C4+C11`, `d14_768_swiglu_lap3`, `C1+C11`, `C4+Alt-hd64+C11` × `3` paired seeds `42, 137, 271`) ran uninterrupted (`pt_resumed_from_step = -1` on all `12/12` R3 runs and all `27/27` pooled runs; `pt_optim_retained = true` on seed `42` only, `sft_optim_retained = false` on all `27` runs) and were fine-tuned under the exact locked R2 `cal13_150m_g128_sm15_mg2` protocol (`286` steps, `bs=512`, `init_lr_frac=0.20`, `load_optimizer=0`, `warmup_ratio=0.05`) on `NVIDIA H100 80GB HBM3`. Full verification passed across all `27` runs: **`48/48` native `paired-eval` receipts `status = "ok"`**, **`0` `decision._bootstrap` discrepancies** (`decision_bootstrap_total_discrepancies = 0`), **`0` `text_differs_count`**, **`0` `over_allowance_count`**, and `pt_telemetry_status = sft_telemetry_status = official_eval_status = "ok"` (`0` overflow skips across RCP telemetry receipts).

#### Table 4f.3a — Full 9-Arm 3-Seed H100 Leaderboard: `dev480`, Per-Seed Scores, Pooled Cluster `Δ vs C0` & `Δ vs C4` `[95% CI]`, & Secondary Metrics (`r3_summary.json`)

| Rank | Arm (`Rnd`) | `dev480` (`mean±std`) | Per-Seed `dev480` (`s42 / s137 / s271`) | Pooled Cluster `Δ vs C0` `[95% CI]` (`W`) | Pooled Cluster `Δ vs C4` `[95% CI]` (`W`) | `pt_val_bpb` (`mean±std`) | `dev_suite` (`mean±std`) | `dev_loss` (`mean±std`) |
|---:|---|---:|---|---|---|---:|---:|---:|
| **1** | **`C4`** (`R2`) | **`25.66% ± 1.68%`** | `25.66% / 23.98% / 27.33%` | **`+4.31` `[+1.92, +6.63]`** (`3/3`) | `ref` | `1.1420 ± 0.0009` | `12.84% ± 0.84%` | `0.6766 ± 0.0054` |
| **2** | **`C4+C11`** (`R3`) | **`24.97% ± 3.12%`** | `22.11% / 24.51% / `**`28.30%`** | **`+3.62` `[+1.30, +5.94]`** (`2/3`) | `-0.68` `[-3.04, +1.67]` (`2/3`) | `1.1406 ± 0.0008` | `14.55% ± 0.83%` | `0.6810 ± 0.0019` |
| **3** | **`d14_768_swiglu_lap3`** (`R3`) | **`24.26% ± 2.66%`** | `26.00% / 21.20% / 25.59%` | **`+2.92` `[+0.56, +5.26]`** (`3/3`) | `-1.39` `[-3.86, +1.05]` (`1/3`) | `1.1405 ± 0.0001` | **`15.08% ± 1.64%`** | `0.6821 ± 0.0108` |
| **4** | **`C11`** (`R2`) | `23.92% ± 0.74%` | `23.51% / 23.48% / 24.77%` | **`+2.57` `[+0.18, +4.93]`** (`3/3`) | `-1.74` `[-4.09, +0.67]` (`0/3`) | `1.1400 ± 0.0009` | `13.99% ± 1.66%` | `0.6706 ± 0.0070` |
| **5** | **`C1`** (`R2`) | `22.78% ± 1.98%` | `22.83% / 20.77% / 24.72%` | `+1.43` `[-0.83, +3.70]` (`3/3`) | **`-2.88` `[-5.26, -0.55]`** (`0/3`) | `1.1390 ± 0.0005` | `13.87% ± 1.52%` | `0.6692 ± 0.0038` |
| **6** | **`C0`** (`R2`, ctrl) | `21.35% ± 2.37%` | `22.37% / 18.64% / 23.03%` | `ref` | **`-4.31` `[-6.68, -2.02]`** (`0/3`) | `1.1404 ± 0.0001` | `13.99% ± 1.78%` | `0.6790 ± 0.0096` |
| **7** | **`C1+C11`** (`R3`) | `20.96% ± 3.74%` | `24.13% / 16.84% / 21.90%` | `-0.39` `[-2.65, +1.88]` (`1/3`) | **`-4.70` `[-7.19, -2.24]`** (`0/3`) | **`1.1370 ± 0.0006`** | `13.57% ± 1.18%` | `0.6714 ± 0.0020` |
| **8** | **`Alt-hd64`** (`R2`) | `20.63% ± 3.54%` | `16.75% / 21.46% / 23.68%` | `-0.72` `[-3.09, +1.63]` (`2/3`) | **`-5.03` `[-7.51, -2.64]`** (`0/3`) | `1.1400 ± 0.0010` | `14.10% ± 1.17%` | **`0.6625 ± 0.0015`** |
| **9** | **`C4+Alt-hd64+C11`** (`R3`) | `20.23% ± 2.76%` | `23.01% / 20.19% / 17.50%` | `-1.11` `[-3.36, +1.13]` (`2/3`) | **`-5.42` `[-7.93, -2.90]`** (`0/3`) | `1.1398 ± 0.0011` | `14.13% ± 1.15%` | `0.6664 ± 0.0023` |

*(Pooled 3-seed cluster family `Δ vs C0` `[Math / Code]` for R3 new arms: `C4+C11` **`+8.41` `[+4.80, +11.99]`** / `-1.16` `[-4.13, +1.80]`; `d14_768_swiglu_lap3` **`+4.92` `[+1.25, +8.64]`** / `+0.91` `[-2.00, +3.86]`; `C1+C11` `-2.66` `[-6.03, +0.62]` / `+1.87` `[-1.13, +4.95]`; `C4+Alt-hd64+C11` `-4.27` `[-7.51, -1.08]` / `+2.04` `[-1.11, +5.18]`. Exact `pt_val_bpb` ranking of `#3–#8`: `C4+Alt-hd64+C11 = 1.139834`, `Alt-hd64 = 1.139978`, `C11 = 1.140022`, `C0 = 1.140366`, `d14_768_swiglu_lap3 = 1.140508`, `C4+C11 = 1.140599`.)*

#### Table 4f.3b — Full 9-Arm `dev480` Subsets, `math/arithmetic` Error Diagnostics, Compute, & H100 Efficiency (`r3_summary.json`)

| Rank | Arm | `math/arith` (`mean±std`) | `math/gsm8k` (`mean±std`) | `code/py_math` (`mean±std`) | `code/mbpp` (`mean±std`) | `arith` `cb` / `nc` / `nnf` (`mean`, `[s42,s137,s271]`) | Arith Calc% (`calls`) | `mbpp syn` (`mean`, `[seeds]`) | PT Steps / Tok · Total FLOPs (`% B`) | PT Time · Wall/Steady `tok/s` (`MFU`) · VRAM PT/SFT (`MiB`) |
|---:|---|---:|---:|---:|---:|---|---:|---:|---|---|
| **1** | **`C4`** | `36.44% ± 1.68%` | `9.31% ± 4.06%` | `51.56% ± 4.91%` | `5.31% ± 2.21%` | `5.3` `[7,8,1]` / `41.3` `[35,32,57]` / `26.3` `[35,34,10]` | `66.89%` (`1.04`) | `5.7` `[5,4,8]` | `2,520` / `1.321B` · `1.1385e18` (`37.95%`) | `2,717.8s` · `486.1k`/`484.5k` (`37.91%`) · `15,932`/`15,941` |
| **2** | **`C4+C11`** | **`38.22% ± 14.99%`** | `9.91% ± 3.93%` | `46.44% ± 3.29%` | `5.31% ± 3.35%` | **`3.3`** `[8,1,1]` / `18.7` `[15,23,18]` / `34.0` `[39,42,21]` | **`84.00%`** (`1.44`) | `5.0` `[5,7,3]` | `2,520` / `1.321B` · `1.1385e18` (`37.95%`) | `2,734.1s` · `483.2k`/`482.5k` (`37.76%`) · `16,506`/`16,517` |
| **3** | **`d14_768_swiglu_lap3`** | `32.44% ± 7.95%` | `8.71% ± 1.88%` | `51.56% ± 6.41%` | `4.35% ± 3.83%` | `8.0` `[3,18,3]` / **`18.3`** `[16,33,6]` / `42.3` `[38,32,57]` | `81.78%` (`1.48`) | `6.7` `[3,7,10]` | `2,222` / `1.165B` · `1.1540e18` (`38.47%`) | `2,800.2s` · `416.0k`/`414.4k` (`36.77%`) · `18,768`/`18,776` |
| **4** | **`C11`** | `30.44% ± 1.02%` | `9.61% ± 2.75%` | `49.33% ± 2.40%` | `6.28% ± 2.21%` | `6.3` `[0,18,1]` / `48.0` `[57,45,42]` / **`16.3`** `[9,23,17]` | `61.78%` (`0.89`) | `5.3` `[5,7,4]` | `2,520` / `1.321B` · `1.1385e18` (`37.95%`) | `2,680.2s` · `492.9k`/`491.8k` (`38.48%`) · `16,510`/`16,525` |
| **5** | **`C1`** | `29.78% ± 6.34%` | `6.91% ± 0.52%` | **`52.00% ± 0.67%`** | `2.42% ± 1.67%` | `24.0` `[49,20,3]` / `30.0` `[31,34,25]` / `27.0` `[14,26,41]` | `62.44%` (`1.00`) | `7.3` `[14,5,3]` | `2,695` / `1.413B` · `1.1308e18` (`37.69%`) | `2,905.3s` · `486.3k`/`486.1k` (`35.56%`) · `17,009`/`17,011` |
| **6** | **`C0`** | `22.00% ± 4.00%` | `9.31% ± 0.52%` | `50.22% ± 3.15%` | `3.86% ± 3.35%` | `4.7` `[2,3,9]` / `46.0` `[45,50,43]` / `38.0` `[42,52,20]` | `63.78%` (`1.34`) | `5.7` `[7,7,3]` | `2,520` / `1.321B` · `1.1385e18` (`37.95%`) | `2,629.5s` · `502.5k`/`501.8k` (`39.26%`) · `15,936`/`15,949` |
| **7** | **`C1+C11`** | `15.78% ± 8.44%` | `10.21% ± 2.90%` | `51.56% ± 5.43%` | `6.28% ± 1.67%` | **`42.3`** `[0,124,3]` / `37.3` `[54,10,48]` / `20.7` `[20,1,41]` | `45.33%` (`0.90`) | **`4.0`** `[4,4,4]` | `2,695` / `1.413B` · `1.1308e18` (`37.69%`) | `2,966.0s` · `476.4k`/`477.1k` (`34.90%`) · `17,649`/`17,651` |
| **8** | **`Alt-hd64`** | `18.44% ± 3.85%` | **`10.51% ± 2.08%`** | `50.67% ± 8.08%` | `2.90% ± 1.45%` | `7.0` `[12,4,5]` / `48.3` `[56,46,43]` / `33.7` `[35,38,28]` | `61.11%` (`1.00`) | `6.7` `[7,8,5]` | `2,519` / `1.321B` · `1.1381e18` (`37.94%`) | `2,668.8s` · `494.9k`/`493.9k` (`38.65%`) · `15,961`/`15,973` |
| **9** | **`C4+Alt-hd64+C11`** | `15.56% ± 6.68%` | `7.21% ± 2.38%` | `50.44% ± 1.02%` | **`7.73% ± 2.21%`** | `20.0` `[14,45,1]` / `46.3` `[27,25,87]` / `23.0` `[32,28,9]` | `53.56%` (`0.96`) | `7.7` `[4,11,8]` | `2,520` / `1.321B` · `1.1385e18` (`37.95%`) | `2,785.4s` · `474.3k`/`473.3k` (`37.04%`) · `16,536`/`16,544` |

*(Mean `dev_loss[gsm8k]` across all 9 arms: `Alt-hd64 1.0442`, `C4+Alt-hd64+C11 1.0488`, `C1 1.0556`, `C1+C11 1.0660`, `C11 1.0686`, `C4 1.0702`, `C4+C11 1.0738`, `C0 1.0767`, `d14_768_swiglu_lap3 1.0807`. Exact CLI flags & neutral WD for R3 new arms: `C4+C11` (`--depth=12 --aspect-ratio=64 --mlp-type=swiglu --laplacian-heads=3 --window-pattern=L`, `wd=0.28`), `d14_768_swiglu_lap3` (`--depth=14 --aspect-ratio=54 --head-dim=128 --mlp-type=swiglu --laplacian-heads=3 --window-pattern=L`, `wd=0.316 → 0.28`), `C1+C11` (`--depth=16 --aspect-ratio=40 --laplacian-heads=3 --window-pattern=L`, `wd=0.511538 → 0.28`), `C4+Alt-hd64+C11` (`--depth=12 --aspect-ratio=64 --mlp-type=swiglu --head-dim=64 --laplacian-heads=6 --window-pattern=L`, `wd=0.28`).)*

### 4f.4 Exact Matched-Position `2×2` Factorial (`factorial_C0_C4_C11_C4C11.json`, `scripts.diagnostics.factorial._statistics`)

To decompose the main effects of `C4` (`SwiGLU`) and `C11` (`laplacian=3`) and their interaction on exact equal-FLOPs / equal-token checkpoints, `scripts.diagnostics.factorial._statistics` was invoked directly across all `12` H100 official-eval receipts for `(C0, C4, C11, C4+C11)` × paired seeds `(42, 137, 271)` (`status = "ok"`, `draws = 10,000`, `analysis_seed = 8128`, shared stratified item draws across arms and seeds). Full checkpoint & control verification passed: **`24` unique checkpoint IDs** (`12` PT + `12` SFT, `unique_checkpoint_ids_verified = true`), **`12/12` unique `pt_meta_sha256` and `12/12` unique `sft_meta_sha256`**, `pt_controls_matched = true` (`2,520` PT steps = `1,321,205,760` tokens = `1.022417e18` PT FLOPs), `sft_controls_matched = true` (`286` `cal13` steps = `149,946,368` tokens, byte-identical `paid_batch_sha256_by_rank` per seed across all 4 arms: `s42: bb1774d6...`, `s137: c01700b1...`, `s271: 2ad0e858...`), and `interaction_symmetry_verified = true`.

#### Table 4f.4a — Exact Matched-Position `2×2` Factorial Contrasts (`factorial_C0_C4_C11_C4C11.json`, `10,000` Shared-Draw Bootstrap)

| Contrast | Exact Rational Macro `Δ` | Macro `Δ` `[95% CI]` (`pp`) | Math Family `Δ` `[95% CI]` (`pp`) | Code Family `Δ` `[95% CI]` (`pp`) | Subset `Δ` (`arith` / `gsm8k` / `py_math` / `mbpp`, `pp`) |
|---|---:|---|---|---|---|
| **`C4 - C0`** | `+1,783 / 41,400` | **`+4.31` `[+1.92, +6.63]`** | **`+7.22` `[+3.59, +10.72]`** | `+1.39` `[-1.58, +4.45]` | `+14.44` / `+0.00` / `+1.33` / `+1.45` |
| **`C11 - C0`** | `+19,667 / 765,900` | **`+2.57` `[+0.18, +4.93]`** | **`+4.37` `[+0.93, +7.90]`** | `+0.76` `[-2.44, +4.06]` | `+8.44` / `+0.30` / `-0.89` / `+2.42` |
| **`(C4+C11) - C0`** | `+9,251 / 255,300` | **`+3.62` `[+1.32, +5.92]`** | **`+8.41` `[+4.88, +12.01]`** | `-1.16` `[-4.15, +1.78]` | **`+16.22`** / `+0.60` / `-3.78` / `+1.45` |
| **`(C4+C11) - C4`** | `-91 / 13,320` | `-0.68` `[-3.07, +1.62]` | `+1.19` `[-2.43, +4.72]` | `-2.56` `[-5.63, +0.41]` | `+1.78` / `+0.60` / **`-5.11`** / `+0.00` |
| **`(C4+C11) - C11`** | `+4,043 / 382,950` | `+1.06` `[-1.41, +3.54]` | **`+4.04` `[+0.39, +7.62]`** | `-1.93` `[-5.15, +1.23]` | `+7.78` / `+0.30` / `-2.89` / `-0.97` |
| **`interaction`** | `-49,799 / 1,531,800` | **`-3.25` `[-6.64, +0.23]`** | `-3.18` `[-8.30, +2.00]` | `-3.32` `[-7.72, +1.11]` | `-6.67` / `+0.30` / `-4.22` / `-2.42` |

*(Exact 95% CIs on key subset contrasts: `(C4+C11)-C0` `math/arithmetic` `[+10.89, +21.78]` [`+73/450`]; `(C4+C11)-C4` `code/python_math` `[-10.44, +0.00]` [`-23/450`]; `interaction` `math/arithmetic` `[-15.56, +2.01]` [`-1/15`] and `code/python_math` `[-11.78, +3.33]` [`-19/450`]. Shared-draw factorial macro CIs agree with per-contrast cluster macro CIs in Table 4f.3a within `<= 0.05 pp` (and all family CIs in `r3_summary.json` within `<= 0.14 pp`) while matching exact point deltas identically.)*

### 4f.5 Key Scientific Findings & Next Decision Gate

1. **Top-3 Are All SwiGLU & Significantly Beat `C0`:** The top three architectures across all 9 H100 arms are **`#1 C4` (`25.66%`, `+4.31 pp [+1.92, +6.63]`)**, **`#2 C4+C11` (`24.97%`, `+3.62 pp [+1.30, +5.94]`)**, and **`#3 d14_768_swiglu_lap3` (`24.26%`, `+2.92 pp [+0.56, +5.26]`)**, with `#4 C11` (`23.92%`, `+2.57 pp [+0.18, +4.93]`) the only non-SwiGLU arm significantly above `C0`. Every arm lacking both SwiGLU and Laplacian (`C1`, `C0`, `Alt-hd64`) ranked `#5` or lower.
2. **`C4+C11` Delivers #1 Math & New Single-Seed High, but Shows Sub-Additive Interaction (`-3.25 pp [-6.64, +0.23]`):** `C4+C11` achieved **`#1 math/arithmetic` (`38.22% ± 14.99%`; `s271 = 54.67%`)**, **`#1 math family vs C0` (`+8.41 pp [+4.88, +12.01]`)**, **`#1 arith calc%` (`84.00%`, lowest `cb = 3.3`, `nc = 18.7`)**, **`#2 dev_suite` (`14.55% ± 0.83%`)**, better `pt_val_bpb` (`1.1406`) than `C4` (`1.1420`), and a **new single-seed `dev480` high (`s271 = 28.30%`)**. However, the `2×2` factorial quantifies a negative interaction of **`-3.25 pp [-6.64, +0.23]`** (math `-3.18 pp`, code `-3.32 pp`), and `(C4+C11) - C4` (`-0.68 pp [-3.07, +1.62]`) is held back by a **`code/python_math` drop of `-5.11 pp [-10.44, +0.00]`** (`-23/450`, `46.44%` vs `C4` `51.56%`; factorial interaction `-4.22 pp` on `py_math` and `-6.67 pp` on `arith`).
3. **`d14_768_swiglu_lap3` Leads `dev_suite` (`15.08%`) & Beats `C4` on `bpb` While Undertrained (`D/S = 9.38`):** Despite training on `11.8%` fewer PT tokens (`1.165B` vs `1.321B`, `2,222` steps) across `124.26M` matmul parameters (`D/S = 9.38` vs `C4`'s `12.00`), `d14_768_swiglu_lap3` won **`3/3` paired seeds vs `C0`** (`+2.92 pp [+0.56, +5.26]`), claimed **`#1 dev_suite` (`15.08% ± 1.64%`, `s271 = 16.91%`)**, `#2 arith calc%` (`81.78%`, lowest `nc = 18.3`), and beat `C4` on **`pt_val_bpb` (`1.1405 ± 0.0001` vs `1.1420 ± 0.0009`)** with the arena's tightest bpb variance — strong evidence of headroom when scaled to Stage B (`2.2e18–2.6e18` PT FLOPs, `D/S ~ 20`).
4. **`C1+C11` Posts `#1 pt_val_bpb` (`1.1370`) but Is Ruined on `dev480` by `cb` Hijacking (`42.3` Mean, `s137 cb = 124`):** `C1+C11` delivered the best `pt_val_bpb` across all 9 arms (`1.1370 ± 0.0006`, `-0.0034` vs `C0`, `-0.0050` vs `C4`), `#2t mbpp_easy` (`6.28%`, tied with `C11`; lowest `mbpp syn = 4.0` across all 3 seeds), and `s42 dev480 = 24.13%` (`cb = 0`), but catastrophic `code_block` hijacking on **`s137` (`arith cb = 124/150`, `calc = 7.33%`, `arith = 6.67%`, `dev480 = 16.84%`)** dragged its 3-seed mean to `#7` (`20.96% ± 3.74%`, `-4.70 pp [-7.19, -2.24]` vs `C4`).
5. **Clean Elimination of `Alt-hd64` Across R2 + R3 (`#8` & `#9`):** Both `#8 Alt-hd64` (`20.63%`, `-5.03 pp [-7.51, -2.64]` vs `C4`, `0/3` wins) and `#9 C4+Alt-hd64+C11` (`20.23%`, `-5.42 pp [-7.93, -2.90]` vs `C4`, `0/3` wins; `arith` collapsed to `15.56%`, `-20.89 pp` vs `C4`, despite `#1 mbpp 7.73%` and `#3 dev_suite 14.13%`) trail `C0` and lose significantly to `C4`, cleanly eliminating `head_dim=64`.
6. **Next Decision Gate (Stage A Exit → Stage B Pre-Scale Review):** Select Stage B architecture finalists from the three SwiGLU winners (`C4`, `C4+C11`, `d14_768_swiglu_lap3`, plus deciding whether `C1+C11`'s `1.1370` bpb warrants a `U1`-style zero-`SmolTalk` format-hijacking test), lock PT packing (`bos_bestfit` vs `lossless`), and design a Stage B SFT recipe that reconciles the `U1`/`U3` trade-off (`cb <= 2` without starving `mbpp`).

---

## 5. Running Code & Infrastructure Fixes Log

### 5.1 Repository Commits (`df75439`..`907e48e`, all `2026-12-08`)

| Commit | Files Touched | Substance of Fix / Upgrade |
|---|---|---|
| `df75439` | `runs/rcp_qwen_pipeline.sh`, `scripts/data_audit/qwen_{prepack_cli,python_synth_check,tinygsm_check}.py`, tests | Rescued Lane 1 (`tinygsm`, `budget=768`) and Lane 2 (`python_synth`, `budget=1024`) check rubrics, gates, and thinking budgets. |
| `0e19307` | `scripts/data_audit/qwen_tinygsm_check.py`, `tests/test_qwen_tinygsm_prepack.py` | Clarified TinyGSM `BLIND_RUBRIC` to emit units for measurements, currency, and percentages (lifted `unit_scale_separation` from `83.3%` → `90.0%`, passing Lane 1 gate). |
| `7e01030` | `runs/experiment.sh`, `runs/rcp_qwen_pipeline.sh`, `scripts/data_audit/qwen_tinygsm_check.py`, tests | Fixed `square-in` area regex, added pipeline `max_completion_tokens` budget guard, and enforced `allowlist_path` SHA-256 spec parity. |
| `feacf5a` | `docs/experiment-plan.md`, `runs/experiment.sh`, `tests/test_experiment_runner_v81.py` | Upgraded experiment plan to Stage 0–C v8.1 and wired architecture, SFT, and `KEEP_CKPT_STEPS` env knobs into `runs/experiment.sh`. |
| `9009706` | `runs/experiment.sh`, `tests/test_experiment_runner_v81.py` | Required distinct `SFT_PARENT_TAG` when `SFT_SOURCE=sft` (preventing accidental checkpoint self-overwrite during 2-stage SFT) and expanded runner tests. |
| `2e639a4` | `scripts/evaluate_dev_loss.py`, `tests/test_dev_loss.py` | Fixed late-binding task closure bug in `export_holdout_slices` and added regression test suite. |
| `fe3a044` | `docs/experiment-plan.md` | Restored full methodological protocols and D01–D07 operational governance into the v8.1 experiment plan. |
| `907e48e` | `docs/experiment-plan.md` | Fixed CLI incompatibilities, D02–D07 exact commands, and dropped safeguards in the experiment plan. |

### 5.2 RCP Cluster Runner Fixes (`$MAIN_ARM/jobs/`)
- **Preemption-Safe R1 Worker (`cs433-main-stageA-r1-worker.sh`):** Enabled periodic `--save-every=500` PT checkpoints, added `find_resumable_pt_step()` validation across all `NPROC` optimizer shards before passing `--resume-from-step`, and added per-arm completion sentinels so preempted workers skip already-finished arms cleanly.
- **Resumed-Run Telemetry & Aggregation Fixes (`cs433-main-stageA-r1-worker.sh`, `cs433-main-stageA-r1-aggregate.py`):** Switched `pt_training_seconds` / `pt_wall_tok_per_sec` to checkpoint cumulative `loop_state.total_training_time` (preserving `pt_last_segment_wall_seconds` separately), skipped the first 10 process-local steps for steady-state `tok/s` and MFU (excluding cold-compile resume steps), logged `pt_resumed_from_step`, and computed paired stratified bootstrap `Δ vs C0` (seed `8128`, `10,000` draws) plus per-subset error breakdowns directly into `r1_summary.json`.
- **R1.5 Fair-Chance D01 & Neutral Muon `--weight-decay` Fixes (`stageA_r15` jobs):** Extended D01 precheck (`d01_precheck_extra.json`) to validate single-owner tied-parameter optimizer accounting (`one_owner_per_tensor_ok = true`, `duplicate_tensor_owners = 0`) and KV-slot parity for `C5`/`C9`/`C8`, and passed exact `S_model / S_ref`-normalized CLI `--weight-decay` (`C5: 0.208000`, `C9: 0.172000`, `C8: 0.178333` → logged effective `0.280000`/`0.279999`) so every R1/R1.5 PT base trains at identical effective initial Muon decay.
- **R1.5a/b SFT Calibration & Automated Hold-Gate Harness (`stageA_r15` / `stageA_r15b`):** Wired native `chat_sft --sft-exposure` (with `--require-exact-steps`) into `cal1..cal8` to record exact per-lane token/target shares, realized epochs, unique conversations, and padding into `c0_cal_summary.json` / `c0_cal_v2_summary.json`; added automated lock-gate evaluation (`auto_proceed_phase_c = false` hold guard), paired stratified bootstrap (`seed 8128`, `10,000` draws) against both R1 `C0 s13` and Stage 0 `C0 lossless s15`, and explicit `eligible_for_s_bal` separation excluding Stage 0 horizon control `cal8` from R1 `S_bal` selection.
- **R1.5 Mechanistic Diagnostics Pipeline (`stageA_r15/diagnostics/`):** Added automated real-text `dev_holdout` `C6` `mid_depth_read` gate telemetry (`c6_gate_summary.json`), `C5`/`C9` post-PT `loop-probe` runs (`c5_pt_loop_probe.json`, `c9_pt_loop_probe.json`), 8-arm `dev_panel_480` `number_not_final` forensic auditing (`r1_number_not_final_audit.json`), and unified 11-base PT + diagnostic aggregation (`r15_phaseAB_summary.json`).
- **R1.5c/d (`v3`/`v4` & Wave 2) Native-Toolkit & Provenance Script Upgrades (`stageA_r15` Wave 1/Wave 2 runners & aggregators):** Upgraded `c0_cal_v3_summary.json` (`cal9..cal12`), `c0_cal_v4_summary.json` (`cal13..cal14`, `s0_{lossless,bestfit}_cal13`), and `r15_summary.json` (`11`-architecture screen) pipelines to emit and validate full native `scripts.diagnostics` provenance receipts per run: frozen `partition`-derived `dev_panel_480_official/development` (`panel_sha256 = ceb8f2648d369e0a...`) strictly scoped to `panel=development` via `official-eval` (`official_eval_receipt.json` with `panel_sha256`, `rows_sha256`, `summary_sha256`), including an official `r1_c0_s13_official_ref` re-evaluation so every `paired-eval` contrast pairs native receipts under the identical `panel_sha256`, `telemetry-summary` (`telemetry_summary.json`), `paired-eval` (`pairs_*.json` + `paired_eval_*.json` reconciled to `<= 1e-6` on `macro_delta` and exact `0.000000` on `macro_ci95` against stratified item bootstrap), native `chat_sft --sft-exposure` (`sft_exposure.json`), and automated post-SFT `loop-probe` receipts on `C5`/`C9`. Added v3 `arith_nnf`/`mbpp_syn` lock-gate checks, v4 Tier-1/Tier-2 anti-stall lock selection (`not_blown_up` + `fallback_anti_confound_passed`) with `eligible_for_s_bal` isolation for Stage 0 packing checks, and an explicit `r2_launch_status = "held_pending_inter_round_review"` hold guard.
- **Stage A R2 Pre-Launch Hygiene, `S_r2` Micro-Gate, & 21-Run Multi-Seed Worker / Aggregator Fixes (`stageA_r2` workers & aggregators):**
  - Added pre-launch disk hygiene (`88G → 60G`, pruning cut-arm `C6/C3/C9/C2` and superseded R1/R1.5 SFT checkpoints while preserving all logs, evals, Stage 0 PT bases, and advancing R1 PT bases) and selective R2 optimizer-shard retention (`pt_optim_retained = true` on seed `42` only, `false` on seeds `137`/`271`; `sft_optim_retained = false` across all 21 runs, keeping post-R2 storage at `92G / 150G`).
  - Built the dual-anchor `S_r2` micro-gate aggregator (`s_r2_gate_summary.json`) with automated 3-tier lock-rule evaluation (`tier1_strict`, `tier2_relaxed`, `tier3_cal13_fallback` → `auto_proceed_step2 = true`) and graceful `skipped_source_revision_mismatch` handling for cross-revision native `paired-eval` comparisons against prior `cal13` receipts (backed by `seed 8128`, `10,000`-draw stratified bootstrap).
  - Upgraded the 21-run R2 worker & aggregator (`r2_summary.json`) with exact neutral Muon `--weight-decay` (`C1: 0.511538`, `C8: 0.178333`, `C5: 0.208000` → logged effective `0.280000`/`0.279999`), automated `C5` post-PT & post-SFT `loop-probe` runs across all 3 paired seeds, `18/18` native per-seed `paired-eval` reconciliation (`status = "ok"`, exact `0.000000` parity vs per-seed bootstrap), dual pooled multi-seed bootstrap vs `C0` (`pooled_cluster_bootstrap_vs_c0` resampling `480` item clusters across `3` seeds matching `scripts.diagnostics` + `pooled_1440_bootstrap_vs_c0` flattened item-seed bootstrap, `seed 8128`, `10,000` draws), repaired `arith_no_calc` (`math/arithmetic.no_calculator_call`) error extraction across both `s_r2_gate_summary.json` and `r2_summary.json`, and an explicit `r3_launch_status = "held_pending_inter_round_review"` hold guard.
- **Stage A R3 Pre-Launch Prep, SFT Unlock Aggregator, & Matched-HW Re-Eval Fixes (`sft-unlock-aggregate.py`, `cal13reval.sh`):**
  - Fixed `wrong_computation` error-type key parsing, separated `sft_only_flops` from `cumulative_train_flops`, added inherited `stage1` provenance/exposure/FLOPs accounting for `A1_tweak` (`inherited_from = "A1_c4_2stg_sm0_175m"`), added layout-matched `A100-SXM4-40GB` re-evaluation for `A3` (`A100-80GB → A100-40GB`, verified exact `0.240445` parity) and `cal13_s42_reval` (`cal13reval.sh`, `matched_hw_text_differs_count = 0` on `5/5`, enabling `8/8` native `paired-eval` receipts vs `cal13` and `8/8` vs `B_C0`), and enforced `r3_pt_launch_status = "held_pending_review"`.
- **Stage A R3 Execution, Parallel `U1/U3` Probe, & Exact `2×2` Factorial Audit (`stageA_r3` workers & aggregators):**
  - Executed `d14_768_swiglu_lap3` H100 D01 precheck (`d01_precheck_r3_d14.json`) and `3/3` `U1/U3` exact-step SFT roster preflight (`sft_u1u3_roster_preflight.json`, `>= 15%` headroom), recovered worker `w0` cleanly after an initial v1→v2 runner restart at `U1_C4` step 11 while running all `12` R3 PT jobs uninterrupted (`pt_resumed_from_step = -1`), reconciled `48/48` native `paired-eval` receipts (`status = "ok"`) and `0` `decision._bootstrap` discrepancies in `r3_summary.json` (plus `4/4` + `2/2` H2H `paired-eval` `status = "ok"` in `sft_u1u3_summary.json`), and computed the exact matched-position `(C0, C4, C11, C4+C11)` `2×2` factorial directly via `scripts.diagnostics.factorial._statistics` with full `24`-checkpoint ID & `pt_meta_sha256`/`sft_meta_sha256` verification (`factorial_C0_C4_C11_C4C11.json`).
