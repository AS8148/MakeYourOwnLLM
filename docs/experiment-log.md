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
