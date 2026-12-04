# CS-433: Team plan, version 3

*Frozen by Luca on 4 December 2026 and updated the same day with his later decisions (TinyGSM unfiltered in the
initial recipe, wider linear rule, annealing arm, experiments in sequence, stop and push after every step). It
replaces `team-plan-20261203.md`. The decisions and their dates are in `notes/steps/00-decisions.md`.*

Sources checked for every rule quoted below: the handout (`notes/workflow-dati-20261202/pdf.txt`, cited as
`pdf:line`), the repository at `1a6cfb7`, and `notes/regole-codice-progetto2.md` (cited as "code rule N").

| | |
|---|---|
| Budget | B = 3e18 FLOPs = C_pretrain + C_SFT + C_RL (`pdf:193`). We plan to at most 0.98 B; the +5% tolerance (`nanochat/compute.py:39`) is for measurement noise and is never planned on. |
| Score | ½ math + ½ code, one greedy answer of ≤ 512 tokens (`pdf:137-150`) |
| Baseline | 8.87; another identical run of the course staff scored 5.95 (`README.md:159-162`) |
| Deadline | 17 December 2026 |

## 1. In short

**Our study is the data**, with two levers: the pretraining mixture (web / math / code) and the SFT data
(sources, amount, filter). A third, smaller question comes almost for free: how much of B goes to SFT and RL.
The architecture is the starter's; only the size changes (d10, d12 or d14).

What changed from the plan of 3 December:

1. **Every step has an owner, inputs, commands, outputs, a success criterion and a log** (section 8).
2. **The release branch restarts the six training files from the starter** instead of patching the lab versions
   (decision D1). The baseline is then reproduced by construction.
3. **Definitive names** for the filter package, the filters and the data aliases, fixed before the first build
   (section 3). Names enter the data fingerprints (`nanochat/datapipe.py:379`).
4. **One table says which data each decision uses** (section 5). The official validation suite is not the only
   signal any more, and the report states where its score is optimistic.
5. **Corrected numbers**: d12 and d14 at equal FLOPs, the cost of the SFT-share curve, the seed counts.
6. **One experiment at a time.** RegMix first, then the SFT arms on bases pretrained with the mixture RegMix
   chose. The dates in section 8 are indicative: compute is not a constraint (up to 20 H200 in parallel).
7. **The safe submission is the output of the runner itself**, run on an empty base directory.
8. **The open-weight model is pointed at the code data (Magicoder for `mbpp_easy`), not at TinyGSM.** It needs a
   written exception to code rule 9. Architecture variants are screened in the lab; model size is in the main line.
9. **Five seeds wherever a decision is taken**, RegMix directly at d12, an error analysis of
   `mbpp_easy` next to `arithmetic`, and three headline questions for the report (added on 4 December).

## 2. Ground rules

- Only catalog datasets, built by `scripts/prepare_data.py`; pretraining sets only in pretraining, post-training
  sets only in SFT (`pdf:637-641`). The `fineweb` entry stays `{"registry": "fineweb", "num_shards": 4}`
  (`pdf:457-459`).
- Filters only select (`pdf:463-464`, `pdf:642`). No generated, rewritten or templated text (`README.md:730-734`).
- Model-based selection: only open-weight models of known size, run locally on RCP, with
  `data_flops = 2 × params × tokens` declared (`README.md:742-745`). No closed model reads or picks examples.
- Every threshold is fixed by the team, in writing, with a date, in `notes/steps/00-decisions.md`. This is a
  dated note, not code: no lock files, no hashes of decisions, no checks that enforce them (code rule 10).
- The fixed files of `pdf:653-662` are never edited. Check before every commit:
  `git diff --stat a5c7c4a -- <fixed files>` prints nothing.
- Python 3.10 (`.python-version`). The `ast`-based filters depend on the Python minor version.
- `data/val` is used for evaluation and model selection only (`pdf:825-826`).
- Run:ai: job names `cs433-…`; writes only under `cs433-llm/`, through `sg rcp-runai-course-ee-559-project02_AppGrpU`;
  nothing in dl-final or the shared caches. Data, CPU and check jobs may be launched and then reported to Luca.
  **Every training job (pretraining, SFT, RL) needs Luca's OK on the exact command.**
- Lab and release are separate. The release is the branch `data-v1`; RCP job scripts stay in `cs433-llm/jobs/`,
  outside the repository (code rule 9 forbids absolute paths in committed files).

## 3. Names (final, before the first build)

The filter string `module:function` is part of the source spec, and the spec is hashed into the fingerprint
(`nanochat/datapipe.py:379`). Renaming after training breaks the graders' data check (`pdf:180`).

**Package `filters/`, one module per source** (code rule 3). `datapipe.load_filter` imports `filters.tinygsm`
from the repository root (`nanochat/datapipe.py:131-134`).

| Module | Function | Keeps a document when… |
|---|---|---|
| `filters/common.py` | `in_dev_split(document, per_thousand)` | helper: the SHA-1 document key (`datapipe.doc_key`) falls in the dev bucket |
| | `in_course_exclusion_list(document, source)` | helper: the key is in `nanochat/rl_exclude.json` (`rl.excluded_problems`) |
| `filters/codeparrot.py` | `keep_parsable_python` | `ast.parse` accepts the file |
| `filters/gsm8k.py` | `keep_train` | not in the dev split, not in the course exclusion list |
| | `keep_short` | `keep_train` and at most 2 calculator calls |
| | `keep_dev` | in the dev split, not in the course exclusion list |
| `filters/tinygsm.py` | `keep_train` | not in the dev split, not in the course exclusion list |
| | `keep_linear` | `keep_train` and the program is linear (section 6) |
| | `keep_short_linear` | `keep_linear` and at most 2 arithmetic operations |
| | `keep_dev` | in the dev split, not in the course exclusion list |
| `filters/mbpp.py` | `keep_train` | not in the course exclusion list |

**Data config `configs/data/math_code.json`** (the baseline config stays untouched; alias names never collide
with it, otherwise the pipeline rebuilds a source whenever the other config is used, `datapipe.py:262-267`):

| Kind | Alias | Spec |
|---|---|---|
| pretrain | `fineweb` | `{"registry": "fineweb", "num_shards": 4}` |
| pretrain | `finemath` | `{"registry": "finemath", "num_shards": 16}` |
| pretrain | `codeparrot_parsable` | `{"registry": "codeparrot", "num_shards": 10, "filter": "filters.codeparrot:keep_parsable_python"}` |
| sft | `gsm8k_train`, `gsm8k_short`, `gsm8k_dev` | registry `gsm8k`, filters above |
| sft | `tinygsm_train`, `tinygsm_linear`, `tinygsm_short_linear`, `tinygsm_dev` | registry `tinygsm`, filters above |
| sft | `mbpp_train` | registry `mbpp`, `filters.mbpp:keep_train` |
| sft | `metamathqa`, `magicoder` | no filter; used only in experiments |

`finemath` is the **first 16 of 64 files** (about 2.5G tokens, enough for any mixture at any size we train), not a
random sample: the pipeline has no random-file option. The "random TinyGSM of the same size" arm needs no alias:
a mixture fraction takes the first x% of the shuffled source (`tasks/registry.py:69-72`).

**Other names.** Mixtures: `configs/mixtures/math_code.json` (final), RegMix runs pass mixtures inline. Model
tags: `d10_math_code`, `d12_math_code`, `d14_math_code`. Scripts: `scripts/build_dev_suite.py`, `scripts/evaluate_dev_loss.py`,
`scripts/summarize_runs.py`, `scripts/fit_mixture_regression.py`. No `v1`, `le2`, `lin` or step numbers in any
file, alias or function (code rule 4). "Initial recipe" below replaces "v1".

## 4. Budget and model sizes

N = 12·n·d² + V·d and F = 6N + 12·n·d·T (`pdf:197-210`); A100 time at 1.72e14 FLOP/s (`scripts/plan_budget.py:49`).

| Use | Size | F per token | Pretraining | FLOPs | A100 time |
|---|---|---|---|---|---|
| Optional d8 proxy | d8 (8×512, 42M) | 3.02e8 | 3,815 steps × 262,144 = 1.00G tokens | 3.02e17 (10.1% of B) | ~0.5 h |
| Baseline and 2×2 | d12 (12×768, 110M) | 7.74e8 | 2,520 steps × 524,288 = 1.32G | 1.02e18 (34.1%) | ~1.65 h |
| Experiment bases, safe lineage | d12 | 7.74e8 | 6,285 steps = 3.30G | 2.55e18 (85%) | ~4.1 h |
| Final d14 at the same C_pretrain | d14 (14×896, 164M) | 1.14e9 | 4,268 steps = 2.24G | 2.55e18 (85%) | ~4.1 h |
| Final d10 at the same C_pretrain | d10 (10×640, 70M) | 4.99e8 | 9,739 steps = 5.11G | 2.55e18 (85%) | ~4.1 h |

- The d8 batch is 256 sequences (chosen from the model size, `scripts/base_train.py:424-429`); d10, d12 and d14
  use 512. A d10 reads 5.1G tokens, so some sources repeat; the per-source epochs are logged.
- **The old "3.3G vs 2.4G" was not iso-FLOP** (85% vs 91% of B). At d14 every SFT and RL token also costs 1.47×
  more. Final rule: all sizes get the same C_total; the d14 pretraining gives up what its SFT and RL cost more, the d10
  one gains it. The exact steps come from `scripts/plan_budget.py --depth <n> --fill` at the freeze.
- Reference split for the experiment bases: 85% pretraining, up to 13% SFT + RL, at least 2% margin. RL is the
  last stage and its cost is only known after it ran (`pdf:299-306`), so the margin stays until the end.
- SFT cost at d12, from token counts measured on 4 December on the built RL sources (178 tokens per GSM8K
  conversation, 243 per TinyGSM, 162 per MBPP): one epoch of GSM8K is 1.27M tokens (0.03% of B), MBPP 0.07M, all
  of TinyGSM about 165M (4.3% of B). The baseline SFT is 44.6M tokens, of which about 75% is SmolTalk (derived:
  85 steps minus the measured task tokens). 36% of GSM8K has at most 2 calculator calls.
- RL: 1e7 math + 1e7 code tokens cost 0.7% of B at d12 (`pdf:307-316`) and 1.0% at d14; about 1 h and 1.5 h.

## 5. Which data each decision uses

The course allows the validation suite for checkpoint selection and tuning (`README.md:739`). Code rule 14 adds:
a score reported on data that also made a choice is optimistic, and the report must say so.

| Decision | Signal | Note |
|---|---|---|
| Pretraining mixture (RegMix), long-document splitting | **dev loss** (`gsm8k_dev`, `tinygsm_dev`, `mbpp_train` pipeline val split) | never the validation suite |
| TinyGSM filter, TinyGSM volume | **dev accuracy** (`gsm8k_dev`, `tinygsm_dev` as a suite); validation reported next to it | |
| GSM8K dose, MetaMath, Magicoder (also the model-selected part), SFT learning rate, SFT share and steps | **validation suite**, mean over seeds | `arithmetic` and `mbpp_easy` have no dev set in the catalog |
| RL tokens, model size | **validation suite**, mean over seeds | RL trains on the GSM8K and TinyGSM problems, so the dev sets are contaminated after RL (`pdf:542-543`) |
| Reported score | validation score of the submitted checkpoint (best of 5 seeds), plus mean ± std over the 5 seeds | stated as optimistic, the selection among seeds included; pre-RL dev accuracy given as the unbiased check |

- Dev sets: a fixed share of the document keys (`filters.common.in_dev_split`), identical for every alias of a
  dataset. Proposed: 50 per thousand of GSM8K (~370 problems), 2 per thousand of TinyGSM (~1,400). The pipeline's
  own split differs per alias (`datapipe.py:361-363`) and is used only for the loss printed by `chat_sft`.
- **Recipes are chosen on the mean over seeds.** The number of SFT steps is a hyperparameter chosen on the mean
  curve; the runner hard-codes it. The only choice made on single runs is the last one: which of the 5 final
  runs is submitted (section 7).
- An evaluation-only set of templated arithmetic was considered and rejected: a generator of problems in the
  repository is too close to rule 3 (`README.md:730-731`).

## 6. Data rules to approve (D4)

Proposed on 4 December; they become valid when the team signs them in `notes/steps/00-decisions.md`.

- **CodeParrot.** Keep a file iff `ast.parse(text)` returns under Python 3.10; `SyntaxError`, `ValueError`,
  `RecursionError` and `MemoryError` mean "drop". This also drops Python 2 files; the share is measured at step 03.
- **TinyGSM linear** (an arm of step 11, not part of the initial recipe). Keep a conversation iff the assistant
  program (a) parses; (b) is one function `solution` without arguments; (c) has a body made of an optional
  docstring, assignments `name = expression` (also written `x += e`, `-=`, `*=`, `/=`, or with a type annotation)
  and one final `return expression`; (d) uses in expressions only numbers, names assigned earlier, `+ − × ÷`, unary minus and
  parentheses; (e) evaluates with `fractions.Fraction` without an error (no division by zero, no unknown name).
  The value of the result is not a criterion.
- **TinyGSM short linear.** Linear and at most 2 binary operations in the whole program.
- **GSM8K short.** At most 2 calculator calls in the solution (parts of type `python`, `tasks/gsm8k.py:62-75`).
- **Course exclusion list on SFT.** The 2 GSM8K, 55 TinyGSM and 32 MBPP documents of `rl_exclude.json` overlap the
  evaluation pools. The pipeline drops them only from the RL problems (`scripts/prepare_data.py:207`), and the
  graders repeat decontamination against the hidden suite (`README.md:740-741`). This is the course's list, read
  from a fixed file; it is the one lookup we accept under code rule 9.
- **Human check.** After the build, one team member reads 50 kept and 50 dropped TinyGSM programs (random, by
  hand) and signs the rule. No assistant reads examples; assistants see counts per rejection reason only.

## 7. Seeds, noise and the adoption rule

| Experiment | Runs |
|---|---|
| Baseline | 5 seeds (42, 1, 2, 3, 4) |
| Noise split | 3 baseline bases × 3 SFT seeds: how much noise comes from pretraining, how much from SFT |
| 2×2 | 5 pretraining seeds per pretraining recipe, 1 SFT per cell and base |
| RegMix at d12 | 16 mixtures × 3 seeds, plus 3 seeds on the predicted optimum |
| Annealing arm | constant vs annealed mixture, 3 seeds each |
| SFT arms | the same 5 bases for every arm, compared in pairs |
| Final d12 vs d14 | 5 seeds per size |
| Submission | the best of the 5 final runs on the validation suite; its seed is then written in the runner |

- Five seeds wherever a decision is taken (compute is not a constraint). Pretraining mixtures cannot be
  paired like SFT arms, so the mixture study gets 16 mixtures × 3 seeds.
- `--seed` sets the initialization and the data order. Pretraining: a seeded permutation of the (file, row group)
  list of each source in `nanochat/dataloader.py`, identical on all ranks, with the position in the permuted list
  as resume state. SFT: a seeded shuffle in `tasks/registry.py` (not in `tasks/common.py`, which fixed task files
  import). **Seed 42 is the stock order**, so the baseline runs the starter's code path.
- We do not use the `seed` key of the data config: it changes fingerprints and splits (`datapipe.py:279,339,361`).
- **Adoption rule.** A change is adopted when the paired difference (same pretraining seed) has the same sign on
  every base and its mean is at least 2 standard errors. Otherwise it is reported as "within noise".
- **Submission (Luca, 4 December):** we submit the checkpoint of the best of the 5 final runs on the validation
  suite. This is model selection, which the course allows (`README.md:739`); the report says so and gives mean ±
  std. It must be the checkpoint of that run, not a re-run: two runs of the same script with the same seed already
  differ by 2.9 points (`README.md:161-162`), so a re-run is a new draw. Graders who re-run the runner will on
  average land below the reported score (`pdf:362-363`); the report states the expected gap.

## 8. Steps

Each step is closed by a log `notes/steps/NN-name.md` with: date and time, branch and commit, objective, what was
done and how, files touched, commands and jobs (job name, GPUs, duration), numbers, deviations and why, decisions
and who took them, FLOPs spent (training and C_data), next step. "Log" below lists only what is specific.

Job template (image: the one of the previous `cs433-…` jobs, to copy into the first log):

```bash
runai submit cs433-<name> -p course-ee-559-project02-civilla --image <image> \
  --existing-pvc claimname=course-ee-559-project02-scratch,path=/mnt/course-ee-559-project02/scratch \
  --run-as-uid 307676 --large-shm --node-pools default --gpu <0|1|4> \
  --command -- bash -c "cp /mnt/course-ee-559-project02/scratch/cs433-llm/jobs/<script>.sh /tmp/ && bash /tmp/<script>.sh"
```

GPU jobs never build data: an idle GPU is killed after 2 h. Data is built in CPU jobs first.

**How the steps run (Luca, 4 December).** Opus agents write the code; the orchestrator checks it and writes the
log. One experiment at a time, in the order of the steps: only the seeds of one experiment run in parallel. No
training starts before the code of steps 01–06 is closed. After every step the work stops and waits for Luca's
OK; then the step is committed and `data-v1` is pushed.

### 00. Decisions and forum post — 4–5 Dec — owner: Luca, with the team
- **Objective:** freeze names, data rules and open choices before any code.
- **Input:** this plan; sections 3, 5, 6; decisions D1–D7 (section 11).
- **Actions:** the team signs `notes/steps/00-decisions.md`. One post on Ed (`project2-optionA`) about the
  `_Spill` bug of the fixed `datapipe.py`.
- **Output:** the signed note; the Ed post.
- **Success:** every D-item has an answer, a name and a date.
- **Log:** the decisions, verbatim.

### 01. Release branch — 5 Dec — owner: data person, agent writes
- **Objective:** a branch `data-v1` without the old process, on which the smoke test passes.
- **Input:** `main` at `1a6cfb7`; starter `a5c7c4a`; decision D1.
- **Actions:**
  1. `git switch -c data-v1`.
  2. Restore from the starter: `git checkout a5c7c4a -- nanochat/gpt.py nanochat/dataloader.py scripts/base_train.py scripts/chat_sft.py scripts/check_flops.py scripts/plan_budget.py`.
  3. Delete: `approved_*.py`, `v28_*.py`, `catalog_*.py`, `scripts/data_audit/`, `scripts/diagnostics/`,
     `scripts/mini_views.py`, `scripts/mini_arena_cost.py`, `scripts/experiment.py`, `scripts/sft_validation.py`,
     `scripts/pt_schedule.py`, `scripts/profile_data_build.py`, `nanochat/_packing.py`, `nanochat/sft_packing.py`,
     `nanochat/loss_eval.py` if unused after the restore, `configs/data/focused*`, `configs/data/audit_*`,
     `configs/data/fineweb_long_horizon*`, `configs/mixtures/focused.json`, `configs/mixtures/fineweb_long_horizon*`,
     `configs/plans/step4-*`, `docs/`, and the tests of deleted modules.
  4. Restore `README.md` from the starter; our sections are written step by step.
  5. CPU job `cs433-smoke`: `bash runs/smoke_cpu.sh`, `python -m pytest tests/`, `python -m scripts.check_flops`.
- **Output:** commit on `data-v1` (not pushed).
- **Success:** the fixed-file diff is empty; smoke, tests and `check_flops` pass;
  `git grep -nE "approved|v28|catalog_pt|focused|seal|DeepSeek|mini_views|data_audit"` prints nothing; no `.py` in
  the repository root.
- **Log:** list of deleted paths with line counts; the grep output.

### 02. Filters — 5 Dec — owner: data person
- **Objective:** the package of section 3, implementing the rules of section 6.
- **Input:** signed rules (step 00).
- **Actions:** write `filters/`, `configs/data/math_code.json`, and behavioural tests in `tests/` (one kept and
  one dropped example per rule, written by hand as tiny programs, not copied from the datasets). README layout
  updated in the same commit.
- **Output:** commit.
- **Success:** `python -m pytest tests/` passes; `ruff format` on our files only; no function over ~80 lines.
- **Log:** the rule text as implemented; test names.

### 03. Data build and audit — 5–6 Dec — owner: data person
- **Objective:** build every source of `math_code.json` once; measure what the later steps need.
- **First, before the build:** a CPU job counts how many TinyGSM programs each rule of the linear filter drops
  (counts per reason, no example is read). The team reads the counts and signs the rule, or changes it.
- **Input:** commit of step 02; raw downloads already under `base/raw`.
- **Jobs:** `cs433-data-build` (CPU, `--gpu 0`): pretraining sources on the pod's local disk, then copied to NFS
  (the `_Spill` reader keeps stale bytes across parts, `datapipe.py:165-170,182-187,353`; the buffer is 4 KB on
  local disk and 32 KB on NFS); SFT sources on NFS; `prepare_data --rl`; `scripts.build_dev_suite`.
  `cs433-data-audit` (CPU): rebuild `fineweb` on local disk and compare its fingerprint with the one on NFS
  (`3ffcc40e161c…`); for the pretraining sources check that every output document is a raw document that passes
  the filter; count tokens per SFT source and per pretraining source with the fixed tokenizer.
- **Output:** manifests; `logs/cs433-data-build-*.log`; a JSON with counts per stage, rejection reasons per rule,
  tokens per source; the dev suite directory.
- **Success:** no crash; the `fineweb` fingerprints match; the filters find all 89 documents of the course list
  (32 MBPP, 2 GSM8K, 55 TinyGSM; duplicates may add a few); every alias of a dataset has an empty
  intersection with its dev alias; `codeparrot_parsable` holds at least 0.8G tokens (else lower the code weights
  allowed in step 10); the human check of section 6 is signed.
- **Log:** counts per stage and per reason; tokens per source; SFT cost per epoch at d12 and d14; build times;
  fingerprints.

### 04. Seeds — 6 Dec — owner: training person
- **Objective:** `--seed` controls initialization and data order in pretraining and SFT (section 7).
- **Input:** branch after step 01.
- **Actions:** edit `nanochat/dataloader.py`, `scripts/base_train.py`, `scripts/chat_sft.py`, `tasks/registry.py`.
  Tests: seed 42 yields the starter's batches on tiny data; two seeds differ; two simulated ranks share the
  permutation and read disjoint row groups; resume continues without repeating.
- **Output:** commit.
- **Success:** tests pass; smoke passes.
- **Log:** design of the permutation and of the resume state.

### 05. Long documents in the loader — 6 Dec — owner: training person
- **Objective:** stop losing long documents to cropping. Today the share of a source is counted before packing
  (`dataloader.py:120`) and documents that do not fit are cropped (`:150-154`). On the lab mixture, code was
  19.9% of the fetched tokens and 7.4% of the delivered ones (`docs/experiment-plan.md:78`); to re-measure.
- **Actions:** option `--long-documents crop|split` in `base_train`, default `crop` (stock). With `split`, the part
  that does not fit goes back to the buffer instead of being dropped; continuation pieces get no BOS. Train
  loader only: the validation loader stays stock so that bpb stays comparable (`dataloader.py:88-94`). CPU replay
  that prints delivered shares for a mixture under both settings.
- **Output:** commit; a table of delivered shares.
- **Success:** tests (no token lost or duplicated on tiny data; `crop` identical to the starter; resume); with
  `split`, delivered shares within 1 point of the mixture weights.
- **Log:** the table; the design choice on BOS. **Adoption is decided in step 10**, not here.
- **Mixture schedule (for the annealing arm of step 10):** an option of `base_train` that switches to a second
  mixture for the last part of the run, recorded in the checkpoint and consistent with resume; off by default.

### 06. Runner, launcher, results — 6 Dec — owner: training person
- **Objective:** `runs/experiment.sh` for the initial recipe; a launcher for N configs × N seeds; a results table.
- **Actions:** `runs/experiment.sh` from `runs/baseline.sh` (data, `--rl`, tokenizer, pretraining, SFT,
  evaluation, packaging; `NPROC`; no absolute paths). `scripts/summarize_runs.py` reads result JSONs and prints
  mean ± std per recipe and subset. The launcher lives in `cs433-llm/jobs/` (names `cs433-…`, resumable with
  `--resume-from-step`, one result JSON per run with commit, seed and FLOPs). A compute log
  `notes/steps/compute-log.csv`, one line per training run: the report must give the exploration compute
  (`pdf:806-808`).
- **Initial recipe (D7):** pretraining `fineweb:0.5,finemath:0.3,codeparrot_parsable:0.2` (the course's untuned
  example, `configs/mixtures/example_math_code.json`), 6,285 steps; SFT
  `gsm8k_train:16,mbpp_train:8,tinygsm_train:0.13`: **TinyGSM is not filtered** in the initial recipe. The
  fraction is set at step 03 to give about 90,000 rows. In tokens: 20M GSM8K + 22M TinyGSM + 0.5M MBPP ≈ 43M, the
  same C_SFT as the baseline (44.6M). Half of the tokens are in the math format and half in the code format,
  because each family is half of the score. The 2×2 then compares what is in the SFT, not how long it is. Weak
  point: 16 epochs of GSM8K; step 11 tests it. The filters of section 6 are arms of step 11 and enter the recipe
  only if they win.
- **Success:** the runner passes `make_submission.check_runner` (`scripts/make_submission.py:63-72`); a depth-4
  run of the runner on an empty base directory ends with `OK, within budget` and no data warnings.
- **Log:** the runner text; the launcher command lines.

### 07. Baseline × 5 — 6–7 Dec — owner: training person — **training: needs Luca's OK**
- **Objective:** the noise of the baseline, and proof that the release code reproduces it.
- **Jobs:** 5 × `cs433-baseline-s<seed>` (1 GPU, ~1.8 h): the flags of `runs/baseline.sh:49-66`, plus `--seed`.
- **Output:** 5 result JSONs; C_total 1.057e18 each.
- **Success:** every ledger shows 35.2% of B; the mean is between 5 and 10. Outside that range: stop and compare
  with the starter before any other training.
- **Log:** score and subsets per seed, mean ± std, FLOPs (5.3e18 in total).

### 08. Safe lineage and safe submission — 6–8 Dec — owner: training person — **needs Luca's OK**
- **Objective:** a valid submission above the baseline, produced by the runner from nothing.
- **Jobs:** `cs433-safe-data` (CPU): the data and tokenizer commands of the runner on a new empty
  `NANOCHAT_BASE_DIR`. Then `cs433-safe-run` (guaranteed A100, not preemptible): `bash runs/experiment.sh` on the
  same directory; built sources are skipped (`datapipe.py:262-266`), so the GPU is never idle for 2 h.
- **Output:** `submission/` with checkpoint, data card, data manifest, runner; evaluation JSON.
- **Success:** `evaluate --submission` prints `OK, within budget`; `make_submission` prints no warning; the data
  card has `how_used` and `notes` filled; the score is above the baseline mean of step 07 by more than 2 of its
  standard deviations. If not, the safe submission becomes the best 2×2 cell of step 09, re-run at full budget.
- **Log:** ledger, fingerprints, score, wall time per stage. The bases of step 11 are trained later, with the mixture of step 10.

### 09. The 2×2, error analysis, early RL — 7–8 Dec — owner: analysis person — **needs Luca's OK**
- **Objective:** does SFT or pretraining matter more? What fails per subset?
- **Jobs:** at baseline scale (2,520 steps): {baseline mixture, initial mixture} × {baseline SFT, initial SFT},
  5 pretraining seeds (the baseline-mixture bases are those of step 07). `evaluate --save-outputs` for every cell.
  One RL arm (1e7 + 1e7 tokens) on one initial-recipe SFT checkpoint.
- **Output:** a 2×2 table with mean ± std; per-subset tables; a list of error types for `arithmetic` (does the
  model open a calculator call? is the expression valid? is the final number the last one?) and for `mbpp_easy`
  (does the code parse? is the function name the one asked? does it fail on logic?). Format check on the math
  subsets: the share of answers that are a code block instead of text with a final number. The noise split of
  section 7.
- **Success:** the four cells are separated or declared within noise by the rule of section 7; the `arithmetic`
  and `mbpp_easy` diagnoses each name one concrete cause; the code arms of step 11 are written from the latter.
- **Log:** tables; FLOPs (5 new bases ≈ 5.1e18, SFT and RL ≈ 0.6e18).

### 10. RegMix at d12 — 7–10 Dec — owner: data person — **needs Luca's OK**
- **Objective:** choose the pretraining mixture by regression over mixtures trained at d12, baseline scale
  (2,520 steps, a third of B). The "small scale" is the shorter run; the large one is the full-budget final.
- **Fixed before launch, in the step-00 note:** the design, the metric, the decision.
  - Design: the 15 mixtures with weights in multiples of 0.2 and web ≥ 0.2, plus 0.5/0.3/0.2; 3 seeds each; d12,
    2,520 steps; then the initial SFT. One mixture is repeated with `--long-documents split` (3 seeds).
  - Metric (one number): the masked loss in bits per byte on the dev sets after the initial SFT, ½ math
    (`gsm8k_dev`) + ½ code (½ `tinygsm_dev`, ½ `mbpp_train` val split). Dev accuracy and the validation score are
    saved next to it.
  - Fit: quadratic mixture model (6 coefficients, 16 points), leave-one-out error reported. The optimum is searched
    on a 0.05 grid inside web ≥ 0.2.
  - Check: the predicted optimum is trained with 3 seeds.
  - Decision: the predicted optimum, if it is not worse than the best grid mixture on dev accuracy by the rule of
    section 7; otherwise the best grid mixture. `split` is adopted if it is not worse on the metric.
- **Jobs:** 48 + 3 + 3 × `cs433-regmix-…` (1 GPU, ~1.8 h each); `scripts.fit_mixture_regression`. The bases of
  steps 07 and 09 are reused for the two mixtures they already cover.
- **Output:** a table of 16 mixtures; the fitted surface (figure); the chosen mixture, weights rounded to
  3 digits, in `configs/mixtures/math_code.json`.
- **Success:** leave-one-out error below the seed standard deviation; the check run lands within 2 standard
  errors of the prediction, or the miss is reported and the best grid mixture is used.
- **Log:** all 54 results, the fit, the decision. FLOPs ≈ 5.7e19.
- **Annealing arm, after the decision:** the chosen mixture held constant against the same mixture with more
  math and code in the last 20% of pretraining and the same total shares per source, so that only the order
  changes. 3 seeds each, baseline scale. Adopted only if it wins by the rule of section 7. The phase weights are
  fixed in the log of this step before the runs.
- **Optional, off the decision path:** the same 16 mixtures at d8 (2 seeds, ~0.5 h each, 9.7e18 FLOPs), to report
  whether a proxy 3× cheaper ranks the mixtures like d12.

### 11. SFT arms — after step 10 — owner: analysis person — **needs Luca's OK**
- **Objective:** the SFT recipe, chosen on the pretraining it will be used with.
- **Input:** 5 new bases of 6,285 steps (seeds 42, 1–4), pretrained with the mixture chosen in step 10.
- **Order:** (1) baseline SFT vs initial SFT, to confirm at full scale what the 2×2 showed at a third of the
  budget; (2) the arms, each changing one thing from the initial recipe, on the same 5 bases; (3) one run with
  all adopted changes together against the initial recipe: they are kept only if together they still win.
- **Arms:** `tinygsm_train` at 0.13 / 0.5 / 1 with GSM8K fixed (volume, and the format check of step 09 as the
  math share falls from 47% to 12%); **the filters**: `tinygsm_linear` and `tinygsm_short_linear` against the
  same number of rows of `tinygsm_train`; `gsm8k_train` ×4 / ×8 / ×16 and `gsm8k_short` added; `metamathqa` at
  0 / 0.1 / 0.5 / 1 (the only large source in the math format, 240K problems, no calculator calls);
  + `magicoder`. About 13 arms × 5 bases, 5–25 min each. Main arms for the report: `tinygsm_short_linear` and
  `gsm8k_short` ("data at the difficulty of the target"). Code arms are added after the `mbpp_easy` diagnosis
  of step 09.
- **Output:** one table, arms × subsets, mean ± std, dev accuracy next to validation.
- **Success:** every arm is adopted, rejected or "within noise" by the rule of section 7; the SFT recipe is
  written as one mixture string.
- **Log:** table; C_SFT per arm; decisions. FLOPs ≈ 1.3e19 (5 bases) + ~8e18 (arms).
- **Note:** these arms do not have the same total budget (85% + their SFT). They are a dose-response on fixed
  bases; the iso-budget comparison is step 12.

### 12. Stage allocation: SFT share, SFT steps and learning rate, RL — 9–11 Dec — **needs Luca's OK**
- **Objective:** how much of B goes to SFT and RL.
- **Runs:** on the 5 bases, with the SFT recipe of step 11: `--init-lr-frac` 0.4 / 0.8 / 1.2;
  `--save-every` 50 with evaluation of every checkpoint (the mean curve gives the number of steps); RL with
  (math, code) tokens = (1e7, 0), (0, 1e7), (1e7, 1e7), (2e7, 2e7) on the best SFT. Iso-budget confirmation of
  the SFT share only for the two best shares, in step 14.
- **Success:** a learning rate, a number of SFT steps and an RL setting chosen on the mean over 5 bases.
- **Log:** curves and tables; C_SFT and C_RL per arm.

### 13. Freeze — 11 Dec — owner: Luca
- **Objective:** freeze data config, mixture, SFT recipe, RL tokens; plan d10, d12 and d14 at equal C_total.
- **Actions:** `plan_budget` for the three sizes with the measured SFT and RL costs; `check_flops` for each; rebuild
  only if the set of aliases in the lineage changed; runner updated; all tests; commit.
- **Success:** the three plans end at ≤ 0.98 B; `check_flops` passes for depth 10, 12 and 14; the checklist of code rule
  15 passes.
- **Log:** the three budget tables; fingerprints; the frozen commit.

### 14. Final runs: d10, d12, d14 — 11–12 Dec — **needs Luca's OK**
- **Objective:** choose the size (and confirm the SFT share) at full budget.
- **Jobs:** 5 seeds × {d10, d12, d14} with the frozen recipe (15 lineages, ~5 h each); if step 12 left two SFT
  shares, the second share on d12 only. The runner reads the seed from `SEED`, with a default.
- **Not checked here:** the mixture was chosen at a third of the budget (step 10); the finals do not compare
  mixtures at full budget.
- **Success:** the size is chosen on the mean by the rule of section 7; if within noise, d12 (cheaper to
  re-run, more tokens per parameter). Each of the 5 runs of a size executes the commands of the runner at the
  frozen commit, with its seed; the submitted checkpoint is the best of the chosen size.
- **Log:** tables, ledgers. FLOPs ≈ 4.5e19.

### 15. Submission — 12–13 Dec — **needs Luca's OK**
- **Objective:** the submitted checkpoint, from the runner, at the commit that will be tagged.
- **Jobs:** `make_submission` on the best run of step 14, after setting its seed as the default `SEED` of the runner. One more full run
  of the runner on a new empty base directory (guaranteed A100), as proof that it rebuilds everything.
- **Success:** as step 08; the ledger equals the plan of step 13; the fingerprints equal those of step 13; the
  validation score of the proof run lies within the seed range of step 14. No file that affects data or training
  changes after this run.
- **Log:** everything `make_submission` and `evaluate --submission` print. **Renew the Claude login by 12 Dec.**

### 16. Analysis, report, tag — 13–17 Dec — owner: analysis person, all review
- **Objective:** the 4-page report and the tagged commit.
- **Three headline questions:** SFT or pretraining? What does the mixture surface look like, and does the regression
  predict a mixture we did not train? What unlocks `arithmetic`? Everything else goes to the appendix.
- **Content required by the rubric (`pdf:671-702`):** compute table (C_pretrain, C_SFT, C_RL, shares, C_data, RL
  tokens); exploration compute from `compute-log.csv`; the ablations of steps 09–14 with their grids; per-subset
  error analysis; decontamination analysis from the manifests; the model-size and stage-allocation trade-offs;
  the statement of section 5 on the validation score; data card.
- **Success:** every number traces to a result JSON; the README matches the code; tag on the commit of step 15
  plus documentation only.

## 9. Optional levers (after step 11, never on the critical path)

| Lever | Rules | When | Cost | Expected gain | Verdict |
|---|---|---|---|---|---|
| **A. Selection of Magicoder for `mbpp_easy`** with a local open-weight model (Qwen3-4B-Instruct, parameters counted from the loaded weights). The model scores each of the 38K problems on one fixed question: is this a short, self-contained Python function with a clear specification, like MBPP? The threshold is fixed by the team. TinyGSM is **not** scored: it is abundant, clean and already in the target format | Allowed by `README.md:742-745` and `pdf:643-647`. The decisions are a committed list (`pdf:362`); only our own code rule 9 (lookup table) is in the way | After the `mbpp_easy` error analysis of step 09 | < 1 GPU-h; C_data ≈ 2e17 (38K × ~700 tokens × 2 × 4e9; declared, not in B) | Unknown; `mbpp_easy` is at 0 and MBPP has only 420 problems, so this is where selected data can matter | Open it if step 09 shows that more MBPP-like data is what is missing, and Luca grants the exception to rule 9 (D6). Arms: no Magicoder, all of it, the selected part. **Owner: Luca's teammate.** The scoring script and a small pilot can be prepared now, in parallel with the main line; the arm runs after step 11. The decisions go in a committed list read by a filter in `filters/magicoder.py`, under a new alias; both names are fixed before the build. Measured at step 03: 37,784 training problems, 25.8M tokens, and 10% of the problems are longer than the model context and get cropped |
| **B. Architecture** (SwiGLU, depth/width) | Allowed (`pdf:513-514`) if `check_flops` passes and the fixed `engine.py` still runs the model | In parallel, after step 09 | Screening in the lab (`main` already has the flags): 3–4 candidates × 3 seeds at baseline scale, ~20 GPU-h | Probably ≤ 0: upstream nanochat measured SwiGLU worse (`docs/architecture-candidates.md:91`) | Screen in the lab; port to the release only a variant that wins by the rule of section 7. Model size (d10, d12, d14, stock flags, 5 seeds) is in the main line |
| **C1. `arithmetic`** | Selection and repetition only | Steps 09, 11 | In the arms | Largest: up to +19.5 points if the calculator call is learned (200 items, a quarter of the score) | Main line |
| **C2. SFT share** | Allowed (`pdf:127-128`) | Steps 11, 12, 14 | Dose-response free on fixed bases; iso-budget needs one pretraining per share | Unknown; post-training data can only enter here | Main line, two shares at most |
| **C3. Checkpoint choice** | Allowed (`pdf:533,612`) | Step 12 | Evaluation only | Best-of-one-run is mostly noise | As "number of SFT steps on the mean curve" |
| **C4. SFT learning rate** | Allowed (`pdf:528-530`) | Step 12 | ~3 GPU-h | ±1–2 points, unknown | Main line |
| **C5. RL** | Fixed stage, we choose tokens and start (`pdf:553-560`) | Early arm in step 09; grid in step 12 | 0.7% of B and ~1 h per arm at d12 | Modest on `gsm8k_easy` and `python_math`; none on `arithmetic` | Main line |
| **C6. Annealing** (more math/code at the end) | Order is ours (`pdf:821-822`, `README.md:531`) | Step 10, after the mixture is chosen | Loader schedule + resume tests (step 05); 6 runs at baseline scale | Small, uncertain | Main line since 4 Dec; adopted only if it wins |

## 10. Who does what

| Person | Owns | Steps |
|---|---|---|
| Luca | Approvals, every training OK, freeze, submission | 00, 13, 15 |
| Data | Cleanup, filters, builds, RegMix, Magicoder selection | 01, 02, 03, 10 |
| Training | Seeds, loader, runner, baseline, safe and final runs | 04, 05, 06, 07, 08, 14 |
| Analysis | 2×2, SFT arms, allocation, error analysis, report | 09, 11, 12, 16 |

The model-based selection of Magicoder (lever A of section 9) is owned by Luca's teammate.

Agents write the code and the logs; the owner reviews the diff and signs the log. Names of the three people are
filled in at step 00.

## 11. Decisions for Luca and the team (step 00)

- **D1.** Restart the six training files from the starter and delete the lab code on `data-v1` (recommended), or
  only cut the imports of the old process from the lab versions. With D1 the architecture options C1–C11 are not
  in the release.
- **D2.** The names of section 3.
- **D3.** The decision table of section 5: recipes on the mean over seeds, the submission as the best of 5.
- **D4.** The data rules of section 6 and the dev shares.
- **D5.** The Ed post of step 00.
- **D6.** Model-based selection of Magicoder (lever A): the exception to code rule 9 for the committed list.
- **D7.** The initial recipe of step 06 (TinyGSM unfiltered) and the 85 / 13 / 2 split.
