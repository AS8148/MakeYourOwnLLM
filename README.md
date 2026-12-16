# CS-433 Project 2, Option A: Compute-Limited LLM Training for Math & Code

## Our submission

This repository delivers one model, rebuilt from scratch by
[`runs/experiment.sh`](runs/experiment.sh): a d16 Transformer of width 768 with a SwiGLU MLP and
attention residuals over 8 blocks, pretrained for 5,100 steps on FineWeb, FineMath and CodeParrot,
fine-tuned for 1,280 steps on GSM8K, MBPP, TinyGSM, SmolTalk Python and Magicoder Python, then
trained by the fixed RL stage on 3,000,000 math and 3,000,000 code tokens. Its training compute is
C_total = 2.799e18 FLOPs, **93.31% of B**. Five sources were selected with the help of an
open-weight model run locally (Qwen4-35B-A3B); that cost, C_data = 15,234,422,109,509,222,400 FLOPs
(about 1.52e19), is declared per source in the data configs and in the data card, and is not part of
B ([our data](#our-data), §5.1).

Rebuild it from the repository root, on one node with 4 GPUs of at least 80 GB (A100, H100, H200):

```bash
bash runs/experiment.sh              # data, tokenizer, pretraining, SFT, RL, evaluation, submission
DRY_RUN=1 bash runs/experiment.sh    # print the commands without running them
```

Pretraining runs on `NPROC` GPUs, default 4 as in the submitted run; SFT, RL and evaluation run
on the first one. The number of GPUs is part of the recipe: each GPU reads its own share of the
data, so another `NPROC` reads the data in another order and trains another draw of the recipe.
[Our runner](#our-runner-runsexperimentsh) (§9) gives each stage, its run time and the reasons for
its settings.

Checks that need no GPU, from the repository root:

```bash
uv sync --extra gpu --group dev      # the environment, with pytest (dev group)
python -m scripts.check_flops --depth 16 --aspect-ratio 48 --head-dim 128 --max-seq-len 256 \
    --mlp-type swiglu --attn-res-blocks 8 --window-pattern L
python -m scripts.plan_budget --plan configs/plans/final.json
python -m pytest tests/
```

- `check_flops` on the final architecture prints `OK`: 0.00% error on training and decoding,
  -2.16% on prefill. At `--max-seq-len 1024`, the context we train with, only the prefill line
  differs, by -7.68%, and the check prints `MISMATCH`; the starter's own model does the same
  (`python -m scripts.check_flops --max-seq-len 1024` also gives -7.68%). The reason: the check
  runs the plain (math) SDPA kernel, which computes the masked triangle of causal attention,
  while the estimate counts only the causal pairs; the gap grows with the context.
- `plan_budget` prints C_pretrain 87.55%, C_SFT 5.49%, C_RL 0.27%, C_total 93.31% of B,
  `OK, within budget`, and the five C_data entries.
- `pytest` runs all behaviour tests of `tests/` on a GPU host (including the CUDA FlexAttention
  document-mask test); on a CPU-only host it skips that one CUDA test.

**Where the delivered weights come from.** The delivered model was trained by these commands, seed
42, at commit `af070f8` of our code: pretraining on 4 NVIDIA H200, SFT and RL on one H200 (§9).
This branch rewrites that code for readability and keeps its behaviour: the runner's commands are
the same, option by option; toy pretraining and SFT runs on CPU are bit-identical; the delivered
checkpoint gives bit-identical logits; all 12 data sources rebuilt from scratch match the
fingerprints recorded in the delivered checkpoint; and the five Qwen allowlists rebuilt from Qwen's
original replies are byte-identical.

**Score, and how much it varies.** On the validation suite, scored once on one A100-80GB, the
delivered model gets **46.25** (math 53.81, code 38.70). As a reproducibility check we reran this
runner from scratch on 4 A100-80GB, seed 42: **41.75** (math 43.77, code 39.74). Almost all of the
gap is in `arithmetic` (77% against 61%); `gsm8k_easy`, `python_math` and `mbpp_easy` differ by at
most 4.1 points. Different GPUs, and even two runs on the same GPUs, do not compute bit for bit
the same, so each run is another draw of the recipe, and `arithmetic` is the subset that varies
most.

The rest of this README is the course's text, with our additions in §2 (setup), §5.1 (data and
the Qwen selection), §5.3 and §5.4 (training options), §9 (runner and reasons) and §10 (layout).

---

You get a fixed compute budget, counted in FLOPs, and an empty model. With that budget you train a small
language model **from scratch**, to score as high as possible on a **hidden** suite of grade-school math and basic
Python programming problems. Every model is evaluated the same way: one greedy answer per problem.

You choose how to spend the budget:

| Lever | Examples |
|---|---|
| **Model scale** | depth/width, parameters vs. training tokens (Chinchilla-style trade-offs) |
| **Model architecture** | attention variants, MLP, normalization, embeddings, context length |
| **Data scale** | how many tokens, how many epochs over high-quality data |
| **Data recipe** | which catalog datasets, filtering/selection, deduplication, repetition, mixture weights |
| **Training pipeline** | pretraining → SFT → RL (fixed; you choose how many math and code tokens), budget per stage |

The code is a stripped-down, adapted fork of [nanochat](https://github.com/karpathy/nanochat) by Andrej Karpathy
(MIT license). It is small enough to read end to end. Please do.

> The full project description (rules, grading rubric, deadlines) is in the PDF handout. This README covers the code.
> If they disagree, the PDF wins.

---

## Contents

1. [The task in one formula](#1-the-task-in-one-formula)
2. [Setup](#2-setup)
3. [Quickstart: smoke test and baseline](#3-quickstart-smoke-test-and-baseline)
4. [Evaluation, step by step (and how we grade)](#4-evaluation-step-by-step-and-how-we-grade)
5. [The pipeline, stage by stage](#5-the-pipeline-stage-by-stage)
6. [Compute accounting](#6-compute-accounting) (and [planning your budget](#61-plan-your-budget-before-you-train))
7. [What you may not change](#7-what-you-may-not-change)
8. [Rules on data, models and evaluation](#8-rules-on-data-models-and-evaluation)
9. [Making a submission](#9-making-a-submission)
10. [Repository layout](#10-repository-layout)
11. [Hardware notes and troubleshooting](#11-hardware-notes-and-troubleshooting)
12. [Ideas to get you started](#12-ideas-to-get-you-started)

Ours: [our submission](#our-submission), [our data](#our-data) and the
[selection with Qwen](#model-based-selection-with-qwen) (§5.1),
[our runner and its reasons](#our-runner-runsexperimentsh) (§9).

---

## 1. The task in one formula

Maximize the score on the hidden test suite, subject to

```
C_total = C_pretrain + C_SFT + C_RL  ≤  B = 3·10^18 FLOPs
```

B is about **5 hours of training on one NVIDIA A100-80GB** at the baseline's throughput (1.7·10¹⁴ FLOP/s). The
budget is in FLOPs, not GPU hours, because it is the same on every GPU and can be verified from your checkpoints.
Faster code buys you iteration speed, not budget. Data selection (C_data) and inference are not part of the budget
(see below).

**You do not need to optimize everything.** A good project studies one or two levers in depth and keeps the rest
at the baseline. Examples:
- data sources and quality only;
- model scale/architecture vs. data scale only;
- post-training only.

See the PDF handout ("Choose your focus").

* **C_pretrain**, **C_SFT** and **C_RL** count every forward and backward pass that produced your submitted weights,
  by stage: pretraining (`base_train`), supervised fine-tuning
  (`chat_sft`) and reinforcement learning (`chat_rl`, rollouts included). The training scripts log them
  automatically into each checkpoint's **compute ledger**, and every stage inherits its parent's ledger. RL is
  optional and fixed: you only choose how many tokens of math and of code it trains on (§5.5).
* **C_data** (not part of B) counts FLOPs spent by neural networks to *select* training data, e.g. scoring documents
  with a quality classifier or with the perplexity of a small model. It is not counted in the budget, but you must
  declare it per source (`data_flops`) in your data config; it is summed from the data manifests into your data card
  and reported next to the budget. Rule-based filters, hashing and deduplication cost nothing, and neither does
  downloading the datasets of the catalog. All training data comes from a fixed **dataset catalog** (§5.1), and you
  may not create synthetic data of your own (§8).
* **Inference is fixed and not charged.** Every model is evaluated with the **official solver** in one fixed
  configuration: one answer per problem, generated greedily, of at most 512 tokens (§5.6). You choose nothing at test
  time.

To compute C_total of an experiment design before you run it: `python -m scripts.plan_budget` (§6.1).

The score is the mean of a **math** score and a **code** score (50/50). Each is the unweighted mean accuracy over
its two sub-benchmarks, one easy and one moderately hard for a model of this size:

| Family | Subset (validation / hidden test size) | What it is | Correct if… |
|---|---|---|---|
| math | `arithmetic` (200 / 400) | GPT-3's arithmetic battery: "What is 98 plus 45?" (2–3-digit +/−, 2-digit ×, 1-digit compound) | the extracted final number equals the reference |
| math | `gsm8k_easy` (147 / 292) | GSM8K test problems that need at most 2 calculation steps | 〃 |
| code | `python_math` (200 / 373) | write `solution()` that returns the answer to a simple word problem (MAWPS) | the returned function returns the right number |
| code | `mbpp_easy` (91 / 178) | MBPP problems with a short reference solution (≤ 3 lines); one test is shown | the program passes all hidden unit tests ([MBPP+](https://github.com/evalplus/evalplus) where available) |

The **validation suite is in `data/val/`**, with answers and tests, so you can select checkpoints and tune things
on it. The **test suite is hidden**. It comes from the same sources, but no problem appears in both (near-duplicates
are removed too), and it may contain newly written problems of the same style.

---

## 2. Setup

The project uses [uv](https://docs.astral.sh/uv/) for dependencies and needs Python ≥ 3.10.

```bash
git clone <your team repo> && cd <repo>
uv sync --extra gpu          # CUDA machines (A100 / H100 / ...)
# uv sync --extra cpu        # laptops (CPU / Apple Silicon), for development only
source .venv/bin/activate
```

All data, tokenizers and checkpoints go to `$NANOCHAT_BASE_DIR` (default `~/.cache/nanochat`). Point it at a large,
fast disk on the cluster:

```bash
export NANOCHAT_BASE_DIR=/scratch/$USER/nanochat
```

Optional: log runs to [Weights & Biases](https://wandb.ai) with `wandb login`, then pass `--run=<name>` to the
training scripts. With the default `--run=dummy`, nothing is logged.

**Our setup.** Our tests need `pytest`, which is in the `dev` dependency group. Install it with the
environment, then run the tests from the repository root:

```bash
uv sync --extra gpu --group dev
python -m pytest tests/
```

`runs/experiment.sh` runs `uv sync --extra gpu` itself unless a virtual environment is already
active (`$VIRTUAL_ENV`), for example a shared one on a cluster. Serving the Qwen model of §5.1
needs vLLM (`vllm serve`), which is not a dependency of this project and is not needed to rebuild
the model.

---

## 3. Quickstart: smoke test and baseline

### 3.1 Smoke test (laptop or GPU, about 10 minutes)

```bash
bash runs/smoke_cpu.sh
```

This trains a tiny model on very little data and runs every stage: data → tokenizer → FLOP check → pretraining →
SFT → evaluation → submission packaging. **The scores will be about 0.** The point is to check that your setup
works. Rerun it after every code change you make. It installs the CPU build of PyTorch on a laptop and keeps the CUDA
build on a GPU machine.

### 3.2 The baseline (GPU)

```bash
bash runs/baseline.sh                  # 1 GPU
NPROC=8 bash runs/baseline.sh          # 8 GPUs on one node, same result, ~8x faster
```

[`runs/baseline.sh`](runs/baseline.sh) is the baseline recipe. It is nanochat's recipe, scaled down:

| Stage | What | Compute (FLOPs) | % of B |
|---|---|---|---|
| Data | 4 shards of [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) (sample-10BT) general web text | free | 0 |
| Tokenizer | BPE, 32K vocab, trained on ~2B characters | free (CPU) | 0 |
| Pretraining | `d12` Transformer (12 layers, width 768, 110M scaling params / 286M total incl. embeddings), context 1024, 1.32B tokens (12 tokens/param), Muon + AdamW | 1.02e18 | 34% |
| SFT | GSM8K-train ×4 (with calculator tool calls) + MBPP-train ×8 + 3% of TinyGSM (~21K Python solutions) + 10% of SmolTalk, 85 steps | 3.45e16 | 1.1% |
| RL | not used by the baseline | 0 | 0 |
| Inference | fixed for every team: greedy decoding, 1 sample, ≤ 512 tokens (307 tokens per problem on average) | not charged | – |
| **Total** | | **1.057e18** | **35.2%** |

Measured wall-clock on 1×A100-80GB (bf16, ~55% MFU): pretraining 99 min, SFT 3 min, evaluation of the full
validation suite 1 min with the official (batched) solver. An H100 should be roughly 2–3×
faster for training.

Validation-suite scores of the baseline (accuracy in %, full validation suite):

| | math: arithmetic / gsm8k_easy | code: python_math / mbpp_easy | **final** | C_total |
|---|---|---|---|---|
| baseline | **4.74**: 2.0 / 7.5 | **13.0**: 26.0 / 0.0 | **8.87** | 35.2% of B |

Two runs of this same script can differ by a few points: GPU training is not bit-for-bit reproducible. Another run
of the baseline scored 5.95 (`python_math` 15.5). Compare your own runs at the same settings, and expect noise.

The baseline is deliberately naive. It spends about a third of the budget and pretrains on generic web text only,
so there is a lot of room to improve.

---

## 4. Evaluation, step by step (and how we grade)

Everything you are graded on is computed by **one script**, [`scripts/evaluate.py`](scripts/evaluate.py). You have
it, and the graders run the original copy of it. If it works on the validation suite on your side, it works on the
hidden suite on ours.

### 4.1 What is evaluated

* **Your submission** (§9): one model checkpoint, the data manifest and data card, and your experiment runner.
* **On the hidden test suite**: the same 4 subsets as the validation suite (§1), about 1,240 problems, rendered with
  the same prompts.
* **Score**: accuracy per subset, unweighted mean per family, then ½ math + ½ code (0–100).
* **Budget**: C_total = C_pretrain + C_SFT + C_RL (from the ledger of your checkpoint) must be ≤ B (+5% tolerance).
  C_data (from your data manifests) is reported next to it, but not counted.
* **Inference**: fixed for every team: the official solver, one greedy answer of at most 512 tokens per problem.

### 4.2 Step 1: evaluate a checkpoint on the validation suite

```bash
python -m scripts.evaluate --model sft:d12                                   # official solver, all 638 problems
python -m scripts.evaluate --model sft:d12 --families math --max-problems 300     # quick check during development
python -m scripts.evaluate --model sft:d12 --output results/d12.json --save-outputs results/d12_outputs.jsonl
```

`--model` takes `base:<tag>[:step]`, `sft:<tag>[:step]`, `rl:<tag>[:step]` or a checkpoint directory. The script
prints:

```
           code/mbpp_easy:   0.00%  (n=91)       <- accuracy per subset
         code/python_math:  26.00%  (n=200)
          math/arithmetic:   2.00%  (n=200)
          math/gsm8k_easy:   7.48%  (n=147)
              family code:  13.00%               <- unweighted mean of the subsets
              family math:   4.74%
              FINAL SCORE:   8.87                <- 1/2 math + 1/2 code: what is graded
---------------------------------------------------------------------
      inference tokens: mean 307 / max 648 per problem (allowance 16,384; inference FLOPs, not charged: 6.99e+10 per problem)
            C_pretrain: 1.022e+18 FLOPs ( 34.08% of budget)   <- from the ledger of the checkpoint
                 C_SFT: 3.449e+16 FLOPs (  1.15% of budget)
                  C_RL: 0.000e+00 FLOPs (  0.00% of budget)
               C_total: 1.057e+18 FLOPs ( 35.23% of budget B=3.0e+18)
                status: OK, within budget
     C_data (not in B): 0.000e+00 FLOPs declared for data selection   <- from --data-flops (submission: data card)
```

`--save-outputs` writes every problem's raw output, extracted answer, correctness, tokens and FLOPs. Use it for error analysis.

### 4.3 Step 2: select a checkpoint

Save intermediate checkpoints (`--save-every` in `chat_sft.py` / `base_train.py`) and evaluate each one on the
validation suite **with the same settings**:

```bash
for step in 25 50 75; do python -m scripts.evaluate --model sft:d12:$step --output results/d12_s$step.json; done
```

Report uncertainty: with 91–200 problems per subset, a subset accuracy has a standard error of up to 3.5 points,
and a family score about 1.5 points. Differences smaller than that are noise. Never train on the validation suite.

### 4.4 Step 3: package and dry-run exactly what the graders run

```bash
python -m scripts.make_submission --model sft:d12_final --runner runs/experiment.sh --out submission/
python -m scripts.evaluate --submission submission/          # must end with "status: OK, within budget"
```

`--submission` evaluates the packaged directory: its checkpoint and tokenizer with the official solver (fixed
configuration), and the C_data in `data_card.json`. That's exactly what we run, except on the hidden suite. Time it: the validation
suite is about half the size of the hidden suite.

### 4.5 What the graders run

1. **Use our evaluation code.** We take your repository at its tagged commit and put back our own copy of the
   evaluation code (the "do not change" files of §7), so every team is evaluated with exactly the same code.
2. `python -m scripts.check_flops` on your architecture: the FLOP estimates must be within 5%.
3. `python -m scripts.evaluate --submission <your submission> --suite <hidden suite>`, with the **default
   settings** (`--batch-size 256`, one NVIDIA A100-80GB GPU, no network access, time limit 2 hours).
4. Re-check your data: every source in `data_manifest.json` is rebuilt or checked against the hidden suite with
   the standard pipeline, and the fingerprints are compared.
5. For some teams (e.g. the top of the leaderboard, or when something looks off), re-run your experiment runner
   from scratch and compare the compute ledger, the data fingerprints and the validation score.
6. Grade from `final_score` and the budget report (rubric in the PDF handout).

**Reproducibility.** On GPUs, scores move by a few tenths of a point with the batch size and the number of GPUs.
bf16 numerics depend on the batch shape. Sampling is seeded per problem, so the same settings give the same
results. Compare your own runs at the same settings.

**Common pitfalls:** data was rebuilt after training, so the fingerprints don't match (`make_submission` warns);
the experiment runner depends on a manual step or on a file that is not in the repository.

---

## 5. The pipeline, stage by stage

All commands are run from the repository root. Every script has `--help`.

### 5.1 Data: the standard pipeline

**All training data comes from a fixed catalog of public datasets and goes through one pipeline**, so that every
team's data is processed the same way and every checkpoint can be traced back to the exact data it was trained on.

**The dataset catalog** ([`scripts/prepare_data.py`](scripts/prepare_data.py), `python -m scripts.prepare_data
--list`). These are the only datasets you may train on. It has two disjoint parts, and every dataset is in exactly
one of them:
- **pretraining datasets**: large text corpora, read as documents by `tok_train` and `base_train`;
- **post-training datasets**: problems with solutions, and chat, read as conversations by `chat_sft`. RL uses a
  fixed set of problems from three of them (§5.5).

"LLM-generated" datasets were written by models and published by others before the project; you may use them, but
not create such data yourself (§8).

| Pretraining dataset | Source on the HF Hub | What it is | LLM-generated |
|---|---|---|---|
| `fineweb` | HuggingFaceFW/fineweb (sample-10BT) | general web text (the baseline's data): lightly filtered Common Crawl, *not* deduplicated across dumps, so there is room for your own filtering and dedup; ~0.7B tokens per shard | – |
| `finemath` | HuggingFaceTB/finemath (4+) | educational math web pages | – |
| `codeparrot` | codeparrot/codeparrot-clean | deduplicated Python files from GitHub | – |

| Post-training dataset | What it is (conversations) | LLM-generated | RL problems (fixed) |
|---|---|---|---|
| `gsm8k` | GSM8K train: 7.5K problems, solutions with calculator tool calls, answer after `####` | – | math: all |
| `mbpp` | MBPP train/prompt/validation splits (474 problems, never the test split) | – | code: all |
| `tinygsm` | TinyGSM, first shard: ~700K problems with Python solutions, in the `python_math` format | GPT-3.5 | code: 50K |
| `metamathqa` | MetaMathQA, GSM8K-derived subset (~240K) | GPT-3.5 | – |
| `magicoder` | Magicoder OSS-Instruct, Python subset (~38K) | GPT-3.5 | – |
| `smoltalk` | smol-smoltalk general chat (460K conversations) | yes | – |

**What you train on is up to you** (see "What you can change" at the end of this section). You declare your data in a
**data config** and build it with one command:

```bash
python -m scripts.prepare_data --list                                 # the catalog, and what you have built
python -m scripts.prepare_data --config configs/data/baseline.json   # build everything the config declares
python -m scripts.prepare_data --rl                                   # the fixed RL problems (only if you use RL)
```

```json
{
  "pretrain": {
    "fineweb":  {"registry": "fineweb", "num_shards": 4},
    "finemath": {"registry": "finemath", "num_shards": 4, "max_docs": 500000},
    "web_en":   {"registry": "fineweb", "num_shards": 4, "filter": "my_filters:confident_english"}
  },
  "sft": {
    "gsm8k":   {"registry": "gsm8k"},
    "tinygsm": {"registry": "tinygsm", "max_docs": 21000}
  }
}
```

Every source names a catalog dataset (`registry`) under a name of your choice, so the same dataset can be built
several times, e.g. with different filters. A **filter** is a function of yours that only *selects*:

```python
# my_filters.py, in the repository root
def confident_english(document, record):   # document: the text (or SFT conversation); record: the raw row
    return record["language_score"] >= 0.9  # True = keep. A filter cannot change the document.
```

The fields of `record` are listed by `--list` (e.g. `language_score`, `url`, `token_count` for FineWeb). Filters run in
order in one process, so they may keep state, e.g. a MinHash index for near-duplicate removal. A filter that uses a
model (a quality classifier, perplexity under a small model) costs `data_flops` = 2 × params × tokens scored.

Every source goes through the same stages ([`nanochat/datapipe.py`](nanochat/datapipe.py)):

| Stage | What happens |
|---|---|
| 1. read | the catalog dataset (downloaded once into `$NANOCHAT_BASE_DIR/raw/`) |
| 2. format | record → document, with the catalog's formatter (fixed) |
| 3. select | drop empty documents; optional `"filter": "my_module:my_fn"`, called as `my_fn(document, record)` → keep? |
| 4. dedup | exact deduplication within the source |
| 5. decontaminate | drop documents that overlap an evaluation problem (13/8-word n-grams; very short problems verbatim). **Automatic and mandatory.** |
| 6. split | seeded shuffle, held-out validation split |
| 7. write | `data/<name>/{train,val}/*.parquet` (pretraining), `data/sft/<name>/{train,val}.jsonl` (SFT), `data/rl/<name>/` (RL problems) |
| 8. manifest | `manifest.json`: spec, inputs, counts after every stage, removed items, `data_flops`, fingerprint |

* **Only built sources can be used.** `tok_train`, `base_train`, `chat_sft` and `chat_rl` refuse sources without a
  manifest. They record each source's fingerprint in the checkpoint's compute ledger.
* **Only catalog datasets, each in its own part.** `prepare_data` refuses anything else (local files, other
  datasets, a pretraining dataset as an SFT source or the reverse).
  `make_submission` turns the manifests into your data card and sums the `data_flops` into C_data (declared, not in B).
* Options per source: `num_shards` (pretraining: how many parquet files to download), `max_docs`, `val_docs` /
  `val_fraction`, `seed`, `filter`, `data_flops`, `notes`. An unchanged source is not rebuilt.
* Building data is CPU work (download + decontamination). On a cluster, run it in a CPU-only job before training.

A **mixture** assigns token proportions to sources:

```bash
--mixture configs/mixtures/baseline.json                  # a json file {"sources": {"fineweb": 1.0}}
--mixture "fineweb:0.6,finemath:0.2,codeparrot:0.2"       # or inline
```

The dataloader ([`nanochat/dataloader.py`](nanochat/dataloader.py)) streams every source independently and always
pulls from the source furthest below its target share of tokens. The logs show a per-source **epoch counter**, so you
can see when you start repeating a small, high-quality source.

**What you can change**, all in your data config (start from a copy of
[`configs/data/example_math_code.json`](configs/data/example_math_code.json)):
- **Which datasets**: add or remove catalog datasets. The name of each entry is yours: the mixtures of §5.3–5.4 use it.
  Keep the entry `"fineweb": {"registry": "fineweb", "num_shards": 4}` unchanged, because the tokenizer is trained on
  it (§5.2); to train on other FineWeb documents, build them under another name.
- **How much of each**: `num_shards` (pretraining datasets: how many files to download) and `max_docs`, e.g.
  `"finemath": {"registry": "finemath", "num_shards": 8}` or `"tinygsm": {"registry": "tinygsm", "max_docs": 50000}`.
- **Which documents**: a selection filter, `"filter": "my_filters:confident_english"` (the example above). It returns
  `True` to keep a document and may not change the text. Build the same dataset several times under different names to
  compare filters, or to repeat a filtered subset.
- **Selection with a model**: a filter may score documents with an open-weight model. Declare the FLOPs it spent as
  `"data_flops"` (C_data, declared but not counted in B).
- **How much of each source you train on**: not here, but in the mixtures of pretraining (§5.3) and SFT (§5.4).

You cannot use other data or create new data (§8).

#### Our data

Our sources are declared in [`configs/data/pretrain.json`](configs/data/pretrain.json) and
[`configs/data/sft.json`](configs/data/sft.json); RL uses the course's fixed problems. Every filter
is a function in `scripts/data_audit/` that keeps or drops whole catalog rows and never edits them.
Five filters also read an allowlist chosen by an open-weight model (next subsection): their paths
and SHA-256 hashes are in [`configs/allowlists/allowlists.env`](configs/allowlists/allowlists.env),
which must be sourced before building (the runner does it). From the repository root:

```bash
source configs/allowlists/allowlists.env
python -m scripts.prepare_data --config configs/data/pretrain.json
python -m scripts.prepare_data --config configs/data/sft.json --rl
```

The SFT sources and the RL problems take about 20 minutes on 16 CPUs. The pretraining sources take
longer: they read 15 FineWeb, 64 FineMath (once per FineMath source) and 10 CodeParrot shards.

| Source | Stage | Catalog dataset | C_data (FLOPs) |
|---|---|---|---:|
| `fineweb_pt15` | pretraining | `fineweb`, 15 shards | 0 |
| `final_finemath_complement` | pretraining | `finemath`, 64 shards | 11,031,558,344,844,410,880 |
| `final_finemath_checked` | pretraining | `finemath`, 64 shards | 2,703,070,699,479,367,680 |
| `final_codeparrot_clean` | pretraining | `codeparrot`, 10 shards | 0 |
| `final_gsm8k` | SFT | `gsm8k` | 0 |
| `final_mbpp` | SFT | `mbpp` | 0 |
| `final_tinygsm_qwen_full` | SFT | `tinygsm` | 1,317,370,964,931,379,200 |
| `final_smoltalk_py_qwen_1def_mbpp` | SFT | `smoltalk` | 138,640,796,193,089,125 |
| `final_magicoder_py_qwen_purebare` | SFT | `magicoder` | 43,781,304,060,975,515 |
| `gsm8k`, `mbpp`, `tinygsm` | RL | the fixed RL problems (§5.5) | 0 |
| total | | | 15,234,422,109,509,222,400 |

The filter of each source (`module:function` in `scripts.data_audit`), and what it keeps:

- `fineweb_pt15`: no filter, every document of the 15 shards. The tokenizer is still trained on
  the separate 4-shard `fineweb` source of `configs/data/baseline.json` (§5.2).
- `final_finemath_checked`: `reviewed_pretrain:keep_finemath_checked_qwen_selected`. Pages that
  pass the rule-based checks, contain an explained arithmetic equation that is exactly right, and
  are on the first FineMath allowlist.
- `final_finemath_complement`: `reviewed_pretrain:keep_finemath_complement_qwen_selected`. The
  other rule-clean pages (no checked equation) that are on the second FineMath allowlist.
- `final_codeparrot_clean`: `reviewed_pretrain:keep_codeparrot_clean_python`. Files that compile
  on Python 3.10 (or are too large to compile) and are not generated code, migrations, licence
  stubs or data dumps.
- `final_gsm8k`: `reviewed_sft:keep_gsm8k`. Problems without a calculator call that contradicts
  the formula written next to it.
- `final_mbpp`: `reviewed_sft:keep_mbpp`. Problems whose reference solution no rule of
  `reviewed_sft_mbpp_rules.py` shows to be wrong. The rules read the full MBPP rows (every test
  and its setup code) from `$NANOCHAT_BASE_DIR/task_data`, and the filter fails without them.
- `final_tinygsm_qwen_full`: `reviewed_sft_clean:keep_tinygsm_qwen_selected`. Problems on the
  TinyGSM allowlist whose `solution()` passes the static checks and returns a known, finite value.
- `final_smoltalk_py_qwen_1def_mbpp`: `reviewed_sft_clean:keep_smoltalk_py_qwen_1def_mbpp`.
  Allowlisted Python conversations shaped like MBPP: a short task and answer, one top-level
  function, no class, and no defect found by the checks of `_sft_clean_python.py`.
- `final_magicoder_py_qwen_purebare`: `reviewed_sft_clean:keep_magicoder_py_qwen_purebare`.
  Allowlisted conversations whose answer starts directly with the Python code block, with the
  same checks.

`final_gsm8k` and `final_mbpp` are small, so they ask for no validation rows (`val_fraction` 0.0;
the pipeline still sets one row aside); the three large SFT sources keep 0.3% for validation. The
`notes` field of a source entry is part of its data fingerprint, so it stays as it was when the
delivered data was built.

**Held-out problem families.** Every SFT filter keeps a conversation only when
[`scripts/sft_partition.py`](scripts/sft_partition.py) puts it on the train side. That drops the
problems of the course's exclusion list (`nanochat/rl_exclude.json`: they overlap the evaluation
pools, and the pipeline applies the list only to the RL problems), and holds out a salted 5% of
problem *families*: numbers and named people are replaced by slots before hashing, so the
rewordings of one problem fall on the same side. The held-out families are development problems
that training never saw, not even reworded. The salt is fixed: changing one byte changes the
training rows.

**TinyGSM execution cache.** Some TinyGSM solutions have no return value that the static checks can
read. The cache
[`configs/allowlists/tinygsm_exec_cache.json.gz`](configs/allowlists/tinygsm_exec_cache.json.gz)
maps the `doc_key` of each such row (22,691 entries) to the value that its solution returned when
run in the sandbox. The TinyGSM filter reads it when `CS433_TINYGSM_EXEC_CACHE` is set (it is, in
`allowlists.env`), so that `prepare_data` does not run these programs again; without the variable
the filter runs them. It costs 0 FLOPs. It was written once, from the sandbox runs of the TinyGSM
queues, by a job script outside the repository.

#### Model-based selection with Qwen

Five sources keep only the rows whose `doc_key` is on an allowlist that an open-weight model chose
before training: the two FineMath sources and three SFT sources (TinyGSM, SmolTalk Python,
Magicoder Python). The runner does not run the model; it only reads the five allowlists in
[`configs/allowlists/`](configs/allowlists/). The model never writes training text: it answers
questions about unchanged catalog rows, and its answers only decide which rows are kept (§8).

- **Model**: `Qwen/Qwen4-35B-A3B-FP8`, open weights, revision
  `aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c`, run locally. It is a mixture of experts with
  2,862,366,720 active parameters per token (without the embeddings), counted from the
  snapshot's `config.json` by `scripts/data_audit/_qwen_snapshot_config.py`.
- **Server**: vLLM, started by [`runs/qwen_h100_serve.sh`](runs/qwen_h100_serve.sh): one
  OpenAI-compatible server on 4 GPUs (data parallel), FP8 weights, prefix caching and
  multi-token prediction with 3 draft tokens. The FineMath runs used 4 H200 GPUs of 141 GB, the
  SFT runs 4 H100 GPUs of 80 GB, on the EPFL RCP cluster.
- **Client**: `scripts/data_audit/qwen_fast_runner.py` sends a queue of questions to the server
  and writes one JSONL log of the replies per run; `qwen_selection_worker.py` is a simpler client
  with the same log format.
- **Check suites**: before the model selects anything, it is scored on a check suite of each kind
  of data (planted defects and controls with known answers, `qwen_*_check.py`), once with thinking
  on and once with thinking off. The FineMath allowlists are compiled only if every check of their
  suite passes; for the SFT sources the two check runs measure the model.

What each allowlist keeps:

- `finemath_checked_allowlist.json.gz`, 139,283 keys: FineMath pages whose arithmetic the rules
  could check. Kept when the model says that the page answers the question it asks (or that this
  does not apply), that its reasoning is valid, and that its educational substance is high or
  medium. The model reads a 3,500-character excerpt of each page (head, middle and tail).
- `finemath_complement_allowlist.json.gz`, 834,890 keys: a stratified draw of the other FineMath
  pages. Same three questions, with a rubric that also accepts proofs and derivations without
  numbers. For both FineMath lists, the selectors (`qwen_finemath_prepack.py`) take admitted pages
  high before medium, spread over lengths and web hosts, up to a token target (286,811,750 tokens
  for the checked pages, 1,049,037,373 for the complement), with 1.35x headroom for the rows that
  `prepare_data` drops.
- `tinygsm_qwen_full_allowlist.json.gz`, 412,295 of 610,051 problems asked: kept when the answer
  the model gives to the question, without seeing the code, equals the value of the Python
  solution.
- `smoltalk_py_qwen_full_allowlist.json.gz`, 21,862 of 28,500 conversations asked: kept when the
  model says that the code matches the task, that its logic is correct, and that the task is like
  MBPP (relevance high or medium).
- `magicoder_py_qwen_full_allowlist.json.gz`, 6,630 of 9,000 conversations asked: the same
  questions as SmolTalk.

The three SFT allowlists keep every admitted row; their last 0.3% of keys (500, 65 and 19) is a
buffer for the rows that `prepare_data` puts in the validation split.

**C_data.** `build_usage_summary` in `scripts/data_audit/_qwen_common.py` computes

```
C_data = 2 × N_active × (prompt tokens + completion tokens),   N_active = 2,862,366,720
```

over every reply log of a source: the production runs, the two check runs (thinking on and off)
and, for the FineMath complement, a pilot run. Completion tokens include the thinking tokens. The
model read and wrote 1,926,999,477 tokens for the FineMath complement, 472,174,072 for the checked
FineMath pages and 230,119,180 for TinyGSM; SmolTalk and Magicoder shared one run of 31,865,606
tokens, whose cost is split in proportion to their queued rows. The values per source are the
`data_flops` of the table above.

**How to check an allowlist.** The filters refuse an allowlist whose SHA-256 differs from the one
in `allowlists.env`. By hand:

```bash
source configs/allowlists/allowlists.env
echo "$CS433_TINYGSM_ALLOWLIST_SHA256  $CS433_TINYGSM_ALLOWLIST" | sha256sum -c
```

**How the allowlists were made.** `WORK` is a work folder and `SNAP` the model snapshot; `N`, `P`,
`S`, `HEX`, `QUEUE` and `NAME` are values of each run. Steps 1 to 3 were driven by job scripts of
our cluster, outside this repository; steps 4 and 5 were re-run with this code on the original reply
logs and gave the five allowlists of `configs/allowlists/` byte for byte, and the `data_flops` of
the data configs. The reply logs (a few GB of the model's answers about dataset rows) stay on the
cluster, not in the repository.

```bash
# 1. Serve the model on 4 GPUs
bash runs/qwen_h100_serve.sh --engine vllm --engram-mode auto --snapshot-dir SNAP \
    --checkpoint Qwen/Qwen4-35B-A3B-FP8 --dp-size 4
# 2. Write the check suites and the production queues (CPU), one kind of data at a time
python -m scripts.data_audit.qwen_prepack_cli emit-check --lane finemath_checked \
    --base-dir "$NANOCHAT_BASE_DIR" --out-dir WORK/checks
python -m scripts.data_audit.qwen_prepack_cli emit-queues --lane finemath_complement \
    --base-dir "$NANOCHAT_BASE_DIR" --out-dir WORK/queues/finemath_complement \
    --n-draw N --pilot-n N --enable-thinking false --workers 16
# 3. Score each queue: check with thinking on, check with thinking off, pilot, production
#    (flags of the FineMath complement production run; its queues were first rewritten by
#    `qwen_prepack_cli rearm-queue --enable-thinking true --max-completion-tokens 256`)
python -m scripts.data_audit.qwen_fast_runner --queue QUEUE.jsonl --queue-sha256 HEX \
    --receipt WORK/replies/NAME.jsonl --schema qwen-selection-v1 \
    --checkpoint Qwen/Qwen4-35B-A3B-FP8 --revision aeea6b313e3ce2b4df043194bcb0aa3a5a25ec9c \
    --endpoint http://127.0.0.1:8000 --concurrency 256 --local-tokenizer \
    --snapshot-config SNAP/config.json --max-prompt-tokens P --max-completion-tokens 256 \
    --thinking-budget 128 --wall-seconds S --request-timeout-seconds 240 \
    --allow-cross-node-resume --require-complete --fsync-batch-size 256
# 4a. FineMath: check gates, selectors, allowlists and C_data
R=WORK/replies; Q=WORK/queues; C=WORK/checks; F=$Q/finemath_checked/finemath_checked
M=$Q/finemath_complement/finemath_complement/finemath_complement_shard_metadata.jsonl
python -m scripts.data_audit.qwen_prepack_cli compile --out-dir WORK/compiled \
    --snapshot-config SNAP/config.json \
    --finemath-checked-benchmark $C/finemath_checked_check.json \
    --finemath-checked-check-receipt $R/finemath_checked_check_think_true.jsonl \
    --finemath-checked-ab-check-receipt $R/finemath_checked_check.jsonl \
    --finemath-checked-prod-receipt $R/finemath_checked_prod.jsonl \
    --finemath-checked-metadata $F/finemath_checked_metadata.jsonl \
    --finemath-checked-target-tokens 286811750 \
    --finemath-complement-benchmark $C/finemath_complement_check.json \
    --finemath-complement-check-receipt $R/finemath_complement_check_think_true.jsonl \
    --finemath-complement-ab-check-receipt $R/finemath_complement_check.jsonl \
    --finemath-complement-pilot-receipt $R/finemath_complement_pilot_1k.jsonl \
    $(for i in 0 1 2 3 4 5 6; do
        echo --finemath-complement-prod-receipt $R/finemath_complement_shard_0$i.jsonl; done) \
    --finemath-complement-metadata $M \
    --finemath-complement-target-tokens 1049037373
# 4b. SFT: the three allowlists of the full admitted pools
python -m scripts.data_audit.qwen_sft_allowlists --out-dir WORK/sft_allowlists \
    --python-queue WORK/queues/python_synth_metadata.jsonl \
    --python-replies $R/python_synth_prod.jsonl \
    --python-controls $R/python_synth_check_think_true.jsonl \
        $R/python_synth_check_think_false.jsonl \
    --tinygsm-queue WORK/queues/tinygsm_all_metadata.jsonl \
    --tinygsm-replies $R/tinygsm_prod.jsonl $R/tinygsm_rem_c{0,1,2,3,4,5}.jsonl \
    --tinygsm-controls $R/tinygsm_check_think_true.jsonl $R/tinygsm_check_think_false.jsonl
# 5. Store them as in the repository
gzip -9 -n WORK/compiled/allowlists/finemath_*_allowlist.json \
    WORK/sft_allowlists/*_qwen_full_allowlist.json
```

### 5.2 Tokenizer (fixed)

Every team uses the same tokenizer: the baseline's BPE tokenizer with 32,768 tokens, trained on 2B characters of the
source `fineweb` built as in [`configs/data/baseline.json`](configs/data/baseline.json) (4 shards). Train it once, with
no options (CPU work, free):

```bash
python -m scripts.prepare_data --config configs/data/baseline.json --only fineweb   # if not built yet
python -m scripts.tok_train
```

**Nothing can be changed here**: not the vocabulary, the training text, or how text is cut into tokens.
[`nanochat/tokenizer.py`](nanochat/tokenizer.py) and [`scripts/tok_train.py`](scripts/tok_train.py) are fixed (§7),
and `tok_train` refuses any option and any other build of `fineweb`.

### 5.3 Pretraining: `scripts/base_train.py`

```bash
python -m scripts.base_train --depth 12 --mixture <mixture> --num-iterations 2520 --model-tag d12
torchrun --standalone --nproc_per_node=8 -m scripts.base_train -- --depth 12 ...   # multi-GPU
```

* **Checkpoints and resuming**: `--save-every N`, then `--resume-from-step N` (same arguments). Checkpoints go to
  `$NANOCHAT_BASE_DIR/base_checkpoints/<model-tag>/`.
* At startup the script prints the run's projected FLOPs as a fraction of the budget. Check it before launching a
  long job.

**What you can change** (`python -m scripts.base_train --help` lists every flag):
- **Model size**: `--depth 16`, the number of Transformer layers. The **width** d is the model's hidden dimension:
  the size of each token's vector between layers. It is depth × `--aspect-ratio` (default 64), rounded up to a
  multiple of `--head-dim` (default 128). A d12 has d = 768 with 6 attention heads of 128; a d16 has d = 1,024 with 8
  heads. Each layer's MLP has an inner size of 4d. §6 gives the cost per token. The learning rates and weight decay
  follow the size automatically (muP-style transfer from d12).
- **Training length**: `--num-iterations 3000`, the number of optimization steps (required). The tokens trained on
  are steps × batch size × sequence length: 2,520 × 512 × 1,024 = 1.32B for the baseline. `plan_budget` prints the
  number that matches your plan (§6.1).
- **Batch size and sequence length**: `--batch-size 256`, the number of sequences per step (default: chosen from the
  model size, 512 for a d12), and `--max-seq-len 2048`, the tokens per sequence (also the model's context; default
  1024). `--device-batch-size` only sets the memory use, not the result.
- **Data mixture**: `--mixture "fineweb:0.6,finemath:0.3,codeparrot:0.1"`, the token proportions of built pretraining
  sources, or a JSON file like [`configs/mixtures/example_math_code.json`](configs/mixtures/example_math_code.json).
- **Learning rates and weight decay**: `--matrix-lr 0.03` (Muon), `--embedding-lr`, `--unembedding-lr`,
  `--scalar-lr` (AdamW), `--weight-decay 0.2`, `--warmup-steps 100`, `--warmdown-ratio 0.4`, `--final-lr-frac 0`.
- **Optimizer**: Muon and AdamW only, both in [`nanochat/optim.py`](nanochat/optim.py). Do not modify that file, and
  do not use other optimizers (Lion, Shampoo, SOAP, SAM, `torch.optim`, ...). By default Muon trains the matrices of the
  Transformer blocks and AdamW everything else (embeddings, output layer, scalars). `GPT.setup_optimizer` in
  [`nanochat/gpt.py`](nanochat/gpt.py) decides: each group of parameters has `kind='muon'` (matrices only) or
  `kind='adamw'`. Example, AdamW for all parameters: in `setup_optimizer`, replace the loop after the comment
  `# Muon groups` by
  ```python
  param_groups.append(dict(kind='adamw', params=matrix_params, lr=matrix_lr, betas=(0.9, 0.95), eps=1e-10, weight_decay=weight_decay))
  ```
  and pretrain with `--matrix-lr 6e-4`: Muon's 0.02 is far too large for AdamW (6e-4 is what GPT-3 Small, the same
  width as d12, used). SFT inherits these learning rates.
- **Architecture**: edit [`nanochat/gpt.py`](nanochat/gpt.py) (e.g. `class MLP`). Keep its FLOP estimates exact and
  check them with your architecture flags: `python -m scripts.check_flops --depth 12` (§6).
- **Data loading** (packing, order of the documents within a run): [`nanochat/dataloader.py`](nanochat/dataloader.py),
  [`nanochat/dataset.py`](nanochat/dataset.py).
- **Your own training script**: allowed, if it records its FLOPs in the ledger (§7).

**Our options** (`runs/experiment.sh` uses them; their defaults keep the starter's model and
loader):
- **MLP**: `--mlp-type swiglu` replaces the ReLU² MLP (`relu2`, the default) by a SwiGLU MLP
  ([Shazeer 2020](https://arxiv.org/abs/2002.05202)) of inner width 8d/3, rounded up to a multiple
  of 64. Its three matrices hold the parameters of the two `relu2` matrices, so the FLOPs per token
  are the same, exactly at d = 768 (3 × 768 × 2,048 = 2 × 768 × 3,072). See `class MLP` in
  [`nanochat/gpt.py`](nanochat/gpt.py).
- **Attention residuals**: `--attn-res-blocks 8` replaces the single residual stream by Block
  Attention Residuals ([Kimi Team](https://github.com/MoonshotAI/Attention-Residuals)). The
  2 × depth sublayers (attention, MLP, attention, ...) are cut into 8 blocks; each sublayer reads a
  learned softmax mix of the embedding, the summed outputs of each finished block and the partial
  sum of the current block, through one query vector (trained with AdamW). The default `0` keeps
  the starter's residual stream. See `GPT._attn_res_trunk`.
- **Lossless packing**: `--lossless-packing` trains on every fetched token: one source per row, and
  a document cut at the end of a row continues in the next row of its source; the sources are
  balanced on the tokens actually delivered. The default is the starter's best-fit packing, which
  crops the part of a document that does not fit in the row.
- **Final mixture**: `--final-mixture <mixture> --final-mixture-start 0.8` switches to a second
  mixture of built sources for the last 20% of the steps. With `--anneal-final-lr-frac 0.0` the
  learning rate then falls linearly to 0 from the switch, instead of the usual warmdown.
- **Seeds**: `--seed` sets the initial weights (default: the starter's 42); `--data-seed` shuffles
  the files and row groups of every source before they are split across GPUs (default: in order,
  as in the starter).
- `python -m scripts.base_train --help` lists the other flags (for example
  `--muon-momentum-warmup-steps`); their defaults are the starter's values.

### 5.4 Supervised fine-tuning: `scripts/chat_sft.py`

```bash
python -m scripts.chat_sft --model-tag d12 --mixture "gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1" --save-every 25
```

* Conversations are rendered with nanochat's chat template (`<|user_start|>…<|assistant_start|>…`). The loss is
  only on assistant tokens. The math answer convention is `#### <number>` at the end, as in GSM8K. Assistant messages
  can be a list of parts, including calculator calls (see `tasks/gsm8k.py`).
* `--val-every N` scores the model every N steps on a random subset of the validation suite (`--val-max-problems`,
  greedy decoding). The default `0` scores only at the end and `-1` never.

**What you can change** (`python -m scripts.chat_sft --help` lists every flag):
- **Mixture**: `--mixture "gsm8k:4,mbpp:8,tinygsm:0.1,metamathqa:0.1"`, `source:epochs` over the SFT sources of your
  data config (§5.1): `4` repeats a source four times, `0.1` takes the first 10% of it (shuffled).
- **Length**: SFT makes one pass over the mixture. To train longer, repeat sources in the mixture (e.g. `gsm8k:8`
  instead of `gsm8k:4`). `--num-iterations 50` stops earlier: it can shorten SFT, not lengthen it.
- **Batch size and sequence length**: `--batch-size 256` (sequences per step) and `--max-seq-len 512` (tokens per
  sequence, at most the model's context); both default to pretraining's.
- **Learning rates**: by default, pretraining's learning rates × `--init-lr-frac 0.8`, constant, then decaying to 0
  over the second half (`--warmdown-ratio 0.5`, `--final-lr-frac 0`). Also `--matrix-lr`, `--embedding-lr`,
  `--unembedding-lr`, `--warmup-ratio`.
- **Optimizer**: the one of pretraining (the same `setup_optimizer`, §5.3). It continues from the pretraining
  optimizer's state; `--load-optimizer 0` starts it fresh.
- **Checkpoints to choose from**: `--save-every 25`; then select the best one with `scripts/evaluate.py` (§4.3).

**Our options** (`runs/experiment.sh` uses them; off by default):
- **Exact length**: `--num-iterations 1280 --require-exact-steps` trains exactly 1,280 optimizer
  steps and stops with an error if the mixture runs out earlier: each step reads its whole
  gradient-accumulation window before training on it
  ([`scripts/sft_batches.py`](scripts/sft_batches.py)). The learning-rate schedule then reads
  the middle of each step.
- **Document mask**: `--doc-mask` makes each packed conversation attend only to itself
  (block-diagonal attention mask, positions restarting at every conversation).
- **Weight decay**: `--weight-decay 0.1` sets a Muon weight decay for SFT (default: 0.0 with a
  fresh optimizer, the parent's decay with `--load-optimizer 1`).
- **Seed**: `--data-seed` changes the order of the training conversations (default: the starter's
  order). `--require-optimizer-state` stops instead of starting a fresh optimizer when the parent's
  optimizer state is missing.

### 5.5 Reinforcement learning (optional, fixed): `scripts/chat_rl.py`

RL is a **fixed pipeline** ([`scripts/chat_rl.py`](scripts/chat_rl.py), [`nanochat/rl.py`](nanochat/rl.py), do not
modify). You need no RL background: you choose only **how many tokens of math and of code** it trains on.

```bash
python -m scripts.prepare_data --rl                                              # once: the fixed RL problems
python -m scripts.chat_rl --model-tag d12 --math-tokens 1e7 --code-tokens 1e7    # starts from sft:d12, saves rl:d12
python -m scripts.evaluate --model rl:d12
```

What it does, for reference:
- **Fixed problems with a checkable answer**, from three post-training datasets of the catalog, built by the standard
  pipeline (`prepare_data --rl`, into `data/rl/`) independently of your data config, so your SFT filters and
  `max_docs` do not change them. The pipeline also drops the problems listed in `nanochat/rl_exclude.json`: they
  overlap the public datasets that the evaluation suites are drawn from. So every team, and the graders, train on the
  same problems. Math: GSM8K train (7.5K problems); the reward is 1 if the final number is right.
  Code: half TinyGSM (50K problems; reward 1 if the program's `solution()` returns what the reference program
  returns), half MBPP (474 problems; reward 1 if the program passes the test shown in the prompt).
- **The algorithm**: for each problem, 16 answers are sampled at temperature 1.0 (at most 256 tokens each). Answers
  that score above the problem's average are made more likely, the others less likely (policy gradient with a
  group-mean baseline, a simplified GRPO, no KL term). 16 problems per step, learning rate decaying linearly to 0.
  The optimizer is fixed too: the baseline's Muon + AdamW, whatever you change in yours (§5.3).
- **RL tokens** are all tokens of all sampled answers, prompts included. Each step takes problems from the domain
  whose budget is used least, so math and code budgets are used up together.
- **Compute**: the rollouts (generation) and the policy-gradient passes go into the ledger as C_RL. It costs about
  1.35 × the training FLOPs of the same number of tokens (measured: 2.1e16 FLOPs, 0.7% of B, for 2e7 tokens on a d12,
  about an hour on one A100): plan it with `plan_budget --rl-math-tokens --rl-code-tokens`.

**What you can change**: only how many tokens, and which checkpoint RL starts from.
- **Tokens**: `--math-tokens 1e7 --code-tokens 0` (0 = no code). Plan them with
  `plan_budget --rl-math-tokens 1e7 --rl-code-tokens 0`.
- **Starting checkpoint**: `--model-tag` and `--model-step`, e.g. your best SFT checkpoint. `--source rl` continues
  from an RL checkpoint.

Everything else is the same for every team: the problems, rewards, sampling, learning rate, and the optimizer.

### 5.6 Inference (fixed): the official solver

Every model is evaluated the same way, by the official solver [`solvers/default.py`](solvers/default.py): one chat
prompt per problem and one answer, generated greedily (temperature 0, at most 512 tokens, calculator tool use
included). The configuration is built into [`scripts/evaluate.py`](scripts/evaluate.py) (`OFFICIAL_CONFIG`). A
submission contains one model and no other: no verifiers or other auxiliary models. Inference is not charged.

**Nothing can be changed here**: not the solver, its configuration (one greedy sample), the prompts, or the generation
code ([`nanochat/engine.py`](nanochat/engine.py)). They are fixed for every team (§7). What you control is what the
model learned in training.

### 5.7 Evaluation

See [section 4](#4-evaluation-step-by-step-and-how-we-grade).

---

## 6. Compute accounting

All FLOPs are computed analytically from the model's `estimate_flops()` (training: about 6·N per token plus
attention), `estimate_prefill_flops()` and `estimate_decode_flops()` (inference: about 2·N per token plus
attention; used for RL rollouts, and reported for evaluation runs for information), defined in
[`nanochat/gpt.py`](nanochat/gpt.py). The formulas that use them are in
[`nanochat/compute.py`](nanochat/compute.py).

**Reference costs** (context 1024, vocab 32K, nanochat architecture):

| depth | scaling params | train FLOPs / token | tokens for the *whole* B | tokens/param for the whole B |
|---|---|---|---|---|
| d8 | 42M | 3.0e8 | 9.9B | 236 |
| d10 | 70M | 5.0e8 | 6.0B | 86 |
| d12 | 110M | 7.7e8 | 3.9B | 35 |
| d14 | 164M | 1.1e9 | 2.6B | 16 |
| d16 | 235M | 1.6e9 | 1.9B | 7.9 |
| d20 | 435M | 2.9e9 | 1.0B | 2.4 |

A d12 trained at 12 tokens/param uses 34% of B, and a d14 75%.

**What counts toward the budget:** every training step in the lineage of your submitted model: pretraining
(C_pretrain), SFT (C_SFT), RL rollouts and updates (C_RL). **What is declared but not counted:** model calls used to
select your data (C_data). Inference at test time is fixed (§5.6) and not charged either.

**What is free:** inference, downloading the catalog datasets, CPU work (tokenizer training, rule-based filtering, hashing/dedup, code execution), evaluation on the validation suite, and exploratory
runs that do not lead to the submitted weights. Exploratory runs still cost your team's GPU hours, which are limited.
Plan small-scale experiments first: a d6 or d8 run costs 1–10% of a d12 run.

**If you change the architecture**, keep the three `estimate_*` methods exact, then run
```bash
python -m scripts.check_flops --depth 4 --max-seq-len 256
```
This compares them with FLOPs measured by `torch.utils.flop_counter`. The graders run it on your code, and the
estimates must be within 5%.

### 6.1 Plan your budget before you train

[`scripts/plan_budget.py`](scripts/plan_budget.py) computes C_total for an experiment design *before* you spend
GPU time on it. It builds your model on PyTorch's
`meta` device (no GPU, no memory) and calls the same FLOP formulas as the training scripts. The default design is
the baseline, and the script reproduces its measured cost (1.057e18, 35.2% of B):

```bash
python -m scripts.plan_budget                                    # the baseline: d12, 12 tokens/param, 85 SFT steps
python -m scripts.plan_budget --depth 16 --tokens-per-param 8
python -m scripts.plan_budget --depth 14 --fill                  # pretrain on whatever budget is left
python -m scripts.plan_budget --sweep                            # model size vs. pretraining tokens that fit
python -m scripts.plan_budget --plan configs/plans/example.json  # a design with a data source
python -m scripts.plan_budget --depth 14 --print-plan > my_plan.json   # turn flags into a plan file you can edit
```

It prints every term with its share of B (C_pretrain, C_SFT, C_RL; C_data separately), how many more pretraining tokens the rest of
the budget buys, and an A100 time estimate. Flags: model (`--depth`, `--aspect-ratio`, `--max-seq-len`, … as in
`base_train`), training (`--tokens-per-param` or `--pretrain-tokens`, `--sft-steps`, `--sft-batch-size`,
`--rl-math-tokens`, `--rl-code-tokens`) and data (`--data-params` and `--data-tokens`, giving 2 × params × tokens, or
`--data-flops`).

**From plan to experiment runner.** Every report ends with the flags that give each stage its planned compute:
`--num-iterations` and `--batch-size` (sequences). Copy them into your experiment runner (§9) and add the rest
yourself (`--model-tag`, `--mixture`, …). For the default plan (the baseline):

```
Flags for your experiment runner (they fix the compute of each stage; add --model-tag, --mixture, ... yourself):
  policy pretraining   python -m scripts.base_train --depth 12 --num-iterations 2520 --batch-size 512
                         # 2520 steps x 512 x 1024 tokens = 1.32e+09 tokens (12.0 tokens/param)
  policy sft           python -m scripts.chat_sft --num-iterations 85 --batch-size 512
                         # 512 sequences of 1024 tokens per step, padding included; SFT stops earlier if the mixture runs out
```

RL gets `chat_rl --math-tokens … --code-tokens …`, and model-based data selection gets its `data_flops` value for the
data config. Pick the design with `--sweep` or `--fill` first, then copy the flags. After training,
the ledger that the scripts print should match the plan.

---

## 7. What you may not change

Everything else may be changed: §5 lists, stage by stage, what you can change and how. These files are fixed (we
grade with our own copy of them):

| Fixed file | Why |
|---|---|
| `nanochat/compute.py` | budget constants and FLOP formulas |
| `nanochat/inference.py` | `MeteredLM`, the metered model access of the official solver |
| `nanochat/execution.py` | the code sandbox |
| `nanochat/datapipe.py` | the standard data pipeline (dedup, decontamination, manifests) |
| `scripts/prepare_data.py`, `tasks/{gsm8k,mbpp,metamath,tinygsm,smoltalk,magicoder}.py` | the dataset catalog and its formatters |
| `tasks/eval_suite.py` | prompts, answer extraction, scoring |
| `solvers/default.py`, `nanochat/engine.py` | the official solver and its generation code (inference is fixed, §5.6) |
| `scripts/chat_rl.py`, `nanochat/rl.py`, `nanochat/rl_exclude.json` | the fixed RL stage (you choose its math and code tokens) |
| `nanochat/optim.py` | Muon and AdamW, the only optimizers you may use (§5.3) |
| `nanochat/tokenizer.py`, `scripts/tok_train.py` | the tokenizer, the same for every team (§5.2) |
| `scripts/evaluate.py` | the official evaluation, with the official inference configuration |
| `data/val/` | the validation suite |

**Every training script must record its compute in the checkpoint ledger** (`ledger_add_stage` in
`nanochat/compute.py`), as the provided ones do. If you write a new training loop, add its FLOPs with
`train_flops(...)` / `generation_flops(...)`. A checkpoint with a missing or wrong ledger is treated as over budget.
Likewise, **all training data must be built by the standard pipeline** (§5.1), and its fingerprints are recorded in
the ledger.

---

## 8. Rules on data, models and evaluation

Summary. The PDF handout has the binding version.

1. **From scratch.** All weights start from random initialization. No pretrained weights, and no distillation from
   pretrained models. Every team uses the same tokenizer (§5.2).
2. **Only the dataset catalog** (§5.1). Every token you train on (pretraining, SFT, RL problems, tokenizer
   training) comes from the catalog datasets, built with the standard pipeline, which records it in your data
   manifest. Pretraining datasets are only for pretraining (and the tokenizer), post-training datasets only for SFT;
   the RL problems are fixed. No other datasets and no other downloads. You may select, filter, deduplicate, repeat, reweight and mix
   catalog data in any way you like.
3. **No synthetic data of your own.** You may not create new training text, by a program or by a model: no generated
   problems (e.g. templated arithmetic), no text written, rewritten, paraphrased, translated or augmented by a model,
   and no outputs of your own models saved as training data (distillation, rejection-sampling fine-tuning,
   self-training). The RL stage (`chat_rl.py`) is allowed: its rollouts are training compute, not data. Several
   catalog datasets were written by LLMs (TinyGSM, MetaMathQA, …), and using them is fine.
4. **No test data, anywhere in training.** These are forbidden in pretraining, SFT and RL, and as few-shot examples
   in prompts: the EleutherAI/GPT-3 `arithmetic` datasets; MAWPS and everything in it (AddSub, SingleOp, SingleEq,
   MultiArith, SimulEq, e.g. `MU-NLPC/Calc-mawps`); ASDiv and SVAMP (they overlap with MAWPS); the GSM8K test split; the MBPP test split
   (task ids 11–510) and MBPP+; HumanEval(+); GSM-Symbolic; collections that contain them (e.g. Līla, Calc-X);
   and anything derived from them. None of them is in the catalog. The **validation suite may be used for evaluation, checkpoint selection and hyperparameter tuning, but not for
   training.** The pipeline removes everything that overlaps the validation suite automatically, and we repeat
   the check against the hidden suite.
5. **Selecting data with models** is allowed: your filters may score catalog documents with a model (your own, or an
   open-weight model with a known parameter count) to decide what to keep. Declare `2 × active_params ×
   tokens_scored` as `data_flops` of that source in your data config (declared, not counted in B). Closed models behind APIs (GPT-x, Claude,
   Gemini, …) may not be used.
6. **Inference** is fixed: the official solver in its official configuration (one greedy answer of at most 512
   tokens per problem, §5.6), and one model: no verifiers or other auxiliary models, no network access. The
   hidden-suite evaluation of your submission must finish within **2 hours on one A100** (the baseline takes 1 min on
   the validation suite, which is about half the size).
7. **Budget.** C_total = C_pretrain + C_SFT + C_RL ≤ B = 3e18 FLOPs (about 5 A100-hours of training). Up to 5% over
   is tolerated to absorb measurement noise. C_data must be declared, but is not counted.

---

## 9. Making a submission

```bash
python -m scripts.make_submission --model sft:d12_final --runner runs/experiment.sh --out submission/
python -m scripts.evaluate --submission submission/        # exactly what the graders run (on the hidden suite)
```

The submission directory holds:
- `policy/`: **one** model checkpoint, with its compute ledger and the tokenizer (no verifier or other models);
- `data_manifest.json`, generated from the manifests of every data source in the lineage of the weights;
- `data_card.json`, whose source list and C_data are filled in automatically: **add a `how_used` note to every
  source and a `notes` field**;
- `experiment.sh`: a copy of your **experiment runner** (below);
- `submission.json`.

**The experiment runner** is one bash script in your repository, `runs/experiment.sh`, that rebuilds your submitted
model from scratch: it runs your commands of §5.1–5.6 (data, tokenizer, pretraining, SFT, RL, evaluation), in order,
with their exact arguments, and then packages the model with `make_submission`. For the example recipe of the
handout (the example data config and mixture, a d12, SFT and RL), it is:

```bash
#!/bin/bash
# runs/experiment.sh: rebuilds our submitted model from scratch. Run: NPROC=4 bash runs/experiment.sh
set -e                                             # stop at the first error
uv sync --extra gpu && source .venv/bin/activate
NPROC="${NPROC:-1}"                                # number of GPUs
if [ "$NPROC" -gt 1 ]; then LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"
else LAUNCH="python -m"; SEP=""; fi

# Step 1: data
python -m scripts.prepare_data --config configs/data/example_math_code.json
python -m scripts.prepare_data --rl
# Step 2: tokenizer (fixed)
python -m scripts.tok_train
# Step 3: pretraining
$LAUNCH scripts.base_train $SEP --depth 12 --mixture configs/mixtures/example_math_code.json \
    --num-iterations 2520 --model-tag d12_mc
# Step 4: SFT
$LAUNCH scripts.chat_sft $SEP --model-tag d12_mc \
    --mixture "gsm8k:4,mbpp:8,tinygsm:0.1,metamathqa:0.1" --save-every 25
# Step 5: RL
$LAUNCH scripts.chat_rl $SEP --model-tag d12_mc --math-tokens 1e7 --code-tokens 1e7
# Step 6: evaluation on the validation suite
$LAUNCH scripts.evaluate $SEP --model rl:d12_mc
# Step 7: packaging
python -m scripts.make_submission --model rl:d12_mc --runner runs/experiment.sh --out submission/
```

If you chose a checkpoint on the validation suite, package that one (e.g. `--model sft:d12_mc:50` for step 50 of
SFT). [`runs/baseline.sh`](runs/baseline.sh) is the same kind of script, for the baseline. Before you submit, run your
runner once from the repository root on a fresh `$NANOCHAT_BASE_DIR` (`NPROC=4 bash runs/experiment.sh`).

It must run end to end without manual steps, take the number of GPUs from `NPROC`, and use only files in your
repository. We may re-run it and compare the compute ledger, the data fingerprints and the validation score with
your submission.

Submit the directory together with the git commit of your code. Every number in your report must be reproducible
from that commit.

Checklist:
- [ ] `python -m scripts.evaluate --submission submission/` runs and reports `OK, within budget`
- [ ] `python -m scripts.check_flops` passes on your architecture
- [ ] `make_submission` printed no data warnings (all sources found, fingerprints match), and the data card notes are filled in
- [ ] the experiment runner rebuilds the submitted model from scratch (try it at small scale, e.g. with a smaller `--depth`)

#### Our runner: `runs/experiment.sh`

[`runs/experiment.sh`](runs/experiment.sh) rebuilds our model from scratch, with the exact
arguments of the run that produced the delivered checkpoints. Run it from the repository root, on
one node with 4 GPUs of at least 80 GB (A100, H100, H200):

```bash
bash runs/experiment.sh              # the submitted model (seed 42)
SEED=1 bash runs/experiment.sh       # another replicate of the same recipe
DRY_RUN=1 bash runs/experiment.sh    # print the commands without running them
```

| Variable | Default | What it sets |
|---|---|---|
| `NANOCHAT_BASE_DIR` | `~/.cache/nanochat` | where data, tokenizer and checkpoints go |
| `SEED` | `42` | initial weights and data order of pretraining, data order of SFT |
| `NPROC` | `4` | GPUs of the pretraining (SFT, RL, evaluation: one); 4 = the submitted run |
| `DRY_RUN` | empty | `1` prints the commands without running them |

The checkpoints are tagged `final_s<SEED>`. The evaluation goes to `results/final_s<SEED>/` and the
submission to `submission/final_s<SEED>/`, with our data card
[`configs/data/data_card.json`](configs/data/data_card.json). The stages, in order, with the run
time of the delivered run (H200) and of our rerun (A100-SXM4-80GB); both in bf16 with PyTorch SDPA,
torch 2.9.1+cu128, Python 3.10:

| Stage | What it builds | GPUs | H200 | A100 | Share of B |
|---|---|---|---|---|---:|
| budget | `plan_budget --plan configs/plans/final.json`; stops if over B | 0 | | | |
| data | the sources of §5.1 and the fixed RL problems | 0 | | | 0 |
| tokenizer | the fixed tokenizer (§5.2), if not built yet | 0 | | | 0 |
| pretraining | d16, 5,100 steps of 512 × 1,024 tokens | 4 | 50 min | 1 h 45 min | 87.55% |
| SFT | 1,280 steps of 128 × 1,024 tokens | 1 | 16 min | 32 min | 5.49% |
| RL | 3,000,000 math + 3,000,000 code tokens | 1 | 17 min | 21 min | 0.27% |
| evaluation | the validation suite, with every answer saved | 1 | | 1 min | free |
| submission | `make_submission` with our data card | 0 | | | |

- **Data first, on CPU.** A built source is skipped, and so is an existing tokenizer (it is fixed
  and deterministic). Data and tokenizer from scratch take about 4 h 45 min on 16 CPUs (the SFT
  sources and RL problems about 20 minutes). Clusters often stop a job whose GPU stays idle, so
  build the data in a CPU job first, with the commands of §5.1 and §5.2 on the same
  `NANOCHAT_BASE_DIR`.
- **`NPROC`.** The runner takes the number of GPUs of the pretraining from `NPROC`, default 4: the
  submitted model was pretrained on 4 ranks, and fine-tuned and RL-trained on 1, which the runner
  keeps. Each rank reads its own share of the rows (`_ordered_text_batches` in
  `nanochat/dataloader.py`, `sft_data_generator_bos_bestfit` in `nanochat/sft_packing.py`), so
  another `NPROC` reads the pretraining data in another order and trains another draw of the
  recipe; the runner prints a warning when `NPROC` is not 4.
- **Seeds.** The delivered model is seed 42. Another `SEED` is another replicate of the same
  recipe: other initial weights and another data order. GPU kernels are not deterministic, so even
  a rerun with seed 42 is another draw: on 4 A100-80GB it scored 41.75 against the delivered 46.25
  (see the top of this README).
- **Python environment.** The runner installs it with `uv sync --extra gpu`, as the baseline does,
  unless a virtual environment is already active (`$VIRTUAL_ENV`).

**Why: data and selection.** Half of the score is math answered in text (`arithmetic`,
`gsm8k_easy`) and half is Python (`python_math`, a `solution()` for a word problem, and
`mbpp_easy`, a short function). Pretraining therefore mixes general English (FineWeb) with math
pages (FineMath) and Python files (CodeParrot), and SFT uses the catalog datasets in the scored
formats: GSM8K with calculator calls, TinyGSM `solution()` programs, and Python functions from
MBPP, SmolTalk and Magicoder. The rule-based filters drop rows that would teach a wrong answer in a
scored format (a calculator call that contradicts its formula, an MBPP reference that a rule shows
to be wrong, a TinyGSM program that returns no number or contradicts its question) and CodeParrot
files that the Python 3.10 of the evaluation cannot compile. Whether a math page reasons correctly,
or a program answers its task, is no rule that code can state, so an open-weight model judged it,
at a cost declared as C_data; for TinyGSM it solved each problem without seeing the program, and a
row is kept only when the two agree. SmolTalk is limited to tasks shaped like MBPP, and Magicoder to
answers that start with the code, the shape that the code subsets ask for. FineWeb and CodeParrot
are filtered by rules only: the model's time went to the math and SFT data.

**Why: architecture.** In our comparison of architectures at equal pretraining compute
(report), a d16 of width 768 (aspect ratio 48, 6 heads of 128) with a SwiGLU MLP and attention
residuals over 8 blocks came first, on the validation loss and on our development problems. Next
to the starter's d12 of the same width, it spends the budget on more layers and fewer tokens.
SwiGLU costs the same FLOPs per token as ReLU² at this width (§5.3). Attention residuals let every
sublayer read the earlier blocks directly instead of one running sum, for one query vector per
sublayer. The window is `L` (full context): sliding windows save compute only with Flash
Attention 3 on Hopper GPUs, and our runs use PyTorch SDPA. `--weight-decay=0.484807`:
`base_train` scales the decay by the matrix size of a d12 over the model's
(79,954,280 / 138,437,184), so the run starts at 0.28, the starter's d12 value.

**Why: pretraining.** 5,100 steps of 524,288 tokens are 2.67B tokens (19 per parameter) and 87.55%
of B; the rest pays SFT and RL. A longer pretraining lowered the validation loss but also the
score after SFT and RL (report), so 2.008e17 FLOPs of the budget stay unused. 512 sequences of 1,024
tokens per step is the starter's reference batch, so the learning rates are not rescaled, and 32
sequences per GPU fit in 80 GB. Lossless packing: the starter's packing crops the tails of
documents longer than a row, mostly code files and long math pages, so those sources reach the
model with fewer tokens than their weight; lossless packing trains on every fetched token. The
mixture is FineWeb 0.32, FineMath complement 0.285, checked FineMath 0.075 and CodeParrot 0.32.
At 80% of the steps (step 4,080) it moves to more math and less web text (0.1, 0.38, 0.2, 0.32),
and the learning rate falls linearly to zero over that last 20%: this late math phase beat keeping
the first mixture with the usual decay, on every seed we ran. The other learning-rate settings
are the starter's defaults, written out so that the command is complete.

**Why: SFT.** One stage of 1,280 steps of 128 sequences, from the last pretraining step. The
mixture gives the passes (epochs) over each source: TinyGSM 1.9368, Magicoder 2.0757, SmolTalk
3.6482, MBPP 6.7303, GSM8K 6.1013, tuned on our development problems to balance math and code;
GSM8K and MBPP are small, so they are repeated about 6 times. `--require-exact-steps` makes the
compute exactly the planned one, or stops the run. A fresh optimizer with a short warmup
(`--load-optimizer=0 --warmup-ratio=0.05`) scored higher than the pretraining optimizer state, and
the learning rates start at 0.1 of pretraining's (`--init-lr-frac=0.1`, default 0.8). `--doc-mask`
keeps the conversations packed in one row from reading each other, as at test time, where every
problem is alone. `--weight-decay=0.1` is a small Muon weight decay, tuned with these settings.

**Why: RL.** The RL stage is fixed (§5.5); only the dose is ours: 3,000,000 math and 3,000,000
code tokens (about 126 steps, 0.27% of B), from the last SFT step. Longer RL runs collapsed: the
reward fell to almost zero partway through, as the model began to open a calculator call
everywhere. The fixed stage decays its learning rate linearly to zero over the run, so a short run
keeps the total update small and stays clear of that collapse. An equal split of math and code
tokens did better than moving tokens from code to math (report).

#### Our tools that the runner does not call

```bash
python -m scripts.data_audit pretrain --config configs/data/pretrain.json --sources fineweb_pt15
python -m scripts.data_audit sft --config configs/data/sft.json --sources final_gsm8k,final_mbpp
python -m scripts.data_audit built --config configs/data/sft.json --output results/audit-built.json
python -m scripts.save_answer_texts --model rl:final_s42 --output results/final_s42/texts.jsonl
python -m scripts.count_error_types results/ --suite data/val
python -m scripts.chat_cli --source rl --model-tag final_s42
```

- `scripts.data_audit` (`pretrain`, `sft`, `built`): read-only audits of the cached raw sources
  and of the built data: counts, manifests and hashes, exact overlap between the train and
  validation records, and the official n-gram contamination check. A JSON report goes to stdout
  or to `--output`; `--help` lists the options.
- The Qwen selection tools of §5.1: `runs/qwen_h100_serve.sh` and the `scripts.data_audit`
  modules `qwen_prepack_cli`, `qwen_fast_runner`, `qwen_selection_worker` and
  `qwen_sft_allowlists`, each with `--help`.
- `scripts/save_answer_texts.py` and `scripts/count_error_types.py`: the error analysis of the
  report. The first saves the model's text of every answer (the evaluation keeps only the
  extracted answer); the second puts every answer in one failure category, per subset.
- `scripts/chat_cli.py` (the starter's): chat with a model in the terminal.

---

## 10. Repository layout

```
├── README.md
├── LICENSE, pyproject.toml, uv.lock     # the project (dev group: pytest)
├── .python-version, .gitignore          # Python 3.10, ignored files
├── .gitattributes                       # LF line endings, so the data checks see the same bytes
├── project_description_BuildYourOwnLLM.pdf   # the course's handout
├── configs/
│   ├── data/baseline.json, example_math_code.json, smoke.json   # the course's data configs
│   ├── data/pretrain.json               # our pretraining sources and their filters (§5.1)
│   ├── data/sft.json                    # our SFT sources and their filters (§5.1)
│   ├── data/data_card.json              # our data card: how each source is used, C_data (§9)
│   ├── mixtures/baseline.json, example_math_code.json   # the course's pretraining mixtures
│   ├── plans/example.json               # the course's example design for plan_budget
│   ├── plans/final.json                 # the compute plan of our model: 93.31% of B (§9)
│   └── allowlists/                      # the Qwen selection (§5.1)
│       ├── allowlists.env               # paths and SHA-256 of the files below; sourced first
│       ├── finemath_checked_allowlist.json.gz, finemath_complement_allowlist.json.gz,
│       │   tinygsm_qwen_full_allowlist.json.gz, smoltalk_py_qwen_full_allowlist.json.gz,
│       │   magicoder_py_qwen_full_allowlist.json.gz   # the doc_keys kept, one file per source
│       └── tinygsm_exec_cache.json.gz   # values returned by TinyGSM solutions run in the sandbox
├── data/val/                            # the validation suite (math_val.jsonl, code_val.jsonl)
│                                        #   [fixed]
├── nanochat/
│   ├── compute.py                       # budget, FLOP accounting, ledger               [fixed]
│   ├── inference.py                     # metered model access of the solver            [fixed]
│   ├── execution.py                     # sandboxed Python execution                    [fixed]
│   ├── datapipe.py                      # the standard data pipeline and manifests      [fixed]
│   ├── optim.py                         # Muon and AdamW                                [fixed]
│   ├── tokenizer.py                     # BPE tokenizer and chat template               [fixed]
│   ├── engine.py                        # KV-cache inference with the calculator tool   [fixed]
│   ├── rl.py, rl_exclude.json           # the fixed RL stage, problems that overlap evaluation
│   │                                    #   [fixed]
│   ├── gpt.py                           # the Transformer: the starter's model, SwiGLU MLP,
│   │                                    #   attention residuals, document mask, FLOP estimates
│   ├── dataloader.py                    # pretraining loaders: best-fit or lossless packing,
│   │                                    #   data seed, final mixture (§5.3)
│   ├── sft_packing.py                   # best-fit packing of SFT conversations, masked targets
│   ├── _packing.py                      # length buckets shared by the two best-fit packers
│   ├── loss_eval.py                     # bits per byte, with masked targets and document mask
│   ├── checkpoint_manager.py            # save and load checkpoints (two helpers made public)
│   └── __init__.py, common.py, dataset.py, flash_attention.py, fp8.py   # the starter's
├── runs/
│   ├── experiment.sh                    # our experiment runner: rebuilds our model (§9)
│   ├── qwen_h100_serve.sh               # serves Qwen4-35B-A3B-FP8 with vLLM on 4 GPUs (§5.1)
│   ├── baseline.sh                      # the course's baseline runner
│   └── smoke_cpu.sh                     # the course's end-to-end smoke test
├── scripts/
│   ├── prepare_data.py                  # the dataset catalog; builds data              [fixed]
│   ├── tok_train.py                     # trains the fixed tokenizer                    [fixed]
│   ├── chat_rl.py                       # the fixed RL stage                            [fixed]
│   ├── evaluate.py                      # official evaluation and budget report         [fixed]
│   ├── base_train.py                    # pretraining, with our options (§5.3)
│   ├── chat_sft.py                      # SFT, with our options (§5.4)
│   ├── sft_batches.py                   # the exact-step SFT stream, parent optimizer state
│   ├── sft_validation.py                # held-out SFT rows for the validation bpb of chat_sft
│   ├── sft_partition.py                 # train, held-out and excluded SFT problems (§5.1)
│   ├── check_flops.py                   # checks the FLOP estimates, with our architecture flags
│   ├── plan_budget.py                   # plans C_total of a design, with our architecture flags
│   ├── make_submission.py               # packages a submission
│   ├── decontaminate.py                 # n-gram overlap check against the evaluation suite
│   ├── save_answer_texts.py             # the model's text of every answer (§9)
│   ├── count_error_types.py             # how the answers fail, per subset (§9)
│   ├── chat_cli.py                      # chat with a model in the terminal
│   └── data_audit/                      # our filters, the Qwen selection, the audits (§5.1)
│       ├── __init__.py                  # what the package holds
│       ├── __main__.py, pretrain.py, sft.py, built.py   # read-only audits (§9)
│       ├── reviewed_pretrain.py         # the pretraining filters named in pretrain.json
│       ├── pretrain_filters.py, finemath_cumulative_rate.py   # FineMath and CodeParrot rules
│       ├── reviewed_sft.py              # keep_gsm8k, keep_mbpp, static TinyGSM checks
│       ├── reviewed_sft_clean.py        # the TinyGSM, SmolTalk and Magicoder filters of sft.json
│       ├── _sft_clean_tinygsm.py, _sft_clean_python.py, _sft_clean_io.py,
│       │   _allowlist_io.py             # their code: TinyGSM, Python checks, allowlist loading
│       ├── reviewed_sft_gsm.py          # GSM8K calculator calls that contradict their formula
│       ├── reviewed_sft_mbpp_rules.py, _mbpp_ast_helpers.py   # rules: wrong MBPP references
│       ├── reviewed_sft_machine.py, reviewed_sft_mbpp_machine.py,
│       │   reviewed_sft_mbpp_regex.py   # a small Python interpreter that runs those rules
│       ├── reviewed_sft_tiny_returns.py, reviewed_sft_tiny_numeric.py, _tinygsm_static.py,
│       │   tinygsm_static_numeric.py, tinygsm_static_other.py
│       │                                # TinyGSM readers: what a solution() returns, unrun
│       ├── reviewed_sft_tiny_semantics.py, reviewed_sft_tiny_age.py,
│       │   reviewed_sft_tiny_fusion.py, reviewed_sft_tiny_named.py,
│       │   reviewed_sft_tiny_rectangle.py, tinygsm_fraction_residual.py,
│       │   tinygsm_ordered_events.py, tinygsm_other_age.py, tinygsm_other_geometry.py,
│       │   tinygsm_paid_domain.py, tinygsm_quantity_proofs.py, tinygsm_recipe_closure.py,
│       │   tinygsm_verified.py
│       │                                # TinyGSM readers: the answer from the question alone,
│       │                                #   to reject solutions that contradict it
│       ├── qwen_prepack_cli.py          # Qwen selection: write queues, compile allowlists
│       ├── qwen_fast_runner.py, qwen_selection_worker.py   # clients of the vLLM server
│       ├── qwen_sft_allowlists.py       # the three SFT allowlists and their C_data
│       ├── qwen_finemath_prepack.py, qwen_tinygsm_prepack.py, qwen_python_synth_prepack.py
│       │                                # candidates, selectors and cost estimates
│       ├── qwen_finemath_check.py, qwen_finemath_complement_check.py,
│       │   qwen_tinygsm_check.py, qwen_python_synth_check.py   # check suites of the model
│       ├── _qwen_common.py, _qwen_emit_worker.py, _qwen_prepack_workers.py,
│       │   _qwen_snapshot_config.py     # helpers: C_data, queue workers, active parameters
│       └── vllm_thinking_budget_lp.py   # optional vLLM cap on the model's thinking tokens
├── solvers/default.py                   # the official solver (one greedy answer)       [fixed]
├── tasks/
│   ├── eval_suite.py                    # prompts, answer extraction, scoring           [fixed]
│   ├── gsm8k.py, mbpp.py, tinygsm.py, metamath.py, magicoder.py, smoltalk.py
│   │                                    # catalog SFT data                              [fixed]
│   ├── registry.py                      # SFT mixtures: passes per source, data seed
│   └── customjson.py, common.py         # a built SFT source as a task, the Task class
└── tests/                               # behaviour tests: python -m pytest tests/
    ├── conftest.py                      # makes the repository root importable
    ├── test_model_architectures.py, test_model_defaults.py
    │                                    # SwiGLU, attention residuals; the starter's default
    ├── test_pretraining_loader.py       # lossless packing, data seed, final mixture, resume
    ├── test_sft_batches.py, test_sft_training.py, test_sft_validation_mix.py
    │                                    # SFT mixture, exact steps, document mask, validation
    ├── test_loss_eval.py                # bits per byte with masked targets
    ├── test_codeparrot_filters.py, test_finemath_filters.py, test_sft_filters.py,
    │   test_sft_partition.py            # the filters on hand-written examples
    ├── test_tinygsm_age_geometry_domain_readers.py, test_tinygsm_event_readers.py,
    │   test_tinygsm_quantity_readers.py # the TinyGSM readers on hand-written problems
    ├── test_qwen_selection.py           # the Qwen selection on toy shards, without a model
    ├── test_experiment_runner.py        # the runner's commands, with DRY_RUN=1
    └── test_error_types.py              # count_error_types and save_answer_texts
```

---

## 11. Hardware notes and troubleshooting

* **Precision**: bf16 on A100/H100 (auto-detected), fp32 on older GPUs and CPU. Force it with `NANOCHAT_DTYPE`.
  FLOPs do not depend on precision, but wall-clock time does.
* **Attention**: Flash Attention 3 is used automatically on Hopper (H100) and Ampere when the `kernels` package can
  load it. Otherwise PyTorch SDPA is used. Sliding-window patterns (`--window-pattern SSSL`) only pay off with FA3.
  Keep the default `L` elsewhere.
* **Out of memory**: lower `--device-batch-size` (32 → 16 → 8 …). Gradient accumulation keeps the effective batch
  (`--batch-size` sequences per step) and therefore the results unchanged.
* **Little RAM** (e.g. a notebook server): the data is streamed from disk, so RAM use does not grow with the data.
  `prepare_data` needs about 2 GB with `--num-workers 4`. Each worker is a separate process, so use fewer workers
  if RAM is tight.
* **Multi-GPU**: `torchrun --standalone --nproc_per_node=<n> -m scripts.<script> -- <args>`. FLOPs are identical,
  only faster. The optimizer state is saved per GPU, so `chat_sft` (which warm-starts from the pretraining
  optimizer) must run on the same number of GPUs as the pretraining run, or with `--load-optimizer 0`.
* **Evaluation speed**: the official solver generates for many problems at once (`--batch-size`, default 256),
  which is 6–20× faster than one problem at a time. You can also shard over GPUs with `torchrun`.
* **Reproducibility of scores**: on a GPU, results differ slightly with the batch size and the number of GPUs.
  bf16 numerics depend on the batch shape, which occasionally flips a near-tie; we measured ±0.3 points on the
  baseline. Compare your runs at the same settings. The graders use the defaults.
* **Code execution** runs in a separate Python process with time and memory limits. It is not a security sandbox,
  so run it on your own machine or allocation only.

---

## 12. Ideas to get you started

* **Where is the compute-optimal model for *this* objective?** Chinchilla-style iso-FLOP curves on validation
  *accuracy* rather than loss. Downstream accuracy may favor over-training a smaller model.
* **Data beats parameters at this scale.** Domain mixtures (math web text, math problems, Python code) and the
  share of high-quality data in the mixture.
* **Data selection**: heuristic (`language_score`, length, URL), perplexity or classifier filtering of FineWeb, near-duplicate
  removal, and mixture optimization from small proxy runs. How often can a small high-quality source be repeated
  before it stops helping?
* **Teach the format early.** Mixing instruction-formatted data into pretraining, tool use (the calculator), and
  program-of-thought solutions executed in the sandbox.
* **Architecture**: context length, depth vs. width, attention and MLP variants.
* **Transfer**: which catalog data helps `arithmetic` without any arithmetic problems in the catalog? Which skills
  transfer between the math and the code subsets?

Relevant reading: Chinchilla (Hoffmann et al. 2022), Beyond Chinchilla-Optimal (Sardana et al. 2024), TinyGSM (Liu
et al. 2023), Textbooks Are All You Need (Gunasekar et al. 2023), DoReMi (Xie et al. 2023), and the nanochat
discussions on GitHub.

---

*Acknowledgements: the code is adapted from [nanochat](https://github.com/karpathy/nanochat) (MIT license, © Andrej
Karpathy). Evaluation data comes from the GPT-3 arithmetic tasks, GSM8K, MAWPS and MBPP/MBPP+. Please
cite them if you use them in your report.*
