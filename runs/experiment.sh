#!/bin/bash
# =============================================================================
# CS-433 compute-limited LLM project: our EXPERIMENT RUNNER, it rebuilds the submitted model from
# scratch.
#
#   data (configs/data/math_code.json) + the fixed RL problems  ->  tokenizer (fixed)
#   ->  pretrain d12 on fineweb 0.2 / finemath 0.6 / codeparrot_parsable 0.2
#       (6,285 steps, 85% of the budget)
#   ->  SFT on GSM8K x128 + MBPP x8 + TinyGSM, at 0.2 of pretraining's learning rates
#       (one pass, about 8% of the budget)
#   ->  evaluation on the validation suite + run record  ->  submission
# No RL stage: about 93% of the budget in all (scripts/plan_budget.py, README §9).
#
# Run it from the root of the repository:
#   bash runs/experiment.sh                                          # 1 GPU
#   NPROC=4 bash runs/experiment.sh                                  # 4 GPUs on one node
#   DATA_ONLY=1 bash runs/experiment.sh                              # data and tokenizer (CPU)
#   DEPTH=4 PRETRAIN_STEPS=300 TAG=d4_trial bash runs/experiment.sh  # small trial of the runner
# =============================================================================
set -e
export OMP_NUM_THREADS=1
# Data, tokenizer and checkpoints
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
# Recipe and replicates: the defaults are the recipe; DEPTH and PRETRAIN_STEPS serve small trials
NPROC="${NPROC:-1}"                      # GPUs on this node (torchrun when > 1)
SEED="${SEED:-42}"                       # weights and data order of pretraining and SFT
DEPTH="${DEPTH:-12}"                     # model depth
PRETRAIN_STEPS="${PRETRAIN_STEPS:-6285}" # 85% of the budget at d12 (scripts/plan_budget.py)
TAG="${TAG:-d${DEPTH}_math_code}"        # tag of the base and SFT checkpoints
RECIPE="${RECIPE:-math_code}"            # recipe name in the run record (scripts/summarize_runs.py)
WANDB_RUN="${WANDB_RUN:-dummy}"          # wandb run name ('dummy' = no wandb logging)
# Outputs
RESULTS_DIR="${RESULTS_DIR:-results}"          # evaluation JSON and run record
SUBMISSION_DIR="${SUBMISSION_DIR:-submission}" # the packaged submission
# Stopping early, and restarting a long run
DATA_ONLY="${DATA_ONLY:-}"               # 1 = stop after data and tokenizer
SKIP_PRETRAIN="${SKIP_PRETRAIN:-}"       # 1 = reuse the finished base checkpoint $TAG
PRETRAIN_SAVE_EVERY="${PRETRAIN_SAVE_EVERY:--1}"             # save every N steps (-1 = at the end)
PRETRAIN_RESUME_FROM_STEP="${PRETRAIN_RESUME_FROM_STEP:--1}" # continue from this saved step
mkdir -p "$NANOCHAT_BASE_DIR"

# Python environment (uv), unless one is already active (e.g. a shared environment on a cluster)
if [ -z "$VIRTUAL_ENV" ]; then
    command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
    [ -d ".venv" ] || uv venv
    uv sync --extra gpu
    source .venv/bin/activate
fi

if [ "$NPROC" -gt 1 ]; then
    LAUNCH="torchrun --standalone --nproc_per_node=$NPROC -m"; SEP="--"
else
    LAUNCH="python -m"; SEP=""
fi

# -----------------------------------------------------------------------------
# Data, built with the standard pipeline; a source already built is skipped (README §5.1)
python -m scripts.prepare_data --config configs/data/math_code.json
# The fixed RL problems: the recipe has no RL stage, but RL arms start from its checkpoints
python -m scripts.prepare_data --rl

# Tokenizer: the fixed one. It is deterministic, so a base directory that already holds it keeps
# it, like a built data source (token_bytes.pt is the last file tok_train writes)
[ -f "$NANOCHAT_BASE_DIR/tokenizer/token_bytes.pt" ] || python -m scripts.tok_train

# Clusters stop jobs whose GPU stays idle: build the data in a CPU job first, then run the rest
if [ -n "$DATA_ONLY" ]; then
    echo "Data and tokenizer ready in $NANOCHAT_BASE_DIR (DATA_ONLY=1)"
    exit 0
fi

# -----------------------------------------------------------------------------
# Pretraining: context 1024, the math-heavy mixture chosen by the mixture regression (README §9).
# Long documents are cropped as in the starter (--long-documents crop, the default)
if [ -z "$SKIP_PRETRAIN" ]; then
$LAUNCH scripts.base_train $SEP \
    --depth=$DEPTH --max-seq-len=1024 --window-pattern=L \
    --mixture=configs/mixtures/math_code.json \
    --num-iterations=$PRETRAIN_STEPS \
    --device-batch-size=32 \
    --seed=$SEED \
    --save-every=$PRETRAIN_SAVE_EVERY --resume-from-step=$PRETRAIN_RESUME_FROM_STEP \
    --model-tag=$TAG --run=$WANDB_RUN
fi

# -----------------------------------------------------------------------------
# SFT, one pass over the mixture: TinyGSM's solution() programs and MBPP 8 times in the code
# format; GSM8K with calculator calls 128 times, about half of the tokens, because the many
# TinyGSM programs pull `arithmetic` down unless GSM8K grows with them (README §9).
# The learning rates start at 0.2 of pretraining's (default 0.8): the score rose at every lower
# level down to 0.2, mostly on `arithmetic`, and fell below it (README §9).
# --val-every=0 scores 400 validation problems once, at the end, for the log only
$LAUNCH scripts.chat_sft $SEP \
    --model-tag=$TAG \
    --mixture="gsm8k_train:128,mbpp_train:8,tinygsm_train:1" \
    --init-lr-frac=0.2 \
    --device-batch-size=32 \
    --val-every=0 --save-every=25 \
    --seed=$SEED \
    --run=$WANDB_RUN

# -----------------------------------------------------------------------------
# Evaluate on the validation suite (greedy decoding) + full budget report; then the run record:
# commit, ledger stages and scores in one file, read by scripts/summarize_runs.py
$LAUNCH scripts.evaluate $SEP --model sft:$TAG --output $RESULTS_DIR/${TAG}_evaluation.json
python -m scripts.record_run --evaluation $RESULTS_DIR/${TAG}_evaluation.json \
    --recipe $RECIPE --output $RESULTS_DIR/${TAG}_run_record.json

# Package it as a submission (then fill in the notes of $SUBMISSION_DIR/data_card.json)
python -m scripts.make_submission --model sft:$TAG --runner runs/experiment.sh --out $SUBMISSION_DIR
