#!/bin/bash
# =============================================================================
# CS-433 compute-limited LLM project: our EXPERIMENT RUNNER. It rebuilds the submitted model from
# scratch, with the exact arguments of the run that produced it.
#
#   data (configs/data/pretrain.json, configs/data/sft.json) + the fixed RL problems
#   ->  tokenizer (fixed)
#   ->  pretrain a d16 model (width 768, SwiGLU, attention residuals) on FineWeb, FineMath and
#       CodeParrot: 5,100 steps, 87.6% of the budget
#   ->  SFT on GSM8K, MBPP, TinyGSM, SmolTalk Python and Magicoder Python: 1,280 steps, 5.5%
#   ->  the fixed RL on 3M math + 3M code tokens: 0.3%
#   ->  evaluation on the validation suite  ->  submission
# About 93.3% of the budget B = 3e18 FLOPs in all (configs/plans/final.json).
#
# Hardware: one node with 4 GPUs of at least 80 GB (A100, H100, H200). Pretraining runs on NPROC
# GPUs (default 4, as in the submitted run); SFT, RL and evaluation run on the first GPU.
# From the repository root:
#   bash runs/experiment.sh                # the submitted model (seed 42, NPROC=4)
#   SEED=1 bash runs/experiment.sh         # another replicate of the same recipe
#   DRY_RUN=1 bash runs/experiment.sh      # print the commands without running them
# =============================================================================
set -e
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export OMP_NUM_THREADS=1
# Data, tokenizer and checkpoints
export NANOCHAT_BASE_DIR="${NANOCHAT_BASE_DIR:-$HOME/.cache/nanochat}"
SEED="${SEED:-42}"           # initial weights and data order of pretraining, data order of SFT
NPROC="${NPROC:-4}"          # GPUs of the pretraining; 4 rebuilds the submitted model (see below)
TAG="final_s${SEED}"         # tag of the base, SFT and RL checkpoints
DRY_RUN="${DRY_RUN:-}"       # 1 = print the commands only
mkdir -p "$NANOCHAT_BASE_DIR"

# Print each command, then run it unless DRY_RUN=1
run() {
    echo "+ $*"
    [ "$DRY_RUN" = "1" ] || "$@"
}

# Python environment (uv), unless one is already active (e.g. a shared environment on a cluster)
if [ -z "$VIRTUAL_ENV" ]; then
    command -v uv &> /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
    [ -d ".venv" ] || uv venv
    uv sync --extra gpu
    source .venv/bin/activate
fi

# -----------------------------------------------------------------------------
# Budget: print C_pretrain + C_SFT + C_RL of the plan and stop if plan_budget says it is over budget
budget_report="$(python -m scripts.plan_budget --plan configs/plans/final.json)"
echo "$budget_report"
grep -q "OK, within budget" <<< "$budget_report" || { echo "The plan is over budget" >&2; exit 1; }

# -----------------------------------------------------------------------------
# Data, built with the standard pipeline; a source already built is skipped.
# The filters of the Qwen-selected sources read their allowlists from these variables
source configs/allowlists/allowlists.env

# Tokenizer: the fixed one, trained on the 4 FineWeb shards of the baseline config. It is
# deterministic, so a base directory that already holds it keeps it
if [ ! -f "$NANOCHAT_BASE_DIR/tokenizer/token_bytes.pt" ]; then
    run python -m scripts.prepare_data --config configs/data/baseline.json --only fineweb
    run python -m scripts.tok_train --mixture fineweb
fi

# Pretraining, SFT sources and the fixed RL problems
run python -m scripts.prepare_data --config configs/data/pretrain.json
run python -m scripts.prepare_data --config configs/data/sft.json --rl

# -----------------------------------------------------------------------------
# The number of GPUs is part of the recipe: the submitted model was pretrained on 4 ranks (NPROC=4)
# and fine-tuned and RL-trained on 1, which the runner keeps. Each rank reads its own share of the
# rows (_ordered_text_batches in nanochat/dataloader.py, sft_data_generator_bos_bestfit in
# nanochat/sft_packing.py), so another NPROC reads the pretraining data in another order and trains
# another draw of the recipe. NPROC must divide 16: 512 sequences per step, 32 per GPU.
if (( 512 % (32 * NPROC) != 0 )); then
    echo "NPROC=$NPROC must divide 16 (1, 2, 4, 8 or 16)" >&2
    exit 1
fi
if [ "$NPROC" != "4" ]; then
    echo "NPROC=$NPROC: the submitted model was pretrained on 4 GPUs; with $NPROC the data order" \
        "differs, so this run is another draw of the recipe, not the submitted model" >&2
fi
#
# Pretraining. Model: d16 with aspect ratio 48 (width 768, 6 heads of 128), SwiGLU MLP, attention
# residuals over 8 blocks, full context window: the best architecture of our equal-compute
# comparison (report). 512 sequences of 1024 tokens per step = 524,288 tokens, the starter's
# reference batch, so the learning rates are not rescaled; 32 sequences per GPU fit in 80 GB.
# --num-iterations=5100: 2.67B tokens (19 per parameter), 87.6% of B; the rest pays SFT and RL.
# --weight-decay=0.484807: base_train scales it by the matrix size of a d12 reference over the
#   model's (79,954,280 / 138,437,184), so the run starts at 0.28, the starter's d12 value.
# --lossless-packing: keeps the tails of long documents instead of cropping them.
# --mixture / --final-mixture: FineWeb, the two FineMath pools and CodeParrot; at 80% of the steps
#   (step 4,080) the mixture moves to more math and less web text, and with
#   --anneal-final-lr-frac=0.0 the learning rate falls linearly to zero over that last 20%.
#   This late math phase beat keeping the first mixture and the usual decay on 3 seeds out of 3.
# --matrix-lr, --embedding-lr, --unembedding-lr, --scalar-lr, --warmup-steps,
#   --muon-momentum-warmup-steps, --warmdown-ratio, --final-lr-frac: the starter's defaults,
#   written out so the command is complete.
# --save-every=1500: intermediate checkpoints, as in the submitted run (they do not change it).
PRETRAIN_MIXTURE="fineweb_pt15:0.32,final_finemath_complement:0.285,"\
"final_finemath_checked:0.075,final_codeparrot_clean:0.32"
FINAL_MIXTURE="fineweb_pt15:0.1,final_finemath_complement:0.38,"\
"final_finemath_checked:0.2,final_codeparrot_clean:0.32"
run torchrun --standalone --nproc_per_node=$NPROC -m scripts.base_train -- \
    --depth=16 --aspect-ratio=48 --head-dim=128 --max-seq-len=1024 --window-pattern=L \
    --mlp-type=swiglu --attn-res-blocks=8 \
    --mixture=$PRETRAIN_MIXTURE --final-mixture=$FINAL_MIXTURE \
    --final-mixture-start=0.8 --anneal-final-lr-frac=0.0 \
    --lossless-packing \
    --num-iterations=5100 --batch-size=512 --device-batch-size=32 \
    --weight-decay=0.484807 \
    --matrix-lr=0.02 --embedding-lr=0.3 --unembedding-lr=0.008 --scalar-lr=0.5 \
    --warmup-steps=40 --muon-momentum-warmup-steps=400 --warmdown-ratio=0.65 --final-lr-frac=0.05 \
    --seed=$SEED --data-seed=$SEED \
    --save-every=1500 \
    --model-tag=$TAG --run=dummy

# -----------------------------------------------------------------------------
# SFT from the last pretraining step, 1,280 steps of 128 sequences.
# --mixture: passes (epochs) over each source, tuned on our development problems; GSM8K and MBPP
#   are small, so they are repeated about 6 times. --require-exact-steps stops the run if the
#   mixture runs out before step 1,280.
# --load-optimizer=0 with --warmup-ratio=0.05: a fresh optimizer with a short warmup scored
#   higher than the pretraining optimizer state on our development problems.
# --init-lr-frac=0.1: the learning rates start at 0.1 of pretraining's (default 0.8).
# --doc-mask: a packed conversation attends only to itself (block-diagonal mask, positions reset).
# --weight-decay=0.1: a small Muon weight decay during SFT (default 0), tuned with the settings
#   above. --warmdown-ratio, --final-lr-frac, --muon-momentum-warmup-steps: the defaults.
# --val-every=-1 --save-every=-1: no validation-suite scoring during training, one final save.
SFT_MIXTURE="final_tinygsm_qwen_full:1.9368,final_magicoder_py_qwen_purebare:2.0757,"\
"final_smoltalk_py_qwen_1def_mbpp:3.6482,final_mbpp:6.7303,final_gsm8k:6.1013"
run python -m scripts.chat_sft \
    --source=base --model-tag=$TAG --model-step=5100 --output-tag=$TAG \
    --mixture=$SFT_MIXTURE \
    --num-iterations=1280 --require-exact-steps \
    --batch-size=128 --device-batch-size=32 \
    --load-optimizer=0 --init-lr-frac=0.1 --warmup-ratio=0.05 \
    --warmdown-ratio=0.5 --final-lr-frac=0.0 \
    --weight-decay=0.1 --muon-momentum-warmup-steps=300 \
    --doc-mask \
    --data-seed=$SEED \
    --val-every=-1 --save-every=-1 \
    --run=dummy

# -----------------------------------------------------------------------------
# RL: the fixed course stage on its fixed problems, 3,000,000 math and 3,000,000 code tokens
# (about 126 steps, 0.3% of B), from the last SFT step. --save-every=10000 is above the number of
# steps, so only the final checkpoint is saved.
run python -m scripts.chat_rl \
    --source=sft --model-tag=$TAG --model-step=1280 --output-tag=$TAG \
    --math-tokens=3000000 --code-tokens=3000000 \
    --save-every=10000 \
    --run=dummy

# -----------------------------------------------------------------------------
# Evaluate the RL model on the validation suite (greedy decoding) + full budget report; the
# per-problem outputs serve the error analysis of the report
run python -m scripts.evaluate --model rl:$TAG \
    --output results/$TAG/eval.json --save-outputs results/$TAG/outputs.jsonl

# Package it as a submission, with our data card
run python -m scripts.make_submission --model rl:$TAG --runner runs/experiment.sh \
    --out submission/$TAG --data-card configs/data/data_card.json
