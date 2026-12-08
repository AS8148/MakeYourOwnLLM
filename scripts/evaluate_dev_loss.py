"""
The dev loss of a fine-tuned model: the masked loss in bits per byte (assistant tokens only, the
validation bpb that scripts/chat_sft.py prints) on three held-out sets, and their weighted mean,
the number on which scripts/fit_mixture_regression.py chooses the pretraining mixture.

python -m scripts.evaluate_dev_loss --model sft:d12 --output results/d12/d12_dev_loss.json
python -m scripts.evaluate_dev_loss --model sft:d12:80 --device-batch-size 8 --output dev_loss.json

The sets, built SFT sources of configs/data/math_code.json (python -m scripts.prepare_data):
    gsm8k_dev       every conversation of `gsm8k_dev`: its train.jsonl and its val.jsonl, because
                    a dev alias is never trained on (scripts/build_dev_suite.py)
    tinygsm_dev     every conversation of `tinygsm_dev`, the same way
    mbpp_train_val  only the val.jsonl of `mbpp_train`: its train.jsonl is SFT training data
dev_loss = ½ gsm8k_dev + ½ (½ tinygsm_dev + ½ mbpp_train_val), see DEV_SET_WEIGHTS.

Why a loss and not the validation score: the score of one model is a few hundred greedy answers,
and one SFT run more or less moves it by about 2 points; the loss averages over every assistant
token of a few thousand conversations, and it keeps the validation suite out of the choice.

Every conversation of a set is scored exactly once. The loader of chat_sft is endless (it
restarts the data when it ends and is read for a fixed number of tokens), so the same packing
(nanochat/sft_dataloader.py) runs here in one pass: it stops after the batch that places the
last conversation, whose unused rows are padding without targets. A conversation longer than a
row is truncated to the row, as in chat_sft (counted in `truncated_conversations`). Token bytes
come from the tokenizer of $NANOCHAT_BASE_DIR, as in chat_sft. One process only.

Output (--output, a name ending in dev_loss.json, in the directory of the run's run record so
that fit_mixture_regression finds it): {"model", "max_seq_len", "sets": {name: {"source",
"splits", "bpb", "conversations", "scored_tokens", "scored_bytes", "truncated_conversations"}},
"weights", "dev_loss"}. Only losses and counts: no conversation is printed or saved.
"""

import argparse
import json
import os

import torch

from nanochat.checkpoint_manager import load_model_spec
from nanochat.common import autodetect_device_type, compute_cleanup, compute_init
from nanochat.loss_eval import evaluate_bpb
from nanochat.sft_dataloader import ConversationPacker, sft_batch
from nanochat.tokenizer import get_token_bytes
from tasks.common import TaskMixture
from tasks.registry import build_task

DEV_LOSS_SUFFIX = "dev_loss.json"  # found next to the run record by fit_mixture_regression
# Rows per batch when neither --device-batch-size nor the checkpoint gives them: the fallback of
# scripts/chat_sft.py, whose --device-batch-size defaults to the checkpoint's, else 32
DEFAULT_DEVICE_BATCH_SIZE = 32
# (name, built SFT source, files read): see the module docstring for why these files
DEV_SETS = (
    ("gsm8k_dev", "gsm8k_dev", ("train", "val")),
    ("tinygsm_dev", "tinygsm_dev", ("train", "val")),
    ("mbpp_train_val", "mbpp_train", ("val",)),
)
# Half of the final score is math and half code. `arithmetic` and `mbpp_easy` have no dev set in
# the catalog: GSM8K stands for the math half, and the code half is shared by TinyGSM (the
# `python_math` format) and MBPP's validation split, which stands for MBPP-like code
DEV_SET_WEIGHTS = {"gsm8k_dev": 0.5, "tinygsm_dev": 0.25, "mbpp_train_val": 0.25}


def dev_set(source, splits):
    """The conversations of these files of a built SFT source, in TaskMixture order."""
    train, val = build_task(source)
    tasks = {"train": train, "val": val}
    for split in splits:
        assert tasks[split] is not None, f"The SFT source '{source}' has no {split}.jsonl"
    # The order of chat_sft's validation mixture: it decides which conversations share a row
    return TaskMixture([tasks[split] for split in splits])


def count_truncated(dataset, tokenizer, row_capacity):
    """Number of conversations longer than a row, which the packing truncates."""
    lengths = (
        len(tokenizer.render_conversation(dataset[i], max_tokens=None)[0])
        for i in range(len(dataset))
    )
    return sum(length > row_capacity for length in lengths)


def score_set(model, tokenizer, token_bytes, dataset, batch_size, row_capacity):
    """The masked bpb of a dataset, every conversation scored once, and what was counted."""
    packer = ConversationPacker(dataset, tokenizer, batch_size, row_capacity, one_pass=True)
    batches = [sft_batch(*rows, model.get_device()) for rows in packer]
    assert packer.consumed == len(dataset), (
        f"{packer.consumed} conversations packed out of {len(dataset)}"
    )
    bpb = evaluate_bpb(model, batches, len(batches), token_bytes)
    targets = torch.cat([batch_targets.view(-1) for _, batch_targets in batches])
    target_bytes = token_bytes[targets[targets >= 0]]  # 0 for special tokens, as evaluate_bpb
    return {
        "bpb": bpb,
        "conversations": len(dataset),
        "scored_tokens": int((target_bytes > 0).sum()),
        "scored_bytes": int(target_bytes.sum()),
        "truncated_conversations": count_truncated(dataset, tokenizer, row_capacity),
    }


def evaluate_dev_sets(model, tokenizer, token_bytes, batch_size, max_seq_len):
    """{set name: its source, files, bpb and counts} for the sets of DEV_SETS."""
    row_capacity = max_seq_len + 1  # as chat_sft: +1 for the target of the last position
    results = {}
    for name, source, splits in DEV_SETS:
        dataset = dev_set(source, splits)
        results[name] = {"source": source, "splits": list(splits)}
        results[name].update(
            score_set(model, tokenizer, token_bytes, dataset, batch_size, row_capacity)
        )
    return results


def dev_loss_report(model_spec, max_seq_len, sets):
    """The saved report: the sets, the weights and dev_loss, their weighted mean."""
    dev_loss = sum(weight * sets[name]["bpb"] for name, weight in DEV_SET_WEIGHTS.items())
    return {
        "model": model_spec,
        "max_seq_len": max_seq_len,
        "sets": sets,
        "weights": DEV_SET_WEIGHTS,
        "dev_loss": dev_loss,
    }


def main(argv=None):
    """Load the model, score the three dev sets, print and save the report."""
    parser = argparse.ArgumentParser(description="Masked bpb of a model on the dev sets")
    parser.add_argument("--model", required=True, help="model spec, as for scripts.evaluate")
    parser.add_argument(
        "--output", required=True, help=f"where to write (name ends in {DEV_LOSS_SUFFIX})"
    )
    parser.add_argument(
        "--device-batch-size", type=int, default=None, help="rows per batch (default: checkpoint's)"
    )
    parser.add_argument(
        "--max-seq-len", type=int, default=None, help="tokens per row (default: checkpoint's)"
    )
    parser.add_argument("--device-type", default="", help="cuda|cpu|mps (empty = autodetect)")
    args = parser.parse_args(argv)
    assert args.output.endswith(DEV_LOSS_SUFFIX), (
        f"--output must end in {DEV_LOSS_SUFFIX}: {args.output}"
    )

    # Model, as chat_sft sees it
    device_type = autodetect_device_type() if args.device_type == "" else args.device_type
    ddp, _, _, _, device = compute_init(device_type)
    assert not ddp, "Run one process: every conversation is scored once, by this process"
    model, tokenizer, meta = load_model_spec(args.model, device, phase="eval")
    max_seq_len = args.max_seq_len or meta.get("max_seq_len", model.config.sequence_len)
    batch_size = args.device_batch_size or meta.get("device_batch_size", DEFAULT_DEVICE_BATCH_SIZE)
    token_bytes = get_token_bytes(device=device)

    # Score and save
    sets = evaluate_dev_sets(model, tokenizer, token_bytes, batch_size, max_seq_len)
    report = dev_loss_report(args.model, max_seq_len, sets)
    for name, stats in sets.items():
        print(
            f"  {name:<16s} bpb {stats['bpb']:.4f}  {stats['conversations']:,} conversations, "
            f"{stats['scored_tokens']:,} tokens, {stats['truncated_conversations']} truncated"
        )
    print(f"Model: {args.model} | dev_loss {report['dev_loss']:.4f}")
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Wrote {args.output}")
    compute_cleanup()


if __name__ == "__main__":
    main()
