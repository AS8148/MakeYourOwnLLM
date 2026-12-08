"""
Build the dev suite: the held-out problems of the SFT sources `gsm8k_dev` and `tinygsm_dev`
(configs/data/math_code.json, filters/) as an evaluation suite in the format of data/val, so that
`scripts.evaluate` scores a checkpoint on problems that no training alias contains.

    python -m scripts.build_dev_suite                          # writes $NANOCHAT_BASE_DIR/dev_suite
    python -m scripts.build_dev_suite --out /path/to/dev_suite --num-workers 16
    python -m scripts.evaluate --model sft:d12 --suite $NANOCHAT_BASE_DIR/dev_suite

Inputs: the built sources (python -m scripts.prepare_data --config configs/data/math_code.json).
Both their train.jsonl and val.jsonl are dev problems, because a dev alias is never trained on.
Outputs, in a fixed order (sorted by item id):
- math_dev.jsonl: the GSM8K dev problems, in the format of the `gsm8k_easy` items. An item has one
  subset, so they are split in two: `gsm8k_dev_short` (at most 2 calculator calls in the reference
  solution, as `gsm8k_short` and `gsm8k_easy`) and `gsm8k_dev_long` (the others). The accuracy on
  all of gsm8k_dev is the mean of the two weighted by their sizes; the evaluation's math family
  score weighs them equally instead.
- code_dev.jsonl: the TinyGSM dev problems, subset `python_math_dev`, in the format of the
  `python_math` items: the test compares solution() with the value of the reference program, run in
  the course sandbox. Problems whose reference program fails or returns a non-finite value are
  dropped, and counted in the summary.
Item ids are `<subset>/<first 16 hex digits of the document key>`, stable across builds.
"""

import argparse
import json
import math
import os
from concurrent.futures import ThreadPoolExecutor

from filters.gsm8k import MAX_SHORT_CALLS, calculator_calls
from nanochat.common import get_base_dir
from nanochat.datapipe import doc_key, read_manifest, source_root
from nanochat.rl import message_text, python_math_reference
from tasks.eval_suite import extract_math_answer, render_python_math_question

# Hex digits of the document key kept in an item id: 64 bits, unique among a few thousand problems.
ID_KEY_DIGITS = 16
# The prefix that render_python_math_question puts before the problem text.
PYTHON_MATH_PREFIX = render_python_math_question("")


def read_conversations(name):
    """The conversations of a built SFT source: its train.jsonl, then its val.jsonl if any."""
    manifest = read_manifest(name, "sft")
    assert manifest is not None, (
        f"SFT source '{name}' is not built. Build it with: "
        f"python -m scripts.prepare_data --config configs/data/math_code.json --only {name}"
    )
    conversations = []
    for split in ("train", "val"):
        path = os.path.join(source_root(name, "sft"), f"{split}.jsonl")
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as f:
            conversations.extend(json.loads(line) for line in f if line.strip())
    return conversations


def item_id(subset, conversation):
    """A stable id: the subset and the start of the document key of the conversation."""
    return f"{subset}/{doc_key(conversation)[:ID_KEY_DIGITS]}"


def math_items(conversations):
    """(items, dropped): GSM8K conversations as math items; dropped have no final number."""
    items, dropped = [], 0
    for conversation in conversations:
        answer = extract_math_answer(message_text(conversation["messages"][-1]["content"]))
        if answer is None:
            dropped += 1
            continue
        short = calculator_calls(conversation) <= MAX_SHORT_CALLS
        subset = "gsm8k_dev_short" if short else "gsm8k_dev_long"
        items.append(
            {
                "id": item_id(subset, conversation),
                "family": "math",
                "subset": subset,
                "question": conversation["messages"][0]["content"],
                "answer": answer,
            }
        )
    return items, dropped


def python_math_test(reference):
    """The hidden test of a python_math item, with the tolerance of data/val and nanochat/rl.py."""
    return (
        "_answer = solution()\n"
        f"assert abs(float(_answer) - ({reference!r})) <= 1e-6 * max(1.0, abs({reference!r})), "
        "_answer\n"
    )


def code_items(conversations, num_workers):
    """(items, dropped): TinyGSM conversations as code items; dropped have no finite reference."""
    # Each reference program runs in its own sandbox process, so threads are enough to overlap them.
    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        references = list(pool.map(python_math_reference, conversations))
    items, dropped = [], 0
    for conversation, reference in zip(conversations, references):
        if reference is None or not math.isfinite(reference):
            dropped += 1
            continue
        question = conversation["messages"][0]["content"]
        prompt = question
        if question.startswith(PYTHON_MATH_PREFIX):
            prompt = question[len(PYTHON_MATH_PREFIX) :]
        items.append(
            {
                "id": item_id("python_math_dev", conversation),
                "family": "code",
                "subset": "python_math_dev",
                "question": question,
                "prompt": prompt,
                "entry_point": "solution",
                "visible_tests": [],
                "test": python_math_test(reference),
                "imports": "",
            }
        )
    return items, dropped


def write_items(items, path):
    """Write items as jsonl, sorted by id, after checking that the ids are unique."""
    ids = [item["id"] for item in items]
    assert len(set(ids)) == len(ids), f"{path}: item ids are not unique"
    with open(path, "w", encoding="utf-8") as f:
        for item in sorted(items, key=lambda item: item["id"]):
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def main(argv=None):
    """Read the two built sources, write math_dev.jsonl and code_dev.jsonl, print the counts."""
    parser = argparse.ArgumentParser(
        description="Build the dev suite from gsm8k_dev and tinygsm_dev"
    )
    parser.add_argument(
        "--out", type=str, default=None, help="default: $NANOCHAT_BASE_DIR/dev_suite"
    )
    parser.add_argument("--math-source", type=str, default="gsm8k_dev", help="built SFT source")
    parser.add_argument("--code-source", type=str, default="tinygsm_dev", help="built SFT source")
    parser.add_argument("--num-workers", type=int, default=8, help="reference programs run at once")
    args = parser.parse_args(argv)
    out = args.out or os.path.join(get_base_dir(), "dev_suite")

    # Read and convert
    math_list, math_dropped = math_items(read_conversations(args.math_source))
    code_list, code_dropped = code_items(read_conversations(args.code_source), args.num_workers)

    # Write
    os.makedirs(out, exist_ok=True)
    write_items(math_list, os.path.join(out, "math_dev.jsonl"))
    write_items(code_list, os.path.join(out, "code_dev.jsonl"))

    # Summary
    print(f"Dev suite written to {out}")
    for subset in ("gsm8k_dev_short", "gsm8k_dev_long"):
        print(f"  math/{subset}: {sum(item['subset'] == subset for item in math_list):,} items")
    print(f"  code/python_math_dev: {len(code_list):,} items")
    print(
        f"  dropped: {math_dropped:,} {args.math_source} problems without a final number, "
        f"{code_dropped:,} {args.code_source} problems whose reference program failed or "
        "returned a non-finite value"
    )


if __name__ == "__main__":
    main()
