"""
Save the model's text of every answer of the evaluation suite: the decoded greedy sample that the
official solver reads, before it turns it into its answer. scripts/count_error_types.py reads these
texts for the math categories that need them (calculator calls, code blocks, which number of the
text was extracted).

python -m scripts.save_answer_texts --model sft:d12 --output results/d12/d12_texts.jsonl
python -m scripts.save_answer_texts --model sft:d12:80 --suite data/val --output results/texts.jsonl

Why a second pass: `scripts.evaluate --save-outputs` keeps the solver's answer, not the text. For a
math problem that answer is `#### <number>` as soon as the text holds a number (solvers/default.py,
aggregate_math); for a code problem it is the extracted program (select_code).

How the texts are the ones the evaluation scored: the official solver runs unchanged, with the
official configuration (OFFICIAL_CONFIG of scripts/evaluate.py: one greedy sample of at most 512
tokens), on the suite in its order, in batches of the same size as scripts/evaluate.py (256), each
batch after a reset of the metered model, as in scripts/evaluate.run_suite. A subclass of the
solver records the texts on their way to aggregate_math and select_code. One process only:
scripts/evaluate.py notes that results can differ slightly between batch shapes, and sharding the
suite over several processes would change them. Run it on the same kind of GPU as the evaluation.

Output: one JSON line per problem, {"id", "family", "subset", "text"}, to a file whose name ends in
texts.jsonl, in the directory of the run's outputs file so that count_error_types finds it. Nothing
is scored, and no text is printed.

How a calculator call appears in a text. The engine (nanochat/engine.py, generate_multi) runs the
calculator when the model writes <|python_start|> expression <|python_end|>: it evaluates the
expression with use_calculator and, if the result is not None, forces <|output_start|> result
<|output_end|> into the generation. These forced tokens are part of the completion (they go into
the results of generate_multi), and the tokenizer's decode (tiktoken) writes special tokens as
their text. A text therefore reads
    ... <|python_start|>12*3<|python_end|><|output_start|>36<|output_end|> ...
for an accepted call, and
    ... <|python_start|>12x3<|python_end|> ...
with no output for a rejected one. The terminal tokens <|assistant_end|> and <|bos|> are not in
the text.
"""

from __future__ import annotations

import argparse
import json
import os
import time

import torch

from nanochat.checkpoint_manager import load_model_spec
from nanochat.common import autodetect_device_type, compute_cleanup, compute_init
from nanochat.inference import MeteredLM, load_solver_class
from scripts.count_error_types import TEXTS_SUFFIX  # count_error_types finds texts by this ending
from scripts.evaluate import OFFICIAL_CONFIG, SOLVER
from tasks.eval_suite import load_suite, public_view


def recording_solver_class(solver_class):
    """Subclass the official solver to record each problem's raw decoded greedy text in order."""

    class RecordingSolver(solver_class):
        """The official solver, keeping the text of each answer in problem order."""

        def __init__(self, models, config):
            """Start the official solver and an empty list of texts."""
            super().__init__(models, config)
            assert self.num_samples == 1, "One text per problem: the official config has one sample"
            self.texts = []

        def aggregate_math(self, texts):
            """Record the text, then answer as the official solver does."""
            self.texts.append(texts[0])
            return super().aggregate_math(texts)

        def select_code(self, item, texts):
            """Record the text, then answer as the official solver does."""
            self.texts.append(texts[0])
            return super().select_code(item, texts)

    return RecordingSolver


def generate_texts(solver, lms, items, batch_size):
    """Generate raw answer texts batch by batch, mirroring scripts/evaluate.run_suite."""
    t0 = time.time()
    batched = batch_size > 1 and hasattr(solver, "solve_batch")
    chunk = batch_size if batched else 1
    for b in range(0, len(items), chunk):
        batch = items[b : b + chunk]
        for lm in lms.values():
            lm.reset()
        views = [public_view(item) for item in batch]
        if batched:
            solver.solve_batch(views)
        else:
            solver.solve(views[0])
        print(f"  [{b + len(batch)}/{len(items)}] texts generated | {time.time() - t0:.0f}s")
    assert len(solver.texts) == len(items), f"{len(solver.texts)} texts for {len(items)} problems"
    return solver.texts


def write_texts(items, texts, path):
    """Write one JSON line per problem: {"id", "family", "subset", "text"}."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for item, text in zip(items, texts, strict=True):
            line = {
                "id": item["id"],
                "family": item["family"],
                "subset": item["subset"],
                "text": text,
            }
            f.write(json.dumps(line, ensure_ascii=False) + "\n")


def main(argv=None):
    """Run the official greedy solver on an evaluation suite and write raw answer texts to JSONL."""
    parser = argparse.ArgumentParser(
        description="Save the model's raw greedy text for every suite answer"
    )
    parser.add_argument("--model", required=True, help="model spec, as for scripts.evaluate")
    parser.add_argument("--suite", default="data/val", help="directory of the evaluation suite")
    parser.add_argument(
        "--batch-size", type=int, default=256, help="as scripts.evaluate (default 256)"
    )
    parser.add_argument("--output", required=True, help=f"output path (must end in {TEXTS_SUFFIX})")
    parser.add_argument("--device-type", default="", help="cuda|cpu|mps (empty = autodetect)")
    args = parser.parse_args(argv)
    if not args.output.endswith(TEXTS_SUFFIX):
        parser.error(f"--output must end in {TEXTS_SUFFIX}: {args.output}")
    if args.batch_size < 1:
        parser.error(f"--batch-size must be at least 1, got {args.batch_size}")

    device_type = autodetect_device_type() if args.device_type == "" else args.device_type
    ddp, _, _, _, device = compute_init(device_type)
    if ddp:
        raise RuntimeError("Run single-process so batch shapes match scripts.evaluate")

    model, tokenizer, _ = load_model_spec(args.model, device, phase="eval")
    lms = {"policy": MeteredLM(model, tokenizer)}
    solver = recording_solver_class(load_solver_class(SOLVER))(lms, OFFICIAL_CONFIG)
    items = load_suite(args.suite)
    print(f"Model: {args.model} | official solver | {len(items)} problems from {args.suite}")
    with torch.inference_mode():
        texts = generate_texts(solver, lms, items, args.batch_size)
    write_texts(items, texts, args.output)
    print(f"Wrote {args.output}")
    compute_cleanup()


if __name__ == "__main__":
    main()
