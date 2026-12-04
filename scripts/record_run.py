"""
Write the run record of one evaluated model: one self-describing JSON per run, so that every number
of the report traces back to a file.

python -m scripts.record_run --evaluation results/d12_math_code_evaluation.json \
    --recipe math_code --output results/d12_math_code_run_record.json

Input: the JSON written by `python -m scripts.evaluate --output` (model spec, score summary, budget
report). The record adds what the evaluation does not hold:
    recipe            the name given with --recipe (scripts/summarize_runs.py groups runs by it)
    commit            the git commit of this repository; uncommitted_changes says whether its tree
                      had changes
    checkpoint        the evaluated checkpoint: model spec and step
    seeds             {"pretrain": ..., "sft": ...}: the seeds of the last stage of each kind
    stages            the compute-ledger stages of the checkpoint (stage, model tag, step, seed,
                      mixture, tokens, FLOPs, loader options, data fingerprints, ...), read from its
                      metadata without loading any weights
    budget, summary   copied from the evaluation
Used by runs/experiment.sh after the evaluation, and by our cluster jobs.
"""

import argparse
import json
import os
import subprocess

from nanochat.checkpoint_manager import load_metadata
from nanochat.compute import STAGE_TERMS, ledger_from_meta
from scripts.make_submission import resolve_checkpoint

REPOSITORY_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def git_state(repository):
    """(commit, has_uncommitted_changes) of a git checkout, or None when git cannot tell."""
    try:
        commit = subprocess.run(
            ["git", "-C", repository, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", repository, "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None
    return commit, bool(status.strip())


def stage_seeds(stages):
    """{"pretrain": seed, "sft": seed}: the seed of the last stage of each kind (None if absent)."""
    seeds = {"pretrain": None, "sft": None}
    for stage in stages:
        term = STAGE_TERMS.get(stage["stage"], "pretrain")
        if term in seeds:
            seeds[term] = stage.get("seed")
    return seeds


def build_record(evaluation, recipe, commit, uncommitted_changes):
    """The run record of an evaluation (see the module docstring for its fields)."""
    checkpoint_dir, step = resolve_checkpoint(evaluation["model"])
    stages = ledger_from_meta(load_metadata(checkpoint_dir, step))["stages"]
    return {
        "recipe": recipe,
        "commit": commit,
        "uncommitted_changes": uncommitted_changes,
        "checkpoint": {"model": evaluation["model"], "step": step},
        "seeds": stage_seeds(stages),
        "stages": stages,
        "suite": evaluation["suite"],
        "budget": evaluation["budget"],
        "summary": evaluation["summary"],
    }


def main(argv=None):
    """Read the evaluation and the checkpoint metadata, write the run record."""
    parser = argparse.ArgumentParser(description="Write the run record of an evaluated model")
    parser.add_argument("--evaluation", required=True, help="JSON of scripts.evaluate --output")
    parser.add_argument("--recipe", required=True, help="recipe name, e.g. math_code")
    parser.add_argument("--output", required=True, help="where to write the run record (JSON)")
    parser.add_argument(
        "--commit",
        default=None,
        help="git commit of the code, when it runs outside a git checkout (default: from git)",
    )
    args = parser.parse_args(argv)

    with open(args.evaluation, "r", encoding="utf-8") as f:
        evaluation = json.load(f)
    if args.commit is not None:
        commit, uncommitted_changes = args.commit, None  # given by hand: the tree state is unknown
    else:
        state = git_state(REPOSITORY_ROOT)
        assert state is not None, (
            f"git cannot read the commit of {REPOSITORY_ROOT}: pass it with --commit <sha>"
        )
        commit, uncommitted_changes = state
    record = build_record(evaluation, args.recipe, commit, uncommitted_changes)
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)
    print(
        f"Run record {args.output}: recipe {args.recipe}, commit {commit[:12]}"
        f"{' (uncommitted changes)' if uncommitted_changes else ''}, "
        f"{len(record['stages'])} ledger stages, seeds {record['seeds']}"
    )


if __name__ == "__main__":
    main()
