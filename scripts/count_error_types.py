"""
Count how the answers of evaluated models fail: each answer of the evaluation suite falls in exactly
one category, so the counts of a subset sum to its size. Used for the error analysis of the report
(what blocks `arithmetic`, what blocks `mbpp_easy`).

python -m scripts.count_error_types results/                  # every *outputs.jsonl below results/
python -m scripts.count_error_types results/d12/d12_outputs.jsonl --suite data/val
python -m scripts.count_error_types results/ --output results/error_types.csv   # or .json

Input: the files written by `python -m scripts.evaluate --save-outputs <name ending in
outputs.jsonl>`, one JSON line per problem (id, correct, over_allowance, extracted, ...), and the
suite they were evaluated on (--suite), joined by problem id. A run record (*run_record.json,
scripts/record_run.py) in the same directory as an outputs file gives the recipe and the seeds; the
runs of one recipe are averaged. Without a record, a file is its own recipe, named after its path.

What the files hold decides what can be counted. Their `output` is the official solver's answer, not
the model's text (solvers/default.py with the OFFICIAL_CONFIG of scripts/evaluate.py): for a math
problem, `#### <number>` as soon as a number is found in the text, and the text itself only when it
holds no number; for a code problem, the program extracted from the text. Whether a math answer
opened a calculator call, whether the call's expression was valid, which number of the text was
extracted, and whether the answer was a code block instead of text cannot be read from them.

The categories, checked in this order (an answer takes the first that applies):
  over_allowance    the problem used more inference tokens than its allowance: scored wrong whatever
                    the answer (scripts/evaluate.py)
  correct           scored correct
  Math subsets (arithmetic, gsm8k_easy), answers read by tasks/eval_suite.extract_math_answer:
  no_number         no number in the model's text
  wrong_number      a number was extracted and differs from the reference
  Code subsets (python_math, mbpp_easy), programs read by tasks/eval_suite.extract_program:
  no_code           the extracted program is empty: scored wrong without running it
  syntax_error      the program does not parse. A text without a code block is taken whole as the
                    program, so an answer in prose usually lands here
  missing_function  no top-level `def` of the function the tests call (the item's entry_point)
  fails_tests       parses, defines the function and fails the hidden tests: a wrong result, an
                    error or a timeout (the scorer does not say which)

Output: per recipe and subset, the mean share of each category over the runs (± the sample standard
deviation with two runs or more) and the mean count. --output saves one row per (recipe, run,
subset, category) with count, percent and subset size. Only counts: no problem text and no answer is
ever printed or saved.
"""

import argparse
import ast
import json
import os
import statistics

from filters.common import parse_python
from scripts.summarize_runs import (
    RECORD_SUFFIX,
    find_files,
    group_by_recipe,
    save_table,
    seed_label,
)
from tasks.eval_suite import load_suite

OUTPUTS_SUFFIX = "outputs.jsonl"  # e.g. outputs.jsonl or d12_outputs.jsonl (scripts/evaluate.py)
CATEGORIES = {
    "math": ("over_allowance", "correct", "no_number", "wrong_number"),
    "code": (
        "over_allowance",
        "correct",
        "no_code",
        "syntax_error",
        "missing_function",
        "fails_tests",
    ),
}

# -----------------------------------------------------------------------------
# One answer


def defines_function(tree, name):
    """True when the module defines `name` with a top-level def, where the hidden tests call it."""
    return any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name
        for node in tree.body
    )


def error_type(answer, item):
    """The category of one answer (see the module docstring), given its suite item."""
    if answer["over_allowance"]:
        return "over_allowance"
    if answer["correct"]:
        return "correct"
    if item["family"] == "math":
        return "no_number" if answer["extracted"] is None else "wrong_number"
    program = answer["extracted"]
    if not program.strip():
        return "no_code"
    tree = parse_python(program)
    if tree is None:
        return "syntax_error"
    if not defines_function(tree, item["entry_point"]):
        return "missing_function"
    return "fails_tests"


def count_error_types(answers, items_by_id):
    """{"family/subset": {category: count}} of one run, with every category of the family listed."""
    counts = {}
    for answer in answers:
        item = items_by_id.get(answer["id"])
        assert item is not None, f"Problem {answer['id']} is not in the suite: check --suite"
        subset = f"{item['family']}/{item['subset']}"
        counts.setdefault(subset, dict.fromkeys(CATEGORIES[item["family"]], 0))
        counts[subset][error_type(answer, item)] += 1
    return {subset: counts[subset] for subset in sorted(counts)}


# -----------------------------------------------------------------------------
# Runs and recipes


def load_answers(path):
    """The per-problem lines of one outputs file."""
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run_identity(outputs_path):
    """(recipe, run label) of an outputs file, from the run record of its directory if any."""
    directory = os.path.dirname(outputs_path) or "."
    records = sorted(name for name in os.listdir(directory) if name.endswith(RECORD_SUFFIX))
    assert len(records) <= 1, (
        f"{directory} holds several run records {records}: one run per directory"
    )
    if not records:
        name = os.path.normpath(outputs_path)
        if name.endswith(OUTPUTS_SUFFIX):
            name = name[: -len(OUTPUTS_SUFFIX)].rstrip("_-./") or name
        return name, name
    with open(os.path.join(directory, records[0]), "r", encoding="utf-8") as f:
        record = json.load(f)
    return record["recipe"], seed_label(record)


def load_runs(paths, items_by_id):
    """One dict per outputs file: recipe, run label, path and counts per subset."""
    runs = []
    for path in paths:
        recipe, run = run_identity(path)
        counts = count_error_types(load_answers(path), items_by_id)
        runs.append({"recipe": recipe, "run": run, "outputs": path, "counts": counts})
    return runs


# -----------------------------------------------------------------------------
# Tables


def subset_shares(runs, subset):
    """[(category, mean percent, std or None, mean count)] of a subset, over the runs holding it."""
    held = [run["counts"][subset] for run in runs if subset in run["counts"]]
    rows = []
    for category in held[0]:
        percents = [100 * counts[category] / sum(counts.values()) for counts in held]
        std = statistics.stdev(percents) if len(percents) > 1 else None
        mean_count = statistics.mean(counts[category] for counts in held)
        rows.append((category, statistics.mean(percents), std, mean_count))
    return rows


def format_table(groups):
    """The text table printed by main: one block per recipe, one paragraph per subset."""
    lines = []
    for recipe, runs in groups.items():
        labels = ", ".join(sorted({run["run"] for run in runs}))
        lines.append(f"recipe {recipe}: {len(runs)} run(s): {labels}")
        for subset in sorted({subset for run in runs for subset in run["counts"]}):
            sizes = [sum(run["counts"][subset].values()) for run in runs if subset in run["counts"]]
            lines.append(
                f"  {subset}: {len(sizes)} run(s), {statistics.mean(sizes):g} answers each"
            )
            for category, percent, std, mean_count in subset_shares(runs, subset):
                spread = f" ± {std:5.2f}" if std is not None else " " * 8
                lines.append(
                    f"    {category:<18s} {percent:6.2f}%{spread}  ({mean_count:g} answers)"
                )
    return "\n".join(lines)


def run_rows(run):
    """Rows of the saved table for one run: one per (subset, category), percent of the subset."""
    rows = []
    for subset, counts in run["counts"].items():
        size = sum(counts.values())
        for category, count in counts.items():
            row = {"recipe": run["recipe"], "run": run["run"], "outputs": run["outputs"]}
            row.update(subset=subset, category=category, count=count, size=size)
            row["percent"] = 100 * count / size
            rows.append(row)
    return rows


def table_rows(groups):
    """Rows of the saved table: one per (recipe, run, subset, category)."""
    rows = []
    for runs in groups.values():
        for run in runs:
            rows.extend(run_rows(run))
    return rows


def main(argv=None):
    """Read the outputs files and the suite, print the table per recipe, and save it if asked."""
    parser = argparse.ArgumentParser(description="Error types of evaluated answers per subset")
    parser.add_argument(
        "paths", nargs="+", help=f"outputs files, or directories to search for *{OUTPUTS_SUFFIX}"
    )
    parser.add_argument("--suite", default="data/val", help="the suite the outputs were scored on")
    parser.add_argument("--output", default=None, help="save the table here (.csv or .json)")
    args = parser.parse_args(argv)

    paths = find_files(args.paths, OUTPUTS_SUFFIX)
    assert paths, f"No outputs file (*{OUTPUTS_SUFFIX}) found in {args.paths}"
    items_by_id = {item["id"]: item for item in load_suite(args.suite)}
    groups = group_by_recipe(load_runs(paths, items_by_id))
    print(format_table(groups))
    if args.output:
        save_table(table_rows(groups), args.output)
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
