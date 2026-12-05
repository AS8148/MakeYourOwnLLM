"""
Score evaluated runs on one of two fixed halves of the validation suite, per recipe: the mean ±
sample standard deviation over runs of the final score, of each family and of each subset accuracy.

python -m scripts.score_validation_halves results/                    # the selection half
python -m scripts.score_validation_halves results/ --half held_out    # read only at the end
python -m scripts.score_validation_halves results/ --half all --output results/halves.csv

Why two halves: every choice of recipe (data mixture, SFT arm, size) reads the `selection` half;
the `held_out` half is read once, for the reported number, which is therefore not inflated by the
many choices made on the same problems. `--half all` gives the official score of a run.

The split depends only on the suite: inside each subset, the problem ids are sorted by the SHA-1
hex digest of the id; the first ceil(n/2) form the `selection` half and the rest the `held_out`
half. The digest orders the problems as if at random, but the same way for every run, machine and
order of the input.

Input: the files written by `python -m scripts.evaluate --save-outputs <name ending in
outputs.jsonl>` (one JSON line per problem: id, family, subset, correct, ...) and the suite they
were scored on (--suite). A *run_record.json in the same directory (scripts/record_run.py) gives
the recipe and the seeds, as in scripts/count_error_types.py; without one, a file is its own recipe.

Output: the sizes of the half per subset, then one block per recipe. Scores follow the suite's
formula (tasks/eval_suite.aggregate_scores): accuracy per subset, a family is the mean of its
subsets, the final score weights the families with FAMILY_WEIGHTS. --output saves one row per
recipe (mean, std) and one per run (csv or json). Only counts and scores: no problem text and no
answer is printed or saved.
"""

import argparse
import hashlib
import math

from scripts.count_error_types import OUTPUTS_SUFFIX, read_json_lines, run_identity
from scripts.summarize_runs import (
    find_files,
    format_metrics,
    group_by_recipe,
    mean_and_std,
    save_table,
    summary_metrics,
)
from tasks.eval_suite import aggregate_scores, load_suite

HALVES = ("selection", "held_out")
EVERY_PROBLEM = "all"  # --half all: the whole suite, as the official evaluation scores it

# -----------------------------------------------------------------------------
# The two halves


def id_digest(problem_id):
    """The SHA-1 hex digest of a problem id: the order of the problems inside their subset."""
    return hashlib.sha1(problem_id.encode("utf-8")).hexdigest()


def validation_halves(items):
    """{problem id: "selection" or "held_out"} of the suite's items (see the module docstring)."""
    assert len({item["id"] for item in items}) == len(items), "The suite repeats a problem id"
    ids_by_subset = {}
    for item in items:
        ids_by_subset.setdefault(f"{item['family']}/{item['subset']}", []).append(item["id"])
    halves = {}
    for ids in ids_by_subset.values():
        ordered = sorted(ids, key=id_digest)
        cut = math.ceil(len(ordered) / 2)
        halves.update(dict.fromkeys(ordered[:cut], "selection"))
        halves.update(dict.fromkeys(ordered[cut:], "held_out"))
    return halves


def in_half(problem_id, halves, half):
    """True when the problem belongs to the half ("all": every problem does)."""
    return half == EVERY_PROBLEM or halves[problem_id] == half


def half_sizes(items, halves, half):
    """{"family/subset": number of problems in the half}, subsets in alphabetical order."""
    sizes = {}
    for item in items:
        if in_half(item["id"], halves, half):
            subset = f"{item['family']}/{item['subset']}"
            sizes[subset] = sizes.get(subset, 0) + 1
    return dict(sorted(sizes.items()))


# -----------------------------------------------------------------------------
# Runs


def half_metrics(answers, halves, half):
    """{metric: value} of one run's answers on one half, in percent (scripts/summarize_runs.py)."""
    # A run evaluated on part of the suite would be scored on another set of problems.
    answered = sorted(answer["id"] for answer in answers)
    assert answered == sorted(halves), "A run must answer every problem of --suite exactly once"
    chosen = [answer for answer in answers if in_half(answer["id"], halves, half)]
    return summary_metrics(aggregate_scores(chosen))


def load_run(path, halves, half):
    """One run: recipe, label, outputs path and its metrics on the half."""
    recipe, label = run_identity(path)
    metrics = half_metrics(read_json_lines(path), halves, half)
    return {"recipe": recipe, "run": label, "outputs": path, "metrics": metrics}


# -----------------------------------------------------------------------------
# Tables


def format_table(groups, sizes, half):
    """The text table printed by main: the sizes of the half, then one block per recipe."""
    counts = ", ".join(f"{subset} {size}" for subset, size in sizes.items())
    lines = [f"half {half}: {sum(sizes.values())} problems ({counts})"]
    for recipe, runs in groups.items():
        labels = ", ".join(sorted(run["run"] for run in runs))
        lines.append(f"recipe {recipe}: {len(runs)} run(s): {labels}")
        lines.extend(format_metrics(mean_and_std(run["metrics"] for run in runs)))
    return "\n".join(lines)


def table_rows(groups, half):
    """Rows of the saved table: one per recipe (mean, std) and one per run (value)."""
    rows = []
    for recipe, runs in groups.items():
        row = {"row": "recipe", "half": half, "recipe": recipe, "outputs": "", "n": len(runs)}
        row["run"] = " ".join(sorted(run["run"] for run in runs))
        for metric, (mean, std, _) in mean_and_std(run["metrics"] for run in runs).items():
            row[metric] = mean
            row[f"{metric}_std"] = std
        rows.append(row)
        for run in runs:
            row = {"row": "run", "half": half, "recipe": recipe, "outputs": run["outputs"], "n": 1}
            row["run"] = run["run"]
            row.update(run["metrics"])
            rows.append(row)
    return rows


def main(argv=None):
    """Read the suite and the outputs files, print the table of one half, and save it if asked."""
    parser = argparse.ArgumentParser(description="Scores per recipe on a fixed half of the suite")
    parser.add_argument(
        "paths", nargs="+", help=f"outputs files, or directories to search for *{OUTPUTS_SUFFIX}"
    )
    parser.add_argument("--suite", default="data/val", help="the suite the outputs were scored on")
    parser.add_argument(
        "--half",
        default="selection",
        choices=HALVES + (EVERY_PROBLEM,),
        help="selection for every choice, held_out for the reported number, all for the official",
    )
    parser.add_argument("--output", default=None, help="save the table here (.csv or .json)")
    args = parser.parse_args(argv)

    paths = find_files(args.paths, OUTPUTS_SUFFIX)
    assert paths, f"No outputs file (*{OUTPUTS_SUFFIX}) found in {args.paths}"
    items = load_suite(args.suite)
    halves = validation_halves(items)
    groups = group_by_recipe([load_run(path, halves, args.half) for path in paths])
    print(format_table(groups, half_sizes(items, halves, args.half), args.half))
    if args.output:
        save_table(table_rows(groups, args.half), args.output)
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
