"""
Summarize run records (written by scripts/record_run.py) per recipe: number of runs, seeds, and the
mean ± standard deviation over runs of the final score, of each family, of each subset of the
evaluation suite, and of C_total as a share of the budget.

python -m scripts.summarize_runs results/                    # every *run_record.json below results/
python -m scripts.summarize_runs results/a_run_record.json results/b_run_record.json
python -m scripts.summarize_runs results/ --output runs.csv  # also save the table (csv or json)

The standard deviation is the sample one (n - 1): runs with different seeds are replicates of one
recipe. With one run there is none. Families and subsets are those found in the records' summaries
(tasks/eval_suite.aggregate_scores), so a new subset needs no change here. The saved table has one
row per recipe and one per run, in the same columns, for plotting scripts.

Other scripts in scripts/ import helpers from this module: find_files and save_table
(count_error_types, fit_mixture_regression, score_validation_halves), RECORD_SUFFIX and seed_label
(count_error_types, fit_mixture_regression), group_by_recipe (count_error_types,
score_validation_halves), mean_and_std and summary_metrics (fit_mixture_regression,
score_validation_halves), load_records (fit_mixture_regression) and format_metrics
(score_validation_halves).
"""

import argparse
import csv
import glob
import json
import os
import statistics

RECORD_SUFFIX = "run_record.json"  # file names written by runs/experiment.sh and our cluster jobs


def find_files(paths, suffix):
    """Sorted paths of the given files and of the files `*suffix` below the given directories."""
    found = set()
    for path in paths:
        if os.path.isdir(path):
            pattern = os.path.join(path, "**", f"*{suffix}")
            found.update(glob.glob(pattern, recursive=True))
        else:
            assert os.path.isfile(path), f"No file at {path}"
            found.add(path)
    return sorted(found)


def summary_metrics(summary):
    """{metric: value} of a score summary (tasks/eval_suite.aggregate_scores), in percent."""
    metrics = {"final_score": 100 * summary["final_score"]}
    for family, accuracy in summary["families"].items():
        metrics[f"family/{family}"] = 100 * accuracy
    for subset, scores in summary["subsets"].items():
        metrics[f"subset/{subset}"] = 100 * scores["accuracy"]
    return metrics


def run_metrics(record):
    """{metric: value} of one run: its scores and C_total as a share of the budget, in percent."""
    metrics = summary_metrics(record["summary"])
    metrics["c_total_share"] = 100 * record["budget"]["fraction_of_budget"]
    return metrics


def seed_label(record):
    """Seeds of a run: '42' when pretraining and SFT share it, else '42/1' (pretraining/SFT)."""
    seeds = record["seeds"]
    known = [str(seeds[k]) for k in ("pretrain", "sft") if seeds.get(k) is not None]
    return "/".join(dict.fromkeys(known)) or "?"


def mean_and_std(metrics_of_runs):
    """{metric: (mean, std or None, n)} over the {metric: value} of several runs."""
    values = {}
    for metrics in metrics_of_runs:
        for metric, value in metrics.items():
            values.setdefault(metric, []).append(value)
    return {
        metric: (statistics.mean(v), statistics.stdev(v) if len(v) > 1 else None, len(v))
        for metric, v in values.items()
    }


def summarize_recipe(records):
    """{metric: (mean, std or None, n)} over the runs of one recipe."""
    return mean_and_std(run_metrics(record) for record in records)


def group_by_recipe(records):
    """{recipe: [records]}, recipes in alphabetical order."""
    groups = {}
    for record in records:
        groups.setdefault(record["recipe"], []).append(record)
    return dict(sorted(groups.items()))


def format_metrics(stats):
    """The lines of a recipe's metrics, one per metric: mean ± std (n)."""
    lines = []
    for metric, (mean, std, n) in stats.items():
        spread = f" ± {std:5.2f}" if std is not None else ""
        lines.append(f"  {metric:<32s} {mean:6.2f}{spread}  (n={n})")
    return lines


def format_table(groups):
    """The text table printed by main: one block per recipe."""
    lines = []
    for recipe, records in groups.items():
        seeds = ", ".join(sorted({seed_label(r) for r in records}))
        lines.append(f"recipe {recipe}: {len(records)} run(s), seeds {seeds}")
        lines.extend(format_metrics(summarize_recipe(records)))
    return "\n".join(lines)


def load_records(paths):
    """The run records at these paths, each with the key "path" added (where it was read)."""
    records = []
    for path in paths:
        with open(path, "r", encoding="utf-8") as f:
            record = json.load(f)
        record["path"] = path
        records.append(record)
    return records


def table_rows(groups):
    """Rows of the saved table: one per recipe (mean, std) and one per run (value)."""
    rows = []
    for recipe, records in groups.items():
        row = {"row": "recipe", "recipe": recipe, "record": "", "n": len(records)}
        row["seeds"] = " ".join(sorted({seed_label(r) for r in records}))
        for metric, (mean, std, _) in summarize_recipe(records).items():
            row[metric] = mean
            row[f"{metric}_std"] = std
        rows.append(row)
        for record in records:
            row = {"row": "run", "recipe": recipe, "record": record["path"], "n": 1}
            row["seeds"] = seed_label(record)
            row.update(run_metrics(record))
            rows.append(row)
    return rows


def save_table(rows, output):
    """Write the rows as csv (one column per metric) or json (a list of rows)."""
    os.makedirs(os.path.dirname(os.path.abspath(output)), exist_ok=True)
    if output.endswith(".json"):
        with open(output, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)
        return
    assert output.endswith(".csv"), f"--output must end in .csv or .json, got {output}"
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with open(output, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    """Read the run records, print the table per recipe, and save it if asked."""
    parser = argparse.ArgumentParser(description="Mean ± std of run records per recipe")
    parser.add_argument("paths", nargs="+", help="run records, or directories to search for them")
    parser.add_argument("--output", default=None, help="save the table here (.csv or .json)")
    args = parser.parse_args(argv)

    paths = find_files(args.paths, RECORD_SUFFIX)
    assert paths, f"No run record (*{RECORD_SUFFIX}) found in {args.paths}"
    groups = group_by_recipe(load_records(paths))
    print(format_table(groups))
    if args.output:
        save_table(table_rows(groups), args.output)
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
