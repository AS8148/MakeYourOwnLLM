"""
Count how evaluated model answers fail across math and code subsets.
Every answer falls into exactly one category, so per-subset counts sum to subset size.

Examples:
    python -m scripts.count_error_types results/
    python -m scripts.count_error_types results/d12/d12_outputs.jsonl --suite data/val
    python -m scripts.count_error_types results/ --output results/error_types.csv
    python -m scripts.count_error_types results/ --output results/error_types.json

Inputs:
    *outputs.jsonl    written by `python -m scripts.evaluate --save-outputs ...`
    *texts.jsonl      optional sibling written by `python -m scripts.save_answer_texts`
    *run_record.json  optional sibling supplying recipe/seed metadata for grouping runs

Only aggregate counts and percentages are printed or saved (no problem texts or answers).
"""

from __future__ import annotations

import argparse
import ast
import csv
import glob
import json
import os
import re
import statistics

from nanochat.engine import use_calculator
from tasks.eval_suite import (
    NUMBER_RE,
    extract_math_answer,
    extract_program,
    load_suite,
    math_answers_match,
)

OUTPUTS_SUFFIX = "outputs.jsonl"
TEXTS_SUFFIX = "texts.jsonl"
RECORD_SUFFIX = "run_record.json"

CODE_CATEGORIES = ("no_code", "syntax_error", "missing_function", "fails_tests")
MATH_CATEGORIES = ("no_number", "wrong_number")
MATH_TEXT_CATEGORIES = (
    "text_differs",
    "no_number",
    "code_block",
    "number_not_final",
    "no_calculator_call",
    "invalid_expression",
    "wrong_computation",
)

CALL_START, CALL_END = "<|python_start|>", "<|python_end|>"
CALL_RE = re.compile(re.escape(CALL_START) + "(.*?)" + re.escape(CALL_END), re.DOTALL)


# -----------------------------------------------------------------------------
# Pure-stdlib helpers (zero dependency on filters.common or external modules)


def parse_python(code: str) -> ast.Module | None:
    """Parse Python source with stdlib ast.parse, returning None on syntax/value/recursion error."""
    try:
        return ast.parse(code)
    except (SyntaxError, ValueError, TypeError, RecursionError):
        return None


def find_files(paths: list[str], suffix: str) -> list[str]:
    """Sorted paths of given files and all `*suffix` files below given directories."""
    found: set[str] = set()
    for path in paths:
        if os.path.isdir(path):
            pattern = os.path.join(path, "**", f"*{suffix}")
            found.update(glob.glob(pattern, recursive=True))
        else:
            if not os.path.isfile(path):
                raise FileNotFoundError(f"No file at {path}")
            found.add(path)
    return sorted(found)


def seed_label(record: dict) -> str:
    """Format seed label from a run record."""
    seeds = record.get("seeds") or {}
    known = [str(seeds[k]) for k in ("pretrain", "sft") if seeds.get(k) is not None]
    return "/".join(dict.fromkeys(known)) or "?"


def group_by_recipe(records: list[dict]) -> dict[str, list[dict]]:
    """Group runs by recipe name in sorted order."""
    groups: dict[str, list[dict]] = {}
    for rec in records:
        groups.setdefault(rec["recipe"], []).append(rec)
    return dict(sorted(groups.items()))


def save_table(rows: list[dict], path: str) -> None:
    """Save table rows as .csv or .json."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if path.endswith(".json"):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(rows, f, indent=2)
            f.write("\n")
    elif path.endswith(".csv"):
        fieldnames = list(rows[0].keys()) if rows else []
        with open(path, "w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    else:
        raise ValueError(f"Unsupported output format (expected .csv or .json): {path}")


# -----------------------------------------------------------------------------
# Single-answer error classification


def categories(family: str, with_texts: bool) -> tuple[str, ...]:
    """Categories for a problem family in exact checking order."""
    if family == "code":
        return ("over_allowance", "correct") + CODE_CATEGORIES
    return ("over_allowance", "correct") + (MATH_TEXT_CATEGORIES if with_texts else MATH_CATEGORIES)


def calculator_calls(text: str) -> list[str]:
    """Extract expressions evaluated by the engine's calculator tool."""
    return [inner.split(CALL_START)[-1] for inner in CALL_RE.findall(text)]


def has_code_block(text: str) -> bool:
    """True when extract_program finds a fenced code block inside text."""
    return extract_program(text) != text.strip("\n")


def reference_in_text(text: str, reference: str) -> bool:
    """True when a number in text outside calculator call expressions matches reference."""
    numbers = NUMBER_RE.findall(CALL_RE.sub(" ", text))
    return any(math_answers_match(number, reference) for number in numbers)


def math_text_type(text: str, item: dict, scored: str | None) -> str:
    """Classify a wrong math answer using its raw decoded generation text."""
    extracted = extract_math_answer(text)
    if extracted != scored:
        return "text_differs"
    if extracted is None:
        return "no_number"
    if has_code_block(text):
        return "code_block"
    if reference_in_text(text, item["answer"]):
        return "number_not_final"
    calls = calculator_calls(text)
    if not calls:
        return "no_calculator_call"
    if any(use_calculator(expression) is None for expression in calls):
        return "invalid_expression"
    return "wrong_computation"


def defines_function(tree: ast.Module, name: str) -> bool:
    """True when the AST defines `name` as a top-level function."""
    return any(
        isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name
        for node in tree.body
    )


def code_error_type(program: str, item: dict) -> str:
    """Classify a wrong code answer from its extracted program."""
    if not (program or "").strip():
        return "no_code"
    tree = parse_python(program)
    if tree is None:
        return "syntax_error"
    if not defines_function(tree, item["entry_point"]):
        return "missing_function"
    return "fails_tests"


def error_type(answer: dict, item: dict, text: str | None = None) -> str:
    """Classify one evaluated answer record."""
    if answer.get("over_allowance"):
        return "over_allowance"
    if answer.get("correct"):
        return "correct"
    if item["family"] == "code":
        return code_error_type(answer.get("extracted", ""), item)
    if text is None:
        return "no_number" if answer.get("extracted") is None else "wrong_number"
    return math_text_type(text, item, answer.get("extracted"))


# -----------------------------------------------------------------------------
# Per-run aggregation


def count_error_types(
    answers: list[dict],
    items_by_id: dict[str, dict],
    texts_by_id: dict[str, str] | None = None,
) -> dict[str, dict[str, int]]:
    """Return {"family/subset": {category: count}} for one evaluation run."""
    counts: dict[str, dict[str, int]] = {}
    for answer in answers:
        item = items_by_id.get(answer["id"])
        if item is None:
            raise KeyError(f"Problem {answer['id']} is not in the suite: check --suite")
        text = None
        if texts_by_id is not None and item["family"] == "math":
            if answer["id"] not in texts_by_id:
                raise KeyError(f"No text for {answer['id']} in texts file")
            text = texts_by_id[answer["id"]]
        subset = f"{item['family']}/{item['subset']}"
        names = categories(item["family"], texts_by_id is not None)
        counts.setdefault(subset, dict.fromkeys(names, 0))
        counts[subset][error_type(answer, item, text)] += 1
    return {subset: counts[subset] for subset in sorted(counts)}


def calculator_use(
    answers: list[dict],
    items_by_id: dict[str, dict],
    texts_by_id: dict[str, str],
) -> dict[str, dict[str, int]]:
    """Return {"math/subset": {"answers", "answers_with_call", "calculator_calls"}} for one run."""
    use: dict[str, dict[str, int]] = {}
    for answer in answers:
        item = items_by_id[answer["id"]]
        if item["family"] != "math":
            continue
        calls = len(calculator_calls(texts_by_id[answer["id"]]))
        totals = use.setdefault(
            f"math/{item['subset']}",
            {"answers": 0, "answers_with_call": 0, "calculator_calls": 0},
        )
        totals["answers"] += 1
        totals["answers_with_call"] += int(calls > 0)
        totals["calculator_calls"] += calls
    return {subset: use[subset] for subset in sorted(use)}


def read_json_lines(path: str) -> list[dict]:
    """Read non-blank lines from a UTF-8 JSONL file into a list of parsed dicts."""
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def file_next_to(outputs_path: str, suffix: str) -> str | None:
    """Locate the matching prefix sibling or unique `*suffix` file next to outputs_path, or None."""
    if outputs_path.endswith(OUTPUTS_SUFFIX):
        prefix_match = outputs_path[: -len(OUTPUTS_SUFFIX)] + suffix
        if os.path.isfile(prefix_match):
            return prefix_match
    directory = os.path.dirname(outputs_path) or "."
    names = sorted(name for name in os.listdir(directory) if name.endswith(suffix))
    if len(names) > 1:
        raise ValueError(f"{directory} holds several *{suffix} files {names}: one run per directory")
    return os.path.join(directory, names[0]) if names else None


def run_identity(outputs_path: str) -> tuple[str, str]:
    """Return (recipe, run_label) from a sibling run_record.json if present, else from path."""
    record_path = file_next_to(outputs_path, RECORD_SUFFIX)
    if record_path is None:
        name = os.path.normpath(outputs_path)
        if name.endswith(OUTPUTS_SUFFIX):
            name = name[: -len(OUTPUTS_SUFFIX)].rstrip("_-./") or name
        return name, name
    with open(record_path, "r", encoding="utf-8") as f:
        record = json.load(f)
    return record["recipe"], seed_label(record)


def load_run(path: str, items_by_id: dict[str, dict]) -> dict:
    """Load one evaluated run, its optional sibling texts.jsonl, error counts, and calculator stats."""
    recipe, label = run_identity(path)
    answers = read_json_lines(path)
    texts_path = file_next_to(path, TEXTS_SUFFIX)
    texts_by_id = None
    if texts_path is not None:
        texts_by_id = {line["id"]: line["text"] for line in read_json_lines(texts_path)}
    run = {"recipe": recipe, "run": label, "outputs": path, "calls": None}
    run["counts"] = count_error_types(answers, items_by_id, texts_by_id)
    if texts_by_id is not None:
        run["calls"] = calculator_use(answers, items_by_id, texts_by_id)
    return run


# -----------------------------------------------------------------------------
# Formatting & Table Export


def subset_shares(runs: list[dict], subset: str) -> list[tuple[str, float, float | None, float]]:
    """Aggregate per-category percentage mean, std, and mean count across `runs` for `subset`."""
    held = [run["counts"][subset] for run in runs if subset in run["counts"]]
    rows = []
    for category in held[0]:
        percents = [100.0 * counts[category] / sum(counts.values()) for counts in held]
        std = statistics.stdev(percents) if len(percents) > 1 else None
        mean_count = statistics.mean(counts[category] for counts in held)
        rows.append((category, statistics.mean(percents), std, mean_count))
    return rows


def calculator_line(runs: list[dict], subset: str) -> str:
    """Format the summary line of calculator-call rates across `runs` for a math `subset`."""
    use = [run["calls"][subset] for run in runs if subset in run["calls"]]
    with_call = [100.0 * u["answers_with_call"] / u["answers"] for u in use]
    per_answer = statistics.mean(u["calculator_calls"] / u["answers"] for u in use)
    std = f" ± {statistics.stdev(with_call):5.2f}" if len(use) > 1 else ""
    return (
        f"    calculator: {statistics.mean(with_call):6.2f}%{std} of the answers make a call, "
        f"{per_answer:.2f} calls per answer"
    )


def format_recipe(runs: list[dict]) -> list[str]:
    """Format human-readable error-type and calculator summary lines for one recipe's runs."""
    lines = []
    if runs[0]["calls"] is None:
        lines.append(f"  math without texts (no *{TEXTS_SUFFIX}): no_number and wrong_number only")
    for subset in sorted({subset for run in runs for subset in run["counts"]}):
        sizes = [sum(run["counts"][subset].values()) for run in runs if subset in run["counts"]]
        lines.append(f"  {subset}: {len(sizes)} run(s), {statistics.mean(sizes):g} answers each")
        for category, percent, std, mean_count in subset_shares(runs, subset):
            spread = f" ± {std:5.2f}" if std is not None else " " * 8
            lines.append(f"    {category:<18s} {percent:6.2f}%{spread}  ({mean_count:g} answers)")
        if runs[0]["calls"] is not None and subset.startswith("math/"):
            lines.append(calculator_line(runs, subset))
    return lines


def format_table(groups: dict[str, list[dict]]) -> str:
    """Render the full multi-recipe error-type summary table as a single string."""
    lines = []
    for recipe, runs in groups.items():
        labels = ", ".join(sorted({run["run"] for run in runs}))
        lines.append(f"recipe {recipe}: {len(runs)} run(s): {labels}")
        lines.extend(format_recipe(runs))
    return "\n".join(lines)


def table_row(run: dict, kind: str, subset: str, category: str, count: int, size: int) -> dict:
    """Build one flat export row dict for CSV/JSON error-type or calculator-use tables."""
    return {
        "kind": kind,
        "recipe": run["recipe"],
        "run": run["run"],
        "outputs": run["outputs"],
        "subset": subset,
        "category": category,
        "count": count,
        "size": size,
        "percent": 100.0 * count / size if size > 0 else 0.0,
    }


def run_rows(run: dict) -> list[dict]:
    """Flatten one run's error-type counts and optional calculator usage into table rows."""
    rows = []
    for subset, counts in run["counts"].items():
        size = sum(counts.values())
        for category, count in counts.items():
            rows.append(table_row(run, "error_type", subset, category, count, size))
    for subset, use in (run["calls"] or {}).items():
        for category in ("answers_with_call", "calculator_calls"):
            rows.append(table_row(run, "calculator_use", subset, category, use[category], use["answers"]))
    return rows


def table_rows(groups: dict[str, list[dict]]) -> list[dict]:
    """Flatten all grouped recipe runs into a list of exportable table rows."""
    rows = []
    for runs in groups.values():
        for run in runs:
            rows.extend(run_rows(run))
    return rows


def main(argv: list[str] | None = None) -> None:
    """Parse CLI arguments, summarize evaluation error types by recipe, and optionally export rows."""
    parser = argparse.ArgumentParser(description="Count error types of evaluated answers per subset")
    parser.add_argument(
        "paths", nargs="+", help=f"outputs files, or directories to search for *{OUTPUTS_SUFFIX}"
    )
    parser.add_argument("--suite", default="data/val", help="evaluation suite the outputs were scored on")
    parser.add_argument("--output", default=None, help="save table as .csv or .json")
    args = parser.parse_args(argv)

    paths = find_files(args.paths, OUTPUTS_SUFFIX)
    if not paths:
        raise FileNotFoundError(f"No outputs file (*{OUTPUTS_SUFFIX}) found in {args.paths}")
    items_by_id = {item["id"]: item for item in load_suite(args.suite)}
    groups = group_by_recipe([load_run(path, items_by_id) for path in paths])
    for recipe, runs in groups.items():
        with_texts = {run["calls"] is not None for run in runs}
        if len(with_texts) != 1:
            raise ValueError(f"Recipe {recipe}: provide *{TEXTS_SUFFIX} for all its runs or none")
    print(format_table(groups))
    if args.output:
        save_table(table_rows(groups), args.output)
        print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
