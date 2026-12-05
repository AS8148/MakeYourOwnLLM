"""Behaviour of scripts/count_error_types.py on a tiny hand-written suite and outputs files."""

import csv
import json
import math

import pytest

from scripts import count_error_types
from scripts.summarize_runs import find_files, group_by_recipe
from tasks.eval_suite import load_suite

# Written into every problem and answer text: none of it may reach the printed or saved tables.
TEXT_MARKER = "TEXT_THAT_MUST_NOT_LEAK"

MATH_ITEMS = [
    {"id": f"arithmetic/{i}", "subset": "arithmetic", "answer": "12"} for i in range(4)
] + [{"id": "gsm8k_easy/0", "subset": "gsm8k_easy", "answer": "7"}]
CODE_ITEMS = [
    {"id": f"mbpp_easy/{i}", "subset": "mbpp_easy", "entry_point": "add_numbers"} for i in range(6)
] + [{"id": "python_math/0", "subset": "python_math", "entry_point": "solution"}]

# (problem id, correct, extracted, over_allowance, expected category): one answer per category
CASES = [
    ("arithmetic/0", True, "12", False, "correct"),
    ("arithmetic/1", False, "12", True, "over_allowance"),
    ("arithmetic/2", False, None, False, "no_number"),
    ("arithmetic/3", False, "13", False, "wrong_number"),
    ("gsm8k_easy/0", True, "7", False, "correct"),
    ("mbpp_easy/0", True, "def add_numbers(a, b):\n    return a + b", False, "correct"),
    ("mbpp_easy/1", False, "\n  \n", False, "no_code"),
    ("mbpp_easy/2", False, "def add_numbers(a, b) return a + b", False, "syntax_error"),
    ("mbpp_easy/3", False, "def add(a, b):\n    return a + b", False, "missing_function"),
    ("mbpp_easy/4", False, "def add_numbers(a, b):\n    return a - b", False, "fails_tests"),
    ("mbpp_easy/5", False, "def add_numbers(a, b):\n    return a + b", True, "over_allowance"),
    (
        "python_math/0",
        False,
        "def helper():\n    def solution():\n        return 1",
        False,
        "missing_function",
    ),
]


def write_suite(directory):
    """A suite in the on-disk format of tasks/eval_suite.load_suite: one jsonl file per family."""
    directory.mkdir(parents=True)
    for family, items in (("math", MATH_ITEMS), ("code", CODE_ITEMS)):
        with open(directory / f"{family}_val.jsonl", "w", encoding="utf-8") as f:
            for item in items:
                full = {"family": family, "question": f"{TEXT_MARKER} {item['id']}", **item}
                if family == "code":
                    full.update(
                        prompt=TEXT_MARKER, visible_tests=[], test="assert False", imports=""
                    )
                f.write(json.dumps(full) + "\n")
    return directory


def answer(problem_id, correct, extracted, over_allowance):
    """One line of scripts.evaluate --save-outputs, its output in the official solver's form."""
    family = "math" if problem_id.split("/")[0] in ("arithmetic", "gsm8k_easy") else "code"
    if family == "math":
        output = f"{TEXT_MARKER} no number" if extracted is None else f"#### {extracted}"
    else:
        extracted = f"# {TEXT_MARKER}\n{extracted}" if extracted.strip() else extracted
        output = extracted
    return {
        "id": problem_id,
        "family": family,
        "subset": problem_id.split("/")[0],
        "correct": correct,
        "tokens": 100,
        "over_allowance": over_allowance,
        "flops": 1e9,
        "extracted": extracted,
        "output": output,
    }


def write_run(directory, answers, recipe=None, seed=None):
    """An outputs file, with a run record next to it when a recipe is given."""
    directory.mkdir(parents=True)
    with open(directory / "run_outputs.jsonl", "w", encoding="utf-8") as f:
        for line in answers:
            f.write(json.dumps(line) + "\n")
    if recipe is not None:
        record = {"recipe": recipe, "seeds": {"pretrain": seed, "sft": seed}}
        (directory / "run_run_record.json").write_text(json.dumps(record))


@pytest.fixture
def suite(tmp_path):
    return write_suite(tmp_path / "suite")


def items_by_id(suite_dir):
    """The suite as count_error_types.main reads it."""
    return {item["id"]: item for item in load_suite(str(suite_dir))}


def shares_by_category(runs, subset):
    """{category: (mean percent, std, mean count)} of count_error_types.subset_shares."""
    return {row[0]: row[1:] for row in count_error_types.subset_shares(runs, subset)}


@pytest.mark.parametrize("problem_id, correct, extracted, over, expected", CASES)
def test_each_answer_lands_in_its_category(suite, problem_id, correct, extracted, over, expected):
    item = items_by_id(suite)[problem_id]
    assert count_error_types.error_type(answer(problem_id, correct, extracted, over), item) == (
        expected
    )


def test_counts_of_a_subset_sum_to_its_size(suite):
    counts = count_error_types.count_error_types(
        [answer(*case[:4]) for case in CASES], items_by_id(suite)
    )
    assert counts["math/arithmetic"] == {
        "over_allowance": 1,
        "correct": 1,
        "no_number": 1,
        "wrong_number": 1,
    }
    assert counts["code/mbpp_easy"] == {
        "over_allowance": 1,
        "correct": 1,
        "no_code": 1,
        "syntax_error": 1,
        "missing_function": 1,
        "fails_tests": 1,
    }
    sizes = {subset: sum(c.values()) for subset, c in counts.items()}
    assert sizes == {
        "code/mbpp_easy": 6,
        "code/python_math": 1,
        "math/arithmetic": 4,
        "math/gsm8k_easy": 1,
    }


def test_runs_of_a_recipe_are_averaged_and_recipes_kept_apart(tmp_path, suite, capsys):
    right, wrong = (
        answer("arithmetic/0", True, "12", False),
        answer("arithmetic/0", False, "3", False),
    )
    write_run(tmp_path / "runs" / "mix-s1", [right], recipe="mix", seed=1)
    write_run(tmp_path / "runs" / "mix-s2", [wrong], recipe="mix", seed=2)
    write_run(tmp_path / "runs" / "other-s1", [right], recipe="other", seed=1)
    output = tmp_path / "table.json"
    count_error_types.main([str(tmp_path / "runs"), "--suite", str(suite), "--output", str(output)])
    groups = group_by_recipe(
        count_error_types.load_runs(
            find_files([str(tmp_path / "runs")], count_error_types.OUTPUTS_SUFFIX),
            items_by_id(suite),
        )
    )
    assert list(groups) == ["mix", "other"]
    mix = shares_by_category(groups["mix"], "math/arithmetic")
    mean, std, mean_count = mix["correct"]
    assert mean == pytest.approx(50.0)
    assert std == pytest.approx(math.sqrt(5000.0))  # sample std of 100 and 0
    assert mean_count == pytest.approx(0.5)
    assert mix["wrong_number"][0] == pytest.approx(50.0)
    assert shares_by_category(groups["other"], "math/arithmetic")["correct"] == (100.0, None, 1)
    out = capsys.readouterr().out
    assert "recipe mix: 2 run(s): 1, 2" in out
    assert "recipe other: 1 run(s): 1" in out


def test_saved_table_has_one_row_per_run_subset_and_category(tmp_path, suite):
    write_run(tmp_path / "run", [answer(*case[:4]) for case in CASES[:4]], recipe="mix", seed=3)
    output = tmp_path / "table.csv"
    count_error_types.main([str(tmp_path / "run"), "--suite", str(suite), "--output", str(output)])
    with open(output, newline="") as f:
        rows = list(csv.DictReader(f))
    assert [(r["recipe"], r["run"], r["subset"], r["category"], r["count"]) for r in rows] == [
        ("mix", "3", "math/arithmetic", "over_allowance", "1"),
        ("mix", "3", "math/arithmetic", "correct", "1"),
        ("mix", "3", "math/arithmetic", "no_number", "1"),
        ("mix", "3", "math/arithmetic", "wrong_number", "1"),
    ]
    assert {float(r["percent"]) for r in rows} == {25.0}
    assert {r["size"] for r in rows} == {"4"}


def test_a_file_without_run_record_is_named_after_its_path(tmp_path, suite, capsys):
    write_run(tmp_path / "toy", [answer(*CASES[0][:4])])
    count_error_types.main([str(tmp_path / "toy"), "--suite", str(suite)])
    assert f"recipe {tmp_path / 'toy' / 'run'}: 1 run(s)" in capsys.readouterr().out


def test_no_problem_or_answer_text_is_printed_or_saved(tmp_path, suite, capsys):
    write_run(tmp_path / "run", [answer(*case[:4]) for case in CASES], recipe="mix", seed=1)
    for output in (tmp_path / "table.csv", tmp_path / "table.json"):
        count_error_types.main(
            [str(tmp_path / "run"), "--suite", str(suite), "--output", str(output)]
        )
        assert TEXT_MARKER not in output.read_text()
    printed = capsys.readouterr().out
    assert "code/mbpp_easy" in printed
    assert TEXT_MARKER not in printed
