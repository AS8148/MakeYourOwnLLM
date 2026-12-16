"""Behaviour of scripts/count_error_types.py and scripts/save_answer_texts.py on a tiny
hand-written suite and outputs files."""

import csv
import json
import math
import warnings

import pytest

from scripts import count_error_types, save_answer_texts
from scripts.count_error_types import find_files, group_by_recipe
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


def write_run(directory, answers, recipe=None, seed=None, texts=None):
    """An outputs file, with a run record next to it when a recipe is given, and a texts file
    ({id: text}) when texts are given."""
    directory.mkdir(parents=True)
    with open(directory / "run_outputs.jsonl", "w", encoding="utf-8") as f:
        for line in answers:
            f.write(json.dumps(line) + "\n")
    if recipe is not None:
        record = {"recipe": recipe, "seeds": {"pretrain": seed, "sft": seed}}
        (directory / "run_run_record.json").write_text(json.dumps(record))
    if texts is not None:
        with open(directory / "run_texts.jsonl", "w", encoding="utf-8") as f:
            for problem_id, text in texts.items():
                f.write(json.dumps({"id": problem_id, "text": text}) + "\n")


@pytest.fixture
def suite(tmp_path):
    """The directory of the hand-written suite of MATH_ITEMS and CODE_ITEMS, in tmp_path."""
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
    paths = find_files([str(tmp_path / "runs")], count_error_types.OUTPUTS_SUFFIX)
    groups = group_by_recipe([count_error_types.load_run(p, items_by_id(suite)) for p in paths])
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
    answers = [answer(*case[:4]) for case in CASES]
    texts = {line["id"]: f"{TEXT_MARKER} {line['output']}" for line in answers}
    texts["arithmetic/2"] = f"{TEXT_MARKER} no number"
    write_run(tmp_path / "run", answers, recipe="mix", seed=1, texts=texts)
    for output in (tmp_path / "table.csv", tmp_path / "table.json"):
        count_error_types.main(
            [str(tmp_path / "run"), "--suite", str(suite), "--output", str(output)]
        )
        assert TEXT_MARKER not in output.read_text()
    printed = capsys.readouterr().out
    assert "code/mbpp_easy" in printed
    assert TEXT_MARKER not in printed


# -----------------------------------------------------------------------------
# Math categories read from the model's texts (scripts/save_answer_texts.py)

CALL, END = "<|python_start|>", "<|python_end|>"  # around a calculator call's expression
OUT, OUT_END = "<|output_start|>", "<|output_end|>"  # around the result the engine writes

# (text, extracted answer as scored, expected category); the reference answer is 12
TEXT_CASES = [
    ("3 times 4 is 9.\n#### 9", "7", "text_differs"),
    ("I cannot tell.", None, "no_number"),
    ("```python\nprint(3 + 4)\n```\n#### 7", "7", "code_block"),
    ("3 times 4 is 12, plus 1.\n#### 13", "13", "number_not_final"),
    ("3 times 4 is 13.\n#### 13", "13", "no_calculator_call"),
    (f"{CALL}3x4{END} so it is 13.\n#### 13", "13", "invalid_expression"),
    (f"{CALL}3*5{END}{OUT}15{OUT_END} and 15 - 2 = 13.\n#### 13", "13", "wrong_computation"),
    # 12 only as an operand of a call: not an answer written in the text
    (f"{CALL}12+1{END}{OUT}13{OUT_END}\n#### 13", "13", "wrong_computation"),
]


@pytest.mark.parametrize("text, scored, expected", TEXT_CASES)
def test_each_math_text_lands_in_its_category(suite, text, scored, expected):
    item = items_by_id(suite)["arithmetic/3"]
    wrong = answer("arithmetic/3", False, scored, False)
    assert count_error_types.error_type(wrong, item, text) == expected


def test_calculator_calls_are_read_as_the_engine_reads_them():
    text = f"a {CALL}2+2{END}{OUT}4{OUT_END} b {CALL}x{CALL}3*4{END}{OUT}12{OUT_END} c {CALL}5*5"
    # a new start resets the expression; a call never closed is never evaluated
    assert count_error_types.calculator_calls(text) == ["2+2", "3*4"]


def test_calculator_use_over_two_answers(tmp_path, suite, capsys):
    answers = [answer("arithmetic/0", True, "12", False), answer("arithmetic/3", False, "9", False)]
    texts = {
        "arithmetic/0": f"{CALL}3*2{END}{OUT}6{OUT_END} {CALL}6*2{END}{OUT}12{OUT_END}\n#### 12",
        "arithmetic/3": "3 times 3 is 9.\n#### 9",
    }
    write_run(tmp_path / "run", answers, recipe="mix", seed=1, texts=texts)
    output = tmp_path / "table.json"
    count_error_types.main([str(tmp_path / "run"), "--suite", str(suite), "--output", str(output)])
    assert "50.00% of the answers make a call, 1.00 calls per answer" in capsys.readouterr().out
    rows = [r for r in json.loads(output.read_text()) if r["kind"] == "calculator_use"]
    assert [(r["category"], r["count"], r["size"]) for r in rows] == [
        ("answers_with_call", 1, 2),
        ("calculator_calls", 2, 2),
    ]
    counts = {(r["category"], r["count"]) for r in json.loads(output.read_text())}
    assert ("correct", 1) in counts and ("no_calculator_call", 1) in counts


def test_without_texts_the_math_categories_are_the_two_of_the_answers(tmp_path, suite, capsys):
    write_run(tmp_path / "run", [answer(*case[:4]) for case in CASES[:4]], recipe="mix", seed=1)
    count_error_types.main([str(tmp_path / "run"), "--suite", str(suite)])
    printed = capsys.readouterr().out
    assert "math without texts" in printed
    assert "wrong_number" in printed and "no_calculator_call" not in printed
    assert "calculator:" not in printed


def test_a_program_with_an_invalid_escape_parses_under_warnings_as_errors(suite):
    item = items_by_id(suite)["mbpp_easy/4"]
    program = 'def add_numbers(a, b):\n    return "\\d" + a + b'
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        category = count_error_types.error_type(answer("mbpp_easy/4", False, program, False), item)
    assert category == "fails_tests"


# -----------------------------------------------------------------------------
# Texts saved by scripts/save_answer_texts.py


class EchoSolver:
    """A stand-in for the official solver: answers are built from the item ids."""

    def __init__(self, models, config):
        self.num_samples = config["num_samples"]

    def aggregate_math(self, texts):
        return f"#### {texts[0]}"

    def select_code(self, item, texts):
        return texts[0]

    def solve_batch(self, items):
        return [
            self.aggregate_math([f"text of {item['id']}"])
            if item["family"] == "math"
            else self.select_code(item, [f"code of {item['id']}"])
            for item in items
        ]


class CountingModel:
    """A stand-in for the metered model that counts its resets."""

    def __init__(self):
        self.resets = 0

    def reset(self):
        self.resets += 1


def test_saved_texts_follow_the_suite_order_one_reset_per_batch(tmp_path, suite):
    items = load_suite(str(suite))
    models = {"policy": CountingModel()}
    solver = save_answer_texts.recording_solver_class(EchoSolver)(models, {"num_samples": 1})
    texts = save_answer_texts.generate_texts(solver, models, items, batch_size=5)
    assert texts == [
        f"{'text' if item['family'] == 'math' else 'code'} of {item['id']}" for item in items
    ]
    assert models["policy"].resets == math.ceil(len(items) / 5)
    path = tmp_path / f"run_{count_error_types.TEXTS_SUFFIX}"
    save_answer_texts.write_texts(items, texts, str(path))
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    assert [(line["id"], line["text"]) for line in lines] == [
        (item["id"], text) for item, text in zip(items, texts)
    ]
