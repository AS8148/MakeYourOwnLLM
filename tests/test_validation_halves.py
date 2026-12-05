"""Behaviour of scripts/score_validation_halves.py on a tiny hand-written suite and outputs."""

import hashlib
import json
import math
import random

import pytest

from scripts import score_validation_halves as halves_script
from tasks.eval_suite import aggregate_scores

# Written into every problem and answer text: none of it may reach the printed or saved tables.
TEXT_MARKER = "TEXT_THAT_MUST_NOT_LEAK"

# Subset sizes chosen odd and even, so that the halves of some subsets differ by one problem.
SUBSET_SIZES = {
    ("math", "arithmetic"): 5,
    ("math", "gsm8k_easy"): 2,
    ("code", "python_math"): 3,
    ("code", "mbpp_easy"): 4,
}


def suite_items():
    """The items of the made-up suite: id, family, subset and a question."""
    return [
        {"id": f"{subset}/{i}", "family": family, "subset": subset, "question": TEXT_MARKER}
        for (family, subset), size in SUBSET_SIZES.items()
        for i in range(size)
    ]


def write_suite(directory):
    """The made-up suite in the on-disk format of tasks/eval_suite.load_suite."""
    directory.mkdir(parents=True)
    for family in ("math", "code"):
        with open(directory / f"{family}_val.jsonl", "w", encoding="utf-8") as f:
            for item in suite_items():
                if item["family"] == family:
                    f.write(json.dumps(item) + "\n")
    return directory


def run_answers(correct_ids):
    """One answer per problem of the suite, in the format of scripts.evaluate --save-outputs."""
    return [
        {
            "id": item["id"],
            "family": item["family"],
            "subset": item["subset"],
            "correct": item["id"] in correct_ids,
            "over_allowance": False,
            "extracted": TEXT_MARKER,
            "output": TEXT_MARKER,
        }
        for item in suite_items()
    ]


def write_run(directory, answers, recipe, seed):
    """An outputs file with a run record next to it."""
    directory.mkdir(parents=True)
    with open(directory / "outputs.jsonl", "w", encoding="utf-8") as f:
        for line in answers:
            f.write(json.dumps(line) + "\n")
    record = {"recipe": recipe, "seeds": {"pretrain": seed, "sft": seed}}
    (directory / "run_record.json").write_text(json.dumps(record))


def recipe_rows(output):
    """{recipe: row} of the recipe rows of a saved json table."""
    with open(output, encoding="utf-8") as f:
        return {row["recipe"]: row for row in json.load(f) if row["row"] == "recipe"}


def test_halves_are_disjoint_cover_every_id_and_are_balanced_per_subset():
    halves = halves_script.validation_halves(suite_items())
    assert set(halves) == {item["id"] for item in suite_items()}
    assert set(halves.values()) == {"selection", "held_out"}
    for (_, subset), size in SUBSET_SIZES.items():
        chosen = [halves[f"{subset}/{i}"] for i in range(size)]
        assert chosen.count("selection") == math.ceil(size / 2)
        assert chosen.count("held_out") == size // 2


def test_halves_do_not_depend_on_the_order_of_the_suite():
    items = suite_items()
    shuffled = list(items)
    random.Random(0).shuffle(shuffled)
    assert halves_script.validation_halves(shuffled) == halves_script.validation_halves(items)


def test_selection_holds_the_first_ids_in_order_of_their_sha1_digest():
    items = [item for item in suite_items() if item["subset"] == "arithmetic"]
    ordered = sorted(
        (item["id"] for item in items), key=lambda i: hashlib.sha1(i.encode()).hexdigest()
    )
    halves = halves_script.validation_halves(items)
    assert [halves[i] for i in ordered] == ["selection"] * 3 + ["held_out"] * 2


def test_half_all_gives_the_score_of_the_whole_run(tmp_path):
    # arithmetic 3/5 and gsm8k_easy 1/2: math 55%; python_math 3/3 and mbpp_easy 1/4: code 62.5%
    correct = {"arithmetic/0", "arithmetic/1", "arithmetic/2", "gsm8k_easy/0"}
    correct |= {"python_math/0", "python_math/1", "python_math/2", "mbpp_easy/0"}
    answers = run_answers(correct)
    write_run(tmp_path / "runs" / "mix-s1", answers, recipe="mix", seed=1)
    output = tmp_path / "table.json"
    halves_script.main(
        [str(tmp_path / "runs"), "--suite", str(write_suite(tmp_path / "suite")), "--half", "all"]
        + ["--output", str(output)]
    )
    row = recipe_rows(output)["mix"]
    assert row["final_score"] == pytest.approx(58.75)
    assert row["final_score"] == pytest.approx(100 * aggregate_scores(answers)["final_score"])
    assert row["subset/math/arithmetic"] == pytest.approx(60.0)
    assert row["family/code"] == pytest.approx(62.5)


def test_each_half_is_scored_on_its_own_problems():
    halves = halves_script.validation_halves(suite_items())
    answers = run_answers({i for i, half in halves.items() if half == "selection"})
    assert halves_script.half_metrics(answers, halves, "selection")["final_score"] == 100.0
    assert halves_script.half_metrics(answers, halves, "held_out")["final_score"] == 0.0


def test_mean_and_sample_std_over_two_runs(tmp_path, capsys):
    every_id = {item["id"] for item in suite_items()}
    math_ids = {item["id"] for item in suite_items() if item["family"] == "math"}
    write_run(tmp_path / "runs" / "mix-s1", run_answers(every_id), recipe="mix", seed=1)
    write_run(tmp_path / "runs" / "mix-s2", run_answers(math_ids), recipe="mix", seed=2)
    output = tmp_path / "table.json"
    halves_script.main(
        [str(tmp_path / "runs"), "--suite", str(write_suite(tmp_path / "suite"))]
        + ["--output", str(output)]
    )
    row = recipe_rows(output)["mix"]
    # final scores 100 and 50 on the selection half: mean 75, sample std sqrt(2 × 25² / 1)
    assert row["half"] == "selection"
    assert row["final_score"] == pytest.approx(75.0)
    assert row["final_score_std"] == pytest.approx(math.sqrt(1250.0))
    assert row["family/math"] == pytest.approx(100.0)
    assert row["family/math_std"] == pytest.approx(0.0)
    out = capsys.readouterr().out
    assert "half selection: 8 problems" in out
    assert "recipe mix: 2 run(s): 1, 2" in out


def test_no_problem_or_answer_text_is_printed_or_saved(tmp_path, capsys):
    write_run(tmp_path / "runs" / "mix-s1", run_answers({"arithmetic/0"}), recipe="mix", seed=1)
    suite = write_suite(tmp_path / "suite")
    for output in (tmp_path / "table.csv", tmp_path / "table.json"):
        halves_script.main([str(tmp_path / "runs"), "--suite", str(suite), "--output", str(output)])
        assert TEXT_MARKER not in output.read_text()
    assert TEXT_MARKER not in capsys.readouterr().out
