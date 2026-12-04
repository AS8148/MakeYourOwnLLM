"""Behaviour of scripts/build_dev_suite.py on tiny hand-written dev sources in a temporary dir."""

import json
import os

import pytest

from nanochat.datapipe import source_root
from scripts import build_dev_suite
from tasks.eval_suite import load_suite, render_python_math_question, score_item


def gsm8k_conversation(question, steps, answer):
    """A conversation in the format of tasks/gsm8k.py: one calculator call per step."""
    parts = []
    for expression, result in steps:
        parts += [
            {"type": "text", "text": "We compute "},
            {"type": "python", "text": expression},
            {"type": "python_output", "text": result},
            {"type": "text", "text": ".\n"},
        ]
    parts.append({"type": "text", "text": f"#### {answer}"})
    return {
        "messages": [{"role": "user", "content": question}, {"role": "assistant", "content": parts}]
    }


def tinygsm_conversation(question, program):
    """A conversation in the format of tasks/tinygsm.py."""
    return {
        "messages": [
            {"role": "user", "content": render_python_math_question(question)},
            {"role": "assistant", "content": f"```python\n{program}\n```"},
        ]
    }


MATH_SHORT = gsm8k_conversation(
    "Tom walks 2 km a day for 5 days. How far does he walk?", [("2*5", "10")], 10
)
MATH_LONG = gsm8k_conversation(
    "Ann buys 3 bags of 4 apples, eats 2 and gives away 5. How many are left?",
    [("3*4", "12"), ("12-2", "10"), ("10-5", "5")],
    5,
)
CODE_RUNS = tinygsm_conversation(
    "Mia buys 4 pens at $1.5 each. How much does she pay?",
    "def solution():\n    pens = 4\n    price = 1.5\n    return pens * price",
)
CODE_RAISES = tinygsm_conversation(
    "Leo shares 12 cups among 0 boxes. How many per box?",
    "def solution():\n    boxes = 0\n    return 12 / boxes",
)


def write_source(name, train, val):
    """Write a built SFT source: train.jsonl, val.jsonl and a minimal manifest."""
    directory = source_root(name, "sft")
    os.makedirs(directory, exist_ok=True)
    for split, conversations in (("train", train), ("val", val)):
        with open(os.path.join(directory, f"{split}.jsonl"), "w", encoding="utf-8") as f:
            for conversation in conversations:
                f.write(json.dumps(conversation) + "\n")
    with open(os.path.join(directory, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"name": name, "kind": "sft", "fingerprint": "hand-written"}, f)


@pytest.fixture
def dev_suite(tmp_path, monkeypatch):
    """The dev suite built from two math and two code problems, as (items by subset, out dir)."""
    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path / "base"))
    write_source("gsm8k_dev", [MATH_SHORT], [MATH_LONG])
    write_source("tinygsm_dev", [CODE_RUNS], [CODE_RAISES])
    out = tmp_path / "dev_suite"
    build_dev_suite.main(["--out", str(out), "--num-workers", "2"])
    items = {}
    for item in load_suite(str(out)):
        items.setdefault(item["subset"], []).append(item)
    return items, out


def test_dev_suite_loads_with_the_course_loader_and_splits_math_by_length(dev_suite):
    items, _ = dev_suite
    assert {subset: len(group) for subset, group in items.items()} == {
        "gsm8k_dev_short": 1,
        "gsm8k_dev_long": 1,
        "python_math_dev": 1,
    }


def test_dev_suite_scores_math_answers_against_the_final_number(dev_suite):
    item = dev_suite[0]["gsm8k_dev_short"][0]
    assert item["question"] == MATH_SHORT["messages"][0]["content"]
    assert score_item(item, "He walks 2*5 = 10 km.\n#### 10")[0]
    assert not score_item(item, "He walks 2+5 = 7 km.\n#### 7")[0]


def test_dev_suite_scores_code_against_the_reference_value(dev_suite):
    item = dev_suite[0]["python_math_dev"][0]
    assert score_item(item, "```python\ndef solution():\n    return 6.0\n```")[0]
    assert not score_item(item, "```python\ndef solution():\n    return 5.5\n```")[0]


def test_dev_suite_drops_problem_whose_reference_program_raises(dev_suite):
    codes = dev_suite[0]["python_math_dev"]
    assert [item["prompt"] for item in codes] == [
        "Mia buys 4 pens at $1.5 each. How much does she pay?"
    ]


def test_dev_suite_is_identical_when_built_twice(dev_suite, tmp_path):
    _, out = dev_suite
    again = tmp_path / "again"
    build_dev_suite.main(["--out", str(again), "--num-workers", "1"])
    for name in ("math_dev.jsonl", "code_dev.jsonl"):
        assert (out / name).read_text() == (again / name).read_text()


def test_dev_suite_refuses_a_source_that_is_not_built(tmp_path, monkeypatch):
    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path / "empty"))
    with pytest.raises(AssertionError, match="not built"):
        build_dev_suite.main(["--out", str(tmp_path / "out")])
