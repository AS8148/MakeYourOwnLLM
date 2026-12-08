"""
Helpers shared by several test modules, and the fixtures of the tests of
scripts/label_tinygsm_qwen.py and scripts/review_tinygsm_qwen.py.

Test modules import the shared helpers with `from conftest import ...`: pytest puts tests/ on the
import path to load this file, so the import works in a full run and for one file alone, also at
import time, where module constants are built. tinygsm_conversation is used by
test_build_dev_suite.py and by the fixtures below; write_sft_source_as_is by
test_build_dev_suite.py and test_dev_loss.py.

The fixtures give hand-written problems, tiny built sources in a temporary NANOCHAT_BASE_DIR, and
a judge written by hand in place of the model (no vLLM, no GPU).
"""

import json
import math
import os
from types import SimpleNamespace

import pytest

from nanochat.datapipe import source_root
from scripts.label_tinygsm_qwen import Generation
from scripts.prepare_data import sft_parts
from tasks.eval_suite import render_python_math_question

PROBLEM = "A baker bakes 4 trays of 7 muffins, then 3 more muffins. How many muffins does she bake?"
RIGHT_PROGRAM = """def solution():
    muffins = 4 * 7
    return muffins + 3"""


def tinygsm_conversation(problem, program):
    """A conversation in the format of tasks/tinygsm.py."""
    return {
        "messages": [
            {"role": "user", "content": render_python_math_question(problem)},
            {"role": "assistant", "content": f"```python\n{program}\n```"},
        ]
    }


def gsm8k_conversation():
    """A conversation in the format of tasks/gsm8k.py: "<<4*7=28>>" became a call and its output."""
    solution = [
        {"type": "text", "text": "She bakes 4 * 7 = "},
        {"type": "python", "text": "4*7"},
        {"type": "python_output", "text": "28"},
        {"type": "text", "text": "28 muffins in trays.\n"},
        {"type": "text", "text": "In all 28 + 3 = 31 muffins.\n#### 31"},
    ]
    return {
        "messages": [
            {"role": "user", "content": PROBLEM},
            {"role": "assistant", "content": solution},
        ]
    }


def pipeline_document(conversation):
    """The document that scripts/prepare_data.py passes to the filters of an SFT source."""
    _, to_document = sft_parts("tinygsm_train", {"registry": "tinygsm"})
    return to_document(conversation)


def write_source(name, train, val):
    """A built SFT source, written as nanochat/datapipe.py writes it."""
    directory = source_root(name, "sft")
    os.makedirs(directory, exist_ok=True)
    for split, conversations in (("train", train), ("val", val)):
        with open(os.path.join(directory, f"{split}.jsonl"), "w", encoding="utf-8") as f:
            for conversation in conversations:
                document = pipeline_document(conversation)
                f.write(json.dumps(document, ensure_ascii=False) + "\n")
    with open(os.path.join(directory, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"name": name, "kind": "sft", "fingerprint": "hand-written"}, f)


def write_sft_source_as_is(name, train, val):
    """A built SFT source whose lines are the given conversations as they are; minimal manifest."""
    directory = source_root(name, "sft")
    os.makedirs(directory, exist_ok=True)
    for split, conversations in (("train", train), ("val", val)):
        with open(os.path.join(directory, f"{split}.jsonl"), "w", encoding="utf-8") as f:
            for conversation in conversations:
                f.write(json.dumps(conversation) + "\n")
    with open(os.path.join(directory, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"name": name, "kind": "sft", "fingerprint": "hand-written"}, f)


class FakeJudge:
    """
    Says Yes to a number that the problem asks for, No to a program that fails or returns a
    negative count, and no verdict to a program that returns None, which the second call then
    judges No. With `first_calls_before_interruption`, it raises Interrupted, as a job stopped in
    the middle.
    """

    class Interrupted(Exception):
        """Stands for a job stopped in the middle of the labels."""

    def __init__(self, first_calls_before_interruption=None):
        self.first = []
        self.second = []
        self.calls_left = first_calls_before_interruption

    def first_calls(self, conversations):
        """One reply per conversation, 100 tokens read and 20 written."""
        if self.calls_left == 0:
            raise self.Interrupted
        if self.calls_left is not None:
            self.calls_left -= 1
        self.first.extend(conversations)
        return [Generation(self._reply(c[0]["content"]), [], 100, 20) for c in conversations]

    def second_calls(self, conversations):
        """The next tokens No (0.8) and Yes (0.2), 120 tokens read and 1 written."""
        self.second.extend(conversations)
        next_tokens = [(" No", math.log(0.8)), (" Yes", math.log(0.2))]
        return [Generation("", next_tokens, 120, 1) for _ in conversations]

    @staticmethod
    def _reply(question):
        """The text of a first reply: reasoning, the end of the reasoning, then the answer."""
        if "fails with" in question:
            return "It divides by zero.</think>**Verdict: No**"
        if "returns: -" in question:
            return "A count cannot be negative.</think>Verdict: No"
        if "returns: None" in question:
            return "It prints.</think>I cannot tell."
        return "It matches.</think>The answer is right.\nVerdict: Yes"


@pytest.fixture
def qwen_problems():
    """
    The hand-written problems: four of TinyGSM, two right (one in val.jsonl), one whose program
    divides by zero and one whose program prints its answer instead of returning it; one of GSM8K.
    """
    divides_by_zero = tinygsm_conversation(
        "Tom has 12 eggs and uses all of them. How many eggs per used egg box of 0 boxes?",
        "def solution():\n    eggs = 12\n    return eggs / (eggs - 12)",
    )
    prints = tinygsm_conversation(
        "Lena pays 3 € for 2 pens. How much does she pay for 4 pens?",
        "def solution():\n    print(3 / 2 * 4)",
    )
    in_val = tinygsm_conversation(
        "A class has 12 pupils and 5 more come. How many pupils are there?",
        "def solution():\n    return 12 + 5",
    )
    right = tinygsm_conversation(PROBLEM, RIGHT_PROGRAM)
    # One group of length and run (one operation, a number) with 13 problems and 4 "No"
    pens = [
        tinygsm_conversation(
            f"Mia has {n} pens and gives away 5 of them. How many pens does she have left?",
            f"def solution():\n    return {n} - 5",
        )
        for n in range(1, 13)
    ]
    return SimpleNamespace(
        problem=PROBLEM,
        right_program=RIGHT_PROGRAM,
        right=right,
        wrong=[divides_by_zero, prints],
        tinygsm_train=[right, divides_by_zero, prints],
        tinygsm_val=[in_val],
        pens=pens,
        gsm8k=gsm8k_conversation(),
        conversation=tinygsm_conversation,
        pipeline_document=pipeline_document,
    )


@pytest.fixture
def qwen_sources(tmp_path, monkeypatch, qwen_problems):
    """The built sources tinygsm_train and gsm8k_train; returns the output folder of the steps."""
    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path / "base"))
    write_source("tinygsm_train", qwen_problems.tinygsm_train, qwen_problems.tinygsm_val)
    write_source("gsm8k_train", [qwen_problems.gsm8k], [])
    return tmp_path / "base" / "tinygsm_qwen"


@pytest.fixture
def qwen_matched_sources(tmp_path, monkeypatch, qwen_problems):
    """As qwen_sources, with the 12 pens problems in tinygsm_train too."""
    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path / "base"))
    train = qwen_problems.tinygsm_train + qwen_problems.pens
    write_source("tinygsm_train", train, qwen_problems.tinygsm_val)
    write_source("gsm8k_train", [qwen_problems.gsm8k], [])
    return tmp_path / "base" / "tinygsm_qwen"


@pytest.fixture
def fake_judge():
    """The class of the judge written by hand."""
    return FakeJudge
