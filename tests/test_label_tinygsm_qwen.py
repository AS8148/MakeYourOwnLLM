"""
Behaviour of scripts/label_tinygsm_qwen.py on problems and replies written by hand: running the
programs, the questions, the verdicts, and the labels of tiny sources with a judge written by hand
(fixtures in tests/conftest.py).
"""

import json
import math

import pytest

from filters.tinygsm import assistant_program
from nanochat.datapipe import doc_key
from scripts import label_tinygsm_qwen
from scripts.label_tinygsm_qwen import (
    gsm8k_question,
    open_last_message,
    read_verdict,
    run_program,
    second_call_messages,
    split_reply,
    tinygsm_problem,
    tinygsm_question,
    verdict_from_next_tokens,
)

QUESTION_END = (
    "Is this the correct answer to the problem? Check the {noun} against the problem briefly.\n"
    'End your reply with exactly one line: "Verdict: Yes" or "Verdict: No".'
)


# -----------------------------------------------------------------------------
# Running the program


def test_problem_and_program_are_read_from_a_conversation(qwen_problems):
    assert tinygsm_problem(qwen_problems.right) == qwen_problems.problem
    outcome = run_program(assistant_program(qwen_problems.right))
    assert outcome.category == "number"
    assert outcome.line == "When run, the program returns: 31"


@pytest.mark.parametrize(
    "program, category, line",
    [
        (
            "def solution():\n    eggs = 12\n    return eggs / (eggs - 12)",
            "error",
            "When run, the program fails with: ZeroDivisionError",
        ),
        (
            "def solution():\n    print(31)",
            "not a number",
            "When run, the program returns: None",
        ),
        (
            "def solution():\n    return '31'",
            "not a number",
            "When run, the program returns: '31'",
        ),
        (
            "def solution():\n    return True",
            "not a number",
            "When run, the program returns: True",
        ),
        (
            "def solution():\n    return float('inf')",
            "not a number",
            "When run, the program returns: inf",
        ),
        (
            "def solution():\n    print('returns: 99', end='')\n    return 15.5",
            "number",
            "When run, the program returns: 15.5",
        ),
        (
            "def answer():\n    return 31",
            "error",
            "When run, the program fails with: NameError",
        ),
    ],
)
def test_run_program_reports_what_solution_does(program, category, line):
    outcome = run_program(program)
    assert outcome.category == category
    assert outcome.line == line


def test_run_program_stops_a_program_that_does_not_finish():
    program = "def solution():\n    total = 0\n    while True:\n        total += 1"
    outcome = run_program(program, timeout_seconds=0.5)
    assert outcome.category == "timeout"
    assert outcome.line == "When run, the program does not finish within 0.5 seconds"


# -----------------------------------------------------------------------------
# Questions


def test_tinygsm_question_shows_problem_program_and_run(qwen_problems):
    conversation = qwen_problems.right
    question = tinygsm_question(conversation, run_program(assistant_program(conversation)))
    assert question == (
        "Here is a grade-school math problem and a Python program written to solve it.\n\n"
        f"Problem:\n{qwen_problems.problem}\n\n"
        f"Program:\n{qwen_problems.right_program}\n\n"
        "When run, the program returns: 31\n\n" + QUESTION_END.format(noun="program")
    )


def test_gsm8k_question_shows_the_solution_with_its_calculations_and_answer(qwen_problems):
    assert gsm8k_question(qwen_problems.gsm8k) == (
        "Here is a grade-school math problem and a worked solution written to solve it.\n\n"
        f"Problem:\n{qwen_problems.problem}\n\n"
        "Solution:\n"
        "She bakes 4 * 7 = <<4*7=28>>28 muffins in trays.\n"
        "In all 28 + 3 = 31 muffins.\n"
        "#### 31\n\n"
        "The solution's final answer is: 31\n\n" + QUESTION_END.format(noun="solution")
    )


# -----------------------------------------------------------------------------
# Replies and verdicts


def test_split_reply_separates_reasoning_from_answer():
    assert split_reply("The program adds 3.\n</think>\n\nVerdict: Yes") == (
        "The program adds 3.",
        "Verdict: Yes",
    )
    assert split_reply("<think>Short.</think>Verdict: No") == ("Short.", "Verdict: No")
    assert split_reply("Cut by the token limit, still reasoning") == (
        "",
        "Cut by the token limit, still reasoning",
    )


@pytest.mark.parametrize(
    "answer, verdict",
    [
        ("It matches.\nVerdict: Yes", "Yes"),
        ("It does not.\nVerdict: No\n\n", "No"),
        ("**Verdict: No**", "No"),
        ("**Verdict:** yes.", "Yes"),
        ("VERDICT:NO", "No"),
        ("Verdict: Maybe", None),
        ("Verdict: Yes, the program is right", None),
        ("The verdict is yes", None),
        ("Verdict: Yes\nI am not sure.", None),
        ("", None),
    ],
)
def test_read_verdict_reads_only_the_last_line(answer, verdict):
    assert read_verdict(answer) == verdict


def test_second_call_continues_the_reply_with_the_verdict_prefix():
    messages = second_call_messages("Is 31 right?", "Some thoughts.", "It looks right.")
    assert messages == [
        {"role": "user", "content": "Is 31 right?"},
        {
            "role": "assistant",
            "reasoning_content": "Some thoughts.",
            "content": "It looks right.\nVerdict:",
        },
    ]


def test_second_call_leaves_the_last_message_open():
    end = 9  # the end-of-turn token; 10 stands for the newline after it
    rendered = [1, 2, end, 10, 3, 4, 5, end, 10]  # question closed, reply closed
    assert open_last_message(rendered, end) == [1, 2, end, 10, 3, 4, 5]
    with pytest.raises(AssertionError):
        open_last_message([1, 2, 3], end)


def test_second_call_verdict_is_the_more_likely_of_yes_and_no():
    verdict, yes_probability = verdict_from_next_tokens(
        [(" Yes", math.log(0.2)), (" yes", math.log(0.1)), (" No", math.log(0.6)), (" Maybe", 0.0)]
    )
    assert verdict == "No"
    assert yes_probability == pytest.approx(1 / 3)
    assert verdict_from_next_tokens([("YES", math.log(0.5)), (" no", math.log(0.1))])[0] == "Yes"
    assert verdict_from_next_tokens([(" Maybe", math.log(0.9))]) == (None, None)


# -----------------------------------------------------------------------------
# The steps, with a judge written by hand


def test_second_call_judges_a_reply_without_verdict(qwen_sources, fake_judge):
    judge = fake_judge()
    label_tinygsm_qwen.main(["execute", "--num-workers", "2"])
    label_tinygsm_qwen.main(["label", "--model", "fake"], judge=judge)
    assert len(judge.second) == 1
    assert judge.second[0][-1]["content"] == "I cannot tell.\nVerdict:"
    labels = [json.loads(line) for line in (qwen_sources / "labels-part-0-of-1.jsonl").open()]
    second = [label for label in labels if label["second_call"]]
    assert [label["verdict"] for label in second] == ["No"]
    assert second[0]["yes_probability"] == pytest.approx(0.2)
    assert second[0]["tokens_read"] == 220 and second[0]["tokens_written"] == 21


def test_labels_resume_after_an_interruption(qwen_sources, fake_judge, qwen_problems):
    label_tinygsm_qwen.main(["execute"])
    command = ["label", "--model", "fake", "--block-size", "1"]
    with pytest.raises(fake_judge.Interrupted):
        label_tinygsm_qwen.main(command, judge=fake_judge(first_calls_before_interruption=2))
    labels_path = qwen_sources / "labels-part-0-of-1.jsonl"
    before = labels_path.read_text().splitlines()
    with labels_path.open("a") as f:
        f.write('{"key": "cut in the mid')  # a line that the interruption left incomplete
    judge = fake_judge()
    label_tinygsm_qwen.main(command, judge=judge)
    after = labels_path.read_text().splitlines()
    assert len(before) == 2 and after[:2] == before
    assert len(judge.first) == 2
    problems = qwen_problems.tinygsm_train + qwen_problems.tinygsm_val
    keys = [json.loads(line)["key"] for line in after]
    assert sorted(keys) == sorted(doc_key(conversation) for conversation in problems)
