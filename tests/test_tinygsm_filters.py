"""Behaviour of the TinyGSM filters (filters/tinygsm.py) on small hand-written programs."""

import gzip
import os

import pytest

import filters.common
from filters import tinygsm
from nanochat.datapipe import doc_key
from nanochat.rl import excluded_problems
from tasks.eval_suite import render_python_math_question

QUESTION = "A shop sells pens at $1.5 each. Mia buys 4 pens. How much does she pay?"

LINEAR_PROGRAM = '''def solution() -> float:
    """Total price of the pens."""
    pens = 4
    price = 1.5
    total = pens * price
    return total'''

# Programs that break one rule of a linear program each, with the reason they get
# (module docstring of filters/tinygsm.py). Every reason of REJECTION_REASONS appears at least once.
NOT_LINEAR_PROGRAMS = {
    "syntax_error": ("def solution(:\n    return 4 * 2", "syntax error"),
    "import": ("import math\n\ndef solution():\n    return 4 * 2", "not a single function"),
    "two_functions": (
        "def helper():\n    return 2\n\ndef solution():\n    return 4 * 2",
        "not a single function",
    ),
    "module_level_call": (
        "def solution():\n    return 4 * 2\n\nprint(solution())",
        "not a single function",
    ),
    "other_function_name": ("def answer():\n    return 4 * 2", "function not named solution"),
    "function_argument": ("def solution(pens):\n    return pens * 2", "function has arguments"),
    "decorator": ("@staticmethod\ndef solution():\n    return 4 * 2", "function has decorators"),
    "missing_return": ("def solution():\n    total = 4 * 2", "no final return"),
    "statement_after_return": (
        "def solution():\n    return 4 * 2\n    total = 1",
        "no final return",
    ),
    "for_loop": (
        "def solution():\n    n = 0\n    for i in [1, 2]:\n        n = n + i\n    return n",
        "statement not allowed",
    ),
    "if_branch": (
        "def solution():\n    pens = 4\n    if pens > 3:\n        pens = 3\n    return 1",
        "statement not allowed",
    ),
    "tuple_assignment": (
        "def solution():\n    pens, cups = 4, 2\n    return pens + cups",
        "statement not allowed",
    ),
    "chained_assignment": (
        "def solution():\n    pens = cups = 4\n    return pens + cups",
        "statement not allowed",
    ),
    "annotation_without_value": (
        "def solution():\n    pens: int\n    pens = 4\n    return pens",
        "statement not allowed",
    ),
    "call_to_round": ("def solution():\n    price = 1.25\n    return round(price * 3)", "call"),
    "floor_division": (
        "def solution():\n    pens = 9\n    return pens // 2",
        "operator not allowed",
    ),
    "modulo": ("def solution():\n    pens = 9\n    return pens % 2", "operator not allowed"),
    "power": ("def solution():\n    side = 3\n    return side ** 2", "operator not allowed"),
    "unary_plus": ("def solution():\n    pens = 4\n    return +pens", "operator not allowed"),
    "augmented_floor_division": (
        "def solution():\n    pens = 9\n    pens //= 2\n    return pens",
        "operator not allowed",
    ),
    "string_constant": (
        'def solution():\n    unit = "dollars"\n    return 4 * 2',
        "constant not a number",
    ),
    "bool_constant": (
        "def solution():\n    flag = True\n    return flag + 1",
        "constant not a number",
    ),
    "comparison": ("def solution():\n    pens = 4\n    return pens > 3", "expression not allowed"),
    "undefined_name": (
        "def solution():\n    total = pens * 2\n    return total",
        "name used before assignment",
    ),
    "use_before_assignment": (
        "def solution():\n    cost = pens * 2\n    pens = 4\n    return cost",
        "name used before assignment",
    ),
    "augmented_new_name": (
        "def solution():\n    pens += 2\n    return pens",
        "name used before assignment",
    ),
    "division_by_zero": (
        "def solution():\n    boxes = 0\n    return 12 / boxes",
        "division by zero",
    ),
    # In binary floating point 0.1 + 0.2 - 0.3 is 5.6e-17: only exact decimals divide by zero here.
    "decimal_division_by_zero": (
        "def solution():\n    rest = 0.1 + 0.2 - 0.3\n    return 1 / rest",
        "division by zero",
    ),
    "thousands_of_operators": (
        "def solution():\n    return " + "1 + " * 5000 + "1",
        "expression too deep",
    ),
}


def tinygsm_conversation(program, question=QUESTION):
    """A conversation in the format of tasks/tinygsm.py."""
    return {
        "messages": [
            {"role": "user", "content": render_python_math_question(question)},
            {"role": "assistant", "content": f"```python\n{program}\n```"},
        ]
    }


def training_problem(program):
    """A conversation with `program`, checked to be outside the dev split."""
    conversation = tinygsm_conversation(program)
    in_dev = filters.common.in_dev_split(conversation, tinygsm.DEV_PER_THOUSAND)
    assert not in_dev, "pick another question: this one is in the dev split"
    return conversation


def dev_problem(program):
    """A conversation with `program` and the first question of a series that is in the dev split."""
    for n in range(10_000):
        question = f"Leo packs {n} boxes of 6 cups. How many cups does he pack?"
        conversation = tinygsm_conversation(program, question=question)
        if filters.common.in_dev_split(conversation, tinygsm.DEV_PER_THOUSAND):
            return conversation
    raise AssertionError("no question of the series falls in the dev split")


def pen_problems(count):
    """`count` distinct linear one-step problems, enough to see both sides of the dev split."""
    return [
        tinygsm_conversation(
            f"def solution():\n    pens = {n}\n    return pens * 2",
            question=f"Mia has {n} pens and doubles them. How many pens does she have?",
        )
        for n in range(count)
    ]


def test_tinygsm_linear_keeps_straight_line_arithmetic():
    assert tinygsm.keep_linear(training_problem(LINEAR_PROGRAM), None)


def test_tinygsm_linear_keeps_unary_minus_parentheses_and_reassignment():
    program = (
        "def solution():\n    change = -2\n    change = (change - 0.5) * -1\n    return change / 5"
    )
    assert tinygsm.keep_linear(training_problem(program), None)


def test_tinygsm_linear_keeps_augmented_assignments():
    program = (
        "def solution():\n    pens = 4\n    pens += 2\n    pens -= 1\n    pens *= 3\n"
        "    pens /= 0.5\n    return pens"
    )
    conversation = training_problem(program)
    assert tinygsm.linear_rejection_reason(conversation) is None
    assert tinygsm.keep_linear(conversation, None)


def test_tinygsm_linear_keeps_annotated_assignment_with_value():
    program = "def solution():\n    pens: int = 4\n    price: float = 1.5\n    return pens * price"
    assert tinygsm.keep_linear(training_problem(program), None)


@pytest.mark.parametrize(
    "program, reason", NOT_LINEAR_PROGRAMS.values(), ids=NOT_LINEAR_PROGRAMS.keys()
)
def test_tinygsm_linear_drops_program_that_is_not_linear_with_its_reason(program, reason):
    conversation = training_problem(program)
    assert tinygsm.linear_rejection_reason(conversation) == reason
    assert not tinygsm.keep_linear(conversation, None)
    assert not tinygsm.keep_short_linear(conversation, None)


def test_tinygsm_every_rejection_reason_is_produced_by_a_program():
    produced = {reason for _, reason in NOT_LINEAR_PROGRAMS.values()}
    assert produced == set(tinygsm.REJECTION_REASONS)


def test_tinygsm_linear_program_has_no_rejection_reason():
    assert tinygsm.linear_rejection_reason(tinygsm_conversation(LINEAR_PROGRAM)) is None


def test_tinygsm_short_linear_keeps_two_operations():
    program = "def solution():\n    pens = 4\n    total = pens * 1.5\n    return total - 1"
    assert tinygsm.keep_short_linear(training_problem(program), None)


def test_tinygsm_short_linear_drops_three_operations():
    program = "def solution():\n    pens = 4\n    total = pens * 1.5\n    return (total - 1) / 2"
    conversation = training_problem(program)
    assert tinygsm.keep_linear(conversation, None)
    assert not tinygsm.keep_short_linear(conversation, None)


def test_tinygsm_short_linear_does_not_count_unary_minus():
    program = "def solution():\n    loss = -4\n    return -loss * -2"
    assert tinygsm.keep_short_linear(training_problem(program), None)


def test_tinygsm_short_linear_counts_augmented_assignment_as_one_operation():
    program = "def solution():\n    pens = 4\n    pens *= 2\n    return pens + 1"
    assert tinygsm.keep_short_linear(training_problem(program), None)


def test_tinygsm_short_linear_drops_augmented_assignment_making_three_operations():
    program = "def solution():\n    pens = 4\n    pens *= 2 + 1\n    return pens - 1"
    conversation = training_problem(program)
    assert tinygsm.keep_linear(conversation, None)
    assert not tinygsm.keep_short_linear(conversation, None)


def test_tinygsm_train_keeps_parsable_program_that_is_not_linear():
    program = "def solution():\n    pens = 9\n    return pens // 2"
    assert tinygsm.keep_train(training_problem(program), None)


def test_tinygsm_train_drops_program_that_does_not_parse():
    conversation = training_problem("def solution(:\n    return 4 * 2")
    assert not tinygsm.keep_train(conversation, None)


def test_tinygsm_dev_keeps_parsable_program_that_is_not_linear():
    conversation = dev_problem("def solution():\n    cups = 6\n    return round(cups * 2.5)")
    assert tinygsm.keep_dev(conversation, None)


def test_tinygsm_dev_drops_program_that_does_not_parse():
    conversation = dev_problem("def solution(:\n    return 6 * 2")
    assert not tinygsm.keep_dev(conversation, None)


def test_tinygsm_train_dev_and_unparsable_programs_partition_the_problems():
    for n, conversation in enumerate(pen_problems(5000)):
        if n % 2:  # every other problem gets a program that does not parse
            conversation["messages"][-1]["content"] = "```python\ndef solution(:\n    return 2\n```"
        unparsable = tinygsm.linear_rejection_reason(conversation) == "syntax error"
        kept = [tinygsm.keep_train(conversation, None), tinygsm.keep_dev(conversation, None)]
        assert kept.count(True) + unparsable == 1


def test_tinygsm_aliases_hold_out_the_same_dev_problems():
    dev = 0
    for conversation in pen_problems(5000):
        in_dev = tinygsm.keep_dev(conversation, None)
        dev += in_dev
        assert tinygsm.keep_train(conversation, None) == (not in_dev)
        assert tinygsm.keep_linear(conversation, None) == (not in_dev)
        assert tinygsm.keep_short_linear(conversation, None) == (not in_dev)
    # 5000 problems at 2 per thousand: 10 expected, so both sides of the split are exercised
    assert 1 <= dev <= 30


def test_tinygsm_filters_drop_problem_on_course_exclusion_list(monkeypatch):
    excluded_key = sorted(excluded_problems("tinygsm"))[0]
    conversation = training_problem(LINEAR_PROGRAM)
    # The listed documents are not read here: a hand-written problem gets the key of a listed one.
    monkeypatch.setattr(filters.common, "doc_key", lambda document: excluded_key)
    assert not tinygsm.keep_train(conversation, None)
    assert not tinygsm.keep_linear(conversation, None)
    assert not tinygsm.keep_short_linear(conversation, None)
    assert not tinygsm.keep_dev(conversation, None)


# -----------------------------------------------------------------------------
# tinygsm_agree


@pytest.fixture
def judged_wrong(tmp_path, monkeypatch):
    """Point the filter at a list in tmp_path; returns a function that writes keys to it."""
    monkeypatch.setattr(tinygsm, "FILTERS_DIR", str(tmp_path))

    def write(keys):
        path = tmp_path / tinygsm.JUDGED_WRONG_LIST
        os.makedirs(path.parent, exist_ok=True)
        with gzip.open(path, "wt", encoding="utf-8") as f:
            f.write("".join(f"{key}\n" for key in keys))

    return write


def test_tinygsm_agree_drops_a_listed_problem_and_keeps_an_unlisted_one(judged_wrong):
    listed = training_problem(LINEAR_PROGRAM)
    unlisted = training_problem("def solution():\n    return 4 * 1.5")
    judged_wrong([doc_key(listed)])
    assert not tinygsm.keep_agree(listed, None)
    assert tinygsm.keep_agree(unlisted, None)


def test_tinygsm_agree_drops_dev_and_excluded_problems_as_train_does(judged_wrong, monkeypatch):
    judged_wrong([])
    assert not tinygsm.keep_agree(dev_problem(LINEAR_PROGRAM), None)
    excluded_key = min(excluded_problems("tinygsm"))
    monkeypatch.setattr(filters.common, "doc_key", lambda document: excluded_key)
    assert not tinygsm.keep_agree(training_problem(LINEAR_PROGRAM), None)


def test_tinygsm_agree_stops_when_the_list_is_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(tinygsm, "FILTERS_DIR", str(tmp_path / "no list here"))
    with pytest.raises(AssertionError, match="write-list"):
        tinygsm.keep_agree(training_problem(LINEAR_PROGRAM), None)
