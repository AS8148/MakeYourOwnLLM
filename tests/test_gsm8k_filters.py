"""Behaviour of the GSM8K filters (filters/gsm8k.py) on small hand-written conversations."""

import filters.common
from filters import gsm8k
from nanochat.rl import excluded_problems


def gsm8k_conversation(question, steps, answer):
    """A conversation in the format of tasks/gsm8k.py: one calculator call per step."""
    parts = []
    for expression, result in steps:
        parts.append({"type": "text", "text": "We compute "})
        parts.append({"type": "python", "text": expression})
        parts.append({"type": "python_output", "text": result})
        parts.append({"type": "text", "text": ".\n"})
    parts.append({"type": "text", "text": f"#### {answer}"})
    return {
        "messages": [
            {"role": "user", "content": question},
            {"role": "assistant", "content": parts},
        ]
    }


def apple_problems(count):
    """`count` distinct one-step problems, enough to see both sides of the dev split."""
    return [
        gsm8k_conversation(
            f"Ann has {n} apples and buys 3 more. How many apples does she have?",
            [(f"{n}+3", f"{n + 3}")],
            n + 3,
        )
        for n in range(count)
    ]


def training_problem(steps):
    """A problem with the given calculator steps, checked to be outside the dev split."""
    conversation = gsm8k_conversation(
        "Tom walks 2 km a day for 5 days. How far does he walk?", steps, 10
    )
    assert gsm8k.keep_train(conversation, None), (
        "pick another question: this one is in the dev split"
    )
    return conversation


def test_gsm8k_short_keeps_two_calculator_calls():
    conversation = training_problem([("2*5", "10"), ("10+0", "10")])
    assert gsm8k.keep_short(conversation, None)


def test_gsm8k_short_drops_three_calculator_calls():
    conversation = training_problem([("2*5", "10"), ("10+0", "10"), ("10-0", "10")])
    assert gsm8k.keep_train(conversation, None)
    assert not gsm8k.keep_short(conversation, None)


def test_gsm8k_one_call_keeps_zero_and_one_calculator_call():
    assert gsm8k.keep_one_call(training_problem([]), None)
    assert gsm8k.keep_one_call(training_problem([("2*5", "10")]), None)


def test_gsm8k_one_call_drops_two_calculator_calls():
    conversation = training_problem([("2*5", "10"), ("10+0", "10")])
    assert gsm8k.keep_train(conversation, None)
    assert not gsm8k.keep_one_call(conversation, None)


def test_gsm8k_train_and_dev_split_every_problem_exactly_once():
    for conversation in apple_problems(2000):
        assert gsm8k.keep_train(conversation, None) != gsm8k.keep_dev(conversation, None)


def test_gsm8k_dev_holds_about_five_percent_of_the_problems():
    dev = sum(gsm8k.keep_dev(conversation, None) for conversation in apple_problems(4000))
    # 4000 problems at 50 per thousand: 200 expected, standard deviation ~14
    assert 140 <= dev <= 260


def test_gsm8k_aliases_hold_out_the_same_dev_problems():
    for conversation in apple_problems(2000):
        in_dev = gsm8k.keep_dev(conversation, None)
        assert gsm8k.keep_train(conversation, None) == (not in_dev)
        assert gsm8k.keep_short(conversation, None) == (not in_dev)
        assert gsm8k.keep_one_call(conversation, None) == (not in_dev)


def test_gsm8k_filters_drop_problem_on_course_exclusion_list(monkeypatch):
    excluded_key = sorted(excluded_problems("gsm8k"))[0]
    conversation = training_problem([("2*5", "10")])
    # The listed documents are not read here: a hand-written problem gets the key of a listed one.
    monkeypatch.setattr(filters.common, "doc_key", lambda document: excluded_key)
    assert not gsm8k.keep_train(conversation, None)
    assert not gsm8k.keep_short(conversation, None)
    assert not gsm8k.keep_one_call(conversation, None)
    assert not gsm8k.keep_dev(conversation, None)
