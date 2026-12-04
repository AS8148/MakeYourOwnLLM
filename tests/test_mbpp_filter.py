"""Behaviour of the MBPP filter (filters/mbpp.py) on a small hand-written problem."""

import filters.common
from filters import mbpp
from nanochat.rl import excluded_problems
from tasks.eval_suite import render_mbpp_question


def mbpp_conversation():
    """A conversation in the format of tasks/mbpp.py."""
    question = render_mbpp_question(
        "Write a function to add two numbers.", ["assert add(2, 3) == 5"]
    )
    return {
        "messages": [
            {"role": "user", "content": question},
            {"role": "assistant", "content": "```python\ndef add(a, b):\n    return a + b\n```"},
        ]
    }


def test_mbpp_keeps_problem_not_on_course_exclusion_list():
    assert mbpp.keep_train(mbpp_conversation(), None)


def test_mbpp_drops_problem_on_course_exclusion_list(monkeypatch):
    excluded_key = sorted(excluded_problems("mbpp"))[0]
    # The listed documents are not read here: a hand-written problem gets the key of a listed one.
    monkeypatch.setattr(filters.common, "doc_key", lambda document: excluded_key)
    assert not mbpp.keep_train(mbpp_conversation(), None)
