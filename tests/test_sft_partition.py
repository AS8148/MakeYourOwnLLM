"""Behaviour of the SFT holdout partition and of the TinyGSM entry parser."""

import unittest

import pytest

from nanochat.datapipe import doc_key
from scripts import sft_partition as partition
from tasks.eval_suite import render_mbpp_question, render_python_math_question


def conversation(question, answer):
    """Return a two-message conversation."""
    return {
        "messages": [
            {"role": "user", "content": question},
            {"role": "assistant", "content": answer},
        ]
    }


def sample_question(side, template):
    """Return the first question of the template that falls on the given side of the split."""
    for i in range(1000):
        prompt = template.format(suffix=f"case_{i}")
        if partition.sft_partition(conversation(prompt, "reference")) == side:
            return prompt
    raise AssertionError(f"fixture did not find a {side} family")


def fence(code):
    """Wrap code in a Python code fence."""
    return f"```python\n{code}\n```"


class SFTPartitionTests(unittest.TestCase):
    def test_shared_holdout_groups_wrappers_quantity_slots_and_actor_references(self):
        q = sample_question(
            "holdout", "Ava has 4 crates. Ava bought 2 more. How many crates? {suffix}"
        )
        variant = (
            q.replace("Ava", "Suki").replace("4 crates", "812 crates").replace("2 more", "9 more")
        )
        self.assertEqual(partition.problem_family(q), partition.problem_family(variant))
        self.assertEqual(partition.problem_identity(q), partition.problem_identity(q.lower()))
        self.assertEqual(
            partition.problem_identity(q),
            partition.problem_identity(render_python_math_question(q)),
        )
        for prompt in (
            q,
            q.lower(),
            render_python_math_question(variant),
            render_mbpp_question(q, ["assert f() == 6"]),
        ):
            doc = conversation(prompt, fence("def solution():\n    return 6"))
            self.assertEqual(partition.sft_partition(doc), "holdout")
        self.assertNotEqual(
            partition.problem_family(q),
            partition.problem_family(q.replace("Ava bought", "Liz bought")),
        )

    def test_staff_exclusion_precedes_reservation(self):
        q = sample_question("holdout", "Count the items. {suffix}")
        doc = conversation(q, fence("def solution():\n    return 6"))
        with pytest.MonkeyPatch.context() as mp:
            # Pretend the staff list (nanochat/rl_exclude.json) holds this conversation.
            mp.setattr(partition, "_staff_exclusions", lambda: frozenset({doc_key(doc)}))
            self.assertEqual(partition.sft_partition(doc), "staff_excluded")

    def test_tiny_entry_extracts_valid_zero_arg_solution_only(self):
        self.assertIsNotNone(partition._tiny_entry(fence("def solution():\n    return 6")))
        self.assertIsNotNone(partition._tiny_entry(fence("def solution(n=3):\n    return n")))
        for bad in (
            "def solution(x): return x",
            "async def solution(): return 3",
            "def solution():\n    yield 4\n    return 3",
            "def solution(: return 3",
            "def solution():\n    break\n    return 3",
        ):
            with self.subTest(bad=bad):
                self.assertIsNone(partition._tiny_entry(fence(bad)))
