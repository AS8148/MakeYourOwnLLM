"""Portable guards for the three V23 contracts; no corpus cache required."""

import unittest
from unittest.mock import patch

from scripts.data_audit import tinygsm_cohort_v23 as cohort


def document(question, statements):
    return {"messages": [
        {"content": "Write solution().\n" + question},
        {"content": "```python\ndef solution():\n    " + "\n    ".join(statements) + "\n```"},
    ]}


class TinyGSMV23Tests(unittest.TestCase):
    def test_discount_does_not_apply_to_existing_purchase(self):
        question = (
            "A grocery store has 4 boxes of pears. Each box has 12 pears and each pear costs $1.25. "
            "If the grocery store buys 3 more boxes of pears at a 25% discount, how much will they pay for all the pears?"
        )
        with patch.object(cohort, "keep_other_percent_cohort_v22", return_value=True):
            for prompt, result, retain in (
                (question, "78.75", False),
                (question, "93.75", True),
                (question, "33.75", True),
                (question, "93.84", True),
                (question.replace("25% discount", "25% discount on all boxes"), "78.75", True),
                (question.replace("each pear", "each orange"), "78.75", True),
            ):
                with self.subTest(prompt=prompt, result=result):
                    doc = document(prompt, [f"return {result}"])
                    self.assertIs(cohort.keep_other_percent_cohort_v23(doc, doc), retain)

    def test_triangle_constraint_is_an_upper_bound_not_a_target(self):
        question = (
            "A parallelogram measures 30 meters by 14 meters. If a right-angled triangle is formed by taking "
            "two of its corner points and the midpoint of a long side, what is its total area?"
        )
        wrong = ["height = 7", "return 30 * 14 + height ** 2 / 2"]
        with patch.object(cohort, "keep_other_remainder_cohort_v22", return_value=True):
            for prompt, body, retain in (
                (question, wrong, False),
                (question, ["return 105"], True),
                (question, ["return 113"], True),  # The bound leaves 113 possible without proving it correct.
                (question, ["height = 7", "return 30 * 14 + height ** 3"], True),
                (question.replace("14 meters", "14 feet"), wrong, True),
                (question.replace("the midpoint of a long side", "a point outside it"), wrong, True),
            ):
                with self.subTest(prompt=prompt, body=body):
                    doc = document(prompt, body)
                    self.assertIs(cohort.keep_other_remainder_cohort_v23(doc, doc), retain)

    def test_cars_only_total_is_not_a_combined_vehicle_total(self):
        question = "Maya has 36 toy cars in total. She has 4 times as many cars as trucks. How many trucks does she have?"
        with patch.object(cohort, "keep_other_remainder_cohort_v22", return_value=True):
            for prompt, result, retain in (
                (question, "36 / (4 + 1)", False),
                (question, "9", True),
                (question.replace("toy cars in total", "toy vehicles in total"), "36 / (4 + 1)", True),
                (question.replace("36 toy cars", "35 toy cars"), "7", True),
            ):
                with self.subTest(prompt=prompt, result=result):
                    doc = document(prompt, [f"return {result}"])
                    self.assertIs(cohort.keep_other_remainder_cohort_v23(doc, doc), retain)
        with patch.object(cohort, "keep_other_remainder_cohort_v22", return_value=False):
            doc = document(question, ["return 9"])
            self.assertFalse(cohort.keep_other_remainder_cohort_v23(doc, doc))
