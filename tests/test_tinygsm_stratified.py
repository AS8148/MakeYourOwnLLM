"""Inline regressions for the eight TinyGSM V21 source predicates."""

import unittest
from unittest.mock import patch

from scripts.data_audit import tinygsm_stratified as strata
from scripts.data_audit.tinygsm_trip_cost import has_trip_cost_defect


def document(question, result=1):
    return {"messages": [
        {"role": "user", "content": "Write solution().\n" + question},
        {"role": "assistant", "content": f"```python\ndef solution():\n    return {result}\n```"},
    ]}


class TinyGSMV21Tests(unittest.TestCase):
    def test_priority_is_exclusive_and_parent_eligibility_is_required(self):
        averages = (strata.keep_averages_percent_v21, strata.keep_averages_weight_v21,
                    strata.keep_averages_capacity_v21, strata.keep_averages_remainder_v21)
        other = (strata.keep_other_percent_v21, strata.keep_other_weight_v21,
                 strata.keep_other_capacity_v21, strata.keep_other_remainder_v21)
        for index, question in enumerate((
            "Student:  Ten PERCENT\n of 4 kg per litre.",
            "What weighs 4 pounds per gallon?",
            "How many mL are in a quart?",
            "What is the aggregate of both kilobyte counts?",
        )):
            doc = document(question)
            expected = [i == index for i in range(4)]
            for in_averages in (True, False):
                with self.subTest(question=question, in_averages=in_averages), \
                        patch.object(strata, "keep_family_broad_averages_v20", return_value=in_averages), \
                        patch.object(strata, "keep_family_broad_other_v20", return_value=not in_averages):
                    rejected = [False] * 4
                    self.assertEqual([hook(doc, doc) for hook in averages], expected if in_averages else rejected)
                    self.assertEqual([hook(doc, doc) for hook in other], rejected if in_averages else expected)

    def test_closed_arithmetic_keeps_correct_and_unsupported_interpretations(self):
        for question, bad, good, phrase, alternative in (
            (("A store is having a buy-one-get-one-25%-off sale on books that cost $8 each. "
             "If Maria buys 5 books, how much will she pay in total?"), 24, 36,
             "buy-one-get-one-25%-off", "25%-off"),
            ("Ivy can build a table in 45 minutes. How many tables can she build in 3 hours?", 5, 4,
             "3 hours", "3 hours including breaks"),
            (("A spaceship is loaded with 100kg of fuel and the fuel consumption rate is 90km/short ton. "
             "How far can the spaceship travel with this amount of fuel?"), 9000, "9000/907.18474",
             "100kg", "100 short tons"),
            (("If Myra drove 180 miles in 3 hours, and she drove one-half of the distance at 45 miles per hour, "
             "and the rest of the distance at a constant speed, what was her average speed for the entire trip?"),
             67.5, 60, "average speed for the entire trip", "unweighted mean of her two segment speeds"),
        ):
            with self.subTest(question=question):
                self.assertTrue(has_trip_cost_defect(document(question, bad)))
                self.assertFalse(has_trip_cost_defect(document(question, good)))
                self.assertFalse(has_trip_cost_defect(document(question.replace(phrase, alternative), bad)))
                with patch.object(strata, "keep_family_broad_other_v20", return_value=True):
                    hooks = (strata.keep_other_percent_v21, strata.keep_other_weight_v21,
                             strata.keep_other_capacity_v21, strata.keep_other_remainder_v21)
                    doc = document(question, bad)
                    self.assertEqual(sum(hook(doc, doc) for hook in hooks), 0)
                    doc = document(question, good)
                    self.assertEqual(sum(hook(doc, doc) for hook in hooks), 1)
