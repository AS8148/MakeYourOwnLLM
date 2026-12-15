"""Portable regressions for TinyGSM's frozen cohort and narrow stub proof."""

import unittest
from hashlib import blake2b
from unittest.mock import patch

from scripts.data_audit import tinygsm_cohort_v22 as cohort


class TinyGSMCohortTests(unittest.TestCase):
    def test_rank_freezes_normalized_prompt_and_checked_family(self):
        question = "What is 10 times 3?"
        expected = blake2b(b"prompt\0What is 10 times 3?", digest_size=32, person=b"cs433-v22-cohort").digest()
        self.assertEqual(cohort._cohort_rank(question), expected)
        self.assertEqual(cohort._cohort_rank("  What  is 10 times\n3?  "), expected)
        speed = "A car traveled 90 miles in 2 hours. What was its average speed in miles per hour?"
        other_vehicle = speed.replace("A car", "A train")
        family = (b'family\0["speed","miles",{"fraction":[90,1]},'
                  b'{"fraction":[2,1]},{"fraction":[0,1]}]')
        expected_family = blake2b(family, digest_size=32, person=b"cs433-v22-cohort").digest()
        self.assertEqual(cohort._cohort_rank(speed), expected_family)
        self.assertEqual(cohort._cohort_rank(other_vehicle), expected_family)
        self.assertNotEqual(cohort._cohort_rank(speed.replace("90 miles", "91 miles")), expected_family)

    def test_closed_literal_binding_is_the_only_stub_removed(self):
        question = "What is 10 times 3?"
        for body, rejected in (
            ("result = ...\n    return result", True),
            ('"""Work."""\n    result = 30\n    result = ...\n    return result', True),
            ("result = ...\n    result = 30\n    return result", False),
            ("return table[..., 1]", False),
            ("return (30, ...)", False),
            ("return 30  # ...", False),
            ("if False:\n        return ...\n    return 30", False),
            ("result = ...\n    alias = result\n    return alias", False),
            ("return ...", False),  # Not the measured straight-line binding class.
        ):
            with self.subTest(body=body):
                response = f"```python\ndef solution() -> int:\n    {body}\n```"
                self.assertIs(cohort._has_ellipsis_stub(question, response), rejected)
        response = "```python\ndef solution():\n    result = ...\n    return result\n```"
        self.assertFalse(cohort._has_ellipsis_stub("Use Ellipsis as the placeholder.", response))

    def test_native_eligibility_and_inclusive_threshold_precede_official_dedup(self):
        question = "A recipe for two batches uses 6 cups of flour. How much flour for ten batches?"
        doc = {"messages": [{"content": "Write solution().\n" + question},
                            {"content": "```python\ndef solution():\n    return 30\n```"}]}
        cutoff = cohort._cohort_rank(question)
        with patch.object(cohort, "_RECIPE", cutoff):
            with patch.object(cohort, "keep_family_broad_recipe_v20", return_value=True):
                self.assertTrue(cohort.keep_recipe_cohort_v22(doc, doc))
            with patch.object(cohort, "keep_family_broad_recipe_v20", return_value=False):
                self.assertFalse(cohort.keep_recipe_cohort_v22(doc, doc))

    def test_wrong_lane_or_above_cutoff_skips_native_selector(self):
        wrong_lane = "A recipe uses 4 cups of flour. How many cups are needed for two batches?"
        right_lane = "What is 10 percent of 200?"
        with patch.object(cohort, "keep_family_broad_other_v20") as native:
            for question, cutoff in (
                (wrong_lane, b"\xff" * 32),
                (right_lane, (int.from_bytes(cohort._cohort_rank(right_lane), "big") - 1).to_bytes(32, "big")),
            ):
                with self.subTest(question=question), patch.object(cohort, "_PERCENT", cutoff):
                    doc = {"messages": [{"content": "Write solution().\n" + question},
                                        {"content": "```python\ndef solution():\n    return 20\n```"}]}
                    self.assertFalse(cohort.keep_other_percent_cohort_v22(doc, doc))
            native.assert_not_called()
