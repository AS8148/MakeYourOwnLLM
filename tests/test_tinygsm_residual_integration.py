"""Behaviour of the TinyGSM event reader combined with the static return comparison."""

from fractions import Fraction
from unittest import TestCase

from scripts.data_audit.tinygsm_ordered_events import EventClaim, _is_event_question
from scripts.data_audit.tinygsm_quantity_proofs import compare_quantity_return


def response(expression):
    return f"```python\ndef solution():\n    return {expression}\n```"


class EventReaderWithReturnComparison(TestCase):
    def test_event_admission_uses_original_prompt(self):
        for code in range(128):
            char = chr(code)
            with self.subTest(code=code):
                self.assertEqual(_is_event_question(f"a{char}b"), code >= 32 or char in "\t\n\r")
        self.assertTrue(_is_event_question("x" * 720))
        self.assertFalse(_is_event_question("x" * 721))
        self.assertFalse(_is_event_question("café"))

    def test_only_real_roundings_or_truncations_abstain_for_residual_continuous(self):
        c = EventClaim("fixture", "mile", Fraction(296, 100), False)
        self.assertEqual(
            compare_quantity_return(response("2.9"), c.expected, discrete=False), "wrong"
        )
        self.assertEqual(
            compare_quantity_return(
                response("2.9"), c.expected, discrete=True, decimal_truncation=True
            ),
            "wrong",
        )
        self.assertEqual(
            compare_quantity_return(
                response("2.9"), c.expected, discrete=False, decimal_truncation=True
            ),
            "ambiguous",
        )
        self.assertEqual(
            compare_quantity_return(response("296/100"), c.expected, discrete=False), "agreed"
        )
