from fractions import Fraction
from unittest import TestCase
from unittest.mock import patch

from scripts.data_audit import tinygsm_full as full
from scripts.data_audit.tinygsm_ordered_events import EventClaim, _is_event_question
from scripts.data_audit.tinygsm_quantity_proofs import compare_quantity_return
from tasks.eval_suite import render_python_math_question

UNSUPPORTED = 'What scalar does this fixture ask for?'


def response(expression):
    return f'```python\ndef solution():\n    return {expression}\n```'


def document(question, expression):
    return {'messages': [{'role': 'user', 'content': render_python_math_question(question)},
                          {'role': 'assistant', 'content': response(expression)}]}


class ResidualIntegration(TestCase):
    def compare_claims(self, a, b, expression):
        with patch.object(full, '_relative_residual_claim', return_value=a), patch.object(full, '_fraction_residual_claim', return_value=b):
            return full.quality(document(UNSUPPORTED, expression), residual=True)

    def test_shared_proof_computes_only_live_exact_returns(self):
        c = EventClaim('fixture', 'book', Fraction(12), True)
        self.assertEqual(self.compare_claims(c, None, '3 * 4'), ('fixture', 'computed_agreement'))
        self.assertEqual(self.compare_claims(c, None, '12'), ('fixture', 'literal_agreement'))
        self.assertEqual(self.compare_claims(c, None, '12 + (3 * 4) * 0'), ('fixture', 'literal_agreement'))
        self.assertEqual(self.compare_claims(c, None, '12 if False else 11'), ('fixture', 'reject'))
        self.assertEqual(self.compare_claims(c, None, 'sum([12])'), ('fixture', 'unresolved'))

    def test_overlap_must_agree_on_answer_unit_and_count_semantics(self):
        a = EventClaim('relative', 'book', Fraction(12), True)
        b = EventClaim('fractional', 'book', Fraction(12), True)
        self.assertEqual(self.compare_claims(a, b, '3 * 4'), ('relative', 'computed_agreement'))
        for conflict in (b._replace(expected=None), b._replace(expected=Fraction(11)), b._replace(unit='bag'), b._replace(discrete=False)):
            with self.subTest(conflict=conflict):
                self.assertEqual(self.compare_claims(a, conflict, '99'), ('residual_conflicting_claims', 'unresolved'))
        self.assertEqual(self.compare_claims(a._replace(expected=None), None, '99'), ('relative', 'unresolved'))

    def test_event_admission_uses_original_prompt(self):
        for code in range(128):
            char = chr(code)
            with self.subTest(code=code):
                self.assertEqual(_is_event_question(f'a{char}b'), code >= 32 or char in '\t\n\r')
        self.assertTrue(_is_event_question('x' * 720))
        self.assertFalse(_is_event_question('x' * 721))
        self.assertFalse(_is_event_question('café'))

        question = 'A car travels 50 miles per hour. How far will it travel in 3 hours?'
        expected = full.quality(document(question, '50 * 3'), events=True)
        self.assertEqual(expected, ('constant_rate_distance', 'computed_agreement'))
        multiline = 'Student: ' + question.replace(' ', '\t\r\n', 1)
        self.assertEqual(full.quality(document(multiline, '50 * 3'), residual=True), expected)
        for control in ('\v', '\f', '\x1f'):
            invalid = question.replace(' ', control, 1)
            self.assertEqual(full.quality(document(invalid, '50 * 3'), residual=True),
                             ('no_closed_contract', 'unresolved'))

    def test_v4_ambiguity_and_off_contract_delivery_short_circuit(self):
        questions = (
            'A recipe calls for 3/4 cup of flour. If you only have a 1/5 measuring cup, how many times do you need to fill it to get the correct amount of flour?',
            'A car travels 50 miles per hour. How far will it travel in 3 hours?',
        )
        with patch.object(full, '_relative_residual_claim') as a, patch.object(full, '_fraction_residual_claim') as b:
            for q in questions:
                d = document(q, '50 * 3')
                self.assertNotEqual(full.quality(d, events=True)[0], 'no_closed_contract')
                self.assertEqual(full.quality(d, residual=True), full.quality(d, events=True))
            d = document(UNSUPPORTED, '1')
            d['messages'][-1]['content'] = '```python\n# ```\ndef solution():\n    return 1\n```'
            self.assertEqual(full.quality(d, residual=True)[1], 'reject')
            a.assert_not_called(); b.assert_not_called()

    def test_only_real_roundings_or_truncations_abstain_for_residual_continuous(self):
        c = EventClaim('fixture', 'mile', Fraction(296, 100), False)
        self.assertEqual(self.compare_claims(None, c, '2.9'), ('fixture', 'unresolved'))
        self.assertEqual(self.compare_claims(None, c, '2.8'), ('fixture', 'reject'))
        self.assertEqual(self.compare_claims(None, c, '296/100'), ('fixture', 'computed_agreement'))
        self.assertEqual(compare_quantity_return(response('2.9'), c.expected, discrete=False), 'wrong')
        self.assertEqual(compare_quantity_return(response('2.9'), c.expected, discrete=True, decimal_truncation=True), 'wrong')
        c = c._replace(expected=Fraction(-107, 40))
        self.assertEqual(self.compare_claims(None, c, 'round(-5.35/2, 2)'), ('fixture', 'unresolved'))
