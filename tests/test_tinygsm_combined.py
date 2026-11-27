from fractions import Fraction
from unittest import TestCase

from scripts.data_audit import tinygsm_combined as joint
from tasks.eval_suite import render_python_math_question


class CombinedProofTests(TestCase):
    def test_no_grade_only_consensus(self):
        base = ('no_closed_contract', 'unresolved')
        target = (Fraction(12), True, 'apple', ())
        first = joint.Vote('first', 'computed_agreement', target)
        self.assertEqual(joint.reconcile(base, None, first), ('first', 'computed_agreement'))
        self.assertEqual(joint.reconcile(base, first, joint.Vote('second', 'computed_agreement', target)),
                         ('first', 'computed_agreement'))
        for other in (joint.Vote('second', 'computed_agreement'),
                      joint.Vote('second', 'computed_agreement', (Fraction(13), True, 'apple', ())),
                      joint.Vote('second', 'computed_agreement', (Fraction(12), False, 'apple', ())),
                      joint.Vote('second', 'computed_agreement', (Fraction(12), True, 'pear', ())),
                      joint.Vote('second', 'computed_agreement', (Fraction(12), True, 'apple', (Fraction(13),))),
                      joint.Vote('second', 'unresolved', target),
                      joint.Vote('second', 'reject', target)):
            with self.subTest(other=other):
                self.assertEqual(joint.reconcile(base, first, other), ('conflicting_independent_claims', 'unresolved'))

    def test_scope_is_incumbent_vote_not_result_override(self):
        question = 'A pizza is divided into 10 slices. If 3 people each eat 2 slices, how many slices are left?'
        response = '```python\ndef solution():\n    return 10 - 3 * 2\n```'
        document = {'messages': [{'role': 'user', 'content': render_python_math_question(question)},
                                 {'role': 'assistant', 'content': response}]}
        adopted = joint.relations_vote(question, response, ('no_closed_contract', 'unresolved'))
        self.assertEqual((adopted.reason, adopted.grade), ('single_portion_event', 'computed_agreement'))
        self.assertEqual(joint.evidence(document, ('no_closed_contract', 'unresolved'))[1],
                         (adopted.reason, adopted.grade))
        for incumbent in (('extraction_scope', 'unresolved'), ('closed_reference', 'reject'),
                          ('ordered_fractional_balance', 'unresolved'), ('legacy', 'computed_agreement')):
            self.assertIsNone(joint.relations_vote(question, response, incumbent))
            self.assertEqual(joint.evidence(document, incumbent)[1], incumbent)

    def test_old_unidentified_quantity_can_only_gain_a_proved_agreement(self):
        question = ('John had 60 stickers. He gave 3/5 of the stickers to his sister. '
                    'He then gave 2/3 of what was left to his friend. How many stickers did John have left?')
        incumbent = ('residual_fractional_inventory', 'unresolved')
        prior = joint.fraction_residual_claim(question)
        self.assertEqual(prior.family, incumbent[0])
        self.assertIsNone(prior.expected)
        matched = joint.relations_vote(question, '```python\ndef solution():\n    return (60-36)//3\n```', incumbent)
        self.assertEqual((matched.reason, matched.grade), ('explicit_second_event_basis', 'computed_agreement'))
        self.assertIsNone(joint.relations_vote(question, '```python\ndef solution():\n    return 24-2\n```', incumbent))
        self.assertIsNone(joint.relations_vote(question, '```python\ndef solution():\n    return 8\n```',
                                              ('residual_fractional_inventory', 'computed_agreement')))
