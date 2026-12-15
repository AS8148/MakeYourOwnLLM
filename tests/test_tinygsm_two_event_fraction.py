import unittest
from fractions import Fraction as F

from scripts.data_audit.tinygsm_two_event_fraction import two_event_fraction_claim


class TwoEventFractionTests(unittest.TestCase):
    def test_second_recipient_possessive_can_have_named_competitor(self):
        ambiguous = ('Sam has 24 apples. Sam gave half of them to Alice. Then Sam gave half of the '
                     'remaining apples to her brother. How many apples does Sam have left?')
        self.assertIsNone(two_event_fraction_claim(ambiguous))
        self.assertEqual(two_event_fraction_claim(ambiguous.replace('her brother', 'Dave')).expected, 6)
        coordinated = ('Thomas had 36 marbles. He gave away 3/4 of the marbles to his friend, then gave '
                       '2/3 of the remaining marbles to his cousin. How many marbles does Thomas still have?')
        self.assertEqual(two_event_fraction_claim(coordinated).expected, 3)

    def test_basis_changes_the_answer(self):
        for share, expected in (('the original apples', 7), ('the remaining apples', 8), ('what he had left', 8), ('them', None), ('his remaining coins', None)):
            with self.subTest(share=share):
                q = f'John had 15 apples. He gave away 3 apples and then ate a third of {share}. How many apples does John have left?'
                claim = two_event_fraction_claim(q)
                self.assertEqual(claim.expected if claim else None, F(expected) if expected is not None else None)

    def test_scoped_source_dialects(self):
        cases = (
            ('Tom had 24 apples in his basket. He sold half of them and then lost 1/3 of what he had left. How many apples does Tom have now?', 8),
            ('Rachel has $100. She spent 1/4 of her money on lunch. After that she spent half of what she had left on a book. How much money did Rachel have left?', F(75, 2)),
            ('John had 15 apples, he gave away 1/3 of them and then ate half of what he had left. How many apples does John have now?', 5),
            ('Jim had 30 apples. He gave 10 apples to his sister and then lost half of his remaining apples. How many apples does he have left?', 10),
            ('Jim had 30 apples. He gave 10 apples to his brother and then lost half of his remaining apples. How many apples does he have left?', None),
            ('Jim had 30 apples. He gave 10 apples to his brother and then lost half of the remaining apples. How many apples does Jim have left?', 10),
            ('Jim had 30 apples. He gave 10 apples to his brother. Later, he lost half of the remaining apples. How many apples does Jim have left?', None),
            ('Jim had 30 apples. He gave 10 apples to his sister and then Adam lost half of the remaining apples. How many apples does Jim have left?', None),
            ('Jim had 30 apples. He gave 10 apples to his sister and then lost half of the remaining apples. How many oranges does Jim have left?', None),
            ('Jim had 30 apples. He gave 11 apples to his sister and then lost half of the remaining apples. How many apples does Jim have left?', None),
            ('Jim had 30 apples. He gave 25 apples to his sister and then lost half of the original apples. How many apples does Jim have left?', None),
            ('Jim had 30 apples. He gave 10 apples to his sister and then used half of the remaining apples. How many apples does Jim have left?', None),
            ('Jim had 30 apples. He gave 10 apples to his sister and then lost half of what was left. He found 2 more. How many apples does Jim have left?', None),
            ('Jim had 30 apples. He gave 10 apples to his sister and then lost half of the rest of her apples. How many apples does Jim have left?', None),
        )
        for q, expected in cases:
            with self.subTest(q=q):
                claim = two_event_fraction_claim(q)
                self.assertEqual(claim.expected if claim else None, expected)
