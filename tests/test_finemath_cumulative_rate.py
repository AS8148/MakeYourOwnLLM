"""Regressions for the narrow cumulative baseball-rate diagnostic."""
from fractions import Fraction
import unittest
from unittest.mock import patch

from catalog_finemath_context_v2 import keep_finemath_fit_exact_v2
from catalog_pt_full_capacity import keep_finemath_fit_exact

from scripts.data_audit.finemath_cumulative_rate import (
    cumulative_rate_evidence,
    has_cumulative_rate_removal_proof,
)


BASEBALL = (
    '# After 30 baseball games, John had 25 hits. If after 100 games, he had 80 hits, '
    'what is his average hits per baseball game?'
)
OTHER = (
    'After 20 games, Jordan Lee had 12 hits. If after 40 games, he had 33 hits, '
    'what is his average hits per baseball game?'
)


def document(question, answer, explanation='The answer follows from the stated rates.'):
    return f'{question}\n\n{answer}\n\n#### Explanation:\n\n{explanation}'


class CumulativeRateTests(unittest.TestCase):
    def test_real_wrong_answer_despite_exact_local_arithmetic(self):
        record = document(BASEBALL, 'Nov 7, 2016\n\n67.307...',
                          r'$30 \times 25 = 750$' '\n\n' r'$100 \times 80 = 8000$' '\n\n'
                          r'$750 + 8000 = 8750$' '\n\n'
                          r'$\frac{8750}{130} = 67.307 \ldots$ total hits divided by total games')
        with patch('catalog_pt_full_capacity._fits_stock_row', return_value=True):
            self.assertTrue(keep_finemath_fit_exact(record, {'text': record}))
            self.assertFalse(keep_finemath_fit_exact_v2(record, {'text': record}))
        self.assertTrue(has_cumulative_rate_removal_proof(record))
        result = cumulative_rate_evidence(record)
        self.assertIsNotNone(result)
        self.assertTrue(result.contradiction)
        self.assertEqual((result.subject, result.earlier_games, result.earlier_hits), ('John', 30, 25))
        self.assertEqual((result.total_games, result.total_hits), (100, 80))
        self.assertEqual((result.expected, result.declared), (Fraction(4, 5), Fraction('67.307')))
        self.assertEqual((result.answer_text, result.comparison), ('67.307...', 'ellipsis'))
        self.assertFalse(cumulative_rate_evidence(document(BASEBALL, '0.8')).contradiction)

    def test_uses_terminal_count_and_conservative_display_precision(self):
        for answer, wrong in (
            ('33/40', False), ('0.825', False), ('Answer: 0.83 hits per baseball game', False),
            ('0.82', False), ('approximately 0.8', False), ('≈1', False),
            ('1', True), ('1.125', True), ('0.84', True),
        ):
            with self.subTest(answer=answer):
                result = cumulative_rate_evidence(document(OTHER, answer, '1 + 2 = 99.'))
                self.assertIsNotNone(result)
                self.assertEqual(result.expected, Fraction(33, 40))
                self.assertEqual(result.contradiction, wrong)
        small = OTHER.replace('20 games', '1 game').replace('12 hits', '0 hits').replace('40 games', '3 games').replace('33 hits', '2 hits')
        for answer, wrong in (('0.666…', False), ('0.67', False), ('0.667...', False), ('0.668...', True)):
            with self.subTest(answer=answer):
                self.assertEqual(cumulative_rate_evidence(document(small, answer)).contradiction, wrong)
        many_hits = OTHER.replace('12 hits', '25 hits').replace('33 hits', '50 hits')
        self.assertFalse(cumulative_rate_evidence(document(many_hits, '50/40')).contradiction)
        self.assertFalse(cumulative_rate_evidence(document(many_hits, '5/4')).contradiction)

    def test_abstains_on_different_denominators_subjects_units_or_asks(self):
        for question in (
            BASEBALL.replace('after 100 games', 'after 100 basketball games'),
            OTHER.replace('If after 40 games', 'In the next 40 games'),
            OTHER.replace('If after 40 games', 'During his last 40 games'),
            OTHER.replace('If after 40 games', 'Over 40 additional games'),
            OTHER.replace('he had 33 hits', 'Alex had 33 hits'),
            OTHER.replace('Jordan Lee had', 'Jordan Lee played with Alex and had'),
            OTHER.replace('his average', "Alex's average"),
            OTHER.replace('33 hits', '33 runs'),
            OTHER.replace('had 12 hits', 'averaged 12 hits per game'),
            OTHER.replace('per baseball game', 'per at-bat'),
            OTHER.replace('40 games', '10 games'),
            OTHER.replace('33 hits', '10 hits'),
            OTHER.split(', what')[0] + '.',
            OTHER + ' Treat the periods as separate.',
        ):
            with self.subTest(question=question):
                self.assertIsNone(cumulative_rate_evidence(document(question, '70')))

    def test_abstains_without_one_supported_declared_answer(self):
        for answer in ('Nov 7, 2016', '0.825\n\n70', 'Answer: 70 or 0.825', '70 runs per game',
                       '70/0', '1/3…', 'approximately 33/40', '1...', ''):
            with self.subTest(answer=answer):
                self.assertIsNone(cumulative_rate_evidence(document(OTHER, answer)))
        for explanation in ('Correction: 33/40.', '### Answer: 33/40.',
                            '## Correction\nThe value is 33/40.', 'Edit — 33/40.',
                            'I multiplied by the game counts. The original answer was wrong; use 33/40.'):
            with self.subTest(explanation=explanation):
                self.assertIsNone(cumulative_rate_evidence(document(OTHER, '70', explanation)))
        self.assertIsNone(cumulative_rate_evidence(f'{OTHER}\n\n70\n\n#### Explanation:'))

    def test_removal_requires_complete_question_bound_wrong_derivation(self):
        question = OTHER.replace('40 games', '41 games')
        proof = (r'$20 \times 12 = 240$' '\n' r'$41 \times 33 = 1353$' '\n'
                 r'$240 + 1353 = 1593$' '\n' r'$\frac{1593}{61} = 26.114 \ldots$')
        self.assertTrue(has_cumulative_rate_removal_proof(document(question, '26.114...', proof)))
        for explanation in (
            proof + '\n\nThose products should not have been added. Divide 33 by 41 instead.',
            proof + '\n\n33/41',
            proof.replace(r'20 \times 12 = 240', r'24 \times 10 = 240'),
            proof.replace(r'\times', 'x'),
            proof.replace('1353 = 1593', '1353 = 1594'),
            proof.replace('{61}', '{41}'),
            proof.replace('26.114', '26.115'),
            proof.rsplit('\n', 1)[0],
        ):
            with self.subTest(explanation=explanation):
                record = document(question, '26.114...', explanation)
                self.assertTrue(cumulative_rate_evidence(record).contradiction)
                self.assertFalse(has_cumulative_rate_removal_proof(record))
        self.assertFalse(has_cumulative_rate_removal_proof(document(question, '26.11...', proof)))
        self.assertFalse(has_cumulative_rate_removal_proof(document(question, '33/41', proof)))

    def test_context_route_keeps_correct_and_retracted_documents(self):
        correct = document(BASEBALL, '0.8', r'$80 / 100 = 0.8$')
        no_proof = document(BASEBALL, '67.307...', r'$80 / 100 = 0.8$')
        generic = 'The result of adding these two values is:\n$2 + 3 = 5$'
        with patch('catalog_pt_full_capacity._fits_stock_row', return_value=True):
            for text in (correct, no_proof, generic):
                with self.subTest(text=text):
                    self.assertTrue(keep_finemath_fit_exact(text, {'text': text}))
                    self.assertTrue(keep_finemath_fit_exact_v2(text, {'text': text}))
            no_equation = 'A plain conceptual explanation, with no worked calculation.'
            self.assertFalse(keep_finemath_fit_exact_v2(no_equation, {'text': no_equation}))
        with patch('catalog_pt_full_capacity._fits_stock_row', return_value=False):
            self.assertFalse(keep_finemath_fit_exact_v2(correct, {'text': correct}))


if __name__ == '__main__':
    unittest.main()
