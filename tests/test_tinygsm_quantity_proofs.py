from fractions import Fraction
from pathlib import Path
import tempfile
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from scripts.data_audit import tinygsm_full as full
from scripts.data_audit.tinygsm_quantity_proofs import quantity_claim, quantity_evidence
from tasks.eval_suite import render_python_math_question


MOTION = 'A train travels 60 miles per hour. How far will it travel in 3 hours?'
JOINT = ('Ada can paint a fence in 4 hours and Ben can paint the same fence in 12 hours. '
         'If they work together, how many hours will it take them to paint the fence?')
COUNTS = ('Ada has 16 stickers. Her friend gave her 8 more stickers and then she gave away 4 stickers. '
          'How many stickers does Ada have left?')
RATIO = ('The ratio of boys to girls in a class is 2:3. If there are 18 girls in the class, '
         'how many boys are there?')
SHARES = ('Ada has 24 stickers. She wants to divide them equally among herself and 3 friends. '
          'How many stickers will each person get?')
PRICE = 'The price of a t-shirt is $28. If the price is increased by 25%, what is the new price?'


def code(body, imports=''):
    program = '\n'.join('    ' + line for line in body.splitlines())
    return f'```python\n{imports}def solution():\n{program}\n```'


def document(question, body):
    return {'messages': [{'role': 'user', 'content': render_python_math_question(question)},
                         {'role': 'assistant', 'content': code(body)}]}


class TinyGSMQuantityProofs(unittest.TestCase):
    def assertVerdict(self, q, body, verdict, imports=''):
        self.assertEqual(quantity_evidence(q, code(body, imports))[1], verdict)

    def test_prompt_only_expected_units_and_inverse_rate(self):
        self.assertEqual(quantity_claim(MOTION).expected, 180)
        self.assertEqual(quantity_claim(MOTION).unit, 'mile')
        duration = 'A train travels 60 miles per hour. How many minutes will it take the train to travel 50 miles?'
        self.assertEqual(quantity_claim(duration).expected, 50)
        self.assertVerdict(duration, 'return 50 / 60', 'wrong')
        self.assertVerdict(duration, 'return 50 / 60 * 60', 'agreed')
        self.assertVerdict(duration.replace('many minutes', 'long'), 'return 50 / 60 * 60', 'ambiguous')
        self.assertVerdict(MOTION.replace('in 3 hours', 'in 3 hours and 30 minutes'), 'return 60 * (3 + 30 / 60)', 'agreed')
        self.assertVerdict(JOINT, 'return 1 / (1 / 4 + 1 / 12)', 'agreed')
        self.assertVerdict(JOINT, 'return (4 + 12) / 2', 'wrong')
        self.assertVerdict(JOINT.replace('12 hours', '12 days'), 'return 3', 'ambiguous')
        self.assertVerdict(JOINT.replace('the same fence in', 'another fence in'), 'return 3', 'unsupported_prompt')
        self.assertVerdict(JOINT.replace('Ben can paint', 'Ada can paint'), 'return 3', 'ambiguous')

    def test_counts_comparison_and_same_template_changes(self):
        self.assertVerdict(COUNTS, 'return 16 + 8 - 4', 'agreed')
        self.assertVerdict(COUNTS.replace('gave away 4', 'gave away 6'), 'return 16 + 8 - 4', 'wrong')
        self.assertVerdict(COUNTS.replace('gave her 8', 'gave him 8'), 'return 16 + 8 - 4', 'ambiguous')
        self.assertVerdict(COUNTS.replace('8 more stickers', '8 more pencils'), 'return 16 + 8 - 4', 'unsupported_prompt')
        self.assertVerdict(SHARES, 'return 24 // (1 + 3)', 'agreed')
        self.assertVerdict(SHARES.replace('herself and ', ''), 'return 24 // (1 + 3)', 'wrong')
        comparison = 'Ada has 4 fewer books than Ben. If Ben has 30 books, how many books does Ada have?'
        self.assertVerdict(comparison, 'return 30 - 4', 'agreed')
        self.assertVerdict(comparison.replace('fewer', 'more'), 'return 30 - 4', 'wrong')
        self.assertVerdict(comparison.replace('30 books', '3 books'), 'return 0', 'ambiguous')
        self.assertVerdict('Ada has 20 stickers. She gives away 1/4 of them. How many stickers does she have left?',
                           'return 20 * (1 - 1/4)', 'agreed')

    def test_ratio_and_percentage_keep_denominator_and_categories(self):
        self.assertVerdict(RATIO, 'return 18 * 2 / 3', 'agreed')
        self.assertVerdict(RATIO.replace('2:3', '3:2'), 'return 18 * 2 / 3', 'wrong')
        self.assertVerdict(RATIO.replace('18 girls', '18 students'), 'return 18 * 2 / 5', 'ambiguous')
        roster = 'A school has 450 students. If 40% of them are girls, how many boys are there in the school?'
        self.assertVerdict(roster, 'return 450 * .60', 'ambiguous')
        self.assertVerdict(roster.replace('are girls,', 'are girls and the rest are boys,'), 'return 450 * .60', 'agreed')
        self.assertVerdict(roster.replace('many boys', 'many girls'), 'return 450 * .40', 'agreed')
        self.assertVerdict(PRICE, 'return 28 * 1.25', 'agreed')
        self.assertVerdict(PRICE.replace('increased', 'decreased'), 'return 28 * 1.25', 'wrong')
        self.assertVerdict(PRICE.replace('$28', '$28.01'), 'return round(28.01 * 1.25, 2)', 'ambiguous')
        reversed_change = ('A number is increased by 40% and the result is decreased by 25%. '
                           'If the final result is 84, what was the original number?')
        self.assertEqual(quantity_claim(reversed_change).expected, 80)
        self.assertVerdict(reversed_change, 'return 84 / (1.4 * .75)', 'ambiguous')  # One-ulp binary drift.
        self.assertVerdict(reversed_change, 'return 84 * 100 / 105', 'agreed')

    def test_ambiguity_and_source_boundaries(self):
        reading = 'A book has 19 pages. If you read 7 pages per day, how many days will it take to finish the book?'
        self.assertVerdict(reading, 'return 3', 'ambiguous')
        minimum = ('A book has 19 pages. If you can read at most 7 pages per day, '
                   'what is the minimum number of days needed to finish the book?')
        self.assertVerdict(minimum, 'return math.ceil(19 / 7)', 'agreed', 'import math\n')
        self.assertVerdict(minimum, 'return 19 // 7', 'wrong')
        self.assertVerdict('What is 100% of 2.68?', 'return round(2.675, 2)', 'ambiguous')
        self.assertEqual(quantity_claim(JOINT.replace('12 hours', '5 hours')).expected, Fraction(20, 9))
        self.assertVerdict(JOINT.replace('12 hours', '5 hours'), 'return round(20 / 9, 3)', 'ambiguous')
        for malformation in (MOTION.replace('60', '６０'), MOTION.replace('3 hours', '3\u00a0hours'), MOTION + '\u200b'):
            self.assertVerdict(malformation, 'return 60 * 3', 'unsupported_prompt')
        self.assertEqual(quantity_evidence(MOTION, '```python\n# ```\ndef solution():\n    return 60 * 3\n```')[1], 'unsupported_return')
        self.assertVerdict(MOTION, 'return 60 * 3 # sujét', 'unsupported_return')
        self.assertVerdict(MOTION, 'return 1e-99999999', 'unsupported_return')
        self.assertVerdict(MOTION, 'return print(60 * 3)', 'unsupported_return')

    def test_return_dataflow_and_taken_branch_only(self):
        self.assertVerdict(MOTION, 'n = 60 * 3\nreturn 180', 'literal_agreed')
        self.assertVerdict(MOTION, 'n = 60 * 3\nreturn 180 + n * 0', 'literal_agreed')
        self.assertVerdict(MOTION, 'if False:\n    return 60 * 3\nreturn 180', 'literal_agreed')
        self.assertVerdict(MOTION, 'n = 60\nif 3 > 2:\n    n *= 3\nelse:\n    n *= 4\nreturn n', 'agreed')
        self.assertVerdict(MOTION, 'if .1 + .2 == .3:\n    return 60 * 3\nreturn 80', 'unsupported_return')
        self.assertVerdict(MOTION, 'if False:\n    min = 1\nreturn min(60 * 3, 200)', 'unsupported_return')
        self.assertVerdict(MOTION, 'if False:\n    __debug__ = True\nreturn 60 * 3', 'unsupported_return')
        self.assertVerdict(MOTION, 'return 60 * 2\nreturn 60 * 3', 'wrong')

    def test_candidate_election_preserves_exact_originals_and_v28_keys(self):
        questions = [MOTION, MOTION, MOTION.replace('3 hours', '4 hours'), MOTION.replace('miles', 'kilometers')]
        statements = ['return 90 * 3', 'return 60 * 3', 'return 60 * 4', 'return 60 * 3']
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / 'fixture.parquet'
            pq.write_table(pa.table({'question': questions, 'code': [f'def simple_math_problem():\n    {s}' for s in statements]}), path, row_group_size=1)
            baseline, _ = full._elections(str(path), full._identity(path))
            expanded, _ = full._elections(str(path), full._identity(path), True)
        key = full.family_key(MOTION)
        expected = document(MOTION, statements[1])
        self.assertEqual(baseline[key][0], 0)
        self.assertEqual(expanded[key], (2, full._document_key(*(m['content'] for m in expected['messages'])), full.doc_key(expected)))
        self.assertEqual(len({full.family_key(q) for q in questions}), 3)
        self.assertEqual(full.quality(expected), ('no_closed_contract', 'unresolved'))
        self.assertEqual(full.quality(expected, quantities=True), ('constant_rate_distance', 'computed_agreement'))
