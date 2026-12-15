import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from scripts.data_audit import tinygsm_full as full
from tasks.eval_suite import render_python_math_question

SEATS = 'If a train has 7 cars and each car has 31 seats, how many seats are on the train?'
RECIPE = ('A recipe calls for 2 cups of flour to make 6 cookies. '
          'How many cups of flour are needed to make 11 cookies?')
TRIANGLE = 'A triangle has a base of 6 cm and a height of 4 cm. What is its area?'


def doc(question, body):
    code = '\n'.join('    ' + line for line in body.splitlines())
    return {'messages': [{'role': 'user', 'content': render_python_math_question(question)},
                         {'role': 'assistant', 'content': f'```python\ndef solution():\n{code}\n```'}]}


class TinyGSMFull(unittest.TestCase):
    def test_static_agreement_is_not_a_literal_echo_or_unsupported_program(self):
        self.assertEqual(full.quality(doc(SEATS, 'return 7*31')), ('train_seat_total', 'computed_agreement'))
        self.assertEqual(full.quality(doc(SEATS, 'return 217')), ('train_seat_total', 'literal_agreement'))
        self.assertEqual(full.quality(doc(SEATS, 'return sum([31]*7)')), ('train_seat_total', 'unresolved'))
        self.assertEqual(full.quality(doc(SEATS, 'return 217 + 0.001')), ('train_seat_total', 'unresolved'))
        self.assertEqual(full.quality(doc(SEATS, 'return 31')), ('train_seat_total', 'reject'))
        self.assertEqual(full.quality(doc(SEATS, 'pass')), ('no_numeric_result', 'reject'))
        self.assertEqual(full.quality(doc(SEATS, 'x = ...\nreturn x')), ('no_numeric_result', 'reject'))
        self.assertEqual(full.quality(doc(SEATS, 'return')), ('no_numeric_result', 'reject'))
        self.assertEqual(full.quality(doc(SEATS, 'return (')), ('program_syntax', 'reject'))

    def test_yield_and_whole_count_that_is_not_stated_remain_unresolved(self):
        lemonade = ('Ada is making lemonade by mixing 0.25 cups of lemon juice, 0.25 cups of sugar, and 0.5 cups of water. '
                    'If Ada has 0.25 cups of lemon juice, 0.25 cups of sugar, and 0.5 cups of water, how many cups of lemonade can Ada make?')
        self.assertEqual(full.quality(doc(lemonade, 'return 5'))[1], 'unresolved')
        percent = ('Yesterday, Ada and Bob baked 100 cakes for a bake sale. Today, they aim to bake 40% of the remaining cakes. '
                   'If they want to bake a total of 251 cakes for the sale, how many cakes do they need to bake today?')
        self.assertEqual(full.quality(doc(percent, 'return 60'))[1], 'unresolved')
        wrong_recurrence = 'a=100\nb=0.4*a\nc=a+b\nwhile c<250:\n    a=c\n    b=0.4*a\n    c=a+b\nv=c-250\nreturn v'
        self.assertEqual(full.quality(doc(percent.replace('251', '250'), wrong_recurrence)),
                         ('remaining_percent', 'reject'))
        self.assertEqual(full.quality(doc(RECIPE, 'return 3.67'))[1], 'unresolved')
        self.assertEqual(full.quality(doc(RECIPE, 'return 2'))[1], 'reject')

    def test_key_canonicalization_keeps_units_operand_roles_and_entities(self):
        alt = 'If a triangle has a base of 4 centimeters and a height of 6 centimeters, what is the area of the triangle?'
        key = full.family_key(TRIANGLE)
        self.assertEqual(key, full.family_key(alt))
        self.assertNotEqual(key, full.family_key(alt.replace('centimeters', 'inches')))
        self.assertNotEqual(key, full.family_key(alt.replace('4 centimeters', '2 centimeters').replace('6 centimeters', '12 centimeters')))
        self.assertNotEqual(full.family_key(RECIPE), full.family_key(RECIPE.replace('flour', 'sugar')))
        self.assertNotEqual(full.family_key(RECIPE), full.family_key(RECIPE.replace('cookies', 'muffins')))
        self.assertEqual(full.family_key('Student: ' + TRIANGLE), full.family_key(TRIANGLE))
        self.assertNotEqual(full.family_key("How many spaces are in 'a  b'?"),
                            full.family_key("How many spaces are in 'a b'?"))

    def test_extraction_body_drives_proofs_and_ambiguous_discounts_abstain(self):
        truncated = doc(SEATS, 'return 7*31')
        truncated['messages'][1]['content'] = '```python\n# ```\ndef solution():\n    return 7*31\n```'
        self.assertEqual(full.quality(truncated), ('empty_program', 'reject'))
        vague = ('A store is having a sale where everything is 25%. If a book costs $100 '
                 'before the sale, what is its sale price?')
        marked = vague.replace('25%.', '25% off.')
        self.assertEqual(full.quality(doc(vague, 'return 25')), ('discount_scope', 'unresolved'))
        self.assertEqual(full.quality(doc(marked, 'return 100 * .75')), ('discount', 'computed_agreement'))
        self.assertNotEqual(full.family_key(vague), full.family_key(marked))

    def test_zero_denominators_and_unicode_tokens_abstain(self):
        questions = (
            ('A recipe for a cake requires 0.0 cups of flour, 2 eggs, and 1 cup of milk. '
            'How many cakes can be made with 1.0 cups of flour, 4 eggs, and 2 cups of milk?'),
            ('A recipe for banana bread requires 0.0 ripe bananas, 1 eggs, 2 cups of flour, and 1 cups of sugar. '
            'Ada has 3 ripe bananas, 4 eggs, 5 cups of flour, and 6 cups of sugar. '
            'How many loaves of banana bread can she make with the ingredients she has?'),
            ('Ada has a total of $0.85 in dimes and quarters. If there are sİx times as many dimes as quarters, '
            'how many coins does Ada have in her collection?'),
            'The ratio of boys to girls in a class is 1:2. If there are 21 students in the class, how many gİrls are there?',
        )
        for q in questions:
            with self.subTest(question=q):
                self.assertEqual(full.quality(doc(q, 'return 2'))[1], 'unresolved')

    def test_stock_source_order_uses_eligible_replacement_across_row_groups(self):
        questions = [SEATS, 'How many oranges are in the basket?', SEATS, SEATS, SEATS]
        bodies = ['return 99', 'return 3', 'return 217', 'return 7*31', 'return 31*7']
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / 'fixture.parquet'
            table = pa.table({'question': questions, 'code': ['def simple_math_problem():\n    ' + b for b in bodies]})
            pq.write_table(table, file, row_group_size=2)
            winners, evidence = full._elections(str(file), full._identity(file))
        expected = doc(SEATS, 'return 7*31')
        winner = winners[full.family_key(SEATS)]
        self.assertEqual(winner, (2, full._document_key(*(m['content'] for m in expected['messages'])), full.doc_key(expected)))
        self.assertEqual(evidence['replacements_after_initial_reject'], 1)
        self.assertEqual(evidence['eligible_rows_in_repeated_groups'], 3)
