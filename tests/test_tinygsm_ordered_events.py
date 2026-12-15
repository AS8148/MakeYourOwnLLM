import unittest
from fractions import Fraction as F

from scripts.data_audit.tinygsm_full import family_key, quality
from scripts.data_audit.tinygsm_quantity_proofs import quantity_claim, quantity_evidence
from scripts.data_audit.tinygsm_retrace_overlay import quality as v9_quality
from tasks.eval_suite import render_python_math_question


def program(expr):
    return f'```python\ndef solution():\n    return {expr}\n```'


def doc(question, expr):
    return {'messages': [{'role': 'user', 'content': render_python_math_question(question)},
                         {'role': 'assistant', 'content': program(expr)}]}


class OrderedEvents(unittest.TestCase):
    def grade(self, q, expression, expected):
        self.assertEqual(quantity_evidence(q, program(expression), events=True)[1], expected)

    def test_less_only_dispatch_and_impossible_owned_count(self):
        q = 'Raja has 4 less apples than Lyra. If Lyra has 10 apples, how many apples does Raja have?'
        self.assertEqual(v9_quality(doc(q, '10-4')), ('named_count_chain', 'computed_agreement'))
        self.assertEqual(v9_quality(doc(q, '-6')), ('named_count_chain', 'reject'))
        self.assertEqual(v9_quality(doc(q.replace('4 less', '44 less'), '10-44')),
                         ('impossible_ordered_count_premise', 'reject'))
        direction = q.replace('how many apples does Raja have?', 'how many more apples does Raja have than Lyra?')
        self.assertEqual(v9_quality(doc(direction, '-4')), ('named_count_difference', 'unresolved'))
        more = 'Lyra owns 50 more apples than Raja. If Lyra owns 30 apples, '
        for ask, reason in (('how many apples does Mira own?', 'named_count_chain'),
                            ('how many apples do Lyra and Mira own together?', 'named_count_total')):
            self.assertEqual(v9_quality(doc(more + ask, '-20')), (reason, 'unresolved'))

    def test_v9_literal_ellipsis_through_local_aliases(self):
        d = doc('What is 10 times 3?', '30')
        assistant = d['messages'][1]
        assistant['content'] = '```python\ndef solution():\n    x = ...\n    y = x\n    x = 30\n    return y\n```'
        self.assertEqual(v9_quality(d), ('no_numeric_result', 'reject'))
        assistant['content'] = assistant['content'].replace('    return y', '    y = 30\n    return y')
        self.assertNotEqual(v9_quality(d), ('no_numeric_result', 'reject'))
        assistant['content'] = '```python\ndef solution():\n    x = ...\n    y = x\n    return unknown(y)\n```'
        self.assertNotEqual(v9_quality(d), ('no_numeric_result', 'reject'))

    def test_count_graph_inverts_links_without_reordering_roles(self):
        q = ('Fiona has seven more beads than Idris. Idris has three times as many beads as Jules. '
             'If Fiona has 43 beads, how many beads does Jules have?')
        self.assertEqual(quantity_claim(q, events=True).expected, 12)
        self.grade(q, '(43 - 7) / 3', 'agreed')
        self.grade(q.replace('seven more', 'seven fewer'), '(43 - 7) / 3', 'ambiguous')
        self.grade(q.replace('43 beads', '49 beads'), '(43 - 7) / 3', 'wrong')
        self.grade(q.replace('beads does Jules', 'books does Jules'), '(43 - 7) / 3', 'unsupported_prompt')
        self.grade(q.replace('43 beads', '43 bead'), '(43 - 7) / 3', 'unsupported_prompt')
        self.assertNotEqual(family_key(q), family_key(q.replace('Jules have', 'Idris have')))

    def test_same_names_inconsistent_graph_unbound_counts_and_timing_abstain(self):
        q = 'Mira has twice as many dolls as Nils. Nils has 7 dolls. How many dolls does Mira have?'
        self.grade(q.replace('Nils', 'Mira'), '7 * 2', 'ambiguous')
        self.grade(q.replace('Nils has 7 dolls.', 'Mira has 15 dolls.'), '7 * 2', 'ambiguous')
        self.grade(q.replace('Nils has 7 dolls.', 'Mira has 14 dolls. Nils has 8 dolls.'), '7 * 2', 'ambiguous')
        self.grade(q.replace('Nils has 7 dolls.', 'Nils has three times as many dolls as Seema.'), '7 * 2', 'ambiguous')
        self.grade(q.replace('Nils has 7 dolls.', 'Nils has 7 dolls today.'), '7 * 2', 'unsupported_prompt')
        self.grade(q.replace('Nils', 'Nİls'), '7 * 2', 'unsupported_prompt')
        half = q.replace('twice', '1/2').replace('7 dolls', '9 dolls')
        self.grade(half, '9 // 2', 'ambiguous')
        self.grade(half.replace('1/2', '1/0'), '0', 'unsupported_prompt')

    def test_group_totals_distinguish_joint_target_and_direction(self):
        q = 'Mira has twice as many dolls as Nils. Together, they have 39 dolls. How many dolls does Nils have?'
        self.grade(q, '39 / 3', 'agreed')
        self.grade(q.replace('Nils have', 'Mira have'), '39 / 3', 'wrong')
        q = ('Mira has twice as many dolls as Nils. Nils has 7 dolls. '
             'How many fewer dolls does Nils have than Mira?')
        self.grade(q, '2 * 7 - 7', 'agreed')
        self.grade(q.replace('fewer', 'more'), '2 * 7 - 7', 'ambiguous')
        joint = q.replace('How many fewer dolls does Nils have than Mira?', 'How many dolls do Mira and Nils have together?')
        self.grade(joint, '3 * 7', 'agreed')
        self.grade(joint.replace('Mira and Nils', 'Mira and Mira'), '3 * 7', 'unsupported_prompt')
        self.grade(joint.replace('have together', 'own together'), '3 * 7', 'unsupported_prompt')

    def test_ordered_fraction_references_original_remaining_or_unknown(self):
        q = ("Ruth has 72 beads. She gave 1/3 of them to Isaac and then donated 1/4 of Ruth's remaining beads to Noor. "
             'How many beads does Ruth have left?')
        self.grade(q, '72 * (1 - 1/3) * (1 - 1/4)', 'ambiguous')  # Exact rational agreement, binary-float drift.
        self.grade(q, '(72 - 72/3) * (1 - 1/4)', 'agreed')
        self.grade(q.replace('remaining', 'original'), '(72 - 72/3) * (1 - 1/4)', 'wrong')
        self.grade(q.replace("of Ruth's remaining beads", 'of them'), '72 * (1 - 1/3) * (1 - 1/4)', 'ambiguous')
        self.grade(q.replace('remaining beads', 'remaining books'), '72 * (1 - 1/3) * (1 - 1/4)', 'unsupported_prompt')
        self.grade(q.replace('72 beads', '70 beads'), 'round(70 * (1 - 1/3) * (1 - 1/4))', 'ambiguous')
        self.grade(q.replace('to Isaac', 'to Ruth'), '72 * (1 - 1/3) * (1 - 1/4)', 'unsupported_prompt')
        self.grade(q.replace('to Noor', 'to her'), '72 * (1 - 1/3) * (1 - 1/4)', 'unsupported_prompt')
        money = ('Ruth has $34.99. She spent 1/4 of it on a book. She spent 1/2 of her remaining money on a pen. '
                 'How much money does Ruth have left?')
        self.grade(money, 'round(34.99 * .75 * .5, 2)', 'ambiguous')
        q = ("Ruth has 48 beads. She gave 12 beads to Isaac and then donated 1/3 of Ruth's remaining beads to Noor. "
             'How many beads does Ruth have left?')
        self.grade(q, '(48 - 12) * 2 / 3', 'agreed')
        self.grade(q.replace('12 beads', '12 bead'), '(48 - 12) * 2 / 3', 'unsupported_prompt')

    def test_fractional_recipient_can_bind_later_pronoun_but_not_earlier_one(self):
        q = ('Alice has 12 apples. Alice gave 1/3 of them to Beth. She gave half of her remaining apples. '
             'How many apples does Alice have left?')
        self.grade(q, '(12 - 12/3) / 2', 'ambiguous')
        self.grade(q, '12 - 12/3', 'ambiguous')
        self.grade(q.replace('to Beth', 'to a friend'), '(12 - 12/3) / 2', 'ambiguous')
        self.grade(q.replace('to Beth', 'to her brother'), '(12 - 12/3) / 2', 'agreed')
        self.grade(q.replace('to Beth', 'to her brother').replace('She gave', 'They gave').replace('her remaining', 'their remaining'),
                   '(12 - 12/3) / 2', 'ambiguous')
        self.grade(q.replace('She gave half of her', "Alice gave half of Alice's"), '(12 - 12/3) / 2', 'agreed')
        self.grade(q.replace('She gave half of her', 'Alice gave half of her'), '(12 - 12/3) / 2', 'ambiguous')
        self.grade(q.replace('She gave half of her', 'Beth gave half of her'), '(12 - 12/3) / 2', 'unsupported_prompt')
        unambiguous_before = q.replace('Alice gave 1/3', 'She gave 1/3').replace('She gave half of her', "Alice gave half of Alice's")
        self.grade(unambiguous_before, '(12 - 12/3) / 2', 'agreed')
        self.grade(unambiguous_before.replace('does Alice', 'does she'), '(12 - 12/3) / 2', 'ambiguous')

    def test_spending_purpose_may_introduce_a_beneficiary(self):
        q = ('Alice has $24. Alice spent half of it on Beth. She spent half of her remaining money on a book. '
             'How much money does Alice have left?')
        self.grade(q, '24 / 2 / 2', 'ambiguous')
        self.grade(q.replace('on Beth', 'on a friend'), '24 / 2 / 2', 'ambiguous')
        self.grade(q.replace('on Beth', 'on a bike'), '24 / 2 / 2', 'agreed')
        self.grade(q.replace('She spent half of her', "Alice spent half of Alice's"), '24 / 2 / 2', 'agreed')

    def test_recipe_scope_distinguishes_portion_inverse_shortfall_and_fill(self):
        q = 'A recipe calls for 2 and 1/4 cups of flour. If Tessa wants to make half of the recipe, how much flour does she need?'
        self.assertEqual(quantity_claim(q, events=True).expected, F(9,8))
        self.grade(q, '(2 + 1/4) / 2', 'agreed')
        self.grade(q.replace('flour does', 'sugar does'), '(2 + 1/4) / 2', 'unsupported_prompt')
        self.grade(q.replace('does she', 'does Sven'), '(2 + 1/4) / 2', 'ambiguous')
        reverse = 'A recipe calls for 3/4 cup of flour for 1/2 of the recipe. How much flour is needed for the whole recipe?'
        self.grade(reverse, '(3/4) / (1/2)', 'agreed')
        short = 'A recipe calls for 3/4 cup of flour, but you only have 1/8 cup. How much more flour do you need?'
        self.grade(short, '3/4 - 1/8', 'agreed')
        fill = 'A recipe calls for 3/4 cup of flour. If you only have a 1/8 measuring cup, how many times do you need to fill it to get the correct amount of flour?'
        self.grade(fill, '(3/4)/(1/8)', 'agreed')
        self.grade(fill.replace('1/8 measuring', '1/5 measuring'), 'math.ceil((3/4)/(1/5))', 'ambiguous')
        self.grade(fill.replace('1/8 measuring', '0/8 measuring'), '0', 'ambiguous')
        self.grade(fill.replace('1/8 measuring', '1/0 measuring'), '0', 'unsupported_prompt')
        ratio = ('A recipe calls for 3/4 cup of flour for every 1/2 cup of milk. '
                 'If you have 2 cups of milk, how much flour do you need?')
        self.grade(ratio, '(3/4)/(1/2)*2', 'agreed')
        self.grade(ratio.replace('how much flour', 'how much milk'), '(3/4)/(1/2)*2', 'ambiguous')

    def test_half_tie_rounding_variants_abstain_without_affirming(self):
        q = ('A recipe calls for 5.35 cups of flour for every 2 cups of milk. '
             'If you have 1 cup of milk, how much flour do you need?')
        self.assertEqual(quantity_claim(q, events=True).expected, F(107, 40))
        self.grade(q, '5.35 / 2', 'agreed')
        self.grade(q, 'round(5.35 / 2, 2)', 'ambiguous')
        self.grade(q, '2.67', 'ambiguous')  # Either defensible tie convention.
        self.grade(q, '2.68', 'ambiguous')
        self.grade(q, '2.66', 'wrong')
        self.grade(q, '2.69', 'wrong')
        self.grade(q.replace('5.35', '5.354'), '2.67', 'wrong')  # 2.677 is not a tie.
        self.grade(q.replace('5.35', '5.354'), '2.68', 'ambiguous')
        self.grade(q.replace('5.35', '5.354'), 'round(5.354 / 2, 2)', 'ambiguous')

    def test_partition_and_reading_do_not_shift_time_or_color_bases(self):
        q = ('There are 48 marbles in a jar. If 1/2 of them are blue and 1/3 of the remaining marbles are green, '
             'how many green marbles are in the jar?')
        self.grade(q, '48 / 2 / 3', 'ambiguous')
        self.grade(q, '48 / 2 / 3 + 1', 'ambiguous')
        first_color = q.replace('how many green', 'how many blue')
        self.grade(first_color, '48 / 2', 'agreed')
        self.grade(first_color, '48 / 2 / 3', 'wrong')
        neither = q.replace('how many green marbles are in the jar', 'how many marbles are neither blue nor green')
        self.grade(neither, '48 - 48 / 2 - 48 / 2 / 3', 'agreed')
        self.grade(q.replace('are green', 'are blue'), '48 / 2 / 3', 'ambiguous')
        q = ('A book has 64 pages. Min read 1/4 of the book on Monday. He read 1/3 of the remaining pages on Tuesday. '
             'How many pages does Min have left to read?')
        self.grade(q, '64 * (1 - 1/4) * (1 - 1/3)', 'agreed')
        self.grade(q.replace('Monday', 'the first day'), '64 * (1 - 1/4) * (1 - 1/3)', 'ambiguous')
        self.grade(q.replace('He read', 'Zed read'), '48 - 16', 'unsupported_prompt')

    def test_legacy_color_partition_corpus_witnesses_preserve_target_scope(self):
        whole = ('There are 3,000 marbles in a jar. If 3/4 of the marbles are red and '
                 '1/3 of the remaining marbles are blue, how many blue marbles are in the jar?')
        neither = ('There are 48 pencils in a box. 2/3 of the pencils are red and '
                   '1/4 of the remaining pencils are blue. How many pencils are not red or blue?')
        self.assertEqual(quality(doc(whole, '3000 / 4 / 3'), residual=True),
                         ('explicit_remaining_partition', 'unresolved'))
        self.assertEqual(quality(doc(neither, '48 / 3 * .75'), residual=True),
                         ('explicit_remaining_partition', 'computed_agreement'))

    def test_whole_shopping_ask_not_local_subtotal_or_global_discount_assumption(self):
        q = 'Tessa bought 7 pears at $2 each and 3 books for $5 each. How much did she spend in total?'
        self.grade(q, '7*2 + 3*5', 'agreed')
        self.grade(q, '7*2', 'wrong')
        self.grade(q.replace('and 3 books', 'and 3 book'), '7*2 + 3*5', 'unsupported_prompt')
        self.grade(q.replace('in total', 'including tax'), '7*2 + 3*5', 'unsupported_prompt')
        self.grade(q.replace('How much did', 'She uses a 10% off coupon for her entire purchase. How much did'),
                   '(7*2 + 3*5) * .9', 'agreed')
        for action in ('gets', 'has'):
            ambiguous = q.replace('How much did', f'She {action} a 10% off coupon for her entire purchase. How much did')
            self.grade(ambiguous, '(7*2 + 3*5) * .9', 'ambiguous')
            self.grade(ambiguous, '7*2 + 3*5', 'ambiguous')
        self.grade(q.replace('How much did', 'She redeemed a 10% off coupon for her entire purchase. How much did'),
                   '(7*2 + 3*5) * .9', 'agreed')
        self.grade(q.replace('How much did', 'She uses a 10% off coupon for the books. How much did'),
                   '(7*2 + 3*5) * .9', 'unsupported_prompt')
        self.grade(q.replace('How much did she spend in total?', 'A cyclist runs 6 miles. How many miles did the cyclist run?'),
                   '7*2 + 3*5', 'unsupported_prompt')
        tiny_tax = q.replace('How much did', 'The store charges 8.25% sales tax. How much did')
        self.grade(tiny_tax, 'round(29*1.0825, 2)', 'ambiguous')
        self.assertEqual(quality(doc(q, '7*2 + 3*5'), quantities=True), ('no_closed_contract', 'unresolved'))
        self.assertEqual(quality(doc(q, '7*2 + 3*5'), events=True), ('direct_shopping_total', 'computed_agreement'))
