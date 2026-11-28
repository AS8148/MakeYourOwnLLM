"""Independent controls for chronology contracts and frozen-parser repairs."""

from fractions import Fraction as F
import unittest

from scripts.data_audit.tinygsm_full import quality
from scripts.data_audit.tinygsm_other_residual import refine_other
from scripts.data_audit.tinygsm_other_sequences import refine_sequences, sequence_claim
from tasks.eval_suite import render_python_math_question


_UNRESOLVED = ('no_closed_contract', 'unresolved')


def document(question, expression):
    return {'messages': [{'role': 'user', 'content': render_python_math_question(question)},
                         {'role': 'assistant', 'content': f'```python\ndef solution():\n    return {expression}\n```'}]}


def sequence(question, expression):
    return refine_sequences(document(question, expression), _UNRESOLVED)


class Sequences(unittest.TestCase):
    def test_cash_note_cannot_hide_an_unparsed_flow(self):
        q = ('Jade had $15. She spent $3 on a notebook and lost 5 dollars. Then, she received $12 '
             'for her birthday. How much money does Jade have now?')
        self.assertIsNone(sequence_claim(q))
        self.assertEqual(sequence_claim(q.replace(' and lost 5 dollars', ''))[1], 24)

    def test_motion_subset_and_untargeted_trip(self):
        q = 'Alice walked 3 miles in 1 hour and then ran 6 miles in 1 hour. How far did Alice walk?'
        repro = document(q, '3+6')
        self.assertEqual(quality(repro, residual=True), _UNRESOLVED)
        self.assertEqual(refine_other(repro, _UNRESOLVED), ('other_travel_distance', 'reject'))
        self.assertEqual(refine_other(document(q.replace('Alice walk?', 'Alice travel?'), '3+6'), _UNRESOLVED)[1], 'computed_agreement')
        self.assertEqual(refine_other(document(q.replace('ran 6', 'traveled 6'), '3+6'), _UNRESOLVED), _UNRESOLVED)

    def test_company_profit_binds_business(self):
        q = "If a company's revenue is $100 and its expenses are $20, how much profit did Bob make?"
        repro = document(q, '100-20')
        self.assertEqual(quality(repro, residual=True), _UNRESOLVED)
        self.assertEqual(refine_other(repro, _UNRESOLVED), _UNRESOLVED)
        self.assertEqual(refine_other(document(q.replace('Bob', 'it'), '100-20'), _UNRESOLVED)[1], 'computed_agreement')
        unit = 'A company sold 100 units of a product at $9 each. If the cost to produce one unit is $6, how much profit did Bob make?'
        self.assertEqual(refine_other(document(unit, '100*(9-6)'), _UNRESOLVED), _UNRESOLVED)
        self.assertEqual(refine_other(document(unit.replace('Bob', 'it'), '100*(9-6)'), _UNRESOLVED)[1], 'computed_agreement')

    def test_bank_requires_account_not_personal_total(self):
        q = 'Ann had $100 in her bank account. She withdrew $20 from her bank account. How much money does Ann have now?'
        repro = document(q, '100-20')
        self.assertEqual(quality(repro, residual=True), _UNRESOLVED)
        self.assertEqual(refine_other(repro, _UNRESOLVED), _UNRESOLVED)
        self.assertEqual(sequence(q, '100-20'), _UNRESOLVED)
        bank = 'John has $200 in his account. He deposits $50 and then withdraws $100. Later, he deposits $150 and then withdraws $80. What is his current balance?'
        self.assertEqual(sequence(bank, '200+50-100+150-80'), ('other_cash_sequence_account', 'computed_agreement'))
        self.assertIsNone(sequence_claim(bank.replace('current balance', 'savings account balance')))
        self.assertIsNone(sequence_claim(bank.replace('he deposits $150', 'Jane deposits $150')))

    def test_rectangle_entity_identity(self):
        q = 'The perimeter of a rectangle is 26 cm. The width of a rectangle is 2 cm less than twice the length. What is the area of the rectangle?'
        repro = document(q, '5*8')
        self.assertEqual(quality(repro, residual=True), _UNRESOLVED)
        self.assertEqual(refine_other(repro, _UNRESOLVED), _UNRESOLVED)
        self.assertEqual(refine_other(document(q.replace('width of a rectangle', 'width of the rectangle'), '5*8'), _UNRESOLVED)[1], 'computed_agreement')

    def test_cash_wallet_multiple_explicit_flows(self):
        q = 'Jade had $15. She spent $3 on a notebook and $7 on a hoodie. Then, she received $12 for her birthday. How much money does Jade have now?'
        self.assertEqual(sequence(q, '15-3-7+12'), ('other_cash_sequence_wallet', 'computed_agreement'))
        self.assertEqual(sequence(q, '15-3+12'), ('other_cash_sequence_wallet', 'reject'))
        self.assertIsNone(sequence_claim(q.replace('Jade had', 'Jade has')))
        self.assertIsNone(sequence_claim(q.replace('And $7', 'and $7').replace('and $7', 'and €7')))
        self.assertIsNone(sequence_claim(q.replace('she received', 'he received')))

    def test_stop_scopes_derive_different_answers(self):
        q = 'A car travels 180 miles in 3 hours, then stops for a 30-minute break. After the break, the car travels another 120 miles in 2 hours. '
        entire = q + 'What is the average speed, in miles per hour, of the car for the whole trip?'
        moving = q + 'What is its average moving speed in miles per hour?'
        self.assertEqual(sequence(entire, '300/(5+30/60)'), ('other_stop_elapsed_speed', 'computed_agreement'))
        self.assertEqual(sequence(moving, '300/5'), ('other_stop_moving_speed', 'computed_agreement'))
        self.assertEqual(sequence(q + 'What is the total elapsed time in minutes?', '(3+2)*60+30'), ('other_stop_elapsed_time', 'computed_agreement'))
        self.assertEqual(sequence(q + 'What is the total moving time in minutes?', '(3+2)*60'), ('other_stop_moving_time', 'computed_agreement'))
        self.assertIsNone(sequence_claim(q + 'What is its average speed in miles per hour?'))
        self.assertIsNone(sequence_claim(entire.replace('the car travels another', 'the train travels another')))
        self.assertIsNone(sequence_claim(moving.replace('miles per hour', 'kilometers per hour')))
        self.assertIsNone(sequence_claim(q.replace('30-minute break', 'break') + 'What is its average moving speed in miles per hour?'))
        self.assertIsNone(sequence_claim(q + 'What is the total driving time in minutes?'))

    def test_round_trip_requires_explicit_same_path_length(self):
        q = "A car travels from city A to city B at an average speed of 60 km/h. On the way back, the car encounters traffic and its average speed is reduced to 40 km/h for the same distance. If the round trip between City A and City B took 10 hours, what is the distance between the two cities (assume the distance is the same in both directions)?"
        self.assertEqual(sequence_claim(q)[1], F(240))
        self.assertIsNone(sequence_claim(q.replace('for the same distance', 'on a longer route')))
        self.assertIsNone(sequence_claim(q.replace('between City A and City B', 'between City A and City C')))


    def test_ellipses_inherit_only_the_previous_bound_motion(self):
        q = 'John runs 5 miles per hour for the first 2 hours then slows down to 4 miles per hour for the next 3 hours. How far does John run in total?'
        self.assertEqual(refine_other(document(q, '5*2 + 4*3'), _UNRESOLVED)[1], 'computed_agreement')
        self.assertEqual(refine_other(document(q.replace('slows down to', 'walks at'), '5*2'), _UNRESOLVED)[1], 'computed_agreement')
        self.assertEqual(refine_other(document(q.replace('slows down to', 'travels at'), '5*2 + 4*3'), _UNRESOLVED), _UNRESOLVED)
        self.assertEqual(refine_other(document(q.replace('slows down to', 'Sam runs at'), '5*2 + 4*3'), _UNRESOLVED), _UNRESOLVED)
        self.assertEqual(refine_other(document(q.replace('4 miles per hour', '4 km/h'), '5*2 + 4*3'), _UNRESOLVED), _UNRESOLVED)
        jog = 'Monica jogged for 30 minutes at a speed of 6 km/h. How far did she run?'
        self.assertEqual(refine_other(document(jog, '6/2'), _UNRESOLVED)[1], 'computed_agreement')

    def test_explicit_equal_route_average_from_speed_or_time(self):
        q = 'A cyclist goes from point A to point B, which is 60 miles away, at a speed of 15 miles per hour. He returns to point A using the same route, at a speed of 10 miles per hour. What is his average speed during the entire journey?'
        self.assertEqual(sequence(q, '120/(60/15 + 60/10)'), ('other_return_route_average_speed', 'computed_agreement'))
        self.assertEqual(sequence(q, '(15+10)/2'), ('other_return_route_average_speed', 'reject'))
        for old, new in (('the same route', 'a different route'), ('returns to point A', 'returns to point C'),
                         ('He returns', 'She returns'), ('10 miles per hour', '10 kilometers per hour')):
            self.assertIsNone(sequence_claim(q.replace(old, new)))
        train = 'A train traveling from A to B takes 3 hours to cover a distance of 180 kilometers. The train returns from B to A, taking 4 hours to cover the same distance. What is the average speed of the train?'
        self.assertEqual(sequence(train, '360/(3+4)'), ('other_return_route_average_speed', 'computed_agreement'))
        self.assertIsNone(sequence_claim(train.replace('4 hours', '240 minutes')))
        self.assertEqual(sequence_claim(train.replace('4 hours', '240 minutes').replace('of the train?', 'of the train in km/h?'))[1], F(360, 7))
        self.assertIsNone(sequence_claim(train.replace('The train returns', 'The bus returns')))


if __name__ == '__main__':
    unittest.main()
