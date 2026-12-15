"""Regression controls for additional independent TinyGSM proofs."""

import unittest
from fractions import Fraction as F

from scripts.data_audit.tinygsm_other_age import age_claim
from scripts.data_audit.tinygsm_other_geometry import geometry_claim, geometry_vector
from scripts.data_audit.tinygsm_other_money import money_claim
from scripts.data_audit.tinygsm_other_residual import other_evidence, refine_other
from scripts.data_audit.tinygsm_other_travel import travel_claim
from scripts.data_audit.tinygsm_other_units import unit_claim
from scripts.data_audit.tinygsm_static_numeric import numeric_return
from scripts.data_audit.tinygsm_static_other import (
    NonNumericReturn,
    extended_numeric_return,
)
from tasks.eval_suite import render_python_math_question


def program(*lines, prefix=''):
    fn = 'def solution():\n    ' + '\n    '.join(lines)
    return f'```python\n{prefix}{fn}\n```'


def evidence(prompt, *lines, reason='no_closed_contract', prefix=''):
    return other_evidence(prompt, program(*lines, prefix=prefix), reason)


class OtherContracts(unittest.TestCase):
    def test_cylindrical_dimensions_are_not_a_rectangular_volume(self):
        q = 'A cylindrical tank measures 10 cm by 4 cm by 4 cm. What is its volume?'
        self.assertIsNone(geometry_claim(q))
        self.assertEqual(geometry_claim(q.replace('cylindrical', 'rectangular'))[1], 160)

    def test_wallet_possessor_binds_debits(self):
        q = 'Ann had $40 in her wallet. He spent $10 on lunch. How much money does Ann have left?'
        self.assertIsNone(money_claim(q))
        self.assertEqual(money_claim(q.replace('He spent', 'She spent'))[1], 30)

    def test_implicit_time_units_are_rounded_after_conversion(self):
        q = 'A car travels at 60 km/h. How long will it take to travel 10 km? Round to one decimal place.'
        self.assertEqual(evidence(q, 'return 10'), ('other_travel_duration', 'unit_ambiguous'))
        self.assertEqual(evidence(q, 'return 12'), ('other_travel_duration', 'wrong'))
        self.assertEqual(evidence(q, 'return .2'), ('other_travel_duration', 'literal_agreed'))

    def test_ages_bind_both_people_to_time(self):
        q = 'In five years, Kayla will be three times as old as Max. If Max is currently seven years old, how old is Kayla?'
        self.assertEqual(age_claim(q)[1], 31)
        self.assertEqual(evidence(q, 'return 3*(7+5)-5')[1], 'agreed')
        self.assertEqual(evidence(q, 'return 3*7+5')[1], 'wrong')
        q = 'In 8 years, Sarah will be 3 times the age that Jack is currently. If Jack is currently 12 years old, how old is Sarah now?'
        self.assertEqual(age_claim(q)[1], 28)
        self.assertIsNone(age_claim(q.replace('how old is Sarah now?', 'how old are they now?')))
        self.assertIsNone(age_claim('Ada is 3 times older than Bea. Bea is 10 years old. How old is Ada?'))
        self.assertIsNone(age_claim('Five years ago, Ann was twice as old as Bo. Bo is 2 years old. How old is Ann now?'))
        self.assertIsNone(age_claim('In 5 years, Ann will be currently 12 years old. How old is Ann now?'))
        self.assertIsNone(age_claim("Ann is 9 years old. What will be Ann's age?"))
        self.assertIsNone(age_claim('Ann is 9 years old and Bea is 10 years old. What will be the sum of their ages?'))

    def test_future_sum_and_bounded_return(self):
        q = 'Emily and Jack are best friends. Emily is 7 years old and Jack is 10 years old. In how many years will their combined age be 35 years old?'
        self.assertEqual(age_claim(q)[1], 9)
        block = ['years = 0', 'age = 17', 'while age < 35:', '    years += 1', '    age += 2', 'return years']
        self.assertEqual(evidence(q, *block), ('other_age_years_until', 'agreed'))
        block[4] = '    age += 1'
        self.assertEqual(evidence(q, *block)[1], 'wrong')
        self.assertIsNone(extended_numeric_return(program('while True:', '    pass', 'return 9')))

    def test_geometry_unit_binding_and_inverse(self):
        q = 'A rectangular room has a length of 8 meters and a width of 5 meters. What is the area of the room in square meters?'
        self.assertEqual(geometry_claim(q)[1], 40)
        self.assertIsNone(geometry_claim(q.replace('5 meters', '5 feet')))
        self.assertIsNone(geometry_claim(q.replace('square meters', 'square feet')))
        self.assertIsNone(geometry_claim(q.replace('of the room', 'of the garden')))
        inverse = 'The area of a square is 25 square meters. What is the perimeter of the square?'
        self.assertEqual(evidence(inverse, 'return 4 * (25**0.5)')[1], 'agreed')
        self.assertEqual(evidence(inverse, 'return 4 * sqrt(25)', prefix='from math import sqrt\n')[1], 'agreed')
        self.assertIsNone(geometry_claim(inverse.replace('25', '26')))
        self.assertIsNone(geometry_claim('A rectangle has a perimeter of 60 cm and an area of 180 square centimeters. What are its dimensions?'))

    def test_rectangular_dimensions_resolve_both_axes(self):
        q = 'The perimeter of a rectangle is 26 cm. If the width is 2 cm less than twice the length, what is the area of the rectangle?'
        self.assertEqual(geometry_claim(q)[1], 40)
        self.assertIsNone(geometry_claim(q.replace('2 cm less', '2 feet less')))
        self.assertIsNone(geometry_claim(q.replace('twice the length', 'twice the width')))
        q = 'The width of a rectangle is 11 centimeters and the length is 7 centimeters. What is the area of the rectangle?'
        self.assertEqual(geometry_claim(q)[1], 77)

    def test_right_triangle_and_round_solid(self):
        q = 'A right triangle has legs measuring 3 cm and 4 cm. What is its hypotenuse?'
        self.assertEqual(evidence(q, 'return (3**2 + 4**2)**0.5')[1], 'agreed')
        self.assertIsNone(geometry_claim(q.replace('4 cm', '4 meters')))
        cylinder = 'A cylindrical container has a radius of 5 cm and a height of 12 cm. What is the volume of the container in cubic centimeters (use π = 3.14)?'
        self.assertEqual(geometry_claim(cylinder)[1], 942)
        self.assertIsNone(geometry_claim(cylinder.replace('the volume', 'the surface area')))

    def test_symbolic_pi_and_explicit_rounding(self):
        q = 'A circle has a radius of 2 cm. What is its area?'
        self.assertEqual(evidence(q, 'import math', 'return math.pi * 2**2'), ('other_geometry_circle_area', 'agreed'))
        self.assertEqual(evidence(q, 'return 3.14 * 2**2')[1], 'pi_approximation')
        self.assertEqual(evidence(q + ' Use 3.14 for pi.', 'return 3.14 * 2**2')[1], 'agreed')
        self.assertEqual(evidence(q + ' Round to the nearest tenth.', 'from math import pi', 'return round(4*pi, 1)')[1], 'agreed')
        self.assertEqual(evidence(q + ' Round to the nearest tenth.', 'from math import pi', 'return 4*pi')[1], 'wrong')
        midpoint = 'A triangle has a base of 3 cm and a height of 3 cm. What is its area, to the nearest integer?'
        self.assertEqual(evidence(midpoint, 'return 4')[1], 'rounding_ambiguous')

    def test_multi_output_is_diagnostic_only(self):
        q = 'A rectangle has a length of 8 cm and a width of 5 cm. What is its perimeter and area?'
        self.assertEqual(geometry_vector(q), (26, 40))
        self.assertEqual(evidence(q, 'return [2*(8+5), 8*5]'), ('other_geometry_vector', 'vector_agrees'))
        self.assertEqual(evidence(q, 'return 2*(8+5)')[1], 'scalar_component_agrees')
        self.assertEqual(evidence(q, 'return 8*5, 2*(8+5)')[1], 'vector_unconfirmed')
        doc = {'messages': [{'content': render_python_math_question(q)}, {'content': program('return 26, 40')}]}
        self.assertEqual(refine_other(doc, ('no_closed_contract', 'unresolved')), ('no_closed_contract', 'unresolved'))

    def test_travel_elapsed_units_and_averages(self):
        q = 'A car drives at 60 miles per hour for the first 2 hours, then at 48 miles per hour for the next hour. What is its average speed?'
        self.assertEqual(travel_claim(q)[1], 56)
        self.assertIsNone(travel_claim(q.replace('average speed', 'speed')))
        self.assertIsNone(travel_claim(q.replace('48 miles per hour', '48 km/h')))
        self.assertIsNone(travel_claim(q.replace('then', 'rests for 15 minutes and then')))
        q = 'A car travels at 60 km/h. How long does it take to cover 180 km?'
        self.assertEqual(evidence(q, 'return 180/60')[1], 'agreed')
        self.assertEqual(evidence(q, 'return (180/60)*60')[1], 'unit_ambiguous')
        self.assertEqual(evidence(q[:-1] + ' in minutes?', 'return 180/60')[1], 'wrong')
        self.assertIsNone(travel_claim('A car travels 100 miles in 2 hours. How far can it travel in 5 hours?'))
        self.assertEqual(travel_claim('A train travels 160 miles in 2 hours. If it maintains the same speed, how far will it travel in 5 hours?')[1], 400)
        stages = 'A train travels 120 km at 60 km/h and then travels 120 km at 80 km/h. What is the average speed of the train?'
        self.assertEqual(travel_claim(stages)[1], F(480, 7))

    def test_travel_continuation_and_intermediate_rounding_abstain(self):
        q = 'A train travels 200 miles in 4 hours. If it continues at the same speed, how long will it take to travel 500 miles?'
        self.assertIsNone(travel_claim(q))
        self.assertEqual(travel_claim(q.replace('500 miles', 'an additional 500 miles'))[1], 10)
        q = 'A car travels at a constant speed of 60 mph. How far will it travel in 1 hour and 20 minutes?'
        self.assertEqual(evidence(q, 'return 60 * (1 + 20/60)')[1], 'agreed')
        self.assertEqual(evidence(q, 'return 60 * 1.33')[1], 'scope_ambiguous')
        q = 'A bike travels 6 miles in 25 minutes. What is the speed of the bike in miles per hour?'
        self.assertEqual(evidence(q, 'return round(6 / 0.42, 2)')[1], 'scope_ambiguous')

    def test_money_price_basis_and_tax_direction(self):
        q = 'Eva bought 4 books for $20 each. She got a 25% discount on the total purchase. She paid 10% tax on the discounted price. How much did she pay?'
        self.assertEqual(money_claim(q)[1], 66)
        self.assertEqual(money_claim(q.replace('discounted price', 'original price'))[1], 68)
        self.assertIsNone(money_claim(q.replace('discounted price', 'total purchase')))
        self.assertIsNone(money_claim('John bought a dozen donuts that cost $2.10 each, and a pizza that costs $9.45. How much did John spend in total?'))
        self.assertIsNone(money_claim('Alex bought 4 books for $25 each. He then bought 3 times as many books at $30 each. How much did Alex spend in total?'))
        self.assertIsNone(money_claim('John bought a bag of apples that cost $4 each. How much did he spend?'))
        self.assertIsNone(money_claim('A jacket costs $80 and is on sale for 20%. What is the sale price?'))
        self.assertIsNone(money_claim('Ann had $40 in her bank account. She withdrew $15 from her savings account. How much money does she have now?'))
        wallet = 'Ann had $45 in her wallet. She bought 3 notebooks for $7 each and a pencil for $3. How much money does she have left?'
        self.assertEqual(money_claim(wallet)[1], 21)
        self.assertIsNone(money_claim(wallet.replace('wallet', 'bank account')))

    def test_money_stages_and_currency_direction(self):
        q = 'A jacket is originally $80. After a 25% discount followed by a 10% discount, what is the final price?'
        self.assertEqual(money_claim(q)[1], 54)
        self.assertEqual(evidence(q, 'return round(80 * 0.75 * 0.9, 2)')[1], 'agreed')
        overtime = 'John earns $20 per hour for the first 30 hours in a week, and $30 for each additional hour. If he works for 40 hours in a week, how much total money does John earn?'
        self.assertEqual(money_claim(overtime)[1], 900)
        self.assertIsNone(money_claim(overtime.replace('40 hours in a week', '40 hours in a day')))
        profit = "If a company's revenue is $500,000 and its expenses are $350,000, what is its profit?"
        self.assertEqual(money_claim(profit)[1], 150000)
        exchange = 'Alex has 50 Canadian dollars. 10 US dollars equals 12.5 Canadian dollars. How many US dollars will he get?'
        self.assertEqual(money_claim(exchange)[1:3], (40, 'USD'))
        self.assertIsNone(money_claim(exchange.replace('How many US dollars', 'How many euros')))

    def test_money_price_menu_and_exchange_haircut(self):
        price = 'Emily buys 10 apples and 4 oranges. Apples cost $0.50 each and oranges cost $2.50 each. How much did Emily spend?'
        self.assertEqual(money_claim(price)[:2], ('other_purchase_menu_total', F(15)))
        self.assertIsNone(money_claim(price.replace('and 4 oranges', 'and 4 pears')))
        sale = 'A store has a sale where everything is 25% off. If an item originally costs $40, what is the sale price?'
        self.assertEqual(money_claim(sale)[1], 30)
        exchange = 'Sarah has 150 pesos from her trip to Mexico. Normally 20 pesos is worth 1 dollar, but the money exchange at the bank will only give Sarah 60% of the official exchange rate. How many dollars does Sarah get?'
        self.assertIsNone(money_claim(exchange))
        forward = 'Rachel exchanged 500 Canadian dollars. Normally, 1 Canadian dollar is worth 0.80 US dollars, but the airport money exchange only gave Rachel 50% of the official exchange rate. How much money did Rachel receive in US dollars?'
        self.assertEqual(money_claim(forward)[1], 200)
        self.assertIsNone(money_claim(forward.replace('gave Rachel', 'gave another')))

    def test_measurement_conversion_requires_dimensional_agreement(self):
        self.assertEqual(unit_claim('Convert 3 hours and 20 minutes to minutes.')[1], 200)
        self.assertEqual(unit_claim('How many meters are in 2 miles?')[1], F('3218.688'))
        self.assertIsNone(unit_claim('How many meters are in 2 hours?'))
        self.assertIsNone(unit_claim('How many days are in 3 months?'))
        clock = 'A train departs at 11:20 PM and arrives at 1:10 AM the next day. How many minutes does the trip take?'
        self.assertEqual(unit_claim(clock)[1], 110)
        self.assertIsNone(unit_claim(clock.replace(' the next day', '')))

    def test_bounded_range_path_and_chained_assignment(self):
        q = 'How many days are in 10 weeks?'
        loops = ['days = 0', 'for week in range(1, 11):', '    days += 7', 'result = total = days', 'return result']
        self.assertEqual(evidence(q, *loops)[1], 'agreed')
        self.assertIsNone(extended_numeric_return(program(*loops, 'range = 5')))
        self.assertIsNone(extended_numeric_return(program(*[line.replace('11', '1000000') for line in loops])))

    def test_extended_reader_retains_distinct_source_scope(self):
        ordinary = program('return 3 + 4')
        expected = numeric_return(ordinary)
        self.assertEqual(expected.actual, 7)
        self.assertEqual(extended_numeric_return(ordinary), expected)

        unicode_comment = program('# café', 'return 3 + 4')
        self.assertIsNone(numeric_return(unicode_comment))
        self.assertEqual(extended_numeric_return(unicode_comment), expected)

    def test_actual_delivery_is_checked(self):
        q = 'The perimeter of a square is 32 cm. What is the area of the square?'
        self.assertEqual(evidence(q, 'perimeter = 32', 'area = (perimeter/4)**2', 'area', 'return area', reason='square_area')[1], 'agreed')
        self.assertEqual(evidence(q, 'area = (32/4)**2', 'return None', reason='square_area')[1], 'wrong')
        self.assertEqual(evidence(q, 'area = (32/4)**2', 'display = f"{area:.2f} square cm"', 'return area', reason='square_area')[1], 'agreed')
        self.assertEqual(evidence(q, 'return f"{64} square cm"', reason='square_area')[1], 'unsupported_return')
        self.assertIsNone(extended_numeric_return(program('ignored = f"{unknown()}"', 'return 64')))
        self.assertIsNone(extended_numeric_return(program('unknown', 'return 64')))
        self.assertIsNone(extended_numeric_return(program('return math.sqrt(64)', 'math = 8', prefix='import math\n')))
        self.assertIs(extended_numeric_return(program('area = 64', 'pass')), NonNumericReturn.NONE)

    def test_legacy_oracle_float_shadow_is_not_enough(self):
        q = 'If 6 apples cost $2.40, how much do 15 apples cost?'
        self.assertEqual(evidence(q, 'return (2.4/6)*15', reason='scalar_oracle')[1], 'one_ulp_roundoff')
        self.assertEqual(evidence(q, 'return (2.4*15)/6', reason='scalar_oracle')[1], 'agreed')
        self.assertEqual(evidence(q, 'return 6', reason='scalar_oracle')[1], 'literal_agreed')
        doc = {'messages': [{'content': render_python_math_question(q)}, {'content': program('return 120')}]}
        self.assertEqual(refine_other(doc, ('scalar_oracle', 'computed_agreement')), ('scalar_oracle', 'computed_agreement'))


if __name__ == '__main__':
    unittest.main()
