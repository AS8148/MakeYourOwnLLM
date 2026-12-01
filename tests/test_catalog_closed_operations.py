import unittest
from unittest.mock import patch

from approved_catalog_contracts import magicoder_bounded_disagreement
from approved_mbpp_full_contracts import full_contradiction
from approved_mbpp_remaining_normal import normal_contradiction
from approved_metamath_inverse import inverse_operation
from scripts.data_audit.catalog_contracts import direct_contract, price_contract
from v28_magicoder_closed import closed_magicoder_contract, keep_closed_magicoder
from v28_magicoder_complement import keep_remaining_magicoder
from v28_metamath_closed import math_contract
from v28_positive_contracts import check_examples, parsed


def conversation(prompt, answer):
    return {'messages': [{'role': 'user', 'content': prompt}, {'role': 'assistant', 'content': answer}]}


MARKERS = (
    'If Mr. Mason initially had 4 markers in his classroom and now has 24 markers after purchasing new '
    'boxes of markers, where each box contains 5 markers, how many new boxes did Mr. Mason buy?'
)
MARKERS_ANSWER = (
    'Mr. Mason now has 24 markers, so he bought 24 - 4 = 20 new markers.\n'
    'Each box contains 5 markers, so Mr. Mason bought 20 / 5 = 4 new boxes.\n'
    'Therefore, Mr. Mason bought 4 new boxes.\n#### 4\nThe answer is: 4'
)
CALENDAR = '''You are tasked with creating a Python function that determines whether a given year is a leap year or not. A leap year is a year that is exactly divisible by 4, except for years that are exactly divisible by 100 but not by 400. For example, the year 1600 was a leap year, but the years 2100, 2200, and 2300 were not.

Write a Python function `is_leap(y)` that takes an integer `y` as input and returns `True` if the year is a leap year, and `False` otherwise.

The function should adhere to the following rules:
- If the year is divisible by 4, it is a leap year, unless:
  - The year is divisible by 100 but not by 400, in which case it is not a leap year.

You should implement the function according to the following signature:
```python
def is_leap(y):
    # Your implementation
```

Example:
```python
print(is_leap(1600)) # Output: True
print(is_leap(2100)) # Output: False
```'''
CALENDAR_ANSWER = '''```python
def is_leap(y):
    return y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)
```'''
STRING = '''You are tasked with creating a Python function that replaces a placeholder `<CITY>` in a given string with a user-provided name. The function should also check if a specific substring is present in the modified string and return a boolean value based on the presence of the substring.

Write a Python function `has_city` that takes three parameters:
- `text` (string): A string containing the placeholder `<CITY>`.
- `city` (string): The name to replace the placeholder `<CITY>` in the `text`.
- `term` (string): The substring to check for in the modified string.

The function should replace the `<CITY>` placeholder in the `text` with the provided `city`, and then check if the `term` is present in the modified string. If the `term` is present, the function should return `True`; otherwise, it should return `False`.

Example:
```python
has_city("A <CITY> trip", "Oslo", "Oslo") # Output: True
has_city("A <CITY> trip", "Rome", "Oslo") # Output: False
```'''
STRING_ANSWER = '''```python
def has_city(text, city, term):
    result = text.replace("<CITY>", city)
    return term in result
```'''


class ClosedOperations(unittest.TestCase):
    def test_bounded_mean_rejects_wrong_claims_but_not_unproved_code(self):
        prompt = '''Complete `mean`. The result should be a number between 0 and 10, inclusive.
Function Signature:
```python
def mean(x):
    pass
```

Input:
- `x`: A list of integers. The length of the list is always 2.

Output:
- Return a single value within the interval [0-10].

Example:
```python
mean([4, 6]) => {claimed}
mean([0, 2]) => 1
```'''
        answer = '```python\ndef mean(x):\n    return sum(x) / len(x)\n```'
        for claimed in ('6', '11'):
            with self.subTest(claimed=claimed):
                doc = conversation(prompt.format(claimed=claimed), answer)
                self.assertEqual(magicoder_bounded_disagreement(doc), ((([4, 6],), claimed, '5'),))
        single_example = prompt.format(claimed=6).replace('\nmean([0, 2]) => 1', '')
        self.assertEqual(magicoder_bounded_disagreement(conversation(single_example, answer)),
                         ((([4, 6],), '6', '5'),))
        self.assertIsNone(magicoder_bounded_disagreement(conversation(prompt.format(claimed=5), answer)))
        self.assertIsNone(magicoder_bounded_disagreement(conversation(
            prompt.format(claimed=11).replace('mean([0, 2])', 'mean([0])'), answer)))
        self.assertIsNone(magicoder_bounded_disagreement(conversation(
            prompt.format(claimed=11), answer.replace('sum(x) / len(x)', 'sum(x) / 2'))))

    def test_single_price_verifies_explicit_multiplication_and_labels(self):
        prompt = ('John buys 3 t-shirts that cost $x each.  He also buys $50 in pants.  How much does he spend?\n'
                  'If we know the answer to the above question is 110, what is the value of unknown variable x?')
        answer = ('John buys 3 t-shirts that cost $x each, so the total cost of the t-shirts is 3*x.\n'
                  'He also buys $50 in pants.\n'
                  'The total amount he spends is the sum of the cost of the t-shirts and the cost of the pants: 3*x + $50.\n'
                  'We are given that the total amount he spends is $110, so we can write: 3*x + $50 = $110.\n'
                  'Subtracting $50 from both sides, we get: 3*x = $60.\n'
                  'Dividing both sides by 3, we get: x = $20.\n'
                  'The value of x is $20.\n#### 20\nThe answer is: 20')
        self.assertEqual(price_contract(prompt, answer), (3, '50', '110', '20'))
        revised = answer.replace('so the total cost of the t-shirts is 3*x.',
                                 'which means he spends 3*x dollars on t-shirts.').replace(
                                     'he spends is $110', 'spent is $110').replace(
                                         'the cost of the t-shirts and the cost of the pants',
                                         'the amount spent on t-shirts and pants')
        self.assertEqual(price_contract(prompt, revised), (3, '50', '110', '20'))
        self.assertIsNone(price_contract(prompt, revised.replace('3*x = $60', '4*x = $60')))
        self.assertIsNone(price_contract(prompt, revised.replace('The answer is: 20', 'The answer is: 21')))

    def test_two_prices_checks_commutative_restatement(self):
        prompt = ('Alex is going food shopping. If he buys 3 apples for $2 each and 4 oranges for $x each, '
                  'how much does he spend?\n'
                  'If we know the answer to the above question is 18, what is the value of unknown variable x?')
        answer = ('Alex buys 3 apples for $2 each, so the cost of the apples is 3 * $2 = $6.\n'
                  'He also buys 4 oranges for $x each, so the cost of the oranges is 4 * $x = $4x.\n'
                  'The total amount he spends is the sum of the cost of the apples and the cost of the oranges: $6 + $4x.\n'
                  'We are given that the total amount he spends is $18, so we can write: $6 + $4x = $18.\n'
                  'Simplifying the left side, we get: $4x + $6 = $18.\n'
                  'Subtracting $6 from both sides, we get: $4x = $12.\n'
                  'Dividing both sides by $4, we get: x = $3.\n'
                  'The value of x is $3.\n#### 3\nThe answer is: 3')
        self.assertEqual(price_contract(prompt, answer), (4, '6', '18', '3'))
        for wrong in ('$4x - $6 = $18', '$4x + $5 = $18', '$4x + $6 = $17'):
            with self.subTest(wrong=wrong):
                self.assertIsNone(price_contract(prompt, answer.replace('$4x + $6 = $18', wrong)))

    def test_raffle_checks_each_form_of_retained_share(self):
        prompt = ('Tim won a $x raffle. He gave away 20% to his friend. How much did he keep?\n'
                  'If we know the answer to the above question is 80, what is the value of unknown variable x?')
        for explanation, wrong in (
            ('gave away 0.2*x dollars.\n'
             'The amount he kept is the remaining amount after giving away 0.2*x dollars, which is 100% - 20% = 80% of x.',
             ('after giving away 0.2*x', 'after giving away 0.3*x')),
            ('gave away 0.2x.\n'
             'The amount he kept is the difference between the total amount he won and the amount he gave away: x - 0.2x = 0.8x.',
             ('x - 0.2x = 0.8x', '0.2x - x = 0.8x')),
            ('kept 100% - 20% = 80% of the money.\nThe amount he kept is 80% of x, or 0.8x.',
             ('or 0.8x', 'or 0.2x')),
        ):
            with self.subTest(explanation=explanation):
                answer = ('Tim won a $x raffle.\nHe gave away 20% of it to his friend, which means he '
                          f'{explanation}\nWe are given that the amount he kept is $80, so we can write: 0.8*x = 80.\n'
                          'Dividing both sides by 0.8, we get: x = 100.\n'
                          'The value of x is 100.\n#### 100\nThe answer is: 100')
                self.assertEqual(inverse_operation(conversation(prompt, answer)), ('fraction_retained', (20, '80'), '100'))
                self.assertIsNone(inverse_operation(conversation(prompt, answer.replace(*wrong))))
                self.assertIsNone(inverse_operation(conversation(prompt, answer.replace('by 0.8,', 'by 0.2,'))))

    def test_direct_dialogue_checks_every_claim_and_requires_every_turn(self):
        prompt = 'What is 169/169.'
        unit = ('169/169 is a fraction where the numerator and denominator are equal, making it equal to 1. '
                'Any non-zero number divided by itself equals 1.')
        remainder_prompt = 'What is the remainder when 17 is divided by 3.'
        remainder = ('When 17 is divided by 3, the result is 5 with a remainder of 2. \n\n'
                     'This is because 3 times 5 equals 15, and 17 minus 15 equals 2, which is the remainder.')
        first = conversation(prompt, unit)
        second = conversation(remainder_prompt, remainder)
        document = {'messages': first['messages'] + second['messages']}
        self.assertEqual(direct_contract(document), [('arithmetic', '169/169', '1'), ('remainder', 17, 3, 2)])
        self.assertEqual(document['messages'][3]['content'], remainder)
        for bad_turn in (
            conversation(prompt, unit.replace('169/169', '170/170')),
            conversation('What is 0/0.', unit.replace('169/169', '0/0')),
            conversation(prompt, unit.replace('itself equals 1', 'itself equals 2')),
            conversation(remainder_prompt, remainder.replace('result is 5', 'result is 4')),
            conversation(remainder_prompt, remainder.replace('5 equals 15', '5 equals 14')),
            conversation(remainder_prompt, remainder.replace('15 equals 2', '15 equals 3')),
            conversation('Why do people use remainders?', 'They are useful in calendars.'),
        ):
            with self.subTest(bad_turn=bad_turn):
                self.assertIsNone(direct_contract({'messages': document['messages'] + bad_turn['messages']}))

    def test_mbpp_contradiction_lookups_include_earlier_gates(self):
        for intent, reference, fixture, full_tag, normal_tag in (
            ('accept the strings which contains all vowels',
             'def f(x):\n    if len(set(x).intersection("AEIOUaeiou")) >= 5:\n'
             "        return 'accepted'\n    else:\n        return 'not accepted'",
             "assert f('aeiou') == 'accepted'", 'vowel_categories', 'vowel_categories'),
            ('check if the triangle is valid or not',
             'def f(a,b,c):\n    total=a+b+c\n    if total == 180:\n'
             '        return True\n    else:\n        return False',
             'assert f(60,60,60) == True', 'admits_zero_angle', 'admits_zero_angle'),
            ('left rotate the string',
             'def f(s,d):\n    result=s[d:]+s[0:d]\n    return result',
             "assert f('abcd',2) == 'cdab'", None, 'rotation_does_not_wrap_distance'),
        ):
            with self.subTest(intent=intent):
                record = conversation(f'Write a function to {intent}.\nYour code should pass this test:\n{fixture}',
                                      f'```python\n{reference}\n```')
                self.assertEqual(full_contradiction(record), full_tag)
                self.assertEqual(normal_contradiction(record), normal_tag)

    def test_checked_math_equations_units_conclusion_and_labels(self):
        self.assertEqual(math_contract(conversation(MARKERS, MARKERS_ANSWER)), ('replenishment_by_fixed_pack', (20, 4)))
        for change, prompt, answer in (
            ('ambiguous pack size', MARKERS.replace('where each box contains', 'with'), MARKERS_ANSWER),
            ('reversed subtraction', MARKERS, MARKERS_ANSWER.replace('24 - 4', '4 - 24')),
            ('wrong unit', MARKERS, MARKERS_ANSWER.replace('4 new boxes.', '4 new pens.', 1)),
            ('wrong conclusion subject', MARKERS, MARKERS_ANSWER.replace('Therefore, Mr. Mason', 'Therefore, Mr. Smith')),
            ('disagreeing final labels', MARKERS, MARKERS_ANSWER.replace('The answer is: 4', 'The answer is: 5')),
        ):
            with self.subTest(change=change):
                self.assertIsNone(math_contract(conversation(prompt, answer)))

    def test_closed_calendar_requires_all_residue_classes(self):
        positive = conversation(CALENDAR, CALENDAR_ANSWER)
        self.assertEqual(closed_magicoder_contract(positive), ('gregorian_residue_classes', 400))
        self.assertTrue(keep_closed_magicoder(positive, positive))
        self.assertFalse(keep_remaining_magicoder(positive, positive))
        wrong = conversation(CALENDAR, CALENDAR_ANSWER.replace('and (y % 100 != 0 or y % 400 == 0)', 'and y % 400 == 0'))
        self.assertIsNone(closed_magicoder_contract(wrong))  # The incorrect rule still passes both displayed examples.
        self.assertFalse(keep_closed_magicoder(wrong, wrong))
        self.assertTrue(keep_remaining_magicoder(wrong, wrong))
        extra_leap_year = conversation(CALENDAR, CALENDAR_ANSWER.replace('\n```', ' or y % 400 == 201\n```'))
        self.assertIsNone(closed_magicoder_contract(extra_leap_year))
        nonperiodic = conversation(CALENDAR, CALENDAR_ANSWER.replace('return ', 'return y > 0 and '))
        self.assertIsNone(closed_magicoder_contract(nonperiodic))

    def test_magicoder_reads_answer_only_for_supported_prompt(self):
        ordinary = conversation('Write a Python function that adds two numbers.', CALENDAR_ANSWER)
        with patch('v28_magicoder_closed.FENCE') as fence:
            self.assertIsNone(closed_magicoder_contract(ordinary))
            fence.fullmatch.assert_not_called()
        for prompt, answer in ((CALENDAR, CALENDAR_ANSWER), (STRING, STRING_ANSWER)):
            with self.subTest(prompt=prompt[:75]):
                unfenced = conversation(prompt, answer.removeprefix('```python\n').removesuffix('\n```'))
                self.assertIsNone(closed_magicoder_contract(unfenced))
                self.assertFalse(keep_closed_magicoder(unfenced, unfenced))

    def test_calendar_rejects_unsupported_constructs_even_when_unreachable(self):
        valid_dead_branch = CALENDAR_ANSWER.replace('    return ', '    if False:\n        x = 4\n    return ')
        self.assertEqual(closed_magicoder_contract(conversation(CALENDAR, valid_dead_branch)),
                         ('gregorian_residue_classes', 400))
        for bad_code in (
            '    if False:\n        break\n',
            '    if False:\n        __debug__ = True\n',
            '    if False:\n        pass\n',
            '    if False and unknown():\n        return None\n',
            '    if False:\n        return 2 ** 3\n',
            '    if False:\n        return missing\n',
        ):
            with self.subTest(bad_code=bad_code):
                row = conversation(CALENDAR, CALENDAR_ANSWER.replace('    return ', bad_code + '    return '))
                self.assertIsNone(closed_magicoder_contract(row))
                self.assertFalse(keep_closed_magicoder(row, row))
                self.assertTrue(keep_remaining_magicoder(row, row))

    def test_fixture_check_validates_dead_and_short_circuited_code(self):
        examples = [('f', (0,), 0), ('f', (1,), 1)]
        for fragment in ('if False:\n        continue', 'if False and f():\n        return 0'):
            with self.subTest(fragment=fragment):
                body = parsed(f'def f(x):\n    {fragment}\n    return x').body
                self.assertIsNone(check_examples(body[0], examples))
        for source in ('def f(x, x):\n    return x', 'def f(__debug__):\n    return 0'):
            self.assertIsNone(check_examples(parsed(source).body[0], examples))
        body = parsed('def f(x):\n    z = [v for v in [x]]\n    if not z:\n        return 4\n    return z[0]').body
        self.assertEqual(check_examples(body[0], examples), (True, 2, 1))

    def test_string_fixtures_are_not_substitutes_for_the_operation(self):
        positive = conversation(STRING, STRING_ANSWER)
        self.assertEqual(closed_magicoder_contract(positive), ('literal_replace_membership', 2))
        only_matches_fixtures = conversation(STRING, STRING_ANSWER.replace('term in result', 'term == city'))
        self.assertIsNone(closed_magicoder_contract(only_matches_fixtures))
