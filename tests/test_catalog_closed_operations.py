import unittest
from unittest.mock import patch

from approved_mbpp_full_contracts import full_contradiction
from approved_mbpp_remaining_normal import normal_contradiction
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
