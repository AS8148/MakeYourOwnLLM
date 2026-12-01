"""Synthetic whole-chat fixtures for the SmolTalk arithmetic selectors."""
from copy import deepcopy
import unittest

from approved_smol_worked import keep_smoltalk_worked
from scripts.data_audit.catalog_contracts import keep_smoltalk_direct


def conversation(*turns):
    return {'messages': [
        {'role': role, 'content': content}
        for prompt, answer in turns
        for role, content in (('user', prompt), ('assistant', answer))
    ]}


WELL = (
    'If a snail is at the bottom of a 21-foot well, and each day it climbs up 6 feet, '
    'but at night, it slips back 2 feet. How many days will it take for the snail to reach the top of the well?'
)
WELL_ANSWER = (
    "To solve this problem, we need to understand the pattern of the snail's movement. "
    'During the day, it climbs up 6 feet, and at night, it slips back 2 feet. '
    'So, the net progress the snail makes each day is 6 feet up minus 2 feet down, which equals 4 feet.\n\n'
    "However, on the final day of climbing, the snail won't slip back 2 feet because it will have reached "
    "the top of the well and won't be able to slip back.\n\n"
    'So, to find the number of days it takes for the snail to reach the top, we first subtract the final '
    "day's climb from the total height of the well. This leaves us with the distance the snail needs "
    'to cover at the rate of 4 feet per day.\n\n'
    "The total height of the well is 21 feet. If we subtract the final day's climb of 6 feet from this, "
    'we get 21 - 6 = 15 feet. This 15-foot distance is what the snail needs to cover at the rate of '
    '4 feet per day, slipping back each night. Since 15 feet at 4 feet per day will take 4 days, '
    "and we still need to account for the final day's climb, the total number of days it will take "
    'the snail to reach the top of the well is 4 + 1 = 5 days.'
)
DISTRIBUTION = (
    'Emily has 1,225.20 dollars in her bank that she wants to give equally to her 3 children. '
    'What is the total amount of money that each child receives if first she gives 12.5% '
    'of the money (153.15 dollars) to her grandkids?'
)
DISTRIBUTION_ANSWER = (
    'Initially, Emily has 1,225.20 dollars. She gives 12.5% of this amount, which is 153.15 dollars, '
    'to her grandkids. To find out how much money is left after giving 153.15 dollars to the grandkids, '
    'we need to subtract this amount from the initial amount. So, 1,225.20 - 153.15 = 1,072.05 dollars.\n\n'
    'Now, Emily wants to divide this remaining amount equally among her 3 children. '
    'To find out how much each child will get, we divide 1072.05 dollars by 3.\n\n'
    '1,072.05 / 3 = 357.35 dollars.\n\nSo, each child will receive 357.35 dollars.'
)
REMAINDER = (
    'What is the remainder when 23 is divided by 5?',
    'When 23 is divided by 5, the result is 4 with a remainder of 3. '
    'This is because 5 times 4 equals 20, and 23 minus 20 equals 3, which is the remainder.',
)
CONJUGATE = (
    'What is the result of multiplying the numerator and denominator of -2/5 '
    'by the conjugate of its denominator over itself?'
)
CONJUGATE_ANSWER = (
    'Since 5 is real, its complex conjugate is 5. '
    'Multiplying the fraction by 5/5 multiplies both its numerator and its denominator by 5: '
    '(-2/5) * (5/5) = -10/25.'
)
UNIT = (
    'What is 25/25?',
    '25/25 is a fraction where the numerator and denominator are equal, making it equal to 1. '
    'Any non-zero number divided by itself equals 1.',
)
IDENTITY = 'What is the value of the expression 25/25 * (-2/5)?'
IDENTITY_ANSWER = (
    'Since 25/25 equals 1, multiplying it by -2/5 does not change the value of -2/5. '
    'Therefore, the value of the expression 25/25 * (-2/5) is simply -2/5. '
    'This illustrates the identity property of multiplication, where multiplying any value by 1 '
    'leaves the value unchanged.'
)


class SmolTalkAudit(unittest.TestCase):
    def test_worked_well_distribution_and_remainder_stay_one_original(self):
        document = conversation((WELL, WELL_ANSWER), (DISTRIBUTION, DISTRIBUTION_ANSWER), REMAINDER)
        original = deepcopy(document)
        self.assertTrue(keep_smoltalk_worked(document, None))
        self.assertFalse(keep_smoltalk_direct(document, None))
        self.assertEqual(document, original)

    def test_well_checks_completed_nights_and_intermediate_claims(self):
        for old, new in (
            ('down, which equals 4 feet', 'down, which equals 3 feet'),
            ('21 - 6 = 15 feet', '21 - 6 = 14 feet'),
            ('4 feet per day will take 4 days', '4 feet per day will take 3 days'),
            ('4 + 1 = 5 days', '4 + 1 = 6 days'),
        ):
            with self.subTest(claim=new):
                document = conversation((WELL, WELL_ANSWER.replace(old, new)), REMAINDER)
                self.assertFalse(keep_smoltalk_worked(document, None))

    def test_distribution_checks_prompt_gift_and_intermediate_claims(self):
        for prompt, answer in (
            (DISTRIBUTION.replace('153.15 dollars', '153.14 dollars'), DISTRIBUTION_ANSWER),
            (DISTRIBUTION, DISTRIBUTION_ANSWER.replace('She gives 12.5%', 'She gives 12.4%')),
            (DISTRIBUTION, DISTRIBUTION_ANSWER.replace('= 1,072.05 dollars', '= 1,072.04 dollars')),
            (DISTRIBUTION, DISTRIBUTION_ANSWER.replace('1072.05 dollars by 3', '1072.05 dollars by 4')),
        ):
            with self.subTest(prompt=prompt, answer=answer):
                document = conversation((DISTRIBUTION, DISTRIBUTION_ANSWER), (prompt, answer))
                self.assertFalse(keep_smoltalk_worked(document, None))

    def test_conjugation_requires_correct_real_conjugate_and_component_scaling(self):
        document = conversation((CONJUGATE, CONJUGATE_ANSWER), UNIT, (IDENTITY, IDENTITY_ANSWER))
        self.assertTrue(keep_smoltalk_worked(document, None))
        self.assertFalse(keep_smoltalk_direct(document, None))
        for old, new in (
            ('its complex conjugate is 5', 'it has no complex conjugate'),
            ('its denominator by 5:', 'its denominator by 5/5:'),
            ('= -10/25.', '= -2/5.'),
        ):
            with self.subTest(claim=new):
                document = conversation((CONJUGATE, CONJUGATE_ANSWER.replace(old, new)), UNIT,
                                        (IDENTITY, IDENTITY_ANSWER))
                self.assertFalse(keep_smoltalk_worked(document, None))
                self.assertFalse(keep_smoltalk_direct(document, None))

    def test_identity_checks_its_factor_echo_and_result_without_becoming_worked(self):
        document = conversation(UNIT, (IDENTITY, IDENTITY_ANSWER))
        self.assertTrue(keep_smoltalk_direct(document, None))
        self.assertFalse(keep_smoltalk_worked(document, None))
        for old, new in (
            ('Since 25/25 equals 1', 'Since 25/5 equals 1'),
            ('multiplying it by -2/5', 'multiplying it by 2/5'),
            ('does not change the value of -2/5', 'does not change the value of 2/5'),
            ('25/25 * (-2/5) is simply', '25/25 * (2/5) is simply'),
            ('is simply -2/5', 'is simply 2/5'),
        ):
            with self.subTest(claim=new):
                document = conversation(UNIT, (IDENTITY, IDENTITY_ANSWER.replace(old, new)))
                self.assertFalse(keep_smoltalk_direct(document, None))
                self.assertFalse(keep_smoltalk_worked(document, None))


if __name__ == '__main__':
    unittest.main()
