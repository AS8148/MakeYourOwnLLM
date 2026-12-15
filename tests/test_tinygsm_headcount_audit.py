import unittest

from scripts.data_audit.tinygsm_full import quality
from tasks.eval_suite import render_python_math_question


def _grade(question, expression):
    return quality({'messages': [
        {'role': 'user', 'content': render_python_math_question(question)},
        {'role': 'assistant', 'content': f'```python\ndef solution():\n    return {expression}\n```'},
    ]})


class TinyGSMHeadcountAudit(unittest.TestCase):
    def test_exact_class_partitions_require_whole_students(self):
        cases = (
            (('In a school, there are 11 students in 2 classes. Each class has the same number of students. '
             'How many students are there in each class?'), '11 / 2'),
            (('There are 11 students in a class, and 1/2 of them are boys. '
             'How many girls are in the class?'), '11 * (1 - 1 / 2)'),
        )
        for question, expression in cases:
            with self.subTest(question=question):
                self.assertEqual(_grade(question, expression), ('class_partition_premise', 'reject'))

    def test_exact_class_ratio_is_inconsistent_even_when_reference_matches_fraction(self):
        prompt = ('The ratio of boys to girls in a class is 2:3. If there are {} students in the class, '
                  'how many boys are there?')
        self.assertEqual(_grade(prompt.format(24), '24 * 2 / 5'), ('class_ratio_premise', 'reject'))
        self.assertEqual(_grade(prompt.format(25), '25 * 2 / 5'), ('scalar_oracle', 'computed_agreement'))

    def test_affine_school_premise_requires_a_whole_intermediate_headcount(self):
        question = ('There are two less than three times the number of students in Elementary School as there are in '
                    'Middle School. If the number of students in Elementary is 24, '
                    'calculate the total number of students in both levels.')
        self.assertEqual(_grade(question, '24 + (24 + 2) / 3'), ('affine_student_count_premise', 'reject'))

    def test_nonexact_or_ambiguous_class_questions_are_not_premise_defects(self):
        cases = (
            (('In a class of 24 students, the ratio of boys to girls is approximately 2:3. '
             'About how many boys are in the class?'), 'round(24 * 2 / 5)'),
            (('In a school, there are 24 students in 5 classes. '
             'How many students are there on average in each class?'), '24 / 5'),
            (('In a school, there are 24 students in 5 classes. '
             'How many students are there in each class?'), '24 / 5'),
        )
        for question, expression in cases:
            with self.subTest(question=question):
                self.assertEqual(_grade(question, expression)[1], 'unresolved')

    def test_continuous_ratio_can_have_a_fractional_answer(self):
        question = 'A car travels 3 miles in 2 hours. What is its average speed in miles per hour?'
        self.assertEqual(_grade(question, '3 / 2'), ('scalar_oracle', 'computed_agreement'))
