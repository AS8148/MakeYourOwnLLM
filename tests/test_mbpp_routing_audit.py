import unittest
from unittest.mock import patch

from approved_mbpp_remaining_normal import keep_affirmative, keep_residual, normal_contradiction


ROTATION = 'Write a function to rotate a given list by specified number of items to the right direction.'
PERIMETER = 'Write a function to caluclate perimeter of a parallelogram.'
SPLICE = 'def f(values, tail, trim):\n    result = values[-tail:] + values[:-trim]\n    return result'
SPLICE_TESTS = (
    'assert f([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 3, 4) == [8, 9, 10, 1, 2, 3, 4, 5, 6]',
    'assert f([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 5, 2) == [6, 7, 8, 9, 10, 1, 2, 3, 4, 5, 6, 7, 8]',
)


def conversation(prompt, reference, first_test):
    return {'messages': [
        {'role': 'user', 'content': f'{prompt}\nYour code should pass this test:\n{first_test}'},
        {'role': 'assistant', 'content': f'```python\n{reference}\n```'},
    ]}


def routes(document, tests):
    key = tuple(message['content'] for message in document['messages'])
    with (
        patch('approved_mbpp_affirmative._fixtures', return_value={key: tests}),
        patch('nanochat.common.get_base_dir', return_value='unused'),
        patch('scripts.data_audit.mbpp_families.duplicate_documents', return_value=frozenset()),
    ):
        return keep_affirmative(document, {}), keep_residual(document, {})


class MBPPRoutingAudit(unittest.TestCase):
    def test_perimeter_rejects_product_but_preserves_side_length_sum(self):
        product_tests = (
            'assert f(10, 20) == 400', 'assert f(15, 20) == 600', 'assert f(8, 9) == 144',
        )
        product = 'def f(base, height):\n    result = 2 * (base * height)\n    return result'
        document = conversation(PERIMETER, product, product_tests[0])
        self.assertEqual(normal_contradiction(document), 'parallelogram_perimeter_uses_product')
        self.assertEqual(routes(document, product_tests), (False, False))

        sum_tests = ('assert f(10, 20) == 60', 'assert f(15, 20) == 70')
        sides = conversation(PERIMETER, 'def f(a, b):\n    return 2 * (a + b)', sum_tests[0])
        self.assertEqual(routes(sides, sum_tests), (False, True))

        area = conversation('Write a function to calculate twice the area of a parallelogram.', product, product_tests[0])
        self.assertEqual(routes(area, product_tests), (True, False))

    def test_rotation_rejects_dropped_and_repeated_elements_before_routing(self):
        for fixture in SPLICE_TESTS:
            with self.subTest(fixture=fixture):
                document = conversation(ROTATION, SPLICE, fixture)
                self.assertEqual(normal_contradiction(document), 'right_list_rotation_changes_elements')
                self.assertEqual(routes(document, SPLICE_TESTS), (False, False))

        splice = conversation('Write a function to concatenate a suffix and a prefix.', SPLICE, SPLICE_TESTS[0])
        self.assertEqual(routes(splice, SPLICE_TESTS), (True, False))

    def test_equal_length_and_same_distinct_items_do_not_prove_permutation(self):
        document = conversation(
            ROTATION, 'def f(values, n):\n    return values[-n:] + values[:1] * n',
            'assert f([1, 2, 2, 3], 2) == [2, 3, 1, 1]',
        )
        self.assertEqual(normal_contradiction(document), 'right_list_rotation_changes_elements')

    def test_length_preserving_rotation_remains_affirmative(self):
        reference = 'def f(values, n):\n    n = n % len(values)\n    return values[-n:] + values[:-n]'
        tests = ('assert f([1, 2, 2, 3], 6) == [2, 3, 1, 2]', 'assert f([0, 0, 1], 0) == [0, 0, 1]')
        document = conversation(ROTATION, reference, tests[0])
        self.assertEqual(routes(document, tests), (True, False))

    def test_rotation_requires_a_bounded_literal_fixture(self):
        for fixture in (
            'assert f(list(range(1, 11)), 3, 4) == [8, 9, 10, 1, 2, 3, 4, 5, 6]',
            f'assert f({list(range(65))}, 1, 2) == {[64, *range(63)]}',
        ):
            with self.subTest(fixture=fixture):
                self.assertIsNone(normal_contradiction(conversation(ROTATION, SPLICE, fixture)))
