"""Unit tests for `scripts.data_audit.reviewed_sft` GSM8K, TinyGSM, and MBPP rules."""

import os
import unittest
from collections import Counter
from hashlib import sha256
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from nanochat.datapipe import doc_key, sha256_file
from scripts.data_audit import reviewed_sft as rules
from scripts.data_audit.reviewed_sft_mbpp_rules import reference_reason
from scripts.data_v1_filters import sft_partition
from tasks.eval_suite import render_python_math_question
from tasks.gsm8k import GSM8K
from tasks.mbpp import MBPP


def gsm(question, answer):
    return GSM8K.get_example(SimpleNamespace(ds=[{'question': question, 'answer': answer}]), 0)


def tiny(question, body):
    return {'messages': [
        {'role': 'user', 'content': render_python_math_question(question)},
        {'role': 'assistant', 'content': '```python\ndef solution():\n    ' + body.replace('\n', '\n    ') + '\n```'},
    ]}


def mbpp_row(question, code, *tests, setup=''):
    return {'text': 'Write a function to ' + question,
            'code': code, 'test_list': list(tests or ('assert f(4) == True',) * 3), 'test_setup_code': setup}


def mbpp_doc(row):
    return MBPP.get_example(SimpleNamespace(rows=[row]), 0)


class ReviewedSFTRules(unittest.TestCase):
    def test_gsm_requires_closed_assertive_native_equality(self):
        question = 'What is the total?'
        prefix = 'The step gives 8 x 4 = <<7*4=28>>28'
        for answer, rejected in (
            (prefix + '.\n#### 53', True),
            ('The step gives 8 - 4 = <<7 - 4=3>>3.\n#### 53', True),
            (prefix + '.\nThen the subtotal is 32.\n#### 53', False),
            (prefix + '.\n#### 32', False),
            ('The note wrote “' + prefix + '.”\n#### 53', False),
            (prefix + ' + 4.\n#### 53', False),
            (prefix.replace('8 x 4', '8 x 5') + '.\n#### 53', False),
            (prefix.replace('7*4=28>>28', '4*8=32>>32') + '.\n#### 53', False),
            ('The amount is 10 plus\n' + prefix.removeprefix('The step gives ') + '.\n#### 53', False),
            ('We estimate 8 / 3 = <<7/3=2.3333>>2.3333.\n#### 53', False),
        ):
            with self.subTest(answer=answer):
                original = gsm(question, answer)
                self.assertEqual(rules.gsm8k_reason(original) is not None, rejected)
                self.assertEqual(original, gsm(question, answer))
        self.assertIsNone(rules.gsm8k_reason(gsm('Which error is in the work shown?', prefix + '.\n#### 53')))

    def test_reservation_remains_a_hard_train_boundary(self):
        for i in range(1_000):
            doc = gsm(f'What did the birds bring? example_{i}', '#### 4')
            if sft_partition(doc) == 'holdout':
                break
        else:
            self.fail('missing representative reserved family')
        self.assertFalse(rules.keep_gsm8k(doc))
        prompt = doc['messages'][0]['content']
        self.assertFalse(rules.keep_tinygsm(tiny(prompt, 'return 4')))
        self.assertFalse(rules.keep_mbpp({'messages': [
            {'role': 'user', 'content': prompt}, {'role': 'assistant', 'content': 'unscored'},
        ]}))

    def test_tiny_interface_abstains_on_coercible_and_unknown_returns(self):
        question = 'A question outside the closed proof grammars.'
        for body, reason in (
            ('a = [2, 3]\nb = a\na = 7\nreturn b', 'tiny_returned_local_noncoercible'),
            ('x = []\nfor i in range(2):\n    x = [i]\nreturn x', 'tiny_dual_noncoercible'),
            ('x = "three"\nif 1:\n    x = "1,200"\nreturn x', 'tiny_dual_noncoercible'),
            ('if 0:\n    return 1', 'tiny_dual_noncoercible'),
            (repr('doc' * 200) + '\nx = (2, 3)\nif 1:\n    return x', 'tiny_dual_noncoercible'),
            ('x = "١_٢"\nreturn x', None),
            ('x = "1e1_0"\nreturn x', None),
            ('x = "NaN"\nreturn x', None),
            ('x = b"unsupported"\nreturn x', None),
            ('x = "not a number"\nx = 7\nreturn x', None),
            ('x = "not a number"\nif 1:\n    x = 7\nreturn x', None),
            ('x = "1" + "oops"\nreturn x', None),
            ('return float("not a number")', None),
            (repr('doc' * 200) + '\nreturn (solution.__doc__,) if True else 0', None),
            ('return 4\nif False:\n    yield 7', 'tiny_entry'),
            ('return 4\nbreak', 'tiny_entry'),
        ):
            with self.subTest(body=body[:50]):
                self.assertEqual(rules.tinygsm_reason(tiny(question, body)), reason)

    def test_tiny_closed_contracts_and_ambiguities(self):
        candidates = (
            ('A book has 70 pages. If Mira reads 10 pages per day, how many days does it take her to finish the book?', 7, 11, 'daily_reading_duration'),
            ('The ratio of boys to girls in a class is 2:3. If there are 8 boys in the class, how many girls are there?', 12, 8, 'known_part_ratio'),
            ('A recipe uses 2/3 cups of milk to make 8 cookies. How many cups of milk are needed to make 6 cookies?', 0.5, 2, 'closed_recipe_yield'),
            ('The sum of three consecutive integers is 12. What is the smallest integer?', 3, 11, 'consecutive_endpoint'),
            ('There are 3 consecutive odd numbers with a sum of -3. Find the largest number?', 1, -1, 'explicit_parity_endpoint'),
            ('A rectangle has an area of 238 square centimeters and a length of 17 cm. What is its width in cm?', 14, 17, 'other_geometry_width'),
            ('A rectangle has a length of 19 yd and a perimeter of 86 yards. What is its width?', 24, 13, 'other_geometry_width'),
            ('Mira is 16 years old. Alex is 3 years younger than Mira. How old is Alex?', 13, 19, 'named_age'),
            ('Student: Mira has 6 marbles. Alex has 4 more marbles than Mira. How many marbles do Mira and Alex have together?',
             16, 10, 'named_count_total'),
        )
        for question, correct, wrong, family in candidates:
            with self.subTest(family=family):
                self.assertIsNone(rules.tinygsm_reason(tiny(question, f'return {correct}')))
                self.assertEqual(rules.tinygsm_reason(tiny(question, f'return {wrong}')), family)
        kept = (
            ('A book has 71 pages. If Mira reads 10 pages per day, how many days does it take her to finish the book?', 'return 7'),
            ('A book has 70 pages. If Mira reads 10 pages per day, how many days does it take Ana to finish the book?', 'return 42'),
            ('There are 3 consecutive numbers with a sum of -3. Find the largest number?', 'return 20'),
            ('The sum of three consecutive odd integers is 12. What is the smallest integer?', 'return 3'),
            ('A rectangle has a length of 19 yd and a perimeter of 86 yards. What is its width?', 'return 72'),
            ('Someone has 6 marbles. Alex has 10 marbles. How many marbles do they have together?', 'return 4'),
            ('A rectangle has an area of 238 square centimeters and a length of 17 cm. What is its width in cm?', 'return helper()'),
            ('The sum of three consecutive integers is 12. What is the smallest integer?', 'return 3.000002'),
        )
        for question, body in kept:
            with self.subTest(question=question, body=body):
                self.assertIsNone(rules.tinygsm_reason(tiny(question, body)))

    def test_explicit_parity_waits_for_fitted_train_selection(self):
        wrong = tiny('There are 3 consecutive odd numbers with a sum of -3. Find the largest number?', 'return -1')
        old_semantic_defect = tiny('The sum of three consecutive integers is 12. What is the smallest integer?', 'return 11')
        self.assertEqual(sft_partition(wrong), 'train')
        self.assertEqual(sft_partition(old_semantic_defect), 'train')
        self.assertTrue(rules.keep_tinygsm_fitted_pool(wrong))
        self.assertEqual(rules.tinygsm_reason(wrong), 'explicit_parity_endpoint')
        self.assertFalse(rules.keep_tinygsm_fitted_pool(old_semantic_defect))

    def test_mbpp_calibrates_prime_and_signed_gcd(self):
        prime = mbpp_row('check if an integer is prime.', 'def f(n):\n    return not (n % 2)',
                         'assert f(2) == True', 'assert f(9) == False', 'assert f(5) == True')
        self.assertEqual(reference_reason(prime), 'prime_predicate')
        self.assertIsNone(reference_reason(dict(prime, text='Write a function to find the next prime number.')))
        self.assertIsNone(reference_reason(dict(prime, test_list=['assert f(2) == True'])))
        self.assertIsNone(reference_reason(dict(prime, test_setup_code='def f(n): return n == 2')))
        gcd = mbpp_row('calculate the greatest common divisor (GCD) of two integers using recursion.',
                       'def f(a,b):\n    lo = min(a,b)\n    hi = max(a,b)\n    if lo == 0:\n        return hi\n    elif lo == 1:\n        return 1\n    else:\n        return f(lo, hi % lo)',
                       *('assert f(18,6) == 6', 'assert f(20,5) == 5', 'assert f(5,3) == 1'))
        self.assertEqual(reference_reason(gcd), 'signed_gcd')
        self.assertIsNone(reference_reason(dict(gcd, text=gcd['text'].replace('two integers', 'two positive integers'))))
        self.assertIsNone(reference_reason(dict(gcd, code=gcd['code'].replace('min(a,b)', 'min(abs(a),abs(b))').replace('max(a,b)', 'max(abs(a),abs(b))'))))

    def test_mbpp_binds_triangle_labels_without_using_degenerate_examples(self):
        labels = 'Acute-angled Triangle', 'Right-angled Triangle', 'Obtuse-angled Triangle'
        source = ('def f(a,b,c):\n    x,y,z = a*a,b*b,c*c\n'
                  '    if z == x+y or y == x+z:\n        return "Right-angled Triangle"\n'
                  '    return "Acute-angled Triangle"')
        triangle = mbpp_row('determine the type of triangle from the given sides.', source,
                            f'assert f(1,1,2) == {labels[2]!r}', f'assert f(4,4,5) == {labels[0]!r}',
                            f'assert f(3,4,5) == {labels[1]!r}')
        self.assertEqual(reference_reason(triangle), 'first_side_right_angle')
        self.assertIsNone(reference_reason(dict(triangle, test_list=[f'assert g(4,4,5) == {labels[0]!r}'] * 3)))
        for prompt in ('remove similar rows from a tuple matrix.', 'calculate the perimeter of a parallelogram.'):
            self.assertIsNone(reference_reason(mbpp_row(prompt, source, *triangle['test_list'])))

    def test_mbpp_provenance_rejects_hidden_fixture_collisions_and_bad_pins(self):
        from pyarrow import Table
        from pyarrow.parquet import write_table

        original = mbpp_row('check whether an integer is a perfect square.', 'def f(n):\n    return n == 4')
        collision = dict(original, test_setup_code='f = lambda n: True')
        other = dict(original, code='def f(n):\n    return n == 4 or n == 9')
        with TemporaryDirectory() as directory:
            root = Path(directory) / 'task_data' / 'google-research-datasets--mbpp' / 'full'
            pins = {}
            for split, row in [('train', original), ('prompt', collision), ('validation', other)]:
                path = root / split / '00000.parquet'
                path.parent.mkdir(parents=True)
                write_table(Table.from_pylist([row]), path)
                pins[split] = (1, sha256_file(path))
            with patch.object(rules, '_MBPP_PINS', pins), patch.dict(os.environ, NANOCHAT_BASE_DIR=directory):
                self.assertIsNone(rules.mbpp_reason(mbpp_doc(original), base=directory))
                self.assertEqual(rules.mbpp_reason(mbpp_doc(other), base=directory), 'zero_square_boundary')
                self.assertEqual(sft_partition(mbpp_doc(other)), 'train')
                self.assertTrue(rules.keep_mbpp(mbpp_doc(original)))
                self.assertFalse(rules.keep_mbpp(mbpp_doc(other)))
                (root / 'train' / '00000.parquet').write_bytes(b'different upstream material')
                self.assertIsNone(rules.mbpp_reason(mbpp_doc(other), base=directory))
                with self.assertRaisesRegex(RuntimeError, 'checksum-pinned'):
                    rules.keep_mbpp(mbpp_doc(other))
                (root / 'train' / '00000.parquet').unlink()
                with self.assertRaisesRegex(RuntimeError, 'checksum-pinned'):
                    rules.keep_mbpp(mbpp_doc(other))


@unittest.skipUnless(os.environ.get('CS433_REVIEWED_PINNED_CACHE'), 'set an explicit cache root for publisher parity')
class PinnedSFTParity(unittest.TestCase):
    def test_gsm_pinned_train_receipt(self):
        import numpy as np
        from pyarrow.parquet import read_table

        path = Path(os.environ['CS433_REVIEWED_PINNED_CACHE']) / 'task_data/openai--gsm8k/main/train/00000.parquet'
        self.assertEqual(sha256_file(path), 'ea82612ea9582142387730c793eb67d3b12849002bc0b7fa6f8efafa7351419d')
        rows = read_table(path, columns=['question', 'answer']).to_pylist()
        eligible = []
        for i in np.random.default_rng(42).permutation(len(rows)):
            document = GSM8K.get_example(SimpleNamespace(ds=rows), i)
            if sft_partition(document) == 'train':
                eligible.append(rules.gsm8k_reason(document))
        for _ in range(2):
            Random(1337).shuffle(eligible)
        self.assertEqual(len(eligible), 7125)
        self.assertEqual(Counter(eligible[:356]), {None: 356})
        self.assertEqual(Counter(eligible[356:]), {None: 6767, 'gsm_same_context_contradiction': 2})

    def test_mbpp_pinned_v2_membership(self):
        base = Path(os.environ['CS433_REVIEWED_PINNED_CACHE'])
        self.assertTrue(rules.mbpp_provenance_ready(base))
        originals = rules._approved_mbpp_rows(base)
        self.assertEqual(len(originals), 474)
        retained = []
        proved = Counter()
        for row in originals.values():
            doc = mbpp_doc(row)
            if sft_partition(doc) == 'train':
                reason = rules.mbpp_reason(doc, base=base)
                if reason is None:
                    retained.append(doc_key(doc))
                else:
                    proved[reason] += 1
        self.assertEqual(sum(proved.values()), 57)
        self.assertEqual(proved['prime_predicate'], 1)
        self.assertEqual(proved['signed_gcd'], 1)
        self.assertEqual(proved['first_side_right_angle'], 1)
        for _ in range(2):
            Random(1337).shuffle(retained)
        sets = (retained[18:], retained[:18])
        self.assertEqual([len(s) for s in sets], [348, 18])
        self.assertEqual([sha256(('\n'.join(sorted(s)) + '\n').encode()).hexdigest() for s in sets], [
            '9a0018dcdb47e4cb2a4b28784d8917a814da5f2804a24ac48f5bc59677281c2a',
            'b6cb8e99801fa57dc4552669d20e6279ac872235fdfee5312f01487885ec60d5',
        ])


if __name__ == '__main__':
    unittest.main()
