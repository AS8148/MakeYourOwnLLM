"""Behaviour of the SFT filters named in `configs/data/sft.json`, on hand-written conversations.

`keep_gsm8k` and `keep_mbpp` (`scripts/data_audit/reviewed_sft.py`) keep a train-side catalog row
whose worked answer is consistent; `keep_tinygsm_qwen_selected`, `keep_smoltalk_py_qwen_1def_mbpp`
and `keep_magicoder_py_qwen_purebare` (`reviewed_sft_clean.py`) also require the row's doc_key
on a Qwen allowlist. Allowlists are written in a temporary directory and a stand-in tokenizer
replaces the trained one.
"""

from __future__ import annotations

import copy
import gzip
import json
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import pytest

from nanochat.datapipe import doc_key, sha256_file
from scripts.data_audit import reviewed_sft as rules
from scripts.data_audit import reviewed_sft_clean as rsc
from scripts.data_audit.reviewed_sft_clean import (
    analyze_python_synth_code,
    execute_tinygsm_solution,
    extract_python_unit_test_harness,
    sandbox_verify_python_snippet,
)
from scripts.data_audit.reviewed_sft_mbpp_rules import reference_reason
from scripts.sft_partition import sft_partition
from tasks.eval_suite import render_python_math_question
from tasks.gsm8k import GSM8K
from tasks.mbpp import MBPP


def gsm(question, answer):
    """Return the catalog GSM8K conversation of a hand-written row."""
    return GSM8K.get_example(SimpleNamespace(ds=[{"question": question, "answer": answer}]), 0)


def tiny(question, body):
    """Return a TinyGSM conversation whose answer is `solution()` with the given body."""
    return {
        "messages": [
            {"role": "user", "content": render_python_math_question(question)},
            {
                "role": "assistant",
                "content": "```python\ndef solution():\n    "
                + body.replace("\n", "\n    ")
                + "\n```",
            },
        ]
    }


def mbpp_row(question, code, *tests, setup=""):
    """Return a hand-written MBPP row with three tests by default."""
    return {
        "text": "Write a function to " + question,
        "code": code,
        "test_list": list(tests or ("assert f(4) == True",) * 3),
        "test_setup_code": setup,
    }


def mbpp_doc(row):
    """Return the catalog MBPP conversation of a row."""
    return MBPP.get_example(SimpleNamespace(rows=[row]), 0)


def train_tiny(template, body):
    """A TinyGSM conversation on the train side of the holdout, varying a suffix to find one."""
    for i in range(1000):
        document = tiny(template.format(suffix=f"(case {i})"), body)
        if sft_partition(document) == "train":
            return document
    raise AssertionError("no train-side question found")


def _find_train_partition_doc(make_doc) -> dict:
    """Return the first document `make_doc(i)` that falls on the train side of the holdout."""
    for i in range(200):
        doc = make_doc(i)
        if sft_partition(doc) == "train":
            return doc
    raise AssertionError("Could not find a train-partition document")


class _FakeTok:
    """Stand-in for the course tokenizer: one token per word, so no tokenizer file is needed."""

    def encode(self, text: str) -> list[int]:
        return list(range(len(text.split())))

    def render_conversation(self, doc: dict, max_tokens=None):
        total = sum(len(str(m["content"]).split()) for m in doc["messages"]) + 6
        return list(range(total)), [1] * total


class GSM8KFilterTests(unittest.TestCase):
    """A GSM8K answer is rejected when its calculator call contradicts the text around it."""

    def test_keeps_a_consistent_train_answer_and_rejects_a_contradicted_one(self):
        for i in range(1_000):
            question = f"Ann fills 8 boxes with 4 pens each. How many pens? (case {i})"
            kept = gsm(question, "The step gives 8 x 4 = <<8*4=32>>32.\n#### 32")
            if sft_partition(kept) == "train":
                break
        contradicted = gsm(question, "The step gives 8 x 4 = <<7*4=28>>28.\n#### 53")
        self.assertTrue(rules.keep_gsm8k(kept))
        self.assertFalse(rules.keep_gsm8k(contradicted))

    def test_gsm_requires_closed_assertive_native_equality(self):
        question = "What is the total?"
        prefix = "The step gives 8 x 4 = <<7*4=28>>28"
        for answer, rejected in (
            (prefix + ".\n#### 53", True),
            ("The step gives 8 - 4 = <<7 - 4=3>>3.\n#### 53", True),
            (prefix + ".\nThen the subtotal is 32.\n#### 53", False),
            (prefix + ".\n#### 32", False),
            ("The note wrote “" + prefix + ".”\n#### 53", False),
            (prefix + " + 4.\n#### 53", False),
            (prefix.replace("8 x 4", "8 x 5") + ".\n#### 53", False),
            (prefix.replace("7*4=28>>28", "4*8=32>>32") + ".\n#### 53", False),
            (
                "The amount is 10 plus\n" + prefix.removeprefix("The step gives ") + ".\n#### 53",
                False,
            ),
            ("We estimate 8 / 3 = <<7/3=2.3333>>2.3333.\n#### 53", False),
        ):
            with self.subTest(answer=answer):
                original = gsm(question, answer)
                self.assertEqual(rules.gsm8k_reason(original) is not None, rejected)
                self.assertEqual(original, gsm(question, answer))
        self.assertIsNone(
            rules.gsm8k_reason(gsm("Which error is in the work shown?", prefix + ".\n#### 53"))
        )

    def test_reservation_remains_a_hard_train_boundary(self):
        for i in range(1_000):
            doc = gsm(f"What did the birds bring? example_{i}", "#### 4")
            if sft_partition(doc) == "holdout":
                break
        else:
            self.fail("missing representative reserved family")
        self.assertFalse(rules.keep_gsm8k(doc))
        prompt = doc["messages"][0]["content"]
        self.assertFalse(rules.keep_tinygsm(tiny(prompt, "return 4")))
        self.assertFalse(
            rules.keep_mbpp(
                {
                    "messages": [
                        {"role": "user", "content": prompt},
                        {"role": "assistant", "content": "unscored"},
                    ]
                }
            )
        )


class MBPPFilterTests(unittest.TestCase):
    """An MBPP row is rejected when its reference solution fails the task its text states."""

    def test_mbpp_calibrates_prime_and_signed_gcd(self):
        prime = mbpp_row(
            "check if an integer is prime.",
            "def f(n):\n    return not (n % 2)",
            "assert f(2) == True",
            "assert f(9) == False",
            "assert f(5) == True",
        )
        self.assertEqual(reference_reason(prime), "prime_predicate")
        self.assertIsNone(
            reference_reason(dict(prime, text="Write a function to find the next prime number."))
        )
        self.assertIsNone(reference_reason(dict(prime, test_list=["assert f(2) == True"])))
        self.assertIsNone(reference_reason(dict(prime, test_setup_code="def f(n): return n == 2")))
        gcd = mbpp_row(
            "calculate the greatest common divisor (GCD) of two integers using recursion.",
            "def f(a,b):\n    lo = min(a,b)\n    hi = max(a,b)\n    if lo == 0:\n        "
            "return hi\n    elif lo == 1:\n        return 1\n    else:\n        return "
            "f(lo, hi % lo)",
            *("assert f(18,6) == 6", "assert f(20,5) == 5", "assert f(5,3) == 1"),
        )
        self.assertEqual(reference_reason(gcd), "signed_gcd")
        self.assertIsNone(
            reference_reason(
                dict(gcd, text=gcd["text"].replace("two integers", "two positive integers"))
            )
        )
        self.assertIsNone(
            reference_reason(
                dict(
                    gcd,
                    code=gcd["code"]
                    .replace("min(a,b)", "min(abs(a),abs(b))")
                    .replace("max(a,b)", "max(abs(a),abs(b))"),
                )
            )
        )

    def test_mbpp_binds_triangle_labels_without_using_degenerate_examples(self):
        labels = "Acute-angled Triangle", "Right-angled Triangle", "Obtuse-angled Triangle"
        source = (
            "def f(a,b,c):\n    x,y,z = a*a,b*b,c*c\n"
            '    if z == x+y or y == x+z:\n        return "Right-angled Triangle"\n'
            '    return "Acute-angled Triangle"'
        )
        triangle = mbpp_row(
            "determine the type of triangle from the given sides.",
            source,
            f"assert f(1,1,2) == {labels[2]!r}",
            f"assert f(4,4,5) == {labels[0]!r}",
            f"assert f(3,4,5) == {labels[1]!r}",
        )
        self.assertEqual(reference_reason(triangle), "first_side_right_angle")
        self.assertIsNone(
            reference_reason(dict(triangle, test_list=[f"assert g(4,4,5) == {labels[0]!r}"] * 3))
        )
        for prompt in (
            "remove similar rows from a tuple matrix.",
            "calculate the perimeter of a parallelogram.",
        ):
            self.assertIsNone(reference_reason(mbpp_row(prompt, source, *triangle["test_list"])))

    def test_mbpp_join_needs_matching_shards_and_rejects_ambiguous_rows(self):
        from pyarrow import Table
        from pyarrow.parquet import write_table

        original = mbpp_row(
            "check whether an integer is a perfect square.", "def f(n):\n    return n == 4"
        )
        collision = dict(original, test_setup_code="f = lambda n: True")
        other = dict(original, code="def f(n):\n    return n == 4 or n == 9")
        with TemporaryDirectory() as directory:
            root = Path(directory) / "task_data" / "google-research-datasets--mbpp" / "full"
            shards = {}
            for split, row in [("train", original), ("prompt", collision), ("validation", other)]:
                path = root / split / "00000.parquet"
                path.parent.mkdir(parents=True)
                write_table(Table.from_pylist([row]), path)
                shards[split] = (1, sha256_file(path))
            with pytest.MonkeyPatch.context() as mp:
                # The filter checks the catalog shards against their row counts and checksums.
                mp.setattr(rules, "_MBPP_SHARDS", shards)
                mp.setenv("NANOCHAT_BASE_DIR", directory)
                self.assertIsNone(rules.mbpp_reason(mbpp_doc(original), base=directory))
                self.assertEqual(
                    rules.mbpp_reason(mbpp_doc(other), base=directory), "zero_square_boundary"
                )
                self.assertEqual(sft_partition(mbpp_doc(other)), "train")
                self.assertTrue(rules.keep_mbpp(mbpp_doc(original)))
                self.assertFalse(rules.keep_mbpp(mbpp_doc(other)))


class TinyGSMFilterTests(unittest.TestCase):
    """A TinyGSM program is rejected when its return value contradicts the question."""

    def test_tiny_interface_abstains_on_coercible_and_unknown_returns(self):
        question = "A question outside the closed proof grammars."
        for body, reason in (
            ("a = [2, 3]\nb = a\na = 7\nreturn b", "tiny_returned_local_noncoercible"),
            ("x = []\nfor i in range(2):\n    x = [i]\nreturn x", "tiny_dual_noncoercible"),
            ('x = "three"\nif 1:\n    x = "1,200"\nreturn x', "tiny_dual_noncoercible"),
            ("if 0:\n    return 1", "tiny_dual_noncoercible"),
            (repr("doc" * 200) + "\nx = (2, 3)\nif 1:\n    return x", "tiny_dual_noncoercible"),
            ('x = "١_٢"\nreturn x', None),
            ('x = "1e1_0"\nreturn x', None),
            ('x = "NaN"\nreturn x', None),
            ('x = b"unsupported"\nreturn x', None),
            ('x = "not a number"\nx = 7\nreturn x', None),
            ('x = "not a number"\nif 1:\n    x = 7\nreturn x', None),
            ('x = "1" + "oops"\nreturn x', None),
            ('return float("not a number")', None),
            (repr("doc" * 200) + "\nreturn (solution.__doc__,) if True else 0", None),
            ("return 4\nif False:\n    yield 7", "tiny_entry"),
            ("return 4\nbreak", "tiny_entry"),
        ):
            with self.subTest(body=body[:50]):
                self.assertEqual(rules.tinygsm_reason(tiny(question, body)), reason)

    def test_tiny_question_families_and_ambiguities(self):
        candidates = (
            (
                "A book has 70 pages. If Mira reads 10 pages per day, how many days does "
                "it take her to finish the book?",
                7,
                11,
                "daily_reading_duration",
            ),
            (
                "The ratio of boys to girls in a class is 2:3. If there are 8 boys in the "
                "class, how many girls are there?",
                12,
                8,
                "known_part_ratio",
            ),
            (
                "A recipe uses 2/3 cups of milk to make 8 cookies. How many cups of milk "
                "are needed to make 6 cookies?",
                0.5,
                2,
                "closed_recipe_yield",
            ),
            (
                "The sum of three consecutive integers is 12. What is the smallest integer?",
                3,
                11,
                "consecutive_endpoint",
            ),
            (
                "There are 3 consecutive odd numbers with a sum of -3. Find the largest number?",
                1,
                -1,
                "explicit_parity_endpoint",
            ),
            (
                "A rectangle has an area of 238 square centimeters and a length of 17 cm. "
                "What is its width in cm?",
                14,
                17,
                "other_geometry_width",
            ),
            (
                "A rectangle has a length of 19 yd and a perimeter of 86 yards. What is its width?",
                24,
                13,
                "other_geometry_width",
            ),
            (
                "Mira is 16 years old. Alex is 3 years younger than Mira. How old is Alex?",
                13,
                19,
                "named_age",
            ),
            (
                "Student: Mira has 6 marbles. Alex has 4 more marbles than Mira. How many "
                "marbles do Mira and Alex have together?",
                16,
                10,
                "named_count_total",
            ),
        )
        for question, correct, wrong, family in candidates:
            with self.subTest(family=family):
                self.assertIsNone(rules.tinygsm_reason(tiny(question, f"return {correct}")))
                self.assertEqual(rules.tinygsm_reason(tiny(question, f"return {wrong}")), family)
        kept = (
            (
                "A book has 71 pages. If Mira reads 10 pages per day, how many days does "
                "it take her to finish the book?",
                "return 7",
            ),
            (
                "A book has 70 pages. If Mira reads 10 pages per day, how many days does "
                "it take Ana to finish the book?",
                "return 42",
            ),
            (
                "There are 3 consecutive numbers with a sum of -3. Find the largest number?",
                "return 20",
            ),
            (
                "The sum of three consecutive odd integers is 12. What is the smallest integer?",
                "return 3",
            ),
            (
                "A rectangle has a length of 19 yd and a perimeter of 86 yards. What is its width?",
                "return 72",
            ),
            (
                "Someone has 6 marbles. Alex has 10 marbles. How many marbles do they have "
                "together?",
                "return 4",
            ),
            (
                "A rectangle has an area of 238 square centimeters and a length of 17 cm. "
                "What is its width in cm?",
                "return helper()",
            ),
            (
                "The sum of three consecutive integers is 12. What is the smallest integer?",
                "return 3.000002",
            ),
        )
        for question, body in kept:
            with self.subTest(question=question, body=body):
                self.assertIsNone(rules.tinygsm_reason(tiny(question, body)))

    def test_fitted_pool_skips_only_the_parity_check(self):
        wrong = tiny(
            "There are 3 consecutive odd numbers with a sum of -3. Find the largest number?",
            "return -1",
        )
        semantic_defect = tiny(
            "The sum of three consecutive integers is 12. What is the smallest integer?",
            "return 11",
        )
        self.assertEqual(sft_partition(wrong), "train")
        self.assertEqual(sft_partition(semantic_defect), "train")
        self.assertTrue(rules.keep_tinygsm_fitted_pool(wrong))
        self.assertEqual(rules.tinygsm_reason(wrong), "explicit_parity_endpoint")
        self.assertFalse(rules.keep_tinygsm_fitted_pool(semantic_defect))


class TinyGSMQwenSelectionTests(unittest.TestCase):
    """The configured TinyGSM filter needs the allowlist, a clean answer and a finite return."""

    def test_tinygsm_needs_the_allowlist_and_a_clean_answer(self):
        question = "A shelf has 4 rows with 6 books in each row. How many books are on it? {suffix}"
        kept = train_tiny(question, "rows = 4\nbooks_per_row = 6\nreturn rows * books_per_row")
        not_listed = train_tiny(question.replace("6 books", "7 books"), "return 4 * 7")
        asked = kept["messages"][0]["content"].removeprefix(render_python_math_question(""))
        hard_coded = tiny(asked, "return 24")
        with TemporaryDirectory() as directory:
            allowlist = Path(directory) / "allowlist.json"
            keys = sorted({doc_key(kept), doc_key(hard_coded)})
            allowlist.write_text(json.dumps({"doc_keys": keys}), encoding="utf-8")
            env = {
                "CS433_TINYGSM_ALLOWLIST": str(allowlist),
                "CS433_TINYGSM_ALLOWLIST_SHA256": sha256(allowlist.read_bytes()).hexdigest(),
            }
            with pytest.MonkeyPatch.context() as mp:
                for name, value in env.items():
                    mp.setenv(name, value)
                # Without an execution cache the return value is read statically or run.
                mp.delenv("CS433_TINYGSM_EXEC_CACHE", raising=False)
                mp.setattr(rsc, "_get_tok", _FakeTok)
                self.assertTrue(rsc.keep_tinygsm_qwen_selected(kept))
                self.assertFalse(rsc.keep_tinygsm_qwen_selected(not_listed))
                self.assertFalse(rsc.keep_tinygsm_qwen_selected(hard_coded))


class CodeSandboxTests(unittest.TestCase):
    """Programs run in the sandbox: a finite number or passing asserts keep them, errors do not."""

    def test_tinygsm_sandbox_exec_separates_finite_from_crashing(self):
        good = (
            "```python\ndef solution():\n    vals = [i * 2 for i in range(5)]\n"
            "    return sum(vals)\n```"
        )
        self.assertEqual(execute_tinygsm_solution(good), 20)

        bad_str = "```python\ndef solution():\n    return 'The answer is 20 apples'\n```"
        self.assertIsNone(execute_tinygsm_solution(bad_str))

        bad_tuple = "```python\ndef solution():\n    return (10, 20)\n```"
        self.assertIsNone(execute_tinygsm_solution(bad_tuple))

        bad_inf = "```python\ndef solution():\n    return float('inf')\n```"
        self.assertIsNone(execute_tinygsm_solution(bad_inf))

    def test_python_synth_analysis_and_sandbox(self):
        clean_code = (
            "import math\ndef is_prime(n):\n    if n < 2: return False\n"
            "    return all(n % d for d in range(2, int(math.isqrt(n)) + 1))\nassert is_prime(7)\n"
        )
        info = analyze_python_synth_code(clean_code)
        self.assertIsNotNone(info)
        self.assertTrue(info["has_assert"])
        self.assertTrue(sandbox_verify_python_snippet(clean_code))

        # Failing assert must be purged
        bad_code = "def add(a, b):\n    return a - b\nassert add(2, 3) == 5\n"
        self.assertFalse(sandbox_verify_python_snippet(bad_code))

        # Uncalled def test_*() with failing assert MUST be invoked and purged!
        uncalled_test_fail = (
            "def add(a, b):\n    return a - b\ndef test_add():\n    assert add(2, 3) == 5\n"
        )
        info_ut = analyze_python_synth_code(uncalled_test_fail)
        self.assertTrue(info_ut["has_executable_assert"])
        self.assertFalse(sandbox_verify_python_snippet(uncalled_test_fail))

        # Precondition assert inside non-test def MUST NOT be miscounted as has_executable_assert!
        precond_only = "def sq(x):\n    assert x >= 0\n    return x * x\n"
        info_pre = analyze_python_synth_code(precond_only)
        self.assertTrue(info_pre["has_assert"])
        self.assertFalse(info_pre["has_executable_assert"])

        # I/O / getpass / third-party modules must be rejected statically
        io_code = "import getpass\ndef ask():\n    return getpass.getpass()\n"
        self.assertIsNone(analyze_python_synth_code(io_code))

        # Undefined free globals (e.g. unimported typing.List or np) MUST be rejected statically!
        undef_typing = "def f(xs: List[int]) -> int:\n    return sum(xs)\n"
        self.assertIsNone(analyze_python_synth_code(undef_typing))

        # Function with no return or yield MUST be rejected statically!
        no_return = "def greet(name):\n    print('Hello', name)\n"
        self.assertIsNone(analyze_python_synth_code(no_return))

        # Parameterized test helper MUST NOT be auto-called with 0 args!
        param_test = (
            "def double(x):\n    return x * 2\n"
            "def test_double(inp, exp):\n    assert double(inp) == exp\n"
            "test_double(3, 6)\n"
        )
        self.assertTrue(sandbox_verify_python_snippet(param_test))
        ext_pt = extract_python_unit_test_harness(param_test)
        self.assertIsNotNone(ext_pt)
        self.assertNotIn("test_double()", ext_pt[1])

        # Stateful interleaved setup + assert MUST preserve order and pass!
        stateful = (
            "class Counter:\n    def __init__(self):\n        self.c = 0\n"
            "    def inc(self):\n        self.c += 1\n"
            "def make_counter():\n    return Counter()\n"
            "ctr = make_counter()\nassert ctr.c == 0\nctr.inc()\nassert ctr.c == 1\n"
        )
        self.assertTrue(sandbox_verify_python_snippet(stateful))

        # unittest.TestCase rows are excluded statically by analyze_python_synth_code, while
        # sandbox_verify_python_snippet still runs TestCase subclasses when called directly.
        ut_pass = (
            "import unittest\n"
            "def add(a, b):\n    return a + b\n"
            "class TestAdd(unittest.TestCase):\n"
            "    def test_ok(self):\n        self.assertEqual(add(2, 3), 5)\n"
            "if __name__ == '__main__':\n    unittest.main()\n"
        )
        ut_fail = ut_pass.replace("return a + b", "return a - b")
        self.assertIsNone(analyze_python_synth_code(ut_pass))
        self.assertTrue(sandbox_verify_python_snippet(ut_pass))
        self.assertFalse(sandbox_verify_python_snippet(ut_fail))

        # unittest.mock / @patch scaffolding is rejected statically: the code is not self-contained.
        mock_code = (
            "import unittest\nfrom unittest.mock import patch\n"
            "def f(x):\n    return x + 1\n"
            "class T(unittest.TestCase):\n    @patch('__main__.f')\n    def test_f(self, m):\n     "
            "   m.return_value = 2\n"
        )
        self.assertIsNone(analyze_python_synth_code(mock_code))


class PythonFilterTests(unittest.TestCase):
    """SmolTalk and Magicoder answers are kept when they are one bare, short Python function."""

    def test_smoltalk_bare_1def_and_magicoder_purebare_filters(self) -> None:
        bare_1def_multiblock = _find_train_partition_doc(
            lambda i: {
                "messages": [
                    {
                        "role": "user",
                        "content": f"Write a Python function square_{i}(n) returning n*n.",
                    },
                    {
                        "role": "assistant",
                        "content": (
                            "```python\n"
                            f"def square_{i}(n):\n"
                            "    return n * n\n"
                            "```\n\n"
                            "Example:\n"
                            "```python\n"
                            f"square_{i}(3)\n"
                            "```"
                        ),
                    },
                ]
            }
        )
        prose_1def = _find_train_partition_doc(
            lambda i: {
                "messages": [
                    {
                        "role": "user",
                        "content": f"Write a Python function cube_{i}(n) returning n**3.",
                    },
                    {
                        "role": "assistant",
                        "content": (
                            "Here is the solution:\n"
                            "```python\n"
                            f"def cube_{i}(n):\n"
                            "    return n ** 3\n"
                            "```"
                        ),
                    },
                ]
            }
        )
        bare_2def = _find_train_partition_doc(
            lambda i: {
                "messages": [
                    {"role": "user", "content": f"Write a Python function sum_sq_{i}(n)."},
                    {
                        "role": "assistant",
                        "content": (
                            "```python\n"
                            f"def _helper_{i}(x):\n"
                            "    return x * x\n\n"
                            f"def sum_sq_{i}(n):\n"
                            f"    return sum(_helper_{i}(k) for k in range(n))\n"
                            "```"
                        ),
                    },
                ]
            }
        )

        bloated_1def = _find_train_partition_doc(
            lambda i: {
                "messages": [
                    {"role": "user", "content": f"Write a Python function bloated_{i}(n)."},
                    {
                        "role": "assistant",
                        "content": (
                            "```python\n"
                            f"def bloated_{i}(n):\n"
                            + "".join(f"    x_{k} = n + {k}\n" for k in range(200))
                            + "    return x_199\n"
                            "```"
                        ),
                    },
                ]
            }
        )

        all_keys = [
            doc_key(bare_1def_multiblock),
            doc_key(prose_1def),
            doc_key(bare_2def),
            doc_key(bloated_1def),
        ]
        with tempfile.TemporaryDirectory(prefix="py_filters_") as td:
            root = Path(td)
            smol_path = root / "smol.txt.gz"
            smol_raw = gzip.compress(("\n".join(all_keys) + "\n").encode("utf-8"))
            smol_path.write_bytes(smol_raw)
            smol_sha = sha256(smol_raw).hexdigest()

            mag_path = root / "mag.json.gz"
            mag_raw = gzip.compress(json.dumps({"doc_keys": all_keys}).encode("utf-8"))
            mag_path.write_bytes(mag_raw)
            mag_sha = sha256(mag_raw).hexdigest()

            with pytest.MonkeyPatch.context() as mp:
                mp.setenv("CS433_SMOLTALK_PY_ALLOWLIST", str(smol_path))
                mp.setenv("CS433_SMOLTALK_PY_ALLOWLIST_SHA256", smol_sha)
                mp.setenv("CS433_MAGICODER_PY_ALLOWLIST", str(mag_path))
                mp.setenv("CS433_MAGICODER_PY_ALLOWLIST_SHA256", mag_sha)
                mp.setattr(rsc, "_get_tok", _FakeTok)
                # Magicoder keeps answers that start with the code, and rejects prose first.
                self.assertTrue(rsc.keep_magicoder_py_qwen_purebare(bare_1def_multiblock))
                self.assertTrue(rsc.keep_magicoder_py_qwen_purebare(bare_2def))
                self.assertFalse(rsc.keep_magicoder_py_qwen_purebare(prose_1def))

    def test_smoltalk_py_qwen_1def_mbpp_filter_and_zero_edits(self) -> None:
        good_doc = _find_train_partition_doc(
            lambda i: {
                "messages": [
                    {
                        "role": "user",
                        "content": f"Write a Python function add_one_{i}(x) that returns x + 1.",
                    },
                    {
                        "role": "assistant",
                        "content": (f"```python\ndef add_one_{i}(x):\n    return x + 1\n```"),
                    },
                ]
            }
        )
        classdef_doc = _find_train_partition_doc(
            lambda i: {
                "messages": [
                    {"role": "user", "content": f"Write a counter class and helper_{i}(n)."},
                    {
                        "role": "assistant",
                        "content": (
                            "```python\n"
                            "class Counter:\n"
                            "    def __init__(self, n):\n"
                            "        self.n = n\n\n"
                            f"def helper_{i}(n):\n"
                            "    return Counter(n).n\n"
                            "```"
                        ),
                    },
                ]
            }
        )
        classdef_second_block = _find_train_partition_doc(
            lambda i: {
                "messages": [
                    {"role": "user", "content": f"Write a function fn_{i}(x)."},
                    {
                        "role": "assistant",
                        "content": (
                            "```python\n"
                            f"def fn_{i}(x):\n"
                            "    return x + 1\n"
                            "```\n"
                            "```python\n"
                            "class Wrapper:\n"
                            "    pass\n"
                            "```"
                        ),
                    },
                ]
            }
        )
        long_user_doc = _find_train_partition_doc(
            lambda i: {
                "messages": [
                    {"role": "user", "content": f"Write fn_{i}(x). " + ("a" * 600)},
                    {
                        "role": "assistant",
                        "content": f"```python\ndef fn_{i}(x):\n    return x\n```",
                    },
                ]
            }
        )
        long_asst_doc = _find_train_partition_doc(
            lambda i: {
                "messages": [
                    {"role": "user", "content": f"Write fn_{i}(x)."},
                    {
                        "role": "assistant",
                        "content": (
                            f"```python\ndef fn_{i}(x):\n    return x\n```\n"
                            + ("Explanation text. " * 30)
                        ),
                    },
                ]
            }
        )
        multi_def_doc = _find_train_partition_doc(
            lambda i: {
                "messages": [
                    {"role": "user", "content": f"Write two helpers and f_{i}(x)."},
                    {
                        "role": "assistant",
                        "content": (
                            "```python\n"
                            f"def h_{i}(x):\n    return x + 1\n"
                            f"def f_{i}(x):\n    return h_{i}(x)\n"
                            "```"
                        ),
                    },
                ]
            }
        )

        docs = [
            good_doc,
            classdef_doc,
            classdef_second_block,
            long_user_doc,
            long_asst_doc,
            multi_def_doc,
        ]
        snaps = [copy.deepcopy(d) for d in docs]
        self.assertLessEqual(len(good_doc["messages"][0]["content"]), 600)
        self.assertLessEqual(len(good_doc["messages"][1]["content"]), 500)
        self.assertGreater(len(long_user_doc["messages"][0]["content"]), 600)
        self.assertGreater(len(long_asst_doc["messages"][1]["content"]), 500)

        all_keys = [doc_key(d) for d in docs]
        with tempfile.TemporaryDirectory(prefix="smol_1def_mbpp_") as td:
            smol_path = Path(td) / "smol.txt.gz"
            smol_raw = gzip.compress(("\n".join(all_keys) + "\n").encode("utf-8"))
            smol_path.write_bytes(smol_raw)
            smol_sha = sha256(smol_raw).hexdigest()
            with pytest.MonkeyPatch.context() as mp:
                mp.setenv("CS433_SMOLTALK_PY_ALLOWLIST", str(smol_path))
                mp.setenv("CS433_SMOLTALK_PY_ALLOWLIST_SHA256", smol_sha)
                mp.setattr(rsc, "_get_tok", _FakeTok)
                self.assertTrue(rsc.keep_smoltalk_py_qwen_1def_mbpp(good_doc))
                self.assertFalse(rsc.keep_smoltalk_py_qwen_1def_mbpp(classdef_doc))
                self.assertFalse(rsc.keep_smoltalk_py_qwen_1def_mbpp(classdef_second_block))
                self.assertFalse(rsc.keep_smoltalk_py_qwen_1def_mbpp(long_user_doc))
                self.assertFalse(rsc.keep_smoltalk_py_qwen_1def_mbpp(long_asst_doc))
                self.assertFalse(rsc.keep_smoltalk_py_qwen_1def_mbpp(multi_def_doc))

                for d, snap in zip(docs, snaps, strict=True):
                    self.assertEqual(d, snap)
