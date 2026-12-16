"""Tests of the FineMath tiers and the CodeParrot whole-file check in `reviewed_pretrain.py`.

Every example is written by hand.
"""

import sys
import unittest
from unittest.mock import patch

from scripts.data_audit import reviewed_pretrain as filters
from scripts.data_audit.reviewed_pretrain import CodeParrotStatus, FineMathTier

CUE = "Therefore we total the counts."


class ReviewedFineMathTests(unittest.TestCase):
    def assert_tier(self, document, tier):
        record = {"text": document, "score": 5, "url": "https://example.org/practice"}
        self.assertIs(filters.classify_finemath(document, record), tier)
        self.assertIs(
            filters.keep_finemath_eligible(document, record), tier is not FineMathTier.INELIGIBLE
        )
        self.assertIs(
            filters.keep_finemath_checked_arithmetic(document, record),
            tier is FineMathTier.CHECKED_ARITHMETIC,
        )
        self.assertIs(
            filters.keep_finemath_complement(document, record), tier is FineMathTier.COMPLEMENT
        )

    def test_checked_equations_use_exact_rationals_and_full_chains(self):
        for equation in (
            "$0.1 + 0.2 = 0.3$",
            r"$\tfrac{1}{3} + \dfrac{1}{6} = 1/2 = 0.5$",
            "$((3 − 5) × 4) ÷ 2 = -4$",
            "$-2^2 + 3⋅2 = 2 = 8 / 4$",
            "$2 ** (3 - 1) = 4$",
            "The calculation gives 3 + 4 = 7, as expected.",
        ):
            with self.subTest(equation=equation):
                self.assert_tier(f"{CUE}\r\n{equation}", FineMathTier.CHECKED_ARITHMETIC)

    def test_partial_symbolic_bounded_and_non_arithmetic_equations_do_not_qualify(self):
        for equation in (
            "x=2 + 3 = 5",
            "p12 + 3 = 5",
            "2 + 3 = 5kg",
            "2 + 3 = 5%",
            r"2 + 3 = 5\text{kg}",
            "2 + 3 = 5 ≤ 9",
            "x * 2 + 3 = 5",
            "2 + 3 = 5 + n",
            "2 + 3 = 5 = 6",
            "5 = 5",
            "2 / 0 = 5",
            "2^9 = 512",
            "$0.1 + 0.2 = 0.30000000000000004$",
            " + ".join(["1"] * 18) + " = 18",
        ):
            with self.subTest(equation=equation):
                self.assert_tier(f"{CUE}\n{equation}", FineMathTier.COMPLEMENT)

    def test_explanation_is_a_five_word_cue_within_two_physical_lines(self):
        for prefix, result in (
            (CUE + "\r\r", FineMathTier.CHECKED_ARITHMETIC),
            (CUE + "\r\n\r\n\r\n", FineMathTier.COMPLEMENT),
            ("Thus add both terms.\n", FineMathTier.COMPLEMENT),
            ("We see all the figures.\n", FineMathTier.COMPLEMENT),
        ):
            with self.subTest(prefix=prefix):
                self.assert_tier(prefix + "$2 + 3 = 5$", result)

    def test_isolated_exact_mismatch_vetoes_tier_but_not_eligible_original(self):
        good = CUE + "\n$2 + 3 = 5$\n"
        for extra, result in (
            ("\n\n$3 + 3 = 7.$", FineMathTier.COMPLEMENT),
            ("\n\n$3 + 3 = 6 = 7$", FineMathTier.COMPLEMENT),
            ("About the rounded estimate:\n$1/3 = 0.333$", FineMathTier.CHECKED_ARITHMETIC),
            ("In the exercise, is 3 + 3 = 7?", FineMathTier.CHECKED_ARITHMETIC),
            (r"$3 + 3 = 7\text{ units}$", FineMathTier.CHECKED_ARITHMETIC),
        ):
            with self.subTest(extra=extra):
                self.assert_tier(good + extra, result)

    def test_structural_and_provenance_safeguards_precede_partition(self):
        worked = CUE + "\n$2 + 3 = 5$"
        for excluded in (
            "\n \t",
            worked + "\x00",
            "<html>\n" + worked + "\n</html>",
            "# 2021 AMC 10A Problems\n" + worked,
            '# Difference between revisions of "2020 USAMO Problems"\n' + worked,
            "# GSM8K sample questions\nQuestion: Add two counts.\nAnswer: " + worked,
        ):
            with self.subTest(excluded=excluded):
                self.assert_tier(excluded, FineMathTier.INELIGIBLE)
        self.assert_tier("There was an AMC 10A exam.\n" + worked, FineMathTier.CHECKED_ARITHMETIC)

    def test_cumulative_rate_rule_holds_out_only_the_wrong_solution(self):
        question = (
            "After 20 games, Jordan Lee had 12 hits. If after 41 games, he had 33 hits, "
            "what is his average hits per baseball game?"
        )
        stale = (
            question + "\n\n26.114...\n\n#### Explanation:\n\n"
            r"$20 \times 12 = 240$"
            "\n"
            r"$41 \times 33 = 1353$"
            "\n"
            r"$240 + 1353 = 1593$"
            "\n"
            r"$\frac{1593}{61} = 26.114 \ldots$ total hits divided by total games"
        )
        self.assert_tier(stale, FineMathTier.INELIGIBLE)
        self.assert_tier(
            stale.replace("If after 41 games", "If in the next 41 games"),
            FineMathTier.CHECKED_ARITHMETIC,
        )
        correction = "\n\nCorrection: Divide the final hits by the final game count."
        self.assert_tier(stale + correction, FineMathTier.CHECKED_ARITHMETIC)


@unittest.skipUnless(sys.version_info[:2] == (3, 10), "the compile check runs on Python 3.10 only")
class ReviewedCodeParrotTests(unittest.TestCase):
    def assert_status(self, source, status):
        record = {
            "content": source,
            "copies": 128,
            "repo_name": "euler-practice",
            "path": "euler/problem_24.py",
        }
        self.assertIs(filters.classify_codeparrot(source, record), status)
        self.assertIs(
            filters.keep_codeparrot_whole_python(source, record),
            status in (CodeParrotStatus.COMPILES, CodeParrotStatus.RESOURCE_ABSTENTION),
        )

    def test_whole_compilation_not_ast_only_fragment_or_execution(self):
        self.assert_status(
            'match value:\n    case 1: pass\nraise RuntimeError("do not run")',
            CodeParrotStatus.COMPILES,
        )
        for source in (
            "return 1\n",
            "def old():\n    print 42\n",
            "def ok():\n    return 7\n\nthis is not python !!!",
        ):
            with self.subTest(source=source):
                self.assert_status(source, CodeParrotStatus.INVALID_PYTHON)

    def test_native_artifacts_not_quoted_code(self):
        conflict = "<<<<<<< HEAD\nx = 1\n=======\nx = 2\n>>>>>>> other\n"
        for source in (conflict, "\x00x = 1", "<!doctype html><html>not Python</html>", "   \n"):
            self.assert_status(source, CodeParrotStatus.INELIGIBLE)
        self.assert_status('EXAMPLE = """\n' + conflict + '"""\n', CodeParrotStatus.COMPILES)

    def test_attributed_requests_and_linked_solvers_not_names_urls_or_numbers(self):
        python = "def count():\n    return sum(range(1, 18))\n"
        url = "https://projecteuler.net/problem=24"
        for header in (
            "# Project Euler\n# Problem 24\n",
            '"""Project Euler\nProblem 24\n"""\n',
            f"# {url}\n",
        ):
            self.assert_status(header + python, CodeParrotStatus.COMPILES)
        for header in (
            "# Project Euler Problem 24:\n# Find the sum of the digits of the 100th even number.\n",
            (
                f'"""{url}\n\nWe define a sequence of even integers.\n\n'
                'What is the sum of all its terms below 100?\n"""\n'
            ),
            (
                f"__problem_url__ = {url!r}\n"
                '__problem_description__ = "Find the sum of the digits of the 100th even number."\n'
            ),
        ):
            with self.subTest(header=header):
                self.assert_status(header + python, CodeParrotStatus.INELIGIBLE)
        # A short question alone does not meet the lexical request threshold.
        short = f'"""{url}\n\nWe use four numbers.\n\nWhich is largest?\n"""\n'
        self.assert_status(short + python, CodeParrotStatus.COMPILES)
        self.assert_status(
            short + python + "if __name__ == '__main__':\n    print(count())\n",
            CodeParrotStatus.INELIGIBLE,
        )

    def test_only_over_bounds_abstain_and_guards_still_apply(self):
        at_chars = "#" + "x" * 3_999_999
        at_lines = "#\r\n" * 149_999 + "pass"
        for edge, over in ((at_chars, at_chars + "x"), (at_lines, at_lines + "\r#")):
            self.assert_status(edge, CodeParrotStatus.COMPILES)
            self.assert_status(over, CodeParrotStatus.RESOURCE_ABSTENTION)
        self.assert_status(at_chars + "\x00", CodeParrotStatus.INELIGIBLE)
        euler = (
            "# Project Euler Problem 24:\n# Find the sum of the digits of the 100th even number.\n"
        )
        self.assert_status(euler + at_chars, CodeParrotStatus.INELIGIBLE)

    def test_compiler_resource_errors_keep_the_file_without_compile_credit(self):
        for error in (MemoryError, OverflowError, RecursionError):
            for target, name in ((filters.ast, "parse"), (filters, "compile")):
                with (
                    self.subTest(error=error, stage=name),
                    patch.object(target, name, side_effect=error, create=True),
                ):
                    self.assert_status("x = 2 + 3", CodeParrotStatus.RESOURCE_ABSTENTION)
        with (
            patch.object(filters, "compile", side_effect=RuntimeError, create=True),
            self.assertRaises(RuntimeError),
        ):
            filters.keep_codeparrot_whole_python("x = 2 + 3", {})

    def test_codeparrot_bloat_catches_pybindgen_generated_bindings(self):
        pybindgen_doc = (
            "from pybindgen import Module, FileCodeSink, param, retval, cppclass, typehandlers\n"
            "import pybindgen.settings\n"
            "class ErrorHandler(pybindgen.settings.ErrorHandler):\n"
            "    def handle_error(self, wrapper, exception, traceback_):\n"
            "        return True\n"
            "def register_types(module):\n"
            "    return module\n"
        )
        self.assertEqual(filters.codeparrot_bloat_reason(pybindgen_doc), "autogen")
        normal_doc = "def add(a, b):\n    return a + b\n"
        self.assertIsNone(filters.codeparrot_bloat_reason(normal_doc))


if __name__ == "__main__":
    unittest.main()
