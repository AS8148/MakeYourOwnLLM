"""Consumer regressions for read-only selection hooks; fixtures are not training data."""

from argparse import Namespace
import ast
from hashlib import sha256
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from nanochat.datapipe import doc_key

from scripts import profile_data_build
from scripts.data_audit import built, pretrain, recipe
from scripts.data_audit.gsm8k_filters import (
    keep_broad_arithmetic_v2,
    keep_worked_arithmetic,
    keep_worked_arithmetic_v2,
)
from scripts.data_audit.mbpp_semantics import has_visible_count_contract_defect, has_visible_structure_contract_defect
from scripts.data_audit.pretrain_filters import keep_codeparrot_source_v2, keep_finemath_provenance_v4
from scripts.data_audit.pretrain_quality import keep_codeparrot_broad_v4, keep_codeparrot_examples_v4
from scripts.data_audit.tinygsm_bounds import has_bound_defect
from scripts.data_audit.tinygsm_count_savings import has_count_savings_defect
from scripts.data_audit.tinygsm_delivery import has_nested_fence_delivery_defect
from scripts.data_audit.tinygsm_families import (
    _family_index,
    _raw_path,
    keep_family_broad_v10,
    keep_family_broad_v11,
    keep_family_broad_v12,
    keep_family_broad_v13,
    keep_family_broad_v15,
    keep_family_fraction_v13,
    keep_family_geometry_v10,
    keep_family_verified_v10,
)
from scripts.data_audit.tinygsm_train_arithmetic import has_train_arithmetic_defect
from tasks.eval_suite import extract_program
from tasks.gsm8k import GSM8K
from tasks.tinygsm import TinyGSM


class TinyGSMSelectionTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        cache_env = patch.dict(os.environ, {"NANOCHAT_BASE_DIR": temporary.name})
        cache_env.start()
        self.addCleanup(cache_env.stop)
        for cached in (_family_index, _raw_path):
            cached.cache_clear()
            self.addCleanup(cached.cache_clear)
        self.shard = Path(temporary.name) / "task_data" / "TinyGSM--TinyGSM" / "00000.parquet"
        self.shard.parent.mkdir(parents=True)

    def routes(self, rows, *extra_hooks):
        table = pa.table({"question": [q for q, _ in rows], "code": [f"def solution():\n    return {a}" for _, a in rows]})
        pq.write_table(table, self.shard, row_group_size=1)
        task = TinyGSM.__new__(TinyGSM)
        task.table = table
        hooks = (keep_family_verified_v10, keep_family_geometry_v10, keep_family_broad_v10, *extra_hooks)
        result = []
        for i in range(len(rows)):
            document = task.get_example(i)
            result.append(tuple(hook(document, document) for hook in hooks))
        return result

    def test_later_verified_geometry_wins_equivalent_family(self):
        original = "A rectangle has a length of 12 cm and a width of 8 cm. What is the perimeter of the rectangle?"
        alternate = "Student: A rectangle has a length of 12 centimeters and a width of 8 centimeters. What is the perimeter of this rectangle?"
        self.assertEqual(self.routes([(original, "round(40)"), (alternate, "2 * (12 + 8)")]),
                         [(False, False, False), (False, True, False)])

    def test_geometry_units_operands_and_intent_remain_independent(self):
        original = "A rectangle has a length of 12 cm and a width of 8 cm. What is the perimeter of the rectangle?"
        rows = [
            (original, "40"),
            (original.replace("8 cm", "9 cm"), "42"),
            (original.replace(" cm", " inches"), "40"),
            (original.replace("perimeter", "area"), "96"),
        ]
        self.assertEqual(self.routes(rows), [(False, True, False)] * len(rows))

    def test_verified_nongeometry_and_unknown_are_separate_routes(self):
        rows = [
            ("A car travels 120 miles in 2 hours. What is its average speed in miles per hour?", "120 / 2"),
            ("Mira has a jar of beads. How many beads are blue?", "count_blue_beads()"),
        ]
        self.assertEqual(self.routes(rows), [(True, False, False), (False, False, True)])

    def test_v11_broad_removes_wrong_discount_but_abstains_on_per_item_rounding(self):
        discount = (
            "Mira has a pile of 6 shirts. Each shirt cost ${price}. "
            "After discounts, each shirt was discounted by 10%. How much did Mira save in total?"
        )
        rows = [
            (discount.format(price="20"), "240"),
            (discount.format(price="0.20"), "0.12"),
            (discount.format(price="0.15"), "0.12"),
        ]
        self.assertEqual(
            self.routes(rows, keep_family_broad_v11),
            [(False, False, True, False), (False, False, True, True), (False, False, True, True)],
        )

    def test_v13_recipe_elects_one_exact_variant_without_rounding_unit_prices(self):
        rows = [
            ("A recipe calls for 3/4 cup of flour to make 24 cookies. How much flour is needed to make 36 cookies?",
             "1.12"),
            ("A recipe calls for 0.75 cups of flour to make 24 cookies. How many cups of flour are needed to make 36 cookies?",
             "9 / 8"),
            ("If 6 pencils cost $2.50, how much would 18 pencils cost?", "7.5"),
            ("If 8 pens cost $5, how much would 3 pens cost?", "1.875"),
        ]
        actual = self.routes(rows, keep_family_fraction_v13, keep_family_broad_v13)
        self.assertEqual([r[-2:] for r in actual], [(False, False), (True, False), (False, True), (False, True)])

    def test_v15_rejects_only_closed_role_contradictions(self):
        rows = [
            ("A bus travels 100 miles in 2 hours. What is its average speed in miles per hour?", "3000"),
            ("A truck drives 100 miles in 2 hours. What is its average speed in miles per hour?", "50"),
            ("A plane travels 100 miles in 2 hours. What is its average speed in miles per hour?", "50.002"),
            ("A bicycle moves 100 miles in 2 hours. What is its average speed in miles per hour?", "unknown()"),
            ("If a bag costs $0.15 and is on sale for 10% off, what is the sale price?", "0.14"),
        ]
        actual = self.routes(rows, keep_family_broad_v12, keep_family_broad_v15)
        self.assertEqual([r[-2:] for r in actual], [(True, False)] + [(True, True)] * 4)


class TinyGSMBoundsTests(unittest.TestCase):
    @staticmethod
    def document(question, statements):
        return {"messages": [
            {"role": "user", "content": "Write solution().\n" + question},
            {"role": "assistant", "content": "```python\ndef solution():\n    " + "\n    ".join(statements) + "\n```"},
        ]}

    def test_commission_negative_bound_requires_exact_def_use(self):
        question = (
            "Mira needs to buy a new gaming console which costs $100. She already has $10 saved and delivers "
            "groceries for the neighborhood for $2 per trip and 5% of the price of the groceries. "
            "If she has saved up enough for the console after completing 10 trips, then how many dollars' "
            "worth of groceries did she deliver?"
        )
        body = ["n = 10", "sum_ = 0", "for i in range(n):", "    sum_ += 0.05 * i",
                "earned = sum_ + (2 * n) + 10", "result = earned - 100", "return result"]
        self.assertTrue(has_bound_defect(self.document(question, body)))
        self.assertFalse(has_bound_defect(self.document(question, body[:-2] + ["return 1400"])))
        self.assertFalse(has_bound_defect(self.document(question, body[:3] + ["    sum_ += 0.05 * n"] + body[4:])))
        self.assertFalse(has_bound_defect(self.document(question.replace("$100", "$32.25"),
                                                        body[:-2] + ["result = earned - 32.25", "return result"])))

    def test_shared_stock_bound_requires_returned_aggregate(self):
        question = (
            "Ben is a carpenter. He makes 6 types of furniture. He sells each piece of furniture for $50. "
            "He has 24 planks of wood, 24 nails, 12 screws, 24 hinges, 24 knobs, and 24 handles. "
        )
        ordinals = ["first", "second", "third", "fourth", "fifth", "sixth"]
        kinds = ["table", "chair", "shelf", "cabinet", "dresser", "drawer"]
        extras = ["", "", "", ", and 2 hinges", ", 2 hinges, and 2 knobs", ", 2 hinges, and 1 handle"]
        for ordinal, kind, extra in zip(ordinals, kinds, extras):
            question += f"The {ordinal} type of furniture is a {kind} that requires 2 planks of wood, 2 nails, and 6 screws{extra}. "
        question += "How many pieces of furniture of each type can Ben make with his materials? How much money can he make with his furniture?"
        resources = ["wood", "nails", "screws", "hinges", "knobs", "handles"]
        body = ["price = 50", *(f"{name} = {n}" for name, n in zip(resources, (24, 24, 12, 24, 24, 24)))]
        vectors = [(2, 2, 6, 0, 0, 0)] * 3 + [(2, 2, 6, 2, 0, 0), (2, 2, 6, 2, 2, 0), (2, 2, 6, 2, 0, 1)]
        body.extend(f"bill{i} = {vector}" for i, vector in enumerate(vectors))
        for i, vector in enumerate(vectors):
            limits = ", ".join(f"{resources[j]} // bill{i}[{j}]" for j, n in enumerate(vector) if n)
            body.append(f"count{i} = min({limits})")
        counts = [f"count{i}" for i in range(6)]
        body += ["pieces = " + " + ".join(counts), "money = pieces * price",
                 "result = (" + ", ".join([*counts, "money"]) + ")", "return result"]
        self.assertTrue(has_bound_defect(self.document(question, body)))
        for variant in (
            body[:-4] + [body[-4] + " + 1", *body[-3:]],
            body[:-2] + [body[-2].replace("money)", "price)"), body[-1]],
            body[:-4] + ["pieces = 2", *body[-3:]],
        ):
            self.assertFalse(has_bound_defect(self.document(question, variant)))
        self.assertFalse(has_bound_defect(self.document(question.replace("He has", "After each purchase he has"), body)))


class TinyGSMCountSavingsTests(unittest.TestCase):
    def test_savings_requires_positive_same_quantity_comparison(self):
        q = ("A package of 8 candles costs $29.50, while a single candle costs $4.25. "
             "If you buy the package of 8 candles, how much money do you save compared to buying 8 individual candles?")
        wrong = ["return 29.50 - 8 * 4.25"]
        self.assertTrue(has_count_savings_defect(TinyGSMBoundsTests.document(q, wrong)))
        for question, statements in (
            (q, ["return 8 * 4.25 - 29.50"]),
            (q, ["return -0.001"]),
            (q.replace("$29.50", "$34"), wrong),
            (q.replace("$29.50", "$35"), wrong),
            (q.replace("$29.50", "$4.25", 1).replace("single candle costs $4.25", "single candle costs $29.50"),
             ["return 8 * 29.50 - 4.25"]),
            (q.replace("buying 8 individual", "buying 9 individual"), wrong),
            (q.replace("how much money do you save", "what is the signed price difference"), wrong),
            (q, ["if True:", "    return -4.50", "return 0"]),
        ):
            with self.subTest(question=question, statements=statements):
                self.assertFalse(has_count_savings_defect(TinyGSMBoundsTests.document(question, statements)))

    def test_literal_headcount_does_not_infer_marginals(self):
        q = ("A researcher surveyed 80 participants about their favorite sports and hobbies. "
             "25% of the participants chose basketball and cooking as their two answers, "
             "while 10% said they prefer baseball and painting. How many participants prefer basketball over baseball?")
        wrong = ["total = 80", "return 0.25 * total - 0.10 * total * 0.25 - 0.5"]
        self.assertTrue(has_count_savings_defect(TinyGSMBoundsTests.document(q, wrong)))
        for question, statements in (
            (q, ["return 20"]),  # No unique integer value can be derived from these joint cells.
            (q, ["return 12"]),
            (q, ["return 12.999"]),
            (q.replace("25%", "25"), wrong),
            (q.replace("basketball and cooking as their two answers", "basketball"), wrong),
            (q.replace("How many participants", "What percent of participants"), wrong),
            (q.replace("How many participants", "What is the weighted estimated number of participants who"), wrong),
            (q.replace("How many participants", "What is the expected number of participants who"), wrong),
            (q, ["if True:", "    return 17.5", "return 0"]),
        ):
            with self.subTest(question=question, statements=statements):
                self.assertFalse(has_count_savings_defect(TinyGSMBoundsTests.document(question, statements)))


class TinyGSMV20Tests(unittest.TestCase):
    def test_delivery_rejects_only_invalid_official_extraction(self):
        broken = TinyGSMBoundsTests.document("How many?", ['"""Example:', "```", '"""', "return 2"])
        valid = TinyGSMBoundsTests.document("How many?", ["return 2  # Example fence: ```"])
        broken_response = broken["messages"][1]["content"]
        valid_response = valid["messages"][1]["content"]
        with self.assertRaises(SyntaxError):
            ast.parse(extract_program(broken_response))
        self.assertTrue(has_nested_fence_delivery_defect(broken_response))
        ast.parse(extract_program(valid_response))
        self.assertFalse(has_nested_fence_delivery_defect(valid_response))

    def test_train_arithmetic_requires_closed_contract_and_wrong_result(self):
        packs = (
            "Maya is buying drinks for her party. She and her friends will each drink 3 cans of soda. "
            "There are 5 of them in total. It costs $3.50 to buy a pack of 4 cans. "
            "How much will it cost to buy all the soda?"
        )
        coffee = (
            "Lena has been drinking coffee lately. In the past week, she only drank 4 ounces of coffee on "
            "3 of the days and on the remaining days she only drank 50% of the recommended 8 ounces. "
            "How many ounces of coffee did she drink this week?"
        )
        rectangle = (
            "A rectangle has a perimeter of 42 cm. If the length of the rectangle is 3 "
            "cm longer than twice its width, calculate the area of the rectangle."
        )
        sales = (
            "A company made a total of 30 sales in the last 3 months. In the first month, they made "
            "1/3 of the sales. In the second month, they made 1/4 of the sales. "
            "In the third month, they made the remaining sales. How many sales did the company make in the third month?"
        )
        for label, question, wrong, supported, correct, alternate in (
            ("packs", packs, "10.50", packs, "14",
             packs.replace("all the soda", "exactly 3 packs")),
            ("coffee", coffee, "20", coffee, "28",
             coffee.replace("recommended 8 ounces", "recommended 8 cups")),
            ("rectangle", rectangle, "702", rectangle, "90",
             rectangle.replace("3 cm longer", "3 meters longer")),
            # A quarter of 30 sales is fractional. Use 36 for the integral control.
            ("sales", sales, "12.5", sales.replace("30 sales", "36 sales"), "15",
             sales.replace("How many sales", "What is the expected number of sales")),
        ):
            for variant, prompt, answer, reject in (
                ("wrong", question, wrong, True),
                ("correct", supported, correct, False),
                ("alternate", alternate, wrong, False),
            ):
                with self.subTest(contract=label, variant=variant):
                    document = TinyGSMBoundsTests.document(prompt, [f"return {answer}"])
                    self.assertIs(has_train_arithmetic_defect(document), reject)


class GSM8KSelectionTests(unittest.TestCase):
    @staticmethod
    def formatted(answer):
        task = GSM8K.__new__(GSM8K)
        task.ds = [{
            "question": "There are 4 rows of 8 seats and 3 reservations. How many seats remain?",
            "answer": answer,
        }]
        return task.get_example(0)

    def test_v2_worked_drops_only_if_both_groupings_fail(self):
        trace = (
            "\nThere are 4 rows of 8 seats, so <<4*8=32>>32 seats."
            "\nAfter 3 reservations, <<32-3=29>>29 seats remain.\n#### 29"
        )
        for stated, retain in ((200, False), (50, True), (1250, True)):
            with self.subTest(stated=stated):
                document = self.formatted(f"500/ 2/5 = {stated} seats are already taken." + trace)
                self.assertTrue(keep_worked_arithmetic(document, document))
                self.assertIs(keep_worked_arithmetic_v2(document, document), retain)
                self.assertFalse(keep_broad_arithmetic_v2(document, document))

    def test_v2_broad_ignores_calculator_fragments_and_other_units(self):
        assertion = "500/ 2/5 = 200 seats are already taken."
        for text, retain in (
            (assertion, False),
            ("Earlier output: <<20+1=21>>" + assertion, True),
            ("Earlier output: <<20+1=21>>\n" + assertion, False),
            (assertion + "<<20+1=21>>", True),
            ("500/ 2/5 = 200 centimeters long.", True),
        ):
            with self.subTest(text=text):
                document = self.formatted(text + "\n#### 21")
                self.assertIs(keep_broad_arithmetic_v2(document, document), retain)


class MBPPSelectionTests(unittest.TestCase):
    def test_visible_literals_must_agree_with_requested_counts(self):
        jumps = ("Write a function to check for the number of jumps required of given length "
                 "to reach a point of form (d, 0) from origin in a 2d plane.")
        distinct = "Write a function to count the number of unique lists within a list."
        cases = (
            (jumps, "assert jumps(3, 4, 11) == 3.5", True),
            (jumps, "assert jumps(3, 4, 11) == 3", False),
            (jumps, "assert jumps(3, 4, 11) == 3.0", False),
            (jumps.replace("check for", "estimate"), "assert jumps(3, 4, 11) == 3.5", False),
            (distinct, "assert count([[1], [1], [2]]) == {(1,): 2, (2,): 1}", True),
            (distinct, "assert count([[1], [1], [2]]) == 2", False),
            (distinct[:-1] + " and return a frequency map.",
             "assert count([[1], [1], [2]]) == {(1,): 2, (2,): 1}", False),
            (distinct, "assert count([[1], [2]]) == len({(1,): 1, (2,): 1})", False),
        )
        for prose, assertion, defect in cases:
            with self.subTest(prose=prose, assertion=assertion):
                self.assertIs(has_visible_count_contract_defect(f"{prose}\nYour code should pass this test:\n{assertion}"),
                              defect)

    def test_visible_literals_must_agree_with_explicit_shapes_and_order(self):
        nested = "Write a function to concatenate the given two tuples to a nested tuple."
        matrix = ("Write a function to flatten the given tuple matrix into the tuple list "
                  "with each tuple representing each column.")
        trend = "Write a python function to check whether a sequence of numbers has a decreasing trend or not."
        cases = (
            (nested, "assert f((3, 4), (5, 6)) == (3, 4, 5, 6)", True),
            (nested, "assert f((3, 4), (5, 6)) == ((3, 4), (5, 6))", False),
            (nested.replace("nested tuple", "tuple"), "assert f((3, 4), (5, 6)) == (3, 4, 5, 6)", False),
            (matrix, "assert f([[(1, 2), (3, 4)]]) == '[(1, 3), (2, 4)]'", True),
            (matrix, "assert f([[(1, 2), (3, 4)]]) == [(1, 3), (2, 4)]", False),
            (matrix[:-1] + " and return its string representation.",
             "assert f([[(1, 2), (3, 4)]]) == '[(1, 3), (2, 4)]'", False),
            (trend, "assert f([-4, -3, -2, -1]) == True", True),
            (trend, "assert f([3, 2, 1]) == False", True),
            (trend, "assert f([3, 2, 1]) == True", False),
            (trend, "assert f([3, 3, 2]) == False", False),
            (trend, "assert f([3]) == True", False),
            (trend, "assert f(seq) == True", False),
        )
        for prose, assertion, defect in cases:
            with self.subTest(prose=prose, assertion=assertion):
                prompt = f"{prose}\nYour code should pass this test:\n{assertion}"
                self.assertIs(has_visible_structure_contract_defect(prompt), defect)


class PretrainSelectionTests(unittest.TestCase):
    def test_codeparrot_rejects_real_conflict_not_quoted_example(self):
        conflict = "<<<<<<< HEAD\nvalue = 1\n=======\nvalue = 2\n>>>>>>> topic\n"
        self.assertFalse(keep_codeparrot_source_v2(conflict, {}))
        quoted = 'EXAMPLE = """\n' + conflict + '"""\n'
        self.assertTrue(keep_codeparrot_source_v2(quoted, {}))
        self.assertFalse(keep_codeparrot_source_v2(quoted + conflict, {}))
        quoted_opener = 'EXAMPLE = """\n<<<<<<< demonstration\n"""\n'
        embedded = conflict.replace("value = 1\n", quoted_opener)
        self.assertFalse(keep_codeparrot_source_v2(embedded, {}))

    def test_codeparrot_accepts_operator_after_dedent_at_each_marker(self):
        conflict = "<<<<<<< HEAD\nvalue = 1\n=======\nvalue = 2\n>>>>>>> topic\n"
        block = "if choose:\n    value = 3\n"
        for marker in ("<<<<<<<", "=======", ">>>>>>>"):
            with self.subTest(marker=marker):
                document = conflict.replace(marker, block + marker)
                self.assertFalse(keep_codeparrot_source_v2(document, {}))
                self.assertFalse(keep_codeparrot_broad_v4(document, {}))
                self.assertFalse(keep_codeparrot_examples_v4(document, {}))

    def test_codeparrot_conflict_gate_keeps_conservative_marker_scope(self):
        conflict = "<<<<<<< HEAD\nvalue = 1\n=======\nvalue = 2\n>>>>>>> topic\n"
        crlf = conflict.replace("=======\n", "======= \t\n").replace("\n", "\r\n").rstrip()
        indented = " " + conflict
        self.assertEqual(doc_key(conflict), doc_key(crlf))
        self.assertEqual(doc_key(conflict), doc_key(indented))
        self.assertFalse(keep_codeparrot_source_v2(crlf, {}))
        self.assertTrue(keep_codeparrot_source_v2(indented, {}))
        self.assertFalse(keep_codeparrot_source_v2(
            conflict.replace("=======\n", "||||||| base\nvalue = 0\n=======\n"), {},
        ))
        for document in (
            "".join("# " + line for line in conflict.splitlines(keepends=True)),
            conflict.replace("=======\n", "======= not-a-separator\n"),
            conflict.replace("<<<<<<<", "<<<<<<<<"),
            conflict.replace("value = 2\n", "<<<<<<< nested\nvalue = 2\n"),
            'EXAMPLE = """\n' + conflict,
        ):
            with self.subTest(document=document):
                self.assertTrue(keep_codeparrot_source_v2(document, {}))

    def test_codeparrot_rejects_html_document_not_python_string(self):
        html = "<!DOCTYPE html>\n<html><body><p>Example</p></body></html>\n"
        self.assertFalse(keep_codeparrot_source_v2(html, {}))
        self.assertTrue(keep_codeparrot_source_v2(f"PAGE = {html!r}\n", {}))

    def test_codeparrot_v4_holds_attributed_legacy_problem_without_solver(self):
        document = (
            '"""Problem 23 from Project Euler\n'
            'In this exercise a list gives all the positive integers below a fixed limit.\n'
            'Find the sum of all integers in the list below 300.\n"""\n'
            'print "legacy syntax"\n'
        )
        self.assertTrue(keep_codeparrot_source_v2(document, {}))
        self.assertFalse(keep_codeparrot_broad_v4(document, {}))
        self.assertFalse(keep_codeparrot_examples_v4(document, {}))

    def test_codeparrot_v4_keeps_title_and_number_without_problem_text(self):
        document = '"""Project Euler problem 3 notes."""\nnumber = 600851475143\n'
        self.assertTrue(keep_codeparrot_broad_v4(document, {}))
        self.assertFalse(keep_codeparrot_examples_v4(document, {}))

    def test_codeparrot_rejects_euler_attribution_in_comments_and_prose(self):
        for header in (
            "# problem 41_variant\n# Project Euler\n",
            '"""This script solves the Project Euler problem "Counting sums".\n'
            'The problem is: How many sums can be constructed\nfrom 100 different values?"""\n',
            '"""Project Euler solution\n\nProblem 41: Counting sums\n'
            'A sequence of integers is given below.\n"""\n',
            "# https://projecteuler.net/problem=41\n"
            "# A sequence of integers is given.\n"
            "# How many terms appear in the first 1000 positions?\n",
        ):
            with self.subTest(header=header):
                self.assertFalse(keep_codeparrot_broad_v4(header + "def f(x):\n    return sum(x)\n", {}))
        notes = "# Project Euler links\n# https://projecteuler.net/problem=41\n"
        self.assertTrue(keep_codeparrot_broad_v4(notes + "def f(x):\n    return sum(x)\n", {}))

    def test_codeparrot_v4_recognizes_nonoverlapping_and_wrapped_euler_requests(self):
        for statement in (
            "Project Euler problem 1\nOverview: What follows is the original problem. "
            "Find the sum of all the multiples of 3 or 5 below 1000.",
            "The integers 1 to 10 can all divide the example number without remainder.\n\n"
            "What is the smallest positive integer divisible by all the numbers from 1 to 20?\n\n"
            "https://projecteuler.net/problem=5",
            "Project Euler Problem 56: https://projecteuler.net/problem=56\n\n"
            "Considering powers with natural bases and exponents below 100,\n"
            "what is the maximum digital sum?",
        ):
            with self.subTest(statement=statement):
                document = f'"""{statement}"""\n\ndef f(x):\n    return x + 1\n'
                self.assertFalse(keep_codeparrot_broad_v4(document, {}))

    def test_codeparrot_v4_keeps_related_reading_and_setup_comments(self):
        for prefix in ("Related reading: ", ""):
            with self.subTest(prefix=prefix):
                document = (
                    f"# {prefix}https://projecteuler.net/problem=10\n"
                    "# To run these generic utilities:\n"
                    "# Find the Python 3 interpreter in your current virtual environment.\n"
                    "def triangle(n):\n    return n * (n + 1) // 2\n"
                )
                self.assertTrue(keep_codeparrot_broad_v4(document, {}))

    def test_finemath_rejects_dated_contest_problem_headings(self):
        for date in ("2021 Fall ", "2021\u00a0"):
            with self.subTest(date=date):
                contest = f"# {date}AMC 10B Problems/Problem 23\n\n## Problem\nWrite an equation."
                self.assertFalse(keep_finemath_provenance_v4(contest, {}))

    def test_finemath_requires_canonical_attribution_and_contiguous_mirror_content(self):
        url = "https://leetcode.ca/all/885.html"
        source = f"Formatted question description: {url}"
        title = "# 885. Grid Walk"
        body = "Given a row of cells, return its length.\n\nExample 1:\n\nInput: [1,2]\nOutput: 2"
        for header in (title, f"{title}\n\nMedium\n\n## Description", "## The Task", ""):
            with self.subTest(header=header):
                self.assertFalse(keep_finemath_provenance_v4(f"{source}\n\n{header}\n\n{body}", {}))
        self.assertFalse(keep_finemath_provenance_v4(
            f"{title}\n\n{source}\n\nGiven a row of cells, return its length.\n\nConstraints:\n• 1 <= length <= 10",
            {},
        ))
        for document in (
            f"{source}\n\n{title.replace('885', '705')}\n\n{body}",
            f"{title.replace('885', '705')}\n\n{source}\n\n{body}",
            f"{title}\n\n## Description\n\n{body}\n\nSee {url} for another example.",
            f"{title}\n\n## Description\n\n{body}\n\n{source}",
            f"{source.replace(url, 'https://example.org/redirect?next=' + url)}\n\n{title}\n\n{body}",
            f"{source}/extra\n\n{title}\n\n{body}",
            f"{source}\n\n{title}\n\nNo task is reproduced here.",
            f"{source}\n\n{title}\n\nThe grid is described here.\n\n## A separate task\n\n{body}",
            f"{title}\n\n{body}\n\nleetcode.ca",
        ):
            with self.subTest(document=document):
                self.assertTrue(keep_finemath_provenance_v4(document, {}))

    def test_finemath_requires_both_site_provenance_and_problem_layout(self):
        notice = (
            "All contents and pictures on this website come from the Internet and are updated regularly "
            "every week. They are for personal study and research only, and should not be used for "
            "commercial purposes. Thank you for your cooperation."
        )
        title = "# 4201. Parcel Weights"
        statement = "Given each parcel's weight in grams, return the total weight."
        example = "Example 1:\n\n```Input: [12,8]\nOutput: 20\n```"
        constraints = "Constraints:\n\n• Each weight is between 1 and 30 grams."
        footer = "Easy\n\nleetcode.ca"
        page = "\n\n".join((notice, title, statement, example, constraints, footer))
        self.assertFalse(keep_finemath_provenance_v4(page, {}))
        self.assertFalse(keep_finemath_provenance_v4(page.replace("\n", "\r\n") + "\r\n", {}))
        for omitted in (notice, title, statement, "Example 1:", "Output: 20", constraints):
            with self.subTest(omitted=omitted):
                self.assertTrue(keep_finemath_provenance_v4(page.replace(omitted, ""), {}))
        for citation in ("Related reading: leetcode.ca", "leetcode.ca.example", "leetcode.ca\n\nMy own notes"):
            with self.subTest(citation=citation):
                self.assertTrue(keep_finemath_provenance_v4(page.removesuffix("leetcode.ca") + citation, {}))

    def test_finemath_requires_lc1213_statement_and_both_published_examples(self):
        statement = (
            "Given three integer arrays `arr1`, `arr2` and `arr3`\u00a0**sorted** in **strictly increasing** order, "
            "return a sorted array of **only** the integers that appeared in **all** three arrays."
        )
        first = (
            "**Example 1:**\n\n```\n"
            "Input: arr1 = [1, 2, 3, 4, 5], arr2 = [1, 2, 5, 7, 9], arr3 = [1, 3, 4, 5, 8]\n"
            "Output: [1, 5]\nExplanation: Only 1 and 5 appeared in the three arrays.\n```"
        )
        second = (
            "**Example 2:**\n\n```\n"
            "Input: arr1 = [197,418,523,876,1356], arr2 = [501,880,1593,1710,1870], "
            "arr3 = [521,682,1337,1395,1764]\nOutput: []\n```"
        )
        copy = "\n\n".join((statement, first, second))
        self.assertFalse(keep_finemath_provenance_v4(copy, {}))
        for control in (
            "\n\n".join((statement, first)),
            "\n\n".join((statement, second)),
            copy.replace("arr3 = [521,682,1337,1395,1764]", "arr3 = [521,682,1250,1395,1764]"),
            copy.replace("return a sorted array of", "count"),
            copy.replace(second, "## Independently chosen examples\n\n" + second),
        ):
            with self.subTest(control=control):
                self.assertTrue(keep_finemath_provenance_v4(control, {}))

    def test_finemath_rejects_contest_revision_archive_not_article(self):
        article = "A revision of a worked example\n\nThis article explains how to check an equation by substitution."
        archive = '# Difference between revisions of "2019 AMC 10A Problems"\n\n' + article
        self.assertFalse(keep_finemath_provenance_v4(archive, {}))
        self.assertTrue(keep_finemath_provenance_v4(article, {}))


class RawRepeatReportTests(unittest.TestCase):
    def test_example_cap_does_not_change_counts_or_digest_order(self):
        shards = [("finemath", 0), ("finemath", 1), ("codeparrot", 0)]
        rows = [
            (b"a", 0, 2, 1, 4), (b"a", 1, 1, 2, None), (b"a", 2, 3, 7, 8),
            (b"b", 0, 1, 9, None), (b"b", 2, 1, 10, None),
            (b"c", 1, 1, 0, None),
        ]
        limited, stats = pretrain._exact_repeats(iter(rows), shards, 9, 1)
        suppressed, no_examples = pretrain._exact_repeats(iter(rows), shards, 9, 0)
        self.assertEqual(limited["counts"], {
            "duplicate_groups": 2, "redundant_rows": 6, "cross_shard_groups": 2, "cross_registry_groups": 2,
        })
        self.assertEqual(suppressed["counts"], limited["counts"])
        self.assertEqual(no_examples, stats)
        self.assertEqual(stats[0]["rows_in_repeat_groups"], 3)
        self.assertEqual(stats[0]["rows_with_match_in_other_registry"], 3)
        self.assertEqual(stats[2]["rows_redundant_within_shard"], 2)
        self.assertEqual(suppressed["examples_by_digest_order"], {
            "within_shard": [], "across_shards": [], "across_registries": [],
        })
        first = {"registry": "finemath", "shard": 0, "row": 1}
        self.assertEqual(limited["examples_by_digest_order"], {
            "within_shard": [{"key": "61", "locations": [first, dict(first, row=4)]}],
            "across_shards": [{"key": "61", "locations": [
                first, {"registry": "finemath", "shard": 1, "row": 2},
            ]}],
            "across_registries": [{"key": "61", "locations": [
                first, {"registry": "codeparrot", "shard": 0, "row": 7},
            ]}],
        })

    def test_alias_prefixes_share_shards_with_or_without_review_samples(self):
        with TemporaryDirectory() as temporary:
            base = Path(temporary)
            config = base / "config.json"
            config.write_text(json.dumps({"pretrain": {
                "cached": {"registry": "fineweb"},
                "prefix": {"registry": "fineweb", "num_shards": 1},
                "also_cached": {"registry": "fineweb", "num_shards": 0},
            }}), encoding="utf-8")
            raw = base / "raw" / "HuggingFaceFW--fineweb" / "sample-10BT" / "train"
            raw.mkdir(parents=True)
            text = "Cookie Policy\nPrivacy Policy\n\ufffd\ufffd\ufffd"
            pq.write_table(pa.table({"text": [text, None], "language_score": [0.9, None]}), raw / "00000.parquet")
            pq.write_table(pa.table({"text": [text]}), raw / "00001.parquet")
            args = Namespace(config=config, base_dir=base, scratch_dir=base, sources=None,
                             sample_size=2, seed=1337, max_seq_len=1024, scan_workers=1)
            sampled = pretrain.audit(args)
            args.sample_size = 0
            unsampled = pretrain.audit(args)

        for report in (sampled, unsampled):
            self.assertEqual(report["errors"], [])
            self.assertEqual(list(report["sources"]), ["cached", "prefix", "also_cached"])
            for alias, indices, rows, status in (
                ("cached", [0, 1], 3, "partial"),
                ("prefix", [0], 2, "complete"),
                ("also_cached", [0, 1], 3, "partial"),
            ):
                source = report["sources"][alias]
                self.assertEqual(source["selected_shard_indices"], indices)
                self.assertEqual(source["rows_scanned"], rows)
                self.assertEqual(source["status"], status)
            self.assertEqual(report["exact_repeats"]["indexed_valid_rows"], 2)
            self.assertEqual(report["exact_repeats"]["counts"]["cross_shard_groups"], 1)

        shard = sampled["registries"]["fineweb"]["shards"][0]
        samples = shard["review_samples"]
        self.assertEqual([sample["locator"]["row"] for sample in samples], [0, 1])
        self.assertEqual(samples[0]["signals"], [
            "possible_garbling", "at_least_3_replacement_chars", "multiple_navigation_cues", "language_score_le_0_9",
        ])
        self.assertEqual(shard["targeted_samples"]["null_text"], [samples[1]])
        no_review = unsampled["registries"]["fineweb"]["shards"][0]
        self.assertEqual(no_review["counts"], shard["counts"])
        self.assertEqual(no_review["review_samples"], [])
        self.assertEqual(no_review["targeted_samples"], {})

    def test_non_string_raw_schema_is_not_complete(self):
        with TemporaryDirectory() as temporary:
            base = Path(temporary)
            config = base / "config.json"
            config.write_text('{"pretrain":{"fineweb":{"registry":"fineweb","num_shards":1}}}', encoding="utf-8")
            raw = base / "raw" / "HuggingFaceFW--fineweb" / "sample-10BT" / "train"
            raw.mkdir(parents=True)
            pq.write_table(pa.table({"text": [1, 2]}), raw / "00000.parquet")
            report = pretrain.audit(Namespace(config=config, base_dir=base, scratch_dir=base, sources=None,
                                             sample_size=0, seed=1337, max_seq_len=1024, scan_workers=1))

        self.assertIn("Expected string", report["errors"][0])
        self.assertEqual(report["sources"]["fineweb"]["status"], "partial")
        shard = report["registries"]["fineweb"]["shards"][0]
        self.assertEqual(shard["status"], "invalid_schema")
        self.assertEqual(shard["counts"]["non_string_text"], 2)
        self.assertEqual(report["exact_repeats"]["status"], "partial")


class ProfileScratchTests(unittest.TestCase):
    def test_disappearing_directory_preserves_other_scratch_bytes(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            vanished = root / "vanished"
            vanished.mkdir()
            live = root / "live"
            live.mkdir()
            payload = live / "part"
            payload.write_bytes(b"content")
            (root / "link").symlink_to(payload)
            scandir = os.scandir

            def scan(path):
                if Path(path) == vanished:
                    raise FileNotFoundError(path)
                return scandir(path)

            with patch.object(profile_data_build.os, "scandir", side_effect=scan):
                self.assertEqual(profile_data_build.sample_bytes([root]), 7)


class RecipePinTests(unittest.TestCase):
    def test_shared_registry_uses_longest_ordered_prefix(self):
        base = Path("cache")
        urls = [
            f"https://huggingface.co/api/datasets/HuggingFaceTB/finemath/parquet/finemath-4plus/train/{i}.parquet"
            for i in range(2)
        ]
        pins = {"pretrain": {"finemath": [{"url": url, "sha256": "0" * 64} for url in urls]}, "sft": {}}
        config = {"pretrain": {
            "broad": {"registry": "finemath", "num_shards": 2},
            "worked": {"registry": "finemath", "num_shards": 2},
        }}
        files = recipe._input_files(base, recipe._specs(config), pins)
        root = base / "raw" / "HuggingFaceTB--finemath" / "finemath-4plus" / "train"
        self.assertEqual(files, {
            root / f"{i:05d}.parquet": {"catalog_url": url, "sha256": "0" * 64} for i, url in enumerate(urls)
        })
        config["pretrain"]["worked"]["num_shards"] = 1
        self.assertEqual(recipe._input_files(base, recipe._specs(config), pins), files)
        config["pretrain"]["worked"]["num_shards"] = 3
        with self.assertRaisesRegex(ValueError, "finemath.*locked URL count must equal"):
            recipe._input_files(base, recipe._specs(config), pins)

    def test_repository_drift_fails_before_observing_raw_cache(self):
        cases = (
            ("scripts/data_audit/sft_filters.py", b"# benign selector comment\n",
             "repository input SHA-256 mismatch", "scripts/data_audit/sft_filters.py"),
            ("scripts/tok_train.py", b"# tokenizer writer changed\n",
             "repository input SHA-256 mismatch", "scripts/tok_train.py"),
            ("nanochat/tokenizer.py", b"# tokenizer reader changed\n",
             "repository input SHA-256 mismatch", "nanochat/tokenizer.py"),
            ("data/val/math_val.jsonl", b"{}\n{}\n",
             "repository input SHA-256 mismatch", "data/val/math_val.jsonl"),
            ("data/val/extra.jsonl", b"{}\n", "released suite file roster differs", None),
            ("configs/data/focused.json", b'{"sft":{"tiny":{"registry":"tinygsm"}}}\n\n',
             "repository input SHA-256 mismatch", "configs/data/focused.json"),
            ("configs/data/copy.json", None, "--config must be the pinned checkout file", None),
        )
        for path, data, error, offending_path in cases:
            with self.subTest(path=path), TemporaryDirectory() as directory:
                root = Path(directory)
                config = root / "configs/data/focused.json"
                config_data = b'{"sft":{"tiny":{"registry":"tinygsm"}}}\n'
                files = {}
                for relative in recipe._REPOSITORY_FILES:
                    file = root / relative
                    file.parent.mkdir(parents=True, exist_ok=True)
                    content = config_data if file == config else b"{}\n"
                    file.write_bytes(content)
                    files[relative] = sha256(content).hexdigest()
                mixture = root / "mixture.json"
                mixture.write_text("{}", encoding="utf-8")
                lock = root / "lock.json"
                lock.write_text(json.dumps({
                    "tokenizer_sha256": "0" * 64,
                    "token_bytes_sha256": "0" * 64,
                    "sources": {"sft": {"tiny": "0" * 64}},
                    "repository_inputs": {"config": "configs/data/focused.json", "files": files},
                    "pretrain_mixture_sha256": sha256(b"{}").hexdigest(),
                    "sft_mixture": {"spec": "tiny:1", "train_occurrences": 1, "validation_rows": 1},
                    "raw_inputs": {"pretrain": {}, "sft": {"tinygsm": {}}},
                }), encoding="utf-8")
                cache = root / "cache"
                cache.mkdir()
                (cache / "untouched").write_bytes(b"existing cache content")
                target = root / path
                target.write_bytes(config_data if data is None else data)
                args = Namespace(base_dir=cache, config=target if data is None else config, release_lock=lock,
                                 pretrain_mixture=mixture, verify_exposure=True)
                before = {file: file.read_bytes() for file in root.rglob("*") if file.is_file()}
                with patch.object(recipe, "REPO_ROOT", root):
                    report = recipe.audit(args)
                self.assertEqual(report["status"], "failed")
                self.assertEqual(report["repository_inputs"]["status"], "failed")
                self.assertEqual(report["raw_inputs"]["status"], "not_observed")
                self.assertEqual(report["exposure"]["status"], "not_observed")
                self.assertEqual(len(report["errors"]), 1)
                self.assertIn(error, report["errors"][0])
                if offending_path:
                    self.assertIn(offending_path, report["errors"][0])
                self.assertEqual({file: file.read_bytes() for file in root.rglob("*") if file.is_file()}, before)

    def test_recipe_requires_byte_map_pin_even_without_exposure(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            lock = root / "lock.json"
            lock.write_text(json.dumps({k: {} for k in built.RECIPE_LOCK_FIELDS | {"repository_inputs"}}))
            report = recipe.audit(Namespace(base_dir=root, release_lock=lock, verify_exposure=False))
            self.assertEqual(report["status"], "failed")
            self.assertIn("token_bytes_sha256", report["errors"][0])
            self.assertEqual(report["raw_inputs"]["status"], "not_observed")

    def test_exposure_checks_opaque_tokenizer_files(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            tokenizer = root / "tokenizer"
            tokenizer.mkdir()
            (tokenizer / "tokenizer.pkl").write_bytes(b"opaque tokenizer")
            encoding_pin = sha256(b"opaque tokenizer").hexdigest()
            bytes_pin = sha256(b"opaque byte map").hexdigest()
            byte_map = tokenizer / "token_bytes.pt"
            args = Namespace(base_dir=root, pretrain_mixture="mixture.json")
            lock = {"sft_mixture": {"spec": "tiny:1", "train_occurrences": 1, "validation_rows": 1}}
            with patch("nanochat.dataset.load_mixture", return_value=[]), \
                 patch("tasks.registry.build_sft_mixture", return_value=([0], [0], "")) as load:
                with self.assertRaisesRegex(FileNotFoundError, "token_bytes.pt"):
                    recipe._exposure(args, {}, lock, encoding_pin, bytes_pin, {}, [], [])
                byte_map.write_bytes(b"altered byte map")
                with self.assertRaisesRegex(ValueError, "token bytes SHA-256 mismatch"):
                    recipe._exposure(args, {}, lock, encoding_pin, bytes_pin, {}, [], [])
                load.assert_not_called()
                byte_map.write_bytes(b"opaque byte map")
                report = recipe._exposure(args, {}, lock, encoding_pin, bytes_pin, {}, [], [])
            self.assertEqual(report["token_bytes_sha256"], bytes_pin)
            self.assertEqual(report["status"], "passed")

    def test_built_byte_map_drift_stops_before_released_suite_scan(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            tokenizer = root / "tokenizer"
            tokenizer.mkdir()
            (tokenizer / "tokenizer.pkl").write_bytes(b"opaque tokenizer")
            config = root / "config.json"
            config.write_text('{"sft":{"tiny":{"registry":"tinygsm"}}}')
            lock = root / "lock.json"
            legacy = {"tokenizer_sha256": sha256(b"opaque tokenizer").hexdigest(),
                      "sources": {"sft": {"tiny": "0" * 64}}}
            byte_pin = sha256(b"opaque byte map").hexdigest()
            self.assertEqual(built._release_pins(legacy, [("sft", "tiny")]), (
                legacy["tokenizer_sha256"], None, {("sft", "tiny"): "0" * 64},
            ))
            args = Namespace(base_dir=root, config=config, release_lock=lock, sources=None,
                             seed=1337, sample_size=0, max_seq_len=1024)
            with patch.object(built, "load_suite") as suite:
                for digest, content in [(byte_pin, None), (byte_pin, b"altered byte map"), (None, None)]:
                    with self.subTest(digest=digest, content=content):
                        path = tokenizer / "token_bytes.pt"
                        path.unlink(missing_ok=True)
                        if content is not None:
                            path.write_bytes(content)
                        lock.write_text(json.dumps({**legacy, "token_bytes_sha256": digest}))
                        report = built.audit(args)
                        self.assertEqual(report["status"], "failed")
                        self.assertEqual(report["release_lock"]["token_bytes_status"],
                                         "failed" if digest else "not_observed")
                        self.assertIn("token bytes" if content else "token_bytes", report["errors"][0])
                suite.assert_not_called()


if __name__ == "__main__":
    unittest.main()
