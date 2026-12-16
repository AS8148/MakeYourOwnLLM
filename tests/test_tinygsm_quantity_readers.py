"""Behaviour of the TinyGSM quantity readers on hand-written questions and programs.

`quantity_claim` (`tinygsm_quantity_proofs`) and `recipe_closure_claim` (`tinygsm_recipe_closure`)
derive the answer a question asks for from the question alone; `compare_quantity_return` compares
it with the value the program returns. The TinyGSM filter uses them as independent readers: a
reader that cannot bind every quantity abstains instead of judging.
"""

import unittest
from fractions import Fraction
from fractions import Fraction as F
from unittest import TestCase

from scripts.data_audit.tinygsm_ordered_events import EventClaim, _is_event_question
from scripts.data_audit.tinygsm_quantity_proofs import (
    compare_quantity_return,
    quantity_claim,
    quantity_evidence,
)
from scripts.data_audit.tinygsm_recipe_closure import recipe_closure_claim as recipe

MOTION = "A train travels 60 miles per hour. How far will it travel in 3 hours?"


JOINT = (
    "Ada can paint a fence in 4 hours and Ben can paint the same fence in 12 hours. "
    "If they work together, how many hours will it take them to paint the fence?"
)


COUNTS = (
    "Ada has 16 stickers. Her friend gave her 8 more stickers and then she gave away 4 stickers. "
    "How many stickers does Ada have left?"
)


RATIO = (
    "The ratio of boys to girls in a class is 2:3. If there are 18 girls in the class, "
    "how many boys are there?"
)


SHARES = (
    "Ada has 24 stickers. She wants to divide them equally among herself and 3 friends. "
    "How many stickers will each person get?"
)


PRICE = "The price of a t-shirt is $28. If the price is increased by 25%, what is the new price?"


def code(body, imports=""):
    program = "\n".join("    " + line for line in body.splitlines())
    return f"```python\n{imports}def solution():\n{program}\n```"


class QuantityReaderTests(unittest.TestCase):
    def assertVerdict(self, q, body, verdict, imports=""):
        self.assertEqual(quantity_evidence(q, code(body, imports))[1], verdict)

    def test_prompt_only_expected_units_and_inverse_rate(self):
        self.assertEqual(quantity_claim(MOTION).expected, 180)
        self.assertEqual(quantity_claim(MOTION).unit, "mile")
        duration = (
            "A train travels 60 miles per hour. How many minutes will it take the train to "
            "travel 50 miles?"
        )
        self.assertEqual(quantity_claim(duration).expected, 50)
        self.assertVerdict(duration, "return 50 / 60", "wrong")
        self.assertVerdict(duration, "return 50 / 60 * 60", "agreed")
        self.assertVerdict(
            duration.replace("many minutes", "long"), "return 50 / 60 * 60", "ambiguous"
        )
        self.assertVerdict(
            MOTION.replace("in 3 hours", "in 3 hours and 30 minutes"),
            "return 60 * (3 + 30 / 60)",
            "agreed",
        )
        self.assertVerdict(JOINT, "return 1 / (1 / 4 + 1 / 12)", "agreed")
        self.assertVerdict(JOINT, "return (4 + 12) / 2", "wrong")
        self.assertVerdict(JOINT.replace("12 hours", "12 days"), "return 3", "ambiguous")
        self.assertVerdict(
            JOINT.replace("the same fence in", "another fence in"), "return 3", "unsupported_prompt"
        )
        self.assertVerdict(JOINT.replace("Ben can paint", "Ada can paint"), "return 3", "ambiguous")

    def test_counts_comparison_and_same_template_changes(self):
        self.assertVerdict(COUNTS, "return 16 + 8 - 4", "agreed")
        self.assertVerdict(
            COUNTS.replace("gave away 4", "gave away 6"), "return 16 + 8 - 4", "wrong"
        )
        self.assertVerdict(
            COUNTS.replace("gave her 8", "gave him 8"), "return 16 + 8 - 4", "ambiguous"
        )
        self.assertVerdict(
            COUNTS.replace("8 more stickers", "8 more pencils"),
            "return 16 + 8 - 4",
            "unsupported_prompt",
        )
        self.assertVerdict(SHARES, "return 24 // (1 + 3)", "agreed")
        self.assertVerdict(SHARES.replace("herself and ", ""), "return 24 // (1 + 3)", "wrong")
        comparison = (
            "Ada has 4 fewer books than Ben. If Ben has 30 books, how many books does Ada have?"
        )
        self.assertVerdict(comparison, "return 30 - 4", "agreed")
        self.assertVerdict(comparison.replace("fewer", "more"), "return 30 - 4", "wrong")
        self.assertVerdict(comparison.replace("30 books", "3 books"), "return 0", "ambiguous")
        self.assertVerdict(
            "Ada has 20 stickers. She gives away 1/4 of them. How many stickers does she "
            "have left?",
            "return 20 * (1 - 1/4)",
            "agreed",
        )

    def test_ratio_and_percentage_keep_denominator_and_categories(self):
        self.assertVerdict(RATIO, "return 18 * 2 / 3", "agreed")
        self.assertVerdict(RATIO.replace("2:3", "3:2"), "return 18 * 2 / 3", "wrong")
        self.assertVerdict(
            RATIO.replace("18 girls", "18 students"), "return 18 * 2 / 5", "ambiguous"
        )
        roster = (
            "A school has 450 students. If 40% of them are girls, how many boys are there in "
            "the school?"
        )
        self.assertVerdict(roster, "return 450 * .60", "ambiguous")
        self.assertVerdict(
            roster.replace("are girls,", "are girls and the rest are boys,"),
            "return 450 * .60",
            "agreed",
        )
        self.assertVerdict(roster.replace("many boys", "many girls"), "return 450 * .40", "agreed")
        self.assertVerdict(PRICE, "return 28 * 1.25", "agreed")
        self.assertVerdict(PRICE.replace("increased", "decreased"), "return 28 * 1.25", "wrong")
        self.assertVerdict(
            PRICE.replace("$28", "$28.01"), "return round(28.01 * 1.25, 2)", "ambiguous"
        )
        reversed_change = (
            "A number is increased by 40% and the result is decreased by 25%. "
            "If the final result is 84, what was the original number?"
        )
        self.assertEqual(quantity_claim(reversed_change).expected, 80)
        self.assertVerdict(
            reversed_change, "return 84 / (1.4 * .75)", "ambiguous"
        )  # One-ulp binary drift.
        self.assertVerdict(reversed_change, "return 84 * 100 / 105", "agreed")

    def test_ambiguity_and_source_boundaries(self):
        reading = (
            "A book has 19 pages. If you read 7 pages per day, how many days will it take to "
            "finish the book?"
        )
        self.assertVerdict(reading, "return 3", "ambiguous")
        minimum = (
            "A book has 19 pages. If you can read at most 7 pages per day, "
            "what is the minimum number of days needed to finish the book?"
        )
        self.assertVerdict(minimum, "return math.ceil(19 / 7)", "agreed", "import math\n")
        self.assertVerdict(minimum, "return 19 // 7", "wrong")
        self.assertVerdict("What is 100% of 2.68?", "return round(2.675, 2)", "ambiguous")
        self.assertEqual(
            quantity_claim(JOINT.replace("12 hours", "5 hours")).expected, Fraction(20, 9)
        )
        self.assertVerdict(
            JOINT.replace("12 hours", "5 hours"), "return round(20 / 9, 3)", "ambiguous"
        )
        for malformation in (
            MOTION.replace("60", "６０"),
            MOTION.replace("3 hours", "3\u00a0hours"),
            MOTION + "\u200b",
        ):
            self.assertVerdict(malformation, "return 60 * 3", "unsupported_prompt")
        self.assertEqual(
            quantity_evidence(MOTION, "```python\n# ```\ndef solution():\n    return 60 * 3\n```")[
                1
            ],
            "unsupported_return",
        )
        self.assertVerdict(MOTION, "return 60 * 3 # sujét", "unsupported_return")
        self.assertVerdict(MOTION, "return 1e-99999999", "unsupported_return")
        self.assertVerdict(MOTION, "return print(60 * 3)", "unsupported_return")

    def test_return_dataflow_and_taken_branch_only(self):
        self.assertVerdict(MOTION, "n = 60 * 3\nreturn 180", "literal_agreed")
        self.assertVerdict(MOTION, "n = 60 * 3\nreturn 180 + n * 0", "literal_agreed")
        self.assertVerdict(MOTION, "if False:\n    return 60 * 3\nreturn 180", "literal_agreed")
        self.assertVerdict(
            MOTION, "n = 60\nif 3 > 2:\n    n *= 3\nelse:\n    n *= 4\nreturn n", "agreed"
        )
        self.assertVerdict(
            MOTION, "if .1 + .2 == .3:\n    return 60 * 3\nreturn 80", "unsupported_return"
        )
        self.assertVerdict(
            MOTION, "if False:\n    min = 1\nreturn min(60 * 3, 200)", "unsupported_return"
        )
        self.assertVerdict(
            MOTION, "if False:\n    __debug__ = True\nreturn 60 * 3", "unsupported_return"
        )
        self.assertVerdict(MOTION, "return 60 * 2\nreturn 60 * 3", "wrong")


class RecipeReaderTests(unittest.TestCase):
    def expect(self, fn, cases):
        """Check the answer a reader derives for each prompt (None: it abstains)."""
        for prompt, expected in cases:
            with self.subTest(prompt=prompt):
                claim = fn(prompt)
                self.assertEqual(claim.expected if claim else None, expected)

    def test_recipes_bind_output_unit_actor_and_yield(self):
        self.expect(
            recipe,
            [
                (
                    "A recipe calls for 2/3 cups of sugar and makes 20 cookies. How much "
                    "sugar will be needed to make 50 cookies?",
                    F(5, 3),
                ),
                (
                    "A recipe for cookies calls for 2 cups of sugar to make 24 cookies. "
                    "How much sugar is needed to make 36 cookies using the same recipe?",
                    F(3),
                ),
                (
                    "A cake recipe calls for 3 eggs for every 2 cups of flour. If Jane "
                    "needs 6 cups of flour, how many eggs will she need?",
                    F(9),
                ),
                (
                    "A recipe calls for 2 cups of flour for every 3 eggs. If you need to "
                    "use 6 eggs, how much flour will you need?",
                    F(4),
                ),
                (
                    "A recipe calls for 2 cups of flour for every 3 eggs. If you only have "
                    "6 eggs, how much flour will you need?",
                    None,
                ),
                (
                    "A recipe calls for 2 cups of sugar and makes 12 cookies. How much "
                    "sugar will be needed to make 24 muffins?",
                    None,
                ),
                (
                    "A recipe calls for 2 cups of sugar and makes 12 cookies. How many "
                    "grams of sugar will be needed to make 24 cookies?",
                    None,
                ),
                (
                    "A recipe calls for 2 cups of sugar and 1 cup of flour to make 12 "
                    "cookies. How much sugar and flour are needed to make 24 cookies?",
                    None,
                ),
                (
                    "A recipe calls for 2 cups of sugar and makes 12 cookies. Jane wants "
                    "to make 24 cookies. How much sugar will Sam need?",
                    None,
                ),
                (
                    "A recipe calls for 2 cups of flour and 1 cup of sugar to make 12 "
                    "cookies. How many cups of sugar are needed to make 60 cookies?",
                    F(5),
                ),
                (
                    "A recipe calls for 2 cups of flour to make 1 dozen cookies. How much "
                    "flour is needed to make 6 cookies?",
                    F(1),
                ),
                (
                    "A recipe calls for 2 cups of flour. Sarah has 1 and a half cups. How "
                    "much more flour does she need to complete the recipe?",
                    F(1, 2),
                ),
                (
                    "A recipe calls for 2 cups of flour and 3 cups of sugar. Sarah has 1 "
                    "cup of sugar. How much more flour does she need to complete the "
                    "recipe?",
                    None,
                ),
                (
                    "A recipe calls for 3/4 cup of sugar for every 2 cups of flour. How "
                    "much sugar is needed for a recipe that calls for 8 cups of flour?",
                    F(3),
                ),
            ],
        )

    def test_tool_and_capacity_semantics(self):
        self.expect(
            recipe,
            [
                (
                    "Jane needs to measure 3/4 cup of flour. She is using a 1/4-cup scoop. "
                    "How many scoops of flour does Jane need?",
                    F(3),
                ),
                (
                    "Jane needs to measure 3/4 cup of flour. She is using a 1/2-cup scoop. "
                    "How many scoops of flour does Jane need?",
                    None,
                ),
                (
                    "Jane needs to measure 3/4 cup of flour. She is using a 1/2-cup scoop. "
                    "How many scoops of flour does Jane need if the final fill can be "
                    "partial?",
                    F(2),
                ),
                (
                    "A tank can hold 40 liters. If the tank is 75% filled with water, how "
                    "many liters of water are in the tank?",
                    F(30),
                ),
                (
                    "A tank can hold 40 liters. If the tank is 75% filled with water, how "
                    "many gallons of water are in the tank?",
                    None,
                ),
                (
                    "A tank has 40 liters of water. If the tank is 75% filled with water, "
                    "how many liters of water are in the tank?",
                    None,
                ),
                (
                    "A tank can hold 40 liters. If the tank is 75% full, how many liters "
                    "of water are in the tank?",
                    None,
                ),
                (
                    "A water tank can hold 200 liters of water. If it is currently 60% "
                    "full, how many liters of water are in the tank?",
                    F(120),
                ),
                (
                    "A water tank can hold 300 liters of water. It is currently filled to "
                    "80% of its capacity. How many liters of water are needed to fill the "
                    "tank completely?",
                    F(60),
                ),
                (
                    "A tank can hold 200 liters of water. If it is already filled with 150 "
                    "liters of water, how much more water can it hold?",
                    F(50),
                ),
                (
                    "A water tank can hold 100 liters of water. The fish tank is half full "
                    "of water. How many liters of water are in the water tank?",
                    None,
                ),
                (
                    "A water tank can hold 100 liters of water. The tank is half full of "
                    "water. How many liters of water are in the water tank?",
                    F(50),
                ),
                (
                    "A water tank can hold 100 liters of water. The water tank is half "
                    "full of water. How many liters of water are in the fish tank?",
                    None,
                ),
                (
                    "A recipe calls for 2 cups of sugar. If you only have a quarter cup "
                    "measuring cup, how many times do you need to fill the measuring cup "
                    "to get 2 cups?",
                    F(8),
                ),
                (
                    "A recipe calls for 2 cups of sugar. If you only have a quarter cup "
                    "measuring cup, how many times do you need to fill the measuring cup "
                    "to get 3 cups?",
                    None,
                ),
            ],
        )

    def test_recipe_conversion_binds_rate_ingredient_and_direction(self):
        self.expect(
            recipe,
            [
                (
                    "A recipe calls for 2 1/2 cups of flour. If there are 16 tablespoons "
                    "in a cup, how many tablespoons of flour are needed?",
                    F(40),
                ),
                (
                    "A recipe calls for 8 tablespoons of flour. If there are 16 "
                    "tablespoons in a cup, how many cups of flour are needed?",
                    F(1, 2),
                ),
                (
                    "A recipe calls for 2 1/2 cups of flour. If there are 16 tablespoons "
                    "in a cup, how many tablespoons of sugar are needed?",
                    None,
                ),
                (
                    "A recipe calls for 2 1/2 cups of flour. If there are 16 tablespoons "
                    "of sugar in a cup of sugar, how many tablespoons of flour are needed?",
                    None,
                ),
                (
                    "A recipe calls for 2 1/2 cups of flour. If there are 0 tablespoons in "
                    "a cup, how many tablespoons of flour are needed?",
                    None,
                ),
                (
                    "A recipe calls for 2 1/2 cups of flour. If a cup holds 8 ounces, how "
                    "many ounces of flour are needed?",
                    None,
                ),
                (
                    "A recipe calls for 2 1/2 cups of flour. If one cup of flour equals "
                    "120 grams of flour, how many grams of flour are needed?",
                    F(300),
                ),
            ],
        )
        prompt = (
            "A recipe calls for 2/3 cup of flour. If a cup holds 16 tablespoons, how many "
            "tablespoons of flour are needed?"
        )
        claim = recipe(prompt)
        self.assertEqual(claim.expected, F(32, 3))
        for actual, status in (("32 / 3", "agreed"), ("10.66", "ambiguous"), ("10.65", "wrong")):
            response = f"```python\ndef solution():\n    return {actual}\n```"
            result = compare_quantity_return(
                response, claim.expected, discrete=False, decimal_truncation=True
            )
            self.assertEqual(result, status)


def response(expression):
    return f"```python\ndef solution():\n    return {expression}\n```"


class EventReaderWithReturnComparison(TestCase):
    def test_event_admission_uses_original_prompt(self):
        for code in range(128):
            char = chr(code)
            with self.subTest(code=code):
                self.assertEqual(_is_event_question(f"a{char}b"), code >= 32 or char in "\t\n\r")
        self.assertTrue(_is_event_question("x" * 720))
        self.assertFalse(_is_event_question("x" * 721))
        self.assertFalse(_is_event_question("café"))

    def test_only_real_roundings_or_truncations_abstain_for_residual_continuous(self):
        c = EventClaim("fixture", "mile", Fraction(296, 100), False)
        self.assertEqual(
            compare_quantity_return(response("2.9"), c.expected, discrete=False), "wrong"
        )
        self.assertEqual(
            compare_quantity_return(
                response("2.9"), c.expected, discrete=True, decimal_truncation=True
            ),
            "wrong",
        )
        self.assertEqual(
            compare_quantity_return(
                response("2.9"), c.expected, discrete=False, decimal_truncation=True
            ),
            "ambiguous",
        )
        self.assertEqual(
            compare_quantity_return(response("296/100"), c.expected, discrete=False), "agreed"
        )
