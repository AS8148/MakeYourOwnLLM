"""Behaviour of the TinyGSM recipe and measuring reader (`tinygsm_recipe_closure`)."""

import unittest
from fractions import Fraction as F

from scripts.data_audit.tinygsm_quantity_proofs import compare_quantity_return
from scripts.data_audit.tinygsm_recipe_closure import recipe_closure_claim as recipe


class ClosureTests(unittest.TestCase):
    def expect(self, fn, cases):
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
