"""Behaviour of the TinyGSM event readers on hand-written questions and programs.

`tinygsm_ordered_events` reads counts, stock and purchases in the order they happen;
`tinygsm_fraction_residual` reads a fraction of an amount and what is left of it. Both return the
exact answer of a question, or None when a role, a time or a unit is not bound.
"""

import unittest
from fractions import Fraction as F

from scripts.data_audit.tinygsm_fraction_residual import fraction_residual_claim
from scripts.data_audit.tinygsm_ordered_events import EventClaim
from scripts.data_audit.tinygsm_quantity_proofs import quantity_claim, quantity_evidence


def program(expr):
    return f"```python\ndef solution():\n    return {expr}\n```"


class OrderedEvents(unittest.TestCase):
    def grade(self, q, expression, expected):
        self.assertEqual(quantity_evidence(q, program(expression), events=True)[1], expected)

    def test_count_graph_inverts_links_without_reordering_roles(self):
        q = (
            "Fiona has seven more beads than Idris. Idris has three times as many beads as Jules. "
            "If Fiona has 43 beads, how many beads does Jules have?"
        )
        self.assertEqual(quantity_claim(q, events=True).expected, 12)
        self.grade(q, "(43 - 7) / 3", "agreed")
        self.grade(q.replace("seven more", "seven fewer"), "(43 - 7) / 3", "ambiguous")
        self.grade(q.replace("43 beads", "49 beads"), "(43 - 7) / 3", "wrong")
        self.grade(
            q.replace("beads does Jules", "books does Jules"), "(43 - 7) / 3", "unsupported_prompt"
        )
        self.grade(q.replace("43 beads", "43 bead"), "(43 - 7) / 3", "unsupported_prompt")

    def test_same_names_inconsistent_graph_unbound_counts_and_timing_abstain(self):
        q = "Mira has twice as many dolls as Nils. Nils has 7 dolls. How many dolls does Mira have?"
        self.grade(q.replace("Nils", "Mira"), "7 * 2", "ambiguous")
        self.grade(q.replace("Nils has 7 dolls.", "Mira has 15 dolls."), "7 * 2", "ambiguous")
        self.grade(
            q.replace("Nils has 7 dolls.", "Mira has 14 dolls. Nils has 8 dolls."),
            "7 * 2",
            "ambiguous",
        )
        self.grade(
            q.replace("Nils has 7 dolls.", "Nils has three times as many dolls as Seema."),
            "7 * 2",
            "ambiguous",
        )
        self.grade(
            q.replace("Nils has 7 dolls.", "Nils has 7 dolls today."), "7 * 2", "unsupported_prompt"
        )
        self.grade(q.replace("Nils", "Nİls"), "7 * 2", "unsupported_prompt")
        half = q.replace("twice", "1/2").replace("7 dolls", "9 dolls")
        self.grade(half, "9 // 2", "ambiguous")
        self.grade(half.replace("1/2", "1/0"), "0", "unsupported_prompt")

    def test_group_totals_distinguish_joint_target_and_direction(self):
        q = (
            "Mira has twice as many dolls as Nils. Together, they have 39 dolls. How many "
            "dolls does Nils have?"
        )
        self.grade(q, "39 / 3", "agreed")
        self.grade(q.replace("Nils have", "Mira have"), "39 / 3", "wrong")
        q = (
            "Mira has twice as many dolls as Nils. Nils has 7 dolls. "
            "How many fewer dolls does Nils have than Mira?"
        )
        self.grade(q, "2 * 7 - 7", "agreed")
        self.grade(q.replace("fewer", "more"), "2 * 7 - 7", "ambiguous")
        joint = q.replace(
            "How many fewer dolls does Nils have than Mira?",
            "How many dolls do Mira and Nils have together?",
        )
        self.grade(joint, "3 * 7", "agreed")
        self.grade(joint.replace("Mira and Nils", "Mira and Mira"), "3 * 7", "unsupported_prompt")
        self.grade(joint.replace("have together", "own together"), "3 * 7", "unsupported_prompt")

    def test_ordered_fraction_references_original_remaining_or_unknown(self):
        q = (
            "Ruth has 72 beads. She gave 1/3 of them to Isaac and then donated 1/4 of "
            "Ruth's remaining beads to Noor. "
            "How many beads does Ruth have left?"
        )
        self.grade(
            q, "72 * (1 - 1/3) * (1 - 1/4)", "ambiguous"
        )  # Exact rational agreement, binary-float drift.
        self.grade(q, "(72 - 72/3) * (1 - 1/4)", "agreed")
        self.grade(q.replace("remaining", "original"), "(72 - 72/3) * (1 - 1/4)", "wrong")
        self.grade(
            q.replace("of Ruth's remaining beads", "of them"),
            "72 * (1 - 1/3) * (1 - 1/4)",
            "ambiguous",
        )
        self.grade(
            q.replace("remaining beads", "remaining books"),
            "72 * (1 - 1/3) * (1 - 1/4)",
            "unsupported_prompt",
        )
        self.grade(
            q.replace("72 beads", "70 beads"), "round(70 * (1 - 1/3) * (1 - 1/4))", "ambiguous"
        )
        self.grade(
            q.replace("to Isaac", "to Ruth"), "72 * (1 - 1/3) * (1 - 1/4)", "unsupported_prompt"
        )
        self.grade(
            q.replace("to Noor", "to her"), "72 * (1 - 1/3) * (1 - 1/4)", "unsupported_prompt"
        )
        money = (
            "Ruth has $34.99. She spent 1/4 of it on a book. She spent 1/2 of her "
            "remaining money on a pen. "
            "How much money does Ruth have left?"
        )
        self.grade(money, "round(34.99 * .75 * .5, 2)", "ambiguous")
        q = (
            "Ruth has 48 beads. She gave 12 beads to Isaac and then donated 1/3 of Ruth's "
            "remaining beads to Noor. "
            "How many beads does Ruth have left?"
        )
        self.grade(q, "(48 - 12) * 2 / 3", "agreed")
        self.grade(q.replace("12 beads", "12 bead"), "(48 - 12) * 2 / 3", "unsupported_prompt")

    def test_fractional_recipient_can_bind_later_pronoun_but_not_earlier_one(self):
        q = (
            "Alice has 12 apples. Alice gave 1/3 of them to Beth. She gave half of her "
            "remaining apples. "
            "How many apples does Alice have left?"
        )
        self.grade(q, "(12 - 12/3) / 2", "ambiguous")
        self.grade(q, "12 - 12/3", "ambiguous")
        self.grade(q.replace("to Beth", "to a friend"), "(12 - 12/3) / 2", "ambiguous")
        self.grade(q.replace("to Beth", "to her brother"), "(12 - 12/3) / 2", "agreed")
        self.grade(
            q.replace("to Beth", "to her brother")
            .replace("She gave", "They gave")
            .replace("her remaining", "their remaining"),
            "(12 - 12/3) / 2",
            "ambiguous",
        )
        self.grade(
            q.replace("She gave half of her", "Alice gave half of Alice's"),
            "(12 - 12/3) / 2",
            "agreed",
        )
        self.grade(
            q.replace("She gave half of her", "Alice gave half of her"),
            "(12 - 12/3) / 2",
            "ambiguous",
        )
        self.grade(
            q.replace("She gave half of her", "Beth gave half of her"),
            "(12 - 12/3) / 2",
            "unsupported_prompt",
        )
        unambiguous_before = q.replace("Alice gave 1/3", "She gave 1/3").replace(
            "She gave half of her", "Alice gave half of Alice's"
        )
        self.grade(unambiguous_before, "(12 - 12/3) / 2", "agreed")
        self.grade(
            unambiguous_before.replace("does Alice", "does she"), "(12 - 12/3) / 2", "ambiguous"
        )

    def test_spending_purpose_may_introduce_a_beneficiary(self):
        q = (
            "Alice has $24. Alice spent half of it on Beth. She spent half of her "
            "remaining money on a book. "
            "How much money does Alice have left?"
        )
        self.grade(q, "24 / 2 / 2", "ambiguous")
        self.grade(q.replace("on Beth", "on a friend"), "24 / 2 / 2", "ambiguous")
        self.grade(q.replace("on Beth", "on a bike"), "24 / 2 / 2", "agreed")
        self.grade(
            q.replace("She spent half of her", "Alice spent half of Alice's"),
            "24 / 2 / 2",
            "agreed",
        )

    def test_recipe_scope_distinguishes_portion_inverse_shortfall_and_fill(self):
        q = (
            "A recipe calls for 2 and 1/4 cups of flour. If Tessa wants to make half of the "
            "recipe, how much flour does she need?"
        )
        self.assertEqual(quantity_claim(q, events=True).expected, F(9, 8))
        self.grade(q, "(2 + 1/4) / 2", "agreed")
        self.grade(q.replace("flour does", "sugar does"), "(2 + 1/4) / 2", "unsupported_prompt")
        self.grade(q.replace("does she", "does Sven"), "(2 + 1/4) / 2", "ambiguous")
        reverse = (
            "A recipe calls for 3/4 cup of flour for 1/2 of the recipe. How much flour is "
            "needed for the whole recipe?"
        )
        self.grade(reverse, "(3/4) / (1/2)", "agreed")
        short = (
            "A recipe calls for 3/4 cup of flour, but you only have 1/8 cup. How much more "
            "flour do you need?"
        )
        self.grade(short, "3/4 - 1/8", "agreed")
        fill = (
            "A recipe calls for 3/4 cup of flour. If you only have a 1/8 measuring cup, how "
            "many times do you need to fill it to get the correct amount of flour?"
        )
        self.grade(fill, "(3/4)/(1/8)", "agreed")
        self.grade(
            fill.replace("1/8 measuring", "1/5 measuring"), "math.ceil((3/4)/(1/5))", "ambiguous"
        )
        self.grade(fill.replace("1/8 measuring", "0/8 measuring"), "0", "ambiguous")
        self.grade(fill.replace("1/8 measuring", "1/0 measuring"), "0", "unsupported_prompt")
        ratio = (
            "A recipe calls for 3/4 cup of flour for every 1/2 cup of milk. "
            "If you have 2 cups of milk, how much flour do you need?"
        )
        self.grade(ratio, "(3/4)/(1/2)*2", "agreed")
        self.grade(ratio.replace("how much flour", "how much milk"), "(3/4)/(1/2)*2", "ambiguous")

    def test_half_tie_rounding_variants_abstain_without_affirming(self):
        q = (
            "A recipe calls for 5.35 cups of flour for every 2 cups of milk. "
            "If you have 1 cup of milk, how much flour do you need?"
        )
        self.assertEqual(quantity_claim(q, events=True).expected, F(107, 40))
        self.grade(q, "5.35 / 2", "agreed")
        self.grade(q, "round(5.35 / 2, 2)", "ambiguous")
        self.grade(q, "2.67", "ambiguous")  # Either defensible tie convention.
        self.grade(q, "2.68", "ambiguous")
        self.grade(q, "2.66", "wrong")
        self.grade(q, "2.69", "wrong")
        self.grade(q.replace("5.35", "5.354"), "2.67", "wrong")  # 2.677 is not a tie.
        self.grade(q.replace("5.35", "5.354"), "2.68", "ambiguous")
        self.grade(q.replace("5.35", "5.354"), "round(5.354 / 2, 2)", "ambiguous")

    def test_partition_and_reading_do_not_shift_time_or_color_bases(self):
        q = (
            "There are 48 marbles in a jar. If 1/2 of them are blue and 1/3 of the "
            "remaining marbles are green, "
            "how many green marbles are in the jar?"
        )
        self.grade(q, "48 / 2 / 3", "ambiguous")
        self.grade(q, "48 / 2 / 3 + 1", "ambiguous")
        first_color = q.replace("how many green", "how many blue")
        self.grade(first_color, "48 / 2", "agreed")
        self.grade(first_color, "48 / 2 / 3", "wrong")
        neither = q.replace(
            "how many green marbles are in the jar", "how many marbles are neither blue nor green"
        )
        self.grade(neither, "48 - 48 / 2 - 48 / 2 / 3", "agreed")
        self.grade(q.replace("are green", "are blue"), "48 / 2 / 3", "ambiguous")
        q = (
            "A book has 64 pages. Min read 1/4 of the book on Monday. He read 1/3 of the "
            "remaining pages on Tuesday. "
            "How many pages does Min have left to read?"
        )
        self.grade(q, "64 * (1 - 1/4) * (1 - 1/3)", "agreed")
        self.grade(q.replace("Monday", "the first day"), "64 * (1 - 1/4) * (1 - 1/3)", "ambiguous")
        self.grade(q.replace("He read", "Zed read"), "48 - 16", "unsupported_prompt")

    def test_whole_shopping_ask_not_local_subtotal_or_global_discount_assumption(self):
        q = (
            "Tessa bought 7 pears at $2 each and 3 books for $5 each. How much did she spend "
            "in total?"
        )
        self.grade(q, "7*2 + 3*5", "agreed")
        self.grade(q, "7*2", "wrong")
        self.grade(q.replace("and 3 books", "and 3 book"), "7*2 + 3*5", "unsupported_prompt")
        self.grade(q.replace("in total", "including tax"), "7*2 + 3*5", "unsupported_prompt")
        self.grade(
            q.replace(
                "How much did", "She uses a 10% off coupon for her entire purchase. How much did"
            ),
            "(7*2 + 3*5) * .9",
            "agreed",
        )
        for action in ("gets", "has"):
            ambiguous = q.replace(
                "How much did",
                f"She {action} a 10% off coupon for her entire purchase. How much did",
            )
            self.grade(ambiguous, "(7*2 + 3*5) * .9", "ambiguous")
            self.grade(ambiguous, "7*2 + 3*5", "ambiguous")
        self.grade(
            q.replace(
                "How much did",
                "She redeemed a 10% off coupon for her entire purchase. How much did",
            ),
            "(7*2 + 3*5) * .9",
            "agreed",
        )
        self.grade(
            q.replace("How much did", "She uses a 10% off coupon for the books. How much did"),
            "(7*2 + 3*5) * .9",
            "unsupported_prompt",
        )
        self.grade(
            q.replace(
                "How much did she spend in total?",
                "A cyclist runs 6 miles. How many miles did the cyclist run?",
            ),
            "7*2 + 3*5",
            "unsupported_prompt",
        )
        tiny_tax = q.replace("How much did", "The store charges 8.25% sales tax. How much did")
        self.grade(tiny_tax, "round(29*1.0825, 2)", "ambiguous")


class ResidualFractions(unittest.TestCase):
    def exact(self, q, unit, expected, discrete=True):
        """Check that the reader derives this exact answer, unit and kind."""
        claim = fraction_residual_claim(q)
        self.assertIsInstance(claim, EventClaim)
        self.assertEqual((claim.unit, claim.expected, claim.discrete), (unit, expected, discrete))

    def open(self, q):
        claim = fraction_residual_claim(q)
        self.assertIsNone(claim.expected if claim else None, q)

    def ambiguous(self, q, family):
        """Check that the reader recognises the family but derives no answer."""
        claim = fraction_residual_claim(q)
        self.assertIsInstance(claim, EventClaim)
        self.assertEqual(claim.family, family)
        self.assertIsNone(claim.expected)

    def test_cutoff_does_not_place_untimed_debit(self):
        facts = (
            "Sam has 24 cookies. On the first day, Sam ate half of them. "
            "On the second day, Sam ate half of the remaining cookies. "
        )
        ask = "How many cookies does Sam have left after 2 days?"
        self.ambiguous(facts + "Sam ate 2 cookies. " + ask, "residual_fractional_inventory")
        self.exact(facts + "On the second day, Sam ate 2 cookies. " + ask, "cookie", 4)

    def test_original_and_remaining_not_interchangeable(self):
        q = (
            "Mira baked 120 cookies for a bake sale. She sold 2/5 of the cookies, and sold "
            "1/3 of the "
            "remaining cookies. How many cookies remain unsold?"
        )
        self.exact(q, "cookie", (1 - F(2, 5)) * (1 - F(1, 3)) * 120)
        self.exact(q.replace("remaining", "original"), "cookie", (1 - F(2, 5) - F(1, 3)) * 120)
        for mutation in (
            q.replace("remaining ", ""),
            q.replace("remaining cookies", "remaining books"),
            q.replace("120 cookies", "112 cookies"),
            q.replace("1/3", "8/7"),
            q.replace("1/3", "1/0"),
            q.replace("sold 1/3", "ate 1/3"),
        ):
            self.open(mutation)

    def test_unsold_inventory_cannot_include_nonsale_movements(self):
        q = (
            "Alice has 12 apples. Alice sold 1/3 of them. Alice gave away 2 apples. "
            "How many apples were not sold?"
        )
        self.ambiguous(q, "residual_fractional_inventory")
        self.exact(q.replace("gave away", "sold"), "apple", F(12) * F(2, 3) - 2)
        self.exact(q.replace("were not sold", "does Alice have left"), "apple", F(12) * F(2, 3) - 2)

    def test_receiving_and_actor_after_transfer(self):
        q = (
            "Ava had 150 apples. She gave 2/5 of her apples to her brother, Liam, and then "
            "Ava gave 2/3 of the "
            "remaining apples to her friend, Ethan. How many apples did Ethan get?"
        )
        self.exact(q, "apple", 150 * F(3, 5) * F(2, 3))
        self.exact(q.replace("did Ethan get", "did Liam get"), "apple", 150 * F(2, 5))
        for mutation in (
            q.replace("then Ava", "then she"),
            q.replace("then Ava", "then Liam"),
            q.replace("the remaining", "her remaining"),
            q.replace("did Ethan get", "did Nils get"),
            q.replace("to her brother, Liam", "to Ava"),
        ):
            self.open(mutation)

    def test_time_order_and_cash_cent_conservation(self):
        q = (
            "Rhea started with $200 for the week. On Monday, she spent 1/5 of her money on games. "
            "On Tuesday, Rhea spent 1/4 of the remaining money on books. How much money "
            "does she still have?"
        )
        self.exact(q, "USD", 200 * F(4, 5) * F(3, 4), False)
        for mutation in (
            q.replace("On Monday", "On Wednesday"),
            q.replace("On Tuesday", "In the second week"),
            q.replace("1/4", "1/9"),
            q.replace("on games", "on friends"),
            q.replace("still have?", "still have after 2 days?"),
        ):
            self.open(mutation)
        q = (
            "Sam had 24 cookies. He ate half of them on the first day and a third of what "
            "was left after the "
            "first day on the second day. How many cookies does Sam have left after 2 days?"
        )
        self.exact(q, "cookie", 24 * F(1, 2) * F(2, 3))
        self.open(q.replace("them on the first day", "them on the second day"))

    def test_using_durable_inventory_is_not_a_debit(self):
        self.open(
            "Mary has 56 pens. She uses 1/2 of them and gives 4/7 of the remainder to her "
            "friend. How many pens does Mary have left?"
        )

    def test_named_partition_and_subset(self):
        q = (
            "A bag contains 300 balls. If 7/20 of the balls are white, 1/3 of the "
            "remainder are blue, and the "
            "rest are red, how many balls are neither white nor blue in the bag?"
        )
        self.exact(q, "ball", 300 * F(13, 20) * F(2, 3))
        self.open(q.replace("of the remainder", "of them"))
        self.ambiguous(
            q.replace("balls are neither white nor blue", "red balls are there"),
            "residual_named_fraction_partition",
        )
        self.open(q.replace("in the bag?", "in the jar?"))
        q = (
            "There are 360 students at the school. 1/3 of the students are girls, and 5/12 "
            "of the girls are "
            "left-handed. How many girls are left-handed?"
        )
        self.exact(q, "girls", 360 * F(1, 3) * F(5, 12))
        self.open(q.replace("of the girls are", "of the students are"))
        self.open(q.replace("How many girls", "How many students"))
        self.open(q.replace("360", "361"))

    def test_terminal_remainder_unit_must_match_stock(self):
        q = (
            "A jar contains 12 marbles. 1/3 of them are red. The remaining coins are blue. "
            "How many blue marbles are there in the jar?"
        )
        self.ambiguous(q, "residual_named_fraction_partition")
        scoped = q.replace("blue marbles are there", "marbles are blue but not red")
        self.ambiguous(scoped, "residual_named_fraction_partition")
        self.exact(
            scoped.replace("remaining coins", "remaining marbles"), "marble", F(12) * F(2, 3)
        )
        coins = (
            "A jar contains 12 coins. 1/3 of them are pennies. The remaining coins are dimes. "
            "How many dimes are there in the jar?"
        )
        self.exact(coins, "coin", F(12) * F(2, 3))

    def test_recipe_requires_single_exact_ingredient_and_explicit_scale(self):
        q = (
            "A cake recipe requires 2/3 cup of milk and 1 1/2 cups of flour. If Kevin "
            "wants to make 2/3 of "
            "the recipe, how many cups of flour does he need?"
        )
        self.exact(q, "cup/flour", F(3, 2) * F(2, 3), False)
        self.open(q.replace("does he need", "does Tara need"))
        self.open(q.replace("cups of flour does", "tablespoons of flour does"))
        self.open(q.replace("2/3 of the recipe", "5 cakes"))
        self.open(
            q.replace("cups of flour does he need", "cups of milk and flour does he need in total")
        )
        q = (
            "A recipe for pasta salad serves 10 people and requires 2 cups of pasta, 1/2 "
            "cup of olive oil, "
            "and 1/4 cup of vinegar. If you need to serve 35 people, how much olive oil "
            "will you need?"
        )
        self.exact(q, "cup/olive oil", F(35, 10) * F(1, 2), False)
        q = (
            "A recipe calls for 2 1/2 cups of flour and 1 3/4 cups of sugar to make 12 cookies. "
            "How much flour is needed to make 24 cookies?"
        )
        self.exact(q, "cup/flour", F(5, 2) * F(24, 12), False)
        self.open(q.replace("to make 24 cookies", "to make 24 brownies"))

    def test_measurement_shortfall_partial_fills_and_rounding_requirements(self):
        q = (
            "A recipe calls for 2/3 cup of sugar, but you only have 1/4 cup. How much more "
            "sugar do you need?"
        )
        self.exact(q, "cup/sugar", F(2, 3) - F(1, 4), False)
        for mutation in (
            q.replace("1/4 cup", "1/4 teaspoon"),
            q.replace("1/4 cup", "1/4 cup of flour"),
            q.replace("1/4 cup", "3/4 cup"),
            q.replace("you need?", "you need, rounded to 2 decimal places?"),
        ):
            self.open(mutation)
        q = (
            "A recipe calls for 2 1/2 cups of flour. If you only have 1/2 cup measuring "
            "cup, how many "
            "times do you need to measure to get enough flour?"
        )
        self.exact(q, "fill/flour", F(5))
        self.open(q.replace("1/2 cup measuring cup", "1/3 cup measuring cup"))
        self.open(
            q.replace("1/2 cup measuring cup", "1/2 cup measuring cup and a 1/4 measuring cup")
        )

    def test_fill_requires_agreement_between_target_and_purpose(self):
        q = (
            "A recipe calls for 1/2 cup of flour and 1 cup of sugar. You have a 1/4 measuring cup. "
            "How many times do you need to measure out the flour to get enough sugar?"
        )
        self.ambiguous(q, "residual_recipe_fills")
        self.exact(q.replace("enough sugar", "enough flour"), "fill/flour", F(1, 2) / F(1, 4))

    def test_travel_distance_and_timed_segments_close_independently(self):
        q = (
            "John ran 3/8 miles in the morning and 5/6 miles in the evening. "
            "What is the total distance John ran in miles?"
        )
        self.exact(q, "mile", F(3, 8) + F(5, 6), False)
        self.open(q.replace("morning and 5/6", "morning. 5/6"))
        self.open(q.replace("in the evening", "in the morning"))
        self.exact(q.replace("and 5/6", "and ran 5/6"), "mile", F(3, 8) + F(5, 6), False)
        self.open(q.replace("and 5/6", "and Ben ran 5/6"))
        self.open(q.replace("and 5/6 miles", "and ran 5/6 kilometers"))
        q = (
            "A train travels 400 km. It travels 50 km/h for the first half of the distance "
            "and 80 km/h "
            "for the second half of the distance. How many minutes did it take to complete "
            "the journey?"
        )
        self.exact(q, "minute", 60 * (F(200, 50) + F(200, 80)), False)
        for mutation in (
            q.replace("minutes", "minutes or hours"),
            q.replace("How many minutes", "How long"),
            q.replace("half of the distance", "half of the time"),
            q.replace("80 km/h", "80 mph"),
            q.replace("second half", "first half"),
            q.replace("and 80", "and a bus travels 80"),
        ):
            self.open(mutation)
        q = (
            "A car traveled a distance of 240 km. If the car traveled at an average speed "
            "of 60 km/h "
            "for the first half of the distance and 80 km/h for the second half of the distance, "
            "what was the total travel time in hours?"
        )
        self.exact(q, "hour", F(120, 60) + F(120, 80), False)

    def test_distance_legs_need_disjoint_positions(self):
        q = (
            "Alice walked 1/2 mile in the morning. Alice walked 1 mile on Monday. "
            "How many miles did Alice walk in total?"
        )
        self.ambiguous(q, "residual_fractional_distance")
        self.ambiguous(
            q.replace(" in the morning", "").replace(" on Monday", ""),
            "residual_fractional_distance",
        )
        self.exact(q.replace("on Monday", "in the afternoon"), "mile", F(1, 2) + 1, False)
        self.exact(q.replace("walked 1 mile", "walked another 1 mile"), "mile", F(1, 2) + 1, False)

    def test_two_route_fractions_need_positional_or_remainder_link(self):
        q = (
            "A car travels 90 miles. It travels half of the distance at 30 mph. "
            "It travels half of the distance at 30 mph. How many hours did it take to "
            "complete the trip?"
        )
        self.ambiguous(q, "residual_fractional_trip_time")
        self.ambiguous(
            q.replace("at 30 mph. How", "at 45 mph. How"), "residual_fractional_trip_time"
        )
        remainder = q.replace(
            "It travels half of the distance at 30 mph. How",
            "It travels the remaining distance at 45 mph. How",
        )
        self.exact(remainder, "hour", F(45, 30) + F(45, 45), False)

    def test_two_distinct_schedules_require_bound_total_roles(self):
        q = (
            "Ethan ran 2/3 of a mile every day for 30 days. Olivia ran 1/2 of a mile every day for "
            "25 days. How many miles did Ethan and Olivia run altogether?"
        )
        self.exact(q, "mile", 30 * F(2, 3) + 25 * F(1, 2), False)
        self.exact(
            q.replace("Ethan and Olivia run", "the two runners run"), "mile", F(65, 2), False
        )
        self.open(q.replace("Ethan and Olivia run", "they run"))
        self.open(q.replace("Olivia ran", "Ethan ran"))
        self.open(q.replace("Olivia ran", "Olivia walked"))
        self.open(q.replace("Ethan and Olivia run", "Ethan and Aida run"))

    def test_no_additive_yield_or_multiple_problems(self):
        self.open(
            "A juice recipe requires 1/2 cup of lime juice and 1/3 cup of water. How much "
            "lemonade is produced?"
        )
        self.open(
            "A recipe calls for 2/3 cup of sugar. How much sugar for half? How much sugar "
            "for a quarter?"
        )
        self.open(
            "A recipe calls for 2/3 cup of sugar. If you want to double it, how much of "
            "each ingredient do you need?"
        )
