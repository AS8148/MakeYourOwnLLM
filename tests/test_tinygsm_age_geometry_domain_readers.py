"""Behaviour of the TinyGSM age, geometry, static-return and impossible-domain readers.

The questions and programs are written by hand. `paid_domain_contradiction` flags a program whose
final return is impossible for what the question counts (a negative amount, a fraction of a
whole object) and stays silent when the question does not bind a single domain.
"""

import unittest

import pytest

from scripts.data_audit.tinygsm_other_age import age_claim
from scripts.data_audit.tinygsm_other_geometry import geometry_claim, geometry_vector
from scripts.data_audit.tinygsm_paid_domain import paid_domain_contradiction
from scripts.data_audit.tinygsm_static_numeric import numeric_return
from scripts.data_audit.tinygsm_static_other import (
    NonNumericReturn,
    extended_numeric_return,
)


def program(*lines, prefix=""):
    fn = "def solution():\n    " + "\n    ".join(lines)
    return f"```python\n{prefix}{fn}\n```"


class AgeGeometryAndStaticReaders(unittest.TestCase):
    def test_cylindrical_dimensions_are_not_a_rectangular_volume(self):
        q = "A cylindrical tank measures 10 cm by 4 cm by 4 cm. What is its volume?"
        self.assertIsNone(geometry_claim(q))
        self.assertEqual(geometry_claim(q.replace("cylindrical", "rectangular"))[1], 160)

    def test_ages_bind_both_people_to_time(self):
        q = (
            "In five years, Kayla will be three times as old as Max. If Max is currently seven "
            "years old, how old is Kayla?"
        )
        self.assertEqual(age_claim(q)[1], 31)
        q = (
            "In 8 years, Sarah will be 3 times the age that Jack is currently. If Jack is "
            "currently 12 years old, how old is Sarah now?"
        )
        self.assertEqual(age_claim(q)[1], 28)
        self.assertIsNone(age_claim(q.replace("how old is Sarah now?", "how old are they now?")))
        self.assertIsNone(
            age_claim("Ada is 3 times older than Bea. Bea is 10 years old. How old is Ada?")
        )
        self.assertIsNone(
            age_claim(
                "Five years ago, Ann was twice as old as Bo. Bo is 2 years old. How old is Ann now?"
            )
        )
        self.assertIsNone(
            age_claim("In 5 years, Ann will be currently 12 years old. How old is Ann now?")
        )
        self.assertIsNone(age_claim("Ann is 9 years old. What will be Ann's age?"))
        self.assertIsNone(
            age_claim(
                "Ann is 9 years old and Bea is 10 years old. What will be the sum of their ages?"
            )
        )

    def test_future_sum_and_bounded_return(self):
        q = (
            "Emily and Jack are best friends. Emily is 7 years old and Jack is 10 years old. "
            "In how many years will their combined age be 35 years old?"
        )
        self.assertEqual(age_claim(q)[1], 9)
        block = [
            "years = 0",
            "age = 17",
            "while age < 35:",
            "    years += 1",
            "    age += 2",
            "return years",
        ]
        self.assertEqual(extended_numeric_return(program(*block)).actual, 9)
        self.assertIsNone(extended_numeric_return(program("while True:", "    pass", "return 9")))

    def test_geometry_unit_binding_and_inverse(self):
        q = (
            "A rectangular room has a length of 8 meters and a width of 5 meters. What is the "
            "area of the room in square meters?"
        )
        self.assertEqual(geometry_claim(q)[1], 40)
        self.assertIsNone(geometry_claim(q.replace("5 meters", "5 feet")))
        self.assertIsNone(geometry_claim(q.replace("square meters", "square feet")))
        self.assertIsNone(geometry_claim(q.replace("of the room", "of the garden")))
        inverse = "The area of a square is 25 square meters. What is the perimeter of the square?"
        self.assertEqual(geometry_claim(inverse)[1], 20)
        self.assertIsNone(geometry_claim(inverse.replace("25", "26")))
        self.assertIsNone(
            geometry_claim(
                "A rectangle has a perimeter of 60 cm and an area of 180 square "
                "centimeters. What are its dimensions?"
            )
        )

    def test_rectangular_dimensions_resolve_both_axes(self):
        q = (
            "The perimeter of a rectangle is 26 cm. If the width is 2 cm less than twice the "
            "length, what is the area of the rectangle?"
        )
        self.assertEqual(geometry_claim(q)[1], 40)
        self.assertIsNone(geometry_claim(q.replace("2 cm less", "2 feet less")))
        self.assertIsNone(geometry_claim(q.replace("twice the length", "twice the width")))
        q = (
            "The width of a rectangle is 11 centimeters and the length is 7 centimeters. What "
            "is the area of the rectangle?"
        )
        self.assertEqual(geometry_claim(q)[1], 77)

    def test_right_triangle_and_round_solid(self):
        q = "A right triangle has legs measuring 3 cm and 4 cm. What is its hypotenuse?"
        self.assertEqual(geometry_claim(q)[1], 5)
        self.assertIsNone(geometry_claim(q.replace("4 cm", "4 meters")))
        cylinder = (
            "A cylindrical container has a radius of 5 cm and a height of 12 cm. What is the "
            "volume of the container in cubic centimeters (use π = 3.14)?"
        )
        self.assertEqual(geometry_claim(cylinder)[1], 942)
        self.assertIsNone(geometry_claim(cylinder.replace("the volume", "the surface area")))

    def test_multi_output_vector_claim(self):
        q = "A rectangle has a length of 8 cm and a width of 5 cm. What is its perimeter and area?"
        self.assertEqual(geometry_vector(q), (26, 40))

    def test_bounded_range_path_and_chained_assignment(self):
        loops = [
            "days = 0",
            "for week in range(1, 11):",
            "    days += 7",
            "result = total = days",
            "return result",
        ]
        self.assertEqual(extended_numeric_return(program(*loops)).actual, 70)
        self.assertIsNone(extended_numeric_return(program(*loops, "range = 5")))
        self.assertIsNone(
            extended_numeric_return(program(*[line.replace("11", "1000000") for line in loops]))
        )

    def test_extended_reader_retains_distinct_source_scope(self):
        ordinary = program("return 3 + 4")
        expected = numeric_return(ordinary)
        self.assertEqual(expected.actual, 7)
        self.assertEqual(extended_numeric_return(ordinary), expected)

        unicode_comment = program("# café", "return 3 + 4")
        self.assertIsNone(numeric_return(unicode_comment))
        self.assertEqual(extended_numeric_return(unicode_comment), expected)

    def test_extended_reader_rejects_unknown_names_and_shadowed_math(self):
        self.assertIsNone(extended_numeric_return(program('ignored = f"{unknown()}"', "return 64")))
        self.assertIsNone(extended_numeric_return(program("unknown", "return 64")))
        self.assertIsNone(
            extended_numeric_return(
                program("return math.sqrt(64)", "math = 8", prefix="import math\n")
            )
        )
        self.assertIs(extended_numeric_return(program("area = 64", "pass")), NonNumericReturn.NONE)


def _reply(code):
    return f"```python\n{code}\n```"


def _return(expression):
    return _reply(f"def solution():\n    return {expression}")


_MARBLES = (
    "Lina put 45 marbles in a bucket. She gave some away. How many marbles are left in the bucket?"
)


_WATER = "The rain filled a barrel with 30 liters of water. How much water is left in the barrel?"


_TIME = "A train travels at 80 miles per hour. How long will it take to travel 40 miles?"


@pytest.mark.parametrize(
    ("question", "expression", "reason"),
    [
        (_MARBLES, "91/2", "off_integer_lattice"),
        (_MARBLES, "-3/2", "below_zero"),
        (_WATER, "-3/2", "below_zero"),
        (_TIME, "-3/2", "below_zero"),
        ("Lina was 5 years old two years ago. How old is Lina now?", "-1", "below_zero"),
        ("A bus drove 25 miles overnight. How far did the bus travel?", "-1", "below_zero"),
        (
            "Mills and Dale are towns on the coast. How far apart are Mills and Dale?",
            "-2",
            "below_zero",
        ),
        (
            "The shop made 50 whole cakes. How many whole cakes did the shop sell?",
            "27/2",
            "off_integer_lattice",
        ),
        (
            "The carton of iced tea contains 12 cans. How many cans of iced tea are left "
            "in the carton?",
            "-8",
            "below_zero",
        ),
    ],
)
def test_rejects_only_negative_magnitudes_or_fractional_counts(question, expression, reason):
    assert paid_domain_contradiction(question, _return(expression)) == reason


@pytest.mark.parametrize(
    "question",
    [
        "Lina put 45 marbles across 10 bowls. On average, how many marbles are in each bowl?",
        "The clerk estimates 5 marbles were sold. How many marbles are left in the bucket?",
        "The clerk logs fractional bags of flour. How many bags does the clerk have?",
        "The company has 30 employees. The number of employees increased by 15%. How many "
        "employees are left?",
        "Lina had 45 marbles and had half of one marble painted. How many marbles does Lina have?",
        "Lina had 45 marbles but the seller returned 4 marbles. How many marbles does Lina have?",
        "A contractor planted flowers and shrubs. How many whole flowers and shrubs did "
        "the contractor plant?",
        "Jo supplied the data. How many students are there in the class and how much did they pay?",
        _MARBLES + " Explain your answer.",
        "Additional questions are: Lina has 3 marbles. How many marbles does Lina have?",
        "The driver changed directions. What is the net displacement?",
        "The driver changed directions. How far did the car move from the origin on the x-axis?",
        "Lina is struggling with her assignment. How far is Lina from her goal?",
        "The boat is moving. How far will it travel in 2 hours and 5 minutes?",
        "The liquid is in a barrel. How long in minutes will it take to empty if it takes 2 hours?",
        "Milk and water fill a barrel. How much water and milk is left in the barrel?",
        "A carton of juice contains 12 cans. A server poured from half a can. How many "
        "cans of juice are left in the carton?",
        "The carton of milk contains 2 cans. How many cans of juice are left in the carton?",
        "Rivera has 30 votes. What percent of the votes were for Rivera?",
        "A recipe uses 15 cups of flour. How many cups of flour are needed?",
    ],
)
def test_unbound_domain_does_not_turn_an_agreeing_return_into_a_tag(question):
    assert paid_domain_contradiction(question, _return("-5/2")) is None


@pytest.mark.parametrize(
    ("question", "expression", "reason"),
    [
        (_MARBLES, "2.000004", None),
        (_MARBLES, "2.000005", "off_integer_lattice"),
        (_MARBLES, "(1000000000000 + 0.25001) - 1000000000000", None),
        (_WATER, "-0.000002", None),
        (_WATER, "-0.000003", "below_zero"),
        (_WATER, "(1000000000000 - 0.00001) - 1000000000000", None),
        (_WATER, "0", None),
        (_WATER, "1/3", None),
        (_TIME, "1/2", None),
        (_MARBLES, "200", None),  # An integer does not attest correctness or a stock cap.
    ],
)
def test_near_boundaries_disagreement_and_compatible_values(question, expression, reason):
    assert paid_domain_contradiction(question, _return(expression)) == reason


@pytest.mark.parametrize(
    "response",
    [
        _return("(-3, -4)"),
        _return('"-3"'),
        _return("True"),
        _return("-1/0"),
        _return('float("-inf")'),
        _return("45") + "\n" + _return("-1"),
        _reply("def solution(value=-1):\n    return value"),
        _reply("def solution():\n    temporary = -99\n    return 45"),
        "```python\ndef solution():\n    return -1",
    ],
)
def test_requires_complete_safe_scalar_return(response):
    assert paid_domain_contradiction(_MARBLES, response) is None


def test_earlier_imperative_request_prevents_single_domain():
    question = "Give the number of hats sold. Lina has 45 marbles. How many marbles does Lina have?"
    assert paid_domain_contradiction(question, _return("-1")) is None
    assert paid_domain_contradiction(question.split(". ", 1)[1], _return("-1")) == "below_zero"
