"""Behaviour of the TinyGSM age, geometry and static-return readers."""

import unittest

from scripts.data_audit.tinygsm_other_age import age_claim
from scripts.data_audit.tinygsm_other_geometry import geometry_claim, geometry_vector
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


if __name__ == "__main__":
    unittest.main()
