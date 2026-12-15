"""Exact scalar geometry proofs for fully specified TinyGSM questions."""

import re
from fractions import Fraction

from scripts.data_audit.tinygsm_filters import _reference_integer
from scripts.data_audit.tinygsm_verified import NumericProof

_NUM = r"[0-9]{1,8}(?:\.[0-9]{1,4})?"
_UNIT = r"cm|meters|inches|feet|units"
_PREFIX = r"(?:Student: )?"
_RECTANGLE = re.compile(
    rf"{_PREFIX}A rectangle has a length of (?P<x>{_NUM})\s*(?P<unit>{_UNIT}) "
    rf"and a width of (?P<y>{_NUM})\s*(?P=unit)\. What is "
    r"(?:the (?P<mode>area|perimeter) of the rectangle|its (?P<poss>area|perimeter))\?",
    re.IGNORECASE,
)
_TRIANGLE = re.compile(
    rf"{_PREFIX}A triangle has a base of (?P<x>{_NUM})\s*(?P<unit>{_UNIT}) "
    rf"and a height of (?P<y>{_NUM})\s*(?P=unit)\. What is (?:the area of the triangle|its area)\?",
    re.IGNORECASE,
)
_VOLUME = re.compile(
    rf"{_PREFIX}A rectangular (?P<solid>box|prism) has a length of (?P<x>{_NUM})\s*(?P<unit>cm|meters|inches|feet)"
    rf"\s*, a width of (?P<y>{_NUM})\s*(?P=unit),? and a height of (?P<z>{_NUM})\s*(?P=unit)\. "
    r"What is the volume of the (?:rectangular )?(?P=solid)\?",
    re.IGNORECASE,
)
_RECTANGLE_ENDS = (" of the rectangle?", "its area?", "its perimeter?")
_TRIANGLE_ENDS = (" of the triangle?", "its area?")
_VOLUME_ENDS = ("box?", "prism?")
_CM_ALIAS = re.compile(r"(?<=\d)\s*centimeters\b", re.IGNORECASE)



def geometry_key(question: str, *, aliases: bool = True):
    """Parse intent, units and ordered operands, including nonintegral results."""
    if len(question) > 300:
        return None
    if aliases:
        question = " ".join(question.split())
        text = question.lower().removeprefix("student: ")
        if not text.startswith(("a rectangle ", "a triangle ", "a rectangular ")):
            return None
        if "centimeters" in text or text.endswith(" of this rectangle?"):
            question = _CM_ALIAS.sub(" cm", question)
            if text.endswith(" of this rectangle?"):
                question = question[:-len("this rectangle?")] + "the rectangle?"
    else:
        # Keep the published V8 formula gate identical, including its case-sensitive cues.
        original = question.removeprefix("Student: ")
        if not (original.startswith("A rectangle ") and original.endswith(_RECTANGLE_ENDS)
                or original.startswith("A triangle ") and original.endswith(_TRIANGLE_ENDS)
                or original.startswith("A rectangular ") and original.endswith(_VOLUME_ENDS) and "volume of" in original):
            return None
        text = original.lower()
    if text.startswith("a rectangle ") and (match := _RECTANGLE.fullmatch(question)):
        mode = "rectangle_" + (match["mode"] or match["poss"]).lower()
    elif text.startswith("a triangle ") and (match := _TRIANGLE.fullmatch(question)):
        mode = "triangle_area"
    elif text.startswith("a rectangular ") and (match := _VOLUME.fullmatch(question)):
        mode = "rectangular_volume"
    else:
        return None
    x, y = Fraction(match["x"]), Fraction(match["y"])
    if x <= 0 or y <= 0:
        return None
    if mode == "rectangular_volume":
        z = Fraction(match["z"])
        return (mode, match["unit"].lower(), x, y, z) if z > 0 else None
    return mode, match["unit"].lower(), x, y


def geometry_integer(key) -> int | None:
    """Compute the positive integral answer from the same slots used for identity."""
    if key is None:
        return None
    mode, _, x, y, *depth = key
    if mode == "triangle_area":
        expected = x * y / 2
    elif mode == "rectangular_volume":
        expected = x * y * depth[0]
    elif mode == "rectangle_perimeter":
        expected = 2 * (x + y)
    else:
        expected = x * y
    return expected.numerator if expected.denominator == 1 else None


def geometry_expected(question: str) -> int | None:
    """Keep the original geometry grammar for the frozen V8 experiment."""
    return geometry_integer(geometry_key(question, aliases=False))


def compare_geometry_reference(expected: int, response: str) -> NumericProof:
    """Compare a supported positive integral target to the official fenced reference without execution."""
    actual = _reference_integer(response)
    if actual is None:
        return NumericProof.UNKNOWN
    return NumericProof.VERIFIED if actual == expected else NumericProof.WRONG_REFERENCE


_INVERSE_CUE = re.compile(r"\bperimeter\b", re.IGNORECASE)
_INVERSE_UNIT = rf"{_UNIT}|centimeters"
_SQUARE_FROM_PERIMETER = re.compile(
    rf"{_PREFIX}(?:(?:The perimeter of a square is|A square has a perimeter of) "
    rf"(?P<p>{_NUM}) ?(?P<u>{_INVERSE_UNIT})\. What is|If the perimeter of a square is "
    rf"(?P<q>{_NUM}) ?(?P<v>{_INVERSE_UNIT}), what is) the "
    r"(?:(?P<side>length of (?:one|each) side(?: of the square)?|length of one of its sides)"
    r"|area(?: of the square)?)\?",
    re.IGNORECASE,
)
_MISSING_DIMENSION = r" What is (?:the|its) (?P<ask>length|width)(?: of the rectangle)?\?"
_RECTANGLE_DIMENSION_FIRST = re.compile(
    rf"{_PREFIX}A rectangle has a (?P<axis>length|width) of (?P<x>{_NUM}) ?(?P<u>{_INVERSE_UNIT}) "
    rf"and a perimeter of (?P<p>{_NUM}) ?(?P=u)\.{_MISSING_DIMENSION}",
    re.IGNORECASE,
)
_RECTANGLE_PERIMETER_FIRST = re.compile(
    rf"{_PREFIX}A rectangle has a perimeter of (?P<p>{_NUM}) ?(?P<u>{_INVERSE_UNIT}) "
    rf"and a (?P<axis>length|width) of (?P<x>{_NUM}) ?(?P=u)\.{_MISSING_DIMENSION}",
    re.IGNORECASE,
)


def _inverse_geometry(question: str):
    """Return a typed operand key and exact answer only for positive integral targets."""
    if not _INVERSE_CUE.search(question):
        return None
    # Match the existing prompt identity's whitespace normalization, so a formatting
    # variant cannot remain a separate broad member of an inverse family.
    text = " ".join(question.split())
    if len(text) > 300:
        return None
    if match := _SQUARE_FROM_PERIMETER.fullmatch(text):
        perimeter = Fraction(match["p"] or match["q"])
        unit = match["u"] or match["v"]
        side = perimeter / 4
        if match["side"]:
            mode, expected = "square_side", side
        else:
            mode, expected = "square_area", side * side
        operands = (perimeter,)
    elif match := (_RECTANGLE_DIMENSION_FIRST.fullmatch(text) or _RECTANGLE_PERIMETER_FIRST.fullmatch(text)):
        asked = match["ask"].lower()
        if asked == match["axis"].lower():
            return None
        perimeter, known = Fraction(match["p"]), Fraction(match["x"])
        if known <= 0:
            return None
        unit = match["u"]
        mode, expected = "rectangle_missing_" + asked, perimeter / 2 - known
        operands = (perimeter, known)
    else:
        return None
    if expected <= 0 or expected.denominator != 1:
        return None
    unit = unit.lower()
    return (mode, "cm" if unit == "centimeters" else unit, *operands), expected.numerator
