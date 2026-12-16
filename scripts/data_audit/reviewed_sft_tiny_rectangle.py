"""Reject TinyGSM solutions to simple rectangle questions when their number is wrong.

A recognized question gives two facts about one rectangle (perimeter, area, a side, or a side
as a multiple of the other) and asks for a side or the area. `prompt_proof` solves it exactly
with units; `corroborates` asks the independent reader `tinygsm_other_geometry.geometry_claim`
to agree; `reference_status` reads the solution's value statically (through
`reviewed_sft_tiny_fusion.classify_reference`) and does not reject an answer that equals the
expected one in another common unit. `reviewed_sft_tiny_semantics` uses the verdict.
"""

import re
from dataclasses import dataclass
from fractions import Fraction as F

from scripts.data_audit.tinygsm_other_geometry import geometry_claim

from .reviewed_sft_tiny_fusion import PromptAnswer, _stock_compatible, classify_reference
from .reviewed_sft_tiny_numeric import numeric_status, tiny, tiny_source

# Longest question read, in characters, and the characters it may contain.
_MAX_QUESTION = 720
_ALPHABET = re.compile(r"[a-z0-9 ,.^?]+", re.ASCII)
_NUMBER = r"(?:0|[1-9][0-9]{0,6})(?:\.[0-9]{1,4})?"
# Spellings of each length unit.
_UNIT_GROUPS = {
    "cm": "cm centimeter centimeters centimetre centimetres",
    "m": "m meter meters metre metres",
    "mm": "mm millimeter millimeters millimetre millimetres",
    "km": "km kilometer kilometers kilometre kilometres",
    "in": "in inch inches",
    "ft": "ft foot feet",
    "yd": "yd yard yards",
    "mi": "mi mile miles",
    "units": "unit units",
}
_ALIAS = {word: unit for unit, group in _UNIT_GROUPS.items() for word in group.split()}
_MEASURE = re.compile(rf"({_NUMBER}) ?([a-z0-9^ ]+)")
_ABBREV_SQUARE = re.compile(r"(cm|m|mm|km|in|ft|yd|mi)\^?2")
# Exact size of each unit in metres (1 inch = 0.0254 m).
_UNIT_SCALES = {
    "cm": F(1, 100),
    "m": F(1),
    "mm": F(1, 1000),
    "km": F(1000),
    "in": F(127, 5000),
    "ft": F(381, 1250),
    "yd": F(1143, 1250),
    "mi": F(201168, 125),
}
# Pieces of the clause patterns of a rectangle question.
_AXIS = r"length|width"
_FIELD = r"length|width|perimeter|area"
_SEPARATORS = re.compile(r"(\. |, and | and |, )")
_HAS = re.compile(r"(a|the) rectangle has (?:a |an )?(.+)")
_GIVEN = re.compile(rf"({_FIELD}) of (.+)")
_IS = re.compile(rf"(the|its) ({_FIELD})(?: of (a|the) rectangle)? is (.+)")
_REL_HAS = re.compile(rf"({_AXIS}) that is (.+)")
_REL_TAIL = re.compile(rf"(.+) (?:the|its) ({_AXIS})(?: of the rectangle)?")
_OFFSET = re.compile(r"(.+) (more|less) than (.+)")
# Spelled-out multipliers of a side defined from the other side.
_FACTORS = {
    "twice": F(2),
    "thrice": F(3),
    **{
        f"{word} times": F(i)
        for i, word in enumerate(
            ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"), 1
        )
    },
}
# The final clause: what the question asks for, and in which unit.
_QUERY = re.compile(
    r"(what is|what would be|find|calculate) (the|its) (length|width|area)"
    r"( of (?:the|this) rectangle)?(?: in (.+))?([?.])"
)


@dataclass(frozen=True, slots=True)
class Measurement:
    """A positive length or area with its unit and degree (1 for length, 2 for area)."""

    value: F
    unit: str
    degree: int


@dataclass(frozen=True, slots=True)
class Relation:
    """A side defined from the other one: `factor` times it, plus an optional offset."""

    other: str
    factor: F
    offset: Measurement | None


@dataclass(frozen=True, slots=True)
class RectangleAnswer:
    """Expected answer of a recognized rectangle question, with its unit."""

    family: str
    expected: F
    unit: str
    degree: int
    explicit_query_unit: bool


def _unit(text):
    """Return (unit, degree) for a unit word such as 'cm' or 'square feet', or None."""
    if text in _ALIAS:
        return _ALIAS[text], 1
    if text.startswith("square ") and (unit := _ALIAS.get(text[7:])) is not None:
        return unit, 2
    if square := _ABBREV_SQUARE.fullmatch(text):
        return square[1], 2
    return None


def _measure(text, degree):
    """Parse 'number unit' with the required degree into a Measurement, or None."""
    if m := _MEASURE.fullmatch(text):
        unit = _unit(m[2])
        value = F(m[1])
        if value > 0 and unit is not None and unit[1] == degree:
            return Measurement(value, unit[0], degree)
    return None


def _value(axis, text):
    """Parse the value of a fact: a measurement, or a side defined from the other side."""
    value = _measure(text, 2 if axis == "area" else 1)
    if value is not None or axis not in ("length", "width"):
        return value
    if not (tail := _REL_TAIL.fullmatch(text)) or tail[2] == axis:
        return None
    expression, other = tail.groups()
    offset = None
    if shift := _OFFSET.fullmatch(expression):
        if (offset := _measure(shift[1], 1)) is None:
            return None
        if shift[2] == "less":
            offset = Measurement(-offset.value, offset.unit, 1)
        expression = shift[3]
    factor = _FACTORS.get(expression)
    if factor is None:
        scale = re.fullmatch(rf"({_NUMBER}) times", expression)
        if scale is None:
            return None
        factor = F(scale[1])
    return Relation(other, factor, offset) if factor > 0 else None


def _fact(clause, after_has):
    """Parse one clause into (axis, value, anchor article, possessive, 'has' form), or None."""
    if after_has and (simple := _GIVEN.fullmatch(clause.removeprefix("a ").removeprefix("an "))):
        axis, text = simple.groups()
        return axis, _measure(text, 2 if axis == "area" else 1), None, False, True
    if head := _HAS.fullmatch(clause):
        if simple := _GIVEN.fullmatch(head[2]):
            axis, text = simple.groups()
            return axis, _measure(text, 2 if axis == "area" else 1), head[1], False, True
        if rel := _REL_HAS.fullmatch(head[2]):
            return rel[1], _value(*rel.groups()), head[1], False, False
    if subj := _IS.fullmatch(clause):
        article, axis, anchor, text = subj.groups()
        if article == "its" and anchor is not None:
            return None
        return axis, _value(axis, text), anchor, article == "its", False
    return None


def _solve(facts, target):
    """Solve two facts for the asked quantity: (family, value, unit), or None."""
    if set(facts) in ({"perimeter", "length"}, {"perimeter", "width"}):
        perimeter = facts["perimeter"]
        axis = "length" if "length" in facts else "width"
        known = facts[axis]
        if isinstance(known, Relation):
            offset = known.offset
            if offset is not None and offset.unit != perimeter.unit:
                return None
            # Work in total edge lengths, then halve each opposite-edge pair.
            shift = offset.value if offset is not None else F(0)
            doubled_other = (perimeter.value - 2 * shift) / (1 + known.factor)
            sides = {known.other: doubled_other / 2, axis: (perimeter.value - doubled_other) / 2}
            if min(sides.values()) <= 0:
                return None
            expected = sides["length"] * sides["width"] if target == "area" else sides[target]
            return "other_geometry_perimeter_relation_" + target, expected, perimeter.unit
        if axis == "length" and target == "width" and known.unit == perimeter.unit:
            return "other_geometry_width", (perimeter.value - 2 * known.value) / 2, perimeter.unit
    if target == "width" and set(facts) == {"area", "length"}:
        area, known = facts["area"], facts["length"]
        if isinstance(known, Measurement) and area.unit == known.unit:
            return "other_geometry_width", area.value / known.value, area.unit
    return None


def _normalize(question):
    """Lowercase and collapse a question; '' when it has unusual characters."""
    if not 0 < len(question) <= _MAX_QUESTION or not question.isascii():
        return ""
    if any(ord(ch) < 32 and ch not in "\r\n\t" for ch in question):
        return ""
    normalized = " ".join(question.split()).removeprefix("Student: ").lower()
    return normalized if _ALPHABET.fullmatch(normalized) else ""


def prompt_proof(question: str) -> RectangleAnswer | None:
    """Return the expected answer of a two-fact single-rectangle question, or None."""
    low = _normalize(question)
    if "rectangle" not in low:
        return None
    # Periods inside decimal literals are not clause separators.
    parts = _SEPARATORS.split(low)
    if len(parts) != 5:
        return None
    first, join, second, stop, query = parts
    if not (asked := _QUERY.fullmatch(query)):
        return None
    form, article, target, query_anchor, requested_unit, punct = asked.groups()
    if (form.startswith("what ") and punct != "?") or (
        article == "its" and query_anchor is not None
    ):
        return None
    first_if, second_if = first.startswith("if "), second.startswith("if ")
    if stop not in (". ", ", ") or (stop == ", ") != (first_if or second_if):
        return None
    if (first_if and (second_if or join == ". ")) or (second_if and join != ". ") or join == ", ":
        return None
    facts = {}
    anchor_seen = False
    previous_has = False
    for i, clause in enumerate((first, second)):
        fact = _fact(
            clause.removeprefix("if "), i == 1 and join in (" and ", ", and ") and previous_has
        )
        if fact is None:
            return None
        axis, value, anchor, possessive, previous_has = fact
        if (
            axis in facts
            or value is None
            or (anchor == "a" and i > 0)
            or (possessive and not anchor_seen)
        ):
            return None
        if i and join in (" and ", ", and ") and not anchor_seen:
            return None
        anchor_seen |= anchor is not None
        facts[axis] = value
    if not anchor_seen and query_anchor is None:
        return None
    if not (solved := _solve(facts, target)):
        return None
    family, expected, unit = solved
    degree = 2 if target == "area" else 1
    if expected <= 0 or (requested_unit is not None and _unit(requested_unit) != (unit, degree)):
        return None
    return RectangleAnswer(family, expected, unit, degree, requested_unit is not None)


def corroborates(question: str, proof: RectangleAnswer) -> bool:
    """True when the independent geometry reader gives the same family, value and unit."""
    previous = geometry_claim(_normalize(question))
    unit = "unit" if proof.unit == "units" else proof.unit
    return previous == (
        proof.family,
        proof.expected,
        ("square" if proof.degree == 2 else None, unit),
    )


def reference_status(proof: RectangleAnswer, source: str) -> str:
    """Compare the solution's value with the expected one; 'proved_reject' rejects."""
    verdict = classify_reference(PromptAnswer(proof.family, proof.expected, True), source)
    if verdict != "proved_reject" or proof.explicit_query_unit or proof.unit not in _UNIT_SCALES:
        return verdict
    # If the question inherits its unit rather than demanding it, a physical
    # equivalent in another common length/area unit is not grounds for veto.
    parsed = tiny_source(source)
    actual_state, _, actual = numeric_status(tiny, source, parsed=parsed)
    exact_state, _, rational = numeric_status(tiny, source, exact=True, parsed=parsed)
    # Both readings are numeric here: classify_reference returned proved_reject.
    assert actual_state == exact_state == "numeric"
    actual, rational = float(actual), float(rational)
    basis = _UNIT_SCALES[proof.unit]
    for scale in _UNIT_SCALES.values():
        if scale != basis:
            alternate = float(proof.expected * (basis / scale) ** proof.degree)
            if _stock_compatible(actual, alternate) or _stock_compatible(rational, alternate):
                return "alternate_unit_compatible"
    return verdict


def prove_reject(question: str, source: str) -> bool:
    """True when the solution certainly contradicts the derived rectangle answer."""
    proof = prompt_proof(question)
    return (
        proof is not None
        and corroborates(question, proof)
        and reference_status(proof, source) == "proved_reject"
    )
