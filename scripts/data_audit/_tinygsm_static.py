"""Read the return value of a TinyGSM `solution()` without running it, and parse rounding asks.

`extract_dual_static_return` (used by `_sft_clean_tinygsm` and re-exported by
`reviewed_sft_clean`) returns the exact value only when two independent static evaluators agree:
`reviewed_sft_tiny_returns.finite_concordant` (float semantics) and
`tinygsm_static_other.extended_numeric_return` (exact fractions). When they do not agree, the
filter falls back to the execution cache or the sandbox.

`rounding_request` and `_unbound_pi_comparison` read the question text; the Qwen selection
scripts (`qwen_tinygsm_*`) use them.
"""

from __future__ import annotations

import math
import re
from fractions import Fraction

from scripts.data_audit.reviewed_sft_tiny_returns import finite_concordant
from scripts.data_audit.tinygsm_other_geometry import PiMultiple, geometry_claim
from scripts.data_audit.tinygsm_static_other import (
    NumericReturn,
    extended_numeric_return,
)
from scripts.data_v1_filters import _tiny_entry

# Exact fence of a catalog TinyGSM answer.
PY_OPEN = "```python\n"
PY_CLOSE = "\n```"

# A plain decimal or fraction literal, accepted as an exact value.
NUMBER = re.compile(
    r"[+-]?(?:[0-9]{1,36}(?:\.[0-9]{1,36})?|[0-9]{1,36}/[1-9][0-9]{0,35})", re.ASCII
)
# Relative tolerance of `_close`, about one part in a million.
TOLERANCE = Fraction(1_000_001, 10**12)

# Spelled-out and named precisions of a rounding instruction.
_PLACES = {"zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}
_NEAREST = {"whole number": 0, "integer": 0, "tenth": 1, "hundredth": 2, "thousandth": 3}
# Rounding asks at the end of a question: 'Round to the nearest tenth.' or '(rounded to 2
# decimal places)'.
_PRECISION = (
    rf"(?:the nearest (?P<nearest>{'|'.join(_NEAREST)})|(?P<places>[0-6]|{'|'.join(_PLACES)}) "
    rf"decimal places?)"
)
_INSTRUCTION = re.compile(
    rf"(?P<question>.+[?.]) round(?: (?:your|the) (?:answer|result))? to {_PRECISION}(?: "
    rf"if necessary)?\.?",
    re.IGNORECASE,
)
_INLINE = re.compile(
    rf"(?P<question>.+?)(?: \(rounded? to {_PRECISION}\)|,? to "
    rf"{_PRECISION.replace('?P<nearest>', '?P<unit>').replace('?P<places>', '?P<digits>')})"
    rf"(?P<stop>[?.])",
    re.IGNORECASE,
)

# Patterns that recognize questions about round figures and how they treat pi.
_PI = r"(?:\bpi\b|π)"
_ROUND_SHAPES = (
    r"circles?|circular(?: [a-z]+)?|semi[- ]?circles?|dis[ck]s?|pizzas?|annul(?:us|i)|"
    r"ellipses?|elliptical|"
    r"cylinders?|cylindrical(?: [a-z]+)?|cones?|conical|spheres?|spherical|hemispheres?|torus"
)
_ROUND_FIGURE = re.compile(rf"\b(?:{_ROUND_SHAPES})\b", re.IGNORECASE)
_QUESTION_START = re.compile(
    r"\b(?:what (?:is|are|would be|will be)|how (?:many|much|long|far))\b|"
    r"(?:^|(?<=[.,;?!])\s+)\b(?:find|calculate|compute|determine|"
    r"express(?!\s+(?:(?:the|your) )?(?:answer|result)\b))\b",
    re.IGNORECASE,
)
_CURVED_QUANTITY = re.compile(
    r"\b(?:circumferences?|areas?|perimeters?|volumes?|arc length|length of (?:the |an? )?arc|"
    r"distance around|length (?:of|around) (?:the |its )?(?:rim|curved edge|boundary)|"
    r"(?:square|cubic) (?:centi(?:metres?|meters?)|metres?|meters?|inches|feet|yards|units))\b",
    re.IGNORECASE,
)
_CIRCUMFERENCE = re.compile(r"\b(?:circumferences?|arc length)\b", re.IGNORECASE)
_PI_FACT = re.compile(
    rf"\b(?:circumferences?|arc length)\b|\b(?:area|perimeter|volume) of "
    rf"(?:(?:a|an|the|its) )?(?:{_ROUND_SHAPES})\b|\b(?:{_ROUND_SHAPES})(?:'s | (?:has|with) "
    rf"(?:(?:a|an|the) )?)(?:area|perimeter|volume)\b",
    re.IGNORECASE,
)
_POLYGON = r"(?:square|rectangle|triangle|polygon|cube|box|rectangular prism)"
_POLYGON_QUERY = re.compile(
    rf"\s*(?:(?:the|its|total|exact|surface) )*(?:"
    rf"(?:(?:area|perimeter|circumference|volume) of|distance around) (?:the|a|this) {_POLYGON}|"
    rf"{_POLYGON}(?:'s|’s) (?:area|perimeter|volume))"
    r"(?: in (?:square |cubic )?[a-z]+)?\s*[?.]?",
    re.IGNORECASE,
)
_IN_PI = re.compile(
    rf"\b(?:in terms of|as a multiple of|as an? (?:exact )?expression (?:involving|"
    rf"containing|with))\s+{_PI}|"
    rf"\b(?:leave|keep|retain)\s+{_PI}\s+in (?:your|the) answer\b",
    re.IGNORECASE,
)
_PI_NUMBER = r"(?:[0-9]{1,7}/[1-9][0-9]{0,6}|[0-9]{1,7}(?:\.[0-9]{1,12})?)"
_PI_BINDING = (
    rf"(?:{_PI}\s*(?:=|≈|equals|as|is(?: approximately)?|to be)\s*(?P<value>{_PI_NUMBER})|"
    rf"(?P<substitute>{_PI_NUMBER})\s+(?:for|as(?: the value of)?)\s+{_PI})"
)
_PI_CONVENTION = re.compile(
    rf"(?:\b(?:use|using|take|assuming|assume(?: that)?|let|with|if)\s+|(?:^|(?<=[.?!;(]))\s*)"
    rf"{_PI_BINDING}(?=(?:\s*[.?!;)](?:\s|$|[?.])|,?\s+(?:what|how|find|calculate|compute|"
    rf"determine)\b|\s*$))",
    re.IGNORECASE,
)
_PI_ALTERNATIVES = re.compile(rf"{_PI_BINDING}\s*(?:or\b|,\s*(?:or\b|{_PI_NUMBER}))", re.IGNORECASE)
_ROUND_PRECISION = re.compile(
    r"(?:[.?!]\s+(?:round(?: (?:the|your) (?:answer|result))?|(?:give|report|express) "
    r"(?:the|your) (?:answer|result))\s+|,\s*(?:round(?:ed)? )?|\b(?:answer|result) "
    r"(?:rounded )?)to "
    r"(?:(?:the )?nearest (?:whole number|integer|tenth|hundredth|thousandth|ten|hundred|thousand)|"
    r"(?:[0-9]{1,2}|one|two|three|four|five|six|seven|eight|nine|ten) "
    r"(?:decimal places?|significant (?:digits?|figures?)))"
    r"(?=\s*[.?!]?\s*$)",
    re.IGNORECASE,
)
_ROUND_WITHOUT_PRECISION = re.compile(
    r"\b(?:round(?:ed)?(?: off)? (?:the |your )?(?:answer|result)|round(?:ed)? to|to "
    r"(?:the )?nearest)\b|"
    r"[.?!]\s+round(?:\s+off)?[.!]?\s*$",
    re.IGNORECASE,
)


def _number(value: object) -> Fraction | None:
    """Parse a plain decimal or fraction string into a Fraction, or None."""
    if isinstance(value, str) and NUMBER.fullmatch(value):
        return Fraction(value)
    return None


def _close(a: Fraction, b: Fraction, multiplier: int = 1) -> bool:
    """True when a and b agree within `multiplier * TOLERANCE`, relative to their size."""
    return abs(a - b) <= multiplier * TOLERANCE * max(1, abs(a), abs(b))


def rounding_request(question: str) -> tuple[str, int | None]:
    """Strip a trailing rounding instruction; return the requested decimal places."""
    if m := _INSTRUCTION.fullmatch(question):
        groups = m.groupdict()
        stop = ""
    elif m := _INLINE.fullmatch(question):
        groups = m.groupdict()
        stop = groups["stop"]
    else:
        return question, None
    if nearest := groups.get("nearest") or groups.get("unit"):
        places = _NEAREST[nearest.lower()]
    else:
        raw_places = (groups["places"] or groups["digits"]).lower()
        places = int(raw_places) if raw_places.isdecimal() else _PLACES[raw_places]
    return groups["question"] + stop, places


def _unbound_pi_comparison(question: str) -> bool:
    """True when the question needs a value of pi that it does not fix.

    For a question about a circle-like figure, the expected number depends on which value of pi
    the solver uses unless the question asks for a multiple of pi, gives one value of pi, or asks
    for a rounded answer; scoring such a question against one number would be unfair.
    """
    text = " ".join(question.split()).removeprefix("Student: ")
    has_round_figure = _ROUND_FIGURE.search(text)
    if not (has_round_figure or _CIRCUMFERENCE.search(text) or _IN_PI.search(text)):
        return False
    body, places = rounding_request(text)
    start = None
    for match in _QUESTION_START.finditer(body):
        start = match
    if start is None:
        return False
    if _IN_PI.search(text, start.start()):
        return True

    ask = body[start.end() :].split("?", 1)[0]
    model = geometry_claim(body)
    target = model[1] if model else None
    if not isinstance(target, PiMultiple):
        curved = _CIRCUMFERENCE.search(ask)
        inverse = re.search(r"\b(?:radius|diameter)\b", ask) and _PI_FACT.search(body)
        curved_shape = has_round_figure and _CURVED_QUANTITY.search(ask)
        if not (curved or inverse or curved_shape) or _POLYGON_QUERY.fullmatch(ask):
            return False

    rounded = places is not None or bool(_ROUND_PRECISION.search(text, start.start()))
    if not rounded and _ROUND_WITHOUT_PRECISION.search(text, start.start()):
        return True
    if _PI_ALTERNATIVES.search(text):
        return True
    values = {Fraction(m["value"] or m["substitute"]) for m in _PI_CONVENTION.finditer(text)}
    if values:
        return len(values) != 1 or next(iter(values)) <= 0
    return not (isinstance(target, Fraction) or rounded)


def extract_dual_static_return(response: str) -> Fraction | None:
    """Return the exact value of `solution()` when two static evaluators agree, else None."""
    if (
        not isinstance(response, str)
        or len(response) > 4096
        or not response.startswith(PY_OPEN)
        or not response.endswith(PY_CLOSE)
    ):
        return None
    source = response[len(PY_OPEN) : -len(PY_CLOSE)]
    entry = _tiny_entry(response)
    if entry is None or entry[0] != source + "\n":
        return None
    _, standalone, fn = entry
    runtime = finite_concordant(source, fn, standalone)
    if type(runtime) not in (int, float) or not math.isfinite(runtime):
        return None
    exact = extended_numeric_return(response)
    if not (
        isinstance(exact, NumericReturn)
        and type(exact.actual) is type(runtime)
        and exact.actual == runtime
        and math.isclose(runtime, float(exact.ideal), rel_tol=1e-10, abs_tol=1e-8)
    ):
        return None
    val = exact.ideal
    if (
        _number(
            f"{val.numerator}/{val.denominator}" if val.denominator != 1 else str(val.numerator)
        )
        is None
    ):
        return None
    return val
