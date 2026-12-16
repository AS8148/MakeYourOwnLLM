"""A regex reader of TinyGSM geometry questions with explicit dimensions and units.

`geometry_claim` recognizes squares, rectangles, triangles, boxes, cubes, circles, cylinders,
cones, spheres and right triangles, binds each stated dimension to its role, checks that all
units agree, and returns the asked quantity exactly (a `PiMultiple` when the answer involves pi
and the question fixes no value of it). It abstains on missing, extra or mixed-unit dimensions.
`reviewed_sft_tiny_rectangle` and `_tinygsm_static` use it as an independent reader.
"""

import re
from dataclasses import dataclass
from fractions import Fraction as F
from math import isqrt

# Pieces of the patterns: a number, a unit and its canonical name, the figures.
_N = r"[0-9]{1,7}(?:\.[0-9]{1,4})?"
_U = r"centimeters|cm|meters|m|inches|feet|ft|yards|yd|units"
_UNITS = {
    "centimeters": "cm",
    "cm": "cm",
    "meters": "m",
    "m": "m",
    "inches": "in",
    "feet": "ft",
    "ft": "ft",
    "yards": "yd",
    "yd": "yd",
    "units": "unit",
}
_FIGURE = (
    r"rectangle|rectangular (?:garden|field|room|pool|plot|lawn|yard|table|floor|piece of land|"
    r"park|playground|sheet of paper)|triangle|square|circle|pizza|box|rectangular (?:prism|"
    r"box|container|tank)|cube|cylinder|cylindrical (?:container|tank|can)|cone|sphere"
)
# Sentence patterns: the figure and its dimensions, and the final question.
_PREFIX = re.compile(rf"(if )?(?:a|the) (?P<figure>{_FIGURE}) (?P<rest>.+)")
_REVERSE = re.compile(
    rf"(if )?the (?P<label>area|perimeter|circumference|radius|diameter|length|width|"
    rf"height|base) of (?:the|a) (?P<figure>{_FIGURE}) is (?P<rest>.+)"
)
_DIMS = re.compile(
    rf"(?P<x>{_N})(?: ?(?P<ux>{_U}))? (?:by|x) (?P<y>{_N})(?: ?(?P<uy>{_U}))?(?: (?:by|x) "
    rf"(?P<z>{_N})(?: ?(?P<uz>{_U}))?)?"
)
_DIMENSION = re.compile(rf"(?P<x>{_N})(?: ?(?P<unit>{_U}))? (?P<label>long|wide|high|tall)")
_FIELD = re.compile(
    rf"(?:(?:an?|the) )?(?P<label>length|width|height|base|perimeter|area|circumference|"
    rf"radius|diameter|side length|(?:a )?side(?: length)?|sides?) (?:of (?:length )?|is "
    rf")?(?P<x>{_N})(?: ?(?:(?P<square>square) )?(?P<unit>{_U}))?(?: (?P<long>long))?"
)
_ASK = re.compile(
    rf"(?:what (?:is|would be) (?:the|its) |(?:find|calculate) (?:the|its) )(?P<ask>length "
    rf"of (?:one|each)(?: of its)? sides?|side length|area|perimeter|length|width|height|"
    rf"volume|circumference|diameter|radius)(?: of (?:the|this) (?P<object>[a-z ]+?))?(?: "
    rf"in (?:(?P<power>square|cubic) )?(?P<unit>{_U}))?[?.]"
)
_SPLIT = re.compile(r"\. |, (?=what |find |calculate )")
_FIELDS = re.compile(r", and |, | and ")
# A value of pi given in the question (for example 'use 3.14 for pi').
_PI_VALUE = r"3\.1[0-9]{1,7}"
_PI_TEXT = (
    rf"(?:(?:the constant value )?(?:pi|π) ?(?:=|is|as) ?(?P<pi>{_PI_VALUE})|"
    rf"(?P<value>{_PI_VALUE}) (?:for|as) (?:pi|π))"
)
_PI_SUFFIXES = tuple(
    re.compile(rf"(?P<base>.+?){prefix}{_PI_TEXT}{suffix}")
    for prefix, suffix in (
        (r"[?.] (?:use|take|assume(?: that)?) ", r"\.?"),
        (r" \((?:use |take )?", r"\)[?.]"),
        (r", (?:given that|use) ", r"[?.]"),
    )
)
# A question asking for both the area and the perimeter of a rectangle.
_VECTOR = re.compile(
    r"(?P<base>.+[.,]) what (?:is|are) (?P<determiner>the|its) (?P<first>area|perimeter) "
    r"and (?P<second>area|perimeter)(?P<object> of (?:the|this) [a-z ]+)?\?"
)
# Right triangle legs, and a rectangle given by its perimeter and a side ratio.
_RIGHT_TRIANGLE = re.compile(
    rf"(?P<if>if )?a right triangle has (?:two )?legs (?:of(?: lengths?)?|measuring) "
    rf"(?P<a>{_N})(?: ?(?P<ua>{_U}))? and (?P<b>{_N})(?: ?(?P<ub>{_U}))?(?P<stop>[.,]) "
    rf"(?:what is (?:its|the)|find (?:its|the)) (?:length of (?:the|its) )?hypotenuse(?: "
    rf"of the (?:right )?triangle)?(?: in (?P<out>{_U}))?[?.]"
)
_RECT_PERIMETER = re.compile(
    rf"(?:if )?(?:a rectangle has (?:a )?perimeter (?:of|equal to)|the perimeter(?: of "
    rf"(?:a|the) rectangle)? is) (?P<value>{_N})(?: ?(?P<unit>{_U}))?"
)
_RATIO_WORDS = {
    "twice": 2,
    "thrice": 3,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
}
_RECT_RATIO = re.compile(
    rf"(?:if )?(?:a rectangle has (?:a )?(?P<axis1>length|width) that is|"
    rf"the (?P<axis2>length|width)(?: of (?:a|the) rectangle)? is) "
    rf"(?:(?P<offset>{_N})(?: ?(?P<unit>{_U}))? (?P<direction>more|less) than )?"
    rf"(?P<ratio>twice|thrice|(?:{_N}|two|three|four|five|six|seven|eight|nine|ten) times) "
    rf"(?:the|its) (?P<other>length|width)(?: of the rectangle)?"
)
_RELATIVE_DIMENSIONS = re.compile(
    r"\. |, and | and (?=the perimeter\b)|, (?=what |find |calculate )"
)
# A closed rational enclosure is enough to check the rounded machine value.
_PI_LOWER = F("3.14159265358979323846264338327950288419716939937510")
_PI_UPPER = _PI_LOWER + F(1, 10**50)


@dataclass(frozen=True)
class PiMultiple:
    """An exact multiple of pi."""

    coefficient: F

    def interval(self):
        """Bounds of the value from a 50-digit rational enclosure of pi."""
        return self.coefficient * _PI_LOWER, self.coefficient * _PI_UPPER


def _sqrt(value):
    """Exact square root of a rational that is a perfect square, else None."""
    p, q = isqrt(value.numerator), isqrt(value.denominator)
    return F(p, q) if (p * p, q * q) == (value.numerator, value.denominator) else None


def _dimensions(text):
    """Parse the stated dimensions as (label, value, unit) triples, or None."""
    text = (
        text.removeprefix("has ")
        .removeprefix("is ")
        .removeprefix("measures ")
        .removeprefix("dimensions of ")
    )
    if match := _DIMS.fullmatch(text):
        return [
            (label, F(match[v]), match[u])
            for label, v, u in (
                ("length", "x", "ux"),
                ("width", "y", "uy"),
                ("height", "z", "uz"),
            )
            if match[v] is not None
        ]
    dimensions = []
    for component in _FIELDS.split(text):
        if m := _DIMENSION.fullmatch(component):
            label = {"long": "length", "wide": "width", "high": "height", "tall": "height"}[
                m["label"]
            ]
        elif m := _FIELD.fullmatch(component):
            label = m["label"].removeprefix("a ")
            if label in ("side", "sides", "side length"):
                label = "side"
            if bool(m["square"]) != (label == "area" and m["unit"] is not None):
                return None
            if m["long"] and label != "side":
                return None
        else:
            return None
        dimensions.append((label, F(m["x"]), m["unit"]))
    return dimensions


def _rectangle_from_relation(low, ask):
    """Solve 'perimeter P' plus 'one side is k times the other (plus d)' for the asked value."""
    if (
        len(low) != 2
        or ask["ask"] not in ("area", "length", "width")
        or ask["object"] not in (None, "rectangle")
    ):
        return None
    if sum(text.count("a rectangle") for text in low) > 1:
        return None  # Two indefinite introductions do not establish one rectangle.
    perimeter, relation = _RECT_PERIMETER.fullmatch(low[0]), _RECT_RATIO.fullmatch(low[1])
    if perimeter is None or relation is None:
        perimeter, relation = _RECT_PERIMETER.fullmatch(low[1]), _RECT_RATIO.fullmatch(low[0])
    if perimeter is None or relation is None:
        return None
    axis = relation["axis1"] or relation["axis2"]
    if axis == relation["other"]:
        return None
    unit = _UNITS[perimeter["unit"]] if perimeter["unit"] else None
    if relation["offset"] and (_UNITS[relation["unit"]] if relation["unit"] else None) != unit:
        return None
    power = "square" if ask["ask"] == "area" else None
    if ask["unit"] and (ask["power"] != power or _UNITS[ask["unit"]] != unit):
        return None
    ratio = relation["ratio"].removesuffix(" times")
    ratio = F(_RATIO_WORDS.get(ratio, ratio))
    shift = F(relation["offset"] or 0) * (-1 if relation["direction"] == "less" else 1)
    if ratio <= 0:
        return None
    other = (F(perimeter["value"]) / 2 - shift) / (ratio + 1)
    asked_axis = ratio * other + shift
    if other <= 0 or asked_axis <= 0:
        return None
    value = (
        asked_axis * other if ask["ask"] == "area" else asked_axis if ask["ask"] == axis else other
    )
    return "other_geometry_perimeter_relation_" + ask["ask"], value, (power, unit)


def geometry_claim(question):
    """Return (family, exact value, (square/cubic, unit)) for a recognized question, else None."""
    low = question.lower()
    pi = None
    if (
        "rectangle" in low
        and "perimeter" in low
        and "width" in low
        and any(word in low for word in ("times", "twice", "thrice"))
    ):
        *premises, request = _RELATIVE_DIMENSIONS.split(low)
        if (asked := _ASK.fullmatch(request)) and (
            result := _rectangle_from_relation(premises, asked)
        ):
            return result
    if "hypotenuse" in low and (right := _RIGHT_TRIANGLE.fullmatch(low)):
        if bool(right["if"]) != (right["stop"] == ","):
            return None
        units = [_UNITS[u] if u else None for u in (right["ua"], right["ub"])]
        if units[0] != units[1] or right["out"] and _UNITS[right["out"]] != units[0]:
            return None
        a, b = F(right["a"]), F(right["b"])
        if a > 0 and b > 0 and (length := _sqrt(a * a + b * b)) is not None:
            return "other_geometry_hypotenuse", length, (None, units[0])
        return None
    if "π" in low or re.search(r"\bpi\b", low):
        for pattern in _PI_SUFFIXES:
            if annotation := pattern.fullmatch(low):
                pi = F(annotation["pi"] or annotation["value"])
                low = annotation["base"] + "?"
                break
    pieces = _SPLIT.split(low)
    if not 2 <= len(pieces) <= 3 or not (ask := _ASK.fullmatch(pieces[-1])):
        return None
    if len(pieces) == 3:
        second = re.fullmatch(r"if (?:the|its) (?P<axis>length|width) is (?P<value>.+)", pieces[1])
        if second is None:
            return None
    else:
        second = None
    if match := _PREFIX.fullmatch(pieces[0]):
        figure, rest = match["figure"], match["rest"]
    elif match := _REVERSE.fullmatch(pieces[0]):
        figure, rest = match["figure"], f"{match['label']} of {match['rest']}"
    else:
        return None
    if (pieces[0].startswith("if ")) != (
        len(pieces) == 2 and bool(re.search(r", (?:what|find|calculate) ", low))
    ):
        return None
    noun = figure.removeprefix("rectangular ")
    if figure.startswith("cylindrical "):
        noun = figure.removeprefix("cylindrical ")
    if ask["object"] and ask["object"] not in (
        figure,
        noun,
        "rectangle"
        if figure.startswith("rectangular ")
        else "cylinder"
        if figure.startswith("cylindrical ")
        else figure,
    ):
        return None
    intent = ask["ask"]
    if intent.startswith("length of ") or intent == "side length":
        intent = "side"
    if not (dims := _dimensions(rest)):
        return None
    if second:
        addition = _dimensions(f"{second['axis']} {second['value']}")
        if not addition:
            return None
        dims.extend(addition)
    units = {_UNITS[unit] if unit else None for _, _, unit in dims}
    if len(units) != 1:
        return None
    unit = units.pop()
    power = {"area": "square", "volume": "cubic"}.get(intent)
    if ask["unit"] and (_UNITS[ask["unit"]] != unit or ask["power"] != power):
        return None
    values = {label: val for label, val, _ in dims}
    if len(values) != len(dims) or any(v <= 0 for v in values.values()):
        return None
    labels = values.keys()
    value = None
    if figure == "square":
        if labels == {"side"}:
            side = values["side"]
        elif labels == {"perimeter"}:
            side = values["perimeter"] / 4
        elif labels == {"area"}:
            side = _sqrt(values["area"])
        else:
            return None
        if side is not None and intent not in labels:
            value = {"side": side, "perimeter": 4 * side, "area": side * side}.get(intent)
    elif figure == "triangle" and labels == {"base", "height"} and intent == "area":
        value = values["base"] * values["height"] / 2
    elif (
        not figure.startswith("cylindrical ")
        and noun in ("box", "prism", "container", "tank")
        and labels == {"length", "width", "height"}
        and intent == "volume"
    ):
        value = values["length"] * values["width"] * values["height"]
    elif figure == "cube" and labels == {"side"} and intent == "volume":
        value = values["side"] ** 3
    elif figure == "rectangle" or figure.startswith("rectangular "):
        if labels == {"length", "width"}:
            length, width = values["length"], values["width"]
            value = {"area": length * width, "perimeter": 2 * (length + width)}.get(intent)
        elif intent in ("length", "width"):
            given = "width" if intent == "length" else "length"
            if labels == {given, "area"}:
                value = values["area"] / values[given]
            elif labels == {given, "perimeter"}:
                value = values["perimeter"] / 2 - values[given]
    elif figure in ("circle", "pizza"):
        if intent in ("area", "circumference") and labels in ({"radius"}, {"diameter"}):
            radius = values["radius"] if "radius" in values else values["diameter"] / 2
            coefficient = radius * radius if intent == "area" else 2 * radius
            value = PiMultiple(coefficient) if pi is None else pi * coefficient
            return "other_geometry_circle_" + intent, value, (power, unit)
        elif labels == {"radius"} and intent == "diameter":
            value = 2 * values["radius"]
        elif labels == {"diameter"} and intent == "radius":
            value = values["diameter"] / 2
    elif intent == "volume" and (
        figure in ("cylinder", "cone", "sphere") or figure.startswith("cylindrical ")
    ):
        dimensions = {"height"} if figure != "sphere" else set()
        if labels in (dimensions | {"radius"}, dimensions | {"diameter"}):
            radius = values["radius"] if "radius" in values else values["diameter"] / 2
            if figure == "sphere":
                coefficient = 4 * radius**3 / 3
            else:
                coefficient = radius**2 * values["height"] / (3 if figure == "cone" else 1)
            value = PiMultiple(coefficient) if pi is None else pi * coefficient
            return "other_geometry_round_volume", value, (power, unit)
    if pi is not None and (
        figure not in ("circle", "pizza") or intent not in ("area", "circumference")
    ):
        return None
    if value is None or value <= 0:
        return None
    return "other_geometry_" + intent, value, (power, unit)


def geometry_vector(question):
    """Return the rectangle's area and perimeter in the asked order, or None."""
    if (ask := _VECTOR.fullmatch(question.lower())) is None or ask["first"] == ask["second"]:
        return None
    b, d, o = ask["base"], ask["determiner"], ask["object"] or ""
    targets = [geometry_claim(f"{b} what is {d} {ask[label]}{o}?") for label in ("first", "second")]
    if all(targets):
        return tuple(target[1] for target in targets)
    return None
