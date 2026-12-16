"""Reject TinyGSM solutions whose number is impossible for the kind of quantity asked.

`paid_domain_contradiction` (used by `_sft_clean_tinygsm.keep_tinygsm_clean_pool`) reads the
question: when it asks for a count of whole things (people, animals, objects, events) the answer
must be a non-negative integer; when it asks for an age, a duration, a distance or an amount of
material it must be non-negative. Questions with ambiguous wording, other requests, mixed units
or partial items are not judged. The solution's value is read by two static evaluators and the
row is rejected only when both violate the domain beyond the RL tolerance; nothing is executed.
"""

import math
import re
from fractions import Fraction

from scripts.data_v1_filters import _tiny_entry

from .reviewed_sft_tiny_fusion import STOCK_TOLERANCE
from .reviewed_sft_tiny_returns import finite_concordant
from .tinygsm_static_other import NumericReturn, extended_numeric_return

_FLAGS = re.IGNORECASE | re.ASCII
# Tolerance: twice the RL reward tolerance, plus a tiny absolute slack near zero.
_TWICE_STOCK = 2 * Fraction(str(STOCK_TOLERANCE))
_ABS_SLACK = Fraction(1, 50_000_000)
# Questions mentioning code or other noise are not judged.
_NOISE = re.compile(
    r"```|<\||[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]|"
    r"\b(?:(?:additional|possible|sample) questions? (?:are|is)|sample output|def solution|"
    r"python code)\b",
    _FLAGS,
)
# Start of the question sentence ('How many/far/long/much...').
_ASK = re.compile(r"\bhow (?:many|much|far|long|old)\b", _FLAGS)
# Requests other than one number (lists, explanations, several answers).
_OTHER_REQUEST = re.compile(
    r"(?:^|[.;:] )(?:(?:please|then) )?(?:calculate|compute|determine|find|give|list|"
    r"provide|report|state|tell)\b|"
    r"\b(?:what (?:is|are|was|were|would|will|fraction|percent(?:age)?|proportion|ratio)|"
    r"which (?:is|are|of)|(?:calculate|determine|compute|find|give|state|report|provide) "
    r"(?:the (?:number|amount|length|distance|duration|time|answer|value|price|cost)|your answer)|"
    r"how (?:fast|high|tall|deep|wide|heavy)|(?:explain|show) (?:how|why|your work)|"
    r"(?:also|and) (?:tell|say|give|find|calculate|determine|compute|list))\b",
    _FLAGS,
)
# Check the whole prompt, not just the words following “How many/far/long”.
_AMBIGUOUS = re.compile(
    r"\b(?:averag\w*|means?|median|expected|likel\w*|estimat\w*|predict\w*|project(?:ed|ion)|"
    r"approximat\w*|roughly|about how|round(?:ed|ing)? (?:to|up|down)|nearest|fractional|"
    r"equivalents?|full[- ]time|part[- ]time|per capita|per (?:person|people)|"
    r"net|signed|displacement|offsets?|relative to|change in|shortfall|shortage|"
    r"coordinates?|[xy]-axis|"
    r"deficit|debt|owes?|owed|owing|balances?|below (?:zero|sea level)|before (?:(?:his |"
    r"her |their )?birth|\w+ was born)|"
    r"compensat\w*|refund\w*|reimburs\w*|replenish\w*|restock\w*|replac\w*|return(?:s|ed|ing)?|"
    r"(?:gets?|gives?|gave|got|put|puts|paid) [^.!?]{0,50}\bback\b|"
    r"break[- ]even|(?:as|in) (?:a )?(?:fraction|percent(?:age)?|ratio)|"
    r"(?:compared|relative) (?:to|with))\b",
    _FLAGS,
)
# Units by dimension: a question that mixes two units of one dimension is not judged.
_UNIT_FORMS = (
    ("seconds?", "minutes?", "hours?", "days?", "weeks?", "months?", "years?"),
    (
        "millimeters?|mm",
        "centimeters?|cm",
        "meters?|m",
        "kilometers?|km",
        "inches|inch",
        "feet|foot|ft",
        "yards?|yd",
        "miles?|mi",
    ),
    ("milliliters?|ml", "liters?|litres?|l", "cups?", "pints?", "quarts?", "gallons?"),
    ("grams?|g", "kilograms?|kg", "ounces?|oz", "pounds?|lbs?"),
)
_UNIT = re.compile(
    r"\b(?:\d+(?:[./]\d+)? *|(?:in|one|two|three|four|five|six|seven|eight|nine|ten|half) )"
    r"(?:"
    + "|".join(
        f"(?P<u{dim}_{i}>{form})"
        for dim, family in enumerate(_UNIT_FORMS)
        for i, form in enumerate(family)
    )
    + r")\b",
    _FLAGS,
)

# Nouns of whole things that a count question may ask for.
_PEOPLE = (
    "people|children|students|boys|girls|classmates|employees|customers|guests|members|visitors|"
    "passengers|teachers|workers|dancers|runners|players|participants|volunteers|adults|teenagers|"
    "humans|men|women|voters|attendees|tourists"
)
_ANIMALS = (
    "dogs|cats|birds|chickens|cows|pigs|horses|rabbits|sheep|ducks|goats|pets|mice|puppies|"
    "kittens|bees"
)
_OBJECTS = (
    "books|notebooks|pencils|pens|erasers|marbles|stickers|stamps|coins|nickels|dimes|tickets|toys|"
    "dolls|cars|buses|bicycles|balls|plates|bowls|chairs|desks|tables|shirts|socks|shoes|"
    "hats|badges|"
    "balloons|cards"
)
_EVENTS = (
    "votes|trips|visits|journeys|flights|matches|races|games|meetings|calls|purchases|orders|"
    "deliveries|transactions"
)
_PORTIONABLE = (
    "eggs|apples|oranges|bananas|cookies|cupcakes|muffins|cakes|pizzas|donuts|bagels|"
    "chocolates|sandwiches|candies|tangerines|peaches|pears|flowers"
)
_WHOLE_ONLY = frozenset(_PORTIONABLE.split("|"))
_COUNT_ASK = re.compile(
    rf"how many (?:total )?(?P<whole>whole |complete |completed )?"
    rf"(?P<noun>{_PEOPLE}|{_ANIMALS}|{_OBJECTS}|{_EVENTS}|{_PORTIONABLE})"
    r"(?P<under> under [0-9]+)? (?P<tail>[^?]+)\?",
    _FLAGS,
)
# Pieces of the count, age, duration, distance and material ask patterns.
_ACTOR = (
    r"(?:(?-i:[A-Z][a-z]+)(?: (?-i:[A-Z][a-z]+))?|he|she|they|it|you|"
    r"the (?:team|company|store|library|class|bus|train|car|runner|driver|tank|machine|shop))"
)
_PLACE_WORD = r"(?!and\b|or\b)[a-z][a-z'-]*"
_PLACE = rf"(?:(?:the|a|an|his|her|their|our) )?{_PLACE_WORD}(?: {_PLACE_WORD}){{0,3}}"
_WHEN = (
    r"(?: now| today| (?:in|after) (?:[0-9]+|one|two|three|four|five|six|seven|eight|nine|ten) "
    r"(?:days?|weeks?|months?|years?))?"
)
_COUNT_EVENT = (
    r"(?:have|buy|sell|receive|get|find|collect|lose|give away|take|make|build|bake|"
    r"complete|finish|order|deliver|hire|adopt|bring|count|own|choose|use|eat)"
)
_COUNT_TAIL = re.compile(
    rf"(?:(?:did|does|do|will) {_ACTOR} {_COUNT_EVENT}(?: left| now| in total| altogether| "
    rf"today| yesterday)?|"
    rf"(?:are|were|will be) (?:there|left|available(?: for checkout)?|present|absent)"
    rf"(?: (?:in|on|at) {_PLACE})?(?: now| in total| altogether| today| yesterday| after "
    rf"the (?:first|second|third|last) (?:day|week|month|year))?|"
    rf"(?:are|were|will be) (?:in|on|at) {_PLACE}|are not (?:blue|red|green|yellow|white|"
    rf"black|brown|orange|purple|pink)|"
    rf"(?:work|live|study) (?:in|at) {_PLACE})",
    _FLAGS,
)
_POSSESSION = re.compile(rf"have {_PLACE}(?: of {_PLACE})?", _FLAGS)
_NONCARDINAL_ASK = re.compile(
    r"\b(?:per|each|every|additional|more|less|fewer|difference)\b", _FLAGS
)
# “Half of the marbles” is a subset; “half of a marble” supplies a partial item.
_PARTS = re.compile(
    r"\b(?:cut|slic\w*|pieces?|portions?|shreds?|halves|distribut\w*|split\w*|apiece|"
    r"(?:half|third|quarter|[0-9]+/[0-9]+) of (?:an?|one|each) |half (?:an?|one) |"
    r"(?:one|two|three|[0-9]+) and (?:an?|one) (?:half|third|quarter))\b",
    _FLAGS,
)
_PARTIAL_NUMBER = r"(?:[0-9]+(?:[./][0-9]+|-[0-9]+/[0-9]+)|one[- ](?:half|third|quarter))"
_IDEALIZED_GROWTH = re.compile(
    r"\b(?:populations?|(?:number|count|total) of [a-z]+|each (?:day|week|month|year))\b.{0,100}"
    r"\b(?:grow\w*|increas\w*|decreas\w*|ris\w*|fall\w*|shrin\w*)\b.{0,32}(?:%|percent\b)",
    _FLAGS,
)
_PEOPLE_CONTEXT = re.compile(rf"\b(?:{_PEOPLE}|class(?:room)?|school)\b", _FLAGS)
_BIRD_CONTEXT = re.compile(r"\b(?:birds?|chickens?|ducks?|hens?|roosters?)\b", _FLAGS)
_AGE = re.compile(
    rf"how old (?:(?:is|are) {_ACTOR}(?: now| today)?|will {_ACTOR} be{_WHEN})\?", _FLAGS
)
_ELAPSED = re.compile(
    r"how long(?: in (?:seconds?|minutes?|hours?|days?|weeks?|months?|years?))? "
    r"(?:did|does|will|would) it take(?: (?:him|her|them))? to "
    r"(?:fill|empty|travel|run|walk|drive|ride|swim|fly|reach|finish|complete|make|read|"
    r"arrive)\b[^?;]*\?",
    _FLAGS,
)
_TRAVEL = re.compile(
    rf"how far (?:did|does|do|will|would) {_ACTOR} (?:travel|walk|drive|ride|run|swim|fly|"
    rf"sail|move)"
    r"(?: (?:in|from|to|along|over|after|before|during|at|on|if|when)\b[^?;]+| in total| "
    r"altogether)?\?",
    _FLAGS,
)
_SEPARATION = re.compile(
    rf"how far (?:(?:is|are|was|were) {_PLACE} (?:from {_PLACE}|apart)|apart (?:are|were) "
    rf"{_PLACE} and {_PLACE})\?",
    _FLAGS,
)
_ABSTRACT_DISTANCE = re.compile(
    r"\b(?:deadline|goal|target|progress|behind|ahead|level|short of|limit|rank|estimate)\b",
    _FLAGS,
)
_MATERIAL = re.compile(
    rf"how much (?:water|flour|milk|sugar|rice|sand|oil|juice|salt|butter|gasoline|fuel|"
    rf"fabric|wood|paint) "
    rf"(?:(?:is|was|will be) (?:left|used|needed|required|sold|poured)(?: in {_PLACE})?|"
    rf"(?:did|does|will) {_ACTOR} (?:use|drink|pour|buy|sell|have)(?: left| in total)?)\?",
    _FLAGS,
)
# A literal stocked carton is a physical magnitude, not a conversion to cans.
_CAN_CONTENTS = r"(?P<contents>[a-z]+(?: [a-z]+){0,2})"
_STOCKED_CANS = re.compile(
    rf"how many cans of {_CAN_CONTENTS} (?:are|were) left in the carton\?", _FLAGS
)
_CAN_INVENTORY = re.compile(
    rf"\b(?:a|the) carton of {_CAN_CONTENTS} contains [0-9]+ cans\b", _FLAGS
)


def _literal_count(match, premise, question):
    """True when the counted noun is in the question and the ask is a plain count."""
    noun = match["noun"].lower()
    people = re.fullmatch(_PEOPLE, noun)
    tail = match["tail"]
    if (
        _PARTS.search(question)
        or _IDEALIZED_GROWTH.search(premise)
        or _NONCARDINAL_ASK.search(tail)
        or (not match["whole"] and noun in _WHOLE_ONLY)
        or (match["under"] and not people)
        or not (_COUNT_TAIL.fullmatch(tail) or people and _POSSESSION.fullmatch(tail))
    ):
        return False
    if re.search(rf"\b{_PARTIAL_NUMBER} {noun}\b", premise, _FLAGS):
        return False
    if people:
        return _PEOPLE_CONTEXT.search(premise) is not None
    if noun == "birds":
        return _BIRD_CONTEXT.search(premise) is not None
    return re.search(rf"\b{noun}\b", premise, _FLAGS) is not None


def _stocked_cans(ask, premise):
    """True for 'how many cans are left in the carton' with a stated carton of cans."""
    request = _STOCKED_CANS.fullmatch(ask)
    stock = _CAN_INVENTORY.search(premise) if request else None
    return (
        stock is not None
        and request["contents"].lower() == stock["contents"].lower()
        and not _PARTS.search(premise)
        and not re.search(rf"\b{_PARTIAL_NUMBER} cans\b", premise, _FLAGS)
    )


def _domain(question: str) -> bool | None:
    """True if the ask is a count, False for a non-negative magnitude, None if neither."""
    if not 0 < len(question) <= 1200 or not question.isascii() or _NOISE.search(question):
        return None
    text = " ".join(question.split()).removeprefix("Student: ")
    if (
        text.count("?") != 1
        or not text.endswith("?")
        or _AMBIGUOUS.search(text)
        or _OTHER_REQUEST.search(text)
    ):
        return None
    start = _ASK.search(text)
    if (
        not start
        or _ASK.search(text, start.end())
        or not re.search(r"[.,;:](?: then)? *$", text[: start.start()], _FLAGS)
    ):
        return None
    premise, ask = text[: start.start()], text[start.start() :]
    separation = _SEPARATION.fullmatch(ask)
    if not separation and re.search(r"\b(?:and|or|plus)\b|[;:]", ask, _FLAGS):
        return None
    if match := _COUNT_ASK.fullmatch(ask):
        if not _literal_count(match, premise, text):
            return None
        discrete = True
    elif (
        _AGE.fullmatch(ask)
        or _ELAPSED.fullmatch(ask)
        or _MATERIAL.fullmatch(ask)
        or (_TRAVEL.fullmatch(ask) or separation)
        and not _ABSTRACT_DISTANCE.search(text)
        or _stocked_cans(ask, premise)
    ):
        discrete = False
    else:
        return None
    units = {}
    for unit in _UNIT.finditer(text):
        dimension, form = unit.lastgroup.split("_")
        if units.setdefault(dimension, form) != form:
            return None
    return discrete


def _violation(value, discrete):
    """Return 'below_zero' or 'off_integer_lattice' when the value breaks the domain, else None."""
    boundary = max(0, round(value)) if discrete else max(0, value)
    if abs(value - boundary) <= _TWICE_STOCK * max(1, abs(value), abs(boundary)) + _ABS_SLACK:
        return None
    return "below_zero" if value < 0 else "off_integer_lattice"


def paid_domain_contradiction(question: str, response: str) -> str | None:
    """Return the violated domain when both static readings break it, else None."""
    discrete = _domain(question)
    if (
        discrete is None
        or len(response) > 4096
        or not response.startswith("```python\n")
        or not response.endswith("\n```")
    ):
        return None
    entry = _tiny_entry(response)
    source = response[10:-4]
    if entry is None or entry[0] != source + "\n":
        return None
    runtime = finite_concordant(source, entry[2], entry[1])
    if type(runtime) not in (int, float) or not (reason := _violation(Fraction(runtime), discrete)):
        return None
    exact = extended_numeric_return(response)
    if (
        isinstance(exact, NumericReturn)
        and type(exact.actual) is type(runtime)
        and exact.actual == runtime
        and math.isclose(runtime, float(exact.ideal), rel_tol=1e-10, abs_tol=1e-8)
        and _violation(exact.ideal, discrete) == reason
    ):
        return reason
    return None
