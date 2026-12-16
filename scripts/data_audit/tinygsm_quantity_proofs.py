"""Derive the answer of common TinyGSM quantity questions from the question alone.

`quantity_claim(question)` tries closed grammars, each matching the whole normalized question:
constant-rate motion and joint work durations, reading days, percents and ratios, inventory
left after outflows, percent changes and missing addends, and (with `events=True`) the event
grammars of `tinygsm_ordered_events`. It returns a `QuantityClaim` with the exact answer, or
None. `compare_quantity_return` compares that answer with the value a solution returns, read
statically by `tinygsm_static_numeric`. The TinyGSM semantic checks
(`reviewed_sft_tiny_semantics`, `reviewed_sft_tiny_fusion`, `reviewed_sft_tiny_named`) use them
as independent readers; nothing is inferred from the solution and nothing is executed.
"""

import math
import re
from dataclasses import dataclass
from fractions import Fraction as F

from tasks.eval_suite import extract_program

from .tinygsm_ordered_events import _is_event_question, event_claim
from .tinygsm_static_numeric import numeric_return


@dataclass(frozen=True)
class QuantityClaim:
    """Derived answer: family, unit, exact value, whole-number flag, other acceptable values."""

    family: str
    unit: str
    expected: F | None  # None: a recognized question whose premise does not fix the answer.
    discrete: bool = False
    # Values reached by unit conversion or intermediate rounding: uncertain, never agreement.
    alternate_values: tuple[F, ...] = ()


# Pieces of the question patterns: a count and a decimal quantity.
_N = r"(?:0|[1-9][0-9]{0,5}|[1-9][0-9]{0,2}(?:,[0-9]{3}){1,2})"
_Q = rf"{_N}(?:\.[0-9]{{1,4}})?"
_NAME = r"[A-Z][a-z]{1,20}"
_PRONOUN = r"he|she|they"
_PERSON = rf"{_NAME}|the (?:reader|student)|you"
_TIME = r"seconds?|minutes?|hours?|days?"
_DISTANCE = r"miles?|kilometers?|kilometres?"
_TRAVELER = r"car|train|bus|truck|cyclist|plane|boat|runner|person|motorcycle|bicycle"
_PLACE = r"class|classroom|school"
_SEX = r"boys|girls"
_ITEMS = (
    r"apples|balls|balloons|beads|books|candies|cards|coins|cookies|cupcakes|donuts|eggs|"
    r"erasers|marbles|oranges|pencils|pens|stickers|toys"
)
# Hours per time unit, to convert a duration into the asked unit.
_TIME_IN_HOURS = {"second": F(1, 3600), "minute": F(1, 60), "hour": F(1), "day": F(24)}


def _rx(pattern):
    """Compile a whole-question pattern (case-insensitive ASCII) ending in '?'."""
    return re.compile(pattern + r"\?", re.IGNORECASE | re.ASCII)


def _get(m, *names):
    """Parse the named groups of a match as Fractions (commas allowed)."""
    return tuple(F(m[name].replace(",", "")) for name in names)


def _time(unit):
    """Singular, lowercase time unit."""
    return unit.lower().rstrip("s")


def _distance(unit):
    """Singular, lowercase distance unit with the American spelling."""
    return unit.lower().rstrip("s").replace("metre", "meter")


def _time_claim(family, hours, asked, implicit):
    """Build a duration claim in the asked unit; an implicit unit also accepts the other units."""
    unit = _time(asked)
    alternatives = (
        tuple(hours / scale for other, scale in _TIME_IN_HOURS.items() if other != unit)
        if implicit
        else ()
    )
    return QuantityClaim(family, unit, hours / _TIME_IN_HOURS[unit], alternate_values=alternatives)


# Patterns of the motion grammar (`_motion`).
_MOTION_DISTANCE_TAIL = rf"(?P<n>{_Q}) (?P<t>{_TIME})(?: and (?P<min>{_N}) minutes?)?"
_RATE = rf"(?P<rate>{_Q}) (?P<dist>{_DISTANCE}) per hour"
_MOTION = (
    rf"(?:An? (?P<vehicle>{_TRAVELER})) (?:(?:is )?travel(?:s|ing|ling)|(?:is )?driv(?:es|"
    rf"ing)) (?:at (?:an? )?(?:(?:constant|average) )?speed of )?"
)
_MOTION_DISTANCE = (
    _rx(
        rf"{_MOTION}{_RATE}\. How (?:far|many (?P<out>{_DISTANCE})) (?:will|would|does) "
        rf"(?:it|they|the (?P=vehicle)) travel in {_MOTION_DISTANCE_TAIL}"
    ),
    _rx(
        rf"(?:If )?{_MOTION}{_RATE}[,.] If (?:it|they|the (?P=vehicle)) travels? for "
        rf"{_MOTION_DISTANCE_TAIL}, how (?:far|many (?P<out>{_DISTANCE})) (?:will|would) "
        rf"(?:it|they|the (?P=vehicle)) travel"
    ),
)
_MOTION_DURATION = _rx(
    rf"(?:If )?{_MOTION}{_RATE}[,.] How (?:long|many (?P<out>{_TIME})) (?:will|would|does) "
    rf"it take(?: (?:it|them|the (?P=vehicle)))? to travel (?:a distance of )?(?P<n>{_Q}) "
    rf"(?P<distance>{_DISTANCE})"
)


def _motion(q):
    """Derive the duration of travel at a constant rate."""
    for rx in _MOTION_DISTANCE:
        if m := rx.fullmatch(q):
            rate, n = _get(m, "rate", "n")
            unit = _distance(m["dist"])
            extra = int(m["min"].replace(",", "")) if m["min"] else 0
            if (
                not rate
                or m["out"]
                and _distance(m["out"]) != unit
                or m["min"]
                and (_time(m["t"]) != "hour" or n.denominator != 1 or extra >= 60)
            ):
                return QuantityClaim("constant_rate_distance", unit, None)
            hours = n * _TIME_IN_HOURS[_time(m["t"])] + F(extra, 60)
            # A recurring hour conversion is often rounded before multiplying.
            # Do not label that numerical approximation an arithmetic contradiction.
            approximations = (
                tuple(rate * round(hours, places) for places in range(2, 7)) if extra else ()
            )
            return QuantityClaim(
                "constant_rate_distance", unit, rate * hours, alternate_values=approximations
            )
    if m := _MOTION_DURATION.fullmatch(q):
        rate, n = _get(m, "rate", "n")
        if not rate or _distance(m["dist"]) != _distance(m["distance"]):
            return QuantityClaim("constant_rate_duration", _time(m["out"] or "hour"), None)
        return _time_claim("constant_rate_duration", n / rate, m["out"] or "hour", not m["out"])
    return None


# At a stated sustained speed the travel time is continuous. In contrast,
# reading a fixed allocation each day leaves a whole-day/fractional-day issue.
# Patterns of the work and reading grammars (`_work`).
_READ_DAYS = _rx(
    rf"(?:If )?A (?:math )?book has (?:a page count of )?(?P<pages>{_N}) pages[.,] (?:if "
    rf")?(?P<person>{_PERSON}|a (?:reader|student)) read(?:s)? (?P<per>{_N}) pages per "
    rf"day[,.] how many days (?:will|would|does) it take(?: (?:{_PRONOUN}|him|her|them|you|"
    rf"for the reader))? to (?:finish(?: reading)?|read) (?:the (?:whole |entire )?)?book"
)
_READ_MINIMUM = _rx(
    rf"A (?:math )?book has (?P<pages>{_N}) pages[.] If (?:{_PERSON}|a (?:reader|student)) "
    rf"can read at most (?P<per>{_N}) pages per day, what is the (?:minimum|fewest) number "
    rf"of days (?:needed|required) to (?:finish(?: reading)?|read) the book"
)
_LINEAR_DURATION = (
    _rx(
        rf"(?P<name>{_NAME}) can (?P<verb>run|walk|cycle|swim|do) (?P<n>{_Q}) "
        rf"(?P<unit>miles?|kilometers?|kilometres?|meters?|metres?|push-ups?) in "
        rf"(?P<t>{_Q}) (?P<time>{_TIME})\. How (?:long|many (?P<out>{_TIME})) (?:will|"
        rf"would) it take (?:him|her|them) to (?P=verb) (?P<goal>{_Q}) "
        rf"(?P<goal_unit>miles?|kilometers?|kilometres?|meters?|metres?|push-ups?)(?: at "
        rf"the same (?:rate|pace))?"
    ),
    _rx(
        rf"(?P<name>{_NAME}) can (?P<verb>run|walk|cycle|swim|do) (?P<n>{_Q}) "
        rf"(?P<unit>miles?|kilometers?|kilometres?|meters?|metres?|push-ups?) in "
        rf"(?P<t>{_Q}) (?P<time>{_TIME})\. If (?:{_PRONOUN}|(?P=name)) wants? to (?P=verb) "
        rf"(?P<goal>{_Q}) (?P<goal_unit>miles?|kilometers?|kilometres?|meters?|metres?|"
        rf"push-ups?)(?: at the same (?:rate|pace))?, how (?:long|many (?P<out>{_TIME})) "
        rf"(?:will|would) it take(?: (?:him|her|them))?"
    ),
)
_TASK = r"room|fence|wall|house|lawn|field"
_VERB = r"paint|mow"


def _work_question(output):
    """True when the ask is a duration in the expected form."""
    return (
        rf"how (?:long|much time|many (?P<{output}>{_TIME})) (?:will|would) it take(?: (?:for "
        rf"(?:them|both of them)|them|both of them))?(?: to (?:finish )?(?P=verb)(?:ing)? "
        rf"(?:that|the(?: same)?) (?P=job))?"
    )


_TOGETHER = r"they (?:both )?work together(?: to (?P=verb) the (?P=job))?"
_TWO_WORKERS = _rx(
    rf"(?:If )?(?P<a>{_NAME}) can (?P<verb>{_VERB}) (?:a|the) (?P<job>{_TASK}) in "
    rf"(?P<x>{_Q}) (?P<xt>{_TIME})"
    rf"(?:,? (?:and|while) |\. )(?P<b>{_NAME}) can (?P=verb) (?:the same|the) (?P=job) in "
    rf"(?P<y>{_Q}) (?P<yt>{_TIME})"
    rf"(?:\. If {_TOGETHER}, {_work_question('out')}|[.,] {_work_question('out2')}(?: if "
    rf"{_TOGETHER}| working together))"
)


def _work(q):
    """Derive joint-work durations and reading days."""
    if m := _TWO_WORKERS.fullmatch(q):
        x, y = _get(m, "x", "y")
        xt, yt, out = _time(m["xt"]), _time(m["yt"]), m["out"] or m["out2"]
        unit = _time(out or xt)
        if (
            not x
            or not y
            or m["a"].lower() == m["b"].lower()
            or xt != yt
            and not out
            or "day" in (xt, yt, unit)
            and not xt == yt == unit
            or m["verb"].lower() == "mow"
            and m["job"].lower() not in ("lawn", "field")
            or m["verb"].lower() == "paint"
            and m["job"].lower() in ("lawn", "field")
        ):
            return QuantityClaim("joint_work_duration", unit, None)
        x, y = x * _TIME_IN_HOURS[xt], y * _TIME_IN_HOURS[yt]
        return _time_claim("joint_work_duration", x * y / (x + y), unit, not out)
    for rx in _LINEAR_DURATION:
        if m := rx.fullmatch(q):
            n, t, goal = _get(m, "n", "t", "goal")
            unit = _distance(m["unit"])
            out = m["out"] or m["time"]
            if (
                not n
                or not t
                or unit != _distance(m["goal_unit"])
                or (m["verb"].lower() == "do") != (unit == "push-up")
                or unit == "push-up"
                and (n.denominator != 1 or goal.denominator != 1)
            ):
                return QuantityClaim("proportional_activity_duration", _time(out), None)
            return _time_claim(
                "proportional_activity_duration",
                goal * t / n * _TIME_IN_HOURS[_time(m["time"])],
                out,
                not m["out"],
            )
    if m := _READ_DAYS.fullmatch(q):
        n, per = _get(m, "pages", "per")
        value = n / per if n and per and n % per == 0 else None
        return QuantityClaim("daily_reading_duration", "day", value, True)
    if m := _READ_MINIMUM.fullmatch(q):
        n, per = _get(m, "pages", "per")
        return _whole("minimum_reading_days", "day", F(math.ceil(n / per)) if per else None)
    return None


# Patterns of the percent and ratio grammars (`_shares`).
_PCT = rf"(?P<pct>{_Q})%"
_PART = rf"(?P<part>{_SEX})"
_ASK_PART = (
    rf"how many (?P<out>{_SEX}) (?:are there(?: in the (?P=p))?|are in the (?P=p)|are enrolled|"
    rf"does the (?P=p) have)"
)
_PERCENT_GROUP = (
    rf"(?:If )?{_PCT} of (?:them|the students) (?:are|were) {_PART}(?: and the rest are "
    rf"(?P<rest>{_SEX}))?"
)
_PERCENT_PART = (
    _rx(
        rf"An? (?P<p>{_PLACE}) has (?:a total of )?(?P<n>{_N}) students[.,] "
        rf"{_PERCENT_GROUP}[,.] {_ASK_PART}"
    ),
    _rx(
        rf"There are (?P<n>{_N}) students in an? (?P<p>{_PLACE})[.,] {_PERCENT_GROUP}[,.] "
        rf"{_ASK_PART}"
    ),
    _rx(
        rf"In an? (?P<p>{_PLACE}) (?:of|with) (?P<n>{_N}) students, {_PCT} of (?:them|the "
        rf"students) are {_PART}(?: and the rest are (?P<rest>{_SEX}))?\. {_ASK_PART}"
    ),
    _rx(
        rf"If an? (?P<p>{_PLACE}) has (?P<n>{_N}) students and {_PCT} of (?:them|the "
        rf"students) are {_PART}(?: and the rest are (?P<rest>{_SEX}))?, {_ASK_PART}"
    ),
    _rx(
        rf"An? (?P<p>{_PLACE}) has (?P<n>{_N}) students and {_PCT} of (?:them|the "
        rf"students) are {_PART}\. If the rest are (?P<rest>{_SEX}), {_ASK_PART}"
    ),
)
# This share's denominator is explicitly given, even when the prompt does not
# establish that the two named cohorts exhaust the entire roster.
_RATIO = rf"the ratio of (?P<a>{_SEX}) to (?P<b>{_SEX})"
_PAIR = rf"(?P<r>{_N}) *: *(?P<s>{_N})"
_RATIO_CLASS = _rx(
    rf"{_RATIO} in an? (?P<p>{_PLACE}) is {_PAIR}[.] If there are (?P<n>{_N}) "
    rf"(?P<given>students|{_SEX}) in the (?P=p), {_ASK_PART}"
)
_RATIO_TOTAL = (
    _rx(rf"In an? (?P<p>{_PLACE}) of (?P<n>{_N}) students, {_RATIO} is {_PAIR}[.] {_ASK_PART}"),
    _rx(
        rf"An? (?P<p>{_PLACE}) has (?:a total of )?(?P<n>{_N}) students (?:who are |and "
        rf"all are )boys (?:or|and) girls[.] {_RATIO} is {_PAIR}[.] {_ASK_PART}"
    ),
    _rx(
        rf"An? (?P<p>{_PLACE}) has (?:a total of )?(?P<n>{_N}) students[.] {_RATIO} is "
        rf"{_PAIR}[.] {_ASK_PART}"
    ),
    _rx(
        rf"(?:If )?There are (?P<n>{_N}) students in an? (?P<p>{_PLACE})(?: and|[.] If) "
        rf"{_RATIO} is {_PAIR},? {_ASK_PART}"
    ),
)
_PERCENT_OF = _rx(rf"What is {_PCT} of (?P<n>{_Q})")


def _whole(family, unit, value):
    """Build a whole-number claim (None when the value is not an integer)."""
    return QuantityClaim(
        family,
        unit,
        value if value is not None and value >= 0 and value.denominator == 1 else None,
        True,
    )


def _shares(q):
    """Derive percent-of, ratio-part and percent-share answers."""
    if m := _PERCENT_OF.fullmatch(q):
        pct, n = _get(m, "pct", "n")
        return QuantityClaim("explicit_percent_of", "scalar", pct * n / 100)
    for rx in _PERCENT_PART:
        if m := rx.fullmatch(q):
            n, pct = _get(m, "n", "pct")
            part, out, rest = m["part"].lower(), m["out"].lower(), (m["rest"] or "").lower()
            value = None
            if pct <= 100 and part != rest and (part == out or rest == out):
                value = n * (pct if part == out else 100 - pct) / 100
            return _whole("roster_percent_share", out, value)
    if m := _RATIO_CLASS.fullmatch(q):
        r, s, n = _get(m, "r", "s", "n")
        a, b, given, out = (m[k].lower() for k in ("a", "b", "given", "out"))
        value = None
        if r and s and a != b and given in (a, b):
            other = n * s / r if given == a else n * r / s
            if other.denominator == 1:
                value = n if given == out else other
        return _whole("known_part_ratio", out, value)
    for i, rx in enumerate(_RATIO_TOTAL):
        if m := rx.fullmatch(q):
            r, s, n = _get(m, "r", "s", "n")
            a, b, out = (m[k].lower() for k in ("a", "b", "out"))
            value = n * (r if out == a else s) / (r + s) if i == 1 and r and s and a != b else None
            return _whole("roster_ratio_share", out, value)
    return None


# Patterns of the inventory grammar (`_inventory`).
_HOLDER = rf"(?:{_PRONOUN}|(?P=name))"
_STOCK_ASK = rf"how many (?P=item) (?:does|did|will) (?P<asked>{_HOLDER}) have left"
_STOCK_PREFIX = rf"(?P<name>{_NAME}) (?:has|had) (?P<n>{_N}) (?P<item>{_ITEMS})[.] "
_GIVE = r"(?:gives?|gave) away"
_STOCK_SIMPLE = _rx(
    rf"{_STOCK_PREFIX}(?:If )?(?P<actor>{_HOLDER}) {_GIVE} (?P<loss>{_N}) (?:(?P=item)|of "
    rf"them)(?: to (?:[a-z]+ )?friends?)?(?: and keeps the rest)?[,.] {_STOCK_ASK}"
)
_STOCK_SHARE = _rx(
    rf"{_STOCK_PREFIX}(?:If )?(?P<actor>{_HOLDER}) {_GIVE} (?:(?P<pct>{_Q})%|"
    rf"(?P<num>{_N})/(?P<den>{_N})) of (?:them|(?P<owner>his|her|their|(?P=name)\'s) "
    rf"(?P=item))(?: to friends?)?[,.] {_STOCK_ASK}"
)
_STOCK_EVENTS = (
    _rx(
        rf"{_STOCK_PREFIX}(?:Then )?(?P<actor>{_HOLDER}) (?:gets?|got|receives?|received|"
        rf"buys?|bought|finds?|found) (?P<add>{_N}) (?:more )?(?P=item) and (?:then "
        rf")?{_GIVE} (?P<loss>{_N})(?: of them| (?P=item))?[,.] {_STOCK_ASK}"
    ),
    _rx(
        rf"{_STOCK_PREFIX}(?P<owner>His|Her|Their|(?P=name)\'s) friend gave "
        rf"(?P<recipient>him|her|them|(?P=name)) (?P<add>{_N}) more (?P=item) and (?:then "
        rf")?(?P<actor>{_HOLDER}) {_GIVE} (?P<loss>{_N})(?: of them| (?P=item))[,.] "
        rf"{_STOCK_ASK}"
    ),
)
_PIZZA_SLICES = _rx(
    rf"A pizza has (?P<n>{_N}) slices[.] If (?P<people>{_N}) people each eat (?P<per>{_N}) "
    rf"slices, how many slices are left"
)
_SHARE_FRIENDS = _rx(
    rf"{_STOCK_PREFIX}(?P<actor>{_HOLDER}) wants? to divide them equally (?:among|between) "
    rf"(?:(?P<self>himself|herself|themself) and )?(?:(?P<owner>his|her|their) "
    rf")?(?P<groups>{_N}) friends[.] How many (?P=item) will each (?P<out>friend|person) "
    rf"(?:get|receive)"
)
_ITEM_COMPARISON = (
    _rx(
        rf"(?P<a>{_NAME}) has (?P<diff>{_N}) (?P<change>more|fewer) (?P<item>{_ITEMS}) "
        rf"than (?P<b>{_NAME})[.] If (?P=b) has (?P<n>{_N}) (?P=item), how many (?P=item) "
        rf"does (?P=a) have"
    ),
    _rx(
        rf"(?P<a>{_NAME}) has (?P<factor>twice|(?:{_N}) times) as many (?P<item>{_ITEMS}) "
        rf"as (?P<b>{_NAME})[.] If (?P=b) has (?P<n>{_N}) (?P=item), how many (?P=item) "
        rf"does (?P=a) have"
    ),
)


def _stock_roles(m):
    """True when the inventory question refers to at most one person by pronoun."""
    name = m["name"].lower()
    data = m.groupdict()
    roles = (
        ("actor", name, {"he": "he", "she": "she", "they": "they"}),
        ("asked", name, {"he": "he", "she": "she", "they": "they"}),
        ("owner", name + "'s", {"his": "he", "her": "she", "their": "they"}),
        ("recipient", name, {"him": "he", "her": "she", "them": "they"}),
        ("self", name, {"himself": "he", "herself": "she", "themself": "they"}),
    )
    pronouns = set()
    for key, literal, equivalent in roles:
        if (text := (data.get(key) or "").lower()) and text != literal:
            pronouns.add(equivalent[text])
    return len(pronouns) <= 1


def _inventory(q):
    """Derive what is left after items are given, eaten, lost or sold."""
    if m := _PIZZA_SLICES.fullmatch(q):
        n, people, per = _get(m, "n", "people", "per")
        return _whole("repeated_count_outflow", "slice", n - people * per)
    for rx in _STOCK_EVENTS:
        if m := rx.fullmatch(q):
            n, added, lost = _get(m, "n", "add", "loss")
            return _whole(
                "ordered_inventory_events",
                m["item"].lower(),
                n + added - lost if _stock_roles(m) else None,
            )
    if m := _STOCK_SIMPLE.fullmatch(q):
        n, lost = _get(m, "n", "loss")
        return _whole("count_outflow", m["item"].lower(), n - lost if _stock_roles(m) else None)
    if m := _STOCK_SHARE.fullmatch(q):
        (n,) = _get(m, "n")
        if m["pct"] is not None:
            share = _get(m, "pct")[0] / 100
        else:
            num, den = _get(m, "num", "den")
            share = num / den if den else None
        value = (
            n * (1 - share) if share is not None and 0 <= share <= 1 and _stock_roles(m) else None
        )
        return _whole("inventory_fraction_outflow", m["item"].lower(), value)
    if m := _SHARE_FRIENDS.fullmatch(q):
        n, groups = _get(m, "n", "groups")
        if not _stock_roles(m) or m["self"] and m["out"].lower() != "person":
            return QuantityClaim("equal_friend_shares", m["item"].lower(), None, True)
        denom = groups + bool(m["self"])
        return _whole("equal_friend_shares", m["item"].lower(), n / denom if groups else None)
    for i, rx in enumerate(_ITEM_COMPARISON):
        if m := rx.fullmatch(q):
            (n,) = _get(m, "n")
            if m["a"].lower() == m["b"].lower():
                value = None
            elif i == 0:
                (diff,) = _get(m, "diff")
                value = n + diff if m["change"].lower() == "more" else n - diff
            else:
                factor = (
                    2
                    if m["factor"].lower() == "twice"
                    else int(m["factor"].split()[0].replace(",", ""))
                )
                value = n * factor
            return _whole("count_comparison", m["item"].lower(), value)
    return None


# Patterns of the change and sum grammars (`_changes`); `_CONSECUTIVE` is also read by
# `reviewed_sft_tiny_semantics`.
_DELTA = rf"(?P<change>increased|decreased) by {_PCT}"
_PRICE_ITEM = r"[a-z]{1,18}(?:[- ][a-z]{2,18}){0,2}"
_CHANGE_PRICE = (
    _rx(
        rf"The (?:price|cost) of (?:an?|the) (?P<item>{_PRICE_ITEM}) is \$(?P<n>{_Q})[.] "
        rf"If the price is {_DELTA}, what is the new price(?: of the (?P=item))?"
    ),
    _rx(
        rf"A[n]? (?P<item>{_PRICE_ITEM}) costs \$(?P<n>{_Q})[.] If the price of the "
        rf"(?P=item) is {_DELTA}, (?:what is the new price|how much will the (?:new "
        rf")?(?P=item) cost)"
    ),
)
_TWO_CHANGES = _rx(
    rf"(?:If )?A number is {_DELTA} and (?:then |(?:the result|it) is "
    rf")?(?P<change2>increased|decreased) by (?P<pct2>{_Q})%[,.] (?:if )?(?:the (?:final "
    rf"result|resulting number|result)|it) is (?P<n>{_Q})[,.] what (?:was|is) the original "
    rf"number"
)
_SUM_OTHER = _rx(
    rf"The sum of two numbers is (?P<total>{_Q})[.] If one(?: of the numbers| number)? is "
    rf"(?P<known>{_Q}),? what is the other(?: number)?"
)
_CONSECUTIVE = _rx(
    rf"The sum of (?P<count>two|three|four|five) consecutive (?:(?P<parity>even|odd) "
    rf")?(?:integers|numbers) is (?P<total>{_N})[.] What is the (?P<out>smallest|"
    rf"largest)(?: (?:of the (?:two|three|four|five) )?(?:number|numbers|integer|"
    rf"integers))?"
)


def _multiplier(change, pct):
    """Factor of a percent increase or decrease."""
    return (100 + (pct if change.lower() == "increased" else -pct)) / 100


def _changes(q):
    """Derive answers of successive percent changes and of 'the sum of ... is' questions."""
    for rx in _CHANGE_PRICE:
        if m := rx.fullmatch(q):
            n, pct = _get(m, "n", "pct")
            multiplier = _multiplier(m["change"], pct)
            value = n * multiplier
            exact_cents = (value * 100).denominator == (n * 100).denominator == 1
            return QuantityClaim(
                "explicit_price_change", "USD", value if multiplier >= 0 and exact_cents else None
            )
    if m := _TWO_CHANGES.fullmatch(q):
        n, pct, pct2 = _get(m, "n", "pct", "pct2")
        a, b = _multiplier(m["change"], pct), _multiplier(m["change2"], pct2)
        return QuantityClaim(
            "reverse_two_percent_changes", "scalar", n / (a * b) if a > 0 and b > 0 else None
        )
    if m := _SUM_OTHER.fullmatch(q):
        total, known = _get(m, "total", "known")
        return QuantityClaim("sum_missing_addend", "scalar", total - known)
    if m := _CONSECUTIVE.fullmatch(q):
        count = {"two": 2, "three": 3, "four": 4, "five": 5}[m["count"].lower()]
        stated = re.search(r"of the (two|three|four|five) ", q.lower())
        if stated and stated[1] != m["count"].lower():
            return QuantityClaim("consecutive_endpoint", "integer", None, True)
        parity = (m["parity"] or "").lower()
        # Without 'integers', 'consecutive numbers' needs an explicit parity.
        if not parity and "integer" not in q.lower().split(".")[0]:
            return QuantityClaim("consecutive_endpoint", "integer", None, True)
        step = 2 if parity else 1
        low = _get(m, "total")[0] / count - F((count - 1) * step, 2)
        if low.denominator != 1 or parity and low % 2 != (parity == "odd"):
            return QuantityClaim("consecutive_endpoint", "integer", None, True)
        return QuantityClaim(
            "consecutive_endpoint",
            "integer",
            low + ((count - 1) * step if m["out"].lower() == "largest" else 0),
            True,
        )
    return None


def quantity_claim(question, *, events=False):
    """Derive a scoped mathematical value without inspecting the response."""
    if not _is_event_question(question):
        return None
    return _quantity_claim(" ".join(question.split()).removeprefix("Student: "), events=events)


def _quantity_claim(q, *, events):
    """Return the claim of the first grammar that reads the normalized question."""
    low = q.lower()
    if " per hour" in low and (answer := _motion(q)):
        return answer
    if (" in " in low or " per day" in low) and (answer := _work(q)):
        return answer
    if ("%" in q or "ratio" in low) and (answer := _shares(q)):
        return answer
    if (" left?" in low or " each " in low or " does " in low and " have?" in low) and (
        answer := _inventory(q)
    ):
        return answer
    if ("%" in q or low.startswith("the sum of ")) and (answer := _changes(q)):
        return answer
    if events and (parsed := event_claim(q)):
        return QuantityClaim(*parsed)
    return None


def _equals(actual, ideal, expected):
    """True when both readings of the returned value equal the expected answer."""
    return ideal == expected and (
        actual == float(expected) if type(actual) is float else actual == expected
    )


def _rounding_compatible(actual, ideal, expected):
    """At one precision both values must be legitimate nearest roundings."""
    for places in range(13):
        scale = 10**places
        lower, remainder = divmod(expected * scale, 1)
        if remainder == F(1, 2):
            rounded = (F(lower, scale), F(lower + 1, scale))
        else:
            rounded = (round(expected, places),)
        if ideal in rounded and any(actual == float(v) for v in rounded):
            return True
    return False


def quantity_evidence(question, response, *, events=False):
    """Distinguish prompt scope, return scope, ambiguity, and verified agreement."""
    return _compare_quantity_claim(quantity_claim(question, events=events), response)


def _compare_quantity_claim(claim, response):
    """Return (claim, verdict) of a solution against a claim, or (None, 'unsupported_prompt')."""
    if claim is None:
        return None, "unsupported_prompt"
    return claim, compare_quantity_return(
        response,
        claim.expected,
        discrete=claim.discrete,
        alternate_values=claim.alternate_values,
    )


def compare_quantity_return(
    response, expected, *, discrete, alternate_values=(), decimal_truncation=False
):
    """Compare the protected static return to a prompt-only rational target."""
    if expected is None:
        return "ambiguous"
    if response.removeprefix("```python\n").removesuffix("\n```") != extract_program(response):
        return "unsupported_return"
    result = numeric_return(response)
    if result is None:
        return "unsupported_return"
    actual, ideal = result.actual, result.ideal
    if _equals(actual, ideal, expected):
        return "agreed" if result.computed else "literal_agreed"
    # Either representation independently reaching the target is uncertainty,
    # never agreement and never a claim that a different result is incorrect.
    if (
        actual == float(expected)
        or ideal == expected
        or ideal in alternate_values
        or any(actual == float(v) for v in alternate_values)
    ):
        return "ambiguous"
    if not discrete and expected.denominator != 1:
        if actual == ideal and ideal in (math.floor(expected), math.ceil(expected)):
            return "ambiguous"
        # No rounding convention was specified. Python and the exact
        # decimal shadow can round a true half-tie to opposite neighbors.
        if _rounding_compatible(actual, ideal, expected):
            return "ambiguous"
        # Residual-only: a value that is an actual decimal truncation of
        # the final rational is uncertain, never independently agreed.
        # The reduced denominator gives its minimum possible precision.
        if decimal_truncation and actual == float(ideal):
            scale = 1
            for _ in range(12):
                scale *= 10
                if (ideal * scale).denominator == 1:
                    if F(math.trunc(expected * scale), scale) == ideal:
                        return "ambiguous"
                    break  # Finer truncations cannot move toward zero again.
    return "wrong"
