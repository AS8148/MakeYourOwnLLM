"""Four closed TinyGSM trip and price contracts; no source execution."""

import math
import re
from fractions import Fraction

from scripts.data_audit.tinygsm_delivery import (
    keep_family_broad_averages_v20,
    keep_family_broad_other_v20,
)
from scripts.data_audit.tinygsm_filters import _reference_scalar
from scripts.data_audit.tinygsm_verified import _small_scalar

_N = r"[1-9][0-9]{0,5}"
_D = r"[0-9]{1,6}(?:\.[0-9]{1,3})?"
_PERSON = r"[A-Z][a-z]{1,20}"
_SHARES = dict(zip(("one-half", "one-third", "two-thirds", "one-quarter", "one-fourth", "three-quarters", "half"),
                   map(Fraction, ("1/2", "1/3", "2/3", "1/4", "1/4", "3/4", "1/2")), strict=True))
_ROLES = tuple((cue, re.compile(r"(?:Student: )?" + pattern, re.IGNORECASE)) for cue, pattern in (
    ("buy-one-get-one-", (rf"A store is having a buy-one-get-one-({_D})%-off sale on "
     rf"(?P<item>shirts|pairs of socks|books|toys) that cost \$({_D}) each\. If {_PERSON} buys ({_N}) "
     r"(?P=item), how much will (?:he|she|they) pay in total\?")),
    ("can build a table in ", (rf"{_PERSON} can build a table in ({_N}) minutes\. "
     rf"How many tables can (?:he|she|they) build in ({_N}) hours?\?")),
    ("loaded with ", (rf"A spaceship is loaded with ({_D}) ?(?:kg|kilograms) of fuel and the fuel consumption rate is "
     rf"({_D}) ?(?:km|kilometers)/(?:ton|tonne|metric ton|short ton|long ton)\. "
     r"How far can the spaceship travel with this amount of fuel\?")),
    ("average speed for the entire trip?", (rf"If {_PERSON} drove (?P<distance>{_D}) (?P<unit>miles|kilometers) "
     rf"in (?P<hours>{_D}) hours?, and (?:he|she|they) drove (?P<share>{'|'.join(_SHARES)}|{_N}/{_N}) of the "
     rf"distance at (?P<speed>{_D}) (?P=unit) per hour, and the rest of the distance at a constant speed, "
     r"what was (?:his|her|their) average speed for the entire trip\?")),
))


def _contract(question):
    text = question.lower()
    for kind, (cue, pattern) in enumerate(_ROLES):
        if cue not in text or not (match := pattern.fullmatch(question)):
            continue
        if kind == 0:
            percent, price, count = map(Fraction, match.group(1, 3, 4))
            pairs = count // 2
            if price > 0 and pairs and 0 < percent < 100 and (price * percent).denominator == 1:
                return price * (count - pairs * percent / 100), price * (count - pairs)
        elif kind == 1:
            minutes, hours = map(int, match.groups())
            tables, remainder = divmod(60 * hours, minutes)
            if tables and not remainder:
                return tables, tables + 1
        elif kind == 2:
            mass, rate = map(Fraction, match.groups())
            if mass > 0 and rate > 0:
                # The omitted kg-to-ton conversion is wrong for every ordinary ton definition.
                return None, mass * rate
        else:
            distance, hours, speed = map(Fraction, match.group('distance', 'hours', 'speed'))
            share = match['share'].lower()
            fraction = Fraction(share) if '/' in share else _SHARES.get(share)
            if fraction is not None and distance > 0 and speed > 0 and 0 < fraction < 1 and hours > distance * fraction / speed:
                return distance / hours, None
    return None


def has_trip_cost_defect(document):
    user, assistant = document['messages']
    question = user['content'].partition('\n')[2]
    if (role := _contract(question)) is None:
        return False
    correct, wrong = role
    actual = _reference_scalar(assistant['content'], _small_scalar)
    if actual is None or correct is not None and math.isclose(actual, float(correct), rel_tol=1e-9, abs_tol=.005):
        return False
    return wrong is None or math.isclose(actual, float(wrong), rel_tol=1e-12, abs_tol=1e-8)


def keep_family_broad_averages_v21(document, record):
    return keep_family_broad_averages_v20(document, record) and not has_trip_cost_defect(document)


def keep_family_broad_other_v21(document, record):
    return keep_family_broad_other_v20(document, record) and not has_trip_cost_defect(document)
