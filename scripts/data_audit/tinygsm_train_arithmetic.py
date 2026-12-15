"""Exact train-derived witnesses for four closed TinyGSM arithmetic contracts."""

import math
import re
from fractions import Fraction

from scripts.data_audit.tinygsm_filters import _reference_scalar
from scripts.data_audit.tinygsm_verified import _small_scalar

_INT = r"[1-9][0-9]{0,5}"
_PRICE = rf"{_INT}(?:\.[0-9]{{1,2}})?"
_NAME = r"[A-Z][a-z]{1,20}"
_PACK, _COFFEE, _RECTANGLE, _SALES = tuple((cue, re.compile(r"(?:Student: )?" + syntax)) for cue, syntax in (
    ("How much will it cost to buy all the soda?",
     (rf"{_NAME} is buying drinks for her party\. (?:Her|She) and her friends will each drink ({_INT}) cans of soda\. "
     rf"There are ({_INT}) of them in total\. It costs \$({_PRICE}) to buy a pack of ({_INT}) cans\. "
     r"How much will it cost to buy all the soda\?")),
    ("ounces of coffee did",
     (rf"{_NAME} has been drinking coffee lately\. In the past week, she only drank ({_INT}) ounces of coffee on "
     rf"({_INT}) of the days and on the remaining days she only drank ({_INT})% of the recommended ({_INT}) ounces\. "
     r"How many ounces of coffee did she drink this week\?")),
    ("longer than twice its width",
     (rf"A rectangle has a perimeter of ({_INT}) (cm|meters|feet)\. If the length of the rectangle is ({_INT}) "
     r"\2 longer than twice its width, calculate the area of the rectangle\.")),
    ("in the last 3 months.",
     (rf"A company made a total of ({_INT}) sales in the last 3 months\. In the first month, they made "
     rf"({_INT})/({_INT}) of the sales\. In the second month, they made ({_INT})/({_INT}) of the sales\. "
     r"In the third month, they made the remaining sales\. How many sales did the company make in the third month\?")),
))


def _match(rule, question):
    cue, pattern = rule
    return cue in question and pattern.fullmatch(question)


def _wrong_formula(question):
    if match := _match(_PACK, question):
        each, people, price, size = map(Fraction, match.groups())
        demand = each * people
        if demand % size:
            return -(-demand // size) * price, (demand // size) * price
    elif match := _match(_COFFEE, question):
        amount, days, percent, recommended = map(Fraction, match.groups())
        if 1 < days < 7 and percent <= 100:
            remaining = (7 - days) * recommended * percent / 100
            return amount * days + remaining, amount + remaining
    elif match := _match(_RECTANGLE, question):
        perimeter, _, extra = match.groups()
        remaining = Fraction(perimeter) / 2 - int(extra)
        if remaining > 0:
            width = remaining / 3
            return width * (2 * width + int(extra)), remaining * (2 * remaining + int(extra))
    elif match := _match(_SALES, question):
        total, a, b, c, d = map(Fraction, match.groups())
        share = 1 - a / b - c / d
        remainder = total * share
        if share > 0 and remainder.denominator != 1:
            return None, remainder
    return None


def has_train_arithmetic_defect(document):
    """Reject only a statically recovered, independently proved wrong result."""
    user, assistant = document["messages"]
    question = user["content"].partition("\n")[2]
    if (proof := _wrong_formula(question)) is None:
        return False
    actual = _reference_scalar(assistant["content"], _small_scalar)
    if actual is None:
        return False
    correct, wrong = proof
    if correct is None:
        # A literal observed headcount must be integral, even for inconsistent premises.
        correct = round(actual)
    return (not math.isclose(actual, float(correct), rel_tol=1e-12, abs_tol=1e-8)
            and math.isclose(actual, float(wrong), rel_tol=1e-12, abs_tol=1e-8))
