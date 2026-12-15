"""Closed visible savings and survey-headcount checks on native TinyGSM records."""

import math
import re
from fractions import Fraction

from scripts.data_audit.tinygsm_families import (
    keep_family_broad_pack_v18,
    keep_family_broad_recipe_v18,
)
from scripts.data_audit.tinygsm_filters import _reference_scalar
from scripts.data_audit.tinygsm_verified import _small_scalar

_COUNT = r"[1-9][0-9]{0,6}"
_MONEY = r"[0-9]{1,7}(?:\.[0-9]{1,2})?"
_SAVINGS_END = " individual candles?"
_SAVINGS = re.compile(
    rf"(?:Student: )?A package of (?P<count>{_COUNT}) candles costs \$(?P<pack>{_MONEY}), "
    rf"while a single candle costs \$(?P<unit>{_MONEY})\. If you buy the package of (?P=count) candles, "
    r"how much money do you save compared to buying (?P=count) individual candles\?",
    re.IGNORECASE,
)
_HEADCOUNT_END = "How many participants prefer basketball over baseball?"
_HEADCOUNT = re.compile(
    rf"(?:Student: )?A researcher surveyed ({_COUNT}) participants about their favorite sports and hobbies\. "
    rf"({_MONEY})% of the participants chose basketball and cooking as their two answers, "
    rf"while ({_MONEY})% said they prefer baseball and painting\. "
    + re.escape(_HEADCOUNT_END),
    re.IGNORECASE,
)


def _savings_defect(question, response):
    if not question.endswith(_SAVINGS_END) or not (match := _SAVINGS.fullmatch(question)):
        return False
    pack, unit = Fraction(match["pack"]), Fraction(match["unit"])
    saving = int(match["count"]) * unit - pack
    if pack <= 0 or saving <= 0:
        return False
    actual = _reference_scalar(response, _small_scalar)
    # Prove only an opposite-sign return for this positive exact-cent saving.
    return actual is not None and actual < -0.005


def _headcount_defect(question, response):
    if not question.endswith(_HEADCOUNT_END) or not (match := _HEADCOUNT.fullmatch(question)):
        return False
    total, first, second = map(Fraction, match.groups())
    if (not (first > 0 and second > 0 and first + second <= 100)
            or any((total * pct / 100).denominator != 1 for pct in (first, second))):
        return False
    actual = _reference_scalar(response, _small_scalar)
    # The two joint cells do not identify the sports marginals. Only the integer
    # codomain of an unweighted count is independently determined here.
    return actual is not None and not math.isclose(actual, round(actual), rel_tol=0, abs_tol=0.005)


def has_count_savings_defect(document):
    """Prove a sign or whole-headcount contradiction without running a reference."""
    user, assistant = document["messages"]
    question = user["content"].partition("\n")[2]
    response = assistant["content"]
    return _savings_defect(question, response) or _headcount_defect(question, response)


def keep_family_broad_recipe_v19(document, record):
    return keep_family_broad_recipe_v18(document, record) and not has_count_savings_defect(document)


def keep_family_broad_pack_v19(document, record):
    return keep_family_broad_pack_v18(document, record) and not has_count_savings_defect(document)
