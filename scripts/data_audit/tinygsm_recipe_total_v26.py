"""Abstaining total-cost, single-day, and stock-reserve proofs for TinyGSM."""

import ast
import math
import operator
import re
from fractions import Fraction

from scripts.data_audit.tinygsm_filters import _reference_scalar
from scripts.data_audit.tinygsm_recipe_fraction_v25 import keep_broad_recipe_v25
from scripts.data_audit.tinygsm_verified import _small_scalar

_N = r"[1-9][0-9]{0,5}"
_DECIMAL = r"[0-9]{1,6}(?:\.[0-9]{1,3})?"
_MONEY = r"[0-9]{1,6}(?:\.[0-9]{1,2})?"
_COUNT_WORDS = dict(zip(["one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven", "twelve"], range(1, 13)))
_COUNT = rf"(?:{_N}|{'|'.join(_COUNT_WORDS)})"
_WEEKDAY = "Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday"
_NAME = r"[A-Z][a-z]{1,20}"
_COST = re.compile(
    rf"{_COUNT} (?:colleagues|friends|people) (?:went to|visited) a (?:coffee shop|caf[eé]|bakery) and "
    rf"ordered (?P<count>{_COUNT}) (?P<other>cups of coffee|cups of tea|bottles of water) and "
    rf"(?P<target_count>{_COUNT}) (?P<target>slices of cake|muffins|cookies|cupcakes), "
    rf"spending \$(?P<total>{_MONEY})\. If each (?P<unit>cup of coffee|cup of tea|bottle of water) "
    rf"costs \$(?P<price>{_MONEY}), how much,? (?:in dollars,? )?did they spend on the "
    rf"(?P<asked>cake slices|slices of cake|muffins|cookies|cupcakes)\?", re.IGNORECASE,
)
_DAY = re.compile(
    rf"(?P<name>{_NAME}) works (?:full time )?(?P<days>{_N}) days a week, (?P<daily>{_DECIMAL}) hours per day\. "
    rf"(?P<subject>He|She) also has (?:a )?(?:cooking|baking|music|art) class every (?P<day>{_WEEKDAY}) for "
    rf"(?P<lesson>{_DECIMAL}) hours? and (?P<again>he|she) spends (?P<commute>{_DECIMAL}) hours? commuting\. "
    rf"How many hours does (?P<ask>he|she) have left for (?:studying|reading|practice) on (?P=day)\?", re.IGNORECASE,
)
_RESERVE = re.compile(
    rf"(?P<name>{_NAME}) is (?:making|baking) a (?P<food>cake|pie|loaf) for a (?:party|dinner|celebration)\. "
    rf"(?P<subject>She|He) needs (?P<need>{_DECIMAL}) (?P<unit>cups?|ounces?|pounds?|grams?|kilograms?) of "
    rf"(?P<item>flour|sugar|butter|rice|oats) to make the (?P=food), but (?P<again>she|he) only has (?P<have>{_DECIMAL}) "
    rf"(?P<have_unit>cups?|ounces?|pounds?|grams?|kilograms?)\. (?P<last>She|He) wants to have (?P<reserve>{_DECIMAL}) "
    rf"(?P<reserve_unit>cups?|ounces?|pounds?|grams?|kilograms?) left after making the (?P=food)\. "
    rf"How much more (?P=item) does (?P<ask>she|he) need to buy\?", re.IGNORECASE,
)
_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}


def _rational(node, values):
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        if abs(node.value) > (1 << 31):
            return None
        value = Fraction(str(node.value))
    elif isinstance(node, ast.Name):
        return values.get(node.id)
    elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value = _rational(node.operand, values)
        if value is None:
            return None
        if isinstance(node.op, ast.USub):
            value = -value
    elif isinstance(node, ast.BinOp) and (op := _OPS.get(type(node.op))):
        left = _rational(node.left, values)
        right = _rational(node.right, values)
        if left is None or right is None or (not right and isinstance(node.op, ast.Div)):
            return None
        value = op(left, right)
    else:
        return None
    return value if value.numerator.bit_length() <= 40 and value.denominator.bit_length() <= 40 else None


def _count(text):
    return int(text) if text.isdecimal() else _COUNT_WORDS.get(text.lower())


def _pronouns_agree(match, *slots):
    return len({match[slot].lower() for slot in slots}) == 1


def recipe_contract(question):
    if len(question) > 640:
        return None
    question = " ".join(question.split()).removeprefix("Student: ")
    if m := _COST.fullmatch(question):
        if (m["other"].lower().replace("s of ", " of ", 1) != m["unit"].lower()
                or m["target"].lower().replace("slices of cake", "cake slices") != m["asked"].lower().replace("slices of cake", "cake slices")):
            return None
        total, price = Fraction(m["total"]), Fraction(m["price"])
        if (other := _count(m["count"])) is None:
            return None
        expected = total - other * price
        if price > 0 and expected > 0:
            return "purchase_total", "USD", (total, other, price), expected
    elif m := _DAY.fullmatch(question):
        days, daily, lesson, commute = map(Fraction, m.group("days", "daily", "lesson", "commute"))
        if (_pronouns_agree(m, "subject", "again", "ask") and 0 < days <= 7 and 0 < daily <= 24
                and 0 < lesson <= 24 and 0 < commute <= 24):
            # Neither the exact workday schedule nor other commitments are inferred.
            return "elapsed_day_upper_bound", "hour", (m["day"].title(),), Fraction(24)
    elif m := _RESERVE.fullmatch(question):
        units = {m[k].lower().rstrip("s") for k in ("unit", "have_unit", "reserve_unit")}
        if len(units) != 1 or not _pronouns_agree(m, "subject", "again", "last", "ask"):
            return None
        needed, on_hand, reserve = map(Fraction, m.group("need", "have", "reserve"))
        if 0 < on_hand < needed and reserve > 0:
            return "inventory_reserve", units.pop(), (needed, on_hand, reserve), needed + reserve - on_hand
    return None


def recipe_evidence(question, response):
    if not (contract := recipe_contract(question)):
        return None
    tag, _, _, expected = contract
    rational = _reference_scalar(response, _rational)
    actual = _reference_scalar(response, _small_scalar) if rational is not None else None
    wrong = False
    if actual is not None:
        if tag == "elapsed_day_upper_bound":
            wrong = rational > expected and actual > 24 + 1e-9
        else:
            wrong = rational != expected and not math.isclose(actual, float(expected), abs_tol=1e-9, rel_tol=1e-12)
    return contract, rational, actual, wrong


def keep_broad_recipe_v26(document, record):
    if not keep_broad_recipe_v25(document, record):
        return False
    user, assistant = document["messages"]
    evidence = recipe_evidence(user["content"].partition("\n")[2], assistant["content"])
    return evidence is None or not evidence[-1]
