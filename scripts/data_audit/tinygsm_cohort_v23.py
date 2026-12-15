"""Three closed arithmetic exclusions within two frozen V22 cohorts."""

import ast
import math
import re
from fractions import Fraction

from scripts.data_audit.tinygsm_cohort_v22 import (
    keep_other_percent_cohort_v22,
    keep_other_remainder_cohort_v22,
)
from scripts.data_audit.tinygsm_filters import _reference_scalar
from scripts.data_audit.tinygsm_verified import _small_scalar

_INT = r"[1-9][0-9]{0,5}"
_DECIMAL = rf"{_INT}(?:\.[0-9]{{1,2}})?"
_RETAIL = re.compile(
    rf"A grocery store has ({_INT}) boxes of (?P<plural>apples|oranges|pears)\. Each box has ({_INT}) "
    rf"(?P=plural) and each (?P<fruit>apple|orange|pear) costs \$({_DECIMAL})\. If the grocery store buys "
    rf"({_INT}) more boxes of (?P=plural) at a ({_INT})% discount, how much will they pay for all the (?P=plural)\?"
)
_TRIANGLE = re.compile(
    rf"A parallelogram measures ({_DECIMAL}) (cm|m|ft|in|meters|feet) by ({_DECIMAL}) \2\. If a right-angled "
    r"triangle is formed by taking two of its corner points and the midpoint of a long side, "
    r"(?:what's|what is) its total area\?"
)
_CARS = re.compile(
    rf"[A-Z][a-z]{{1,20}} has ({_INT}) toy cars in total\. (He|She) has ({_INT}) times as many cars as trucks\. "
    r"How many trucks does (?:he|she) have\?"
)


class _LocalSquare(ast.NodeTransformer):
    def visit_BinOp(self, node):
        # Only a previously bounded local raised to the literal power two.
        if (isinstance(node.op, ast.Pow) and isinstance(node.left, ast.Name)
                and isinstance(node.right, ast.Constant) and type(node.right.value) is int and node.right.value == 2):
            return ast.BinOp(left=node.left, op=ast.Mult(), right=node.left)
        return self.generic_visit(node)


def _triangle_scalar(node, locals_):
    return _small_scalar(_LocalSquare().visit(node), locals_)


def _close(actual, expected):
    return math.isclose(actual, float(expected), rel_tol=1e-12, abs_tol=1e-8)


def _has_discount_defect(question, response):
    if "more boxes of" not in question or not (match := _RETAIL.fullmatch(question)) or match['fruit'] + 's' != match['plural']:
        return False
    old, each, price, new, percent = map(Fraction, match.group(1, 3, 5, 6, 7))
    if percent >= 100:
        return False
    actual = _reference_scalar(response, _small_scalar)
    unit = price * (1 - percent / 100)
    if actual is None or not _close(actual, (old + new) * each * unit):
        return False
    lo = new * each * Fraction(math.floor(unit * 100), 100)
    hi = new * each * Fraction(math.ceil(unit * 100), 100)
    base = old * each * price
    # Preserve both readings of the charge, with or without per-item rounding.
    return not any(float(a) - 1e-8 <= actual <= float(b) + 1e-8 or _close(actual, a) or _close(actual, b)
                   for a, b in ((lo, hi), (base + lo, base + hi)))


def _has_remainder_defect(question, response):
    if "two of its corner points" in question and (match := _TRIANGLE.fullmatch(question)):
        # Do not infer an exact triangle area from unknown vertices or angle.
        bound = Fraction(match[1]) * Fraction(match[3])
        actual = _reference_scalar(response, _triangle_scalar)
        return actual is not None and actual > float(bound) and not _close(actual, bound)
    if ("toy cars in total" in question and (match := _CARS.fullmatch(question))
            and question.endswith(f"does {match[2].lower()} have?")):
        cars, multiple = int(match[1]), int(match[3])
        if cars % multiple == 0:
            actual = _reference_scalar(response, _small_scalar)
            return actual is not None and not _close(actual, cars // multiple) and _close(actual, Fraction(cars, multiple + 1))
    return False


def _prompt_and_reference(document):
    user, assistant = document["messages"]
    question = " ".join(user["content"].partition("\n")[2].split()).removeprefix("Student: ")
    return question, assistant["content"]


def keep_other_percent_cohort_v23(document, record):
    return keep_other_percent_cohort_v22(document, record) and not _has_discount_defect(*_prompt_and_reference(document))


def keep_other_remainder_cohort_v23(document, record):
    return keep_other_remainder_cohort_v22(document, record) and not _has_remainder_defect(*_prompt_and_reference(document))
