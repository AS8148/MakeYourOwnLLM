"""Reject TinyGSM solutions whose number contradicts a value derived from the question alone.

`semantic_reason` (called by `reviewed_sft.tinygsm_reason`) recognizes a few closed question
families (quantities, named ages, rectangles, consecutive integers, named counts, and parity of
consecutive integers), derives the expected answer from the question text with independent
parsers, and rejects the solution only when its statically read return value clearly differs.
When a question is not recognized, or the return value cannot be read, the row is kept.
"""

import math
import re
from decimal import Decimal
from fractions import Fraction

from tasks.eval_suite import math_answers_match

from . import tinygsm_quantity_proofs as quantity
from .reviewed_sft_tiny_age import prove_reject as age_rejects
from .reviewed_sft_tiny_fusion import classify_reference, prompt_proof
from .reviewed_sft_tiny_named import adoption_prompt_proof
from .reviewed_sft_tiny_rectangle import corroborates, reference_status
from .reviewed_sft_tiny_rectangle import prompt_proof as rectangle_proof
from .reviewed_sft_tiny_returns import finite_concordant
from .tinygsm_static_other import NumericReturn, extended_numeric_return

# Wording that makes a value approximate: such questions are not judged.
_UNCERTAIN = re.compile(
    r"\b(?:either|or both|any valid|all possible|could also|multiple answers?|two answers?|"
    r"round\w*|approximat\w*|nearest|estimate\w*|decimal places?|significant (?:digits?|"
    r"figures?))\b",
    re.IGNORECASE,
)

# Relative tolerance for comparing a returned number with the derived answer.
_EPS = Fraction(1000001, 10**12)
# A 'Student:' prefix; only questions that start with it go to the named-count parser.
_FRAME = re.compile(r"\A[ \t\r\n]*Student:[ \t\r\n]+")
# A character outside printable ASCII, tab and newlines: `narrow_parity` then abstains.
_NON_CATALOG_ASCII = re.compile(r"[^\x09\x0a\x0d\x20-\x7e]")

# Spelled-out counts and patterns of consecutive-integers questions.
COUNTS = dict(
    zip(
        [
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "eleven",
            "twelve",
        ],
        range(2, 13),
        strict=True,
    )
)
TOKEN = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)"
REL = re.compile(
    rf"(?P<count>[a-z]+|{TOKEN})\s+consecutive(?:\s+(?P<parity>odd|"
    rf"even))?\s+(?P<domain>integers|numbers)"
)
END = re.compile(
    r"(?:what is|find) the (smallest|largest)(?: of the)? (integers|numbers|integer|number)"
)


def integer_span(question):
    """Return (smallest or largest integer, domain) of a consecutive-integers question."""
    q = re.sub(r"\s+", " ", question).strip().lower()
    premise, point, ask = q.partition(". ")
    if not (point and ask.endswith("?")) or not (which := END.fullmatch(ask[:-1])):
        return None, "unbound_endpoint"
    first, bridge = (
        ("the sum of ", " is ")
        if premise.startswith("the sum of ")
        else ("there are ", " with a sum of ")
    )
    if not premise.startswith(first):
        return None, "unbound_premise"
    specs, join, total = premise[len(first) :].partition(bridge)
    if not join or not (p := REL.fullmatch(specs)) or not re.fullmatch(TOKEN, total):
        return None, "unbound_premise"
    parity = p["parity"]
    if p["domain"] != "integers" and parity is None:
        return None, "integer_domain_not_explicit"
    raw = p["count"]
    count = COUNTS.get(raw) if raw.isalpha() else int(raw.replace(",", ""))
    if count is None or not 2 <= count <= 50:
        return None, "unbound_count"
    total = int(total.replace(",", ""))
    center = Fraction(total, count)
    step = 2 if parity else 1
    offsets = range(1 - count, count, 2)
    xs = [center + Fraction(i * step, 2) for i in offsets]
    if any(x.denominator != 1 or parity and (x % 2 == 1) != (parity == "odd") for x in xs):
        return None, "inconsistent_lattice"
    return xs[
        -1 if which[1] == "largest" else 0
    ], "explicit_integer_domain" if not parity else "explicit_integer_parity"


N = r"(?:[0-9]{1,3}(?:,[0-9]{3}){1,2}|[0-9]{1,7})"
C = rf"(?:{N}|{'|'.join(COUNTS)})"
CONSEC = re.compile(
    rf"(?:The sum of|There are) (?P<n>{C}) consecutive (?:(?P<par>odd|even) )?(?:integers|"
    rf"numbers)(?: is| with a sum of) (?P<t>-?{N})\. (?:What is|Find) the (?P<end>smallest|"
    rf"largest) (?:of the (?:integers|numbers)|(?:integer|number))\?",
    re.IGNORECASE,
)


def publisher_consecutive(question):
    """Expected endpoint of a consecutive-integers question, when two parsers agree, else None."""
    if not 0 < len(question) <= 720 or _UNCERTAIN.search(question):
        return None
    q = " ".join(question.split()).removeprefix("Student: ")
    if not (match := quantity._CONSECUTIVE.fullmatch(q)):
        return None
    claim = quantity.quantity_claim(question, events=True)
    if (
        not claim
        or claim.family != "consecutive_endpoint"
        or claim.expected is None
        or claim.alternate_values
        or claim.expected.denominator != 1
        or not claim.discrete
        or claim.unit != "integer"
    ):
        return None
    n = {"two": 2, "three": 3, "four": 4, "five": 5}[match["count"].lower()]
    parity = (match["parity"] or "").lower()
    step = (2 if parity else 1) * (1 if match["out"].lower() == "smallest" else -1)
    values = tuple(int(claim.expected) + i * step for i in range(n))
    if sum(values) == quantity._get(match, "total")[0] and (
        not parity or all(v % 2 == (parity == "odd") for v in values)
    ):
        return claim.expected
    return None


def narrow_parity(question):
    """Expected endpoint of a consecutive odd/even integers question, when two binders agree."""
    if not 0 < len(question) <= 720 or _NON_CATALOG_ASCII.search(question):
        return None
    q = " ".join(question.split()).removeprefix("Student: ")
    match = CONSEC.fullmatch(q)
    if not match or not match["par"]:
        return None
    count = (
        COUNTS.get(match["n"].lower()) if match["n"].isalpha() else int(match["n"].replace(",", ""))
    )
    if count is None or not 2 <= count <= 50:
        return None
    total = int(match["t"].replace(",", ""))
    # First binder uses the cumulative offset from the first element; the
    # second uses a centered lattice after independently binding the sentences.
    first = Fraction(total - count * (count - 1), count)
    if first.denominator != 1 or first % 2 != (match["par"].lower() == "odd"):
        return None
    target = first + (2 * (count - 1) if match["end"].lower() == "largest" else 0)
    corroborated, domain = integer_span(q)
    return target if domain == "explicit_integer_parity" and corroborated == target else None


def decimal_text(value):
    """Write a number in plain decimal notation (no exponent)."""
    return str(value) if type(value) is int else format(Decimal(repr(value)), "f")


def parity_compatible(value, target):
    """True when two values agree within the relative tolerance `_EPS`."""
    return abs(value - target) <= _EPS * max(1, abs(value), abs(target))


def semantic_reason(question, source, response, fn, standalone, *, include_parity):
    """Return the family whose derived answer the solution contradicts, or None."""
    if not standalone or len(question) > 720:
        return None
    if (proof := prompt_proof(question)) is not None and classify_reference(
        proof, source
    ) == "proved_reject":
        return proof.family
    if age_rejects(question, source):
        return "named_age"
    proof = rectangle_proof(question)
    if (
        proof is not None
        and corroborates(question, proof)
        and reference_status(proof, source) == "proved_reject"
    ):
        return proof.family

    consecutive = publisher_consecutive(question)
    parity = narrow_parity(question) if include_parity else None
    named = adoption_prompt_proof(question) if _FRAME.match(question) else None
    if consecutive is None and parity is None and named is None:
        return None
    value = finite_concordant(source, fn, standalone)
    if value is None:
        return None
    if (
        consecutive is not None
        and abs(float(value) - float(consecutive)) > 1e-6 * max(1.0, abs(float(consecutive)))
        and quantity.compare_quantity_return(response, consecutive, discrete=True) == "wrong"
    ):
        return "consecutive_endpoint"
    if type(value) not in (int, float):
        return None
    if parity is not None and abs(value) <= 10**12:
        exact = extended_numeric_return(response)
        if (
            isinstance(exact, NumericReturn)
            and type(exact.actual) is type(value)
            and exact.actual == value
            and math.isclose(value, float(exact.ideal), rel_tol=1e-10, abs_tol=1e-8)
            and not any(parity_compatible(r, parity) for r in (value, exact.ideal))
            and not math_answers_match(decimal_text(float(value)), str(parity.numerator))
        ):
            return "explicit_parity_endpoint"
    if named is not None:
        want = named.expected
        actual = Fraction(value)
        if (
            not math_answers_match(decimal_text(value), str(want.numerator))
            and abs(actual - want) > max(abs(actual), abs(want), 1) / 10**6
            and abs(Fraction(float(value)) - want) > _EPS * max(abs(want), 1)
        ):
            return "named_count_total"
    return None
