"""Hold out one worked rate problem in FineMath whose posted answer is wrong.

FineMath holds copies of one homework answer about a baseball player's hits per game whose
posted solution multiplies games by hits for both counts and divides by the sum of the game
counts, instead of dividing the final hits by the final games. A model trained on it learns the
wrong method. `reviewed_pretrain.keep_finemath_eligible` calls
`is_wrong_cumulative_rate_solution` to hold these copies out.

The patterns below match only that question and answer layout. The true rate is recomputed from
the numbers in the question, never taken from the shown derivation; any other problem or layout
gives None, and the page is kept.
"""

import re
from dataclasses import dataclass
from fractions import Fraction

# Patterns of the one question, its declared answer and the wrong four-line derivation. They are
# specific on purpose: the rule must not touch any other page.
_COUNT = r"[0-9]{1,9}"
_NAME = r"(?-i:[A-Z][a-z]{1,23}(?: [A-Z][a-z]{1,23})?)"
_CUE = re.compile(r"average hits per baseball game\?", re.IGNORECASE | re.ASCII)
_QUESTION = re.compile(
    rf"(?:\#{{1,6}}[ \t]+)?After (?P<games1>{_COUNT}) (?:baseball )?games?, "
    rf"(?P<subject>{_NAME}) had (?P<hits1>{_COUNT}) hits?\. "
    rf"(?:If after|After) (?P<games2>{_COUNT}) (?:baseball )?games?, "
    rf"he had (?P<hits2>{_COUNT}) hits?, what is his average hits per baseball game\?",
    re.IGNORECASE | re.ASCII,
)
_DECIMAL = r"(?:[0-9]{0,9}\.[0-9]{1,9})"
_ANSWER = re.compile(
    rf"[ \t]*(?:Answer:[ \t]*)?(?P<approx>≈|about[ \t]+|approximately[ \t]+)?[ \t]*"
    rf"(?P<value>{_COUNT}/{_COUNT}|{_DECIMAL}|{_COUNT})(?P<dots>\.\.\.|…)?"
    r"(?: hits per baseball game)?[ \t]*",
    re.IGNORECASE | re.ASCII,
)
_DATE = re.compile(
    r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|Jul(?:y)?|"
    r"Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?) "
    r"(?:[1-9]|[12][0-9]|3[01]), [0-9]{4}",
    re.IGNORECASE | re.ASCII,
)
_EXPLANATION = re.compile(r"(?:\#{1,6}[ \t]+)?Explanation[ \t]*:?[ \t]*", re.IGNORECASE | re.ASCII)
_COMPLETE_LINE = re.compile(r"^[^\n]*\n", re.MULTILINE)
_ALTERNATE = re.compile(
    r"^[ \t]*(?:\#{1,6}[ \t]+)?(?:answer|correction|edit|erratum|updated answer)"
    r"(?:[ \t]*[:–—-]|[ \t]*$)"
    r"|\b(?:the (?:previous|original|above) answer (?:is|was) (?:wrong|incorrect)"
    r"|(?:the )?(?:correct|corrected) answer (?:is|should be)"
    r"|(?:answer|result) (?:is actually|should (?:instead )?be))\b",
    re.IGNORECASE | re.MULTILINE | re.ASCII,
)
_UNSIGNED = r"([0-9]{1,19})"
_PRODUCT = re.compile(rf"\${_UNSIGNED}[ \t]*\\times[ \t]*{_UNSIGNED}[ \t]*=[ \t]*{_UNSIGNED}\$")
_SUM = re.compile(rf"\${_UNSIGNED}[ \t]*\+[ \t]*{_UNSIGNED}[ \t]*=[ \t]*{_UNSIGNED}\$")
_QUOTIENT = re.compile(
    rf"\$\\frac\{{{_UNSIGNED}\}}\{{{_UNSIGNED}\}}[ \t]*=[ \t]*({_DECIMAL})[ \t]*\\ldots\$"
    r"(?: total hits divided by total games)?",
)


@dataclass(frozen=True)
class CumulativeRateEvidence:
    """The numbers read from the question, the recomputed rate and the declared answer."""

    subject: str
    earlier_games: int
    earlier_hits: int
    total_games: int
    total_hits: int
    expected: Fraction
    declared: Fraction
    answer_text: str
    comparison: str
    contradiction: bool
    explanation_start: int


def cumulative_rate_evidence(document: str) -> CumulativeRateEvidence | None:
    """Read the question and its declared answer and compare it with the true rate, or None."""
    if not _CUE.search(document, 0, 400):
        return None
    # Only the first problem and its immediately following answer block count.
    # Require a complete Explanation line so truncated or competing answers abstain.
    prefix = [
        (m.end(), m[0].strip()) for m in _COMPLETE_LINE.finditer(document, 0, 1024) if m[0].strip()
    ]
    if len(prefix) < 3 or not (question := _QUESTION.fullmatch(prefix[0][1])):
        return None
    index = 2 if _DATE.fullmatch(prefix[1][1]) else 1
    if len(prefix) <= index + 1 or not _EXPLANATION.fullmatch(prefix[index + 1][1]):
        return None
    answer_text = prefix[index][1]
    answer = _ANSWER.fullmatch(answer_text)
    if not answer or _ALTERNATE.search(document, prefix[index + 1][0]):
        return None

    early, total, first_hits, hits = (
        int(question[key]) for key in ("games1", "games2", "hits1", "hits2")
    )
    if not (0 < early < total and first_hits <= hits):
        return None
    expected = Fraction(hits, total)
    shown = answer["value"]
    try:
        declared = Fraction(shown)
    except ZeroDivisionError:
        return None
    places = len(shown.partition(".")[2])
    if ("/" in shown and answer["approx"]) or (answer["dots"] and (not places or answer["approx"])):
        return None
    if answer["dots"]:
        # An unqualified ellipsis could follow either a truncated or rounded prefix.
        comparison = "ellipsis"
        step = Fraction(1, 10**places)
        agrees = declared - step / 2 <= expected < declared + step
    elif places or answer["approx"]:
        comparison = "nearest_displayed_place"
        # Treat midpoint values as potentially valid: the question names no tie rule.
        agrees = abs(expected - declared) <= Fraction(1, 2 * 10**places)
    else:
        comparison = "exact"
        agrees = expected == declared
    return CumulativeRateEvidence(
        question["subject"],
        early,
        first_hits,
        total,
        hits,
        expected,
        declared,
        answer_text,
        comparison,
        not agrees,
        prefix[index + 1][0],
    )


def is_wrong_cumulative_rate_solution(document: str) -> bool:
    """Return whether the page is the wrong solution: a contradicted answer and its derivation.

    The explanation must be exactly the four lines of the mistaken method (two products, their
    sum, a division by the sum of the game counts). The arithmetic here only recognises that
    method; whether the answer is wrong is decided in `cumulative_rate_evidence`.
    """
    evidence = cumulative_rate_evidence(document)
    if evidence is None or not evidence.contradiction or evidence.comparison != "ellipsis":
        return False
    if len(document) - evidence.explanation_start > 640:
        return False
    steps = [
        s for line in document[evidence.explanation_start :].splitlines() if (s := line.strip())
    ]
    if len(steps) != 4:
        return False
    first = _PRODUCT.fullmatch(steps[0])
    second = _PRODUCT.fullmatch(steps[1])
    added = _SUM.fullmatch(steps[2])
    divided = _QUOTIENT.fullmatch(steps[3])
    if not (first and second and added and divided):
        return False
    earlier_product = evidence.earlier_games * evidence.earlier_hits
    total_product = evidence.total_games * evidence.total_hits
    numerator = earlier_product + total_product
    denominator = evidence.earlier_games + evidence.total_games
    if (
        tuple(map(int, first.groups()))
        != (evidence.earlier_games, evidence.earlier_hits, earlier_product)
        or tuple(map(int, second.groups()))
        != (evidence.total_games, evidence.total_hits, total_product)
        or tuple(map(int, added.groups())) != (earlier_product, total_product, numerator)
        or (int(divided[1]), int(divided[2])) != (numerator, denominator)
    ):
        return False
    shown = divided[3]
    answer = _ANSWER.fullmatch(evidence.answer_text)
    if answer["value"] != shown:
        return False
    # Require the derivation's LaTeX ellipsis to be a true truncation. This is
    # narrower than the compatibility used for a standalone declared answer.
    step = Fraction(1, 10 ** len(shown.partition(".")[2]))
    return evidence.declared <= Fraction(numerator, denominator) < evidence.declared + step
