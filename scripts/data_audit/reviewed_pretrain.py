"""FineMath and CodeParrot pretraining filters, used by `configs/data/final_pt_stageC.json`.

`scripts/prepare_data.py` calls a filter as `filter(document, record)` on one raw row (the `text`
column for FineMath, `content` for CodeParrot) and keeps the row when it returns True. The filters
only select rows; they never rewrite a document. The config names three of them:

- `keep_finemath_checked_qwen_selected` (source `final_finemath_checked`): FineMath pages that pass
  the rule-based checks, contain an explained arithmetic equation that is exactly right
  (`_has_checked_arithmetic`), and are on the first Qwen allowlist.
- `keep_finemath_complement_qwen_selected` (source `final_finemath_complement`): the other
  rule-clean FineMath pages (no checked equation) that are on the second Qwen allowlist.
- `keep_codeparrot_clean_python` (source `final_codeparrot_clean`): CodeParrot files that compile
  on Python 3.10 and are not generated code, migrations, licence stubs or data dumps.

The rule-based checks are plain text and AST tests (0 FLOPs). An allowlist holds the
`datapipe.doc_key` of every page a local Qwen model kept (`qwen_finemath_prepack.py` writes it with
`write_pt_allowlist`); its path and SHA-256 come from environment variables, and the cost of the
Qwen pass is declared as `data_flops` in the config.
"""

import ast
import io
import json
import os
import re
import sys
import tokenize
import warnings
from enum import Enum, auto
from fractions import Fraction
from functools import cache
from itertools import islice
from pathlib import Path

from scripts.data_audit import pretrain_filters as provenance
from scripts.data_audit._allowlist_io import load_pinned_allowlist, write_allowlist_json
from scripts.data_audit.finemath_cumulative_rate import (
    is_wrong_cumulative_rate_solution,
)

# -----------------------------------------------------------------------------
# FineMath: pages with an explained, exactly checked arithmetic equation

# Physical lines keep their own terminator, so "two lines around an equation" means two lines as
# written, whatever the line ending (\n, \r\n or a lone \r).
_PHYSICAL_LINE = re.compile(r"[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+$")
# A document that is one whole HTML page is raw markup, not prose a model should learn from.
_HTML_DOCUMENT = re.compile(
    r"\A\s*(?:<!doctype\s+html\s*>\s*)?<html(?:\s[^>]*)?>[\s\S]*</html\s*>\s*\Z", re.IGNORECASE
)
# A word of letters (an inner apostrophe allowed, "don't"), to count the words of a line.
_WORD = re.compile(r"\b[^\W\d_]+(?:['’][^\W\d_]+)?\b")
# Reasoning cues: an equation counts as worked only if a nearby line explains it with one of these.
_EXPLANATION = re.compile(
    r"\b(?:because|therefore|hence|thus|since|so that|giving|gives|equals|answer|obtain|yields?"
    r"|calculate|divid\w*|multipli\w*|subtract\w*|add\w*|substitut\w*|simplif\w*|step|result"
    r"|solve|solution|derive|proof|evaluat\w*)\b",
    re.IGNORECASE,
)
# TeX fractions with numeric arguments (\frac{1}{3}) are rewritten as (1/3) before checking.
_FRACTION = re.compile(r"\\(?:[dt]?frac)\s*\{([+-]?[0-9.]{1,12})\}\s*\{([+-]?[0-9.]{1,12})\}")
# A candidate equation: a number followed only by digits, operators, brackets, "=" and spaces.
# The bounded length keeps exact rational checking cheap on long pages.
_EQUATION = re.compile(
    r"(?<![\w.])(?:\(\s*|[+-]\s*)*(?:\d{1,12}(?:\.\d{1,9})?|\.\d{1,9})"
    r"(?:[0-9.()+*/^= \t-]{0,115})(?![\w.])",
)
# Tokens of the small numeric grammar that `_equation_agrees` evaluates.
_TOKEN = re.compile(r"[0-9]+(?:\.[0-9]+)?|\.[0-9]+|\*\*|[()+*/^=-]")
# A candidate followed by a unit, a percent sign, a comparison, TeX or a letter is only part of
# a statement ("2 + 3 = 5kg", "2 + 3 = 5 ≤ 9"), so it is not checked.
_RIGHT_BOUNDARY = re.compile(r"\s*[%\\{\[≤≥<>=^*/+-]|[a-zA-Z]")
# A candidate preceded by one of these is the tail of a longer symbolic expression ("x=2+3=5").
_LEFT_OPERATOR = "=<>%^*/+-"
# Near these markers a mismatch is a stated rounding, not an arithmetic error.
_APPROXIMATE = re.compile(
    r"≈|≃|~|\b(?:approximately|about|rounded?|rounding|decimal places?)\b", re.IGNORECASE
)
# Unicode operators that web pages use instead of ASCII ones.
_MATH_TRANSLATE = str.maketrans({"−": "-", "×": "*", "÷": "/", "·": "*", "⋅": "*"})
# Operator precedence; level 3 (powers) is right-associative, as in written mathematics.
_PRECEDENCE = {"+": 1, "-": 1, "*": 2, "/": 2, "^": 3, "**": 3}
# Limits of the numeric grammar: they keep the exact Fraction arithmetic small and fast.
_MIN_EQUATION_TOKENS = 3  # a value, "=" and a value
_MAX_EQUATION_TOKENS = 35
_MAX_NESTING = 8  # deeper bracket nesting is not a hand-written calculation
_MAX_EXPONENT = 8  # larger powers grow too fast to check cheaply
_MAX_VALUE_BITS = 96  # numerator and denominator size beyond which a value is not checked


class FineMathTier(Enum):
    """Deterministic pretraining quality tier assigned to a FineMath document."""

    INELIGIBLE = auto()
    CHECKED_ARITHMETIC = auto()
    COMPLEMENT = auto()


def _equation_agrees(candidate: str) -> bool:
    """Return whether every side of a numeric equation has the same exact value.

    A small recursive-descent parser evaluates each side with `Fraction`, so 0.1 + 0.2 = 0.3 is
    exact. It never runs Python or TeX. Raises ValueError when the text is not a complete
    equation of the grammar (no operator, a stray token, or a limit above exceeded); the caller
    then skips the candidate.
    """
    tokens = _TOKEN.findall(candidate)
    # Every non-space character must be a grammar token, so "2 + 3 = 5x" is not read as "2+3=5".
    if not _MIN_EQUATION_TOKENS <= len(tokens) <= _MAX_EQUATION_TOKENS or "".join(
        tokens
    ) != "".join(candidate.split()):
        raise ValueError
    index = 0
    has_arithmetic = False

    def expression(level=0, minimum=0):
        """Parse and evaluate one expression whose operators bind at least as tight as `minimum`."""
        nonlocal index, has_arithmetic
        if level > _MAX_NESTING or index == len(tokens):
            raise ValueError
        token = tokens[index]
        index += 1
        if token == "(":
            value = expression(level + 1)
            if index == len(tokens) or tokens[index] != ")":
                raise ValueError
            index += 1
        elif token in ("+", "-"):
            value = expression(level + 1, 3)
            if token == "-":
                value = -value
        else:
            value = Fraction(token)
        while index < len(tokens) and (precedence := _PRECEDENCE.get(tokens[index], -1)) >= minimum:
            operator = tokens[index]
            index += 1
            has_arithmetic = True
            right = expression(level + 1, precedence if precedence == 3 else precedence + 1)
            if operator == "+":
                value += right
            elif operator == "-":
                value -= right
            elif operator == "*":
                value *= right
            elif operator == "/":
                value /= right
            elif right.denominator == 1 and 0 <= right <= _MAX_EXPONENT:
                value **= int(right)
            else:
                raise ValueError
            if max(value.numerator.bit_length(), value.denominator.bit_length()) > _MAX_VALUE_BITS:
                raise ValueError
        return value

    first = expression()
    if index == len(tokens) or tokens[index] != "=":
        raise ValueError
    # A chain "a = b = c" agrees only if every side equals the first one.
    agrees = True
    while index < len(tokens) and tokens[index] == "=":
        index += 1
        if expression() != first:
            agrees = False
    if index != len(tokens) or not has_arithmetic:
        raise ValueError
    return agrees


def _has_explanation(line: str) -> bool:
    """Return whether a line has a reasoning cue and at least five words (a sentence)."""
    return (
        _EXPLANATION.search(line) is not None
        and next(islice(_WORD.finditer(line), 4, None), None) is not None
    )


def _has_checked_arithmetic(document: str) -> bool:
    """Return whether a page has an exactly right, explained equation and no stated wrong one.

    An equation counts as explained when a line at most two lines away has a reasoning cue. A
    line that holds only a wrong equation (not marked as a rounding) vetoes the whole page: a page
    that states 3 + 3 = 7 should not teach arithmetic, however many right equations it has.
    """
    if "=" not in document:
        return False
    lines = [match[0] for match in _PHYSICAL_LINE.finditer(document)]
    explained = False
    for i, line in enumerate(lines):
        if "=" not in line:
            continue
        normalized = _FRACTION.sub(r"(\1/\2)", line.translate(_MATH_TRANSLATE))
        for match in _EQUATION.finditer(normalized):
            candidate = match[0].rstrip(" .\t")
            if "=" not in candidate or _RIGHT_BOUNDARY.match(
                normalized, match.start() + len(candidate)
            ):
                continue
            # A symbolic prefix or an unfinished suffix can make a substring look exact.
            left = match.start() - 1
            while left >= 0 and normalized[left].isspace():
                left -= 1
            if left >= 0 and normalized[left] in _LEFT_OPERATOR:
                continue
            try:
                agrees = _equation_agrees(candidate)
            except (ValueError, ZeroDivisionError):
                continue
            if agrees:
                if not explained:
                    explained = any(
                        _has_explanation(lines[j])
                        for j in range(max(0, i - 2), min(len(lines), i + 3))
                    )
            # Only a wrong equation that is the whole line vetoes: inside a sentence it may be a
            # question or a counter-example ("is 3 + 3 = 7?"). The end of the previous line can
            # announce a rounding ("to three decimal places:").
            elif normalized.strip().strip("$").strip().rstrip(".") == candidate and not (
                _APPROXIMATE.search(line) or (i and _APPROXIMATE.search(lines[i - 1][-100:]))
            ):
                return False
    return explained


def keep_finemath_eligible(document: str, record: dict) -> bool:
    """Keep a FineMath page that is non-empty text, not raw HTML, and not a republished problem.

    The NUL test matches the CodeParrot rule; `is_wrong_cumulative_rate_solution` holds out one
    worked answer that is wrong; `keep_finemath_no_republished_problem` holds out contest,
    benchmark and judge problem pages. The two FineMath tiers split exactly this pool.
    """
    return (
        bool(document)
        and not document.isspace()
        and "\x00" not in document
        and _HTML_DOCUMENT.fullmatch(document) is None
        and not is_wrong_cumulative_rate_solution(document)
        and provenance.keep_finemath_no_republished_problem(document, record)
    )


def classify_finemath(document: str, record: dict) -> FineMathTier:
    """Put a FineMath page in exactly one tier: ineligible, checked arithmetic, or complement."""
    if not keep_finemath_eligible(document, record):
        return FineMathTier.INELIGIBLE
    return (
        FineMathTier.CHECKED_ARITHMETIC
        if _has_checked_arithmetic(document)
        else FineMathTier.COMPLEMENT
    )


def keep_finemath_checked_arithmetic(document: str, record: dict) -> bool:
    """Return True if `document` is classified into the `CHECKED_ARITHMETIC` FineMath tier."""
    return classify_finemath(document, record) is FineMathTier.CHECKED_ARITHMETIC


def keep_finemath_complement(document: str, record: dict) -> bool:
    """Return True if `document` is classified into the `COMPLEMENT` FineMath tier."""
    return classify_finemath(document, record) is FineMathTier.COMPLEMENT


# -----------------------------------------------------------------------------
# CodeParrot: whole files that compile, without copied Project Euler problems

# Project Euler asks not to publish its problems with solutions; a file that copies a problem
# statement next to its solution teaches the model to reproduce both. A bare "Problem 24" header
# names a source but copies no task, so these checks also require the request itself (a question
# or an instruction with enough words; see `pretrain_filters.euler_has_request`).


def _euler_comment_reproduction(document: str, linked: bool) -> bool:
    """Return whether the leading `#` comments copy an attributed or linked Euler problem."""
    comments = []
    for line in document[: provenance.EULER_HEADER_LIMIT].splitlines():
        line = line.strip()
        if line:
            if not line.startswith("#"):
                break
            comments.append(line[1:].strip())
    if not comments:
        return False
    text = " ".join(comments)
    if linked:
        for i, line in enumerate(comments):
            if provenance.EULER_TASK_URL.fullmatch(line):
                # The statement must follow the only problem link of the header.
                if len(
                    provenance.EULER_TASK_URL.findall(text)
                ) == 1 and provenance.euler_has_request(
                    " ".join(comments[i + 1 :]), after_statement=True
                ):
                    return True
                break
    attributed = (
        any(provenance.EULER_TASK_HEADING.match(line) for line in comments)
        or provenance.EULER_SOLVES.match(text) is not None
    )
    return attributed and provenance.euler_has_request(text)


def _euler_docstring_reproduction(document: str, linked: bool) -> bool:
    """Return whether the opening string literal copies an attributed or linked Euler problem."""
    doc = provenance.opening_string(document).strip()
    if provenance.EULER_SOLVES.match(doc) and provenance.euler_has_request(" ".join(doc.split())):
        return True
    lines = doc.splitlines()
    if linked:
        # A link in the first five lines followed by the statement, or a statement followed by
        # its link on the last line.
        link = provenance.EULER_TASK_URL.search("\n".join(lines[:5]))
        if link and (
            len(provenance.EULER_TASK_URL.findall(doc)) == 1
            and provenance.euler_has_request(doc[link.end() :])
        ):
            return True
        statement, _, attribution = doc.rpartition("\n")
        if (
            provenance.EULER_TASK_URL.fullmatch(attribution.strip())
            and provenance.EULER_TASK_URL.search(statement) is None
            and provenance.euler_has_request(statement, after_statement=True)
        ):
            return True
    for i, line in enumerate(lines[:5]):
        if not (heading := provenance.EULER_TASK_HEADING.match(line.strip())):
            continue
        attribution = heading[0].lower()
        # "Solution to Project Euler problem" without a number: the task is the numbered line
        # that follows it.
        if attribution.startswith("solution") and not re.search(r"\d", attribution):
            for numbered in lines[i + 1 : i + 8]:
                numbered = numbered.strip()
                if match := provenance.EULER_NUMBERED_TASK.match(numbered):
                    return provenance.euler_has_request(numbered[match.end() :])
        elif provenance.euler_has_request("\n".join(lines[i + 1 :])):
            return True
    return False


def _reproduces_euler_task(document: str) -> bool:
    """Return whether a source file copies a Project Euler problem statement."""
    # Problem 3 is copied in CodeParrot without any attribution, so the general rules below
    # cannot see it; this rule holds out only that problem, matched on its input number and
    # its question.
    if document.find(
        provenance.EULER_PROBLEM_3_INPUT, 0, provenance.EULER_STATEMENT_LIMIT
    ) != -1 and provenance.EULER_PROBLEM_3_QUESTION.search(
        document, 0, provenance.EULER_STATEMENT_LIMIT
    ):
        return True
    header = document[: provenance.EULER_HEADER_LIMIT].lower()
    linked = "://" in header and provenance.EULER_TASK_URL.search(header) is not None
    if not linked and not any(
        label in header for label in ("project euler", "project_euler", "project-euler")
    ):
        return False
    return (
        _euler_comment_reproduction(document, linked)
        or _euler_docstring_reproduction(document, linked)
        or (
            linked
            and (
                provenance.linked_euler_bundle(document)
                or (
                    "__problem_description__" in header
                    and provenance.euler_description_task(document)
                )
            )
        )
    )


class CodeParrotStatus(Enum):
    """Result of the whole-file check of a CodeParrot document.

    RESOURCE_ABSTENTION marks a file too large (or too deep) to compile cheaply: it is kept
    without the compile check rather than dropped, so size alone never removes a file.
    """

    INELIGIBLE = auto()
    INVALID_PYTHON = auto()
    COMPILES = auto()
    RESOURCE_ABSTENTION = auto()


# Above these sizes `compile()` becomes slow and memory-hungry, so the file is not compiled.
_COMPILE_MAX_CHARS = 4_000_000
_COMPILE_MAX_LINES = 150_000


def _over_compile_bound(document: str) -> bool:
    """Return whether a file has more characters or physical lines than we compile."""
    if len(document) > _COMPILE_MAX_CHARS:
        return True
    # Count lines as Python does: \n, \r\n and a lone \r all end a line.
    endings = document.count("\n")
    if "\r" in document:
        endings += document.count("\r") - document.count("\r\n")
    return endings + (document[-1] not in "\r\n") > _COMPILE_MAX_LINES


def classify_codeparrot(document: str, record: dict) -> CodeParrotStatus:
    """Parse and compile the whole unchanged file on Python 3.10; never run its code."""
    # The grammar differs between Python versions; the selection must not depend on the machine.
    if sys.version_info[:2] != (3, 10):
        raise RuntimeError("The reviewed CodeParrot selector requires Python 3.10")
    if (
        not document
        or document.isspace()
        or not provenance.keep_codeparrot_without_html_or_conflict(document, record)
    ):
        return CodeParrotStatus.INELIGIBLE
    # Compiling old code emits SyntaxWarnings (e.g. invalid escapes) that are not errors.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if _reproduces_euler_task(document):
            return CodeParrotStatus.INELIGIBLE
        if _over_compile_bound(document):
            return CodeParrotStatus.RESOURCE_ABSTENTION
        try:
            tree = ast.parse(document, filename="<original>")
            compile(tree, "<original>", "exec", dont_inherit=True)
        except (SyntaxError, ValueError):
            return CodeParrotStatus.INVALID_PYTHON
        except (RecursionError, OverflowError, MemoryError):
            return CodeParrotStatus.RESOURCE_ABSTENTION
    return CodeParrotStatus.COMPILES


def keep_codeparrot_whole_python(document: str, record: dict) -> bool:
    """Keep files that compile, and files too large to compile (see `CodeParrotStatus`)."""
    return classify_codeparrot(document, record) in (
        CodeParrotStatus.COMPILES,
        CodeParrotStatus.RESOURCE_ABSTENTION,
    )


# -----------------------------------------------------------------------------
# FineMath: web pages that are spam, scraped boilerplate or not English

# Each pattern names one kind of page found in FineMath that carries no mathematics a model should
# learn: SEO templates, adverts, server errors, captchas, paywalls. The phrases are fixed template
# text of those pages, so a textbook or a forum answer does not contain them.

# Donation banners of OEIS pages: the page is the site template around a number sequence.
_OEIS_PAGE_BOILERPLATE = re.compile(
    r"(?i)(?:"
    r"(?:this\s+site|the\s+oeis\s+foundation|the\s+oeis)\s+is\s+supported\s+by"
    r"\s+(?:the\s+many\s+generous\s+)?donations"
    r"|greetings\s+from\s+the\s+on-line\s+encyclopedia\s+of\s+integer\s+sequences"
    r"|please\s+make\s+a\s+donation\s+to\s+keep\s+the\s+oeis\s+running"
    r")"
)
# Unit-converter farms: a title such as "73.85 kg to lbs" (searched only in the opening
# characters) together with converter vocabulary in the body.
_SEO_CONVERTER_HEADING = re.compile(
    r"(?i)(?:"
    r"how\s+many\s+(?:pounds|kilograms|lbs|kg|ounces|grams|miles|kilometers|feet|inches|"
    r"meters|cm|liters|gallons|cups|tablespoons|celsius|fahrenheit)\s+(?:are\s+)?in\s+\d"
    r"|convert\s+\d[\d.,]*\s*(?:kg|lbs?|pounds?|kilograms?|oz|grams?|miles?|km|feet|ft|inches|"
    r"cm|mm|m|liters?|gallons?)\s+to\s+"
    r"|(?:#\s*)?\d[\d.,]*\s*(?:kg|kilograms?|lbs?|pounds?|cm|centimeters?|inches?|feet|ft|"
    r"miles?|km)\s+(?:to|equals?)\s+(?:\d[\d.,]*\s*)?(?:lbs?|pounds?|kg|kilograms?|inches?|"
    r"cm|meters?|feet|km|miles?)"
    r")"
)
# Converter vocabulary and converter site names, the second half of the converter-farm rule.
_SEO_CONVERTER_BODY = re.compile(
    r"(?i)(?:"
    r"conversion\s+(?:table|chart|calculator|factor|formula)"
    r"|howkgtolbs|unitconverters|metric-conversions|rapidtables|calculatorsoup"
    r"|kilograms?\s+to\s+pounds?|pounds?\s+to\s+kilograms?"
    r"|centimeters?\s+to\s+inches|inches\s+to\s+centimeters?"
    r"|size\s+converter|bakery\s+conversion\s+chart"
    r")"
)
# Markers of a real lesson (instructor, learning objectives, OpenStax, theorem, proof): a unit
# conversion lesson is mathematics even when its title looks like a converter page.
_SEO_EDUCATIONAL_EXEMPT = re.compile(
    r"(?i)(?:"
    r"\binstructor:\s|\blearning\s+objectives\b|\buniversity\s+physics\b|\bopenstax\b"
    r"|\bhow-to\s*&\s*tutorial\b|\btheorem\b|\bproof\b"
    r")"
)
# Runs of 6-9 single lowercase letters separated by spaces ("t h i s i s"): broken OCR text.
# Lowercase only, so an alphabet or a table of variables ("A B C D E F") does not match.
_OCR_SPACED_RUN = re.compile(r"(?:^|\s)(?:[a-z]\s){5,8}[a-z](?=\s|$)")

# Synonym-spun copies of other sites and keyword-scraper pages.
_FINEMATH_SPUN_SEO_SCRAPE = re.compile(
    r"(?i)(?:"
    r"\byou\s+are\s+watching\s*:"
    r"|\bkeyword\s+after\s+analyzing\s+the\s+system\s+lists\s+the\s+list\s+of\s+keywords\b"
    r")"
)
# Template text of online-calculator pages, which wrap a form around generated text.
_FINEMATH_SEO_CALCULATOR_SPAM = re.compile(
    r"(?i)(?:"
    r"\buse\s+the\s+calculator\s+below\b"
    r"|\bhas\s+created\s+this\s+calculator\s+and\b"
    r"|\bthis\s+free\s+online\s+calculator\s+will\b"
    r"|\benter\s+the\s+values?\s+(?:in\s+the\s+boxes?\s+)?below\s+and\s+click\s+calculate\b"
    r")"
)
# Phone-number lookup spam and number-property farms (one generated page per integer).
_FINEMATH_CALLER_ID_OR_NUMBER_FARM = re.compile(
    r"(?i)(?:"
    r"\b8822\.in\b"
    r"|information\s+about\s+the\s+\d{6,}\s+number\."
    r"|\breverse\s+phone\s+lookup\b"
    r"|\bcaller\s+id\s+lookup\b"
    r"|\bnumbersaplenty\.com\b"
    r"|search\s+a\s+number\s*[\r\n]+\s*\d+\s+(?:=|is\s+a\s+prime\s+number)"
    r"[\s\S]{0,120}\bBaseRepresentation\b"
    r")"
)
# Tutor profiles, class marketplaces and paywalled homework previews: adverts, not lessons.
_FINEMATH_TUTOR_OR_MARKETPLACE_AD = re.compile(
    r"(?i)(?:"
    r"\bwyzant\s+tutoring\s+tutor\s+tutor\s+united\s+states\b"
    r"|\bhourly\s+fee\s*\\?\$\d"
    r"|\bbackground\s+check\s+passed\s+as\s+of\b"
    r"|\bfind\s+(?:a|an)\s+(?:online\s+)?(?:math\s+)?tutor\s+(?:near\s+you|today|now)\b"
    r"|\bbook\s+a\s+(?:1-on-1|private)\s+tutor\b"
    r"|\boutschool\b[\s\S]{0,250}(?:class|teacher|enroll|ages?\s+\d)"
    r"|\benroll\s+in\s+this\s+(?:live\s+)?online\s+class\b"
    r"|\bsee\s+available\s+sections?\s+for\s+ages?\s+\d"
    r"|\bteachers\s+pay\s+teachers\s+is\s+an\s+online\s+marketplace\b"
    r"|\btpt\s+digital\s+activity\b"
    r"|\bproduct\s+rating[\s\S]{0,300}pdf\s*\(acrobat\)\s*document\s*file[\s\S]{0,4000}"
    r"(?:report\s+this\s+resource|more\s+products\s+from)"
    r"|\bwaiting\s+for\s+answer\s+this\s+question\s+has\s+not\s+been\s+answered\s+yet\b"
    r"|\bthis\s+preview\s+shows\s+pages?\s+\d+[\d–-]*\.\s*sign\s+up\s+to\s+view"
    r"\s+the\s+full\s+content\."
    r")"
)
# PHP error messages: the crawler saved a broken page.
_FINEMATH_PHP_SERVER_DUMP = re.compile(
    r"(?i)(?:"
    r"PHP\s+(?:Warning|Notice|Fatal\s+error|Parse\s+error|Deprecated)\s*:"
    r"|Fatal\s+error\s*:\s*Uncaught\b"
    r"|Warning\s*:\s*(?:include|require|mysqli?|file_get_contents)\([^)]*\.php\s+on\s+line\s+\d+"
    r")"
)
# Shop product pages (cart, SKU, stock, shipping).
_FINEMATH_ECOMMERCE_PRODUCT = re.compile(
    r"(?i)(?:"
    r"\bthis\s+item\s+(?:has\s+been|is)\s+discontinued\b"
    r"|\bonly\s+while\s+supplies\s+last\.\s*no\s+backorders\b"
    r"|\badd\s+to\s+(?:cart|wishlist|shopping\s+bag)\b[\s\S]{0,500}"
    r"(?:\$\d|\bsku\b|\bout\s+of\s+stock\b|\bshipping\b)"
    r")"
)
# Gambling spam and essay-writing services.
_FINEMATH_GAMBLING_OR_ESSAY_MILL = re.compile(
    r"(?i)(?:"
    r"\bfree\s+spins\s+no\s+deposit\b"
    r"|\bonline\s+casino\s+bonus\b"
    r"|\bsports\s+betting\s+odds\b"
    r"|\bparlay\s+calculator\b"
    r"|\bcalculate\s+your\s+\d+\s+team\s+parlay\s+bets\b"
    r"|\bblackjack\s+casino\b"
    r"|\bcasinoonlinewithbonus\b"
    r"|\border\s+(?:a\s+)?custom\s+(?:essay|paper|assignment)\b"
    r"|\border\s+now\s+for\s+customized\s+and\s+original\s+essay\b"
    r"|\bget\s+your\s+custom\s+essay\s+on\b"
    r"|\bzero-plagiarism\s+guarantee\b[\s\S]{0,1200}\bfree-revision\s+policy\b"
    r"|\bfree-revision\s+policy\b[\s\S]{0,400}\bwe\s+will\s+work\s+on\s+your\s+paper\b"
    r"|\bfair-cooperation\s+guarantee\b[\s\S]{0,400}\bby\s+sending\s+us\s+your\s+money\b"
    r"|\bcustom\s+essay\s+writing\s+service\b"
    r"|\bbuy\s+(?:an?\s+)?(?:essay|term\s+paper|dissertation)\b"
    r"|\bplagiarism-free\s+essay\b"
    r"|\bhire\s+(?:a\s+)?(?:essay\s+)?writer\s+to\s+(?:write|do)\s+your"
    r"\s+(?:essay|homework|paper)\b"
    r"|\bphdessay\b"
    r")"
)

# Generated "properties of the number N" pages.
_FINEMATH_METANUMBERS_FARM = re.compile(
    r"(?i)(?:"
    r"\bis\s+an?\s+(?:even|odd)\s+[a-z-]+-digits?\s+(?:composite|prime)\s+number"
    r"\s+following\s+\d+\s+and\s+preceding\s+\d+\."
    r"|\bmetanumbers\.com\b"
    r")"
)
# Homework-forum pages whose body is mostly a list of "Similar Questions" links; the rule in
# `finemath_content_junk_reason` also needs the closing "More Similar Questions" line.
_FINEMATH_JISKHA_SIMILAR_HEAD = re.compile(
    r"(?i)(?:^|\n)(?:#{1,4}\s*)?Similar\s+Questions\s*(?:\n|$)"
)
_FINEMATH_JISKHA_MORE_SIMILAR = re.compile(r"(?i)\bMore\s+Similar\s+Questions\b")
# Invented author boxes (birthday, hobby) that SEO content farms add to generated articles.
_FINEMATH_FAKE_AUTHOR_SEO = re.compile(
    r"(?i)\bAuthor\s+information\b[\s\S]{0,400}\bBirthday\s*:\s*\d{4}-\d{2}-\d{2}\b[\s\S]{0,400}"
    r"\bHobby\s*:"
)
# Captcha and "checking your browser" pages: the crawler saved the gate, not the page.
_FINEMATH_CLOUDFLARE_CAPTCHA = re.compile(
    r"(?i)(?:"
    r"\bchecking\s+if\s+the\s+site\s+connection\s+is\s+secure\b"
    r"|\bcloudflare\s+ray\s+id\s*:"
    r"|\bverify\s+you\s+are\s+human\s+by\s+completing\b"
    r"|\battention\s+required!\s*\|\s*cloudflare\b"
    r"|\benable\s+javascript\s+and\s+cookies\s+to\s+continue\b"
    r")"
)
# Paywall previews: the page shows a teaser and hides the solution.
_FINEMATH_PAYWALL_PREVIEW = re.compile(
    r"(?i)(?:"
    r"\bstart\s+your\s+\d+-hour\s+free\s+trial\s+to\s+unlock\s+this"
    r"\s+(?:answer|solution|study\s+guide)\b"
    r"|\bunlock\s+this\s+(?:answer|solution)\b[\s\S]{0,200}"
    r"\b(?:free\s+trial|sign\s+up|subscribe|enotes|chegg|bartleby|numerade)\b"
    r"|\bthis\s+preview\s+shows\s+page\s+\d+\s*[-–]\s*\d+\s+out\s+of\s+\d+\s+pages\."
    r"|\bsign\s+up\s+to\s+view\s+the\s+full\s+(?:document|answer|solution)\b"
    r")"
)
# Pasted chatbot output, including its interface text; not human-written mathematics.
_FINEMATH_CHATGPT_PROMPT_LEAK = re.compile(
    r"(?i)(?:"
    r"\bas\s+an\s+ai\s+language\s+model\s*,"
    r"|\bi\s+apologize,\s+but\s+as\s+an\s+ai\b"
    r"|\bregenerate\s+response\b[\s\S]{0,200}\bchatgpt\b"
    r"|\bchatgpt\s+can\s+make\s+mistakes\.\s*consider\s+checking\b"
    r")"
)
# Placeholder text of an unfinished page template.
_FINEMATH_LOREM_IPSUM = re.compile(r"(?i)\blorem\s+ipsum\s+dolor\s+sit\s+amet\b")
# Saved search-result pages, where each snippet starts with "Web"; common phrases such as
# "Web site" or "Web page" are excluded.
_FINEMATH_SERP_WEB_PREFIX = re.compile(
    r"(?:^|\n|\.\s+)Web\s+(?!site\b|sites\b|page\b|pages\b|server\b|servers\b|browser\b|"
    r"browsers\b|app\b|apps\b|application\b|link\b|address\b|search\b)[a-z]"
)
# Search and filter listings of question sites ("412 questions match", "showing 1-20 of").
_FINEMATH_SEARCH_FILTER_DIR = re.compile(
    r"(?i)(?:"
    r'\b\d+\s+questions\s+match\s+"[^"]+"\.\s*refine\s+your\s+search\b'
    r"|\bshowing\s+\d+\s*[-–]\s*\d+\s+of\s+[\d,]+\s+results\b[\s\S]{0,400}"
    r"\b(?:refine\s+your\s+search|sort\s+by\s*:|filter\s+by\s*:)\b"
    r")"
)
# Pagination dumps of Q&A sites: long "1..10, 11..20" link lists or repeated answer links.
_FINEMATH_ALGEBRA_PAGINATION = re.compile(
    r"(?i)(?:\b\d+\.\.\d+,\s*){8,}"
    r"|\bclick\s+here\s+to\s+see\s+answer\s+by\s+\w+\(\d+\)[\s\S]{0,2000}"
    r"\bclick\s+here\s+to\s+see\s+answer\s+by\s+\w+\(\d+\)"
)
# Tag lines made only of numbers, left by scrapers.
_FINEMATH_SCRAPER_NUMERIC_TAGS = re.compile(
    r"(?i)(?:^|\n)(?:tags?|labels?|keywords?)\s*:\s*(?:\d{2,6}\s*,\s*){6,}\d{2,6}"
)
# Copies of the exercise site bioprofe.com saved without their equations ("stripped").
_FINEMATH_BIOPROFE_STRIPPED = re.compile(
    r"(?i)(?:\bbioprofe\.com\b"
    r"|\bbioprofe\b[\s\S]{0,1500}\b(?:exercise|problem|solution|statement)\b)"
)
# Latin-script words (with accents), to measure which language a page is written in.
_FINEMATH_LATIN_WORD_RE = re.compile(r"[a-zA-Z\u00C0-\u024F]{2,}")
# Frequent English words (and words of English mathematics): a page with fewer than 5% of them
# among its first words is not written in English.
# fmt: off
_FINEMATH_ENGLISH_STOPWORDS = frozenset({
    "the", "and", "that", "this", "with", "from", "for", "are", "was", "were", "have", "has",
    "not", "you", "which", "their", "there", "been", "when", "what", "will", "can", "into", "more",
    "other", "than", "then", "them", "these", "some", "would", "could", "should", "about",
    "because", "where", "each", "find", "solve", "given", "number", "equation", "function",
    "solution", "example", "here", "let", "since", "therefore", "thus", "show",
})
# Frequent words of nine other Latin-script languages. Words that also occur in English or in
# mathematics ("per", "die", "sin", "del", "der", "van", "son", "para", "plus", "sur", "con", "den")
# are left out, so an English page that quotes a formula or a name is not counted as foreign.
_FINEMATH_NON_ENGLISH_LATIN_STOPS: tuple[frozenset[str], ...] = (
    # Spanish
    frozenset({
        "los", "las", "una", "unas", "unos", "como", "pero", "más", "sobre", "entre", "también",
        "tambien", "porque", "donde", "cuando", "está", "están", "puede", "pueden", "cual", "esto",
        "desde", "todos", "todo", "cada", "tiene", "tienen", "según", "mediante", "ecuación",
        "solución", "función", "ejemplo", "ejercicios", "entonces", "hacer", "hace", "muy", "aquí",
        "cualquier", "siguiente", "siguientes",
    }),
    # French
    frozenset({
        "les", "une", "dans", "pour", "avec", "sont", "mais", "nous", "vous", "cette", "tout",
        "tous", "comme", "donc", "alors", "ainsi", "entre", "être", "avoir", "peut", "aussi",
        "chaque", "soit", "fonction", "équation", "exemple", "exercice", "nombre", "nombres",
        "théorème", "elle", "elles", "leur", "leurs", "très", "où", "suivant",
    }),
    # German
    frozenset({
        "das", "und", "dem", "eine", "einer", "einem", "einen", "nicht", "mit", "sich", "auf",
        "für", "ist", "sind", "wird", "werden", "kann", "können", "auch", "nach", "oder", "aber",
        "wenn", "weil", "dass", "durch", "über", "zwischen", "beispiel", "aufgabe", "lösung",
        "gleichung", "funktion", "dieser", "diese", "dieses", "sehr", "noch", "nur", "schon",
        "hier",
    }),
    # Portuguese
    frozenset({
        "uma", "umas", "com", "não", "mais", "como", "mas", "pelo", "pela", "pelos", "pelas",
        "dos", "das", "nos", "nas", "isso", "esta", "este", "são", "pode", "podem", "também",
        "entre", "sobre", "quando", "onde", "porque", "exemplo", "exercício", "equação", "função",
        "número", "então", "muito", "todos", "cada", "qual", "seja", "assim", "seguinte",
    }),
    # Italian
    frozenset({
        "gli", "una", "della", "delle", "degli", "nel", "nella", "nelle", "che", "sono", "come",
        "anche", "questo", "questa", "questi", "queste", "quindi", "allora", "essere", "può",
        "tra", "esempio", "esercizio", "equazione", "funzione", "numero", "numeri", "soluzione",
        "molto", "tutti", "ogni", "quale", "dopo", "prima", "dove", "perché", "perche",
    }),
    # Dutch
    frozenset({
        "het", "een", "dat", "met", "voor", "niet", "zijn", "ook", "maar", "naar", "bij", "uit",
        "deze", "door", "worden", "wordt", "kan", "kunnen", "waar", "wanneer", "voorbeeld",
        "vergelijking", "functie", "oplossing", "heeft", "hebben", "dezelfde", "elke", "omdat",
        "alleen", "tussen", "onder", "boven",
    }),
    # Polish
    frozenset({
        "jest", "nie", "się", "jak", "oraz", "przez", "dla", "który", "która", "które", "można",
        "tylko", "także", "więc", "przykład", "zadanie", "równanie", "funkcja", "liczba", "liczby",
        "będzie", "może", "tutaj", "wtedy", "jeśli", "ponieważ", "każdy", "wszystkie", "między",
    }),
    # Turkish
    frozenset({
        "bir", "veya", "için", "olan", "olarak", "daha", "çok", "gibi", "kadar", "sonra", "önce",
        "ancak", "fakat", "çünkü", "örnek", "soru", "çözüm", "denklem", "fonksiyon", "sayı",
        "sayılar", "olur", "edilir", "göre", "ile", "ise", "değil", "büyük", "küçük",
    }),
    # Indonesian
    frozenset({
        "yang", "dan", "dari", "untuk", "dengan", "pada", "adalah", "tidak", "dalam", "ini", "itu",
        "atau", "juga", "dapat", "akan", "oleh", "karena", "sebagai", "jika", "maka", "contoh",
        "soal", "pembahasan", "persamaan", "fungsi", "bilangan", "tersebut", "yaitu", "lebih",
        "sangat",
    }),
)
# fmt: on

# -----------------------------------------------------------------------------
# CodeParrot: generated code, migrations, licence stubs and data dumps

# Header comments written by code generators (protobuf, SWIG, Cython, ANTLR, PyQt uic, Thrift,
# pybindgen...): the file is machine output, not code a person wrote.
_CODEPARROT_AUTOGEN_STRICT = re.compile(
    r"(?im)^(?:"
    r"#\s*(?:generated\s+by\s+(?:the\s+protocol\s+buffer\s+compiler|django|swig|cython|antlr|"
    r"yacc|bison|ply|pyqt|pyside|uic|rpcgen|thrift|grpc|asn1ate|flatc|pybindgen)"
    r"|created\s+by:\s*(?:pyqt|pyside|qt)\b"
    r"|this\s+file\s+(?:is|was)\s+auto-?generated\b"
    r"|automatically\s+generated\s+by\b"
    r"|auto-?generated\s+by\b"
    r"|do\s+not\s+edit[!.]?\s*(?:this\s+file|generated|auto))"
    r"|#\s*source:\s*\S+\.proto\b"
    r"|from\s+pybindgen\s+import\s+Module\b"
    r"|class\s+ErrorHandler\s*\(\s*pybindgen\.settings\.ErrorHandler\s*\)"
    r")"
)
# Django and South schema migrations: generated boilerplate listing table changes.
_CODEPARROT_DJANGO_MIGRATION = re.compile(r"\bclass\s+Migration\s*\(\s*migrations\.Migration\s*\)")
_CODEPARROT_SOUTH_MIGRATION = re.compile(
    r"(?:from\s+south\.v2\s+import\s+(?:SchemaMigration|DataMigration)\b"
    r"|\bclass\s+Migration\s*\(\s*(?:SchemaMigration|DataMigration)\s*\))"
)
# More generators (gRPC, h2py, Magic Modules, Alembic, OpenAPI and Swagger clients) and the
# Sphinx `conf.py` template, which is the quickstart file with its comments left in.
_CODEPARROT_TOOL_GENERATED = re.compile(
    r"(?im)(?:"
    r"^#\s*(?:generated\s+by\s+(?:the\s+grpc\s+python\s+protocol\s+compiler|h2py|magic\s+modules|"
    r"pyqt|pyside|alembic|sphinx)\b"
    r"|automatically\s+generated\s+(?:by|from)\b"
    r"|auto-?generated\s+(?:by|from)\b"
    r"|.*?\bdocumentation\s+build\s+configuration\s+file,\s+created\s+by\s+sphinx-quickstart\b"
    r"|configuration\s+file\s+for\s+the\s+sphinx\s+documentation\s+builder\b"
    r"|this\s+file\s+is\s+execfile\(\)d"
    r"\s+with\s+the\s+current\s+directory\s+set\s+to\s+its\s+containing\s+dir\.)"
    r'|^\s*(?:"""|\'\'\')[^\n]*(?:open\s*api\s+generator|swagger\s+codegen|'
    r"generated\s+by\s+(?:openapi|swagger)|do\s+not\s+edit\s+the\s+class\s+manually)"
    r"|\bgenerated\s+by:\s*https?://(?:openapi-generator|swagger\.io|github\.com/swagger-api)\b"
    r"|\bdo\s+not\s+edit\s+the\s+class\s+manually\b"
    r"|\bthis\s+file\s+was\s+generated\s+by\s+the\s+alembic\b"
    r")"
)
# Alembic and sqlalchemy-migrate schema migrations.
_CODEPARROT_ALEMBIC_MIGRATION = re.compile(
    r"(?:from\s+alembic\s+import\s+op\b[\s\S]{0,2000}\bdef\s+upgrade\s*\("
    r'|\brevision\s*=\s*[\'"][0-9a-f]{6,}[\'"][\s\S]{0,400}\bdown_revision\s*='
    r"|\bdef\s+upgrade\s*\(\s*migrate_engine\s*\)\s*:)"
)
# Django locale `formats.py` files: tables of date formats, one per language.
_CODEPARROT_DJANGO_LOCALE = re.compile(
    r"(?s)(?=.*\bDATE_FORMAT\s*=)(?=.*\bDATETIME_FORMAT\s*=)(?=.*\bSHORT_DATE_FORMAT\s*=)"
)
# Licence words: a file that is mostly a licence header around imports teaches no code.
_CODEPARROT_LICENSE_MARKER = re.compile(
    r"(?i)(?:copyright|\blicense\b|\blicenced\b|\bapache\b|\bmit\s+license\b"
    r"|\bgnu\s+(?:general|lesser)\b|\bbsd\b|\ball\s+rights\s+reserved\b"
    r"|\bpermission\s+is\s+hereby\s+granted\b|\bredistribution\s+and\s+use\b)"
)
# Keys of an OpenERP/Odoo module manifest (`__openerp__.py`), a file that is one dict literal.
_CODEPARROT_OPENERP_KEYS = frozenset(
    {
        "version",
        "depends",
        "data",
        "author",
        "category",
        "installable",
        "application",
        "auto_install",
        "update_xml",
        "init_xml",
        "demo",
        "demo_xml",
    }
)
# Module metadata names a licence-only stub may still assign without counting as code.
_CODEPARROT_STUB_ALLOWED_NAMES = frozenset(
    {
        "__all__",
        "__version__",
        "__author__",
        "__license__",
        "__copyright__",
        "__email__",
        "__title__",
        "__doc__",
    }
)
# A line that starts a definition or a control-flow block: a small file with one is real code,
# so it is kept without parsing it.
_CODEPARROT_HAS_DEF_OR_CF_LINE = re.compile(
    r"(?m)^\s*(?:def|async\s+def|class|for|while|if|try|with)\b"
)
# Statements that make a file a program rather than a list of assignments.
_CODEPARROT_CONTROL_FLOW = (
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.If,
    ast.Try,
    ast.With,
    ast.AsyncWith,
)

# -----------------------------------------------------------------------------
# FineMath junk checks

# The course tokenizer, loaded on first use: most documents are decided without counting tokens.
# `qwen_prepack_cli.py` resets it to None when it points NANOCHAT_BASE_DIR at another folder.
_CACHED_BPE_TOKENIZER = None


def count_bpe_tokens(text: str) -> int:
    """Return the number of tokens of `text` under the course tokenizer (`get_tokenizer()`)."""
    global _CACHED_BPE_TOKENIZER
    if _CACHED_BPE_TOKENIZER is None:
        from nanochat.tokenizer import get_tokenizer

        _CACHED_BPE_TOKENIZER = get_tokenizer()
    return len(_CACHED_BPE_TOKENIZER.encode(text))


def is_finemath_seo_or_oeis_junk(document: str) -> bool:
    """Return whether a page is an OEIS site template or a unit-converter SEO page.

    The converter title is searched only in the first 400 characters, where a page puts its
    title; a page with lesson markers (instructor, OpenStax, theorem, proof) is never a converter.
    """
    if not document:
        return False
    # The OEIS banner sits at the top of the page template.
    head = document[:4000]
    if _OEIS_PAGE_BOILERPLATE.search(head):
        return True
    if _SEO_EDUCATIONAL_EXEMPT.search(document[:1200]):
        return False
    return bool(
        _SEO_CONVERTER_HEADING.search(document[:400])
        and _SEO_CONVERTER_BODY.search(document[:5000])
    )


# Pages longer than this many tokens are crawl dumps (whole sites or archives in one row); real
# textbook chapters and lecture notes in FineMath stay below it.
_MEGAPAGE_BPE_TOKENS = 65_536


def is_finemath_megapage(
    document: str,
    *,
    max_bpe_tokens: int = _MEGAPAGE_BPE_TOKENS,
    fast_char_lower_bound: int | None = None,
) -> bool:
    """Return whether a page has more than `max_bpe_tokens` tokens under the course tokenizer.

    Byte-level BPE never produces more tokens than UTF-8 bytes, so a page with at most
    `max_bpe_tokens` bytes is decided without tokenizing it. A caller may pass a character count
    under which it knows the page is short enough (`fast_char_lower_bound`).
    """
    if fast_char_lower_bound is not None:
        if len(document) < fast_char_lower_bound:
            return False
    elif len(document.encode("utf-8")) <= max_bpe_tokens:
        return False
    return count_bpe_tokens(document) > max_bpe_tokens


def finemath_content_junk_reason(
    document: str, *, max_bpe_tokens: int = _MEGAPAGE_BPE_TOKENS
) -> str | None:
    """Return the kind of junk a FineMath page is, or None to keep it.

    The rules run in a fixed order and the first match names the page. Reasons:
      - 'seo_or_oeis', 'spun_seo_scrape', 'seo_calculator_spam', 'caller_id_or_number_farm',
        'metanumbers_farm', 'fake_author_seo': generated SEO pages around numbers or converters
      - 'tutor_or_marketplace_ad', 'ecommerce_product_listing', 'gambling_or_essay_mill',
        'paywall_preview': adverts and paywalls
      - 'php_server_dump', 'cloudflare_captcha', 'chatgpt_prompt_leak', 'lorem_ipsum': broken,
        gated, pasted or placeholder pages
      - 'jiskha_similar_dump', 'serp_web_prefix_spam', 'search_filter_dir',
        'algebra_pagination_dump', 'scraper_numeric_tags', 'bioprofe_stripped_eq': link lists
        and listings of question sites
      - 'binary_corrupt': many U+FFFD replacement characters (a few broken glyphs such as ° or ∫
        are allowed)
      - 'cjk_spam', 'non_english_cyrillic', 'non_english_latin': pages not written in English
      - 'garbled_ocr': lowercase letters separated by spaces over a quarter of the words
      - 'extreme_megapage': more than `max_bpe_tokens` tokens (whole-site crawl dumps)
    """
    if not document:
        return None
    if is_finemath_seo_or_oeis_junk(document):
        return "seo_or_oeis"
    if _FINEMATH_SPUN_SEO_SCRAPE.search(document):
        return "spun_seo_scrape"
    if _FINEMATH_SEO_CALCULATOR_SPAM.search(document):
        return "seo_calculator_spam"
    if _FINEMATH_CALLER_ID_OR_NUMBER_FARM.search(document):
        return "caller_id_or_number_farm"
    if _FINEMATH_TUTOR_OR_MARKETPLACE_AD.search(document):
        return "tutor_or_marketplace_ad"
    if _FINEMATH_PHP_SERVER_DUMP.search(document):
        return "php_server_dump"
    if _FINEMATH_ECOMMERCE_PRODUCT.search(document):
        return "ecommerce_product_listing"
    if _FINEMATH_GAMBLING_OR_ESSAY_MILL.search(document):
        return "gambling_or_essay_mill"
    if _FINEMATH_METANUMBERS_FARM.search(document[:2500]):
        return "metanumbers_farm"
    # A real answer may end with a few "Similar Questions" links; the page is a link dump only when
    # the list starts before 45% of the page.
    m_jiskha = _FINEMATH_JISKHA_SIMILAR_HEAD.search(document)
    if (
        m_jiskha
        and _FINEMATH_JISKHA_MORE_SIMILAR.search(document, m_jiskha.start())
        and (m_jiskha.start() / max(1, len(document))) < 0.45
    ):
        return "jiskha_similar_dump"
    if _FINEMATH_FAKE_AUTHOR_SEO.search(document):
        return "fake_author_seo"
    if _FINEMATH_CLOUDFLARE_CAPTCHA.search(document[:3000]):
        return "cloudflare_captcha"
    if _FINEMATH_PAYWALL_PREVIEW.search(document):
        return "paywall_preview"
    if _FINEMATH_CHATGPT_PROMPT_LEAK.search(document):
        return "chatgpt_prompt_leak"
    # One placeholder line in the sidebar of a long page is harmless; two, or one at the top of a
    # short page, mean the page itself is a template.
    if len(_FINEMATH_LOREM_IPSUM.findall(document)) >= 2 or (
        len(document) < 3000 and _FINEMATH_LOREM_IPSUM.search(document[:1200])
    ):
        return "lorem_ipsum"
    # A bibliography line may start with "Web"; four such snippets make a result page.
    if len(_FINEMATH_SERP_WEB_PREFIX.findall(document[:6000])) >= 4:
        return "serp_web_prefix_spam"
    if _FINEMATH_SEARCH_FILTER_DIR.search(document[:3000]):
        return "search_filter_dir"
    if _FINEMATH_ALGEBRA_PAGINATION.search(document):
        return "algebra_pagination_dump"
    if _FINEMATH_SCRAPER_NUMERIC_TAGS.search(document):
        return "scraper_numeric_tags"
    if _FINEMATH_BIOPROFE_STRIPPED.search(document[:3000]):
        return "bioprofe_stripped_eq"
    # Encoding damage: either many replacement characters in a short page, or very many in a
    # long one. Mathematics pages often lose a few symbols (°, ∇, ∫) and must stay.
    n_chars = len(document)
    fffd_count = document.count("\ufffd")
    fffd_ratio = fffd_count / max(1, n_chars)
    if (fffd_count >= 15 and fffd_ratio >= 0.02) or (fffd_count >= 150 and fffd_ratio >= 0.01):
        return "binary_corrupt"
    # Scripts other than Latin: a page with many Chinese, Japanese or Cyrillic characters is not an
    # English mathematics page; a few quoted names (a citation in Russian) stay below the ratios.
    if n_chars >= 150:
        cjk_count = sum(
            1 for ch in document if 0x4E00 <= ord(ch) <= 0x9FFF or 0x3000 <= ord(ch) <= 0x30FF
        )
        if cjk_count >= 40 and (cjk_count / n_chars) >= 0.05:
            return "cjk_spam"
        cyr_count = sum(1 for ch in document if 0x0400 <= ord(ch) <= 0x04FF)
        if cyr_count >= 30 and (cyr_count / n_chars) >= 0.08:
            return "non_english_cyrillic"
    # Other Latin-script languages: few English function words, and many words of one other
    # language (at least 20, 8% of the words, 6 different ones, three times the English ones).
    if n_chars >= 300:
        words = [w.lower() for w in _FINEMATH_LATIN_WORD_RE.findall(document[:12000])]
        n_words = len(words)
        if n_words >= 60:
            en_count = sum(1 for w in words if w in _FINEMATH_ENGLISH_STOPWORDS)
            if (en_count / n_words) < 0.05:
                for sw in _FINEMATH_NON_ENGLISH_LATIN_STOPS:
                    hits_w = [w for w in words if w in sw]
                    lc = len(hits_w)
                    if (
                        lc >= 20
                        and (lc / n_words) >= 0.08
                        and len(set(hits_w)) >= 6
                        and lc >= 3 * max(1, en_count)
                    ):
                        return "non_english_latin"
    # Garbled OCR: many spaced-letter runs and a quarter of the words of one letter.
    if n_chars >= 2000 and len(_OCR_SPACED_RUN.findall(document)) >= 12:
        ws_toks = document.split()
        if ws_toks:
            single_alpha = sum(1 for t in ws_toks if len(t) == 1 and t.isalpha())
            if (single_alpha / len(ws_toks)) >= 0.25:
                return "garbled_ocr"
    if is_finemath_megapage(document, max_bpe_tokens=max_bpe_tokens):
        return "extreme_megapage"
    return None


# -----------------------------------------------------------------------------
# FineMath filters named in the config: rule-based tiers, then the Qwen allowlists


def keep_finemath_eligible_clean(document: str, record: dict) -> bool:
    """Keep an eligible FineMath page (`keep_finemath_eligible`) that is not junk."""
    if not keep_finemath_eligible(document, record):
        return False
    return finemath_content_junk_reason(document) is None


def keep_finemath_checked_clean(document: str, record: dict) -> bool:
    """Keep a clean FineMath page that has a checked, explained equation."""
    return keep_finemath_eligible_clean(document, record) and _has_checked_arithmetic(document)


def keep_finemath_complement_clean(document: str, record: dict) -> bool:
    """Keep a clean FineMath page without a checked equation (disjoint from the checked tier)."""
    return keep_finemath_eligible_clean(document, record) and not _has_checked_arithmetic(document)


@cache
def _load_pt_allowlist(path_str: str, expected_sha256: str) -> frozenset[str]:
    """Load a non-empty doc_key allowlist once per process, after checking its SHA-256."""
    return load_pinned_allowlist(
        path_str,
        expected_sha256,
        require_nonempty=True,
        allow_txt_gz=False,
        label="PT allowlist",
    )


def write_pt_allowlist(
    out_path: str | Path,
    doc_keys: list[str],
    *,
    metadata: dict | None = None,
) -> dict:
    """Write a pretraining allowlist JSON that `_load_pt_allowlist` reads; return path and SHA-256.

    Every key must be a `datapipe.doc_key(document)` (40 lowercase hex characters). Duplicates are
    dropped keeping the first occurrence, so the file is the same for the same input order.
    """
    seen: set[str] = set()
    clean_keys: list[str] = []
    for k in doc_keys:
        if not isinstance(k, str) or len(k) != 40 or any(ch not in "0123456789abcdef" for ch in k):
            raise ValueError(f"PT allowlist requires 40-hex datapipe.doc_key strings; got {k!r}")
        if k not in seen:
            seen.add(k)
            clean_keys.append(k)
    if not clean_keys:
        raise ValueError("PT allowlist doc_keys must be non-empty")
    payload: dict = {
        "schema_version": 1,
        "doc_count": len(clean_keys),
        "doc_keys": clean_keys,
    }
    if metadata:
        payload["metadata"] = dict(metadata)
    out = Path(out_path)
    digest = write_allowlist_json(out, payload)
    return {
        "path": str(out),
        "sha256": digest,
        "doc_count": len(clean_keys),
    }


def keep_finemath_checked_qwen_selected(document: str, record: dict) -> bool:
    """Keep a checked-tier FineMath page that is on the Qwen allowlist.

    The allowlist path and SHA-256 come from `CS433_FINEMATH_CHECKED_ALLOWLIST` and
    `CS433_FINEMATH_CHECKED_ALLOWLIST_SHA256`. With `CS433_FINEMATH_CHECKED_FALLBACK=1` the
    allowlist is skipped and the rule-based tier alone decides.
    """
    if os.environ.get("CS433_FINEMATH_CHECKED_FALLBACK") == "1":
        return keep_finemath_checked_clean(document, record)
    path_str = os.environ.get("CS433_FINEMATH_CHECKED_ALLOWLIST")
    sha_str = os.environ.get("CS433_FINEMATH_CHECKED_ALLOWLIST_SHA256", "")
    if not path_str or not sha_str:
        raise RuntimeError(
            "keep_finemath_checked_qwen_selected requires CS433_FINEMATH_CHECKED_ALLOWLIST and "
            "CS433_FINEMATH_CHECKED_ALLOWLIST_SHA256 (or CS433_FINEMATH_CHECKED_FALLBACK=1)"
        )
    from nanochat.datapipe import doc_key

    # The set lookup is cheap; the rule-based tier (which may tokenize the page) runs only on
    # pages that are on the allowlist.
    if doc_key(document) not in _load_pt_allowlist(path_str, sha_str):
        return False
    return keep_finemath_checked_clean(document, record)


def keep_finemath_complement_qwen_selected(document: str, record: dict) -> bool:
    """Keep a complement-tier FineMath page that is on the second Qwen allowlist.

    The allowlist path comes from `CS433_FINEMATH_COMPLEMENT_ALLOWLIST_PATH` (or
    `CS433_FINEMATH_COMPLEMENT_ALLOWLIST`), its SHA-256 from
    `CS433_FINEMATH_COMPLEMENT_ALLOWLIST_SHA256`. With `CS433_FINEMATH_COMPLEMENT_FALLBACK=1` the
    allowlist is skipped and the rule-based tier alone decides.
    """
    if os.environ.get("CS433_FINEMATH_COMPLEMENT_FALLBACK") == "1":
        return keep_finemath_complement_clean(document, record)
    path_str = os.environ.get("CS433_FINEMATH_COMPLEMENT_ALLOWLIST_PATH") or os.environ.get(
        "CS433_FINEMATH_COMPLEMENT_ALLOWLIST"
    )
    sha_str = os.environ.get("CS433_FINEMATH_COMPLEMENT_ALLOWLIST_SHA256", "")
    if not path_str or not sha_str:
        raise RuntimeError(
            "keep_finemath_complement_qwen_selected requires "
            "CS433_FINEMATH_COMPLEMENT_ALLOWLIST_PATH and "
            "CS433_FINEMATH_COMPLEMENT_ALLOWLIST_SHA256 (or CS433_FINEMATH_COMPLEMENT_FALLBACK=1)"
        )
    from nanochat.datapipe import doc_key

    if doc_key(document) not in _load_pt_allowlist(path_str, sha_str):
        return False
    return keep_finemath_complement_clean(document, record)


# -----------------------------------------------------------------------------
# Config writer used after the Qwen selection pass


def emit_qwen_pt_data_config(
    out_path: str | Path,
    *,
    finemath_checked_data_flops: int | None = None,
    finemath_qwen_passed: bool = True,
    finemath_complement_qwen_passed: bool = False,
    finemath_complement_data_flops: int | None = None,
    finemath_complement_allowlist_path: str | Path | None = None,
    notes: str = "",
    complement_notes: str = "",
) -> dict:
    """Write a pretraining data config for `scripts/prepare_data.py` and return it.

    `qwen_prepack_cli.py` calls this after the Qwen passes. For each FineMath source
    (`final_finemath_checked`, `final_finemath_complement`): if its Qwen pass is used, the source
    gets the allowlist filter and the measured Qwen cost as `data_flops` (a positive integer);
    otherwise it gets the rule-based filter with `data_flops` 0. FineWeb and CodeParrot entries
    are fixed.
    """
    if type(finemath_qwen_passed) is not bool:
        raise ValueError(f"finemath_qwen_passed must be bool (got {finemath_qwen_passed!r})")
    if type(finemath_complement_qwen_passed) is not bool:
        raise ValueError(
            "finemath_complement_qwen_passed must be bool "
            f"(got {finemath_complement_qwen_passed!r})"
        )

    if finemath_qwen_passed:
        if type(finemath_checked_data_flops) is not int or finemath_checked_data_flops <= 0:
            raise ValueError(
                "finemath_checked_data_flops must be a positive integer when "
                f"finemath_qwen_passed=True (got {finemath_checked_data_flops!r})"
            )
        checked_spec = {
            "registry": "finemath",
            "num_shards": 64,
            "filter": "scripts.data_audit.reviewed_pretrain:keep_finemath_checked_qwen_selected",
            "data_flops": finemath_checked_data_flops,
            "notes": notes
            or (
                "Lane 3 Qwen4-35B-A3B (enable_thinking=False, 3,500-char head+mid+tail excerpts) "
                "pre-packing zero-wrap build allowlist over 100% of deterministically cleaned "
                "FineMath CHECKED_ARITHMETIC"
            ),
        }
    else:
        if finemath_checked_data_flops is not None and (
            type(finemath_checked_data_flops) is not int or finemath_checked_data_flops != 0
        ):
            raise ValueError(
                "finemath_checked_data_flops must be None or integer 0 when "
                f"finemath_qwen_passed=False (got {finemath_checked_data_flops!r})"
            )
        checked_spec = {
            "registry": "finemath",
            "num_shards": 64,
            "filter": "scripts.data_audit.reviewed_pretrain:keep_finemath_checked_clean",
            "data_flops": 0,
            "notes": notes
            or (
                "Automatic fallback to deterministically cleaned FineMath CHECKED_ARITHMETIC "
                "(Lane 3 Qwen check gate did not pass)"
            ),
        }

    if finemath_complement_qwen_passed:
        if type(finemath_complement_data_flops) is not int or finemath_complement_data_flops <= 0:
            raise ValueError(
                "finemath_complement_data_flops must be a positive integer when "
                f"finemath_complement_qwen_passed=True (got {finemath_complement_data_flops!r})"
            )
        allow_note = (
            f" (allowlist_path={Path(finemath_complement_allowlist_path)})"
            if finemath_complement_allowlist_path is not None
            else ""
        )
        complement_spec = {
            "registry": "finemath",
            "num_shards": 64,
            "filter": "scripts.data_audit.reviewed_pretrain:keep_finemath_complement_qwen_selected",
            "data_flops": finemath_complement_data_flops,
            "notes": complement_notes
            or (
                "Lane 4 Qwen4-35B-A3B (enable_thinking=False, 3,500-char head+mid+tail excerpts) "
                "pre-packing stratified zero-wrap build allowlist over uniform stratified "
                "1.60M-doc draw "
                f"of deterministically cleaned FineMath COMPLEMENT{allow_note}"
            ),
        }
    else:
        if finemath_complement_data_flops is not None and (
            type(finemath_complement_data_flops) is not int or finemath_complement_data_flops != 0
        ):
            raise ValueError(
                "finemath_complement_data_flops must be None or integer 0 when "
                f"finemath_complement_qwen_passed=False (got {finemath_complement_data_flops!r})"
            )
        complement_spec = {
            "registry": "finemath",
            "num_shards": 64,
            "filter": "scripts.data_audit.reviewed_pretrain:keep_finemath_complement_clean",
            "data_flops": 0,
            "notes": complement_notes
            or (
                "Automatic fallback to deterministic 0-FLOP cleaned FineMath COMPLEMENT "
                "(Lane 4 Qwen disabled or check/telemetry gate did not pass)"
            ),
        }

    cfg = {
        "comment": (
            "Pretraining data config with deterministic 0-FLOP text/content cleanup across "
            "FineMath and CodeParrot, plus Lane 3 (FineMath CHECKED_ARITHMETIC) and optional Lane "
            "4 "
            "(FineMath COMPLEMENT) Qwen4-35B-A3B pre-packing stratified zero-wrap allowlist "
            "selection "
            "with automatic per-lane deterministic fallback. Tokenizer uses the separate 4-shard "
            "fineweb pool."
        ),
        "pretrain": {
            "fineweb_pt15": {"registry": "fineweb", "num_shards": 15, "data_flops": 0},
            "final_finemath_complement": complement_spec,
            "final_finemath_checked": checked_spec,
            "final_codeparrot_clean": {
                "registry": "codeparrot",
                "num_shards": 10,
                "filter": "scripts.data_audit.reviewed_pretrain:keep_codeparrot_clean_python",
                "data_flops": 0,
            },
        },
    }
    Path(out_path).write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return cfg


# -----------------------------------------------------------------------------
# CodeParrot filter named in the config: whole files without bloat


def _is_literal_data_expr(node: ast.AST) -> bool:
    """Return whether an expression is only literals: constants, containers, signs and `|+-<<>>`."""
    if isinstance(node, ast.Constant):
        return True
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub, ast.Invert)):
        return _is_literal_data_expr(node.operand)
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return all(_is_literal_data_expr(e) for e in node.elts)
    if isinstance(node, ast.Dict):
        return all(
            (k is None or _is_literal_data_expr(k)) and _is_literal_data_expr(v)
            for k, v in zip(node.keys, node.values, strict=True)
        )
    if isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.BitOr, ast.LShift, ast.RShift, ast.Add, ast.Sub)
    ):
        return _is_literal_data_expr(node.left) and _is_literal_data_expr(node.right)
    return False


def _codeparrot_header_bloat_reason(document: str) -> str | None:
    """Return the generator or migration reason found in a file's header, or None."""
    # Generators and migration tools write their marker in the first lines of the file.
    head = document[:3000]
    if _CODEPARROT_AUTOGEN_STRICT.search(head):
        return "autogen"
    head4k = document[:4000]
    if _CODEPARROT_TOOL_GENERATED.search(head4k):
        return "autogen_v9"
    if _CODEPARROT_DJANGO_MIGRATION.search(head):
        return "django_migration"
    if _CODEPARROT_SOUTH_MIGRATION.search(head):
        return "south_migration"
    if _CODEPARROT_ALEMBIC_MIGRATION.search(head4k):
        return "alembic_sqlalchemy_mig"
    # The plain substring tests skip the slower lookahead regex on almost every file.
    if (
        "DATE_FORMAT" in document
        and "DATETIME_FORMAT" in document
        and "SHORT_DATE_FORMAT" in document
        and _CODEPARROT_DJANGO_LOCALE.search(document)
    ):
        return "django_locale"
    return None


def _is_openerp_manifest(
    non_doc_stmts: list[ast.stmt], document: str, min_dump_bpe_tokens: int
) -> bool:
    """Return whether a short file is one dict literal with "name" and OpenERP manifest keys."""
    if not (
        len(non_doc_stmts) == 1
        and isinstance(non_doc_stmts[0], ast.Expr)
        and isinstance(non_doc_stmts[0].value, ast.Dict)
        and _is_literal_data_expr(non_doc_stmts[0].value)
    ):
        return False
    keys = {
        k.value
        for k in non_doc_stmts[0].value.keys
        if isinstance(k, ast.Constant) and isinstance(k.value, str)
    }
    return (
        "name" in keys
        and len(keys & _CODEPARROT_OPENERP_KEYS) >= 2
        and count_bpe_tokens(document) < min_dump_bpe_tokens
    )


def _is_license_only_stub(
    non_doc_stmts: list[ast.stmt], document: str, mod_doc: str, utf8_len: int
) -> bool:
    """Return whether a file is a licence header around imports and metadata names only.

    The file must have a short docstring, no statement other than imports and metadata
    assignments, and at least 70% of its bytes in comments or a licence docstring.
    """
    if not (len(mod_doc) < 400 and utf8_len >= 100 and _CODEPARROT_LICENSE_MARKER.search(document)):
        return False
    for stmt in non_doc_stmts:
        if isinstance(stmt, (ast.Import, ast.ImportFrom)):
            continue
        if isinstance(stmt, ast.Assign) and all(
            isinstance(t, ast.Name) and t.id in _CODEPARROT_STUB_ALLOWED_NAMES for t in stmt.targets
        ):
            continue
        if (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and stmt.target.id in _CODEPARROT_STUB_ALLOWED_NAMES
        ):
            continue
        return False
    comment_bytes = 0
    try:
        for tok in tokenize.generate_tokens(io.StringIO(document).readline):
            if tok.type == tokenize.COMMENT:
                comment_bytes += len(tok.string.encode("utf-8"))
    except (tokenize.TokenError, IndentationError):
        comment_bytes = 0
    lic_doc_bytes = (
        len(mod_doc.encode("utf-8")) if _CODEPARROT_LICENSE_MARKER.search(mod_doc) else 0
    )
    return (comment_bytes + lic_doc_bytes) / utf8_len >= 0.70


def _is_data_heavy_few_defs(
    tree: ast.Module, defs: list[ast.AST], document: str, mod_doc: str
) -> bool:
    """Return whether a file over 8 KB is mostly literal data tables around one or two tiny defs.

    The defs must span at most 35 lines and under 8% of the file, and top-level literal
    assignments at least half of its lines.
    """
    if not ((len(document) - len(mod_doc)) > 8192 and 1 <= len(defs) <= 2):
        return False
    total_lines = max(1, document.count("\n") + 1)
    def_lines = sum((getattr(n, "end_lineno", n.lineno) - n.lineno + 1) for n in defs)
    if not (def_lines <= 35 and (def_lines / total_lines) < 0.08):
        return False
    lit_assign_lines = sum(
        getattr(stmt, "end_lineno", stmt.lineno) - stmt.lineno + 1
        for stmt in tree.body
        if isinstance(stmt, (ast.Assign, ast.AnnAssign))
        and stmt.value is not None
        and _is_literal_data_expr(stmt.value)
    )
    return lit_assign_lines / total_lines >= 0.50


# Files above this many tokens with no def, class or control flow are data dumps; smaller ones
# are ordinary configuration or constant modules.
_MIN_DUMP_BPE_TOKENS = 1_000


def codeparrot_bloat_reason(
    document: str, *, min_dump_bpe_tokens: int = _MIN_DUMP_BPE_TOKENS
) -> str | None:
    """Return why a CodeParrot file is not code worth learning from, or None to keep it.

    Reasons:
      - 'autogen': protobuf, SWIG, Cython, ANTLR, PyQt, pybindgen and other generator output
      - 'autogen_v9': more generator headers (gRPC, h2py, Magic Modules, Alembic, OpenAPI and
        Swagger clients) and Sphinx `conf.py` templates
      - 'django_migration', 'south_migration', 'alembic_sqlalchemy_mig': schema migrations
      - 'django_locale': Django locale `formats.py` date-format tables
      - 'openerp_manifest': a small file that is one OpenERP/Odoo manifest dict
      - 'license_only_stub': a licence header around imports and metadata only (decided before
        the small-file shortcut, so short stubs are caught too)
      - 'pure_data_dump': more than `min_dump_bpe_tokens` tokens without any def, class or
        control flow, except documentation-heavy modules (a package `__init__.py` with a long
        docstring)
      - 'data_heavy_few_defs': files over 8 KB of literal data tables around one or two tiny defs
    """
    if not document:
        return None
    if header_reason := _codeparrot_header_bloat_reason(document):
        return header_reason
    if _over_compile_bound(document):
        return None

    utf8_len = len(document.encode("utf-8"))
    # Small files with a def, class or control-flow line are real code: skip parsing them. Files
    # without one are parsed, because the licence-stub and manifest rules apply to them.
    if utf8_len <= min_dump_bpe_tokens and _CODEPARROT_HAS_DEF_OR_CF_LINE.search(document):
        return None

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            tree = ast.parse(document, filename="<original>")
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            return None

    mod_doc = ast.get_docstring(tree) or ""
    # A package `__init__.py` that documents its API in a long docstring is documentation, not a
    # data dump, even without any def.
    is_doc_heavy = (len(mod_doc) >= 1200) or (len(mod_doc) >= 0.30 * len(document))
    defs = [
        n
        for n in ast.walk(tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
    ]
    has_cf = any(isinstance(n, _CODEPARROT_CONTROL_FLOW) for n in ast.walk(tree))
    if not defs and not has_cf:
        non_doc_stmts = [
            stmt
            for stmt in tree.body
            if not (
                isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Constant)
                and isinstance(stmt.value.value, str)
            )
        ]
        if _is_openerp_manifest(non_doc_stmts, document, min_dump_bpe_tokens):
            return "openerp_manifest"
        if _is_license_only_stub(non_doc_stmts, document, mod_doc, utf8_len):
            return "license_only_stub"
        # Byte-level BPE gives at most one token per UTF-8 byte, so a file with at most
        # `min_dump_bpe_tokens` bytes cannot have more tokens and is not tokenized.
        if utf8_len <= min_dump_bpe_tokens or is_doc_heavy:
            return None
        return "pure_data_dump" if count_bpe_tokens(document) > min_dump_bpe_tokens else None

    if utf8_len <= min_dump_bpe_tokens:
        return None
    if _is_data_heavy_few_defs(tree, defs, document, mod_doc):
        return "data_heavy_few_defs"
    return None


def keep_codeparrot_clean_python(document: str, record: dict) -> bool:
    """Keep a whole CodeParrot file that compiles (or is too large to compile) and is not bloat."""
    if not keep_codeparrot_whole_python(document, record):
        return False
    return codeparrot_bloat_reason(document) is None
