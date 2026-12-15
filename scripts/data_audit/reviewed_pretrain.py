"""Read-only predicates for the reviewed FineMath and CodeParrot originals."""

import ast
import gzip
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
from hashlib import sha256
from itertools import islice
from pathlib import Path

from scripts.data_audit import pretrain_filters as provenance
from scripts.data_audit.finemath_cumulative_rate import (
    has_cumulative_rate_removal_proof,
)

_PHYSICAL_LINE = re.compile(r'[^\r\n]*(?:\r\n|\r|\n)|[^\r\n]+$')
_HTML_DOCUMENT = re.compile(r'\A\s*(?:<!doctype\s+html\s*>\s*)?<html(?:\s[^>]*)?>[\s\S]*</html\s*>\s*\Z', re.IGNORECASE)
_WORD = re.compile(r"\b[^\W\d_]+(?:['’][^\W\d_]+)?\b")
_EXPLANATION = re.compile(
    r'\b(?:because|therefore|hence|thus|since|so that|giving|gives|equals|answer|obtain|yields?|calculate'
    r'|divid\w*|multipli\w*|subtract\w*|add\w*|substitut\w*|simplif\w*|step|result|solve|solution|derive'
    r'|proof|evaluat\w*)\b', re.IGNORECASE,
)
_FRACTION = re.compile(r'\\(?:[dt]?frac)\s*\{([+-]?[0-9.]{1,12})\}\s*\{([+-]?[0-9.]{1,12})\}')
_EQUATION = re.compile(
    r'(?<![\w.])(?:\(\s*|[+-]\s*)*(?:\d{1,12}(?:\.\d{1,9})?|\.\d{1,9})'
    r'(?:[0-9.()+*/^= \t-]{0,115})(?![\w.])',
)
_TOKEN = re.compile(r'[0-9]+(?:\.[0-9]+)?|\.[0-9]+|\*\*|[()+*/^=-]')
_RIGHT_BOUNDARY = re.compile(r'\s*[%\\{\[≤≥<>=^*/+-]|[a-zA-Z]')
_LEFT_OPERATOR = '=<>%^*/+-'
_APPROXIMATE = re.compile(r'≈|≃|~|\b(?:approximately|about|rounded?|rounding|decimal places?)\b', re.IGNORECASE)
_MATH_TRANSLATE = str.maketrans({'−': '-', '×': '*', '÷': '/', '·': '*', '⋅': '*'})
_PRECEDENCE = {'+': 1, '-': 1, '*': 2, '/': 2, '^': 3, '**': 3}


class FineMathTier(Enum):
    INELIGIBLE = auto()
    CHECKED_ARITHMETIC = auto()
    COMPLEMENT = auto()


def _equation_agrees(candidate: str) -> bool:
    """Interpret the bounded numeric grammar, not Python or arbitrary TeX."""
    tokens = _TOKEN.findall(candidate)
    if not 3 <= len(tokens) <= 35 or ''.join(tokens) != ''.join(candidate.split()):
        raise ValueError
    index = 0
    has_arithmetic = False

    def expression(level=0, minimum=0):
        nonlocal index, has_arithmetic
        if level > 8 or index == len(tokens):
            raise ValueError
        token = tokens[index]
        index += 1
        if token == '(':
            value = expression(level + 1)
            if index == len(tokens) or tokens[index] != ')':
                raise ValueError
            index += 1
        elif token in ('+', '-'):
            value = expression(level + 1, 3)
            if token == '-':
                value = -value
        else:
            value = Fraction(token)
        while index < len(tokens) and (precedence := _PRECEDENCE.get(tokens[index], -1)) >= minimum:
            operator = tokens[index]
            index += 1
            has_arithmetic = True
            right = expression(level + 1, precedence if precedence == 3 else precedence + 1)
            if operator == '+':
                value += right
            elif operator == '-':
                value -= right
            elif operator == '*':
                value *= right
            elif operator == '/':
                value /= right
            elif right.denominator == 1 and 0 <= right <= 8:
                value **= int(right)
            else:
                raise ValueError
            if max(value.numerator.bit_length(), value.denominator.bit_length()) > 96:
                raise ValueError
        return value

    first = expression()
    if index == len(tokens) or tokens[index] != '=':
        raise ValueError
    agrees = True
    while index < len(tokens) and tokens[index] == '=':
        index += 1
        if expression() != first:
            agrees = False
    if index != len(tokens) or not has_arithmetic:
        raise ValueError
    return agrees


def _has_explanation(line: str) -> bool:
    return _EXPLANATION.search(line) is not None and next(islice(_WORD.finditer(line), 4, None), None) is not None


def _has_checked_arithmetic(document: str) -> bool:
    if '=' not in document:
        return False
    lines = [match[0] for match in _PHYSICAL_LINE.finditer(document)]
    explained = False
    for i, line in enumerate(lines):
        if '=' not in line:
            continue
        normalized = _FRACTION.sub(r'(\1/\2)', line.translate(_MATH_TRANSLATE))
        for match in _EQUATION.finditer(normalized):
            candidate = match[0].rstrip(' .\t')
            if '=' not in candidate or _RIGHT_BOUNDARY.match(normalized, match.start() + len(candidate)):
                continue
            # A symbolic prefix or unfinished suffix can make a substring look exact.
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
                    explained = any(_has_explanation(lines[j])
                                    for j in range(max(0, i - 2), min(len(lines), i + 3)))
            elif normalized.strip().strip('$').strip().rstrip('.') == candidate and not (
                _APPROXIMATE.search(line) or (i and _APPROXIMATE.search(lines[i - 1][-100:]))
            ):
                return False
    return explained


def keep_finemath_eligible(document: str, record: dict) -> bool:
    """Guarded broad fallback; the two FineMath tiers partition this pool."""
    return (bool(document) and not document.isspace() and '\x00' not in document
            and _HTML_DOCUMENT.fullmatch(document) is None
            and not has_cumulative_rate_removal_proof(document)
            and provenance.keep_finemath_provenance_v4(document, record))


def classify_finemath(document: str, record: dict) -> FineMathTier:
    """Assign an eligible original to exactly one tier without rewriting it."""
    if not keep_finemath_eligible(document, record):
        return FineMathTier.INELIGIBLE
    return FineMathTier.CHECKED_ARITHMETIC if _has_checked_arithmetic(document) else FineMathTier.COMPLEMENT


def keep_finemath_checked_arithmetic(document: str, record: dict) -> bool:
    return classify_finemath(document, record) is FineMathTier.CHECKED_ARITHMETIC


def keep_finemath_complement(document: str, record: dict) -> bool:
    return classify_finemath(document, record) is FineMathTier.COMPLEMENT


# Reuse the existing request and linkage proofs but omit the numbered-header
# shortcut from the focused recipe: a source name and number are not a task.
def _euler_comment_reproduction(document: str, linked: bool) -> bool:
    comments = []
    for line in document[:provenance._EULER_HEADER_LIMIT].splitlines():
        line = line.strip()
        if line:
            if not line.startswith('#'):
                break
            comments.append(line[1:].strip())
    if not comments:
        return False
    text = ' '.join(comments)
    if linked:
        for i, line in enumerate(comments):
            if provenance._EULER_TASK_URL.fullmatch(line):
                if (len(provenance._EULER_TASK_URL.findall(text)) == 1
                        and provenance._euler_has_request(' '.join(comments[i + 1:]), after_statement=True)):
                    return True
                break
    attributed = (any(provenance._EULER_TASK_HEADING.match(line) for line in comments)
                  or provenance._EULER_SOLVES.match(text) is not None)
    return attributed and provenance._euler_has_request(text)


def _euler_docstring_reproduction(document: str, linked: bool) -> bool:
    doc = provenance._opening_string(document).strip()
    if provenance._EULER_SOLVES.match(doc) and provenance._euler_has_request(' '.join(doc.split())):
        return True
    lines = doc.splitlines()
    if linked:
        if (link := provenance._EULER_TASK_URL.search('\n'.join(lines[:5]))) and (
            len(provenance._EULER_TASK_URL.findall(doc)) == 1 and provenance._euler_has_request(doc[link.end():])
        ):
            return True
        statement, _, attribution = doc.rpartition('\n')
        if (provenance._EULER_TASK_URL.fullmatch(attribution.strip())
                and provenance._EULER_TASK_URL.search(statement) is None
                and provenance._euler_has_request(statement, after_statement=True)):
            return True
    for i, line in enumerate(lines[:5]):
        if not (heading := provenance._EULER_TASK_HEADING.match(line.strip())):
            continue
        attribution = heading[0].lower()
        if attribution.startswith('solution') and not re.search(r'\d', attribution):
            for numbered in lines[i + 1:i + 8]:
                numbered = numbered.strip()
                if match := provenance._EULER_NUMBERED_TASK.match(numbered):
                    return provenance._euler_has_request(numbered[match.end():])
        elif provenance._euler_has_request('\n'.join(lines[i + 1:])):
            return True
    return False


def _reproduces_euler_task(document: str) -> bool:
    if (document.find(provenance._EULER_003_INPUT, 0, provenance._EULER_STATEMENT_LIMIT) != -1
            and provenance._EULER_003_QUESTION.search(document, 0, provenance._EULER_STATEMENT_LIMIT)):
        return True
    header = document[:provenance._EULER_HEADER_LIMIT].lower()
    linked = '://' in header and provenance._EULER_TASK_URL.search(header) is not None
    if not linked and not any(label in header for label in ('project euler', 'project_euler', 'project-euler')):
        return False
    return (
        _euler_comment_reproduction(document, linked)
        or _euler_docstring_reproduction(document, linked)
        or (
            linked
            and (
                provenance._linked_euler_bundle(document)
                or ('__problem_description__' in header and provenance._euler_description_task(document))
            )
        )
    )


class CodeParrotStatus(Enum):
    INELIGIBLE = auto()
    INVALID_PYTHON = auto()
    COMPILES = auto()
    RESOURCE_ABSTENTION = auto()


def _over_compile_bound(document: str) -> bool:
    if len(document) > 4_000_000:
        return True
    endings = document.count('\n')
    if '\r' in document:
        endings += document.count('\r') - document.count('\r\n')
    return endings + (document[-1] not in '\r\n') > 150_000


def classify_codeparrot(document: str, record: dict) -> CodeParrotStatus:
    """Check the whole unchanged original on Python 3.10; never run its code."""
    if sys.version_info[:2] != (3, 10):
        raise RuntimeError('The reviewed CodeParrot selector requires Python 3.10')
    if not document or document.isspace() or not provenance.keep_codeparrot_source_v2(document, record):
        return CodeParrotStatus.INELIGIBLE
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if _reproduces_euler_task(document):
            return CodeParrotStatus.INELIGIBLE
        if _over_compile_bound(document):
            return CodeParrotStatus.RESOURCE_ABSTENTION
        try:
            tree = ast.parse(document, filename='<original>')
            compile(tree, '<original>', 'exec', dont_inherit=True)
        except (SyntaxError, ValueError):
            return CodeParrotStatus.INVALID_PYTHON
        except (RecursionError, OverflowError, MemoryError):
            return CodeParrotStatus.RESOURCE_ABSTENTION
    return CodeParrotStatus.COMPILES


def keep_codeparrot_whole_python(document: str, record: dict) -> bool:
    """Keep guarded whole files and audited resource abstentions, without compile credit for the latter."""
    return classify_codeparrot(document, record) in (CodeParrotStatus.COMPILES, CodeParrotStatus.RESOURCE_ABSTENTION)


# ---------------------------------------------------------------------------
# Deterministic v2 pretraining cleanup predicates (0 FLOPs, pure text/content)
# Compatible with fixed scripts/prepare_data.py (`columns=["text"]` for FineMath,
# `columns=["content"]` for CodeParrot).
# ---------------------------------------------------------------------------

_OEIS_PAGE_BOILERPLATE = re.compile(
    r'(?i)(?:'
    r'(?:this\s+site|the\s+oeis\s+foundation|the\s+oeis)\s+is\s+supported\s+by\s+(?:the\s+many\s+generous\s+)?donations'
    r'|greetings\s+from\s+the\s+on-line\s+encyclopedia\s+of\s+integer\s+sequences'
    r'|please\s+make\s+a\s+donation\s+to\s+keep\s+the\s+oeis\s+running'
    r')'
)
_SEO_CONVERTER_HEADING = re.compile(
    r'(?i)(?:'
    r'how\s+many\s+(?:pounds|kilograms|lbs|kg|ounces|grams|miles|kilometers|feet|inches|meters|cm|liters|gallons|cups|tablespoons|celsius|fahrenheit)\s+(?:are\s+)?in\s+\d'
    r'|convert\s+\d[\d.,]*\s*(?:kg|lbs?|pounds?|kilograms?|oz|grams?|miles?|km|feet|ft|inches|cm|mm|m|liters?|gallons?)\s+to\s+'
    r'|(?:#\s*)?\d[\d.,]*\s*(?:kg|kilograms?|lbs?|pounds?|cm|centimeters?|inches?|feet|ft|miles?|km)\s+(?:to|equals?)\s+(?:\d[\d.,]*\s*)?(?:lbs?|pounds?|kg|kilograms?|inches?|cm|meters?|feet|km|miles?)'
    r')'
)
_SEO_CONVERTER_BODY = re.compile(
    r'(?i)(?:'
    r'conversion\s+(?:table|chart|calculator|factor|formula)'
    r'|howkgtolbs|unitconverters|metric-conversions|rapidtables|calculatorsoup'
    r'|kilograms?\s+to\s+pounds?|pounds?\s+to\s+kilograms?'
    r'|centimeters?\s+to\s+inches|inches\s+to\s+centimeters?'
    r'|size\s+converter|bakery\s+conversion\s+chart'
    r')'
)
_SEO_EDUCATIONAL_EXEMPT = re.compile(
    r'(?i)(?:'
    r'\binstructor:\s|\blearning\s+objectives\b|\buniversity\s+physics\b|\bopenstax\b'
    r'|\bhow-to\s*&\s*tutorial\b|\btheorem\b|\bproof\b'
    r')'
)
_OCR_SPACED_RUN = re.compile(r'(?:^|\s)(?:[a-z]\s){5,8}[a-z](?=\s|$)')

# Precision-audited 0-FLOP text-only FineMath spam signatures (zero FP on textbooks, applied to both
# CHECKED_ARITHMETIC and COMPLEMENT before Qwen Lane 3).
_FINEMATH_SPUN_SEO_SCRAPE = re.compile(
    r'(?i)(?:'
    r'\byou\s+are\s+watching\s*:'
    r'|\bkeyword\s+after\s+analyzing\s+the\s+system\s+lists\s+the\s+list\s+of\s+keywords\b'
    r')'
)
_FINEMATH_SEO_CALCULATOR_SPAM = re.compile(
    r'(?i)(?:'
    r'\buse\s+the\s+calculator\s+below\b'
    r'|\bhas\s+created\s+this\s+calculator\s+and\b'
    r'|\bthis\s+free\s+online\s+calculator\s+will\b'
    r'|\benter\s+the\s+values?\s+(?:in\s+the\s+boxes?\s+)?below\s+and\s+click\s+calculate\b'
    r')'
)
_FINEMATH_CALLER_ID_OR_NUMBER_FARM = re.compile(
    r'(?i)(?:'
    r'\b8822\.in\b'
    r'|information\s+about\s+the\s+\d{6,}\s+number\.'
    r'|\breverse\s+phone\s+lookup\b'
    r'|\bcaller\s+id\s+lookup\b'
    r'|\bnumbersaplenty\.com\b'
    r'|search\s+a\s+number\s*[\r\n]+\s*\d+\s+(?:=|is\s+a\s+prime\s+number)[\s\S]{0,120}\bBaseRepresentation\b'
    r')'
)
_FINEMATH_TUTOR_OR_MARKETPLACE_AD = re.compile(
    r'(?i)(?:'
    r'\bwyzant\s+tutoring\s+tutor\s+tutor\s+united\s+states\b'
    r'|\bhourly\s+fee\s*\\?\$\d'
    r'|\bbackground\s+check\s+passed\s+as\s+of\b'
    r'|\bfind\s+(?:a|an)\s+(?:online\s+)?(?:math\s+)?tutor\s+(?:near\s+you|today|now)\b'
    r'|\bbook\s+a\s+(?:1-on-1|private)\s+tutor\b'
    r'|\boutschool\b[\s\S]{0,250}(?:class|teacher|enroll|ages?\s+\d)'
    r'|\benroll\s+in\s+this\s+(?:live\s+)?online\s+class\b'
    r'|\bsee\s+available\s+sections?\s+for\s+ages?\s+\d'
    r'|\bteachers\s+pay\s+teachers\s+is\s+an\s+online\s+marketplace\b'
    r'|\btpt\s+digital\s+activity\b'
    r'|\bproduct\s+rating[\s\S]{0,300}pdf\s*\(acrobat\)\s*document\s*file[\s\S]{0,4000}(?:report\s+this\s+resource|more\s+products\s+from)'
    r'|\bwaiting\s+for\s+answer\s+this\s+question\s+has\s+not\s+been\s+answered\s+yet\b'
    r'|\bthis\s+preview\s+shows\s+pages?\s+\d+[\d–-]*\.\s*sign\s+up\s+to\s+view\s+the\s+full\s+content\.'
    r')'
)
_FINEMATH_PHP_SERVER_DUMP = re.compile(
    r'(?i)(?:'
    r'PHP\s+(?:Warning|Notice|Fatal\s+error|Parse\s+error|Deprecated)\s*:'
    r'|Fatal\s+error\s*:\s*Uncaught\b'
    r'|Warning\s*:\s*(?:include|require|mysqli?|file_get_contents)\([^)]*\.php\s+on\s+line\s+\d+'
    r')'
)
_FINEMATH_ECOMMERCE_PRODUCT = re.compile(
    r'(?i)(?:'
    r'\bthis\s+item\s+(?:has\s+been|is)\s+discontinued\b'
    r'|\bonly\s+while\s+supplies\s+last\.\s*no\s+backorders\b'
    r'|\badd\s+to\s+(?:cart|wishlist|shopping\s+bag)\b[\s\S]{0,500}(?:\$\d|\bsku\b|\bout\s+of\s+stock\b|\bshipping\b)'
    r')'
)
_FINEMATH_GAMBLING_OR_ESSAY_MILL = re.compile(
    r'(?i)(?:'
    r'\bfree\s+spins\s+no\s+deposit\b'
    r'|\bonline\s+casino\s+bonus\b'
    r'|\bsports\s+betting\s+odds\b'
    r'|\bparlay\s+calculator\b'
    r'|\bcalculate\s+your\s+\d+\s+team\s+parlay\s+bets\b'
    r'|\bblackjack\s+casino\b'
    r'|\bcasinoonlinewithbonus\b'
    r'|\border\s+(?:a\s+)?custom\s+(?:essay|paper|assignment)\b'
    r'|\border\s+now\s+for\s+customized\s+and\s+original\s+essay\b'
    r'|\bget\s+your\s+custom\s+essay\s+on\b'
    r'|\bzero-plagiarism\s+guarantee\b[\s\S]{0,1200}\bfree-revision\s+policy\b'
    r'|\bfree-revision\s+policy\b[\s\S]{0,400}\bwe\s+will\s+work\s+on\s+your\s+paper\b'
    r'|\bfair-cooperation\s+guarantee\b[\s\S]{0,400}\bby\s+sending\s+us\s+your\s+money\b'
    r'|\bcustom\s+essay\s+writing\s+service\b'
    r'|\bbuy\s+(?:an?\s+)?(?:essay|term\s+paper|dissertation)\b'
    r'|\bplagiarism-free\s+essay\b'
    r'|\bhire\s+(?:a\s+)?(?:essay\s+)?writer\s+to\s+(?:write|do)\s+your\s+(?:essay|homework|paper)\b'
    r'|\bphdessay\b'
    r')'
)

# Additional 0-FLOP text-only FineMath cleanup signatures (applied to both
# CHECKED_ARITHMETIC and COMPLEMENT; preserves docplayer.net & ru.scribd.com English math PDFs,
# all 50/50 V6_AUDITED_FINEMATH_POSITIVES, and all genuine .edu/textbook pages).
_FINEMATH_METANUMBERS_FARM = re.compile(
    r'(?i)(?:'
    r'\bis\s+an?\s+(?:even|odd)\s+[a-z-]+-digits?\s+(?:composite|prime)\s+number\s+following\s+\d+\s+and\s+preceding\s+\d+\.'
    r'|\bmetanumbers\.com\b'
    r')'
)
_FINEMATH_JISKHA_SIMILAR_HEAD = re.compile(r'(?i)(?:^|\n)(?:#{1,4}\s*)?Similar\s+Questions\s*(?:\n|$)')
_FINEMATH_JISKHA_MORE_SIMILAR = re.compile(r'(?i)\bMore\s+Similar\s+Questions\b')
_FINEMATH_FAKE_AUTHOR_SEO = re.compile(
    r'(?i)\bAuthor\s+information\b[\s\S]{0,400}\bBirthday\s*:\s*\d{4}-\d{2}-\d{2}\b[\s\S]{0,400}\bHobby\s*:'
)
_FINEMATH_CLOUDFLARE_CAPTCHA = re.compile(
    r'(?i)(?:'
    r'\bchecking\s+if\s+the\s+site\s+connection\s+is\s+secure\b'
    r'|\bcloudflare\s+ray\s+id\s*:'
    r'|\bverify\s+you\s+are\s+human\s+by\s+completing\b'
    r'|\battention\s+required!\s*\|\s*cloudflare\b'
    r'|\benable\s+javascript\s+and\s+cookies\s+to\s+continue\b'
    r')'
)
_FINEMATH_PAYWALL_PREVIEW = re.compile(
    r'(?i)(?:'
    r'\bstart\s+your\s+\d+-hour\s+free\s+trial\s+to\s+unlock\s+this\s+(?:answer|solution|study\s+guide)\b'
    r'|\bunlock\s+this\s+(?:answer|solution)\b[\s\S]{0,200}\b(?:free\s+trial|sign\s+up|subscribe|enotes|chegg|bartleby|numerade)\b'
    r'|\bthis\s+preview\s+shows\s+page\s+\d+\s*[-–]\s*\d+\s+out\s+of\s+\d+\s+pages\.'
    r'|\bsign\s+up\s+to\s+view\s+the\s+full\s+(?:document|answer|solution)\b'
    r')'
)
_FINEMATH_CHATGPT_PROMPT_LEAK = re.compile(
    r'(?i)(?:'
    r'\bas\s+an\s+ai\s+language\s+model\s*,'
    r'|\bi\s+apologize,\s+but\s+as\s+an\s+ai\b'
    r'|\bregenerate\s+response\b[\s\S]{0,200}\bchatgpt\b'
    r'|\bchatgpt\s+can\s+make\s+mistakes\.\s*consider\s+checking\b'
    r')'
)
_FINEMATH_LOREM_IPSUM = re.compile(r'(?i)\blorem\s+ipsum\s+dolor\s+sit\s+amet\b')
_FINEMATH_SERP_WEB_PREFIX = re.compile(
    r'(?:^|\n|\.\s+)Web\s+(?!site\b|sites\b|page\b|pages\b|server\b|servers\b|browser\b|browsers\b|app\b|apps\b|application\b|link\b|address\b|search\b)[a-z]'
)
_FINEMATH_SEARCH_FILTER_DIR = re.compile(
    r'(?i)(?:'
    r'\b\d+\s+questions\s+match\s+"[^"]+"\.\s*refine\s+your\s+search\b'
    r'|\bshowing\s+\d+\s*[-–]\s*\d+\s+of\s+[\d,]+\s+results\b[\s\S]{0,400}\b(?:refine\s+your\s+search|sort\s+by\s*:|filter\s+by\s*:)\b'
    r')'
)
_FINEMATH_ALGEBRA_PAGINATION = re.compile(
    r'(?i)(?:\b\d+\.\.\d+,\s*){8,}'
    r'|\bclick\s+here\s+to\s+see\s+answer\s+by\s+\w+\(\d+\)[\s\S]{0,2000}\bclick\s+here\s+to\s+see\s+answer\s+by\s+\w+\(\d+\)'
)
_FINEMATH_SCRAPER_NUMERIC_TAGS = re.compile(
    r'(?i)(?:^|\n)(?:tags?|labels?|keywords?)\s*:\s*(?:\d{2,6}\s*,\s*){6,}\d{2,6}'
)
_FINEMATH_BIOPROFE_STRIPPED = re.compile(
    r'(?i)(?:\bbioprofe\.com\b|\bbioprofe\b[\s\S]{0,1500}\b(?:exercise|problem|solution|statement)\b)'
)
_FINEMATH_LATIN_WORD_RE = re.compile(r'[a-zA-Z\u00C0-\u024F]{2,}')
_FINEMATH_ENGLISH_STOPWORDS = frozenset({
    'the', 'and', 'that', 'this', 'with', 'from', 'for', 'are', 'was', 'were', 'have', 'has',
    'not', 'you', 'which', 'their', 'there', 'been', 'when', 'what', 'will', 'can', 'into',
    'more', 'other', 'than', 'then', 'them', 'these', 'some', 'would', 'could', 'should',
    'about', 'because', 'where', 'each', 'find', 'solve', 'given', 'number', 'equation',
    'function', 'solution', 'example', 'here', 'let', 'since', 'therefore', 'thus', 'show',
})
# Strictly non-English, non-math, non-LaTeX stopwords per Latin-script language (excludes English/math
# collisions like 'per', 'die', 'sin', 'del', 'der', 'van', 'son', 'para', 'plus', 'sur', 'con', 'den').
_FINEMATH_NON_ENGLISH_LATIN_STOPS: tuple[frozenset[str], ...] = (
    frozenset({'los', 'las', 'una', 'unas', 'unos', 'como', 'pero', 'más', 'sobre', 'entre', 'también', 'tambien', 'porque', 'donde', 'cuando', 'está', 'están', 'puede', 'pueden', 'cual', 'esto', 'desde', 'todos', 'todo', 'cada', 'tiene', 'tienen', 'según', 'mediante', 'ecuación', 'solución', 'función', 'ejemplo', 'ejercicios', 'entonces', 'hacer', 'hace', 'muy', 'aquí', 'cualquier', 'siguiente', 'siguientes'}),
    frozenset({'les', 'une', 'dans', 'pour', 'avec', 'sont', 'mais', 'nous', 'vous', 'cette', 'tout', 'tous', 'comme', 'donc', 'alors', 'ainsi', 'entre', 'être', 'avoir', 'peut', 'aussi', 'chaque', 'soit', 'fonction', 'équation', 'exemple', 'exercice', 'nombre', 'nombres', 'théorème', 'elle', 'elles', 'leur', 'leurs', 'très', 'où', 'suivant'}),
    frozenset({'das', 'und', 'dem', 'eine', 'einer', 'einem', 'einen', 'nicht', 'mit', 'sich', 'auf', 'für', 'ist', 'sind', 'wird', 'werden', 'kann', 'können', 'auch', 'nach', 'oder', 'aber', 'wenn', 'weil', 'dass', 'durch', 'über', 'zwischen', 'beispiel', 'aufgabe', 'lösung', 'gleichung', 'funktion', 'dieser', 'diese', 'dieses', 'sehr', 'noch', 'nur', 'schon', 'hier'}),
    frozenset({'uma', 'umas', 'com', 'não', 'mais', 'como', 'mas', 'pelo', 'pela', 'pelos', 'pelas', 'dos', 'das', 'nos', 'nas', 'isso', 'esta', 'este', 'são', 'pode', 'podem', 'também', 'entre', 'sobre', 'quando', 'onde', 'porque', 'exemplo', 'exercício', 'equação', 'função', 'número', 'então', 'muito', 'todos', 'cada', 'qual', 'seja', 'assim', 'seguinte'}),
    frozenset({'gli', 'una', 'della', 'delle', 'degli', 'nel', 'nella', 'nelle', 'che', 'sono', 'come', 'anche', 'questo', 'questa', 'questi', 'queste', 'quindi', 'allora', 'essere', 'può', 'tra', 'esempio', 'esercizio', 'equazione', 'funzione', 'numero', 'numeri', 'soluzione', 'molto', 'tutti', 'ogni', 'quale', 'dopo', 'prima', 'dove', 'perché', 'perche'}),
    frozenset({'het', 'een', 'dat', 'met', 'voor', 'niet', 'zijn', 'ook', 'maar', 'naar', 'bij', 'uit', 'deze', 'door', 'worden', 'wordt', 'kan', 'kunnen', 'waar', 'wanneer', 'voorbeeld', 'vergelijking', 'functie', 'oplossing', 'heeft', 'hebben', 'dezelfde', 'elke', 'omdat', 'alleen', 'tussen', 'onder', 'boven'}),
    frozenset({'jest', 'nie', 'się', 'jak', 'oraz', 'przez', 'dla', 'który', 'która', 'które', 'można', 'tylko', 'także', 'więc', 'przykład', 'zadanie', 'równanie', 'funkcja', 'liczba', 'liczby', 'będzie', 'może', 'tutaj', 'wtedy', 'jeśli', 'ponieważ', 'każdy', 'wszystkie', 'między'}),
    frozenset({'bir', 'veya', 'için', 'olan', 'olarak', 'daha', 'çok', 'gibi', 'kadar', 'sonra', 'önce', 'ancak', 'fakat', 'çünkü', 'örnek', 'soru', 'çözüm', 'denklem', 'fonksiyon', 'sayı', 'sayılar', 'olur', 'edilir', 'göre', 'ile', 'ise', 'değil', 'büyük', 'küçük'}),
    frozenset({'yang', 'dan', 'dari', 'untuk', 'dengan', 'pada', 'adalah', 'tidak', 'dalam', 'ini', 'itu', 'atau', 'juga', 'dapat', 'akan', 'oleh', 'karena', 'sebagai', 'jika', 'maka', 'contoh', 'soal', 'pembahasan', 'persamaan', 'fungsi', 'bilangan', 'tersebut', 'yaitu', 'lebih', 'sangat'}),
)

_CODEPARROT_AUTOGEN_STRICT = re.compile(
    r'(?im)^(?:'
    r'#\s*(?:generated\s+by\s+(?:the\s+protocol\s+buffer\s+compiler|django|swig|cython|antlr|yacc|bison|ply|pyqt|pyside|uic|rpcgen|thrift|grpc|asn1ate|flatc|pybindgen)'
    r'|created\s+by:\s*(?:pyqt|pyside|qt)\b'
    r'|this\s+file\s+(?:is|was)\s+auto-?generated\b'
    r'|automatically\s+generated\s+by\b'
    r'|auto-?generated\s+by\b'
    r'|do\s+not\s+edit[!.]?\s*(?:this\s+file|generated|auto))'
    r'|#\s*source:\s*\S+\.proto\b'
    r'|from\s+pybindgen\s+import\s+Module\b'
    r'|class\s+ErrorHandler\s*\(\s*pybindgen\.settings\.ErrorHandler\s*\)'
    r')'
)
_CODEPARROT_DJANGO_MIGRATION = re.compile(r'\bclass\s+Migration\s*\(\s*migrations\.Migration\s*\)')
_CODEPARROT_SOUTH_MIGRATION = re.compile(
    r'(?:from\s+south\.v2\s+import\s+(?:SchemaMigration|DataMigration)\b'
    r'|\bclass\s+Migration\s*\(\s*(?:SchemaMigration|DataMigration)\s*\))'
)
_CODEPARROT_AUTOGEN_V9 = re.compile(
    r'(?im)(?:'
    r'^#\s*(?:generated\s+by\s+(?:the\s+grpc\s+python\s+protocol\s+compiler|h2py|magic\s+modules|pyqt|pyside|alembic|sphinx)\b'
    r'|automatically\s+generated\s+(?:by|from)\b'
    r'|auto-?generated\s+(?:by|from)\b'
    r'|.*?\bdocumentation\s+build\s+configuration\s+file,\s+created\s+by\s+sphinx-quickstart\b'
    r'|configuration\s+file\s+for\s+the\s+sphinx\s+documentation\s+builder\b'
    r'|this\s+file\s+is\s+execfile\(\)d\s+with\s+the\s+current\s+directory\s+set\s+to\s+its\s+containing\s+dir\.)'
    r'|^\s*(?:"""|\'\'\')[^\n]*(?:open\s*api\s+generator|swagger\s+codegen|generated\s+by\s+(?:openapi|swagger)|do\s+not\s+edit\s+the\s+class\s+manually)'
    r'|\bgenerated\s+by:\s*https?://(?:openapi-generator|swagger\.io|github\.com/swagger-api)\b'
    r'|\bdo\s+not\s+edit\s+the\s+class\s+manually\b'
    r'|\bthis\s+file\s+was\s+generated\s+by\s+the\s+alembic\b'
    r')'
)
_CODEPARROT_ALEMBIC_MIGRATION = re.compile(
    r'(?:from\s+alembic\s+import\s+op\b[\s\S]{0,2000}\bdef\s+upgrade\s*\('
    r'|\brevision\s*=\s*[\'"][0-9a-f]{6,}[\'"][\s\S]{0,400}\bdown_revision\s*='
    r'|\bdef\s+upgrade\s*\(\s*migrate_engine\s*\)\s*:)'
)
_CODEPARROT_DJANGO_LOCALE = re.compile(
    r'(?s)(?=.*\bDATE_FORMAT\s*=)(?=.*\bDATETIME_FORMAT\s*=)(?=.*\bSHORT_DATE_FORMAT\s*=)'
)
_CODEPARROT_LICENSE_MARKER = re.compile(
    r'(?i)(?:copyright|\blicense\b|\blicenced\b|\bapache\b|\bmit\s+license\b|\bgnu\s+(?:general|lesser)\b'
    r'|\bbsd\b|\ball\s+rights\s+reserved\b|\bpermission\s+is\s+hereby\s+granted\b|\bredistribution\s+and\s+use\b)'
)
_CODEPARROT_OPENERP_KEYS = frozenset({
    'version', 'depends', 'data', 'author', 'category', 'installable',
    'application', 'auto_install', 'update_xml', 'init_xml', 'demo', 'demo_xml',
})
_CODEPARROT_STUB_ALLOWED_NAMES = frozenset({
    '__all__', '__version__', '__author__', '__license__', '__copyright__', '__email__', '__title__', '__doc__',
})
_CODEPARROT_HAS_DEF_OR_CF_LINE = re.compile(r'(?m)^\s*(?:def|async\s+def|class|for|while|if|try|with)\b')
_CODEPARROT_CONTROL_FLOW = (ast.For, ast.AsyncFor, ast.While, ast.If, ast.Try, ast.With, ast.AsyncWith)

_CACHED_BPE_TOKENIZER = None


def _get_bpe_token_count(text: str) -> int:
    global _CACHED_BPE_TOKENIZER
    if _CACHED_BPE_TOKENIZER is None:
        from nanochat.tokenizer import get_tokenizer
        _CACHED_BPE_TOKENIZER = get_tokenizer()
    return len(_CACHED_BPE_TOKENIZER.encode(text))


def is_finemath_seo_or_oeis_junk(document: str) -> bool:
    """Text-only detector for OEIS boilerplate pages and templated SEO unit-converter spam.

    Restricts SEO converter headings to the opening title region (first 400 chars) and exempts
    genuine textbook/tutorial lessons (OpenStax, Study.com instructor tutorials, Theorem/Proof).
    """
    if not document:
        return False
    head = document[:4000]
    if _OEIS_PAGE_BOILERPLATE.search(head):
        return True
    if _SEO_EDUCATIONAL_EXEMPT.search(document[:1200]):
        return False
    return bool(_SEO_CONVERTER_HEADING.search(document[:400]) and _SEO_CONVERTER_BODY.search(document[:5000]))


def is_finemath_megapage(
    document: str,
    *,
    max_bpe_tokens: int = 65_536,
    fast_char_lower_bound: int | None = None,
) -> bool:
    """True iff document exceeds extreme max_bpe_tokens (default 65,536) under fixed 32K BPE.

    Uses the mathematically lossless UTF-8 byte-length lower bound (`len(utf8) <= max_bpe_tokens`
    implies `bpe_tokens <= max_bpe_tokens` because BPE merges bytes). Preserves real 16K-65K
    math textbooks/lectures (MIT 18.001, LibreTexts, CK-12, NCERT) while capping extreme crawl dumps.
    """
    if fast_char_lower_bound is not None:
        if len(document) < fast_char_lower_bound:
            return False
    elif len(document.encode('utf-8')) <= max_bpe_tokens:
        return False
    return _get_bpe_token_count(document) > max_bpe_tokens


def finemath_content_junk_reason(document: str, *, max_bpe_tokens: int = 65_536) -> str | None:
    """Targeted content-based junk filter replacing the blind >16,384-BPE cutoff.

    Returns one of:
      - 'seo_or_oeis': OEIS donation boilerplate or templated SEO converter farm
      - 'spun_seo_scrape': synonym-spun "You are watching:" / keyword-scraper SEO dumps
      - 'seo_calculator_spam': templated SEO online calculator wrappers
      - 'caller_id_or_number_farm': 8822.in caller-ID spam & numbersaplenty templated pages
      - 'tutor_or_marketplace_ad': WyzAnt/Outschool/TpT/StudyDaddy/CourseHero ads & paywall previews
      - 'php_server_dump': PHP Warning/Fatal error server dumps
      - 'ecommerce_product_listing': discontinued/cart/SKU product listings
      - 'gambling_or_essay_mill': gambling-spam wraps & custom essay mills
      - 'binary_corrupt': severe U+FFFD replacement corruption (>=15 & >=2% OR >=150 & >=1%),
        avoiding false positives on occasional broken math glyphs (°, ∇, ∫)
      - 'cjk_spam': >= 40 CJK chars and >= 5% CJK ratio (e.g. Chinese exam-cheating spam)
      - 'garbled_ocr': heavy lowercase spaced-letter OCR corruption (>=12 runs & >=25% single-letter
        tokens), avoiding false positives on uppercase variable/alphabet tables (A B C D E F)
      - 'extreme_megapage': > 65,536 BPE extreme crawl dump (preserves all 16K-65K real textbooks)
    """
    if not document:
        return None
    if is_finemath_seo_or_oeis_junk(document):
        return 'seo_or_oeis'
    if _FINEMATH_SPUN_SEO_SCRAPE.search(document):
        return 'spun_seo_scrape'
    if _FINEMATH_SEO_CALCULATOR_SPAM.search(document):
        return 'seo_calculator_spam'
    if _FINEMATH_CALLER_ID_OR_NUMBER_FARM.search(document):
        return 'caller_id_or_number_farm'
    if _FINEMATH_TUTOR_OR_MARKETPLACE_AD.search(document):
        return 'tutor_or_marketplace_ad'
    if _FINEMATH_PHP_SERVER_DUMP.search(document):
        return 'php_server_dump'
    if _FINEMATH_ECOMMERCE_PRODUCT.search(document):
        return 'ecommerce_product_listing'
    if _FINEMATH_GAMBLING_OR_ESSAY_MILL.search(document):
        return 'gambling_or_essay_mill'
    if _FINEMATH_METANUMBERS_FARM.search(document[:2500]):
        return 'metanumbers_farm'
    m_jiskha = _FINEMATH_JISKHA_SIMILAR_HEAD.search(document)
    if (
        m_jiskha
        and _FINEMATH_JISKHA_MORE_SIMILAR.search(document, m_jiskha.start())
        and (m_jiskha.start() / max(1, len(document))) < 0.45
    ):
        return 'jiskha_similar_dump'
    if _FINEMATH_FAKE_AUTHOR_SEO.search(document):
        return 'fake_author_seo'
    if _FINEMATH_CLOUDFLARE_CAPTCHA.search(document[:3000]):
        return 'cloudflare_captcha'
    if _FINEMATH_PAYWALL_PREVIEW.search(document):
        return 'paywall_preview'
    if _FINEMATH_CHATGPT_PROMPT_LEAK.search(document):
        return 'chatgpt_prompt_leak'
    if len(_FINEMATH_LOREM_IPSUM.findall(document)) >= 2 or (
        len(document) < 3000 and _FINEMATH_LOREM_IPSUM.search(document[:1200])
    ):
        return 'lorem_ipsum'
    if len(_FINEMATH_SERP_WEB_PREFIX.findall(document[:6000])) >= 4:
        return 'serp_web_prefix_spam'
    if _FINEMATH_SEARCH_FILTER_DIR.search(document[:3000]):
        return 'search_filter_dir'
    if _FINEMATH_ALGEBRA_PAGINATION.search(document):
        return 'algebra_pagination_dump'
    if _FINEMATH_SCRAPER_NUMERIC_TAGS.search(document):
        return 'scraper_numeric_tags'
    if _FINEMATH_BIOPROFE_STRIPPED.search(document[:3000]):
        return 'bioprofe_stripped_eq'
    n_chars = len(document)
    fffd_count = document.count('\ufffd')
    fffd_ratio = fffd_count / max(1, n_chars)
    if (fffd_count >= 15 and fffd_ratio >= 0.02) or (fffd_count >= 150 and fffd_ratio >= 0.01):
        return 'binary_corrupt'
    if n_chars >= 150:
        cjk_count = sum(1 for ch in document if 0x4E00 <= ord(ch) <= 0x9FFF or 0x3000 <= ord(ch) <= 0x30FF)
        if cjk_count >= 40 and (cjk_count / n_chars) >= 0.05:
            return 'cjk_spam'
        cyr_count = sum(1 for ch in document if 0x0400 <= ord(ch) <= 0x04FF)
        if cyr_count >= 30 and (cyr_count / n_chars) >= 0.08:
            return 'non_english_cyrillic'
    if n_chars >= 300:
        words = [w.lower() for w in _FINEMATH_LATIN_WORD_RE.findall(document[:12000])]
        n_words = len(words)
        if n_words >= 60:
            en_count = sum(1 for w in words if w in _FINEMATH_ENGLISH_STOPWORDS)
            if (en_count / n_words) < 0.05:
                for sw in _FINEMATH_NON_ENGLISH_LATIN_STOPS:
                    hits_w = [w for w in words if w in sw]
                    lc = len(hits_w)
                    if lc >= 20 and (lc / n_words) >= 0.08 and len(set(hits_w)) >= 6 and lc >= 3 * max(1, en_count):
                        return 'non_english_latin'
    if n_chars >= 2000 and len(_OCR_SPACED_RUN.findall(document)) >= 12:
        ws_toks = document.split()
        if ws_toks:
            single_alpha = sum(1 for t in ws_toks if len(t) == 1 and t.isalpha())
            if (single_alpha / len(ws_toks)) >= 0.25:
                return 'garbled_ocr'
    if is_finemath_megapage(document, max_bpe_tokens=max_bpe_tokens):
        return 'extreme_megapage'
    return None


def keep_finemath_eligible_clean(document: str, record: dict) -> bool:
    """Deterministic text-only cleaned FineMath eligibility (provenance + cumulative-rate + targeted content junk filter)."""
    if not keep_finemath_eligible(document, record):
        return False
    return finemath_content_junk_reason(document) is None


def keep_finemath_checked_clean(document: str, record: dict) -> bool:
    """Cleaned FineMath CHECKED_ARITHMETIC tier (targeted junk cleanup; preserves real textbooks)."""
    return keep_finemath_eligible_clean(document, record) and _has_checked_arithmetic(document)


def keep_finemath_complement_clean(document: str, record: dict) -> bool:
    """Cleaned FineMath COMPLEMENT tier (disjoint from CHECKED_ARITHMETIC; preserves real textbooks)."""
    return keep_finemath_eligible_clean(document, record) and not _has_checked_arithmetic(document)


@cache
def _load_pt_allowlist(path_str: str, expected_sha256: str) -> frozenset[str]:
    raw = Path(path_str).read_bytes()
    actual = sha256(raw).hexdigest()
    if expected_sha256 and actual != expected_sha256:
        raise ValueError(f"PT allowlist SHA-256 mismatch for {path_str}: expected {expected_sha256}, got {actual}")
    if path_str.lower().endswith(".json.gz"):
        payload = json.loads(gzip.decompress(raw).decode("utf-8"))
    else:
        payload = json.loads(raw.decode("utf-8"))
    keys = payload["doc_keys"] if isinstance(payload, dict) else payload
    if (
        not isinstance(keys, list)
        or not keys
        or not all(isinstance(k, str) and len(k) == 40 and all(ch in "0123456789abcdef" for ch in k) for k in keys)
    ):
        raise ValueError(f"Invalid PT doc_key allowlist in {path_str}")
    return frozenset(keys)


def write_pt_allowlist(
    out_path: str | Path,
    doc_keys: list[str],
    *,
    metadata: dict | None = None,
) -> dict:
    """Write a SHA-256-pinned 40-hex PT doc_key allowlist JSON compatible with `_load_pt_allowlist`.

    Validates every key is a 40-char lowercase hexadecimal SHA-1 `datapipe.doc_key(document)` digest,
    deduplicates in deterministic order, writes canonical JSON, and returns path + SHA-256 manifest.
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
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    out = Path(out_path)
    out.write_bytes(raw)
    return {
        "path": str(out),
        "sha256": sha256(raw).hexdigest(),
        "doc_count": len(clean_keys),
    }


def keep_finemath_checked_qwen_selected(document: str, record: dict) -> bool:
    """prepare_data filter admitting ONLY deterministic-clean + Qwen-selected FineMath CHECKED_ARITHMETIC doc_keys.

    Falls back automatically to `keep_finemath_checked_clean` iff `CS433_FINEMATH_CHECKED_FALLBACK=1`.
    Otherwise requires `CS433_FINEMATH_CHECKED_ALLOWLIST` + `CS433_FINEMATH_CHECKED_ALLOWLIST_SHA256`.
    Checks the O(1) allowlist membership before running the deterministic text/BPE classifier for speed.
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
    if doc_key(document) not in _load_pt_allowlist(path_str, sha_str):
        return False
    return keep_finemath_checked_clean(document, record)


def keep_finemath_complement_qwen_selected(document: str, record: dict) -> bool:
    """prepare_data filter admitting ONLY deterministic-clean + Lane 4 Qwen-selected FineMath COMPLEMENT doc_keys.

    Falls back automatically to `keep_finemath_complement_clean` iff `CS433_FINEMATH_COMPLEMENT_FALLBACK=1`.
    Otherwise requires `CS433_FINEMATH_COMPLEMENT_ALLOWLIST_PATH` (or `CS433_FINEMATH_COMPLEMENT_ALLOWLIST`)
    + `CS433_FINEMATH_COMPLEMENT_ALLOWLIST_SHA256`.
    Checks the O(1) allowlist membership before running the deterministic text/BPE classifier for speed.
    """
    if os.environ.get("CS433_FINEMATH_COMPLEMENT_FALLBACK") == "1":
        return keep_finemath_complement_clean(document, record)
    path_str = os.environ.get("CS433_FINEMATH_COMPLEMENT_ALLOWLIST_PATH") or os.environ.get(
        "CS433_FINEMATH_COMPLEMENT_ALLOWLIST"
    )
    sha_str = os.environ.get("CS433_FINEMATH_COMPLEMENT_ALLOWLIST_SHA256", "")
    if not path_str or not sha_str:
        raise RuntimeError(
            "keep_finemath_complement_qwen_selected requires CS433_FINEMATH_COMPLEMENT_ALLOWLIST_PATH and "
            "CS433_FINEMATH_COMPLEMENT_ALLOWLIST_SHA256 (or CS433_FINEMATH_COMPLEMENT_FALLBACK=1)"
        )
    from nanochat.datapipe import doc_key
    if doc_key(document) not in _load_pt_allowlist(path_str, sha_str):
        return False
    return keep_finemath_complement_clean(document, record)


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
    """Emit a `scripts/prepare_data.py` PT data config with metered `data_flops` (C_data) for Lanes 3 & 4 FineMath.

    - Lane 3 (`final_finemath_checked`): when `finemath_qwen_passed=True`, wires to
      `keep_finemath_checked_qwen_selected` with exact positive integer `finemath_checked_data_flops`;
      when `False`, falls back cleanly to deterministic `keep_finemath_checked_clean` with `data_flops: 0`.
    - Lane 4 (`final_finemath_complement`): when `finemath_complement_qwen_passed=True`, wires to
      `keep_finemath_complement_qwen_selected` with exact positive integer `finemath_complement_data_flops`;
      when `False` (default / automatic fallback on derated PCIe or gate failure), falls back cleanly
      to deterministic `keep_finemath_complement_clean` with `data_flops: 0`.
    """
    if type(finemath_qwen_passed) is not bool:
        raise ValueError(f"finemath_qwen_passed must be bool (got {finemath_qwen_passed!r})")
    if type(finemath_complement_qwen_passed) is not bool:
        raise ValueError(
            f"finemath_complement_qwen_passed must be bool (got {finemath_complement_qwen_passed!r})"
        )

    if finemath_qwen_passed:
        if type(finemath_checked_data_flops) is not int or finemath_checked_data_flops <= 0:
            raise ValueError(
                f"finemath_checked_data_flops must be a positive integer when finemath_qwen_passed=True (got {finemath_checked_data_flops!r})"
            )
        checked_spec = {
            "registry": "finemath",
            "num_shards": 64,
            "filter": "scripts.data_audit.reviewed_pretrain:keep_finemath_checked_qwen_selected",
            "data_flops": finemath_checked_data_flops,
            "notes": notes or (
                "Lane 3 Qwen4-35B-A3B (enable_thinking=False, 3,500-char head+mid+tail excerpts) "
                "pre-packing zero-wrap build allowlist over 100% of deterministically cleaned FineMath CHECKED_ARITHMETIC"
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
            "notes": notes or (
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
            "notes": complement_notes or (
                "Lane 4 Qwen4-35B-A3B (enable_thinking=False, 3,500-char head+mid+tail excerpts) "
                "pre-packing stratified zero-wrap build allowlist over uniform stratified 1.60M-doc draw "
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
            "notes": complement_notes or (
                "Automatic fallback to deterministic 0-FLOP cleaned FineMath COMPLEMENT "
                "(Lane 4 Qwen disabled or check/telemetry gate did not pass)"
            ),
        }

    cfg = {
        "comment": (
            "Pretraining data config with deterministic 0-FLOP text/content cleanup across "
            "FineMath and CodeParrot, plus Lane 3 (FineMath CHECKED_ARITHMETIC) and optional Lane 4 "
            "(FineMath COMPLEMENT) Qwen4-35B-A3B pre-packing stratified zero-wrap allowlist selection "
            "with automatic per-lane deterministic fallback. Tokenizer uses the separate 4-shard fineweb pool."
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


def _is_literal_data_expr(node: ast.AST) -> bool:
    """True if AST expression is a pure literal constant or nested container/unary of literals."""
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
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.BitOr, ast.LShift, ast.RShift, ast.Add, ast.Sub)):
        return _is_literal_data_expr(node.left) and _is_literal_data_expr(node.right)
    return False


def codeparrot_bloat_reason(document: str, *, min_dump_bpe_tokens: int = 1_000) -> str | None:
    """Return deterministic content-only bloat category, or None to keep.

    Purges:
      - 'autogen': machine-generated protobuf / SWIG / Cython / ANTLR / PyQt / Django stubs
      - 'autogen_v9': Sphinx `conf.py` + leading `#` autogen headers (gRPC/h2py/Magic Modules/
        PyQt/Alembic/`automatically generated by|from`) + exact OpenAPI/Swagger docstring markers
      - 'django_migration': Django schema migration boilerplate
      - 'south_migration': South schema/data migration boilerplate
      - 'alembic_sqlalchemy_mig': Alembic / SQLAlchemy schema migration boilerplate
      - 'django_locale': Django locale `formats.py` date-format tables
      - 'openerp_manifest': `<1,000`-BPE top-level pure dict literal with `'name'` + OpenERP manifest keys
      - 'license_only_stub': (evaluated BEFORE the `len(utf8) <= 1000` early return) `defs == 0` & `cf == 0`,
        `len(mod_doc) < 400`, zero executable statements outside `import`/`from`/`__all__`/`__version__`/`__author__`,
        AND `>= 70%` comment/license bytes
      - 'pure_data_dump': >1,000-BPE compiling files with zero def/class AND zero control flow,
        while preserving doc-heavy package/API modules (e.g. scipy.ndimage/__init__.py, numpy docs)
      - 'data_heavy_few_defs': >8KB non-docstring files dominated by literal data tables with
        only 1-2 trivial defs/classes (<=35 total def lines and <8% of file lines).
    """
    if not document:
        return None
    head = document[:3000]
    if _CODEPARROT_AUTOGEN_STRICT.search(head):
        return 'autogen'
    head4k = document[:4000]
    if _CODEPARROT_AUTOGEN_V9.search(head4k):
        return 'autogen_v9'
    if _CODEPARROT_DJANGO_MIGRATION.search(head):
        return 'django_migration'
    if _CODEPARROT_SOUTH_MIGRATION.search(head):
        return 'south_migration'
    if _CODEPARROT_ALEMBIC_MIGRATION.search(head4k):
        return 'alembic_sqlalchemy_mig'
    if (
        'DATE_FORMAT' in document
        and 'DATETIME_FORMAT' in document
        and 'SHORT_DATE_FORMAT' in document
        and _CODEPARROT_DJANGO_LOCALE.search(document)
    ):
        return 'django_locale'

    if _over_compile_bound(document):
        return None

    utf8_len = len(document.encode('utf-8'))
    # Fast path for <= min_dump_bpe_tokens files: only parse AST when file has no def/class/control-flow lines
    # (required for strict `license_only_stub` and `openerp_manifest` before the <=1000-byte early return).
    if utf8_len <= min_dump_bpe_tokens and _CODEPARROT_HAS_DEF_OR_CF_LINE.search(document):
        return None

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        try:
            tree = ast.parse(document, filename='<original>')
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            return None

    mod_doc = ast.get_docstring(tree) or ''
    is_doc_heavy = (len(mod_doc) >= 1200) or (len(mod_doc) >= 0.30 * len(document))

    defs = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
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
        # `<1,000`-BPE top-level pure dict literal with 'name' + OpenERP manifest keys
        if (
            len(non_doc_stmts) == 1
            and isinstance(non_doc_stmts[0], ast.Expr)
            and isinstance(non_doc_stmts[0].value, ast.Dict)
            and _is_literal_data_expr(non_doc_stmts[0].value)
        ):
            dnode = non_doc_stmts[0].value
            keys = {
                k.value
                for k in dnode.keys
                if isinstance(k, ast.Constant) and isinstance(k.value, str)
            }
            if (
                'name' in keys
                and len(keys & _CODEPARROT_OPENERP_KEYS) >= 2
                and _get_bpe_token_count(document) < min_dump_bpe_tokens
            ):
                return 'openerp_manifest'

        # Strict `license_only_stub` (evaluated before the `len(utf8) <= min_dump_bpe_tokens` early return):
        # defs == 0, cf == 0, len(mod_doc) < 400, 0 executable statements outside import/from/__all__/__version__/__author__,
        # AND >= 70% comment/license bytes.
        if len(mod_doc) < 400 and utf8_len >= 100 and _CODEPARROT_LICENSE_MARKER.search(document):
            has_exec_stmt = False
            for stmt in non_doc_stmts:
                if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                    continue
                if isinstance(stmt, ast.Assign) and all(
                    isinstance(t, ast.Name) and t.id in _CODEPARROT_STUB_ALLOWED_NAMES
                    for t in stmt.targets
                ):
                    continue
                if (
                    isinstance(stmt, ast.AnnAssign)
                    and isinstance(stmt.target, ast.Name)
                    and stmt.target.id in _CODEPARROT_STUB_ALLOWED_NAMES
                ):
                    continue
                has_exec_stmt = True
                break
            if not has_exec_stmt:
                comment_bytes = 0
                try:
                    for tok in tokenize.generate_tokens(io.StringIO(document).readline):
                        if tok.type == tokenize.COMMENT:
                            comment_bytes += len(tok.string.encode('utf-8'))
                except (tokenize.TokenError, IndentationError):
                    comment_bytes = 0
                lic_doc_bytes = (
                    len(mod_doc.encode('utf-8'))
                    if _CODEPARROT_LICENSE_MARKER.search(mod_doc)
                    else 0
                )
                if (comment_bytes + lic_doc_bytes) / utf8_len >= 0.70:
                    return 'license_only_stub'

        if utf8_len <= min_dump_bpe_tokens:
            return None
        if is_doc_heavy:
            return None
        if _get_bpe_token_count(document) > min_dump_bpe_tokens:
            return 'pure_data_dump'
        return None

    # Lossless UTF-8 byte lower bound: BPE merges bytes so token count <= UTF-8 byte length.
    if utf8_len <= min_dump_bpe_tokens:
        return None

    # Catch >8KB data-table dumps that wrap 1-2 tiny helper defs around massive literal dicts/lists/constants
    non_doc_len = len(document) - len(mod_doc)
    if non_doc_len > 8192 and 1 <= len(defs) <= 2:
        total_lines = max(1, document.count('\n') + 1)
        def_lines = sum((getattr(n, 'end_lineno', n.lineno) - n.lineno + 1) for n in defs)
        if def_lines <= 35 and (def_lines / total_lines) < 0.08:
            lit_assign_lines = 0
            for stmt in tree.body:
                if (
                    isinstance(stmt, (ast.Assign, ast.AnnAssign))
                    and stmt.value is not None
                    and _is_literal_data_expr(stmt.value)
                ):
                    lit_assign_lines += getattr(stmt, 'end_lineno', stmt.lineno) - stmt.lineno + 1
            if lit_assign_lines / total_lines >= 0.50:
                return 'data_heavy_few_defs'
    return None


def keep_codeparrot_clean_python(document: str, record: dict) -> bool:
    """Keep guarded intact Python 3.10 files after purging deterministic content-only bloat."""
    if not keep_codeparrot_whole_python(document, record):
        return False
    return codeparrot_bloat_reason(document) is None
