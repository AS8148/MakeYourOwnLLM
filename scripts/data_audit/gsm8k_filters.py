"""Selection-only checks for official structured GSM8K conversations."""

import re
from fractions import Fraction

from scripts.data_audit.sft import arithmetic, number

_MONEY = r"(?:[0-9]{1,3}(?:,[0-9]{3}){1,3}|[0-9]{1,9})(?:\.[0-9]{1,3})?"
_ASK = re.compile(r"\bhow much\b[^.!?]{0,96}\bchange\b[^.!?]{0,96}\?", re.IGNORECASE)
_CLAIM = re.compile(
    rf"(?:^|\n)(?:(?:[A-Z][a-z]+) (?:has|will have|gets|will get|receives|will receive|brings home) "
    rf"\$(?P<amount>{_MONEY}) in change|(?:The|His|Her|Their) change is \$(?P<alternative>{_MONEY})) "
    rf"(?:because|since|as)[ \t]+\$?(?P<left>{_MONEY})[ \t]*-[ \t]*\$?(?P<right>{_MONEY})[ \t]*=[ \t]*\$?[ \t]*\Z",
    re.IGNORECASE,
)
_TOOL = re.compile(rf"[ \t]*({_MONEY})[ \t]*-[ \t]*({_MONEY})[ \t]*")
_OUTPUT = re.compile(rf"[ \t]*({_MONEY})[ \t]*")
_ECHO_AND_FINAL = re.compile(rf"[ \t]*\$?({_MONEY})\.?[ \t]*\n####[ \t]+({_MONEY})\s*")
_FINAL_LABEL = re.compile(r"(?:^|\n)####[ \t]+([^\n]+)[ \t]*\s*\Z")
_LITERAL = r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+"
_OPERAND = re.compile(rf"(?<![\w.])(?:{_LITERAL})")
_ECHO = re.compile(rf"^[ \t]*\$?({_LITERAL})(?=\s|[.,;!?]|$)")
_BINARY_OP = re.compile(r"[0-9.)][ \t]*[+*/-]")
_TRACE_DECORATION = str.maketrans("", "", "(),")
_COUNT = r"[1-9][0-9]{0,8}"
_SEAT_ASSERTION = re.compile(
    rf"^[ \t]*({_COUNT})[ \t]*/[ \t]*({_COUNT})[ \t]*/[ \t]*({_COUNT})[ \t]*=[ \t]*({_COUNT})"
    r" seats are (?:already )?(?:taken|occupied|available|empty|broken)\.[ \t]*\r?$",
    re.MULTILINE,
)


def _money(text):
    return Fraction(text.replace(",", ""))


def keep_consistent_change_claims(document, _record):
    """Drop only an explicit change claim contradicted by its own verified subtraction."""
    user, assistant = document["messages"]
    question = user["content"]
    if "change" not in question.lower() or not _ASK.search(question):
        return True
    parts = assistant["content"]
    if not isinstance(parts, list) or len(parts) < 4:
        return True
    claim_part, call_part, output_part, final_part = parts[-4:]
    if tuple(part["type"] for part in (claim_part, call_part, output_part, final_part)) != (
        "text", "python", "python_output", "text"
    ):
        return True
    claim = _CLAIM.search(claim_part["text"])
    if claim is None:
        return True
    call = _TOOL.fullmatch(call_part["text"])
    output = _OUTPUT.fullmatch(output_part["text"])
    final = _ECHO_AND_FINAL.fullmatch(final_part["text"])
    if call is None or output is None or final is None:
        return True
    left, right = _money(claim["left"]), _money(claim["right"])
    if left < right or (left, right) != (_money(call[1]), _money(call[2])):
        return True
    expected = left - right
    if expected != _money(output[1]) or expected != _money(final[1]) or expected != _money(final[2]):
        return True
    if any("####" in part["text"] for part in parts[:-1] if part["type"] == "text"):
        return True
    return _money(claim["amount"] or claim["alternative"]) == expected


def _operands(text):
    return {value for match in _OPERAND.finditer(text) if (value := number(match[0])) is not None and value > 1}


def _has_worked_trace(document):
    user, assistant = document["messages"]
    parts = assistant["content"]
    if not isinstance(parts, list) or len(parts) < 7 or parts[-1]["type"] != "text":
        return False
    label = _FINAL_LABEL.search(parts[-1]["text"])
    final = number(label[1]) if label else None
    if final is None:
        return False

    labels = 0
    prior = set()
    first_expression = last_expression = last = None
    first_calculation = None
    terminal_calculation = False
    distinct = False
    for i, part in enumerate(parts):
        kind = part["type"]
        if kind == "text":
            labels += part["text"].count("####")
            continue
        if kind == "python_output":
            if i == 0 or parts[i - 1]["type"] != "python":
                return False
            continue
        if (kind != "python" or i == 0 or i + 1 >= len(parts) or parts[i - 1]["type"] != "text"
                or parts[i + 1]["type"] != "python_output" or not any(c.isalpha() for c in parts[i - 1]["text"])):
            return False
        expression = part["text"]
        value = arithmetic(expression)
        if value is None or value != number(parts[i + 1]["text"]):
            return False
        if i + 2 < len(parts) and parts[i + 2]["type"] == "text":
            echo = _ECHO.match(parts[i + 2]["text"])
            if echo and number(echo[1]) != value:
                return False
        if first_expression is None:
            first_expression = expression
        terminal_calculation = _BINARY_OP.search(expression) is not None
        if terminal_calculation and not distinct:
            # Ignore formatting and parentheses when counting distinct computations.
            # A chain whose steps differ only in grouping stays in the broad set.
            normalized = "".join(expression.split()).translate(_TRACE_DECORATION)
            normalized = _OPERAND.sub(lambda match: str(number(match[0])), normalized)
            if first_calculation is None:
                first_calculation = normalized
            else:
                distinct = normalized != first_calculation
        if last is not None and last > 1:
            prior.add(last)
        last_expression, last = expression, value

    # Shared numbers link the prompt and calculations; the prose is unchecked.
    return (labels == 1 and last == final and terminal_calculation and distinct
            and not _operands(last_expression).isdisjoint(prior)
            and not _operands(first_expression).isdisjoint(_operands(user["content"])))


def keep_worked_arithmetic(document, record):
    """Keep explained calculator chains with exact results and linked operands."""
    return keep_consistent_change_claims(document, record) and _has_worked_trace(document)


def keep_broad_arithmetic(document, record):
    """Keep eligible rows outside the worked calculator set."""
    return keep_consistent_change_claims(document, record) and not _has_worked_trace(document)


def _keep_seat_assertions(document):
    parts = document["messages"][-1]["content"]
    if not isinstance(parts, list):
        return True
    last = len(parts) - 1
    for i, part in enumerate(parts):
        if part["type"] != "text":
            continue
        text = part["text"]
        if " seats are " not in text:
            continue
        start = 0
        if i and not (parts[i - 1]["type"] == "text" and parts[i - 1]["text"].endswith("\n")):
            # Calculator output can share this part's first line; don't check a fragment.
            start = text.find("\n") + 1
            if not start:
                continue
        end = len(text) if i == last else text.rfind("\n")
        if end < start:
            continue
        for match in _SEAT_ASSERTION.finditer(text, start, end):
            a, b, c, n = map(int, match.groups())
            # Abstain if either (a / b) / c or a / (b / c) yields the written count.
            if a != n * b * c and a * c != n * b:
                return False
    return True


def keep_worked_arithmetic_v2(document, record):
    """Keep worked rows that pass the whole-line seat-count check."""
    return _keep_seat_assertions(document) and keep_worked_arithmetic(document, record)


def keep_broad_arithmetic_v2(document, record):
    """Keep broad rows that pass the whole-line seat-count check."""
    return _keep_seat_assertions(document) and keep_broad_arithmetic(document, record)
