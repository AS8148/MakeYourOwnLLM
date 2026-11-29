"""Split eligible FineMath and CodeParrot records by their worked examples.

The FineMath check looks for two distinct exact arithmetic results near prose.
The CodeParrot check looks for a literal call to a local function and an expected
result. These checks leave unrecognized examples and other formats in the
eligible broad sets; they do not certify the whole document.
"""

import ast
from enum import Enum, auto
from fractions import Fraction
from hashlib import sha256
import operator
import re

from scripts.data_audit.pretrain_filters import (
    _is_main_guard,
    _obvious_bindings,
    keep_codeparrot_source,
    keep_codeparrot_source_v2,
    keep_codeparrot_source_v3,
    keep_codeparrot_source_v4,
    keep_finemath_provenance_v3,
    keep_finemath_provenance_v4,
)


_NUMBER = r"[+-]?(?:[0-9]{1,9}(?:\.[0-9]{1,6})?|\.[0-9]{1,6})"
_UNIT = r"cm|mm|km|kg|mg|mL|cm²|m²|km²|m|g|L|USD|EUR"
_UNIT_STEP = re.compile(
    rf"^({_NUMBER})\s*(?:({_UNIT})\s*)?([+−*/×÷-])\s*({_NUMBER})\s*(?:({_UNIT})\s*)?=\s*({_NUMBER})\s*({_UNIT})$"
)
_ARITHMETIC = re.compile(r"^[0-9.()+−*/×÷= \t-]{3,120}$")
_OPERATION = re.compile(r"(?<=\d)[ \t]*[+−*/×÷-][ \t]*(?=[\d(])")
_PROSE_WORD = re.compile(r"\b[A-Za-z]{2,}\b")
_OPERATORS = str.maketrans({"−": "-", "×": "*", "÷": "/"})
_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_PROOF_ERRORS = (ValueError, SyntaxError, ZeroDivisionError, OverflowError)
_ASSERT_CUE = re.compile(r"\bassert\b")
_DOCTEST = re.compile(r"(?m)^\s*>>>\s*([^\n]+)\n[ \t]+([^\n]+)")
_LOGIC = (ast.For, ast.While, ast.BinOp, ast.DictComp, ast.ListComp, ast.SetComp, ast.If, ast.Subscript)
_EARLY_EXAMPLE_BYTES = 4096
_PYTHON_LINE_END = re.compile(rb"\r\n?|\n")
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_INNER_SCOPES = _FUNCTIONS + (ast.ClassDef, ast.Lambda)
_OWN_LOGIC = (
    ast.BinOp, ast.BoolOp, ast.Compare, ast.If, ast.IfExp, ast.For, ast.AsyncFor,
    ast.While, ast.Try, ast.Match, ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp,
)


def _rational(expression):
    if len(expression) > 70 or "**" in expression or "//" in expression:
        raise ValueError

    def visit(node, depth):
        if depth > 7:
            raise ValueError
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return Fraction(expression[node.col_offset:node.end_col_offset])
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = visit(node.operand, depth + 1)
            return -value if isinstance(node.op, ast.USub) else value
        if not isinstance(node, ast.BinOp) or (apply := _BINARY.get(type(node.op))) is None:
            raise ValueError
        result = apply(visit(node.left, depth + 1), visit(node.right, depth + 1))
        if max(result.numerator.bit_length(), result.denominator.bit_length()) > 80:
            raise ValueError
        return result

    return visit(ast.parse(expression, mode="eval").body, 0)


def _exact_outcome(line):
    text = line.strip().strip("$").strip()
    if not text or len(text) > 120:
        return None
    if step := _UNIT_STEP.fullmatch(text):
        a, a_unit, symbol, b, b_unit, total, total_unit = step.groups()
        symbol = symbol.translate(_OPERATORS)
        if symbol in "+-":
            compatible = a_unit == b_unit == total_unit
        elif symbol == "*":
            compatible = (a_unit == total_unit and b_unit is None) or (b_unit == total_unit and a_unit is None)
        else:
            compatible = a_unit == total_unit and b_unit is None
        if compatible:
            try:
                outcome = Fraction(total)
                if _rational(f"({a}){symbol}({b})") == outcome:
                    return total_unit, outcome
            except _PROOF_ERRORS:
                pass
        return None
    if not _ARITHMETIC.fullmatch(text) or not 1 <= text.count("=") <= 4 or not _OPERATION.search(text):
        return None
    try:
        values = [_rational(term.strip()) for term in text.translate(_OPERATORS).split("=")]
    except _PROOF_ERRORS:
        return None
    return (None, values[0]) if all(value == values[0] for value in values) else None


def _arithmetic_evidence(document):
    """Return (has_exact_line, has_worked_pair), proving each line at most once."""
    lines = document.splitlines()
    recent = []
    for j, line in enumerate(lines):
        if "=" not in line or not (outcome := _exact_outcome(line)):
            continue
        # A worked pair can only span 14 lines and eight subsequent exact outcomes.
        for i, previous in reversed(recent):
            if j - i > 14:
                break
            if outcome != previous and any(
                "=" not in text and len(_PROSE_WORD.findall(text)) >= 7 for text in lines[max(0, i - 2):j + 3]
            ):
                return True, True
        if len(recent) == 8:
            recent.pop(0)
        recent.append((j, outcome))
    return bool(recent), False


def _has_two_equation_cues(document):
    first = document.find("=")
    return first != -1 and document.find("=", first + 1) != -1


def _has_worked_arithmetic(document):
    return _has_two_equation_cues(document) and _arithmetic_evidence(document)[1]


def _literal(node):
    if isinstance(node, ast.Constant):
        return type(node.value) in (int, float, complex, str, bool, bytes, type(None))
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return len(node.elts) <= 25 and all(_literal(item) for item in node.elts)
    if isinstance(node, ast.Dict):
        return len(node.keys) <= 25 and all(
            key is not None and _literal(key) and _literal(value) for key, value in zip(node.keys, node.values)
        )
    return (isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd))
            and isinstance(node.operand, ast.Constant) and type(node.operand.value) in (int, float))


def _literal_call(node):
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.args
            and all(_literal(arg) for arg in node.args) and all(k.arg and _literal(k.value) for k in node.keywords)):
        return node.func.id
    return None


def _assertion_pair(node):
    if isinstance(node, ast.Assert) and isinstance(node.test, ast.Compare):
        test = node.test
        if len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq):
            return test.left, test.comparators[0]
    return None


def _module_assertions(body):
    for node in body:
        if isinstance(node, ast.Assert):
            yield node
        elif _is_main_guard(node):
            yield from (item for item in node.body if isinstance(item, ast.Assert))


def _ends_in_prefix(node, line_starts):
    # Python AST columns are UTF-8 byte offsets, and CRLF is one physical line.
    line = node.end_lineno - 1
    return line < len(line_starts) and line_starts[line] + node.end_col_offset <= _EARLY_EXAMPLE_BYTES


def _example_names(tree, functions, line_starts):
    for node in _module_assertions(tree.body):
        if line_starts is not None and not _ends_in_prefix(node, line_starts):
            continue
        if pair := _assertion_pair(node):
            for call, expected in (pair, pair[::-1]):
                function = functions.get(_literal_call(call))
                if function is not None and function.lineno < node.lineno and _literal(expected):
                    yield function.name
    for function in functions.values():
        for match in _DOCTEST.finditer(ast.get_docstring(function, clean=False) or ""):
            try:
                call = ast.parse(match[1].strip(), mode="eval").body
                expected = ast.parse(match[2].strip(), mode="eval").body
            except (SyntaxError, ValueError, RecursionError):
                continue
            if _literal_call(call) == function.name and _literal(expected):
                yield function.name


def _has_local_example_cue(text):
    return ">>>" in text or ("assert" in text and _ASSERT_CUE.search(text) is not None)


def _tree_has_local_example(tree, prefix=None):
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)
                 and node.args.args and not node.decorator_list}
    if not functions:
        return False
    candidates, line_starts = functions, None
    if prefix is not None:
        prefix = prefix.encode("utf-8")[:_EARLY_EXAMPLE_BYTES]
        line_starts = [0, *(m.end() for m in _PYTHON_LINE_END.finditer(prefix))]
        candidates = {name: function for name, function in functions.items() if _ends_in_prefix(function, line_starts)}
    # Inspect a function's logic only if a literal example names it.
    # Duplicate definitions are blocked below regardless of which definition is selected.
    names = (name for name in _example_names(tree, candidates, line_starts)
             if any(isinstance(node, _LOGIC) for node in ast.walk(candidates[name])))
    first = next(names, None)
    if first is None:
        return False
    blocked = _obvious_bindings(tree, functions)
    return first not in blocked or any(name not in blocked for name in names)


def _has_local_example(document, *, early=False):
    cue_text = document[:_EARLY_EXAMPLE_BYTES] if early else document
    if "def" not in cue_text or not _has_local_example_cue(cue_text):
        return False
    try:
        tree = ast.parse(document)
    except (SyntaxError, ValueError, RecursionError):
        return False
    return _tree_has_local_example(tree, cue_text if early else None)


def _has_own_logic(function):
    pending = list(function.body)
    while pending:
        node = pending.pop()
        if isinstance(node, _OWN_LOGIC):
            return True
        if not isinstance(node, _INNER_SCOPES):
            pending.extend(ast.iter_child_nodes(node))
    return False


def _tree_has_own_logic(tree):
    return any(isinstance(fn, _FUNCTIONS) and _has_own_logic(fn) for fn in tree.body)


class _CodeEvidence(Enum):
    INELIGIBLE = auto()
    ILLUSTRATED = auto()
    BROAD = auto()
    BROAD_WITHOUT_LOGIC = auto()
    BROAD_WITH_LOGIC = auto()


# The focused aliases replay the same originals in separate passes. Remember only
# pure provenance/AST evidence, keyed by the election's exact UTF-8 SHA-256;
# neither the current tokenizer nor the current election receipt is cached here.
# Retain the first entries when full instead of evicting every hit on a replay.
_CODE_EVIDENCE_LIMIT = 1 << 19
_CODE_EVIDENCE = {}


def _code_evidence_key(document):
    try:
        return sha256(document.encode()).digest()
    except UnicodeEncodeError:
        return None


def _classify_code(document, record, prior, needs_logic, example_cue):
    if prior is None and not keep_codeparrot_source_v4(document, record):
        return _CodeEvidence.INELIGIBLE
    if "def" not in document:
        return _CodeEvidence.BROAD_WITHOUT_LOGIC
    if prior is _CodeEvidence.BROAD:
        example_cue = False  # Already checked on the examples pass.
    elif example_cue is None:
        example_cue = _has_local_example_cue(document)
    if not (needs_logic or example_cue):
        return _CodeEvidence.BROAD
    try:
        tree = ast.parse(document)
    except (SyntaxError, ValueError, RecursionError):
        return _CodeEvidence.BROAD_WITHOUT_LOGIC
    except OverflowError:
        if example_cue:
            raise
        return _CodeEvidence.BROAD_WITHOUT_LOGIC
    if example_cue and _tree_has_local_example(tree):
        return _CodeEvidence.ILLUSTRATED
    if not needs_logic:
        return _CodeEvidence.BROAD
    return _CodeEvidence.BROAD_WITH_LOGIC if _tree_has_own_logic(tree) else _CodeEvidence.BROAD_WITHOUT_LOGIC


def _code_evidence(document, record, key, *, needs_logic=False, example_cue=None):
    prior = _CODE_EVIDENCE.get(key)
    if prior is not None and not (needs_logic and prior is _CodeEvidence.BROAD):
        return prior
    evidence = _classify_code(document, record, prior, needs_logic, example_cue)
    if key is not None and (prior is not None or len(_CODE_EVIDENCE) < _CODE_EVIDENCE_LIMIT):
        _CODE_EVIDENCE[key] = evidence
    return evidence


def keep_finemath_worked(document: str, record: dict) -> bool:
    """Keep provenance-eligible documents with locally explained exact arithmetic."""
    return keep_finemath_provenance_v3(document, record) and _has_worked_arithmetic(document)


def keep_finemath_broad(document: str, record: dict) -> bool:
    """Keep provenance-eligible FineMath outside the worked stratum."""
    return keep_finemath_provenance_v3(document, record) and not _has_worked_arithmetic(document)


def keep_codeparrot_examples(document: str, record: dict) -> bool:
    """Keep NUL-free files with an inspectable literal example of a local function."""
    return keep_codeparrot_source(document, record) and _has_local_example(document)


def keep_codeparrot_broad(document: str, record: dict) -> bool:
    """Keep NUL-free CodeParrot outside the local-example stratum."""
    return keep_codeparrot_source(document, record) and not _has_local_example(document)


def keep_finemath_worked_v2(document: str, record: dict) -> bool:
    """Keep eligible FineMath records with a worked step; exclude contest archives."""
    return (_has_two_equation_cues(document) and keep_finemath_provenance_v4(document, record)
            and _arithmetic_evidence(document)[1])


def keep_finemath_broad_v2(document: str, record: dict) -> bool:
    """Keep eligible FineMath records without a worked step; exclude contest archives."""
    return keep_finemath_provenance_v4(document, record) and not _has_worked_arithmetic(document)


def keep_codeparrot_examples_v2(document: str, record: dict) -> bool:
    """Keep local examples in CodeParrot files that pass the source checks."""
    return keep_codeparrot_source_v2(document, record) and _has_local_example(document)


def keep_codeparrot_broad_v2(document: str, record: dict) -> bool:
    """Keep CodeParrot files that pass the source checks but lack a recognized example."""
    return keep_codeparrot_source_v2(document, record) and not _has_local_example(document)


def keep_codeparrot_examples_early_v1(document: str, record: dict) -> bool:
    """Keep V2-eligible originals with a complete local example pair in 4 KiB."""
    return keep_codeparrot_source_v2(document, record) and _has_local_example(document, early=True)


def keep_codeparrot_broad_early_v1(document: str, record: dict) -> bool:
    """Keep V2-eligible originals outside the early example stratum."""
    return keep_codeparrot_source_v2(document, record) and not _has_local_example(document, early=True)


def keep_codeparrot_examples_v3(document: str, record: dict) -> bool:
    """Keep local examples outside the linked Euler mirrors."""
    return keep_codeparrot_source_v3(document, record) and _has_local_example(document)


def keep_codeparrot_broad_v3(document: str, record: dict) -> bool:
    """Keep broad CodeParrot files outside the linked Euler mirrors."""
    return keep_codeparrot_source_v3(document, record) and not _has_local_example(document)


def keep_codeparrot_examples_v4(document: str, record: dict) -> bool:
    """Keep local examples after excluding reproductions of Euler questions."""
    return ("def" in document and _has_local_example_cue(document)
            and _code_evidence(document, record, _code_evidence_key(document), example_cue=True)
            is _CodeEvidence.ILLUSTRATED)


def keep_codeparrot_broad_v4(document: str, record: dict) -> bool:
    """Keep broad CodeParrot files after excluding reproductions of Euler questions."""
    return keep_codeparrot_source_v4(document, record) and not _has_local_example(document)
