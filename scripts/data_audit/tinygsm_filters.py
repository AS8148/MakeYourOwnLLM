"""Selection-only predicates for official TinyGSM conversations."""

import ast
from fractions import Fraction
import operator
import re

_CLASS_QUESTION = "How many students are there in each class?"
_FRACTION_QUESTIONS = ("How many boys are in the class?", "How many girls are in the class?")
_POSITIVE = r"([1-9][0-9]{0,8})"
_CLASSES = re.compile(
    rf"(?:Student: )?In a school, there are {_POSITIVE} students in {_POSITIVE} classes\. "
    rf"Each class has the same number of students\. {re.escape(_CLASS_QUESTION)}"
)
_FRACTION = re.compile(
    rf"(?:Student: )?There are {_POSITIVE} students in a class, and {_POSITIVE}/{_POSITIVE} "
    r"of them are (boys|girls)\. How many (boys|girls) are in the class\?"
)

_SMALL_INT = r"[1-9][0-9]{0,5}"
_PERSON = r"[A-Z][a-z]{1,19}"
_RATIO_END = " does it contain?"
_RATIO = re.compile(
    rf"(?:Student: )?(?:{_PERSON} makes an? |A )(?P<dish>[a-z]+(?: [a-z]+)?) that is "
    rf"(?P<a>{_SMALL_INT}) parts (?P<x>[a-z]+), (?P<b>{_SMALL_INT}) parts (?P<y>[a-z]+) "
    rf"and (?P<c>{_SMALL_INT}) parts? (?P<z>[a-z]+)\. If the (?P=dish) contains "
    rf"(?P<amount>{_SMALL_INT}(?:\.[0-9]{{1,4}})?|0\.[0-9]{{1,4}}) "
    r"(?P<unit>cups|tablespoons|teaspoons|ounces|pounds|grams|kilograms|liters|milliliters) "
    r"of (?P<known>[a-z]+), how many (?P=unit) of (?P<asked>[a-z]+) does it contain\?",
    re.IGNORECASE,
)
_STOCK_ENDS = (" have now?", " have left?", " have in total?")
_GIFT = re.compile(
    rf"(?:Student: )?(?P<person>{_PERSON}) (?:has|had|starts with) (?P<total>{_SMALL_INT}) "
    r"(?P<item>[a-z]+(?: [a-z]+)?s)\. (?:Then )?(?:He|She|(?P=person)) gives away "
    rf"(?P<given>{_SMALL_INT}) (?:more )?(?P=item)\. How many (?P=item) "
    r"(?:does|did) (?:he|she|(?P=person)) have (?:now|left|in total)\?",
)
_INTEGRAL_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}
_EXACT_LIMIT = 1 << 53
_PYTHON_FENCE = "```python\n"
_CLOSE_FENCE = "\n```"


def keep_consistent_headcounts(document, _record):
    """Drop only prompts whose exact premises rule out any whole headcount."""
    prompt = document["messages"][0]["content"]
    if prompt.endswith(_CLASS_QUESTION):
        match = _CLASSES.fullmatch(prompt.partition("\n")[2])
        if match:
            total, classes = map(int, match.groups())
            return total % classes == 0
    elif prompt.endswith(_FRACTION_QUESTIONS):
        match = _FRACTION.fullmatch(prompt.partition("\n")[2])
        if match and match[4] != match[5]:
            total, numerator, denominator = map(int, match.groups()[:3])
            if numerator < denominator:
                return total * numerator % denominator == 0
    return True


def _ratio_expected(match):
    parts = {match[label].lower(): int(match[part]) for label, part in (("x", "a"), ("y", "b"), ("z", "c"))}
    known, asked = match["known"].lower(), match["asked"].lower()
    if len(parts) != 3 or known == asked or known not in parts or asked not in parts:
        return None
    expected = Fraction(match["amount"]) * parts[asked] / parts[known]
    if expected > 0 and expected.denominator == 1:
        return expected.numerator
    return None


def _exact_int(expression, locals_):
    if isinstance(expression, ast.Constant) and type(expression.value) is int:
        value = expression.value
    elif isinstance(expression, ast.Name):
        return locals_.get(expression.id)
    elif isinstance(expression, ast.UnaryOp) and isinstance(expression.op, (ast.UAdd, ast.USub)):
        operand = _exact_int(expression.operand, locals_)
        if operand is None:
            return None
        value = -operand if isinstance(expression.op, ast.USub) else operand
    elif isinstance(expression, ast.BinOp):
        left = _exact_int(expression.left, locals_)
        right = _exact_int(expression.right, locals_)
        if left is None or right is None:
            return None
        if isinstance(expression.op, ast.Div):
            # Every intermediate stays an exactly representable integer even after Python `/` creates a float.
            if right == 0 or left % right:
                return None
            value = left // right
        elif op := _INTEGRAL_OPS.get(type(expression.op)):
            value = op(left, right)
        else:
            return None
    else:
        return None
    return value if abs(value) <= _EXACT_LIMIT else None


def _reference_integer(response):
    return _reference_scalar(response, _exact_int)


def _reference_scalar(response, compute):
    if len(response) > 4096 or not response.startswith(_PYTHON_FENCE) or not response.endswith(_CLOSE_FENCE):
        return None
    try:
        body = ast.parse(response[len(_PYTHON_FENCE):-len(_CLOSE_FENCE)]).body
        if len(body) != 1 or not isinstance(function := body[0], ast.FunctionDef):
            return None
        args, annotation = function.args, function.returns
        if (function.name != "solution" or function.decorator_list or getattr(function, "type_params", ())
                or any((args.args, args.posonlyargs, args.kwonlyargs, args.vararg, args.kwarg))
                or annotation is not None and not (isinstance(annotation, ast.Name) and annotation.id in ("int", "float"))):
            return None
        statements = function.body
        start = int(ast.get_docstring(function, clean=False) is not None)
        if len(statements) > 32 or not isinstance(statements[-1], ast.Return):
            return None
        locals_ = {}
        for statement in statements[start:-1]:
            if (not isinstance(statement, ast.Assign) or len(statement.targets) != 1
                    or not isinstance(target := statement.targets[0], ast.Name) or target.id == "__debug__"):
                return None
            value = compute(statement.value, locals_)
            if value is None:
                return None
            locals_[target.id] = value
        return compute(statements[-1].value, locals_)
    except (SyntaxError, ValueError, RecursionError):
        return None


def keep_consistent_numeric_tasks(document, record):
    """Drop proven headcount/stock impossibilities or exact same-unit ratio mismatches."""
    if not keep_consistent_headcounts(document, record):
        return False
    user, assistant = document["messages"]
    prompt = user["content"]
    if len(prompt) > 512:
        return True
    if prompt.endswith(_RATIO_END) and " parts " in prompt:
        match = _RATIO.fullmatch(prompt.partition("\n")[2])
        if match and (expected := _ratio_expected(match)) is not None:
            actual = _reference_integer(assistant["content"])
            return actual is None or actual == expected
    elif prompt.endswith(_STOCK_ENDS) and " gives away " in prompt:
        match = _GIFT.fullmatch(prompt.partition("\n")[2])
        if match:
            return int(match["given"]) <= int(match["total"])
    return True
