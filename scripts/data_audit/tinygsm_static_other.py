"""Extend `tinygsm_static_numeric` to pi, square roots, loops, tuples and text returns.

`extended_numeric_return` first tries the plain fragment; otherwise it also accepts `math.pi`,
exact square roots, `while` and `for ... in range(...)` loops with a step budget, `from math
import sqrt/isqrt/pi`, and returns of None, text (including f-strings) or a short tuple. The
result is a NumericReturn, a NonNumericReturn, a tuple of NumericReturn, or None when the code
leaves the fragment. `_tinygsm_static` and the TinyGSM semantic checks use it; nothing is
executed.
"""

import ast
import math
import re
from enum import Enum
from fractions import Fraction as F

from scripts.data_audit.tinygsm_static_numeric import (
    NumericReturn,
    _binary,
    _numeric_return,
    _Reader,
    _Unsupported,
)
from tasks.eval_suite import extract_program


class NonNumericReturn(Enum):
    """A return value that is certainly not a number: None or text."""

    NONE = "none"
    TEXT = "text"


# `math.pi` read as a float and as the exact value of that float.
_MATH_PI = NumericReturn(math.pi, F(math.pi))
# The only f-string format accepted: fixed decimals such as `:.2f`.
_FORMAT = re.compile(r"\.[0-9]f", re.ASCII)
# Syntax accepted in a solution body.
_STATEMENTS = (
    ast.Return,
    ast.If,
    ast.Assign,
    ast.AugAssign,
    ast.Pass,
    ast.Expr,
    ast.While,
    ast.For,
)
_EXPRESSIONS = (
    ast.Constant,
    ast.Name,
    ast.UnaryOp,
    ast.BinOp,
    ast.Compare,
    ast.IfExp,
    ast.Call,
    ast.Attribute,
    ast.JoinedStr,
    ast.FormattedValue,
    ast.Tuple,
    ast.List,
)


class _OtherReader(_Reader):
    """The fragment reader of `tinygsm_static_numeric`, with the extensions above."""

    def __init__(self, source, local, math_module, math_name):
        super().__init__(source, local, math_module)
        self.math_name = math_name
        self.steps = 192

    def _root(self, argument, mode):
        """Exact square root (sqrt, isqrt or ** 0.5) of a perfect-square rational."""
        value = self.expr(argument)
        if value.actual < 0 or value.ideal < 0:
            raise _Unsupported
        a, b = value.ideal.numerator, value.ideal.denominator
        x, y = math.isqrt(a), math.isqrt(b)
        if mode == "isqrt":
            if type(value.actual) is not int or b != 1:
                raise _Unsupported
            return NumericReturn(math.isqrt(value.actual), F(x), value.computed or x != a)
        if (x * x, y * y) != (a, b):
            raise _Unsupported  # No exact rational shadow for an irrational root.
        actual = value.actual**0.5 if mode == "pow" else math.sqrt(value.actual)
        return NumericReturn(actual, F(x, y), value.computed or F(x, y) != value.ideal)

    def expr(self, node):
        """Evaluate an expression, adding pi and square roots."""
        match node:
            case ast.Attribute(value=ast.Name(id="math"), attr="pi") if (
                self.math_module and "math" not in self.local
            ):
                return _MATH_PI
            case ast.Name(id="pi") if self.math_name == "pi" and "pi" not in self.local:
                return _MATH_PI
            case ast.BinOp(left=argument, op=ast.Pow(), right=exponent):
                power = self.expr(exponent)
                if power.actual == power.ideal == F(1, 2):
                    return self._root(argument, "pow")
                return _binary(node.op, self.expr(argument), power)
            case ast.Call(func=ast.Name(id=name), args=[argument], keywords=[]) if (
                self.math_name in ("sqrt", "isqrt")
                and name == self.math_name
                and name not in self.local
            ):
                return self._root(argument, name)
            case ast.Call(
                func=ast.Attribute(value=ast.Name(id="math"), attr=mode),
                args=[argument],
                keywords=[],
            ) if self.math_module and "math" not in self.local and mode in ("sqrt", "isqrt"):
                return self._root(argument, mode)
        result = super().expr(node)
        if not isinstance(result, NumericReturn):
            raise _Unsupported
        return result

    def value(self, node):
        """Evaluate a returned or assigned value, which may also be None, text or a tuple."""
        match node:
            case None | ast.Constant(value=None):
                return NonNumericReturn.NONE
            case ast.Constant(value=text) if type(text) is str:
                return NonNumericReturn.TEXT
            case ast.Name(id=name):
                return self.env[name] if name in self.env else self.expr(node)
            case ast.Tuple(elts=fields) | ast.List(elts=fields) if 2 <= len(fields) <= 4:
                return tuple(self.expr(field) for field in fields)
            case ast.JoinedStr(values=parts):
                for part in parts:
                    match part:
                        case ast.Constant(value=text) if type(text) is str:
                            continue
                        case ast.FormattedValue(value=value, conversion=-1, format_spec=spec):
                            self.expr(value)
                            if spec is not None and not (
                                isinstance(spec, ast.JoinedStr)
                                and len(spec.values) == 1
                                and isinstance(spec.values[0], ast.Constant)
                                and type(spec.values[0].value) is str
                                and _FORMAT.fullmatch(spec.values[0].value)
                            ):
                                raise _Unsupported
                        case _:
                            raise _Unsupported
                # No string is needed: every accepted format emits text, and
                # no accepted numeric operation can inspect or coerce that text.
                return NonNumericReturn.TEXT
        return self.expr(node)

    def _step(self):
        """Spend one loop iteration of the budget."""
        self.steps -= 1
        if self.steps < 0:
            raise _Unsupported

    def run(self, block):
        """Execute a block, adding expression statements and bounded loops."""
        for stmt in block:
            match stmt:
                case ast.Expr(value=value):
                    self.value(value)  # Check even discarded expressions for failure.
                case ast.Assign(targets=targets, value=value):
                    result = self.value(value)
                    for target in targets:
                        self.env[target.id] = result
                case ast.Return(value=value):
                    return self.value(value)
                case ast.While(test=test, body=body, orelse=[]):
                    while self.compare(test):
                        self._step()
                        if (outcome := self.run(body)) is not None:
                            return outcome
                case ast.For(
                    target=ast.Name(id=name),
                    iter=ast.Call(func=ast.Name(id="range"), args=args, keywords=[]),
                    body=body,
                    orelse=[],
                ) if "range" not in self.local:
                    bounds = [self.expr(argument) for argument in args]
                    if not 1 <= len(bounds) <= 3 or not all(
                        type(v.actual) is int and v.actual == v.ideal for v in bounds
                    ):
                        raise _Unsupported
                    values = range(*(v.actual for v in bounds))
                    folded_bound = any(v.computed for v in bounds)
                    for i in values:
                        self._step()
                        self.env[name] = NumericReturn(i, F(i), folded_bound or i != values.start)
                        if (outcome := self.run(body)) is not None:
                            return outcome
                case ast.AugAssign(target=ast.Name(id=name)) if not isinstance(
                    self.env[name], NumericReturn
                ):
                    raise _Unsupported
                case _:
                    outcome = super().run((stmt,))
                    if outcome is not None:
                        return outcome
        return None


def _math_import(statement):
    """Return 'math', 'sqrt', 'isqrt' or 'pi' for a supported math import, else None."""
    if isinstance(statement, (ast.Import, ast.ImportFrom)) and len(statement.names) == 1:
        entry = statement.names[0]
        if entry.asname is None:
            if isinstance(statement, ast.Import):
                return "math" if entry.name == "math" else None
            if (
                statement.level == 0
                and statement.module == "math"
                and entry.name in ("sqrt", "isqrt", "pi")
            ):
                return entry.name
    return None


def extended_numeric_return(response):
    """Return what `solution()` returns, read statically, or None outside the fragment."""
    if (
        len(response) > 4096
        or not response.startswith("```python\n")
        or not response.endswith("\n```")
    ):
        return None
    source = response[10:-4]
    if source != extract_program(response):
        return None
    try:
        body = ast.parse(source).body
        if response.isascii() and (ordinary := _numeric_return(source, body)) is not None:
            return ordinary
        import_name = _math_import(body[0]) if body else None
        if import_name:
            body = body[1:]
        if (
            len(body) != 1
            or not isinstance(fn := body[0], ast.FunctionDef)
            or fn.name != "solution"
            or fn.decorator_list
            or getattr(fn, "type_params", ())
            or any(
                (
                    fn.args.args,
                    fn.args.posonlyargs,
                    fn.args.kwonlyargs,
                    fn.args.vararg,
                    fn.args.kwarg,
                )
            )
            or fn.returns is not None
            and (not isinstance(fn.returns, ast.Name) or fn.returns.id not in ("int", "float"))
        ):
            return None
        block = fn.body
        first = int(ast.get_docstring(fn, clean=False) is not None)
        local_import = block[first] if len(block) > first and _math_import(block[first]) else None
        if local_import is not None:
            if import_name is not None:
                return None
            import_name = _math_import(local_import)
            block = block[first + 1 :]
        nodes = list(ast.walk(fn))
        if len(nodes) > 256:
            return None
        local = set()
        for node in nodes:
            if node is fn or node is local_import:
                continue
            if isinstance(node, ast.expr) and not isinstance(node, _EXPRESSIONS):
                return None
            if isinstance(node, ast.stmt) and not isinstance(node, _STATEMENTS):
                return None
            if isinstance(node, ast.Call) and node.keywords:
                return None
            if isinstance(node, ast.Assign) and not all(
                isinstance(t, ast.Name) for t in node.targets
            ):
                return None
            if isinstance(node, ast.AugAssign) and not isinstance(node.target, ast.Name):
                return None
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                if node.id == "__debug__":
                    return None
                local.add(node.id)
        result = _OtherReader(source, local, import_name == "math", import_name).run(block)
        return NonNumericReturn.NONE if result is None else result
    except (_Unsupported, ArithmeticError, KeyError, SyntaxError, ValueError, RecursionError):
        return None
