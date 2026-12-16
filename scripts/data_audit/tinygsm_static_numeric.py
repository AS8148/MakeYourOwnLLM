"""Read the number a small TinyGSM `solution()` returns, both as a float and as an exact value.

`numeric_return` walks straight-line code (assignments, `if`, `return`, arithmetic, `round`,
`min`, `max`, `math.ceil/floor`) and keeps two values for each expression: `actual`, what
Python's floats would give, and `ideal`, the exact rational value of the decimal literals as
written. A branch or a min/max whose outcome differs between the two gives no result. It also
records whether the result was computed or is a hard-coded literal. `tinygsm_static_other`
extends it; nothing is executed.
"""

import ast
import math
import operator
import re
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class NumericReturn:
    """The returned value as Python computes it, its exact value, and whether it was computed."""

    actual: int | float
    ideal: Fraction
    computed: bool = False


class _Unsupported(Exception):
    """No result: the code leaves the fragment or a limit."""

    pass


# Largest magnitude accepted, so float and exact arithmetic stay comparable and bounded.
_LIMIT = 2**42
# Operators and functions of the fragment.
_BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_COMPARE = {
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
}
_BUILTINS = {"abs": abs, "int": int, "round": round}
_MATH = {"ceil": math.ceil, "floor": math.floor}
# A decimal float literal; group 1 is its exponent.
_DECIMAL = re.compile(r"[0-9.]{1,24}(?:[eE]([+-]?[0-9]{1,2}))?", re.ASCII)


def _number(actual, ideal, computed=False):
    """Build a NumericReturn after checking that both values are of bounded size."""
    if not abs(actual) <= _LIMIT:
        raise _Unsupported
    ideal = Fraction(ideal)
    if abs(ideal) > _LIMIT or ideal.denominator.bit_length() > 192:
        raise _Unsupported
    return NumericReturn(actual, ideal, computed)


def _binary(op, a, b):
    """Apply a binary operator to both values; identity steps keep the 'computed' flag."""
    func = _BINARY.get(type(op))
    if func is None or (
        type(op) is ast.Pow and not (0 <= b.actual == b.ideal <= 12 and type(b.actual) is int)
    ):
        raise _Unsupported
    actual, ideal = func(a.actual, b.actual), func(a.ideal, b.ideal)
    # An identity operation does not make a hard-coded result computed. Ignore
    # dataflow through operands erased by zero multiplication and zero powers.
    match op:
        case ast.Add() if a.actual == a.ideal == 0:
            computed = b.computed
        case ast.Add() | ast.Sub() if b.actual == b.ideal == 0:
            computed = a.computed
        case ast.Mult() if a.actual == a.ideal == 0 or b.actual == b.ideal == 0:
            computed = False
        case ast.Mult() if a.actual == a.ideal == 1:
            computed = b.computed
        case ast.Mult() | ast.Div() | ast.FloorDiv() | ast.Pow() if (
            b.actual == b.ideal == 1 and actual == a.actual and ideal == a.ideal
        ):
            computed = a.computed
        case ast.Pow() if b.actual == b.ideal == 0:
            computed = False
        case _:
            computed = True
    return _number(actual, ideal, computed)


class _Reader:
    """Evaluate the fragment on (float, exact) pairs."""

    def __init__(self, source, local, math_module):
        self.source = source
        self.local = local
        self.math_module = math_module
        self.env = {}

    def compare(self, node):
        """Evaluate a condition; it must have the same outcome on both values."""
        match node:
            case ast.Constant(value=x) if type(x) is bool:
                return x
            case ast.UnaryOp(op=ast.Not(), operand=x):
                return not self.compare(x)
            case ast.Compare(left=a, ops=ops, comparators=rest):
                left = self.expr(a)
                for op, rhs in zip(ops, rest):
                    right = self.expr(rhs)
                    func = _COMPARE.get(type(op))
                    if func is None:
                        raise _Unsupported
                    actual = func(left.actual, right.actual)
                    if actual != func(left.ideal, right.ideal):
                        raise _Unsupported  # Precision-dependent branch.
                    if not actual:
                        return False
                    left = right
                return True
        raise _Unsupported

    def expr(self, node):
        """Evaluate an expression to a NumericReturn."""
        match node:
            case ast.Constant(value=x) if type(x) is int:
                return _number(x, x)
            case ast.Constant(value=x) if type(x) is float:
                # AST float values have already been rounded. Read the decimal
                # spelling as the corresponding exact mathematical quantity.
                text = ast.get_source_segment(self.source, node).replace("_", "")
                if not (match := _DECIMAL.fullmatch(text)) or abs(int(match[1] or 0)) > 24:
                    raise _Unsupported
                return _number(x, text)
            case ast.Name(id=name):
                return self.env[name]
            case ast.UnaryOp(op=(ast.UAdd() | ast.USub()) as op, operand=x):
                value = self.expr(x)
                return (
                    value
                    if type(op) is ast.UAdd
                    else _number(-value.actual, -value.ideal, value.computed)
                )
            case ast.BinOp(left=a, op=op, right=b):
                return _binary(op, self.expr(a), self.expr(b))
            case ast.IfExp(test=test, body=yes, orelse=no):
                return self.expr(yes if self.compare(test) else no)
            case ast.Call(func=ast.Name(id=name), args=args, keywords=[]) if name not in self.local:
                if name in ("min", "max") and len(args) >= 2:
                    values = [self.expr(arg) for arg in args]
                    select = min if name == "min" else max
                    actual = select(values, key=lambda v: v.actual)
                    ideal = select(values, key=lambda v: v.ideal)
                    if actual is not ideal:
                        raise _Unsupported  # Precision-dependent selection.
                    return _number(
                        actual.actual,
                        actual.ideal,
                        actual.computed or any(v.ideal != ideal.ideal for v in values),
                    )
                if name in _BUILTINS:
                    return self.apply(name, _BUILTINS[name], args)
            case ast.Call(
                func=ast.Attribute(value=ast.Name(id="math"), attr=name), args=args, keywords=[]
            ) if self.math_module and "math" not in self.local and name in _MATH:
                return self.apply(name, _MATH[name], args)
        raise _Unsupported

    def apply(self, name, func, args):
        """Apply abs, int, round, math.ceil or math.floor to both values."""
        if len(args) == 1:
            value = self.expr(args[0])
            actual, ideal = func(value.actual), func(value.ideal)
        elif name == "round" and len(args) == 2:
            value, digits = (self.expr(arg) for arg in args)
            if type(digits.actual) is not int or not -8 <= digits.actual == digits.ideal <= 12:
                raise _Unsupported
            actual, ideal = round(value.actual, digits.actual), round(value.ideal, digits.actual)
        else:
            raise _Unsupported
        return _number(actual, ideal, value.computed or ideal != value.ideal)

    def run(self, block):
        """Execute a block; return the value of the first `return` reached, or None."""
        for stmt in block:
            match stmt:
                case ast.Pass():
                    continue
                case ast.Assign(targets=[ast.Name(id=name)], value=value):
                    self.env[name] = self.expr(value)
                case ast.AugAssign(target=ast.Name(id=name), op=op, value=value):
                    self.env[name] = _binary(op, self.env[name], self.expr(value))
                case ast.If(test=test, body=yes, orelse=no):
                    outcome = self.run(yes if self.compare(test) else no)
                    if outcome is not None:
                        return outcome
                case ast.Return(value=value):
                    return self.expr(value)
                case _:
                    raise _Unsupported
        return None


def numeric_return(response):
    """Interpret selected statements; return no result outside the finite fragment."""
    if (
        len(response) > 4096
        or not response.isascii()
        or not response.startswith("```python\n")
        or not response.endswith("\n```")
    ):
        return None
    source = response[10:-4]
    try:
        body = ast.parse(source).body
    except (SyntaxError, ValueError, RecursionError):
        return None
    return _numeric_return(source, body)


def _numeric_return(source, body):
    """Check that the module is one plain `solution()` in the fragment, then evaluate it."""
    try:
        math_module = bool(
            body
            and isinstance(body[0], ast.Import)
            and len(body[0].names) == 1
            and body[0].names[0].name == "math"
            and body[0].names[0].asname is None
        )
        if math_module:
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
            and not isinstance(fn.returns, ast.Name)
            or fn.returns is not None
            and fn.returns.id not in ("int", "float")
        ):
            return None
        block = fn.body[int(ast.get_docstring(fn, clean=False) is not None) :]
        nodes = list(ast.walk(fn))
        if len(nodes) > 256:
            return None
        local = set()
        # Validate statement shape even off the taken branch. Python decides
        # local binding at compile time, and some ASTs cannot compile at all.
        allowed = (ast.FunctionDef, ast.Return, ast.If, ast.Assign, ast.AugAssign, ast.Pass)
        expressions = (
            ast.Constant,
            ast.Name,
            ast.UnaryOp,
            ast.BinOp,
            ast.Compare,
            ast.IfExp,
            ast.Call,
            ast.Attribute,
        )
        docstring = fn.body[0] if len(block) < len(fn.body) else None
        for node in nodes:
            if node is fn or node is docstring:
                continue
            if isinstance(node, ast.expr) and not isinstance(node, expressions):
                return None
            if isinstance(node, ast.Call) and node.keywords:
                return None
            if isinstance(node, ast.stmt) and (
                not isinstance(node, allowed) or isinstance(node, ast.FunctionDef)
            ):
                return None
            if isinstance(node, ast.Assign) and (
                len(node.targets) != 1 or not isinstance(node.targets[0], ast.Name)
            ):
                return None
            if isinstance(node, ast.AugAssign) and not isinstance(node.target, ast.Name):
                return None
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                if node.id == "__debug__":
                    return None
                local.add(node.id)
        return _Reader(source, local, math_module).run(block)
    except (_Unsupported, ArithmeticError, KeyError, SyntaxError, ValueError, RecursionError):
        return None
