"""An interpreter for the small numeric subset of Python that TinyGSM solutions are written in.

`tiny(source)` evaluates a `def solution():` made of assignments, arithmetic, `if`, `for` over
ranges and lists, and a few built-ins, on Python numbers or, with `exact=True`, on exact
fractions read from the literals' source text. It walks the AST itself and never runs the code.
It is one of the independent readers that `reviewed_sft_tiny_returns`, `_tinygsm_static` and
the TinyGSM semantic checks compare.
"""

import ast
import math
import operator as op
from fractions import Fraction


class Unresolved(Exception):
    """No verdict: the program leaves the subset or a limit."""

    pass


class Fault(Exception):
    """The program would raise an error (division by zero, empty min...)."""

    pass


class Returned(Exception):
    """Carries the value of a `return` statement up to `tiny`."""

    def __init__(self, value):
        self.value = value


# Operators and built-ins of the subset.
BIN = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.FloorDiv: op.floordiv,
    ast.Mod: op.mod,
    ast.Pow: op.pow,
}
CMP = {
    ast.Eq: op.eq,
    ast.NotEq: op.ne,
    ast.Lt: op.lt,
    ast.LtE: op.le,
    ast.Gt: op.gt,
    ast.GtE: op.ge,
}
BUILTINS = {"abs", "int", "float", "round", "min", "max", "sum", "len", "range"}
# AST node types allowed in a solution body.
COMMON = (ast.Expr, ast.Constant, ast.BinOp, ast.UnaryOp, ast.UAdd, ast.USub, *BIN)
TINY = (
    *COMMON,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.Assign,
    ast.AugAssign,
    ast.Return,
    ast.If,
    ast.IfExp,
    ast.Compare,
    *CMP,
    ast.BoolOp,
    ast.And,
    ast.Or,
    ast.Not,
    ast.Call,
    ast.For,
    ast.Pass,
    ast.List,
    ast.Tuple,
    ast.Subscript,
)


def magnitude(value):
    """Check that a value is of a modelled type and of bounded size."""
    if type(value) is int:
        if value.bit_length() > 1024:
            raise Unresolved("integer_bound")
    elif type(value) is Fraction:
        if max(value.numerator.bit_length(), value.denominator.bit_length()) > 1024:
            raise Unresolved("fraction_bound")
    elif type(value) not in (float, bool, tuple, type(None)):
        raise Unresolved("value_type")
    return value


def number(value):
    """Check that a value is an int, float or Fraction."""
    if type(value) not in (int, float, Fraction):
        raise Unresolved("not_numeric_operand")
    return value


def arithmetic(operator, lhs, rhs):
    """Apply a binary operator within the size limits."""
    number(lhs)
    number(rhs)
    if operator is ast.Pow:
        if abs(rhs) > 64 or (type(rhs) is Fraction and rhs.denominator != 1):
            raise Unresolved("power_bound")
        if type(rhs) is Fraction:
            rhs = rhs.numerator
        if type(lhs) is int and type(rhs) is int and rhs > 0 and lhs.bit_length() * rhs > 1024:
            raise Unresolved("integer_bound")
    try:
        result = BIN[operator](lhs, rhs)
    except ZeroDivisionError:
        raise Fault("zero_division") from None
    except OverflowError:
        raise Fault("overflow") from None
    return magnitude(result)


class Interpreter:
    """Evaluate the subset with a fixed step budget; lists and ranges become tuples."""

    def __init__(self, source, exact=False, locals_=()):
        self.lines = source.encode("utf-8").split(b"\n") if exact else ()
        self.exact = exact
        self.locals = locals_
        self.env = {}
        self.fuel = 2048

    def step(self):
        """Spend one step of the budget."""
        self.fuel -= 1
        if self.fuel < 0:
            raise Unresolved("step_bound")

    def expr(self, node):
        """Evaluate an expression node."""
        self.step()
        if isinstance(node, ast.Constant):
            value = node.value
            if type(value) in (bool, type(None)):
                return value
            if not self.exact or type(value) is int:
                return magnitude(number(value) if not self.exact else Fraction(value))
            if type(value) is not float or node.lineno != node.end_lineno:
                raise Unresolved("literal_type")
            literal = self.lines[node.lineno - 1][node.col_offset : node.end_col_offset]
            if len(literal) > 64:
                raise Unresolved("literal_bound")
            try:
                parts = literal.lower().rsplit(b"e", 1)
                if len(parts) == 2 and abs(int(parts[1])) > 300:
                    raise Unresolved("literal_bound")
                return magnitude(Fraction(literal.decode("ascii").replace("_", "")))
            except ValueError:
                raise Unresolved("literal_type") from None
        if isinstance(node, ast.Name):
            if node.id not in self.env:
                raise Unresolved("unbound_name")
            return self.env[node.id]
        if isinstance(node, ast.BinOp):
            return arithmetic(type(node.op), self.expr(node.left), self.expr(node.right))
        if isinstance(node, ast.UnaryOp):
            value = self.expr(node.operand)
            if isinstance(node.op, ast.Not):
                return not value
            value = number(value)
            return value if isinstance(node.op, ast.UAdd) else -value
        if isinstance(node, ast.IfExp):
            return self.expr(node.body if self.expr(node.test) else node.orelse)
        if isinstance(node, ast.Compare):
            lhs = number(self.expr(node.left))
            for operator, right in zip(node.ops, node.comparators):
                rhs = number(self.expr(right))
                if not CMP[type(operator)](lhs, rhs):
                    return False
                lhs = rhs
            return True
        if isinstance(node, ast.BoolOp):
            for child in node.values[:-1]:
                value = self.expr(child)
                if bool(value) == isinstance(node.op, ast.Or):
                    return value
            return self.expr(node.values[-1])
        if isinstance(node, ast.Call):
            if (
                self.exact
                or not isinstance(node.func, ast.Name)
                or node.keywords
                or node.func.id not in BUILTINS
                or node.func.id in self.locals
                or any(isinstance(x, ast.Starred) for x in node.args)
            ):
                raise Unresolved("call")
            return self.call(node.func.id, [self.expr(child) for child in node.args])
        if isinstance(node, (ast.List, ast.Tuple)):
            if len(node.elts) > 128:
                raise Unresolved("collection_bound")
            # Collections are tuples here; arithmetic and comparison on them are not modelled.
            return tuple(map(self.expr, node.elts))
        if isinstance(node, ast.Subscript):
            seq = self.expr(node.value)
            index = self.expr(node.slice)
            if type(seq) is not tuple or type(index) is not int:
                raise Unresolved("index")
            try:
                return seq[index]
            except IndexError:
                raise Fault("index") from None
        raise Unresolved("expression")

    def call(self, name, args):
        """Evaluate a call of a modelled built-in."""
        if name == "len" and len(args) == 1 and type(args[0]) is tuple:
            return len(args[0])
        if name == "range" and 1 <= len(args) <= 3 and all(type(v) is int for v in args):
            if any(abs(v) > 1_000_000 for v in args):
                raise Unresolved("range_bound")
            if len(args) == 3 and args[2] == 0:
                raise Fault("range_step")
            r = range(*args)
            if len(r) > 128:
                raise Unresolved("range_bound")
            return tuple(r)
        if name == "sum" and 1 <= len(args) <= 2 and type(args[0]) is tuple:
            start = number(args[1]) if len(args) == 2 else 0
            try:
                return magnitude(sum(map(number, args[0]), start))
            except OverflowError:
                raise Fault("overflow") from None
        if name in ("min", "max"):
            if len(args) < 2:
                if not args or type(args[0]) is not tuple:
                    raise Unresolved("call_signature")
                seq = args[0]
            else:
                seq = args
            if not seq:
                raise Fault("empty_collection")
            return (min if name == "min" else max)(map(number, seq))
        if name == "round" and 1 <= len(args) <= 2:
            if len(args) == 2 and (type(args[1]) is not int or abs(args[1]) > 100):
                raise Unresolved("round_bound")
            try:
                return magnitude(round(number(args[0]), *args[1:]))
            except (ValueError, OverflowError):
                raise Fault("nonfinite_conversion") from None
        if name in ("abs", "int", "float") and len(args) == 1:
            try:
                return magnitude({"abs": abs, "int": int, "float": float}[name](number(args[0])))
            except OverflowError:
                raise Fault("overflow") from None
            except ValueError:
                raise Fault("nonfinite_conversion") from None
        raise Unresolved("call_signature")

    def block(self, stmts):
        """Execute statements; a `return` raises Returned."""
        for stmt in stmts:
            self.step()
            if isinstance(stmt, ast.Return):
                raise Returned(self.expr(stmt.value) if stmt.value is not None else None)
            if isinstance(stmt, ast.Assign):
                if len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name):
                    raise Unresolved("assignment")
                self.env[stmt.targets[0].id] = self.expr(stmt.value)
            elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
                self.env[stmt.target.id] = arithmetic(
                    type(stmt.op), self.expr(stmt.target), self.expr(stmt.value)
                )
            elif isinstance(stmt, ast.If):
                self.block(stmt.body if self.expr(stmt.test) else stmt.orelse)
            elif isinstance(stmt, ast.For) and isinstance(stmt.target, ast.Name):
                seq = self.expr(stmt.iter)
                if type(seq) is not tuple:
                    raise Unresolved("iteration")
                for value in seq:
                    self.step()
                    self.env[stmt.target.id] = value
                    self.block(stmt.body)
                self.block(stmt.orelse)
            elif isinstance(stmt, ast.Expr):
                self.expr(stmt.value)
            elif not isinstance(stmt, ast.Pass):
                raise Unresolved("statement")


def parse(source, mode):
    """Parse at most 8192 characters of source, or raise Unresolved."""
    if len(source) > 8192 or "\r" in source:
        raise Unresolved("source_bound")
    try:
        return ast.parse(source, mode=mode)
    except (SyntaxError, ValueError, RecursionError):
        raise Unresolved("syntax") from None


def tiny_source(source):
    """Check that the source is one plain `solution()` in the subset; return its body and locals."""
    tree = parse(source, "exec")
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.FunctionDef):
        raise Unresolved("module_shape")
    fn = tree.body[0]
    annotation = fn.returns
    known_annotation = annotation is None or (
        isinstance(annotation, ast.Name) and annotation.id in {"int", "float", "bool"}
    )
    if (
        fn.name != "solution"
        or fn.decorator_list
        or getattr(fn, "type_params", ())
        or not known_annotation
        or any(
            (fn.args.posonlyargs, fn.args.args, fn.args.kwonlyargs, fn.args.vararg, fn.args.kwarg)
        )
    ):
        raise Unresolved("entry_shape")
    stmts = fn.body[1:] if ast.get_docstring(fn, clean=False) is not None else fn.body
    locals_ = set()
    count = 0
    for stmt in stmts:
        for item in ast.walk(stmt):
            count += 1
            if count > 768 or not isinstance(item, TINY):
                raise Unresolved("program_ast")
            if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Store):
                locals_.add(item.id)
    return stmts, locals_


def tiny(source, exact=False, parsed=None):
    """Return the value of `solution()` (None when it falls off the end)."""
    stmts, locals_ = tiny_source(source) if parsed is None else parsed
    machine = Interpreter(source, exact, locals_)
    try:
        machine.block(stmts)
    except Returned as ret:
        return ret.value
    return None


def numeric_status(computation, *args, **kwargs):
    """Run a computation and return (status, detail, value) instead of raising."""
    try:
        value = computation(*args, **kwargs)
    except Unresolved as error:
        return "unresolved", error.args[0], None
    except Fault as error:
        return "fault", error.args[0], None
    except (ArithmeticError, RecursionError):
        return "unresolved", "numeric_or_recursion_bound", None
    if type(value) is float and not math.isfinite(value):
        return "fault", "nonfinite_return", None
    if type(value) in (int, float, Fraction):
        return "numeric", "finite", value
    return "nonnumeric", type(value).__name__, value
