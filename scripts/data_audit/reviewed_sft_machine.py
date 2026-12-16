"""A small interpreter that evaluates a subset of Python on concrete values, step by step.

The MBPP rules (`reviewed_sft_mbpp_rules`, used by `reviewed_sft.keep_mbpp`) use it to evaluate
a reference solution on a test input without running the code: the interpreter walks the AST
itself, models only pure built-ins, `math` and the common methods of str, list, tuple and dict,
and has fixed limits on work, depth, sizes and integer bits.

Two outcomes are not values: `Fault` (the program would raise a Python error, which is a
verdict) and `Outside` (the program leaves the modelled subset or a limit, so there is no
verdict and the row is kept).
"""

import ast
import builtins
import math
import operator as op
from dataclasses import dataclass

# Limits of the interpreter. Past any of them it gives no verdict (Outside), so a row is kept
# rather than judged on a partial evaluation.
TEXT_MAX = 12_000  # characters of source
TREE_MAX = 1_500  # AST nodes
AST_DEPTH = 96  # AST nesting
SIZE = 512  # items of a collection or characters of a string
WORK = 24_000  # evaluation steps
DEPTH = 16  # call depth and container nesting
INT_BITS = 512  # bits of an integer


class Outside(Exception):
    """No verdict: the program leaves the modelled subset; the argument is a fixed reason name."""


class Fault(Exception):
    """The program would raise this Python error; the argument is the error's class name."""


class Stop(Exception):
    """Control flow signal (`return`, `break`, `continue`) carried up to the enclosing node."""

    def __init__(self, kind, value=None):
        self.kind, self.value = kind, value


@dataclass(eq=False)
class Frame:
    """One scope: its values, the names it binds locally, and the enclosing frame."""

    values: dict
    local: frozenset = frozenset()
    parent: object = None

    def get(self, name):
        """Look a name up through the enclosing frames and the modelled built-ins."""
        if name in self.values:
            return self.values[name]
        if name in self.local:
            raise Fault("unbound_local")
        if self.parent is not None:
            return self.parent.get(name)
        if name in BUILTINS:
            return Builtin(name)
        if name in KNOWN_BUILTIN_NAMES or name.startswith("__"):
            raise Outside("unmodeled_builtin_or_runtime_name")
        raise Fault("unbound_name")


@dataclass(eq=False)
class Function:
    """A user function or lambda with its defining frame, local names and default values."""

    node: object
    closure: Frame
    local: frozenset
    default: dict


@dataclass(frozen=True, eq=False)
class Builtin:
    """A modelled built-in or `math` function, by name."""

    name: str


@dataclass(frozen=True, eq=False)
class MathModule:
    """The value of `import math`."""

    pass


# Value types grouped as the operators and built-ins need them.
SEQ = (str, list, tuple)
CONTAINERS = (list, tuple, dict, set, frozenset)
ITERABLE = (*CONTAINERS, str, range)
NUMBER = (int, float, bool)
VALUE = (*ITERABLE, *NUMBER, type(None), slice)
# Operators, comparisons and built-ins that the interpreter models with the host's own.
BINARY = {
    ast.Add: op.add,
    ast.Sub: op.sub,
    ast.Mult: op.mul,
    ast.Div: op.truediv,
    ast.FloorDiv: op.floordiv,
    ast.Mod: op.mod,
    ast.Pow: op.pow,
    ast.BitAnd: op.and_,
    ast.BitOr: op.or_,
    ast.BitXor: op.xor,
    ast.LShift: op.lshift,
    ast.RShift: op.rshift,
}
UNARY = {ast.UAdd: op.pos, ast.USub: op.neg, ast.Invert: op.invert, ast.Not: op.not_}
COMPARE = {
    ast.Eq: op.eq,
    ast.NotEq: op.ne,
    ast.Lt: op.lt,
    ast.LtE: op.le,
    ast.Gt: op.gt,
    ast.GtE: op.ge,
    ast.Is: op.is_,
    ast.IsNot: op.is_not,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}
BUILTINS = {
    f.__name__: f
    for f in (
        abs,
        bool,
        dict,
        divmod,
        float,
        int,
        len,
        list,
        max,
        min,
        range,
        round,
        set,
        sorted,
        str,
        sum,
        tuple,
    )
}
# Other built-in names exist in Python but are not modelled: using one gives no verdict.
KNOWN_BUILTIN_NAMES = frozenset(vars(builtins))
# Members of `math` that are modelled.
MATH = {
    name: getattr(math, name)
    for name in (
        "ceil",
        "comb",
        "copysign",
        "cos",
        "degrees",
        "fabs",
        "factorial",
        "floor",
        "fmod",
        "gcd",
        "hypot",
        "isclose",
        "isqrt",
        "lcm",
        "log",
        "log2",
        "log10",
        "perm",
        "radians",
        "sin",
        "sqrt",
        "tan",
        "trunc",
    )
}
MATH_CONST = {name: getattr(math, name) for name in ("e", "pi", "tau")}
# Methods that are modelled, per type: all are pure or change only their own object.
METHODS = {
    str: frozenset(
        (
            "capitalize",
            "casefold",
            "count",
            "endswith",
            "find",
            "index",
            "isalnum",
            "isalpha",
            "isdigit",
            "islower",
            "isnumeric",
            "isspace",
            "isupper",
            "join",
            "lower",
            "lstrip",
            "partition",
            "replace",
            "rfind",
            "rindex",
            "rpartition",
            "rsplit",
            "rstrip",
            "split",
            "startswith",
            "strip",
            "swapcase",
            "title",
            "upper",
        )
    ),
    list: frozenset(
        ("append", "copy", "count", "extend", "index", "insert", "pop", "remove", "reverse", "sort")
    ),
    tuple: frozenset(("count", "index")),
    dict: frozenset(("copy", "get", "pop", "setdefault")),
}
# Statements allowed in a function body.
STATEMENTS = (
    ast.Assign,
    ast.AugAssign,
    ast.Break,
    ast.Continue,
    ast.Expr,
    ast.For,
    ast.FunctionDef,
    ast.If,
    ast.Import,
    ast.ImportFrom,
    ast.Pass,
    ast.Return,
    ast.While,
)
# Host errors that become a modelled Python fault.
FAULTS = (ArithmeticError, IndexError, KeyError, TypeError, ValueError)


def parsed(source):
    """Parse source within the size and depth limits, or raise Outside."""
    if len(source) > TEXT_MAX:
        raise Outside("source_bound")
    tree = ast.parse(source)
    pending, count = [(tree, 1)], 0
    while pending:
        node, depth = pending.pop()
        count += 1
        if count > TREE_MAX or depth > AST_DEPTH:
            raise Outside("tree_bound")
        pending.extend((child, depth + 1) for child in ast.iter_child_nodes(node))
    return tree


def names(target):
    """Yield the names bound by an assignment target."""
    if isinstance(target, ast.Name):
        yield target.id
    elif isinstance(target, (ast.List, ast.Tuple)):
        for child in target.elts:
            yield from names(child)
    elif not isinstance(target, ast.Subscript):
        raise Outside("assignment_target")


def scope(body):
    """Yield the names a function body binds, checking that every statement is modelled."""
    for n in body:
        if not isinstance(n, STATEMENTS):
            raise Outside("statement")
        if isinstance(n, ast.FunctionDef):
            yield n.name
        if isinstance(n, (ast.Import, ast.ImportFrom)):
            for alias in n.names:
                yield alias.asname or alias.name
        if isinstance(n, ast.Assign):
            for target in n.targets:
                yield from names(target)
        if isinstance(n, (ast.AugAssign, ast.For)):
            yield from names(n.target)
        if isinstance(n, (ast.If, ast.For, ast.While)):
            yield from scope(n.body)
            yield from scope(n.orelse)


class Machine:
    """Evaluate modelled Python on concrete values within a fixed work budget."""

    def __init__(self):
        self.remaining = WORK
        self.depth = 0

    def charge(self, amount=1):
        """Spend work units; raise Outside when the budget is exhausted."""
        self.remaining -= amount
        if self.remaining < 0:
            raise Outside("work_bound")

    def bound(self, value):
        """Check that a value is of a modelled type and within the size and nesting limits."""

        def visit(x, path):
            """Check one value and, for containers, its items."""
            self.charge()
            t = type(x)
            if t not in VALUE:
                raise Outside("value_type")
            if t is int and x.bit_length() > INT_BITS or t is float and not math.isfinite(x):
                raise Outside("number_bound")
            if t in ITERABLE:
                try:
                    size = len(x)
                except OverflowError:
                    raise Outside("collection_bound") from None
                if size > SIZE:
                    raise Outside("collection_bound")
            if t in CONTAINERS:
                if id(x) in path or len(path) >= DEPTH:
                    raise Outside("nested_bound")
                path += (id(x),)
                for child in x:
                    visit(child, path)
                    if t is dict:
                        visit(x[child], path)
            elif t is slice:
                for child in (x.start, x.stop, x.step):
                    visit(child, path)
            return x

        return visit(value, ())

    def operation(self, fun, *args, **kw):
        """Apply a host function to bounded values; Python errors become Fault."""
        for x in args:
            self.bound(x)
        for x in kw.values():
            self.bound(x)
        try:
            return self.bound(fun(*args, **kw))
        except FAULTS as exc:
            raise Fault(type(exc).__name__) from None

    def arithmetic(self, n, a, b):
        """Apply a binary operator, refusing results that could grow past the limits."""
        if n not in BINARY or type(a) not in VALUE or type(b) not in VALUE:
            raise Outside("binary")
        if n is ast.Pow and (type(a) not in NUMBER or type(b) not in NUMBER or abs(b) > 256):
            raise Outside("exponent_bound")
        if n in (ast.LShift, ast.RShift) and (type(b) not in (int, bool) or abs(b) > INT_BITS):
            raise Outside("shift_bound")
        if n is ast.Mult:
            for seq, times in ((a, b), (b, a)):
                if type(seq) in SEQ and type(times) in (int, bool) and len(seq) * times > SIZE:
                    raise Outside("collection_bound")
        if n is ast.Mod and type(a) is str:
            raise Outside("printf_format")
        return self.operation(BINARY[n], a, b)

    def compare(self, kind, a, b):
        """Apply one comparison; identity tests only against None and booleans."""
        if kind in (ast.Is, ast.IsNot) and not any(type(x) in (bool, type(None)) for x in (a, b)):
            raise Outside("non_singleton_identity")
        if kind not in COMPARE:
            raise Outside("comparison")
        return self.operation(COMPARE[kind], a, b)

    def truth(self, x):
        """Truth value of a modelled value."""
        return self.operation(bool, x)

    def iterable(self, x):
        """Return an iterator over a bounded modelled value."""
        if type(x) not in VALUE:
            raise Outside("iterator")
        self.bound(x)
        try:
            return iter(x)
        except TypeError:
            raise Fault("TypeError") from None

    def assign(self, n, value, f):
        """Bind a value to a name, a tuple or list of targets, or a subscript."""
        if isinstance(n, ast.Name):
            f.values[n.id] = value
        elif isinstance(n, (ast.List, ast.Tuple)) and not any(
            isinstance(i, ast.Starred) for i in n.elts
        ):
            xs = list(self.iterable(value))
            if len(xs) != len(n.elts):
                raise Fault("ValueError")
            for child, x in zip(n.elts, xs):
                self.assign(child, x, f)
        elif isinstance(n, ast.Subscript):
            a, b = self.expr(n.value, f), self.expr(n.slice, f)
            self.store(a, b, value)
        else:
            raise Outside("assignment_target")

    def store(self, a, b, value):
        """Set `a[b] = value` and re-check the bounds of `a`."""
        self.operation(op.setitem, a, b, value)
        self.bound(a)

    def function(self, n, f):
        """Build a Function from a def or lambda, evaluating its defaults."""
        args = n.args
        if isinstance(n, ast.FunctionDef) and (
            n.decorator_list or n.returns or getattr(n, "type_params", ())
        ):
            raise Outside("function_declaration")
        allowed = args.posonlyargs + args.args + args.kwonlyargs
        if any(
            a.annotation is not None for a in [*allowed, *filter(None, (args.vararg, args.kwarg))]
        ):
            raise Outside("function_annotation")
        pos = args.posonlyargs + args.args
        pairs = zip(
            pos[len(pos) - len(args.defaults) :] + args.kwonlyargs, args.defaults + args.kw_defaults
        )
        default = {a.arg: self.expr(x, f) for a, x in pairs if x is not None}
        local = {a.arg for a in [*allowed, *filter(None, (args.vararg, args.kwarg))]}
        if isinstance(n, ast.FunctionDef):
            local.update(scope(n.body))
        # These can change Python's scope or control before the node is reached.
        if any(
            isinstance(x, (ast.NamedExpr, ast.Yield, ast.YieldFrom, ast.Await)) for x in ast.walk(n)
        ):
            raise Outside("binding_or_generator")
        return Function(n, f, frozenset(local), default)

    def invoke(self, fun, args, kw):
        """Call a built-in or a user function with positional and keyword arguments."""
        self.charge()
        if isinstance(fun, Builtin):
            name = fun.name
            if name in ("max", "min", "sorted") and "key" in kw:
                raise Outside("host_callback")
            if (
                name == "round"
                and len(args) > 1
                and (type(args[1]) not in (int, bool) or abs(args[1]) > SIZE)
            ):
                raise Outside("round_bound")
            if name.startswith("math."):
                if name in ("math.comb", "math.factorial", "math.perm") and any(
                    type(x) in (int, bool) and abs(x) > SIZE for x in (*args, *kw.values())
                ):
                    raise Outside("number_bound")
                return self.operation(MATH[name[5:]], *args, **kw)
            return self.operation(BUILTINS[name], *args, **kw)
        if not isinstance(fun, Function):
            raise Outside("call_target")
        if self.depth >= DEPTH:
            raise Outside("call_bound")
        a = fun.node.args
        fixed = a.posonlyargs + a.args
        vals = {p.arg: x for p, x in zip(fixed, args)}
        if a.vararg:
            vals[a.vararg.arg] = tuple(args[len(fixed) :])
        elif len(args) > len(fixed):
            raise Fault("TypeError")
        bindable = {p.arg for p in a.args + a.kwonlyargs}
        extra = {}
        for key, val in kw.items():
            if key in bindable and key not in vals:
                vals[key] = val
            elif key not in bindable and a.kwarg:
                extra[key] = val
            else:
                raise Fault("TypeError")
        if a.kwarg:
            vals[a.kwarg.arg] = extra
        for p in fixed + a.kwonlyargs:
            if p.arg not in vals:
                if p.arg not in fun.default:
                    raise Fault("TypeError")
                vals[p.arg] = fun.default[p.arg]
        f = Frame(vals, fun.local, fun.closure)
        self.depth += 1
        try:
            if isinstance(fun.node, ast.Lambda):
                return self.expr(fun.node.body, f)
            try:
                self.block(fun.node.body, f)
            except Stop as signal:
                if signal.kind == "return":
                    return signal.value
                raise
            return None
        finally:
            self.depth -= 1

    def math_attr(self, name):
        """Return the modelled member of the `math` module with this name."""
        if name in MATH:
            return Builtin(f"math.{name}")
        if name in MATH_CONST:
            return MATH_CONST[name]
        raise Outside("math_member")

    def method(self, obj, name, args, kw):
        """Call a modelled method of str, list, tuple or dict, bounding string growth first."""
        t = type(obj)
        if name not in METHODS.get(t, ()):
            raise Outside("method")
        if name == "sort" and "key" in kw:
            raise Outside("host_callback")
        if t is str:
            self.bound(obj)
            # Restrict expansion before calling the pure built-in string operation.
            if (
                name == "replace"
                and len(args) >= 2
                and type(args[1]) is str
                and len(obj) + (len(obj) + 1) * len(args[1]) > SIZE
            ):
                raise Outside("collection_bound")
            if name == "join" and len(args) == 1 and type(args[0]) in ITERABLE:
                acc = 0
                for s in args[0]:
                    self.charge()
                    if type(s) is not str:
                        raise Fault("TypeError")
                    acc += len(s) + len(obj)
                    if acc - len(obj) > SIZE:
                        raise Outside("collection_bound")
        result = self.operation(getattr(obj, name), *args, **kw)
        self.bound(obj)
        return result

    def arguments(self, n, f):
        """Evaluate the positional and keyword arguments of a call (no unpacking)."""
        if any(isinstance(x, ast.Starred) for x in n.args) or any(
            x.arg is None for x in n.keywords
        ):
            raise Outside("call_unpacking")
        return [self.expr(x, f) for x in n.args], {x.arg: self.expr(x.value, f) for x in n.keywords}

    def comprehension(self, n, f):
        """Evaluate a list, set or dict comprehension."""
        targets = frozenset(name for gen in n.generators for name in names(gen.target))
        if any(gen.is_async for gen in n.generators):
            raise Outside("async")
        env = Frame({}, targets, f)
        if isinstance(n, ast.ListComp):
            out = []
        elif isinstance(n, ast.SetComp):
            out = set()
        else:
            out = {}

        def collect(level, items):
            """Run generator `level` and the ones nested in it, collecting the items."""
            gen = n.generators[level]
            for x in items:
                self.charge()
                self.assign(gen.target, x, env)
                if not all(self.truth(self.expr(test, env)) for test in gen.ifs):
                    continue
                if level + 1 < len(n.generators):
                    collect(level + 1, self.iterable(self.expr(n.generators[level + 1].iter, env)))
                elif isinstance(n, ast.DictComp):
                    self.store(out, self.expr(n.key, env), self.expr(n.value, env))
                elif isinstance(n, ast.SetComp):
                    self.operation(out.add, self.expr(n.elt, env))
                else:
                    out.append(self.expr(n.elt, env))
                if len(out) > SIZE:
                    raise Outside("collection_bound")

        try:
            collect(0, self.iterable(self.expr(n.generators[0].iter, f)))
        except RuntimeError as exc:
            if type(exc) is not RuntimeError:
                raise
            raise Fault("RuntimeError") from None
        return self.bound(out)

    def expr(self, n, f):
        """Evaluate an expression node."""
        self.charge()
        if isinstance(n, ast.Constant):
            return self.bound(n.value)
        if isinstance(n, ast.Name):
            return f.get(n.id)
        if isinstance(n, (ast.List, ast.Tuple, ast.Set)):
            xs = [self.expr(x, f) for x in n.elts]
            return self.operation({ast.List: list, ast.Tuple: tuple, ast.Set: set}[type(n)], xs)
        if isinstance(n, ast.Dict) and None not in n.keys:
            answer = {}
            for k, v in zip(n.keys, n.values):
                self.store(answer, self.expr(k, f), self.expr(v, f))
            return answer
        if isinstance(n, ast.BinOp):
            return self.arithmetic(type(n.op), self.expr(n.left, f), self.expr(n.right, f))
        if isinstance(n, ast.UnaryOp) and type(n.op) in UNARY:
            return self.operation(UNARY[type(n.op)], self.expr(n.operand, f))
        if isinstance(n, ast.Compare):
            a = self.expr(n.left, f)
            for operator, operand in zip(n.ops, n.comparators):
                b = self.expr(operand, f)
                if not self.compare(type(operator), a, b):
                    return False
                a = b
            return True
        if isinstance(n, ast.BoolOp):
            for item in n.values[:-1]:
                x = self.expr(item, f)
                if self.truth(x) != isinstance(n.op, ast.And):
                    return x
            return self.expr(n.values[-1], f)
        if isinstance(n, ast.IfExp):
            return self.expr(n.body if self.truth(self.expr(n.test, f)) else n.orelse, f)
        if isinstance(n, ast.Slice):
            return slice(
                *(self.expr(x, f) if x is not None else None for x in (n.lower, n.upper, n.step))
            )
        if isinstance(n, ast.Subscript):
            return self.operation(op.getitem, self.expr(n.value, f), self.expr(n.slice, f))
        if isinstance(n, ast.Attribute):
            obj = self.expr(n.value, f)
            if isinstance(obj, MathModule):
                return self.math_attr(n.attr)
            raise Outside("attribute")
        if isinstance(n, ast.Call):
            if isinstance(n.func, ast.Attribute):
                obj = self.expr(n.func.value, f)
                if not isinstance(obj, MathModule):
                    if n.func.attr not in METHODS.get(type(obj), ()):
                        raise Outside("method")
                    return self.method(obj, n.func.attr, *self.arguments(n, f))
                callee = self.math_attr(n.func.attr)
            else:
                callee = self.expr(n.func, f)
            return self.invoke(callee, *self.arguments(n, f))
        if isinstance(n, ast.Lambda):
            return self.function(n, f)
        if isinstance(n, (ast.ListComp, ast.SetComp, ast.DictComp)):
            return self.comprehension(n, f)
        raise Outside("expression")

    def block(self, body, f):
        """Execute a list of statements; return and loop control travel as Stop."""
        for n in body:
            self.charge()
            if isinstance(n, ast.FunctionDef):
                f.values[n.name] = self.function(n, f)
            elif isinstance(n, ast.Return):
                raise Stop("return", None if n.value is None else self.expr(n.value, f))
            elif isinstance(n, ast.Assign):
                x = self.expr(n.value, f)
                for target in n.targets:
                    self.assign(target, x, f)
            elif isinstance(n, ast.AugAssign):
                kind = type(n.op)
                if isinstance(n.target, ast.Subscript):
                    a, b = self.expr(n.target.value, f), self.expr(n.target.slice, f)
                    x = self.operation(op.getitem, a, b)
                else:
                    x = self.expr(n.target, f)
                y = self.expr(n.value, f)
                if type(x) in (list, set, dict):
                    if type(x) is list and kind is ast.Add:
                        self.method(x, "extend", [y], {})
                        value = x
                    else:
                        raise Outside("mutable_augassign")
                else:
                    value = self.arithmetic(kind, x, y)
                if isinstance(n.target, ast.Subscript):
                    self.store(a, b, value)
                else:
                    self.assign(n.target, value, f)
            elif isinstance(n, ast.If):
                self.block(n.body if self.truth(self.expr(n.test, f)) else n.orelse, f)
            elif isinstance(n, (ast.For, ast.While)):
                is_for = isinstance(n, ast.For)
                if is_for:
                    items = self.iterable(self.expr(n.iter, f))
                while True:
                    self.charge()
                    if is_for:
                        try:
                            x = next(items)
                        except StopIteration:
                            self.block(n.orelse, f)
                            break
                        except RuntimeError:
                            raise Fault("RuntimeError") from None
                        self.assign(n.target, x, f)
                    elif not self.truth(self.expr(n.test, f)):
                        self.block(n.orelse, f)
                        break
                    try:
                        self.block(n.body, f)
                    except Stop as signal:
                        if signal.kind == "break":
                            break
                        if signal.kind == "continue":
                            continue
                        raise
            elif isinstance(n, ast.Break):
                raise Stop("break")
            elif isinstance(n, ast.Continue):
                raise Stop("continue")
            elif isinstance(n, ast.Expr):
                self.expr(n.value, f)
            elif isinstance(n, ast.Import) and all(x.name == "math" for x in n.names):
                for x in n.names:
                    f.values[x.asname or x.name] = MathModule()
            elif isinstance(n, ast.ImportFrom) and n.module == "math" and n.level == 0:
                for x in n.names:
                    f.values[x.asname or x.name] = self.math_attr(x.name)
            elif isinstance(n, (ast.Import, ast.ImportFrom)):
                raise Outside("import")
            elif not isinstance(n, ast.Pass):
                raise Outside("statement")
