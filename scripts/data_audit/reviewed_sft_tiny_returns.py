"""Find TinyGSM `solution()` functions that cannot return a number, without running them.

The evaluation reads a number from the value `solution()` returns. `interface_reason` (called by
`reviewed_sft.tinygsm_reason`) rejects a solution when two independent static models agree that
every normal path returns a value that `float()` cannot convert: a container, None, or a
non-numeric string. The models are an abstract pass over the function (`Analysis`) and the
concrete interpreter of `reviewed_sft_machine`; when either one cannot decide, the row is kept.
`finite_concordant` (used by `_tinygsm_static`) returns the number when the two agree on it.
"""

import ast
import math
from copy import copy

from .reviewed_sft_machine import Fault, Frame, Machine, Outside
from .reviewed_sft_tiny_numeric import numeric_status, tiny

# Built-ins the abstract pass understands; constructors always give a non-numeric value.
CALLS = frozenset(
    {
        "abs",
        "bool",
        "dict",
        "float",
        "int",
        "len",
        "list",
        "max",
        "min",
        "range",
        "round",
        "set",
        "sorted",
        "str",
        "sum",
        "tuple",
    }
)
CONTAINERS = (ast.List, ast.Tuple, ast.Set, ast.Dict)
CONSTRUCTORS = frozenset({"dict", "list", "range", "set", "sorted", "tuple"})
# Syntax the abstract pass accepts; anything else abstains.
EXPR = (ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.Subscript, ast.Slice)
OPS = (ast.operator, ast.unaryop, ast.boolop, ast.cmpop, ast.Load)
SYNTAX = (
    ast.arguments,
    ast.Name,
    ast.Store,
    ast.Constant,
    ast.Call,
    ast.IfExp,
    *CONTAINERS,
    *EXPR,
    *OPS,
    ast.Return,
    ast.Assign,
    ast.AugAssign,
    ast.If,
    ast.For,
    ast.Expr,
    ast.Pass,
)


class Abstain(Exception):
    """No verdict: unsupported syntax, scope, or a resource limit."""


def joined(a, b):
    """Merge two abstract environments at a control-flow join (None means unreachable)."""
    if a is None or b is None:
        return a if b is None else b
    return {k: a[k] and b[k] for k in a.keys() & b.keys()}


class Analysis:
    """Abstract pass over a function: True means certainly a non-numeric built-in value."""

    def __init__(self, fn):
        """Check the function's syntax subset and size and collect the names it assigns."""
        self.stores = set()
        for i, n in enumerate(ast.walk(fn)):
            if i >= 768:
                raise Abstain("ast_bound")
            if n is not fn and not isinstance(n, SYNTAX):
                raise Abstain("syntax_subset")
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                self.stores.add(n.id)
        self.fuel = 4096
        self.has_return = False
        self.return_types_fixed = True

    def step(self):
        """Spend one unit of the analysis budget."""
        self.fuel -= 1
        if self.fuel < 0:
            raise Abstain("analysis_bound")

    def expr(self, n, env):
        """Return True when the expression certainly evaluates to a non-numeric built-in."""
        self.step()
        if isinstance(n, ast.Name):
            if n.id not in env:
                raise Abstain("possibly_unbound")
            return env[n.id]
        if isinstance(n, ast.Constant):
            return n.value is None or type(n.value) is complex
        if isinstance(n, ast.Call):
            if (
                not isinstance(n.func, ast.Name)
                or n.func.id not in CALLS
                or n.func.id in self.stores
                or n.keywords
            ):
                raise Abstain("call")
            for arg in n.args:
                self.expr(arg, env)
            return n.func.id in CONSTRUCTORS
        if isinstance(n, ast.IfExp):
            self.expr(n.test, env)
            left, right = self.expr(n.body, env), self.expr(n.orelse, env)
            return left and right
        if isinstance(n, (*CONTAINERS, *EXPR)):
            if isinstance(n, ast.Dict) and None in n.keys:
                raise Abstain("unpacking")
            for child in ast.iter_child_nodes(n):
                if not isinstance(child, OPS):
                    self.expr(child, env)
            return isinstance(n, CONTAINERS)
        raise Abstain("expression")

    def block(self, stmts, env):
        """Analyse statements; return the environment after them, or None after a return."""
        for n in stmts:
            self.step()
            if isinstance(n, ast.Return):
                fixed = n.value is None or self.expr(n.value, env)
                self.has_return = True
                self.return_types_fixed &= fixed
                return None
            if isinstance(n, ast.Assign) and all(isinstance(t, ast.Name) for t in n.targets):
                v = self.expr(n.value, env)
                for t in n.targets:
                    env[t.id] = v
            elif isinstance(n, ast.AugAssign) and isinstance(n.target, ast.Name):
                self.expr(n.target, env)
                self.expr(n.value, env)
                env[n.target.id] = False
            elif isinstance(n, ast.If):
                self.expr(n.test, env)
                env = joined(self.block(n.body, env.copy()), self.block(n.orelse, env))
                if env is None:
                    return None
            elif isinstance(n, ast.For) and isinstance(n.target, ast.Name):
                self.expr(n.iter, env)
                # Join the empty iteration path with possible subsequent completed
                # iterations. Never infer the loop target was actually assigned.
                reach = env
                while True:
                    iteration = reach.copy()
                    iteration[n.target.id] = False
                    nxt = joined(env, self.block(n.body, iteration))
                    if nxt == reach:
                        break
                    reach = nxt
                env = self.block(n.orelse, reach.copy())
                if env is None:
                    return None
            elif isinstance(n, ast.Expr):
                self.expr(n.value, env)
            elif not isinstance(n, ast.Pass):
                raise Abstain("statement")
        return env


class StringAnalysis(Analysis):
    """The same pass, also counting non-numeric string constants as non-numeric."""

    def expr(self, n, env):
        """Treat a string constant that `float()` rejects as non-numeric."""
        if isinstance(n, ast.Constant) and type(n.value) is str:
            self.step()
            try:
                float(n.value)
            except ValueError:
                return True
            return False
        return super().expr(n, env)


def closed_entry(source, fn, standalone):
    """True when `solution()` is the whole program, plain, and takes no parameters."""
    annotation = fn.returns
    return (
        standalone
        and len(source) <= 8192
        and type(fn) is ast.FunctionDef
        and fn.name == "solution"
        and not fn.decorator_list
        and not getattr(fn, "type_params", ())
        and (
            annotation is None
            or isinstance(annotation, ast.Name)
            and annotation.id in {"int", "float", "bool"}
        )
        and not any(
            (fn.args.args, fn.args.posonlyargs, fn.args.kwonlyargs, fn.args.vararg, fn.args.kwarg)
        )
    )


def normal_return(fn):
    """Return the value of `solution()` computed by the concrete interpreter."""
    if fn.returns is not None:
        fn = copy(fn)
        fn.returns = None
    frame, machine = Frame({}), Machine()
    return machine.invoke(machine.function(fn, frame), [], {})


def float_coercion_kind(val):
    """Classify what `float(val)` does: finite, nonfinite, noncoercible, overflow, unresolved."""
    t = type(val)
    if t in (list, tuple, dict, set, frozenset, range, type(None)):
        return "noncoercible"
    if t in (int, float, bool, str, bytes):
        try:
            return "finite" if math.isfinite(float(val)) else "nonfinite"
        except ValueError:
            return "noncoercible"
        except OverflowError:
            return "coercion_overflow"
    return "unresolved"


def concrete(fn):
    """Classify the value of `solution()` from the concrete interpreter, or why it has none."""
    try:
        val = normal_return(fn)
    except Outside as e:
        return "unresolved:" + e.args[0]
    except (Fault, ArithmeticError, RuntimeError, RecursionError):
        return "unresolved:runtime_or_value_bound"
    tag = float_coercion_kind(val)
    return f"noncoercible:{type(val).__name__}" if tag == "noncoercible" else tag


def finite_concordant(source, fn, standalone):
    """Return a numeric builtin only when two bounded AST models agree exactly."""
    if not closed_entry(source, fn, standalone):
        return None
    status, _, primary = numeric_status(tiny, source)
    if not (status == "numeric" or status == "nonnumeric" and type(primary) is bool):
        return None
    try:
        if math.isfinite(float(primary)):
            value = normal_return(fn)
            if type(value) is type(primary) and value == primary:
                return value
    except (Outside, Fault, ArithmeticError, RecursionError, RuntimeError):
        return None
    return None


# Pure built-ins allowed in the straight-line prefix read by `returned_local`.
PREFIX_CALLS = frozenset({"abs", "int", "max", "min", "round", "sum"})
PURE_EXPR = (
    ast.Constant,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.IfExp,
    ast.Subscript,
    ast.Slice,
    *CONTAINERS,
    ast.Load,
    ast.operator,
    ast.unaryop,
    ast.boolop,
    ast.cmpop,
)


def pure_local_expr(expr, bound, locals_):
    """True when an expression uses only bound locals, literals and a few pure built-ins."""
    pending = [expr]
    while pending:
        node = pending.pop()
        if isinstance(node, ast.Call):
            if (
                not isinstance(node.func, ast.Name)
                or node.func.id not in PREFIX_CALLS
                or node.func.id in locals_
                or node.keywords
            ):
                return False
            pending.extend(node.args)
        elif isinstance(node, ast.Name):
            if node.id not in bound:
                return False
        elif isinstance(node, PURE_EXPR):
            pending.extend(ast.iter_child_nodes(node))
        else:
            return False
    return True


def literal_kind(node):
    """Return 'container' or 'none' for a literal container or None, else None."""
    if isinstance(node, CONTAINERS):
        return "container"
    if node is None or isinstance(node, ast.Constant) and node.value is None:
        return "none"
    return None


def returned_local(fn):
    """True when a straight-line body returns a local bound to a container or None."""
    body = fn.body[int(ast.get_docstring(fn, clean=False) is not None) :]
    if (
        not body
        or not isinstance(final := body[-1], ast.Return)
        or not isinstance(final.value, ast.Name)
    ):
        return False
    prefix = body[:-1]
    if any(
        not isinstance(stmt, ast.Assign)
        or len(stmt.targets) != 1
        or not isinstance(stmt.targets[0], ast.Name)
        for stmt in prefix
    ):
        return False
    locals_ = {stmt.targets[0].id for stmt in prefix}
    binding = {}
    for stmt in prefix:
        value = stmt.value
        if not pure_local_expr(value, binding, locals_):
            return False
        binding[stmt.targets[0].id] = (
            binding.get(value.id) if isinstance(value, ast.Name) else literal_kind(value)
        )
    return binding.get(final.value.id) is not None


def all_normal_paths(fn, analysis_type):
    """True when the pass finds a return and all returns are non-numeric."""
    try:
        analysis = analysis_type(fn)
        analysis.block(fn.body, {})
    except (Abstain, RecursionError):
        return False
    return analysis.has_return and analysis.return_types_fixed


def interface_reason(source, fn, standalone):
    """Return 'tiny_dual_noncoercible' (or another reason) when no number can be returned."""
    if not closed_entry(source, fn, standalone):
        return None
    if returned_local(fn):
        return "tiny_returned_local_noncoercible"
    tag = None
    if all_normal_paths(fn, Analysis):
        tag = concrete(fn)
        if tag.startswith("noncoercible:"):
            return "tiny_dual_noncoercible"
    start = int(ast.get_docstring(fn, clean=False) is not None)
    if any(
        type(n) is ast.Constant
        and type(n.value) is str
        and float_coercion_kind(n.value) == "noncoercible"
        for stmt in fn.body[start:]
        for n in ast.walk(stmt)
    ) and all_normal_paths(fn, StringAnalysis):
        if tag is None:
            tag = concrete(fn)
        if tag == "noncoercible:str":
            return "tiny_dual_noncoercible"
    # A third agreement: the numeric model of `reviewed_sft_tiny_numeric` (which represents
    # lists and ranges as tuples) and the concrete interpreter both see a container or None.
    state, _, value = numeric_status(tiny, source)
    if state != "nonnumeric" or type(value) not in (tuple, type(None)):
        return None
    if tag is None:
        tag = concrete(fn)
    if tag == "unresolved:collection_bound" and start:
        fn = copy(fn)
        fn.body = fn.body[1:]
        tag = concrete(fn)
    wanted = (
        ("noncoercible:tuple", "noncoercible:list", "noncoercible:range")
        if type(value) is tuple
        else ("noncoercible:NoneType",)
    )
    if tag in wanted and float_coercion_kind(value) == "noncoercible":
        return "tiny_dual_noncoercible"
    return None
