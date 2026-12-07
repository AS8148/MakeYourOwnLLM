"""Corroborate normally returned built-ins without executing a TinyGSM program.

Port of the local-return, incremental and residual return-contract proof receipts.
"""

import ast
from copy import copy
import math

from .reviewed_sft_machine import Fault, Frame, Machine, Outside
from .reviewed_sft_tiny_numeric import numeric_status, tiny


CALLS = frozenset({'abs', 'bool', 'dict', 'float', 'int', 'len', 'list', 'max', 'min',
                   'range', 'round', 'set', 'sorted', 'str', 'sum', 'tuple'})
CONTAINERS = (ast.List, ast.Tuple, ast.Set, ast.Dict)
CONSTRUCTORS = frozenset({'dict', 'list', 'range', 'set', 'sorted', 'tuple'})
EXPR = (ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.Subscript, ast.Slice)
OPS = (ast.operator, ast.unaryop, ast.boolop, ast.cmpop, ast.Load)
SYNTAX = (ast.arguments, ast.Name, ast.Store, ast.Constant, ast.Call, ast.IfExp,
          *CONTAINERS, *EXPR, *OPS, ast.Return, ast.Assign, ast.AugAssign,
          ast.If, ast.For, ast.Expr, ast.Pass)


class Abstain(Exception):
    """An unsupported syntax, scope, or resource limit."""


def joined(a, b):
    if a is None or b is None:
        return a if b is None else b
    return {k: a[k] and b[k] for k in a.keys() & b.keys()}


class Analysis:
    """A true value means certainly a non-coercible built-in, false means any value."""

    def __init__(self, fn):
        self.stores = set()
        for i, n in enumerate(ast.walk(fn)):
            if i >= 768:
                raise Abstain('ast_bound')
            if n is not fn and not isinstance(n, SYNTAX):
                raise Abstain('syntax_subset')
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
                self.stores.add(n.id)
        self.fuel = 4096
        self.has_return = False
        self.return_types_fixed = True

    def step(self):
        self.fuel -= 1
        if self.fuel < 0:
            raise Abstain('analysis_bound')

    def expr(self, n, env):
        self.step()
        if isinstance(n, ast.Name):
            if n.id not in env:
                raise Abstain('possibly_unbound')
            return env[n.id]
        if isinstance(n, ast.Constant):
            return n.value is None or type(n.value) is complex
        if isinstance(n, ast.Call):
            if (not isinstance(n.func, ast.Name) or n.func.id not in CALLS
                    or n.func.id in self.stores or n.keywords):
                raise Abstain('call')
            for arg in n.args:
                self.expr(arg, env)
            return n.func.id in CONSTRUCTORS
        if isinstance(n, ast.IfExp):
            self.expr(n.test, env)
            left, right = self.expr(n.body, env), self.expr(n.orelse, env)
            return left and right
        if isinstance(n, (*CONTAINERS, *EXPR)):
            if isinstance(n, ast.Dict) and None in n.keys:
                raise Abstain('unpacking')
            for child in ast.iter_child_nodes(n):
                if not isinstance(child, OPS):
                    self.expr(child, env)
            return isinstance(n, CONTAINERS)
        raise Abstain('expression')

    def block(self, stmts, env):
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
                raise Abstain('statement')
        return env



class StringAnalysis(Analysis):
    def expr(self, n, env):
        if isinstance(n, ast.Constant) and type(n.value) is str:
            self.step()
            try:
                float(n.value)
            except ValueError:
                return True
            return False
        return super().expr(n,env)



def closed_entry(source, fn, standalone):
    annotation = fn.returns
    return (standalone and len(source) <= 8192 and type(fn) is ast.FunctionDef and fn.name == 'solution'
            and not fn.decorator_list and not getattr(fn, 'type_params', ())
            and (annotation is None or isinstance(annotation, ast.Name) and annotation.id in {'int', 'float', 'bool'})
            and not any((fn.args.args, fn.args.posonlyargs, fn.args.kwonlyargs, fn.args.vararg, fn.args.kwarg)))


def normal_return(fn):
    if fn.returns is not None:
        fn = copy(fn)
        fn.returns = None
    frame, machine = Frame({}), Machine()
    return machine.invoke(machine.function(fn, frame), [], {})


def static_float_contract(val):
    t = type(val)
    if t in (list, tuple, dict, set, frozenset, range, type(None)):
        return 'noncoercible'
    if t in (int, float, bool, str, bytes):
        try:
            return 'finite' if math.isfinite(float(val)) else 'nonfinite'
        except ValueError:
            return 'noncoercible'
        except OverflowError:
            return 'coercion_overflow'
    return 'unresolved'


def concrete(fn):
    try:
        val = normal_return(fn)
    except Outside as e:
        return 'unresolved:' + e.args[0]
    except (Fault, ArithmeticError, RuntimeError, RecursionError):
        return 'unresolved:runtime_or_value_bound'
    tag = static_float_contract(val)
    return f'noncoercible:{type(val).__name__}' if tag == 'noncoercible' else tag


def finite_concordant(source, fn, standalone):
    """Return a numeric builtin only when two bounded AST models agree exactly."""
    if not closed_entry(source, fn, standalone):
        return None
    status, _, primary = numeric_status(tiny, source)
    if not (status == 'numeric' or status == 'nonnumeric' and type(primary) is bool):
        return None
    try:
        if math.isfinite(float(primary)):
            value = normal_return(fn)
            if type(value) is type(primary) and value == primary:
                return value
    except (Outside, Fault, ArithmeticError, RecursionError, RuntimeError):
        return None
    return None


PREFIX_CALLS = frozenset({'abs', 'int', 'max', 'min', 'round', 'sum'})
PURE_EXPR = (ast.Constant, ast.BinOp, ast.UnaryOp, ast.BoolOp, ast.Compare, ast.IfExp,
             ast.Subscript, ast.Slice, *CONTAINERS, ast.Load, ast.operator,
             ast.unaryop, ast.boolop, ast.cmpop)


def pure_local_expr(expr, bound, locals_):
    pending = [expr]
    while pending:
        node = pending.pop()
        if isinstance(node, ast.Call):
            if (not isinstance(node.func, ast.Name) or node.func.id not in PREFIX_CALLS
                    or node.func.id in locals_ or node.keywords):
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
    if isinstance(node, CONTAINERS):
        return 'container'
    if node is None or isinstance(node, ast.Constant) and node.value is None:
        return 'none'
    return None


def returned_local(fn):
    body = fn.body[int(ast.get_docstring(fn, clean=False) is not None):]
    if not body or not isinstance(final := body[-1], ast.Return) or not isinstance(final.value, ast.Name):
        return False
    prefix = body[:-1]
    if any(not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1 or not isinstance(stmt.targets[0], ast.Name)
           for stmt in prefix):
        return False
    locals_ = {stmt.targets[0].id for stmt in prefix}
    binding = {}
    for stmt in prefix:
        value = stmt.value
        if not pure_local_expr(value, binding, locals_):
            return False
        binding[stmt.targets[0].id] = binding.get(value.id) if isinstance(value, ast.Name) else literal_kind(value)
    return binding.get(final.value.id) is not None


def all_normal_paths(fn, analysis_type):
    try:
        analysis = analysis_type(fn)
        analysis.block(fn.body, {})
    except (Abstain, RecursionError):
        return False
    return analysis.has_return and analysis.return_types_fixed


def interface_reason(source, fn, standalone):
    if not closed_entry(source, fn, standalone):
        return None
    if returned_local(fn):
        return 'tiny_returned_local_noncoercible'
    tag = None
    if all_normal_paths(fn, Analysis):
        tag = concrete(fn)
        if tag.startswith('noncoercible:'):
            return 'tiny_dual_noncoercible'
    start = int(ast.get_docstring(fn, clean=False) is not None)
    if any(type(n) is ast.Constant and type(n.value) is str and static_float_contract(n.value) == 'noncoercible'
           for stmt in fn.body[start:] for n in ast.walk(stmt)) and all_normal_paths(fn, StringAnalysis):
        if tag is None:
            tag = concrete(fn)
        if tag == 'noncoercible:str':
            return 'tiny_dual_noncoercible'
    # The residual receipt additionally admits normal paths selected in two models,
    # including conditional fallthrough. The first represents lists/ranges as tuples.
    state, _, value = numeric_status(tiny, source)
    if state != 'nonnumeric' or type(value) not in (tuple, type(None)):
        return None
    if tag is None:
        tag = concrete(fn)
    if tag == 'unresolved:collection_bound' and start:
        fn = copy(fn)
        fn.body = fn.body[1:]
        tag = concrete(fn)
    wanted = ('noncoercible:tuple', 'noncoercible:list', 'noncoercible:range') if type(value) is tuple else ('noncoercible:NoneType',)
    if tag in wanted and static_float_contract(value) == 'noncoercible':
        return 'tiny_dual_noncoercible'
    return None
