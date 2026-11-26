"""Static boundary checks for approved MBPP integer-predicate references."""

import ast
from math import isqrt
import operator


_DIVIDER = "\nYour code should pass this test:\n"

def _is_prime(n):
    return n >= 2 and all(n % d for d in range(2, isqrt(n) + 1))


_CONTRACTS = {
    "write a function to check if the given integer is a prime number.": (2, _is_prime),
    "write a python function to identify non-prime numbers.": (1, lambda n: not _is_prime(n)),
    "write a python function to check whether the given number is a perfect square or not.": (
        0, lambda n: isqrt(n) ** 2 == n,
    ),
}
_INTEGER_OPS = {ast.Add: operator.add, ast.Mult: operator.mul, ast.FloorDiv: operator.floordiv}
_COMPARISONS = {ast.LtE: operator.le, ast.GtE: operator.ge}
_BUILTINS = {"range", "int", "math"}
_SCOPE_CHANGES = (ast.Global, ast.Nonlocal, ast.Import, ast.ImportFrom, ast.FunctionDef,
                  ast.AsyncFunctionDef, ast.ClassDef, ast.ExceptHandler, ast.Match, ast.Yield, ast.YieldFrom)


class _Unproved(Exception):
    """The reference does not fit the zero-iteration proof."""


def _integer(node, values, has_math):
    match node:
        case ast.Constant(value=value) if type(value) is int and abs(value) <= 64:
            return value
        case ast.Name(id=name) if name in values and type(values[name]) is int:
            return values[name]
        case ast.BinOp(left=left, op=op, right=right) if type(op) in _INTEGER_OPS:
            a, b = _integer(left, values, has_math), _integer(right, values, has_math)
            if not isinstance(op, ast.FloorDiv) or b:
                value = _INTEGER_OPS[type(op)](a, b)
                if abs(value) <= 4096:
                    return value
        case ast.Call(func=ast.Name(id="int"), keywords=[], args=[ast.Call(
            func=ast.Attribute(value=ast.Name(id="math"), attr="sqrt"), keywords=[], args=[arg],
        )]) if has_math:
            value = _integer(arg, values, has_math)
            if value >= 0:
                return isqrt(value)  # floor(sqrt(n)) is exact on the bounded nonnegative domain.
    raise _Unproved


def _condition(node, values, has_math):
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _COMPARISONS:
        return _COMPARISONS[type(node.ops[0])](_integer(node.left, values, has_math),
                                               _integer(node.comparators[0], values, has_math))
    raise _Unproved


def _boundary_return(body, argument, witness, has_math):
    values = {argument: witness}
    skipped_loop = False

    def trace(statements):
        nonlocal skipped_loop
        for stmt in statements:
            match stmt:
                case ast.Assign(targets=[ast.Name(id=name)], value=ast.Constant(value=value)) \
                        if type(value) is bool or (type(value) is int and abs(value) <= 64):
                    values[name] = value
                case ast.If(test=test, body=yes, orelse=no):
                    returned, value = trace(yes if _condition(test, values, has_math) else no)
                    if returned:
                        return returned, value
                case ast.For(target=ast.Name(), iter=ast.Call(func=ast.Name(id="range"),
                                                            args=[start, stop], keywords=[]), orelse=[]):
                    if _integer(start, values, has_math) < _integer(stop, values, has_math):
                        raise _Unproved
                    skipped_loop = True
                case ast.While(test=test, orelse=[]):
                    if _condition(test, values, has_math):
                        raise _Unproved
                    skipped_loop = True
                case ast.Return(value=ast.Constant(value=bool() as value)):
                    return True, value
                case ast.Return(value=ast.Name(id=name)) if type(values.get(name)) is bool:
                    return True, values[name]
                case ast.Return(value=None | ast.Constant(value=None)):
                    return True, None
                case _:
                    raise _Unproved
        return False, None

    _, value = trace(body)
    if not skipped_loop:
        raise _Unproved
    return value


def has_boundary_defect(prompt, response):
    """Prove a wrong return after a zero-iteration loop, or abstain."""
    prose, marker, assertion = prompt.partition(_DIVIDER)
    contract = _CONTRACTS.get(prose.casefold())
    if not (contract and marker and response.startswith("```python\n") and response.endswith("\n```")):
        return False
    witness, oracle = contract
    try:
        fixture = ast.parse(assertion).body
        reference = ast.parse(response[len("```python\n"):-len("\n```")]).body
        match fixture:
            case [ast.Assert(test=ast.Compare(
                left=ast.Call(func=ast.Name(id=entry), args=[ast.Constant(value=example)], keywords=[]),
                ops=[ast.Eq()], comparators=[ast.Constant(value=bool() as expected)],
            ))] if type(example) is int and 0 <= example <= 64 and oracle(example) is expected:
                pass
            case _:
                return False
        has_math = (len(reference) == 2 and isinstance(reference[0], ast.Import)
                    and [(a.name, a.asname) for a in reference[0].names] == [("math", None)])
        match reference[1:] if has_math else reference:
            case [ast.FunctionDef(name=name, args=ast.arguments(posonlyargs=[], kwonlyargs=[], defaults=[],
                vararg=None, kwarg=None, args=[ast.arg(arg=arg, annotation=None)]), decorator_list=[],
                returns=None, body=body)] if name == entry and name not in _BUILTINS and arg not in _BUILTINS:
                pass
            case _:
                return False
        # Even skipped suites can alter lexical bindings or make the function a generator.
        for statement in body:
            for node in ast.walk(statement):
                if isinstance(node, _SCOPE_CHANGES) or (isinstance(node, ast.Name)
                    and isinstance(node.ctx, (ast.Store, ast.Del)) and node.id in _BUILTINS):
                    return False
        return _boundary_return(body, arg, witness, has_math) is not oracle(witness)
    except (SyntaxError, ValueError, RecursionError, _Unproved):
        return False
