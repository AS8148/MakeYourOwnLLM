"""Prove skipped removals in two explicit MBPP list-filter contracts."""

import ast
from itertools import groupby


_DIVIDER = "\nYour code should pass this test:\n"
_CONTRACTS = {
    "write a python function to remove even numbers from a given list.": True,
    "write a python function to remove negative numbers from a list.": False,
}


def has_list_filter_defect(prompt, response):
    """Detect removal of the current element while iterating its original list."""
    prose, marker, assertion = prompt.partition(_DIVIDER)
    even = _CONTRACTS.get(prose.casefold())
    if not (even is not None and marker and response.startswith("```python\n") and response.endswith("\n```")):
        return False
    try:
        fixture = ast.parse(assertion).body
        reference = ast.parse(response[len("```python\n"):-len("\n```")]).body
        match fixture:
            case [ast.Assert(test=ast.Compare(
                left=ast.Call(func=ast.Name(id=entry), args=[ast.List() as inputs], keywords=[]),
                ops=[ast.Eq()], comparators=[ast.List() as expected],
            ))]:
                inputs, expected = ast.literal_eval(inputs), ast.literal_eval(expected)
            case _:
                return False
    except (SyntaxError, ValueError, TypeError, RecursionError):
        return False
    if not all(type(value) is int for values in (inputs, expected) for value in values):
        return False
    kept = [value for value in inputs if (value % 2 != 0 if even else value >= 0)]
    if expected != kept:
        return False

    match reference:
        case [ast.FunctionDef(name=name, decorator_list=[], returns=None, args=ast.arguments(
            posonlyargs=[], args=[ast.arg(arg=items, annotation=None)],
            kwonlyargs=[], defaults=[], vararg=None, kwarg=None,
        ), body=[
            ast.For(target=ast.Name(id=item), iter=ast.Name(id=source), orelse=[], body=[
                ast.If(test=condition, orelse=[], body=[ast.Expr(value=ast.Call(
                    func=ast.Attribute(value=ast.Name(id=target), attr="remove"),
                    args=[ast.Name(id=removed)], keywords=[],
                ))]),
            ]),
            ast.Return(value=ast.Name(id=result)),
        ])] if entry == name and items == source == target == result and item == removed and item != items:
            pass
        case _:
            return False

    # Two distinct adjacent matches suffice: removal shifts the second left, past the iterator.
    match condition:
        case ast.Compare(left=ast.BinOp(left=ast.Name(id=value), op=ast.Mod(), right=ast.Constant(value=divisor)),
                         ops=[ast.Eq()], comparators=[ast.Constant(value=zero)]):
            return even and value == item and type(divisor) is type(zero) is int and divisor == 2 and zero == 0
        case ast.Compare(left=ast.Name(id=value), ops=[ast.Lt()], comparators=[ast.Constant(value=zero)]):
            return not even and value == item and type(zero) is int and zero == 0
        case _:
            return False


_FREQUENCY_CONTRACT = "write a function to count the frequency of consecutive duplicate elements in a given list of numbers."


def has_singleton_frequency_defect(prompt, response):
    """Prove an unbound loop index on a valid singleton input."""
    prose, marker, assertion = prompt.partition(_DIVIDER)
    if not (prose.casefold() == _FREQUENCY_CONTRACT and marker and response.startswith("```python\n")
            and response.endswith("\n```")):
        return False
    try:
        fixture = ast.parse(assertion).body
        reference = ast.parse(response[len("```python\n"):-len("\n```")]).body
        match fixture:
            case [ast.Assert(test=ast.Compare(
                left=ast.Call(func=ast.Name(id=entry), args=[ast.List() as inputs], keywords=[]),
                ops=[ast.Eq()], comparators=[ast.Tuple() as expected],
            ))]:
                inputs, expected = ast.literal_eval(inputs), ast.literal_eval(expected)
            case _:
                return False
    except (SyntaxError, ValueError, TypeError, RecursionError):
        return False
    if not inputs or not all(type(value) is int for value in inputs):
        return False
    runs = [(key, sum(1 for _ in group)) for key, group in groupby(inputs)]
    if expected != ([key for key, _ in runs], [count for _, count in runs]):
        return False

    match reference:
        case [ast.FunctionDef(name=name, decorator_list=[], returns=None, args=ast.arguments(
            posonlyargs=[], args=[ast.arg(arg=items, annotation=None)],
            kwonlyargs=[], defaults=[], vararg=None, kwarg=None,
        ), body=body)] if entry == name and name not in {"len", "range"}:
            pass
        case _:
            return False
    match body:
        case [
            ast.Assign(targets=[ast.Name(id=elements)], value=ast.List(elts=[])),
            ast.Assign(targets=[ast.Name(id=counts)], value=ast.List(elts=[])),
            ast.If(test=ast.UnaryOp(op=ast.Not(), operand=ast.Name(id=guard)), body=[ast.Return()], orelse=[]),
            ast.Assign(targets=[ast.Name(id=running)], value=ast.Constant(value=start)),
            ast.For(target=ast.Name(id=index), iter=ast.Call(func=ast.Name(id="range"), args=[ast.BinOp(
                left=ast.Call(func=ast.Name(id="len"), args=[ast.Name(id=length_of)], keywords=[]),
                op=ast.Sub(), right=ast.Constant(value=decrement),
            )], keywords=[]), orelse=[]),
            ast.Expr(value=ast.Call(func=ast.Attribute(value=ast.Name(id=counter), attr="append"),
                                    args=[ast.Name(id=count)], keywords=[])),
            ast.Expr(value=ast.Call(func=ast.Attribute(value=ast.Name(id=collector), attr="append"),
                                    args=[ast.Subscript(value=ast.Name(id=sequence), slice=ast.BinOp(
                                        left=ast.Name(id=read_index), op=ast.Add(), right=ast.Constant(value=offset),
                                    ))], keywords=[])),
            ast.Return(value=ast.Tuple(elts=[ast.Name(id=returned_elements), ast.Name(id=returned_counts)])),
        ]:
            pass
        case _:
            return False
    if (len({items, elements, counts, running, index, "len", "range"}) != 7
            or not (guard == length_of == sequence == items and index == read_index and count == running
                    and counter == returned_counts == counts and collector == returned_elements == elements)
            or not (type(start) is type(decrement) is type(offset) is int and decrement == offset == 1)):
        return False
    # A skipped suite can still change scope, shadow builtins, or make the function a generator.
    for node in ast.walk(reference[0]):
        if isinstance(node, (ast.Global, ast.Nonlocal, ast.Import, ast.ImportFrom, ast.ExceptHandler,
                             ast.Match, ast.ClassDef, ast.AsyncFunctionDef, ast.Yield, ast.YieldFrom)):
            return False
        if isinstance(node, ast.FunctionDef) and node is not reference[0]:
            return False
        if isinstance(node, ast.Name) and node.id in {"len", "range"} and isinstance(node.ctx, (ast.Store, ast.Del)):
            return False
    # A singleton bypasses the empty guard, and range(len(items) - 1) never binds index.
    return True
