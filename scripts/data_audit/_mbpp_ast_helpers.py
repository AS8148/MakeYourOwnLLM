"""AST comparisons used by `reviewed_sft_mbpp_rules` to recognize a reference solution's shape.

They compare syntax trees only (`ast.dump`); nothing is executed.
"""

from __future__ import annotations

import ast


def _body(source: str) -> tuple[str, ...]:
    """Dump each top-level statement of the source."""
    return tuple(ast.dump(node) for node in ast.parse(source).body)


def single_function(
    tree: ast.Module, *, module: tuple[str, ...] = ()
) -> tuple[ast.FunctionDef, tuple[str, ...]] | None:
    """Return (function, parameter names) when the module ends in one plain function.

    The statements before the function must equal `module` (dumped), and the function must have
    only plain positional parameters: no decorators, annotations, defaults or `*args`.
    """
    if tuple(ast.dump(n) for n in tree.body[:-1]) != module:
        return None
    if not tree.body or not isinstance(fn := tree.body[-1], ast.FunctionDef):
        return None
    args = fn.args
    if (
        fn.decorator_list
        or fn.returns
        or getattr(fn, "type_params", ())
        or args.defaults
        or args.posonlyargs
        or args.kwonlyargs
        or args.vararg
        or args.kwarg
        or any(a.annotation for a in args.args)
    ):
        return None
    return fn, tuple(arg.arg for arg in args.args)


def _same(fn: ast.FunctionDef, expected: str) -> bool:
    """True when the function body equals the statements of `expected`."""
    return tuple(ast.dump(n) for n in fn.body) == _body(expected)


def is_integer_gcd(fn: ast.FunctionDef, a: str, b: str) -> bool:
    """True when the function is the recursive gcd written with min/max of `a` and `b`."""
    if len(fn.body) != 3:
        return False
    locals_: list[str] = []
    for st in fn.body[:2]:
        if (
            not isinstance(st, ast.Assign)
            or len(st.targets) != 1
            or not isinstance(n := st.targets[0], ast.Name)
        ):
            return False
        locals_.append(n.id)
    lo, hi = locals_
    if len({a, b, lo, hi, fn.name, "min", "max"}) != 7:
        return False
    return _same(
        fn,
        f"""{lo} = min({a}, {b})
{hi} = max({a}, {b})
if {lo} == 0:
    return {hi}
elif {lo} == 1:
    return 1
else:
    return {fn.name}({lo}, {hi} % {lo})""",
    )
