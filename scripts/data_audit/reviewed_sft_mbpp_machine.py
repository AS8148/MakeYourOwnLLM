"""The interpreter of `reviewed_sft_machine`, extended for the MBPP reference solutions.

`Closed` adds lazy iterators (`map`, `filter`, `zip`, generator expressions...), `collections`,
`heapq`, `itertools`, `bisect`, `cmath`, a subset of `re` (`reviewed_sft_mbpp_regex`) and
`isinstance`, all within a larger work budget. `reviewed_sft_mbpp_rules` uses it to evaluate a
reference solution on the publisher's tests; nothing is executed.
"""

import ast
import bisect
import cmath
import heapq
import math
import operator
import re
from collections import Counter, OrderedDict, defaultdict, deque
from dataclasses import dataclass
from itertools import chain, combinations, groupby, tee, zip_longest

from .reviewed_sft_machine import (
    BINARY,
    BUILTINS,
    ITERABLE,
    METHODS,
    SIZE,
    VALUE,
    Builtin,
    Fault,
    Frame,
    Function,
    Machine,
    MathModule,
    Outside,
    names,
)
from .reviewed_sft_mbpp_regex import REGEX, REGEX_FLAGS, Match, Regex, regex_call

# Step budget of the extended interpreter (four times the base `WORK`); past it, no verdict.
MAX_WORK = 96_000
# Types that `isinstance` and `collections` calls may name.
TYPES = {t.__name__: t for t in (*VALUE, Counter, OrderedDict, defaultdict, deque, complex)}
DICT_TYPES = (dict, Counter, OrderedDict, defaultdict)
# Dict views (keys, values, items), iterated like containers.
VIEWS = tuple(type(f()) for f in ({}.keys, {}.values, {}.items))
ITER_TYPES = (*ITERABLE, *DICT_TYPES[1:], deque, *VIEWS)
# Built-ins modelled here in addition to those of `reviewed_sft_machine`.
EXTRA = frozenset(
    [
        "all",
        "any",
        "complex",
        "enumerate",
        "filter",
        "frozenset",
        "isinstance",
        "iter",
        "map",
        "next",
        "pow",
        "reversed",
        "zip",
    ]
)
# Built-ins that read a whole iterable at once.
CONSUMERS = frozenset(
    ["all", "any", "dict", "frozenset", "list", "min", "max", "set", "sorted", "sum", "tuple"]
)
# Extra methods modelled per type; the dict methods apply to every dict subclass.
TYPE_EXTRA = {t: frozenset() for t in DICT_TYPES}
for t in DICT_TYPES:
    TYPE_EXTRA[t] = METHODS[dict] | frozenset(
        ["clear", "items", "keys", "popitem", "update", "values"]
    )
TYPE_EXTRA[Counter] |= frozenset(("elements", "most_common", "subtract"))
TYPE_EXTRA[set] = frozenset(
    [
        "add",
        "clear",
        "copy",
        "difference",
        "discard",
        "intersection",
        "isdisjoint",
        "pop",
        "remove",
        "symmetric_difference",
        "union",
        "update",
    ]
)
TYPE_EXTRA[frozenset] = frozenset(
    ["copy", "difference", "intersection", "isdisjoint", "symmetric_difference", "union"]
)
TYPE_EXTRA[deque] = frozenset(
    [
        "append",
        "appendleft",
        "clear",
        "count",
        "extend",
        "extendleft",
        "index",
        "pop",
        "popleft",
        "reverse",
        "rotate",
    ]
)
TYPE_EXTRA[float] = frozenset(("is_integer",))
TYPE_EXTRA[complex] = frozenset(("conjugate",))
# printf-style format strings with only %s, %d, %f, %x, %o and small widths.
PRINTF = re.compile(r"(?:[^%]|%%|%(?:[0-9]{1,2})?(?:\.[0-9]{1,2})?[sdfxXo])*")

# Library functions applied with the host's implementation, per module.
HOST = {
    "bisect": {"bisect_left": bisect.bisect_left, "bisect_right": bisect.bisect_right},
    "cmath": {f.__name__: f for f in (cmath.phase, cmath.polar, cmath.rect)},
    "heapq": {
        f.__name__: f
        for f in (
            heapq.heapify,
            heapq.heappop,
            heapq.heappush,
            heapq.heappushpop,
            heapq.heapreplace,
        )
    },
    "operator": {f.__name__: f for f in (operator.eq, operator.add, operator.mul)},
}
CMATH_CONSTANTS = {name: getattr(cmath, name) for name in ("e", "pi", "tau")}
# Members that may be imported from each modelled module.
MODULE_MEMBERS = {k: frozenset(v) for k, v in HOST.items()} | {
    "cmath": frozenset(HOST["cmath"]) | frozenset(CMATH_CONSTANTS),
    "collections": frozenset(("Counter", "OrderedDict", "defaultdict", "deque")),
    "heapq": frozenset(
        (
            "heapify",
            "heappop",
            "heappush",
            "heappushpop",
            "heapreplace",
            "merge",
            "nlargest",
            "nsmallest",
        )
    ),
    "itertools": frozenset(("chain", "combinations", "groupby", "tee", "zip_longest")),
    "sys": frozenset(("maxsize",)),
    "re": frozenset(REGEX) | frozenset(REGEX_FLAGS),
}


@dataclass(frozen=True, eq=False)
class Module:
    """The value of an import of a modelled module, by name."""

    name: str


@dataclass(eq=False)
class Stream:
    """A lazy iterator whose items are counted against the work budget as they are read."""

    items: object


class ClosedFrame(Frame):
    """The module frame: it also resolves the extra built-ins of `EXTRA`."""

    def get(self, name):
        """Look a name up, then in `EXTRA` when no frame binds it."""
        if name in self.values or name in self.local or self.parent is not None:
            return super().get(name)
        if name in EXTRA:
            return Builtin(name)
        return super().get(name)


def category(e, node):
    """Record on an Outside error the AST node type where it was raised (first one wins)."""
    if not hasattr(e, "detail"):
        e.detail = type(node).__name__


class Closed(Machine):
    """The MBPP interpreter: `Machine` plus iterators, more built-ins and library modules."""

    def __init__(self):
        super().__init__()
        self.remaining = MAX_WORK

    def bound(self, x):
        """Check the bounds of a value, also for the extra container and iterator types."""

        def visit(v, path):
            """Check one value and, for containers, its items."""
            self.charge()
            t = type(v)
            if t in (Function, Builtin, Stream, Module, Regex, Match):
                return
            if t in (*DICT_TYPES, list, tuple, set, frozenset, deque):
                if len(v) > SIZE:
                    raise Outside("collection_bound")
                oid = id(v)
                if oid in path or len(path) >= 16:
                    raise Outside("nested_bound")
                path += (oid,)
                for y in v:
                    visit(y, path)
                    if t in DICT_TYPES:
                        visit(v[y], path)
            elif t in VIEWS:
                if len(v) > SIZE:
                    raise Outside("collection_bound")
            elif t is complex:
                if not math.isfinite(v.real) or not math.isfinite(v.imag):
                    raise Outside("number_bound")
            else:
                super(Closed, self).bound(v)

        visit(x, ())
        return x

    def arithmetic(self, kind, a, b):
        """Add printf-style `%` formatting, Counter arithmetic and complex numbers."""
        if kind is ast.Mod and type(a) is str:
            values = b if type(b) is tuple else (b,)
            if not PRINTF.fullmatch(a) or not all(
                type(x) in (str, int, float, bool) for x in values
            ):
                raise Outside("printf_format")
            return self.operation(operator.mod, a, b)
        if type(a) is type(b) is Counter and kind in (ast.Add, ast.Sub, ast.BitOr, ast.BitAnd):
            return self.operation(BINARY[kind], a, b)
        if (
            complex in (type(a), type(b))
            and type(a) in (int, bool, float, complex)
            and type(b) in (int, bool, float, complex)
            and kind in (ast.Add, ast.Sub, ast.Mult, ast.Div)
        ):
            return self.operation(BINARY[kind], a, b)
        return super().arithmetic(kind, a, b)

    @staticmethod
    def token_member(obj, name):
        """Return a modelled attribute: `chain.from_iterable`, `.real`, `.imag`."""
        if isinstance(obj, Builtin) and obj.name == "itertools.chain" and name == "from_iterable":
            return Builtin("itertools.chain_from_iterable")
        if type(obj) is complex and name in ("real", "imag"):
            return getattr(obj, name)
        raise Outside("attribute")

    def store(self, a, b, value):
        """Refuse item assignment on views, iterators and other non-container values."""
        if type(a) in VIEWS or isinstance(a, (Stream, Match, Regex, Module, Builtin, Function)):
            raise Outside("assignment_target")
        super().store(a, b, value)

    def iterable(self, x):
        """Return an iterator over a stream or a modelled value."""
        if isinstance(x, Stream):
            return x.items
        if type(x) in ITER_TYPES:
            self.bound(x)
            return iter(x)
        return super().iterable(x)

    def items(self, x):
        """Yield at most `SIZE` items of an iterable, charging work for each."""
        for i, y in enumerate(self.iterable(x)):
            self.charge()
            if i >= SIZE:
                raise Outside("stream_bound")
            yield y

    def measured(self, iterator):
        """Wrap an iterator into a Stream whose items are charged and bounded."""

        def consume():
            """Yield the iterator's items, each charged and checked."""
            for item in iterator:
                self.charge()
                yield self.bound(item)

        return Stream(consume())

    def comp(self, n, f):
        """Evaluate a generator expression lazily as a Stream."""
        first = self.iterable(self.expr(n.generators[0].iter, f))
        targets = frozenset(name for gen in n.generators for name in names(gen.target))
        if any(gen.is_async for gen in n.generators):
            raise Outside("async")
        env = Frame({}, targets, f)

        def generate(level, items):
            """Run generator `level` and the ones nested in it, yielding the elements."""
            gen = n.generators[level]
            for x in items:
                self.charge()
                self.assign(gen.target, x, env)
                if not all(self.truth(self.expr(check, env)) for check in gen.ifs):
                    continue
                if level + 1 == len(n.generators):
                    yield self.expr(n.elt, env)
                else:
                    yield from generate(
                        level + 1, self.iterable(self.expr(n.generators[level + 1].iter, env))
                    )

        return self.measured(generate(0, first))

    def arguments(self, n, f):
        """Evaluate call arguments, expanding `*iterable` (but not `**mapping`)."""
        if any(x.arg is None for x in n.keywords):
            raise Outside("call_double_star")
        args = []
        for arg in n.args:
            if isinstance(arg, ast.Starred):
                args.extend(self.items(self.expr(arg.value, f)))
            else:
                args.append(self.expr(arg, f))
            if len(args) > SIZE:
                raise Outside("collection_bound")
        return args, {x.arg: self.expr(x.value, f) for x in n.keywords}

    def block(self, body, f):
        """Execute statements, binding imports of the modelled modules."""
        for n in body:
            try:
                if isinstance(n, ast.Import):
                    self.charge()
                    for alias in n.names:
                        if alias.name == "math":
                            super().block([ast.Import(names=[alias])], f)
                        elif alias.name in MODULE_MEMBERS:
                            f.values[alias.asname or alias.name] = Module(alias.name)
                        else:
                            raise Outside("unmodeled_import")
                elif isinstance(n, ast.ImportFrom) and n.module in MODULE_MEMBERS and n.level == 0:
                    self.charge()
                    for alias in n.names:
                        f.values[alias.asname or alias.name] = self.member(
                            Module(n.module), alias.name
                        )
                else:
                    super().block([n], f)
            except Outside as exc:
                category(exc, n)
                raise

    def member(self, obj, name):
        """Return the modelled member `name` of a module, or raise Outside."""
        if name not in MODULE_MEMBERS[obj.name]:
            raise Outside("member_" + obj.name)
        if obj.name == "sys":
            # sys.maxsize of a 64-bit CPython; other architecture-dependent values are not modelled.
            return (1 << 63) - 1
        if obj.name == "re" and name in REGEX_FLAGS:
            return REGEX_FLAGS[name]
        if obj.name == "cmath" and name in CMATH_CONSTANTS:
            return CMATH_CONSTANTS[name]
        return Builtin(f"{obj.name}.{name}")

    def math_attr(self, name):
        """Model `math.pow` with float semantics; other members as in `Machine`."""
        if name == "pow":
            return Builtin("bounded_math_pow")
        return super().math_attr(name)

    def expr(self, n, f):
        """Evaluate an expression, adding generator expressions and module members."""
        try:
            if isinstance(n, ast.GeneratorExp):
                self.charge()
                return self.comp(n, f)
            if isinstance(n, ast.Attribute):
                obj = self.expr(n.value, f)
                if isinstance(obj, Module):
                    return self.member(obj, n.attr)
                if isinstance(obj, MathModule):
                    return self.math_attr(n.attr)
                return self.bound(self.token_member(obj, n.attr))
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute):
                self.charge()
                obj = self.expr(n.func.value, f)
                if isinstance(obj, Module):
                    return self.invoke(self.member(obj, n.func.attr), *self.arguments(n, f))
                if isinstance(obj, MathModule):
                    return self.invoke(self.math_attr(n.func.attr), *self.arguments(n, f))
                if isinstance(obj, Builtin):
                    return self.invoke(self.token_member(obj, n.func.attr), *self.arguments(n, f))
                return self.method(obj, n.func.attr, *self.arguments(n, f))
            return super().expr(n, f)
        except Outside as e:
            category(e, n)
            raise

    def key(self, fn):
        """Turn a user key function into a host callable that runs in the interpreter."""
        if fn is None:
            return None
        if not isinstance(fn, (Function, Builtin)):
            raise Outside("key_callable")
        return lambda x: self.bound(self.invoke(fn, [x], {}))

    def method(self, obj, name, args, kw):
        """Call a method of a modelled type, including regex objects and the extra containers."""
        t = type(obj)
        if t in (Regex, Match):
            return regex_call(self, obj, name, args, kw)
        if t is str and name == "join" and len(args) == 1 and isinstance(args[0], Stream):
            args = [tuple(self.items(args[0]))]
        if t is list and name == "sort" and "key" in kw:
            self.bound(obj)
            saved = obj.copy()
            obj.clear()
            result = self.call_host(
                sorted,
                saved,
                key=self.key(kw["key"]),
                **{n: v for n, v in kw.items() if n != "key"},
            )
            if obj:
                raise Outside("sort_mutation")
            obj.extend(result)
            return None
        if t is list and name == "extend" and len(args) == 1 and isinstance(args[0], Stream):
            # Preserve changes visible to an iterator traversing this very list.
            for item in self.items(args[0]):
                obj.append(item)
                self.bound(obj)
            return None
        if name not in TYPE_EXTRA.get(t, ()):
            return super().method(obj, name, args, kw)
        if name == "pop" and t is set:
            raise Outside("unordered_set_pop")
        self.bound(obj)
        if any(isinstance(x, Stream) for x in args):
            raise Outside("method_stream")
        if name == "elements":
            return self.measured(self.call_host(obj.elements, *args, **kw))
        if name in ("keys", "items", "values") and t in DICT_TYPES:
            return self.bound(self.call_host(getattr(obj, name), *args, **kw))
        result = self.operation(getattr(obj, name), *args, **kw)
        self.bound(obj)
        return result

    @staticmethod
    def call_host(fun, *args, **kw):
        """Call a host function; Python errors become Fault."""
        try:
            return fun(*args, **kw)
        except (ArithmeticError, IndexError, KeyError, TypeError, ValueError, RuntimeError) as e:
            raise Fault(type(e).__name__) from None

    def invoke(self, fn, args, kw):
        """Call a built-in of the extended set, a module function or a user function."""
        if not isinstance(fn, Builtin):
            return super().invoke(fn, args, kw)
        self.charge()
        name = fn.name
        if name in CONSUMERS:
            return self.consume(name, args, kw)
        if name == "complex":
            return self.operation(complex, *args, **kw)
        if name == "isinstance" and len(args) == 2 and not kw:
            types = args[1] if type(args[1]) is tuple else (args[1],)
            if not all(isinstance(t, Builtin) and t.name in TYPES for t in types):
                raise Outside("isinstance_type")
            return isinstance(args[0], tuple(TYPES[t.name] for t in types))
        if name == "pow" and len(args) == 2 and not kw:
            return self.arithmetic(ast.Pow, *args)
        if name == "pow" and len(args) == 3 and not kw and all(type(x) is int for x in args):
            return self.operation(pow, *args)
        if name == "bounded_math_pow":
            return self.operation(math.pow, *args, **kw)
        if name in ("map", "filter", "zip", "enumerate", "reversed", "iter", "next"):
            return self.sequence(name, args, kw)
        if "." in name and not name.startswith("math."):
            module, method = name.split(".", 1)
            return self.library(module, method, args, kw)
        if name in EXTRA:
            raise Outside("builtin_signature")
        return super().invoke(fn, args, kw)

    def consume(self, name, args, kw):
        """Call a built-in that reads a whole iterable (sum, sorted, list, min...)."""
        if name in ("min", "max") and not args:
            raise Fault("TypeError")
        if name in ("all", "any") and len(args) == 1 and not kw:
            return (all if name == "all" else any)(self.truth(x) for x in self.items(args[0]))
        fun = frozenset if name == "frozenset" else BUILTINS[name]
        if name not in ("min", "max", "sorted") and len(args) > (2 if name == "sum" else 1):
            raise Fault("TypeError")
        if name in ("min", "max", "sorted") and "key" in kw:
            kw = {**kw, "key": self.key(kw["key"])}
        if (
            args
            and not (name in ("min", "max") and len(args) > 1)
            and (isinstance(args[0], Stream) or type(args[0]) in VIEWS)
        ):
            args = [self.items(args[0]), *args[1:]]
        return self.bound(self.call_host(fun, *args, **kw))

    def sequence(self, name, args, kw):
        """Call a built-in that returns a lazy iterator (map, filter, zip...)."""
        if name == "map" and len(args) >= 2 and not kw:
            return self.measured(
                self.invoke(args[0], list(xs), {})
                for xs in zip(*(self.iterable(a) for a in args[1:]))
            )
        if name == "filter" and len(args) == 2 and not kw:
            fn, val = args
            return self.measured(x for x in self.iterable(val) if self.pred(fn, x))
        if name == "enumerate" and args:
            return self.measured(self.call_host(enumerate, self.iterable(args[0]), *args[1:], **kw))
        if name == "zip":
            return self.measured(self.call_host(zip, *(self.iterable(a) for a in args), **kw))
        if name == "reversed" and len(args) == 1 and not kw and type(args[0]) in ITER_TYPES:
            return self.measured(self.call_host(reversed, args[0]))
        if name == "iter" and len(args) == 1 and not kw:
            return args[0] if isinstance(args[0], Stream) else self.measured(self.iterable(args[0]))
        if name == "next" and len(args) in (1, 2) and not kw and isinstance(args[0], Stream):
            try:
                return next(args[0].items, *args[1:])
            except StopIteration:
                raise Fault("StopIteration") from None
        raise Outside("stream_signature")

    def pred(self, fn, x):
        """Apply a filter predicate (identity when None) and return its truth value."""
        self.charge()
        return self.truth(x if fn is None else self.invoke(fn, [x], {}))

    def library(self, module, method, args, kw):
        """Call a function of a modelled library module (re, collections, heapq, itertools...)."""
        if module == "re":
            return regex_call(self, None, method, args, kw)
        if module in HOST and method in HOST[module]:
            if "key" in kw:
                raise Outside("host_callback")
            answer = self.operation(HOST[module][method], *args, **kw)
            for arg in args:
                self.bound(arg)
            return answer
        if module == "collections":
            if method == "defaultdict":
                if not args or not (
                    args[0] is None
                    or isinstance(args[0], Builtin)
                    and args[0].name in ("int", "list", "set", "float", "dict")
                ):
                    raise Outside("default_factory")
                factory = None if args[0] is None else TYPES[args[0].name]
                return self.bound(self.call_host(defaultdict, factory, *args[1:], **kw))
            if args and isinstance(args[0], Stream):
                args = [tuple(self.items(args[0])), *args[1:]]
            return self.operation(TYPES[method], *args, **kw)
        if module == "heapq":
            if method == "merge":
                key = self.key(kw.pop("key", None))
                return self.measured(
                    self.call_host(heapq.merge, *(self.iterable(x) for x in args), key=key, **kw)
                )
            if len(args) != 2 or type(args[0]) is not int:
                raise Outside("heap_signature")
            key = self.key(kw.pop("key", None))
            return self.bound(
                self.call_host(getattr(heapq, method), args[0], self.items(args[1]), key=key, **kw)
            )
        if module == "itertools":
            if method == "chain" and not kw:
                return self.measured(chain.from_iterable(self.iterable(x) for x in args))
            if method == "chain_from_iterable" and len(args) == 1 and not kw:
                return self.measured(
                    chain.from_iterable(self.iterable(x) for x in self.iterable(args[0]))
                )
            if (
                method == "combinations"
                and len(args) == 2
                and type(args[1]) is int
                and 0 <= args[1] <= SIZE
                and not kw
            ):
                return self.measured(combinations(tuple(self.items(args[0])), args[1]))
            if method == "zip_longest":
                return self.measured(
                    self.call_host(zip_longest, *(self.iterable(x) for x in args), **kw)
                )
            if (
                method == "tee"
                and len(args) in (1, 2)
                and not kw
                and (len(args) == 1 or type(args[1]) is int and 0 <= args[1] <= 8)
            ):
                return tuple(self.measured(x) for x in tee(self.items(args[0]), *args[1:]))
            if method == "groupby" and len(args) in (1, 2):
                if len(args) == 2 and "key" in kw:
                    raise Fault("TypeError")
                key = self.key(args[1] if len(args) == 2 else kw.pop("key", None))
                iterator = self.call_host(groupby, self.iterable(args[0]), key=key, **kw)
                return self.measured((key, self.measured(group)) for key, group in iterator)
        raise Outside("library_signature_" + module)
