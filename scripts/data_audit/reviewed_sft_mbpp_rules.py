"""Rules that show an MBPP reference solution to be wrong, for `reviewed_sft.keep_mbpp`.

`reference_reason(row)` takes a full MBPP publisher row (task text, reference code, three tests,
setup code) and returns the name of a rule family when the reference solution is shown wrong,
else None (the row is kept). A rule applies when the normalized task text matches its pattern;
then:

1. the rule's expected-value function (`oracle`) must agree with the first published test, and
   the reference must pass that test in the interpreter of `reviewed_sft_mbpp_machine`, so the
   rule reads the task as the publisher did;
2. the oracle is checked on probe inputs; a probe where the reference returns a different
   value, or raises a listed fault, rejects the row.

`prime_failure` covers prime tests: the reference must be wrong on a prime and on a non-prime
probe, under both interpreters. Nothing is executed; when the interpreter cannot decide, the
row is kept.
"""

import ast
import re
from collections import Counter
from copy import deepcopy
from dataclasses import dataclass, replace
from functools import cache
from ipaddress import IPv4Address
from itertools import pairwise, permutations
from math import factorial, gcd, isqrt, prod

from .reviewed_sft_machine import Fault, Frame, Function, Machine, Outside, parsed
from .reviewed_sft_mbpp_machine import DICT_TYPES, Closed, ClosedFrame

# Conversions a published test may wrap around the call, as in `assert int(f(x)) == 3`.
COERCE = {"int": int, "round": round}


def fixture_shape(node):
    """Split a test `assert f(...) == expected` into (call, expected node, optional int/round)."""
    if node is None or len(node.body) != 1 or not isinstance(node.body[0], ast.Assert):
        raise Outside("fixture_shape")
    expr = node.body[0].test
    if (
        not isinstance(expr, ast.Compare)
        or len(expr.ops) != 1
        or not isinstance(expr.ops[0], ast.Eq)
    ):
        raise Outside("fixture_shape")
    target, wanted = expr.left, expr.comparators[0]
    outer = None
    if (
        isinstance(target, ast.Call)
        and isinstance(target.func, ast.Name)
        and target.func.id in COERCE
        and len(target.args) == 1
        and isinstance(target.args[0], ast.Call)
        and not target.keywords
    ):
        outer, target = target.func.id, target.args[0]
    if (
        not isinstance(target, ast.Call)
        or not isinstance(target.func, ast.Name)
        or outer is not None
        and target.func.id in COERCE
    ):
        raise Outside("fixture_target_shape")
    return target, wanted, outer


def concrete(x):
    """True when a value is built only from plain data types."""
    if type(x) in (list, tuple, set, frozenset):
        return all(concrete(y) for y in x)
    if type(x) in DICT_TYPES:
        return all(concrete(k) and concrete(v) for k, v in x.items())
    return type(x) in (str, int, float, complex, bool, type(None), range)


def reason(e):
    """Name of an Outside or Fault error, with the AST node type where it was raised."""
    name = e.args[0]
    return "/".join(filter(None, (name, getattr(e, "detail", None))))


def literal_fixture(test):
    """Return (function name, literal arguments, literal expected value) of a test."""
    call, want, conversion = fixture_shape(parsed(test))
    if call.keywords or conversion:
        raise ValueError("not closed and direct")
    return call.func.id, tuple(map(ast.literal_eval, call.args)), ast.literal_eval(want)


def one_case(root, target, args):
    """Evaluate the reference on one input: ("returned", value), a fault status, or unknown."""
    try:
        machine, frame = Closed(), ClosedFrame({})
        machine.block(root.body, frame)
        fn = frame.get(target)
        if not isinstance(fn, Function):
            return "unknown", None
        got = machine.bound(machine.invoke(fn, list(deepcopy(args)), {}))
        if concrete(got):
            return "returned", got
    except Fault as exc:
        return "modeled_fault:" + reason(exc), None
    except Outside:
        pass
    return "unknown", None


# Task texts that ask whether a number is prime, with the domain of the input.
EXPLICIT = re.compile(
    r"write (?:a|an) (?:python )?(?:function|program) "
    r"(?:(?:to (?:check|test|determine|find out|find))|(?:that (?:checks|tests|determines))) "
    r"(?:if|whether) (?:(?:a|an|the|given|this|input) )*"
    r"(?:(?P<sign>positive|non[- ]negative) )?(?:number|integer)"
    r"(?: (?P<greater>greater than (?:1|one)))? "
    r"is (?:a )?prime(?: (?:number|integer))?(?: or not)?"
    r"(?: (?:using|by using) (?:a |the )?(?:loop|loops|trial division|recursion|recursive "
    r"method|sieve of eratosthenes))?"
)
# Prime-test probes are the integers 2..MAX_PROBE that the published tests do not use.
MAX_PROBE = 49


def integer_domain(sign, n):
    """True when n is an int in the domain the task text states (positive, natural...)."""
    return type(n) is int and (
        sign == "unrestricted_integer"
        or n >= {"positive": 1, "non-negative": 0, "greater_than_one": 2}[sign]
    )


def trial_prime(n):
    """Primality by trial division."""
    return n >= 2 and all(n % x != 0 for x in range(2, isqrt(n) + 1))


def sieve(limit):
    # Independent expected values: strike off multiples globally, not a per-input divisor test.
    """Set of primes up to `limit` by the sieve of Eratosthenes."""
    remains = set(range(2, limit + 1))
    for p in range(2, limit + 1):
        if p in remains:
            remains.difference_update(range(p + p, limit + 1, p))
    return frozenset(remains)


# Expected answers of the prime probes, computed independently of trial division.
PRIMES = sieve(MAX_PROBE)


def visible_call(test, sign):
    """Return (function, n, expected bool) for a published one-argument prime test, or None."""
    try:
        call, expected, outer = fixture_shape(test)
        if outer or call.keywords or len(call.args) != 1:
            return None
        n = ast.literal_eval(call.args[0])
        wanted = ast.literal_eval(expected)
    except (Outside, SyntaxError, TypeError, ValueError):
        return None
    if not integer_domain(sign, n) or type(wanted) is not bool:
        return None
    return call.func.id, n, wanted


def source_result(machine, frame, root, symbol, n):
    """Evaluate the reference on n with the given interpreter: ('value', x) or a status."""
    try:
        m, env = machine(), frame({})
        m.block(root.body, env)
        fn = env.get(symbol)
        if not isinstance(fn, Function):
            return "unsupported", None
        x = m.bound(m.invoke(fn, [n], {}))
        return ("value", x) if type(x) in (type(None), bool, int, float) else ("unsupported", None)
    except Outside:
        return "unsupported", None
    except Fault:
        return "modeled_fault", None


def prime_failure(raw, root):
    """True when a prime-test reference is wrong on a prime and on a non-prime probe."""
    text = " ".join(raw["text"].casefold().split()).rstrip(".?!")
    match = EXPLICIT.fullmatch(text)
    if not match or raw["test_setup_code"].strip() or len(raw["test_list"]) != 3:
        return False
    sign = "greater_than_one" if match["greater"] else match["sign"] or "unrestricted_integer"
    sign = sign.replace(" ", "-")
    calls = [visible_call(parsed(test), sign) for test in raw["test_list"]]
    if any(call is None for call in calls):
        return False
    target, first_n, shown_expected = calls[0]
    if (
        first_n.bit_length() > 20
        or trial_prime(first_n) != shown_expected
        or any(symbol != target for symbol, _, _ in calls)
    ):
        return False
    published = {n for _, n, _ in calls}
    witnesses = set()
    for n in range(2, MAX_PROBE + 1):
        if n in published:
            continue
        expected = n in PRIMES
        if expected != trial_prime(n):
            raise AssertionError("Prime oracles disagree")
        s_old, old = source_result(Machine, Frame, root, target, n)
        s_new, new = source_result(Closed, ClosedFrame, root, target, n)
        if s_old == s_new == "value" and type(old) is type(new) and old == new and old != expected:
            witnesses.add(expected)
            if len(witnesses) == 2:
                return True
    return False


@cache
def small_factorial(n):
    # Closed visible fixtures cannot request an unbounded host factorial.
    """Factorial for 0 <= n <= 512, cached."""
    if type(n) is not int or not 0 <= n <= 512:
        raise ValueError
    return factorial(n)


# Wording fragments shared by the task patterns of `RULES`.
INTRO = r"write (?:a|an) (?:python )?(?:function|program) (?:to |that )"
METHOD = r"(?: (?:by |with the help of )?using (?:regex|a regular expression))?"
GIVEN = r"(?:(?:a|an|the|given|this|input) )*"
LIST = r"(?:list|array)(?: of (?:elements|integers|numbers|items))?"
CHECK = r"(?:check|determine|test) (?:if |whether )?"
COUNT = r"(?:find|count|return|calculate) (?:the )?(?:number|count) of "


def spec(text):
    """Compile a task pattern: the common opening, the task wording, an optional final mark."""
    return re.compile(INTRO + text + r"[.!]?")


# ---------------------------------------------------------------------------
# Expected-value functions of the rules
#
# Each function below is the `oracle` of one or more entries of `RULES`: called with the
# arguments of a test and the value the reference returned, it says whether that value is
# right for the task family. They are written from the task statement, independently of the
# reference code.


def closed_int(x):
    """True for an int below 10**9 in absolute value."""
    return type(x) is int and abs(x) < 10**9


def int_list(values):
    """True for a list of such ints."""
    return type(values) is list and all(closed_int(v) for v in values)


def truth(got, expected):
    """True when `got` is the bool `expected` itself."""
    return type(got) is bool and got is expected


def equality(got, expected):
    return type(got) is type(expected) and got == expected


def array_equal(args, got):
    a, b, n, m = args
    if not (int_list(a) and int_list(b) and n == len(a) and m == len(b)):
        raise ValueError
    # Keep both common meanings when calibrating; the probe falsifies both.
    return type(got) is bool and got in (a == b, Counter(a) == Counter(b))


def abs_digit_sum(args, got):
    base, power = args
    if not (closed_int(base) and closed_int(power) and 0 <= power <= 100):
        raise ValueError
    return equality(got, sum(map(int, str(abs(base**power)))))


def squares(args, got):
    lo, hi = args
    if not (closed_int(lo) and closed_int(hi) and lo < hi and hi - lo <= 250):
        raise ValueError
    if not int_list(got):
        return False
    interior = {n for n in range(max(lo + 1, 0), hi) if isqrt(n) ** 2 == n}
    allowed = interior | {n for n in (lo, hi) if n >= 0 and isqrt(n) ** 2 == n}
    return interior <= set(got) <= allowed and len(got) == len(set(got))


def same_digits(args, got):
    a, b = args
    if not all(closed_int(n) and n >= 0 for n in args):
        raise ValueError
    return truth(got, len(str(a)) == len(str(b)))


def parity(args, got, *, odd):
    (values,) = args
    if not int_list(values):
        raise ValueError
    return truth(got, all(value % 2 == odd for value in values[odd::2]))


def parity_even(args, got):
    return parity(args, got, odd=0)


def parity_odd(args, got):
    return parity(args, got, odd=1)


def canonical_ip(args, got):
    (text,) = args
    if type(text) is not str or re.fullmatch(r"[0-9]{1,3}(?:\.[0-9]{1,3}){3}", text) is None:
        raise ValueError
    want = str(IPv4Address(".".join(str(int(octet)) for octet in text.split("."))))
    return equality(got, want)


def checked_ipv4(args, got):
    (text,) = args
    if type(text) is not str:
        raise ValueError
    try:
        valid = str(IPv4Address(text)) == text
    except ValueError:
        valid = False
    return truth(got, valid) or equality(got, "Valid IP address" if valid else "Invalid IP address")


def alternating(args, got):
    (text,) = args
    if type(text) is not str:
        raise ValueError
    if len(text) < 2:
        return type(got) is bool  # No choice between vacuous or exactly-two semantics.
    return truth(got, text[0] != text[1] and all(ch == text[i % 2] for i, ch in enumerate(text)))


def terminating(args, got, *, form):
    (text,) = args
    if type(text) is not str:
        raise ValueError
    if form == "digit":
        return truth(got, bool(text) and text[-1].isdigit())
    if form == "alphanumeric":
        wanted = bool(text) and text[-1].isalnum()
        return truth(got, wanted) or equality(got, "Accept" if wanted else "Discard")
    wanted = text.endswith("b") and "a" in text[:-1]
    return truth(got, wanted) or equality(got, "Found a match!" if wanted else "Not matched!")


def reverse_each(args, got):
    (values,) = args
    if type(values) is not list or not all(type(row) is list for row in values):
        raise ValueError
    return equality(got, [r[::-1] for r in values])


def run_frequency(args, got):
    from itertools import groupby

    (values,) = args
    if not values or not int_list(values):
        raise ValueError
    pairs = [(x, len(list(group))) for x, group in groupby(values)]
    keys, counts = zip(*pairs)
    return equality(got, (list(keys), list(counts)))


def triangle_valid(args, got):
    if not all(type(v) in (int, float) for v in args):
        raise ValueError
    return truth(got, all(v > 0 for v in args) and sum(args) == 180)


def triangle_right(args, got):
    if not all(type(v) in (int, float) and v > 0 for v in args):
        raise ValueError
    a, b, c = sorted(args)
    if a + b <= c:
        raise ValueError
    lab = {-1: "Acute-angled Triangle", 0: "Right-angled Triangle", 1: "Obtuse-angled Triangle"}
    d = c * c - a * a - b * b
    return equality(got, lab[(d > 0) - (d < 0)])


def rotate_string(args, got):
    text, k = args
    if type(text) is not str or not text or not closed_int(k) or k < 0:
        raise ValueError
    n = k % len(text)
    return equality(got, text[n:] + text[:n])


def rotated_max(args, got):
    values, lo, hi = args
    if not values or not int_list(values) or (lo, hi) != (0, len(values) - 1):
        raise ValueError
    ordered = sorted(values)
    if all(values != ordered[i:] + ordered[:i] for i in range(len(values))):
        raise ValueError
    return equality(got, max(values))


def no_three(args, got):
    from itertools import combinations

    xs, n = args
    if not int_list(xs) or n != len(xs) or not 1 <= n <= 14:
        raise ValueError

    # Compare nonempty and empty-allowed conventions; require agreement or a value
    # which is wrong under both. The normal probe below uses at least one positive.
    def allowed(indices):
        return all(a + 1 != b or b + 1 != c for a, b, c in zip(indices, indices[1:], indices[2:]))

    best = max(
        sum(xs[i] for i in indices)
        for k in range(1, n + 1)
        for indices in combinations(range(n), k)
        if allowed(indices)
    )
    return type(got) is int and got in (best, max(best, 0))


def rotate_invariant(args, got):
    xs, *offsets = args
    if (
        type(xs) is not list
        or len(offsets) not in (1, 2)
        or not all(closed_int(n) for n in offsets)
    ):
        raise ValueError
    if not int_list(xs):
        raise ValueError
    if type(got) not in (list, tuple) or not all(closed_int(x) for x in got):
        raise ValueError
    return Counter(xs) == Counter(got)


def count_lists(args, got):
    (rows,) = args
    if type(rows) is not list or not all(int_list(row) for row in rows):
        raise ValueError
    counts = Counter(map(tuple, rows))
    if type(got) is int:
        return True  # Do not infer “distinct” vs “exactly once” from a number.
    if (
        type(got) is not dict
        or not got
        or not all(closed_int(n) and n > 0 for n in got.values())
        or not counts
    ):
        raise ValueError
    return False


def decreasing(args, got):
    (values,) = args
    if not int_list(values) or len(set(values)) != len(values) or len(values) < 2:
        raise ValueError
    down = all(a > b for a, b in pairwise(values))
    up = all(a < b for a, b in pairwise(values))
    if not (down or up):
        raise ValueError
    return truth(got, down)


def nested(args, got):
    left, right = args
    if type(left) is not tuple or type(right) is not tuple or not left or not right:
        raise ValueError
    if equality(got, (left, right)):
        return True
    if type(got) is tuple and all(closed_int(x) for x in left + right) and got == left + right:
        return False
    raise ValueError  # Do not adjudicate other nesting layouts.


def columns(args, got):
    (matrix,) = args
    if (
        type(matrix) is not list
        or not matrix
        or not all(
            type(r) is list
            and r
            and len(r) == len(matrix[0])
            and all(type(x) is tuple and x for x in r)
            for r in matrix
        )
    ):
        raise ValueError
    targets = list(zip(*matrix, strict=True))
    # Check content under both groupings, and permit the asserted literal encoding.
    if type(got) is str:
        if len(got) > 4096:
            raise ValueError
        got = ast.literal_eval(got)
    return type(got) is list and got in (targets, [sum(col, ()) for col in targets])


def integer_jump_count(args, got):
    if len(args) != 3 or not all(closed_int(x) and x > 0 for x in args):
        raise ValueError
    # Whatever the permitted geometry and lengths, the number of jumps is integral.
    return type(got) is int or type(got) is float and got.is_integer()


def split_uppercase(args, got):
    (text,) = args
    if type(text) is not str or not re.fullmatch(r"[A-Za-z]+", text):
        raise ValueError
    return type(got) is list and all(type(s) is str for s in got) and "".join(got) == text


def first_to_end(args, got):
    (xs,) = args
    if type(xs) is not list or not xs:
        raise ValueError
    return equality(got, xs[1:] + xs[:1])


def swap_pairs(args, got):
    (xs,) = args
    if not int_list(xs):
        raise ValueError
    # The intended operation exchanges positions, so it is always a permutation.
    # Preserve any odd unmatched item regardless of starting-index wording.
    return int_list(got) and Counter(xs) == Counter(got)


def last_word(args, got):
    (text,) = args
    if type(text) is not str or not text.split():
        raise ValueError
    return equality(got, len(text.split()[-1]))


def run_uppercase(args, got):
    from itertools import groupby

    (text,) = args
    if type(text) is not str:
        raise ValueError
    return equality(
        got,
        max((len(list(chars)) for upper, chars in groupby(text, str.isupper) if upper), default=0),
    )


def product_keys(args, got):
    (data,) = args
    if (
        type(data) is not dict
        or not data
        or not all(type(k) is tuple and len(k) >= 2 and all(closed_int(x) for x in k) for k in data)
    ):
        raise ValueError
    return (
        type(got) is dict
        and got == data
        and [prod(k) for k in got] == sorted(prod(k) for k in data)
    )


def min_subsets(args, got):
    xs, size = args
    if not int_list(xs) or size != len(xs):
        raise ValueError
    return equality(got, max(Counter(xs).values(), default=0))


def frequency_range(args, got):
    xs, size = args
    if not xs or not int_list(xs) or size != len(xs):
        raise ValueError
    counts = Counter(xs).values()
    return equality(got, max(counts) - min(counts))


def vowel_neighbors(args, got):
    (text,) = args
    if (
        type(text) is not str
        or not text
        or not text.isascii()
        or not text.isalpha()
        or not text.islower()
    ):
        raise ValueError
    vowel = set("aeiou")
    either, both = 0, 0
    for i, ch in enumerate(text):
        if ch in vowel:
            continue
        prev = i > 0 and text[i - 1] in vowel
        after = i + 1 < len(text) and text[i + 1] in vowel
        either += prev or after
        both += prev and after
    if either != both and len(text) == 1:
        raise AssertionError("singleton has no neighbors")
    # Do not use this model to decide the one/both-neighbor ambiguity.
    return type(got) is int and got in (either, both)


def signed_counter(args, got):
    left, right = args
    if (
        type(left) is not dict
        or type(right) is not dict
        or not all(type(k) is str and closed_int(v) for d in args for k, v in d.items())
    ):
        raise ValueError
    return isinstance(got, dict) and got == {
        k: left.get(k, 0) + right.get(k, 0) for k in left.keys() | right.keys()
    }


def canonical_tuple(args, got):
    (text,) = args
    if type(text) is not str or len(text) > 256 or re.fullmatch(r"\([0-9, \-]*\)", text) is None:
        raise ValueError
    expected = ast.literal_eval(text)
    if type(expected) is not tuple or not all(closed_int(x) for x in expected):
        raise ValueError
    return equality(got, expected)


def signs_filter(args, got, *, even):
    (xs,) = args
    if not int_list(xs):
        raise ValueError
    return equality(got, [x for x in xs if x % 2 != 0] if even else [x for x in xs if x >= 0])


def adverbs_complete(args, got):
    (text,) = args
    if type(text) is not str:
        raise ValueError
    # Scope to explicitly lexical, unambiguous common adverbs. Their spans must
    # be recoverable regardless of the publisher's output container convention.
    adverbs = {"quickly", "quietly", "gently", "slowly", "carefully", "clearly", "loudly", "softly"}
    required = {m[0] for m in re.finditer(r"\b\w+\b", text) if m[0].casefold() in adverbs}
    if not required:
        raise ValueError
    return all(re.search(r"\b" + re.escape(word) + r"\b", str(got)) for word in required)


def names_exclusion(args, got):
    (names,) = args
    if type(names) is not list or not all(type(n) is str and n and n.isalpha() for n in names):
        raise ValueError
    return equality(got, sum(len(n) for n in names if not n[0].islower()))


def month_days(args, got):
    from calendar import month_name, monthrange

    (name,) = args
    names = list(month_name)
    if name not in names[1:]:
        raise ValueError
    return truth(got, monthrange(2024, names.index(name))[1] == 31)


def vowel_cover(args, got):
    (text,) = args
    if type(text) is not str or not text.isascii():
        raise ValueError
    want = set("aeiou") <= set(text.casefold())
    return truth(got, want) or equality(got, "accepted" if want else "not accepted")


def minimum_rows(args, got):
    (rows,) = args
    if type(rows) is not list or not rows or not all(int_list(r) for r in rows):
        raise ValueError
    smallest = min(map(len, rows))
    choices = [r for r in rows if len(r) == smallest]
    return any(got == r or got == (smallest, r) for r in choices)


def select_column(args, got):
    rows, idx = args
    if (
        not closed_int(idx)
        or type(rows) is not list
        or not rows
        or not all(type(r) is list and 0 <= idx < len(r) for r in rows)
    ):
        raise ValueError
    return equality(got, [row[idx] for row in rows])


def polar(args, got):
    import cmath

    r, t = args
    if type(r) not in (int, float) or type(t) not in (int, float) or r < 0:
        raise ValueError
    z = cmath.rect(r, t)
    if type(got) is complex:
        return abs(got - z) < 1e-7
    return (
        type(got) in (tuple, list)
        and len(got) == 2
        and all(type(x) in (float, int) for x in got)
        and abs(complex(*got) - z) < 1e-7
    )


def replace_both(args, got):
    (text,) = args
    if type(text) is not str or not text.isascii() or (" " in text and "_" in text):
        raise ValueError
    return equality(got, text.translate(str.maketrans(" _", "_ ")))


def literal_binding(args):
    a, b = args
    if type(a) is not str or type(b) is not str or (a in b) == (b in a):
        raise ValueError
    return (b, a) if a in b else (a, b)


def literal_probe(args):
    text, _ = literal_binding(args)
    probe = ("axb a.b", "a.b")
    return (probe if text == args[0] else probe[::-1],)


def literal_position(args, got):
    text, needle = literal_binding(args)
    start = text.index(needle)
    stop = start + len(needle)
    return type(got) is tuple and got in ((start, stop), (needle, start, stop))


def literal_prefix(args, got):
    text, needle = literal_binding(args)
    found = text.startswith(needle)
    return truth(got, found) or equality(
        got,
        "string starts with the given substring"
        if found
        else "string doesnt start with the given substring",
    )


def url_date(args, got):
    from datetime import date
    from urllib.parse import urlsplit

    (url,) = args
    p = urlsplit(url)
    if p.scheme not in ("http", "https") or not p.netloc:
        raise ValueError
    match = re.search(r"/([0-9]{4})/([0-9]{1,2})/([0-9]{1,2})(?:/|$)", p.path)
    if match is None:
        raise ValueError
    components = match.groups()
    date(*map(int, components))
    return type(got) is list and got == [components] or type(got) is tuple and got == components


def inversions(args, got):
    xs, n = args
    if not int_list(xs) or n != len(xs) or len(xs) > 100 or not all(x in (0, 1) for x in xs):
        raise ValueError
    return equality(got, sum(a > b for i, a in enumerate(xs) for b in xs[i + 1 :]))


def parallel_lines(args, got):
    a, b = args
    if not all(int_list(x) and len(x) in (2, 3) and any(x[:2]) for x in args):
        raise ValueError
    return truth(got, a[0] * b[1] == a[1] * b[0])


def scalene(args, got):
    a, b, c = sorted(args)
    if not all(type(n) in (int, float) and n > 0 for n in args) or a + b <= c:
        raise ValueError
    return truth(got, a != b != c)


def signed_gcd_cycle(source, target, args):
    # Directly recognize the passive recursive reduction, not a question table.
    from ._mbpp_ast_helpers import is_integer_gcd, single_function

    ref = single_function(source)
    if not ref or ref[0].name != target or len(ref[1]) != 2 or not is_integer_gcd(ref[0], *ref[1]):
        return False

    def reduce_pair(a, b):
        lo, hi = sorted((a, b))
        return lo, hi % lo

    fixed = reduce_pair(*args)
    return gcd(*args) > 0 and min(fixed) < 0 and reduce_pair(*fixed) == fixed


def angle_calibrated(raw):
    # At least one affirmative publisher triple supports the degree convention.
    for text in raw["test_list"]:
        try:
            _, args, expected = literal_fixture(text)
            if (
                expected is True
                and len(args) == 3
                and sum(args) == 180
                and all(x > 0 for x in args)
            ):
                return True
        except (Outside, SyntaxError, TypeError, ValueError):
            continue
    return False


def implicit_line_calibrated(raw):
    for text in raw["test_list"]:
        try:
            _, args, _ = literal_fixture(text)
            if len(args) == 2 and all(int_list(x) and len(x) == 3 for x in args):
                return True
        except (Outside, SyntaxError, TypeError, ValueError):
            continue
    return False


@dataclass(frozen=True)
class Rule:
    """One rule: family name, task pattern, expected-value function, probe inputs and options."""

    family: str
    pattern: object
    oracle: object
    probes: object
    fixture_invariant: bool = False
    faults: tuple = ()
    calibration: str = "agree"
    passive: object = None


def rule(family, text, oracle, probes=(), **kw):
    """Build a Rule from the family name, the task wording, the oracle and the probes."""
    return Rule(family, spec(text), oracle, probes if callable(probes) else tuple(probes), **kw)


# A probe argument shared by rules in `RULES`.
ALIAS = [3, 4]
# One entry per task family: family name, task pattern, expected-value function, probes.
RULES = (
    rule(
        "ipv4_address",
        CHECK + GIVEN + r"(?:(?:ip|ipv4) address) (?:is )?valid(?: or not)?" + METHOD,
        checked_ipv4,
        tuple(
            (f"{a}.{b}.{c}.{d}",)
            for a, b, c, d in [(1, 250, 2, 3), (1, 2, 250, 3), (1, 2, 3, 250), (250, 2, 3, 4)]
        ),
    ),
    rule(
        "zero_square_boundary",
        CHECK + GIVEN + r"(?:number|integer) is (?:a )?perfect square(?: or not)?",
        lambda args, got: truth(got, args[0] >= 0 and isqrt(args[0]) ** 2 == args[0]),
        [(0,)],
    ),
    rule(
        "skip_even_removals",
        r"(?:remove|filter out) (?:all )?even (?:numbers|integers|elements) from " + GIVEN + LIST,
        lambda args, got: signs_filter(args, got, even=True),
        [([2, 4, 3],)],
    ),
    rule(
        "skip_negative_removals",
        r"(?:remove|filter out) (?:all )?negative (?:numbers|integers|elements) from "
        + GIVEN
        + LIST,
        lambda args, got: signs_filter(args, got, even=False),
        [([-2, -3, 1],)],
    ),
    rule(
        "singleton_run_frequency",
        r"(?:find|count|return|calculate) (?:the )?frequenc(?:y|ies) of consecutive "
        r"duplicate(?: elements| numbers| integers)? in " + GIVEN + LIST,
        run_frequency,
        [([7],)],
        faults=("unbound_local",),
    ),
    rule(
        "last_comparison",
        CHECK + GIVEN + r"two (?:arrays|lists) are equal(?: or not)?",
        array_equal,
        [([1, 2], [1, 3], 2, 2)],
    ),
    rule(
        "sign_is_not_digit",
        r"(?:find|calculate|return) (?:the )?sum of (?:all )?digits of "
        + GIVEN
        + r"base to "
        + GIVEN
        + r"(?:specified )?(?:power|exponent)",
        abs_digit_sum,
        [(-3, 3)],
        faults=("ValueError",),
    ),
    rule(
        "omits_zero_in_square_range",
        r"(?:find|list|return) (?:all )?perfect squares between "
        + GIVEN
        + r"two (?:given )?(?:numbers|integers)",
        squares,
        [(-2, 2)],
    ),
    rule(
        "binary64_digit_underflow",
        CHECK + GIVEN + r"two (?:numbers|integers) have (?:the )?same number of digits(?: or not)?",
        same_digits,
        [(1, 9)],
    ),
    rule(
        "restricts_even_index_other_parity",
        CHECK + r"every even index contains (?:even|an even) (?:numbers|integer|number|integers) "
        r"(?:of|in) " + GIVEN + LIST,
        parity_even,
        [([0, 0],)],
    ),
    rule(
        "restricts_odd_index_other_parity",
        CHECK
        + r"every odd index contains (?:odd|an odd) (?:numbers|integer|number|integers) (?:of|in) "
        + GIVEN
        + LIST,
        parity_odd,
        [([1, 1],)],
    ),
    rule(
        "lost_ip_octet",
        r"(?:strip|remove) leading zero(?:s|es) from " + GIVEN + r"(?:ip|ipv4) address",
        canonical_ip,
        [("001.0.000.8",), ("1.02.0.003",)],
    ),
    rule(
        "terminal_dollar_ab",
        r'(?:check|match|matches) (?:a )?string that has an [\'"]a[\'"] followed by '
        r'anything,? ending in [\'"]b[\'"]' + METHOD,
        lambda args, got: terminating(args, got, form="ab"),
        [("ab\n",)],
    ),
    rule(
        "terminal_dollar_digit",
        r"(?:check|test) for (?:a )?(?:number|digit) at the end of " + GIVEN + r"string",
        lambda args, got: terminating(args, got, form="digit"),
        [("abc1\n",)],
    ),
    rule(
        "terminal_dollar_alphanumeric",
        CHECK
        + GIVEN
        + r"string (?:is )?end(?:s|ing) with (?:only )?alphanumeric characters(?: or not)?"
        + METHOD,
        lambda args, got: terminating(args, got, form="alphanumeric"),
        [("_",), ("a\n",)],
    ),
    rule(
        "sorts_instead_of_reversing",
        r"reverse each (?:inner )?list in " + GIVEN + r"list of lists",
        reverse_each,
        [([[3, 2, 1]],)],
    ),
    rule(
        "triangle_positive_area",
        CHECK
        + r"(?:a )?triangle (?:of positive area )?is possible (?:with|given) "
        + GIVEN
        + r"(?:angles|three angles)",
        triangle_valid,
        [(-1, 90, 91), (0, 90, 90)],
    ),
    rule(
        "triangle_valid_angle",
        CHECK + GIVEN + r"triangle is valid(?: or not)?",
        triangle_valid,
        [(0, 90, 90)],
        calibration="angle_fixture",
    ),
    rule(
        "first_side_right_angle",
        r"(?:find|determine|classify) (?:the )?type of triangle (?:from|given|with) "
        + GIVEN
        + r"(?:sides|side lengths)",
        triangle_right,
        [(5, 3, 4)],
    ),
    rule(
        "rotation_does_not_wrap_distance",
        r"(?:perform a )?left rotat(?:e|ion)(?: of)? " + GIVEN + r"string",
        rotate_string,
        [("abcd", 5)],
    ),
    rule(
        "rotation_loses_duplicate_plateau",
        r"(?:find|return) (?:the )?max(?:imum)? (?:element|value) in "
        + GIVEN
        + r"(?:sorted and rotated|rotated sorted) (?:array|list)",
        rotated_max,
        [([2, 3, 2, 2, 2, 2, 2], 0, 6)],
    ),
    rule(
        "forced_negative_selection",
        r"(?:find|return) (?:the )?max(?:imum)? sum that can be formed (?:which has|with) "
        r"no three consecutive elements(?: present)?",
        no_three,
        [([1, -3], 2)],
    ),
    rule(
        "missing_last_radix_place",
        r"sort " + GIVEN + LIST + r" using radix sort",
        lambda args, got: bool(int_list(args[0])) and equality(got, sorted(args[0])),
        [([10, 2],)],
    ),
    rule(
        "visible_fractional_jump_count",
        CHECK + r"for (?:the )?number of jumps required of given length to reach a point of form "
        r"\(d, 0\) from origin in a 2d plane",
        integer_jump_count,
        fixture_invariant=True,
    ),
    rule(
        "visible_frequency_vs_distinct_count",
        COUNT + r"unique lists within " + GIVEN + r"list",
        count_lists,
        fixture_invariant=True,
    ),
    rule(
        "visible_flat_vs_nested_tuple",
        r"(?:concatenate|combine|join) "
        + GIVEN
        + r"two tuples (?:to|into) "
        + GIVEN
        + r"nested tuple",
        nested,
        fixture_invariant=True,
    ),
    rule(
        "visible_string_vs_column_tuples",
        r"(?:flatten|convert) "
        + GIVEN
        + r"tuple matrix (?:into|to) "
        + GIVEN
        + r"tuple list with each tuple representing each column",
        columns,
        fixture_invariant=True,
    ),
    rule(
        "visible_reversed_trend",
        CHECK + GIVEN + r"sequence of numbers has " + GIVEN + r"decreasing trend(?: or not)?",
        decreasing,
        fixture_invariant=True,
    ),
    rule(
        "right_list_rotation_changes_elements",
        r"rotate "
        + GIVEN
        + LIST
        + r" by (?:the )?specified number of items (?:to the right(?: direction)?|rightward)",
        rotate_invariant,
        fixture_invariant=True,
    ),
    rule(
        "uppercase_split_discards_prefix",
        r"split " + GIVEN + r"string at uppercase letters" + METHOD,
        split_uppercase,
        [("prefixCase",)],
    ),
    rule(
        "duplicate_first_element",
        r"(?:move|shift) " + GIVEN + r"first element to (?:the )?end of " + GIVEN + LIST,
        first_to_end,
        [([1, 2, 1, 3],)],
    ),
    rule(
        "odd_swap_tail",
        r"(?:exchange|swap) (?:the )?position of every n-th (?:value|element) with "
        r"\(n\+1\)th (?:value|element) and \(n\+1\)th (?:value|element) with n-th (?:value|"
        r"element) in " + GIVEN + LIST,
        swap_pairs,
        [([1, 2, 3],)],
    ),
    rule(
        "tab_not_word_boundary",
        r"(?:find|return|calculate) (?:the )?length of (?:the )?last word in " + GIVEN + r"string",
        last_word,
        [("xy\tz",)],
    ),
    rule(
        "overwrite_maximum_run",
        r"(?:find|return|count) (?:the )?(?:maximum|longest) run of uppercase characters in "
        + GIVEN
        + r"string",
        run_uppercase,
        [("ABCdE",)],
    ),
    rule(
        "omits_product_tail",
        r"sort dictionary items by (?:the )?tuple product of keys for "
        + GIVEN
        + r"dictionary with tuple keys",
        product_keys,
        [({(2, 2, 5): 1, (3, 3, 1): 2},)],
    ),
    rule(
        "leading_equal_run_only",
        r"(?:find|return) (?:the )?(?:minimum|minimun) number of subsets with distinct elements",
        min_subsets,
        [([1, 2, 2], 3)],
    ),
    rule(
        "omits_last_frequency",
        r"(?:find|return|calculate) (?:the )?difference between (?:the )?highest and "
        r"(?:the )?(?:least|lowest) frequencies in " + GIVEN + LIST,
        frequency_range,
        [([1, 2, 2, 2], 4)],
    ),
    rule(
        "singleton_vowel_neighbors",
        r"count (?:those |the )?characters which have vowels as their neighbou?rs in "
        + GIVEN
        + r"string",
        vowel_neighbors,
        [("q",)],
        faults=("IndexError",),
    ),
    rule(
        "clips_signed_dictionary_sums",
        r"(?:combine|merge) two dictionaries by adding values for (?:common|shared) keys",
        signed_counter,
        [({"a": -2}, {"a": 1})],
    ),
    rule(
        "rejects_canonical_singleton_tuple",
        r"convert " + GIVEN + r"tuple string to " + GIVEN + r"integer tuple",
        canonical_tuple,
        [("(5,)",)],
        faults=("ValueError",),
    ),
    rule(
        "adverbs_early_return",
        r"(?:find|return) all adverbs and their positions in " + GIVEN + r"sentence" + METHOD,
        adverbs_complete,
        [("Run quickly and move quietly.",)],
        calibration="visible_call",
    ),
    rule(
        "uppercase_initial_only",
        r"(?:sum|add) (?:the )?length(?:s)? of (?:the )?names (?:of|in) "
        + GIVEN
        + r"list of names after removing (?:the )?names that start with "
        + GIVEN
        + r"lowercase letter",
        names_exclusion,
        [(["NASA"],)],
    ),
    rule(
        "omits_31_day_months",
        CHECK + GIVEN + r"month name (?:contains|has) 31 days(?: or not)?",
        month_days,
        [(n,) for n in ("January", "March", "May", "July", "August", "October", "December")],
    ),
    rule(
        "vowel_categories",
        r"accept " + GIVEN + r"strings? which contain(?:s)? all vowels",
        vowel_cover,
        [("AaEeI",)],
    ),
    rule(
        "lexicographic_minimum_length",
        r"(?:find|return) (?:the )?list of lists with minimum length",
        minimum_rows,
        [([[0, 1], [2]],)],
    ),
    rule(
        "aliased_column",
        r"(?:extract|select|return) " + GIVEN + r"specified column from " + GIVEN + r"nested list",
        select_column,
        [([ALIAS, ALIAS], 0)],
    ),
    rule(
        "reverse_polar_conversion",
        r"convert polar coordinates to (?:rectangular|cartesian) coordinates",
        polar,
        [(2, 0)],
        calibration="visible_call",
    ),
    rule(
        "permutation_ignores_suffix",
        CHECK + GIVEN + r"two (?:given )?strings are permutations of each other",
        lambda args, got: truth(got, Counter(args[0]) == Counter(args[1])),
        [("ab", "ac")],
    ),
    rule(
        "factorial_suffix",
        r"(?:find|return|calculate) (?:the )?last two digits (?:in|of) (?:the )?factorial of "
        + GIVEN
        + r"number",
        lambda args, got: type(got) is int
        and got == small_factorial(args[0]) % 100
        or type(got) is str
        and got == f"{small_factorial(args[0]) % 100:02d}",
        [(10,)],
    ),
    rule(
        "unreachable_reverse_replacement",
        r"(?:replace|substitute) whitespaces? with "
        + GIVEN
        + r"underscore and vice versa in "
        + GIVEN
        + r"string"
        + METHOD,
        replace_both,
        [("alpha_beta",)],
    ),
    rule(
        "literal_search_span",
        r"(?:search|find) "
        + GIVEN
        + r"literals? string in "
        + GIVEN
        + r"string and also find the location within the original string where the pattern occurs"
        + METHOD,
        literal_position,
        literal_probe,
    ),
    rule(
        "literal_substring_span",
        r"(?:find|return) (?:the )?occurrence and position of "
        + GIVEN
        + r"substrings? within "
        + GIVEN
        + r"string",
        literal_position,
        literal_probe,
    ),
    rule(
        "unescaped_literal_prefix",
        CHECK + GIVEN + r"string starts with " + GIVEN + r"substring" + METHOD,
        literal_prefix,
        literal_probe,
    ),
    rule(
        "terminal_date",
        r"(?:extract|find|return) (?:the )?year, month and (?:date|day) from "
        + GIVEN
        + r"url"
        + METHOD,
        url_date,
        [("https://example.invalid/2024/01/09",)],
    ),
    rule(
        "singleton_two_characters",
        CHECK + GIVEN + r"string is made up of two alternating characters(?: or not)?",
        alternating,
        [("a",)],
        faults=("IndexError",),
    ),
    rule(
        "empty_inversion_count_undefined",
        r"(?:find|count|calculate) (?:the )?min(?:imum)? adjacent swaps required to sort "
        + GIVEN
        + r"binary (?:array|list)",
        inversions,
        [([], 0)],
        faults=("IndexError",),
    ),
    rule(
        "vertical_parallel_lines",
        CHECK + GIVEN + r"two (?:given )?lines are parallel(?: or not)?",
        parallel_lines,
        [([1, 0, 2], [1, 0, 3])],
        faults=("ZeroDivisionError",),
        calibration="implicit_line",
    ),
    rule(
        "bitwise_excludes_real_triangle_sides",
        r"(?:print )?" + CHECK + GIVEN + r"triangle is scalene(?: or not)?",
        scalene,
        [(2.5, 3.5, 4.5)],
        faults=("TypeError",),
    ),
    rule(
        "signed_gcd",
        r"(?:find|calculate|return) (?:the )?greatest common divisor(?: \\(gcd\\))? of two "
        r"integers(?: (?:by )?using recursion)?",
        lambda args, got: equality(got, gcd(*args)),
        [(-2, 4)],
        passive=signed_gcd_cycle,
    ),
)


def dispatch(text):
    """Return the rules whose pattern matches the normalized task text."""
    q = " ".join(text.casefold().split())
    return tuple(r for r in RULES if r.pattern.fullmatch(q))


def observe(rule, raw, source, fixture_index=0):
    """Apply one rule to a row; a status starting with 'proved_' rejects the reference."""
    if raw["test_setup_code"].strip() or len(raw["test_list"]) != 3:
        return "unsupported_setup_or_cardinality"
    try:
        target, args, desired = literal_fixture(raw["test_list"][fixture_index])
        if not any(
            isinstance(statement, ast.FunctionDef) and target == statement.name
            for statement in source.body
        ):
            return "unbound_target"
        if rule.calibration == "angle_fixture" and not angle_calibrated(raw):
            return "triangle_representation_unproved"
        if rule.calibration == "implicit_line" and not implicit_line_calibrated(raw):
            return "line_representation_unproved"
        if rule.fixture_invariant:
            return (
                "compatible_visible"
                if rule.oracle(args, desired)
                else "proved_visible_contract_conflict"
            )
        if rule.calibration != "visible_call" and not rule.oracle(args, desired):
            return "fixture_cannot_calibrate"
        observed, got = one_case(source, target, args)
        if observed != "returned" or got != desired:
            return "publisher_call_not_corroborated"
    except (Outside, ArithmeticError, SyntaxError, TypeError, ValueError, RecursionError):
        return "unsupported_fixture"
    supported = False
    probes = rule.probes(args) if callable(rule.probes) else rule.probes
    for probe in probes:
        if probe == args:
            continue
        try:
            # None is an impossible finite result for all admitted probes. Calling
            # the independent oracle here validates applicability even on faults.
            rule.oracle(probe, None)
            state, got = one_case(source, target, probe)
            if state == "returned":
                supported = True
                if not rule.oracle(probe, got):
                    return "proved_contract_probe"
            elif state.startswith("modeled_fault:") and state.split(":", 1)[1] in rule.faults:
                return "proved_contract_fault"
            elif state == "unknown" and rule.passive and rule.passive(source, target, probe):
                return "proved_passive_ast_fixed_point"
        except (Outside, ArithmeticError, SyntaxError, TypeError, ValueError, RecursionError):
            continue
    return "probe_compatible" if supported else "probe_unresolved"


# Variants of two rules: the gcd rule also probes negative operands, and the triangle rule
# probes the six orderings of a 3-4-5 triangle on every published test.
_GCD = next(r for r in RULES if r.family == "signed_gcd")
_SIGNED_GCD = replace(
    _GCD,
    pattern=re.compile(_GCD.pattern.pattern.replace(r"\\(", r"\(").replace(r"\\)", r"\)")),
    probes=((-2, 4), (4, -2), (-6, -9)),
)
_TRIANGLE = replace(
    next(r for r in RULES if r.family == "first_side_right_angle"),
    probes=tuple(sorted(set(permutations((3, 4, 5))))),
)


def reference_reason(raw):
    """Return the family of the first rule that shows the reference wrong, or None."""
    rules = dispatch(raw["text"])
    normalized = " ".join(raw["text"].casefold().split())
    gcd = _SIGNED_GCD.pattern.fullmatch(normalized) is not None
    if not (rules or gcd or EXPLICIT.fullmatch(normalized.rstrip(".?!"))):
        return None
    try:
        source = parsed(raw["code"])
        compile(source, "<MBPP catalog reference>", "exec", dont_inherit=True)
        if prime_failure(raw, source):
            return "prime_predicate"
    except (Outside, SyntaxError, TypeError, ValueError, RecursionError):
        return None
    for rule in rules:
        if observe(rule, raw, source).startswith("proved_"):
            return rule.family
    if gcd and observe(_SIGNED_GCD, raw, source).startswith("proved_"):
        return _SIGNED_GCD.family
    if any(rule.family == _TRIANGLE.family for rule in rules):
        for index in range(len(raw["test_list"])):
            if observe(_TRIANGLE, raw, source, index).startswith("proved_"):
                return _TRIANGLE.family
    return None
