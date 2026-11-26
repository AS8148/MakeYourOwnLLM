"""Selection only: reject source-local counterexamples without executing source code."""
import ast
from fractions import Fraction
import re

from scripts.data_audit.mbpp_contract_v14 import keep_mbpp_reference_v14
from v28_magicoder_complement import keep_remaining_magicoder

_FENCE = r'```(?:python|py)\n(.*?)\n```'
_MARKER = '\nYour code should pass this test:\n'


def _body(source):
    return tuple(ast.dump(node) for node in ast.parse(source).body)


def _single_function(tree, *, module=()):
    if tuple(ast.dump(n) for n in tree.body[:-1]) != module:
        return None
    if not tree.body or not isinstance(fn := tree.body[-1], ast.FunctionDef):
        return None
    args = fn.args
    if (fn.decorator_list or fn.returns or getattr(fn, 'type_params', ()) or args.defaults
            or args.posonlyargs or args.kwonlyargs or args.vararg or args.kwarg
            or any(a.annotation for a in args.args)):
        return None
    return fn, tuple(arg.arg for arg in args.args)


def _same(fn, expected):
    return tuple(ast.dump(n) for n in fn.body) == _body(expected)


def _vowels(fn, x):
    return _same(fn, f'''if len(set({x}).intersection("AEIOUaeiou")) >= 5:
    return 'accepted'
else:
    return 'not accepted' ''')


def _factorial(fn, n):
    if not (len(fn.body) == 4 and isinstance(st := fn.body[1], ast.Assign) and len(st.targets) == 1
            and isinstance(acc := st.targets[0], ast.Name) and isinstance(loop := fn.body[2], ast.For)
            and isinstance(i := loop.target, ast.Name) and len({acc.id, i.id, n}) == 3):
        return False
    return _same(fn, f'''if {n} >= 10:
    return
{acc.id} = 1
for {i.id} in range(1, {n} + 1):
    {acc.id} = ({acc.id} * {i.id}) % 100
return {acc.id}''')


def _integer_gcd(fn, a, b):
    if len(fn.body) != 3:
        return False
    locals_ = []
    for st in fn.body[:2]:
        if not isinstance(st, ast.Assign) or len(st.targets) != 1 or not isinstance(n := st.targets[0], ast.Name):
            return False
        locals_.append(n.id)
    lo, hi = locals_
    if len({a, b, lo, hi, fn.name, 'min', 'max'}) != 7:
        return False
    return _same(fn, f'''{lo} = min({a}, {b})
{hi} = max({a}, {b})
if {lo} == 0:
    return {hi}
elif {lo} == 1:
    return 1
else:
    return {fn.name}({lo}, {hi} % {lo})''')


def _list_column(fn, rows, idx):
    if not (len(fn.body) == 2 and isinstance(st := fn.body[0], ast.Assign) and len(st.targets) == 1
            and isinstance(out := st.targets[0], ast.Name) and isinstance(comp := st.value, ast.ListComp)
            and len(comp.generators) == 1 and isinstance(row := comp.generators[0].target, ast.Name)
            and len({rows, idx, out.id, row.id}) == 4):
        return False
    return _same(fn, f'{out.id} = [{row.id}.pop({idx}) for {row.id} in {rows}]\nreturn {out.id}')


def _swap_tail(fn, seq):
    if not all(isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Tuple)
               and all(isinstance(x, ast.Name) for x in n.targets[0].elts) for n in fn.body[:1]):
        return False
    if not fn.body or len(fn.body[0].targets[0].elts) != 2:
        return False
    a, b = (n.id for n in fn.body[0].targets[0].elts)
    return len({a, b, seq, 'iter', 'list'}) == 5 and _same(fn, f'''{a}, {b} = tee(iter({seq}), 2)
return list(chain.from_iterable(zip_longest({seq}[1::2], {seq}[::2])))''')


def _upper_initial(fn, seq):
    if not (len(fn.body) == 2 and isinstance(st := fn.body[0], ast.Assign) and isinstance(call := st.value, ast.Call)
            and len(call.args) == 1 and isinstance(flt := call.args[0], ast.Call) and len(flt.args) == 2
            and isinstance(lam := flt.args[0], ast.Lambda) and len(lam.args.args) == 1):
        return False
    name = lam.args.args[0].arg
    return _same(fn, f'''{seq} = list(filter(lambda {name}: {name}[0].isupper() and {name}[1:].islower(), {seq}))
return len(''.join({seq}))''')


_MBPP = {
    'accept the strings which contains all vowels': (_vowels, 1, (), 'vowel_categories'),
    'find the last two digits in factorial of a given number': (_factorial, 1, (), 'factorial_suffix'),
    'find the greatest common divisor (gcd) of two integers by using recursion': (_integer_gcd, 2, (), 'signed_gcd'),
    'extract a specified column from a given nested list': (_list_column, 2, (), 'aliased_column'),
    'exchange the position of every n-th value with (n+1)th value and (n+1)th value with n-th value in a given list': (
        _swap_tail, 1, _body('from itertools import zip_longest, chain, tee'), 'odd_swap_tail'),
    'sum the length of the names of a given list of names after removing the names that start with a lowercase letter': (
        _upper_initial, 1, (), 'uppercase_initial_only'),
}


def mbpp_contradiction(document):
    user, assistant = (m['content'] for m in document['messages'])
    q, marker, fixture = user.partition(_MARKER)
    m = re.fullmatch(r'Write a (?:python )?function to (.+)\.', q, re.I)
    if not marker or not m or (case := _MBPP.get(m[1].lower())) is None:
        return None
    check, n, imports, name = case
    if (src := re.fullmatch(_FENCE, assistant, re.S)) is None:
        return None
    try:
        tree = ast.parse(fixture)
        if (len(tree.body) != 1 or not isinstance(st := tree.body[0], ast.Assert) or st.msg is not None
                or not isinstance(test := st.test, ast.Compare) or len(test.ops) != 1 or not isinstance(test.ops[0], ast.Eq)
                or not isinstance(call := test.left, ast.Call) or not isinstance(call.func, ast.Name)
                or call.keywords or len(call.args) != n):
            return None
        ref = _single_function(ast.parse(src[1]), module=imports)
        if ref and ref[0].name == call.func.id and len(ref[1]) == n and check(ref[0], *ref[1]):
            return name
    except (SyntaxError, ValueError, RecursionError):
        return None
    return None


def keep_mbpp(document, record):
    return keep_mbpp_reference_v14(document, record) and mbpp_contradiction(document) is None


_IDENT = r'[A-Za-z_][A-Za-z_0-9]*'
_BOUND = r'[+-]?[0-9]{1,5}(?:\.[0-9]{1,5})?'
_BOUNDED_PROMPT = re.compile(
    rf'(?s).+?\nFunction Signature: *\n```python\ndef (?P<fn>{_IDENT})\((?P<args>{_IDENT}(?:, {_IDENT})*)\):\n    pass\n```\n\n'
    rf'Input:\n(?P<inputs>(?:- `{_IDENT}`: [^\n]+\n)+)\nOutput:\n'
    rf'- Return (?:a|the) single [A-Za-z ]+ within the interval \[(?P<low>{_BOUND})-(?P<high>{_BOUND})\]\.\n\n'
    r'Example:\n```python\n(?P<examples>[^`]+)\n```(?:\n\nNote:\n(?P<note>[^\n]+))?\s*')
_CASE = re.compile(rf'(?P<call>{_IDENT}\(.{{1,500}}\))\s*(?:=>|->|# Output:)\s*(?P<out>{_BOUND})')
_INTERVAL = re.compile(rf'within the interval \[({_BOUND})-({_BOUND})\]', re.I)
_INCLUSIVE = re.compile(rf'should be a number between ({_BOUND}) and ({_BOUND}), inclusive\.', re.I)
_MEAN_NOTE = re.compile(
    rf'In the given examples, the `(?P<mean>{_IDENT})` list contains [a-z]+ [a-z]+, and the '
    rf'`(?P<other>{_IDENT})` list contains [a-z]+ [a-z]+\. '
    rf'The single [a-z ]+ is calculated as the average of the [a-z]+ in the `(?P=mean)` list, '
    rf'which is \({_BOUND} \+ {_BOUND}\) / [1-9][0-9]? = {_BOUND}\.')


def magicoder_bounded_disagreement(document):
    q, a = (m['content'] for m in document['messages'])
    if len(q) > 6000 or len(a) > 6000 or not (prompt := _BOUNDED_PROMPT.fullmatch(q)):
        return None
    # Explicit contract, not an inferred domain from the examples. The witness must
    # satisfy the requested arity and every declared list length.
    names = tuple(prompt['args'].split(', '))
    declarations = re.findall(r'^- `([^`]+)`: A list of [^\n]+\. The length of the list is always ([1-9][0-9]?)\.$',
                              prompt['inputs'], re.M)
    if len(declarations) != len(names) or tuple(x[0] for x in declarations) != names:
        return None
    lengths = tuple(int(x[1]) for x in declarations)
    low, high = Fraction(prompt['low']), Fraction(prompt['high'])
    described = {tuple(map(Fraction, pair)) for pair in _INTERVAL.findall(q)}
    inclusive = {tuple(map(Fraction, pair)) for pair in _INCLUSIVE.findall(q)}
    if described != {(low, high)} or inclusive != described:
        return None
    blocks = list(re.finditer(_FENCE, a, re.S))
    if low >= high or len(blocks) != 1:
        return None
    try:
        ref = _single_function(ast.parse(blocks[0][1]))
        if not ref or ref[0].name != prompt['fn'] or ref[1] != names or {'sum', 'len'} & set(names):
            return None
        fn = ref[0]
        body = fn.body[1:] if ast.get_docstring(fn, clean=False) is not None else fn.body
        actual = tuple(ast.dump(n) for n in body)
        means = [i for i, name in enumerate(names) if actual == _body(f'return sum({name}) / len({name})')]
        if prompt['note'] is not None:
            note = _MEAN_NOTE.fullmatch(prompt['note'])
            if not note or len(means) != 1 or note['mean'] != names[means[0]] or note['other'] not in names:
                return None
        if len(means) != 1:
            return None
        discrepancies = []
        seen = set()
        for line in prompt['examples'].splitlines():
            if (m := _CASE.fullmatch(line)) is None:
                return None
            call = ast.parse(m['call'], mode='eval').body
            if (not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name) or call.func.id != fn.name
                    or call.keywords or len(call.args) != len(names)):
                return None
            args = tuple(ast.literal_eval(node) for node in call.args)
            if any(type(xs) is not list or len(xs) != length
                   or any(type(x) is not int or abs(x) > 10**7 for x in xs)
                   for xs, length in zip(args, lengths, strict=True)):
                return None
            seen.add(tuple(map(tuple, args)))
            values = args[means[0]]
            expected, obtained = Fraction(m['out']), Fraction(sum(values), len(values))
            if not low <= expected <= high:
                return None
            if not low <= obtained <= high:
                discrepancies.append((args, str(expected), str(obtained)))
        return tuple(discrepancies) if len(seen) >= 2 and discrepancies else None
    except (SyntaxError, ValueError, RecursionError):
        return None


def keep_magicoder(document, record):
    return keep_remaining_magicoder(document, record) and magicoder_bounded_disagreement(document) is None
