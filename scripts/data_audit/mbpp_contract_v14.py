"""Three closed normal-domain counterexamples on whole MBPP contracts."""

import ast
import re

from scripts.data_audit.mbpp_contract_v13 import (
    _ast,
    _passive_function,
    keep_mbpp_reference_v13,
)

_PROMPT = re.compile(r'write a (?:python )?function to (check whether the given two arrays are equal or not|count the pairs of reverse strings in the given string list|extract year, month and date from a url by using regex)\.', re.IGNORECASE | re.ASCII)
_KIND = {
    'check whether the given two arrays are equal or not': 'last_comparison',
    'count the pairs of reverse strings in the given string list': 'self_pair',
    'extract year, month and date from a url by using regex': 'terminal_date',
}


def _same_body(func, body):
    expected = _ast(body)
    if expected is None:
        return False
    try:
        return tuple(ast.dump(n) for n in func.body) == tuple(ast.dump(n) for n in expected.body)
    except RecursionError:
        return False


def _visible_lengths(check):
    """Require literal example arrays and arguments equal to their actual lengths."""
    call = check.left
    if len(call.args) != 4 or call.keywords or len(check.ops) != 1 or not isinstance(check.ops[0], ast.Eq):
        return False
    left, right, n, m = call.args
    answer, = check.comparators
    return (isinstance(answer, ast.Constant) and answer.value is True
            and all(isinstance(array, ast.List) and array.elts
                    and all(isinstance(v, ast.Constant) and type(v.value) is int for v in array.elts)
                    and isinstance(size, ast.Constant) and type(size.value) is int and size.value == len(array.elts)
                    for array, size in ((left, n), (right, m))))


def _last_comparison(code, func, params):
    if len(code.body) != 1 or len(params) != 4:
        return False
    a, b, n, m = params
    # With [1, 2], [1, 3] and lengths 2, only index zero is compared;
    # neither positionwise nor multiset equality holds for the inputs.
    for loop in func.body:
        if isinstance(loop, ast.For) and isinstance(loop.target, ast.Name):
            i = loop.target.id
            return _same_body(func, f'''if {n} != {m}:
    return False
{a}.sort()
{b}.sort()
for {i} in range(0, {n} - 1):
    if {a}[{i}] != {b}[{i}]:
        return False
return True''')
    return False


def _self_pair(code, func, params):
    if len(code.body) != 1 or len(params) != 1 or len(func.body) != 2:
        return False
    out, _ = func.body
    if not isinstance(out, ast.Assign) or len(out.targets) != 1 or not isinstance(out.targets[0], ast.Name):
        return False
    call = out.value
    if not isinstance(call, ast.Call) or len(call.args) != 1 or not isinstance(comp := call.args[0], ast.ListComp):
        return False
    if len(gens := comp.generators) != 2 or not all(isinstance(g.target, ast.Name) for g in gens):
        return False
    seq, = params
    i, j = (g.target.id for g in gens)
    result = out.targets[0].id
    if len({seq,i,j,result,'sum','len','str','list','range','reversed'}) != 10:
        return False
    # A singleton palindrome supplies one self-comparison, but no pair of positions.
    return _same_body(func, f"{result} = sum([1 for {i} in range(0, len({seq})) for {j} in range({i}, len({seq})) if {seq}[{j}] == str(''.join(list(reversed({seq}[{i}]))))])\nreturn str({result})")


def _terminal_date(code, func, params):
    if len(params) != 1 or len(code.body) != 2 or not isinstance(imp := code.body[0], ast.Import):
        return False
    if [(n.name, n.asname) for n in imp.names] != [('re', None)] or params[0] == 're':
        return False
    # The contract covers a date at the end of a URL path as well as an interior path segment.
    return _same_body(func, rf"return re.findall(r'/(\d{{4}})/(\d{{1,2}})/(\d{{1,2}})/', {params[0]})")


_CHECKS = {'last_comparison': _last_comparison, 'self_pair': _self_pair, 'terminal_date': _terminal_date}


def historic_contract_failure(document):
    user, assistant = document['messages']
    prompt, _, test = user['content'].partition('\nYour code should pass this test:\n')
    if not (m := _PROMPT.fullmatch(prompt)):
        return None
    kind = _KIND[m[1].lower()]
    text = re.fullmatch(r'```python\n(.*)\n```', assistant['content'], re.DOTALL)
    code, exposed = _ast(text[1]) if text else None, _ast(test)
    if not code or not code.body or not isinstance(func := code.body[-1], ast.FunctionDef):
        return None
    if not exposed or len(exposed.body) != 1 or not isinstance(exposed.body[0], ast.Assert):
        return None
    check = exposed.body[0].test
    if not isinstance(check, ast.Compare) or not isinstance(check.left, ast.Call) or not isinstance(check.left.func, ast.Name) or check.left.func.id != func.name:
        return None
    args = func.args
    if not _passive_function(func) or args.posonlyargs:
        return None
    params = [a.arg for a in args.args]
    if kind == 'last_comparison' and (
        not _visible_lengths(check) or 'range' in params
        or any(isinstance(n, ast.For) and isinstance(n.target, ast.Name)
               and (n.target.id in params or n.target.id == 'range') for n in func.body)
    ):
        return None
    return kind if _CHECKS[kind](code,func,params) else None


def keep_mbpp_reference_v14(document, record):
    return keep_mbpp_reference_v13(document, record) and historic_contract_failure(document) is None
