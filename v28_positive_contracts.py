"""Static audit predicates. No supplied program, assertion, calculator or reward is run."""
import ast
from functools import partial
from fractions import Fraction
import operator as op
import re

from scripts.data_audit.gsm8k_filters import _has_worked_trace
from scripts.data_audit.pretrain_quality import _exact_outcome, _OPERATORS, _DOCTEST
from scripts.data_audit.sft import arithmetic

NUM = re.compile(r'(?<![\w.])[$]?(?P<n>[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?)(?!\w|\.\d)')
WORDS = re.compile(r'\b[a-z]{2,}\b', re.I)
PROSE = re.compile(r'\b(?:total|altogether|remaining|remain|left|each|per|more|less|difference|sum|product|divide[ds]?|multiply|add[sed]*|subtract[sed]*|average|cost|spend|spent|earn\w*|take[sn]?|need\w*|using|therefore|thus|now|then)\b', re.I)
SIGNED_LITERAL = re.compile(r'[+\-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+)\Z')


def numerals(s):
    return {Fraction(m['n'].replace(',', '')) for m in NUM.finditer(s) if len(m['n']) < 30}


def operands(expr):
    expr = expr.translate(_OPERATORS).replace(',', '').strip()
    if len(expr) > 100:
        return None
    try:
        node = ast.parse(expr, mode='eval').body
    except (ValueError, SyntaxError, RecursionError):
        return None
    def visit(n):
        if isinstance(n, ast.BinOp) and type(n.op) in (ast.Add, ast.Sub, ast.Mult, ast.Div):
            return visit(n.left) | visit(n.right)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)) and isinstance(n.operand, ast.Constant):
            text = ast.get_source_segment(expr, n.operand)
            if SIGNED_LITERAL.fullmatch(text):
                return {Fraction(text) * (-1 if isinstance(n.op, ast.USub) else 1)}
        if isinstance(n, ast.Constant):
            text = ast.get_source_segment(expr, n)
            if SIGNED_LITERAL.fullmatch(text):
                return {Fraction(text)}
        raise ValueError
    try:
        return frozenset(visit(node)) if isinstance(node, ast.BinOp) else None
    except ValueError:
        return None


def explanatory(text):
    return len(WORDS.findall(text)) >= 4 and PROSE.search(text) is not None


def gsm_chain(doc):
    """All terminal ancestors locally narrated and all other literals in the prompt.

    Literal identity is evidence of linkage only, not an interpretation of units or story.
    A bridge must refer to a numerically unique prior result not also in the prompt.
    """
    prompt, answer = (m['content'] for m in doc['messages'])
    if not _has_worked_trace(doc):
        return None
    supplied = numerals(prompt)
    prior = {}
    steps = []
    for i, part in enumerate(answer):
        if part['type'] != 'python':
            continue
        expr = part['text']
        vals = operands(expr)
        result = arithmetic(expr)
        prose = answer[i - 1]['text'].lstrip()
        # Do not credit the preceding tool's immediate numeric echo as narration.
        if steps:
            prose = re.sub(r'^[$]?[+\-]?[\d,.]+[.!?]?(?:\s+|$)', '', prose, count=1)
        if not vals or not explanatory(prose) or result is None or vals.isdisjoint(numerals(prose)):
            return None
        dependencies = set()
        for v in vals - supplied:
            if v not in prior or prior[v] is None:
                return None
            dependencies.add(prior[v])
        linked = dependencies.union(*(steps[k][0] for k in dependencies))
        steps.append((linked, result, expr))
        prior[result] = None if result in prior else len(steps) - 1
    if len(steps) < 2 or len(steps[-1][0]) != len(steps) - 1:
        return None
    return tuple((s[2], str(s[1])) for s in steps)


def math_link(doc):
    """Two explained exact bare equalities with an explicit numerical bridge.

    Requires independently narrated operand on each adjacent prose line; counts
    exact arithmetic and written linkage, not the truth of the surrounding article.
    """
    if doc.count('=') < 2:
        return ()
    previous = None
    pairs = set()
    lines = doc.splitlines()
    for i in range(1, len(lines)):
        line, prose = lines[i], lines[i - 1]
        if '=' not in line or '=' in prose or not explanatory(prose):
            continue
        outcome = _exact_outcome(line)
        if outcome is None or outcome[0] is not None:
            continue
        vals = operands(line.strip().strip('$').split('=')[0])
        if not vals or vals.isdisjoint(numerals(prose)):
            continue
        result = outcome[1]
        if previous is not None:
            j, bridge, lhs = previous
            if i - j <= 6 and result != bridge and bridge in vals and bridge in numerals(prose) and abs(bridge) > 1:
                pairs.add((lhs, line.strip()))
        previous = i, result, line.strip()
    return pairs


class Outside(Exception):
    pass


BINARY = {ast.Add: op.add, ast.Sub: op.sub, ast.Mult: op.mul, ast.FloorDiv: op.floordiv,
          ast.Mod: op.mod, ast.BitAnd: op.and_, ast.BitOr: op.or_, ast.BitXor: op.xor}
UNARY = {ast.UAdd: op.pos, ast.USub: op.neg, ast.Not: op.not_}
COMPARE = {ast.Lt: op.lt, ast.LtE: op.le, ast.Gt: op.gt, ast.GtE: op.ge, ast.Eq: op.eq,
           ast.NotEq: op.ne, ast.In: lambda a,b: a in b, ast.NotIn: lambda a,b: a not in b}
BUILTINS = {f.__name__: f for f in (abs, all, any, bool, divmod, len, list, max, min, sorted, str, sum, tuple)}
METHODS = {str: {'lower', 'upper', 'strip', 'lstrip', 'rstrip', 'count', 'startswith', 'endswith', 'replace', 'split', 'join', 'find', 'isdigit', 'isalpha', 'isalnum'},
           list: {'count', 'index'}, tuple: {'count', 'index'}}
METHOD_NAMES = frozenset().union(*METHODS.values())
FAILED = (Outside, ValueError, SyntaxError, ArithmeticError, IndexError, TypeError, KeyError, RecursionError)


def budget(v, depth=0):
    t = type(v)
    if depth > 4:
        raise Outside
    if t is int and v.bit_length() <= 128 or t in (bool, type(None)):
        return v
    if t is str and len(v) <= 512:
        return v
    if t in (list, tuple) and len(v) <= 64:
        for item in v:
            budget(item, depth + 1)
        return v
    if t is dict and len(v) <= 64:
        for k, item in v.items():
            budget(k, depth + 1)
            budget(item, depth + 1)
        return v
    raise Outside


def parsed(text, mode='exec'):
    if len(text) > 12_000:
        raise Outside
    return ast.parse(text, mode=mode)


def fixture(call, expected):
    if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and not call.keywords):
        raise Outside
    return call.func.id, tuple(budget(ast.literal_eval(x)) for x in call.args), budget(ast.literal_eval(expected))


def assertion(n):
    if isinstance(n, ast.Assert) and isinstance(c := n.test, ast.Compare) and len(c.ops) == 1 and isinstance(c.ops[0], ast.Eq):
        return fixture(c.left, c.comparators[0])
    raise Outside


def distinct(xs):
    # repr is deterministic for admitted concrete builtin literals and separates 1/True.
    names = {name for name, _, _ in xs}
    return len(names) == 1 and len({repr(ys) for _, ys, _ in xs}) >= 2 and len({repr(z) for _, _, z in xs}) >= 2


def compare_type(a, b):
    if type(a) is not type(b):
        return False
    if type(a) in (list, tuple):
        return len(a) == len(b) and all(compare_type(x, y) for x, y in zip(a, b))
    if type(a) is dict:
        return repr(a) == repr(b)
    return a == b


def prepare_calculator(fn):
    """Validate the entire function AST, including unreachable statements and operands."""
    if not isinstance(fn, ast.FunctionDef):
        raise Outside
    sig = fn.args
    params = tuple(a.arg for a in sig.args)
    if (fn.decorator_list or fn.returns or getattr(fn, 'type_params', ()) or sig.posonlyargs or sig.kwonlyargs
            or sig.vararg or sig.kwarg or sig.defaults or any(a.annotation for a in sig.args)
            or fn.name == '__debug__' or '__debug__' in params or len(set(params)) != len(params)):
        raise Outside
    body = fn.body[1:] if ast.get_docstring(fn, clean=False) is not None else fn.body
    locals_ = set(params)
    shadowed = set(params)
    for n in ast.walk(fn):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            if n.id == '__debug__':
                raise Outside
            shadowed.add(n.id)
        if isinstance(n, ast.Assign):
            locals_.update(x.id for x in n.targets if isinstance(x, ast.Name))

    def expression(n, scope):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.id in scope:
            return
        if isinstance(n, ast.Constant):
            budget(n.value)
            return
        if isinstance(n, (ast.List, ast.Tuple)) and isinstance(n.ctx, ast.Load):
            children = n.elts
        elif isinstance(n, ast.BinOp) and type(n.op) in BINARY:
            children = (n.left, n.right)
        elif isinstance(n, ast.UnaryOp) and type(n.op) in UNARY:
            children = (n.operand,)
        elif isinstance(n, ast.BoolOp) and type(n.op) in (ast.And, ast.Or):
            children = n.values
        elif isinstance(n, ast.Compare) and all(type(k) in COMPARE for k in n.ops):
            children = (n.left, *n.comparators)
        elif isinstance(n, ast.IfExp):
            children = (n.test, n.body, n.orelse)
        elif isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Load):
            if isinstance(n.slice, ast.Slice):
                children = (n.value, *(x for x in (n.slice.lower, n.slice.upper, n.slice.step) if x is not None))
            else:
                children = (n.value, n.slice)
        elif isinstance(n, ast.ListComp) and len(n.generators) == 1:
            g = n.generators[0]
            if g.is_async or not isinstance(g.target, ast.Name):
                raise Outside
            expression(g.iter, scope)
            scope = scope | {g.target.id}
            children = (*g.ifs, n.elt)
        elif isinstance(n, ast.Call) and not n.keywords and len(n.args) <= 4:
            if isinstance(n.func, ast.Name) and n.func.id in BUILTINS and n.func.id not in shadowed:
                children = n.args
            elif isinstance(n.func, ast.Attribute) and n.func.attr in METHOD_NAMES:
                children = (n.func.value, *n.args)
            else:
                raise Outside
        else:
            raise Outside
        for child in children:
            expression(child, scope)

    pending = list(body)
    while pending:
        n = pending.pop()
        if isinstance(n, ast.Return):
            if n.value is not None:
                expression(n.value, locals_)
        elif isinstance(n, ast.Assign) and len(n.targets) == 1 and isinstance(n.targets[0], ast.Name):
            expression(n.value, locals_)
        elif isinstance(n, ast.If):
            expression(n.test, locals_)
            pending.extend(n.body)
            pending.extend(n.orelse)
        else:
            raise Outside
    return partial(_calculate, body, params)


def _calculate(body, params, args):
    """Reduce one concrete input with the same closed grammar, without running Python source."""
    rest = 1600

    def value(n, env):
        nonlocal rest
        rest -= 1
        if rest < 0:
            raise Outside
        if isinstance(n, ast.Name):
            if n.id in env:
                return env[n.id]
            raise Outside
        if isinstance(n, ast.Constant):
            return budget(n.value)
        if isinstance(n, (ast.List, ast.Tuple)):
            values = [value(x, env) for x in n.elts]
            return budget(values if isinstance(n, ast.List) else tuple(values))
        if isinstance(n, ast.BinOp) and type(n.op) in BINARY:
            a, b = value(n.left, env), value(n.right, env)
            if isinstance(n.op, (ast.FloorDiv, ast.Mod, ast.BitAnd, ast.BitOr, ast.BitXor)) and (type(a) not in (int, bool) or type(b) not in (int, bool)):
                raise Outside
            if isinstance(n.op, ast.Mult) and ((type(a) in (str, tuple, list) and type(b) is int and b > 64) or
                                                (type(b) in (str, tuple, list) and type(a) is int and a > 64)):
                raise Outside
            return budget(BINARY[type(n.op)](a, b))
        if isinstance(n, ast.UnaryOp):
            return budget(UNARY[type(n.op)](value(n.operand, env)))
        if isinstance(n, ast.BoolOp):
            out = value(n.values[0], env)
            for x in n.values[1:]:
                if bool(out) != isinstance(n.op, ast.And):
                    break
                out = value(x, env)
            return out
        if isinstance(n, ast.Compare):
            a = value(n.left, env)
            for operator, right in zip(n.ops, n.comparators, strict=True):
                b = value(right, env)
                if not COMPARE[type(operator)](a, b):
                    return False
                a = b
            return True
        if isinstance(n, ast.IfExp):
            return value(n.body if value(n.test, env) else n.orelse, env)
        if isinstance(n, ast.Subscript):
            seq = value(n.value, env)
            if isinstance(n.slice, ast.Slice):
                idx = slice(*(None if x is None else value(x, env) for x in (n.slice.lower, n.slice.upper, n.slice.step)))
            else:
                idx = value(n.slice, env)
            return budget(seq[idx])
        if isinstance(n, ast.ListComp) and len(n.generators) == 1:
            g = n.generators[0]
            if g.is_async or not isinstance(g.target, ast.Name):
                raise Outside
            out = []
            for x in value(g.iter, env):
                frame = {**env, g.target.id: x}
                if all(value(f, frame) for f in g.ifs):
                    out.append(value(n.elt, frame))
            return budget(out)
        if isinstance(n, ast.Call) and not n.keywords and len(n.args) <= 4:
            args = [value(x, env) for x in n.args]
            if isinstance(n.func, ast.Name):
                return budget(BUILTINS[n.func.id](*args))
            if isinstance(n.func, ast.Attribute):
                owner = value(n.func.value, env)
                if n.func.attr in METHODS.get(type(owner), ()):
                    return budget(getattr(type(owner), n.func.attr)(owner, *args))
        raise Outside

    def block(body, env):
        for node in body:
            if isinstance(node, ast.Return):
                return node.lineno, value(node.value, env) if node.value is not None else None
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                env[node.targets[0].id] = value(node.value, env)
            elif isinstance(node, ast.If):
                out = block(node.body if value(node.test, env) else node.orelse, env)
                if out is not None:
                    return out
            else:
                raise Outside
        return None

    result = block(body, dict(zip(params, args, strict=True)))
    if result is None:
        raise Outside
    return result


def check_examples(fn, xs):
    checked = _check_examples_with_calculator(fn, xs)
    return checked[1] if checked is not None else None


def _check_examples_with_calculator(fn, xs):
    if not distinct(xs) or any(name != fn.name for name, _, _ in xs):
        return None
    try:
        calculate = prepare_calculator(fn)
        observed = [calculate(args) for _, args, _ in xs]
    except FAILED:
        return None
    agreements = [compare_type(out, expected) for (_, out), (_, _, expected) in zip(observed, xs, strict=True)]
    if not all(agreements):
        return calculate, (False, sum(agreements), len(agreements))
    return calculate, (True, len({(repr(i), repr(o)) for _, i, o in xs}), len({line for line, _ in observed}))


def documented_examples(source):
    # Module-level contexts deliberately limited to rule out global shadows or
    # mutations. In particular no arbitrary calls, imports, decorators or setup.
    if '>>>' not in source and 'assert ' not in source or len(source) > 12_000:
        return ()
    try:
        module = parsed(source)
    except FAILED:
        return ()
    body = module.body[1:] if ast.get_docstring(module, clean=False) is not None else module.body
    if not body or not isinstance(fn := body[0], ast.FunctionDef):
        return ()
    doc = ast.get_docstring(fn, clean=False) or ''
    prose = doc.split('>>>', 1)[0]
    if len(WORDS.findall(prose)) < 5:
        return ()
    try:
        matches = tuple(_DOCTEST.finditer(doc))
        if len(matches) != doc.count('>>>'):
            return ()
        cases = [fixture(parsed(m[1].strip(), 'eval').body, parsed(m[2].strip(), 'eval').body)
                 for m in matches]
        cases.extend(assertion(n) for n in body[1:])
    except FAILED:
        return ()
    hit = check_examples(fn, cases)
    return tuple(repr(row) for row in cases) if hit and hit[0] else ()
