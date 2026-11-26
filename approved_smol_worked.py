"""Verify whole original direct-calculation chats, including exact worked steps."""
import ast
from fractions import Fraction
import operator
import re

from scripts.data_audit.catalog_contracts import _TRANSLATE, direct_turn

_NUMBER = r'-?[0-9]{1,8}(?:\.[0-9]{1,6})?'
_EXPR = re.compile(r'[0-9 .+*/()\-]{3,80}')
_PROMPT = re.compile(r'(?:What is |Calculate the equation )?(.+?)[?.]', re.I)
_BINARY = {ast.Add: ('+', operator.add), ast.Sub: ('-', operator.sub), ast.Mult: ('*', operator.mul), ast.Div: ('/', operator.truediv)}
_OPEN = (
    'To solve this expression, we need to follow the order of operations, often remembered by the acronym PEMDAS: '
    'Parentheses, Exponents, Multiplication and Division, and Addition and Subtraction. ',
    'To solve this expression, we follow the order of operations. ',
)
_STEP = rf'(?P<left>{_NUMBER}) (?P<op>[+*/-]) (?P<right>{_NUMBER})'
_ARITHMETIC_STEP = re.compile(rf'(?P<kind>multiplication|division) (?:operation, )?{_STEP}(?:, which)? equals (?P<out>{_NUMBER})')
_PAREN_STEP = re.compile(rf'Following the order of operations, we start by evaluating the expression inside the parentheses, '
                         rf'{_STEP}, which equals (?P<out>{_NUMBER})\. ')
_FINAL_ONE = re.compile(rf'Then, we proceed with the (?:subtraction and addition|addition and subtraction) operations from left to right\. '
                       rf'(?:So, we first subtract|We subtract) (?P<sub>{_NUMBER}) from (?P<start>{_NUMBER}), which gives (?P<partial>{_NUMBER})\. '
                       rf'Finally, we add (?P<add>{_NUMBER}) to (?P<partial_echo>{_NUMBER}), resulting in a final answer of (?P<out>{_NUMBER})\.')
_FINAL_TWO = re.compile(rf'(?:Finally, we proceed with the addition and subtraction operations from left to right\. We subtract|'
                       rf'Then, we proceed with the addition and subtraction operations from left to right\. We subtract) '
                       rf'(?P<sub>{_NUMBER}) from (?P<start>{_NUMBER}), which gives (?P<partial>{_NUMBER}), and then add '
                       rf'(?P<add>{_NUMBER}) to (?P<partial_echo>{_NUMBER}), resulting in a final answer of (?P<out>{_NUMBER})\.')


def _arithmetic(text):
    if not _EXPR.fullmatch(text):
        raise ValueError
    parsed = ast.parse(text, mode='eval').body
    def convert(node):
        if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
            return (_BINARY[type(node.op)][0], convert(node.left), convert(node.right))
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            raw = ast.get_source_segment(text, node)
            if re.fullmatch(_NUMBER, raw):
                return Fraction(raw)
        raise ValueError
    return convert(parsed)


def _reduce(tree, step):
    op, a, b, result = step
    if isinstance(tree, tuple):
        if tree == (op, a, b):
            operation = next(fn for sig, fn in _BINARY.values() if sig == op)
            if operation(a,b) != result:
                raise ValueError
            return result, True
        symbol, left, right = tree
        left, found = _reduce(left, step)
        if not found:
            right, found = _reduce(right, step)
        return (symbol, left, right), found
    return tree, False


def _step(match):
    return match['op'], Fraction(match['left']), Fraction(match['right']), Fraction(match['out'])


def explained_turn(prompt, answer):
    if len(prompt) > 120 or len(answer) > 900:
        return None
    q = ' '.join(prompt.translate(_TRANSLATE).split())
    a = ' '.join(answer.translate(_TRANSLATE).split())
    if (prompt := _PROMPT.fullmatch(q)) is None:
        return None
    try:
        tree = _arithmetic(prompt[1])
        steps = []
        if p := _PAREN_STEP.match(a):
            compact = lambda text: text.replace(' ', '')
            if f"({p['left']}{p['op']}{p['right']})" not in compact(prompt[1]):
                return None
            steps.append(_step(p))
            a = a[p.end():]
            prefix = 'Next, we perform the multiplication and division operations. The '
            if not a.startswith(prefix):
                return None
            start, end = a[len(prefix):].split('. Finally, ', 1)
            a = 'Finally, ' + end
            clauses = start.split(', and the ')
            if len(clauses) != 2:
                return None
        else:
            preamble = next((prefix for prefix in _OPEN if a.startswith(prefix)), None)
            if preamble is None:
                return None
            a = a[len(preamble):]
            prefix = 'We start with the '
            if not a.startswith(prefix):
                return None
            middle, end = a[len(prefix):].split('. Then, ', 1)
            a = 'Then, ' + end
            clauses = [middle]
        for clause in clauses:
            if not (m := _ARITHMETIC_STEP.fullmatch(clause)) or m['op'] != ('*' if m['kind'] == 'multiplication' else '/'):
                return None
            steps.append(_step(m))
        last = _FINAL_ONE.fullmatch(a) or _FINAL_TWO.fullmatch(a)
        if last is None:
            return None
        s, n, mid, echo, add, result = (Fraction(last[k]) for k in ('sub', 'start', 'partial', 'partial_echo', 'add', 'out'))
        if mid != echo:
            return None
        steps.extend((('-',n,s,mid), ('+',mid,add,result)))
        for detail in steps:
            tree, found = _reduce(tree, detail)
            if not found:
                return None
        return (prompt[1], str(result), tuple((op, str(a), str(b), str(c)) for op,a,b,c in steps)) if isinstance(tree, Fraction) and tree == result else None
    except (ValueError, SyntaxError, ZeroDivisionError, RecursionError):
        return None


def worked_dialogue(document):
    messages = document['messages']
    if not messages or len(messages) % 2:
        return None
    worked = []
    for q, a in zip(messages[::2], messages[1::2], strict=True):
        if (q['role'], a['role']) != ('user', 'assistant'):
            return None
        prompt, answer = q['content'], a['content']
        if proven := explained_turn(prompt, answer):
            worked.append(proven)
        elif direct_turn(prompt, answer) is None:
            return None
    return tuple(worked) if worked else None


def keep_smoltalk_worked(document, _record):
    return worked_dialogue(document) is not None
