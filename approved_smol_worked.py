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

_POSITIVE = r'[1-9][0-9]{0,5}'
_WHOLE = r'(?:0|[1-9][0-9]{0,5})'
_FEET = r'(?:foot|feet)'
_WELL_PROMPT = re.compile(
    rf'If a snail is at the bottom of a ({_POSITIVE})-foot well, and each day it climbs up ({_POSITIVE}) {_FEET}, '
    rf'but at night, it slips back ({_WHOLE}) {_FEET}\. How many days will it take for the snail to reach the top of the well[?.]',
    re.I,
)
_WELL_ANSWER = re.compile(
    r"To solve this problem, we need to understand the pattern of the snail's movement\. "
    rf'During the day, it climbs up ({_POSITIVE}) {_FEET}, and at night, it slips back ({_WHOLE}) {_FEET}\. '
    rf'So, the net progress the snail makes each day is ({_POSITIVE}) {_FEET} up minus ({_WHOLE}) {_FEET} down, which equals ({_POSITIVE}) {_FEET}\. '
    rf"However, on the final day of climbing, the snail won't slip back ({_WHOLE}) {_FEET} because it will have reached "
    r"the top of the well and won't be able to slip back\. "
    r"So, to find the number of days it takes for the snail to reach the top, we first subtract the final day's climb from the total height of the well\. "
    rf'This leaves us with the distance the snail needs to cover at the rate of ({_POSITIVE}) {_FEET} per day\. '
    rf"The total height of the well is ({_POSITIVE}) {_FEET}\. If we subtract the final day's climb of ({_POSITIVE}) {_FEET} "
    rf'from this, we get ({_POSITIVE}) - ({_POSITIVE}) = ({_WHOLE}) {_FEET}\. '
    rf'This ({_WHOLE})-foot distance is what the snail needs to cover at the rate of ({_POSITIVE}) {_FEET} per day, slipping back each night\. '
    rf'Since ({_WHOLE}) {_FEET} at ({_POSITIVE}) {_FEET} per day will take ({_WHOLE}) days?, and we still need to account for '
    rf"the final day's climb, the total number of days it will take the snail to reach the top of the well is ({_WHOLE}) \+ 1 = ({_POSITIVE}) days?\.",
    re.I,
)

_NAME = r'[A-Z][a-z]{0,23}'
_DOLLARS = r'(?:[0-9]{1,9}|[1-9][0-9]{0,2}(?:,[0-9]{3}){1,2})(?:\.[0-9]{1,2})?'
_PERCENT = r'[0-9]{1,3}(?:\.[0-9]{1,2})?'
_DISTRIBUTION_PROMPT = re.compile(
    rf'(?P<name>{_NAME}) has ({_DOLLARS}) dollars in (?P<possessive>her|his) bank that (?P<subject>she|he) '
    rf'wants to give equally to (?P=possessive) ({_POSITIVE}) children\. What is the total amount of money that each child '
    rf'receives if first (?P=subject) gives ({_PERCENT})% of the money \(({_DOLLARS}) dollars\) to (?P=possessive) grandkids'
    rf'(?: since they (?:are )?{_POSITIVE} small babies)?[?.]',
    re.I,
)
_DISTRIBUTION_ANSWER = re.compile(
    rf'Initially, (?P<name>{_NAME}) has ({_DOLLARS}) dollars\. (?P<subject>She|He) gives ({_PERCENT})% of this amount, '
    rf'which is ({_DOLLARS}) dollars, to (?P<possessive>her|his) grandkids\. To find out how much money is left after giving '
    rf'({_DOLLARS}) dollars to the grandkids, we need to subtract this amount from the initial amount\. '
    rf'So, ({_DOLLARS}) - ({_DOLLARS}) = ({_DOLLARS}) dollars\. Now, (?P=name) wants to divide this remaining amount '
    rf'equally among (?P=possessive) ({_POSITIVE}) children\. To find out how much each child will get, we divide '
    rf'({_DOLLARS}) dollars by ({_POSITIVE})\. ({_DOLLARS}) / ({_POSITIVE}) = ({_DOLLARS}) dollars\. '
    rf'So, each child will receive ({_DOLLARS}) dollars\.',
    re.I,
)

_INTEGER = r'-?[0-9]{1,6}'
_PRODUCT = r'-?[0-9]{1,12}'
_CONJUGATE_PROMPT = re.compile(
    rf'What is the result of multiplying the numerator and denominator of ({_INTEGER}) */ *({_INTEGER}) '
    r'by the conjugate of its denominator(?: over itself)?[?.]', re.I,
)
_CONJUGATE_ANSWER = re.compile(
    rf'Since ({_INTEGER}) is real, its complex conjugate is ({_INTEGER})\. '
    rf'Multiplying the fraction by ({_INTEGER}) */ *({_INTEGER}) multiplies both its numerator and its denominator by ({_INTEGER}): '
    rf'\(({_INTEGER}) */ *({_INTEGER})\) \* \(({_INTEGER}) */ *({_INTEGER})\) = ({_PRODUCT}) */ *({_PRODUCT})\.',
    re.I,
)


def _quantity(text):
    return Fraction(text.replace(',', ''))


def _claims_match(actual, expected, parse=int):
    return all(parse(text) == value for text, value in zip(actual, expected, strict=True))


def _proof(prompt, result, steps):
    return prompt, str(result), tuple((op, str(a), str(b), str(c)) for op, a, b, c in steps)


def _well_turn(q, a):
    if not (prompt := _WELL_PROMPT.fullmatch(q)) or not (answer := _WELL_ANSWER.fullmatch(a)):
        return None
    depth, climb, slip = map(int, prompt.groups())
    net, remaining = climb - slip, depth - climb
    if net <= 0 or remaining < 0:
        return None
    # Round up the completed day/night cycles; no slip follows the last climb.
    nights = (remaining + net - 1) // net
    days = nights + 1
    if _claims_match(answer.groups(), (
        climb, slip, climb, slip, net, slip, net, depth, climb, depth, climb, remaining,
        remaining, net, remaining, net, nights, nights, days,
    )):
        return _proof(q, days, (
            ('-', climb, slip, net), ('-', depth, climb, remaining),
            ('ceil/', remaining, net, nights), ('+', nights, 1, days),
        ))
    return None


def _distribution_turn(q, a):
    if not (prompt := _DISTRIBUTION_PROMPT.fullmatch(q)) or not (answer := _DISTRIBUTION_ANSWER.fullmatch(a)):
        return None
    if any(prompt[k].lower() != answer[k].lower() for k in ('name', 'subject', 'possessive')):
        return None
    _, total, possessive, subject, children, percentage, gift = prompt.groups()
    if (possessive.lower(), subject.lower()) not in (('her', 'she'), ('his', 'he')):
        return None
    total, percentage, gift = map(_quantity, (total, percentage, gift))
    children = int(children)
    if percentage > 100 or gift != total * percentage / 100:
        return None
    remaining = total - gift
    share = remaining / children
    _, given_total, _, given_percentage, given_gift, _, *steps = answer.groups()
    if _claims_match((given_total, given_percentage, given_gift, *steps), (
        total, percentage, gift, gift, total, gift, remaining,
        children, remaining, children, remaining, children, share, share,
    ), _quantity):
        return _proof(q, share, (('percent', total, percentage, gift), ('-', total, gift, remaining),
                                 ('/', remaining, children, share)))
    return None


def _conjugation_turn(q, a):
    if not (prompt := _CONJUGATE_PROMPT.fullmatch(q)) or not (answer := _CONJUGATE_ANSWER.fullmatch(a)):
        return None
    n, d = map(int, prompt.groups())
    if d == 0:
        return None
    p, r = n * d, d * d
    if _claims_match(answer.groups(), (d, d, d, d, d, n, d, d, d, p, r)):
        return _proof(q, f'{p}/{r}', (('*', n, d, p), ('*', d, d, r)))
    return None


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
    if len(prompt) > 320 or len(answer) > 1600:
        return None
    q = ' '.join(prompt.translate(_TRANSLATE).split())
    a = ' '.join(answer.translate(_TRANSLATE).split())
    if checked := _well_turn(q, a) or _distribution_turn(q, a) or _conjugation_turn(q, a):
        return checked
    if len(prompt) > 120 or len(answer) > 900:
        return None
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
        return _proof(prompt[1], result, steps) if isinstance(tree, Fraction) and tree == result else None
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
        if direct_turn(prompt, answer) is not None:
            continue
        if (proven := explained_turn(prompt, answer)) is None:
            return None
        worked.append(proven)
    return tuple(worked) if worked else None


def keep_smoltalk_worked(document, _record):
    return worked_dialogue(document) is not None
