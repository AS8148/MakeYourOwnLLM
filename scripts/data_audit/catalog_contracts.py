"""Bounded whole-original contract probes; no dataset code or calculator execution."""

import ast
import operator
import re
from fractions import Fraction

from scripts.data_audit.sft_filters import keep_magicoder_python_v2

_MONEY = r'[0-9]{1,6}(?:\.[0-9]{1,2})?'
_COUNT = r'[1-9][0-9]{0,3}'
_ITEM = r'[a-zA-Z]+(?:[- ][a-zA-Z]+){0,2}'
_FOBAR = rf'\s+If we know the answer to the above question is (?P<total>{_MONEY}), what is the value of unknown variable x\?'
_PRICE = re.compile(rf'(?P<name>[A-Z][a-z]+) buys (?P<n>{_COUNT}) (?P<item>{_ITEM}) that cost \$x each\.\s+(?P<pronoun>He|She) also buys \$(?P<fixed>{_MONEY}) in (?P<other>{_ITEM})\.\s+How much does (?P=pronoun) spend\?' + _FOBAR, re.I)
_TWO_PRICES = re.compile(rf'(?P<name>[A-Z][a-z]+) is going (?:food|grocery) shopping\. If (?P<pronoun>he|she) buys (?P<k>{_COUNT}) (?P<other>{_ITEM}) for \$(?P<price>{_MONEY}) each and (?P<n>{_COUNT}) (?P<item>{_ITEM}) for \$x each, how much does (?P=pronoun) spend\?' + _FOBAR, re.I)


def price_contract(prompt, answer):
    """Verify two closed purchase templates and each displayed arithmetic claim."""
    if '$x' not in prompt or not (m := _PRICE.fullmatch(prompt) or _TWO_PRICES.fullmatch(prompt)):
        return None
    p = m.groupdict()
    n, total = int(p['n']), Fraction(p['total'])
    q = re.escape
    if 'fixed' in p:
        fixed = Fraction(p['fixed'])
        prefix = rf"{q(p['name'])} buys {n} {q(p['item'])} that cost \$x each, so the total cost of the {q(p['item'])} is {n}x dollars\.\s+{p['pronoun']} also buys \${q(p['fixed'])} in {q(p['other'])}\.\s+"
        prefix += rf"The total amount {p['pronoun']} spends is the sum of the cost of the {q(p['item'])} and the cost of the {q(p['other'])}: {n}x \+ \$(?P<a>{_MONEY})\.\s+"
        eq = rf'{n}x \+ \$(?P<b>{_MONEY})'
        middle = f"the total amount {p['pronoun']} spends is"
    else:
        fixed = int(p['k']) * Fraction(p['price'])
        prefix = rf"{q(p['name'])} buys {p['k']} {q(p['other'])} for \${q(p['price'])} each, which means {p['pronoun']} spends {p['k']} \* \${q(p['price'])} = \$(?P<a>{_MONEY}) on {q(p['other'])}\.\s+"
        prefix += rf"{p['pronoun']} also buys {n} {q(p['item'])} for \$x each, which means {p['pronoun']} spends {n} \* \$x = \${n}x on {q(p['item'])}\.\s+"
        prefix += rf"The total amount {p['pronoun']} spends is the sum of the amount spent on {q(p['other'])} and the amount spent on {q(p['item'])}: \$(?P<b>{_MONEY}) \+ \${n}x\.\s+"
        eq = rf'\$(?P<c>{_MONEY}) \+ \${n}x'
        middle = 'the total amount spent is'
    joint = re.fullmatch(prefix + rf'We are given that {middle} \$(?P<total>{_MONEY}), so we can write: {eq} = \$(?P<echo>{_MONEY})\.\s+'
        + rf'Subtracting \$(?P<subtract>{_MONEY}) from both sides, we get: \$?{n}x = \$(?P<remaining>{_MONEY})\.\s+'
        + rf'Dividing both sides by \$?{n}, we get: x = \$(?P<solution>{_MONEY})\.\s+The value of x is \$(?P<value>{_MONEY})\.\s+'
        + rf'#### (?P<marker>{_MONEY})\s+The answer is: (?P<label>{_MONEY})\s*', answer, re.I)
    if joint is None or total < fixed:
        return None
    v = (total - fixed) / n
    want = dict(a=fixed, b=fixed, total=total, echo=total, subtract=fixed, remaining=total-fixed, solution=v, value=v, marker=v, label=v)
    if 'fixed' not in p:
        want['c'] = fixed
    return (n, str(fixed), str(total), str(v)) if all(Fraction(joint[k]) == x for k, x in want.items()) else None


def keep_metamath_price_inverse(document, _record):
    user, assistant = document['messages']
    return price_contract(user['content'], assistant['content']) is not None


_ARITH = re.compile(r'[0-9.+*/() \t-]{1,80}')
_SCALAR = re.compile(r'[+-]?[0-9]+(?:\.[0-9]+)?(?:\s*/\s*[1-9][0-9]*)?')
_WORDS = re.compile(rf'({_SCALAR.pattern}) (plus|minus|times|multiplied by|divided by) ({_SCALAR.pattern})', re.I)
_WORD_OP = {'plus': '+', 'minus': '-', 'times': '*', 'multiplied by': '*', 'divided by': '/'}
_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
_REMAINDER = re.compile(r'what is the remainder (?:when ([0-9]+) is divided by ([1-9][0-9]*)|of ([0-9]+) / ([1-9][0-9]*))[?.]?', re.I)
_REMAINDER_ANSWER = re.compile(r'(?:To find the remainder, we (?:need to divide ([0-9]+) by ([1-9][0-9]*)|can perform the division):?[.]? )?([0-9]+) divided by ([1-9][0-9]*) equals ([0-9]+)(?:,)? with a remainder of ([0-9]+)\.(?: Therefore, the remainder is ([0-9]+)\.)?', re.I)
_PARITY = re.compile(r'is ([0-9]+) an odd number or is \1 an even number[?.]?', re.I)
_PARITY_ANSWER = re.compile(r'([0-9]+) is an (odd|even) number\. This is evident since it ends in ([0-9]), and all numbers ending in 1, 3, 5, 7, or 9 are odd\.', re.I)
_TRANSLATE = str.maketrans({'−': '-', '×': '*', '÷': '/'})


def _expression(text):
    if not _ARITH.fullmatch(text.strip()):
        return None
    try:
        src = text.strip()
        tree = ast.parse(src, mode='eval').body
        def reduce(node):
            if isinstance(node, ast.Constant) and type(node.value) in (int, float):
                return Fraction(ast.get_source_segment(src, node))
            if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub):
                n = reduce(node.operand)
                return -n if isinstance(node.op, ast.USub) else n
            if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
                return _BINARY[type(node.op)](reduce(node.left), reduce(node.right))
            raise ValueError
        return ast.dump(tree), reduce(tree), isinstance(tree, ast.BinOp)
    except (ValueError, SyntaxError, ZeroDivisionError):
        return None


def _symbolic(text):
    if m := _WORDS.fullmatch(text.strip()):
        return f'({m[1]}){_WORD_OP[m[2].lower()]}({m[3]})'
    return text.strip()


def direct_turn(prompt, answer):
    if len(prompt) > 100 or len(answer) > 300:
        return None
    q = ' '.join(prompt.translate(_TRANSLATE).split())
    a = ' '.join(answer.translate(_TRANSLATE).split())
    if m := _REMAINDER.fullmatch(q):
        x, y = map(int, (m[1], m[2]) if m[1] is not None else (m[3], m[4]))
        m = _REMAINDER_ANSWER.fullmatch(a)
        if m and tuple(map(int, m.groups()[2:6])) == (x, y, *divmod(x, y)) and (m[1] is None or (int(m[1]), int(m[2])) == (x, y)) and (m[7] is None or int(m[7]) == x % y):
            return ('remainder', x, y, x % y)
        return None
    if m := _PARITY.fullmatch(q):
        x = int(m[1]); want = 'odd' if x % 2 else 'even'
        if (z := _PARITY_ANSWER.fullmatch(a)) and (int(z[1]), z[2].lower(), int(z[3])) == (x, want, x % 10):
            return ('parity', x, want)
        return None
    q = re.sub(r'^(?:what (?:is|equals)|calculate(?: the equation)?|evaluate|compute|simplify|work out|find the value of)[: ]+', '', q, flags=re.I)
    q = _symbolic(q.rstrip('?.').strip('`$ ').removesuffix('='))
    if not (expr := _expression(q)) or not expr[2]:
        return None
    a = a.rstrip('.').strip('`$ ')
    end = _expression(a) if _SCALAR.fullmatch(a) else None
    if end is None and (m := re.fullmatch(rf'(.+?)\s*(?:=|equals|is)\s*({_SCALAR.pattern})',a,re.I)):
        src = _expression(_symbolic(m[1]))
        end = _expression(m[2]) if src and src[0] == expr[0] else None
    if end and end[1] == expr[1]:
        return ('arithmetic', q, str(expr[1]))
    return None


def direct_contract(document):
    messages = document['messages']
    if not messages or len(messages) % 2:
        return None
    results = []
    for q, a in zip(messages[::2], messages[1::2]):
        if (q['role'], a['role']) != ('user', 'assistant') or not (r := direct_turn(q['content'], a['content'])):
            return None
        results.append(r)
    return results


def keep_smoltalk_direct(document, _record):
    return direct_contract(document) is not None


_LIFO = re.compile(
    r'You are tasked with (?:creating|implementing) a Python class that simulates a simple stack data structure\. '
    r'The stack should support the standard push, pop, and peek operations\. Additionally, the class should have '
    r'a method to check if the stack is empty and another method to return the size of the stack\.\s+'
    r'Your task is to implement the `?Stack`? class with the following methods:\s+'
    r'1\. `push\(item\)`: Add an item to the top of the stack\.\s+'
    r'2\. `pop\(\)`: Remove and return the item at the top of the stack\. If the stack is empty, return `?None`?\.\s+'
    r'3\. `peek\(\)`: Return the item at the top of the stack without removing it\. If the stack is empty, return `?None`?\.\s+'
    r'4\. `is_empty\(\)`: Return `?True`? if the stack is empty, otherwise return `?False`?\.\s+'
    r'5\. `size\(\)`: Return the number of items in the stack\.\s+'
    r'You should use a list to store the stack elements internally\.\s+'
    r'Implement the `?Stack`? class and its methods according to the above specifications\.\s*', re.I
)
_BLOCK = re.compile(r'```(?:python|py)\n(.*)\n```\s*', re.S | re.I)


def _body(*lines):
    return tuple(ast.dump(n) for n in ast.parse('\n'.join(lines)).body)


_METHODS = {
    '__init__': (('self',), _body('self.items = []')),
    'push': (('self', 'item'), _body('self.items.append(item)')),
    'pop': (('self',), _body('if not self.is_empty():', '    return self.items.pop()', 'return None')),
    'peek': (('self',), _body('if not self.is_empty():', '    return self.items[-1]', 'return None')),
    'is_empty': (('self',), _body('return len(self.items) == 0')),
    'size': (('self',), _body('return len(self.items)')),
}


def _demo(source):
    """Check only simple example transitions, by construction; never run a program."""
    state = []
    count = 0
    for line in source.splitlines():
        line = line.strip()
        if not line or line.startswith('#'):
            continue
        if count == 0:
            if line != 'stack = Stack()':
                return False
        elif m := re.fullmatch(r'stack\.push\((-?[0-9]{1,8})\)', line):
            state.append(int(m[1]))
        elif m := re.fullmatch(r'print\(stack\.(peek|pop|size|is_empty)\(\)\)\s*# Output: (-?[0-9]{1,8}|True|False|None)', line):
            name, claimed = m.groups()
            if name == 'peek':
                value = state[-1] if state else None
            elif name == 'pop':
                value = state.pop() if state else None
            elif name == 'size':
                value = len(state)
            else:
                value = not state
            if str(value) != claimed:
                return False
        else:
            return False
        count += 1
    return count > 1


def lifo_contract(document):
    """Prove a list-backed LIFO invariant and empty behavior for a closed interface."""
    q, a = (m['content'] for m in document['messages'])
    if 'If the stack is empty' not in q or not _LIFO.fullmatch(q) or not (block := _BLOCK.fullmatch(a)):
        return False
    source = block[1]
    try:
        code = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return False
    if not code.body or not isinstance(cls := code.body[0], ast.ClassDef) or cls.name != 'Stack' or cls.bases or cls.keywords or cls.decorator_list:
        return False
    if len(cls.body) != len(_METHODS):
        return False
    signatures = {}
    for fun in cls.body:
        if not isinstance(fun, ast.FunctionDef) or fun.decorator_list or fun.returns:
            return False
        args = fun.args
        if args.posonlyargs or args.kwonlyargs or args.defaults or args.vararg or args.kwarg or any(a.annotation for a in args.args):
            return False
        try:
            signatures[fun.name] = (tuple(a.arg for a in args.args), tuple(ast.dump(n) for n in fun.body))
        except RecursionError:
            return False
    return signatures == _METHODS and (len(code.body) == 1 or _demo('\n'.join(source.splitlines()[cls.end_lineno:])))


def keep_magicoder_lifo(document, record):
    return lifo_contract(document) and keep_magicoder_python_v2(document, record)


def keep_magicoder_complement(document, record):
    """Keep all other eligible Magicoder originals, without a train cap."""
    return keep_magicoder_python_v2(document, record) and not lifo_contract(document)
