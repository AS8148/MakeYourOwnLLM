"""Closed same-line rational GSM8K contradiction (cs433-gsm-worked-truth/same_context)."""

import ast
import io
import operator
import re
import tokenize
from fractions import Fraction

UNSIGNED = r'(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)'
NUM = rf'[+\-−]?{UNSIGNED}'
NOT_TAIL = r'(?![0-9,]|\.[0-9])'
MARK = re.compile(r'(?m)^[ \t]*####[ \t]+([^\r\n]+)[ \t]*$')
CALL = re.compile(r'<<([^<>]*)>>')
TOKEN = re.compile(rf'{UNSIGNED}|\*\*|//|[-+*/%()]')
ECHO = re.compile(rf'^[ \t]*\$?({NUM}){NOT_TAIL}')
NUMBER = re.compile(rf'(?<![\w.,]){NUM}{NOT_TAIL}(?!\w)')
CALL_MIRROR = re.compile(
    r'(?<![\w.$%,+*/=\-−])(?P<left>[-+−()0-9., \t*/×÷x–−]*[0-9)])'
    r'[ \t]*=[ \t]*\$?[ \t]*$')


def number(text):
    text = text.strip().replace('−', '-')
    if len(text) <= 80 and re.fullmatch(NUM, text):
        return Fraction(text.replace(',', ''))
    return None


class Arithmetic(Exception):
    pass


class Parser:
    """A bounded rational arithmetic grammar, independent of the catalog calculator."""

    def __init__(self, text):
        if len(text) > 480:
            raise Arithmetic
        text = text.translate(str.maketrans({'−': '-', '–': '-', '×': '*', '÷': '/'}))
        tokens = []
        for match in re.finditer(r'\S+', text):
            chunk = match[0]
            pos = 0
            while pos < len(chunk):
                tok = TOKEN.match(chunk, pos)
                if not tok:
                    raise Arithmetic
                tokens.append(tok[0])
                pos = tok.end()
        if len(tokens) > 100:
            raise Arithmetic
        self.tokens, self.i = tokens + [''], 0
        self.binary = 0
        self.operands = []

    @property
    def token(self):
        return self.tokens[self.i]

    def take(self):
        val = self.token
        self.i += 1
        return val

    def expr(self, prec=0):
        tok = self.take()
        if tok == '(':
            lhs = self.expr()
            if self.token != ')':
                raise Arithmetic
            self.take()
        elif tok in ('-', '+'):
            lhs = self.expr(30)
            if tok == '-':
                lhs = -lhs
        else:
            lhs = number(tok)
            if lhs is None:
                raise Arithmetic
            self.operands.append(lhs)
        while precedence.get(self.token, -1) >= prec:
            op = self.take()
            power = precedence[op]
            rhs = self.expr(power + (op != '**'))
            if op == '**':
                if rhs.denominator != 1 or abs(rhs) > 12:
                    raise Arithmetic
                lhs **= int(rhs)
            else:
                lhs = operations[op](lhs, rhs)
            if max(Fraction(lhs).numerator.bit_length(), Fraction(lhs).denominator.bit_length()) > 4096:
                raise Arithmetic
            self.binary += 1
        return Fraction(lhs)


precedence = {'+': 10, '-': 10, '*': 20, '/': 20, '//': 20, '%': 20, '**': 40}
operations = {'+': operator.add, '-': operator.sub, '*': operator.mul,
              '/': operator.truediv, '//': operator.floordiv, '%': operator.mod}


def exact(text):
    try:
        parser = Parser(text)
        value = parser.expr()
        if not parser.token:
            return value, parser.binary, tuple(parser.operands)
    except (Arithmetic, ZeroDivisionError):
        pass
    return None, 0, ()


OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv}
TRANSLATE = str.maketrans({'×': '*', 'x': '*', '÷': '/', '−': '-', '–': '-'})
STRICT = re.compile(rf'(?:\(\s*)*({NUM})(?:\s*\))*\s*([+*/-])\s*(?:\(\s*)*({NUM})(?:\s*\))*')


def second_math(expression):
    """Independent, closed AST walk reached only from numeric operator text; never exec/eval."""
    text = expression.translate(TRANSLATE)
    if not re.fullmatch(r'[0-9.+*/() \t-]{1,160}', text):
        return None
    try:
        tokens = tokenize.generate_tokens(io.StringIO(text).readline)
        literals = [token.string for token in tokens if token.type == tokenize.NUMBER]
        tree = ast.parse(text, mode='eval')
        cursor = iter(literals)

        def interpret(node):
            if isinstance(node, ast.Constant) and type(node.value) in (int, float):
                return Fraction(next(cursor))
            if isinstance(node, ast.UnaryOp) and type(node.op) in (ast.UAdd, ast.USub):
                value = interpret(node.operand)
                return value if isinstance(node.op, ast.UAdd) else -value
            if isinstance(node, ast.BinOp) and type(node.op) in OPS:
                return OPS[type(node.op)](interpret(node.left), interpret(node.right))
            raise ValueError('outside independent single-operation grammar')

        return interpret(tree.body)
    except (SyntaxError, ValueError, ZeroDivisionError, tokenize.TokenError):
        return None


CLOSING_ECHO = re.compile(r'[ \t]*[.!]?[ \t]*$')
PRECEDING_MATH = re.compile(
    r'[0-9.$%+*/=×÷−\-(]$|\b(?:and|or|minus|plus|times|over|divided by|multiplied by|'
    r'from|than|with|between|per|by|at|of|to|as)\s*[:,]?$', re.IGNORECASE)
PREVIOUS_OPEN = re.compile(r'[+*/=×÷−\-(]$|\b(?:and|or|minus|plus|times|over| divided by)\s*[:,]?$', re.IGNORECASE)
QUALIFIED = re.compile(
    r"""["“”`]|(?<!\w)['‘’]|['‘’](?!\w)|"""
    r'\b(?:wrong\w*|incorrect\w*|false|invalid|mistak\w*|error\w*|miscalculat\w*|'
    r'miscount\w*|correct\w*|fix\w*|revis\w*|adjust\w*|instead|rather|actually|however|'
    r'but|yet|not|assum\w*|if|suppos\w*|hypothetic\w*|consider\w*|imagin\w*|'
    r'claim\w*|said|writes?|wrote|thought|thinks?|read[s]?|recalls?|originally|initially|'
    r'previously|earlier|first attempt|try|tried|would|could|might|should|maybe|perhaps|'
    r'about|approx\w*|roughly|around|round\w*|estimat\w*|range|between|example\w*|'
    r'either|at least|at most|more or less|in fact)\b', re.IGNORECASE)
QUESTION_EXHIBIT = re.compile(
    r'\b(?:wrong\w*|incorrect\w*|false|invalid|mistak\w*|error\w*|miscalculat\w*|'
    r'miscount\w*|corrected|correct the|fix the|on paper|wrote|first attempt|work shown)\b', re.IGNORECASE)


def read_expression(text):
    text = text.strip().translate(TRANSLATE)
    match = STRICT.fullmatch(text)
    if not match:
        return None
    x, op, y = (number(match[1]), match[2], number(match[3]))
    if x is None or y is None:
        return None
    # A prose dash can be a range. Require explicit operator whitespace or
    # formula parentheses on both source forms before interpreting subtraction.
    if op == '-' and not (re.search(r'\s-\s', text) or text.startswith('(') and text.endswith(')')):
        return None
    value = exact(text)[0]
    if value is None:
        return None
    return (op, x, y), value


def closed_witnesses(question, rationale):
    mark = MARK.search(rationale)
    body = rationale[:mark.start()] if mark else rationale
    label = number(mark[1]) if mark else None
    qualified = None
    for span in CALL.finditer(body):
        expression, equal, written = span[1].rpartition('=')
        reported = number(written)
        if not equal or reported is None:
            continue
        line_start = body.rfind('\n', 0, span.start()) + 1
        left = body[line_start:span.start()]
        match = CALL_MIRROR.search(left)
        if not match:
            continue
        a, b = read_expression(match['left']), read_expression(expression)
        if a is None or b is None:
            continue
        a_sig, a_value = a
        b_sig, b_value = b
        if b_value != reported or a_value == b_value or a_sig[0] != b_sig[0]:
            continue
        if sum(x != y for x, y in zip(a_sig[1:], b_sig[1:], strict=True)) != 1:
            continue
        if a_value != second_math(match['left'].strip()) or b_value != second_math(expression.strip()):
            continue
        line_tail = body[span.end():].split('\n', 1)[0]
        echo = ECHO.match(line_tail)
        if not echo or number(echo[1]) != reported or not CLOSING_ECHO.fullmatch(line_tail[echo.end():]):
            continue
        prefix = left[:match.start()].rstrip()
        prior_line = body[:line_start].rstrip().rsplit('\n', 1)[-1]
        if (PRECEDING_MATH.search(prefix) or PREVIOUS_OPEN.search(prior_line)
                or not prefix and prior_line and re.fullmatch(r'[-+*/().0-9 ,]+', prior_line)):
            continue
        if qualified is None:
            qualified = bool(QUALIFIED.search(body) or QUESTION_EXHIBIT.search(question))
        if qualified:
            return
        later = body[span.end() + echo.end():]
        if label == a_value or any(number(n[0]) == a_value for n in NUMBER.finditer(later)):
            continue
        yield ' '.join(body[line_start + match.start('left'):span.end() + echo.end()].split())


def native_rationale(parts):
    """Invert the stock interleaving without rewriting the delivered conversation."""
    i = 0
    while i < len(parts):
        part = parts[i]
        if part['type'] == 'text':
            yield part['text']
        elif part['type'] == 'python' and i + 1 < len(parts) and parts[i + 1]['type'] == 'python_output':
            seen = parts[i + 1]['text']
            yield f"<<{part['text']}={seen}>>" if seen else f"<<{part['text']}>>"
            i += 1
        i += 1


def has_contradiction(question, parts):
    if not isinstance(parts, list) or not any(part['type'] == 'python' for part in parts):
        return False
    rationale = ''.join(native_rationale(parts))
    for witness in closed_witnesses(question, rationale):
        for i in range(len(parts) - 3):
            left, program, observed, right = parts[i:i + 4]
            if (left['type'], program['type'], observed['type'], right['type']) != (
                'text', 'python', 'python_output', 'text',
            ):
                continue
            adjacent = f"{left['text']}<<{program['text']}={observed['text']}>>{right['text']}"
            if witness in ' '.join(adjacent.split()):
                return True
    return False
