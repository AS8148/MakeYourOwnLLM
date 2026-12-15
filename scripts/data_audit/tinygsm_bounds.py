"""Static exclusions for two closed TinyGSM resource and money contracts."""

import ast
import re
from fractions import Fraction

from scripts.data_audit.tinygsm_families import keep_family_broad_other_v18

_AMOUNT = r"[0-9]{1,6}(?:\.[0-9]{1,2})?"
_INT = r"[1-9][0-9]{0,6}"
_NAME = r"[A-Z][a-z]{1,19}"
_COMMISSION_END = "how many dollars' worth of groceries did she deliver?"
_COMMISSION = re.compile(
    rf"(?:Student: )?{_NAME} needs to buy a new gaming console which costs \$({_AMOUNT})\. "
    rf"She already has \$({_AMOUNT}) saved and delivers groceries for the neighborhood for \$({_AMOUNT}) per trip "
    rf"and ({_AMOUNT})% of the price of the groceries\. If she has saved up enough for the console after "
    rf"completing ([1-9][0-9]{{0,2}}|1000) trips, then {_COMMISSION_END[:-1]}\?",
    re.IGNORECASE,
)
_RESOURCES = ("planks of wood", "nails", "screws", "hinges", "knobs", "handles")
_FURNITURE = ("table", "chair", "shelf", "cabinet", "dresser", "drawer")
_ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth")
_STOCK_END = "with his materials? How much money can he make with his furniture?"
_STOCK = re.compile(
    rf"(?:Student: )?(?P<person>{_NAME}) is a carpenter\. He makes 6 types of furniture\. "
    rf"He sells each piece of furniture for \$({_INT})\. He has "
    + ", ".join(rf"({_INT}) {unit}" for unit in _RESOURCES[:-1]) + rf", and ({_INT}) handles\. "
)
_BILLS = tuple(re.compile(
    rf"The {ordinal} type of furniture is a {item} that requires ({_INT}) planks of wood, "
    rf"({_INT}) nails, (?:and )?({_INT}) screws{extra}\. "
) for ordinal, item, extra in zip(_ORDINALS, _FURNITURE, (
    "", "", "", rf", (?:and )?({_INT}) hinges", rf", ({_INT}) hinges, and ({_INT}) knobs",
    rf", ({_INT}) hinges, and ({_INT}) handles?",
)))
_BILL_INDICES = ((0, 1, 2),) * 3 + ((0, 1, 2, 3), (0, 1, 2, 3, 4), (0, 1, 2, 3, 5))


def _body(response):
    if len(response) > 8192 or not response.startswith("```python\n") or not response.endswith("\n```"):
        return ()
    try:
        module = ast.parse(response[10:-4]).body
    except (SyntaxError, ValueError, RecursionError):
        return ()
    match module:
        case [ast.FunctionDef(name="solution", decorator_list=[], args=ast.arguments(
            posonlyargs=[], args=[], kwonlyargs=[], vararg=None, kwarg=None, defaults=[],
        ), returns=None | ast.Name(id="int" | "float" | "tuple"), body=body) as fn] if not getattr(fn, "type_params", ()):
            return body[int(ast.get_docstring(fn, clean=False) is not None):]
    return ()


def _negative_commission(match, response):
    cost, saved, fee, percent, trips = map(Fraction, match.groups())
    rate = percent / 100
    if not (cost > 0 and 0 < rate <= 1):
        return False
    net = rate * trips * (trips - 1) / 2 + fee * trips + saved - cost
    # The positive terms stay below 2**31, and fewer than 2100 binary64 operations
    # plus decimal-to-float rounding cannot change the sign past this margin.
    if net >= -Fraction(1, 100):
        return False
    match _body(response):
        case [ast.Assign(targets=[ast.Name(id=n)], value=ast.Constant(value=count)),
              ast.Assign(targets=[ast.Name(id=acc)], value=ast.Constant(value=zero)),
              ast.For(target=ast.Name(id=index), iter=ast.Call(func=ast.Name(id="range"),
                  args=[ast.Name(id=loop_count)], keywords=[]), orelse=[], body=[
                  ast.AugAssign(target=ast.Name(id=target), op=ast.Add(), value=ast.BinOp(
                      left=ast.Constant(value=commission), op=ast.Mult(), right=ast.Name(id=counter)))
              ]),
              ast.Assign(targets=[ast.Name(id=total)], value=ast.BinOp(left=ast.BinOp(
                  left=ast.Name(id=loop_sum), op=ast.Add(), right=ast.BinOp(left=ast.Constant(value=per_trip),
                      op=ast.Mult(), right=ast.Name(id=trip_count))), op=ast.Add(), right=ast.Constant(value=initial))),
              ast.Assign(targets=[ast.Name(id=result)], value=ast.BinOp(
                  left=ast.Name(id=earnings), op=ast.Sub(), right=ast.Constant(value=goal))),
              ast.Return(value=ast.Name(id=returned))]:
            return (len({n, acc, index, total, result, "range", "__debug__"}) == 7
                    and (loop_count, target, counter, loop_sum, trip_count, earnings, returned)
                    == (n, acc, index, acc, n, total, result)
                    and type(count) is int and count == trips and type(zero) is int and zero == 0
                    and all(type(x) in (int, float) for x in (commission, per_trip, initial, goal))
                    and (commission, per_trip, initial, goal) == tuple(map(float, (rate, fee, saved, cost))))
    return False


def _assignment(statement):
    match statement:
        case ast.Assign(targets=[ast.Name(id=name)], value=value):
            return name, value
    return None


def _sum_of_names(node):
    """Recognize a left-associated sum without evaluating an expression."""
    terms = []
    while isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add) and len(terms) < 6:
        terms.append(node.right)
        node = node.left
    terms.append(node)
    if all(isinstance(term, ast.Name) for term in terms):
        return [term.id for term in reversed(terms)]
    return []


def _stock_overclaim(question, response):
    if not (head := _STOCK.match(question)):
        return False
    price, *stock = map(int, head.groups()[1:])
    bills = []
    pos = head.end()
    for bill in _BILLS:
        if not (match := bill.match(question, pos)):
            return False
        bills.append(tuple(map(int, match.groups())))
        pos = match.end()
    if question[pos:] != f"How many pieces of furniture of each type can {head['person']} make {_STOCK_END}":
        return False
    # Every piece uses at least this many screws from the same stock.
    bound = price * (stock[2] // min(bill[2] for bill in bills))
    body = _body(response)
    if len(body) != 23 or not isinstance(body[-1], ast.Return):
        return False
    assignments = [_assignment(stmt) for stmt in body[:-1]]
    if any(pair is None for pair in assignments):
        return False
    names, rhs = zip(*assignments)
    if len(set(names) | {"min", "__debug__"}) != len(names) + 2:
        return False
    if any(not isinstance(node, ast.Constant) or type(node.value) is not int or node.value != value
           for node, value in zip(rhs[:7], (price, *stock), strict=True)):
        return False
    total_pieces = 0
    for i, (bill, indices) in enumerate(zip(bills, _BILL_INDICES, strict=True)):
        vector = [0] * len(stock)
        for j, value in zip(indices, bill, strict=True):
            vector[j] = value
        literal, call = rhs[7 + i], rhs[13 + i]
        if not (isinstance(literal, ast.Tuple) and len(literal.elts) == len(stock)
                and all(isinstance(node, ast.Constant) and type(node.value) is int and node.value == value
                        for node, value in zip(literal.elts, vector))):
            return False
        if not (isinstance(call, ast.Call) and isinstance(call.func, ast.Name) and call.func.id == "min"
                and not call.keywords and len(call.args) == len(indices)):
            return False
        for term, j in zip(call.args, indices, strict=True):
            match term:
                case ast.BinOp(left=ast.Name(id=resource), op=ast.FloorDiv(), right=ast.Subscript(
                    value=ast.Name(id=recipe), slice=ast.Constant(value=slot)
                )) if (resource == names[1 + j] and recipe == names[7 + i] and type(slot) is int and slot == j):
                    continue
            return False
        total_pieces += min(stock[j] // vector[j] for j in indices)
    if _sum_of_names(rhs[19]) != list(names[13:19]):
        return False
    match rhs[20], rhs[21], body[-1].value:
        case (ast.BinOp(left=ast.Name(id=pieces), op=ast.Mult(), right=ast.Name(id=unit_price)),
              ast.Tuple(elts=fields), ast.Name(id=returned)):
            # Check that the alleged money is the aggregate of the six returned counts.
            return (pieces == names[19] and unit_price == names[0] and returned == names[21]
                    and len(fields) == 7 and all(isinstance(n, ast.Name) and n.id == name
                        for n, name in zip(fields, (*names[13:19], names[20]), strict=True))
                    and total_pieces * price > bound)
    return False


def has_bound_defect(document):
    """Prove an impossible return without executing the reference or inferring an exact answer."""
    user, assistant = document["messages"]
    question = user["content"].partition("\n")[2]
    if question.endswith(_COMMISSION_END) and (match := _COMMISSION.fullmatch(question)):
        return _negative_commission(match, assistant["content"])
    return (len(question) <= 1800 and question.endswith(_STOCK_END)
            and _stock_overclaim(question, assistant["content"]))


def keep_family_broad_other_v19(document, record):
    """Preserve V18's elected broad-other originals except for proved out-of-bounds returns."""
    return keep_family_broad_other_v18(document, record) and not has_bound_defect(document)
