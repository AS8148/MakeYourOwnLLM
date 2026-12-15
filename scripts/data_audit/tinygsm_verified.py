"""Verified non-geometry scalar tasks from the official TinyGSM formatter."""

import ast
import math
import operator
import re
from enum import IntEnum
from fractions import Fraction

from scripts.data_audit.tinygsm_filters import (
    _reference_integer,
    _reference_scalar,
    keep_consistent_numeric_tasks,
)

_NUM = r"[0-9]{1,8}(?:\.[0-9]{1,4})?"
_INT = r"[1-9][0-9]{0,6}"


class NumericProof(IntEnum):
    UNKNOWN = 0
    VERIFIED = 1
    WRONG_REFERENCE = 2
    IMPOSSIBLE_HEADCOUNT = 3


def _pattern(body):
    return re.compile(r"(?:Student: )?" + body + r"\?", re.IGNORECASE)


_SPEED = _pattern(
    rf"A (?P<vehicle>car|train) travel(?:s|ed) (?P<distance>{_NUM}) (?P<unit>miles|kilometers) "
    rf"in (?P<hours>{_NUM}) hours?(?: and (?P<minutes>{_NUM}) minutes?)?\. What (?:is|was) "
    r"(?:the (?:average )?speed of the (?P=vehicle)|its (?:average )?speed|the (?P=vehicle)'s average speed) in (?P=unit) per hour"
)
_RECIPE = _pattern(
    rf"A recipe calls for (?P<quantity>{_NUM})(?:/(?P<denominator>{_INT}))? cups? of (?P<ingredient>flour|sugar) "
    rf"to make (?P<original>{_INT}) cookies\. (?:How much (?P=ingredient) is needed to make (?P<new>{_INT}) cookies|"
    rf"How many cups of (?P=ingredient) are needed to make (?P<alternate>{_INT}) cookies)"
)
_PERCENT = _pattern(rf"If ({_NUM})% of a number is ({_NUM}), what is the number")
_RATIO = rf"is (?P<boys>{_INT}):(?P<girls>{_INT})"
_RATIO_TOTAL = _pattern(
    rf"The ratio of boys to girls in a class {_RATIO}\. If there are (?P<total>{_INT}) students in the class, "
    r"how many (?P<asked>boys|girls) are there"
)
_TOTAL_RATIO = _pattern(
    rf"In a class of (?P<total>{_INT}) students, the ratio of boys to girls {_RATIO}\. "
    r"How many (?P<asked>boys|girls) are in the class"
)
_PRICE = _pattern(
    rf"If (?P<original>{_INT}) (?P<item>apples|pencils|books|pens) cost \$(?P<price>{_NUM}), "
    rf"how much (?:would|will|do) (?P<new>{_INT}) (?P=item) cost"
)
_DISCOUNT = _pattern(rf"If a shirt costs \$({_NUM}) and is on sale for ({_NUM})% off, what is the sale price(?: of the shirt)?")


def _oracle(question):
    """Return the exact expected value and whether the grammar asks for a headcount."""
    text = question.lower()
    if text.endswith(" per hour?") and (match := _SPEED.fullmatch(question)):
        hours = Fraction(match["hours"]) + Fraction(match["minutes"] or 0) / 60
        return (Fraction(match["distance"]) / hours, False) if hours else None
    if text.endswith(" cookies?") and (match := _RECIPE.fullmatch(question)):
        return (Fraction(match["quantity"]) * int(match["new"] or match["alternate"])
                / (int(match["original"]) * int(match["denominator"] or 1)), False)
    if text.endswith(" what is the number?") and (match := _PERCENT.fullmatch(question)):
        percent = Fraction(match[1])
        return (Fraction(match[2]) * 100 / percent, False) if percent else None
    if (
        text.endswith((" are there?", " are in the class?"))
        and "ratio of boys to girls" in text
        and (match := _RATIO_TOTAL.fullmatch(question) or _TOTAL_RATIO.fullmatch(question))
    ):
        total, boys, girls = (int(match[key]) for key in ("total", "boys", "girls"))
        asked = match["asked"].lower()
        if asked in ("boys", "girls"):
            return Fraction(total * int(match[asked]), boys + girls), True
    if text.endswith(" cost?") and (match := _PRICE.fullmatch(question)):
        return Fraction(match["price"]) * int(match["new"]) / int(match["original"]), False
    if text.endswith((" sale price?", " sale price of the shirt?")) and (match := _DISCOUNT.fullmatch(question)):
        percent = Fraction(match[2])
        return (Fraction(match[1]) * (1 - percent / 100), False) if 0 < percent < 100 else None
    return None


def classify_numeric_proof(document):
    """Classify official formatted TinyGSM content after the caller applies the v3 rule.

    UNKNOWN includes unmatched prompts, nonintegral non-headcounts and unsupported code.
    Neither a proof decision nor its absence rewrites the official conversation.
    """
    user, assistant = document["messages"]
    prompt = user["content"]
    if len(prompt) > 512 or (target := _oracle(prompt.partition("\n")[2])) is None:
        return NumericProof.UNKNOWN
    expected, headcount = target
    if expected.denominator != 1:
        return NumericProof.IMPOSSIBLE_HEADCOUNT if headcount else NumericProof.UNKNOWN
    if expected <= 0 or (actual := _reference_integer(assistant["content"])) is None:
        return NumericProof.UNKNOWN
    return NumericProof.VERIFIED if actual == expected.numerator else NumericProof.WRONG_REFERENCE


def keep_verified_numeric_tasks(document, record):
    """Keep unchanged references proven to agree on an exact positive integer result."""
    return keep_consistent_numeric_tasks(document, record) and classify_numeric_proof(document) == NumericProof.VERIFIED


def keep_unverified_numeric_tasks(document, record):
    """Keep the exact complement among otherwise retained records; unknown does not mean wrong."""
    return keep_consistent_numeric_tasks(document, record) and classify_numeric_proof(document) != NumericProof.VERIFIED


def keep_after_numeric_proofs(document, record):
    """Keep the v3 pool except for independently proved reference or headcount defects."""
    return keep_consistent_numeric_tasks(document, record) and classify_numeric_proof(document) in (
        NumericProof.UNKNOWN, NumericProof.VERIFIED,
    )


# Separate extension so the previous proof and family aliases remain reproducible.
_NAME = r"[A-Z][a-z]{1,19}"
_PACKS = _pattern(
    rf"(?P<person>{_NAME}) is planning a party and needs to buy decorations\. "
    rf"(?:She|He) needs (?P<needed>{_INT}) (?P<item>balloons) and each pack of (?P=item) has "
    rf"(?P<size>{_INT}) (?P=item)\. How many packs of (?P=item) does (?P=person) need to buy"
)
_PRISM = _pattern(
    rf"A rectangular prism has dimensions of (?P<a>{_INT}) (?P<unit>feet|meters|centimeters) by "
    rf"(?P<b>{_INT}) (?P=unit) by (?P<c>{_INT}) (?P=unit)\. If one of the (?P<x>{_INT}) (?P=unit) by "
    rf"(?P<y>{_INT}) (?P=unit) faces is removed, what is the total surface area that needs to be painted"
)
_EXCHANGE = _pattern(
    rf"(?P<person>{_NAME}) came back from Canada with (?P<cash>{_NUM}) Canadian dollars\. "
    rf"Normally (?P<cad>{_INT}) Canadian dollars (?:is|are) worth (?P<usd>{_NUM}) US dollars, "
    rf"but the forex trader only gives (?P=person) (?P<pct>{_NUM})% of the official exchange rate\. "
    r"How many US dollars does (?P=person) get"
)
_SCALAR_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
               ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv}


def _additional_value(question):
    text = question.lower()
    if text.endswith(" need to buy?") and (match := _PACKS.fullmatch(question)):
        needed, size = int(match["needed"]), int(match["size"])
        return Fraction((needed + size - 1) // size)
    if text.endswith(" needs to be painted?") and (match := _PRISM.fullmatch(question)):
        a, b, c, x, y = (int(match[key]) for key in ("a", "b", "c", "x", "y"))
        face = tuple(sorted((x, y)))
        if any(face == tuple(sorted(pair)) for pair in ((a, b), (a, c), (b, c))):
            return Fraction(2 * (a * b + a * c + b * c) - x * y)
    if text.endswith(" get?") and (match := _EXCHANGE.fullmatch(question)):
        percent = Fraction(match["pct"])
        if 0 < percent <= 100:
            return Fraction(match["cash"]) * Fraction(match["usd"]) * percent / (100 * int(match["cad"]))
    return None


def _small_scalar(node, values):
    """Evaluate the same bounded expression shapes with ordinary Python float division."""
    match node:
        case ast.Constant(value=value) if type(value) in (int, float):
            pass
        case ast.Name(id=name):
            return values.get(name)
        case ast.UnaryOp(op=ast.UAdd() | ast.USub(), operand=operand):
            value = _small_scalar(operand, values)
            if value is not None and isinstance(node.op, ast.USub):
                value = -value
        case ast.BinOp(left=left, right=right, op=op) if type(op) in _SCALAR_OPS:
            a, b = _small_scalar(left, values), _small_scalar(right, values)
            if a is None or b is None or (not b and isinstance(op, (ast.Div, ast.FloorDiv))):
                return None
            value = _SCALAR_OPS[type(op)](a, b)
        case _:
            return None
    return value if value is not None and abs(value) <= (1 << 53) else None


def classify_numeric_proof_v2(document):
    """Add whole packs, one removed prism face, and an explicit discounted CAD-to-USD rate."""
    user, assistant = document["messages"]
    prompt = user["content"]
    value = _additional_value(prompt.partition("\n")[2]) if len(prompt) <= 512 else None
    if value is None:
        return classify_numeric_proof(document)
    return _compare_exact_result(value, assistant["content"])


def _compare_exact_result(value, response):
    if value <= 0 or value.denominator != 1:
        return NumericProof.UNKNOWN
    actual = _reference_scalar(response, _small_scalar)
    if actual is None:
        return NumericProof.UNKNOWN
    if actual == value.numerator:
        return NumericProof.VERIFIED
    # Abstain on near matches rather than equating a rounding discrepancy with a wrong result.
    return (NumericProof.UNKNOWN if math.isclose(actual, float(value), rel_tol=1e-9, abs_tol=0.005)
            else NumericProof.WRONG_REFERENCE)


def _oracle_v2(question):
    value = _additional_value(question)
    return (value, False) if value is not None else _oracle(question)


_FIRST_YEAR = _pattern(
    rf"If (?P<person>{_NAME}) earns a fixed \$(?P<salary>{_NUM}) monthly salary at (?:his|her) job, "
    rf"and (?:he|she) got a {_NUM}% raise after working for the company for (?P<years>{_INT}) years?, "
    r"how much did (?:he|she) earn the first year (?:he|she) worked for the company"
)
_NUMBER_WORDS = {word: value for value, word in enumerate(
    ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"), 1
)}
_SMALL_COUNT = rf"(?:{_INT}|{'|'.join(_NUMBER_WORDS)})"
_AFFINE_STUDENTS = re.compile(
    rf"(?:Student: )?There are (?P<offset>{_SMALL_COUNT}) less than (?P<factor>{_SMALL_COUNT}) times the number "
    rf"of students in Elementary School as there are in Middle School\. If the number of students in Elementary "
    rf"is (?P<total>{_INT}), calculate the total number of students in both levels\.", re.IGNORECASE,
)
_FUTURE_SALE = _pattern(
    rf"(?P<person>{_NAME}) the farmer sold (?P<sold>{_INT}) (?P<item>pumpkins|apples|pears) to a market "
    rf"and made \$(?P<proceeds>{_NUM}), but when he tried to sell (?P<attempted>{_INT}) more to a neighboring "
    rf"store, he (?:is|was) fined \$(?P<fine>{_NUM}) and banned from selling there\. "
    rf"If (?P=person) earned \$(?P<price>{_NUM}) for every (?P<unit>pumpkin|apple|pear) he sold, "
    r"how much money is he left with"
)


def _further_contract(question):
    """Recognize an exact salary, an affine count premise, or bounded sales proceeds."""
    if question.endswith(" worked for the company?") and (match := _FIRST_YEAR.fullmatch(question)):
        return "salary", 12 * Fraction(match["salary"])
    if question.endswith(" students in both levels.") and (match := _AFFINE_STUDENTS.fullmatch(question)):
        offset, factor = (int(x) if x.isdecimal() else _NUMBER_WORDS.get(x.lower())
                          for x in (match["offset"], match["factor"]))
        if offset is not None and factor is not None:
            return "headcount", Fraction(int(match["total"]) + offset, factor)
    if question.endswith(" money is he left with?") and (match := _FUTURE_SALE.fullmatch(question)):
        if match["item"].lower() != match["unit"].lower() + "s":
            return None
        proceeds, price, fine = (Fraction(match[x]) for x in ("proceeds", "price", "fine"))
        if price > 0 and proceeds == int(match["sold"]) * price and fine <= proceeds:
            lower = proceeds - fine
            return "sales", (lower, lower + int(match["attempted"]) * price)
    return None


def classify_numeric_proof_v3(document):
    """Extend v2 without treating an answer inside a sales interval as verified."""
    user, assistant = document["messages"]
    prompt = user["content"]
    contract = _further_contract(prompt.partition("\n")[2]) if len(prompt) <= 512 else None
    if contract is None:
        return classify_numeric_proof_v2(document)
    kind, target = contract
    if kind == "salary":
        return _compare_exact_result(target, assistant["content"])
    if kind == "headcount":
        return NumericProof.UNKNOWN if target.denominator == 1 else NumericProof.IMPOSSIBLE_HEADCOUNT
    actual = _reference_scalar(assistant["content"], _small_scalar)
    lower, upper = target
    if actual is not None and not lower <= actual <= upper:
        bound = lower if actual < lower else upper
        if not math.isclose(actual, float(bound), rel_tol=1e-9, abs_tol=0.005):
            return NumericProof.WRONG_REFERENCE
    return NumericProof.UNKNOWN


def _oracle_v3(question):
    contract = _further_contract(question)
    # Interval/whole-student checks do not replace the statically established integer
    # used for family corroboration. Only an exact, verified salary has an oracle here.
    return (contract[1], False) if contract and contract[0] == "salary" else _oracle_v2(question)


_CALENDAR = _pattern(
    rf"(?P<person>{_NAME}) runs around the lake every ?day for (?P<hours>{_NUM}) hours?\. "
    r"(?:He|She) did this for all but one week of the year\. How many total hours does (?P=person) run around the lake"
)


def _calendar_interval(question):
    if question.endswith(" run around the lake?") and (match := _CALENDAR.fullmatch(question)):
        daily = Fraction(match["hours"])
        if 0 < daily <= 24:
            # Admit both the 52-week simplification and common/leap civil years.
            return 357 * daily, 359 * daily
    return None


def _constant_accumulator(response):
    """Reduce a constant range and one excluded index; never run a loop body."""
    if len(response) > 4096 or not response.startswith("```python\n") or not response.endswith("\n```"):
        return None
    try:
        body = ast.parse(response[len("```python\n"):-len("\n```")]).body
    except (SyntaxError, ValueError, RecursionError):
        return None
    match body:
        case [ast.FunctionDef(name="solution", decorator_list=[], args=ast.arguments(
            posonlyargs=[], args=[], kwonlyargs=[], vararg=None, kwarg=None, defaults=[],
        ), returns=None | ast.Name(id="int"), body=statements) as function] if not getattr(function, "type_params", ()):
            pass
        case _:
            return None
    statements = statements[int(ast.get_docstring(function, clean=False) is not None):]
    match statements[:2]:
        case [ast.Assign(targets=[ast.Name(id=acc)], value=ast.Constant(value=initial)),
              ast.For(target=ast.Name(id=index), iter=ast.Call(func=ast.Name(id="range"),
                  args=[ast.Constant(value=count)], keywords=[]), orelse=[], body=[
                  ast.If(test=ast.Compare(left=ast.Name(id=read_index), ops=[ast.NotEq()],
                      comparators=[ast.Constant(value=excluded)]), orelse=[], body=[
                          ast.AugAssign(target=ast.Name(id=target), op=ast.Add(), value=ast.Constant(value=change)),
                  ]),
              ])] if (len({acc, index, "range", "__debug__"}) == 4 and target == acc and read_index == index
                     and all(type(v) is int and abs(v) <= 10**6 for v in (initial, count, excluded, change))):
            pass
        case _:
            return None
    match statements[2:]:
        case [ast.Return(value=ast.Name(id=name))] if name == acc:
            pass
        case [ast.Assign(targets=[ast.Name(id=alias)], value=ast.Name(id=read)),
              ast.Return(value=ast.Name(id=name))] if read == acc and name == alias and alias not in {"range", "__debug__"}:
            pass
        case _:
            return None
    return initial + change * (max(0, count) - int(0 <= excluded < count))


def classify_numeric_proof_v4(document):
    """Extend v3 only with a proved result outside the plausible calendar range."""
    user, assistant = document["messages"]
    prompt = user["content"]
    bounds = _calendar_interval(prompt.partition("\n")[2]) if len(prompt) <= 512 else None
    if bounds is None:
        return classify_numeric_proof_v3(document)
    result = _constant_accumulator(assistant["content"])
    return (NumericProof.WRONG_REFERENCE if result is not None and not bounds[0] <= result <= bounds[1]
            else NumericProof.UNKNOWN)


# The question, not the formatter's generic wrapper, establishes the requested scalar.
_DURATION = re.compile(r"(?:^|[.!?,] )How long [^?]{1,200} \(in (?:minutes|hours|seconds)\)\?", re.IGNORECASE)
_COINS_TOTAL = _pattern(
    rf"(?P<person>{_NAME}) has a total of \$(?P<cash>{_NUM}) in dimes and quarters\. If there are "
    rf"(?P<ratio>{_SMALL_COUNT}) times as many dimes as quarters, how many coins does (?P=person) have in (?:his|her) collection"
)
_COFFEE_TIME = _pattern(
    rf"(?P<person>{_NAME}) brews (?P<pots>{_INT}) pots of coffee every morning\. "
    r"She can only make 1 pot at a time because of the size of her coffee maker\. "
    rf"Each pot of coffee takes (?P<minutes>{_INT}) minutes to brew\. If (?P=person) needs to serve coffee at "
    r"(?P<serve>[1-9]|1[0-2]):(?P<minute>[0-5][0-9]) am, what is the latest time she can start brewing"
)
_AM_TIME = re.compile(r"([1-9]|1[0-2]):([0-5][0-9])\s*am", re.IGNORECASE)
_NO_VALUE = object()


def _scalar_with_literals(node, values):
    if isinstance(node, ast.Constant):
        if node.value is None:
            return _NO_VALUE
        if type(node.value) is str:
            return node.value
    if isinstance(node, ast.Name):
        return values.get(node.id)
    # Numeric operations must not consume strings or the no-value sentinel.
    if any(isinstance(n, ast.Name) and type(values.get(n.id)) not in (int, float)
           for n in ast.walk(node)):
        return None
    return _small_scalar(node, values)


def _format_contract(question):
    if question.endswith(" collection?") and (match := _COINS_TOTAL.fullmatch(question)):
        ratio = match["ratio"]
        count = int(ratio) if ratio.isdecimal() else _NUMBER_WORDS.get(ratio.lower())
        if count is not None:
            quarters = 100 * Fraction(match["cash"]) / (10 * count + 25)
            return "coins", quarters
    if question.endswith(" start brewing?") and (match := _COFFEE_TIME.fullmatch(question)):
        start = 60 * (int(match["serve"]) % 12) + int(match["minute"]) - int(match["pots"]) * int(match["minutes"])
        if 0 <= start < 720:
            return "coffee", start
    if (question.endswith((" (in minutes)?", " (in hours)?", " (in seconds)?"))
            and question.count("?") == 1 and _DURATION.search(question)):
        return "duration", None
    return None


def classify_reference_format(question, response):
    """Prove only the supported scalar omissions, coin impossibility or brewing-time error."""
    if (contract := _format_contract(question)) is None:
        return NumericProof.UNKNOWN
    kind, expected = contract
    if kind == "coins" and expected.denominator != 1:
        return NumericProof.IMPOSSIBLE_HEADCOUNT
    actual = _reference_scalar(response, _scalar_with_literals)
    if actual is _NO_VALUE:
        return NumericProof.WRONG_REFERENCE
    if (
        kind == "coffee"
        and isinstance(actual, str)
        and (match := _AM_TIME.fullmatch(actual.strip()))
        and 60 * (int(match[1]) % 12) + int(match[2]) != expected
    ):
        return NumericProof.WRONG_REFERENCE
    return NumericProof.UNKNOWN


_SHIRT_SAVINGS = _pattern(
    rf"(?P<person>{_NAME}) has a pile of (?P<count>{_INT}) shirts\. Each shirt cost \$(?P<price>{_NUM})\. "
    rf"After discounts, each shirt was discounted by (?P<rate>{_NUM})%\. How much did (?P=person) save in total"
)
_COOKIE_NET = _pattern(
    rf"{_NAME} bought a pack of (?P<count>{_INT}) cookies for \$(?P<price>{_NUM})\. "
    rf"He ate (?P<eaten>{_INT}) cookies and gave (?P<given>{_INT}) cookies to his sister\. "
    rf"He then sold the remaining cookies for \$(?P<sale>{_NUM}) each\. How much money did he make or lose in total"
)
_GADGET_PROFIT = _pattern(
    rf"The cost of producing a certain electronic gadget is \$(?P<saved>{_NUM}) less than the production cost of "
    rf"each of the gadgets in the market\. However, it sells for (?P<times>{_NUM}) times as much as the other gadgets, "
    rf"which sell at \$(?P<sale>{_NUM}) each\. How much more profit is made by producing the cheaper gadget"
)
_FUTURE_FISH_AGE = _pattern(
    rf"(?P<person>{_NAME})'s brother is (?P<times>{_INT}) times older than (?P=person)'s fish\. "
    rf"If in (?P<years>{_INT}) years, (?P=person)'s brother will be (?P<age>{_INT}) years, "
    rf"how old will (?P=person)'s fish be in (?P=years) years"
)
_EQUAL_BOOKS = _pattern(
    rf"(?P<first>{_NAME}) and (?P<second>{_NAME}) each read {_INT} books\. "
    rf"(?P=first) read {_INT} more books than (?P=second)\. How many books did (?P=first) read"
)


def _exact_cents(value):
    return (100 * value).denominator == 1


def _additional_reference_values(question):
    if question.endswith(" save in total?") and (match := _SHIRT_SAVINGS.fullmatch(question)):
        price, rate = Fraction(match["price"]), Fraction(match["rate"])
        per_shirt = price * rate / 100
        if price > 0 and 0 < rate <= 100 and _exact_cents(price) and _exact_cents(per_shirt):
            return (int(match["count"]) * per_shirt,)
    elif question.endswith(" make or lose in total?") and (match := _COOKIE_NET.fullmatch(question)):
        remaining = int(match["count"]) - int(match["eaten"]) - int(match["given"])
        price, sale = Fraction(match["price"]), Fraction(match["sale"])
        if remaining > 0 and price > 0 and sale > 0 and _exact_cents(price) and _exact_cents(sale):
            net = remaining * sale - price
            return (net, -net) if net < 0 else (net,)
    elif question.endswith(" by producing the cheaper gadget?") and (match := _GADGET_PROFIT.fullmatch(question)):
        times, saved, sale = Fraction(match["times"]), Fraction(match["saved"]), Fraction(match["sale"])
        increase = (times - 1) * sale
        # The ordinary gadget's unspecified production cost cancels in the difference.
        if times >= 1 and saved > 0 and sale > 0 and all(map(_exact_cents, (saved, sale, increase))):
            return (increase + saved,)
    elif question.endswith(" years?") and (match := _FUTURE_FISH_AGE.fullmatch(question)):
        age, years, times = int(match["age"]), int(match["years"]), int(match["times"])
        if age > years and times > 1:
            # Accept both readings of "times older", anchored either now or at the future date.
            return (
                years + Fraction(age - years, times),
                years + Fraction(age - years, times + 1),
                Fraction(age, times),
                Fraction(age, times + 1),
            )
    return ()


def has_additional_reference_defect(question, response):
    """Prove a contradiction only in these complete literal contracts; never certify a reference."""
    if (question.endswith(" read?") and (match := _EQUAL_BOOKS.fullmatch(question))
            and match["first"].lower() != match["second"].lower()):
        # The two statements describe the same act of reading, with no change of scope.
        return True
    if expected := _additional_reference_values(question):
        actual = _reference_scalar(response, _small_scalar)
        if actual is not None:
            return not any(math.isclose(actual, float(value), rel_tol=1e-9, abs_tol=0.005) for value in expected)
    return False


_DYADIC_ENDS = ("hour?", "cookies?", "cost?", "price?", "shirt?")


def _dyadic_contract(question):
    """Return a typed key and a bounded, exactly representable nonintegral result."""
    question = question.strip()
    if not question[-8:].lower().endswith(_DYADIC_ENDS):
        return None
    question = " ".join(question.split())
    if len(question) > 300 or (target := _oracle(question)) is None:
        return None
    expected, headcount = target
    den = expected.denominator
    if headcount or expected <= 0 or not 1 < den <= 1 << 20 or den & (den - 1) or expected.numerator.bit_length() > 53:
        return None
    if match := _SPEED.fullmatch(question):
        return ("dyadic", "speed", match["unit"].lower(), Fraction(match["distance"]),
                Fraction(match["hours"]), Fraction(match["minutes"] or 0)), expected
    if match := _RECIPE.fullmatch(question):
        quantity = Fraction(match["quantity"]) / int(match["denominator"] or 1)
        return ("dyadic", "recipe", match["ingredient"].lower(), quantity,
                int(match["original"]), int(match["new"] or match["alternate"])), expected
    if not _exact_cents(expected):
        return None
    if match := _PRICE.fullmatch(question):
        count = int(match["original"])
        price = Fraction(match["price"])
        if _exact_cents(price / count):
            return ("dyadic", "proportional_price", match["item"].lower(), count, price, int(match["new"])), expected
    elif match := _DISCOUNT.fullmatch(question):
        price, discount = map(Fraction, match.groups())
        if _exact_cents(price):
            return ("dyadic", "discount_price", price, discount), expected
    return None


def _has_exact_dyadic_reference(response, expected):
    actual = _reference_scalar(response, _small_scalar)
    return actual is not None and Fraction(actual) == expected


_ROLE_NUMBER = r"[0-9]{1,7}(?:\.[0-9]{1,4})?"
_ROLE_MONEY = r"[0-9]{1,7}(?:\.[0-9]{1,2})?"
_ROLE_CUE = re.compile(r"\bspeed\b|\brecipe |\$", re.IGNORECASE)
_ROLE_SPEED = _pattern(
    r"(?P<conditional>If )?a (?P<subject>car|train|bus|bicycle|truck|plane) "
    rf"(?:travels?|traveled|travelled|drives|drove|moves) (?:a distance of )?(?P<distance>{_ROLE_NUMBER}) "
    rf"(?P<unit>miles|mi|kilometers|kilometres|km) in (?P<h>{_ROLE_NUMBER}) hours?"
    rf"(?: and (?P<m>{_ROLE_NUMBER}) minutes?)?(?P<stop>[.,]) what (?:is|was) "
    r"(?:its (?:average )?speed|the (?:average )?speed(?: of the (?P=subject))?"
    r"|the (?P=subject)[’']s (?:average )?speed),? in "
    r"(?P<out>miles per hour|kilometers per hour|kilometres per hour|mph|km/h)(?: \((?P<ann>mph|km/h)\))?"
)
_ROLE_RECIPE = _pattern(
    rf"A recipe (?:calls for|requires|uses) (?P<quantity>{_ROLE_NUMBER})(?:/(?P<den>{_INT}))? cups? "
    r"of (?P<item>flour|sugar|milk|water|butter|oats) "
    rf"to make (?P<base>{_INT}) (?P<food>cookies|cupcakes|muffins|pancakes|cakes)\. "
    rf"(?:(?:How much (?P=item) is|How many cups of (?P=item) are) needed to make (?P<count>{_INT}) (?P=food)"
    rf"|If you want to make (?P<alt>{_INT}) (?P=food), (?:how many cups of|how much) (?P=item) do you need)"
)
_ROLE_ITEM = r"(?P<item>shirt|jacket|coat|sweater|dress|book|bag)"
_ROLE_ITEM_SALE = _pattern(
    rf"If a {_ROLE_ITEM} costs \$(?P<cost>{_ROLE_MONEY}) and is on sale for (?P<pct>{_ROLE_NUMBER})% off, "
    r"what is the sale price(?: of the (?P=item))?"
)
_ROLE_STORE_SALE = _pattern(
    r"A store is having (?:a sale (?:where|in which) (?:all items|everything) (?:is|are) "
    rf"(?:discounted by |marked down by )?(?P<pct>{_ROLE_NUMBER})%(?: off)?|a (?P<other>{_ROLE_NUMBER})% off sale)\. "
    rf"If a {_ROLE_ITEM} (?:originally costs \$(?P<original>{_ROLE_MONEY})|costs \$(?P<cost>{_ROLE_MONEY}) "
    r"(?:before the sale|originally)), (?:how much (?:will|does) it cost during the sale|what is (?:its|the) sale price)"
)


def _closed_role_expected(question, *, with_key=False):
    if len(question) > 400 or not _ROLE_CUE.search(question):
        return None
    question = " ".join(question.split())
    if match := _ROLE_SPEED.fullmatch(question):
        miles = match["unit"].lower() in ("mi", "miles")
        out_miles = match["out"].lower() in ("mph", "miles per hour")
        if ((match["stop"] == ",") != bool(match["conditional"]) or miles != out_miles
                or match["ann"] and match["ann"].lower() != ("mph" if miles else "km/h")):
            return None
        distance, hours, minutes = Fraction(match["distance"]), Fraction(match["h"]), Fraction(match["m"] or 0)
        elapsed = hours + minutes / 60
        if distance > 0 and elapsed > 0 and minutes < 60:
            expected = distance / elapsed
            if expected.denominator == 1:
                return (("speed", "mi" if miles else "km", "hour", distance, hours, minutes), expected) if with_key else expected
    elif match := _ROLE_RECIPE.fullmatch(question):
        amount = Fraction(match["quantity"]) / int(match["den"] or 1)
        base, target = int(match["base"]), int(match["count"] or match["alt"])
        expected = amount * target / base
        if amount > 0 and expected.denominator == 1:
            return (("recipe", "cup", amount, base, target), expected) if with_key else expected
    elif "$" in question and "%" in question and (
        match := _ROLE_ITEM_SALE.fullmatch(question) or _ROLE_STORE_SALE.fullmatch(question)
    ):
        slots = match.groupdict()
        price = Fraction(slots.get("original") or slots["cost"])
        percent = Fraction(slots["pct"] or slots.get("other"))
        expected = price * (1 - percent / 100)
        if price > 0 and 0 < percent < 100 and _exact_cents(expected):
            return (("discount", "USD", price, percent), expected) if with_key else expected
    return None


def has_closed_role_defect(question, response):
    """Reject only a contradictory scalar under a closed speed, recipe, or final-price contract."""
    if (expected := _closed_role_expected(question)) is None:
        return False
    actual = _reference_scalar(response, _small_scalar)
    return actual is not None and not math.isclose(actual, float(expected), rel_tol=1e-9, abs_tol=0.005)


def _certifies_closed_role(response, expected):
    actual = _reference_scalar(response, _small_scalar)
    return actual is not None and Fraction(actual) == expected
