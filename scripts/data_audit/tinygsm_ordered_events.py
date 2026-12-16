"""Derive the answer of TinyGSM questions about counts, holdings over time, and purchases.

`event_claim` (called by `tinygsm_quantity_proofs.quantity_claim`) tries a few closed grammars
on a normalized question and returns an `EventClaim` (family, unit, exact answer, whether it
must be a whole number):

- relative counts: 'A has twice as many pens as B, who has 3 more than C' (`_relative`);
- a stock changed by ordered events, each a number or a fraction of the original or remaining
  amount (`_stock`, `_reading` for pages read);
- recipe cups scaled by a fraction (`_cups`) and partitions of a remainder (`_partition`);
- purchases with unit prices, tax and coupons (`_purchase`).

Grammars consume whole clauses; nothing is inferred from the solution. A question that matches
but has an inconsistent premise gives `expected=None`.
"""

import re
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction as F
from typing import NamedTuple

# Control characters other than tab and newlines: such a question is not read.
_UNSUPPORTED_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def _is_event_question(question):
    """True for a short ASCII question without control characters (checked before normalization)."""
    return len(question) <= 720 and question.isascii() and not _UNSUPPORTED_CONTROL.search(question)


class EventClaim(NamedTuple):
    """Derived answer: family name, unit, exact value (None if inconsistent), whole-number flag."""

    family: str
    unit: str
    expected: F | None
    discrete: bool = False


# Shared vocabulary: numbers, fractions, names, pronouns and counted nouns.
_WORDS = dict(
    zip(
        [
            "zero",
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "eleven",
            "twelve",
            "thirteen",
            "fourteen",
            "fifteen",
            "sixteen",
            "seventeen",
            "eighteen",
            "nineteen",
            "twenty",
        ],
        range(21),
    )
)
_NUMBER = r"(?:0|[1-9][0-9]{0,5}|[1-9][0-9]{0,2}(?:,[0-9]{3}){1,2})"
_INT = rf"(?:{_NUMBER}|{'|'.join(_WORDS)})"
_RAT = rf"{_NUMBER}/{_NUMBER}"
_FRACTIONS = {
    "half": F(1, 2),
    "quarter": F(1, 4),
    "third": F(1, 3),
    "one-half": F(1, 2),
    "one-quarter": F(1, 4),
    "one-third": F(1, 3),
    "two-thirds": F(2, 3),
    "three-quarters": F(3, 4),
}
_FRAC = (
    rf"(?:{_RAT}|(?:(?:a |one )?(?:half|third|quarter)|one-(?:half|third|quarter)|two[- "
    rf"]thirds|three[- ]quarters))"
)
_MIXED = rf"{_INT} (?:and )?{_RAT}"
_QUANTITY = rf"(?:{_MIXED}|{_FRAC}|{_NUMBER}(?:\.[0-9]{{1,4}})?|{'|'.join(_WORDS)})"
_NAME = r"[A-Z][a-z]{1,20}"
_PRONOUNS = {"he": "he", "she": "she", "they": "they", "his": "he", "her": "she", "their": "they"}
_RESERVED = frozenset(
    (
        *_PRONOUNS,
        "him",
        "them",
        "you",
        "our",
        "your",
        "it",
        "each",
        "both",
        "this",
        "that",
        "the",
        "they",
        "all",
        "there",
        "some",
        "student",
        "if",
        "then",
    )
)
_COUNT_NOUNS = {
    "apples": "apple",
    "balls": "ball",
    "balloons": "balloon",
    "baseball cards": "baseball card",
    "beads": "bead",
    "books": "book",
    "candies": "candy",
    "cards": "card",
    "cars": "car",
    "chickens": "chicken",
    "chocolates": "chocolate",
    "coins": "coin",
    "cookies": "cookie",
    "crayons": "crayon",
    "cupcakes": "cupcake",
    "dolls": "doll",
    "donuts": "donut",
    "eggs": "egg",
    "erasers": "eraser",
    "flowers": "flower",
    "grapes": "grape",
    "gummies": "gummy",
    "items": "item",
    "keys": "key",
    "marbles": "marble",
    "markers": "marker",
    "notebooks": "notebook",
    "oranges": "orange",
    "pages": "page",
    "pears": "pear",
    "pebbles": "pebble",
    "pencils": "pencil",
    "pens": "pen",
    "playing cards": "playing card",
    "shells": "shell",
    "slices": "slice",
    "stamps": "stamp",
    "stickers": "sticker",
    "toy cars": "toy car",
    "toys": "toy",
    "tickets": "ticket",
}
_NOUN_UNIT = {**_COUNT_NOUNS, **{v: v for v in _COUNT_NOUNS.values()}}
_NOUN = "|".join(sorted(_NOUN_UNIT, key=lambda s: (-len(s), s)))


def _rx(s):
    """Compile a case-insensitive ASCII pattern."""
    return re.compile(s, re.IGNORECASE | re.ASCII)


def _int(text):
    """Parse an integer written in digits (commas allowed) or words."""
    text = text.lower().replace(",", "")
    return _WORDS[text] if text in _WORDS else int(text)


def _value(text):
    """Parse a quantity: integer, decimal, fraction, mixed number or fraction word."""
    text = text.lower()
    if m := re.fullmatch(rf"({_INT}) (?:and )?({_RAT})", text):
        part = F(m[2].replace(",", ""))
        if not 0 < part < 1:
            raise ValueError("not a proper mixed number")
        return F(_int(m[1])) + part
    if "/" in text or "." in text:
        return F(text.replace(",", ""))
    if text in _WORDS or text.replace(",", "").isdigit():
        return F(_int(text))
    return _FRACTIONS[text.removeprefix("a ").removeprefix("one ").replace(" ", "-")]


def _name(text):
    """Return a lowercase role name, or raise ValueError for pronouns and other words."""
    role = text.lower()
    if role in _RESERVED:
        raise ValueError("not an explicit role")
    return role


# Relative statements define a snapshot of holdings, not sequential transfers.
# A link is child = scale * parent + offset. Each connected component needs
# a consistent count anchor or a total of explicitly identified participants.
@dataclass(frozen=True)
class _Link:
    """child = scale * parent + offset, a relation between two holders."""

    child: str
    parent: str
    scale: F
    offset: int = 0


def _solve_counts(roles, facts, links, totals):
    """Solve the relations, anchors and totals for every holder's count, or None."""
    graph = defaultdict(list)
    for rel in links:
        a, b, scale, delta = rel.child, rel.parent, rel.scale, rel.offset
        if a == b or scale <= 0:
            return None
        graph[b].append((a, scale, delta))
        graph[a].append((b, 1 / scale, -delta / scale))
    remaining = set(roles)
    values = {}
    while remaining:
        root = min(remaining)
        path = [root]
        expressions = {root: (F(1), F(0))}
        while path:
            role = path.pop()
            scale, offset = expressions[role]
            for other, multiplier, delta in graph[role]:
                expression = scale * multiplier, offset * multiplier + delta
                if other not in expressions:
                    expressions[other] = expression
                    path.append(other)
                elif expressions[other] != expression:
                    return None  # Not a consistent affine relation graph.
        anchors = {
            (n - expressions[r][1]) / expressions[r][0] for r, n in facts if r in expressions
        }
        for group, total in totals:
            if set(group) <= expressions.keys():
                anchors.add(
                    (total - sum(expressions[r][1] for r in group))
                    / sum(expressions[r][0] for r in group)
                )
        if len(anchors) != 1:
            return None
        (root_value,) = anchors
        for role, (scale, offset) in expressions.items():
            n = scale * root_value + offset
            if n.denominator != 1:
                return None
            values[role] = n
        remaining.difference_update(expressions)
    if any(sum(values[r] for r in group) != n for group, n in totals):
        return None
    return values


# Patterns of the relative-counts grammar (`_relative`).
_GROUP_NAMES = rf"{_NAME}(?:, {_NAME}){{0,2}}(?:,? and {_NAME})"
_FACTOR = rf"(?:twice|{_INT} times|{_FRAC}(?: times)?)"
_VERB = r"has|owns|collected"
_SAME_COUNT = _rx(
    rf"(?P<a>{_NAME}) (?P<v>{_VERB}) (?P<f>{_FACTOR}) as many (?P<u>{_NOUN}) as "
    rf"(?P<b>{_NAME})(?: (?P=v))?(?:, but (?P<d>{_INT}) (?P<sign>more|fewer|less)(?: "
    rf"(?P=u))? than (?P<c>{_NAME}))?"
)
_OFFSET = _rx(
    rf"(?P<a>{_NAME}) (?P<v>{_VERB}) (?P<d>{_INT}) (?P<sign>more|fewer|less) "
    rf"(?P<u>{_NOUN}) than (?P<b>{_NAME})"
)
_EXACT = _rx(rf"(?P<a>{_NAME}) (?P<v>{_VERB}) (?P<n>{_INT}) (?P<u>{_NOUN})")
_TOTAL = _rx(
    rf"(?:(?P<group>{_GROUP_NAMES}) (?P<verb>have|own|collected) (?P<n>{_INT}) "
    rf"(?P<u>{_NOUN}) (?:altogether|combined|in total|in all)|Together,? they "
    rf"(?P<verb2>have|own|collected) (?P<n2>{_INT}) (?P<u2>{_NOUN}))"
)
_FACT_CUT = _rx(r"[.] +|; +|,? and (?=[A-Z][a-z]{1,20} (?:has|owns|collected) )")
_ASK_ACTION = r"have|own|collect"
_ASK_SINGLE = _rx(rf"how many(?: (?P<u>{_NOUN}))? (?:does|did) (?P<a>{_NAME}) (?P<v>{_ASK_ACTION})")
_ASK_TOTAL = _rx(
    rf"how many (?P<total>total )?(?P<u>{_NOUN}) (?:do|did) (?P<group>they(?: both| all)?|"
    rf"{_GROUP_NAMES}) (?P<v>{_ASK_ACTION})(?P<joint> altogether| combined| in total| in "
    rf"all| together)?"
)
_ASK_DELTA = _rx(
    rf"how many (?P<sign>more|fewer|less) (?P<u>{_NOUN}) (?:does|did) (?P<a>{_NAME}) "
    rf"(?P<v>{_ASK_ACTION}) than (?P<b>{_NAME})(?: (?:does|did) (?P=b))?"
)
_REL_ASK = _rx(r"\bhow many\b")
_VERBS = {"have": "has", "own": "owns", "collect": "collected"}


def _group(text, roles):
    """Return the holders named in the ask ('they', 'A and B', ...)."""
    if not text or text.lower() in ("they", "they both", "they all"):
        if len(roles) < 2 or len(roles) > 2 and (not text or text.lower() != "they all"):
            raise ValueError("ambiguous group referent")
        return tuple(sorted(roles))
    names = tuple(_name(s) for s in re.split(r",? and |, ", text, flags=re.IGNORECASE | re.ASCII))
    if len(names) != len(set(names)) or not set(names) <= roles:
        raise ValueError("group contains a duplicate or unknown actor")
    return names


def _factor(text):
    """Parse a multiplier ('twice', 'three times', 'half')."""
    text = text.lower().removesuffix(" times")
    return F(2) if text == "twice" else _value(text)


def _unit(noun, quantity=None):
    """Singular unit of a counted noun, also checking singular/plural agreement with the count."""
    noun = noun.lower()
    if quantity is not None and (noun not in _COUNT_NOUNS) != (quantity == 1):
        raise ValueError("singular/plural count disagreement")
    return _NOUN_UNIT[noun]


def _relative(q):
    """Derive the asked count of a relative-counts question."""
    if not (ask := _REL_ASK.search(q)):
        return None
    premises, request = q[: ask.start()].rstrip(" ,."), q[ask.start() : -1]
    single = _ASK_SINGLE.fullmatch(request)
    total = _ASK_TOTAL.fullmatch(request)
    diff = _ASK_DELTA.fullmatch(request)
    if not (m := single or total or diff) or total and not (total["total"] or total["joint"]):
        return None
    # A conditional fact may appear before the ask, or bridge two full clauses.
    clauses = _FACT_CUT.split(premises)
    if not 2 <= len(clauses) <= 6:
        return None
    if m["u"] and m["u"].lower() not in _COUNT_NOUNS:
        return None
    unit = _NOUN_UNIT[m["u"].lower()] if m["u"] else None
    verb = _VERBS[m["v"].lower()]
    roles, facts, links, totals = set(), [], [], []
    for raw in clauses:
        raw = re.sub(r"^if ", "", raw, flags=re.IGNORECASE | re.ASCII)
        if entry := _SAME_COUNT.fullmatch(raw):
            if entry["u"].lower() not in _COUNT_NOUNS:
                return None
            a, b = _name(entry["a"]), _name(entry["b"])
            links.append(_Link(a, b, _factor(entry["f"])))
            roles.update((a, b))
            if entry["c"]:
                c = _name(entry["c"])
                links.append(
                    _Link(
                        a,
                        c,
                        F(1),
                        _int(entry["d"]) * (1 if entry["sign"].lower() == "more" else -1),
                    )
                )
                roles.add(c)
        elif entry := _OFFSET.fullmatch(raw):
            a, b = _name(entry["a"]), _name(entry["b"])
            delta = _int(entry["d"])
            _unit(entry["u"], delta)
            links.append(_Link(a, b, F(1), delta * (1 if entry["sign"].lower() == "more" else -1)))
            roles.update((a, b))
        elif entry := _EXACT.fullmatch(raw):
            a, n = _name(entry["a"]), _int(entry["n"])
            _unit(entry["u"], n)
            facts.append((a, n))
            roles.add(a)
        elif entry := _TOTAL.fullmatch(raw):
            spoken = (entry["verb"] or entry["verb2"]).lower()
            if _VERBS.get(spoken, spoken) != verb:
                return None
            _unit(entry["u"] or entry["u2"], _int(entry["n"] or entry["n2"]))
            totals.append((entry["group"], _int(entry["n"] or entry["n2"])))
        else:
            return None
        fields = entry.groupdict()
        if fields.get("v", verb).lower() != verb:
            return None
        seen_unit = _NOUN_UNIT[(entry["u"] or fields.get("u2")).lower()]
        if unit is not None and seen_unit != unit:
            return None
        unit = seen_unit
    if not links or len(roles) > 5:
        return None
    family = (
        "named_count_total" if total else "named_count_difference" if diff else "named_count_chain"
    )
    totals = [(_group(group, roles), n) for group, n in totals]
    values = _solve_counts(roles, facts, links, totals)
    if values is None:
        return EventClaim(family, unit, None, True)
    negative = any(n < 0 for n in values.values())
    try:
        if total:
            value = sum((values[r] for r in _group(total["group"], roles)), F(0))
        elif diff:
            direction = 1 if diff["sign"].lower() == "more" else -1
            value = direction * (values[_name(diff["a"])] - values[_name(diff["b"])])
        else:
            value = values[_name(single["a"])]
    except (KeyError, ValueError):
        if negative:
            return EventClaim(family, unit, None, True)
        raise
    if negative:
        return EventClaim("impossible_ordered_count_premise", unit, None, True)
    return EventClaim(family, unit, value if value >= 0 else None, True)


# An explicit basis determines whether a fraction refers to the original
# quantity or the balance at the intersection of the two events.
@dataclass(frozen=True)
class _Outflow:
    """An amount taken away, as a fraction of the 'original' or the 'remaining' amount."""

    amount: F
    basis: str


def _balances(initial, events, resolution):
    """Apply the ordered events to an initial amount; return the balance after each, or None."""
    left = initial
    balances = []
    if initial < 0 or (initial * resolution).denominator != 1:
        return None
    for event in events:
        if event.amount < 0 or event.basis != "absolute" and event.amount > 1:
            return None
        basis = {"original": initial, "remaining": left, "absolute": F(1)}[event.basis]
        transferred = event.amount * basis
        if transferred > left or (transferred * resolution).denominator != 1:
            return None
        left -= transferred
        balances.append((transferred, left))
    return balances


# Patterns of the stock and reading grammars (`_stock`, `_reading`).
_OWNER = rf"{_NAME}|he|she|they"
_MONEY = rf"(?:(?P<dollar>\${_NUMBER}(?:\.[0-9]{{1,2}})?)|(?P<cash>{_QUANTITY}) dollars?)"
_INV = _rx(
    rf"(?P<owner>{_NAME}) (?:has|had|starts? with|started with) (?:(?:a (?:bag|box|pack|"
    rf"deck|basket) of )?(?P<n>{_INT}) (?P<u>{_NOUN})|{_MONEY})[.] (?P<events>.+)"
)
_MOVES = (
    r"gave(?: away)?|gives?(?: away)?|sells?|sold|eats?|ate|loses?|lost|donates?|donated|"
    r"spends?|spent"
)
_EVENT_CUT = _rx(r"[.] +|; +|,? (?:and(?: then)?|then) ")
_OWNER_REF = r"his|her|their"
_POSSESSIVE = rf"the|{_OWNER_REF}|{_NAME}\'s"
_REMAINDER = (
    rf"(?:the rest|what (?:was|is) left|the remainder|(?:{_POSSESSIVE}) remaining(?: "
    rf"(?:{_NOUN}|money|dollars))?)"
)
_ORIGINAL = rf"(?:{_POSSESSIVE}) original (?:{_NOUN}|money|dollars)"
_GENERIC = rf"them|it|(?:{_POSSESSIVE}) (?:{_NOUN}|money|dollars)"
_RECIPIENT_PRONOUNS = {
    "brother": "he",
    "father": "he",
    "sister": "she",
    "mother": "she",
}
_ALL_PRONOUNS = frozenset(("he", "she", "they"))
_PURCHASE_OBJECTS = frozenset(
    [
        "bicycle",
        "bike",
        "book",
        "books",
        "case",
        "clothes",
        "computer",
        "console",
        "dinner",
        "equipment",
        "food",
        "furniture",
        "game",
        "groceries",
        "headphones",
        "laptop",
        "lunch",
        "movies",
        "necklace",
        "phone",
        "rent",
        "shirt",
        "shoes",
        "shopping",
        "sweater",
        "tickets",
        "ticket",
        "toy",
        "vacation",
        "watch",
    ]
)
_PURPOSE = (
    rf"(?:(?: to (?:{_NAME}|(?:(?:{_OWNER_REF}|a|another|the) )?(?:friend|friends|brother|"
    rf"sister|neighbor|neighbour|mother|father|parents?)))|(?: on (?:an? |the |new )?[a-z]{{2,"
    rf"18}}(?: [a-z]{{2,18}}){{0,2}})| away)?"
)
_EVENT = _rx(
    rf"(?:if )?(?:then )?(?:(?!(?:{_MOVES})\b)(?P<actor>{_OWNER}) )?(?:then "
    rf")?(?:(?P<verb>{_MOVES}) )?"
    rf"(?:(?P<share>{_FRAC})(?: of (?P<basis>{_REMAINDER}|{_ORIGINAL}|{_GENERIC}))?|"
    rf"(?P<n>{_INT}) (?P<item>{_NOUN}))"
    rf"(?P<purpose>{_PURPOSE})"
)
_INV_ASK = _rx(
    rf"(?:(?:how many (?P<u>{_NOUN})|how much money|how many dollars) (?:does|did) "
    rf"(?P<actor>{_OWNER}) (?:have left|still have)|how many (?P<left>{_NOUN}) (?:are|"
    rf"were) left)"
)
_READ_FIRST = _rx(
    rf"A book has (?P<n>{_INT}) pages[.] (?P<a>{_NAME}) read(?:s)? (?P<f>{_FRAC}) of "
    rf"(?:the book|it|the pages) on (?P<when>(?:the )?first day|Monday)"
)
_READ_NEXT = _rx(
    rf"(?P<b>{_NAME}|he|she|they) read(?:s)? (?P<f>{_FRAC}) of (?:the remaining pages|the "
    rf"rest(?: of the book)?) on (?P<when>(?:the )?second day|Tuesday)"
)
_READ_ASK = _rx(
    rf"how many pages (?:(?:does|did) (?P<a>{_OWNER}) (?:have left to read|still need to "
    rf"read)|are left to read|are left unread|remain unread)"
)
_ASK_BOUNDARY = _rx(r"\bhow (?:much|many)\b")


def _split_ask(q):
    """Split a question into (premise, ask)."""
    if m := _ASK_BOUNDARY.search(q):
        return q[: m.start()].rstrip(" ,."), q[m.start() : -1]
    return "", ""


def _actor(text, owner, refs):
    """Resolve a clause's subject to a known holder (names and pronouns)."""
    if text:
        actor = text.lower()
        if actor in _PRONOUNS:
            refs.add(_PRONOUNS[actor])
        elif actor != owner:
            raise ValueError("different actor")


def _basis(text, unit, refs, owner):
    """Return what a fraction refers to: 'original' or 'remaining' amount, or None."""
    if text:
        words = text.lower().split()
        if words[0] in _PRONOUNS:
            refs.add(_PRONOUNS[words[0]])
        if words[0].endswith("'s") and words[0][:-2] != owner:
            raise ValueError("different inventory owner")
        for noun in (" ".join(words[-2:]), words[-1]):
            if noun in _NOUN_UNIT or noun in ("money", "dollars"):
                if _NOUN_UNIT.get(noun, "USD") != unit:
                    raise ValueError("different inventory")
                break
        if "remaining" in words or text.lower().startswith(("the rest", "what ", "the remainder")):
            return "remaining"
        if "original" in words:
            return "original"
    return None


def _stock(q):
    """Derive what is left after the ordered events of a stock question."""
    facts, ask = _split_ask(q)
    if not (opening := _INV.fullmatch(facts)) or not (requested := _INV_ASK.fullmatch(ask)):
        return None
    money = not opening["u"]
    unit = "USD" if money else _unit(opening["u"], _int(opening["n"]))
    out = requested["u"] or requested["left"]
    if unit != (_NOUN_UNIT[out.lower()] if out else "USD"):
        return None
    owner = _name(opening["owner"])
    refs = set()
    introduced = set()
    events = _EVENT_CUT.split(opening["events"])
    if not 2 <= len(events) <= 4:
        return None
    ledger, unknown, last_verb = [], False, None
    for i, clause in enumerate(events):
        if not (m := _EVENT.fullmatch(clause)):
            return None
        clause_refs = set()
        _actor(m["actor"], owner, clause_refs)
        if not (verb := (m["verb"] or last_verb)) or i == 0 and not m["actor"]:
            return None
        verb = verb.lower()
        last_verb = verb
        spending = verb in ("spent", "spend", "spends")
        if (
            spending
            and not money
            or money
            and verb in ("eat", "eats", "ate", "sold", "sell", "sells")
        ):
            return None
        purpose = (m["purpose"] or "").lower().split()
        if purpose and purpose[0] == "on" and not spending:
            return None
        recipient = None
        if len(purpose) > 1 and purpose[0] == "to":
            name = purpose[1]
            if name == owner or len(purpose) == 2 and name in _PRONOUNS:
                return None  # No credit if the transfer target may be the holder.
            if name in _PRONOUNS:
                clause_refs.add(_PRONOUNS[name])
            # Do not infer gender from a name or a neutral role. A singular
            # gendered kinship term rules out only the other gendered pronoun.
            role = purpose[-1] if len(purpose) > 2 else ""
            possible = _RECIPIENT_PRONOUNS.get(role)
            recipient = {possible, "they"} if possible else _ALL_PRONOUNS
        elif len(purpose) > 1 and purpose[0] == "on" and purpose[-1] not in _PURCHASE_OBJECTS:
            # The purpose of spending can itself name a beneficiary. Only
            # closed, non-person purchase objects exclude that reading.
            recipient = _ALL_PRONOUNS
        if m["item"]:
            n = _int(m["n"])
            if _unit(m["item"], n) != unit:
                return None
            ledger.append(_Outflow(F(n), "absolute"))
        else:
            basis = _basis(m["basis"], unit, clause_refs, owner)
            if basis is None and i:
                unknown = True
            ledger.append(_Outflow(_value(m["share"]), basis or "original"))
        if introduced & clause_refs:
            unknown = True
        refs.update(clause_refs)
        if recipient:
            introduced.update(recipient)
    family = "ordered_fractional_balance"
    if all(event.basis == "absolute" for event in ledger):
        return None
    ask_refs = set()
    _actor(requested["actor"], owner, ask_refs)
    if introduced & ask_refs:
        unknown = True
    refs.update(ask_refs)
    initial = _value(
        opening["dollar"][1:] if opening["dollar"] else opening["cash"] or opening["n"]
    )
    balances = None if unknown or len(refs) > 1 else _balances(initial, ledger, 100 if money else 1)
    return EventClaim(family, unit, balances[-1][1] if balances else None, not money)


def _reading(q):
    """Derive the pages left after reading fractions of a book over several days."""
    facts, ask = _split_ask(q)
    parts = _EVENT_CUT.split(facts)
    if (
        len(parts) != 3
        or not (first := _READ_FIRST.fullmatch(parts[0] + ". " + parts[1]))
        or not (second := _READ_NEXT.fullmatch(parts[2]))
        or not (request := _READ_ASK.fullmatch(ask))
    ):
        return None
    if (first["when"].lower() == "monday") != (second["when"].lower() == "tuesday"):
        return EventClaim("ordered_reading_fraction", "page", None, True)
    owner = _name(first["a"])
    refs = set()
    _actor(second["b"], owner, refs)
    _actor(request["a"], owner, refs)
    trace = (
        _balances(
            F(_int(first["n"])),
            (_Outflow(_value(first["f"]), "original"), _Outflow(_value(second["f"]), "remaining")),
            1,
        )
        if len(refs) <= 1
        else None
    )
    return EventClaim("ordered_reading_fraction", "page", trace[-1][1] if trace else None, True)


# Patterns of the recipe grammar (`_cups`).
_INGREDIENT = (
    r"flour|sugar|brown sugar|powdered sugar|milk|butter|water|oil|olive oil|oats|cream|rice|"
    r"salt|honey|chocolate chips"
)
_RECIPE = (
    r"(?:if )?a (?:cake |cookie |bread |muffin |pancake |pizza )?recipe (?:calls for|needs|"
    r"requires)"
)
_CUPS = rf"(?P<a>{_QUANTITY}) cups? of (?P<i>{_INGREDIENT})"
_COOK = rf"{_NAME}|you|we"
_NEED = (
    rf"(?:(?:do|does|will|would) (?P<asked>{_COOK}|he|she|they) need|(?:is|are) (?:needed|"
    rf"required))"
)
_CUP_ASK = rf"how (?:much (?P=i)|many cups? of (?P=i)) {_NEED}"
_PORTION = (
    rf"(?:if )?(?P<who>{_COOK}) (?:only )?wants? to make (?:only )?(?P<f>{_FRAC}) of (?:the "
    rf"(?:original )?recipe|it)"
)
_PORTION_RECIPE = _rx(rf"{_RECIPE} {_CUPS}(?:[.] |,? (?:and|but) ){_PORTION}[,.] {_CUP_ASK}")
_PORTION_REVERSE = _rx(
    rf"{_RECIPE} {_CUPS} for (?P<f>{_FRAC}) of the recipe[.] {_CUP_ASK} for the (?:whole|"
    rf"entire) recipe"
)
_SHORTFALL_RECIPE = _rx(
    rf"{_RECIPE} {_CUPS}(?:[.] |,? but )(?:if )?(?P<who>{_COOK}) only ha(?:s|ve) "
    rf"(?P<b>{_QUANTITY}) cups?(?: of (?P=i))?[,.] how (?:(?:much more (?:(?P=i) )?)|"
    rf"(?:many more cups?(?: of (?P=i))? )){_NEED}(?: to (?:complete|make|finish) the "
    rf"recipe)?"
)
_FILL_RECIPE = _rx(
    rf"{_RECIPE} {_CUPS}(?:[.] |,? but )(?:if )?(?P<who>{_COOK}) only ha(?:s|ve) a "
    rf"(?P<b>{_QUANTITY})(?:-? cups?)? measuring cup[,.] how many times (?:do|does|will|"
    rf"would) (?P<asked>{_COOK}|he|she|they) (?:need to|have to) fill (?:it|the "
    rf"(?:measuring )?cup|the (?P=b) cup)(?: up)?(?: to (?:get|measure|obtain) (?:out "
    rf")?(?:the (?:correct|required|right|exact) (?:amount|quantity)(?: of (?P=i))?|enough "
    rf"(?P=i)|the amount of (?P=i) needed(?: in cups)?))?"
)
_RATIO_RECIPE = _rx(
    rf"{_RECIPE} {_CUPS} for every (?P<b>{_QUANTITY}) cups? of (?P<j>{_INGREDIENT})[.] If "
    rf"(?P<who>{_COOK}) ha(?:s|ve) (?P<n>{_QUANTITY}) cups? of (?P<item>{_INGREDIENT}), "
    rf"how (?:much|many cups? of) (?P<out>{_INGREDIENT}) {_NEED}"
)


def _cook_roles(m):
    """True when the recipe question's subject, ingredient and dish are consistent."""
    fields = m.groupdict()
    original, asked = (fields.get(key) or "" for key in ("who", "asked"))
    original, asked = original.lower(), asked.lower()
    if not original or not asked or original == asked:
        return True
    return (
        original not in ("you", "we")
        and original not in _RESERVED
        and asked in ("he", "she", "they")
    )


def _cups(q):
    """Derive the cups needed when a recipe is scaled by a fraction."""
    if m := _PORTION_RECIPE.fullmatch(q) or _PORTION_REVERSE.fullmatch(q):
        initial, ratio = _value(m["a"]), _value(m["f"])
        if ratio <= 0 or not _cook_roles(m):
            value = None
        else:
            value = initial * ratio if "who" in m.groupdict() else initial / ratio
        return EventClaim("fractional_recipe_scale", "cup/" + m["i"].lower(), value)
    if m := _SHORTFALL_RECIPE.fullmatch(q):
        needed, stock = _value(m["a"]), _value(m["b"])
        return EventClaim(
            "fractional_recipe_shortfall",
            "cup/" + m["i"].lower(),
            needed - stock if _cook_roles(m) and stock <= needed else None,
        )
    if m := _FILL_RECIPE.fullmatch(q):
        needed, capacity = _value(m["a"]), _value(m["b"])
        n = needed / capacity if capacity > 0 else None
        # A non-integral number of fills needs an explicit partial-fill policy.
        return EventClaim(
            "exact_fractional_measurement",
            "fill/" + m["i"].lower(),
            n if _cook_roles(m) and n is not None and n.denominator == 1 else None,
            True,
        )
    if m := _RATIO_RECIPE.fullmatch(q):
        i, j, item, out = (m[k].lower() for k in ("i", "j", "item", "out"))
        a, b, n = (_value(m[k]) for k in ("a", "b", "n"))
        if not _cook_roles(m) or {i, j} != {item, out} or item == out or not a or not b:
            value = None
        else:
            value = n * (a / b if item == j else b / a)
        return EventClaim("fractional_ingredient_ratio", "cup/" + out, value)
    return None


# Patterns of the partition grammar (`_partition`).
_PLACE = r"jar|bag|box|bucket|bin"
_COLOR = r"red|blue|green|yellow|orange|purple|pink|black|white|brown"
_PARTITION = _rx(
    rf"There are (?P<n>{_INT}) (?P<u>{_NOUN}) in a (?P<place>{_PLACE})[.] (?:If )?"
    rf"(?P<f>{_FRAC}) of (?:them|the (?P=u)) are (?P<c1>{_COLOR}),? and "
    rf"(?P<g>{_FRAC}) of (?:the remaining (?P=u)|the (?:rest|remainder)) are (?P<c2>{_COLOR})[,.] "
    rf"how many (?:(?P<color>{_COLOR}) (?P=u) are in the (?P=place)|(?P=u) are (?:neither|"
    rf"not) (?P<first>{_COLOR}) (?:nor|or) (?P<second>{_COLOR}))"
)


def _partition(q):
    """Derive the size of a part when a remainder is shared out."""
    if not (m := _PARTITION.fullmatch(q)):
        return None
    first, second = m["c1"].lower(), m["c2"].lower()
    color = (m["color"] or "").lower()
    unit = _unit(m["u"], _int(m["n"]))
    trace = _balances(
        F(_int(m["n"])),
        (_Outflow(_value(m["f"]), "original"), _Outflow(_value(m["g"]), "remaining")),
        1,
    )
    if first == second or not trace:
        value = None
    elif color:
        # Only the first fraction describes a whole-population color count.
        # The second describes non-first items; labels can overlap.
        value = trace[0][0] if color == first else None
    elif {m["first"].lower(), m["second"].lower()} == {first, second}:
        value = trace[1][1]
    else:
        value = None
    return EventClaim("explicit_remaining_partition", unit, value, True)


def event_claim(question):
    """Return the EventClaim of the first grammar that reads the question, or None."""
    if not question.endswith("?"):
        return None
    low = question.lower()
    try:
        if (
            question.count("$") >= 2
            and (" each" in low or " apiece" in low)
            and (claim := _purchase(question))
        ):
            return claim
        if (
            "how many" in low
            and (" as many " in low or " more " in low or " fewer " in low or " less " in low)
            and (claim := _relative(question))
        ):
            return claim
        if "recipe" in low and " cup" in low and (claim := _cups(question[:-1])):
            return claim
        if "remaining" in low and "there are " in low and (claim := _partition(question[:-1])):
            return claim
        if " left" in low or "still have" in low or " unread" in low:
            if "pages" in low and (claim := _reading(question)):
                return claim
            return _stock(question)
    except (ValueError, ZeroDivisionError, KeyError):
        return None
    return None


# Patterns of the purchase grammar (`_purchase`).
_BUYER = rf"{_NAME}|a (?:customer|shopper)"
_PURCHASE = _rx(
    rf"(?P<buyer>{_BUYER}) (?:buys|bought|purchases|purchased|went shopping and bought|"
    rf"went to the store and bought) (?P<lots>.+)"
)
_LOT_CUT = _rx(r",? and |, ")
_PRICE = rf"{_NUMBER}(?:\.[0-9]{{1,2}})?"
_LOT = _rx(rf"(?P<n>{_INT}) (?P<item>{_NOUN}) (?:for|at) \$(?P<price>{_PRICE}) (?:each|apiece)")
_BUYER_REF = rf"{_NAME}|he|she|they|the customer|the shopper"
_COST = _rx(
    rf"(?:How much (?:money )?(?:did|does|will) (?P<actor>{_BUYER_REF}) (?:spend|pay)(?: "
    rf"(?:in total|altogether|total|for everything))?|What (?:is|was) (?:the|(?P<owner>his|"
    rf"her|their)) total cost(?: of (?:the|(?P<other>his|her|their)) purchases?)?)"
)
_TAX = _rx(
    rf"The store (?:also )?charges (?:a )?(?P<rate>{_PRICE})% (?:flat tax rate on the "
    rf"total purchases?|sales tax)"
)
_COUPON = _rx(
    rf"(?P<actor>{_BUYER_REF}) (?P<action>gets|has|uses|used|redeems|redeemed) (?:a "
    rf")?(?P<rate>{_PRICE})% off coupon (?:on|for) (?:the|(?P<owner>his|her|their)) entire "
    rf"purchase"
)


def _purchase(q):
    """Derive the total cost of a purchase with unit prices, tax or coupons."""
    statements = q[:-1].split(". ")
    if not 2 <= len(statements) <= 3:
        return None
    if not (opening := _PURCHASE.fullmatch(statements[0])) or not (
        ask := _COST.fullmatch(statements[-1])
    ):
        return None
    buyer = opening["buyer"].lower()
    if buyer.startswith("a "):
        buyer = "the " + buyer[2:]
    else:
        _name(buyer)
    refs = set()
    _actor(ask["actor"], buyer, refs)
    for key in ("owner", "other"):
        _actor(ask[key], buyer, refs)
    terms = _LOT_CUT.split(opening["lots"])
    if not 2 <= len(terms) <= 3:
        return None
    value = F(0)
    for term in terms:
        if not (each := _LOT.fullmatch(term)):
            return None
        n = _int(each["n"])
        _unit(each["item"], n)
        value += n * _value(each["price"])
    family = "direct_shopping_total"
    if len(statements) == 3:
        if m := _TAX.fullmatch(statements[1]):
            family = "explicit_shopping_tax"
            value *= 1 + _value(m["rate"]) / 100
        elif m := _COUPON.fullmatch(statements[1]):
            family = "explicit_shopping_coupon"
            if m["action"].lower() in ("gets", "has"):
                return EventClaim(family, "USD", None)
            _actor(m["actor"], buyer, refs)
            _actor(m["owner"], buyer, refs)
            value *= 1 - _value(m["rate"]) / 100
        else:
            return None
    return EventClaim(
        family,
        "USD",
        value if len(refs) <= 1 and value >= 0 and (value * 100).denominator == 1 else None,
    )
