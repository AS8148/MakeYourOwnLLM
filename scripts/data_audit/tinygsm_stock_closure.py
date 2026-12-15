"""Single stock changes and exact shares of a named stock."""

import re
from fractions import Fraction as F

from .tinygsm_fraction_residual import (
    _ACTOR,
    _EDIBLE,
    _ITEM,
    _REF,
    _count_unit,
    _owner,
    _person,
)
from .tinygsm_ordered_events import _FRAC, _INT, _NUMBER, EventClaim, _int, _value


def _rx(text):
    return re.compile(text, re.IGNORECASE | re.ASCII)


_FRACTION = rf'{_FRAC}|{_NUMBER}(?:\.[0-9]{{1,4}})?(?:%| percent)'
_BOUNDARY = _rx(r'\bhow (?:many|much)\b')
# These are holdings, not past production or purchase totals; a stock balance
# cannot debit an event against an initial count that was never established.
_BOX = r'bag|box|jar|basket|bin|bucket|tray|purse|bowl|drawer|container'
_START = _rx(rf'(?:if )?(?P<actor>{_ACTOR}) (?:has|had|starts? with|started with) (?:(?:a (?:{_BOX}) of )?(?P<n>{_INT}) (?P<item>{_ITEM})(?: in (?:a|the) (?:{_BOX}))?|\$(?P<cash>{_NUMBER}(?:\.[0-9]{{1,2}})?))')
_ASK = _rx(rf'how (?:many (?P<item>{_ITEM})|much money) (?:(?:does|did|will) (?P<actor>{_REF}) (?:have (?:left(?: over)?|remaining)|still have)(?: now)?|(?:are|were|is|was) (?P<left>left(?: over| unsold)?|remaining)|remain(?: unsold)?)')
_ACTS = {
    'give': r'gave(?: away)?|gives?(?: away)?|decides? to give(?: away)?',
    'lose': r'lost|loses?', 'sell': r'sold|sells?', 'donate': r'donated|donates?',
    'eat': r'ate|eats?', 'spend': r'spent|spends?', 'buy': r'bought|buys?',
    'receive': r'received|receives?', 'find': r'found|finds?', 'get': r'got|gets?',
}
_VERB = '|'.join(f'(?P<{kind}>{grammar})' for kind, grammar in _ACTS.items())
_BASIS = rf'them|it|(?:(?:the|his|her|their) (?:original )?(?P<sub>{_ITEM}|money|dollars))'
_NAMES = r'(?-i:[A-Z][a-z]{1,20})'
_DEST = rf'{_NAMES}|(?:(?P<pos>his|her|their|your) |a |the )?(?P<kin>friends?|sister|brother|mother|father|parents?|neighbors?)|charity'
_PURCHASE = r'food|games|books|a book|a game|a toy|groceries|a gift|gifts|clothes|a shirt|rent|tickets|a ticket|a bike|a bicycle|school supplies|a pizza|dinner|lunch'
_MOVEMENT = _rx(rf'(?:if )?(?:then )?(?:(?P<actor>{_REF}) )?(?:then )?(?:{_VERB}) (?:(?P<share>{_FRACTION})(?: of (?P<basis>{_BASIS}))?|\$(?P<cash>{_NUMBER}(?:\.[0-9]{{1,2}})?)|(?P<n>{_INT})(?P<more> more)? (?:(?P<item>{_ITEM})|of them))(?:(?: to (?P<recipient>{_DEST}))| on (?P<purpose>{_PURCHASE}))?')
_DISTRIBUTE = _rx(rf'(?:if )?(?P<actor>{_REF}) (?P<verb>gave|gives) (?P<n>{_INT}) (?P<item>{_ITEM}) to each of (?P<owner>his|her|their|your) (?P<k>{_INT}) (?P<kind>friends|siblings|children|neighbors)')
_JOINT = _rx(rf'([.;] |,? and |, (?=(?:if )?(?:{_REF}|then) ))')
_PIZZA = _rx(rf'(?:if )?a pizza (?:has|is (?:cut|divided) into|was (?:cut|divided) into) (?P<n>{_INT}) (?:equal )?slices')
_SLICE = _rx(rf'(?:if )?(?:{_NAMES}|you) (?P<move>eats?|ate|takes?|took) (?:(?P<n>{_INT}) slices?(?: of (?:the )?pizza)?|(?P<f>{_FRACTION}) of the slices)')
_GROUP_SLICE = _rx(rf'(?:if )?(?P<k>{_INT}) (?:people|friends) (?:(?:each (?P<a>eat|ate|take|took) (?P<n>{_INT}) slices?)|(?:(?P<b>eat|ate|take|took) (?P<m>{_INT}) slices? each))(?: of (?:the )?pizza)?')
_ASK_SLICES = _rx(r'how many (?:pizza )?slices (?:are|were) (?:left(?: over| (?P<uneaten>uneaten))?|remaining)')
_CONTAINER = tuple(map(_rx, (
    rf'(?:if )?(?:a|the) (?P<box>{_BOX}) (?:contains|holds|has) (?P<n>{_INT}) (?P<item>{_ITEM})',
    rf'(?:if )?there are (?P<n>{_INT}) (?P<item>{_ITEM}) in (?:a|the) (?P<box>{_BOX})',
    rf'(?:if )?in (?:a|the) (?P<box>{_BOX}), there are (?P<n>{_INT}) (?P<item>{_ITEM})',
)))
_COLOR = r'red|blue|green|yellow|black|white|brown|orange|pink|purple'
_CLASS = _rx(rf'(?:if )?(?P<f>{_FRACTION})(?: of (?P<basis>them|the {_ITEM}))? are (?P<c>{_COLOR})')
_COLOR_ASK = _rx(rf'how many (?:(?P<pos>{_COLOR}) (?P<out>{_ITEM}) (?:are there|are)|(?P<item>{_ITEM}) (?:are (?P<neg>not |non-)?(?P<c>{_COLOR}))(?: there)?)(?: in the (?P<box>{_BOX}))?')
_INITIAL_CONDITION = _rx(rf'[.;] |,? and (?=(?:if )?(?:{_FRACTION})\b)|, (?=(?:if )?{_FRACTION})')
_PRONOUNS = {'his': 'he', 'her': 'she', 'their': 'they', 'your': 'you'}
_STORE = r'grocery store|store|shop|bakery|market|supermarket|restaurant'
_SALE_INITIAL = _rx(rf'(?:if )?(?:a|the) (?P<site>{_STORE}) has (?P<n>{_INT}) (?P<u>{_ITEM}) for sale')
_SALE = _rx(rf'(?:if )?(?:(?P<frac>{_FRACTION}) (?:(?:of (?P<basis>them|the (?P<u>{_ITEM}))) )?|(?P<n>{_INT}) (?P<v>{_ITEM}) )(?:(?P<tense>are|were) sold)')
_SALE_ASK = _rx(rf'how many (?P<u>{_ITEM}) (?:are|were) (?:left(?: unsold)?|unsold|not sold)(?: in the (?P<site>{_STORE}))?')


def _fraction(text):
    low = text.lower()
    value = (_value(low[:-1]) / 100 if low.endswith('%') else _value(low[:-8]) / 100
             if low.endswith(' percent') else _value(low))
    if not 0 <= value <= 1:
        raise ValueError('not a fraction of a stock')
    return value


def _stocks(parts, ask, *, coordinated):
    if len(parts) != 2 or not (start := _START.fullmatch(parts[0])) or not (request := _ASK.fullmatch(ask)):
        return None
    move = _MOVEMENT.fullmatch(parts[1])
    repeated = None if move else _DISTRIBUTE.fullmatch(parts[1])
    if not (move or repeated):
        return None
    if start['cash']:
        unit, initial, res = 'USD', _value(start['cash']), 100
    else:
        initial = F(_int(start['n']))
        unit, res = _count_unit(start['item'], initial), 1
    if unit != (_count_unit(request['item']) if request['item'] else 'USD'):
        return None
    actor, refs = _person(start['actor']), set()
    action = 'give' if repeated else next(k for k in _ACTS if move[k])
    term = move or repeated
    if term['actor']:
        _owner(term['actor'], actor, refs)
    elif not coordinated or parts[1].lower().startswith('if '):
        return None
    if action == 'spend' and unit != 'USD' or unit == 'USD' and action in ('eat', 'sell', 'buy'):
        return None
    if action == 'eat' and unit not in _EDIBLE:
        return None
    if 'unsold' in ask.lower() and action != 'sell':
        return None
    introduced = False
    if repeated:
        if unit == 'USD' or _count_unit(repeated['item'], _int(repeated['n'])) != unit:
            return None
        _owner(_PRONOUNS[repeated['owner'].lower()], actor, refs)
        amount = F(_int(repeated['n']) * _int(repeated['k']))
        introduced = True
    else:
        recipient = move['recipient']
        if move['purpose'] and action != 'spend':
            return None
        if move['more'] and action not in ('buy', 'receive', 'find', 'get'):
            return None
        if recipient:
            if action not in ('give', 'donate') or _person(recipient) == actor:
                return None
            if move['pos']:
                _owner(_PRONOUNS[move['pos'].lower()], actor, refs)
            introduced = recipient.lower() != 'charity'
            # Explicitly gendered kinship may exclude the owner's question pronoun.
            if request['actor'] and move['kin'] and request['actor'].lower() != 'they':
                gender = {'sister': 'she', 'mother': 'she', 'brother': 'he', 'father': 'he'}.get(move['kin'].lower())
                if gender and request['actor'].lower() in ('he', 'she') and request['actor'].lower() != gender:
                    introduced = False
        if move['share']:
            if action in ('buy', 'receive', 'find', 'get'):
                return None
            basis = (move['basis'] or '').lower()
            if not basis:
                return None
            if basis == 'it' and unit != 'USD':
                return None
            first = basis.partition(' ')[0]
            if first in _PRONOUNS:
                _owner(_PRONOUNS[first], actor, refs)
            if move['sub'] and (('USD' if move['sub'].lower() in ('money', 'dollars') else _count_unit(move['sub'])) != unit):
                return None
            amount = _fraction(move['share']) * initial
        elif move['cash']:
            if unit != 'USD':
                return None
            amount = _value(move['cash'])
        else:
            amount = F(_int(move['n']))
            if unit == 'USD' or move['item'] and _count_unit(move['item'], amount) != unit:
                return None
    if request['actor']:
        _owner(request['actor'], actor, refs, introduced)
    inflow = action in ('buy', 'receive', 'find', 'get')
    if (amount * res).denominator != 1 or not inflow and amount > initial:
        return None
    expected = initial + amount if inflow else initial - amount
    return EventClaim('single_inventory_event', unit, expected, res == 1)


def _pizza(parts, ask):
    if len(parts) != 2 or not (request := _ASK_SLICES.fullmatch(ask)) or not (start := _PIZZA.fullmatch(parts[0])):
        return None
    stock = F(_int(start['n']))
    if m := _SLICE.fullmatch(parts[1]):
        amount = _fraction(m['f']) * stock if m['f'] else F(_int(m['n']))
        move = m['move']
    elif m := _GROUP_SLICE.fullmatch(parts[1]):
        amount = F(_int(m['k']) * _int(m['n'] or m['m']))
        move = m['a'] or m['b']
    else:
        return None
    if request['uneaten'] and move.lower() not in ('eat', 'eats', 'ate'):
        return None
    if amount > stock or amount.denominator != 1:
        return None
    return EventClaim('single_portion_event', 'slice', stock - amount, True)


def _color(parts, ask):
    if len(parts) != 2 or not (request := _COLOR_ASK.fullmatch(ask)):
        return None
    opening = next((m for pattern in _CONTAINER if (m := pattern.fullmatch(parts[0]))), None)
    fact = _CLASS.fullmatch(parts[1])
    if opening is None or fact is None:
        return None
    n = F(_int(opening['n']))
    unit = _count_unit(opening['item'], n)
    if request['box'] and request['box'].lower() != opening['box'].lower():
        return None
    if _count_unit(request['out'] or request['item']) != unit or (request['pos'] or request['c']).lower() != fact['c'].lower():
        return None
    if (basis := fact['basis']) and basis.lower() != 'them' and _count_unit(basis[4:]) != unit:
        return None
    colored = n * _fraction(fact['f'])
    if colored.denominator != 1:
        return None
    return EventClaim('explicit_single_color_share', unit, n - colored if request['neg'] else colored, True)


def _sale(parts, ask):
    if len(parts) != 2 or not (request := _SALE_ASK.fullmatch(ask)):
        return None
    start, move = _SALE_INITIAL.fullmatch(parts[0]), _SALE.fullmatch(parts[1])
    if not start or not move:
        return None
    n = _int(start['n'])
    unit = _count_unit(start['u'], n)
    if _count_unit(request['u']) != unit or request['site'] and request['site'].lower() != start['site'].lower():
        return None
    if move['frac']:
        if move['u'] and _count_unit(move['u']) != unit:
            return None
        sold = n * _fraction(move['frac'])
    else:
        sold = F(_int(move['n']))
        if _count_unit(move['v'], sold) != unit:
            return None
    if sold > n or sold.denominator != 1:
        return None
    return EventClaim('single_scoped_sale', unit, n - sold, True)


def stock_closure_claim(question: str) -> EventClaim | None:
    """Derive the conserved stock, with exactly one known event or share."""
    if len(question) > 370 or not question.isascii() or question.count('?') != 1:
        return None
    q = ' '.join(question.split()).removeprefix('Student: ')
    if not q.endswith('?') or not (boundary := _BOUNDARY.search(q)):
        return None
    raw = q[:boundary.start()]
    if not raw.endswith(('. ', ', ', '; ')):
        return None
    facts, ask = raw[:-2], q[boundary.start():-1]
    try:
        parts = _INITIAL_CONDITION.split(facts)
        if claim := _color(parts, ask) or _sale(parts, ask):
            return claim
        split = _JOINT.split(facts)
        if len(split) != 3:
            return None
        parts = split[::2]
        return _pizza(parts, ask) or _stocks(parts, ask, coordinated=split[1].lower().endswith('and '))
    except (KeyError, ValueError, ZeroDivisionError):
        return None
