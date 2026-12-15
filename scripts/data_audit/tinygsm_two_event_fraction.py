"""Prompt-only balance after two ordered, individually grounded stock debits."""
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
from .tinygsm_ordered_events import _INT, _NUMBER, EventClaim, _int, _value
from .tinygsm_stock_closure import _ASK, _BOX, _FRACTION, _PRONOUNS, _fraction


def _rx(text):
    return re.compile(text, re.IGNORECASE | re.ASCII)


_CASH = rf'\$(?P<cash>{_NUMBER}(?:\.[0-9]{{1,2}})?)|(?P<dollars>{_NUMBER}(?:\.[0-9]{{1,2}})?) dollars?'
_START = _rx(rf'(?:if )?(?P<actor>{_ACTOR}) (?:has|had|starts? with|started with) (?:(?:a (?:{_BOX}) of )?(?P<n>{_INT}) (?P<item>{_ITEM})(?: in (?P<stock_pos>a|the|his|her|their) (?:{_BOX}))?|(?:{_CASH})(?: in (?P<cash_pos>his|her|their|a|the) (?:wallet|pocket|purse))?)')
_ASK_EDGE = _rx(r'\bhow (?:much|many)\b')
_ASK_MONEY = _rx(r'how much money (?:does|did|will) (?P<actor>' + _REF + r') (?:have (?:left|remaining)|still have)(?: now)?(?:,? in dollars)?')
_ASK_COUNT = _rx(rf'how many (?P<item>{_ITEM}) (?:does|did) (?P<actor>{_REF}) have now')
_INITIAL_CUT = _rx(r'[.;] |,? (?:and|but) |, (?=(?:he|she|they|you|we) )')
_NEXT_CUT = _rx(r'(?:[.;] |,? )(?:(?:and )?then\b|after that\b|afterward(?:s)?\b|later\b)(?:,)? |[.;] (?=(?:he|she|they|you|we|[A-Z][a-z]{1,20}) (?:then|later) )')
_VERBS = {
    'give': 'gives?(?: away)?|gave(?: away)?', 'donate': 'donates?|donated',
    'sell': 'sells?|sold', 'eat': 'eats?|ate', 'lose': 'loses?|lost', 'spend': 'spends?|spent',
    'take': 'takes? out|took out|removes?|removed',
}
_VERB = '|'.join(f'(?P<{kind}>{regex})' for kind, regex in _VERBS.items())
_NAME = r'(?-i:[A-Z][a-z]{1,20})'
_KIN = r'(?:younger |older |little |best )?(?:friends?|brother|sister|mother|father|mom|dad|parents|siblings|cousins?|neighbors?|neighbours?|classmates|teacher)'
_DEST = rf'(?P<name>{_NAME})|(?:(?P<recipient_pos>his|her|their|your) |a |the )?(?P<kin>{_KIN})|(?:a |the |local )?charity|(?:the )?library'
_PURCHASE = r'breakfast|lunch|dinner|food|clothes|clothing|shoes|a (?:book|bike|bicycle|toy|shirt|dress|skirt|computer|laptop|watch|new (?:phone|tablet|computer|laptop|watch|book|bike|bicycle|toy|guitar|dress|skirt|shirt)|vacation|movie|movie ticket|gift|necklace|game|video game|phone case|concert ticket|phone|tablet)|books|groceries|clothes|school supplies|clothing|movies|electronics|rent|bills|candy|video games|concert tickets|gifts|art supplies|movie tickets'
_STOCK_NOUN = rf'{_ITEM}|money|dollars'
_POS = r'the|his|her|their|your'
_ORIGINAL = rf'(?:{_POS}) (?:original|initial) (?:supply of )?(?P<original_unit>{_STOCK_NOUN})|what (?P<original_who>he|she|they|you|we) (?:had|started with) (?:initially|at (?:the beginning|first))'
_REMAIN = rf'(?:{_POS}) remaining(?: (?P<remaining_unit>{_STOCK_NOUN}))?|the rest(?: of (?P<rest_owner>{_POS}) (?P<rest_unit>{_STOCK_NOUN}))?|the remainder|what (?:was|is) (?:left|remaining)|what (?P<left_who>he|she|they|you|we) (?:had|has|have) left'
_FIRST_BASIS = rf'(?P<first_basis>them|it|(?:the|those|his|her|their|your) (?P<first_unit>{_STOCK_NOUN}))'
_MOVEMENT = _rx(rf'(?:(?P<actor>{_REF}) )?(?:then |later )?(?:{_VERB}) (?:(?:another )?(?P<f>{_FRACTION})(?:(?: of )?(?P<remainder>{_REMAIN})| of (?P<original>{_ORIGINAL})| (?:of )?{_FIRST_BASIS})|(?:{_CASH})|(?P<n>{_INT}) (?:(?P<item>{_ITEM})|of them))(?: to (?P<destination>{_DEST})|(?P<payment> on (?:{_PURCHASE})))?')


def _parts(facts):
    for delimiter in _INITIAL_CUT.finditer(facts):
        start = _START.fullmatch(facts[:delimiter.start()])
        if start is None:
            continue
        tail = facts[delimiter.end():]
        for step in _NEXT_CUT.finditer(tail):
            first, second = _MOVEMENT.fullmatch(tail[:step.start()]), _MOVEMENT.fullmatch(tail[step.end():])
            if first and second and second['f'] and (second['remainder'] or second['original']):
                # A bare verb inherits the controlling subject across verbal
                # coordination, not over a sentence or after a comma alone.
                if (not first['actor'] and not delimiter[0].lower().endswith(('and ', 'but '))
                        or not second['actor'] and step[0].startswith(('.', ';'))):
                    continue
                return start, first, second
    return None


def _competing_person(pronoun, event):
    low = pronoun.lower()
    if low not in ('he', 'she', 'they'):
        return False
    if event['name']:
        return True
    if not event['kin']:
        return False
    kin = event['kin'].lower().split()[-1]
    female = {'mother', 'mom', 'sister'}
    male = {'father', 'dad', 'brother'}
    return not (low == 'he' and kin in female or low == 'she' and kin in male)


def _amount(event, unit, balance, initial, actor, pronouns, prior):
    kind = next(k for k in _VERBS if event[k])
    if (unit == 'USD' and kind in ('eat', 'sell', 'take') or kind == 'spend' and unit != 'USD'
            or kind == 'eat' and unit not in _EDIBLE or kind != 'spend' and event['payment']
            or event['destination'] and kind not in ('give', 'donate', 'sell')):
        raise ValueError('unbound or wrong movement')
    if event['name'] and _person(event['name']) == actor:
        raise ValueError('self transfer')
    if event['recipient_pos']:
        who = _PRONOUNS[event['recipient_pos'].lower()]
        _owner(who, actor, pronouns, prior is not None and prior['name'] is not None and _competing_person(who, prior))
    if event['f']:
        if event['first_basis'] and (prior is not None or event['first_basis'].lower() == 'it' and unit != 'USD'):
            raise ValueError('no established share basis')
        for slot in ('original_unit', 'remaining_unit', 'rest_unit', 'first_unit'):
            if text := event[slot]:
                seen = 'USD' if text.lower() in ('money', 'dollars') else _count_unit(text)
                if seen != unit:
                    raise ValueError('different share unit')
        for slot in ('original_who', 'left_who'):
            if who := event[slot]:
                _owner(who, actor, pronouns, prior is not None and _competing_person(who, prior))
        for slot in ('original', 'remainder', 'first_basis'):
            if text := event[slot]:
                word = text.lower().partition(' ')[0]
                if word in _PRONOUNS:
                    who = _PRONOUNS[word]
                    _owner(who, actor, pronouns, prior is not None and _competing_person(who, prior))
        if (possessor := event['rest_owner']) and possessor.lower() in _PRONOUNS:
            who = _PRONOUNS[possessor.lower()]
            _owner(who, actor, pronouns, prior is not None and _competing_person(who, prior))
        return _fraction(event['f']) * (balance if event['remainder'] else initial)
    if dollars := event['cash'] or event['dollars']:
        if unit != 'USD':
            raise ValueError('different currency or stock')
        return _value(dollars)
    n = F(_int(event['n']))
    if unit == 'USD' or event['item'] and _count_unit(event['item'], n) != unit:
        raise ValueError('different stock units')
    return n


def two_event_fraction_claim(question: str) -> EventClaim | None:
    """Resolve only a same-stock second debit with an explicit share basis."""
    if len(question) > 460 or not question.isascii() or question.count('?') != 1:
        return None
    q = ' '.join(question.split()).removeprefix('Student: ')
    if not q.endswith('?') or not (edge := _ASK_EDGE.search(q)):
        return None
    raw, asked = q[:edge.start()], q[edge.start():-1]
    if not raw.endswith(('. ', '; ', ', ')) or not (ask := _ASK_MONEY.fullmatch(asked) or _ASK_COUNT.fullmatch(asked) or _ASK.fullmatch(asked)):
        return None
    if 'unsold' in asked.lower() or not _NEXT_CUT.search(raw):
        return None
    if not (parts := _parts(raw[:-2])):
        return None
    start, first, second = parts
    try:
        owner, pronouns = _person(start['actor']), set()
        if (possessor := start['cash_pos'] or start['stock_pos']) and possessor.lower() in _PRONOUNS:
            _owner(_PRONOUNS[possessor.lower()], owner, pronouns)
        if cash := start['cash'] or start['dollars']:
            unit, initial, res = 'USD', _value(cash), 100
        else:
            initial = F(_int(start['n']))
            unit, res = _count_unit(start['item'], initial), 1
        item = ask.groupdict().get('item')
        if unit != (_count_unit(item) if item else 'USD'):
            return None
        balance = initial
        for i, event in enumerate((first, second)):
            if event['actor']:
                _owner(event['actor'], owner, pronouns, i == 1 and _competing_person(event['actor'], first))
            amount = _amount(event, unit, balance, initial, owner, pronouns, first if i else None)
            if amount > balance or (amount * res).denominator != 1:
                return None
            balance -= amount
        if ask['actor']:
            who = ask['actor']
            _owner(who, owner, pronouns, any(_competing_person(who, e) for e in (first, second)))
        return EventClaim('explicit_second_event_basis', unit, balance, res == 1)
    except (ValueError, KeyError, ZeroDivisionError):
        return None
