"""Explicit action comparands and matched, disjoint reporting periods."""

import re
from fractions import Fraction as F

from . import tinygsm_relative_residual as _legacy
from .tinygsm_ordered_events import _FRAC, _INT, _NUMBER, EventClaim, _int, _value
from .tinygsm_relative_residual import (
    _ACT,
    _STOCK,
    _UNITS,
    _WORDS,
    _Counts,
    _name,
    _scale,
)


def _rx(text):
    return re.compile(text, re.IGNORECASE | re.ASCII)


def _one_of(words):
    return '(?:' + '|'.join(sorted(map(re.escape, words), key=lambda x: (-len(x), x))) + ')'


_EXTRA = {
    'boxes': 'box', 'bags': 'bag', 'packs': 'pack', 'packages': 'package', 'dozens': 'dozen',
    'dvds': 'dvd', 'cds': 'cd', 'birdhouses': 'birdhouse', 'origami cranes': 'origami crane',
    'paper airplanes': 'paper airplane', 'painted rocks': 'painted rock', 'slices of pizza': 'slice of pizza',
    'sandcastles': 'sandcastle', 'towers': 'tower', 'pictures': 'picture', 'paintings': 'painting',
    'questions': 'question', 'jars': 'jar', 'boxes of strawberries': 'box of strawberries',
    'postcards': 'postcard', 'photos': 'photo', 'photographs': 'photograph', 'baskets': 'basket',
    'rounds': 'round', 'games': 'game', 'gloves': 'glove', 'shirts': 'shirt', 'seats': 'seat',
    'words': 'word', 'emails': 'email', 'votes': 'vote', 'vegetables': 'vegetable', 'pies': 'pie',
    'fish': 'fish', 'sandwiches': 'sandwich', 'rods': 'rod', 'headphones': 'headphone', 'bricks': 'brick',
    'circles': 'circle', 'basketballs': 'basketball', 'comic books': 'comic book',
    'soccer games': 'soccer game', 'basketball games': 'basketball game',
}
_PLURALS = {**_WORDS, **_EXTRA}
_NOUNS = {**_UNITS, **_EXTRA, **{v: v for v in _EXTRA.values()}}
_UNIT = _one_of(_NOUNS)
_PLURAL = _one_of(_PLURALS)
_PERSON = r'(?-i:[A-Z][a-z]{1,20})'
_ORG = r'bakery|bookstore|shop|store|factory|restaurant|florist|car dealership|team|company'
_ACTOR = rf'{_PERSON}|(?:a|the) (?:{_ORG})'
_REF = rf'{_ACTOR}|he|she|they|it'
_EXTRA_ACTIONS = {'won': 'win', 'folded': 'fold', 'answered': 'answer', 'took': 'take', 'painted': 'paint', 'packed': 'pack',
                      'brought': 'bring', 'harvested': 'harvest', 'cooked': 'cook', 'assembled': 'assemble', 'drew': 'draw',
                      'delivered': 'deliver', 'mailed': 'mail', 'photographed': 'photograph', 'solved': 'solve', 'played': 'play'}
_ACTIONS = {**{key: (v[0], v[2]) for key, v in _ACT.items()},
            **{key: (base, 'did') for key, base in _EXTRA_ACTIONS.items()}}
_ACTION = _one_of(_ACTIONS)
_BASE = _one_of(base for base, _ in _ACTIONS.values())
_FACT = _rx(rf'(?P<a>{_ACTOR}) (?P<v>{_ACTION}) (?P<n>{_INT}) (?P<u>{_UNIT})')
_WORD_NUM = 'one|two|three|four|five|six|seven|eight|nine|ten'
_ORD_SHARE = {'fourth': 4, 'fifth': 5, 'sixth': 6, 'seventh': 7, 'eighth': 8, 'ninth': 9, 'tenth': 10}
_WORD_DEN = {'half': 2, 'third': 3, 'quarter': 4, **_ORD_SHARE}
_WORD_DEN_PLURAL = {f'{k}s': v for k, v in _WORD_DEN.items() if k != 'half'} | {'halves': 2}
_WORD_RATIO = _rx(rf'(?P<n>{_WORD_NUM}) (?P<d>{_one_of(_WORD_DEN.keys() | _WORD_DEN_PLURAL.keys())})')
_SPELLED_RATIO = rf'(?:{_WORD_NUM})[- ]{_one_of(_WORD_DEN.keys() | _WORD_DEN_PLURAL.keys())}'
_FACTOR = rf'(?:twice|thrice|double|triple|quadruple|{_FRAC}|{_SPELLED_RATIO}|{_INT} times|{_NUMBER}\.[0-9]{{1,4}} times)'
_SCALE_VERBS = {'double': 2, 'triple': 3, 'quadruple': 4, 'twice': 2, 'thrice': 3}
_AFFINE = rf'(?:(?P<oz>{_INT})(?: (?P<ou>{_UNIT}))? (?P<sg>more|fewer|less) than )?'
_AMT = rf'(?:(?:the (?:same )?(?:number|count) of )|(?:the ))?(?P<u>{_PLURAL})'
_ECHO = rf'(?P<echo>did|does|{_ACTION})'
_APPOSITIVE = r'(?P<descriptor>(?:his|her|their) (?:friend|sister|brother|neighbor|neighbour|mother|father|mom|dad))(?:, | )'
_NAME_COMPARE = tuple(map(_rx, (
    rf'(?P<a>{_PERSON}) (?P<v>{_ACTION}) {_AFFINE}(?P<f>{_FACTOR}) {_AMT} (?:that |which )?(?P<b>{_PERSON}) {_ECHO}',
    rf'(?P<a>{_PERSON}) (?P<v>{_ACTION}) {_AFFINE}(?P<f>{_FACTOR}) (?:the (?:number|count) of |the )(?P<u>{_PLURAL}) (?:as |that )?(?P<b>{_PERSON}) {_ECHO}',
    rf'(?P<a>{_PERSON}) (?P<v>{_ACTION}) {_AFFINE}(?P<f>{_FACTOR}) as many (?P<u>{_PLURAL}) as {_APPOSITIVE}(?P<b>{_PERSON})(?: {_ECHO})?(?:, (?P<post_sign>plus|minus) (?P<post_delta>{_INT}) (?P<post_unit>{_UNIT}))?',
    rf'(?P<a>{_PERSON}) (?P<v>{_ACTION}) {_AFFINE}(?P<f>{_FACTOR}) as many (?P<u>{_PLURAL}) as (?P<b>{_PERSON})(?: {_ECHO})?',
)))
_NAMED_ASK = _rx(rf"how many(?: (?P<u>{_PLURAL}))? (?P<aux>did|does|do) (?P<a>{_PERSON})(?: and (?P<b>{_PERSON}))? (?P<v>{_BASE})(?P<both> together| altogether| in total| combined)?(?:,? counting each person's (?P<separate_unit>{_PLURAL}) separately)?")
_ASK_DELTA = _rx(rf'how many (?P<sign>more|fewer) (?P<u>{_PLURAL}) (?P<aux>did|does) (?P<a>{_PERSON}) (?P<v>{_BASE})(?: than (?P<b>{_PERSON})(?: {_ECHO})?)?')
_ASK = _rx(r'\bhow many\b')
_DATE_CALENDARS = (
    ('monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday'),
    ('january', 'february', 'march', 'april', 'may', 'june', 'july', 'august', 'september', 'october', 'november', 'december'),
    ('yesterday', 'today', 'tomorrow'), ('last week', 'this week', 'next week'),
    ('last month', 'this month', 'next month'), ('last year', 'this year', 'next year'),
)
_ORDINALS = ('first', 'second', 'third', 'fourth', 'fifth', 'sixth', 'seventh')
_ORDS = _one_of(_ORDINALS)
_DATE = _one_of(day for calendar in _DATE_CALENDARS for day in calendar)
_DAY_WORDS = ('one', 'two', 'three', 'four', 'five', 'six', 'seven')
_PERIOD = rf'(?:(?:on|in|during) )?(?:{_DATE}|the {_ORDS} (?:day|week|month|year)|(?:day|week|month|year) (?:{"|".join(_DAY_WORDS)}|[1-7]))'
_PRIOR = rf'{_PERIOD}|the (?:day|week|month|year) before|the previous (?:day|week|month|year)'
_PARALLEL = _rx(rf'(?:(?P<first>{_PERIOD}),? )?(?P<a>{_REF}) (?P<v>{_ACTION}) (?P<body>.+)')
_P_FACT = _rx(rf'(?P<n>{_INT}) (?P<u>{_UNIT})(?: (?P<period>{_PERIOD}))?')
_P_OFFSET = _rx(rf'(?P<d>{_INT})(?: (?P<pre>{_UNIT}))? (?P<sg>more|fewer|less)(?: (?P<post>{_UNIT}))?(?: (?P<period>{_PERIOD}))? than (?:(?P<ref>{_REF}) {_ECHO} )?(?P<prior>{_PRIOR})')
_P_FACTOR = _rx(rf'(?:(?P<f>{_FACTOR}) (?:as many (?P<u>{_PLURAL})|(?:the )?(?:number|count) of (?P<of>{_PLURAL}))|(?P<pct>{_NUMBER}(?:\.[0-9]{{1,4}})?%|{_FRAC}) (?P<sg>more|fewer|less)(?: (?P<pct_u>{_PLURAL}))?)(?: (?P<period>{_PERIOD}))? (?P<join>as|that|than)(?: (?P<ref>{_REF}) {_ECHO})? (?P<prior>{_PRIOR})')
_P_AMOUNT = _rx(rf'(?:(?P<f>{_FACTOR}) (?:that (?:amount|many)|as many)|(?P<same>the same number))(?: (?P<period>{_PERIOD}))?')
_P_SPECIFIED_AMOUNT = _rx(rf'(?P<f>{_FACTOR}) the (?:amount|number) (?P<ref>{_REF}) {_ECHO}(?: (?P<prior>{_PERIOD}))')
_P_TOTAL = _rx(rf'(?:in total |altogether |combined )?(?:over|in|during|on|across) (?:these |the |those )?(?P<n>{_INT}|both) (?P<unit>days|weeks|months|years)(?: (?:in total|altogether|combined))?')
_P_SINGLE = _rx(rf'how many (?P<u>{_PLURAL}) (?P<aux>did|does) (?P<a>{_REF}) (?P<v>{_BASE}) (?P<period>.+)')
_P_PAIR = _rx(rf'(?P<a>{_PERIOD}) and (?P<b>{_PERIOD})(?: combined| altogether| in total)?')
_P_CUT = _rx(rf'[.;] |,? (?:and|while|but) (?=(?:if )?(?:{_PERIOD},? |{_REF} {_ACTION} ))|, (?=(?:if |{_PERIOD},? ))')
_PERIOD_CUT = _rx(rf'({_P_CUT.pattern}|,? and (?=(?:{_INT}|{_FACTOR}) ))')
_IF = _rx(r'^if ')


def _factor(text):
    low = text.lower().replace('-', ' ')
    if low in _SCALE_VERBS:
        return F(_SCALE_VERBS[low])
    if number := _WORD_RATIO.fullmatch(low):
        n, den = _int(number['n']), number['d']
        if (n == 1) != (den in _WORD_DEN):
            raise ValueError('fraction word disagrees with numerator')
        return F(n, (_WORD_DEN if n == 1 else _WORD_DEN_PLURAL)[den])
    try:
        return _scale(low)
    except (KeyError, ValueError):
        return _value(low.removesuffix(' times'))


def _unit(text, n=None):
    noun = text.lower()
    unit = _NOUNS[noun]
    if n is not None and noun != 'fish' and (noun == unit) != (n == 1):
        raise ValueError('number/noun mismatch')
    return unit


def _echo(spoken, echo):
    return not echo or echo.lower() in (spoken, _ACTIONS[spoken][1])


def _same_action(spoken, ask, group=False):
    base, aux = _ACTIONS[spoken]
    return ask['v'].lower() == base and ask['aux'].lower() == ('do' if group and aux == 'does' else aux)


def _named(parts, ask_text):
    ask = _NAMED_ASK.fullmatch(ask_text) or _ASK_DELTA.fullmatch(ask_text)
    if not ask or not 2 <= len(parts) <= 5:
        return None
    details = ask.groupdict()
    joint = ask.re is _NAMED_ASK and details['b'] is not None
    if ask.re is _NAMED_ASK and (joint != bool(details['both']) or joint != bool(details['separate_unit'])):
        return None
    unit = _unit(ask['u']) if ask['u'] else None
    if joint and (unit is None or _unit(details['separate_unit']) != unit):
        return None
    entries = _Counts()
    relation = appositive = False
    spoken = None
    for part in parts:
        if m := _FACT.fullmatch(part):
            n = _int(m['n'])
            seen = _unit(m['u'], n)
            entries.fact(_name(m['a']).lower(), F(n))
        elif m := next((m for rx in _NAME_COMPARE if (m := rx.fullmatch(part))), None):
            relation = True
            fields = m.groupdict()
            appositive |= bool(fields.get('descriptor'))
            seen, scale = _unit(m['u']), _factor(m['f'])
            if not _echo(m['v'].lower(), m['echo']):
                return None
            delta = _int(m['oz']) if m['oz'] else 0
            if m['ou'] and _unit(m['ou'], delta) != seen:
                return None
            if m['sg'] and m['sg'].lower() != 'more':
                delta = -delta
            if post := fields.get('post_delta'):
                n = _int(post)
                if m['oz'] or _unit(fields['post_unit'], n) != seen:
                    return None
                delta = n if fields['post_sign'].lower() == 'plus' else -n
            entries.link(_name(m['a']).lower(), _name(m['b']).lower(), scale, delta)
        else:
            return None
        action = m['v'].lower()
        if unit and unit != seen or spoken and spoken != action:
            return None
        unit, spoken = seen, action
    if not relation or spoken in _STOCK and not appositive or not _same_action(spoken, ask, joint):
        return None
    if not (answers := entries.solve()):
        return None
    target = _name(ask['a']).lower()
    value = answers[target]
    if ask.re is _ASK_DELTA:
        if details['b']:
            other = _name(details['b']).lower()
        elif len(answers) == 2:
            other, = answers.keys() - {target}
        else:
            return None
        if target == other or not _echo(spoken, ask['echo']):
            return None
        delta = value - answers[other]
        value = delta if ask['sign'].lower() == 'more' else -delta
    elif joint:
        other = _name(details['b']).lower()
        if target == other:
            return None
        value += answers[other]
    family = 'explicit_named_apposition_comparand' if appositive else 'explicit_action_comparand'
    return EventClaim(family, unit, value, True) if value >= 0 else None


def _period(text):
    text = re.sub(r'^(?:on|in|during) ', '', text.lower())
    if text.startswith('the '):
        order, kind = text[4:].split(' ')
        return kind, _ORDINALS.index(order)
    if m := re.fullmatch(r'(day|week|month|year) ([1-7]|one|two|three|four|five|six|seven)', text):
        return m[1], _int(m[2]) - 1
    for idx, calendar in enumerate(_DATE_CALENDARS):
        if text in calendar:
            return idx, calendar.index(text)
    raise ValueError('unknown reporting period')


def _prior(text, current):
    if text.lower().endswith(' before') or text.lower().startswith('the previous '):
        kind, idx = current
        unit = text.lower().split()[1 if text.lower().endswith(' before') else 2]
        position = {0: 'day', 1: 'month', 2: 'day', 3: 'week', 4: 'month', 5: 'year'}.get(kind, kind)
        if unit != position or not idx:
            raise ValueError('previous period not anchored')
        return kind, idx - 1
    return _period(text)


def _owner(text, owner, pronouns):
    low = text.lower()
    person = low not in ('he', 'she', 'they', 'it') and not low.startswith(('a ', 'the '))
    if owner is None:
        if person:
            return 'person', _name(text).lower()
        if low.startswith(('a ', 'the ')):
            return 'organization', low.split(' ', 1)[1]
        raise ValueError('unintroduced subject')
    if low in ('he', 'she', 'they', 'it'):
        if owner[0] == 'person' and low == 'it' or owner[0] == 'organization' and low in ('he', 'she'):
            raise ValueError('incompatible subject')
        pronouns.add(low)
        if len(pronouns) > 1:
            raise ValueError('different subjects')
    elif owner != _owner(text, None, pronouns) or low.startswith('a '):
        raise ValueError('different subject')
    return owner


def _periods(facts, ask_text):
    if not (ask := _P_SINGLE.fullmatch(ask_text)):
        return None
    parts = _PERIOD_CUT.split(facts)
    if not 2 <= (len(parts) + 1) // 2 <= 5:
        return None
    unit = _unit(ask['u'])
    entries = _Counts()
    owner = spoken = idx = None
    pronouns = set()
    comparison = False
    last, antecedent = None, None
    for i in range(0, len(parts), 2):
        part = _IF.sub('', parts[i])
        entry = _PARALLEL.fullmatch(part)
        if entry is None and i and parts[i - 1].lower().endswith('and ') and last:
            inherited = last['a']
            if inherited.lower().startswith('a '):
                inherited = 'the ' + inherited[2:]
            entry = _PARALLEL.fullmatch(f'{inherited} {last["v"]} {part}')
        if entry is None:
            return None
        last = entry
        body = entry['body']
        clause = next((m for pattern in (_P_FACT, _P_OFFSET, _P_FACTOR, _P_AMOUNT, _P_SPECIFIED_AMOUNT)
                       if (m := pattern.fullmatch(body))), None)
        if clause is None or bool(entry['first']) == bool(clause.groupdict().get('period')):
            return None
        when = _period(entry['first'] or clause['period'])
        if idx is not None and idx != when[0]:
            return None
        idx = when[0]
        action = entry['v'].lower()
        if spoken and action != spoken:
            return None
        owner = _owner(entry['a'], owner, pronouns)
        spoken = action
        if clause.re is _P_FACT:
            n = _int(clause['n'])
            if _unit(clause['u'], n) != unit:
                return None
            entries.fact(when, F(n))
            antecedent = when
            continue
        comparison = True
        fields = clause.groupdict()
        if ref := fields.get('ref'):
            _owner(ref, owner, pronouns)
            if not _echo(spoken, clause['echo']):
                return None
        previous = _prior(clause['prior'], when) if fields.get('prior') else antecedent
        if previous is None or previous[0] != idx:
            return None
        if clause.re in (_P_AMOUNT, _P_SPECIFIED_AMOUNT):
            factor, delta = _factor(clause['f']) if clause['f'] else F(1), 0
        elif clause.re is _P_OFFSET:
            amount = _int(clause['d'])
            nouns = [name for k in ('pre', 'post') if (name := clause[k])]
            if len(nouns) > 1 or nouns and _unit(nouns[0], amount) != unit:
                return None
            factor, delta = F(1), amount if clause['sg'].lower() == 'more' else -amount
        else:
            noun = clause['u'] or clause['of'] or clause['pct_u']
            if noun and _unit(noun) != unit:
                return None
            frac = clause['pct']
            join = clause['join'].lower()
            if frac and join != 'than' or clause['u'] and join != 'as' or clause['of'] and join not in ('as', 'that'):
                return None
            if frac:
                share = _value(frac[:-1]) / 100 if frac.endswith('%') else _value(frac)
                factor = 1 + share if clause['sg'].lower() == 'more' else 1 - share
            else:
                factor = _factor(clause['f'])
            delta = 0
        entries.link(when, previous, factor, delta)
        antecedent = when
    if not comparison or not _same_action(spoken, ask):
        return None
    _owner(ask['a'], owner, pronouns)
    if not (answers := entries.solve()):
        return None
    period = ask['period']
    if m := _P_TOTAL.fullmatch(period):
        # Snapshots can repeatedly count the same stock; sums are defined
        # here only for occurrences of an action in separate time bins.
        if spoken in _STOCK:
            return None
        expected = {0: 'days', 1: 'months', 2: 'days', 3: 'weeks', 4: 'months', 5: 'years'}.get(idx, f'{idx}s')
        n = 2 if m['n'].lower() == 'both' else _int(m['n'])
        slots = sorted(i for _, i in answers)
        if m['unit'].lower() != expected or len(slots) != n or slots[-1] - slots[0] + 1 != n:
            return None
        value = sum(answers.values(), F(0))
    elif m := _P_PAIR.fullmatch(period):
        a, b = _period(m['a']), _period(m['b'])
        if a == b or spoken in _STOCK:
            return None
        value = answers[a] + answers[b]
    else:
        if not re.fullmatch(_PERIOD, period, re.IGNORECASE | re.ASCII):
            return None
        value = answers[_period(period)]
    return EventClaim('explicit_matched_periods', unit, value, True)


def relation_closure_claim(question: str) -> EventClaim | None:
    """Derive a counted action or period comparison from the prompt alone."""
    if len(question) > 460 or not question.isascii() or question.count('?') != 1:
        return None
    q = ' '.join(question.split()).removeprefix('Student: ')
    if not q.endswith('?') or not (boundary := _ASK.search(q)) or not re.search(r'\b(?:more|less|fewer|times|as many|twice|thrice|double|triple|quadruple)\b', q, re.IGNORECASE):
        return None
    raw = q[:boundary.start()]
    if not raw.endswith(('. ', ', ', '; ')):
        return None
    facts, request = raw[:-2], q[boundary.start():-1]
    parts = tuple(_legacy._unlead(part) for part in _P_CUT.split(facts))
    try:
        return _named(parts, request) or _periods(facts, request)
    except (KeyError, ValueError, ZeroDivisionError):
        return None


def legacy_joint_reading_claim(question: str) -> EventClaim | None:
    """Identify a legacy per-reader sum that does not prove a joint page count."""
    if len(question) > 720 or not question.isascii() or 'read' not in question.lower():
        return None
    q = ' '.join(question.split()).removeprefix('Student: ')
    try:
        statements, ask = _legacy._statements(q)
        request = _legacy._N_ASK_TOTAL.fullmatch(ask)
        if request is None or request['u'].lower() != 'pages' or request['base'].lower() != 'read':
            return None
        old = _legacy._named(statements, ask)
        if old is None or old.expected is None or old.family != 'residual_named_actions':
            return None

        roles, totals = set(), []
        for statement in statements:
            for text in _legacy._NAMED_CUT.split(statement):
                text = _legacy._unlead(text)
                if who := _legacy._N_WHO.fullmatch(text):
                    text = who['first']
                if total := _legacy._N_TOTAL.fullmatch(text):
                    totals.append(total['g'])
                    continue
                match = next((m for rx in (_legacy._N_REL, _legacy._N_OF, _legacy._N_DELTA, _legacy._N_FACT)
                              if (m := rx.fullmatch(text))), None)
                if match is None:
                    return None
                roles.add(_name(match['a']))
                if b := match.groupdict().get('b'):
                    roles.add(_name(b))
        requested = _legacy._group_roles(request['g'], roles)
        if not requested or any(set(_legacy._group_roles(g, roles)) == set(requested) for g in totals):
            return None
        positive = 0
        for reader in requested:
            single = _legacy._named(statements, f'How many pages did {reader} read')
            if single is None or single.expected is None:
                return None
            positive += single.expected > 0
        if positive >= 2:
            return EventClaim('legacy_joint_reading_scope', 'page', None, True)
    except (KeyError, ValueError, ZeroDivisionError):
        pass
    return None
