"""Closed roster and category shares, independent of the reference program."""

import re
from fractions import Fraction as F

from .tinygsm_ordered_events import _FRAC, _INT, _NUMBER, EventClaim, _int, _value
from .tinygsm_quantity_proofs import QuantityClaim


def _rx(text):
    return re.compile(text, re.IGNORECASE | re.ASCII)


_ROSTERS = {
    'school': 'students', 'class': 'students', 'classroom': 'students', 'club': 'members',
    'book club': 'members', 'team': 'players', 'soccer team': 'players', 'company': 'employees',
    'office': 'employees', 'hospital': 'employees', 'factory': 'workers', 'group': 'people',
}
_LOC = '|'.join(_ROSTERS)
_ROSTER = 'students|members|players|employees|workers|people|attendees|visitors|guests|children'
_LABEL = (rf'boys|girls|men|women|male(?: (?:{_ROSTER}))?|female(?: (?:{_ROSTER}))?|non-binary(?: (?:{_ROSTER}))?|'
          r'children|adults|managers|regular employees|full-time employees|part-time employees|'
          r'present|absent')
_Q = rf'{_NUMBER}(?:\.[0-9]{{1,4}})?'
_SHARE = rf'(?:{_Q}(?:%| percent)|{_FRAC})'
_JOIN = _rx(rf'[.;] |,? and (?=(?:if |the ratio |there (?:are|were) |{_SHARE} ))|, (?!and (?:all |the rest|the remaining)\b)')
_IF = r'(?:if )?'
_PLACE = rf'in (?P<loc_art>a|an|the) (?P<loc>{_LOC})'
_PAIR = rf'(?P<a>{_LABEL}) (?P<join>and|or) (?P<b>{_LABEL})'
_DIVISION = rf'(?: (?:who (?P<div1>are|were) all|and all (?P<div2>are|were)) (?P<all>{_PAIR})|(?:,)? (?:who (?P<div3>are|were) |all )?(?:divided|split) into (?P<split>{_PAIR.replace("?P<", "?P<s_")}))?'
_TOTAL = tuple(map(_rx, (
    rf'{_IF}(?:there (?P<tense>are|were) (?P<n>{_INT}) (?P<root>{_ROSTER}) {_PLACE}|(?P<art>a|an|the) (?P<owned>{_LOC}) (?P<owned_tense>has|had) (?:a total of )?(?P<nn>{_INT}) (?P<rroot>{_ROSTER})){_DIVISION}',
    rf'{_IF}in (?:a|an|the) (?P<loc>{_LOC}) (?:of|with) (?P<n>{_INT}) (?P<root>{_ROSTER}){_DIVISION}',
)))
_CONTEXT = _rx(_PLACE)
_PERCENT = _rx(rf'{_IF}(?P<f>{_SHARE})(?: of (?P<basis>them|the (?:{_ROSTER})))? (?P<tense>are|were) (?P<a>{_LABEL})(?: (?P<day>today))?(?:,? and (?:all )?the (?:rest|remaining(?: (?P<rest_root>{_ROSTER}))?)(?: (?P=tense))? (?P<b>{_LABEL}))?')
_PERCENT_IN = _rx(rf'{_IF}(?P<f>{_SHARE}) of the (?P<root>{_ROSTER}) {_PLACE} (?P<tense>are|were) (?P<a>{_LABEL})(?:,? and the rest (?P=tense) (?P<b>{_LABEL}))?')
_RATIO = _rx(rf'{_IF}the ratio of (?:the number of )?(?P<a>{_LABEL}) to (?:the number of )?(?P<b>{_LABEL})(?: {_PLACE})? (?P<tense>is|was) (?P<r>{_NUMBER})(?: ?: ?| to )(?P<s>{_NUMBER})')
_PART = _rx(rf'{_IF}there (?P<tense>are|were) (?P<n>{_INT}) (?P<a>{_LABEL})(?: {_PLACE})?')
_ASK = _rx(rf'how many (?:(?P<attend>{_ROSTER}) (?P<tense>are|were) (?P<state>present|absent)|(?:of (?:them|the (?P<asked_root>{_ROSTER})) )?(?P<pred_tense>are|were) (?P<pred>{_LABEL})|(?P<out>{_LABEL}) (?P<out_tense>are|were)(?: there| enrolled)?|(?P<out_owned>{_LABEL}) (?P<owned_tense>does|did) the (?P<owner>{_LOC}) have)(?: {_PLACE}| in (?P<bare>{_LOC}))?(?: (?P<day>today|that day))?')
_ASK_TOTAL = _rx(rf'how many (?P<root>{_ROSTER}) (?P<tense>are|were) there(?: {_PLACE})?(?: (?:in total|in all|altogether))?')
_ASK_DELTA = _rx(rf'how many (?P<sign>more|fewer) (?P<a>{_LABEL}) than (?P<b>{_LABEL}) (?P<tense>are|were) there(?: {_PLACE})?')
_ASK_PCT = _rx(rf'what (?:percent|percentage) of (?:them|the (?P<root>{_ROSTER})(?: {_PLACE})?|the (?P<owner>{_LOC})) (?P<tense>are|were) (?P<a>{_LABEL})')
_ENUMERATED = _rx(rf'(?P<n>{_INT})(?: of (?:them|(?P<root>{_ROSTER})|the (?P<root2>{_ROSTER})))? (?P<tense>are|were) (?P<a>{_LABEL})')


def _same_roster_tense(*fields):
    tense = {'are': 'present', 'is': 'present', 'has': 'present', 'does': 'present',
             'were': 'past', 'was': 'past', 'had': 'past', 'did': 'past'}
    return len({tense[value.lower()] for data in fields for key in
                ('tense', 'owned_tense', 'pred_tense', 'out_tense', 'div1', 'div2', 'div3')
                if (value := data.get(key))}) <= 1


def _choice(patterns, text):
    return next((m for pattern in patterns if (m := pattern.fullmatch(text))), None)


def _places(*places):
    values = {p.lower() for p in places if p is not None}
    if len(values) != 1:
        raise ValueError('unbound or different roster')
    return values.pop()


def _label(label, root):
    label = label.lower()
    for sex in ('male', 'female', 'non-binary'):
        if label.startswith(sex + ' '):
            if label != f'{sex} {root}':
                raise ValueError('different population')
            return sex
    # Do not assume age or gender categories exhaust the roster.
    if label in ('boys', 'girls') and root not in ('students', 'children', 'members', 'players', 'people'):
        raise ValueError('different population')
    if label in ('managers', 'regular employees', 'full-time employees', 'part-time employees') and root != 'employees':
        raise ValueError('different population')
    return label


def _pair(a, b, root):
    pair = _label(a, root), _label(b, root)
    if pair[0] == pair[1] or root in pair:
        raise ValueError('not distinct subgroups')
    return pair


def _factor(text):
    if text.endswith('%'):
        return _value(text[:-1]) / 100
    if text.lower().endswith(' percent'):
        return _value(text[:-8]) / 100
    return _value(text)


def _whole(value):
    if value < 0 or value.denominator != 1:
        raise ValueError('impossible headcount')
    return value


def _result(ask, root, counts):
    if ask.re is _ASK_TOTAL:
        if ask['root'].lower() != root:
            raise ValueError('different population')
        return root, counts[root], True
    fields = ask.groupdict()
    if (asked := fields.get('attend') or fields.get('asked_root') or fields.get('root')) and asked.lower() != root:
        raise ValueError('different population')
    if ask.re is _ASK_PCT:
        a = _label(ask['a'], root)
        return f'percent/{root}', 100 * counts[a] / counts[root], False
    if ask.re is _ASK_DELTA:
        a, b = _pair(ask['a'], ask['b'], root)
        answer = counts[a] - counts[b]
        return root, _whole(answer if ask['sign'].lower() == 'more' else -answer), True
    a = _label(fields.get('pred') or fields.get('out') or fields.get('out_owned') or fields.get('state'), root)
    return a, counts[a], True


def _roster(parts, ask):
    if len(parts) not in (2, 3):
        return None
    totals = [m for part in parts if (m := _choice(_TOTAL, part))]
    context = [m for part in parts if (m := _CONTEXT.fullmatch(part))]
    pct = [m for part in parts if (m := _PERCENT.fullmatch(part) or _PERCENT_IN.fullmatch(part))]
    ratios = [m for part in parts if (m := _RATIO.fullmatch(part))]
    facts = [m for part in parts if (m := _PART.fullmatch(part))]
    if len(totals) + len(context) + len(pct) + len(ratios) + len(facts) != len(parts):
        return None
    if len(totals) > 1 or len(context) > 1 or len(pct) + len(ratios) != 1 or len(facts) > 1:
        return None
    if context and totals or not (totals or facts):
        return None
    evidence = (pct or ratios)[0]
    openings = tuple(m for part in parts for m in (*totals, *context, *ratios, *pct, *facts)
                     if m[0] == part and (m.groupdict().get('loc') or m.groupdict().get('owned')))
    if any((m.groupdict().get('loc_art') or m.groupdict().get('art') or 'the').lower() != 'the'
           for m in openings[1:]) or (ask.groupdict().get('loc_art') or 'the').lower() != 'the':
        return None
    if pct and len(openings) and openings[0] is not evidence and parts.index(evidence[0]) < parts.index(openings[0][0]):
        return None
    evidence_fields, ask_fields = evidence.groupdict(), ask.groupdict()
    whole = totals[0].groupdict() if totals else {}
    loc = _places(whole.get('loc') or whole.get('owned'), context[0]['loc'] if context else None,
                  evidence_fields.get('loc'), facts[0]['loc'] if facts else None)
    for place in ('loc', 'bare', 'owner'):
        if seen := ask_fields.get(place):
            _places(loc, seen)
    root = (whole.get('root') or whole.get('rroot') or evidence_fields.get('root') or _ROSTERS[loc]).lower()
    if root != _ROSTERS[loc] and loc != 'group':
        raise ValueError('different roster kind')
    if evidence_fields.get('root') and evidence['root'].lower() != root:
        raise ValueError('different population')
    if (remainder := evidence_fields.get('rest_root')) and remainder.lower() != root:
        raise ValueError('different remainder')
    if ask_fields.get('day') and (evidence_fields.get('day') or '').lower() != 'today':
        return None
    if not _same_roster_tense(whole, evidence_fields, ask_fields, *(m.groupdict() for m in facts)):
        return None
    counts = {root: F(_int(whole.get('n') or whole['nn']))} if totals else {}
    if facts:
        role = _label(facts[0]['a'], root)
        if role in counts:
            return None
        counts[role] = F(_int(facts[0]['n']))
    partition = None
    declared = whole.get('split') or whole.get('all')
    if declared:
        a, b = _pair(whole.get('s_a') or whole['a'], whole.get('s_b') or whole['b'], root)
        # Explicitly dividing into groups, or all roster members described as
        # one of the two ordinary mutually exclusive attendance states, is enough.
        # Merely saying that all objects have a color from a palette is not.
        if whole.get('split') or {a, b} in ({'boys', 'girls'}, {'men', 'women'}, {'adults', 'children'}, {'present', 'absent'}):
            partition = {a, b}
    if pct:
        a = _label(evidence['a'], root)
        b = evidence_fields.get('b')
        if a == root:
            return None
        factor = _factor(evidence['f'])
        if not 0 <= factor <= 1:
            return None
        if (basis := evidence_fields.get('basis')) and basis.lower() not in ('them', f'the {root}'):
            return None
        if b:
            _, b = _pair(a, b, root)
            if partition and partition != {a, b}:
                return None
            partition = {a, b}
        if a in ('present', 'absent'):
            pair = {'present', 'absent'}
            if partition and partition != pair:
                return None
            partition = pair
        if root in counts:
            known = _whole(counts[root] * factor)
        else:
            if a in counts and factor:
                counts[root] = _whole(counts[a] / factor)
            elif partition and (other := next(iter(partition - {a}))) in counts and factor < 1:
                counts[root] = _whole(counts[other] / (1 - factor))
            else:
                return None
            known = _whole(counts[root] * factor)
        values = {a: known}
        if partition:
            if a not in partition:
                return None
            other, = partition - {a}
            values[other] = counts[root] - known
        family = 'roster_attendance_share' if a in ('present', 'absent') else 'roster_explicit_share'
    else:
        a, b = _pair(evidence['a'], evidence['b'], root)
        r, s = (_value(evidence[k]) for k in ('r', 's'))
        if not r or not s:
            return None
        if a in counts:
            value = counts[a] / r
        elif b in counts:
            value = counts[b] / s
        elif partition == {a, b} and root in counts:
            value = counts[root] / (r + s)
        else:
            return None
        values = {a: _whole(r * value), b: _whole(s * value)}
        if root in counts and partition == {a, b} and sum(values.values()) != counts[root]:
            return None
        if root in counts and any(n > counts[root] for n in values.values()):
            return None
        family = 'roster_closed_ratio'
    if any(role in counts and count != counts[role] for role, count in values.items()):
        return None
    counts.update(values)
    if root in counts:
        for first, second in (('boys', 'girls'), ('men', 'women'), ('adults', 'children'), ('male', 'female')):
            # Do not decide inconsistent-looking counts through a latent
            # overlap interpretation of the two named categories.
            if first in counts and second in counts and counts[first] + counts[second] > counts[root]:
                return None
    unit, value, discrete = _result(ask, root, counts)
    return (EventClaim(family, unit, value, True) if discrete
            else QuantityClaim(family, unit, value, alternate_values=(value / 100,)))


# A color label alone does not imply disjointness. Require an explicit
# division for colored objects; distinct physical coin denominations already
# are disjoint, but they still need an exhaustive set or one subgroup anchor.
_COLORS = r'red|green|blue|yellow|black|white|orange|pink|purple|brown'
_STOCK = r'marbles|beads|balls|candies|coins|buttons|stickers|jellybeans|socks|flowers|pencils|bottles'
_BOX = r'bag|box|(?:fruit )?basket|jar|bin|bucket|purse|container|drawer'
_COIN = r'pennies|nickels|dimes|quarters|half-dollars'
_FRUIT = r'apples|oranges|bananas|pears|peaches|plums|mangoes|kiwis|lemons|limes|nectarines|grapefruits'
_DISJOINT_ITEMS = rf'{_COIN}|{_FRUIT}'
_CATEGORY = rf'(?:{_COLORS})(?: (?:{_STOCK}))?|{_DISJOINT_ITEMS}'
_DIVIDED = _rx(rf'(?:a|the) (?P<box>{_BOX}) (?:has|contains|holds) (?:a total of )?(?P<n>{_INT}) (?P<u>{_STOCK}),? (?:all of which are |which are )?(?P<split>(?:divided|split|sorted) into|all of which are) (?P<a>{_CATEGORY}) (?:and|or) (?P<b>{_CATEGORY})')
_COIN_STOCK = _rx(rf'(?:a|the) (?P<box>{_BOX}) (?:has|contains|holds) (?:a total of )?(?P<n>{_INT}) coins(?:,)? (?:(?:which are|and they are) )?(?:consisting of|consist of|all (?:of which are )?|made up of|all of which are) (?P<a>{_COIN}) (?:and|or) (?P<b>{_COIN})')
_EXPLICIT_TOTAL = tuple(map(_rx, (
    rf'{_IF}in (?:a|the) (?P<box>{_BOX}), there are (?:a total of )?(?P<n>{_INT}) (?P<a>{_DISJOINT_ITEMS}) and (?P<b>{_DISJOINT_ITEMS})(?: (?:altogether|in all|in total|combined))?',
    rf'{_IF}there are (?:a total of )?(?P<n>{_INT}) (?P<a>{_DISJOINT_ITEMS}) and (?P<b>{_DISJOINT_ITEMS}) in (?:a|the) (?P<box>{_BOX})(?: (?:altogether|in all|in total|combined))?',
    rf'(?:a|the) (?P<box>{_BOX}) (?:has|contains|holds) (?:a total of )?(?P<n>{_INT}) (?P<a>{_DISJOINT_ITEMS}) and (?P<b>{_DISJOINT_ITEMS})(?: (?:altogether|in all|in total|combined))?',
    rf'there are (?P<n>{_INT}) (?P<kind>items|fruits|fruit|coins) in (?:a|the) (?P<box>{_BOX}) (?:which|that) (?:has|contains|holds) only (?P<a>{_DISJOINT_ITEMS}) and (?P<b>{_DISJOINT_ITEMS})',
)))
_CATEGORY_PROSE = _rx(rf'{_IF}(?:in (?P<start_art>a|the) (?P<start_box>{_BOX}), )?there are (?P<r>{_NUMBER}) (?P<a>{_CATEGORY}) for every (?P<s>{_NUMBER}) (?P<b>{_CATEGORY})(?: in (?P<art>a|the) (?P<box>{_BOX}))?')
_CATEGORY_RATIO = _rx(rf'{_IF}(?:in (?P<start_art>a|the) (?P<start_box>{_BOX}), )?the ratio of (?P<a>{_CATEGORY}) to (?P<b>{_CATEGORY})(?: in (?P<art>a|the) (?P<box>{_BOX}))? is (?P<r>{_NUMBER})(?: ?: ?| to )(?P<s>{_NUMBER})')
_CATEGORY_FACT = _rx(rf'{_IF}there are (?P<n>{_INT}) (?P<a>{_CATEGORY})(?: in the (?P<box>{_BOX}))?')
_CATEGORY_ASK = _rx(rf'how many (?P<a>{_CATEGORY}) (?:are there(?: in the (?P<box>{_BOX}))?|are in the (?P<other_box>{_BOX}))')


def _category(text, unit, *, require_unit=False):
    text = text.lower()
    if re.fullmatch(_COIN, text):
        if unit != 'coins':
            raise ValueError('different stock')
        return text
    label, _, seen = text.partition(' ')
    if re.fullmatch(_FRUIT, text):
        if unit not in ('fruit', text):
            raise ValueError('different stock')
        return text
    if unit == 'coins' or seen and seen != unit or require_unit and not seen:
        raise ValueError('different stock')
    return label


def _categories(parts, ask):
    if len(parts) != 2 or not (request := _CATEGORY_ASK.fullmatch(ask)):
        return None
    first = _DIVIDED.fullmatch(parts[0]) or _COIN_STOCK.fullmatch(parts[0]) or _choice(_EXPLICIT_TOTAL, parts[0])
    ratio_text = parts[1] if first else parts[0]
    ratio = _CATEGORY_RATIO.fullmatch(ratio_text) or _CATEGORY_PROSE.fullmatch(ratio_text)
    known = None if first else _CATEGORY_FACT.fullmatch(parts[1])
    if ratio is None or first is None and known is None:
        return None
    places = (first['box'] if first else known['box'], ratio['box'], ratio['start_box'])
    boxes = {v.lower().removeprefix('fruit ') for v in places if v}
    if (len(boxes) > 1 or ratio['box'] and ratio['start_box']
            or first and 'a' in (ratio['art'], ratio['start_art'])):
        return None
    if any(v.lower().removeprefix('fruit ') not in boxes for v in (request['box'], request['other_box']) if v):
        return None
    if first:
        fields = first.groupdict()
        unit = (fields.get('u') or ('coins' if re.fullmatch(_COIN, first['a'], re.IGNORECASE) else 'fruit')).lower()
        kind = (fields.get('kind') or '').lower()
        if kind == 'coins' and unit != 'coins' or kind in ('fruits', 'fruit') and unit != 'fruit':
            return None
        if fields.get('split') and unit != 'coins' and 'into' not in first['split'].lower():
            return None
        scope = {_category(first[k], unit) for k in ('a', 'b')}
    else:
        # An anchor can name one of two types exactly, without claiming the
        # categories exhaust either a container or the broader fruit roster.
        label = known['a'].lower()
        if re.fullmatch(_COIN, label):
            unit = 'coins'
        elif re.fullmatch(_FRUIT, label):
            unit = 'fruit'
        else:
            _, _, unit = label.partition(' ')
            if not unit or any(not ratio[k].lower().endswith(' ' + unit) for k in ('a', 'b')):
                return None
        scope = {_category(ratio[k], unit) for k in ('a', 'b')}
    a, b = (_category(ratio[k], unit) for k in ('a', 'b'))
    out = _category(request['a'], unit, require_unit=True)
    r, s = (_value(ratio[k]) for k in ('r', 's'))
    if len(scope) != 2 or {a, b} != scope or out not in scope or not r or not s:
        return None
    if first:
        factor = F(_int(first['n'])) / (r + s)
    else:
        anchored = _category(known['a'], unit)
        if anchored not in scope:
            return None
        factor = F(_int(known['n'])) / (r if anchored == a else s)
    n_a, n_b = _whole(r * factor), _whole(s * factor)
    return EventClaim('explicit_category_ratio', f'{out}/{unit}', n_a if out == a else n_b, True)

def _known_percent(parts, ask):
    if len(parts) != 2 or ask.re is not _ASK_PCT:
        return None
    base, part = _choice(_TOTAL, parts[0]), _ENUMERATED.fullmatch(parts[1])
    if not base or not part:
        return None
    fields = base.groupdict()
    if not _same_roster_tense(fields, part.groupdict(), ask.groupdict()):
        return None
    roster = fields.get('loc') or fields['owned']
    root = (fields.get('root') or fields['rroot']).lower()
    if root != _ROSTERS[roster.lower()] or fields['all'] or fields['split']:
        return None
    if any(v and v.lower() != roster.lower() for v in (ask['loc'], ask['owner'])):
        return None
    if ask['loc_art'] and ask['loc_art'].lower() != 'the':
        return None
    if any(v and v.lower() != root for v in (ask['root'], part['root'], part['root2'])):
        return None
    a = _label(part['a'], root)
    if a != _label(ask['a'], root) or a == root:
        return None
    n, denom = _int(part['n']), _int(fields.get('n') or fields['nn'])
    if not denom or n > denom:
        return None
    value = F(100 * n, denom)
    return QuantityClaim('explicit_roster_percentage', f'percent/{root}', value, alternate_values=(value / 100,))



_SPORT = r'sports?|basketball|baseball|soccer|football|volleyball|hockey|rugby|tennis|softball|cricket'
_TEAM = rf'(?:a|the) (?:(?:school(?:\'s)? )?(?:{_SPORT}) )?team'
_GAME_OWNER = rf'{_TEAM}|it|they'
_GAME_UNIT = r'games|matches'
_GAME_PERIOD = r'so far this season|this season|last season|(?:in|during) (?:the|a) season|this year|last year'
_GAME_COUNT = _rx(rf'{_IF}(?P<a>{_GAME_OWNER}) (?P<verb>play|plays|played|has played|have played) (?:a total of )?(?P<n>{_INT}) (?P<u>{_GAME_UNIT})(?: (?P<when>{_GAME_PERIOD}))?(?: in total| altogether)?')
_GAME_SHARE = _rx(rf'{_IF}(?:(?P<a>{_GAME_OWNER}) )?(?P<verb>win|wins|won|has won|have won) (?P<f>{_SHARE}) of (?:(?P<them>them)|(?:their|its|the) (?:(?P<n>{_INT}) )?(?P<u>{_GAME_UNIT})(?P<played> (?:they|it) played)?)(?: (?P<when>{_GAME_PERIOD}))?(?:(?P<rest>,? and (?P<loss_verb>lost|lose|loses) the rest)|, (?P<other_act>lost|tied) (?P<other>{_SHARE}) of (?:them|(?:their|its|the) (?P<other_unit>{_GAME_UNIT})),? and (?P<other_end>lost|tied) the rest)?')
_GAME_RATE = _rx(rf'{_IF}(?:(?P<a>{_GAME_OWNER}) )?(?P<verb>has|have) a win percentage of (?P<f>{_Q}(?:%| percent))(?: (?P<when>{_GAME_PERIOD}))?')
_NO_DRAW = _rx(rf'{_IF}(?:(?P<a>{_GAME_OWNER}) (?:(?P<aux>did|does|do) not (?:draw|tie) any (?P<u>{_GAME_UNIT})|(?P<has>had|has|have) no (?:ties|draws))|none of the (?P<ended>{_GAME_UNIT}) ended in (?:a tie|a draw)|there were no (?:ties|draws))(?: (?P<when>{_GAME_PERIOD}))?')
_GAME_ASK = _rx(rf'how many (?P<u>{_GAME_UNIT}) (?P<aux>did|do|does|has|have) (?P<a>{_GAME_OWNER}) (?P<act>win|won|not win|not won|lose|lost)(?: (?P<when>{_GAME_PERIOD}))?')
_GAME_CUT = _rx(rf'([.;] |, (?:and )?(?=if |{_GAME_OWNER} )|,? and (?=(?:{_GAME_OWNER} )?(?:win|wins|won|has won|have won|has a win|have a win)\b))')


def _game_owner(ref, team):
    if ref is None:
        return team
    low = ref.lower()
    if low in ('it', 'they'):
        if team is None:
            raise ValueError('unintroduced team')
        return team
    art, _, identity = low.partition(' ')
    if team is None:
        return identity
    if art != 'the' or identity not in (team, 'team'):
        raise ValueError('different team')
    return team


def _game_mode(verb):
    return 'present' if verb in ('play', 'plays', 'win', 'wins') else 'record'


def _season(text):
    if not text:
        return None
    return text.lower().removeprefix('so far ').removeprefix('during ').removeprefix('in ')


def _games(facts, request):
    if not (ask := _GAME_ASK.fullmatch(request)):
        return None
    parts = _GAME_CUT.split(facts)
    if len(parts) not in (1, 3, 5):
        return None
    team = denom = share = None
    times, units, modes = set(), {ask['u'].lower()}, set()
    no_draw, loss_complement, to_date = False, False, False
    second_result = None
    for i in range(0, len(parts), 2):
        text = parts[i]
        m = _GAME_COUNT.fullmatch(text) or _GAME_SHARE.fullmatch(text) or _GAME_RATE.fullmatch(text) or _NO_DRAW.fullmatch(text)
        if not m:
            return None
        fields = m.groupdict()
        if not m['a'] and m.re is not _NO_DRAW and not (i and re.search(r'and $', parts[i-1], re.IGNORECASE)):
            return None
        team = _game_owner(m['a'], team)
        if team is None:
            return None
        if period := fields.get('when'):
            times.add(_season(period))
            to_date |= period.lower().startswith('so far ')
        if unit := fields.get('u'):
            units.add(unit.lower())
        if m.re is _NO_DRAW:
            if no_draw:
                return None
            no_draw = True
            draw_tense = fields['aux'] or fields['has'] or 'did'
            modes.add('present' if draw_tense.lower() in ('do', 'does', 'has', 'have') else 'record')
            if fields['ended']:
                units.add(fields['ended'].lower())
            continue
        modes.add(_game_mode(m['verb'].lower()))
        if n := fields.get('n'):
            n = _int(n)
            if denom is not None and denom != n:
                return None
            denom = n
        if m.re in (_GAME_SHARE, _GAME_RATE):
            if share is not None or fields.get('them') and not i or fields.get('played') and _game_mode(m['verb'].lower()) != 'record':
                return None
            share = _factor(m['f'])
            loss_complement = bool(fields.get('rest'))
            if fields.get('loss_verb') and (fields['loss_verb'].lower() == 'lost') != (_game_mode(m['verb'].lower()) == 'record'):
                return None
            if other := fields.get('other'):
                a, b = fields['other_act'].lower(), fields['other_end'].lower()
                if a == b or _game_mode(m['verb'].lower()) != 'record':
                    return None
                if fields['other_unit']:
                    units.add(fields['other_unit'].lower())
                second_result = a, _factor(other)
    _game_owner(ask['a'], team)
    if len(units) != 1 or denom is None or denom <= 0 or share is None or not 0 <= share <= 1:
        return None
    if len(times) > 1 or ask['when'] and _season(ask['when']) not in times:
        return None
    auxiliary, act = (ask[k].lower() for k in ('aux', 'act'))
    mode = 'present' if auxiliary in ('do', 'does') else 'record'
    if modes != {mode} or (auxiliary in ('has', 'have')) != (act in ('won', 'not won', 'lost')):
        return None
    if to_date and auxiliary not in ('has', 'have') and not (ask['when'] or '').lower().startswith('so far '):
        return None
    wins = _whole(denom * share)
    losses = denom - wins if no_draw or loss_complement else None
    if second_result is not None:
        category, second_share = second_result
        n = _whole(denom * second_share)
        remainder = _whole(denom - wins - n)
        recorded_loss = n if category == 'lost' else remainder
        if no_draw and recorded_loss != denom - wins:
            return None
        losses = recorded_loss
    if act in ('lose', 'lost') and losses is None:
        return None
    value = wins if act in ('win', 'won') else losses if act in ('lose', 'lost') else denom - wins
    return EventClaim('explicit_game_roster_share', 'game' if ask['u'].lower() == 'games' else 'match', value, True)


_ASK_BOUNDARY = _rx(r'\b(?:how many|what (?:percentage|percent))\b')


def roster_closure_claim(question: str) -> EventClaim | QuantityClaim | None:
    """Return an exact scoped headcount/share, or abstain on open premises."""
    if len(question) > 420 or not question.isascii() or question.count('?') != 1:
        return None
    q = ' '.join(question.split()).removeprefix('Student: ')
    if not q.endswith('?') or not (ask_edge := _ASK_BOUNDARY.search(q)):
        return None
    raw = q[:ask_edge.start()]
    if not raw.endswith(('. ', ', ', '; ')):
        return None
    facts, ask_text = raw[:-2], q[ask_edge.start():-1]
    if not ('ratio' in facts.lower() or 'for every' in facts.lower() or 'percent' in ask_text.lower()
            or re.search(r'[%/]|\b(?:half|quarter|third|percent)\b', facts, re.IGNORECASE)):
        return None
    try:
        if 'team' in facts.lower() and (games := _games(facts, ask_text)):
            return games
        ask = _choice((_ASK, _ASK_DELTA, _ASK_PCT, _ASK_TOTAL), ask_text)
        # Prefer sentence boundaries. Split internal commas only as a second
        # parse: an explicit remainder stays attached to its share.
        for parts in (tuple(re.split(r'[.;] ', facts)), tuple(_JOIN.split(facts))):
            if ask is not None and (claim := _known_percent(parts, ask) or _roster(parts, ask)) is not None:
                return claim
            if (claim := _categories(parts, ask_text)) is not None:
                return claim
    except (KeyError, ValueError, ZeroDivisionError):
        return None
    return None
