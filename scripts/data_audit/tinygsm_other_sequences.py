"""Closed cash and travel chronologies, independent of the frozen other-family grader."""

import re
from fractions import Fraction as F

from scripts.data_audit.tinygsm_other_money import _ACTOR, _BAD_ITEM, _NUMBER, _cash
from scripts.data_audit.tinygsm_other_travel import (
    _ASK_CUE,
    _DIST,
    _N,
    _PREFIX,
    _RATE,
    _SEGMENT_SPLIT,
    _SUBJ,
    _TIME,
    _duration,
    _leg,
    _motion_type,
    _subject,
    _unit,
)
from scripts.data_audit.tinygsm_quantity_proofs import _equals, _rounding_compatible
from scripts.data_audit.tinygsm_source_proofs import norm, unpack
from scripts.data_audit.tinygsm_static_other import (
    NumericReturn,
    extended_numeric_return,
)

_DOLLARS = rf'(?:\${_NUMBER}|{_NUMBER} (?:us )?dollars?)'
_CASH_START = re.compile(rf'(?P<actor>{_ACTOR}) (?P<verb>has|had|starts with|started with) (?P<money>{_DOLLARS})(?: in (?P<place>(?:(?:his|her|their) )?(?:bank account|checking account|savings account|account|wallet|piggy bank|the bank)))?')
_CASH_END = re.compile(rf'(?:how much (?:money |cash )?(?:does|did|will) (?P<person>{_ACTOR}) have (?:now|left|remaining)|what (?:is|was) (?P<holder>{_ACTOR})(?:\'s)? (?:(?P<account>bank|checking account|savings account) )?(?:final |current )?balance)\?')
_CASH_QUESTION = re.compile(r'[.,] (?=(?:what (?:is|was) |how much (?:money |cash )?(?:does|did|will) ))')
_FLOW_PAST = {'spent': -1, 'paid': -1, 'received': 1, 'earned': 1, 'found': 1, 'deposited': 1, 'withdrew': -1}
_FLOW_PRESENT = {'spends': -1, 'pays': -1, 'receives': 1, 'earns': 1, 'finds': 1, 'deposits': 1, 'withdraws': -1}
_FLOW_WORDS = '|'.join((*_FLOW_PAST, *_FLOW_PRESENT))
_BANK_VERBS = {'deposited', 'deposits', 'withdrew', 'withdraws'}
_NOTE = r"[a-z0-9][a-z0-9'’ -]{0,66}"
_DETAIL = rf'(?:(?P<preposition>on|for|from|into|as) (?P<note>{_NOTE}))?'
_FLOW = re.compile(rf'(?:(?P<actor>(?!(?:then|later|also)\b){_ACTOR}) )?(?:(?P<next>then|later|also) )?(?P<verb>{_FLOW_WORDS}) (?P<money>{_DOLLARS})(?: {_DETAIL})?')
_IMPLIED = re.compile(rf'(?P<money>{_DOLLARS})(?: {_DETAIL})?')
_CASH_SENTENCE = re.compile(r'\. |; ')
_CASH_LINK = re.compile(rf'(?:, (?:and )?| and |,? then | but )(?=(?:(?:{_ACTOR}) )?(?:(?:then|later|also) )?(?:{_FLOW_WORDS})\b|{_DOLLARS}\b)')
_TRANSITION = re.compile(r'^(?:then|later|after that|afterwards),? ')
_SIDE_ACCOUNT = re.compile(r'\b(?:his|her|their) (?P<account>bank account|checking account|savings account|account)\b')
_NOTE_SCOPE = re.compile(r'\b(?:or|if|either|before|would|will|could|should|some|remaining|per|every|each|total|then|later|only|instead|respectively|back|twice|times|he|she|they|which|who)\b')


_NOTE_MONEY = re.compile(
    r'\b(?:[0-9]+|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|'
    r'thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|'
    r'sixty|seventy|eighty|ninety|hundred|thousand|million|billion|trillion|a)\b[ -]'
    r'(?:us[ -])?(?:dollars?|cents?)\b'
)


def _person_ok(owner, pronoun, candidate):
    return candidate in (owner, 'he' if pronoun == 'his' else 'she' if pronoun == 'her' else 'they') if pronoun else candidate in (owner, 'he', 'she')


def _cash_place(place):
    if place is None:
        return None, None
    first, _, rest = place.partition(' ')
    return (first, rest) if first in ('his', 'her', 'their') else (None, place)


def _cash_sequence(question):
    low = question.lower()
    split = _CASH_QUESTION.search(low)
    if split is None or not (ask := _CASH_END.fullmatch(low[split.end():])):
        return None
    first, *sentences = _CASH_SENTENCE.split(low[:split.start()])
    if m := _CASH_START.fullmatch(first):
        if not sentences:
            return None
    else:
        opening, sep, tail = first.partition(', ')
        if not sep or not (m := _CASH_START.fullmatch(opening)):
            return None
        sentences.insert(0, tail)
    owner = m['actor']
    if owner in ('he', 'she', 'they', 'his', 'her', 'your', 'their', 'someone'):
        return None
    pronoun, place = _cash_place(m['place'])
    asked = ask['person'] or ask['holder']
    asked = {'his': 'he', 'her': 'she', 'their': 'they'}.get(asked, asked)
    if not _person_ok(owner, pronoun, asked):
        return None
    bank = place in ('bank account', 'checking account', 'savings account', 'account', 'the bank')
    if bank != bool(ask['holder']):
        # A withdrawal moves money to the holder; only an account question
        # unambiguously asks for the bank side of that move.
        return None
    if ask['account'] == 'bank' and place not in ('bank account', 'the bank'):
        return None
    if ask['account'] not in (None, 'bank', place):
        return None
    base_past = m['verb'] in ('had', 'started with')
    value = _cash(m['money'])
    n = 0
    for sentence in sentences:
        explicitly_later = bool(_TRANSITION.match(sentence))
        sentence = _TRANSITION.sub('', sentence)
        clauses = _CASH_LINK.split(sentence)
        inherited = None
        for i, clause in enumerate(clauses):
            flow = _FLOW.fullmatch(clause)
            if flow:
                actor, verb = flow['actor'], flow['verb']
                if (actor is None and i == 0 or actor and not _person_ok(owner, pronoun, actor)
                        or (verb in _FLOW_PAST) != base_past and not (explicitly_later or flow['next'] in ('then', 'later'))):
                    return None
                if actor in ('he', 'she', 'they'):
                    seen_pronoun = {'he': 'his', 'she': 'her', 'they': 'their'}[actor]
                    if pronoun and seen_pronoun != pronoun:
                        return None
                    pronoun = seen_pronoun
                inherited = verb
            elif i and inherited in ('spent', 'spends', 'paid', 'pays', 'received', 'receives', 'earned', 'earns'):
                flow, verb = _IMPLIED.fullmatch(clause), inherited
            if flow is None or bank != (verb in _BANK_VERBS):
                return None
            note, preposition = flow['note'], flow['preposition']
            sign = (_FLOW_PAST if verb in _FLOW_PAST else _FLOW_PRESENT)[verb]
            if bank and note:
                account = _SIDE_ACCOUNT.fullmatch(note)
                if account is None or account['account'] != place or preposition != ('into' if sign > 0 else 'from'):
                    return None
                possessor = note.split()[0]
                if pronoun and possessor != pronoun:
                    return None
                pronoun = possessor
            elif note:
                if (_BAD_ITEM.search(note) or _NOTE_SCOPE.search(note) or _SIDE_ACCOUNT.search(note)
                        or _NOTE_MONEY.search(note)):
                    return None
                if preposition not in (('on', 'for') if sign < 0 else ('for', 'from', 'as', 'on')):
                    return None
            n += 1
            value += sign * _cash(flow['money'])
            if value < 0:
                return None
    if n < 2 or not _person_ok(owner, pronoun, asked):
        return None
    return 'other_cash_sequence_account' if bank else 'other_cash_sequence_wallet', value, 'dollars'


_WAIT = re.compile(rf'(?:stops|stopped|waits|waited|rests|rested|pauses|paused) for (?P<duration>{_TIME})(?: at (?:a|the) (?:station|rest stop|gas station))?(?: to (?:rest|refuel|eat lunch))?')
_WAIT_BREAK = re.compile(r'(?:(?:stops|stopped) for|(?:takes|took)) (?:a |an |another )?(?P<n>[0-9]+(?:\.[0-9]+)?)[ -](?P<u>second|minute|hour)(?:s)? (?:break|rest|stop)')
_WAIT_CUE = re.compile(r'\b(?:stops?|stopped|waits?|waited|rests?|rested|pauses?|paused|break|layover)\b')
_STOP_LINK = re.compile(r',? and (?=(?:then |it |the [a-z]+ )?(?:stops|stopped|waits|waited|rests|rested|takes|took)\b)|\. (?:after the (?:break|stop|rest), |after that, |finally, )')
_STOP_SPEED = re.compile(rf'what (?:is|was) (?:the|(?P<possessor>its|his|her)|(?P<owner>{_SUBJ})\'s) average (?P<mode>moving )?speed(?:,? in (?P<before>{_RATE}),?)?(?: of (?P<of>the {_SUBJ}|[a-z]{{2,18}}))?(?: (?:for|over|during) the (?P<entire>entire|whole) (?:trip|journey))?(?: in (?P<after>{_RATE}))?(?:,? (?P<count>including|excluding|not including) (?:the |all )?(?:stops?|waits?|breaks?))?\?')
_STOP_DURATION = re.compile(rf'(?:what (?:is|was) (?:the|its) (?:total )?(?P<mode>elapsed |moving |driving )?(?:travel )?time(?: of (?P<subject>the {_SUBJ}|[a-z]{{2,18}}))?|how (?:many (?P<units>hours|minutes|seconds)|long) (?:did|does|will) (?P<actor>it|he|she|the {_SUBJ}|[a-z]{{2,18}}) (?P<verb>take|travel|drive|move)(?: (?:for|to complete) the (?P<entire>entire|whole) (?:trip|journey)| in total)?)' rf'(?: in (?P<out>hours|minutes|seconds))?(?:,? (?P<count>including|excluding|not including) (?:the |all )?(?:stops?|waits?|breaks?))?\?')
_SECONDS = {'hours': 3600, 'minutes': 60, 'seconds': 1}
_ROUND_DISTANCE = re.compile(
    rf'a (?P<vehicle>{_SUBJ}) travels from (?P<a>city [a-z]) to (?P<b>city [a-z]) at an average speed of '
    rf'(?P<v>{_N}) ?(?P<u>{_RATE})\. on the way back, (?:it|the (?P=vehicle)) '
    rf'(?:encounters traffic and its average speed is reduced to|travels at an average speed of) (?P<w>{_N}) '
    rf'(?P<other>{_RATE}) for the same distance\. if the round trip between (?P=a) and (?P=b) took '
    rf'(?P<elapsed>{_TIME}), what is the distance between the two cities(?: in (?P<out>{_DIST}))?'
    rf'(?: \(assume the distance is the same in both directions\))?\?'
)
_POINT = r'(?:(?:point|city|station|town) )?[a-z]'
_ROUTE_RATE = re.compile(
    rf'a (?P<role>cyclist|runner|{_SUBJ}) (?:goes|travels) from (?P<a>{_POINT}) to (?P<b>{_POINT}), '
    rf'which is (?P<d>{_N}) ?(?P<du>{_DIST}) away, at (?:a speed of )?(?P<v>{_N}) ?(?P<u>{_RATE})\. '
    rf'(?P<back>it|he|she|the (?P=role)) returns to (?P=a) (?:using|along) the same (?:route|path),? '
    rf'at (?:a speed of )?(?P<w>{_N}) ?(?P<other>{_RATE})'
)
_ROUTE_TIME = re.compile(
    rf'a (?P<role>{_SUBJ}) (?:traveling|travelling) from (?P<a>{_POINT}) to (?P<b>{_POINT}) takes '
    rf'(?P<outward>{_TIME}) to cover (?:a distance of )?(?P<d>{_N}) ?(?P<du>{_DIST})\. '
    rf'(?P<back>it|the (?P=role)) returns from (?P=b) to (?P=a), taking (?P<homeward>{_TIME}) '
    rf'to cover the same distance'
)
_ROUTE_COVER = re.compile(
    rf'(?P<name>{_ACTOR}) covers (?:a distance of )?(?P<d>{_N}) ?(?P<du>{_DIST}) from '
    rf'(?P<a>{_POINT}) to (?P<b>{_POINT}) in (?P<outward>{_TIME})\. '
    rf'(?P<back>he|she|(?P=name)) covers the same distance in (?P<homeward>{_TIME}) '
    rf'while returning(?: back)? to (?P=a)'
)
_ROUTE_AVERAGE = re.compile(
    rf'what (?:is|was) (?:the|(?P<possessor>its|his|her)) average speed'
    rf'(?: of (?P<asked>(?:the )?{_SUBJ}|{_ACTOR}))?'
    rf'(?: (?:for|during|over) the (?:whole|entire) (?:trip|journey|travel))?'
    rf'(?: in (?P<unit>{_RATE}))?\?'
)


def _wait(text):
    if match := _WAIT.fullmatch(text):
        return _duration(match['duration'])
    if match := _WAIT_BREAK.fullmatch(text):
        return _duration(f'{match["n"]} {match["u"]}')
    return None


def _stop_sequence(question):
    low = question.lower()
    split = _ASK_CUE.search(low)
    if split is None:
        return None
    ask = low[split.end():]
    speed = _STOP_SPEED.fullmatch(ask)
    elapsed = _STOP_DURATION.fullmatch(ask) if speed is None else None
    if not (target := speed or elapsed):
        return None
    fields = target.groupdict()
    count = fields['count']
    mode = (fields['mode'] or '').strip()
    motion = 'drive' if mode == 'driving' or fields.get('verb') == 'drive' else None
    moving = bool(motion) or mode == 'moving' or fields.get('verb') == 'move' or count in ('excluding', 'not including')
    including = mode == 'elapsed' or count == 'including' or fields.get('entire') is not None and not moving
    if not (moving or including) or moving and (mode == 'elapsed' or count == 'including'):
        return None
    if not (given := _PREFIX.fullmatch(low[:split.start()])):
        return None
    if any(not _subject(given, fields.get(k)) for k in ('owner', 'of', 'subject', 'actor', 'possessor')):
        return None
    if given['name'] and given['name'] in ('he', 'she', 'it', 'they'):
        return None
    parts = [part for fragment in _STOP_LINK.split(given['rest']) for part in _SEGMENT_SPLIT.split(fragment)]
    moves, waits = [], []
    pronoun = {'his': 'he', 'her': 'she', 'its': 'it'}.get(fields.get('possessor'), fields.get('actor'))
    if pronoun not in ('he', 'she', 'it'):
        pronoun = None
    for i, part in enumerate(parts):
        if i:
            part = re.sub(r'^(?:then,? |after the (?:break|stop|rest), )', '', part)
            if prefix := re.match(r'^(it|he|she) ', part):
                current = prefix[1]
                if not _subject(given, current) or pronoun is not None and current != pronoun:
                    return None
                pronoun = current
                part = part[prefix.end():]
            if given['vehicle']:
                part = part.removeprefix('the ' + given['vehicle'] + ' ')
            else:
                part = part.removeprefix(given['name'] + ' ')
            part = re.sub(r'^(?:then,? |after the (?:break|stop|rest), |(?:slows down|speeds up) to )', '', part)
        if wait := _wait(part):
            if not moves or i == len(parts)-1 and count != 'including':
                return None  # No silently inferred pre-departure or post-arrival wait.
            waits.append(wait[0])
        elif leg := _leg(part):
            if motion and _motion_type(part) != motion:
                return None
            moves.append(leg)
        else:
            return None
    if len(moves) < 2 or not waits:
        return None
    duration = sum(leg[1] for leg in moves) + (0 if moving else sum(waits))
    if speed:
        units = {leg[2] for leg in moves}
        if len(units) != 1 or fields['before'] and fields['after']:
            return None
        unit = units.pop()
        explicit = fields['before'] or fields['after']
        if explicit and _unit(explicit) != unit or not explicit and any(leg[3] != 'hour' for leg in moves):
            return None
        return 'other_stop_moving_speed' if moving else 'other_stop_elapsed_speed', sum(leg[0] for leg in moves)/duration, unit+'/hour'
    if fields['units'] and fields['out']:
        return None
    unit = fields['units'] or fields['out']
    if not unit:
        return None  # A bare elapsed-time number does not identify its unit.
    return 'other_stop_moving_time' if moving else 'other_stop_elapsed_time', duration * 3600/_SECONDS[unit], unit

def _round_distance(question):
    if (m := _ROUND_DISTANCE.fullmatch(question)) is None or m['a'] == m['b']:
        return None
    u, v = _unit(m['u']), _unit(m['other'])
    t = _duration(m['elapsed'])
    first, second = F(m['v']), F(m['w'])
    if (not u or u != v or m['out'] and _unit(m['out']) != u
            or t is None or first <= 0 or second <= 0):
        return None
    return 'other_return_route_distance', t[0] / (1/first + 1/second), u

def _round_average(question):
    premise, sep, ask = question.rpartition('. ')
    if not sep or not (target := _ROUTE_AVERAGE.fullmatch(ask)):
        return None
    route = _ROUTE_RATE.fullmatch(premise) or _ROUTE_TIME.fullmatch(premise) or _ROUTE_COVER.fullmatch(premise)
    if route is None or route['a'] == route['b']:
        return None
    data = route.groupdict()
    role, name = data.get('role'), data.get('name')
    people = name is not None or role in ('cyclist', 'runner')
    pronouns = ('he', 'she') if people else ('it',)
    actor = name or f'the {role}'
    if data['back'] not in (*pronouns, actor) or target['asked'] not in (None, actor):
        return None
    possessor = {'his': 'he', 'her': 'she', 'its': 'it'}.get(target['possessor'])
    if possessor is not None and (possessor not in pronouns or data['back'] in pronouns and data['back'] != possessor):
        return None
    unit, distance = _unit(data['du']), F(data['d'])
    if not unit or distance <= 0 or target['unit'] and _unit(target['unit']) != unit:
        return None
    if data.get('v'):
        x, y = F(data['v']), F(data['w'])
        if x <= 0 or y <= 0 or _unit(data['u']) != unit or _unit(data['other']) != unit:
            return None
        return 'other_return_route_average_speed', 2 / (1/x + 1/y), unit+'/hour'
    out, back = _duration(data['outward']), _duration(data['homeward'])
    if not out or not back or not target['unit'] and (out[1] != 'hour' or back[1] != 'hour'):
        return None
    return 'other_return_route_average_speed', 2*distance / (out[0] + back[0]), unit+'/hour'




def sequence_claim(question):
    """Derive a scalar solely from a fully described cash or travel chronology."""
    low = question.lower()
    if ('$' in low or 'dollar' in low) and (cash := _cash_sequence(low)):
        return cash
    if 'for the same distance' in low and 'round trip' in low and (trip := _round_distance(low)):
        return trip
    if any(cue in low for cue in ('same route', 'same path', 'same distance')) and (trip := _round_average(low)):
        return trip
    if _WAIT_CUE.search(low):
        return _stop_sequence(low)
    return None


def sequence_evidence(question, response):
    if not (claim := sequence_claim(question)):
        return None
    family, expected, unit = claim
    outcome = extended_numeric_return(response)
    if not isinstance(outcome, NumericReturn):
        return family, 'unsupported_return'
    if _equals(outcome.actual, outcome.ideal, expected):
        return family, 'computed_agreement' if outcome.computed else 'literal_agreement'
    if outcome.ideal == expected or outcome.actual == float(expected) or _rounding_compatible(outcome.actual, outcome.ideal, expected):
        return family, 'precision_ambiguous'
    if unit == 'dollars' and _equals(outcome.actual, outcome.ideal, expected*100):
        return family, 'unit_ambiguous'
    return family, 'reject'


def refine_sequences(document, before):
    """Permit chronological evidence only after the isolated frozen overlay abstains."""
    if before != ('no_closed_contract', 'unresolved'):
        return before
    question, response = unpack(document)
    result = sequence_evidence(norm(question), response)
    if result and result[1] in ('computed_agreement', 'literal_agreement', 'reject'):
        return result
    return before
