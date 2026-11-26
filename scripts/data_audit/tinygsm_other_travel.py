"""Travel and work-rate contracts with bound quantities and no inferred stop durations."""

from fractions import Fraction as F
import re


_N = r'[0-9]{1,7}(?:\.[0-9]{1,4})?'
_WORDED = {'a': 1, 'an': 1, 'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5,
           'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10, 'eleven': 11, 'twelve': 12}
_T = rf'(?:{_N}|{"|".join(_WORDED)})'
_DIST = r'miles?|mi|kilometers?|kilometres?|km'
_RATE = rf'(?:mph|km/(?:hours?|hrs?|h)|miles?/(?:hours?|hrs?|h)|(?:{_DIST}) per hour(?: \((?:mph|km/h)\))?)'
_TIME = rf'(?:the (?:first|next|last|second|third) )?(?:another |an additional )?(?:{_T} (?:more |additional )?)?(?:hours?|minutes?|seconds?)(?:(?: and)? {_T} minutes?)?'
_SUBJ = r'(?:car|train|bus|truck|bicycle|bike|plane|airplane|motorcycle|boat|cyclist|runner)'
_VERB = r'(?:travels|traveled|travelled|drives|drove|goes|went|moves|walks|walked|runs|ran|jogs|jogged|covers|covered|cycles|cycled|rides|rode)'
_SPECIFIC_MOTION = {'walk': ('walks', 'walked'), 'run': ('runs', 'ran', 'jogs', 'jogged'),
                    'drive': ('drives', 'drove', 'driving'),
                    'ride': ('rides', 'rode')}
_MOTION_BY_VERB = {verb: mode for mode, verbs in _SPECIFIC_MOTION.items() for verb in verbs}
_CONTINUATION = re.compile(r'^(?:continues|slows down to|speeds up to|accelerates to|reduces its speed to) ')
_ELIDED_MOTION = re.compile(r'^(?:at |for |another |a distance of |[0-9])')
_PREFIX = re.compile(rf'(?:(?:a|the|an) (?P<vehicle>{_SUBJ})|(?P<name>[a-z]{{2,18}})) (?P<rest>.+)')
_DUR = re.compile(rf'(?P<head>{_T})? ?(?:(?:more|additional) )?(?P<unit>hours?|minutes?|seconds?)(?: (?:and )?(?P<extra>{_T}) minutes?)?')
_INTRO = rf'(?:(?:{_VERB}|(?:is|was) (?:traveling|travelling|driving|moving)) )?(?:at )?(?:(?:a |an )?(?:(?:average|constant) )?(?:speed|rate) of )?'
_SPEED_TIME = re.compile(rf'{_INTRO}(?P<r>{_N}) ?(?P<ru>{_RATE}) for (?P<t>{_TIME})')
_TAKES_TIME = re.compile(rf'(?:traveling|travelling|driving) (?:(?:at )(?:(?:a |an )?(?:(?:average|constant) )?(?:speed|rate) of )?)?(?P<r>{_N}) ?(?P<ru>{_RATE}) takes (?P<t>{_TIME}) to (?:reach its destination|complete (?:the|its) (?:trip|journey))')
_TIME_SPEED = re.compile(rf'(?:{_VERB} )?(?:for )?(?P<t>{_TIME}) at (?:(?:a |an )?(?:(?:average|constant) )?(?:speed|rate) of )?(?P<r>{_N}) ?(?P<ru>{_RATE})')
_DIST_TIME = re.compile(rf'(?:{_VERB} )?(?:a distance of |another )?(?P<d>{_T}) ?(?P<du>{_DIST}) (?:in|during) (?P<t>{_TIME})')
_DIST_SPEED = re.compile(rf'(?:{_VERB} )?(?:a distance of |another )?(?P<d>{_N}) ?(?P<du>{_DIST}) at (?:(?:a |an )?(?:(?:average|constant) )?(?:speed|rate) of )?(?P<r>{_N}) ?(?P<ru>{_RATE})')
_GIVEN_SPEED = re.compile(rf'{_INTRO}(?P<r>{_N}) ?(?P<ru>{_RATE})')
_SEGMENT_SPLIT = re.compile(r',? (?:and )?then,? |\. (?:it )?then,? |\. (?=(?:it |the )[a-z]+ )|, (?:and )?(?=[0-9]+ ?(?:mph|km/h))')
_ASK_CUE = re.compile(r'[.,] (?=(?:what|how|if it|at (?:the |this )?same|assuming)\b)')
_SPEED = re.compile(rf'what (?:is|was) (?:(?:the )?(?:average )?speed(?: of (?P<subject>the {_SUBJ}|[a-z]{{2,18}}))?|(?P<possessor>its|his|her|[a-z]{{2,18}}\'s|the {_SUBJ}\'s) (?:average )?speed)(?: for (?:the )?(?:entire|whole) (?:trip|journey))?(?:,? in (?P<rate>{_RATE}))?\?')
_DISTANCE = re.compile(rf'how (?P<unit>far|many (?:{_DIST})) (?:will|can|does|did|would) (?P<subject>it|he|she|the {_SUBJ}|[a-z]{{2,18}}) (?P<motion>travel|go|drive|run|walk|ride|cover)(?: in (?P<time>{_TIME}))?(?: in total| altogether)?\?')
_TIME_ASK = re.compile(rf'how long (?:will|would|does|did) it take(?: (?P<subject>him|her|the {_SUBJ}|[a-z]{{2,18}}))? to (?P<motion>travel|cover|drive|run|walk|go) (?:a distance of |(?P<additional>an additional) )?(?P<d>{_T}) ?(?P<unit>{_DIST})(?: in (?P<timeunit>hours|minutes|seconds))?\?')
_TOTAL = re.compile(rf'what (?:is|was) (?:the|its) total distance (?:traveled|travelled|covered)(?: by (?P<subject>the {_SUBJ}|[a-z]{{2,18}}))?(?: in (?P<unit>{_DIST}))?\?')
_DISTANCE_IF = re.compile(rf'if it (?:travels|continues|drives) for (?P<time>{_TIME}), (?P<ask>how .+\?)')
_SAME = re.compile(r'^(?:if it (?:maintains|(?P<continues>continues at)|travels at|keeps) (?:the|this) same speed|at (?:the |this )?same speed|assuming (?:it maintains )?(?:the )?same speed), ')
_WORK = re.compile(rf'(?:a|the) (?P<tool>printer|photocopier|copier|machine|factory) (?:can )?(?P<verb>print|prints|produce|produces|copy|copies) (?P<count>{_N}) (?P<item>pages|copies|units)(?: of (?:a|the) product)? (?:(?:in|per) (?P<time>{_TIME}))\. (?P<ask>.+\?)')
_WORK_TIME = re.compile(rf'how long (?:will|would|does) it take to (?P<verb>print|produce|copy) (?P<count>{_N}) (?P<item>pages|copies|units)\?')
_WORK_ITEMS = re.compile(rf'how many (?P<item>pages|copies|units) can (?:it|the (?P<tool>printer|photocopier|copier|machine|factory)) (?P<verb>print|produce|copy) in (?P<time>{_TIME})\?')


def _n(text):
    return F(_WORDED.get(text, text))


def _approximate_hours(hours):
    # Common decimal-hour conversions provide abstention alternatives, never agreement.
    if (hours * 100).denominator == 1:
        return ()
    return tuple(dict.fromkeys(rounded for n in range(2, 7) if 0 < (rounded := round(hours, n)) != hours))


def _unit(text):
    if text.startswith(('km', 'kilo')):
        return 'km' if '(mph)' not in text else None
    return 'mi' if '(km/h)' not in text else None


def _duration(text):
    qualifier = re.match(r'^(?:the (?:first|next|last|second|third) |another |an additional )', text)
    if qualifier:
        text = text[qualifier.end():]
    m = _DUR.fullmatch(text)
    if (m is None or m['head'] is None and not qualifier
            or m['head'] is None and m['unit'].endswith('s')
            or m['extra'] and not m['unit'].startswith('hour')):
        return None
    unit = m['unit'].rstrip('s')
    size = {'hour': 3600, 'minute': 60, 'second': 1}[unit]
    amount = _n(m['head'] or 'one') * size + (_n(m['extra']) * 60 if m['extra'] else 0)
    return (amount / 3600, unit) if amount > 0 else None


def _subject(given, asked):
    if asked is None:
        return True
    if given['vehicle']:
        return asked.removeprefix('the ').removesuffix("'s") in (given['vehicle'], 'it', 'its')
    return asked.removesuffix("'s") in (given['name'], 'he', 'she', 'his', 'her', 'him')



def _motion_type(text):
    text = text.removeprefix('is ').removeprefix('was ')
    return _MOTION_BY_VERB.get(text.partition(' ')[0])

def _leg(text):
    match = (_SPEED_TIME.fullmatch(text) or _TIME_SPEED.fullmatch(text) or _TAKES_TIME.fullmatch(text)
             or _DIST_TIME.fullmatch(text) or _DIST_SPEED.fullmatch(text))
    if match is None:
        return None
    data = match.groupdict()
    du, ru = (_unit(data[k]) if data.get(k) else None for k in ('du', 'ru'))
    if (data.get('du') and not du) or (data.get('ru') and not ru) or (du and ru and du != ru):
        return None
    duration = _duration(data['t']) if data.get('t') else None
    if data.get('t') and duration is None:
        return None
    d = _n(data['d']) if data.get('d') else None
    r = _n(data['r']) if data.get('r') else None
    if (d is not None and d <= 0) or (r is not None and r <= 0):
        return None
    t, tu = duration or (d / r, 'hour')
    return d if d is not None else r*t, t, du or ru, tu


def _work_claim(q):
    if (given := _WORK.fullmatch(q)) is None or (dt := _duration(given['time'])) is None:
        return None
    t, scale = dt
    verb = {'print': 'print', 'prints': 'print', 'produce': 'produce', 'produces': 'produce',
            'copy': 'copy', 'copies': 'copy'}[given['verb']]
    rate = F(given['count']) / t
    if rate <= 0 or F(given['count']).denominator != 1:
        return None
    if (ask := _WORK_TIME.fullmatch(given['ask'])) and ask['item'] == given['item'] and ask['verb'] == verb:
        if F(ask['count']) <= 0 or F(ask['count']).denominator != 1:
            return None
        value = F(ask['count']) / rate * {'hour': 1, 'minute': 60, 'second': 3600}[scale]
        family = 'other_work_duration'
        return family, value, (scale, False), False, ()
    if ((ask := _WORK_ITEMS.fullmatch(given['ask'])) and ask['item'] == given['item']
            and ask['tool'] in (None, given['tool']) and ask['verb'] == verb):
        target = _duration(ask['time'])
        if target and (value := target[0] * rate).denominator == 1:
            return 'other_work_output', value, given['item'], True, ()
    return None


def travel_claim(question):
    """Return a closed kinetic/work-rate target plus any rounding alternatives."""
    low = question.lower()
    if any(word in low for word in ('print', 'photocopier', 'factory', 'copier', 'machine')):
        work = _work_claim(low)
        if work is not None:
            return work
    if not any(word in low for word in ('mile', 'kilomet', ' km', 'km/', 'mph')):
        return None
    conditional = low.startswith('if ')
    low = low.removeprefix('if ')
    if not (split := _ASK_CUE.search(low)) or ((split[0] == ', ') != conditional):
        return None
    premise, ask = low[:split.start()], low[split.end():]
    if not (given := _PREFIX.fullmatch(premise)):
        return None
    text = given['rest']
    same = _SAME.match(ask)
    if same:
        ask = ask[same.end():]
    duration_if = _DISTANCE_IF.fullmatch(ask)
    if duration_if:
        ask = duration_if['ask']
    labels = (_SPEED.fullmatch(ask), _DISTANCE.fullmatch(ask), _TIME_ASK.fullmatch(ask), _TOTAL.fullmatch(ask))
    kind = next((k for k, m in enumerate(labels) if m), None)
    if kind is None or (duration_if and kind != 1):
        return None
    target = labels[kind].groupdict()
    if kind == 2 and same and same['continues'] and not target['additional']:
        return None  # The requested path might include the first leg or start after it.
    if not _subject(given, target.get('subject')) or not _subject(given, target.get('possessor')):
        return None
    groups = _SEGMENT_SPLIT.split(text)
    if len(groups) > 6:
        return None
    legs = []
    motions = []
    for j, group in enumerate(groups):
        if j:
            group = group.removeprefix('it ')
            if given['vehicle']:
                group = group.removeprefix('the ' + given['vehicle'] + ' ')
            group = _CONTINUATION.sub('', group)
        if (leg := _leg(group)) is None:
            break
        legs.append(leg)
        mode = _motion_type(group)
        if mode is None and motions and _ELIDED_MOTION.match(group):
            # A numeric or prepositional fragment supplies only a new rate,
            # distance or duration. It has no replacement motion predicate.
            mode = motions[-1]
        motions.append(mode)
    complete = len(legs) == len(groups)
    if complete:
        units = {leg[2] for leg in legs}
        if len(units) != 1:
            return None
        unit = units.pop()
        total_dist = sum(leg[0] for leg in legs)
        total_time = sum(leg[1] for leg in legs)
        if kind == 0 and not same:
            if len(legs) > 1 and 'average speed' not in ask:
                return None  # No single instantaneous speed for unequal stages.
            if target['rate'] and _unit(target['rate']) != unit:
                return None
            if target['rate'] is None and any(leg[3] != 'hour' for leg in legs):
                return None  # The speed unit would not be uniquely implied.
            approximate = (tuple(total_dist / h for h in _approximate_hours(total_time))
                           if len(legs) == 1 and _DIST_TIME.fullmatch(text) else ())
            return 'other_travel_average_speed', total_dist / total_time, unit + '/hour', False, approximate
        rate = total_dist / total_time if len(legs) == 1 and same and _DIST_TIME.fullmatch(text) else None
    elif len(groups) == 1 and (direct := _GIVEN_SPEED.fullmatch(text)):
        unit, rate = _unit(direct['ru']), _n(direct['r'])
        if not unit or rate <= 0:
            return None
    else:
        return None
    if target.get('unit') and target['unit'] != 'far' and _unit(target['unit'].removeprefix('many ')) != unit:
        return None
    motion = target.get('motion')
    specific = motion in _SPECIFIC_MOTION
    if specific and (kind == 2 or kind == 1 and (target['time'] or duration_if)) and _motion_type(text) != motion:
        return None
    if kind == 2 and rate:
        scale = target['timeunit'] or 'hours'
        d = _n(target['d'])
        if d > 0:
            return ('other_travel_duration', d / rate * {'hours': 1, 'minutes': 60, 'seconds': 3600}[scale],
                    (scale.rstrip('s'), target['timeunit'] is not None), False, ())
    if kind in (1, 3):
        duration = target.get('time') or (duration_if['time'] if duration_if else None)
        if duration:
            if rate and not (duration_if and target['time']) and (dt := _duration(duration)):
                approximate = tuple(rate*h for h in _approximate_hours(dt[0]))
                return 'other_travel_distance', rate * dt[0], unit, False, approximate
        elif complete and not same:
            if specific:
                if None in motions or motion not in motions:
                    return None
                distances = [leg[0] for leg, mode in zip(legs, motions) if mode == motion]
                if len(distances) != len(legs):
                    return 'other_travel_distance', sum(distances), unit, False, ()
            approximate = (tuple(total_dist / total_time * h for h in _approximate_hours(total_time))
                           if len(legs) == 1 and (_SPEED_TIME.fullmatch(text) or _TIME_SPEED.fullmatch(text)
                                                  or _TAKES_TIME.fullmatch(text)) else ())
            return 'other_travel_distance', total_dist, unit, False, approximate
    return None
