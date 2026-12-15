"""Exact completion times for the same task with explicitly supplied solo rates."""

import re
from fractions import Fraction as F

from scripts.data_audit.tinygsm_quantity_proofs import (
    _equals,
    _rounding_compatible,
    compare_quantity_return,
)
from scripts.data_audit.tinygsm_source_proofs import norm, unpack
from scripts.data_audit.tinygsm_static_numeric import numeric_return
from scripts.data_audit.tinygsm_static_other import (
    NumericReturn,
    extended_numeric_return,
)

_N = r'[0-9]{1,5}(?:\.[0-9]{1,4})?'
_T = r'hours?|minutes?|seconds?|days?'
_UNITS = {'second': F(1), 'minute': F(60), 'hour': F(3600), 'day': F(86400)}
_NAME = r"(?!(?:i|you|he|she|it|we|they|me|him|her|us|them|one|both|someone|anyone|another)\b)(?:[a-z][a-z]+(?:'s (?:father|mother|brother|sister))?|[a-z])"
_ROLE = r'painter|worker|construction worker|mower|gardener|woman|man'
_ACTION = r'paint|mow|build|complete|finish|do'
_OBJECT = r'room|fence|wall|house|lawn|field|job|project|task'
_GIVEN = re.compile(rf'(?P<actor>{_NAME}|a (?:{_ROLE})|another (?:{_ROLE})|(?:his|her) (?:friend|brother|sister|assistant)(?:,? {_NAME},?)?) (?:can )?(?P<action>{_ACTION}) (?P<ref>a|the|the same) (?P<object>{_OBJECT})(?: alone| by (?:himself|herself))? in (?P<n>{_N}) (?P<u>{_T})(?: alone| by (?:himself|herself))?')
_CONTEXT = re.compile(rf'(?P<a>{_NAME}) and (?P<b>{_NAME}) (?:are|want to|have to) (?P<motion>painting|mowing|building|paint|mow|build) (?:a|the) (?P<object>{_OBJECT})')
_PAIR = re.compile(r'\. |,? (?:and|while|whereas|but) (?=\S)')
_PREFIX = re.compile(r'^(?:if they (?:both )?work together(?: to (?:paint|mow|build|complete|finish|do) the [a-z]+)?,? |working together, )')
_ASK_START = re.compile(r'[.,] (?=(?:how |what is |if they (?:both )?work together|working together, how ))')
_ASK = re.compile(rf'how (?:(?:long|much time)|many (?P<unit>{_T})) (?:will|would|does) it take(?: (?:for )?(?:them|both of them))?(?P<work> working together)?(?: to (?:(?:finish|complete) )?(?P<action>{_ACTION}|painting|mowing|building) (?:the(?: same)? )(?P<object>{_OBJECT}))?(?P<joint> together| if they (?:both )?work(?:ed)? together| working together)?\?')
_DEPART = re.compile(rf'they (?:both )?work together for (?P<overlap>{_N}) (?P<unit>{_T})(?: and then|, then) (?P<leaver>{_NAME}) leaves(?: and (?P<continues>{_NAME}) continues alone)?')
_DEPART_START = re.compile(rf'they start (?P<motion>working|painting|mowing|building) (?:the (?P<object>{_OBJECT}) )?together, but after (?P<overlap>{_N}) (?P<unit>{_T}), (?P<leaver>{_NAME}) has to leave')
_BREAK = re.compile(rf'if they both start (?P<motion>painting|mowing|building)(?: at (?:[1-9]|1[0-2])(?::[0-5][0-9])? (?:a\.m\.|p\.m\.|am|pm))?, and (?P<worker>{_NAME}) takes a break of (?P<len>{_N}) (?P<break_unit>{_T}) after (?P=motion) for (?P<at>{_N}) (?P<unit>{_T})')
_REMAIN = re.compile(rf'how (?:long|many (?P<unit>{_T})) (?:will|does|would) it take(?: for)? (?P<worker>{_NAME}) to finish(?: (?P<motion>painting|mowing|building))? (?:the (?:rest of the )?(?P<object>{_OBJECT}))(?: (?:by (?:himself|herself)|alone))?\?')
_ELAPSED = re.compile(rf'how many (?P<unit>{_T}) (?:will|does|did) (?:the (?:entire |whole )?(?:job|task|project)|it) take (?:in total|from (?:the )?start to finish)\?')
_MOTION = {'painting': 'paint', 'mowing': 'mow', 'building': 'build'}


def _task_kind(action, obj):
    return action in ('complete', 'finish', 'do') and obj in ('job', 'project', 'task') or (
        action == 'mow' and obj in ('lawn', 'field') or action in ('paint', 'build') and obj in ('room', 'house', 'wall', 'fence'))


def _duration(n, unit):
    return F(n) * _UNITS[unit.rstrip('s')]


def _request_unit(request, a, b, *extra):
    units = {value.rstrip('s') for value in (a, b, *extra)}
    if request is None and len(units) != 1:
        return None
    unit = request.rstrip('s') if request else next(iter(units))
    if 'day' in units | {unit} and units | {unit} != {'day'}:
        return None  # An unspecified workday is not a 24-hour shift.
    return unit


def joint_work_scope(question):
    """Return a claim with a diagnostic stage for the measured cue group."""
    q = norm(question).lower()
    pivot = _ASK_START.search(q)
    if pivot is None:
        return None, 'unsupported_ask'
    head, ask = q[:pivot.start()], q[pivot.end():]
    joint = _PREFIX.match(ask)
    if joint:
        # If the conditional names a task, it must agree with the bound task.
        ask = ask[joint.end():]
    context = None
    first, sep, rest = head.partition('. ')
    if sep and (setting := _CONTEXT.fullmatch(first)):
        context, head = setting, rest
    head = head.removeprefix('if ')
    pieces = _PAIR.split(head)
    departure = None
    before_break = None
    if '. if they both start ' in head:
        before_rates, _, suffix = head.partition('. if they both start ')
        if before_break := _BREAK.fullmatch('if they both start ' + suffix):
            pieces = _PAIR.split(before_rates)
    if len(pieces) > 2:
        # A departure sentence is kept intact: its `and then` is not a rate separator.
        leading = _PAIR.split(head, maxsplit=2)
        if len(leading) == 3:
            departure = _DEPART.fullmatch(leading[-1]) or _DEPART_START.fullmatch(leading[-1])
            if departure:
                pieces = leading[:2]
    if len(pieces) != 2:
        return None, 'unsupported_schedule_or_premise'
    a, b = map(_GIVEN.fullmatch, pieces)
    if not a or not b:
        return None, 'unparsed_solo_rate_or_actor'
    action, obj = a['action'], a['object']
    if (a['actor'] == b['actor'] or a['actor'].startswith(('his ', 'her ', 'another '))
            or b['object'] != obj or b['action'] != action or b['ref'] == 'a'
            or not _task_kind(action, obj)
            or context and (context['object'] != obj or _MOTION.get(context['motion'], context['motion']) != action
                            or {context['a'], context['b']} != {a['actor'], b['actor']})):
        return None, 'unbound_same_task_or_worker'
    if b['actor'].startswith(('his ', 'her ')) and (
        a['actor'].startswith('a ') or "'s " in a['actor'] or b['actor'].rstrip(',').endswith(' ' + a['actor'])
    ):
        return None, 'unbound_same_task_or_worker'
    if joint and ' to ' in joint[0] and not joint[0].rstrip(' ,').endswith(f' to {action} the {obj}'):
        return None, 'unbound_same_task_or_worker'
    x, y = (_duration(m['n'], m['u']) for m in (a,b))
    if not x or not y:
        return None, 'rate_or_time_nonpositive'
    total = 1/x + 1/y
    if departure:
        remain = _REMAIN.fullmatch(ask)
        elapsed = _ELAPSED.fullmatch(ask) if not remain else None
        if not remain and not elapsed:
            return None, 'unsupported_ask'
        actors = {a['actor']:1/x, b['actor']:1/y}
        if departure['leaver'] not in actors:
            return None, 'unbound_same_task_or_worker'
        survivor = next(n for n in actors if n != departure['leaver'])
        schedule = departure.groupdict()
        if (schedule.get('continues') not in (None, survivor) or schedule.get('object') not in (None, obj)
                or _MOTION.get(schedule.get('motion'), action) != action
                or remain and (remain['worker'] != survivor or remain['object'] != obj
                               or _MOTION.get(remain['motion'], action) != action)):
            return None, 'unbound_same_task_or_worker'
        overlap = _duration(departure['overlap'], departure['unit'])
        remaining = 1 - total * overlap
        if overlap <= 0 or remaining <= 0:
            return None, 'departure_not_before_completion'
        unit = _request_unit((remain or elapsed)['unit'], a['u'], b['u'], departure['unit'])
        value = remaining/actors[survivor] + (overlap if elapsed else 0)
        family = 'other_joint_work_elapsed' if elapsed else 'other_joint_work_remaining'
    else:
        target = _ASK.fullmatch(ask)
        if not target or not (joint or target['joint'] or target['work']):
            return None, 'unsupported_ask'
        requested = _MOTION.get(target['action'], target['action'])
        if target['object'] is not None and (target['object'] != obj or requested not in (action,'finish','complete','do')):
            return None, 'unbound_same_task_or_worker'
        unit = _request_unit(target['unit'], a['u'], b['u'])
        if before_break:
            if before_break['worker'] not in (a['actor'], b['actor']) or _MOTION[before_break['motion']] != action:
                return None, 'unbound_same_task_or_worker'
            at = _duration(before_break['at'], before_break['unit'])
            if _request_unit('hour', a['u'], b['u'], before_break['unit'], before_break['break_unit']) is None:
                return None, 'implicit_incompatible_time_units'
            if 1/total > at or F(before_break['len']) <= 0:
                return None, 'break_precedes_completion'
        value, family = 1/total, 'other_joint_work_simultaneous'
        if before_break:
            family = 'other_joint_work_finishes_before_break'
    if unit is None:
        return None, 'implicit_incompatible_time_units'
    explicit = bool((remain or elapsed)['unit'] if departure else target['unit'])
    alternatives = () if explicit or unit == 'day' else tuple(value/scale for key, scale in _UNITS.items() if key not in ('day', unit))
    return (family, value/_UNITS[unit], alternatives), 'closed'


def joint_work_evidence(question, response):
    contract, reason = joint_work_scope(question)
    if contract is None:
        return None, reason
    family, expected, alternatives = contract
    status = compare_quantity_return(response, expected, discrete=False, alternate_values=alternatives, decimal_truncation=True)
    # A rounded answer in an admissible but unstated unit is not a
    # contradiction. It never earns agreement in the primary unit.
    if (
        status == 'wrong'
        and alternatives
        and (actual := numeric_return(response))
        and any(_rounding_compatible(actual.actual, actual.ideal, value) for value in alternatives)
    ):
        status = 'ambiguous'
    if status == 'unsupported_return':
        actual = extended_numeric_return(response)
        if isinstance(actual, NumericReturn) and _equals(actual.actual, actual.ideal, expected):
            status = 'agreed' if actual.computed else 'literal_agreed'
    return family, status


def refine_joint_work(document, v7_vote):
    if v7_vote != ('no_closed_contract', 'unresolved'):
        return v7_vote
    family, status = joint_work_evidence(*unpack(document))
    mapped = {'agreed': 'computed_agreement', 'literal_agreed': 'literal_agreement', 'wrong': 'reject'}
    if family and status in mapped:
        return family, mapped[status]
    return v7_vote
