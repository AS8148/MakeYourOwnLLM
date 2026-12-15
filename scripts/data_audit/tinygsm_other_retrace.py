"""Additional exact distance/rate contracts for explicitly retraced trips."""
import re
from fractions import Fraction as F

from scripts.data_audit.tinygsm_other_travel import (
    _DIST,
    _N,
    _RATE,
    _TIME,
    _duration,
    _unit,
)
from scripts.data_audit.tinygsm_quantity_proofs import compare_quantity_return
from scripts.data_audit.tinygsm_source_proofs import norm, unpack

_NAME = r'(?!(?:he|she|it|they|you|we)\b)[a-z]{2,20}'
_RATE_WITH_ARTICLE = rf'(?:{_RATE}|(?:{_DIST}) an hour)'
_TIMES = {'hours': 1, 'minutes': 60, 'seconds': 3600}
_POINT = r'[a-z][a-z -]{0,25}'
_ENDS = r'(?:the (?:beach|park|lake|store|mall|office|school|station)|work|home)'
_EQUAL = re.compile(
    rf'(?P<name>{_NAME}) drove (?P<d>{_N}) (?P<du>{_DIST}) at (?P<a>{_N}) (?P<au>{_RATE_WITH_ARTICLE}) '
    rf'(?:but|and then) returned (?:the )?same distance at (?P<b>{_N}) (?P<bu>{_RATE_WITH_ARTICLE})\. '
    rf'what (?:is|was) (?P<holder>his|her|(?P=name)\'s) average speed (?:\(in (?P<unit>{_RATE})\)|in (?P<plain>{_RATE})) '
    rf'(?:for|over|during) the (?:whole|entire) (?:trip|journey)\?'
)
_VISIT = re.compile(
    rf'(?P<name>{_NAME}) drove to (?P<place>{_ENDS}), which was (?P<d>{_N}) (?P<du>{_DIST}) away from '
    rf'(?P<holder>his|her) (?:house|home)\. (?P<actor>he|she|(?P=name)) drove there at (?P<a>{_N}) (?P<au>{_RATE}) '
    rf'and then drove back (?:on|along) the same (?:path|route) at (?P<b>{_N}) (?P<bu>{_RATE})\. '
    rf'how long, in (?P<unit>hours|minutes|seconds), did it take (?P<asked>him|her|(?P=name)) to '
    rf'(?:go|travel|drive) to (?P=place) and back\?'
)
_CHAIN = re.compile(
    rf'(?P<name>{_NAME}) drives at (?:a speed of )?(?P<rate>{_N}) (?P<ru>{_RATE})\. '
    rf'(?P<a>he|she|(?P=name)) drives from (?P<holder>his|her) home to (?P<holder2>his|her) friend\'s house, '
    rf'which is (?P<first>{_N}) (?P<fu>{_DIST}) away, and then drives to the (?P<place>mall|park|store|station|beach), '
    rf'which is another (?P<second>{_N}) (?P<su>{_DIST}) away\. (?P<b>he|she|(?P=name)) spends (?P<wait>{_TIME}) '
    rf'at the (?P=place), and then drives back to (?P<holder3>his|her) home (?:by|along) the same (?:route|path)\. '
    rf'how many (?P<unit>hours|minutes|seconds) does (?P<asked>he|she|(?P=name)) spend '
    rf'(?P<intent>driving in total|on the entire trip including the (?:stop|wait))\?'
)
_FASTER = re.compile(
    rf'a (?:delivery )?(?:truck|car|bus) drives (?P<d>{_N}) (?P<du>{_DIST}) from (?P<a>city [a-z]) to (?P<b>city [a-z])\. '
    rf'it takes (?P<actor>him|her|the driver) (?P<t>{_TIME}) to reach (?P<holder>his|her|the) destination\. '
    rf'if the driver takes the same route to go back, but drives (?P<p>{_N})% faster, how many '
    rf'(?P<unit>hours|minutes|seconds) will it take (?P<asked>him|her|the driver) to return to (?P=a)\?'
)


def _two_leg(m):
    d, a, b = (F(m[k]) for k in ('d','a','b'))
    unit = _unit(m['du'])
    if min(d,a,b)>0 and unit and _unit(m['au']) == _unit(m['bu']) == unit:
        return d, d/a+d/b, unit
    return None


def retrace_claim(question):
    """Return an exact value only with a bound round-trip scope and an explicit output unit."""
    q = norm(question).lower()
    if 'same ' not in q:
        return None
    if m := _EQUAL.fullmatch(q):
        if (trip := _two_leg(m)) and _unit(m['unit'] or m['plain'])==trip[2]:
            return 'other_retrace_average_speed', 2*trip[0]/trip[1]
    elif m := _VISIT.fullmatch(q):
        actor, asked = ('he','him') if m['holder']=='his' else ('she','her')
        if m['actor'] in (actor,m['name']) and m['asked'] in (asked,m['name']) and (trip := _two_leg(m)):
            return 'other_retrace_elapsed', trip[1]*_TIMES[m['unit']]
    elif m := _CHAIN.fullmatch(q):
        if m['holder'] != m['holder2'] or m['holder'] != m['holder3']:
            return None
        actor = 'he' if m['holder']=='his' else 'she'
        if any(m[key] not in (actor,m['name']) for key in ('a','b','asked')):
            return None
        unit = _unit(m['ru'])
        a,b,speed = (F(m[k]) for k in ('first','second','rate'))
        wait = _duration(m['wait'])
        if unit and _unit(m['fu'])==_unit(m['su'])==unit and min(a,b,speed)>0 and wait:
            driving=2*(a+b)/speed
            elapsed=m['intent']!='driving in total'
            return ('other_retrace_elapsed' if elapsed else 'other_retrace_driving',
                    (driving+wait[0] if elapsed else driving)*_TIMES[m['unit']])
    elif m := _FASTER.fullmatch(q):
        if m['a']==m['b'] or m['actor']!=m['asked'] or (m['actor'],m['holder']) not in (('him','his'),('her','her'),('the driver','the')):
            return None
        if F(m['d'])>0 and F(m['p'])>0 and (t:=_duration(m['t'])):
            return 'other_retrace_return_duration', t[0]/(1+F(m['p'])/100)*_TIMES[m['unit']]
    return None


def retrace_evidence(question,response):
    if claim := retrace_claim(question):
        family,expected=claim
        return family,compare_quantity_return(response,expected,discrete=False,decimal_truncation=True)
    return None


def refine_retrace(document,before):
    if before!=('no_closed_contract','unresolved'):
        return before
    evidence=retrace_evidence(*unpack(document))
    if evidence:
        family,status=evidence
        grade={'agreed':'computed_agreement','literal_agreed':'literal_agreement','wrong':'reject'}.get(status)
        if grade:
            return family,grade
    return before
