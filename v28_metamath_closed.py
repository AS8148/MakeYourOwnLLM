"""Source-only integer arithmetic contracts on unchanged approved MetaMathQA conversations."""
import re
from fractions import Fraction

from scripts.data_audit.catalog_contracts import _expression
from v28_positive_contracts import explanatory, numerals

I=r'[1-9][0-9]{0,6}'
P=r'[A-Z][a-z]+'
MARKERS=re.compile(rf'If (?P<p>Mr\. {P}) initially had (?P<a>{I}) markers in his classroom and now has (?:a total of )?(?P<b>{I}) markers after purchasing new boxes(?: of markers)?, (?P<rate>where each box contains|each containing|with) (?P<c>{I}) markers(?P<each> in each box)?, [Hh]ow many new boxes did (?P=p) buy\?')
ROOMS=re.compile(rf"If (?P<p>{P})'s apartment has (?P<a>{I}) rooms and (?P<q>{P})'s apartment has (?P<b>{I}) times as many rooms as (?P=p)'s apartment, then (?P<r>{P})'s apartment has 1/(?P<c>{I}) the number of rooms as (?P=q)'s apartment\. How many rooms does (?P=r)'s apartment have\?")
STEP=re.compile(r'^(?P<prose>.*[A-Za-z:,;][ \t]+)(?P<expr>[0-9]+\s*[-*/]\s*[0-9]+)\s*=\s*(?P<out>[0-9]+) (?P<unit>[a-z ]+)\.?$',re.I)
CONCLUSION=re.compile(r"^Therefore, (?P<subject>[A-Za-z.' ]+?) (?P<out>[0-9]+) (?P<unit>[a-z ]+)\.$")
LABEL=re.compile(r'^#### (?P<num>[0-9]+)\nThe answer is: (?P=num)$')


def math_contract(document):
    prompt,answer=(m['content'] for m in document['messages'])
    if len(prompt)>500 or len(answer)>750:
        return None
    if m:=MARKERS.fullmatch(prompt):
        if m['rate']=='with' and m['each'] is None:
            return None
        a,b,c=map(int,(m['a'],m['b'],m['c'])); first=b-a
        final,rem=divmod(first,c)
        if rem or final<=0:
            return None
        family='replenishment_by_fixed_pack'; want=(f'{b}-{a}',f'{first}/{c}')
        units=({'new markers','markers'},{'new boxes','new boxes of markers'}); prose_keys=('bought','box')
        allowed_extra=set(); conclusion=units[1]; subject=m['p']+' bought'
    elif m:=ROOMS.fullmatch(prompt):
        if len({m['p'],m['q'],m['r']})!=3:
            return None
        a,b,c=map(int,(m['a'],m['b'],m['c'])); first=a*b
        final,rem=divmod(first,c)
        if rem or final<=0:
            return None
        family='multiply_then_unit_fraction'; want=(f'{a}*{b}',f'{first}/{c}')
        units=({'rooms'},{'rooms'}); prose_keys=(m['q'].lower(),m['r'].lower())
        allowed_extra={Fraction(1)}; conclusion={'rooms'}; subject=m['r']+"'s apartment has"
    else:
        return None
    lines=answer.splitlines()
    if len(lines) not in (4,5):
        return None
    label=LABEL.fullmatch('\n'.join(lines[-2:]))
    if label is None or int(label['num'])!=final:
        return None
    if len(lines)==5:
        claim=CONCLUSION.fullmatch(lines[2])
        if not claim or claim['unit'] not in conclusion or int(claim['out'])!=final or claim['subject']!=subject:
            return None
    for i,(line,expr,out) in enumerate(zip(lines[:2],want,(first,final),strict=True)):
        s=STEP.fullmatch(line)
        if s is None or s['unit'] not in units[i] or int(s['out'])!=out or not explanatory(s['prose']) or prose_keys[i] not in s['prose'].lower():
            return None
        expected=_expression(expr); received=_expression(s['expr'])
        if expected is None or received is None or expected[0]!=received[0] or received[1]!=out:
            return None
        if not numerals(s['prose'])<={Fraction(a),Fraction(b),Fraction(c),Fraction(first),Fraction(final)}|allowed_extra:
            return None
    return family,(first,final)


def keep_closed_metamath(document,_record):
    return math_contract(document) is not None
