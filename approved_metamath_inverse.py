"""Whole closed inverse operations in unchanged approved GSM-derived MetaMathQA."""
from fractions import Fraction
import re

from scripts.data_audit.catalog_contracts import _TIMES_X

_I = r'[1-9][0-9]{0,5}'
_N = r'[0-9]{1,6}(?:\.[0-9]{1,5})?'
_NAME = r'[A-Z][a-z]+'
_TAIL = rf'\s+If we know the answer to the above question is (?P<total>{_N}), what is the value of unknown variable x\?'
_AGE = re.compile(rf'(?P<name>{_NAME}) was (?P<age>{_I}) years old (?P<ago>{_I}) years ago\. How old will (?P<pro>she|he) be x years from now\?' + _TAIL)
_DOZEN = re.compile(rf'(?P<name>{_NAME}) buys x dozen (?P<item>[a-z]+)\.\s+(?P<pro>He|She) eats (?P<n>{_I})\.\s+How many (?P=item) does (?P<lower>he|she) have left\?' + _TAIL)
_RAFFLE = re.compile(rf'(?P<name>{_NAME}) won a \$x raffle\.\s+(?P<pro>He|She) gave away (?P<pct>{_I})% to (?P<poss>his|her) friend\.\s+How much did (?P<lower>he|she) keep\?' + _TAIL)


def _finished(pattern, answer, expected, **claims):
    ending = rf'The value of x is (?P<end>{_N})\.\s+#### (?P<label>{_N})\s+The answer is: (?P<repeat>{_N})'
    if not (m := re.fullmatch(pattern + ending, answer)):
        return False
    return all(Fraction(m[k]) == v for k,v in dict(end=expected,label=expected,repeat=expected,**claims).items())


def inverse_operation(document):
    q,a = (m['content'] for m in document['messages'])
    if len(q) > 400 or len(a) > 1400:
        return None
    if (m := _AGE.fullmatch(q)) is not None:
        n, ago, total = int(m['age']), int(m['ago']), Fraction(m['total'])
        today = n + ago
        expected = total-today
        if expected.denominator != 1 or expected < 0:
            return None
        pro = m['pro']
        poss = 'his' if pro == 'he' else 'her'
        template = (
            rf"We know that {m['name']} was {n} years old {ago} years ago, which means {pro} is currently "
            rf'{n} \+ {ago} = (?P<today>{_I}) years old\.\s+'
            rf'To find out how old {pro} will be x years from now, we can add x to {poss} current age: {today} \+ x\.\s+'
            rf'We are given that {pro} will be (?P<total>{_N}) years old, so we can write: {today} \+ x = (?P<t2>{_N})\.\s+'
            rf'Solving for x, we get: x = (?P<solved>{_N})\.\s+')
        if _finished(template,a,expected,today=today,total=total,t2=total,solved=expected):
            return ('future_elapsed_time', (n,ago,str(total)), str(expected))
    elif (m := _DOZEN.fullmatch(q)) is not None:
        if m['pro'].lower() != m['lower']:
            return None
        n, total = int(m['n']), Fraction(m['total'])
        expected = (total+n)/12
        if expected.denominator != 1 or expected <= 0:
            return None
        item, pro = m['item'], m['lower']
        template = (
            rf"{m['name']} buys x dozen {item}, which means {pro} buys 12x {item}\.\s+{m['pro']} eats {n} {item}\.\s+"
            rf'The number of {item} {pro} has left is the total number of {item} {pro} bought minus the number of {item} {pro} ate: 12x - {n}\.\s+'
            rf'We are given that the number of {item} {pro} has left is (?P<total>{_N}), so we can write: 12x - {n} = (?P<t2>{_N})\.\s+'
            rf'Solving for x, we get: x = (?P<solved>{_N})\.\s+')
        if _finished(template,a,expected,total=total,t2=total,solved=expected):
            return ('dozen_then_consumption', (n,str(total)), str(expected))
    elif (m := _RAFFLE.fullmatch(q)) is not None:
        if (m['pro'].lower(), m['poss']) not in {('he','his'),('she','her')} or m['pro'].lower() != m['lower']:
            return None
        given, kept = int(m['pct']), 100-int(m['pct'])
        if kept <= 0:
            return None
        lend, share, total = Fraction(given,100), Fraction(kept,100), Fraction(m['total'])
        expected = total/share
        pro, poss = m['lower'], m['poss']
        start = (
            rf"{m['name']} won (?:\$x in the raffle|a \$x raffle)\.\s+"
            rf"{m['pro']} gave away {given}% (?:of {poss} winnings|of it) to {poss} friend, which means {pro} ")
        gift = rf'gave away (?P<lend>{_N}){_TIMES_X}(?: dollars)?\.\s+The amount {pro} kept is '
        retained_pct = rf'100% - {given}% = {kept}%'
        retained_amount = rf'(?P<share>{_N}){_TIMES_X}'
        explanations = (
            (gift + rf'the remaining {kept}% of {poss} winnings, which is {retained_amount}', dict(lend=lend, share=share)),
            (gift + rf'the difference between the total amount {pro} won and the amount {pro} gave away: '
             rf'x - (?P<difference>{_N}){_TIMES_X} = {retained_amount}', dict(lend=lend, difference=lend, share=share)),
            (gift + rf'the remaining amount after giving away (?P<echo>{_N}){_TIMES_X} dollars, which is {retained_pct} of x',
             dict(lend=lend, echo=lend)),
            (rf'kept {retained_pct} of the money\.\s+The amount {pro} kept is {kept}% of x, or {retained_amount}',
             dict(share=share)),
        )
        calculation = (
            rf'\.\s+We are given that the amount {pro} kept is \$(?P<total>{_N}), so we can write: '
            rf'(?P<s2>{_N}){_TIMES_X} = (?P<t2>{_N})\.\s+'
            rf'Dividing both sides by (?P<s3>{_N}), we get: x = (?P<solved>{_N})\.\s+')
        for explanation, claims in explanations:
            if _finished(start + explanation + calculation, a, expected,
                         total=total, t2=total, solved=expected, s2=share, s3=share, **claims):
                return ('fraction_retained', (given, str(total)), str(expected))
    return None


def keep_inverse_operation(document, _record):
    return inverse_operation(document) is not None
