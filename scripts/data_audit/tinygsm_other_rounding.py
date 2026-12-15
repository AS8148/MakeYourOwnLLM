"""Prompt-only nearest rounding when the precision is explicit and unambiguous."""

import re
from fractions import Fraction as F

_PLACES = {'zero': 0, 'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5, 'six': 6}
_NEAREST = {'whole number': 0, 'integer': 0, 'tenth': 1, 'hundredth': 2, 'thousandth': 3}
_PRECISION = rf'(?:the nearest (?P<nearest>{"|".join(_NEAREST)})|(?P<places>[0-6]|{"|".join(_PLACES)}) decimal places?)'
_INSTRUCTION = re.compile(rf'(?P<question>.+[?.]) round(?: (?:your|the) (?:answer|result))? to {_PRECISION}(?: if necessary)?\.?', re.IGNORECASE)
_INLINE = re.compile(rf'(?P<question>.+?)(?: \(rounded? to {_PRECISION}\)|,? to {_PRECISION.replace("?P<nearest>", "?P<unit>").replace("?P<places>", "?P<digits>")})(?P<stop>[?.])', re.IGNORECASE)


def rounding_request(question):
    """Strip a trailing rounding instruction; return the requested decimal places."""
    if m := _INSTRUCTION.fullmatch(question):
        groups = m.groupdict()
        stop = ''
    elif m := _INLINE.fullmatch(question):
        groups = m.groupdict()
        stop = groups['stop']
    else:
        return question, None
    if nearest := groups.get('nearest') or groups.get('unit'):
        places = _NEAREST[nearest.lower()]
    else:
        places = (groups['places'] or groups['digits']).lower()
        places = int(places) if places.isdecimal() else _PLACES[places]
    return groups['question'] + stop, places


def rounded_value(value, places):
    """Compute rounding exactly; never choose a convention for a true midpoint."""
    scale = 10**places
    whole, rem = divmod(value * scale, 1)
    if rem == F(1, 2):
        return None
    return F(whole + (rem > F(1, 2)), scale)
