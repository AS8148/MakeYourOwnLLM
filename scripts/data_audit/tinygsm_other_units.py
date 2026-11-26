"""Exact standalone measure conversions and elapsed clock intervals."""

from fractions import Fraction as F
import re


_N = r'[0-9]{1,7}(?:\.[0-9]{1,4})?'
_MEASURES = {
    # (dimension, scale to smallest listed SI or elapsed unit)
    'second': ('time', F(1)), 'minute': ('time', F(60)), 'hour': ('time', F(3600)),
    'day': ('time', F(86400)), 'week': ('time', F(604800)),
    'millimeter': ('length', F(1, 1000)), 'centimeter': ('length', F(1, 100)),
    'meter': ('length', F(1)), 'kilometer': ('length', F(1000)),
    'inch': ('length', F(127, 5000)), 'foot': ('length', F(381, 1250)),
    'yard': ('length', F(1143, 1250)), 'mile': ('length', F(201168, 125)),
    'milligram': ('mass', F(1, 1000)), 'gram': ('mass', F(1)), 'kilogram': ('mass', F(1000)),
}
_ALIASES = {'inches': 'inch', 'feet': 'foot', 'ft': 'foot', 'km': 'kilometer',
            'mm': 'millimeter', 'cm': 'centimeter', 'kg': 'kilogram', 'mg': 'milligram'}
_UNIT = '|'.join((*_ALIASES, *(u+'s?' for u in _MEASURES if u not in ('inch', 'foot')), 'foot', 'inch'))
_TERM = re.compile(rf'(?P<number>{_N}) ?(?P<unit>{_UNIT})')
_ASK = re.compile(rf'(?:how many (?P<target>{_UNIT}) (?:are|is) (?:there )?in (?P<source>.+)\?|convert (?P<given>.+) (?:to|into) (?P<out>{_UNIT})[?.])')
_CLOCK = r'(?:0?[1-9]|1[0-2]):[0-5][0-9] ?(?:a\.?m\.?|p\.?m\.?)'
_VEHICLE = r'train|bus|plane|ferry|boat'
_INTERVAL = re.compile(rf'(?:a|the) (?P<vehicle>{_VEHICLE}) (?:leaves|departs) at (?P<start>{_CLOCK}) and arrives at (?P<end>{_CLOCK})(?P<tomorrow> the next day)?\. how many (?P<unit>hours|minutes|seconds) (?:does|did) (?:the (?:trip|journey)|it) take\?')


def _scale(unit):
    return _MEASURES[_ALIASES.get(unit, unit.removesuffix('s'))]


def _minutes(clock):
    parts = re.fullmatch(r'(\d{1,2}):(\d\d) ?([ap])\.?m\.?', clock)
    h, m = map(int, parts.groups()[:2])
    return (h % 12 + 12 * (parts[3] == 'p')) * 60 + m


def unit_claim(question):
    """Return an exact value only for an explicit compatible source and target unit."""
    low = question.lower()
    if low.startswith(('how many ', 'convert ')):
        if m := _ASK.fullmatch(low):
            name = m['target'] or m['out']
            kind, divisor = _scale(name)
            measures = (m['source'] or m['given']).split(' and ')
            if len(measures) > 3:
                return None
            total = F(0)
            for term in measures:
                if not (value := _TERM.fullmatch(term)):
                    return None
                unit, factor = _scale(value['unit'])
                if unit != kind:
                    return None
                total += F(value['number']) * factor
            return 'other_unit_conversion', total/divisor, name, False
    if ':' in low and (m := _INTERVAL.fullmatch(low)):
        elapsed = _minutes(m['end']) - _minutes(m['start']) + (1440 if m['tomorrow'] else 0)
        if elapsed > 0:
            return 'other_clock_elapsed', F(elapsed*60) / _scale(m['unit'])[1], m['unit'], False
    return None
