"""Prompt-only relative counts: closed actors, cohorts, and named periods."""

import re
from fractions import Fraction as F

from .tinygsm_ordered_events import (
    _COUNT_NOUNS,
    _INT,
    EventClaim,
    _int,
    _is_event_question,
    _value,
)

# Case-insensitive grammar, but actual personal names retain their capitalization.
_NAME = r'(?-i:[A-Z][a-z]{1,20})'
_NAMES = rf'{_NAME}(?:, {_NAME})*(?:,? and {_NAME})'
_NOT_NAMES = {'He', 'She', 'They', 'It', 'The', 'Both', 'Each', 'Who', 'This', 'That', 'There', 'If', 'Then', 'You', 'Their', 'His', 'Her', 'These', 'Those'}
_JOINT = r'in total|in all|altogether|all together|together|combined'
_FACTORS = {
    'twice': F(2), 'thrice': F(3), 'double': F(2), 'half': F(1, 2),
    'one third': F(1, 3), 'one fourth': F(1, 4), 'one fifth': F(1, 5),
    'one sixth': F(1, 6), 'one seventh': F(1, 7), 'one eighth': F(1, 8),
    'one ninth': F(1, 9), 'one tenth': F(1, 10), 'two thirds': F(2, 3),
    'three quarters': F(3, 4),
}
_FRACTION_WORDS = '|'.join(s.replace(' ', '[- ]') for s in _FACTORS if ' ' in s)
_SCALE = rf'(?:twice|thrice|half|{_FRACTION_WORDS}|[1-9][0-9]{{0,5}}/[1-9][0-9]{{0,5}}(?: times)?|[0-9]{{1,6}}\.[0-9]{{1,4}} times|{_INT} times)'

# The unit vocabulary is deliberately concrete. No generic substitution of
# dollars for coins, boxes for pieces, or base nouns for modified nouns.
_WORDS = {
    **_COUNT_NOUNS,
    'action figures': 'action figure', 'bags': 'bag', 'baskets': 'basket',
    'bricks': 'brick', 'chairs': 'chair', 'colored pencils': 'colored pencil',
    'comics': 'comic', 'dimes': 'dime', 'figures': 'figure', 'fish': 'fish',
    'flags': 'flag', 'gifts': 'gift', 'goals': 'goal', 'houses': 'house',
    'lines of code': 'line of code', 'lollipops': 'lollipop', 'magazines': 'magazine',
    'muffins': 'muffin', 'new cards': 'new card', 'paragraphs': 'paragraph',
    'pennies': 'penny', 'plants': 'plant', 'points': 'point', 'presents': 'present',
    'puzzles': 'puzzle', 'rocks': 'rock', 'rooms': 'room', 'sandwiches': 'sandwich',
    'siblings': 'sibling', 'stones': 'stone', 'sweaters': 'sweater', 'towels': 'towel',
    'trees': 'tree', 'cups of lemonade': 'cup of lemonade', 'bottles of water': 'bottle of water',
}

# Parenthood proves comparison scope, not disjointness or exhaustiveness.
_PARTITIONS = {
    'apples': 'fruit', 'bananas': 'fruit', 'blueberries': 'fruit', 'cantaloupes': 'fruit',
    'grapes': 'fruit', 'honeydews': 'fruit', 'oranges': 'fruit', 'peaches': 'fruit',
    'pears': 'fruit', 'pineapples': 'fruit', 'strawberries': 'fruit', 'watermelons': 'fruit',
    'potatoes': 'vegetables', 'carrots': 'vegetables', 'onions': 'vegetables',
    'boys': 'students', 'girls': 'students', 'children': 'people', 'adults': 'people',
    'men': 'people', 'women': 'people',
    'dogs': 'animals', 'cats': 'animals', 'chickens': 'animals', 'ducks': 'animals',
    'rabbits': 'animals', 'cows': 'animals', 'horses': 'animals', 'pigs': 'animals',
    'geese': 'animals', 'giraffes': 'animals', 'monkeys': 'animals', 'zebras': 'animals',
    'sopranos': 'singers', 'altos': 'singers', 'tenors': 'singers', 'basses': 'singers',
    'fiction books': 'books', 'non-fiction books': 'books', 'hardcover books': 'books',
    'softcover books': 'books',
    'cakes': 'pastries', 'cupcakes': 'pastries', 'bagels': 'pastries',
    'croissants': 'pastries', 'doughnuts': 'pastries', 'muffins': 'pastries',
    'pizzas': 'food items', 'burgers': 'food items', 'salads': 'food items',
    'sandwiches': 'food items', 'soups': 'food items',
    'cheese slices': 'slices', 'pepperoni slices': 'slices', 'mushroom slices': 'slices', 'pineapple slices': 'slices',
    'chocolate chip cookies': 'cookies', 'oatmeal raisin cookies': 'cookies',
    'peanut butter cookies': 'cookies', 'sugar cookies': 'cookies',
    'milk chocolates': 'chocolates', 'dark chocolates': 'chocolates', 'white chocolates': 'chocolates',
    'roses': 'flowers', 'daisies': 'flowers', 'tulips': 'flowers', 'lilies': 'flowers', 'sunflowers': 'flowers',
    **{f'{color} {obj}': obj for color in ('red', 'orange', 'yellow', 'green', 'blue', 'purple', 'black', 'white', 'brown', 'grey', 'gray', 'pink')
       for obj in ('balls', 'balloons', 'beads', 'candies', 'eggs', 'jellybeans', 'marbles', 'pencils', 'stickers', 'tiles')},
}
_COMPARABLE = (
    ('students', 'teachers', 'visitors', 'employees', 'workers', 'waiters', 'cooks',
     'boys', 'girls', 'children', 'adults', 'men', 'women', 'people'),
    ('birds', 'swans', 'ducks', 'geese', 'chickens', 'fish', 'trout', 'salmon', 'whitefish', 'carp', 'catfish'),
    ('books', 'fiction books', 'non-fiction books', 'fiction novels', 'mystery novels', 'romantic novels',
     'romance novels', 'detective novels', 'mystery books', 'poetry books'),
    ('laptops', 'phones', 'tvs'), ('telescopes', 'microscopes', 'beakers', 'lab coats'),
    ('lattes', 'cappuccinos', 'americanos', 'frappes'), ('diamonds', 'rubies', 'sapphires'),
    ('corn stalks', 'tomato plants'), ('toy trucks', 'toy airplanes', 'toy cars'),
    ('books', 'notebooks', 'pens', 'pencils', 'markers', 'erasers'),
)
# For comparison only, not as a partition of the parent noun.
_COHORT_EXTRA_SINGULAR = {'people': 'person', 'women': 'woman', 'men': 'man', 'children': 'child',
                         'geese': 'goose', 'strawberries': 'strawberry', 'blueberries': 'blueberry',
                         'chocolates': 'chocolate', 'lilies': 'lily', 'daisies': 'daisy', 'jellybeans': 'jellybean',
                         'fish': 'fish', 'trout': 'trout', 'salmon': 'salmon', 'carp': 'carp',
                         'catfish': 'catfish', 'whitefish': 'whitefish', 'tomatoes': 'tomato'}
for _label in _PARTITIONS.keys() | _PARTITIONS.values() | {w for group in _COMPARABLE for w in group}:
    _last = _label.split()[-1]
    _singular = _WORDS.get(_last, _COHORT_EXTRA_SINGULAR.get(_last, _last.removesuffix('s')))
    _WORDS.setdefault(_label, _label.removesuffix(_last) + _singular)
# Fruit can also be a plural aggregate; fruits is normalized to the same root.
_WORDS.update({'fruit': 'fruit', 'fruits': 'fruit'})
_WORDS['pastries'] = 'pastry'
_SPELLINGS = {label: label.replace('grey ', 'gray ', 1) for label in _WORDS if label.startswith('grey ')}
_SPELLINGS['doughnuts'] = 'donuts'
_SPELLING_SINGULARS = {_WORDS[alias]: _WORDS[canonical] for alias, canonical in _SPELLINGS.items()}
for _alias, _canonical in _SPELLINGS.items():
    _WORDS[_alias] = _WORDS[_canonical]
_SINGULARS = {v: v for v in _WORDS.values()}
_SINGULARS.update(_SPELLING_SINGULARS)
_UNITS = {**_WORDS, **_SINGULARS}
_PARENT = {_UNITS[child]: _UNITS[parent] for child, parent in _PARTITIONS.items()}
_ROOTS = frozenset(_PARENT.values())
_COUNT_DOMAINS = (
    *(frozenset(_UNITS[w] for w in group) for group in _COMPARABLE),
    *(frozenset({root, *(child for child, parent in _PARENT.items() if parent == root)}) for root in sorted(_ROOTS)),
)
# Ordinary species, age classes, and single physical book bindings are disjoint.
# Toppings, ingredients, colors, voice parts and menu labels can overlap.
_DISJOINT = (
    *(frozenset(child for child, parent in _PARENT.items() if parent == root)
      for root in ('fruit', 'vegetable', 'animal', 'flower', 'student')),
    frozenset({'man', 'woman'}), frozenset({'adult', 'child'}),
    frozenset({'hardcover book', 'softcover book'}),
)


def _choices(words):
    return '(?:' + '|'.join(sorted(map(re.escape, words), key=lambda s: (-len(s), s))) + ')'


_UNIT = _choices(_UNITS)
_PLURAL = _choices(_WORDS)
_PARTS = rf'{_PLURAL}(?:, {_PLURAL})*(?:,? and {_PLURAL})'
_EITHER = rf'{_PLURAL}(?:, {_PLURAL})*(?:,? or {_PLURAL})'
_ACT = {
    'has': ('have', 'has', 'does'), 'had': ('have', 'had', 'did'),
    'owns': ('own', 'owns', 'does'), 'owned': ('own', 'owned', 'did'),
    'collects': ('collect', 'collects', 'does'), 'collected': ('collect', 'collected', 'did'),
    'buys': ('buy', 'buys', 'does'), 'bought': ('buy', 'bought', 'did'),
    'sells': ('sell', 'sells', 'does'), 'sold': ('sell', 'sold', 'did'),
    'baked': ('bake', 'baked', 'did'), 'made': ('make', 'made', 'did'),
    'picked': ('pick', 'picked', 'did'), 'read': ('read', 'read', 'did'),
    'wrote': ('write', 'wrote', 'did'), 'planted': ('plant', 'planted', 'did'),
    'scored': ('score', 'scored', 'did'), 'drew': ('draw', 'drew', 'did'),
    'ate': ('eat', 'ate', 'did'), 'caught': ('catch', 'caught', 'did'),
    'counted': ('count', 'counted', 'did'), 'found': ('find', 'found', 'did'),
    'produced': ('produce', 'produced', 'did'), 'built': ('build', 'built', 'did'),
}
_STOCK = {'has', 'had', 'owns', 'owned'}
_VERB = _choices(_ACT)
_BASE = _choices(a[0] for a in _ACT.values())
_AUX = r'does|did'


def _rx(pattern):
    return re.compile(pattern, re.IGNORECASE | re.ASCII)


_SIGNAL = _rx(r'\bas many\b|\b(?:double|half|one[- ]\w+) (?:the (?:number of )?)?\w+|\b(?:fewer|more|less)\b')
_SPLIT_ASK = _rx(r'\bhow many\b')
_POST_IF = _rx(r',? if ')
_SENTENCES = _rx(r'[.;] +')
_NAMED_CUT = _rx(r',? (?:and|but|while) (?=(?:if )?' + _NAME + ' ' + _VERB + r'\b)')
_GROUP_CUT = _rx(r',? and |, ')
_PART_CUT = _rx(r',? (?:and|or) |, ')
_WHERE = r'(?:in|at|on) (?:a|an|the) [a-z]+(?:[ -][a-z]+){0,3}'
_LOCATION = rf'{_WHERE}|(?:in|at|on) {_NAME}\'s [a-z]+(?:[ -][a-z]+){{0,2}}'
_CONTAINER = r'bag|basket|bookshelf|box|class|classroom|club|crate|flock|library|pond|school|shelf|store|vase'
_BUSINESS = r'bakery|book ?store|cafe|car dealership|company|factory|farmer|florist|grocery store|market|restaurant|shop|store|team|baker'
_OWNER = rf'(?:a|an|the) (?:{_CONTAINER}|{_BUSINESS})(?: of (?:{_PLURAL}))?'
_OWNER_REF = rf'{_OWNER}|{_NAME}|it|they|he|she'
_PLACES = frozenset((*_CONTAINER.split('|'), *_BUSINESS.split('|'), 'bookstore'))
_PEOPLE_ROLES = {'baker', 'farmer', 'florist'}
_CONTAINERS = frozenset(_CONTAINER.split('|'))
_STOCK_CONTEXTS = _STOCK | {'contains', 'contained'}


def _name(text):
    if text in _NOT_NAMES:
        raise ValueError
    return text


def _number(text, noun=None):
    number = _int(text)
    if noun:
        noun = noun.lower()
        if noun not in (_SINGULARS if number == 1 else _WORDS):
            raise ValueError
    return F(number)


def _same_count_domain(a, b):
    return any(a in group and b in group for group in _COUNT_DOMAINS)


def _scale(text):
    text = text.lower().removesuffix(' times').replace('-', ' ')
    return _FACTORS[text] if text in _FACTORS else _value(text)


def _signed(delta, sign):
    return _int(delta) * (1 if sign.lower() == 'more' else -1)


def _parts(text):
    return tuple(_UNITS[x.lower()] for x in _PART_CUT.split(text))


def _partition(group, root=None, *, explicit=False):
    """Validate a same-parent partition, not just a list of sibling labels."""
    parents = {_PARENT.get(member) for member in group}
    if len(group) != len(set(group)) or len(parents) != 1 or None in parents:
        raise ValueError
    parent, = parents
    if not explicit and not _disjoint(group):
        raise ValueError
    if root is not None and root != parent:
        raise ValueError
    return parent


def _disjoint(group):
    labels = frozenset(group)
    return len(group) <= 1 or any(labels <= categories for categories in _DISJOINT)


class _Counts:
    """Exact equations over nonnegative integer counts, with no inferred facts."""

    def __init__(self):
        self.rows = []
        self.roles = set()
        self.relations = 0

    def add(self, coefficients, result):
        self.rows.append((coefficients, result))
        self.roles.update(coefficients)

    def fact(self, role, count):
        self.add({role: F(1)}, count)

    def link(self, left, right, scale, offset=0):
        if left == right or scale <= 0:
            raise ValueError
        self.add({left: F(1), right: -scale}, F(offset))
        self.relations += 1

    def total(self, roles, count):
        if len(set(roles)) != len(roles):
            raise ValueError
        self.add(dict.fromkeys(roles, F(1)), count)

    def solve(self):
        if not self.relations or len(self.rows) < len(self.roles):
            return None
        roles = sorted(self.roles)
        rows = [[terms.get(role, F(0)) for role in roles] + [value] for terms, value in self.rows]
        # Eliminate every role, checking independent redundant equations as well.
        # Do not infer a solution from integrality or guess free counts.
        for i in range(len(roles)):
            pivot = next((j for j in range(i, len(rows)) if rows[j][i]), None)
            if pivot is None:
                return None
            rows[i], rows[pivot] = rows[pivot], rows[i]
            row = rows[i]
            factor = row[i]
            row[i:] = [value / factor for value in row[i:]]
            for j, other in enumerate(rows):
                if i != j and (factor := other[i]):
                    other[i:] = [x - factor * y for x, y in zip(other[i:], row[i:])]
        values = [row[-1] for row in rows[:len(roles)]]
        if any(row[-1] for row in rows[len(roles):]) or any(v < 0 or v.denominator != 1 for v in values):
            return None
        return dict(zip(roles, values))


def _finish(system, family, unit, *, group=(), difference=None):
    if not (values := system.solve()):
        return None
    if difference is None:
        if not set(group) <= values.keys():
            return None
        answer = sum((values[r] for r in group), F(0))
    else:
        left, right, sign = difference
        if left == right or left not in values or right not in values:
            return None
        answer = (values[left] - values[right]) * (1 if sign.lower() == 'more' else -1)
    return EventClaim(family, unit, answer, True) if answer >= 0 else None


def _statements(q):
    if q.count('?') != 1 or not q.endswith('?') or not (m := _SPLIT_ASK.search(q)):
        raise ValueError
    premises = q[:m.start()].rstrip(' .,')
    ask, *tail = _POST_IF.split(q[m.start():-1])
    if len(tail) > 1 or not premises:
        raise ValueError
    statements = _SENTENCES.split(premises)
    return statements + tail, ask


def _unlead(text):
    return re.sub(r'^(?:if |however,? |but )+', '', text, flags=re.IGNORECASE | re.ASCII)


# Named count snapshots and parallel events. Reference auxiliaries and optional
# omitted units are licensed by the same actor/verb/unit contract, not prose cues.
_N_REL = _rx(rf'(?P<a>{_NAME}) (?P<v>{_VERB}) (?:(?P<d>{_INT})(?: (?P<du>{_UNIT}))? (?P<sg>more|less|fewer)(?: (?P<du2>{_UNIT}))? than )?(?P<f>{_SCALE}) as many(?: (?P<u>{_PLURAL}))? as (?:(?P<pre>{_AUX}) )?(?P<b>{_NAME})(?: (?P<post>{_AUX}|{_VERB}))?')
_N_OF = _rx(rf'(?P<a>{_NAME}) (?P<v>{_VERB}) (?P<f>{_SCALE}|double) the (?:number of )?(?P<u>{_PLURAL}) (?:that |as )?(?P<b>{_NAME}) (?P<post>{_AUX}|{_VERB})')
_N_DELTA = _rx(rf'(?P<a>{_NAME}) (?P<v>{_VERB}) (?P<d>{_INT}) (?:(?P<u1>{_UNIT}) (?P<sg1>more|less|fewer)|(?P<sg2>more|less|fewer)(?: (?P<u2>{_UNIT}))?) than (?P<b>{_NAME})(?: (?P<post>{_AUX}|{_VERB}))?')
_N_FACT = _rx(rf'(?P<a>{_NAME}) (?P<v>{_VERB}) (?:a total of )?(?P<n>{_INT})(?: (?P<u>{_UNIT}))?')
_N_WHO = _rx(rf'(?P<first>.+?)(?:,)? who (?P<rest>{_VERB} .+)')
_N_GROUP = rf'(?:they(?: all| both)?|the (?:two|three|four|five)(?: of them)?|(?:two|three|four|five) of them|{_NAMES})'
_EXPLICIT_GROUP = _rx(_NAMES)
_PLURAL_VERB = _choices((*_ACT, *(_ACT[v][0] for v in _ACT if _ACT[v][2] == 'does')))
_N_TOTAL = _rx(rf'(?:(?:Together,? )?(?P<g>{_N_GROUP}) (?:(?P<pre>combined|together) )?(?P<v>{_PLURAL_VERB}) (?:(?P<mid>a total of) )?(?P<n>{_INT}) (?P<u>{_UNIT})(?P<joint> (?:{_JOINT}))?)')
_N_ASK = _rx(rf'How many(?: (?P<u>{_PLURAL}))? (?P<aux>{_AUX}) (?P<a>{_NAME}) (?P<base>{_BASE})')
_N_ASK_DELTA = _rx(rf'How many (?P<sg>more|fewer|less) (?P<u>{_PLURAL}) (?P<aux>{_AUX}) (?P<a>{_NAME}) (?P<base>{_BASE}) than (?P<b>{_NAME})(?: (?P<post>{_AUX}|{_VERB}))?')
_N_ASK_TOTAL = _rx(rf'How many (?P<total>total )?(?P<u>{_PLURAL}) (?P<aux>do|did) (?P<g>{_N_GROUP}) (?P<base>{_BASE})(?P<joint> (?:{_JOINT}))?')


def _group_roles(group, roles):
    low = group.lower()
    if low == 'they all':
        return tuple(sorted(roles)) if len(roles) >= 2 else ()
    if low in ('they', 'they both'):
        return tuple(sorted(roles)) if len(roles) == 2 else ()
    if low.startswith('the ') or low.endswith(' of them'):
        count = _int(low.removeprefix('the ').removesuffix(' of them'))
        return tuple(sorted(roles)) if len(roles) == count else ()
    group = tuple(_name(n) for n in _GROUP_CUT.split(group))
    return group if len(group) == len(set(group)) and set(group) <= roles else ()


def _named(statements, ask):
    single, delta, total = (_N_ASK.fullmatch(ask), _N_ASK_DELTA.fullmatch(ask), _N_ASK_TOTAL.fullmatch(ask))
    if not (request := single or delta or total):
        return None
    if total and not (total['total'] or total['joint']):
        return None
    system, units, verbs, totals = _Counts(), set(), set(), []
    if request['u']:
        units.add(_UNITS[request['u'].lower()])
    if single or delta:
        target = _name(request['a'])
    for statement in statements:
        remaining = _NAMED_CUT.split(statement)[::-1]
        while remaining:
            text = _unlead(remaining.pop())
            who = _N_WHO.fullmatch(text)
            if who:
                text = who['first']
            if m := _N_REL.fullmatch(text) or _N_OF.fullmatch(text) or _N_DELTA.fullmatch(text):
                fields = m.groupdict()
                spoken = m['v'].lower()
                for ref in (fields.get('pre'), fields.get('post')):
                    if ref and ref.lower() not in (spoken, _ACT[spoken][2]):
                        return None
                if fields.get('pre') and fields.get('post'):
                    return None
                n = _scale(fields['f']) if fields.get('f') else F(1)
                sign = fields.get('sg') or fields.get('sg1') or fields.get('sg2')
                difference = _signed(fields['d'], sign) if sign else 0
                if fields.get('du') and fields.get('du2'):
                    return None
                for slot in ('u', 'du', 'du2', 'u1', 'u2'):
                    if noun := fields.get(slot):
                        if slot != 'u':
                            _number(fields['d'], noun)
                        units.add(_UNITS[noun.lower()])
                a, b = _name(m['a']), _name(m['b'])
                system.link(a, b, n, difference)
                if who:
                    remaining.append(f'{b} {who["rest"]}')
            elif who:
                return None
            elif m := _N_FACT.fullmatch(text):
                spoken = m['v'].lower()
                if m['u']:
                    units.add(_UNITS[m['u'].lower()])
                system.fact(_name(m['a']), _number(m['n'], m['u']))
            elif m := _N_TOTAL.fullmatch(text):
                if not (m['pre'] or m['mid'] or m['joint'] or text.lower().startswith('together')
                        or m['g'].lower().endswith(' of them')):
                    return None
                units.add(_UNITS[m['u'].lower()])
                group = m['g']
                introduced = None if _EXPLICIT_GROUP.fullmatch(group) else _group_roles(group, system.roles)
                if introduced == ():
                    return None
                totals.append((group, introduced, m['v'].lower(), _number(m['n'], m['u'])))
                continue
            else:
                return None
            verbs.add(spoken)
    if len(verbs) != 1 or len(units) != 1:
        return None
    spoken, = verbs
    unit, = units
    base, _, aux = _ACT[spoken]
    asked_aux = 'do' if total and aux == 'does' else aux
    if request['base'].lower() != base or request['aux'].lower() != asked_aux:
        return None
    if delta and delta['post'] and delta['post'].lower() not in (aux, spoken):
        return None
    for group, introduced, verb, count in totals:
        members = _group_roles(group, system.roles)
        if not members or introduced is not None and members != introduced or verb != (base if aux == 'does' else spoken):
            return None
        system.total(members, count)
    family = 'residual_named_holdings' if spoken in _STOCK else 'residual_named_actions'
    if delta:
        return _finish(system, family, unit, difference=(target, _name(delta['b']), delta['sg']))
    group = _group_roles(total['g'], system.roles) if total else (target,)
    return _finish(system, family, unit, group=group) if group else None


# Existential population phrases and one-actor counts of separate object types.
_C_ECHO = r'(?:(?P<exist_echo>there) )?(?P<echo>are|were|does|did|it does|it did|they did|he did|she did|he does|she does)'
_C_REL = _rx(rf'(?:(?P<d>{_INT}) (?P<sg>more|less|fewer) than )?(?P<f>{_SCALE}) as many (?P<a>{_PLURAL}) as (?:{_C_ECHO} )?(?P<b>{_PLURAL})')
_C_DELTA = _rx(rf'(?P<d>{_INT}) (?P<sg>more|less|fewer) (?P<a>{_UNIT}) than (?:{_C_ECHO} )?(?P<b>{_PLURAL})')
_C_FACT = _rx(rf'(?:a total of )?(?P<n>{_INT}) (?P<u>{_UNIT})(?: (?:{_JOINT}|total))?')
_C_LESS = _rx(rf'(?P<f>{_SCALE}) as many (?P<a>{_PLURAL})')
_C_TOTAL = _rx(rf'(?:a total of )?(?P<n>{_INT}) (?P<g>{_PARTS})(?: (?:{_JOINT}|total))?')
_C_WHOLE = _rx(
    rf'(?:a total of )?(?P<n>{_INT}) (?P<root>{_UNIT})(?: in total)?'
    rf'(?:(?: - |: |, consisting of |, (?P<divided>divided into) )(?P<g>{_PARTS})'
    rf'|, (?:all )?(?:of whom are |of which are )?either (?P<either>{_EITHER})(?P<exclusive>, but not both)?)'
)
_C_REST = _rx(rf'(?:the rest (?:are |were |being )?|the remaining )(?P<u>{_PLURAL})')
_C_LOCATION = _rx(rf'(?P<loc>{_LOCATION}), (?P<rest>.+)')
_C_LOCAL = _rx(rf'(?P<rest>.+?) (?P<loc>{_LOCATION})')
_C_EXISTS = _rx(r'(?P<v>there are|there were) (?P<body>.+)')
_C_VERB = rf'{_VERB}|contains|contained'
_C_OWNER = _rx(rf'(?P<owner>{_OWNER_REF}) (?P<v>{_C_VERB}) (?P<body>.+)')
_C_AND = _rx(rf',? (?:and|but) (?=(?:(?:there (?:are|were)|{_C_VERB}) )?(?:a total of |{_SCALE}\b|{_INT}\b|the rest\b|the remaining\b))|, (?=(?:{_SCALE}\b|{_INT}\b|the rest\b|the remaining\b))')
_C_ASK = _rx(rf'How many (?P<u>{_PLURAL})(?: (?P<v>are|were)(?: there)?(?: (?P<loc>{_LOCATION}))?| (?P<aux>{_AUX}) (?P<owner>{_OWNER_REF}) (?P<base>{_BASE}|contain))(?P<joint> (?:{_JOINT}))?')
_C_ASK_TOTAL = _rx(rf'How many (?P<g>{_PARTS}) (?P<v>are|were)(?: there)?(?: (?P<loc>{_LOCATION}))?(?: (?:{_JOINT}))?')
_C_ASK_ACTION_TOTAL = _rx(rf'How many (?P<g>{_PARTS}) (?P<aux>{_AUX}) (?P<owner>{_OWNER_REF}) (?P<base>{_BASE}|contain)(?: (?:{_JOINT}))?')
_C_ASK_DELTA = _rx(rf'How many (?P<sg>more|fewer|less) (?P<a>{_PLURAL}) than (?P<b>{_PLURAL}) (?P<v>are|were) there(?: (?P<loc>{_LOCATION}))?')
_C_ASK_ACTION_DELTA = _rx(rf'How many (?P<sg>more|fewer|less) (?P<a>{_PLURAL}) than (?P<b>{_PLURAL}) (?P<aux>{_AUX}) (?P<owner>{_OWNER_REF}) (?P<base>{_BASE}|contain)')


def _owner_key(text):
    if text.startswith(('a ', 'an ', 'the ')):
        return re.sub(r'^(?:a|an|the) ', '', text).replace('book store', 'bookstore', 1)
    return text


def _same_owner(ref, established):
    ref = ref.lower()
    role = _owner_key(ref)
    if ref.startswith(('a ', 'an ')) or established is None:
        return False
    kind = established.partition(' of ')[0]
    if role == established or ref.startswith('the ') and role == kind:
        return True
    if ref == 'they':
        return True  # The grammar introduces only one individual or collective.
    if ref == 'it':
        return kind in _PLACES and kind not in _PEOPLE_ROLES
    return ref in ('he', 'she') and (kind in _PEOPLE_ROLES or kind not in _PLACES)


def _bind_owner(ref, established, gendered_refs):
    if not _same_owner(ref, established):
        raise ValueError
    ref = ref.lower()
    if ref in ('he', 'she'):
        gendered_refs.add(ref)
        if len(gendered_refs) > 1:
            raise ValueError


def _place(text):
    prep, phrase = text.lower().split(' ', 1)
    key = _owner_key(phrase)
    if prep in ('in', 'at') and key in ('bakery', 'class', 'classroom', 'club', 'library', 'school', 'shop', 'store'):
        prep = 'in/at'
    return prep, key


def _container_location(place, owner):
    prep, key = place
    return (owner is not None and owner.partition(' of ')[0] in _CONTAINERS
            and prep in ('in', 'in/at') and _same_owner('the ' + key, owner))


def _indefinite_location(loc):
    return loc.lower().partition(' ')[2].startswith(('a ', 'an '))


def _cohorts(statements, ask):
    request = next((m for rx in (_C_ASK, _C_ASK_TOTAL, _C_ASK_ACTION_TOTAL, _C_ASK_DELTA, _C_ASK_ACTION_DELTA)
                    if (m := rx.fullmatch(ask))), None)
    if request is None:
        return None
    fields = request.groupdict()
    system, owner, action, existence = _Counts(), None, None, None
    place = None
    aggregate, exhaustive = {}, {}
    witnessed_places = set()
    gendered_refs = set()
    for statement in statements:
        text = _unlead(statement)
        if m := _C_LOCATION.fullmatch(text):
            if place is not None or system.rows:
                return None
            place, text = _place(m['loc']), m['rest']
        m = _C_EXISTS.fullmatch(text) or _C_OWNER.fullmatch(text)
        if m is None:
            return None
        verb, body = m['v'].lower(), m['body']
        if verb.startswith('there '):
            tense = verb.split()[1]
            if existence is not None and tense != existence:
                return None
            existence = tense
        else:
            role = m['owner'].lower()
            if owner is None:
                if role in ('he', 'she', 'they', 'it'):
                    return None
                owner = _owner_key(role)
                if existence and (not role.startswith('the ') or place is None or not _container_location(place, owner)):
                    return None
            else:
                _bind_owner(role, owner, gendered_refs)
            if action and verb != action:
                return None
            action = verb
        if location := _C_LOCAL.fullmatch(body):
            loc = location['loc']
            if place is None and not system.rows and owner is None:
                place = _place(loc)
            elif _indefinite_location(loc):
                return None
            else:
                witnessed_places.add(_place(loc))
            body = location['rest']
        # Container holdings can be phrased either with the container as owner
        # or with existential "there"; action counts cannot switch to stocks.
        if existence and action and (action not in ('has', 'had', 'contains', 'contained')
                                     or (action in ('has', 'contains')) != (existence == 'are')
                                     or owner.partition(' of ')[0] not in _CONTAINERS
                                     or place is not None and not _container_location(place, owner)):
            return None
        if m := _C_WHOLE.fullmatch(body):
            root = _UNITS[m['root'].lower()]
            group = _parts(m['g'] or m['either'])
            _partition(group, root, explicit=bool(m['divided'] or m['exclusive']))
            if root in exhaustive and set(exhaustive[root]) != set(group):
                return None
            exhaustive[root] = group
            count = _number(m['n'], m['root'])
            if root in aggregate and aggregate[root] != count:
                return None
            aggregate[root] = count
            system.fact(root, count)
            continue
        if m := _C_TOTAL.fullmatch(body):
            group = _parts(m['g'])
            _partition(group)
            system.total(group, _number(m['n']))
            continue
        previous = []
        closed_remainder = False
        terms = _C_AND.split(body)
        for i, term in enumerate(terms):
            repeat = _C_EXISTS.fullmatch(term) or _C_OWNER.fullmatch(term)
            if repeat:
                if repeat['v'].lower() != verb or 'owner' in repeat.groupdict():
                    return None
                term = repeat['body']
            elif verb != 'there are' and verb != 'there were' and term.lower().startswith(verb + ' '):
                term = term[len(verb) + 1:]
            if m := _C_REL.fullmatch(term) or _C_DELTA.fullmatch(term):
                if m['echo']:
                    echo = m['echo'].lower()
                    if verb.startswith('there '):
                        if echo != verb.split()[1]:
                            return None
                    else:
                        if m['exist_echo']:
                            return None
                        aux = _ACT[verb][2] if verb in _ACT else 'did' if verb == 'contained' else 'does'
                        ref, _, actual = echo.rpartition(' ')
                        if actual != aux:
                            return None
                        if ref:
                            _bind_owner(ref, owner, gendered_refs)
                a, b = (_UNITS[m[x].lower()] for x in ('a', 'b'))
                if not _same_count_domain(a, b):
                    return None
                slots = m.groupdict()
                factor = _scale(slots['f']) if slots.get('f') else F(1)
                if not slots.get('f'):
                    _number(m['d'], m['a'])
                offset = _signed(m['d'], m['sg']) if m['sg'] else 0
                system.link(a, b, factor, offset)
                previous.extend(role for role in (a, b) if role not in previous)
            elif m := _C_FACT.fullmatch(term):
                noun = m['u'].lower()
                label = _UNITS[noun]
                n = _number(m['n'], noun)
                if label in _ROOTS:
                    if label in aggregate and aggregate[label] != n:
                        return None
                    aggregate[label] = n
                system.fact(label, n)
                if label not in previous:
                    previous.append(label)
            elif (m := _C_LESS.fullmatch(term)) and len(previous) == 1:
                label = _UNITS[m['a'].lower()]
                if not _same_count_domain(label, previous[0]):
                    return None
                system.link(label, previous[0], _scale(m['f']))
                previous.append(label)
            elif (m := _C_REST.fullmatch(term)) and i == len(terms) - 1 and previous:
                label = _UNITS[m['u'].lower()]
                group = (*previous, label)
                root = _partition(group, explicit=True)
                # \"The rest\" excludes earlier categories from the final bucket,
                # but does not say those earlier categories exclude each other.
                if not _disjoint(previous) and not set(group) <= set(exhaustive.get(root, ())):
                    return None
                if root in exhaustive and set(exhaustive[root]) != set(group):
                    return None
                exhaustive[root] = group
                closed_remainder = True
            else:
                return None
        if closed_remainder and root not in aggregate:
            return None
    if any(root not in exhaustive and any(_PARENT.get(role) == root for role in system.roles) for root in aggregate):
        return None
    for root, group in exhaustive.items():
        if any(_PARENT.get(role) == root and role not in group for role in system.roles):
            return None
        if root in aggregate:
            system.total(group, aggregate[root])
    # Any explicit location must resolve to the same container or stated place.
    loc = fields.get('loc')
    if loc:
        if _indefinite_location(loc):
            return None
        witnessed_places.add(_place(loc))
    if any(loc != place and not _container_location(loc, owner) for loc in witnessed_places):
        return None
    if fields.get('aux'):
        if action is None:
            return None
        _bind_owner(fields['owner'], owner, gendered_refs)
        base, _, aux = _ACT.get(action, ('contain', action, 'did' if action == 'contained' else 'does'))
        if (fields['base'].lower(), fields['aux'].lower()) != (base, aux):
            return None
    else:
        if action and action not in _STOCK_CONTEXTS:
            return None
        tense = existence or ('were' if action in ('had', 'contained') else 'are')
        if fields['v'].lower() != tense:
            return None
    family = 'residual_action_cohorts' if action and action not in _STOCK_CONTEXTS else 'residual_cohort_counts'
    if fields.get('u'):
        unit = _UNITS[fields['u'].lower()]
        return _finish(system, family, unit, group=(unit,))
    if fields.get('g'):
        group = _parts(fields['g'])
        root = _PARENT.get(group[0])
        explicit = set(group) <= set(exhaustive.get(root, ()))
        return _finish(system, family, _partition(group, explicit=explicit), group=group)
    a, b = (_UNITS[fields[slot].lower()] for slot in ('a', 'b'))
    if not _same_count_domain(a, b):
        return None
    return _finish(system, family, 'count', difference=(a, b, fields['sg']))


# Period comparisons use explicitly named, disjoint bins of one actor, action
# and unit. "By Wednesday" and inferred previous days do not identify a sum.
_CALENDARS = (
    ['monday', 'tuesday', 'wednesday', 'thursday', 'friday', 'saturday', 'sunday'],
    ['january', 'february', 'march', 'april', 'may', 'june', 'july', 'august', 'september', 'october', 'november', 'december'],
    ('last month', 'this month', 'next month'), ('last year', 'this year', 'next year'),
    ('yesterday', 'today', 'tomorrow'),
)
_PERIODS = _choices(p for calendar in _CALENDARS for p in calendar)
_PERIOD = rf'(?:(?:on|in) )?{_PERIODS}'
_P_CLAUSE = _rx(rf'(?:(?P<start>{_PERIOD}),? )?(?P<actor>{_OWNER_REF}) (?P<v>{_VERB}) (?P<body>.+)')
_P_COMPARE = _rx(rf'(?:(?P<f>{_SCALE}) as many|(?P<d>{_INT}) (?P<sg>more|fewer|less)) (?P<u>{_UNIT})(?: (?P<p>{_PERIOD}))? (?P<join>as|than) (?:(?P<ref>{_OWNER_REF}) did )?(?P<b>{_PERIOD})')
_P_FACT = _rx(rf'(?P<n>{_INT}) (?P<u>{_UNIT})(?: (?P<p>{_PERIOD}))?')
_P_ASK = _rx(rf'How many (?P<u>{_PLURAL}) did (?P<actor>{_OWNER_REF}) (?P<base>{_BASE})(?: (?:{_JOINT}))? (?P<when>{_PERIOD}|{_PERIOD} and {_PERIOD}|(?:during|over|for|in) (?:the (?P<n>two|three|four|five|six|seven)|both) (?P<calendar>days|months|years)(?: period)?)')


def _period(text):
    text = text.lower()
    if text.startswith('on ') and text[3:] in _CALENDARS[0]:
        return text[3:]
    if text.startswith('in ') and text[3:] in _CALENDARS[1]:
        return text[3:]
    if text.startswith(('on ', 'in ')):
        raise ValueError
    return text


def _periods(statements, ask):
    if not (request := _P_ASK.fullmatch(ask)):
        return None
    unit = _UNITS[request['u'].lower()]
    system, owner, verb = _Counts(), None, None
    gendered_refs = set()
    for raw in statements:
        if not (clause := _P_CLAUSE.fullmatch(_unlead(raw))):
            return None
        suffix = _P_COMPARE.fullmatch(clause['body']) or _P_FACT.fullmatch(clause['body'])
        if not suffix or bool(clause['start']) == bool(suffix['p']):
            return None
        if _UNITS[suffix['u'].lower()] != unit:
            return None
        actor, action = clause['actor'].lower(), clause['v'].lower()
        if verb is None:
            if action in _STOCK or _ACT[action][2] != 'did' or actor in ('he', 'she', 'they', 'it'):
                return None
            verb, owner = action, _owner_key(actor)
        else:
            if action != verb:
                return None
            _bind_owner(actor, owner, gendered_refs)
        period = _period(clause['start'] or suffix['p'])
        if suffix.re is _P_FACT:
            system.fact(period, _number(suffix['n'], suffix['u']))
        else:
            if suffix['ref']:
                _bind_owner(suffix['ref'], owner, gendered_refs)
            if bool(suffix['f']) != (suffix['join'].lower() == 'as'):
                return None
            if suffix['d']:
                _number(suffix['d'], suffix['u'])
            elif suffix['u'].lower() not in _WORDS:
                return None
            factor, offset = (_scale(suffix['f']), 0) if suffix['f'] else (F(1), _signed(suffix['d'], suffix['sg']))
            system.link(period, _period(suffix['b']), factor, offset)
    if verb is None or _ACT[verb][0] != request['base'].lower():
        return None
    _bind_owner(request['actor'], owner, gendered_refs)
    calendar = next((c for c in _CALENDARS if system.roles <= set(c)), None)
    if calendar is None:
        return None
    if request['calendar']:
        expected = ('days', 'months', 'months', 'years', 'days')[_CALENDARS.index(calendar)]
        if request['calendar'].lower() != expected:
            return None
        length = _int(request['n']) if request['n'] else 2
        positions = [calendar.index(r) for r in system.roles]
        if len(positions) != length or max(positions) - min(positions) + 1 != length:
            return None
        group = tuple(system.roles)
    else:
        group = tuple(_period(t) for t in request['when'].lower().split(' and '))
        if len(group) != len(set(group)):
            return None
    return _finish(system, 'residual_action_periods', unit, group=group)


def relative_residual_claim(question: str) -> EventClaim | None:
    """Return an exact, integral prompt-only claim; unsupported wording abstains."""
    if not _is_event_question(question):
        return None
    return _relative_residual_claim(' '.join(question.split()).removeprefix('Student: '))


def _relative_residual_claim(q):
    if not _SIGNAL.search(q):
        return None
    try:
        premises, ask = _statements(q)
        for parser in (_named, _cohorts, _periods):
            if parsed := parser(premises, ask):
                return parsed
    except (ValueError, ZeroDivisionError):
        return None
    return None
