"""Abstaining prompt and answer proofs for the TinyGSM paid-order repair."""

from fractions import Fraction
import re

from scripts.data_v1_filters import _tiny_entry

from .reviewed_sft_tiny_fusion import _COUNT, _FLAGS, _NAME, _NOT_NAME, _count, _normalize, _stock_compatible
from .reviewed_sft_tiny_numeric import numeric_status, tiny
from .tinygsm_static_other import NumericReturn, extended_numeric_return


_MEASURE = rf'{_COUNT}(?:\.[0-9]{{1,3}})?'
_PRICE = rf'{_COUNT}(?:\.[0-9]{{1,2}})?'
_DISTANCE = r'km|kilometers?|mi|miles?'
_SPEED = re.compile(
    rf'A (?:car|train|bus|truck|cyclist) (?:travels|moves|drives|rides) at a constant speed of '
    rf'(?P<rate>{_MEASURE}) (?P<unit>{_DISTANCE})(?:/h| per hour)\. ', _FLAGS,
)
_TRAVEL_TIME = re.compile(
    rf'How (?:long|many hours) (?:will|does) it take to (?:travel|cover) '
    rf'(?P<distance>{_MEASURE}) (?P<unit>{_DISTANCE})', _FLAGS,
)
_TRAVEL_DISTANCE = re.compile(
    rf'How (?:far|many (?P<unit>{_DISTANCE})) (?:will|does) it (?:travel|go) '
    rf'in (?P<hours>{_MEASURE}) hours?', _FLAGS,
)

_FRUITS = {'apples': 'apple', 'oranges': 'orange', 'pears': 'pear', 'peaches': 'peach',
           'strawberries': 'strawberry', 'blueberries': 'blueberry', 'lemons': 'lemon'}
_SEEDS = re.compile(
    rf'(?:(?P<owner>{_NAME}) (?:counts|has) a |A )'
    rf'(?P<container>carton|basket|box)(?(owner) of| (?:contains|holds)) '
    rf'(?P<count>{_COUNT}) (?P<fruit>[a-z]+)(?:, and |; |\. )'
    rf'Each (?P<single>[a-z]+) has (?P<seeds>{_COUNT}) seeds?(?: and {_COUNT} leaves)?\. '
    r'How many (?:total )?seeds (?:are there|are) (?:in total )?in '
    r'the (?P=container)(?: of (?P=fruit))?', _FLAGS,
)
_TRANSFERS = {'half': 2, 'one-half': 2, 'one-third': 3, 'one-quarter': 4}
_TRANSFER = re.compile(
    rf'(?P<owner>{_NAME}) (?:had|has) (?P<start>{_COUNT}) (?P<item>cupcakes|cookies|marbles)\. '
    rf'(?P<giver>{_NAME}) gave (?P<recipient>(?P=owner)|her|him) '
    rf"(?P<share>{'|'.join(_TRANSFERS)}) of (?P<possessor>(?P=giver)'s|his|her) "
    rf'(?P<stock>{_COUNT}) (?P=item)\. How many (?P=item) does (?P=owner) have now', _FLAGS,
)

_CAKES_AND_LEFTOVERS = re.compile(
    rf'(?P<host>{_NAME}) is (?:having|hosting) a party where (?P<pronoun>he|she) will serve cake\. '
    rf'Each cake has (?P<slices>{_COUNT}) slices?\. If (?P=pronoun) invites (?P<guests>{_COUNT}) guests?, '
    r'how many cakes should (?P=pronoun) buy\? How many slices of cake will be left over\?', _FLAGS,
)
_PUNCH_AND_BATCHES = re.compile(
    r'A company is (?:having|hosting) a (?:holiday )?party for (?:its|their) employees\. '
    rf'If they want to serve punch, and each person will drink (?P<cups>{_COUNT}) cups?, '
    rf'and there will be (?P<people>{_COUNT}) people at the party, '
    r'how (?:much punch|many cups of punch) should they make\? '
    rf'If the recipe makes (?P<yield>{_COUNT}) cups? of punch, how many batches should they make\?', _FLAGS,
)

_SMALL_COUNTS = {word: n for n, word in enumerate(
    ('one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten'), 1,
)}
_QUANTITY = rf'(?:{_COUNT}|{"|".join(_SMALL_COUNTS)})'
_STOCK_CHANGE = re.compile(
    rf'(?P<owner>(?:Coach )?{_NAME}) (?:had|has) (?:twice|(?P<factor>{_QUANTITY}) times) '
    rf'as many (?P<item>basketballs|footballs|baseballs) as (?P<baseline_owner>(?:Coach )?{_NAME}), '
    rf'plus (?P<offset>{_COUNT}) (?P=item)\. '
    rf'If (?P=baseline_owner) (?:had|has) (?P<baseline>{_COUNT}) (?P=item), '
    rf'how many (?P=item) does (?P=owner) have now, after giving away (?P<given>{_QUANTITY})(?: (?P=item))?\?', _FLAGS,
)

# The priced unit may itself be a sold package; there is no conversion from
# individual contents to packages, or from one package size to another.
_PURCHASE_UNIT = rf'(?:{"|".join(_FRUITS)}|bananas|(?:bags|boxes) of (?:chips|pasta|rice|cereal|flour|sugar))'
_PURCHASE_LINE = re.compile(
    rf'(?P<count>{_COUNT}) {_PURCHASE_UNIT} that cost \$(?P<price>{_PRICE}) each', _FLAGS,
)
_PURCHASE_SEPARATOR = re.compile(r', (?:and )?| and ', _FLAGS)
_PURCHASE = re.compile(
    rf'(?:Question [1-9][0-9]?\. )?(?P<buyer>{_NAME}) '
    r'(?:went to (?:the store|a market) to buy (?:food for the week|some fruits)\. (?P<actor>he|she) )?'
    r'bought (?P<lines>.+)\. How much did (?P<asker>(?P=buyer)|he|she) spend in total\?', _FLAGS,
)

_WEEKLY_PAY = re.compile(
    rf'A company pays its employees \$(?P<base>{_PRICE}) per hour for the first '
    rf'(?P<threshold>{_COUNT}) hours they work in a week, and \$(?P<extra>{_PRICE}) per hour '
    r'for each additional hour over (?P=threshold) hours\. '
    rf'If an employee works (?P<hours>{_COUNT}) hours in a week, how much will they be paid\?', _FLAGS,
)
_RECIPE_ITEM = r'sugar|flour|butter|milk|water|oats'
_INGREDIENT_RATE = re.compile(
    rf'A recipe (?:requires|uses|calls for) (?P<num>{_COUNT})/(?P<den>{_COUNT}) cups? of '
    rf'(?P<need>{_RECIPE_ITEM}) for every (?P<base>{_MEASURE}) cups? of (?P<input>{_RECIPE_ITEM})\. '
    rf'If you want to (?:make|use) (?P<want>{_MEASURE}) cups? of (?P=input), '
    r'how much (?P=need) do you need\?', _FLAGS,
)
_ADDITIONAL_PAGES = re.compile(
    rf'A (?P<reader>librarian|teacher|student) reads (?P<pages>{_COUNT}) pages in (?P<hours>{_MEASURE}) hours?\. '
    r'At the same pace, how many pages can the (?P=reader) read in an additional hour\?', _FLAGS,
)
_RETAIL_ITEM = r'bag|scarf|hat|coat|shirt|belt|watch'
_ITEM_DISCOUNT = re.compile(
    rf'(?P<buyer>{_NAME}) bought a (?P<a>{_RETAIL_ITEM}) (?:worth|originally priced at) \$(?P<x>{_PRICE}) and '
    rf'a (?P<b>{_RETAIL_ITEM}) (?:worth|originally priced at) \$(?P<y>{_PRICE})\. '
    rf'If (?P<actor>(?P=buyer)|he|she) got a (?P<discount>{_PRICE})% discount on the '
    rf'(?P<item>{_RETAIL_ITEM}) and spent \$(?P<z>{_PRICE}) on (?P<c>{_RETAIL_ITEM}|gloves|shoes), '
    r'how much did (?P=actor) spend in total\?', _FLAGS,
)
_RACE_TIME = re.compile(
    rf'An athlete runs (?P<run>{_MEASURE}) (?P<unit>{_DISTANCE}), then bikes (?P<bike>{_MEASURE}) (?P=unit), '
    rf'and then swims (?P<swim>{_MEASURE}) (?P=unit)\. '
    rf'If they maintain a constant speed of (?P<rate>{_MEASURE}) (?P=unit)(?:/(?:h|hour)| per hour) '
    r'throughout the entire race, how long did it take to complete the race\?', _FLAGS,
)

_COLOR = r'black|blue|brown|gray|green|orange|pink|purple|red|white|yellow'
_BAG = re.compile(
    rf'A bag (?:contains|holds) (?P<a>{_COUNT}) (?P<x>{_COLOR}) balls? and '
    rf'(?P<b>{_COUNT}) (?P<y>{_COLOR}) balls?\. '
    r'(?:If a ball is (?:chosen|drawn) (?:randomly|at random) from the bag, '
    r'what is the probability that it will be|One ball is drawn at random\. '
    r'What is the probability of drawing) '
    rf'an? (?P<want>{_COLOR}) ball\?', _FLAGS,
)
_BILLS = re.compile(
    rf'(?P<owner>(?:(?P<title>Mr\.|Mrs\.|Ms\.) )?{_NAME}) '
    rf'(?:has a \$(?P<bill>{_COUNT}) bill that (?P<holder>he|she) wants to change into smaller bills '
    rf'so (?P=holder) could distribute them to (?P<possessive>his|her) employees'
    rf'|wants to (?:change|exchange) \$(?P<cash>{_COUNT}) (?:into|for) smaller bills)\. '
    rf'(?P<actor>(?P=owner)|he|she) wants to (?:change|exchange|convert) '
    rf'(?P<num>{_COUNT})/(?P<den>{_COUNT}) of the money into \$(?P<x>{_COUNT}) bills '
    rf'(?:while|and) (?:the rest|the remaining money) into \$(?P<y>{_COUNT}) bills\. '
    r'How many (?:pieces of )?bills will (?P<ask>(?P=owner)|he|she) have (?:in all|in total)\?', _FLAGS,
)


def _number(text):
    return Fraction(text.replace(',', ''))


def _quantity(text):
    return _count(text) if text[0].isdigit() else _SMALL_COUNTS[text.lower()]


def _distance_unit(unit):
    return 'mi' if unit.lower().startswith('mi') else 'km'


def _separate_travel_answers(context, first, second):
    time = _TRAVEL_TIME.fullmatch(first)
    distance = _TRAVEL_DISTANCE.fullmatch(second)
    if time is None or distance is None:
        time = _TRAVEL_TIME.fullmatch(second)
        distance = _TRAVEL_DISTANCE.fullmatch(first)
    if time is None or distance is None:
        return False
    unit = _distance_unit(context['unit'])
    if (_distance_unit(time['unit']) != unit or
            (distance['unit'] and _distance_unit(distance['unit']) != unit)):
        return False
    rate, length, hours = map(_number, (context['rate'], time['distance'], distance['hours']))
    if min(rate, length, hours) <= 0:
        return False
    # A common rate is a supplied premise, not a reference to the other answer.
    # Abstain on the same trip restated in both directions or the same number.
    travelled = rate * hours
    return travelled != length and length / rate != travelled


def _separate_inventory_answers(first, second):
    seeds = _SEEDS.fullmatch(first)
    transfer = _TRANSFER.fullmatch(second)
    if seeds is None or transfer is None:
        seeds = _SEEDS.fullmatch(second)
        transfer = _TRANSFER.fullmatch(first)
    if seeds is None or transfer is None or _FRUITS.get(seeds['fruit'].lower()) != seeds['single'].lower():
        return False
    owner, giver = transfer['owner'].lower(), transfer['giver'].lower()
    seed_owner = (seeds['owner'] or '').lower()
    if owner == giver or seed_owner in (owner, giver) or _NOT_NAME.intersection((owner, giver, seed_owner)):
        return False
    start, stock = map(_count, (transfer['start'], transfer['stock']))
    possessor, recipient = transfer['possessor'].lower(), transfer['recipient'].lower()
    if possessor in ('his', 'her') and recipient != {'his': 'her', 'her': 'him'}[possessor]:
        # With no explicit distinct possessor, unequal stated inventories bind
        # the transferred stock to the giver rather than the recipient.
        if start == stock:
            return False
    given, remainder = divmod(stock, _TRANSFERS[transfer['share'].lower()])
    total_seeds = _count(seeds['count']) * _count(seeds['seeds'])
    return given > 0 and remainder == 0 and total_seeds != start + given


def has_separate_required_scalars(question: str) -> bool:
    """Prove two distinct mandatory numeric requests, without guessing their answers."""
    if not (text := _normalize(question)).endswith('?'):
        return False
    # These contracts identify the requested quantities, not serving sizes
    # per guest or whether the recipe can be scaled to fractional batches.
    if cakes := _CAKES_AND_LEFTOVERS.fullmatch(text):
        return cakes['host'].lower() not in _NOT_NAME and _count(cakes['slices']) > 1 and _count(cakes['guests']) > 0
    if punch := _PUNCH_AND_BATCHES.fullmatch(text):
        return _count(punch['yield']) > 1 and min(_count(punch['cups']), _count(punch['people'])) > 0
    if context := _SPEED.match(text):
        asks = text[context.end():-1]
        first, sep, second = asks.partition('? ')
        if sep:
            second = re.sub(r'^and ', '', second, count=1, flags=_FLAGS)
        else:
            first, sep, second = asks.partition(', and ')
        return bool(sep) and _separate_travel_answers(context, first, second)
    first, sep, second = text[:-1].partition('? ')
    return bool(sep) and _separate_inventory_answers(first, second)


def _stock_after_giveaway(match):
    owner, baseline_owner = (match[key].lower().rsplit(' ', 1)[-1] for key in ('owner', 'baseline_owner'))
    if owner == baseline_owner or _NOT_NAME.intersection((owner, baseline_owner)):
        return None
    factor = _quantity(match['factor']) if match['factor'] else 2
    given = _quantity(match['given'])
    starting = factor * _count(match['baseline']) + _count(match['offset'])
    if factor > 0 and 0 < given <= starting:
        return starting - given
    return None


def _purchase_total(match):
    buyer, asker = match['buyer'].lower(), match['asker'].lower()
    if buyer in _NOT_NAME or match['actor'] and asker not in (buyer, match['actor'].lower()):
        return None
    total = 0
    for line in _PURCHASE_SEPARATOR.split(match['lines']):
        if not (terms := _PURCHASE_LINE.fullmatch(line)):
            return None
        total += _count(terms['count']) * _number(terms['price'])
    return total


def _scalar_answer(text):
    if match := _BAG.fullmatch(text):
        a, b = map(_count, (match['a'], match['b']))
        x, y, want = (match[key].lower() for key in ('x', 'y', 'want'))
        if x != y and want in (x, y) and a + b:
            return Fraction(a if want == x else b, a + b)
    if match := _BILLS.fullmatch(text):
        owner = match['owner'].lower()
        if owner.rsplit(' ', 1)[-1] in _NOT_NAME:
            return None
        pronouns = {match[key].lower() for key in ('holder', 'actor', 'ask') if match[key]} - {owner}
        if title := match['title']:
            pronouns.add('he' if title.lower() == 'mr.' else 'she')
        if len(pronouns) > 1 or match['possessive'] and (match['possessive'].lower() == 'his') != ('he' in pronouns):
            return None
        operands = (match['bill'] or match['cash'], match['num'], match['den'], match['x'], match['y'])
        total, num, den, x, y = map(_count, operands)
        if total > 0 and 0 < num < den and x > 0 and y > 0 and x != y:
            a, b = Fraction(total * num, den * x), Fraction(total * (den - num), den * y)
            if a.denominator == b.denominator == 1:
                return a + b
    if match := _STOCK_CHANGE.fullmatch(text):
        return _stock_after_giveaway(match)
    if match := _PURCHASE.fullmatch(text):
        return _purchase_total(match)
    if match := _WEEKLY_PAY.fullmatch(text):
        threshold, hours = map(_count, (match['threshold'], match['hours']))
        return min(hours, threshold) * _number(match['base']) + max(0, hours - threshold) * _number(match['extra'])
    if match := _INGREDIENT_RATE.fullmatch(text):
        num, den, base, want = map(_number, (match['num'], match['den'], match['base'], match['want']))
        if min(num, den, base, want) > 0 and match['need'].lower() != match['input'].lower():
            return num * want / (den * base)
    if match := _ADDITIONAL_PAGES.fullmatch(text):
        hours = _number(match['hours'])
        if hours > 0:
            pages = _count(match['pages']) / hours
            if pages.denominator == 1:
                return pages
    if match := _ITEM_DISCOUNT.fullmatch(text):
        a, b, c, item = (match[key].lower() for key in ('a', 'b', 'c', 'item'))
        discount = _number(match['discount'])
        if a != b and c not in (a, b) and item in (a, b) and discount <= 100 and match['buyer'].lower() not in _NOT_NAME:
            x, y, z = map(_number, (match['x'], match['y'], match['z']))
            total = x + y + z - (x if item == a else y) * discount / 100
            if (100 * total).denominator == 1:  # No rule for rounding a fractional cent.
                return total
    if match := _RACE_TIME.fullmatch(text):
        run, bike, swim, rate = map(_number, (match['run'], match['bike'], match['swim'], match['rate']))
        if min(run, bike, swim, rate) > 0:
            return (run + bike + swim) / rate
    return None


def attests_scalar_reference(question: str, response: str) -> bool:
    """Require exact prompt and independent static return agreement; never run source."""
    expected = _scalar_answer(_normalize(question))
    if expected is None:
        return False
    returned = extended_numeric_return(response)
    if (not isinstance(returned, NumericReturn) or type(returned.actual) not in (int, float)
            or returned.ideal != expected):
        return False
    entry = _tiny_entry(response)
    if entry is None or not entry[1]:
        return False
    source = entry[0]
    status, _, actual = numeric_status(tiny, source)
    if (status != 'numeric' or type(actual) is not type(returned.actual) or actual != returned.actual
            or not _stock_compatible(float(actual), float(expected))):
        return False
    status, _, exact = numeric_status(tiny, source, exact=True)
    return status == 'numeric' and exact == expected
