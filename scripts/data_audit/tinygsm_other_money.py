"""Exact scoped monetary totals, changes, wage chains and currency conversions."""

from fractions import Fraction as F
import re


_WORDS = {'a': 1, 'an': 1, 'one': 1, 'two': 2, 'three': 3, 'four': 4, 'five': 5,
          'six': 6, 'seven': 7, 'eight': 8, 'nine': 9, 'ten': 10, 'eleven': 11, 'twelve': 12}
_COUNT = rf'(?:[1-9][0-9]{{0,5}}|{"|".join(_WORDS)})'
_NUMBER = r'(?:[0-9]{1,7}|[1-9][0-9]{0,2}(?:,[0-9]{3}){1,2})(?:\.[0-9]{1,2})?'
_PCT = r'[0-9]{1,3}(?:\.[0-9]{1,2})?'
_ACTOR = r'[a-z]{2,20}'
_THING = r"[a-z]+(?:[ -][a-z]+){0,7}"
_MONEY = rf'(?P<cash>\${_NUMBER}|{_NUMBER} (?:us dollars?|dollars?|cents?))'
_UNIT_PAY = 'for|at|(?:that |which )?(?:costs?|were priced at)'
_BUY = r'bought|buys|purchased|purchases|ordered|orders'
_START = re.compile(rf'(?P<actor>{_ACTOR}) (?P<verb>{_BUY}) (?P<lines>.+)')
_ADDED = re.compile(rf'(?:(?P<actor>{_ACTOR}) (?:then |also )?)?(?:{_BUY}) (?P<lines>.+)')
_LINE = re.compile(rf'(?P<n>{_COUNT}) (?P<item>{_THING})[ ,]+(?P<basis>{_UNIT_PAY}) {_MONEY}(?: (?P<each>each|in total|total|altogether))?')
_BAD_ITEM = re.compile(r'\b(?:some|free|another|more|additional|but|spent|paid|gave|sells?|probably|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|each|respectively|or|both|who|whose|however|times|dozen|half|quarter|score|couple|hundred|thousand|million)\b')
_LINE_SPLIT = re.compile(r', (?:and )?| and ')
_ITEM_COUNT = re.compile(rf'(?P<n>{_COUNT}) (?P<item>{_THING})')
_MENU_PRICE = re.compile(rf'(?P<article>an? )?(?P<item>{_THING}) (?:costs?|are priced at) {_MONEY}(?: (?P<each>each))?')
_INLINE_COST = re.compile(rf'(?P<counts>.+) and each (?P<kind>{_THING}) (?:costs?|is priced at) {_MONEY}')
_TOTAL = re.compile(rf'how much (?:money )?(?:did|does|will) (?P<actor>{_ACTOR}) (?:spend|pay)(?: in total| altogether)?\?|what (?:is|was) the total cost\?')
_CHANGE = re.compile(rf'how much change (?:did|does|will) (?P<actor>{_ACTOR}) (?:receive|get)\?')
_PAID = re.compile(rf'(?P<actor>{_ACTOR}) paid (?:the cashier )?(?:with )?(?:an? )?{_MONEY}(?: bill)?')
_EXTRA = re.compile(rf'(?P<actor>{_ACTOR}) (?:then |also )?paid (?:an additional |an extra )?{_MONEY} (?:in|for) (?:shipping|delivery|sales tax|tax|a tip|fees?)')
_DISCOUNT = re.compile(rf'(?P<actor>{_ACTOR}) (?:then |also )?(?:got|received|gets|used a coupon for|applied) (?:an? )?(?P<pct>{_PCT})(?:%| percent) (?:discount on|off) (?:the |(?:his|her) )?(?:total purchase|entire purchase|whole purchase|total cost|subtotal)')
_TAX = re.compile(rf'(?P<actor>{_ACTOR}) (?:then |also )?paid (?P<pct>{_PCT})(?:%| percent) (?:sales )?tax on (?:the |(?:his|her) )?(?P<base>total purchase|entire purchase|original price|subtotal|discounted (?:price|total))')
_SINGLE_SALE = re.compile(rf'(?:an? )?(?P<item>{_THING}) (?:originally costs|originally cost|costs|cost|was originally priced at|is originally priced at|is priced at|was priced at|is originally) {_MONEY}(?:,)? (?:but )?(?:is (?:now )?on sale for|went on sale for|is (?:now )?discounted by|was discounted by) (?P<pct>{_PCT})%(?: (?P<off>off))?')
_SINGLE_BASE = re.compile(rf'(?:an? )?(?P<item>{_THING}) (?:originally costs|originally cost|costs|cost|was originally priced at|is originally priced at|is priced at|was priced at|is originally) {_MONEY}')
_SALE_REVERSED = re.compile(rf'(?:an? )?(?P<item>{_THING}) is (?:now )?on sale for (?P<pct>{_PCT})% off (?:its|the) original price of {_MONEY}')
_STORE_DISCOUNT = re.compile(rf'(?:a|the) (?:store|shop|bookstore) (?:has|is having|is running) a sale (?:where|in which) (?:everything is|all items are) (?P<pct>{_PCT})% off')
_STORE_ASK = re.compile(rf'if (?:an? )?(?P<item>{_THING}) (?:originally costs|costs) {_MONEY}, (?P<ask>what .+\?)')
_SALE_ASK = re.compile(rf'what (?:is|was|will be) the (?P<intent>sale price|discounted price|new price|final price|final cost)(?: of the (?P<item>{_THING}))?\?')
_COMPOUND = re.compile(rf'after (?:an? )?(?P<a>{_PCT})% discount (?:followed by (?:an? )?(?P<b>{_PCT})% discount|is applied and (?:an? )?{_MONEY} (?:shipping|delivery) fee is added), (?P<ask>what .+\?)')
_BALANCE_START = re.compile(rf'(?P<actor>{_ACTOR}) (?:has|had|started with) {_MONEY}(?: (?:in (?P<possessive>their|his|her) (?P<account>wallet|bank account|savings account|piggy bank)|in cash))?')
_BALANCE_EVENT = re.compile(rf'(?:then,? )?(?P<actor>{_ACTOR}) (?:then |also )?(?P<verb>spent|spends|received|receives) {_MONEY}(?: on (?P<note>{_THING}))?')
_BALANCE_ASK = re.compile(rf'how much money (?:(?:does|did) (?P<a>{_ACTOR}) have (?:now|left)|will (?P<b>{_ACTOR}) have left)\?')
_EARN = re.compile(rf'(?P<actor>{_ACTOR}) (?:earns|makes|gets paid|is paid|earned|was paid) {_MONEY} (?:per|each|an?) (?P<period>hour|day|week|month|year)(?: at (?:his|her) job)?')
_WORK = re.compile(rf'(?P<actor>{_ACTOR}) (?:then )?(?:worked|works|will work) (?P<n>{_COUNT}) (?P<period>hours?|days?|weeks?|months?|years?)')
_EARN_ASK = re.compile(rf'how much(?: money)? (?:did|does|will) (?P<actor>{_ACTOR}) (?:earn|make|get paid)(?: in total| altogether)?\?')
_HOURLY = re.compile(rf'(?P<actor>{_ACTOR}) (?:earns|is paid|gets paid) \$(?P<base>{_NUMBER}) (?:an hour|per hour) for the first (?P<threshold>{_COUNT}) hours?(?: (?:he|she|(?P=actor)) works)?(?: (?:of work )?(?P<base_time>in a week|each week|every week|per week|per day|per shift))?(?:,)? and \$(?P<extra>{_NUMBER}) (?:per|for each) additional hour')
_HOURS_ASK = re.compile(rf'if (?P<worker>{_ACTOR}) (?:works|worked) (?:for )?(?P<hours>{_NUMBER}) hours(?: (?P<work_time>in a week|in a day|in a shift|this week|last week|per week|a week|per day|a day|per shift))?, how much (?:total money |money )?(?:did|does|will) (?P<actor>{_ACTOR}) (?:earn|make|get paid)(?: in total| altogether)?\?')
_SHIFT_RATE = re.compile(rf'(?P<actor>{_ACTOR}) (?:works|worked) (?P<hours>{_NUMBER}) hours? (?:a|per|each) day,? (?P<days>{_COUNT}) days? (?:a|per|each) week')
_SHIFT_ASK = re.compile(rf'if (?P<worker>{_ACTOR}) earns? \$(?P<rate>{_NUMBER}) (?:an hour|per hour), how much(?: money)? (?:will|does) (?P<actor>{_ACTOR}) (?:make|earn) in (?P<weeks>{_COUNT}) weeks?\?')
_PROFIT_ASK = re.compile(rf'what (?:is|was) (?P<possessive>the|its|their|his|her) (?:total )?profit\?|how much profit (?:does|did|will) (?P<actor>{_ACTOR}) (?:make|earn)\?')
_PROFIT_BALANCE = re.compile(rf'if (?:a |the )?(?:company|business|store|shop)\'s (?:total )?revenue is \$(?P<revenue>{_NUMBER}) and (?:its|the) (?:total )?expenses are \$(?P<cost>{_NUMBER}), (?P<ask>.+\?)')
_PROFIT_UNITS = re.compile(rf'(?:a|the) (?:company|business|store|shop) (?:sold|sells) (?P<n>{_COUNT}) units of (?:a|the) product (?:at|for) \$(?P<unit_price>{_NUMBER}) each')
_PROFIT_UNIT_COST = re.compile(rf'if the cost to (?:produce|make) (?:one|a) unit is \$(?P<unit_cost>{_NUMBER}), (?P<ask>.+\?)')
_PROFIT_BUY = re.compile(rf'(?:(?:a|the) )?(?P<actor>{_ACTOR}) (?:bought|buys|purchased|purchases) (?P<n>{_COUNT}) (?P<item>{_THING}) for \$(?P<cost>{_NUMBER}) (?P<basis>in total|total|altogether|each)')
_PROFIT_LOT = re.compile(rf'(?P<actor>{_ACTOR}) (?:bought|buys|purchased|purchases) a (?:bag|box|pack) of (?P<n>{_COUNT}) (?P<item>{_THING}) for \$(?P<cost>{_NUMBER})')
_PROFIT_RESOLD = re.compile(rf'(?P<actor>{_ACTOR}) (?:bought|buys|purchased|purchases) an? (?P<item>{_THING}) for \$(?P<cost>{_NUMBER}) and (?:sold|sells) it for \$(?P<price>{_NUMBER})')
_PROFIT_SELL = re.compile(rf'(?P<actor>{_ACTOR}) (?:sold|sells) (?:each|all (?P<n>{_COUNT})) (?P<item>{_THING}) (?:at|for) \$(?P<price>{_NUMBER})(?: (?P<each>each))?')
_CURRENCY = r'canadian dollars?|cad|us dollars?|american dollars?|usd|australian dollars?|aud|euros?|eur|british pounds?|gbp|japanese yen|yen|jpy|mexican pesos?|pesos?|indian rupees?|rupees?|inr|rmb|yuan|dollars?|cents?'
_RATE_NUMBER = r'(?:[0-9]{1,7}|[1-9][0-9]{0,2}(?:,[0-9]{3}){1,2})(?:\.[0-9]{1,5})?'
_RATE = rf'(?P<n>{_RATE_NUMBER}) (?P<source>{_CURRENCY}) (?P<relation>is worth|are worth|is equal to|is|are|equals?|can be exchanged for|to|=) (?P<m>{_RATE_NUMBER}) (?P<target>{_CURRENCY})'
_EQUIV = re.compile(rf'(?:(?:the exchange rate is|if) )?{_RATE}')
_CASH = re.compile(rf'(?P<actor>{_ACTOR}) (?:(?:traveled to [a-z]+ and )?(?:has|had|wants to exchange|exchanged|exchanges)|(?:plans to travel to [a-z]+ and )?needs to exchange) (?P<n>{_NUMBER}) (?P<source>{_CURRENCY})(?: (?:he|she) wants to exchange(?: for (?P<goal>{_CURRENCY}))?| from (?:his|her) trip to [a-z]+| to (?P<out>{_CURRENCY}))?')
_EXCHANGE_ADJUSTED = re.compile(rf'normally,? {_RATE}, but (?:the [a-z]+(?: [a-z]+){{0,6}}|a forex trader) (?:will |would )?only (?:gave|give|gives) (?P<who>{_ACTOR}) (?P<pct>{_PCT})% of the official exchange rate')
_CONVERT_ASK = re.compile(rf'(?:how many (?P<currency>{_CURRENCY}) (?:will|does|did|can|would) (?P<actor>{_ACTOR}) (?:get|receive)(?: (?:in|from) (?:the exchange|exchanging (?:his|her) money))?|how much money (?:did|will|does) (?P<other>{_ACTOR}) (?:get|receive) in (?P<out>{_CURRENCY}))\?')
_CURRENCIES = {'canadian dollar': 'CAD', 'us dollar': 'USD', 'american dollar': 'USD', 'australian dollar': 'AUD',
               'euro': 'EUR', 'british pound': 'GBP', 'yen': 'JPY', 'japanese yen': 'JPY', 'mexican peso': 'MXN',
               'peso': 'peso', 'rupee': 'INR', 'indian rupee': 'INR', 'rmb': 'CNY', 'yuan': 'CNY',
               'dollar': 'dollar', 'cent': 'cent',
               **{code.lower(): code for code in ('CAD', 'USD', 'AUD', 'EUR', 'GBP', 'JPY', 'INR')}}


def _n(text):
    return F(_WORDS.get(text, text.replace(',', '')))


def _cash(text):
    return _n(text[1:]) if text.startswith('$') else _n(text.split()[0]) / (100 if 'cent' in text else 1)


def _bind(actor, other):
    return other in (actor, 'he', 'she', None)


def _money(family, value, currency='USD'):
    # Ordinary money questions do not specify when to round a fractional cent.
    resolution = 1 if currency in ('JPY', 'cent') else 100
    if value >= 0 and (value * resolution).denominator == 1:
        return family, value, currency, False
    return None


def _kind(item):
    if item.endswith('ies'):
        return item[:-3] + 'y'
    if item.endswith(('ches', 'shes', 'sses', 'xes', 'zzes')):
        return item[:-2]
    return item[:-1] if item.endswith('s') and not item.endswith('ss') else item


def _counts(text):
    result = {}
    for part in _LINE_SPLIT.split(text):
        if (m := _ITEM_COUNT.fullmatch(part)) is None or _BAD_ITEM.search(m['item']):
            return None
        key = _kind(m['item'])
        if key in result:
            return None
        result[key] = _n(m['n'])
    return result


def _menu(text):
    prices = {}
    for part in _LINE_SPLIT.split(text):
        if (m := _MENU_PRICE.fullmatch(part)) is None or _BAD_ITEM.search(m['item']):
            return None
        if m['article'] is None and not m['each']:
            return None
        key = _kind(m['item'])
        if key in prices:
            return None
        prices[key] = _cash(m['cash'])
    return prices


def _lines(text):
    if paired := _INLINE_COST.fullmatch(text):
        counts = _counts(paired['counts'])
        key = _kind(paired['kind'])
        if counts is not None and key in counts and len(counts) == 1:
            return counts[key] * _cash(paired['cash'])
        return None
    total = 0
    for part in _LINE_SPLIT.split(text):
        if not (m := _LINE.fullmatch(part)) or _BAD_ITEM.search(m['item']):
            return None
        if re.search(r'\b(?:that|which)\b', m['item']) or (
            m['basis'].startswith(('that ', 'which ')) and ' of ' in m['item']
        ):
            # A relative price clause can modify the contents rather than
            # the purchased container, so do not infer its unit price.
            return None
        n, p = _n(m['n']), _cash(m['cash'])
        if n == 1 or m['each'] in ('in total', 'total', 'altogether'):
            total += p
        elif m['each'] == 'each':
            total += n*p
        else:
            return None  # A plural lot with no explicit price basis is ambiguous.
    return total


def _purchase(parts, ask):
    start = _START.fullmatch(parts[0])
    if start and (original := _lines(start['lines'])) is not None:
        actor = start['actor']
        return _settle(actor, original, parts[1:], ask, 'other_purchase_total') if actor not in ('he', 'she') else None
    if len(parts) < 2:
        return None
    if start:
        menu = _menu(parts[1])
    else:
        start, menu = _START.fullmatch(parts[1]), _menu(parts[0])
    if not start or start['actor'] in ('he', 'she') or not menu or not (counts := _counts(start['lines'])):
        return None
    if not counts.keys() <= menu.keys():
        return None
    original = sum(quantity * menu[item] for item, quantity in counts.items())
    return _settle(start['actor'], original, parts[2:], ask, 'other_purchase_menu_total')


def _settle(actor, original, stages, ask, family):
    subtotal = original
    stage = 'items'
    cash = None
    for part in stages:
        if stage == 'items' and (m := _ADDED.fullmatch(part)) and _bind(actor, m['actor']):
            addition = _lines(m['lines'])
            if addition is None:
                return None
            original += addition
            subtotal += addition
        elif stage == 'items' and (m := _DISCOUNT.fullmatch(part)) and _bind(actor, m['actor']):
            fraction = F(m['pct']) / 100
            if not 0 < fraction < 1:
                return None
            subtotal *= 1 - fraction
            if (subtotal * 100).denominator != 1:
                return None  # Intermediate rounding was not specified.
            stage = 'discount'
        elif stage in ('items', 'discount') and (m := _TAX.fullmatch(part)) and _bind(actor, m['actor']):
            if (stage == 'items' and m['base'].startswith('discounted')) or (stage == 'discount' and m['base'] not in ('original price', 'discounted price', 'discounted total')):
                return None  # After a discount, an unspecified subtotal can refer to either amount.
            tax_base = original if m['base'] == 'original price' else subtotal
            subtotal += tax_base * F(m['pct']) / 100
            stage = 'tax'
        elif stage != 'paid' and (m := _EXTRA.fullmatch(part)) and _bind(actor, m['actor']):
            subtotal += _cash(m['cash'])
            stage = 'extra'
        elif stage != 'paid' and (m := _PAID.fullmatch(part)) and _bind(actor, m['actor']):
            cash = _cash(m['cash'])
            stage = 'paid'
        else:
            return None
    if (m := _TOTAL.fullmatch(ask)) and _bind(actor, m['actor']) and cash is None:
        if stage != 'items':
            family = 'other_purchase_total_with_adjustments'
        return _money(family, subtotal)
    if (m := _CHANGE.fullmatch(ask)) and _bind(actor, m['actor']) and cash is not None:
        return _money('other_purchase_change', cash - subtotal)
    return None


def _sale(parts, ask):
    if len(parts) != 1:
        return None
    if (base := _SINGLE_BASE.fullmatch(parts[0])) and (then := _COMPOUND.fullmatch(ask)):
        a, b = F(then['a']) / 100, F(then['b']) / 100 if then['b'] else None
        if not 0 < a < 1 or b is not None and not 0 < b < 1:
            return None
        price = _cash(base['cash']) * (1-a)
        if (price * 100).denominator != 1:
            return None
        price = price * (1-b) if b is not None else price + _cash(then['cash'])
        ask, family = then['ask'], 'other_multistage_sale'
    elif (store := _STORE_DISCOUNT.fullmatch(parts[0])) and (base := _STORE_ASK.fullmatch(ask)):
        a = F(store['pct']) / 100
        if not 0 < a < 1:
            return None
        price, ask, family = _cash(base['cash']) * (1-a), base['ask'], 'other_explicit_store_sale'
    elif base := _SALE_REVERSED.fullmatch(parts[0]):
        a = F(base['pct']) / 100
        if not 0 < a < 1:
            return None
        price, family = _cash(base['cash']) * (1-a), 'other_explicit_sale'
    elif base := _SINGLE_SALE.fullmatch(parts[0]):
        a = F(base['pct']) / 100
        if not 0 < a < 1 or ('on sale for' in parts[0] and not base['off']):
            return None  # “on sale for X%” is not necessarily “X% off.”
        price, family = _cash(base['cash']) * (1-a), 'other_explicit_sale'
    else:
        return None
    if (m := _SALE_ASK.fullmatch(ask)) and m['item'] in (None, base['item']) and not _BAD_ITEM.search(base['item']):
        return _money(family, price)
    return None


def _balance(parts, ask):
    if len(parts) < 2 or not (m := _BALANCE_ASK.fullmatch(ask)) or not (base := _BALANCE_START.fullmatch(parts[0])):
        return None
    actor, value = base['actor'], _cash(base['cash'])
    pronoun = {'his': 'he', 'her': 'she', 'their': 'they'}.get(base['possessive'])
    subjects = (actor, pronoun) if pronoun else (actor, 'he', 'she')
    if actor in ('he', 'she') or (m['a'] or m['b']) not in subjects:
        return None
    if base['account'] in ('bank account', 'savings account'):
        # The ask refers to personal money, not the tracked account;
        # withdrawing from an account need not reduce personal money.
        return None
    for part in parts[1:]:
        if (purchase := _ADDED.fullmatch(part)) and purchase['actor'] in subjects:
            expense = _lines(purchase['lines'])
            if expense is None or expense > value:
                return None
            value -= expense
            continue
        for stage in part.split(' and '):
            event = _BALANCE_EVENT.fullmatch(stage)
            if not event or event['actor'] not in subjects or (event['note'] and _BAD_ITEM.search(event['note'])):
                return None
            signed = -1 if event['verb'].startswith('spe') else 1
            value += signed * _cash(event['cash'])
            if value < 0:
                return None
    return _money('other_cash_balance', value)


def _period(text):
    if text is None:
        return None
    return next(unit for unit in ('shift', 'week', 'day') if unit in text)


def _tiered_earnings(part, ask):
    if (rate := _HOURLY.fullmatch(part)) and (m := _HOURS_ASK.fullmatch(ask)):
        if (_period(rate['base_time']) != _period(m['work_time'])
                or not _bind(rate['actor'], m['worker']) or not _bind(rate['actor'], m['actor'])):
            return None
        hours, threshold = _n(m['hours']), _n(rate['threshold'])
        return _money('other_overtime_earnings', min(hours, threshold) * _n(rate['base'])
                      + max(0, hours-threshold) * _n(rate['extra']))
    if (shift := _SHIFT_RATE.fullmatch(part)) and (m := _SHIFT_ASK.fullmatch(ask)):
        hours, days = _n(shift['hours']), _n(shift['days'])
        if not (0 < hours <= 24 and days <= 7 and _bind(shift['actor'], m['worker']) and _bind(shift['actor'], m['actor'])):
            return None
        return _money('other_weekly_earnings', hours * days * _n(m['weeks']) * _n(m['rate']))
    return None


def _asks_business_profit(text):
    result = _PROFIT_ASK.fullmatch(text)
    return result and result['actor'] in (None, 'it', 'they') and result['possessive'] not in ('his', 'her')


def _profit(parts, ask):
    if not parts:
        if (m := _PROFIT_BALANCE.fullmatch(ask)) and _asks_business_profit(m['ask']):
            return _money('other_explicit_profit', _n(m['revenue']) - _n(m['cost']))
    elif len(parts) == 1:
        if ((sale := _PROFIT_UNITS.fullmatch(parts[0])) and (cost := _PROFIT_UNIT_COST.fullmatch(ask))
                and _asks_business_profit(cost['ask'])):
            return _money('other_unit_profit', _n(sale['n']) * (_n(sale['unit_price']) - _n(cost['unit_cost'])))
        if ((resale := _PROFIT_RESOLD.fullmatch(parts[0])) and (m := _PROFIT_ASK.fullmatch(ask))
                and _bind(resale['actor'], m['actor']) and not _BAD_ITEM.search(resale['item'])):
            return _money('other_unit_profit', _n(resale['price']) - _n(resale['cost']))
    elif len(parts) == 2:
        a = _PROFIT_BUY.fullmatch(parts[0]) or _PROFIT_LOT.fullmatch(parts[0])
        b, target = _PROFIT_SELL.fullmatch(parts[1]), _PROFIT_ASK.fullmatch(ask)
        if not (a and b and target and _bind(a['actor'], b['actor']) and _bind(a['actor'], target['actor'])):
            return None
        if any(_BAD_ITEM.search(x) for x in (a['item'], b['item'])) or _kind(a['item']) != _kind(b['item']):
            return None
        count = _n(a['n'])
        if b['n'] and (_n(b['n']) != count or not b['each']):
            return None
        cost = _n(a['cost']) * (count if a.groupdict().get('basis') == 'each' else 1)
        return _money('other_unit_profit', count * _n(b['price']) - cost)
    return None


def _earnings(parts, ask):
    if len(parts) != 2 or not (a := _EARN.fullmatch(parts[0])) or not (b := _WORK.fullmatch(parts[1])) or not (m := _EARN_ASK.fullmatch(ask)):
        return None
    if a['actor'] in ('he', 'she') or not _bind(a['actor'], b['actor']) or not _bind(a['actor'], m['actor']) or a['period'] != b['period'].rstrip('s'):
        return None
    return _money('other_earnings', _cash(a['cash']) * _n(b['n']))


def _currency(parts, ask):
    if len(parts) != 2 or not (m := _CONVERT_ASK.fullmatch(ask)):
        return None
    source, rate = _CASH.fullmatch(parts[0]), _EQUIV.fullmatch(parts[1]) or _EXCHANGE_ADJUSTED.fullmatch(parts[1])
    if source is None or rate is None:
        source, rate = _CASH.fullmatch(parts[1]), _EQUIV.fullmatch(parts[0])
    if source is None or rate is None or not _bind(source['actor'], m['actor'] or m['other']):
        return None
    def currency(text):
        return _CURRENCIES[text.removesuffix('s') if text not in _CURRENCIES else text]
    r, s = (currency(rate[k]) for k in ('source', 'target'))
    x, y = _n(rate['n']), _n(rate['m'])
    a, b = currency(source['source']), currency(m['currency'] or m['out'])
    target = source['goal'] or source['out']
    if x <= 0 or y <= 0 or a == b or {r, s} != {a, b} or target and currency(target) != b:
        return None
    adjustment = F(1)
    if 'pct' in rate.groupdict():
        # A discounted "exchange rate" can be inverted unless the quote
        # explicitly gives the received amount for one unit of outgoing cash.
        if a != r or x != 1 or rate['relation'] != 'is worth':
            return None
        adjustment = F(rate['pct']) / 100
        if not 0 < adjustment < 1 or not _bind(source['actor'], rate['who']):
            return None
    family = 'other_currency_adjusted_exchange' if adjustment != 1 else 'other_currency_exchange'
    return _money(family, _n(source['n']) * (y/x if a == r else x/y) * adjustment, b)


def money_claim(question):
    """Return (family, exact value, currency, discrete) only for a closed monetary ledger."""
    low = question.lower()
    if not ('$' in low or any(cue in low for cue in (' dollar', ' cents', ' euro', ' rupee', ' yuan', ' yen', ' peso', ' rmb', ' pounds', ' usd', ' eur', ' cad', ' jpy', ' gbp', ' aud', ' inr'))):
        return None
    *parts, ask = low.split('. ')
    if len(parts) > 7:
        return None
    if _CONVERT_ASK.fullmatch(ask):
        return _currency(parts, ask)
    if not ('$' in low or ' dollar' in low):
        return None  # A cents-only prompt has no default dollar-valued answer.
    if not parts or 'profit' in ask:
        if result := _profit(parts, ask):
            return result
        if not parts:
            return None
    if not parts:
        return None
    if len(parts) == 1 and ask.startswith('if '):
        if result := _tiered_earnings(parts[0], ask):
            return result
    if not (_CHANGE.fullmatch(ask) or _TOTAL.fullmatch(ask)):
        prefix, sep, terminal = ask.rpartition(', ')
        if sep and (_CHANGE.fullmatch(terminal) or _TOTAL.fullmatch(terminal)):
            parts.append(prefix)
            ask = terminal
    if _CHANGE.fullmatch(ask) or _TOTAL.fullmatch(ask):
        if result := _purchase(parts, ask):
            return result
    elif _BALANCE_ASK.fullmatch(ask):
        return _balance(parts, ask)
    elif _EARN_ASK.fullmatch(ask):
        return _earnings(parts, ask)
    elif 'profit' in ask:
        return None
    return _sale(parts, ask)
