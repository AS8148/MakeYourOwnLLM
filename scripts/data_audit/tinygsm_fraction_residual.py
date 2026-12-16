"""Derive the answer of TinyGSM questions built on fractions of an amount, from the question alone.

`fraction_residual_claim` covers inventories changed by fractional events over time ('gave a
third of the remaining'), recipes using fractions of a stock, partitions and subsets ('half of
the students, then a quarter of the rest'), and trips and distances covered in fractions. Each
grammar must consume every clause of the question. A recognized question whose facts are
missing, infeasible or conflicting raises `_Undetermined` internally and gives a claim with
`expected=None`. `tinygsm_recipe_closure` reuses some of its patterns.
"""

import re
from fractions import Fraction as F

from .tinygsm_ordered_events import (
    _FRAC,
    _INGREDIENT,
    _INT,
    _NOUN_UNIT,
    _NUMBER,
    _QUANTITY,
    _RESERVED,
    EventClaim,
    _int,
    _is_event_question,
    _unit,
    _value,
)


def _rx(pattern):
    """Compile a case-insensitive ASCII pattern."""
    return re.compile(pattern, re.IGNORECASE | re.ASCII)


# Shared pieces: people, items and shares.
_NAME = r"(?-i:[A-Z][a-z]{1,20})"
_PRONOUN = r"he|she|they"
_KIND = (
    r"baker|farmer|family|customer|shopper|driver|runner|cyclist|student|boy|girl|man|woman|person"
)
_ACTOR = rf"{_NAME}|a (?:{_KIND})|the (?:{_KIND})|you|we"
_REF = rf"{_ACTOR}|{_PRONOUN}"
_EXTRA_ITEMS = {
    "crackers": "cracker",
    "muffins": "muffin",
    "potatoes": "potato",
    "rocks": "rock",
    "beans": "bean",
    "berries": "berry",
    "bottles of water": "bottle of water",
    "packs of chips": "pack of chips",
    "pieces of candy": "piece of candy",
    "colored pencils": "colored pencil",
}
_UNITS = {**_NOUN_UNIT, **_EXTRA_ITEMS, **{v: v for v in _EXTRA_ITEMS.values()}}
_ITEM = "|".join(sorted(_UNITS, key=lambda noun: (-len(noun), noun)))
_SHARE = rf"(?:{_FRAC}|{_NUMBER}(?:\.[0-9]{{1,4}})?%)"
_POS = rf"the|his|her|their|{_NAME}\'s"
# Patterns of the inventory grammar (`_inventory`): opening amount, dated events, asks.
_START = _rx(
    rf"(?:If )?(?P<who>{_ACTOR}) (?:has|had|started with|starts with|collected|baked|made|bought|"
    rf"harvested|has just received|just received|received|earned) (?:a (?:collection|box|"
    rf"bag|basket|tray) of )?"
    rf"(?:(?P<n>{_INT}) (?P<item>{_ITEM})|\$(?P<cash>{_NUMBER}(?:\.[0-9]{{1,2}})?))"
    r"(?: for a bake sale| for the week| from (?:a|the) (?:store|supermarket)| in (?:a|"
    r"the) (?:bag|box|jar|basket|tray))?"
)
_OUTFLOW = (
    r"gave(?: away)?|gives?(?: away)?|donates?|donated|sells?|sold|eats?|ate|drinks?|drank|"
    r"loses?|lost|uses?|used|spends?|spent"
)
_INFLOW = r"bought|buys?|received|receives?|found|finds?|collected|collects?"
_DAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_PERIODS = ["first", "second", "third", "fourth", "fifth"]
_WHEN = _rx(
    rf"(?:on (?P<day>{'|'.join(_DAYS)})|(?:on|in|after) the "
    rf"(?P<ordinal>{'|'.join(_PERIODS)}) (?P<period>day|week|hour)|(?P<noon>before noon|"
    rf"after noon))"
)
_TIMES = re.compile(
    rf"(?:on (?:{'|'.join(_DAYS)})|(?:on|in|after) the (?:{'|'.join(_PERIODS)}) (?:day|"
    rf"week|hour)|before noon|after noon)",
    re.IGNORECASE | re.ASCII,
)
_MAIN_CUT = _rx(
    rf"\.(?: |$)|; |,? and (?=(?:then\b|(?:{_REF}|{_TIMES.pattern}) |"
    rf"(?:{_OUTFLOW}|{_INFLOW}|{_SHARE})\b|\$))"
)
_EVENT = _rx(
    rf"(?:(?:If |but )?(?P<who>{_REF}) )?(?:then )?(?:(?P<move>{_OUTFLOW}|{_INFLOW}) )?"
    rf"(?:\$(?P<cash>{_NUMBER}(?:\.[0-9]{{1,2}})?)|(?P<n>{_INT})(?: more)? (?P<item>{_ITEM})|"
    rf"(?:another )?(?P<f>{_SHARE})(?: of (?P<base>them|it|the rest(?: of (?:them|it))?|"
    rf"the remainder|"
    rf"what (?:was|is) left(?: after the first (?:day|week))?|(?:{_POS}) (?:original |remaining )?"
    rf"(?:amount|money|{_ITEM})|(?:{_POS}) remaining))?)"
    rf"(?: (?P<why>to (?P<to>{_NAME}|(?:his |her |their |a |the )?(?:friend|friends|"
    rf"brother|sister|mother|father|neighbor|neighbors|charity))"
    rf"(?:,? (?P<alias>{_NAME}))?|(?:on|for) (?P<purpose>[a-z]+(?: [a-z]+){{0,3}})|"
    rf"at the market|from (?:a|the) (?:store|supermarket)))?"
)
_ASK_LEFT = _rx(
    rf"how (?:many (?P<item>{_ITEM})|much (?:money)?)(?: (?:(?:does|did|will) (?P<who>{_REF}) "
    rf"(?:have left(?: for (?:himself|herself|themselves))?|still have)|(?:are|were) "
    rf"(?:left(?: unsold)?|not sold)|"
    r"remain(?: unsold)?|is left))(?: now| that day| at the end of the (?:day|week|bake "
    r"sale)| after (?P<days>[2-5]) days)?"
)
_ASK_GOT = _rx(rf"how (?:many (?P<item>{_ITEM})|much money) did (?P<who>{_NAME}) (?:get|receive)")
# Item kinds and purposes the inventory grammar accepts; edible items can be eaten.
_KINDS = {
    "gave": "give",
    "give": "give",
    "gives": "give",
    "donate": "donate",
    "donates": "donate",
    "donated": "donate",
    "sell": "sell",
    "sells": "sell",
    "sold": "sell",
    "eat": "eat",
    "eats": "eat",
    "ate": "eat",
    "drink": "drink",
    "drinks": "drink",
    "drank": "drink",
    "lose": "lose",
    "loses": "lose",
    "lost": "lose",
    "use": "use",
    "uses": "use",
    "used": "use",
    "spend": "spend",
    "spends": "spend",
    "spent": "spend",
}
_CLOSED_PURPOSES = frozenset(
    (
        "books",
        "games",
        "food",
        "rent",
        "gas",
        "groceries",
        "clothes",
        "clothing",
        "school supplies",
        "art supplies",
        "sports items",
        "toys",
        "a book",
        "a game",
        "a cake",
        "a vacation",
        "vacation",
        "scrambled eggs",
        "bread",
        "baking",
        "transportation",
        "a car",
        "bills",
    )
)
_EDIBLE = frozenset(
    [
        "apple",
        "berry",
        "candy",
        "chocolate",
        "cookie",
        "cracker",
        "cupcake",
        "donut",
        "egg",
        "grape",
        "gummy",
        "muffin",
        "orange",
        "pear",
        "potato",
    ]
) | {
    "pack of chips",
    "piece of candy",
}
# Pronoun that refers to a role noun ('the boy' is 'he').
_ROLE_PRONOUNS = {"boy": "he", "man": "he", "girl": "she", "woman": "she", "family": "they"}


class _Undetermined(ValueError):
    """A recognized question shape with a missing, infeasible or conflicting fact."""


def _person(text):
    """Return a lowercase person name, or raise for pronouns and other reserved words."""
    person = re.sub(r"^(?:a|the) ", "", text.lower())
    if person in _RESERVED and person not in ("you", "we", *_PRONOUN.split("|")):
        raise _Undetermined
    return person


def _owner(text, owner, pronouns, introduced=False):
    """Resolve a subject (name or pronoun) to the single known owner, or raise."""
    person = _person(text)
    if person in _PRONOUN.split("|"):
        if introduced or owner in ("you", "we"):
            raise _Undetermined
        if owner in _ROLE_PRONOUNS and person not in ("they", _ROLE_PRONOUNS[owner]):
            raise _Undetermined
        pronouns.add(person)
        if len(pronouns) > 1:
            raise _Undetermined
    elif person != owner:
        raise _Undetermined


def _count_unit(text, n=None):
    """Singular unit of a counted noun phrase, checking agreement with the count."""
    noun = text.lower()
    if noun in _EXTRA_ITEMS or noun in _EXTRA_ITEMS.values():
        unit = _UNITS[noun]
        if n is not None and (noun == unit) != (n == 1):
            raise _Undetermined
        return unit
    return _unit(noun, n)


def _share(text):
    """Parse a share written as a percent or a fraction."""
    return F(text[:-1].replace(",", "")) / 100 if text.endswith("%") else _value(text)


def _inventory_parts(facts):
    """Split inventory facts into (opening amount, event clauses)."""
    parts = _MAIN_CUT.split(facts)
    if len(parts) > 1 and (opening := _START.fullmatch(parts[0])):
        return opening, parts[1:]
    # A possession clause followed by a conjunction may have no sentence stop.
    if " and " in facts:
        first, rest = facts.split(" and ", 1)
        if opening := _START.fullmatch(first):
            return opening, _MAIN_CUT.split(rest)
    return None, ()


def _event_clause(text):
    """Match one event clause and its optional time phrase."""
    text = re.sub(r"^(?:then|finally|after that),? ", "", text, flags=re.IGNORECASE)
    when = None
    if m := _TIMES.match(text):
        when = _WHEN.fullmatch(m[0])
        text = text[m.end() :].lstrip(", ")
    for m in _TIMES.finditer(text):
        if (
            m.end() == len(text)
            and m.start()
            and text[m.start() - 1] == " "
            and (event := _EVENT.fullmatch(text[: m.start() - 1]))
        ):
            return (event, _WHEN.fullmatch(m[0])) if when is None else (None, None)
    return _EVENT.fullmatch(text), when


def _time_index(when):
    """Order key of a time phrase (before/after noon, weekday, ordinal period)."""
    if when["day"]:
        return "weekday", _DAYS.index(when["day"].lower())
    if when["ordinal"]:
        return when["period"].lower(), _PERIODS.index(when["ordinal"].lower())
    return "noon", int(when["noon"].lower() == "after noon")


def _inventory(facts, ask):
    """Derive what is left of an inventory after dated fractional events."""
    request = _ASK_LEFT.fullmatch(ask) or _ASK_GOT.fullmatch(ask)
    opening, statements = _inventory_parts(facts)
    if not request or not opening or len(statements) < 2:
        return None
    clauses = [_event_clause(part.rstrip(",")) for part in statements]
    if any(event is None for event, _ in clauses) or not any(event["f"] for event, _ in clauses):
        return None
    unit = _UNITS[opening["item"].lower()] if opening["item"] else "USD"
    unknown = EventClaim("residual_fractional_inventory", unit, None, unit != "USD")
    try:
        n = _int(opening["n"]) if opening["n"] else None
        if n is not None:
            _count_unit(opening["item"], n)
        initial = F(n) if n is not None else F(opening["cash"].replace(",", ""))
        if unit != (_count_unit(request["item"]) if request["item"] else "USD"):
            raise _Undetermined
        owner, pronouns, introduced = _person(opening["who"]), set(), False
        left, received_amounts, prior, last_move = initial, {}, None, None
        sale_only = request.re is _ASK_LEFT and re.search(
            r"\b(?:unsold|not sold)\b", ask, re.IGNORECASE
        )
        for i, (event, when) in enumerate(clauses):
            previous_time = prior
            if when:
                time = _time_index(when)
                if prior is not None and (time[0] != prior[0] or time[1] < prior[1]):
                    raise _Undetermined
                if when["ordinal"] and re.match(
                    rf"after the {when['ordinal']}", when[0], re.IGNORECASE
                ):
                    raise _Undetermined  # An after-date is not a closed period.
                prior = time
            if event["who"]:
                _owner(event["who"], owner, pronouns, introduced)
            if not i and (not event["who"] or not event["move"]):
                raise _Undetermined
            if event["who"] and not event["move"]:
                raise _Undetermined
            move = event["move"].lower() if event["move"] else None
            move = _KINDS.get(move.removesuffix(" away"), "add") if move else last_move
            last_move = move
            if sale_only and move != "sell":
                raise _Undetermined
            if (
                move == "spend"
                and unit != "USD"
                or unit == "USD"
                and move in ("eat", "drink", "sell", "use")
            ):
                raise _Undetermined
            recipient = event["alias"] or event["to"]
            purpose = (event["purpose"] or "").lower()
            if (
                move == "drink"
                and unit != "bottle of water"
                or move == "eat"
                and unit not in _EDIBLE
            ):
                raise _Undetermined
            if move == "use" and (
                unit != "egg" or purpose not in ("baking", "a cake", "bread", "scrambled eggs")
            ):
                raise _Undetermined
            if recipient and (move not in ("give", "donate") or _person(recipient) == owner):
                raise _Undetermined
            if purpose and move not in ("spend", "use"):
                raise _Undetermined
            if event["f"]:
                if move == "add":
                    raise _Undetermined
                share = _share(event["f"])
                if not 0 <= share <= 1:
                    raise _Undetermined
                basis = (event["base"] or "").lower()
                first = basis.split(" ", 1)[0]
                if first in ("his", "her", "their"):
                    _owner(
                        {"his": "he", "her": "she", "their": "they"}[first],
                        owner,
                        pronouns,
                        introduced,
                    )
                elif first.endswith("'s"):
                    _owner(first[:-2], owner, pronouns)
                suffix = re.sub(
                    r"^(?:\S+'s|the|his|her|their) (?:original |remaining )?", "", basis
                )
                if (
                    suffix in _UNITS
                    and _count_unit(suffix) != unit
                    or suffix in ("money", "amount")
                    and unit != "USD"
                ):
                    raise _Undetermined
                if "after the first" in basis:
                    period = basis.rsplit(" ", 1)[1]
                    if (
                        previous_time != (period, 0)
                        or prior != (period, 1)
                        or i != 1
                        or when is None
                    ):
                        raise _Undetermined
                if re.search(r"\b(?:remaining|rest|remainder|left)\b", basis):
                    amount = left * share
                elif "original" in basis or i == 0 and basis:
                    amount = initial * share
                else:
                    raise _Undetermined
            elif event["cash"] and unit == "USD":
                amount = F(event["cash"].replace(",", ""))
            elif event["n"] and _count_unit(event["item"], _int(event["n"])) == unit:
                amount = F(_int(event["n"]))
            else:
                raise _Undetermined
            if (
                (amount * (100 if unit == "USD" else 1)).denominator != 1
                or move != "add"
                and amount > left
            ):
                raise _Undetermined
            if request.re is _ASK_LEFT and request["days"] and amount and when is None:
                raise _Undetermined  # Every balance-changing event needs a date at a dated cutoff.
            left += amount if move == "add" else -amount
            if recipient:
                key = _person(recipient)
                received_amounts[key] = received_amounts.get(key, 0) + amount
                introduced = True
            if purpose and purpose not in _CLOSED_PURPOSES:
                introduced = True
        if (
            request.re is _ASK_LEFT
            and request["days"]
            and prior != ("day", int(request["days"]) - 1)
        ):
            raise _Undetermined
        asked = request["who"]
        if request.re is _ASK_GOT:
            value = received_amounts.get(_person(asked))
        else:
            if asked:
                _owner(asked, owner, pronouns, introduced)
            value = left
        return unknown._replace(expected=value)
    except (ValueError, ZeroDivisionError, KeyError):
        return unknown


# Patterns of the recipe grammar (`_recipe`).
_MEASURE = r"cups?|tablespoons?|teaspoons?|grams?|ounces?"
_FOOD = (
    rf"{_INGREDIENT}|vanilla extract|baking powder|baking soda|vinegar|yeast|cocoa powder|"
    rf"pasta|maple syrup|lemon juice"
)
_RECIPE = _rx(
    r"(?:if )?(?:a|the) (?:(?:cake|cookie|bread|muffin|pancake|pizza|candy|cooking) )?recipe"
    r"(?: for (?P<dish>(?:chocolate chip )?cookies|cakes?|brownies|pancakes|muffins|bread|"
    r"pizza|pasta salad))?"
    r" (?:(?:serves (?P<serves>[1-9][0-9]{0,5}) people and )?(?:calls for|needs|requires|"
    r"asks for|uses)) (?P<list>.+)"
)
_AMOUNT = _rx(
    rf"(?P<n>{_QUANTITY}) (?:of an? )?(?P<unit>{_MEASURE})(?: of)? (?P<item>{_FOOD})|"
    rf"(?P<eggs>{_INT}) eggs?"
)
_STOCK = _rx(
    rf"(?:if )?(?P<who>{_REF}) (?:only )?ha(?:s|ve) (?:only )?(?P<n>{_QUANTITY}) (?:of an? "
    rf")?(?P<unit>{_MEASURE})(?: of (?P<item>{_FOOD}))?"
)
_CAPACITY = _rx(
    rf"(?:if )?(?P<who>{_REF}) (?:only )?ha(?:s|ve) (?:only )?(?:a |an "
    rf")?(?P<n>{_QUANTITY})(?:[- ](?P<unit>{_MEASURE}))? (?P<tool>measuring cup|cup "
    rf"measure)"
)
_FOOD_ASK = (
    rf"(?:how (?:much (?P<mass>{_FOOD})|many (?P<unit>{_MEASURE}) of (?P<item>{_FOOD})|many "
    rf"(?P<eggs>eggs))|what amount of (?P<target>{_FOOD}))"
)
_NEED = rf"(?:is|are) (?:needed|required)|(?:do|does|will|would) (?P<who>{_REF}) need"
_ASK_SCALE = _rx(
    rf"{_FOOD_ASK} (?:(?:{_NEED})(?: to make (?P<target_count>{_INT}) (?P<dish>cakes|"
    rf"cookies|brownies|muffins|pancakes|pizzas))?|would be used for (?P<share>{_FRAC}) of "
    rf"the recipe)"
)
_ASK_SHORT = _rx(
    rf"how (?:much more(?: (?P<item>{_FOOD}))?|many more (?P<unit>{_MEASURE})(?: of "
    rf"(?P<measure_food>{_FOOD}))?) "
    rf"(?:{_NEED})(?: to (?:buy|complete the recipe|make the recipe|finish the recipe|get "
    rf"the full amount))?"
)
_ASK_FILLS = _rx(
    rf"how many (?:times (?:do|does|will|would) (?P<who>{_REF}) (?:need to|have to) "
    rf"(?:fill(?: up)? (?:it|this cup|the measuring cup|the cup|the measure)|use (?:it|the "
    rf"cup)|measure(?: out the (?P<item>{_FOOD}))?)"
    rf"(?: to (?:get|measure|obtain) (?:(?:the (?:correct|required|needed|right|exact) "
    rf"amount|enough)(?: of)?(?: (?P<for>{_FOOD}))?))?"
    rf"|scoops of (?P<scoop>{_FOOD}) (?:do|does|will|would) (?P<who2>{_REF}) need(?: to use)?)"
)
_MAKE = _rx(
    rf"(?:if )?(?P<who>{_REF}) (?:only )?(?:wants? to|needs? to|will) (?:"
    rf"(?P<verb>double|triple|quadruple|halve) (?:the recipe|it)|"
    rf"make (?:only )?(?P<scale>{_FRAC}|{_QUANTITY} times?) (?:of )?(?:the (?:original "
    rf")?recipe|it)|"
    rf"make (?P<num>{_INT}) (?:(?P<dish>cakes|cookies|brownies|muffins|pancakes|pizzas)|"
    rf"(?P<batch>batches?)(?: of the recipe)?)|"
    rf"serve (?P<serve>{_INT}) people)"
)
_BAKER_SHORT = _rx(
    rf"(?P<who>{_ACTOR}) wants? to make (?:a cake|a pie|cookies) that requires (?P<list>.+)"
)
_MEASURING = _rx(
    rf"(?P<who>{_ACTOR}) (?:is measuring out|needs to measure) (?P<list>.+?)(?: for a recipe)?"
)
_RECIPE_CUT = _rx(
    r"\. |,? (?:but |and (?=(?:you|we|if|[A-Z][a-z]+) (?:only |have |has |want|need)))"
)
_YIELD = _rx(
    rf"(?P<list>.+) to make (?P<count>{_INT}) (?P<dish>cakes|cookies|brownies|muffins|"
    rf"pancakes|pizzas)"
)


def _recipe_amounts(text):
    """Parse the amounts a recipe needs into {ingredient: (unit, amount)}."""
    amounts = {}
    for part in re.split(r",? and |, ", text):
        if not (m := _AMOUNT.fullmatch(part)):
            raise _Undetermined
        if m["eggs"]:
            item, unit, n = "eggs", "egg", F(_int(m["eggs"]))
        else:
            item, unit, n = m["item"].lower(), m["unit"].lower().rstrip("s"), _value(m["n"])
        if item in amounts or n <= 0:
            raise _Undetermined
        amounts[item] = (unit, n)
    return amounts


def _item_in_recipe(request, amounts):
    """Return (item, unit, amount needed) for the ingredient the ask refers to."""
    fields = request.groupdict()
    targets = {
        value.lower()
        for key in ("item", "mass", "eggs", "target", "measure_food", "scoop", "for")
        if (value := fields.get(key))
    }
    if not targets and len(amounts) == 1:
        targets.update(amounts)
    if len(targets) != 1:
        raise _Undetermined
    (item,) = targets
    if item not in amounts:
        raise _Undetermined
    unit, needed = amounts[item]
    if fields.get("unit") and fields["unit"].lower().rstrip("s") != unit:
        raise _Undetermined
    return item, unit, needed


def _recipe(facts, ask):
    # The request has one explicitly identified ingredient, never a sum of
    # unlike ingredients or an assumed volume of the resulting mixture.
    """Derive the amount left or needed when recipes use fractions of a stock."""
    request = _ASK_SCALE.fullmatch(ask) or _ASK_SHORT.fullmatch(ask) or _ASK_FILLS.fullmatch(ask)
    if request is None:
        return None
    opening, *clauses = _RECIPE_CUT.split(facts)
    recipe = (
        _RECIPE.fullmatch(opening)
        or _BAKER_SHORT.fullmatch(opening)
        or _MEASURING.fullmatch(opening)
    )
    if not recipe or len(clauses) > 1:
        return None
    mode = request.re
    family = {
        _ASK_SCALE: "residual_recipe_scale",
        _ASK_SHORT: "residual_recipe_shortfall",
        _ASK_FILLS: "residual_recipe_fills",
    }[mode]
    try:
        yields = _YIELD.fullmatch(recipe["list"])
        amounts = _recipe_amounts(yields["list"] if yields else recipe["list"])
    except (ValueError, ZeroDivisionError, KeyError):
        return None
    unknown = EventClaim(family, "fill" if mode is _ASK_FILLS else "", None, mode is _ASK_FILLS)
    try:
        declared = recipe.groupdict().get("dish")
        if yields and (
            recipe.re is not _RECIPE
            or declared
            and declared.lower().split()[-1].rstrip("s") != yields["dish"].lower().rstrip("s")
        ):
            raise _Undetermined
        item, unit, needed = _item_in_recipe(request, amounts)
        unknown = unknown._replace(
            unit=("fill" if mode is _ASK_FILLS else unit) + "/" + item,
            discrete=mode is _ASK_FILLS or unit == "egg",
        )
        who = recipe.groupdict().get("who")
        there = clauses[0] if clauses else ""
        step = ({_ASK_SHORT: _STOCK, _ASK_FILLS: _CAPACITY, _ASK_SCALE: _MAKE}[mode]).fullmatch(
            there
        )
        if there and step is None:
            return None
        asked = request["who"] or request.groupdict().get("who2")
        pronouns = set()
        if step:
            if who:
                _owner(step["who"], _person(who), pronouns)
            else:
                who = step["who"]
                if _person(who) in _PRONOUN.split("|"):
                    raise _Undetermined
        if who and asked:
            _owner(asked, _person(who), pronouns)
        elif asked and _person(asked) in _PRONOUN.split("|"):
            raise _Undetermined
        if mode is _ASK_SHORT or mode is _ASK_FILLS:
            if step is None or (step["unit"] or "cup").lower().rstrip("s") != unit:
                raise _Undetermined
            if mode is _ASK_SHORT and (
                (step["item"] and step["item"].lower() != item)
                or not step["item"]
                and len(amounts) != 1
            ):
                raise _Undetermined
            stock = _value(step["n"])
            if mode is _ASK_SHORT:
                value = needed - stock if stock <= needed else None
            else:
                value = needed / stock if stock > 0 else None
        else:
            if recipe.re is not _RECIPE:
                return None
            if step and (request["share"] or request["target_count"]):
                raise _Undetermined
            if request["share"]:
                factor = _value(request["share"])
            elif step and step["verb"]:
                factor = {"halve": F(1, 2), "double": F(2), "triple": F(3), "quadruple": F(4)}[
                    step["verb"].lower()
                ]
            elif step and step["scale"]:
                factor = _value(re.sub(r" times?$", "", step["scale"], flags=re.IGNORECASE))
            elif step and step["serve"] and recipe["serves"]:
                factor = F(_int(step["serve"]), _int(recipe["serves"]))
            elif step and step["batch"] and not yields and not recipe["serves"]:
                factor = F(_int(step["num"]))
            elif request["target_count"] or step and step["dish"]:
                target = request["target_count"] or step["num"]
                dish = (request["dish"] or step["dish"]).lower().rstrip("s")
                if yields and dish == yields["dish"].lower().rstrip("s"):
                    factor = F(_int(target), _int(yields["count"]))
                else:
                    raise _Undetermined
            else:
                return None
            value = needed * factor if factor > 0 else None
        if value is not None and unknown.discrete and value.denominator != 1:
            raise _Undetermined
        return unknown._replace(expected=value)
    except (ValueError, ZeroDivisionError, KeyError):
        return unknown


# Patterns of the partition grammar (`_partition`).
_COLORS = "red|blue|green|yellow|orange|purple|pink|black|white|brown"
_COIN = r"pennies|nickels|dimes|quarters|half-dollars"
_CATEGORY = rf"{_COLORS}|{_COIN}"
_PLACE = r"bag|jar|box|bin|bucket|basket|purse|drawer|tray"
_PARTITION_START = _rx(
    rf"(?:There (?:are|were) (?P<n>{_INT}) (?P<item>{_ITEM}) in (?:a|the) (?P<place>{_PLACE})|"
    rf"(?:A|The) (?P<place2>{_PLACE}) (?:has|contains|holds|is filled with) (?P<n2>{_INT}) "
    rf"(?P<item2>{_ITEM})(?: in total)?)"
)
_PARTITION_STEP = _rx(
    rf"(?:If )?(?P<share>{_SHARE})(?: of (?P<base>them|the (?:original |remaining )?(?:{_ITEM})|"
    rf"the remaining(?: ones)?|the rest|the remainder))? (?:are|were) (?P<category>{_CATEGORY})"
    rf"|the (?:rest|remainder|remaining (?P<rest_unit>{_ITEM})) (?:are|were) (?P<rest>{_CATEGORY})"
)
_PARTITION_ASK = _rx(
    rf"how many (?:(?P<color>{_COLORS}) (?P<item>{_ITEM})|(?P<coin>{_COIN})) "
    rf"(?:are|were) there(?: in the (?P<place>{_PLACE}))?|"
    rf"how many (?P<item2>{_ITEM}) (?:are|were) (?:neither|not) (?P<first>{_CATEGORY}) "
    rf"(?:nor|or) (?P<second>{_CATEGORY})"
    rf"(?: in the (?P<place2>{_PLACE}))?|"
    rf"how many (?P<item3>{_ITEM}) (?:are|were) (?P<included>{_COLORS}) (?:and|but) not "
    rf"(?P<excluded>{_COLORS})"
    rf"(?: in the (?P<place3>{_PLACE}))?"
)
_PARTITION_CUT = _rx(
    r"\. |; |,? and (?=(?:the (?:rest|remainder|remaining) |" + _SHARE + r"))|, (?=" + _SHARE + r")"
)


def _partition(facts, ask):
    """Derive the size of a group after successive fractional partitions."""
    if not (request := _PARTITION_ASK.fullmatch(ask)):
        return None
    first, *steps = _PARTITION_CUT.split(facts)
    if len(steps) < 2 or not (start := _PARTITION_START.fullmatch(first)):
        return None
    matches = [_PARTITION_STEP.fullmatch(step) for step in steps]
    if any(m is None for m in matches):
        return None
    item = start["item"] or start["item2"]
    unit = _UNITS[item.lower()]
    result = EventClaim("residual_named_fraction_partition", unit, None, True)
    try:
        n = _int(start["n"] or start["n2"])
        _count_unit(item, n)
        place = request["place"] or request["place2"] or request["place3"]
        if place and place.lower() != (start["place"] or start["place2"]).lower():
            raise _Undetermined
        asked = request["item"] or request["item2"] or request["item3"]
        if asked and _count_unit(asked) != unit:
            raise _Undetermined
        assigned, left = {}, F(n)
        # Each reported count concerns either the whole stock or its
        # complement of specific previous categories. Only denominations
        # are intrinsically disjoint; color labels may overlap.
        whole = remaining_scope = frozenset()
        denominations = unit == "coin"
        for i, m in enumerate(matches):
            label = (m["category"] or m["rest"]).lower()
            if label in assigned or (label in _COIN.split("|")) != denominations:
                raise _Undetermined
            if m["rest"]:
                if i != len(matches) - 1 or m["rest_unit"] and _count_unit(m["rest_unit"]) != unit:
                    raise _Undetermined
                share, scope = F(1), remaining_scope
            else:
                share = _share(m["share"])
                text = (m["base"] or "").lower()
                noun = re.sub(r"^the (?:remaining |original )?", "", text)
                if noun in _UNITS and _count_unit(noun) != unit:
                    raise _Undetermined
                if "remaining" in text or text in ("the rest", "the remainder"):
                    scope = remaining_scope
                elif not i or "original" in text:
                    scope = whole
                else:
                    raise _Undetermined
            if scope is None:
                raise _Undetermined
            value = (left if scope else n) * share
            if not 0 <= share <= 1 or value.denominator != 1:
                raise _Undetermined
            assigned[label] = value, scope
            if denominations or scope == remaining_scope:
                if value > left:
                    raise _Undetermined
                left -= value
                remaining_scope = remaining_scope | {label}
            else:
                # Two whole-population color counts do not supply their
                # intersection, so they cannot define a new remainder.
                remaining_scope = None
        if request["first"]:
            a, b = request["first"].lower(), request["second"].lower()
            if a == b or a not in assigned or b not in assigned:
                raise _Undetermined
            count_a, scope_a = assigned[a]
            count_b, scope_b = assigned[b]
            if not (
                denominations
                or (scope_a, scope_b) == (whole, {a})
                or (scope_b, scope_a) == (whole, {b})
            ):
                raise _Undetermined
            answer = n - count_a - count_b
        elif request["included"]:
            a, b = request["included"].lower(), request["excluded"].lower()
            answer, scope = assigned[a]
            if scope != {b}:
                raise _Undetermined
        else:
            answer, scope = assigned[(request["coin"] or request["color"]).lower()]
            if scope and not denominations:
                raise _Undetermined
        return result._replace(expected=answer)
    except (ValueError, ZeroDivisionError, KeyError):
        return result


# Patterns of the subset grammar (`_subset`).
_GROUP = r"students|people|guests|children|members|workers"
_SUBGROUP = r"(?:adult )?women|(?:adult )?men|girls|boys|(?:adult )?family members|adults|children"
_CONTEXT = r"(?:at|in) (?:a|the) (?:school|class|classroom|party|meeting|wedding|club)"
_ACTIVITY = (
    r"(?:play(?:s)? (?:sports|soccer|basketball|tennis)|(?:are|were) (?:in the chess club|"
    r"left-handed)|(?:drove|walked) to (?:school|the wedding))"
)
_SUBSET = _rx(
    rf"(?:There (?:are|were) (?P<total>{_INT}) (?P<group>{_GROUP})(?: {_CONTEXT})?|"
    rf"(?P<total2>{_INT}) (?P<group2>{_GROUP}) attended (?:a|the) wedding(?: reception)?)\. "
    rf"(?:If )?(?P<f>{_SHARE}) of (?P<base>them|the (?:{_GROUP})) (?:are|were) "
    rf"(?P<first>{_SUBGROUP})"
    rf"(?:\. |,? and |, )(?P<g>{_SHARE}) of (?:the|those) (?P=first) (?P<action>{_ACTIVITY})"
)
_SUBSET_ASK = _rx(rf"how many (?:of the )?(?P<subset>{_SUBGROUP}) (?P<action>{_ACTIVITY})")


def _subset(facts, ask):
    """Derive the size of a subset given as a fraction of a stated whole."""
    if not (request := _SUBSET_ASK.fullmatch(ask)) or not (match := _SUBSET.fullmatch(facts)):
        return None
    unit = match["first"].lower()
    result = EventClaim("residual_named_nested_fraction", unit, None, True)
    try:
        group, base = (match["group"] or match["group2"]).lower(), match["base"].lower()
        if (
            base not in ("them", "the " + group)
            or group == unit
            or unit != request["subset"].lower()
        ):
            raise _Undetermined
        if match["action"].lower() != request["action"].lower():
            raise _Undetermined
        n = _int(match["total"] or match["total2"])
        a, b = _share(match["f"]), _share(match["g"])
        subset = n * a
        value = subset * b
        if not (0 <= a <= 1 and 0 <= b <= 1) or subset.denominator != 1 or value.denominator != 1:
            raise _Undetermined
        return result._replace(expected=value)
    except (ValueError, ZeroDivisionError, KeyError):
        return result


# Patterns of the trip and distance grammars (`_trip`, `_distance`).
_DIST = r"miles?|kilomet(?:er|re)s?|km|meters?|metres?"
_MOTION_VERBS = {
    word: verb
    for verb, words in {
        "walk": "walk walks walked",
        "run": "run runs ran",
        "jog": "jog jogs jogged",
        "drive": "drive drives drove",
        "travel": "travel travels traveled travelled",
        "cycle": "cycle cycles cycled",
        "swim": "swim swims swam",
        "ride": "ride rides rode",
    }.items()
    for word in words.split()
}
_TRAVEL = "|".join(_MOTION_VERBS)
_TRAVEL_VERB = "|".join(sorted(set(_MOTION_VERBS.values())))
_VEHICLES = ["car", "bus", "train", "truck", "plane", "boat", "motorcycle", "bicycle"]
_TRAVELER = rf"{_ACTOR}|(?:a|the) (?:{'|'.join(_VEHICLES)})"
_ROUTE = _rx(
    rf"(?P<who>{_TRAVELER}) (?:{_TRAVEL}) (?:a total of |a distance of "
    rf")?(?P<n>{_QUANTITY}) ?(?P<unit>{_DIST})"
    r"(?: (?:in all|in total|to reach (?P<destination>his|her|their|its) destination))?"
)
_RATE = rf"(?P<rate>{_QUANTITY}) ?(?P<speed>{_DIST} per hour|(?:km|mi)/h|mph|kph)"
_ROUTE_RUN = _rx(
    rf"(?:If )?(?:(?P<who>{_TRAVELER}|he|she|they|it) (?:{_TRAVEL}) (?:at (?:(?:an? "
    rf")?(?:average )?speed of )?)?)?"
    rf"{_RATE} for (?P<half>the (?:first|second) half) of (?:the |(?P<owner>his|her|their|"
    rf"its) )?(?:total )?distance"
)
_ROUTE_OTHER = _rx(
    rf"(?:If )?(?:(?P<who>{_TRAVELER}|he|she|they|it) (?:{_TRAVEL}) )?"
    rf"(?:(?P<share>{_SHARE}) of (?:the )?(?:total )?distance|(?P<remainder>the remaining "
    rf"distance|the rest of the distance))"
    rf" at (?:a speed of )?{_RATE}"
)
_ROUTE_SHARE_ASK = _rx(
    rf"how (?:(?:many (?P<time>hours?|minutes?))|long) (?:did|does|will|would) it take"
    rf"(?: (?P<who>{_TRAVELER}|him|her|them|it))?(?: to (?:complete|finish|travel) (?:the "
    rf"(?:entire |whole )?(?:trip|journey|distance)|it))?"
    rf"(?:,? in (?P<out>hours?|minutes?))?|what (?:is|was) the total (?:travel )?time in "
    rf"(?P<unit>hours?|minutes?)"
)
_DIST_LEG = _rx(
    rf"(?:If )?(?:(?P<who>{_ACTOR}|{_PRONOUN}) )?(?:then,? )?(?:(?P<verb>{_TRAVEL}) )?"
    rf"(?:(?P<additional>a further|another) )?"
    rf"(?P<n>{_QUANTITY})(?: of an?)? (?P<unit>{_DIST})(?: (?P<when>in the (?:morning|"
    rf"afternoon|evening)|"
    rf"on (?:{'|'.join(_DAYS)}))| (?P<each>each day|every day|per day) for (?P<days>{_INT}) days)?"
)
_PAIR = (
    rf"(?P<first>{_NAME}) and (?P<second>{_NAME})|the two (?P<group>people|swimmers|runners|"
    rf"walkers|cyclists)"
)
_DIST_ASK = _rx(
    rf"how many (?P<unit>{_DIST}) (?:did|does) (?:(?P<who>{_ACTOR}|{_PRONOUN})|{_PAIR}) "
    rf"(?P<verb>{_TRAVEL_VERB}) "
    rf"(?:in all|altogether|in total)|what (?:is|was) the total distance "
    rf"(?P<actor>{_ACTOR}|{_PRONOUN}) "
    rf"(?P<action>{_TRAVEL}) in (?P<out>{_DIST})"
)
_DIST_CUT = _rx(r"(\. |; |,? (?:and then|and|before|while) )")
_TRIP_CUT = _rx(r"\. |; |,? (?:and then|and|while) ")


def _distance_unit(text):
    """Canonical distance unit name."""
    return {"km": "kilometer", "kilometre": "kilometer", "metre": "meter"}.get(
        unit := text.lower().rstrip("s"), unit
    )


def _speed_unit(text):
    """Distance unit of a speed ('mph' is miles)."""
    key = text.lower()
    if " per hour" in key:
        return _distance_unit(key.removesuffix(" per hour"))
    return "mile" if key in ("mph", "mi/h") else "kilometer"


def _trip(facts, ask):
    """Derive the duration of a trip covered in fractions at stated speeds."""
    if not (request := _ROUTE_SHARE_ASK.fullmatch(ask)):
        return None
    opening, *clauses = _TRIP_CUT.split(facts)
    if len(clauses) < 2 or not (route := _ROUTE.fullmatch(opening)):
        return None
    segments = [
        _ROUTE_RUN.fullmatch(clause) or _ROUTE_OTHER.fullmatch(clause) for clause in clauses
    ]
    if any(segment is None for segment in segments):
        return None
    output = request["time"] or request["out"] or request["unit"]
    unit = output.lower().rstrip("s") if output else ""
    result = EventClaim("residual_fractional_trip_time", unit, None)
    try:
        if (
            not unit
            or request["time"]
            and request["out"]
            and request["time"].lower() != request["out"].lower()
        ):
            raise _Undetermined
        owner, pronouns = _person(route["who"]), set()
        if route["destination"]:
            _trip_owner(route["destination"], owner, pronouns)
        dist = _distance_unit(route["unit"])
        length = _value(route["n"])
        # The same fraction can describe the same stretch twice. Only
        # ordered halves or a named complement establish a whole route.
        if len(segments) != 2:
            raise _Undetermined
        first, second = segments
        if first.re is second.re is _ROUTE_RUN:
            if (first["half"].lower(), second["half"].lower()) != (
                "the first half",
                "the second half",
            ):
                raise _Undetermined
            shares = (F(1, 2), F(1, 2))
        elif first.re is second.re is _ROUTE_OTHER and first["share"] and second["remainder"]:
            initial_share = _share(first["share"])
            shares = (initial_share, 1 - initial_share)
        else:
            raise _Undetermined
        hours = F(0)
        for segment, share in zip(segments, shares):
            if segment["who"]:
                _trip_owner(segment["who"], owner, pronouns)
            if segment.re is _ROUTE_RUN and segment["owner"]:
                _trip_owner(segment["owner"], owner, pronouns)
            rate = _value(segment["rate"])
            if rate <= 0 or _speed_unit(segment["speed"]) != dist or not 0 < share < 1:
                raise _Undetermined
            hours += length * share / rate
        if length <= 0:
            raise _Undetermined
        if request["who"]:
            _trip_owner(request["who"], owner, pronouns)
        return result._replace(expected=hours * (60 if unit == "minute" else 1))
    except (ValueError, ZeroDivisionError, KeyError):
        return result


def _trip_owner(actor, owner, pronouns):
    """Resolve the traveller of a trip clause to the known owner."""
    person = actor.lower()
    if person in ("it", "its"):
        if owner not in _VEHICLES:
            raise _Undetermined
    else:
        if (
            person in ("he", "she", "they", "him", "her", "them", "his", "their")
            and owner in _VEHICLES
        ):
            raise _Undetermined
        _owner(
            {"him": "he", "her": "she", "them": "they", "his": "he", "their": "they"}.get(
                person, person
            ),
            owner,
            pronouns,
        )


def _distance(facts, ask):
    """Derive the distance left or covered after fractional legs of a journey."""
    if not (request := _DIST_ASK.fullmatch(ask)):
        return None
    parts = _DIST_CUT.split(facts.removeprefix("During a vacation, "))
    legs = [_DIST_LEG.fullmatch(clause) for clause in parts[::2]]
    if (
        len(legs) < 2
        or any(leg is None for leg in legs)
        or not legs[0]["who"]
        or not legs[0]["verb"]
    ):
        return None
    unit = _distance_unit(request["unit"] or request["out"])
    result = EventClaim("residual_fractional_distance", unit, None)
    try:
        action = _MOTION_VERBS[(request["verb"] or request["action"]).lower()]
        if request["first"] or request["group"]:
            if len(legs) != 2 or not all(
                leg["each"] and leg["who"] and leg["verb"] for leg in legs
            ):
                raise _Undetermined
            names = {_person(leg["who"]) for leg in legs}
            if (
                len(names) != 2
                or names & set(_PRONOUN.split("|"))
                or any(not re.fullmatch(_NAME, leg["who"]) for leg in legs)
            ):
                raise _Undetermined
            if request["first"] and names != {request["first"].lower(), request["second"].lower()}:
                raise _Undetermined
            group = (request["group"] or "").lower()
            if (
                group not in ("", "people")
                and {"swimmers": "swim", "runners": "run", "walkers": "walk", "cyclists": "cycle"}[
                    group
                ]
                != action
            ):
                raise _Undetermined
            if any(
                _distance_unit(leg["unit"]) != unit or _MOTION_VERBS[leg["verb"].lower()] != action
                for leg in legs
            ):
                raise _Undetermined
            return result._replace(
                expected=sum(_value(leg["n"]) * _int(leg["days"]) for leg in legs)
            )
        owner = _person(legs[0]["who"])
        if owner in _PRONOUN.split("|") or any(leg["each"] for leg in legs):
            raise _Undetermined
        if legs[0]["additional"]:
            raise _Undetermined  # No prior leg to which this can be added.
        pronouns, value, prior_bins = set(), F(0), []
        verb = legs[0]["verb"].lower()
        for i, leg in enumerate(legs):
            if leg["who"]:
                _owner(leg["who"], owner, pronouns)
            if leg["verb"]:
                verb = leg["verb"].lower()
            elif (
                i == 0
                or leg["who"]
                or not leg["when"]
                or not legs[i - 1]["when"]
                or parts[2 * i - 1].strip(" ,").lower() not in ("and", "and then")
            ):
                raise _Undetermined
            if (
                _distance_unit(leg["unit"]) != unit
                or action != "travel"
                and _MOTION_VERBS[verb] != action
            ):
                raise _Undetermined
            when = leg["when"].lower().split(" ", 1) if leg["when"] else None
            timing = tuple(when) if when else None
            # Distinct weekday bins (or distinct times of day) are
            # disjoint; a time of day can be inside a named weekday.
            if (
                i
                and not leg["additional"]
                and (
                    timing is None
                    or any(
                        previous is None or previous[0] != timing[0] or previous == timing
                        for previous in prior_bins
                    )
                )
            ):
                raise _Undetermined
            prior_bins.append(timing)
            value += _value(leg["n"])
        _owner(request["who"] or request["actor"], owner, pronouns)
        return result._replace(expected=value)
    except (ValueError, ZeroDivisionError, KeyError):
        return result


# A question is read only if it mentions a fraction; its ask starts at `_QUESTION`.
_FRACTION_CUE = _rx(r"\b(?:[0-9]+/[0-9]+|half|quarter|thirds?|quarters?|[0-9]+(?:\.[0-9]+)?%)")
_QUESTION = _rx(r"\b(?:how (?:many|much|long)|what (?:amount|is|was))\b")


def fraction_residual_claim(question):
    """Derive only exact scoped fraction claims, without looking at the reference."""
    if not _is_event_question(question):
        return None
    return _fraction_residual_claim(" ".join(question.split()).removeprefix("Student: "))


def _fraction_residual_claim(q):
    """Return the claim of the first grammar that reads the normalized question."""
    if not q.endswith("?") or q.count("?") != 1 or not _FRACTION_CUE.search(q):
        return None
    boundaries = list(_QUESTION.finditer(q))
    if not boundaries:
        return None
    start = boundaries[-1].start()
    facts, ask = q[:start].rstrip(" .,;"), q[start:-1]
    low = facts.lower()
    if ("recipe" in low or "measure" in low or "that requires" in low) and (
        result := _recipe(facts, ask)
    ):
        return result
    if ("distance" in low or re.search(r"\b(?:miles?|kilomet(?:er|re)s?|km)\b", low)) and (
        result := _trip(facts, ask) or _distance(facts, ask)
    ):
        return result
    if result := _partition(facts, ask) or _subset(facts, ask):
        return result
    if re.search(r"\b(?:left|remain|unsold|not sold|receive|get|still have)\b", ask, re.IGNORECASE):
        return _inventory(facts, ask)
    return None
