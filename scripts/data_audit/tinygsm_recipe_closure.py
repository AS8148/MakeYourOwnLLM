"""Derive the answer of TinyGSM recipe and measuring questions from the question alone.

`recipe_closure_claim` splits the question into facts and ask, then tries closed grammars in
order: unit conversions, ingredient ratios, scaling a recipe to another yield, shortfalls
('needs 3 cups but has 1'), the number of fills of a measuring tool, and the capacity of a
stated container. It returns an EventClaim or QuantityClaim with the exact answer, or None.
`reviewed_sft_tiny_fusion` uses it as the independent second reader of recipe questions.
"""

import re
from fractions import Fraction as F

from .tinygsm_fraction_residual import _ACTOR, _FOOD, _REF, _owner, _person
from .tinygsm_ordered_events import (
    _FRAC,
    _INT,
    _NUMBER,
    _QUANTITY,
    EventClaim,
    _int,
    _value,
)
from .tinygsm_quantity_proofs import QuantityClaim


def _rx(text):
    """Compile a case-insensitive ASCII pattern."""
    return re.compile(text, re.IGNORECASE | re.ASCII)


# Vocabulary of the recipe grammars: dishes, yields, measures, ingredients.
_DISH = (
    r"(?:chocolate chip )?cookies?|(?:blueberry )?muffins?|(?:chocolate )?cakes?|cupcakes?|"
    r"brownies?|pancakes?|pizzas?|pies?|loaves of bread|loaf of bread|servings?|portions?"
)
_SERVINGS = rf"(?:{_INT}|(?:(?:{_INT}) )?dozens?(?: of)?)"
_MEASURE = (
    r"cups?|tablespoons?|teaspoons?|grams?|kilograms?|ml|millilit(?:er|re)s?|lit(?:er|re)s?|"
    r"(?:fluid )?ounces?|pounds?"
)
_INGREDIENT = (
    rf"{_FOOD}|chicken|cheese|raisins|chocolate|nuts|berries|blueberries|strawberries|peanut "
    rf"butter|whole wheat flour|all-purpose flour|oranges?|lemons?|tomatoes?|potatoes?|bananas?"
)
_COUNT_INGREDIENT = r"eggs?|oranges?|lemons?|tomatoes?|potatoes?|bananas?"
_VOL = (
    r"lit(?:er|re)s?|gallons?|quarts?|pints?|millilit(?:er|re)s?|ml|cups?|tablespoons?|teaspoons?"
)
_DECIMAL = rf"{_NUMBER}(?:\.[0-9]{{1,4}})?"
_SHARE = rf"{_FRAC}|{_DECIMAL}(?:%| percent)"
_MIX_WORD = _rx(
    rf"(?P<whole>{_INT}) and (?P<part>a half|a quarter|a third|one half|one quarter|one third)"
)
_AMOUNT_Q = (
    rf"(?:{_QUANTITY}|{_INT} and (?:a half|a quarter|a third|one half|one quarter|one third))"
)
_AMOUNT = _rx(
    rf"(?P<n>{_AMOUNT_Q}) (?:(?:of an? |a )?(?P<measure>{_MEASURE})(?: of)? "
    rf"(?P<ingredient>{_INGREDIENT})|(?P<count>{_COUNT_INGREDIENT}))"
)
_AMOUNT_JOIN = _rx(r",? and |, ")
# Patterns of the recipe facts and asks.
_RECIPE = (
    rf"(?:a|the) (?:(?:cake|cookie|brownie|bread|muffin|pancake|pizza) )?recipe(?: for "
    rf"(?P<dish_label>{_DISH}))?"
)
_NEEDS = r"(?:uses|needs|requires|calls for|takes)"
_YIELD_START = _rx(
    rf"(?:if )?{_RECIPE} (?:for making |makes |to make |yields )?(?P<n>{_SERVINGS}) "
    rf"(?P<dish>{_DISH}) {_NEEDS} (?P<amounts>.+)"
)
_YIELD_END = _rx(
    rf"(?:if )?{_RECIPE} {_NEEDS} (?P<amounts>.+?) (?:to (?:make|yield)|and (?:makes|"
    rf"yields)|for every|for a batch of) (?P<n>{_SERVINGS}) (?P<dish>{_DISH})"
)
_YIELD_CLAUSE = _rx(
    rf"(?:if )?{_RECIPE} (?:makes|yields) (?P<n>{_SERVINGS}) (?P<dish>{_DISH}),? and "
    rf"(?:(?:it )?{_NEEDS}) (?P<amounts>.+)"
)
_RECIPE_LIST = _rx(rf"(?:if )?{_RECIPE} {_NEEDS} (?P<amounts>.+)")
_RATIO = _rx(rf"(?:if )?{_RECIPE} {_NEEDS} (?P<a>.+?) for every (?P<b>.+?)(?: used)?")
_GOAL = _rx(
    rf"(?:if )?(?P<actor>{_ACTOR}) (?:want(?:s)? to|need(?:s)? to|(?:will|would) like to|"
    rf"will|plans? to) (?:make|bake|produce) (?P<n>{_SERVINGS}) (?P<dish>{_DISH})(?: using "
    rf"(?:the|this) (?:same )?recipe)?"
)
_USE = _rx(
    rf"(?:if )?(?P<actor>{_REF}|(?:the|this) recipe) (?:(?:wants?|plans?|needs?) to use|"
    rf"(?:wants?|needs?) to make (?:the|this) recipe using|(?:will|would) (?:use|need|"
    rf"require)|uses?|needs?|requires?|calls for) (?P<amount>.+)"
)
_SCALE = _rx(
    rf"(?:if )?(?P<actor>{_ACTOR}) (?:wants? to|needs? to|will|plans? to) "
    rf"(?:(?P<verb>halve|double|triple|quadruple) (?:the|this) recipe|make (?:only "
    rf")?(?P<share>{_SHARE})(?: of)? (?:the|this) (?:original )?recipe)"
)
_BASIS = _rx(rf"(?P<amount>.+?) for (?P<share>{_SHARE}) of (?:the|this) recipe")
_ASK_SCALE = (
    rf"(?:how (?:much (?P<mass>{_INGREDIENT})|many (?:(?P<unit>{_MEASURE}) of "
    rf"(?P<item>{_INGREDIENT})|(?P<count>{_COUNT_INGREDIENT})))) (?:is|are|will be|would be) "
    rf"(?:needed|required|used)|how (?:much (?P<mass2>{_INGREDIENT})|many "
    rf"(?:(?P<unit2>{_MEASURE}) of (?P<item2>{_INGREDIENT})|(?P<count2>{_COUNT_INGREDIENT}))) "
    rf"(?:do|does|would|will) (?P<actor>{_REF}) (?:need|use|require)"
)
_ASK = _rx(
    rf"(?:{_ASK_SCALE})(?: to (?:make|bake|produce) (?P<n>{_SERVINGS}) "
    rf"(?P<dish>{_DISH}))?(?: (?:using|with) (?:the|this) (?:same )?recipe| (?P<full>for "
    rf"(?:the|one) (?:whole|entire|full) recipe))?"
)
_ASK_RATIO = _rx(
    rf"(?:{_ASK_SCALE})(?: (?:for (?:a recipe that (?:calls for|requires|uses) )?|to use "
    rf")(?P<amount>.+)| if (?P<cond>{_REF}) (?:uses?|will use|needs? to use) "
    rf"(?P<conditional>.+))?"
)
# Patterns of the measuring-tool grammar (`_tool`) and the shortfall grammar.
_NEED_TOOL = _rx(
    rf"(?P<actor>{_ACTOR}) (?:needs? to measure|wants? to measure|is measuring|needs?) "
    rf"(?P<amount>.+?)(?: for (?:a|the) recipe)?"
)
_TOOL_KIND = r"cup measure|measuring cup|measuring spoon|scoop"
_TOOL = tuple(
    map(
        _rx,
        (
            rf"(?:if )?(?P<actor>{_REF}) (?:only )?(?:has|have|is using|are using|uses?|"
            rf"will use) (?:only )?(?:a |an )?(?P<cap>{_QUANTITY})(?:-| )(?P<unit>{_VOL}) "
            rf"(?P<tool>{_TOOL_KIND})",
            rf"(?:if )?(?P<actor>{_REF}) (?:only )?(?:has|have|is using|are using|uses?|"
            rf"will use) (?:only )?(?:a |an )?(?P<tool>{_TOOL_KIND}) (?:that |which "
            rf")?(?:can )?holds? (?P<cap>{_QUANTITY}) (?P<unit>{_VOL})(?: of "
            rf"(?P<substance>liquid|any ingredient))?",
        ),
    )
)
_TOOL_ASK_THING = (
    rf"it|the (?:(?P<cap>{_QUANTITY})(?:-| )(?P<tool_unit>{_VOL}) )?(?P<tool>{_TOOL_KIND}|cup)"
)
_ASK_TOOL = _rx(
    rf"how many (?:(?P<full>full )?times (?:do|does|will|would) (?P<actor>{_REF}) (?:need "
    rf"to|have to) (?P<action>fill|use) (?:up )?(?:{_TOOL_ASK_THING})(?: up)?|"
    rf"(?P<scoop>full )?scoops(?: of (?P<scoop_food>{_INGREDIENT}))? (?:do|does|will|"
    rf"would) (?P<scoop_actor>{_REF}) need)(?: with (?P<with_food>{_INGREDIENT})| to "
    rf"(?:get|have|measure|obtain) (?:exactly )?(?:the (?:(?:correct|required|exact|right) "
    rf")?amount(?: of (?P<item>{_INGREDIENT}))?|enough (?P<other>{_INGREDIENT})|(?:the "
    rf")?(?P<echo>{_QUANTITY}) (?P<echo_unit>{_MEASURE})(?: of "
    rf"(?P<echo_food>{_INGREDIENT}))?|the (?P<plain_food>{_INGREDIENT})))?(?P<partial>(?:,"
    rf"? (?:if|assuming) (?:the (?:last|final) fill|it) can be partial)?)"
)
_STOCK = _rx(
    rf"(?:if )?(?P<actor>{_REF}) (?:only )?(?:has|have) (?:only )?(?P<amount>.+?)(?: left| "
    rf"only| available)?"
)
_BARE_STOCK = _rx(rf"(?P<n>{_AMOUNT_Q}) (?P<unit>{_MEASURE})")
_SHORT = _rx(
    rf"how (?:much more(?: (?P<food>{_INGREDIENT}))?|many more (?:(?P<unit>{_MEASURE})(?: "
    rf"of (?P<item>{_INGREDIENT}))?|(?P<count>{_COUNT_INGREDIENT}))) (?:do|does|will|"
    rf"would) (?P<actor>{_REF}) need(?: to (?:buy|purchase|complete (?:the|this) recipe|"
    rf"finish (?:the|this) recipe|make (?:the|this) (?:recipe|cake)))?(?: in "
    rf"(?P<out>{_MEASURE}))?"
)
# Patterns of the capacity grammar (`_capacity`) and the conversion grammar.
_CONTAINER = r"(?:(?:water|fish) )?tank|pool|reservoir|bottle|jug|drum|barrel|bucket|container"
_LIQUID = r"water|milk|juice|oil|gasoline"
_CAPACITY = _rx(
    rf"(?:if )?(?:a|the) (?P<box>{_CONTAINER}) (?:can (?:hold|contain)|has (?:a "
    rf")?(?:maximum )?capacity of) (?P<n>{_DECIMAL}) (?P<unit>{_VOL})(?: of "
    rf"(?P<substance>{_LIQUID}))?"
)
_FILL_SUBJECT = rf"(?:if )?(?:it|the (?P<box>{_CONTAINER})) is (?:currently |already )?"
_FILLED = _rx(
    rf"{_FILL_SUBJECT}(?:(?P<f>{_SHARE}) (?:full(?: of (?P<x>{_LIQUID}))?|filled with "
    rf"(?P<y>{_LIQUID}))|filled to (?P<capacity_share>{_SHARE}) (?:of (?:its|the) "
    rf")?capacity|filled with (?P<n>{_DECIMAL}) (?P<unit>{_VOL}) of (?P<z>{_LIQUID}))"
)
_ASK_CAP = _rx(
    rf"how (?:much (?P<bare>{_LIQUID})|many (?P<unit>{_VOL}) of (?P<substance>{_LIQUID})) "
    rf"(?:is|are) (?:currently )?(?:there )?in the (?P<box>{_CONTAINER})"
)
_ASK_FREE = _rx(
    rf"how (?:much|many) (?:more )?(?:(?P<unit>{_VOL}) of )?(?P<substance>{_LIQUID}) "
    rf"(?:can (?P<pronoun>it|the (?P<box>{_CONTAINER})) (?:still )?hold|(?:is|are) needed "
    rf"to fill (?P<pronoun2>it|the (?P<box2>{_CONTAINER}))(?: completely)?)"
)
_RATE_AMOUNT = rf"{_AMOUNT_Q}|a|an"
_RATE_LEFT = rf"(?P<a>{_RATE_AMOUNT}) (?P<u>{_MEASURE})(?: of (?P<i>{_INGREDIENT}))?"
_RATE_RIGHT = rf"(?P<b>{_RATE_AMOUNT}) (?P<v>{_MEASURE})(?: of (?P<j>{_INGREDIENT}))?"
_CONVERSION = tuple(
    map(
        _rx,
        (
            rf"(?:if )?(?:there are |there is )?{_RATE_LEFT} (?:in|per|for every) {_RATE_RIGHT}",
            rf"(?:if |given that )?{_RATE_LEFT} (?:equals?|is equal to|are equal to|is "
            rf"equivalent to|are equivalent to) {_RATE_RIGHT}",
            rf"(?:if )?{_RATE_LEFT} (?:holds?|contains?) {_RATE_RIGHT}",
        ),
    )
)
# Start of the ask, and the ways the facts may be split into clauses.
_BOUNDARY = _rx(r"\bhow (?:many|much)\b")
_SPLITS = (
    _rx(r"[.;] "),
    _rx(
        r"[.;] |,? (?:however,? |but |and (?=(?:if )?(?:you|we|he|she|they|[A-Z][a-z]{1,"
        r"20}) (?:only |has |have |uses? |needs? |wants? |plans? )))"
    ),
    _rx(r"[.;] |, (?:and )?(?=(?:if |you |we |he |she |they |it |the ))"),
)


def _unit(text):
    """Canonical name of a measure ('ml' becomes 'milliliter')."""
    text = text.lower().removesuffix("s").replace("litre", "liter")
    return "milliliter" if text == "ml" else text


def _dish(text):
    """Singular, lowercase dish name."""
    return text.lower().replace("loaves of bread", "loaf of bread").removesuffix("s")


def _servings(text):
    """Parse a yield ('12', 'two dozen', 'a dozen') as a count."""
    low = text.lower().removesuffix(" of")
    if low.endswith(("dozen", "dozens")):
        prefix, _, _ = low.rpartition(" ")
        return 12 * (_int(prefix) if prefix else 1)
    return _int(low)


def _measure_value(text):
    """Parse an amount, also as a mixed number ('1 and 1/2')."""
    if m := _MIX_WORD.fullmatch(text):
        return _int(m["whole"]) + _value(m["part"])
    return _value(text)


def _amount(text):
    """Parse 'N <measure> of <ingredient>' into (ingredient, (unit, N, counted)), or None."""
    if not (m := _AMOUNT.fullmatch(text)):
        raise ValueError("unrecognized ingredient amount")
    return _matched_amount(m)


def _matched_amount(m):
    """Build (ingredient, (unit, N, counted)) from an amount match."""
    n = _measure_value(m["n"])
    if m["count"]:
        item = m["count"].lower()
        if n.denominator != 1 or (n == 1) == item.endswith("s"):
            raise ValueError("not a whole item count")
        unit = item.removesuffix("s").replace("potatoe", "potato").replace("tomatoe", "tomato")
        return unit, (unit, n, True)
    return m["ingredient"].lower(), (_unit(m["measure"]), n, False)


def _amounts(text):
    """Parse a list of amounts into {ingredient: (unit, N, counted)}, or None on repeats."""
    amounts = {}
    pos = 0
    while True:
        if not (m := _AMOUNT.match(text, pos)):
            raise ValueError("unrecognized ingredient amount")
        item, value = _matched_amount(m)
        if item in amounts or value[1] <= 0:
            raise ValueError("nonpositive or repeated ingredient")
        amounts[item] = value
        if m.end() == len(text):
            return amounts
        if not (join := _AMOUNT_JOIN.match(text, m.end())):
            raise ValueError("unrecognized ingredient list separator")
        pos = join.end()


def _factor(text):
    """Parse a scaling factor ('twice', 'half', 'three times')."""
    low = text.lower()
    return (
        _value(low[:-1]) / 100
        if low.endswith("%")
        else _value(low[:-8]) / 100
        if low.endswith(" percent")
        else _value(low)
    )


def _roles(known, asked):
    """True when the people named in the facts and in the ask are consistent."""
    if known and asked:
        owner = _person(known)
        if owner in ("he", "she", "they"):
            return False
        _owner(asked, owner, set())
    elif asked and _person(asked) in ("he", "she", "they"):
        return False
    return True


def _requested(m):
    """Return (asked item, asked unit) of a recipe ask."""
    fields = m.groupdict()
    count = fields.get("count") or fields.get("count2")
    ingredient = next(
        (fields[k] for k in ("mass", "mass2", "item", "item2") if fields.get(k)), None
    )
    unit = fields.get("unit") or fields.get("unit2")
    if count:
        item, _ = _amount("two " + count)
        return item, item
    return ingredient.lower(), _unit(unit) if unit else None


# An equivalent unit, when not specified in the request, can prevent a
# contradiction. It never establishes agreement.
# Families of units with exact conversion factors (in the smallest unit), for asks in another unit.
_EQUIVALENT_UNITS = (
    {"gram": F(1), "kilogram": F(1000)},
    {"milliliter": F(1), "liter": F(1000)},
    {"teaspoon": F(1), "tablespoon": F(3), "fluid ounce": F(6), "cup": F(48)},
    {"ounce": F(1), "pound": F(16)},
    {"pint": F(1), "quart": F(2), "gallon": F(8)},
)


def _measurement(family, unit, item, value, asked_unit):
    """Build a measurement claim; an ask in an equivalent unit adds the converted value."""
    equivalents = next((table for table in _EQUIVALENT_UNITS if unit in table), {})
    alternatives = (
        tuple(value * equivalents[unit] / scale for k, scale in equivalents.items() if k != unit)
        if asked_unit is None
        else ()
    )
    return QuantityClaim(family, f"{unit}/{item}", value, alternate_values=alternatives)


def _finish(family, item, amount, asked_unit, factor):
    """Scale the known amount by the factor into a claim, checking units and whole counts."""
    unit, n, discrete = amount
    value = n * factor
    if (
        n <= 0
        or factor <= 0
        or asked_unit
        and unit != asked_unit
        or discrete
        and value.denominator != 1
    ):
        return None
    return (
        EventClaim(family, f"{unit}/{item}", value, True)
        if discrete
        else _measurement(family, unit, item, value, asked_unit)
    )


def _scale(parts, ask_text):
    """Derive the amount needed when a recipe is scaled to another yield."""
    if not (ask := _ASK.fullmatch(ask_text)):
        return None
    item, asked_unit = _requested(ask)
    recipe = (
        _YIELD_END.fullmatch(parts[0])
        or _YIELD_START.fullmatch(parts[0])
        or _YIELD_CLAUSE.fullmatch(parts[0])
    )
    if recipe:
        if recipe["dish_label"] and _dish(recipe["dish_label"]) != _dish(recipe["dish"]):
            return None
        if ask["full"] is not None:
            return None
        if len(parts) == 2 and (goal := _GOAL.fullmatch(parts[1])) and not ask["n"]:
            target, dish, actor = goal["n"], goal["dish"], goal["actor"]
        elif len(parts) == 1 and ask["n"]:
            target, dish, actor = ask["n"], ask["dish"], None
        else:
            return None
        if _dish(dish) != _dish(recipe["dish"]) or not _roles(actor, ask["actor"]):
            return None
        factor = F(_servings(target), _servings(recipe["n"]))
        amount = _amounts(recipe["amounts"])[item]
        return _finish("closed_recipe_yield", item, amount, asked_unit, factor)
    if not (recipe := _RECIPE_LIST.fullmatch(parts[0])) or ask["n"]:
        return None
    if len(parts) == 2 and (scale := _SCALE.fullmatch(parts[1])) and ask["full"] is None:
        if not _roles(scale["actor"], ask["actor"]):
            return None
        factor = (
            {"halve": F(1, 2), "double": F(2), "triple": F(3), "quadruple": F(4)}[
                scale["verb"].lower()
            ]
            if scale["verb"]
            else _factor(scale["share"])
        )
        amount = _amounts(recipe["amounts"])[item]
    elif (
        len(parts) == 1
        and ask["full"] is not None
        and (basis := _BASIS.fullmatch(recipe["amounts"]))
    ):
        portion = _factor(basis["share"])
        if not 0 < portion <= 1 or not _roles(None, ask["actor"]):
            return None
        amount = _amounts(basis["amount"])[item]
        factor = 1 / portion
    else:
        return None
    return _finish("closed_recipe_portion", item, amount, asked_unit, factor)


def _ratio(parts, ask_text):
    """Derive an ingredient amount from a stated ratio between two ingredients."""
    recipe = _RATIO.fullmatch(parts[0])
    ask = _ASK_RATIO.fullmatch(ask_text)
    if not recipe or not ask:
        return None
    output, asked_unit = _requested(ask)
    a, x = _amount(recipe["a"])
    b, y = _amount(recipe["b"])
    if a == b or output not in (a, b) or x[1] <= 0 or y[1] <= 0:
        return None
    if (
        len(parts) == 2
        and (known := _USE.fullmatch(parts[1]))
        and not (ask["amount"] or ask["conditional"])
    ):
        amount, actor = known["amount"], known["actor"]
    elif len(parts) == 1 and (ask["amount"] or ask["conditional"]):
        amount, actor = ask["amount"] or ask["conditional"], ask["cond"]
    else:
        return None
    if not _roles(actor, ask["actor"]):
        return None
    named, (unit, n, _) = _amount(amount)
    if (named, output) == (a, b) and unit == x[0]:
        return _finish("bound_ingredient_ratio", b, y, asked_unit, n / x[1])
    if (named, output) == (b, a) and unit == y[0]:
        return _finish("bound_ingredient_ratio", a, x, asked_unit, n / y[1])
    return None


def _shortfall(parts, ask_text):
    """Derive how much more of an ingredient is needed than is available."""
    if len(parts) != 2 or not (ask := _SHORT.fullmatch(ask_text)):
        return None
    recipe, stock = _RECIPE_LIST.fullmatch(parts[0]), _STOCK.fullmatch(parts[1])
    if not recipe or not stock or not _roles(stock["actor"], ask["actor"]):
        return None
    needs = _amounts(recipe["amounts"])
    named = ask["food"] or ask["item"] or ask["count"]
    if named:
        item = named.lower() if not ask["count"] else _amount("two " + named)[0]
    elif len(needs) == 1:
        (item,) = needs
    else:
        return None
    unit, needed, discrete = needs[item]
    units = {_unit(s) for s in (ask["unit"], ask["out"]) if s}
    if units - {unit}:
        return None
    if bare := _BARE_STOCK.fullmatch(stock["amount"]):
        if len(needs) != 1 or discrete or _unit(bare["unit"]) != unit:
            return None
        existing = _measure_value(bare["n"])
    else:
        existing_unit, existing, present_discrete = _amounts(stock["amount"])[item]
        if existing_unit != unit or discrete != present_discrete:
            return None
    if existing > needed:
        return None
    family, value = "closed_recipe_shortfall", needed - existing
    return (
        EventClaim(family, f"{unit}/{item}", value, True)
        if discrete
        else _measurement(family, unit, item, value, next(iter(units), None))
    )


def _tool(parts, ask_text):
    """Derive how many fills of a measuring tool give the needed amount."""
    if (
        len(parts) != 2
        or not (ask := _ASK_TOOL.fullmatch(ask_text))
        or not (tool := next((m for rx in _TOOL if (m := rx.fullmatch(parts[1]))), None))
    ):
        return None
    recipe = _RECIPE_LIST.fullmatch(parts[0])
    personal = _NEED_TOOL.fullmatch(parts[0]) if recipe is None else None
    if not (recipe or personal):
        return None
    owner = personal["actor"] if personal else tool["actor"]
    refs = set()
    if _person(owner) in ("he", "she", "they"):
        return None
    _owner(tool["actor"], _person(owner), refs)
    _owner(ask["actor"] or ask["scoop_actor"], _person(owner), refs)
    needs = _amounts(recipe["amounts"] if recipe else personal["amount"])
    named = {
        val.lower()
        for k in ("item", "other", "scoop_food", "with_food", "echo_food", "plain_food")
        if (val := ask[k])
    }
    if not named and len(needs) == 1:
        named = needs.keys()
    if len(named) != 1:
        return None
    (item,) = named
    unit, total, discrete = needs[item]
    capacity = _value(tool["cap"])
    if discrete or unit != _unit(tool["unit"]) or capacity <= 0:
        return None
    if ask["scoop_actor"] and tool["tool"].lower() != "scoop":
        return None
    if (
        (named_tool := ask["tool"])
        and named_tool.lower().replace("cup measure", "measuring cup")
        != tool["tool"].lower().replace("cup measure", "measuring cup")
        and (
            named_tool.lower() != "cup"
            or tool["tool"].lower() not in ("measuring cup", "cup measure")
        )
    ):
        return None
    if ask["cap"] and (_value(ask["cap"]) != capacity or _unit(ask["tool_unit"]) != unit):
        return None
    if ask["echo"] and (_value(ask["echo"]) != total or _unit(ask["echo_unit"]) != unit):
        return None
    value = total / capacity
    if value.denominator != 1:
        # A stated choice of partial final fill makes ceil, not fractional
        # tool operations, the minimum number of pours.
        if not ask["partial"] or ask["full"] or ask["scoop"]:
            return None
        value = F(-(-value.numerator // value.denominator))
    return EventClaim("closed_measurement_fills", f"fill/{item}", value, True)


def _capacity(parts, ask_text):
    """Derive a container's capacity or free space from a stated filled fraction."""
    if len(parts) != 2 or not (
        ask := _ASK_CAP.fullmatch(ask_text) or _ASK_FREE.fullmatch(ask_text)
    ):
        return None
    base, fill = _CAPACITY.fullmatch(parts[0]), _FILLED.fullmatch(parts[1])
    if not base or not fill:
        return None
    box, unit = base["box"].lower(), _unit(base["unit"])
    references = {box, box.split(" ")[-1]}
    if any(
        v and v.lower() not in references
        for v in (ask["box"], ask.groupdict().get("box2"), fill["box"])
    ):
        return None
    # A generic tank can contain a different medium. Unspecified fill is
    # bound only by a named water tank, or by an explicit liquid.
    substance = fill["x"] or fill["y"] or fill["z"]
    if not substance and base["box"].lower().startswith("water "):
        substance = "water"
    if not substance:
        return None
    substance = substance.lower()
    if (
        (ask.groupdict().get("bare") or ask["substance"]).lower() != substance
        or base["substance"]
        and base["substance"].lower() != substance
    ):
        return None
    asked_unit = _unit(ask["unit"]) if ask["unit"] else None
    if asked_unit and asked_unit != unit:
        return None
    capacity = _value(base["n"])
    if fill["n"]:
        if _unit(fill["unit"]) != unit:
            return None
        contents = _value(fill["n"])
    else:
        contents = capacity * _factor(fill["f"] or fill["capacity_share"])
    if capacity <= 0 or not 0 <= contents <= capacity:
        return None
    value = contents if ask.re is _ASK_CAP else capacity - contents
    return _measurement("explicit_filled_capacity", unit, substance, value, asked_unit)


# Units by dimension: a volume and a mass are never compared.
_VOLUME_UNITS = {"cup", "tablespoon", "teaspoon", "liter", "milliliter", "fluid ounce"}
_MASS_UNITS = {"gram", "kilogram", "ounce", "pound"}


def _conversion(parts, ask_text):
    """Derive an amount from a stated rate between two units of a recipe."""
    if len(parts) != 2 or not (ask := _ASK.fullmatch(ask_text)) or ask["n"] or ask["full"]:
        return None
    recipe = _RECIPE_LIST.fullmatch(parts[0])
    rate = next((m for pattern in _CONVERSION if (m := pattern.fullmatch(parts[1]))), None)
    if recipe is None or rate is None or not _roles(None, ask["actor"]):
        return None
    item, output = _requested(ask)
    input_unit, amount, discrete = _amounts(recipe["amounts"])[item]
    u, v = _unit(rate["u"]), _unit(rate["v"])
    if discrete or u == v or {input_unit, output} != {u, v}:
        return None
    names = {name.lower() for k in ("i", "j") if (name := rate[k])}
    if names - {item}:
        return None
    if not ({u, v} <= _VOLUME_UNITS or {u, v} <= _MASS_UNITS) and not (rate["i"] and rate["j"]):
        return None
    a, b = (
        _measure_value(rate[k]) if rate[k].lower() not in ("a", "an") else F(1) for k in ("a", "b")
    )
    if a <= 0 or b <= 0:
        return None
    result = amount * (b / a if input_unit == u else a / b)
    return EventClaim("explicit_recipe_unit_conversion", f"{output}/{item}", result)


def recipe_closure_claim(question: str) -> EventClaim | QuantityClaim | None:
    """Derive one quantity with every operand, unit and role bound."""
    if len(question) > 460 or not question.isascii() or question.count("?") != 1:
        return None
    q = " ".join(question.split()).removeprefix("Student: ")
    low = q.lower()
    if not (
        "recipe" in low or "measure" in low or "scoop" in low or "full" in low or "filled" in low
    ):
        return None
    if not q.endswith("?") or not (boundary := _BOUNDARY.search(q)):
        return None
    raw = q[: boundary.start()]
    if not raw.endswith((". ", ", ", "; ")):
        return None
    facts, ask = raw[:-2], q[boundary.start() : -1]
    tried = set()
    for splitter in _SPLITS:
        parts = tuple(splitter.split(facts))
        if not 1 <= len(parts) <= 2 or parts in tried:
            continue
        tried.add(parts)
        for reducer in (_conversion, _ratio, _scale, _shortfall, _tool, _capacity):
            try:
                claim = reducer(parts, ask)
            except (KeyError, ValueError, ZeroDivisionError):
                continue
            if claim is not None:
                return claim
    return None
