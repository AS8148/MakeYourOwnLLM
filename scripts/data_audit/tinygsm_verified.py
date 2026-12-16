"""Exact expected answers of a few fixed-wording TinyGSM question templates.

Each pattern matches a whole question of one template (speed, recipe scaling, percent, ratio,
unit price, sale discount); `_oracle` and `_closed_role_expected` compute the answer exactly
with fractions. `reviewed_sft_tiny_fusion` uses them as extra independent readers: when one of
them disagrees with its derived answer, the question is not judged.
"""

import re
from fractions import Fraction

# A number and a positive integer as written in the templates.
_NUM = r"[0-9]{1,8}(?:\.[0-9]{1,4})?"
_INT = r"[1-9][0-9]{0,6}"


def _pattern(body):
    """Compile a whole-question pattern with an optional 'Student: ' prefix and a final '?'."""
    return re.compile(r"(?:Student: )?" + body + r"\?", re.IGNORECASE)


# The templates read by `_oracle`.
_SPEED = _pattern(
    rf"A (?P<vehicle>car|train) travel(?:s|ed) (?P<distance>{_NUM}) (?P<unit>miles|kilometers) "
    rf"in (?P<hours>{_NUM}) hours?(?: and (?P<minutes>{_NUM}) minutes?)?\. What (?:is|was) "
    r"(?:the (?:average )?speed of the (?P=vehicle)|its (?:average )?speed|the "
    r"(?P=vehicle)'s average speed) in (?P=unit) per hour"
)
_RECIPE = _pattern(
    rf"A recipe calls for (?P<quantity>{_NUM})(?:/(?P<denominator>{_INT}))? cups? of "
    rf"(?P<ingredient>flour|sugar) "
    rf"to make (?P<original>{_INT}) cookies\. (?:How much (?P=ingredient) is needed to "
    rf"make (?P<new>{_INT}) cookies|"
    rf"How many cups of (?P=ingredient) are needed to make (?P<alternate>{_INT}) cookies)"
)
_PERCENT = _pattern(rf"If ({_NUM})% of a number is ({_NUM}), what is the number")
_RATIO = rf"is (?P<boys>{_INT}):(?P<girls>{_INT})"
_RATIO_TOTAL = _pattern(
    rf"The ratio of boys to girls in a class {_RATIO}\. If there are (?P<total>{_INT}) "
    rf"students in the class, "
    r"how many (?P<asked>boys|girls) are there"
)
_TOTAL_RATIO = _pattern(
    rf"In a class of (?P<total>{_INT}) students, the ratio of boys to girls {_RATIO}\. "
    r"How many (?P<asked>boys|girls) are in the class"
)
_PRICE = _pattern(
    rf"If (?P<original>{_INT}) (?P<item>apples|pencils|books|pens) cost \$(?P<price>{_NUM}), "
    rf"how much (?:would|will|do) (?P<new>{_INT}) (?P=item) cost"
)
_DISCOUNT = _pattern(
    rf"If a shirt costs \$({_NUM}) and is on sale for ({_NUM})% off, what is the sale "
    rf"price(?: of the shirt)?"
)


def _oracle(question):
    """Return (exact answer, asks for a head count) for a matched template, or None."""
    text = question.lower()
    if text.endswith(" per hour?") and (match := _SPEED.fullmatch(question)):
        hours = Fraction(match["hours"]) + Fraction(match["minutes"] or 0) / 60
        return (Fraction(match["distance"]) / hours, False) if hours else None
    if text.endswith(" cookies?") and (match := _RECIPE.fullmatch(question)):
        return (
            Fraction(match["quantity"])
            * int(match["new"] or match["alternate"])
            / (int(match["original"]) * int(match["denominator"] or 1)),
            False,
        )
    if text.endswith(" what is the number?") and (match := _PERCENT.fullmatch(question)):
        percent = Fraction(match[1])
        return (Fraction(match[2]) * 100 / percent, False) if percent else None
    if (
        text.endswith((" are there?", " are in the class?"))
        and "ratio of boys to girls" in text
        and (match := _RATIO_TOTAL.fullmatch(question) or _TOTAL_RATIO.fullmatch(question))
    ):
        total, boys, girls = (int(match[key]) for key in ("total", "boys", "girls"))
        asked = match["asked"].lower()
        if asked in ("boys", "girls"):
            return Fraction(total * int(match[asked]), boys + girls), True
    if text.endswith(" cost?") and (match := _PRICE.fullmatch(question)):
        return Fraction(match["price"]) * int(match["new"]) / int(match["original"]), False
    if text.endswith((" sale price?", " sale price of the shirt?")) and (
        match := _DISCOUNT.fullmatch(question)
    ):
        percent = Fraction(match[2])
        return (Fraction(match[1]) * (1 - percent / 100), False) if 0 < percent < 100 else None
    return None


def _exact_cents(value):
    """True when a money value is a whole number of cents."""
    return (100 * value).denominator == 1


# The broader templates read by `_closed_role_expected`.
_ROLE_NUMBER = r"[0-9]{1,7}(?:\.[0-9]{1,4})?"
_ROLE_MONEY = r"[0-9]{1,7}(?:\.[0-9]{1,2})?"
_ROLE_CUE = re.compile(r"\bspeed\b|\brecipe |\$", re.IGNORECASE)
_ROLE_SPEED = _pattern(
    r"(?P<conditional>If )?a (?P<subject>car|train|bus|bicycle|truck|plane) "
    rf"(?:travels?|traveled|travelled|drives|drove|moves) (?:a distance of "
    rf")?(?P<distance>{_ROLE_NUMBER}) "
    rf"(?P<unit>miles|mi|kilometers|kilometres|km) in (?P<h>{_ROLE_NUMBER}) hours?"
    rf"(?: and (?P<m>{_ROLE_NUMBER}) minutes?)?(?P<stop>[.,]) what (?:is|was) "
    r"(?:its (?:average )?speed|the (?:average )?speed(?: of the (?P=subject))?"
    r"|the (?P=subject)[’']s (?:average )?speed),? in "
    r"(?P<out>miles per hour|kilometers per hour|kilometres per hour|mph|km/h)(?: "
    r"\((?P<ann>mph|km/h)\))?"
)
_ROLE_RECIPE = _pattern(
    rf"A recipe (?:calls for|requires|uses) (?P<quantity>{_ROLE_NUMBER})(?:/(?P<den>{_INT})"
    rf")? cups? "
    r"of (?P<item>flour|sugar|milk|water|butter|oats) "
    rf"to make (?P<base>{_INT}) (?P<food>cookies|cupcakes|muffins|pancakes|cakes)\. "
    rf"(?:(?:How much (?P=item) is|How many cups of (?P=item) are) needed to make "
    rf"(?P<count>{_INT}) (?P=food)"
    rf"|If you want to make (?P<alt>{_INT}) (?P=food), (?:how many cups of|how much) "
    rf"(?P=item) do you need)"
)
_ROLE_ITEM = r"(?P<item>shirt|jacket|coat|sweater|dress|book|bag)"
_ROLE_ITEM_SALE = _pattern(
    rf"If a {_ROLE_ITEM} costs \$(?P<cost>{_ROLE_MONEY}) and is on sale for "
    rf"(?P<pct>{_ROLE_NUMBER})% off, "
    r"what is the sale price(?: of the (?P=item))?"
)
_ROLE_STORE_SALE = _pattern(
    r"A store is having (?:a sale (?:where|in which) (?:all items|everything) (?:is|are) "
    rf"(?:discounted by |marked down by )?(?P<pct>{_ROLE_NUMBER})%(?: off)?|a "
    rf"(?P<other>{_ROLE_NUMBER})% off sale)\. "
    rf"If a {_ROLE_ITEM} (?:originally costs \$(?P<original>{_ROLE_MONEY})|costs "
    rf"\$(?P<cost>{_ROLE_MONEY}) "
    r"(?:before the sale|originally)), (?:how much (?:will|does) it cost during the sale|"
    r"what is (?:its|the) sale price)"
)


def _closed_role_expected(question, *, with_key=False):
    """Return the exact answer of a speed, recipe or discount question, or None.

    With `with_key=True` it also returns the parsed quantities, so that callers can compare two
    readings of the same question.
    """
    if len(question) > 400 or not _ROLE_CUE.search(question):
        return None
    question = " ".join(question.split())
    if match := _ROLE_SPEED.fullmatch(question):
        miles = match["unit"].lower() in ("mi", "miles")
        out_miles = match["out"].lower() in ("mph", "miles per hour")
        if (
            (match["stop"] == ",") != bool(match["conditional"])
            or miles != out_miles
            or match["ann"]
            and match["ann"].lower() != ("mph" if miles else "km/h")
        ):
            return None
        distance, hours, minutes = (
            Fraction(match["distance"]),
            Fraction(match["h"]),
            Fraction(match["m"] or 0),
        )
        elapsed = hours + minutes / 60
        if distance > 0 and elapsed > 0 and minutes < 60:
            expected = distance / elapsed
            if expected.denominator == 1:
                return (
                    (("speed", "mi" if miles else "km", "hour", distance, hours, minutes), expected)
                    if with_key
                    else expected
                )
    elif match := _ROLE_RECIPE.fullmatch(question):
        amount = Fraction(match["quantity"]) / int(match["den"] or 1)
        base, target = int(match["base"]), int(match["count"] or match["alt"])
        expected = amount * target / base
        if amount > 0 and expected.denominator == 1:
            return (("recipe", "cup", amount, base, target), expected) if with_key else expected
    elif (
        "$" in question
        and "%" in question
        and (match := _ROLE_ITEM_SALE.fullmatch(question) or _ROLE_STORE_SALE.fullmatch(question))
    ):
        slots = match.groupdict()
        price = Fraction(slots.get("original") or slots["cost"])
        percent = Fraction(slots["pct"] or slots.get("other"))
        expected = price * (1 - percent / 100)
        if price > 0 and 0 < percent < 100 and _exact_cents(expected):
            return (("discount", "USD", price, percent), expected) if with_key else expected
    return None
