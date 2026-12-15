"""Closed recipe grammars for batch rates and indivisible quantities."""

import re
from fractions import Fraction

_N = r"[1-9][0-9]{0,5}"
_NAME = r"[A-Z][a-z]{1,20}"
_GOOD = r"cookies|cupcakes|muffins|cakes|rolls"
_ING = r"flour|sugar|butter|oats"
_UNIT = r"cups?|tablespoons?|teaspoons?|ounces?|pounds?|grams?"


def _p(body):
    return re.compile(body + r"\?", re.IGNORECASE | re.ASCII)


_DOZEN = _p(
    rf"(?:(?:Mrs\.|Mr\.|Ms\.) )?(?P<name>{_NAME}) (?:was baking|baked) (?P<good>{_GOOD}) for (?:her|his) "
    rf"(?:son's friends|daughter's friends|friends|family)\. (?:She|He) needed to make (?P<n>{_N}) dozen (?P=good) "
    rf"and used (?P<amt>{_N}) (?P<unit>{_UNIT}) of (?P<item>{_ING})(?: and {_N} (?:{_UNIT}) of (?:baking powder|baking soda|salt))? "
    rf"for each dozen (?P=good)\. How many (?P<out>{_UNIT}) of (?P=item) does (?:(?:Mrs\.|Mr\.|Ms\.) )?(?P=name) need in total"
)
_SHARE = _p(
    rf"(?P<a>{_NAME}) (?:baked|made) (?P<na>{_N}) (?P<good>{_GOOD}), and (?P<b>{_NAME}) has (?P<times>twice|three times|four times) "
    rf"as many (?P=good) as (?P=a)\. They want to share their (?P=good) with some friends\. (?P=a) gives away (?P<da>{_N}) "
    rf"(?P=good) to each friend, and (?P=b) gives away (?P<db>{_N}) (?P=good) to each friend\. After sharing, (?P=a) has (?P<la>{_N}) "
    rf"(?P=good) left and (?P=b) has (?P<lb>{_N}) (?P=good) left\. How many friends did they share with"
)
_RATIO_COUNT = _p(
    rf"(?P<a>{_NAME}) (?:baked|made) (?P<n>{_N}) (?P<good>{_GOOD})\. (?P<b>{_NAME}) (?:baked|made) (?P<diff>{_N}) more "
    rf"(?P=good) than (?P=a) and (?P<times>twice|three times|four times|five times) as many as (?P<c>{_NAME})\. They used "
    rf"their (?P=good) to make (?P<product>sandwich cookies|sandwich cakes)\. One (?P<one>sandwich cookie|sandwich cake) used "
    rf"(?P<per>{_N}) (?P=good) and they sold each (?P=one) at \$(?P<price>{_N})\. How much money were they able to make from the (?P=good) they baked"
)
_CHAIN = _p(
    rf"(?P<name>{_NAME}) is making (?:pasta|lunch|dinner)\. (?P<pro>He|She) needs (?P<a>{_N}) cups? of "
    rf"(?P<intermediate>pasta sauce|tomato sauce|sauce|broth) for every (?P<b>{_N}) cups? of (?P<target>pasta|rice|noodles)\. "
    rf"It takes (?P<c>{_N}) (?P<source>tomatoes|peppers|carrots) to make one cup of (?P=intermediate)\. "
    rf"If (?P=name) uses (?P<d>{_N}) (?P=source), how many cups of (?P=target) should (?P=pro) use"
)
_TIMES = {"twice": 2, "three times": 3, "four times": 4, "five times": 5}


def batch_claim(question):
    q = " ".join(question.split()).removeprefix("Student: ")
    if m := _DOZEN.fullmatch(q):
        if m["unit"].lower().rstrip("s") == m["out"].lower().rstrip("s"):
            # Do not use a yield measured in individual goods as though it were dozens.
            return "per_dozen", Fraction(int(m["n"]) * int(m["amt"]))
    elif m := _SHARE.fullmatch(q):
        if m["a"].lower() != m["b"].lower():
            a, la, lb, da, db = map(int, m.group("na", "la", "lb", "da", "db"))
            first = Fraction(a - la, da)
            second = Fraction(a * _TIMES[m["times"].lower()] - lb, db)
            if min(first, second) < 0:
                return None
            if first.denominator != 1 or second.denominator != 1:
                return "nonintegral_recipient_count", None
            # Distinct recipient sets could overlap. Their union cannot be
            # smaller than the larger group; its exact size is not proved.
            return "recipient_lower_bound", max(first, second)
    elif m := _RATIO_COUNT.fullmatch(q):
        if len({m[k].lower() for k in ('a','b','c')}) == 3 and m['product'].lower() == m['one'].lower()+'s':
            whole = int(m['n']) + int(m['diff'])
            if whole % _TIMES[m['times'].lower()]:
                return "nonintegral_prior_whole_count", None
    elif m := _CHAIN.fullmatch(q):
        a, b, c, d = map(int, m.group('a','b','c','d'))
        return "explicit_batch_chain", Fraction(d*b, c*a)
    return None
