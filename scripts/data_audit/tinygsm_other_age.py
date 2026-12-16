"""A regex reader of TinyGSM age questions, independent of the grammar in `reviewed_sft_tiny_age`.

`age_claim` matches each sentence against fixed patterns (absolute ages, 'N years older than',
'twice as old as', sums of ages), writes linear equations on present ages, solves them exactly
and returns the asked age, sum, average or years-until. Wording with an ambiguous multiplier is
not parsed. `reviewed_sft_tiny_age` uses it as the second reader that must agree.
"""

import re
from fractions import Fraction as F

# Spelled-out numbers up to twelve.
_WORDS = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
}
# Pieces of the sentence patterns: a number, a person, a time phrase, a family role.
_N = rf"(?:[0-9]{{1,3}}|{'|'.join(_WORDS)})"
_P = r"[a-z]{2,20}"
_OFFSET = rf"(?:(?:in (?P<plus>{_N}) years?(?: from now)?|(?P<minus>{_N}) years? ago), )?"
_TIME = (
    rf"(?:in (?P<plus>{_N}) years?(?: from now)?|(?P<minus>{_N}) years? ago|now|today|currently)"
)
_ROLE = (
    r"brother|sister|father|mother|son|daughter|grandfather|grandmother|grandson|granddaughter|"
    r"nephew|niece|cousin|friend"
)
_PRESENT = rf"(?P<who>{_P}) (?:is|was|will be) (?:(?:currently|now) )?"
_FACTOR = rf"(?:(?P<n>{_N}) times|(?P<multiple>twice|thrice)|(?P<frac>[1-9]/[1-9]))"
# Sentence patterns: an age, a difference, a ratio, a sum, and the final question.
_ABSOLUTE = re.compile(
    rf"{_OFFSET}(?:currently, )?{_PRESENT}(?P<age>{_N})(?: years? old)?(?: (?:now|today))?"
)
_OFFSET_AGE = re.compile(
    rf"(?P<who>{_P}) (?:turned|was) (?P<age>{_N})(?: years? old)? (?P<minus>{_N}) years? ago"
)
_ADD = re.compile(
    rf"{_OFFSET}{_PRESENT}(?P<n>{_N}) years? (?P<direction>older|younger) than (?:(?:his|"
    rf"her) (?:{_ROLE}) )?(?P<other>{_P})(?:, who is (?P<age>{_N})(?: years? old)?)?"
)
_MUL = re.compile(
    rf"{_OFFSET}{_PRESENT}(?:{_FACTOR} (?:as old as|(?:the )?age of)|(?P<half>half) (?:as "
    rf"old as|(?:the )?age of)) (?:(?:his|her) (?:{_ROLE}) )?(?P<other>{_P})(?:,? who is "
    rf"(?P<age>{_N})(?: years? old)?)?"
)
_MUL_NOW = re.compile(
    rf"{_OFFSET}{_PRESENT}{_FACTOR} (?:as old as|(?:the )?age that) (?P<other>{_P}) is "
    rf"(?:currently|now|today)"
)
_AT = re.compile(rf"at (?P<age>{_N}), (?P<rest>{_P} is .+)")
_NAMED_SUM = re.compile(
    rf"{_OFFSET}(?:the )?(?:sum of |total of |combined age of )(?P<a>{_P}) and "
    rf"(?P<b>{_P})(?:\'s ages?| ages?)? (?:is|was|will be) (?P<total>{_N})(?: years? old)?"
)
_PRONOUN_SUM = re.compile(
    rf"{_OFFSET}(?:the )?(?:sum of their (?:present |current )?ages|total (?:age|of their "
    rf"ages)|their combined age|their ages (?:sum to|add up to))(?: (?:is|was|will be))? "
    rf"(?P<total>{_N})(?: years? old)?"
)
_CONTEXT = re.compile(
    rf"(?P<a>{_P}) and (?P<b>{_P}) are (?:siblings|friends|best friends|brothers|sisters|cousins)"
)
_PERSON_AGE = re.compile(rf"how old (?:(?:is|was) (?P<a>{_P})|will (?P<b>{_P}) be)(?: {_TIME})?\?")
_POSSESSIVE = re.compile(
    rf"{_OFFSET}what (?:is|was|will be|would be) (?P<who>{_P})\'s (?:present |current )?age\?"
)
_ASK_SUM = re.compile(
    rf"{_OFFSET}what (?:is|will be|would be|was) (?:the (?:sum|total) of their (?:present |"
    rf"current )?ages|their (?:combined|(?P<mean>average)) age)(?: "
    rf"{_TIME.replace('?P<plus>', '?P<after>').replace('?P<minus>', '?P<before>')})?\?"
)
_UNTIL_SUM = re.compile(
    rf"in how many years will (?:their combined age|the sum of their ages) be "
    rf"(?P<total>{_N})(?: years? old)?\?"
)
# The verb's tense must match the time phrase of the sentence.
_VERB = re.compile(r"\b(is|was|will be)\b")
_CURRENT = re.compile(r"\b(?:current|present|today|currently)\b|(?<!from )\bnow\b")
# Words that the person pattern can match but that are not names.
_RESERVED = {
    "he",
    "she",
    "his",
    "her",
    "him",
    "they",
    "who",
    "the",
    "now",
    "currently",
    "father",
    "mother",
    "son",
    "daughter",
    "brother",
    "sister",
    "friend",
    "cousin",
    "it",
}


def _n(text):
    """Parse a count written in digits or words as a Fraction."""
    return F(_WORDS.get(text, text))


def _offset(m):
    """Signed time offset of a match: +N for 'in N years', -N for 'N years ago', else 0."""
    slots = m.groupdict()
    return (
        _n(slots["plus"])
        if slots.get("plus")
        else -_n(slots["minus"])
        if slots.get("minus")
        else F(0)
    )


def _solve(names, equations):
    """Solve the equations by Gauss-Jordan elimination; None unless the solution is unique."""
    rows = [[members.get(person, 0) for person in names] + [rhs] for members, rhs in equations]
    for j in range(len(names)):
        pivot = next((i for i in range(j, len(rows)) if rows[i][j]), None)
        if pivot is None:
            return None
        rows[j], rows[pivot] = rows[pivot], rows[j]
        scale = rows[j][j]
        rows[j] = [F(value) / scale for value in rows[j]]
        for i, row in enumerate(rows):
            if i != j and (scale := row[j]):
                rows[i] = [value - scale * eliminated for value, eliminated in zip(row, rows[j])]
    if any(row[-1] for row in rows[len(names) :]):
        return None
    return {person: rows[j][-1] for j, person in enumerate(names)}


def _sentence(text, names, equations, timeline, pronoun_sums):
    """Read one sentence into equations; False when it matches no pattern or is inconsistent."""
    if context := _CONTEXT.fullmatch(text):
        if names:
            return False
        names.update((context["a"], context["b"]))
        return context["a"] != context["b"]
    at = _AT.fullmatch(text)
    if at:
        text = at["rest"]

    def add(who, when, value):
        """Record that `who` has age `value` at time offset `when`."""
        names.add(who)
        equations.append(({who: 1}, value - when))
        timeline.append((who, when))

    distinct = _MUL_NOW.fullmatch(text)
    if match := (_ADD.fullmatch(text) or _MUL.fullmatch(text) or distinct):
        d = match.groupdict()
        who, other = d["who"], d["other"]
        when = _offset(match)
        tense = _VERB.search(text)[0]
        if (
            who == other
            or (when and tense != ("will be" if when > 0 else "was"))
            or not when
            and tense != "is"
            or d.get("age")
            and when
            or when
            and not distinct
            and _CURRENT.search(text)
        ):
            return False
        if d.get("direction"):
            factor, difference = F(1), _n(d["n"]) * (1 if d["direction"] == "older" else -1)
        else:
            raw = d.get("n") or d.get("frac")
            factor = (
                _n(raw)
                if raw
                else F(2 if d.get("multiple") == "twice" else 3 if d.get("multiple") else F(1, 2))
            )
            difference = F(0)
        if not factor:
            return False
        names.update((who, other))
        other_time = F(0) if distinct else when
        equations.append(({who: 1, other: -factor}, difference - when + factor * other_time))
        timeline.extend(((who, when), (other, other_time)))
        if d.get("age"):
            add(other, F(0), _n(d["age"]))
        if at:
            add(who, F(0), _n(at["age"]))
        return True
    if at:
        return False
    if match := (_ABSOLUTE.fullmatch(text) or _OFFSET_AGE.fullmatch(text)):
        when = _offset(match)
        tense = _VERB.search(text)
        if (
            tense
            and tense[0] != ("will be" if when > 0 else "was" if when < 0 else "is")
            or when
            and _CURRENT.search(text)
        ):
            return False
        add(match["who"], when, _n(match["age"]))
        return True
    if match := (_NAMED_SUM.fullmatch(text) or _PRONOUN_SUM.fullmatch(text)):
        when = _offset(match)
        tense = _VERB.search(text)
        if (
            tense
            and tense[0] != ("will be" if when > 0 else "was" if when < 0 else "is")
            or when
            and _CURRENT.search(text)
        ):
            return False
        sum_age = _n(match["total"])
        if "a" in match.groupdict():
            a, b = match["a"], match["b"]
            if a == b:
                return False
            names.update((a, b))
            equations.append(({a: 1, b: 1}, sum_age - 2 * when))
            timeline.extend(((a, when), (b, when)))
        else:
            pronoun_sums.append((tuple(names), when, sum_age))
        return True
    return False


def age_claim(question):
    """Return (family, value, 'years', False) for a fully determined age question, else None."""
    low = question.lower()
    if not any(cue in low for cue in ("age", "years old", "how old")):
        return None
    sentences = low.split(". ")
    if not 2 <= len(sentences) <= 7:
        return None
    names, equations, timeline, sums = set(), [], [], []
    last = sentences[-1]
    if last.startswith("if ") and ", " in last:
        condition, last = last[3:].split(", ", 1)
        sentences.insert(-1, condition)
    for text in sentences[:-1]:
        # Split a named age conjunction, never conjunctions within an age sum.
        if not _sentence(text, names, equations, timeline, sums):
            pair = text.split(" and ")
            if len(pair) != 2 or not all(_ABSOLUTE.fullmatch(p) for p in pair):
                return None
            for clause in pair:
                if not _sentence(clause, names, equations, timeline, sums):
                    return None
    if not names or len(names) > 5 or names & _RESERVED:
        return None
    for participants, offset, total in sums:
        if len(participants) != 2 or set(participants) != names:
            return None
        equations.append(({name: 1 for name in participants}, total - 2 * offset))
        timeline.extend((name, offset) for name in participants)
    ages = _solve(sorted(names), equations)
    if (
        ages is None
        or any(not 0 <= v <= 150 for v in ages.values())
        or any(ages[p] + t < 0 for p, t in timeline)
    ):
        return None
    if match := (_PERSON_AGE.fullmatch(last) or _POSSESSIVE.fullmatch(last)):
        d = match.groupdict()
        person = d.get("who") or d.get("a") or d.get("b")
        if person not in ages:
            return None
        when = _offset(match)
        tense = _VERB.search(last)
        if (
            tense
            and ((tense[0] == "was") != (when < 0) or tense[0] == "is" and when > 0)
            or (d.get("b") or re.search(r"\b(?:will|would) be\b", last))
            and when <= 0
            or when
            and _CURRENT.search(last)
        ):
            return None
        value, family = ages[person] + when, "other_named_age"
    elif len(ages) == 2 and (match := _ASK_SUM.fullmatch(last)):
        d = match.groupdict()
        if (d["plus"] or d["minus"]) and (d["after"] or d["before"]):
            return None
        when = _offset(match) + (
            _n(d["after"]) if d["after"] else -_n(d["before"]) if d["before"] else F(0)
        )
        tense = _VERB.search(last)
        if (
            tense
            and (tense[0] == "was") != (when < 0)
            or re.search(r"\b(?:will|would) be\b", last)
            and when <= 0
        ):
            return None
        if any(v + when < 0 for v in ages.values()) or when and _CURRENT.search(last):
            return None
        value = (sum(ages.values()) + 2 * when) / (2 if d["mean"] else 1)
        family = "other_age_average" if d["mean"] else "other_age_sum"
    elif len(ages) == 2 and (match := _UNTIL_SUM.fullmatch(last)):
        value, family = (_n(match["total"]) - sum(ages.values())) / 2, "other_age_years_until"
    else:
        return None
    return (family, value, "years", False) if value >= 0 else None
