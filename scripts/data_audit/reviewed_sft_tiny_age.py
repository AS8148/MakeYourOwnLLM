"""Derive the answer of TinyGSM age questions about named people, from the question alone.

The question states present, past or future ages, sums and relations ('A is twice as old as
B'); `independent_age` reads it with a small token grammar (`_Reader`), writes one linear
equation per sentence (`_Model`) and solves them exactly. `prompt_proof` marks the answer as
reached only when the independent regex reader `tinygsm_other_age.age_claim` gives the same
value; `prove_reject` then compares it with the solution's value through
`reviewed_sft_tiny_fusion.classify_reference`. Used by `reviewed_sft_tiny_semantics`; nothing
is executed.
"""

import re
from dataclasses import dataclass
from fractions import Fraction as F

from scripts.data_audit.tinygsm_other_age import age_claim as _second_age_reading

from .reviewed_sft_tiny_fusion import classify_reference as _classify_return


def _normalize_for_second_reading(q: str) -> str:
    """Collapse whitespace and drop a 'Student: ' prefix, as the second reader expects."""
    return " ".join(q.split()).removeprefix("Student: ")


# Vocabulary of the age grammar.
_WORD_NUMBERS = {
    w: i
    for i, w in enumerate(
        [
            "zero",
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "seven",
            "eight",
            "nine",
            "ten",
            "eleven",
            "twelve",
        ]
    )
}
_ROLES = frozenset(
    [
        "brother",
        "sister",
        "father",
        "mother",
        "son",
        "daughter",
        "grandfather",
        "grandmother",
        "grandson",
        "granddaughter",
        "nephew",
        "niece",
        "cousin",
        "friend",
    ]
)
_NOT_NAMES = _ROLES | frozenset(
    [
        "he",
        "she",
        "they",
        "it",
        "we",
        "you",
        "me",
        "him",
        "her",
        "them",
        "us",
        "his",
        "their",
        "our",
        "who",
        "the",
        "this",
        "that",
        "these",
        "those",
        "someone",
        "anyone",
        "everyone",
        "nobody",
        "one",
        "none",
        "now",
        "today",
        "currently",
    ]
)
_NOW = frozenset({"now", "today", "currently"})
# A token: a word (with an optional 's), a number or fraction, or any other character.
_TOKEN = re.compile(r"[A-Za-z]+(?:'s)?|[0-9]+(?:/[0-9]+)?|[,?.]|\S")
_NAME = re.compile(r"[A-Z][a-z]{1,19}")
# Code fences, special-token openers or control characters: such a question is not read.
_CONTROL = re.compile(r"```|<\||[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
# Openings of 'the sum of A and B's ages' and 'their total age' sentences.
_NAMED_SUM = ("combined age of", "sum of", "total of")
_GROUP_SUM = (
    "sum of their present ages",
    "sum of their current ages",
    "sum of their ages",
    "total of their ages",
    "total age",
    "their combined age",
    "their ages sum to",
    "their ages add up to",
)


class _Outside(ValueError):
    """No answer: the question leaves the grammar."""

    pass


class _Reader:
    """A cursor over the tokens of one sentence, with the grammar's small parsing steps."""

    __slots__ = ("at", "tokens")

    def __init__(self, tokens):
        self.tokens = tokens
        self.at = 0

    def peek(self):
        """The next token, lowercased ('' at the end)."""
        return self.tokens[self.at].lower() if self.at < len(self.tokens) else ""

    def take(self):
        """Return the next token and advance."""
        if self.at == len(self.tokens):
            raise _Outside
        token = self.tokens[self.at]
        self.at += 1
        return token

    def accept(self, *phrases):
        """Consume the first of the phrases that follows, and return it (None if none does)."""
        for phrase in phrases:
            words = phrase.split()
            end = self.at + len(words)
            if [t.lower() for t in self.tokens[self.at : end]] == words:
                self.at = end
                return phrase
        return None

    def expect(self, *phrases):
        """Like `accept`, but the sentence must continue with one of the phrases."""
        if not (choice := self.accept(*phrases)):
            raise _Outside
        return choice

    def end(self):
        """The sentence must end here."""
        if self.peek():
            raise _Outside

    def actor(self, *, possessive=False):
        """Read a person's name (optionally possessive 'Name's')."""
        name = self.take()
        if possessive:
            if not name.endswith("'s"):
                raise _Outside
            name = name[:-2]
        if not _NAME.fullmatch(name) or name.lower() in _NOT_NAMES:
            raise _Outside
        return name

    def count(self):
        """Read a small count in digits or words."""
        token = self.take().lower()
        if token in _WORD_NUMBERS:
            return _WORD_NUMBERS[token]
        if token.isascii() and token.isdecimal() and len(token) <= 3:
            return int(token)
        raise _Outside

    def year_unit(self):
        """Read 'year' or 'years'."""
        self.expect("year", "years")

    def elapsed(self):
        """Read 'in N years (from now)' or 'N years ago' as (tense, signed offset)."""
        if self.accept("in"):
            n = self.count()
            self.year_unit()
            self.accept("from now")
            return "future", n
        n = self.count()
        self.year_unit()
        self.expect("ago")
        return "past", -n

    def prefix(self):
        """Read a leading time phrase ('In 5 years,', 'Currently,'), or None."""
        if self.accept("currently ,"):
            return "present", 0
        token = self.peek()
        if token != "in" and token not in _WORD_NUMBERS and not token.isdecimal():
            return None
        result = self.elapsed()
        self.expect(",")
        return result

    def tense(self):
        """Read 'is', 'was' or 'will be' as a tense."""
        return {"is": "present", "was": "past", "will be": "future"}[
            self.expect("is", "was", "will be")
        ]

    def age_number(self):
        """Read an age and whether it was followed by 'years old'."""
        n = self.count()
        measured = bool(self.accept("year old", "years old"))
        return n, measured


@dataclass(frozen=True, slots=True)
class PromptAnswer:
    """Derived age; `reached` means the second reader agrees."""

    expected: F
    reached: bool


def _when(tense, clock=None, present_word=False):
    """Time offset of a statement, checking that its tense matches its time phrase."""
    if clock is None:
        clock = ("present", 0)
    if tense != clock[0] or (present_word and tense != "present"):
        raise _Outside
    return clock[1]


def _ask(tokens):
    """Read the final question into (person, time offset of the asked age)."""
    p = _Reader(tokens)
    prefix = p.prefix()
    present_word = False
    if p.accept("how old"):
        if p.accept("will"):
            tense, person = "future", p.actor()
            p.expect("be")
        else:
            tense, person = p.tense(), p.actor()
    else:
        p.expect("what")
        tense = "future" if p.accept("would be") else p.tense()
        person = p.actor(possessive=True)
        present_word = bool(p.accept("current", "present"))
        p.expect("age")
    if p.accept(*_NOW):
        present_word = True
        suffix = ("present", 0)
    elif p.peek() != "?":
        suffix = p.elapsed()
    else:
        suffix = None
    if prefix and suffix:
        raise _Outside
    p.expect("?")
    p.end()
    return person, _when(tense, prefix or suffix, present_word)


class _Model:
    """Linear equations over the present ages of the named people."""

    __slots__ = ("actors", "group", "rows", "times", "unanchored")

    def __init__(self):
        self.actors = set()
        self.rows = []
        self.times = []
        self.unanchored = set()
        self.group = None

    def equation(self, *terms, total):
        # Age at t is the present-age variable plus t, in the same year units.
        """Add sum(weight * age(actor, at offset)) = total as an equation on present ages."""
        coefficients = {}
        for actor, offset, weight in terms:
            if actor in coefficients:
                raise _Outside
            coefficients[actor] = weight
            total -= weight * offset
            self.times.append((actor, offset))
        self.actors.update(coefficients)
        self.rows.append((coefficients, total))

    def statement(self, tokens):
        """Read one sentence (an age, a sum, a difference or a ratio) into equations."""
        p = _Reader(tokens)
        prefix = p.prefix()
        article = p.accept("the")
        if named_sum := p.accept(*_NAMED_SUM):
            a = p.actor()
            p.expect("and")
            b = p.actor(possessive=p.at < len(tokens) and tokens[p.at].endswith("'s"))
            if not p.accept("age", "ages") and named_sum != "combined age of":
                raise _Outside
            t = _when(p.tense(), prefix)
            total, _ = p.age_number()
            p.end()
            self.equation((a, t, 1), (b, t, 1), total=total)
            return
        if group_sum := p.accept(*_GROUP_SUM):
            if len(self.actors) != 2:
                raise _Outside
            if p.peek() in ("is", "was", "will"):
                t = _when(p.tense(), prefix, "present" in group_sum or "current" in group_sum)
            elif group_sum.startswith("their ages ") and prefix is None:
                t = 0
            else:
                raise _Outside
            total, _ = p.age_number()
            p.end()
            a, b = self.group = tuple(sorted(self.actors))
            self.equation((a, t, 1), (b, t, 1), total=total)
            return
        if article:
            raise _Outside
        actor = p.actor()
        if p.accept("and"):
            b = p.actor()
            if prefix or self.actors or actor == b:
                raise _Outside
            p.expect(
                "are siblings",
                "are friends",
                "are best friends",
                "are brothers",
                "are sisters",
                "are cousins",
            )
            p.end()
            self.actors.update((actor, b))
            return
        turned = bool(p.accept("turned"))
        tense = "past" if turned else p.tense()
        explicitly_now = bool(p.accept(*_NOW))
        start = p.at
        # A number may start an absolute age, an age difference, or a ratio.
        factor = None
        delta = 0
        if factor_word := p.accept("twice", "thrice", "half"):
            factor = {"twice": 2, "thrice": 3, "half": F(1, 2)}[factor_word]
        elif re.fullmatch(r"[1-9]/[1-9]", p.peek()):
            factor = F(p.take())
        else:
            n = p.count()
            if p.accept("times"):
                factor = n
            elif p.accept("year older than", "years older than"):
                if not n:
                    raise _Outside
                factor, delta = 1, n
            elif p.accept("year younger than", "years younger than"):
                if not n:
                    raise _Outside
                factor, delta = 1, -n
        if factor is None:
            p.at = start
            age, measured = p.age_number()
            explicitly_now |= bool(p.accept(*_NOW))
            if p.peek():
                if prefix is not None:
                    raise _Outside
                prefix = p.elapsed()
            p.end()
            t = _when(tense, prefix, explicitly_now)
            if not measured and not turned:
                self.unanchored.add(actor)
            self.equation((actor, t, 1), total=age)
            return
        if not factor or turned:
            raise _Outside
        t = _when(tense, prefix, explicitly_now)
        other_now = False
        if delta == 0:
            other_now = bool(p.accept("the age that", "age that"))
            if not other_now:
                p.expect("as old as", "the age of", "age of")
        if p.accept("his", "her") and p.take().lower() not in _ROLES:
            raise _Outside
        other = p.actor()
        if other_now:
            p.expect("is")
            p.expect(*_NOW)
        self.equation((actor, t, 1), (other, 0 if other_now else t, -factor), total=delta)
        comma = p.accept(",")
        if p.accept("who is"):
            if t != 0 or (delta and not comma):
                raise _Outside
            age, _ = p.age_number()
            self.equation((other, 0, 1), total=age)
        elif comma:
            raise _Outside
        p.end()

    def solve(self, person, offset):
        """Solve the equations exactly; return the asked age, or None if not unique or negative."""
        if person not in self.actors or len(self.actors) > 5:
            return None
        if self.group and set(self.group) != self.actors:
            return None
        if self.unanchored:
            age_linked = {actor for row, _ in self.rows if len(row) > 1 for actor in row}
            if not self.unanchored <= age_linked:
                return None  # an unrelated bare copula is not a bound age
        # Isolate one unknown per independent equation. Substitute stored affine
        # expressions into subsequent constraints; reverse-substitute at full rank.
        pivots = {}
        for coefficients, rhs in self.rows:
            row = dict(coefficients)
            for pivot, (known, constant) in pivots.items():
                if scale := row.pop(pivot, 0):
                    rhs -= scale * constant
                    for name, weight in known.items():
                        row[name] = row.get(name, 0) - scale * weight
            row = {k: v for k, v in row.items() if v}
            if not row:
                if rhs:
                    return None
                continue
            pivot = min(row)
            divisor = F(row.pop(pivot))
            pivots[pivot] = ({k: v / divisor for k, v in row.items()}, F(rhs) / divisor)
        if len(pivots) != len(self.actors):
            return None
        ages = {}
        for pivot, (row, rhs) in reversed(pivots.items()):
            ages[pivot] = rhs - sum(weight * ages[name] for name, weight in row.items())
        if any(age < 0 for age in ages.values()) or any(ages[n] + t < 0 for n, t in self.times):
            return None
        value = ages[person] + offset
        return value if value >= 0 else None


def independent_age(question):
    """Derive the asked age as an exact fraction from the question alone, or None."""
    if not 0 < len(question) <= 720 or not question.isascii() or _CONTROL.search(question):
        return None
    normalized = " ".join(question.split()).removeprefix("Student: ")
    if (
        not normalized.endswith("?")
        or normalized.count("?") != 1
        or re.search(r"(?<=[A-Za-z])(?=[0-9])|(?<=[0-9])(?=[A-Za-z])", normalized)
    ):
        return None
    parts = normalized.split(". ")
    if not 2 <= len(parts) <= 7:
        return None
    ask = parts.pop()
    if "how old" not in ask.lower() and not ask.lower().endswith("age?"):
        return None
    if ask.lower().startswith("if "):
        body, sep, ask = ask[3:].rpartition(", ")
        if not sep:
            return None
        parts.append(body)
    try:
        person, offset = _ask(_TOKEN.findall(ask))
        model = _Model()
        for part in parts:
            model.statement(_TOKEN.findall(part))
        return model.solve(person, offset)
    except _Outside:
        return None


def prompt_proof(question):
    """Return the derived age, marked reached when the second reader agrees, or None."""
    target = independent_age(question)
    if target is None:
        return None
    claim = _second_age_reading(_normalize_for_second_reading(question))
    return PromptAnswer(
        target, target.denominator == 1 and claim == ("other_named_age", target, "years", False)
    )


def prove_reject(question, source):
    """True when the solution certainly contradicts the derived age."""
    proof = prompt_proof(question)
    return proof is not None and _classify_return(proof, source) == "proved_reject"
