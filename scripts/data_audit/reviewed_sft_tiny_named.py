"""Derive the answer of 'how many X do A and B have in total' TinyGSM questions.

The question states counts of named people, some as offsets from others ('A has 3 more pens
than B'), and asks for the total of a group. `_named_count_total` sets up the linear equations
and solves them exactly; `adoption_prompt_proof` returns the answer only when the independent
parser `tinygsm_quantity_proofs.quantity_claim` agrees. Used by `reviewed_sft_tiny_semantics`
and by `qwen_tinygsm_check`. The answer is derived from the question only, never from the
solution.
"""

import re
from dataclasses import dataclass
from fractions import Fraction as F

from scripts.data_audit.tinygsm_ordered_events import _COUNT_NOUNS as PLURAL
from scripts.data_audit.tinygsm_ordered_events import _WORDS as COUNT_WORDS
from scripts.data_audit.tinygsm_quantity_proofs import quantity_claim

# A capitalized name, and words that look like one but are not.
_NAME = r"(?-i:[A-Z][a-z]{1,20})"
_NOT_NAME = frozenset(
    [
        "all",
        "and",
        "another",
        "any",
        "anybody",
        "anyone",
        "anything",
        "both",
        "each",
        "either",
        "everybody",
        "everyone",
        "everything",
        "he",
        "her",
        "him",
        "his",
        "i",
        "if",
        "it",
        "its",
        "neither",
        "no",
        "nobody",
        "none",
        "noone",
        "nothing",
        "one",
        "or",
        "other",
        "others",
        "our",
        "ours",
        "several",
        "she",
        "some",
        "somebody",
        "someone",
        "something",
        "student",
        "that",
        "the",
        "their",
        "theirs",
        "them",
        "there",
        "these",
        "they",
        "this",
        "those",
        "us",
        "we",
        "whatever",
        "whichever",
        "who",
        "whoever",
        "whom",
        "whomever",
        "whose",
        "you",
        "your",
        "yours",
    ]
)
# Verbs of the question: base form -> (auxiliary of the ask, form in the facts).
_ACTIONS = {"have": ("do", "has"), "own": ("do", "owns"), "collect": ("did", "collected")}
# Pieces of the question pattern.
_JOINT = r"altogether|combined|in total|in all|together"
_NUM = r"(?:0|[1-9][0-9]{0,5}|[1-9][0-9]{0,2}(?:,[0-9]{3}){1,2})"
_COUNT = rf"(?:{_NUM}|{'|'.join(COUNT_WORDS)})"
# Characters a question may contain, and the catalog prefix removed before parsing.
_ALLOWED = re.compile(r"[A-Za-z0-9.,;?/ \-\t\r\n]+")
_CATALOG_PREFIX = re.compile(r"\A[ \t\r\n]*Student:[ \t\r\n]+")
# '<facts>. How many [total] <things> do <group> have [together]?'
_ASK = re.compile(
    rf"(.+?)[.,;] how many (total )?([a-z ]+?) (do|did) (.+?) (have|own|collect)(?: ({_JOINT}))?\?",
    re.IGNORECASE | re.ASCII,
)


@dataclass(frozen=True, slots=True)
class NamedCountTotal:
    """Derived total with its unit, the number of people and the size of the asked group."""

    expected: F
    unit: str
    actor_count: int
    group_count: int


def _count(text):
    """Parse a count written in digits or in words."""
    return COUNT_WORDS[text] if text in COUNT_WORDS else int(text.replace(",", ""))


def _name(text):
    """Return a lowercase person name, or raise ValueError for pronouns and other words."""
    if not re.fullmatch(_NAME, text) or text.lower() in _NOT_NAME:
        raise ValueError
    return text.lower()


def _group(text, candidates):
    """Return the names of the asked group ('they', 'A and B', 'A, B and C')."""
    spoken = text.lower()
    if spoken in ("they", "they both", "they all"):
        if len(candidates) < 2 or spoken != "they all" and len(candidates) != 2:
            raise ValueError
        return tuple(sorted(candidates))
    head, sep, last = text.rpartition(" and ")
    if not sep:
        # Capitalization of the connective does not change name spelling.
        head, sep, last = (
            re.split(r"(?i)( and )", text, maxsplit=1)
            if re.search(r"(?i) and ", text)
            else ("", "", "")
        )
    if not sep:
        raise ValueError
    names = tuple(_name(word) for word in (*head.removesuffix(",").split(", "), last))
    if not 2 <= len(names) <= 4 or len(set(names)) != len(names):
        raise ValueError
    return names


def _measure(text, plural):
    """Parse 'N things' with a noun in the right number; return N."""
    value, sep, noun = text.lower().partition(" ")
    if not sep or not re.fullmatch(_COUNT, value):
        raise ValueError
    n = _count(value)
    if noun != (PLURAL[plural] if n == 1 else plural):
        raise ValueError
    return n


def _offset(text, plural):
    """Parse 'N more things than Name' into (name, N), or None."""
    match = re.fullmatch(
        rf"({_COUNT}) more ([a-z ]+?) than ({_NAME})", text, re.IGNORECASE | re.ASCII
    )
    if match is None:
        return None
    n = _count(match[1].lower())
    if n <= 0 or match[2].lower() != (PLURAL[plural] if n == 1 else plural):
        raise ValueError
    return _name(match[3]), n


def _solution(roles, equations):
    """Solve the linear equations by Gauss-Jordan elimination; None unless one integer solution."""
    names = tuple(sorted(roles))
    rows = [[F(coeff.get(name, 0)) for name in names] + [F(rhs)] for coeff, rhs in equations]
    for j in range(len(names)):
        pivot = next((k for k in range(j, len(rows)) if rows[k][j]), None)
        if pivot is None:
            return None
        rows[j], rows[pivot] = rows[pivot], rows[j]
        divisor = rows[j][j]
        rows[j] = [v / divisor for v in rows[j]]
        for k, row in enumerate(rows):
            if k != j and (factor := row[j]):
                rows[k] = [v - factor * base for v, base in zip(row, rows[j])]
    if any(row[-1] for row in rows[len(names) :]):
        return None
    values = {name: row[-1] for name, row in zip(names, rows)}
    return values if all(v >= 0 and v.denominator == 1 for v in values.values()) else None


def adoption_prompt_proof(question):
    """Return the derived total when a second, independent parser agrees, else None."""
    proof = _parse(question)
    if proof is None:
        return None
    second_reading = quantity_claim(question, events=True)
    if (
        second_reading
        and second_reading.family == "named_count_total"
        and second_reading.discrete
        and not second_reading.alternate_values
        and (second_reading.expected, second_reading.unit) == (proof.expected, proof.unit)
    ):
        return proof
    return None


def _parse(question):
    """Normalize the question and derive its total, or None."""
    if not 0 < len(question) <= 720:
        return None
    question = _CATALOG_PREFIX.sub("", question, count=1)
    if _ALLOWED.fullmatch(question) is None:
        return None
    try:
        return _named_count_total(" ".join(question.split()))
    except (KeyError, ValueError, ZeroDivisionError):
        return None


def _named_count_total(question):
    """Derive the asked total from the clauses of the question, or None."""
    match = _ASK.fullmatch(question)
    if match is None:
        return None
    facts, total, noun, aux, group, action, joint = match.groups()
    plural = noun.lower()
    if not (total or joint) or plural not in PLURAL:
        return None
    expected_aux, singular_verb = _ACTIONS[action.lower()]
    if aux.lower() != expected_aux:
        return None
    clauses = re.split(
        rf"[.;] |,? and (?={_NAME} {singular_verb} )", facts, flags=re.IGNORECASE | re.ASCII
    )
    if not 2 <= len(clauses) <= 6:
        return None
    roles, equations = set(), []
    anchored = False
    links = 0

    def relation(subject, other, delta):
        """Record the equation subject - other = delta."""
        nonlocal links
        if subject == other:
            raise ValueError
        roles.add(other)
        equations.append(({subject: 1, other: -1}, delta))
        links += 1

    for clause in clauses:
        if clause.lower().startswith("if "):
            clause = clause[3:]
        if m := re.fullmatch(rf"({_NAME}) {singular_verb} (.+)", clause, re.IGNORECASE | re.ASCII):
            who, detail = _name(m[1]), m[2]
            roles.add(who)
            if offset := _offset(detail, plural):
                relation(who, *offset)
            else:
                equations.append(({who: 1}, _measure(detail, plural)))
                anchored = True
        else:
            return None
    if not anchored or not links or not 2 <= len(roles) <= 5:
        return None
    asked = _group(group, roles)
    if set(asked) != roles:
        return None
    values = _solution(roles, equations)
    if values is None:
        return None
    return NamedCountTotal(
        sum(values[name] for name in asked), PLURAL[plural], len(roles), len(asked)
    )
