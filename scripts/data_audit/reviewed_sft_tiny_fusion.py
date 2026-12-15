"""Abstaining TinyGSM semantic veto for three closed, reviewer-approved contracts.

The caller uses the stock entry gate and passes the unchanged publisher
question and extracted reference. The independent AST readers are local to
this package; no publisher program is executed.
"""
import math
import re
from dataclasses import dataclass
from fractions import Fraction as F

from scripts.data_audit.tinygsm_quantity_proofs import (
    _rounding_compatible,
    quantity_claim,
)
from scripts.data_audit.tinygsm_recipe_closure import recipe_closure_claim
from scripts.data_audit.tinygsm_static_other import (
    NumericReturn,
    extended_numeric_return,
)
from scripts.data_audit.tinygsm_verified import _closed_role_expected, _oracle
from scripts.data_v1_filters import _tiny_entry
from tasks.eval_suite import extract_program

from .reviewed_sft_machine import Fault, Outside
from .reviewed_sft_tiny_numeric import numeric_status, tiny
from .reviewed_sft_tiny_returns import normal_return

MAX_QUESTION = 720
MAX_SOURCE = 4096
# Same finite Python float acceptance used by stock TinyGSM RL. Also abstain
# when compatible in the reverse orientation (observed return as gold).
STOCK_TOLERANCE = 1e-6
_QUESTION_CONTROL = re.compile(r'```|<\||[\x00-\x08\x0b\x0c\x0e-\x1f]')
_COUNT = r'(?:0|[1-9][0-9]{0,5}|[1-9][0-9]{0,2}(?:,[0-9]{3}){1,2})'
_NAME = r'(?-i:[A-Z][a-z]{1,20})'
_NOT_NAME = frozenset({'he','she','they','it','we','you','this','that','his','her','their','someone',
                       'anyone','everyone','nobody','everybody','one','none','who','person','reader','student'})
_INGREDIENT = r'flour|sugar|milk|water|butter|oats'
_YIELD = r'cookies|cupcakes|muffins|pancakes|cakes|brownies'
_MEASURE = r'cups?|grams?|kilograms?|teaspoons?|tablespoons?'
_FLAGS = re.IGNORECASE | re.ASCII
_READING = re.compile(
    rf'A book has (?P<pages>{_COUNT}) pages\. (?:if )?(?P<reader>{_NAME}) reads (?P<daily>{_COUNT}) pages per day[,\.] '
    r'how many days (?:will|would|does) it take (?P<asked>him|her|them|(?P=reader)) to '
    r'(?:finish(?: reading)?|read) (?:the (?:whole |entire )?)?book\?', _FLAGS,
)
_RATIO = re.compile(
    rf'The ratio of (?P<first>boys|girls) to (?P<second>boys|girls) in a (?P<place>class|classroom|school) is '
    rf'(?P<x>{_COUNT}) *: *(?P<y>{_COUNT})\. If there are (?P<n>{_COUNT}) (?P<given>boys|girls) in the (?P=place), '
    r'how many (?P<asked>boys|girls) are there(?: in the (?P=place))?\?', _FLAGS,
)
_RECIPE_START = re.compile(
    rf'(?:If )?A recipe (?:calls for|requires|uses|needs) (?P<n>{_COUNT}(?:\.[0-9]{{1,4}})?)'
    rf'(?:/(?P<den>{_COUNT}))? (?P<unit>{_MEASURE}) of (?P<item>{_INGREDIENT}) to make '
    rf'(?P<base>{_COUNT}) (?P<dish>{_YIELD})', _FLAGS,
)
_RECIPE_ASK = re.compile(
    rf'How many (?P<unit>{_MEASURE}) of (?P<item>{_INGREDIENT}) (?:are|will be) (?:needed|required) '
    rf'to make (?P<want>{_COUNT}) (?P<dish>{_YIELD})\?', _FLAGS,
)
_RECIPE_CONDITIONAL = re.compile(
    rf'If you want to make (?P<want>{_COUNT}) (?P<dish>{_YIELD}), how many (?P<unit>{_MEASURE}) '
    rf'of (?P<item>{_INGREDIENT}) do you need\?', _FLAGS,
)


@dataclass(frozen=True, slots=True)
class PromptProof:
    family: str
    expected: F
    reached: bool


def _count(s):
    return int(s.replace(',', ''))


def _normalize(question):
    if not 0 < len(question) <= MAX_QUESTION or not question.isascii() or _QUESTION_CONTROL.search(question):
        return ''
    return ' '.join(question.split()).removeprefix('Student: ')


def prompt_proof(question):
    """Independent operand derivation; reached means a separate parser agrees."""
    q = _normalize(question)
    if m := _READING.fullmatch(q):
        # The only person introduced is the named reader; any explicit named
        # ask is a backreference, not an independently matched person.
        if m['reader'].lower() in _NOT_NAME:
            return None
        pages, daily = _count(m['pages']), _count(m['daily'])
        if pages == 0 or daily == 0:
            return None
        days, remainder = divmod(pages, daily)
        if remainder:
            return None
        family, expected = 'daily_reading_duration', F(days)
        legacy = quantity_claim(q)
        return PromptProof(family, expected, bool(legacy and legacy.family == family and legacy.expected == expected
                                                 and legacy.unit == 'day' and legacy.discrete))
    if m := _RATIO.fullmatch(q):
        first, second, given, asked = (m[key].lower() for key in ('first','second','given','asked'))
        x, y, n = (_count(m[key]) for key in ('x','y','n'))
        if first == second or not min(x,y,n):
            return None
        slots = {first: x, second: y}
        per_given = slots[given]
        actual = {k: F(n*v, per_given) for k,v in slots.items()}
        if any(v.denominator != 1 for v in actual.values()):
            return None
        family, expected = 'known_part_ratio', actual[asked]
        legacy = quantity_claim(q)
        return PromptProof(family, expected, bool(legacy and legacy.family == family and legacy.expected == expected
                                                 and legacy.unit == asked and legacy.discrete))
    premise, _, request = q.partition('. ')
    input_, output = _RECIPE_START.fullmatch(premise), _RECIPE_ASK.fullmatch(request) or _RECIPE_CONDITIONAL.fullmatch(request)
    if not input_ or not output:
        return None
    unit = input_['unit'].lower().rstrip('s')
    item = input_['item'].lower()
    if unit != output['unit'].lower().rstrip('s') or item != output['item'].lower() or input_['dish'].lower() != output['dish'].lower():
        return None
    n, den, base, want = (F(input_['n'].replace(',', '')), _count(input_['den'] or '1'),
                           _count(input_['base']), _count(output['want']))
    if not min(n, den, base, want):
        return None
    family, expected = 'closed_recipe_yield', n / (den*base) * want
    legacy = recipe_closure_claim(q)
    if not (legacy and legacy.family == family and legacy.expected == expected and legacy.unit == f'{unit}/{item}'
            and not legacy.discrete and not getattr(legacy, 'alternate_values', ())):
        return PromptProof(family, expected, False)
    # Additional recognized verifiers may corroborate but cannot override.
    for extra in (_closed_role_expected(q), _oracle(q)):
        if extra is not None and (extra[0] if isinstance(extra, tuple) else extra) != expected:
            return PromptProof(family, expected, False)
    return PromptProof(family, expected, True)


def _stock_compatible(observed, expected):
    return abs(observed - expected) <= STOCK_TOLERANCE * max(1.0, abs(expected), abs(observed))


def _compatible_rounding(ideal, actual, expected):
    if expected.denominator == 1:
        return False
    if ideal in (math.floor(expected), math.ceil(expected)) or _rounding_compatible(actual, ideal, expected):
        return True
    scale = 1
    for _ in range(12):
        scale *= 10
        if ideal in (F(math.floor(expected*scale),scale), F(math.ceil(expected*scale),scale)):
            return True
    return False


def classify_reference(proof, source):
    if not proof.reached:
        return 'prompt_uncorroborated'
    if not 0 < len(source) <= MAX_SOURCE or '```' in source:
        return 'unsupported_entry'
    response = f'```python\n{source}\n```'
    entry = _tiny_entry(response)
    if not entry or not entry[1] or extract_program(response) != source:
        return 'unsupported_entry'
    extended = extended_numeric_return(response)
    state, _, actual = numeric_status(tiny, source)
    if not isinstance(extended, NumericReturn) or state != 'numeric':
        return 'unsupported_return'
    if type(actual) is not type(extended.actual) or actual != extended.actual:
        return 'return_disagreement'
    want = proof.expected
    expected = float(want)
    observed = float(actual)
    if extended.ideal == want and (actual == expected if type(actual) is float else actual == want):
        return 'computed_exact' if extended.computed else 'literal_exact'
    if _stock_compatible(observed, expected) or _stock_compatible(float(extended.ideal), expected):
        return 'stock_compatible'
    if _compatible_rounding(extended.ideal, observed, want):
        return 'rounding_compatible'
    try:
        exact_state, _, rational = numeric_status(tiny, source, exact=True)
        if exact_state != 'numeric' or rational != extended.ideal:
            return 'mismatch_unconfirmed'
        concrete = normal_return(entry[2])
    except (Outside, Fault, ArithmeticError, RecursionError, RuntimeError):
        return 'mismatch_unconfirmed'
    if (type(concrete) is not type(actual) or concrete != actual or
            not math.isclose(observed, float(rational), rel_tol=1e-10, abs_tol=1e-8)):
        return 'mismatch_unconfirmed'
    return 'proved_reject'


def prove_reject(question, source):
    """Whether a complete approved prompt and dual bounded return proofs contradict."""
    proof = prompt_proof(question)
    return proof is not None and classify_reference(proof, source) == 'proved_reject'
