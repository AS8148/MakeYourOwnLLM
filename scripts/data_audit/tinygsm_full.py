"""Uncapped TinyGSM eligibility from the approved shard, independent of recipe exposure."""

import ast
import math
import os
import re
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from hashlib import sha256

import pyarrow.parquet as pq

from nanochat.datapipe import doc_key
from scripts.data_audit.tinygsm_bounds import has_bound_defect
from scripts.data_audit.tinygsm_cohort_v22 import _TECHNICAL
from scripts.data_audit.tinygsm_cohort_v23 import (
    _has_discount_defect,
    _has_remainder_defect,
)
from scripts.data_audit.tinygsm_count_savings import _headcount_defect, _savings_defect
from scripts.data_audit.tinygsm_families import _document_key, _identity, _raw_path
from scripts.data_audit.tinygsm_filters import (
    _GIFT,
    _RATIO,
    _ratio_expected,
    keep_consistent_headcounts,
)
from scripts.data_audit.tinygsm_fraction_residual import _fraction_residual_claim
from scripts.data_audit.tinygsm_geometry import _inverse_geometry, geometry_key
from scripts.data_audit.tinygsm_geometry_dedup_v26 import _CONDITIONAL
from scripts.data_audit.tinygsm_ordered_events import _is_event_question
from scripts.data_audit.tinygsm_pitcher_proof import pitcher_evidence
from scripts.data_audit.tinygsm_quantity_proofs import (
    _compare_quantity_claim,
    _quantity_claim,
    compare_quantity_return,
)
from scripts.data_audit.tinygsm_relative_residual import _relative_residual_claim
from scripts.data_audit.tinygsm_source_proofs import (
    _compare_claim,
    bounded_reference,
    claim,
    norm,
    unpack,
)
from scripts.data_audit.tinygsm_train_arithmetic import has_train_arithmetic_defect
from scripts.data_audit.tinygsm_trip_cost import has_trip_cost_defect
from scripts.data_audit.tinygsm_verified import (
    _PRICE,
    _ROLE_ITEM_SALE,
    _ROLE_RECIPE,
    _ROLE_SPEED,
    _ROLE_STORE_SALE,
    NumericProof,
    _additional_value,
    _calendar_interval,
    _closed_role_expected,
    _constant_accumulator,
    _further_contract,
    _oracle,
    classify_reference_format,
    has_additional_reference_defect,
)
from tasks.eval_suite import extract_program
from tasks.tinygsm import TinyGSM

# Not all legacy grammars identify an exact answer: lemonade yield is
# unprovided, and the whole-count scope of fractional baking is unclear.
_SOURCE_FAMILIES = frozenset({
    'purchase_total', 'inventory_reserve', 'elapsed_day_upper_bound',
    'recipient_union', 'nonintegral_recipient_count', 'nonintegral_prior_whole_count',
    'per_dozen', 'explicit_batch_chain', 'remaining_percent', 'same_batter_difference',
    'time_spare', 'pack_net_profit', 'mixed_volume_without_yield', 'bounded_customer_count', 'entire_gift_inventory',
    'train_seat_total', 'egg_scaling', 'remaining_oven_batches', 'explicit_cup_conversion',
    'ingredient_shortfall', 'four_ingredient_capacity', 'three_ingredient_capacity',
    'equal_distribution',
})
_RANK = {'unresolved': 0, 'literal_agreement': 1, 'computed_agreement': 2}
_EXPLICIT_DISCOUNT = re.compile(r'\b(?:off|discounted by|marked down by)\b', re.IGNORECASE)


def _geometry(question):
    if found := _inverse_geometry(question):
        return found
    if question.startswith('If a triangle has ') and (match := _CONDITIONAL.fullmatch(question)):
        question = 'A triangle has ' + match[1] + '. ' + match[2].capitalize()
    key = geometry_key(question)
    if key is None:
        return None
    mode, unit, *dimensions = key
    if mode == 'triangle_area':
        value = math.prod(dimensions) / 2
    elif mode == 'rectangle_perimeter':
        value = 2 * sum(dimensions)
    else:
        value = math.prod(dimensions)
    # All matched forward geometries ask a symmetric quantity. Do not sort
    # inverse operands or discard the asked axis, unit, or shape.
    return (mode, unit, *sorted(dimensions)), value


def family_key(question):
    """Exact prompt or a bounded, unit/intent/operand-aware equivalence."""
    q = norm(question)
    if g := _geometry(q):
        return g[0]
    low = q.lower()
    if 'speed' in low and (match := _ROLE_SPEED.fullmatch(q)):
        mi = match['unit'].lower() in ('mi', 'miles')
        if (mi == (match['out'].lower() in ('mph', 'miles per hour'))
                and (match['stop'] == ',') == bool(match['conditional'])
                and (not match['ann'] or match['ann'].lower() == ('mph' if mi else 'km/h'))):
            distance, h, m = map(Fraction, (match['distance'], match['h'], match['m'] or 0))
            if distance > 0 and h + m > 0 and m < 60:
                return 'speed', 'mi/h' if mi else 'km/h', distance, h, m
    if low.startswith('a recipe ') and (match := _ROLE_RECIPE.fullmatch(q)):
        amount = Fraction(match['quantity']) / int(match['den'] or 1)
        if amount > 0:
            return ('recipe', 'cup', match['item'].lower(), match['food'].lower(), amount,
                    int(match['base']), int(match['count'] or match['alt']))
    if _EXPLICIT_DISCOUNT.search(q) and (match := _ROLE_ITEM_SALE.fullmatch(q) or _ROLE_STORE_SALE.fullmatch(q)):
        d = match.groupdict()
        price, pct = Fraction(d.get('original') or d['cost']), Fraction(d['pct'] or d.get('other'))
        if price > 0 and 0 < pct < 100:
            return 'discount', 'USD', match['item'].lower(), price, pct
    if low.endswith(' cost?') and (match := _PRICE.fullmatch(q)):
        return ('proportional_price', 'USD', match['item'].lower(), int(match['original']),
                Fraction(match['price']), int(match['new']))
    return sha256(question.strip().encode()).digest()


def _aliased_ellipsis_return(fn):
    """Prove a reachable final local return equals the literal Ellipsis object."""
    if fn.args.kwonlyargs or getattr(fn, "type_params", ()):
        return False
    tail = fn.body[-1]
    if not isinstance(tail, ast.Return) or not isinstance(tail.value, ast.Name):
        return False
    bindings = {}
    for index in range(len(fn.body) - 1):
        match fn.body[index]:
            case ast.Pass() | ast.Expr(value=ast.Constant()):
                continue
            case ast.Assign(targets=[ast.Name(id=name)], value=ast.Constant(value=val)) if name != "__debug__":
                bindings[name] = val is Ellipsis
            case ast.Assign(targets=[ast.Name(id=name)], value=ast.Name(id=source)) if name != "__debug__" and source in bindings:
                bindings[name] = bindings[source]
            case _:
                return False
    return bindings.get(tail.value.id, False)


def _delivery_defect(q, program):
    if not program.strip():
        return 'empty_program'
    try:
        body = ast.parse(program).body
    except SyntaxError:
        return 'program_syntax'
    except (ValueError, RecursionError):
        # A parser resource limitation is not a demonstrated syntax defect.
        return None
    if not body:
        return 'empty_program'
    if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant) and isinstance(body[0].value.value, str):
        body = body[1:]
    if (len(body) != 1 or not isinstance(fn := body[0], ast.FunctionDef) or fn.name != 'solution'
            or fn.decorator_list or _TECHNICAL.search(q)):
        return None
    if any((fn.args.args, fn.args.posonlyargs, fn.args.kwonlyargs, fn.args.vararg, fn.args.kwarg)):
        return None
    if fn.returns is not None and not (isinstance(fn.returns, ast.Name) and fn.returns.id in ('int', 'float')):
        return None
    values = {}
    for stmt in fn.body:
        match stmt:
            case ast.Pass() | ast.Expr(value=ast.Constant()):
                continue
            case ast.Assign(targets=[ast.Name(id=name)], value=ast.Constant(value=val)) if name != '__debug__':
                values[name] = val
            case ast.Return(value=ast.Name(id=name)) if name in values:
                return 'no_numeric_result' if values[name] is None or values[name] is Ellipsis else None
            case ast.Return(value=None) | ast.Return(value=ast.Constant(value=None)):
                return 'no_numeric_result'
            case ast.Return(value=ast.Constant(value=val)) if val is Ellipsis:
                return 'no_numeric_result'
            case _:
                if '...' in program and _aliased_ellipsis_return(fn):
                    return 'no_numeric_result'
                return None
    return 'no_numeric_result'


def _compare(response, expected):
    outcome = bounded_reference(response, augmented=True)
    if outcome is None:
        return 'unresolved'
    actual, computed = outcome
    if Fraction(actual) == expected:
        return 'computed_agreement' if computed else 'literal_agreement'
    if math.isclose(actual, float(expected), rel_tol=1e-9, abs_tol=0.005000001):
        return 'unresolved'
    return 'contradiction'


_QUANTITY_GRADE = {
    'wrong': 'reject', 'agreed': 'computed_agreement', 'literal_agreed': 'literal_agreement',
    'ambiguous': 'unresolved', 'unsupported_return': 'unresolved', 'unsupported_prompt': 'unresolved',
}


def _residual_evidence(q, response):
    relative = _relative_residual_claim(q)
    fractional = _fraction_residual_claim(q)
    if (
        relative is not None
        and fractional is not None
        and (
            relative.expected is None or fractional.expected is None
            or (relative.unit, relative.expected, relative.discrete)
            != (fractional.unit, fractional.expected, fractional.discrete)
        )
    ):
        return 'residual_conflicting_claims', 'ambiguous'
    parsed = relative if relative is not None else fractional
    if parsed is None:
        return 'no_closed_contract', 'unsupported_prompt'
    status = compare_quantity_return(response, parsed.expected, discrete=parsed.discrete, decimal_truncation=True)
    return parsed.family, status


def quality(document, *, quantities=False, events=False, residual=False):
    """Return first evidence reason and grade; silence/unsupported code is not a rejection."""
    question, response = unpack(document)
    q = norm(question)
    if not q:
        return 'empty_question', 'reject'
    program = extract_program(response)
    if defect := _delivery_defect(q, program):
        return defect, 'reject'
    # The legacy static reducers read a single fenced body. If the protected
    # extractor delivers different bytes, none of their evidence applies.
    if program != response.removeprefix('```python\n').removesuffix('\n```'):
        return 'extraction_scope', 'unresolved'
    if not keep_consistent_headcounts(document, None):
        return 'class_partition_premise', 'reject'
    if ' gives away ' in q and (m := _GIFT.fullmatch(q)) and int(m['given']) > int(m['total']):
        return 'stock_premise', 'reject'
    if (fmt := classify_reference_format(q, response)) != NumericProof.UNKNOWN:
        return 'scalar_format' if fmt == NumericProof.WRONG_REFERENCE else 'coin_premise', 'reject'
    for why, check in (
        ('legacy_bound', has_bound_defect),
        ('legacy_arithmetic', has_train_arithmetic_defect),
        ('trip_cost', has_trip_cost_defect),
    ):
        if check(document):
            return why, 'reject'
    for why, check in (
        ('closed_reference', has_additional_reference_defect),
        ('bundle_savings', _savings_defect),
        ('survey_integrality', _headcount_defect),
        ('retail_discount', _has_discount_defect),
        ('triangle_or_vehicle_bound', _has_remainder_defect),
    ):
        if check(q, response):
            return why, 'reject'
    if (bounds := _calendar_interval(q)) and (actual := _constant_accumulator(response)) is not None and not bounds[0] <= actual <= bounds[1]:
        return 'calendar_bound', 'reject'
    expected = None
    reason = 'no_closed_contract'
    if g := _geometry(q):
        (reason, *_), expected = g
    elif role := _closed_role_expected(q, with_key=True):
        (reason, *_), expected = role
        if reason == 'discount' and not _EXPLICIT_DISCOUNT.search(q):
            return 'discount_scope', 'unresolved'
    elif target := _oracle(q):
        expected, headcount = target
        if headcount and expected.denominator != 1:
            # This oracle asks for a subgroup in one actual class, not a ratio or average.
            return 'class_ratio_premise', 'reject'
        reason = 'scalar_oracle'
    elif ' parts ' in q and (m := _RATIO.fullmatch(q)):
        reason, expected = 'same_unit_ratio', _ratio_expected(m)
    elif (sub := _additional_value(q)) is not None and not q.endswith('needs to be painted?'):
        # An open prism can mean one missing face or additionally painted interior.
        reason, expected = 'packs_or_exchange', sub
    elif (contract := _further_contract(q)) and contract[0] == 'salary':
        reason, expected = 'first_year_salary', contract[1]
    elif contract and contract[0] == 'headcount' and contract[1].denominator != 1:
        return 'affine_student_count_premise', 'reject'
    elif contract and contract[0] == 'sales' and (outcome := bounded_reference(response)) is not None:
        actual = outcome[0]
        lower, upper = contract[1]
        if not (lower <= actual <= upper or math.isclose(actual, float(lower), abs_tol=0.005)
                or math.isclose(actual, float(upper), abs_tol=0.005)):
            return 'sales_bound', 'reject'
    if expected is not None:
        grade = _compare(response, expected)
        return reason, 'reject' if grade == 'contradiction' else grade
    if pitcher := pitcher_evidence(q, response):
        _, status, _ = pitcher
        return 'explicit_initial_pitcher', {'wrong': 'reject', 'literal_agreement': 'literal_agreement'}.get(status, 'unresolved')
    c = claim(q)
    if c and c.family in _SOURCE_FAMILIES:
        if (c.family in {'remaining_percent', 'egg_scaling'} and c.value.denominator != 1):
            return c.family, 'unresolved'
        if c.family == 'time_spare' and c.operands[2] % c.operands[0]:
            return c.family, 'unresolved'
        if c.relation == 'exact' and c.family != 'remaining_percent':
            grade = _compare(response, c.value)
            return c.family, 'reject' if grade == 'contradiction' else grade
        _, status, actual = _compare_claim(c, response)
        if status == 'wrong' and c.value is not None and actual is not None and math.isclose(
                float(Fraction(actual)), float(c.value), rel_tol=1e-9, abs_tol=0.005000001):
            status = 'unresolved_rounding'
        return c.family, {'wrong': 'reject', 'infeasible': 'reject', 'certified': 'computed_agreement',
                          'literal_agreement': 'literal_agreement'}.get(status, 'unresolved')
    # All three event grammars share the same admission and normalization.
    if (quantities or events or residual) and _is_event_question(question):
        parsed, status = _compare_quantity_claim(_quantity_claim(q, events=events or residual), response)
        if parsed is not None:
            if parsed.family == 'impossible_ordered_count_premise':
                return parsed.family, 'reject'
            return parsed.family, _QUANTITY_GRADE[status]
        if residual and reason == 'no_closed_contract':
            reason, status = _residual_evidence(q, response)
            return reason, _QUANTITY_GRADE[status]
    return reason, 'unresolved'


def _raw_documents(raw, indices=None):
    task = TinyGSM.__new__(TinyGSM)
    start = 0
    for group in range(raw.num_row_groups):
        rows = raw.metadata.row_group(group).num_rows
        wanted = range(rows) if indices is None else indices.get(group, ())
        if wanted:
            task.table = raw.read_row_group(group, columns=['question', 'code'], use_threads=False)
            for i in wanted:
                yield start + i, task.get_example(i)
        start += rows


def _repeated(raw):
    first, repeat, indices = {}, set(), {}
    for group in range(raw.num_row_groups):
        column = raw.read_row_group(group, columns=['question'], use_threads=False).column(0)
        for i, value in enumerate(column):
            key = family_key(value.as_py())
            if key not in repeat:
                prior = first.pop(key, None)
                if prior is None:
                    first[key] = (group << 32) | i
                    continue
                repeat.add(key)
                indices.setdefault(prior >> 32, []).append(prior & 0xffffffff)
            indices.setdefault(group, []).append(i)
    for rows in indices.values():
        rows.sort()
    return repeat, indices


@lru_cache(maxsize=4)
def _elections(path, identity, quantities=False, events=False, residual=False):
    """Index only source keys needing an election; never retain documents."""
    chosen = {}
    eligible = Counter()
    first_bad = set()
    seen = set()
    with pq.ParquetFile(path) as raw:
        repeat, indices = _repeated(raw)
        for _, document in _raw_documents(raw, indices):
            question, response = unpack(document)
            key = family_key(question)
            _, grade = quality(document, quantities=quantities, events=events, residual=residual)
            if grade == 'reject':
                if key not in seen:
                    first_bad.add(key)
            else:
                eligible[key] += 1
                rank = _RANK[grade]
                if key not in chosen or rank > chosen[key][0]:
                    chosen[key] = rank, _document_key(document['messages'][0]['content'], response), doc_key(document)
            seen.add(key)
    if _identity(path) != identity:
        raise RuntimeError(f'TinyGSM source changed during family election: {path}')
    exact = sum(isinstance(key, bytes) for key in repeat)
    return chosen, {
        'exact_repeated_keys': exact, 'typed_repeated_keys': len(repeat) - exact,
        'groups_with_eligible_original': len(chosen), 'eligible_rows_in_repeated_groups': eligible.total(),
        'all_rejected_groups': len(repeat) - len(chosen), 'replacements_after_initial_reject': len(first_bad & chosen.keys()),
    }


def _raw_base():
    # Follow the stock task's base directory without calling its mkdir on
    # every row. Keep symlink/.. traversal exactly as the task opens it.
    base = os.environ.get('NANOCHAT_BASE_DIR') or os.path.join(os.path.expanduser('~'), '.cache', 'nanochat')
    return base if os.path.isabs(base) else os.path.join(os.getcwd(), base)


@lru_cache(maxsize=4)
def _snapshot_elections(path, quantities, events, residual):
    # The stock task snapshots the table for the lifetime of the build.
    return _elections(path, _identity(path), quantities, events, residual)


def elections(quantities=False, events=False, residual=False):
    return _snapshot_elections(_raw_path(_raw_base()), quantities, events, residual)


# An optional receipt observer is called only after selection; it cannot supply
# a score, winner, or input. The ordinary stock CLI installs no observer.
_observe = None


def _decision(document, *, quantities=False, events=False, residual=False):
    """Apply the same globally elected eligibility to all views."""
    chosen, _ = elections(quantities, events, residual)
    reason, grade = quality(document, quantities=quantities, events=events, residual=residual)
    keep = grade != 'reject'
    if keep:
        question, response = unpack(document)
        if (winner := chosen.get(family_key(question))) is not None:
            keep = winner[1] == _document_key(document['messages'][0]['content'], response)
    if _observe is not None:
        _observe(document, reason, grade, keep)
    return reason, grade, keep


def keep_full(document, record):
    """Keep eligible original messages; leave dedup, decontamination and splits to stock."""
    return _decision(document)[2]


def keep_affirmative(document, record):
    """Keep the globally eligible reference with an exact computed scalar agreement."""
    _, grade, keep = _decision(document)
    return keep and grade == 'computed_agreement'


def keep_complement(document, record):
    """Keep all other eligible references, including literal agreements."""
    _, grade, keep = _decision(document)
    return keep and grade != 'computed_agreement'


def keep_quantity_affirmative(document, record):
    """Keep computed agreements from the V28 and expanded quantity contracts."""
    _, grade, keep = _decision(document, quantities=True)
    return keep and grade == 'computed_agreement'


def keep_quantity_complement(document, record):
    """Keep the disjoint broad complement after the expanded contradiction checks."""
    _, grade, keep = _decision(document, quantities=True)
    return keep and grade != 'computed_agreement'


def keep_event_affirmative(document, record):
    """Keep computed agreements from all scoped quantity and event contracts."""
    _, grade, keep = _decision(document, events=True)
    return keep and grade == 'computed_agreement'


def keep_event_complement(document, record):
    """Keep the broad stock residual after all scoped contradiction checks."""
    _, grade, keep = _decision(document, events=True)
    return keep and grade != 'computed_agreement'


def keep_residual_affirmative(document, record):
    """Keep computed agreements including the additional closed residual contracts."""
    _, grade, keep = _decision(document, residual=True)
    return keep and grade == 'computed_agreement'


def keep_residual_complement(document, record):
    """Keep the disjoint eligible complement after residual contract verification."""
    _, grade, keep = _decision(document, residual=True)
    return keep and grade != 'computed_agreement'
