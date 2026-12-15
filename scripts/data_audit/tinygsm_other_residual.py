"""Additional TinyGSM scalar evidence, scoped to selected V6 abstentions."""

import math
from fractions import Fraction as F

from scripts.data_audit.tinygsm_other_age import age_claim
from scripts.data_audit.tinygsm_other_geometry import (
    PiMultiple,
    geometry_claim,
    geometry_vector,
)
from scripts.data_audit.tinygsm_other_money import money_claim
from scripts.data_audit.tinygsm_other_rounding import rounded_value, rounding_request
from scripts.data_audit.tinygsm_other_travel import travel_claim
from scripts.data_audit.tinygsm_other_units import unit_claim
from scripts.data_audit.tinygsm_quantity_proofs import (
    _equals,
    _rounding_compatible,
    quantity_claim,
)
from scripts.data_audit.tinygsm_source_proofs import norm, unpack
from scripts.data_audit.tinygsm_static_other import (
    NonNumericReturn,
    NumericReturn,
    extended_numeric_return,
)
from scripts.data_audit.tinygsm_verified import _closed_role_expected, _oracle

_GEOMETRY = {'square_area', 'square_side', 'rectangle_missing_width', 'rectangle_missing_length',
             'rectangle_area', 'rectangle_perimeter', 'triangle_area', 'prism_volume'}
_INHERITED_RATE = {'constant_rate_duration', 'constant_rate_distance', 'proportional_activity_duration',
                   'joint_work_duration'}
_SCOPE = _GEOMETRY | _INHERITED_RATE | {'scalar_oracle', 'speed', 'discount', 'no_closed_contract'}
_TIME_UNITS = {'hour': F(3600), 'minute': F(60), 'second': F(1), 'day': F(86400)}
_PI_APPROX = (F(157, 50), F(314159, 100000), F(22, 7))
_STATUS = {'agreed': 'computed_agreement', 'literal_agreed': 'literal_agreement', 'wrong': 'reject'}


def _contract(q, reason):
    if reason in _GEOMETRY:
        from scripts.data_audit.tinygsm_full import _geometry

        if g := _geometry(q):
            return reason, F(g[1]), None, False, ()
    elif reason == 'scalar_oracle':
        if known := _oracle(q):
            return reason, known[0], None, known[1], ()
    elif reason in ('speed', 'discount'):
        if reason == 'discount':
            from scripts.data_audit.tinygsm_full import _EXPLICIT_DISCOUNT

            if not _EXPLICIT_DISCOUNT.search(q):
                return None
        if (role := _closed_role_expected(q, with_key=True)) and role[0][0] == reason:
            return reason, role[1], 'USD' if reason == 'discount' else None, False, ()
    elif reason in _INHERITED_RATE:
        if (legacy := quantity_claim(q, events=True)) and legacy.family == reason and legacy.expected is not None:
            return reason, legacy.expected, legacy.unit, legacy.discrete, legacy.alternate_values
    elif reason == 'no_closed_contract':
        low = q.lower()
        if any(word in low for word in ('area', 'perimeter', 'volume', 'radius', 'diameter', 'circumference', 'hypotenuse')) and (geometry := geometry_claim(q)):
            return (*geometry, False, ())
        if travel := travel_claim(q):
            return travel
        if parsed := (age_claim(q) or money_claim(q) or unit_claim(q)):
            return (*parsed, ())
    return None


def _vector_evidence(response, target):
    outcome = extended_numeric_return(response)
    if isinstance(outcome, tuple) and len(outcome) == len(target):
        pairs = tuple(_equals(v.actual, v.ideal, goal) for v, goal in zip(outcome, target))
        status = 'vector_agrees' if all(pairs) else 'vector_component_agrees' if any(pairs) else 'vector_unconfirmed'
    elif isinstance(outcome, NumericReturn) and any(_equals(outcome.actual, outcome.ideal, goal) for goal in target):
        status = 'scalar_component_agrees'
    else:
        status = 'vector_unconfirmed'
    # The protected delivery contract is scalar; even two matching fields
    # provide diagnostic evidence, not a scalar tier promotion or rejection.
    return 'other_geometry_vector', status


def _pi_evidence(family, outcome, expected):
    """Compare the decimal-shadow coefficient and the simulated machine return."""
    lo, hi = expected.interval()
    actual, ideal = outcome.actual, outcome.ideal
    target = float(lo)
    if ideal == F(math.pi) * expected.coefficient:
        if type(actual) is float and actual == target == float(hi):
            return family, 'agreed' if outcome.computed else 'literal_agreed'
        return family, 'precision_ambiguous'
    if any(_equals(actual, ideal, candidate*expected.coefficient) for candidate in _PI_APPROX):
        return family, 'pi_approximation'
    if actual == target:
        return family, 'precision_ambiguous'
    return family, 'pi_ambiguous'


def other_evidence(question, response, reason):
    """Return (family, status) for an already unresolved, scoped original, or None."""
    q = norm(question)
    if reason == 'no_closed_contract' and any(cue in q.lower() for cue in ('round', ' nearest', ' decimal place')):
        q, precision = rounding_request(q)
    else:
        precision = None
    contract = _contract(q, reason)
    if contract is None:
        if reason == 'no_closed_contract' and precision is None and ' and ' in q and (vector := geometry_vector(q)):
            return _vector_evidence(response, vector)
        return None
    family, expected, unit, discrete, alternate = contract
    exact_expected = expected
    if precision is not None:
        if isinstance(expected, PiMultiple):
            lo, hi = (rounded_value(bound, precision) for bound in expected.interval())
            if lo is None or lo != hi:
                return family, 'rounding_ambiguous'
            expected = lo
        elif (expected := rounded_value(expected, precision)) is None:
            return family, 'rounding_ambiguous'
        alternate = ()
    outcome = extended_numeric_return(response)
    if outcome is None or outcome is NonNumericReturn.TEXT or isinstance(outcome, tuple):
        return family, 'unsupported_return'
    if outcome is NonNumericReturn.NONE:
        return family, 'wrong'
    if isinstance(expected, PiMultiple):
        return _pi_evidence(family, outcome, expected)
    actual, ideal = outcome.actual, outcome.ideal
    if _equals(actual, ideal, expected):
        return family, 'agreed' if outcome.computed else 'literal_agreed'
    target = float(expected)
    if ideal == expected:
        if not discrete and type(actual) is float and outcome.computed and abs(actual-target) <= math.ulp(target):
            return family, 'one_ulp_roundoff'
        return family, 'precision_ambiguous'
    if actual == target:
        return family, 'precision_ambiguous'
    if any(ideal == value or actual == float(value) for value in alternate):
        return family, 'scope_ambiguous'
    if family.startswith('other_travel_') and any(_rounding_compatible(actual, ideal, value) for value in alternate):
        return family, 'scope_ambiguous'
    if reason != 'no_closed_contract' and math.isclose(actual, float(expected), rel_tol=1e-9, abs_tol=0.005000001):
        return family, 'rounding_ambiguous'  # Never overturn a narrow V6 rounding abstention.
    if unit == 'USD' and ideal == expected * 100 and actual == float(ideal):
        return family, 'unit_ambiguous'
    if family in ('other_travel_duration', 'other_work_duration') and not unit[1]:
        for alt, factor in _TIME_UNITS.items():
            if alt == unit[0]:
                continue
            value = exact_expected * _TIME_UNITS[unit[0]] / factor
            rounded = value if precision is None else rounded_value(value, precision)
            if rounded is not None:
                if _equals(actual, ideal, rounded):
                    return family, 'unit_ambiguous'
            else:
                # At an alternate-unit midpoint, either neighbor can only block rejection.
                scale = 10**precision
                below = math.floor(value * scale)
                if (_equals(actual, ideal, F(below, scale))
                        or _equals(actual, ideal, F(below + 1, scale))):
                    return family, 'unit_ambiguous'
    if precision is None and not discrete and expected.denominator != 1 and (
        actual == ideal and ideal in (math.floor(expected), math.ceil(expected))
        or _rounding_compatible(actual, ideal, expected)
    ):
        return family, 'rounding_ambiguous'
    return family, 'wrong'


def refine_other(document, before):
    """Preserve V6 grades and unresolved reasons except where new proof is decisive."""
    reason, grade = before
    if grade != 'unresolved' or reason not in _SCOPE:
        return before
    result = other_evidence(*unpack(document), reason)
    if result is not None and (grade := _STATUS.get(result[1])) is not None:
        return result[0], grade
    return before
