"""Compose independently derived TinyGSM claims before global source election."""

from collections import Counter
from dataclasses import dataclass
from functools import lru_cache

import pyarrow.parquet as pq

from nanochat.common import get_base_dir
from nanochat.datapipe import doc_key
from scripts.data_audit import tinygsm_full as base
from scripts.data_audit.tinygsm_fraction_residual import fraction_residual_claim
from scripts.data_audit.tinygsm_other_residual import _SCOPE as _OTHER_SCOPE
from scripts.data_audit.tinygsm_other_residual import _contract as other_contract
from scripts.data_audit.tinygsm_other_residual import other_evidence, refine_other
from scripts.data_audit.tinygsm_other_rounding import rounding_request
from scripts.data_audit.tinygsm_other_sequences import (
    refine_sequences,
    sequence_claim,
    sequence_evidence,
)
from scripts.data_audit.tinygsm_quantity_proofs import (
    compare_quantity_return,
    quantity_claim,
)
from scripts.data_audit.tinygsm_recipe_closure import recipe_closure_claim
from scripts.data_audit.tinygsm_relation_closure import (
    legacy_joint_reading_claim,
    relation_closure_claim,
)
from scripts.data_audit.tinygsm_roster_closure import roster_closure_claim
from scripts.data_audit.tinygsm_stock_closure import stock_closure_claim
from scripts.data_audit.tinygsm_two_event_fraction import two_event_fraction_claim

_UNSUPPORTED = 'no_closed_contract', 'unresolved'
_EVENT_PRIOR = frozenset({'residual_fractional_inventory', 'ordered_fractional_balance'})
_RECIPE_UNKNOWN = 'residual_recipe_scale', 'unresolved'
_CLAIMS = (roster_closure_claim, recipe_closure_claim, stock_closure_claim, relation_closure_claim)


@dataclass(frozen=True, slots=True)
class Vote:
    reason: str
    grade: str
    # A target is comparable only when it describes the same exact expected
    # value, unit, count domain and admissible alternate values/policy.
    target: tuple | None = None


def _target(claim):
    return (claim.expected, claim.discrete, claim.unit, getattr(claim, 'alternate_values', ()))


def legacy_vote(question, incumbent):
    """Abstain on V6's over-specific sum of two readings on possibly shared pages."""
    if incumbent == ('residual_named_actions', 'computed_agreement') and (claim := legacy_joint_reading_claim(question)):
        assert claim.expected is None
        return claim.family, 'unresolved'
    return incumbent


def relations_vote(question, response, incumbent):
    """Read the same V6 boundary as the isolated Relations proof projection."""
    if incumbent[0] in _EVENT_PRIOR and incumbent[1] == 'unresolved':
        prior = (fraction_residual_claim(question) if incumbent[0] == 'residual_fractional_inventory'
                 else quantity_claim(question, events=True))
        if (prior is not None and prior.family == incumbent[0] and prior.expected is None
                and not getattr(prior, 'alternate_values', ())
                and (event := two_event_fraction_claim(question)) is not None
                and event.expected is not None):
            status = compare_quantity_return(response, event.expected, discrete=event.discrete, decimal_truncation=True)
            if status in ('agreed', 'literal_agreed'):
                return Vote(event.family, base._QUANTITY_GRADE[status], _target(event))
        return None
    if incumbent not in (_UNSUPPORTED, _RECIPE_UNKNOWN):
        return None
    claims = tuple(c for proof in _CLAIMS if (c := proof(question)) is not None)
    if incumbent == _UNSUPPORTED and (event := two_event_fraction_claim(question)) is not None:
        claims += (event,)
    if not claims:
        return None
    first = claims[0]
    if incumbent == _RECIPE_UNKNOWN:
        if first.family != 'explicit_recipe_unit_conversion':
            return None
        prior = fraction_residual_claim(question)
        assert prior and prior.family == incumbent[0] and prior.expected is None
    target = _target(first)
    if any(_target(claim) != target for claim in claims[1:]):
        return Vote('conflicting_relations_claims', 'unresolved')
    expected, discrete, _, alternate = target
    assert expected is not None and (not discrete or expected.denominator == 1)
    status = compare_quantity_return(response, expected, discrete=discrete,
                                     alternate_values=alternate, decimal_truncation=True)
    return Vote(first.family, base._QUANTITY_GRADE[status], target)


def reconcile(incumbent, relations, other):
    """No certified answer or rejection from agreement on grade alone."""
    if relations is None and other is None:
        return incumbent
    if relations is None:
        return other.reason, other.grade
    if other is None:
        return relations.reason, relations.grade
    if (relations.target is not None and relations.target == other.target
            and relations.grade == other.grade):
        return relations.reason, relations.grade
    return 'conflicting_independent_claims', 'unresolved'


def other_paired_vote(document, question, response, incumbent, paired):
    """Use the frozen standalone chain and inspect its target on competing scope only."""
    first = refine_other(document, incumbent)
    final = refine_sequences(document, first)
    if not paired:
        return None if final == incumbent else Vote(*final)
    q = base.norm(question)
    reason, grade = incumbent
    if final == incumbent:
        if grade != 'unresolved' or reason not in _OTHER_SCOPE:
            return None
        # A recognized but ambiguous/unsupported contract is not a neutral miss.
        result = other_evidence(question, response, reason)
        if result is None and incumbent == _UNSUPPORTED:
            result = sequence_evidence(q, response)
        return None if result is None else Vote(result[0], 'unresolved')
    if final != first:
        seq = sequence_claim(q)
        assert seq and seq[0] == final[0]
        _, expected, unit = seq
        return Vote(*final, (expected, False, unit, ()))
    if reason == _UNSUPPORTED[0] and any(cue in q.lower() for cue in ('round', ' nearest', ' decimal place')):
        q, precision = rounding_request(q)
        if precision is not None:
            return Vote(*final)  # Explicit rounding policy cannot prove equality to an exact scalar claim.
    contract = other_contract(q, reason)
    if contract is None:
        return Vote(*final)  # A vector contract cannot agree with a scalar Relations claim.
    family, expected, unit, discrete, alternate = contract
    assert family == final[0]
    return Vote(*final, (expected, discrete, unit, alternate))


def evidence(document, incumbent=None):
    """Return the exact same reconciliation consumed by census and both stock tiers."""
    incumbent = base.quality(document, residual=True) if incumbent is None else incumbent
    question, response = base.unpack(document)
    legacy = legacy_vote(question, incumbent)
    if legacy != incumbent:
        return incumbent, legacy, None, None
    relations = relations_vote(question, response, incumbent)
    other = other_paired_vote(document, question, response, incumbent, relations is not None)
    return incumbent, reconcile(incumbent, relations, other), relations, other


def quality(document):
    return evidence(document)[1]

@lru_cache(maxsize=2)
def _elections(path, identity):
    """Use stock guarded task identity and source order to break exact grade ties."""
    chosen, eligible, first_bad, seen = {}, Counter(), set(), set()
    with pq.ParquetFile(path) as raw:
        repeat, indices = base._repeated(raw)
        for index, document in base._raw_documents(raw, indices):
            question, response = base.unpack(document)
            key = base.family_key(question)
            _, grade = quality(document)
            if grade == 'reject':
                if key not in seen:
                    first_bad.add(key)
            else:
                eligible[key] += 1
                rank = base._RANK[grade]
                if key not in chosen or rank > chosen[key][0]:
                    chosen[key] = rank, base._document_key(document['messages'][0]['content'], response), doc_key(document), index
            seen.add(key)
    if base._identity(path) != identity:
        raise RuntimeError(f'TinyGSM source changed during family election: {path}')
    assert seen == repeat
    exact = sum(isinstance(key, bytes) for key in repeat)
    return chosen, {
        'exact_repeated_keys': exact, 'typed_repeated_keys': len(repeat) - exact,
        'groups_with_eligible_original': len(chosen), 'eligible_rows_in_repeated_groups': eligible.total(),
        'all_rejected_groups': len(repeat) - len(chosen), 'replacements_after_initial_reject': len(first_bad & chosen.keys()),
    }


def decision(document):
    reason, grade = quality(document)
    if grade == 'reject':
        return reason, grade, False
    path = base._raw_path(get_base_dir())
    chosen, _ = _elections(path, base._identity(path))
    question, response = base.unpack(document)
    winner = chosen.get(base.family_key(question))
    keep = winner is None or winner[1] == base._document_key(document['messages'][0]['content'], response)
    return reason, grade, keep


def keep_affirmative(document, record):
    _, grade, keep = decision(document)
    return keep and grade == 'computed_agreement'


def keep_complement(document, record):
    _, grade, keep = decision(document)
    return keep and grade != 'computed_agreement'