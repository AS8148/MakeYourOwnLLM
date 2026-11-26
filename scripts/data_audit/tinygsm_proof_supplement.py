"""Distinct TinyGSM arithmetic originals outside the active source-level cohorts."""
from functools import lru_cache

import pyarrow.parquet as pq

from nanochat.common import get_base_dir
from nanochat.datapipe import doc_key
from scripts.data_audit.tinygsm_cohort_v22 import (
    _has_ellipsis_stub, keep_averages_remainder_cohort_v22, keep_other_capacity_cohort_v22,
    keep_other_weight_cohort_v22, keep_pack_cohort_v22,
)
from scripts.data_audit.tinygsm_cohort_v23 import _has_remainder_defect, keep_other_percent_cohort_v23
from scripts.data_audit.tinygsm_delivery import keep_family_broad_recipe_v20
from scripts.data_audit.tinygsm_families import (
    _identity, _raw_path, _typed_prompt_key_v12, keep_family_inverse_v12, keep_family_verified_v18,
)
from scripts.data_audit.tinygsm_geometry_dedup_v26 import _triangle, keep_geometry_commutative
from scripts.data_audit.tinygsm_pitcher_proof import progressive_recipe_final
from scripts.data_audit.tinygsm_recipe_fraction_v25 import _recipe_winner, keep_fraction_recipe_v25
from scripts.data_audit.tinygsm_source_proofs import claim, evidence, norm, progressive_remainder, unpack
from scripts.data_audit.tinygsm_stratified import (
    keep_averages_capacity_v21, keep_averages_percent_v21, keep_averages_weight_v21, keep_other_remainder_v21,
)
from scripts.data_audit.tinygsm_trip_cost import has_trip_cost_defect
from scripts.data_audit.tinygsm_verified import _closed_role_expected, _dyadic_contract
from tasks.tinygsm import TinyGSM

# Existing native selectors (before take counts, shuffles or released-suite filtering).
# Keep evaluations grouped by selector to reuse the family index.
_ACTIVE = (keep_family_verified_v18, progressive_recipe_final, keep_fraction_recipe_v25,
           keep_averages_percent_v21, keep_averages_weight_v21, keep_averages_capacity_v21,
           keep_averages_remainder_cohort_v22, keep_pack_cohort_v22, keep_other_percent_cohort_v23,
           keep_other_weight_cohort_v22, keep_other_capacity_cohort_v22, progressive_remainder,
           keep_family_inverse_v12, keep_geometry_commutative)


def task_keys(question):
    question = norm(question)
    keys = {('prompt',question)}
    if key := _typed_prompt_key_v12(question):
        keys.add(('v12',key))
    if pair := _triangle(question):
        keys.add(('triangle',pair[0]))
    if pair := _closed_role_expected(question,with_key=True):
        keys.add(('closed',pair[0]))
    if pair := _dyadic_contract(question):
        keys.add(('dyadic',pair[0]))
    if (c := claim(question)) and c.relation=='exact':
        keys.add(('typed',(c.family,c.unit,c.operands)))
    return keys


def _certified_original(doc):
    q, response = unpack(doc)
    if evidence(q,response)[1] != 'certified' or _has_ellipsis_stub(q,response):
        return False
    if keep_family_broad_recipe_v20(doc,doc):
        return _recipe_winner(doc['messages'][0]['content']) is None
    return (keep_other_remainder_v21(doc,doc) and not has_trip_cost_defect(doc)
            and not _has_remainder_defect(norm(q),response))


@lru_cache(maxsize=1)
def _winners(path, identity):
    task = TinyGSM.__new__(TinyGSM)
    originals = []
    with pq.ParquetFile(path) as raw:
        for group in range(raw.num_row_groups):
            col = raw.read_row_group(group,columns=['question'],use_threads=False).column(0)
            parsed = []
            for row,value in enumerate(col):
                keys = task_keys(value.as_py())
                if len(keys) > 1:
                    parsed.append((row,keys))
            if parsed:
                task.table = raw.read_row_group(group,columns=['question','code'],use_threads=False)
                originals.extend((task.get_example(row),keys) for row,keys in parsed)

    options = [(doc,keys) for doc,keys in originals if _certified_original(doc)]
    relevant = set().union(*(keys for _,keys in options))
    related = [(doc,keys & relevant) for doc,keys in originals if keys & relevant]
    occupied = set()
    for keep in _ACTIVE:
        for doc,keys in related:
            if not keys <= occupied and keep(doc,doc):
                occupied.update(keys)

    # First split-blind native original per supported complete task (all accepted
    # keys are reserved). No validation membership, label list, or seed enters.
    accepted = set()
    for doc,keys in options:
        if not keys & occupied:
            occupied.update(keys)
            accepted.add(doc_key(doc))
    if _identity(path) != identity:
        raise RuntimeError(f'TinyGSM shard changed during supplement election: {path}')
    return accepted


def keep_supplement(document,record):
    q, _ = unpack(document)
    if not (c := claim(q)) or c.relation != 'exact':
        return False
    path = _raw_path(get_base_dir())
    return doc_key(document) in _winners(path,_identity(path))
