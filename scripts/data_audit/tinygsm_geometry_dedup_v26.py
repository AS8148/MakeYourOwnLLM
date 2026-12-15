"""Keep the first proved forward triangle per commutative task key."""
import re
from functools import lru_cache

import pyarrow.parquet as pq

from nanochat.common import get_base_dir
from nanochat.datapipe import doc_key
from scripts.data_audit.tinygsm_cohort_v22 import _REMAINDER, _cohort_rank
from scripts.data_audit.tinygsm_cohort_v23 import keep_other_remainder_cohort_v23
from scripts.data_audit.tinygsm_families import (
    _broad_stratum_v18,
    _identity,
    _raw_path,
    keep_family_geometry_v10,
)
from scripts.data_audit.tinygsm_geometry import geometry_integer, geometry_key
from scripts.data_audit.tinygsm_stratified import _stratum
from scripts.data_audit.tinygsm_verified import _has_exact_dyadic_reference
from tasks.tinygsm import TinyGSM

_CONDITIONAL = re.compile(r'If a triangle has (.+), (what is (?:the area of the triangle|its area)\?)')


def _triangle(question):
    q = ' '.join(question.split()).removeprefix('Student: ')
    if q.startswith('If a triangle has '):
        if not (m := _CONDITIONAL.fullmatch(q)):
            return None
        q = 'A triangle has ' + m[1] + '. ' + m[2].capitalize()
    if q.startswith('A triangle has ') and (key := geometry_key(q)) is not None and key[0] == 'triangle_area':
        return (key[1], *sorted(key[2:])), geometry_integer(key)
    return None


@lru_cache(maxsize=1)
def _winner_keys(path, identity):
    # Scan questions first, and materialize only complete parsed triangle references.
    candidates = []
    broad = set()
    task = TinyGSM.__new__(TinyGSM)
    with pq.ParquetFile(path) as raw:
        for group in range(raw.num_row_groups):
            qcol = raw.read_row_group(group, columns=['question'], use_threads=False).column(0)
            matches = [(row, q, contract) for row, v in enumerate(qcol)
                       if (contract := _triangle(q := v.as_py())) is not None and contract[1] is not None]
            if not matches:
                continue
            task.table = raw.read_row_group(group, columns=['question','code'], use_threads=False)
            for row, q, (key, target) in matches:
                doc = task.get_example(row)
                if (geometry := geometry_key(q)) is not None and geometry_integer(geometry) is not None:
                    candidates.append((key, doc))
                if (_broad_stratum_v18(q) == 3 and _stratum(doc) == 'remainder'
                        and _cohort_rank(q) <= _REMAINDER and keep_other_remainder_cohort_v23(doc, doc)
                        and _has_exact_dyadic_reference(doc['messages'][1]['content'], target)):
                    broad.add(key)
    winners = {}
    for key, doc in candidates:
        if key not in broad and key not in winners and keep_family_geometry_v10(doc, doc):
            winners[key] = doc_key(doc)
    if _identity(path) != identity:
        raise RuntimeError(f'TinyGSM shard changed during commutative triangle selection: {path}')
    return winners


def keep_geometry_commutative(document, record):
    question = document['messages'][0]['content'].partition('\n')[2]
    if (triangle := _triangle(question)) is not None:
        path = _raw_path(get_base_dir())
        if _winner_keys(path, _identity(path)).get(triangle[0]) != doc_key(document):
            return False
    return keep_family_geometry_v10(document, record)
