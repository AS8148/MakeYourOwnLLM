"""TinyGSM V9: bounded retraced-route answers, with unchanged stock election rules."""
from functools import lru_cache
import os

import pyarrow.parquet as pq

from scripts.data_audit import tinygsm_joint_overlay as v8
from scripts.data_audit.tinygsm_other_retrace import refine_retrace

base = v8.base


def quality(document):
    return refine_retrace(document, v8.quality(document))


@lru_cache(maxsize=2)
def _elections(raw_base):
    # Like the stock Arrow task, snapshot the shard for this build process.
    # Use a fresh process after replacing a shard at the same cache path.
    path = base._raw_path(raw_base)
    identity = base._identity(path)
    candidates = {}
    with pq.ParquetFile(path) as raw:
        _, repeated = base._repeated(raw)
        for _, document in base._raw_documents(raw, repeated):
            _, grade = quality(document)
            if grade == 'reject':
                continue
            question, response = base.unpack(document)
            key = base.family_key(question)
            rank = base._RANK[grade]
            if key not in candidates or rank > candidates[key][0]:
                candidates[key] = rank, base._document_key(document['messages'][0]['content'], response)
    if base._identity(path) != identity:
        raise RuntimeError(f'TinyGSM source changed during retraced-route election: {path}')
    return candidates


def decision(document):
    reason, grade = quality(document)
    if grade == 'reject':
        return reason, grade, False
    configured = os.environ.get('NANOCHAT_BASE_DIR')
    if configured and not os.path.isabs(configured):
        configured = os.path.join(os.getcwd(), configured)
    chosen = _elections(configured or None)
    question, response = base.unpack(document)
    winner = chosen.get(base.family_key(question))
    return reason, grade, winner is None or winner[1] == base._document_key(document['messages'][0]['content'], response)


def keep_affirmative(document, record):
    _, grade, keep = decision(document)
    return keep and grade == 'computed_agreement'


def keep_complement(document, record):
    _, grade, keep = decision(document)
    return keep and grade != 'computed_agreement'
