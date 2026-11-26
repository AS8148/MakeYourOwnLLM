"""TinyGSM V8: refine the unresolved V7 work-rate scope before stock election."""
from functools import lru_cache

from scripts.data_audit import tinygsm_combined as v7
from scripts.data_audit.tinygsm_other_joint_work import refine_joint_work

base = v7.base


def quality(document):
    return refine_joint_work(document, v7.quality(document))


@lru_cache(maxsize=2)
def _elections(path, identity):
    """Elect on the final V8 vote with V7's guarded keys, rank and source order."""
    candidates = {}
    with v7.pq.ParquetFile(path) as raw:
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
        raise RuntimeError(f'TinyGSM source changed during joint-work election: {path}')
    return candidates


def decision(document):
    reason, grade = quality(document)
    if grade == 'reject':
        return reason, grade, False
    path = base._raw_path(v7.get_base_dir())
    chosen = _elections(path, base._identity(path))
    question, response = base.unpack(document)
    key = base.family_key(question)
    winner = chosen.get(key)
    return reason, grade, winner is None or winner[1] == base._document_key(document['messages'][0]['content'], response)


def keep_affirmative(document, record):
    _, grade, keep = decision(document)
    return keep and grade == 'computed_agreement'


def keep_complement(document, record):
    _, grade, keep = decision(document)
    return keep and grade != 'computed_agreement'
