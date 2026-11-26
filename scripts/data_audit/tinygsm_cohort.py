"""Fixed pre-split control cohort for the existing TinyGSM broad policies."""

from hashlib import sha256
import json

from scripts.data_audit.tinygsm_families import (
    _semantic_prompt_key_v12,
    keep_family_broad_v12,
    keep_family_broad_v13,
)

_THRESHOLD = (1 << 64) // 100


def _in_cohort(document):
    question = document["messages"][0]["content"].partition("\n")[2]
    key = _semantic_prompt_key_v12(question)
    if not isinstance(key, bytes):
        key = sha256(json.dumps(key, default=str, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).digest()
    return int.from_bytes(key[:8], "big") < _THRESHOLD


def keep_broad_v12_fixed_cohort(document, record):
    return _in_cohort(document) and keep_family_broad_v12(document, record)


def keep_broad_v13_fixed_cohort(document, record):
    return _in_cohort(document) and keep_family_broad_v13(document, record)
