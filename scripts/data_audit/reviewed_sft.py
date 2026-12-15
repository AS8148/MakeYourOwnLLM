"""Select unchanged training originals by closed, static SFT quality proofs.

`keep_*` preserves the stock staff and 5% reservation. Use `*_reason` only on
the already selected train side of a frozen fitted split; they do not
repartition or alter a conversation.
"""

import json
from functools import cache
from hashlib import sha256
from pathlib import Path

from nanochat.common import get_base_dir
from nanochat.datapipe import sha256_file
from scripts.data_v1_filters import _tiny_entry, sft_partition
from tasks.eval_suite import (
    extract_program,
    render_mbpp_question,
    render_python_math_question,
)

from .reviewed_sft_gsm import has_contradiction
from .reviewed_sft_mbpp_rules import reference_reason
from .reviewed_sft_tiny_returns import interface_reason
from .reviewed_sft_tiny_semantics import semantic_reason

_MBPP_PINS = {
    'train': (374, '09d125ca31edacb7800be8c67c45abff618faf0214ff551291817d06bdb914ae'),
    'prompt': (10, 'a053e4bb85ceb77430ae80592addb4ca4dc6ba087592f9e04537800ee88b7431'),
    'validation': (90, '3f0ec060987432d99fe8fb409d31e6c67445b208a01741c5583517c80a10fe80'),
}
_MBPP_CONTENT_PINS = {
    'train': 'c76c1708f281555a31136287526e234a080aca9bb0ef7a6e1bbdf10f7f531041',
    'prompt': '0249c8679c0b117c4578c5eaacf9d63554da2d8e17d6e0790ed827135f7022c9',
    'validation': 'e984535248fb9d6c22c9dc56f7d6c9c7ef557068a81815aaa166908e9296d279',
}
_MBPP_COLUMNS = ['text', 'code', 'test_list', 'test_setup_code']
_TINY_PREFIX = render_python_math_question('')
_PYTHON_OPEN, _PYTHON_CLOSE = '```python\n', '\n```'


def _contents(document):
    user, assistant = document['messages']
    return user['content'], assistant['content']


def gsm8k_reason(document, _record=None):
    """Return the deterministic rejection reason for a GSM8K conversation, or None if clean."""
    question, parts = _contents(document)
    return 'gsm_same_context_contradiction' if has_contradiction(question, parts) else None


def tinygsm_reason(document, record=None, *, include_parity=True):
    """Return the deterministic rejection reason for a TinyGSM conversation, or None if clean."""
    prompt, response = _contents(document)
    entry = _tiny_entry(response)
    if entry is None:
        return 'tiny_entry'
    if not (response.startswith(_PYTHON_OPEN) and response.endswith(_PYTHON_CLOSE)):
        return None
    source = response[len(_PYTHON_OPEN):-len(_PYTHON_CLOSE)]
    rendered, standalone, fn = entry
    if not standalone or len(source) > 8192 or rendered != source + '\n' or extract_program(response) != source:
        return None
    reason = interface_reason(source, fn, standalone)
    if reason is not None:
        return reason
    if not prompt.startswith(_TINY_PREFIX):
        return None
    question = prompt[len(_TINY_PREFIX):]
    if record is not None and isinstance(record.get('question'), str):
        original = record['question']
        if render_python_math_question(original) == prompt:
            question = original
    return semantic_reason(question, source, response, fn, standalone, include_parity=include_parity)


def _canonical_mbpp_row_bytes(row):
    return json.dumps(
        [row['text'], row['code'], row['test_list'], row['test_setup_code']],
        ensure_ascii=False,
        separators=(',', ':'),
    ).encode('utf-8')


def _mbpp_paths(base):
    root = base / 'task_data' / 'google-research-datasets--mbpp' / 'full'
    return [
        (root / split / '00000.parquet', count, digest, _MBPP_CONTENT_PINS[split])
        for split, (count, digest) in _MBPP_PINS.items()
    ]


def _mbpp_cache_key(base):
    # A no-cache or stale-cache miss can become usable when the publisher task
    # finishes populating the cache. No quality gate downloads inputs itself.
    try:
        return tuple((path, count, digest, content_digest, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
                     for path, count, digest, content_digest in _mbpp_paths(base) for stat in (path.stat(),))
    except FileNotFoundError:
        return None


@cache
def _mbpp_index(files):
    import pyarrow as pa
    from pyarrow.parquet import ParquetFile

    indexed = {}
    for path, count, digest, content_digest, *_ in files:
        raw_ok = sha256_file(path) == digest
        try:
            with ParquetFile(path) as shard:
                if shard.metadata.num_rows != count:
                    return None
                content_hash = None if raw_ok else sha256()
                row_count = 0
                for batch in shard.iter_batches(columns=_MBPP_COLUMNS):
                    for row in batch.to_pylist():
                        row_count += 1
                        if content_hash is not None:
                            content_hash.update(_canonical_mbpp_row_bytes(row))
                            content_hash.update(b'\n')
                        text, code, tests = row['text'], row['code'], row['test_list']
                        prompt = render_mbpp_question(text, tests[:1])
                        response = _PYTHON_OPEN + code.replace('\r\n', '\n').strip('\n') + _PYTHON_CLOSE
                        key = prompt, response
                        if key in indexed and indexed[key] != row:
                            indexed[key] = None  # A visible assertion cannot disambiguate hidden fixtures.
                        elif key not in indexed:
                            indexed[key] = row
                if row_count != count:
                    return None
                if content_hash is not None and content_hash.hexdigest() != content_digest:
                    return None
        except (OSError, ValueError, KeyError, TypeError, AttributeError, pa.ArrowException):
            return None
    return indexed


def _approved_mbpp_rows(base):
    files = _mbpp_cache_key(Path(get_base_dir() if base is None else base))
    return None if files is None else _mbpp_index(files)


def mbpp_provenance_ready(base=None):
    """Whether all three approved publisher shards for the exact join are local and pinned."""
    return _approved_mbpp_rows(base) is not None


def _mbpp_join_reason(document, rows):
    row = rows.get(_contents(document))
    return reference_reason(row) if row is not None else None



def mbpp_reason(document, _record=None, *, base=None):
    """Use a full publisher row only after an exact rendered-original join."""
    rows = _approved_mbpp_rows(base)
    return _mbpp_join_reason(document, rows) if rows is not None else None


def keep_gsm8k(document, record=None):
    """prepare_data filter admitting clean train-partition GSM8K conversations."""
    return sft_partition(document) == 'train' and gsm8k_reason(document, record) is None


def keep_tinygsm(document, record=None):
    """prepare_data filter admitting clean train-partition TinyGSM conversations."""
    return sft_partition(document) == 'train' and tinygsm_reason(document, record) is None


def keep_tinygsm_fitted_pool(document, record=None):
    """Build the pool before the fixed-split, train-only parity repair."""
    return (sft_partition(document) == 'train'
            and tinygsm_reason(document, record, include_parity=False) is None)


def keep_mbpp(document, _record=None):
    """prepare_data filter admitting verified train-partition MBPP conversations."""
    if sft_partition(document) != 'train':
        return False
    rows = _approved_mbpp_rows(None)
    if rows is None:
        raise RuntimeError('Reviewed MBPP requires locally cached, checksum-pinned train, prompt and validation shards')
    return _mbpp_join_reason(document, rows) is None
