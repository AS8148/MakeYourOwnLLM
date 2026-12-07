"""Select unchanged training originals by closed, static SFT quality proofs.

Evidence: cs433-gsm-worked-truth/same_context, cs433-verified-tiny-refills/
return_contract, cs433-tiny-missed-defects/measure_new, and
cs433-join-mbpp-proofs/{portable,residual_domains}. The local audit scripts
are not runtime dependencies. `keep_*` preserves the stock staff and 5%
reservation. Use `*_reason` only on the already selected train side of a
frozen fitted split; they do not repartition or alter a conversation.
"""

from functools import cache
from pathlib import Path

from nanochat.common import get_base_dir
from nanochat.datapipe import sha256_file
from scripts.data_v1_filters import _tiny_entry, sft_partition
from tasks.eval_suite import extract_program, render_mbpp_question, render_python_math_question

from .reviewed_sft_gsm import has_contradiction
from .reviewed_sft_mbpp_rules import reference_reason
from .reviewed_sft_tiny_returns import interface_reason
from .reviewed_sft_tiny_semantics import semantic_reason


_MBPP_PINS = {
    'train': (374, '09d125ca31edacb7800be8c67c45abff618faf0214ff551291817d06bdb914ae'),
    'prompt': (10, 'a053e4bb85ceb77430ae80592addb4ca4dc6ba087592f9e04537800ee88b7431'),
    'validation': (90, '3f0ec060987432d99fe8fb409d31e6c67445b208a01741c5583517c80a10fe80'),
}
_TINY_PREFIX = render_python_math_question('')
_PYTHON_OPEN, _PYTHON_CLOSE = '```python\n', '\n```'


def _contents(document):
    user, assistant = document['messages']
    return user['content'], assistant['content']


def gsm8k_reason(document, _record=None):
    question, parts = _contents(document)
    return 'gsm_same_context_contradiction' if has_contradiction(question, parts) else None


def tinygsm_reason(document, record=None, *, include_parity=True):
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


def _mbpp_paths(base):
    root = base / 'task_data' / 'google-research-datasets--mbpp' / 'full'
    return [(root / split / '00000.parquet', count, digest) for split, (count, digest) in _MBPP_PINS.items()]


def _mbpp_cache_key(base):
    # A no-cache or stale-cache miss can become usable when the publisher task
    # finishes populating the cache. No quality gate downloads inputs itself.
    try:
        return tuple((path, count, digest, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
                     for path, count, digest in _mbpp_paths(base) for stat in (path.stat(),))
    except FileNotFoundError:
        return None


@cache
def _mbpp_index(files):
    from pyarrow.parquet import ParquetFile

    indexed = {}
    for path, count, digest, *_ in files:
        if sha256_file(path) != digest:
            return None
        with ParquetFile(path) as shard:
            if shard.metadata.num_rows != count:
                return None
            columns = ['text', 'code', 'test_list', 'test_setup_code']
            for batch in shard.iter_batches(columns=columns):
                for row in batch.to_pylist():
                    text, code, tests = row['text'], row['code'], row['test_list']
                    prompt = render_mbpp_question(text, tests[:1])
                    response = _PYTHON_OPEN + code.replace('\r\n', '\n').strip('\n') + _PYTHON_CLOSE
                    key = prompt, response
                    if key in indexed and indexed[key] != row:
                        indexed[key] = None  # A visible assertion cannot disambiguate hidden fixtures.
                    elif key not in indexed:
                        indexed[key] = row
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
    return sft_partition(document) == 'train' and gsm8k_reason(document, record) is None


def keep_tinygsm(document, record=None):
    return sft_partition(document) == 'train' and tinygsm_reason(document, record) is None


def keep_tinygsm_fitted_pool(document, record=None):
    """Build the pool before the fixed-split, train-only parity repair."""
    return (sft_partition(document) == 'train'
            and tinygsm_reason(document, record, include_parity=False) is None)


def keep_mbpp(document, _record=None):
    if sft_partition(document) != 'train':
        return False
    rows = _approved_mbpp_rows(None)
    if rows is None:
        raise RuntimeError('Reviewed MBPP requires locally cached, checksum-pinned train, prompt and validation shards')
    return _mbpp_join_reason(document, rows) is None
