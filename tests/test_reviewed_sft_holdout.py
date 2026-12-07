from hashlib import sha256

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from nanochat.datapipe import doc_key
from scripts.data_audit.reviewed_sft_holdout import (
    _dataset, _original_marks, _repair, _Rendered, _scan_originals, _trace_batches, canonical,
)
from tasks.eval_suite import render_python_math_question
from tasks.metamath import MetaMathQA


def _digest(value):
    return sha256(canonical(value)).hexdigest()


def test_raw_training_parent_triggers_typed_overlap_without_crossing_lexically(tmp_path):
    old_q = "Ada has 3 apples. Bea has 2 apples. How many apples do Ada and Bea have in total?"
    parent = "Bea has 2 apples. Ada has 3 apples. How many apples do Ada and Bea have in total?"
    raw = {"query": "Find the total from the example above.", "response": "The answer is: 5",
           "type": "GSM_Rephrased", "original_question": parent}
    path = tmp_path / "00000.parquet"
    pq.write_table(pa.Table.from_pylist([raw]), path)
    task = MetaMathQA.__new__(MetaMathQA)
    task.rows = [raw]
    train = task.get_example(0)
    key = doc_key(train)
    inventory = {"metamathqa/train/00000.parquet": ("metamathqa", "train", path, sha256(path.read_bytes()).hexdigest())}
    _, train_marks, parents = _scan_originals(inventory, set(), {"metamathqa": {key: {bytes.fromhex(_digest(train))}}})

    hold = {"messages": [{"role": "user", "content": render_python_math_question(old_q)},
                         {"role": "assistant", "content": "```python\ndef solution():\n    return 5\n```"}]}
    loc = ("tinygsm/train/00000.parquet", 0)
    hold_key = doc_key(hold)
    hold_marks = frozenset(_original_marks(hold_key, bytes.fromhex(_digest(hold)), hold, "tinygsm", {"question": old_q}))
    assert parents == 1
    assert {name for name, _ in hold_marks & train_marks} == {"closed_typed_task"}
    with pytest.raises(ValueError, match="crosses training at slot 0: closed_typed_task"):
        _repair([loc], [loc], [], {loc: (hold, old_q, hold_key, hold_marks)}, train_marks,
                None, 4, [], set(), None)


def test_stock_key_without_unchanged_raw_document_join_is_rejected(tmp_path):
    raw = {"query": "A question?", "response": "The answer is: 5",
           "type": "GSM_Rephrased", "original_question": "The parent question?"}
    path = tmp_path / "00000.parquet"
    pq.write_table(pa.Table.from_pylist([raw]), path)
    task = MetaMathQA.__new__(MetaMathQA)
    task.rows = [raw]
    # Whitespace-normalized stock key matches, but this is not the exact rendered original.
    original = task.get_example(0)
    altered = task.get_example(0)
    altered["messages"][0]["content"] += " "
    assert doc_key(original) == doc_key(altered)
    inventory = {"metamathqa/train/00000.parquet": ("metamathqa", "train", path, sha256(path.read_bytes()).hexdigest())}
    with pytest.raises(ValueError, match="did not join unchanged raw documents"):
        _scan_originals(inventory, set(), {"metamathqa": {doc_key(altered): {bytes.fromhex(_digest(altered))}}})


def test_paid_denominator_is_not_the_dataset_denominator():
    panel = [_Rendered([0, 1, 2, 3, 0], [0, 0, 1, 1, 0], "unsupported", "linear"),
             _Rendered([0, 1, 4, 4, 0], [0, 0, 1, 1, 0], "unsupported", "linear")]
    widths = [0, 1, 0, 5, 2]
    paid = {"scored_targets": 2, "positive_byte_targets": 1, "target_bytes": 5}
    batch = {"rank": 0, "step": 0, "rows": [[0]], "inputs_sha256": _digest([[0, 1, 2, 3]]),
             "targets_sha256": _digest([[-1, 2, 3, -1]])}
    trace = {"world_size": 1, "eval_steps": 1, "microbatch": 1, "batches": [batch], "denominator": paid}

    dataset = _dataset(panel, widths)
    result = _trace_batches(trace, panel, 4, 0, widths)
    assert dataset["target_bytes"] == 9
    assert result["paid_denominator"] == paid
    assert result["distinct_paid_originals"] == 1
    assert not result["all_dataset_originals_paid_once"]

    with pytest.raises(ValueError, match="denominator does not match the paid tensors"):
        _trace_batches(trace | {"denominator": {key: dataset[key] for key in paid}}, panel, 4, 0, widths)
    with pytest.raises(ValueError, match="tensors disagree with repaired original membership"):
        _trace_batches(trace | {"batches": [batch | {"rows": [[1]]}]}, panel, 4, 0, widths)
