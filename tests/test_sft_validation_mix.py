import json
from collections import Counter
from types import SimpleNamespace

import pytest

from scripts.sft_validation import match_validation
from tasks.common import TaskMixture
from tasks.customjson import CustomJSON
from tasks.registry import TaskView


def _task(root, alias, split, rows):
    path = root / alias / (split + '.jsonl')
    path.parent.mkdir(exist_ok=True)
    path.write_text(''.join(json.dumps({'question': f'{alias}:{split}:{i}', 'answer': 'x'}) + '\n'
                            for i in range(rows)))
    return CustomJSON(path)


def _seen(mixture):
    return Counter(mixture[i]['messages'][0]['content'].rsplit(':', 1)[0] for i in range(len(mixture)))


def test_validation_matches_repeated_and_fractional_train_rosters(tmp_path):
    a = _task(tmp_path, 'worked', 'train', 4)
    b = _task(tmp_path, 'other', 'train', 100)
    c = _task(tmp_path, 'supplement', 'train', 2)
    validation = TaskMixture([_task(tmp_path, 'worked', 'val', 5),
                              _task(tmp_path, 'other', 'val', 5)])
    train = TaskMixture([a, a, TaskView(b, 0, 2), c])
    result, counts, missing = match_validation(train, validation)
    assert counts == {'worked': 8, 'other': 2}
    assert missing == 2
    assert _seen(result) == {'worked:val': 8, 'other:val': 2}


def test_compact_views_use_eligible_not_parent_weights(tmp_path):
    validation = TaskMixture([_task(tmp_path, 'a', 'val', 4), _task(tmp_path, 'b', 'val', 6)])
    view = SimpleNamespace(metadata={'sources': {'a': {'eligible_occurrences': 1, 'parent_train_rows': 100},
                                                'b': {'eligible_occurrences': 3, 'parent_train_rows': 100}}})
    result, counts, missing = match_validation(None, validation, view=view)
    assert counts == {'a': 3, 'b': 7}
    assert not missing
    assert _seen(result) == {'a:val': 3, 'b:val': 7}


def test_train_proxy_is_not_counted_as_holdout(tmp_path):
    train = _task(tmp_path, 'singleton', 'train', 1)
    proxy = TaskMixture([TaskView(train, 0, 1)])
    result, counts, missing = match_validation(TaskMixture([train]), proxy)
    assert counts == {}
    assert missing == 1
    assert _seen(result) == {'singleton:train': 1}


def test_empty_and_unused_holdouts_are_not_evaluated_as_a_proxy(tmp_path):
    train = _task(tmp_path, 'active', 'train', 3)
    validation = TaskMixture([_task(tmp_path, 'active', 'val', 0),
                              _task(tmp_path, 'unused', 'val', 5)])
    result, counts, missing = match_validation(TaskMixture([train]), validation)
    assert counts == {}
    assert missing == 3
    assert _seen(result) == {'active:train': 3}


def test_view_without_eligible_holdout_never_uses_train(tmp_path):
    validation = TaskMixture([_task(tmp_path, 'inactive', 'val', 3)])
    view = SimpleNamespace(metadata={'sources': {'inactive': {'eligible_occurrences': 0},
                                                'active': {'eligible_occurrences': 1}}})
    with pytest.raises(ValueError, match='No internal holdout.*train fallback is not allowed'):
        match_validation(None, validation, view=view)


def test_rank_guard_counts_matched_rows_not_all_canonical_holdouts(tmp_path):
    train = TaskMixture([_task(tmp_path, 'active', 'train', 3)])
    validation = TaskMixture([_task(tmp_path, 'active', 'val', 1),
                              _task(tmp_path, 'unused', 'val', 5)])
    result, counts, missing = match_validation(train, validation, world_size=1)
    assert counts == {'active': 1}
    assert missing == 0
    assert _seen(result) == {'active:val': 1}
    with pytest.raises(ValueError, match='Matched internal validation has 1 rows; need at least one row per rank'):
        match_validation(train, validation, world_size=2)


def test_training_proxy_too_small_for_all_ranks_is_not_used(tmp_path):
    train = _task(tmp_path, 'active', 'train', 1)
    proxy = TaskMixture([TaskView(train, 0, 1)])
    with pytest.raises(ValueError, match='No internal holdout; the training-set proxy has 1 rows'):
        match_validation(TaskMixture([train]), proxy, world_size=2)
