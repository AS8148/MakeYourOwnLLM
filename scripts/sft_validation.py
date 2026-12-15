"""Match native SFT validation conversation shares to its training roster."""
from collections import Counter
from pathlib import Path

from tasks.common import TaskMixture
from tasks.customjson import CustomJSON
from tasks.registry import TaskView


def _alias(task):
    while isinstance(task, TaskView):
        task = task.task
    return Path(task.filepath).parent.name


def _training_proxy(train, validation):
    if len(validation.tasks) == 1 and isinstance(validation.tasks[0], TaskView) and len(validation):
        return validation
    first = next(task for task in train.tasks if len(task))
    return TaskMixture([TaskView(first, 0, min(500, len(first)))])


def _apportion(supported, available):
    # Largest-remainder apportionment preserves the holdout roster size. Repeat
    # shorter held-out lanes if necessary, never borrow rows from training.
    size = sum(len(available[alias]) for alias in supported)
    total = sum(supported.values())
    shares = {alias: divmod(size * n, total) for alias, n in supported.items()}
    counts = {alias: share[0] for alias, share in shares.items()}
    extra = size - sum(counts.values())
    for alias in sorted(shares, key=lambda alias: (-shares[alias][1], alias))[:extra]:
        counts[alias] += 1
    tasks = []
    for alias, count in counts.items():
        task = available[alias]
        passes, tail = divmod(count, len(task))
        tasks.extend([task] * passes)
        if tail:
            tasks.append(TaskView(task, 0, tail))
    return TaskMixture(tasks), counts


def match_validation(train, validation, *, world_size=1):
    """Match held-out rows to training occurrence shares, including repeats and prefixes."""
    train_rows = Counter()
    for task in train.tasks:
        train_rows[_alias(task)] += len(task)

    # The builders supply canonical holdouts or a native TaskView training proxy.
    available = {_alias(task): task for task in validation.tasks if isinstance(task, CustomJSON) and len(task)}
    supported = {alias: n for alias, n in train_rows.items() if n and alias in available}
    missing = sum(train_rows.values()) - sum(supported.values())
    if supported:
        matched, counts = _apportion(supported, available)
    else:
        matched, counts = _training_proxy(train, validation), {}

    if len(matched) < world_size:
        source = 'Matched internal validation' if counts else 'No internal holdout; the training-set proxy'
        raise ValueError(f'{source} has {len(matched):,} rows; need at least one row per rank ({world_size:,})')
    return matched, counts, missing
