"""
Held-out SFT conversations for the validation bpb of scripts/chat_sft.py.

The validation mixture takes the held-out rows (val.jsonl) of the sources in the same shares as
the training mixture, counting repeats and fractional epochs, so the bpb weighs each source as
training does. A source without held-out rows is left out; with none at all, the first training
rows serve as a proxy, which is a training-set bpb.
"""

from collections import Counter
from pathlib import Path

from tasks.common import TaskMixture
from tasks.customjson import CustomJSON
from tasks.registry import TaskView


def _alias(task):
    """Return the source name of a task: the folder of its jsonl file."""
    while isinstance(task, TaskView):
        task = task.task
    return Path(task.filepath).parent.name


def _training_proxy(train, validation):
    """Return the validation mixture if it is already a proxy, else the first training rows."""
    if len(validation.tasks) == 1 and isinstance(validation.tasks[0], TaskView) and len(validation):
        return validation
    first = next(task for task in train.tasks if len(task))
    return TaskMixture([TaskView(first, 0, min(500, len(first)))])


def _apportion(supported, available):
    """Split the held-out rows among the sources in proportion to their training rows."""
    # Largest-remainder apportionment keeps the total number of held-out rows. A source with
    # too few held-out rows repeats them; rows are never borrowed from training.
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
    """Return (validation mixture, held-out rows per source, training rows without holdout)."""
    train_rows = Counter()
    for task in train.tasks:
        train_rows[_alias(task)] += len(task)

    # build_sft_mixture supplies the held-out files, or a TaskView of training rows as a proxy
    available = {_alias(task): task for task in validation.tasks
                 if isinstance(task, CustomJSON) and len(task)}
    supported = {alias: n for alias, n in train_rows.items() if n and alias in available}
    missing = sum(train_rows.values()) - sum(supported.values())
    if supported:
        matched, counts = _apportion(supported, available)
    else:
        matched, counts = _training_proxy(train, validation), {}

    if len(matched) < world_size:
        source = ("Matched internal validation" if counts
                  else "No internal holdout; the training-set proxy")
        raise ValueError(f"{source} has {len(matched):,} rows; "
                         f"need at least one row per rank ({world_size:,})")
    return matched, counts, missing
