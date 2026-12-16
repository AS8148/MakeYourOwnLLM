"""
SFT mixtures over SFT sources built by the standard data pipeline (python -m scripts.prepare_data --config ...).

An SFT mixture is a comma-separated list of "<source>:<epochs>", e.g.
    "gsm8k:4,mbpp:8,tinygsm:1,smoltalk:1,my_sft:2"
where every <source> is declared in the "sft" section of your data config (a dataset of the catalog, see
scripts/prepare_data.py) and built into $NANOCHAT_BASE_DIR/data/sft/<source>/{train,val}.jsonl (+ manifest.json).
Epochs can be fractional: 0.1 means the first 10% of the (shuffled) source. Integer parts repeat the source.
Use "<source>:@<count>" to select an exact number of distinct source rows without replacement.
The training conversations are visited in a seeded random order (--data-seed of
scripts/chat_sft.py); the seed changes that order and the rows of "@<count>", never the rows that
a fractional epoch selects.
"""

import math
import os
import random

import numpy as np

from nanochat.datapipe import fingerprints, source_root
from tasks.common import Task, TaskMixture
from tasks.customjson import CustomJSON

# TaskMixture (tasks/common.py, the starter's file) visits its conversations in random.Random(42)
# order; the fixed task files import that file, so other seeds reorder the mixture here instead
DEFAULT_SFT_DATA_SEED = 42


class TaskView(Task):
    """A contiguous slice [start, stop) of another task."""

    def __init__(self, task, start=0, stop=None):
        super().__init__(start=start, stop=stop)
        self.task = task

    @property
    def eval_type(self):
        return self.task.eval_type

    def num_examples(self):
        return len(self.task)

    def get_example(self, index):
        return self.task[index]


class _IndexedTaskView(TaskView):
    """A subset selected by canonical row ordinal."""

    def __init__(self, task, indices):
        super().__init__(task, stop=len(indices))
        self.indices = indices

    def get_example(self, index):
        return self.task[int(self.indices[index])]


def _choose_rows(task, count, *, seed, name):
    """Return count distinct rows of task, drawn without replacement with a per-source seed."""
    size = len(task)
    if count > size:
        raise ValueError(f"SFT source {name!r} requests {count:,} distinct rows, "
                         f"but only {size:,} are available")
    if count == size:
        return task
    # Partial Fisher-Yates: every requested count is a prefix of the same
    # source-specific permutation, without allocating for the unselected tail.
    rng = random.Random(f"{seed}:{name}")
    swaps = {}
    indices = np.empty(count, dtype=np.int64)
    for i in range(count):
        j = rng.randrange(i, size)
        indices[i] = swaps.get(j, j)
        if j != i:
            swaps[j] = swaps.get(i, i)
        swaps.pop(i, None)
    return _IndexedTaskView(task, indices)


def build_task(name, kind="sft"):
    """Returns (train_task, val_task or None) for a built SFT source (or, with kind="rl", the RL problems)."""
    fingerprints([name], kind) # asserts that the source was built by the pipeline
    root = source_root(name, kind)
    val_path = os.path.join(root, "val.jsonl")
    return CustomJSON(os.path.join(root, "train.jsonl")), (CustomJSON(val_path) if os.path.exists(val_path) else None)


def parse_sft_mixture(spec):
    """Return (alias, weight) pairs: integer row counts or floating-point epochs."""
    parts = []
    seen, exact = set(), set()
    for part in spec.split(","):
        part = part.strip()
        name, _, suffix = part.rpartition(":")
        suffix = suffix.strip()
        if suffix.startswith("@") and ":" in part:
            count = suffix[1:]
            if not name or not (count.isascii() and count.isdecimal()):
                raise ValueError(f"Invalid exact SFT source {part!r}: "
                                 "expected alias:@COUNT (nonnegative integer)")
            weight = int(count)
            exact.add(name)
        else:
            try:
                weight = float(suffix)
            except ValueError:
                name, weight = part, 1.0
            name = name or part
            if not math.isfinite(weight) or weight < 0:
                raise ValueError(f"SFT source {name!r} epochs must be finite and nonnegative")
        if name in seen and name in exact:
            raise ValueError(f"Exact-count SFT source {name!r} must appear only once "
                             "in the mixture")
        seen.add(name)
        parts.append((name, weight))
    return parts


def mixture_sources(spec):
    """Source names of an SFT mixture spec."""
    return [name for name, _ in parse_sft_mixture(spec)]


def build_sft_mixture(spec, *, data_seed=DEFAULT_SFT_DATA_SEED):
    """
    Parse an SFT mixture spec. Returns (train TaskMixture, val TaskMixture, description).
    The training conversations are visited in random.Random(data_seed) order; the validation
    mixture does not depend on the seed.
    """
    train_tasks, val_tasks, desc = [], [], []
    for name, weight in parse_sft_mixture(spec):
        train, val = build_task(name)
        if isinstance(weight, int):
            if weight:
                train_tasks.append(_choose_rows(train, weight, seed=data_seed, name=name))
            desc.append(f"{name} @{weight:,} ({len(train):,} available)")
        else:
            full = int(weight)
            frac = weight - full
            train_tasks.extend([train] * full)
            if frac > 0:
                train_tasks.append(TaskView(train, 0, max(1, int(frac * len(train)))))
            desc.append(f"{name} x{weight:g} ({len(train):,} rows)")
        if val is not None:
            val_tasks.append(val)
    train_mixture = TaskMixture(train_tasks)
    if data_seed != DEFAULT_SFT_DATA_SEED:
        # Same shuffle as TaskMixture.__init__, with another seed
        order = list(range(train_mixture.num_conversations))
        random.Random(data_seed).shuffle(order)
        train_mixture.order = np.array(order, dtype=np.int64)
    if not len(train_mixture):
        raise ValueError("SFT mixture has no training rows")
    if val_tasks:
        val_mixture = TaskMixture(val_tasks)
    else:
        first = next(task for task in train_tasks if len(task))
        val_mixture = TaskMixture([TaskView(first, 0, min(500, len(first)))])
    return train_mixture, val_mixture, ", ".join(desc)
