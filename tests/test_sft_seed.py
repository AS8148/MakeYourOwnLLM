"""
Behaviour of --seed in SFT (tasks/registry.py): the order of the training conversations, on tiny
hand-written SFT sources in a temporary NANOCHAT_BASE_DIR.
"""

import json
import os
import random
from collections import Counter

import pytest

from nanochat.datapipe import source_root
from tasks.registry import build_sft_mixture

MIXTURE = "alpha:2,beta:0.5"  # alpha twice, then the first 3 of the 7 beta conversations


def write_source(name, num_train, num_val):
    """Write a built SFT source whose conversations are named '<name> <split> <row>'."""
    directory = source_root(name, "sft")
    os.makedirs(directory, exist_ok=True)
    for split, count in (("train", num_train), ("val", num_val)):
        with open(os.path.join(directory, f"{split}.jsonl"), "w", encoding="utf-8") as f:
            for row in range(count):
                f.write(json.dumps({"question": f"{name} {split} {row}", "answer": "42"}) + "\n")
    with open(os.path.join(directory, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump({"name": name, "kind": "sft", "fingerprint": "hand-written"}, f)


@pytest.fixture(autouse=True)
def sources(tmp_path, monkeypatch):
    """The sources alpha and beta in a temporary NANOCHAT_BASE_DIR."""
    monkeypatch.setenv("NANOCHAT_BASE_DIR", str(tmp_path))
    write_source("alpha", num_train=5, num_val=2)
    write_source("beta", num_train=7, num_val=3)


def questions(task):
    """The first message of every conversation of the task, in task order."""
    return [task[i]["messages"][0]["content"] for i in range(len(task))]


def test_starter_seed_keeps_the_task_mixture_order():
    # TaskMixture concatenates its tasks and visits them in random.Random(42) order
    concatenated = [f"alpha train {row}" for row in range(5)] * 2
    concatenated += [f"beta train {row}" for row in range(3)]
    order = list(range(len(concatenated)))
    random.Random(42).shuffle(order)
    expected = [concatenated[i] for i in order]
    assert questions(build_sft_mixture(MIXTURE)[0]) == expected
    assert questions(build_sft_mixture(MIXTURE, seed=42)[0]) == expected


def test_other_seed_reorders_the_same_conversations():
    starter = questions(build_sft_mixture(MIXTURE)[0])
    seeded = questions(build_sft_mixture(MIXTURE, seed=3)[0])
    assert seeded != starter
    assert Counter(seeded) == Counter(starter)
    assert questions(build_sft_mixture(MIXTURE, seed=3)[0]) == seeded


@pytest.mark.parametrize("seed", [42, 1, 2, 3])
def test_fractional_epoch_selects_the_same_rows_for_every_seed(seed):
    beta = [q for q in questions(build_sft_mixture(MIXTURE, seed=seed)[0]) if q.startswith("beta")]
    assert sorted(beta) == ["beta train 0", "beta train 1", "beta train 2"]


def test_validation_mixture_does_not_depend_on_the_seed():
    val = questions(build_sft_mixture(MIXTURE)[1])
    assert questions(build_sft_mixture(MIXTURE, seed=3)[1]) == val
