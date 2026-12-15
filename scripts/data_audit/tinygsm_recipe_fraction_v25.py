"""Exact nonintegral recipe partition of the approved TinyGSM source."""

from functools import lru_cache

import pyarrow.parquet as pq

from nanochat.common import get_base_dir
from scripts.data_audit.tinygsm_cohort_v22 import (
    _has_ellipsis_stub,
    keep_recipe_cohort_v22,
)
from scripts.data_audit.tinygsm_delivery import keep_family_broad_recipe_v20
from scripts.data_audit.tinygsm_families import _identity, _raw_path
from scripts.data_audit.tinygsm_verified import (
    _dyadic_contract,
    _has_exact_dyadic_reference,
)
from tasks.tinygsm import TinyGSM


def _recipe_contract(question):
    contract = _dyadic_contract(question)
    return contract if contract and contract[0][1] == "recipe" else None


@lru_cache(maxsize=1)
def _first_exact_recipes(path):
    """First agreeing native representative of each ordered ingredient/batch key."""
    identity = _identity(path)
    winners = {}
    task = TinyGSM.__new__(TinyGSM)
    with pq.ParquetFile(path) as source:
        for group in range(source.num_row_groups):
            questions = source.read_row_group(group, columns=["question"], use_threads=False).column(0)
            matches = []
            for row in range(len(questions)):
                if contract := _recipe_contract(questions[row].as_py()):
                    key, expected = contract
                    if key not in winners:
                        matches.append((row, key, expected))
            if not matches:
                continue
            task.table = source.read_row_group(group, columns=["question", "code"], use_threads=False)
            for row, key, expected in matches:
                if key in winners:
                    continue
                doc = task.get_example(row)
                user, assistant = doc["messages"]
                prompt, response = user["content"], assistant["content"]
                if (_has_exact_dyadic_reference(response, expected)
                        and keep_family_broad_recipe_v20(doc, doc)
                        and not _has_ellipsis_stub(prompt.partition("\n")[2], response)):
                    winners[key] = (prompt, response)
    if _identity(path) != identity:
        raise RuntimeError(f"TinyGSM shard changed during exact recipe selection: {path}")
    return winners


def _recipe_winner(prompt):
    if contract := _recipe_contract(prompt.partition("\n")[2]):
        return _first_exact_recipes(_raw_path(get_base_dir())).get(contract[0])
    return None


def keep_fraction_recipe_v25(document, record):
    """Admit only the earliest agreeing unmodified original of each proved key."""
    user, assistant = document["messages"]
    prompt = user["content"]
    return _recipe_winner(prompt) == (prompt, assistant["content"])


def keep_broad_recipe_v25(document, record):
    """Keep the frozen recipe cohort outside families elected to the proof lane."""
    return (keep_recipe_cohort_v22(document, record)
            and _recipe_winner(document["messages"][0]["content"]) is None)
