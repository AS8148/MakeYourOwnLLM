"""Find exact MBPP code/assertion families before the official local split."""

import ast
import json
import re
from collections import defaultdict
from functools import cache
from pathlib import Path

import pyarrow.parquet as pq

from tasks.mbpp import MBPP

_TEST_SEPARATOR = "\nYour code should pass this test:\n"
_FENCE = "```python\n"
_END_FENCE = "\n```"
_COUNT_PROSE = re.compile(r"Write a (?:python )?function to count (?:the )?number of [A-Za-z \t-]+\.")


def _intent(prompt):
    question, separator, _ = prompt.partition(_TEST_SEPARATOR)
    if not separator:
        return None
    if _COUNT_PROSE.fullmatch(question):
        return " ".join(question.split()).replace("count the number of ", "count number of ")
    return question


def _family_key(prompt, reference):
    if not reference.startswith(_FENCE) or not reference.endswith(_END_FENCE):
        return None
    test = prompt.partition(_TEST_SEPARATOR)[2]
    try:
        assertion = ast.parse(test).body
        implementation = ast.parse(reference[len(_FENCE):-len(_END_FENCE)], type_comments=True)
    except (SyntaxError, ValueError, RecursionError):
        return None
    if len(assertion) != 1 or not isinstance(statement := assertion[0], ast.Assert) or statement.msg is not None:
        return None
    test = statement.test
    if not (isinstance(test, ast.Compare) and len(test.ops) == 1 and isinstance(test.ops[0], ast.Eq)):
        return None
    call = test.left
    if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
        return None
    try:
        for arg in call.args:
            ast.literal_eval(arg)
        for arg in call.keywords:
            if arg.arg is None:
                return None
            ast.literal_eval(arg.value)
        ast.literal_eval(test.comparators[0])
    except (ValueError, SyntaxError, TypeError, RecursionError):
        return None
    return ast.dump(statement), ast.dump(implementation)


@cache
def duplicate_documents(base_dir):
    """One small prepass over complete approved caches; never call a dataset loader that can fetch."""
    from scripts.data_audit.sft_filters import keep_mbpp_reference_v8

    root = Path(base_dir) / "task_data" / "google-research-datasets--mbpp" / "full"
    task = MBPP.__new__(MBPP)
    by_intent = defaultdict(list)
    for split in ("train", "prompt", "validation"):
        folder = root / split
        filenames = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
        if not filenames or len(set(filenames)) != len(filenames):
            raise ValueError(f"invalid MBPP cache manifest: {folder}")
        for filename in filenames:
            if Path(filename).name != filename or not filename.endswith(".parquet"):
                raise ValueError(f"invalid MBPP cache shard: {filename}")
            shard = pq.ParquetFile(folder / filename)
            for batch in shard.iter_batches(batch_size=128, columns=["text", "code", "test_list"]):
                for row in batch.to_pylist():
                    task.rows = (row,)
                    document = task.get_example(0)
                    if not keep_mbpp_reference_v8(document, document):
                        continue
                    user, assistant = document["messages"]
                    prompt, reference = user["content"], assistant["content"]
                    if (intent := _intent(prompt)) is not None:
                        by_intent[intent].append((prompt, reference))

    rejected = set()
    for group in by_intent.values():
        if len(group) < 2:
            continue
        representatives = {}
        for pair in group:
            if (key := _family_key(*pair)) is not None and representatives.setdefault(key, pair) != pair:
                rejected.add(pair)
    return frozenset(rejected)
