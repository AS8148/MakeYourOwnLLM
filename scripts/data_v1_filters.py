"""Split SFT conversations into train, holdout and staff-excluded parts, and parse TinyGSM entries.

Every SFT filter named in `configs/data/final_sft_stageC.json` first calls `sft_partition`, and
keeps a conversation only when it returns `"train"`:

- `"staff_excluded"`: its catalog `doc_key` is in `nanochat/rl_exclude.json` (overlaps evaluation).
- `"holdout"`: the problem's lexical family falls in a salted 5% of hash buckets. Grouping by
  family (numbers and named actors replaced by slots) keeps paraphrases of one problem on the
  same side, so the holdout can be used to study generalisation without near-duplicates in
  training. The salt and cutoff are fixed: changing a byte changes which rows are trained on.
- `"train"`: everything else.

`_tiny_entry` parses (never runs) the `solution()` function of a TinyGSM answer; the TinyGSM
filters in `scripts/data_audit/` build on it.
"""

from __future__ import annotations

import ast
import json
import re
from functools import cache
from hashlib import sha256
from pathlib import Path
from typing import Any
from unicodedata import normalize

from nanochat.datapipe import doc_key
from tasks.eval_suite import render_mbpp_question, render_python_math_question

_ROOT = Path(__file__).resolve().parents[1]
# Fixed salt of the family hash; it decides which rows are held out, so its bytes never change.
_HOLDOUT_SALT = b"cs433:data-v1:external-sft:2026-12-03\0"
_HOLDOUT_CUTOFF = (1 << 64) // 20  # Reserve 5% of family buckets, not 5% of rows.
# Catalog prompt wrappers, removed so one problem has one identity in every SFT format.
_PYTHON_MATH_PREFIX = render_python_math_question("")
_MBPP_TEST_MARKER = render_mbpp_question("", [])
# Course file with the doc_keys of problems that overlap the evaluation pools (written by staff).
_STAFF_EXCLUDE_FILE = _ROOT / "nanochat" / "rl_exclude.json"
# A number written as digits, with optional thousands commas and decimals.
_NUMBER_SLOT = re.compile(r"(?<!\w)(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\w)")
# A named subject in an explicit quantity clause; its first group is the name.
_SUBJECT = re.compile(
    r"\b([a-z]+)(?=\s+(?:has|had|owns|earned|bought|sold|spent|received|needs)\b)"
)
# A lowercase word, the unit replaced when a subject becomes an actor slot.
_WORD = re.compile(r"\b[a-z]+\b")
# Subjects that are pronouns stay in the text: they are not actor names.
_PRONOUNS = frozenset({"he", "she", "it", "they", "you", "we", "who", "someone", "everyone"})
# First fenced code block of an answer: (language tag, code).
_FENCE = re.compile(r"```([^\r\n]*)\r?\n(.*?)```", re.DOTALL)


@cache
def _staff_exclusions() -> frozenset[str]:
    """Load the union of staff-excluded catalog doc_keys from `nanochat/rl_exclude.json`."""
    with _STAFF_EXCLUDE_FILE.open(encoding="utf-8") as stream:
        sources = json.load(stream)["sources"]
    # The catalog doc_key has no registry namespace: apply the staff union to all SFT aliases.
    return frozenset(key for keys in sources.values() for key in keys)


def problem_identity(prompt: str) -> str:
    """Normalized problem text independent of catalog wrappers, answers, or alias names."""
    text = prompt.removeprefix(_PYTHON_MATH_PREFIX).partition(_MBPP_TEST_MARKER)[0]
    return " ".join(normalize("NFC", text).casefold().split())


def _family(question: str) -> str:
    """Replace numbers by `<number>` and named subjects by `<actorN>` in a normalized question."""
    if not _NUMBER_SLOT.search(question):
        return question
    # Only parameterize subjects in explicit quantity-clause surface forms.
    # Number the slots in order of introduction to preserve co-references.
    subjects: dict[str, str] = {}
    for match in _SUBJECT.finditer(question):
        subject = match[1]
        if subject not in _PRONOUNS and subject not in subjects:
            subjects[subject] = f"<actor{len(subjects)}>"
    if subjects:
        question = _WORD.sub(lambda match: subjects.get(match[0], match[0]), question)
    return _NUMBER_SLOT.sub("<number>", question)


def problem_family(prompt: str) -> str:
    """Return a deterministic lexical slot template for family-level holdout bucketing."""
    return _family(problem_identity(prompt))


def _prompts(document: dict[str, Any]) -> Any:
    """Yield the text of every user turn of a conversation."""
    return (message["content"] for message in document["messages"] if message["role"] == "user")


def _reserved(family: str) -> bool:
    """True when the salted hash of a problem family falls in the reserved 5% of buckets."""
    digest = sha256(_HOLDOUT_SALT + family.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") < _HOLDOUT_CUTOFF


def _partition(document: dict[str, Any], key: str) -> str:
    """Return `staff_excluded`, `holdout` or `train` for a conversation with catalog key `key`."""
    if key in _staff_exclusions():
        return "staff_excluded"
    # Catalog SFT sources have one user turn; checking every user turn also keeps a reserved
    # problem out of a multi-turn conversation.
    return (
        "holdout"
        if any(_reserved(problem_family(prompt)) for prompt in _prompts(document))
        else "train"
    )


def sft_partition(document: dict[str, Any]) -> str:
    """Classify an SFT conversation as `staff_excluded`, `holdout`, or `train`."""
    return _partition(document, doc_key(document))


def _parse(source: str, mode: str = "exec") -> ast.AST | None:
    """Parse Python source, or return None when it does not parse."""
    try:
        return ast.parse(source, mode=mode)
    except (SyntaxError, ValueError, RecursionError):
        return None


def _first_python(answer: str) -> str | None:
    """Return the first Python code block of an answer, the whole answer if it has no fence."""
    if "```" not in answer:
        return answer
    block = _FENCE.search(answer)
    if block and block[1].strip().casefold() in {"", "py", "python"}:
        return block[2]
    return None


def _function_nodes(fn: ast.FunctionDef) -> Any:
    """Traverse the function's own body without descending into nested definitions."""
    stack: list[ast.AST] = list(fn.body)
    while stack:
        node = stack.pop()
        yield node
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            stack.extend(ast.iter_child_nodes(node))


def _has_numeric_return_shape(fn: ast.FunctionDef) -> bool:
    """True when the function never yields and returns at least one possibly numeric value."""
    seen = False
    for node in _function_nodes(fn):
        if isinstance(node, (ast.Yield, ast.YieldFrom)):
            return False
        if isinstance(node, ast.Return) and node.value is not None:
            if isinstance(node.value, ast.Constant):
                seen |= type(node.value.value) in (int, float)
            else:
                seen |= not isinstance(node.value, (ast.List, ast.Tuple, ast.Set, ast.Dict))
    return seen


def _tiny_entry(answer: str) -> tuple[str, bool, ast.FunctionDef] | None:
    """Return (source, is the only statement, function) for a valid TinyGSM `solution()` entry.

    The entry must be the single `def solution` of the first code block, callable without
    arguments, never yield, return a possibly numeric value and compile. Nothing is executed.
    """
    source = _first_python(answer)
    tree = _parse(source) if source is not None else None
    if tree is None or not isinstance(tree, ast.Module):
        return None
    entries = [
        stmt
        for stmt in tree.body
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == "solution"
    ]
    if len(entries) != 1 or not isinstance(entries[0], ast.FunctionDef):
        return None
    fn = entries[0]
    args = fn.args
    if len(args.posonlyargs) + len(args.args) > len(args.defaults) or any(
        d is None for d in args.kw_defaults
    ):
        return None
    if not _has_numeric_return_shape(fn):
        return None
    try:
        # ast.parse accepts non-compilable forms such as break outside a loop.
        # Compile the entire module, without running the resulting code.
        compile(tree, "<catalog>", "exec", dont_inherit=True)
    except (SyntaxError, ValueError, RecursionError):
        return None
    return source, len(tree.body) == 1, fn
