"""SFT holdout/staff partitioning, lexical family hashing, and TinyGSM AST entry parsing."""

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
_HOLDOUT_SALT = b"cs433:data-v1:external-sft:2026-12-03\0"
_HOLDOUT_CUTOFF = (1 << 64) // 20  # Reserve 5% of family buckets, not 5% of rows.
_PYTHON_MATH_PREFIX = render_python_math_question("")
_MBPP_TEST_MARKER = render_mbpp_question("", [])
_STAFF_EXCLUDE_FILE = _ROOT / "nanochat" / "rl_exclude.json"
_NUMBER_SLOT = re.compile(r"(?<!\w)(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\w)")
_SUBJECT = re.compile(r"\b([a-z]+)(?=\s+(?:has|had|owns|earned|bought|sold|spent|received|needs)\b)")
_WORD = re.compile(r"\b[a-z]+\b")
_PRONOUNS = frozenset({"he", "she", "it", "they", "you", "we", "who", "someone", "everyone"})
_FENCE = re.compile(r"```([^\r\n]*)\r?\n(.*?)```", re.DOTALL)


@cache
def _staff_exclusions() -> frozenset[str]:
    """Load the union of staff-excluded catalog doc_keys from `nanochat/rl_exclude.json`."""
    with _STAFF_EXCLUDE_FILE.open(encoding="utf-8") as stream:
        sources = json.load(stream)["sources"]
    return frozenset(key for keys in sources.values() for key in keys)


def problem_identity(prompt: str) -> str:
    """Normalized problem text independent of catalog wrappers, answers, or alias names."""
    text = prompt.removeprefix(_PYTHON_MATH_PREFIX).partition(_MBPP_TEST_MARKER)[0]
    return " ".join(normalize("NFC", text).casefold().split())


def _family(question: str) -> str:
    if not _NUMBER_SLOT.search(question):
        return question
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
    return (message["content"] for message in document["messages"] if message["role"] == "user")


def _reserved(family: str) -> bool:
    digest = sha256(_HOLDOUT_SALT + family.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") < _HOLDOUT_CUTOFF


def _partition(document: dict[str, Any], key: str) -> str:
    if key in _staff_exclusions():
        return "staff_excluded"
    return "holdout" if any(_reserved(problem_family(prompt)) for prompt in _prompts(document)) else "train"


def sft_partition(document: dict[str, Any]) -> str:
    """Classify an SFT conversation as `staff_excluded`, `holdout`, or `train`."""
    return _partition(document, doc_key(document))


def _parse(source: str, mode: str = "exec") -> ast.AST | None:
    try:
        return ast.parse(source, mode=mode)
    except (SyntaxError, ValueError, RecursionError):
        return None


def _first_python(answer: str) -> str | None:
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
    """Parse and compile-check a TinyGSM `solution()` entry function without executing it."""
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
    if len(args.posonlyargs) + len(args.args) > len(args.defaults) or any(d is None for d in args.kw_defaults):
        return None
    if not _has_numeric_return_shape(fn):
        return None
    try:
        compile(tree, "<catalog>", "exec", dont_inherit=True)
    except (SyntaxError, ValueError, RecursionError):
        return None
    return source, len(tree.body) == 1, fn
