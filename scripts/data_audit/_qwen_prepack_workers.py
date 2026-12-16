"""Multiprocessing helpers of the Qwen check suites and candidate builders, and two control tables.

The helpers run candidate programs in the sandbox of `nanochat.execution` (Python code from
SmolTalk and Magicoder, TinyGSM solutions) in worker processes, so that the check suites and
candidate pools of `qwen_prepack_cli` can be built in parallel.

`AUDITED_SMOLTALK_CLEAN_POSITIVE_INDICES` and `AUDITED_MAGICODER_CLEAN_POSITIVE_INDICES` are the
positions, in the candidate pools, of the rows used as clean positive controls of the Python
check suite (rows read line by line when the suite was built). They only decide which rows the
check suite uses to measure Qwen's false rejections; they do not select training data.
"""

from __future__ import annotations

import ast
from typing import Any

from nanochat.execution import execute_code

# Line-by-line audited spotless non-MBPP clean_positive benchmark controls (0/100 defects;
# every row ALSO passes all general structural/behavioral checks: >=2-3 distinct prompt
# asserts/examples,
# >=2 distinct outputs, non-stub, non-docstring-only, boundary-safe, and mutation-killed).
# Note: used only to curate the frozen check benchmark; training filters remain general.
AUDITED_SMOLTALK_CLEAN_POSITIVE_INDICES: frozenset[int] = frozenset(
    {
        308,
        942,
        998,
        1976,
        2071,
        2281,
        2363,
        2597,
        2868,
        3006,
        3758,
        4305,
        4788,
        5025,
        5354,
        6123,
        6261,
        6993,
        7072,
        7346,
        7959,
        8643,
        8828,
        10103,
        10196,
        11461,
        11694,
        11820,
        12197,
        12651,
        13055,
        13361,
        14150,
        14614,
        14630,
        15448,
        15748,
        16298,
        16684,
        16707,
        17383,
        17707,
        17721,
        17766,
        17964,
        18885,
        19058,
        19063,
        19473,
        20401,
    }
)
AUDITED_MAGICODER_CLEAN_POSITIVE_INDICES: frozenset[int] = frozenset(
    {
        459,
        1008,
        1295,
        1607,
        1998,
        2238,
        2858,
        3026,
        3090,
        3415,
        3449,
        5716,
        6278,
        6313,
        6366,
        8816,
        9353,
        10813,
        11712,
        12395,
        12720,
        13429,
        13952,
        16805,
        17663,
        17876,
        18683,
        19419,
        20492,
        21066,
        21154,
        21193,
        21318,
        21524,
        21824,
        22612,
        23108,
        23851,
        23870,
        24506,
        25836,
        27645,
        27783,
        28029,
        31991,
        33331,
        33661,
        33761,
        36456,
        36713,
        37236,
    }
)


def _exec_snippet_worker(item: tuple[str, str]) -> tuple[str, bool]:
    """Run a Python snippet in the sandbox; True if it runs cleanly."""
    from scripts.data_audit.reviewed_sft_clean import sandbox_verify_python_snippet

    key, code = item
    return key, sandbox_verify_python_snippet(code, timeout=3.0)


def _detect_bug_worker(item: tuple[str, str]) -> tuple[str, dict[str, Any] | None]:
    """Look for a runtime error inside the functions of a snippet (sandboxed)."""
    from scripts.data_audit.reviewed_sft_clean import detect_in_function_runtime_bug

    key, code = item
    return key, detect_in_function_runtime_bug(code, timeout=3.0)


def _exec_prompt_harness_worker(item: tuple[str, str, str]) -> tuple[str, bool]:
    """Run a program followed by its test harness in the sandbox; True if it passes."""
    key, code, harness = item
    res = execute_code(code.rstrip() + "\n\n" + harness + "\n", timeout=3.0)
    return key, bool(res.success and not res.timeout and not res.memory_exceeded)


def _has_pass_stub_def(code: str) -> bool:
    """True if the code does not parse or has a function whose body is only `pass` or `...`."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return True
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            stmts = [
                s
                for s in n.body
                if not (
                    isinstance(s, ast.Expr)
                    and isinstance(s.value, ast.Constant)
                    and isinstance(s.value.value, str)
                )
            ]
            if not stmts or all(
                isinstance(s, ast.Pass)
                or (
                    isinstance(s, ast.Expr)
                    and isinstance(s.value, ast.Constant)
                    and s.value.value is Ellipsis
                )
                for s in stmts
            ):
                return True
    return False


def _is_clean_in_fn_bug(code: str, prompt: str, bug: dict[str, Any] | None) -> bool:
    """General deterministic filter for unambiguous in-function implementation bugs visible in
    `(problem, stripped_code)`.

    Excludes:
      - Prompt-assumed placeholder `pass`/`...` stub functions (e.g. `mag_18219`, `mag_37863`)
      - Caller-input-dependent regex `NoneType.group` misses
      - `inspect.getframeinfo`/`getsource`/`getsourcelines` calls that fail purely inside
      `exec('<cand>')`
      - `RecursionError` / `MemoryError` triggered purely by large top-level demo literals (`>=500`
      / `>=10,000`)
      - Top-level demo caller-type/arity mismatches (`dict` passed to attribute-access `opt`, `list`
      passed to
        `str` concat, prompt's own truncated example string missing a namedtuple field, or
        prompt-copied helper).
    Includes genuine in-function `TypeError`, `AttributeError`, `UnboundLocalError`,
    `RecursionError`,
    `MemoryError`, `ZeroDivisionError`, `re.error`, `ast.literal_eval` `SyntaxError`, and
    unpacking/substring `ValueError`.
    """
    if not bug:
        return False
    exc = bug.get("exc", "")
    msg = bug.get("msg", "")
    fn_name = bug.get("fn_name", "")
    if exc == "AttributeError" and "has no attribute 'group'" in msg:
        return False
    if _has_pass_stub_def(code):
        return False
    if any(
        k in code for k in ("inspect.getframeinfo", "inspect.getsource", "inspect.getsourcelines")
    ):
        return False
    if (
        fn_name
        and f"def {fn_name}(" in prompt
        and exc == "AttributeError"
        and "has no attribute 'value'" in msg
    ):
        return False
    if exc == "TypeError" and "missing " in msg and "required positional argument" in msg:
        return False
    if exc == "TypeError" and 'can only concatenate str (not "list")' in msg:
        return False
    if exc == "AttributeError" and "'dict' object has no attribute" in msg:
        return False
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return False
    if exc in ("RecursionError", "MemoryError"):
        limit = 500 if exc == "RecursionError" else 10_000
        for node in tree.body:
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                for sub in ast.walk(node):
                    if (
                        isinstance(sub, ast.Constant)
                        and type(sub.value) is int
                        and sub.value >= limit
                    ):
                        return False
    if exc in (
        "TypeError",
        "AttributeError",
        "UnboundLocalError",
        "RecursionError",
        "MemoryError",
        "ZeroDivisionError",
        "error",  # re.error
    ):
        return True
    if exc == "SyntaxError" and "ast.literal_eval" in code:
        return True
    return exc == "ValueError" and (
        "too many values to unpack" in msg or "substring not found" in msg
    )


def _exec_tinygsm_worker(item: tuple[str, str]) -> tuple[str, str | None]:
    """Execute a TinyGSM solution in the sandbox and return its value as a string."""
    from scripts.data_audit.reviewed_sft_clean import execute_tinygsm_solution

    dk, resp = item
    val = execute_tinygsm_solution(resp, timeout=3.0)
    if val is None:
        return dk, None
    return dk, (
        str(val.numerator) if val.denominator == 1 else f"{val.numerator}/{val.denominator}"
    )


def _prescan_raw_tinygsm_chunk(chunk: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Parallel full-shard prescan keeping every semantic reject, domain reject, proved-correct, and
    pi control."""
    from scripts.data_audit._tinygsm_static import _unbound_pi_comparison
    from scripts.data_audit.qwen_tinygsm_check import (
        SEMANTIC_REJECT_REASONS,
        _is_natural_proved_correct,
    )
    from scripts.data_audit.reviewed_sft import _TINY_PREFIX, tinygsm_reason
    from scripts.data_audit.tinygsm_paid_domain import paid_domain_contradiction
    from scripts.data_v1_filters import sft_partition

    kept: list[dict[str, Any]] = []
    for doc in chunk:
        if sft_partition(doc) != "train":
            continue
        prompt = doc["messages"][0]["content"]
        resp = doc["messages"][1]["content"]
        question = (prompt.removeprefix(_TINY_PREFIX)).strip()
        if not question or "def solution(" in question or "```python" in question:
            continue
        reason = tinygsm_reason(doc, include_parity=True)
        if reason is not None:
            if reason in SEMANTIC_REJECT_REASONS:
                kept.append(doc)
            continue
        if paid_domain_contradiction(question, resp) is not None:
            kept.append(doc)
            continue
        if _unbound_pi_comparison(question):
            kept.append(doc)
            continue
        if _is_natural_proved_correct(question, resp) is not None:
            kept.append(doc)
    return kept
