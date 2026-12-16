"""The TinyGSM SFT filter: train side, clean answer, known return value, Qwen allowlist.

`keep_tinygsm_qwen_selected` (named in `configs/data/final_sft_stageC.json`, re-exported by
`reviewed_sft_clean`) keeps a TinyGSM conversation when its doc_key is in the allowlist named by
`CS433_TINYGSM_ALLOWLIST` and `keep_tinygsm_clean_pool` accepts it: train side of
`sft_partition`, no static defect found by `reviewed_sft.tinygsm_reason`, no paid-amount
contradiction, no template leak, at most `MAX_SFT_BPE_TOKENS` tokens, and a finite return value
of `solution()` (read statically, from the execution cache, or by running it in the sandbox).
"""

from __future__ import annotations

import ast
import math
import re
from fractions import Fraction
from typing import Any

from nanochat.datapipe import doc_key
from nanochat.execution import execute_code
from scripts.data_audit._sft_clean_io import (
    MAX_SFT_BPE_TOKENS,
    _check_env_allowlist,
    _facade,
    _load_env_exec_cache,
    rendered_sft_token_length,
)
from scripts.data_audit._tinygsm_static import (
    PY_CLOSE,
    PY_OPEN,
    extract_dual_static_return,
)
from scripts.data_audit.reviewed_sft import _TINY_PREFIX, tinygsm_reason
from scripts.data_audit.tinygsm_paid_domain import paid_domain_contradiction
from scripts.data_v1_filters import _tiny_entry, sft_partition

# A solution with none of these nodes computes nothing: it returns a hard-coded answer.
_TINYGSM_COMPUTE_NODES = (ast.BinOp, ast.AugAssign, ast.Call, ast.UnaryOp, ast.Compare)
# Template text left in the code by the generator instead of a real computation.
_TINYGSM_PLACEHOLDER_LEAK_RE = re.compile(
    r"(?i)(?:#\s*replace\s+\w+|actual\s+program\s+result|replace\s+0\s+with\s+actual)"
)
# A question that starts with 'Student: <number>' carries a leaked dialogue prefix.
_TINYGSM_STUDENT_PREFIX_RE = re.compile(r"(?i)^\s*student\s*:\s*\d")
# Short result names that are normal even in well-named code.
_TINYGSM_BOILERPLATE_RETURN_VARS = frozenset({"result", "answer", "ans"})


def execute_tinygsm_solution(response: str, *, timeout: float = 3.0) -> Fraction | None:
    """Execute `float(solution())` in nanochat's sandbox; return exact finite Fraction or None."""
    if not isinstance(response, str) or not (
        response.startswith(PY_OPEN) and response.endswith(PY_CLOSE)
    ):
        return None
    src = response[len(PY_OPEN) : -len(PY_CLOSE)]
    harness = (
        src + "\n"
        "import math\n"
        "try:\n"
        "    _v = solution()\n"
        "    _f = float(_v)\n"
        "    print('__OK__:' + repr(_f) if math.isfinite(_f) else '__ERR__:nonfinite')\n"
        "except Exception:\n"
        "    print('__ERR__:exc')\n"
    )
    res = execute_code(harness, timeout=timeout)
    if not res.success or res.timeout or res.memory_exceeded:
        return None
    for line in reversed([ln.strip() for ln in res.stdout.splitlines() if ln.strip()]):
        if line.startswith("__OK__:"):
            raw = line[len("__OK__:") :]
            try:
                fval = float(raw)
                if not math.isfinite(fval):
                    return None
                return Fraction(raw)
            except (ValueError, ZeroDivisionError):
                return None
        if line.startswith("__ERR__:"):
            return None
    return None


def extract_tinygsm_return(
    response: str,
    *,
    exec_return_map: dict[str, Fraction] | None = None,
    doc_key_hex: str | None = None,
    allow_live_exec: bool = False,
    timeout: float = 3.0,
) -> tuple[Fraction | None, str]:
    """Return (value, how it was found) for the answer's `solution()`, or (None, 'exec_fail')."""
    r_static = _facade("extract_dual_static_return", extract_dual_static_return)(response)
    if r_static is not None:
        return r_static, "static"
    if exec_return_map is not None and doc_key_hex is not None:
        if doc_key_hex in exec_return_map:
            return exec_return_map[doc_key_hex], "sandbox_exec"
        if not allow_live_exec:
            return None, "exec_fail"
    if allow_live_exec:
        r_exec = execute_tinygsm_solution(response, timeout=timeout)
        if r_exec is not None:
            return r_exec, "sandbox_exec"
    return None, "exec_fail"


def tinygsm_hygiene_defect_reason(question: str, response: str) -> str | None:
    """Return deterministic 0-FLOP TinyGSM hygiene defect category, or None if clean."""
    if isinstance(question, str) and _TINYGSM_STUDENT_PREFIX_RE.search(question):
        return "student_prefix_leak"
    if isinstance(response, str) and _TINYGSM_PLACEHOLDER_LEAK_RE.search(response):
        return "placeholder_template_leak"
    entry = _tiny_entry(response) if isinstance(response, str) else None
    if entry is not None:
        _, _, fn = entry
        if not any(isinstance(node, _TINYGSM_COMPUTE_NODES) for node in ast.walk(fn)):
            return "zero_op"
    return None


def tinygsm_has_cryptic_single_letter_vars(response: str) -> bool:
    """True when every variable `solution()` assigns (result names aside) has one letter."""
    entry = _tiny_entry(response) if isinstance(response, str) else None
    if entry is None:
        return False
    _, _, fn = entry
    assigned = {
        node.id
        for node in ast.walk(fn)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    }
    non_boilerplate = assigned - _TINYGSM_BOILERPLATE_RETURN_VARS
    return bool(non_boilerplate) and all(len(name) == 1 for name in non_boilerplate)


def _keep_tinygsm_clean_pool_with_return(
    document: dict[str, Any],
    record: dict[str, Any] | None = None,
) -> tuple[bool, Fraction | None, bool]:
    """Apply the TinyGSM quality checks; return (kept, return value, value read statically)."""
    if sft_partition(document) != "train":
        return False, None, False
    if tinygsm_reason(document, record, include_parity=True) is not None:
        return False, None, False
    prompt = document["messages"][0]["content"]
    resp = document["messages"][1]["content"]
    question = prompt.removeprefix(_TINY_PREFIX).strip()
    if not question:
        return False, None, False
    if paid_domain_contradiction(question, resp) is not None:
        return False, None, False
    if tinygsm_hygiene_defect_reason(question, resp) is not None:
        return False, None, False
    if (
        _facade("rendered_sft_token_length", rendered_sft_token_length)(document)
        > MAX_SFT_BPE_TOKENS
    ):
        return False, None, False
    r_static = _facade("extract_dual_static_return", extract_dual_static_return)(resp)
    if r_static is not None:
        return True, r_static, True
    exec_map = _load_env_exec_cache()
    if exec_map is not None:
        val = exec_map.get(doc_key(document))
        return (val is not None), val, False
    val = execute_tinygsm_solution(resp)
    return (val is not None), val, False


def keep_tinygsm_clean_pool(document: dict[str, Any], record: dict[str, Any] | None = None) -> bool:
    """Keep a train-side TinyGSM row that passes every quality check and returns a finite value."""
    ok, _, _ = _keep_tinygsm_clean_pool_with_return(document, record)
    return ok


def keep_tinygsm_qwen_selected(
    document: dict[str, Any], record: dict[str, Any] | None = None
) -> bool:
    """Keep a TinyGSM row that is in the Qwen allowlist and in the clean pool."""
    return _check_env_allowlist(
        document, "CS433_TINYGSM_ALLOWLIST", "CS433_TINYGSM_ALLOWLIST_SHA256"
    ) and keep_tinygsm_clean_pool(document, record)
