"""Deterministic v2 SFT quality filters, sandbox verifiers, and Qwen allowlist/C_data hooks.

All predicates operate purely on approved catalog originals (zero generated text,
zero fixed course files modified). Designed for direct use in `scripts/prepare_data.py`
configs (`"filter": "scripts.data_audit.reviewed_sft_clean:<fn>"`) and for exact
`data_flops` (`C_data`) manifest reporting through `scripts/make_submission.py`.
"""

from __future__ import annotations

import ast
import builtins
import gzip
import io
import json
import math
import os
import re
import symtable
import sys
import tokenize
import warnings
from collections import defaultdict
from fractions import Fraction
from functools import cache
from hashlib import sha256
from pathlib import Path
from typing import Any

from nanochat.common import get_base_dir
from nanochat.datapipe import doc_key
from nanochat.execution import execute_code
from scripts.data_audit._qwen_snapshot_config import (
    REFERENCE_PRE_RUN_ACTIVE_PARAMS_QWEN4_35B_A3B as REFERENCE_PRE_RUN_ACTIVE_PARAMS_QWEN4_35B_A3B,
)
from scripts.data_audit._qwen_snapshot_config import (
    load_active_params_from_snapshot_config as load_active_params_from_snapshot_config,
)
from scripts.data_audit.qwen_tinygsm_check import (
    PY_CLOSE,
    PY_OPEN,
    extract_dual_static_return,
)
from scripts.data_audit.reviewed_pretrain import (
    _APPROXIMATE as _FM_APPROXIMATE,
)
from scripts.data_audit.reviewed_pretrain import (
    _EQUATION as _FM_EQUATION,
)
from scripts.data_audit.reviewed_pretrain import (
    _FRACTION as _FM_FRACTION,
)
from scripts.data_audit.reviewed_pretrain import (
    _LEFT_OPERATOR as _FM_LEFT_OPERATOR,
)
from scripts.data_audit.reviewed_pretrain import (
    _MATH_TRANSLATE as _FM_MATH_TRANSLATE,
)
from scripts.data_audit.reviewed_pretrain import (
    _RIGHT_BOUNDARY as _FM_RIGHT_BOUNDARY,
)
from scripts.data_audit.reviewed_pretrain import (
    _equation_agrees,
)
from scripts.data_audit.gsm8k_filters import _BINARY_OP, _FINAL_LABEL
from scripts.data_audit.reviewed_sft import _TINY_PREFIX, gsm8k_reason, keep_gsm8k, tinygsm_reason
from scripts.data_audit.sft import arithmetic as _sft_arithmetic
from scripts.data_audit.sft import number as _sft_number
from scripts.data_audit.tinygsm_paid_domain import paid_domain_contradiction
from scripts.data_v1_filters import _tiny_entry, sft_partition
from tasks.eval_suite import extract_math_answer, extract_program, math_answers_match

MAX_SFT_BPE_TOKENS = 1025  # seq_len (1024) + 1 BOS/target shift -> guarantees clipped_examples == 0
MAX_PYTHON_SYNTH_FIRST_BLOCK_BPE = 512  # matches fixed 512-token greedy evaluation solver
MAX_PYTHON_SYNTH_PRE_PROSE_BPE = 100  # caps verbose preamble chatter before ```python
MAX_METAMATH_PER_PARENT = 2  # covers all 6,859 distinct clean GSM8K parents at ~13.5K rows (0 FLOPs)
DEFAULT_OVERSUPPLIED_SFT_VAL_FRACTION = 0.003  # yields >=150 internal val rows for 8-GPU match_validation
_PYTHON_BUILTINS = frozenset(dir(builtins)) | frozenset({"__name__", "__doc__", "__file__", "__package__"})

_STDLIB_MODULES = frozenset(getattr(sys, "stdlib_module_names", ()) or ()) | frozenset({"typing_extensions"})
_IO_CALLS = frozenset({"open", "input"})
_DISALLOWED_PYTHON_SYNTH_CALLS = _IO_CALLS | frozenset({"eval", "exec", "sleep"})
_IO_AND_ENV_MODULES = frozenset({
    "os", "sys", "pathlib", "shutil", "subprocess", "socket", "urllib", "http",
    "requests", "sqlite3", "pickle", "glob", "io", "tempfile", "ctypes",
    "multiprocessing", "threading", "asyncio", "logging", "argparse", "getpass",
})
_DISALLOWED_PYTHON_SYNTH_MODULES = _IO_AND_ENV_MODULES | frozenset({
    "unittest", "time", "tkinter", "turtle", "curses", "_curses", "webbrowser",
})
_CONTROL_FLOW_NODES = (
    ast.If, ast.IfExp, ast.For, ast.AsyncFor, ast.While,
    ast.Try, ast.With, ast.AsyncWith,
    ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp,
)

# Prompts explicitly asking the assistant to write unit tests / test cases / assertions (misaligned with mbpp_easy
# AND incompatible with canonical strip_top_level_asserts() before Qwen audit). Carefully avoids false positives
# on prompts that *provide* a test case as input specification.
UNIT_TEST_WRITING_PROMPT_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:write|create|implement|add|provide|generate|design|build|develop|include|make|supply|construct)\s+"
    r"(?:a\s+few\s+|a\s+set\s+of\s+|additional\s+|more\s+|a\s+|some\s+|comprehensive\s+|complete\s+|thorough\s+|simple\s+|basic\s+|few\s+|several\s+|the\s+|your\s+own\s+)?"
    r"(?:python\s+)?(?:unit\s+tests?|test\s+cases?|test\s+suite|test\s+functions?|pytest\s+tests?|unittest(?:s)?|assertions?)\b"
    r"|\b(?:write|create|implement|add|define)\s+(?:a\s+|the\s+)?(?:python\s+)?(?:function\s+)?`?test_[a-zA-Z0-9_]+`?\b"
    r"|\b(?:write|create|implement)\s+(?:a\s+|the\s+)?(?:python\s+)?function\s+to\s+(?:test|verify)\b"
    r"|\b(?:using|with)\s+(?:the\s+)?(?:`?unittest`?|unittest\s+module|`?pytest`?)\b"
    r"|\bunittest\.TestCase\b"
    r"|\bTDD(?:-like)?\b"
    r"|\b(?:must|should)\s+(?:also\s+)?(?:have|include|contain)\s+(?:a\s+|some\s+|additional\s+)?(?:unit\s+tests?|test\s+cases?|test\s+suite|test\s+function|assertions?)\b"
    r"|\btest\s+(?:it|the\s+function|your\s+function|this\s+function)\s+(?:with|using)\s+(?:a\s+|some\s+)?(?:unit\s+tests?|test\s+cases?|test\s+function|assert(?:ion)?s?|unittest|pytest)\b"
    r")"
)

# Prompts whose primary task is writing/adding a docstring for an already-provided function
# (misaligned with MBPP function synthesis; avoids false positives on "Write a Python function... Include a docstring").
DOCSTRING_ONLY_PROMPT_RE = re.compile(
    r"(?i)(?:"
    r"^\s*(?:please\s+)?(?:write|add|create|generate|provide|complete)\s+"
    r"(?:a\s+|the\s+|an?\s+|detailed\s+|comprehensive\s+|multiline\s+|multi-line\s+|google-style\s+|numpy-style\s+|clear\s+)*"
    r"docstrings?\b"
    r"|your\s+task\s+is\s+to\s+(?:write|add|create|provide)\s+"
    r"(?:a\s+|the\s+|an?\s+|detailed\s+|comprehensive\s+|multiline\s+|multi-line\s+)*docstrings?\b"
    r")"
)

# Explicit GPT-3 arithmetic shapes (2-3 digit +/- or thousands-comma +/-, 2-digit *, or 1-digit compound),
# allowing optional currency `$` and thousands `,` separators.
ARITHMETIC_EQUATION_RE = re.compile(
    r"(?<!\d)(?:"
    r"\$?(?:\d{2,3}|\d{1,3},\d{3})\s*[+-]\s*\$?(?:\d{2,3}|\d{1,3},\d{3})"
    r"|\$?\d{2}\s*[*×x]\s*\$?\d{2}"
    r"|\$?\d\s*[+\-*×/÷]\s*\$?\d\s*[+\-*×/÷]\s*\$?\d"
    r")\s*=\s*-?\$?\d[\d,]*(?!\d)"
)
# Broader explicit arithmetic equation fallback (+,-,*,/,÷ with optional $, commas, decimals)
# used as tier-1 fallback per parent so MetaMathQA spans all ~6,859 clean GSM8K parents.
BROAD_ARITH_RE = re.compile(
    r"(?<!\d)\$?\d[\d,]*(?:\.\d+)?\s*[+\-*×x/÷]\s*\$?\d[\d,]*(?:\.\d+)?\s*=\s*-?\$?\d[\d,]*(?:\.\d+)?"
)

_TOKENIZER = None


def _get_tok():
    global _TOKENIZER
    if _TOKENIZER is None:
        from nanochat.tokenizer import get_tokenizer
        _TOKENIZER = get_tokenizer()
    return _TOKENIZER


def rendered_sft_token_length(document: dict[str, Any]) -> int:
    """Exact rendered token length under the fixed nanochat 32K BPE tokenizer."""
    ids, _ = _get_tok().render_conversation(document, max_tokens=None)
    return len(ids)


# ---------------------------------------------------------------------------
# 1. Snapshot-config-verified active parameter loading (re-exported from _qwen_snapshot_config)
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# 2. TinyGSM non-static sandbox execution + clean pool filter (0 FLOPs)
# ---------------------------------------------------------------------------

def execute_tinygsm_solution(response: str, *, timeout: float = 3.0) -> Fraction | None:
    """Execute `float(solution())` in nanochat's sandbox; return exact finite Fraction or None.

    Mirrors the exact grading/RL contract (`nanochat/rl.py:70-77` and `tasks/eval_suite.py`).
    """
    if not isinstance(response, str) or not (response.startswith(PY_OPEN) and response.endswith(PY_CLOSE)):
        return None
    src = response[len(PY_OPEN):-len(PY_CLOSE)]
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
            raw = line[len("__OK__:"):]
            try:
                fval = float(raw)
                if not math.isfinite(fval):
                    return None
                # Convert clean decimal repr (e.g. '71.25' or '12.0') via string -> Fraction
                return Fraction(raw)
            except (ValueError, ZeroDivisionError):
                return None
        if line.startswith("__ERR__:"):
            return None
    return None


TINYGSM_EXEC_CACHE_SHA256 = "e6f1f48fcfb4d22a00b4024e1b071e12a39c32a62a928ab8209375b138c482d2"


@cache
def _load_exec_cache(path_str: str, expected_sha256: str | None = None) -> dict[str, Fraction]:
    raw_bytes = Path(path_str).read_bytes()
    pin = expected_sha256
    if pin is None and Path(path_str).name == "tinygsm_exec_cache.json.gz":
        pin = TINYGSM_EXEC_CACHE_SHA256
    if pin is not None:
        if not isinstance(pin, str) or not pin.strip():
            raise ValueError(f"Exec cache SHA-256 pin must be non-empty for {path_str}")
        actual = sha256(raw_bytes).hexdigest()
        if actual != pin:
            raise ValueError(f"Exec cache SHA-256 mismatch for {path_str}: expected {pin}, got {actual}")
    if path_str.lower().endswith(".json.gz"):
        raw = json.loads(gzip.decompress(raw_bytes).decode("utf-8"))
    else:
        raw = json.loads(raw_bytes.decode("utf-8"))
    out: dict[str, Fraction] = {}
    for k, v in raw.items():
        try:
            fval = float(v)
            if math.isfinite(fval):
                out[k] = Fraction(str(v))
        except (ValueError, TypeError):
            continue
    return out


def _load_env_exec_cache() -> dict[str, Fraction] | None:
    """Load `CS433_TINYGSM_EXEC_CACHE` with fail-closed `CS433_TINYGSM_EXEC_CACHE_SHA256` verification."""
    cache_path = os.environ.get("CS433_TINYGSM_EXEC_CACHE")
    if not cache_path:
        return None
    sha_pin = os.environ.get("CS433_TINYGSM_EXEC_CACHE_SHA256", "")
    if not sha_pin:
        raise RuntimeError(
            "CS433_TINYGSM_EXEC_CACHE requires CS433_TINYGSM_EXEC_CACHE_SHA256 SHA-256 pin"
        )
    return _load_exec_cache(cache_path, expected_sha256=sha_pin)


def extract_tinygsm_return(
    response: str,
    *,
    exec_return_map: dict[str, Fraction] | None = None,
    doc_key_hex: str | None = None,
    allow_live_exec: bool = False,
    timeout: float = 3.0,
) -> tuple[Fraction | None, str]:
    """Return `(Fraction, source)` via dual static AST or sandbox execution, or `(None, 'exec_fail')`."""
    r_static = extract_dual_static_return(response)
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


_TINYGSM_COMPUTE_NODES = (ast.BinOp, ast.AugAssign, ast.Call, ast.UnaryOp, ast.Compare)
_TINYGSM_PLACEHOLDER_LEAK_RE = re.compile(
    r"(?i)(?:#\s*replace\s+\w+|actual\s+program\s+result|replace\s+0\s+with\s+actual)"
)
_TINYGSM_STUDENT_PREFIX_RE = re.compile(r"(?i)^\s*student\s*:\s*\d")
_TINYGSM_BOILERPLATE_RETURN_VARS = frozenset({"result", "answer", "ans"})


def tinygsm_hygiene_defect_reason(question: str, response: str) -> str | None:
    """Return deterministic 0-FLOP TinyGSM hygiene defect category, or None if clean.

    Catches three independent deterministic defects:
      1. `student_prefix_leak`: prompt-prefix leaks (`(?i)^\\s*student\\s*:\\s*\\d`, ~2,739 raw rows;
         deliberately requires trailing digit `\\d` because widening to `(?i)^\\s*student\\s*:` falsely
         drops 86,307 raw / 80,395 clean legitimate TinyGSM problems wrapped in `"Student: <problem>"`).
      2. `placeholder_template_leak`: `# replace XXX` / `actual program result` / `replace 0 with actual`
         template leaks (~260 rows, 89% in computing rows that pass `zero_op`).
      3. `zero_op`: `solution()` AST contains zero computation ops
         (`ast.BinOp | ast.AugAssign | ast.Call | ast.UnaryOp | ast.Compare` — catches ~1,670
         hardcoded-answer cheats that bypass `float(solution())` and fool blind Qwen corroboration;
         honestly note ~16% post-domain [4/25] trivial zero-math identity read rate among caught rows,
         which still carry zero `python_math` computational value).
    """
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
    """True iff `solution()` assigns >=1 non-boilerplate local variable and ALL are single-letter names.

    Used strictly as a length-neutral tie-breaker inside `select_tinygsm_prepack` (~1.17% of clean rows),
    preserving `stratum_tvd == 0.0` and exact token-length distribution (unlike comment prioritization).
    """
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
    """Single-pass deterministic TinyGSM pool filter returning `(ok, return_val, is_static)`.

    Runs `extract_dual_static_return(resp)` at most once per row and preserves fail-closed
    SHA-256 verification on `CS433_TINYGSM_EXEC_CACHE`.
    """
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
    if rendered_sft_token_length(document) > MAX_SFT_BPE_TOKENS:
        return False, None, False
    r_static = extract_dual_static_return(resp)
    if r_static is not None:
        return True, r_static, True
    exec_map = _load_env_exec_cache()
    if exec_map is not None:
        val = exec_map.get(doc_key(document))
        return (val is not None), val, False
    val = execute_tinygsm_solution(resp)
    return (val is not None), val, False


def keep_tinygsm_clean_pool(document: dict[str, Any], record: dict[str, Any] | None = None) -> bool:
    """Deterministic TinyGSM pool filter (0 FLOPs):

    Removes:
      1. Non-train partition (preserves 5% holdout + staff exclusions)
      2. Static interface + semantic defects (`tinygsm_reason(..., include_parity=True)`)
      3. Necessary domain contradictions (`paid_domain_contradiction` — 3,594 rows)
      4. Deterministic 0-FLOP hygiene defects (`student_prefix_leak`, `placeholder_template_leak`, `zero_op`)
      5. Over-context rows (`> 1,025` exact nanochat BPE tokens — 29 rows, guaranteeing 0 clipping)
      6. Non-static rows that fail `float(solution())` in `nanochat.execution` (6,292 crashing rows),
         while keeping all sandbox-verified finite-return complex Python rows.
    """
    ok, _, _ = _keep_tinygsm_clean_pool_with_return(document, record)
    return ok


# ---------------------------------------------------------------------------
# 3. SmolTalk & Magicoder pure-stdlib zero-I/O Python function-synthesis filters
# ---------------------------------------------------------------------------

def _is_main_guard(node: ast.AST) -> bool:
    if not isinstance(node, ast.If):
        return False
    try:
        return "__main__" in ast.unparse(node.test)
    except Exception:
        return False


def _is_zero_arg_callable(fn: ast.FunctionDef) -> bool:
    """True iff `fn()` can be invoked with zero positional or keyword arguments."""
    pos_count = len(fn.args.posonlyargs) + len(fn.args.args)
    if pos_count > len(fn.args.defaults):
        return False
    return not any(d is None for d in fn.args.kw_defaults)


def _is_test_func_with_assert(node: ast.AST) -> bool:
    """True iff node is a zero-arg callable `def test_*():` containing at least one assert."""
    return (
        isinstance(node, ast.FunctionDef)
        and "test" in node.name.lower()
        and _is_zero_arg_callable(node)
        and any(isinstance(x, ast.Assert) for x in ast.walk(node))
    )


def _is_unittest_testcase_class(node: ast.AST) -> bool:
    if not isinstance(node, ast.ClassDef):
        return False
    for base in node.bases:
        try:
            if "TestCase" in ast.unparse(base):
                return True
        except Exception:
            continue
    return False


def _find_undefined_free_globals(code: str) -> list[str]:
    """Detect undefined free globals & def-time annotation/default NameErrors via symtable."""
    try:
        st = symtable.symtable(code, "<snippet>", "exec")
    except (SyntaxError, ValueError):
        return ["<syntax_error>"]
    mod_defined = {
        s.get_name()
        for s in st.get_symbols()
        if s.is_assigned() or s.is_imported() or s.is_namespace()
    }
    undef: set[str] = set()

    def _walk(tbl: symtable.SymbolTable) -> None:
        for sym in tbl.get_symbols():
            name = sym.get_name()
            if (
                sym.is_global()
                and not sym.is_assigned()
                and not sym.is_imported()
                and name not in mod_defined
                and name not in _PYTHON_BUILTINS
            ):
                undef.add(name)
        for child in tbl.get_children():
            _walk(child)

    _walk(st)
    for sym in st.get_symbols():
        name = sym.get_name()
        if (
            sym.is_referenced()
            and not sym.is_assigned()
            and not sym.is_imported()
            and not sym.is_namespace()
            and name not in _PYTHON_BUILTINS
        ):
            undef.add(name)
    return sorted(undef)


def _strip_unittest_main_calls(body: list[ast.stmt]) -> list[ast.stmt]:
    """Remove bare `unittest.main(...)` calls so our explicit TestRunner controls exit status."""
    out: list[ast.stmt] = []
    for node in body:
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            try:
                if "unittest.main" in ast.unparse(node.value.func):
                    continue
            except Exception:
                pass
        elif _is_main_guard(node):
            cleaned_inner = _strip_unittest_main_calls(node.body)
            if cleaned_inner:
                out.append(ast.If(test=node.test, body=cleaned_inner, orelse=node.orelse))
            continue
        out.append(node)
    return out


_UNITTEST_RUNNER_SNIPPET = (
    "\nimport unittest as _cs433_ut\n"
    "_cs433_suite = _cs433_ut.TestSuite([\n"
    "    _cs433_ut.defaultTestLoader.loadTestsFromTestCase(_v)\n"
    "    for _v in list(globals().values())\n"
    "    if isinstance(_v, type) and issubclass(_v, _cs433_ut.TestCase) and _v is not _cs433_ut.TestCase\n"
    "])\n"
    "_cs433_res = _cs433_ut.TextTestRunner(verbosity=0).run(_cs433_suite)\n"
    "assert _cs433_res.wasSuccessful() and _cs433_res.testsRun > 0\n"
)


def extract_python_unit_test_harness(code: str) -> tuple[str, str] | None:
    """Split a Python snippet with REAL executable unit tests into `(solution_code, harness)`.

    Preserves exact execution order of interleaved setup + `assert` statements, ONLY auto-calls
    zero-argument `def test_*():` functions, and appends an explicit `unittest.TextTestRunner`
    check for `unittest.TestCase` subclasses (never falsely breaking parameterized test helpers
    or stateful assertion sequences!).
    """
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return None

    has_top_assert = any(isinstance(n, ast.Assert) for n in tree.body)
    has_zero_test_fn = any(_is_test_func_with_assert(n) for n in tree.body)
    param_test_fn_names = {
        n.name
        for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and "test" in n.name.lower()
        and not _is_zero_arg_callable(n)
        and any(isinstance(x, ast.Assert) for x in ast.walk(n))
    }
    top_called_names = {
        sub.func.id
        for n in tree.body
        if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        for sub in ast.walk(n)
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name)
    }
    has_called_param_test_fn = bool(param_test_fn_names & top_called_names)
    has_main_assert = any(
        _is_main_guard(n) and any(isinstance(x, ast.Assert) for x in ast.walk(n))
        for n in tree.body
    )
    has_unittest_tc = any(_is_unittest_testcase_class(n) for n in tree.body)
    if not (has_top_assert or has_zero_test_fn or has_called_param_test_fn or has_main_assert or has_unittest_tc):
        return None

    # Keep solution definitions (imports, non-test defs, non-TestCase classes) separate from
    # test/execution statements while preserving exact original top-level statement ordering
    # for all setup/assert/test statements.
    sol_body: list[ast.stmt] = []
    test_body: list[ast.stmt] = []
    zero_test_fn_names: list[str] = []
    called_in_tests: set[str] = set()

    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            sol_body.append(node)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if _is_test_func_with_assert(node):
                test_body.append(node)
                zero_test_fn_names.append(node.name)
            elif "test" in node.name.lower() and any(isinstance(x, ast.Assert) for x in ast.walk(node)):
                # Parameterized test helper: keep in test_body without auto-calling with 0 args.
                test_body.append(node)
            else:
                sol_body.append(node)
        elif isinstance(node, ast.ClassDef):
            if _is_unittest_testcase_class(node):
                test_body.append(node)
            else:
                sol_body.append(node)
        elif _is_main_guard(node):
            test_body.extend(_strip_unittest_main_calls(node.body))
        else:
            # Top-level setup assignments, asserts, helper calls stay in exact original order in test_body
            cleaned = _strip_unittest_main_calls([node])
            test_body.extend(cleaned)

    if not any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) for n in sol_body):
        return None
    if not test_body:
        return None

    for node in test_body:
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name):
                    called_in_tests.add(sub.func.id)

    try:
        sol_src = ast.unparse(ast.Module(body=sol_body, type_ignores=[]))
        harness = ast.unparse(ast.Module(body=test_body, type_ignores=[]))
    except Exception:
        return None

    for tfn in zero_test_fn_names:
        if tfn not in called_in_tests:
            harness += f"\n{tfn}()"
    if has_unittest_tc:
        harness += _UNITTEST_RUNNER_SNIPPET
    return sol_src, harness


_PROMPT_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_prompt_assert_harness(user_text: str, code: str) -> tuple[str, int] | None:
    """Extract self-contained prompt-specified `assert` harness preserving exact statement order.

    Returns `(harness_src, assert_count)` iff fenced code blocks in `user_text` contain at least
    one top-level `assert` calling a function defined in `code` AND the combined `code + harness`
    has zero undefined free globals. Used to construct independent, in-distribution clean positives
    for `python_synth_check` whose tests come from the problem specification rather than weak
    assistant self-generated asserts.
    """
    if not isinstance(user_text, str) or "assert " not in user_text:
        return None
    try:
        code_tree = ast.parse(code)
    except SyntaxError:
        return None
    def_names = {n.name for n in code_tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    if not def_names:
        return None
    ordered_stmts: list[str] = []
    assert_count = 0
    for m in _PROMPT_CODE_BLOCK_RE.finditer(user_text):
        blk = m.group(1)
        try:
            bt = ast.parse(blk)
        except SyntaxError:
            continue
        blk_stmts: list[str] = []
        blk_asserts = 0
        for node in bt.body:
            if isinstance(node, ast.Assert):
                called = {
                    sub.func.id
                    for sub in ast.walk(node)
                    if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name)
                }
                if called & def_names:
                    blk_stmts.append(ast.unparse(node))
                    blk_asserts += 1
            elif isinstance(node, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Import, ast.ImportFrom)):
                blk_stmts.append(ast.unparse(node))
        if blk_asserts > 0:
            ordered_stmts.extend(blk_stmts)
            assert_count += blk_asserts
    if assert_count == 0:
        return None
    harness = "\n".join(ordered_stmts)
    combined = code.rstrip() + "\n\n" + harness + "\n"
    if _find_undefined_free_globals(combined):
        return None
    return harness, assert_count


_PRINT_OUTPUT_LINE_RE = re.compile(
    r"^print\((.+)\)\s*#\s*(?:output|expected(?:\s+output)?|returns?)\s*:\s*(.+)$",
    re.I,
)


def extract_prompt_example_harness(user_text: str, code: str) -> tuple[str, int] | None:
    """Extract >=2 independent prompt-specified assertions from `assert`, `print(...) # Output:`, or doctests."""
    ext = extract_prompt_assert_harness(user_text, code)
    if ext is not None and ext[1] >= 2:
        return ext
    if not isinstance(user_text, str):
        return None
    try:
        code_tree = ast.parse(code)
    except SyntaxError:
        return None
    def_names = {n.name for n in code_tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    if not def_names:
        return None
    stmts: list[str] = []
    n_asserts = 0
    for m in _PROMPT_CODE_BLOCK_RE.finditer(user_text):
        lines = m.group(1).splitlines()
        # Reject any doctest block containing multi-line doctest continuation lines (`...`),
        # without falsely rejecting Python `def f(x): ...` Ellipsis stub blocks that have no `>>>`.
        has_doctest = any(ln.strip().startswith(">>>") for ln in lines)
        if has_doctest and any(ln.strip().startswith("... ") or ln.strip() == "..." for ln in lines):
            return None
        i = 0
        while i < len(lines):
            ln = lines[i].strip()
            pm = _PRINT_OUTPUT_LINE_RE.match(ln)
            if pm:
                expr, exp = pm.group(1).strip(), pm.group(2).strip()
                try:
                    et = ast.parse(expr, mode="eval")
                    ast.literal_eval(exp)
                    called = {s.func.id for s in ast.walk(et) if isinstance(s, ast.Call) and isinstance(s.func, ast.Name)}
                    if called & def_names:
                        stmts.append(f"assert ({expr}) == ({exp})")
                        n_asserts += 1
                except Exception:
                    pass
                i += 1
                continue
            if ln.startswith(">>>"):
                expr = ln[3:].strip()
                j = i + 1
                out_lines: list[str] = []
                while j < len(lines):
                    nxt = lines[j].strip()
                    if not nxt or nxt.startswith((">>>", "...")):
                        break
                    out_lines.append(nxt)
                    j += 1
                # Reject unparseable, missing-output, or multi-line-output doctest blocks
                # (e.g. exception/print + return pairs) rather than partially parsing.
                if not expr or len(out_lines) != 1:
                    return None
                exp = out_lines[0]
                try:
                    et = ast.parse(expr, mode="eval")
                    ast.literal_eval(exp)
                except Exception:
                    return None
                called = {s.func.id for s in ast.walk(et) if isinstance(s, ast.Call) and isinstance(s.func, ast.Name)}
                if called & def_names:
                    stmts.append(f"assert ({expr}) == ({exp})")
                    n_asserts += 1
                i = j
                continue
            i += 1
    if n_asserts < 2:
        return None
    harness = "\n".join(stmts)
    if _find_undefined_free_globals(code.rstrip() + "\n\n" + harness + "\n"):
        return None
    return harness, n_asserts


def has_diverse_test_harness(harness: str) -> bool:
    """Require >=2 syntactically distinct asserts AND >=2 distinct expected outputs (incl. True & False)."""
    try:
        tree = ast.parse(harness)
    except SyntaxError:
        return False
    asserts = [n for n in tree.body if isinstance(n, ast.Assert)]
    unique_tests = {ast.unparse(a.test) for a in asserts}
    if len(unique_tests) < 2:
        return False
    outcomes: set[str] = set()
    for a in asserts:
        t = a.test
        if isinstance(t, ast.Compare) and len(t.ops) == 1 and isinstance(t.ops[0], ast.Eq):
            outcomes.add(ast.unparse(t.comparators[0]))
        elif isinstance(t, ast.UnaryOp) and isinstance(t.op, ast.Not):
            outcomes.add("__BOOL_FALSE__")
        else:
            outcomes.add("__BOOL_TRUE__")
    return len(outcomes) >= 2


def analyze_python_synth_code(code: str) -> dict[str, Any] | None:
    """Statically analyze Python snippet for MBPP-style pure-stdlib function synthesis (0 FLOPs).

    Enforces:
      - Whole Python 3.10 `compile()` success
      - Pure stdlib, zero I/O/env modules or calls
      - Zero undefined free globals / def-time annotation NameErrors (via `symtable`)
      - At least one non-test top-level `def` containing `return` or `yield`
      - Accurate detection of executable unit tests (top-level assert, zero-arg `def test_*()`,
        `__main__` assert, or `unittest.TestCase` subclass).
    """
    if not isinstance(code, str) or not code.strip():
        return None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            tree = ast.parse(code)
            compile(tree, "<snippet>", "exec", dont_inherit=True)
        except (SyntaxError, ValueError, TypeError, RecursionError, MemoryError):
            return None
    top_defs = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    if not top_defs:
        return None
    non_test_defs = [
        n for n in top_defs
        if not ("test" in n.name.lower() and any(isinstance(x, ast.Assert) for x in ast.walk(n)))
    ]
    if not non_test_defs:
        return None
    has_return_or_yield = any(
        isinstance(sub, (ast.Return, ast.Yield, ast.YieldFrom))
        for fn in non_test_defs
        for sub in ast.walk(fn)
    )
    if not has_return_or_yield:
        return None
    if _find_undefined_free_globals(code):
        return None

    imports: set[str] = set()
    full_imports: set[str] = set()
    has_disallowed_call = False
    has_assert = False
    has_print = False
    has_cf = False
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name.split(".")[0])
                full_imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imports.add(node.module.split(".")[0])
                full_imports.add(node.module)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in _DISALLOWED_PYTHON_SYNTH_CALLS:
                    has_disallowed_call = True
                elif node.func.id == "print":
                    has_print = True
            elif isinstance(node.func, ast.Attribute) and node.func.attr == "sleep":
                has_disallowed_call = True
        elif isinstance(node, ast.Assert):
            has_assert = True
        elif isinstance(node, _CONTROL_FLOW_NODES):
            has_cf = True
    uses_mock = any(m == "mock" or m == "unittest.mock" or m.startswith("unittest.mock.") for m in full_imports)
    has_unittest_tc = any(_is_unittest_testcase_class(n) for n in tree.body)
    if (
        (imports - _STDLIB_MODULES)
        or (imports & _DISALLOWED_PYTHON_SYNTH_MODULES)
        or has_disallowed_call
        or uses_mock
        or has_unittest_tc
    ):
        return None
    test_fn_names = [n.name for n in tree.body if _is_test_func_with_assert(n)]
    param_test_fn_names = {
        n.name
        for n in tree.body
        if isinstance(n, ast.FunctionDef)
        and "test" in n.name.lower()
        and not _is_zero_arg_callable(n)
        and any(isinstance(x, ast.Assert) for x in ast.walk(n))
    }
    top_called_names = {
        sub.func.id
        for n in tree.body
        if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        for sub in ast.walk(n)
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name)
    }
    has_top_assert = any(isinstance(n, ast.Assert) for n in tree.body)
    has_main_assert = any(
        _is_main_guard(n) and any(isinstance(x, ast.Assert) for x in ast.walk(n))
        for n in tree.body
    )
    has_executable_assert = bool(
        has_top_assert
        or test_fn_names
        or (param_test_fn_names & top_called_names)
        or has_main_assert
    )
    has_top_level_call = any(
        not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom))
        and any(isinstance(sub, ast.Call) for sub in ast.walk(n))
        for n in tree.body
    )
    def_lines = sum((n.end_lineno - n.lineno + 1) for n in non_test_defs if getattr(n, "end_lineno", None))
    return {
        "num_top_defs": len(non_test_defs),
        "def_names": [n.name for n in non_test_defs],
        "def_lines": def_lines,
        "is_concise_le10": def_lines <= 10,
        "has_assert": has_assert,
        "has_executable_assert": has_executable_assert,
        "has_unittest_testcase": has_unittest_tc,
        "test_fn_names": test_fn_names,
        "has_print": has_print,
        "has_top_level_call": has_top_level_call,
        "has_control_flow": has_cf,
    }


def sandbox_verify_python_snippet(code: str, *, timeout: float = 3.0) -> bool:
    """Unified sandbox verifier for Python snippets with embedded tests/top-level calls.

    Executes the untouched snippet cleanly while:
      - Invoking any uncalled zero-argument `def test_*():` functions containing asserts
      - Executing `unittest.TestCase` subclasses via `unittest.TextTestRunner` (stripping bare
        `unittest.main()` calls so `sys.argv`/`SystemExit(0)` never causes false failures).
    Used identically by BOTH `keep_*_python_synth` filters AND benchmark natural-negative
    verification (zero filter-vs-verifier divergence!).
    """
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return False
    has_unittest_tc = any(_is_unittest_testcase_class(n) for n in tree.body)
    called_top = {
        sub.func.id
        for n in tree.body
        if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        for sub in ast.walk(n)
        if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name)
    }
    extra_calls = [
        f"{n.name}()"
        for n in tree.body
        if _is_test_func_with_assert(n) and n.name not in called_top
    ]
    if has_unittest_tc:
        cleaned_body = _strip_unittest_main_calls(tree.body)
        try:
            run_src = ast.unparse(ast.Module(body=cleaned_body, type_ignores=[]))
        except Exception:
            run_src = code
        if extra_calls:
            run_src = run_src.rstrip() + "\n\n" + "\n".join(extra_calls) + "\n"
        run_src = run_src.rstrip() + "\n" + _UNITTEST_RUNNER_SNIPPET
    else:
        run_src = code
        if extra_calls:
            run_src = code.rstrip() + "\n\n" + "\n".join(extra_calls) + "\n"
    res = execute_code(run_src, timeout=timeout)
    return bool(res.success and not res.timeout and not res.memory_exceeded)


def assistant_python_conciseness_ok(
    asst_text: str,
    *,
    max_first_block_bpe: int = MAX_PYTHON_SYNTH_FIRST_BLOCK_BPE,
    max_pre_prose_bpe: int = MAX_PYTHON_SYNTH_PRE_PROSE_BPE,
    tokenizer: Any = None,
) -> bool:
    """Enforce eval-compatible conciseness matching the fixed 512-token greedy solver.

    Requires:
      - Pre-code prose before the opening ` ```python ` fence <= `max_pre_prose_bpe` (100 BPE)
      - Full assistant prefix through closing ` ``` ` of the first Python block <= `max_first_block_bpe` (512 BPE).
    """
    start = asst_text.find("```python")
    if start < 0:
        return False
    end_fence = asst_text.find("```", start + 9)
    if end_fence < 0:
        return False
    tok = _get_tok() if tokenizer is None else tokenizer
    if start > 0 and len(tok.encode(asst_text[:start])) > max_pre_prose_bpe:
        return False
    return len(tok.encode(asst_text[: end_fence + 3])) <= max_first_block_bpe


_IN_FN_BUG_WRAPPER = """
import traceback as _tb, ast as _ast, json as _json
_src = {src!r}
_tree = _ast.parse(_src)
_raise_lines = {{n.lineno for n in _ast.walk(_tree) if isinstance(n, _ast.Raise)}}
_def_names = {{n.name for n in _ast.walk(_tree) if isinstance(n, (_ast.FunctionDef, _ast.AsyncFunctionDef))}}
try:
    exec(compile(_src, '<cand>', 'exec'), {{}})
    print('CS433_BUG_PROBE:' + _json.dumps({{'ok': True}}))
except Exception as _e:
    _frames = [f for f in _tb.extract_tb(_e.__traceback__) if f.filename == '<cand>']
    _last = _frames[-1] if _frames else None
    _in_fn = bool(_last and _last.name in _def_names)
    _explicit = bool(_last and _last.lineno in _raise_lines)
    print('CS433_BUG_PROBE:' + _json.dumps({{
        'ok': False,
        'exc': type(_e).__name__,
        'msg': str(_e)[:140],
        'in_fn': _in_fn,
        'fn_name': _last.name if _last else '',
        'explicit_raise': _explicit,
    }}))
"""

_NON_LOGIC_RUNTIME_EXCS = frozenset({
    "FileNotFoundError",
    "OSError",
    "ModuleNotFoundError",
    "NotImplementedError",
    "ImportError",
})


def detect_in_function_runtime_bug(code: str, *, timeout: float = 3.0) -> dict[str, Any] | None:
    """Detect an unhandled, non-explicit-`raise` runtime bug raised INSIDE a defined function body.

    Returns `{exc, msg, fn_name}` if the snippet crashes with an internal implementation bug
    (e.g. `UnboundLocalError`, `TypeError`, `AttributeError`, `RecursionError`, `MemoryError`,
    `ZeroDivisionError`, `re.error`) inside a `def`, excluding intentional `raise` input-validation
    statements and environment/I/O errors. Used to construct clean, non-corrupted natural negatives
    for `python_synth_check` without bad-test-with-good-code artifacts.
    """
    try:
        ast.parse(code)
    except (SyntaxError, ValueError):
        return None
    res = execute_code(_IN_FN_BUG_WRAPPER.format(src=code), timeout=timeout)
    if res.timeout or res.memory_exceeded:
        return None
    for ln in (res.stdout or "").splitlines():
        if ln.startswith("CS433_BUG_PROBE:"):
            try:
                info = json.loads(ln[len("CS433_BUG_PROBE:"):])
            except Exception:
                return None
            if (
                not info.get("ok")
                and info.get("in_fn")
                and not info.get("explicit_raise")
                and info.get("exc") not in _NON_LOGIC_RUNTIME_EXCS
            ):
                return {"exc": info["exc"], "fn_name": info["fn_name"], "msg": info["msg"]}
            return None
    return None


def is_unit_test_writing_prompt(user_text: str) -> bool:
    """True iff the user prompt explicitly asks the assistant to write unit tests / assertions."""
    return isinstance(user_text, str) and bool(UNIT_TEST_WRITING_PROMPT_RE.search(user_text))


def is_docstring_only_prompt(user_text: str) -> bool:
    """True iff the user prompt's primary task is writing/adding a docstring for an existing function."""
    return isinstance(user_text, str) and bool(DOCSTRING_ONLY_PROMPT_RE.search(user_text))


def is_trivial_constant_return_stub(code: str) -> bool:
    """True iff every non-test top-level def is a trivial stub (`return True/False/None` or `pass`/`...`)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    non_test_defs = [
        n for n in tree.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        and not ("test" in n.name.lower() and any(isinstance(x, ast.Assert) for x in ast.walk(n)))
    ]
    if not non_test_defs:
        return False
    for fn in non_test_defs:
        stmts = [
            s for s in fn.body
            if not (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and isinstance(s.value.value, str))
        ]
        if not stmts:
            continue
        if all(
            isinstance(s, ast.Pass)
            or (isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant) and s.value.value is Ellipsis)
            for s in stmts
        ):
            continue
        if len(stmts) == 1 and isinstance(stmts[0], ast.Return):
            val = stmts[0].value
            if val is None or (isinstance(val, ast.Constant) and (val.value is None or type(val.value) is bool)):
                continue
        return False
    return True


_PLACEHOLDER_STUB_COMMENT_RE = re.compile(
    r"(?i)(?:placeholder|\btodo\b|\bto\s+do\b|\bimplement\b|your\s+code\s+here)"
)
_CODE_FENCE_BLOCK_RE = re.compile(r"```[^\n]*\n[\s\S]*?```")


def has_comment_annotated_placeholder_stub(code: str) -> bool:
    """True iff any `def`/`async def` contains a `pass`/`...`/`NotImplementedError` stub with a placeholder `#` comment.

    Uses Python's `tokenize` module so ONLY actual `#` comments are inspected — NEVER matches
    `"TODO"` string literals inside task logic.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    comment_lines: dict[int, list[str]] = {}
    try:
        for tok in tokenize.generate_tokens(io.StringIO(code).readline):
            if tok.type == tokenize.COMMENT:
                comment_lines.setdefault(tok.start[0], []).append(tok.string)
    except (tokenize.TokenError, IndentationError):
        return False
    if not comment_lines:
        return False
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        has_stub_stmt = False
        for sub in ast.walk(node):
            if isinstance(sub, ast.Pass):
                has_stub_stmt = True
                break
            if isinstance(sub, ast.Expr) and isinstance(sub.value, ast.Constant) and sub.value.value is Ellipsis:
                has_stub_stmt = True
                break
            if isinstance(sub, ast.Raise) and sub.exc is not None:
                exc = sub.exc
                if (isinstance(exc, ast.Name) and exc.id == "NotImplementedError") or (
                    isinstance(exc, ast.Call)
                    and isinstance(exc.func, ast.Name)
                    and exc.func.id == "NotImplementedError"
                ):
                    has_stub_stmt = True
                    break
        if not has_stub_stmt:
            continue
        end_ln = getattr(node, "end_lineno", node.lineno) or node.lineno
        for ln in range(node.lineno, end_ln + 1):
            for ctext in comment_lines.get(ln, ()):
                if _PLACEHOLDER_STUB_COMMENT_RE.search(ctext):
                    return True
    return False


def has_top_level_trailing_print(code: str) -> bool:
    """True iff top-level code outside `def`/`async def`/`class` calls `print(...)`.

    Preserves legitimate `inner_print` inside function or class bodies.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for sub in ast.walk(stmt):
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == "print":
                return True
    return False


def is_multi_block_python_response(asst_text: str) -> bool:
    """True iff assistant markdown contains more than one fenced code block."""
    if not isinstance(asst_text, str):
        return False
    return len(_CODE_FENCE_BLOCK_RE.findall(asst_text)) > 1


def _python_synth_quality_ok(document: dict[str, Any]) -> bool:
    """Deterministic Python-synth quality predicate without train/holdout partitioning."""
    msgs = document.get("messages")
    if not isinstance(msgs, list) or len(msgs) != 2:
        return False
    if msgs[0].get("role") != "user" or msgs[1].get("role") != "assistant":
        return False
    user_text = msgs[0].get("content")
    asst_text = msgs[1].get("content")
    if not isinstance(user_text, str) or not isinstance(asst_text, str):
        return False
    if "```python" not in asst_text:
        return False
    if is_unit_test_writing_prompt(user_text) or is_docstring_only_prompt(user_text):
        return False
    code = extract_program(asst_text)
    if is_trivial_constant_return_stub(code):
        return False
    if has_comment_annotated_placeholder_stub(code):
        return False
    info = analyze_python_synth_code(code)
    if info is None:
        return False
    if not assistant_python_conciseness_ok(asst_text):
        return False
    if rendered_sft_token_length(document) > MAX_SFT_BPE_TOKENS:
        return False
    if info["has_executable_assert"] or info["has_top_level_call"]:
        return sandbox_verify_python_snippet(code)
    return True


def _keep_python_synth_common(document: dict[str, Any]) -> bool:
    msgs = document.get("messages")
    if not isinstance(msgs, list) or len(msgs) != 2:
        return False
    if msgs[0].get("role") != "user" or msgs[1].get("role") != "assistant":
        return False
    user_text = msgs[0].get("content")
    asst_text = msgs[1].get("content")
    if not isinstance(user_text, str) or not isinstance(asst_text, str):
        return False
    if "```python" not in asst_text:
        return False
    if sft_partition(document) != "train":
        return False
    return _python_synth_quality_ok(document)


def keep_smoltalk_python_synth(document: dict[str, Any], record: dict[str, Any] | None = None) -> bool:
    """100% deterministic messages-only filter extracting concise pure-stdlib Python `def` rows from SmolTalk.

    Recovers `self-oss-instruct` + clean algorithmic `openhermes-50k` Python `def` rows that pass
    Python 3.10 `compile()`, `symtable` undefined-global check, mandatory `return`/`yield`,
    eval-compatible conciseness (`<=512` BPE first block, `<=100` BPE pre-prose, `<=1,025` total),
    and unified sandbox execution on embedded unit tests (`assert`/`def test_*()`/`unittest.TestCase`)
    and top-level calls.
    """
    return _keep_python_synth_common(document)


def keep_magicoder_python_synth(document: dict[str, Any], record: dict[str, Any] | None = None) -> bool:
    """Deterministic Magicoder pure-stdlib zero-I/O Python `def` filter with sandbox purge of broken tests.

    Executes real embedded unit tests (including uncalled `def test_*()` functions) and top-level
    calls in `nanochat.execution`, deterministically purging failing snippets for 0 FLOPs before
    Qwen spec+logic selection.
    """
    return _keep_python_synth_common(document)


# ---------------------------------------------------------------------------
# 4. MetaMathQA parent-holdout-clean arithmetic filter (0 FLOPs)
# ---------------------------------------------------------------------------

_THOUSANDS_COMMA_RE = re.compile(r"(?<=\d),(?=\d{3}\b)")
_SIMPLE_DECIMAL_RE = re.compile(r"^[+-]?\d*\.(\d+)$")
_ASCII_MUL_RE = re.compile(r"(?<=[\d)])\s*[xX]\s*(?=[(.\d])")
_DOLLAR_NUM_RE = re.compile(r"\$(?=\d)")
_LEFT_RATIO_SKIP_RE = re.compile(
    r"(?i)(?:%\s*of|(?:\d+\s*/\s*\d+(?:th|st|nd|rd)?|half|third|quarter|fourth|fifth|percent)\s+of"
    r"|\b[a-zA-Z]\s*[*+\-/^]?|\))\s*$"
)
_VAR_ADJ_LEFT_RE = re.compile(r"[a-zA-Z)\]]\s*$")
_STACKED_DIV_RE = re.compile(r"\d+\s*/\s*\d+\s*/\s*\d+")


def _is_standard_decimal_rounding(candidate: str) -> bool:
    """True if a 2-sided equation `lhs = rhs_decimal` matches standard rounding (>=1 decimal or float64).

    For 1-decimal RHS (e.g. `12 / 6.67 = 1.8`, `(20 / 260) * 100 = 7.7`), only tolerates rounding
    when the exact LHS does NOT terminate at <=1 decimal place, so exact arithmetic errors remain caught.
    """
    parts = [p.strip() for p in candidate.split("=")]
    if len(parts) != 2:
        return False
    m_dec = _SIMPLE_DECIMAL_RE.match(parts[1])
    if not m_dec or len(m_dec.group(1)) < 1:
        return False
    decimals = len(m_dec.group(1))
    # Evaluate LHS via safe bounded AST arithmetic
    try:
        rhs_val = Fraction(parts[1])
        node = ast.parse(parts[0].replace("^", "**"), mode="eval").body
        def _eval(n: ast.AST) -> Fraction:
            if isinstance(n, ast.Constant) and type(n.value) in (int, float):
                return Fraction(str(n.value))
            if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
                v = _eval(n.operand)
                return v if isinstance(n.op, ast.UAdd) else -v
            if isinstance(n, ast.BinOp):
                lhs, rhs = _eval(n.left), _eval(n.right)
                if isinstance(n.op, ast.Add):
                    return lhs + rhs
                if isinstance(n.op, ast.Sub):
                    return lhs - rhs
                if isinstance(n.op, ast.Mult):
                    return lhs * rhs
                if isinstance(n.op, ast.Div):
                    return lhs / rhs
                if isinstance(n.op, ast.Pow) and rhs.denominator == 1 and 0 <= rhs <= 8:
                    return lhs ** int(rhs)
            raise ValueError
        lhs_val = _eval(node)
    except Exception:
        return False
    if decimals == 1 and (lhs_val * 10).denominator == 1:
        return False
    tol = Fraction(5, 10 ** (decimals + 1))  # exact 0.5 * 10^(-d) half-up/half-even rounding bound
    if abs(lhs_val - rhs_val) <= tol:
        return True
    try:
        return math.isclose(float(lhs_val), float(rhs_val), rel_tol=1e-12, abs_tol=1e-12)
    except (OverflowError, ValueError):
        return False


def _chain_agrees_with_rounding(candidate: str) -> bool:
    """True if a multi-equals chain (e.g. `4/3 * 2 = 8/3 = 2.67`) agrees at every adjacent step."""
    parts = [p.strip() for p in candidate.split("=")]
    if len(parts) < 3:
        return False
    for k in range(len(parts) - 1):
        pair = f"{parts[k]} = {parts[k + 1]}"
        try:
            a_k = _equation_agrees(pair)
        except (ValueError, ZeroDivisionError):
            a_k = False
        if not a_k and not _is_standard_decimal_rounding(pair):
            return False
    return True


def metamath_has_equation_error(resp: str) -> bool:
    """True iff `resp` contains a deterministic arithmetic equation hallucination.

    Normalizes ASCII `x` multiplication (`48 x 1/3 = 16`), strips `$` currency prefixes, skips
    percentage/fraction-of prefixes (`30% of 400 = 0.30 * 400 = 120`) and algebraic equation
    fragments (`6x + 12 - 12 = 66 - 12`), and cleanly tolerates standard >=2-decimal / float64
    rounding (`100/3 = 33.33`, `4/3 * 2 = 8/3 = 2.67`) so false positives stay near zero while
    genuine GPT-3.5 arithmetic hallucinations (`2/3 * 200 = 400`, `25 - (9 + 4 - 6) = 25 - 19 = 6`,
    `40 * 10 = 1200`) are deterministically purged.
    """
    if "=" not in resp:
        return False
    lines = resp.splitlines()
    for i, line in enumerate(lines):
        if "=" not in line:
            continue
        if _FM_APPROXIMATE.search(line) or (i > 0 and _FM_APPROXIMATE.search(lines[i - 1][-100:])):
            continue
        if "..." in line:
            continue
        cleaned = _THOUSANDS_COMMA_RE.sub("", line)
        cleaned = _ASCII_MUL_RE.sub(" * ", cleaned)
        cleaned = _DOLLAR_NUM_RE.sub("", cleaned)
        normalized = _FM_FRACTION.sub(r"(\1/\2)", cleaned.translate(_FM_MATH_TRANSLATE))
        for m in _FM_EQUATION.finditer(normalized):
            cand = m[0].rstrip(" .\t")
            if "=" not in cand or _FM_RIGHT_BOUNDARY.match(normalized, m.start() + len(cand)):
                continue
            prefix = normalized[:m.start()]
            pstrip = prefix.rstrip()
            if pstrip and pstrip[-1] in _FM_LEFT_OPERATOR:
                continue
            if _LEFT_RATIO_SKIP_RE.search(prefix):
                continue
            if cand.lstrip().startswith(("+", "-")) and _VAR_ADJ_LEFT_RE.search(pstrip):
                continue
            if _STACKED_DIV_RE.search(cand):
                continue
            if re.search(r"=\s*\$", line) and re.search(r"(?i)\bcents?\b", line):
                continue
            try:
                agrees = _equation_agrees(cand)
            except (ValueError, ZeroDivisionError):
                continue
            if not agrees and not _is_standard_decimal_rounding(cand) and not _chain_agrees_with_rounding(cand):
                return True
    return False


_METAMATH_INTERROGATIVE_RE = re.compile(
    r"(?i)(?:\?|\b(?:how\s+(?:many|much|long|far|old|fast|tall|high|big|wide|often|heavy)|"
    r"what(?:'s|\s+(?:is|was|were|are|will|would|percent|percentage|fraction|part|total|number|amount|price|cost|value|distance|age|speed|rate|ratio|time|area|perimeter|volume|length|width|height|weight|sum|difference|product|average|mean|remainder))|"
    r"find|calculate|compute|determine|determining|solve|wants?\s+to\s+know|would\s+like\s+to\s+know|needs?\s+to\s+know|asks?\s+(?:for|how|what|to))\b)"
)
_METAMATH_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def metamath_hygiene_defect_reason(rtype: str, query: str, response: str) -> str | None:
    """Return deterministic 0-FLOP MetaMathQA hygiene defect category, or None if clean.

    Deterministic 0-FLOP exclusions (zero hard numeric-diff rule on `GSM_Rephrased` so
    valid world-knowledge / derived-total rephrases are left to Qwen Lane 5 with `original_question`):
      1. `multi_####`: multiple `####` answer markers in response.
      2. `empty_stub`: empty or `< 25`-char reasoning stub before `####` (0 live FPs; replaces `short_lt80`).
      3. `rephrased_no_q`: `GSM_Rephrased` missing any `?` or interrogative prompt (incl. `asks for/how/what/to`).
      4. `dup_sentence`: strictly consecutive/adjacent (`gap == 1`) exact repeated normalized sentence `>= 25` chars.
    """
    if not isinstance(response, str) or not isinstance(query, str):
        return "empty_stub"
    if response.count("####") > 1:
        return "multi_####"
    pre_hash = response.split("####", 1)[0].strip()
    if len(pre_hash) < 25:
        return "empty_stub"
    if rtype == "GSM_Rephrased" and not _METAMATH_INTERROGATIVE_RE.search(query):
        return "rephrased_no_q"
    prev_norm: str | None = None
    for raw_sent in _METAMATH_SENT_SPLIT_RE.split(response):
        norm = re.sub(r"\s+", " ", raw_sent.strip().lower())
        if not norm:
            continue
        if len(norm) >= 25 and norm == prev_norm:
            return "dup_sentence"
        prev_norm = norm
    return None


def _list_parquet_files_recursive(root: Path) -> list[Path]:
    """List *.parquet files under root, following symlinks safely with cycle protection."""
    if not root.exists():
        return []
    found: list[Path] = []
    seen_dirs: set[tuple[int, int]] = set()
    for dirpath, dirnames, filenames in os.walk(root, followlinks=True):
        try:
            st = os.stat(dirpath)
        except OSError:
            dirnames[:] = []
            continue
        key = (st.st_dev, st.st_ino)
        if key in seen_dirs:
            dirnames[:] = []
            continue
        seen_dirs.add(key)
        dirnames.sort()
        for fname in filenames:
            if fname.endswith(".parquet"):
                candidate = Path(dirpath) / fname
                if candidate.is_file():
                    found.append(candidate)
    return sorted(found)


@cache
def _scan_clean_metamath_by_parent(base_dir_str: str) -> dict[str, dict[str, tuple[tuple[int, str, str], ...]]]:
    """Scan cached MetaMathQA parquets once, returning clean parent-grouped `(tier, tie, doc_key)` tuples.

    Enforces:
      1. Parent GSM8K question is strictly in `sft_partition == 'train'` and passes `gsm8k_reason`.
      2. Child MetaMathQA doc is strictly in `sft_partition == 'train'`.
      3. Only human-answer-verified `GSM_AnsAug` and `GSM_Rephrased` (`100.00%` answer match).
      4. Zero raw unparsed `<<...>>` calculator tags.
      5. Explicit arithmetic equation AND zero exact `_equation_agrees` hallucinations.
      6. Deterministic 0-FLOP hygiene (`multi_####`, `empty_stub`, `rephrased_no_q`, adjacent `dup_sentence`).
    """
    import pyarrow.parquet as pq

    from tasks.gsm8k import GSM8K
    from tasks.gsm8k import extract_answer as extract_gsm8k_answer

    prev_env = os.environ.get("NANOCHAT_BASE_DIR")
    changed_env = prev_env != base_dir_str
    if changed_env:
        os.environ["NANOCHAT_BASE_DIR"] = base_dir_str
    try:
        gsm = GSM8K(subset="main", split="train")
        clean_parent_ans: dict[str, str] = {}
        for i in range(len(gsm)):
            d = gsm[i]
            if sft_partition(d) != "train" or gsm8k_reason(d) is not None:
                continue
            q = d["messages"][0]["content"].strip()
            parts = d["messages"][1]["content"]
            full_text = "".join(p["text"] for p in parts if p.get("type") == "text") if isinstance(parts, list) else str(parts)
            ans = extract_gsm8k_answer(full_text)
            if ans is not None:
                clean_parent_ans[q] = ans
    finally:
        if changed_env:
            if prev_env is None:
                os.environ.pop("NANOCHAT_BASE_DIR", None)
            else:
                os.environ["NANOCHAT_BASE_DIR"] = prev_env

    mm_root = Path(base_dir_str) / "task_data" / "meta-math--MetaMathQA"
    parquets = _list_parquet_files_recursive(mm_root)
    if not parquets:
        raise RuntimeError(f"MetaMathQA parquet cache not found under {mm_root}")

    by_parent_type: dict[str, dict[str, list[tuple[int, str, str]]]] = defaultdict(
        lambda: {"GSM_AnsAug": [], "GSM_Rephrased": []}
    )
    for ppath in parquets:
        pf = pq.ParquetFile(ppath)
        for batch in pf.iter_batches(batch_size=8192, columns=["type", "query", "original_question", "response"]):
            for row in batch.to_pylist():
                rtype = row["type"]
                if rtype not in ("GSM_AnsAug", "GSM_Rephrased"):
                    continue
                orig_q = (row.get("original_question") or "").strip()
                parent_ans = clean_parent_ans.get(orig_q)
                if parent_ans is None:
                    continue
                resp = row["response"]
                if "<<" in resp:
                    continue
                is_gpt3 = bool(ARITHMETIC_EQUATION_RE.search(resp))
                if not is_gpt3 and not BROAD_ARITH_RE.search(resp):
                    continue
                if not math_answers_match(extract_math_answer(resp), parent_ans):
                    continue
                if metamath_has_equation_error(resp):
                    continue
                if metamath_hygiene_defect_reason(rtype, row["query"], resp) is not None:
                    continue
                doc = {
                    "messages": [
                        {"role": "user", "content": row["query"]},
                        {"role": "assistant", "content": resp},
                    ]
                }
                if sft_partition(doc) != "train":
                    continue
                dk = doc_key(doc)
                tie = sha256(f"{orig_q}\0{dk}".encode("utf-8")).hexdigest()
                tier = 0 if is_gpt3 else 1
                by_parent_type[orig_q][rtype].append((tier, tie, dk))

    frozen: dict[str, dict[str, tuple[tuple[int, str, str], ...]]] = {}
    for orig_q in sorted(by_parent_type.keys()):
        buckets = by_parent_type[orig_q]
        aug_map = {dk: (tier, tie) for tier, tie, dk in buckets["GSM_AnsAug"]}
        rep_map = {dk: (tier, tie) for tier, tie, dk in buckets["GSM_Rephrased"]}
        frozen[orig_q] = {
            "GSM_AnsAug": tuple(sorted((tier, tie, dk) for dk, (tier, tie) in aug_map.items())),
            "GSM_Rephrased": tuple(sorted((tier, tie, dk) for dk, (tier, tie) in rep_map.items())),
        }
    return frozen


@cache
def _all_clean_metamath_keys(base_dir_str: str) -> frozenset[str]:
    """Uncapped set of all deterministic-clean MetaMathQA train doc_keys (for Lane 5 Qwen allowlists)."""
    by_parent = _scan_clean_metamath_by_parent(base_dir_str)
    out: set[str] = set()
    for buckets in by_parent.values():
        for _, _, dk in buckets["GSM_AnsAug"]:
            out.add(dk)
        for _, _, dk in buckets["GSM_Rephrased"]:
            out.add(dk)
    return frozenset(out)


@cache
def _approved_metamath_arith_keys(
    base_dir_str: str,
    max_per_parent: int = MAX_METAMATH_PER_PARENT,
) -> frozenset[str]:
    """Build deterministic doc_key set of parent-holdout-clean, equation-verified, per-parent-capped MetaMathQA rows."""
    by_parent_type = _scan_clean_metamath_by_parent(base_dir_str)
    valid_keys: set[str] = set()
    for orig_q in sorted(by_parent_type.keys()):
        buckets = by_parent_type[orig_q]
        aug = buckets["GSM_AnsAug"]
        rep = buckets["GSM_Rephrased"]
        # Prioritize tier-0 (GPT-3 arithmetic shapes with optional $ / ,) before tier-1 (BROAD_ARITH_RE),
        # breaking same-tier ties by deterministically alternating GSM_AnsAug and GSM_Rephrased (~50/50).
        picked: list[str] = []
        i_a = i_r = 0
        start_rep = (sha256(orig_q.encode("utf-8")).digest()[0] & 1) == 1
        while len(picked) < max_per_parent and (i_a < len(aug) or i_r < len(rep)):
            a_tier = aug[i_a][0] if i_a < len(aug) else 99
            r_tier = rep[i_r][0] if i_r < len(rep) else 99
            if a_tier < r_tier:
                picked.append(aug[i_a][2])
                i_a += 1
            elif r_tier < a_tier:
                picked.append(rep[i_r][2])
                i_r += 1
            else:
                turn_rep = ((len(picked) % 2 == 1) ^ start_rep)
                if turn_rep and i_r < len(rep):
                    picked.append(rep[i_r][2])
                    i_r += 1
                elif i_a < len(aug):
                    picked.append(aug[i_a][2])
                    i_a += 1
                elif i_r < len(rep):
                    picked.append(rep[i_r][2])
                    i_r += 1
        valid_keys.update(picked)
    return frozenset(valid_keys)


def keep_metamath_parent_clean_arith(document: dict[str, Any], record: dict[str, Any] | None = None) -> bool:
    """Keep parent-holdout-clean, equation-verified, hygienic, per-parent-capped (<=2) MetaMathQA arithmetic rows."""
    if sft_partition(document) != "train":
        return False
    valid = _approved_metamath_arith_keys(str(get_base_dir()))
    if doc_key(document) not in valid:
        return False
    return rendered_sft_token_length(document) <= MAX_SFT_BPE_TOKENS


def keep_metamath_clean_pool_uncapped(document: dict[str, Any], record: dict[str, Any] | None = None) -> bool:
    """Keep any deterministic-clean MetaMathQA train row from the uncapped parent-clean pool."""
    if sft_partition(document) != "train":
        return False
    if doc_key(document) not in _all_clean_metamath_keys(str(get_base_dir())):
        return False
    return rendered_sft_token_length(document) <= MAX_SFT_BPE_TOKENS


# ---------------------------------------------------------------------------
# 5. Pinned doc_key allowlist filters & C_data manifest config emitter
# ---------------------------------------------------------------------------

_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_GSM8K_NUM = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+"
_GSM8K_UNCALLED_BINOP_EQ_RE = re.compile(
    rf"(?<!\d)\$?(?:{_GSM8K_NUM})%?"
    r"[ \t]*[+\-*/×÷xX\u2212\u2013][ \t]*"
    rf"\$?(?:{_GSM8K_NUM})%?"
    rf"[ \t]*=[ \t]*[+\-\u2212]?\$?(?:{_GSM8K_NUM})%?"
)


@cache
def _load_pinned_allowlist(path_str: str, expected_sha256: str) -> frozenset[str]:
    raw = Path(path_str).read_bytes()
    actual = sha256(raw).hexdigest()
    if expected_sha256 and actual != expected_sha256:
        raise ValueError(f"Allowlist SHA-256 mismatch for {path_str}: expected {expected_sha256}, got {actual}")
    lower = path_str.lower()
    if lower.endswith(".json.gz"):
        payload = json.loads(gzip.decompress(raw).decode("utf-8"))
        keys = payload.get("doc_keys") if isinstance(payload, dict) else payload
        if not isinstance(keys, list) or not all(isinstance(k, str) and _HEX40_RE.fullmatch(k) for k in keys):
            raise ValueError(f"Invalid doc_key allowlist in {path_str}")
        return frozenset(keys)
    if lower.endswith(".txt.gz"):
        lines = gzip.decompress(raw).decode("utf-8").splitlines()
        keys = [line.strip() for line in lines if line.strip()]
        if not all(_HEX40_RE.fullmatch(k) for k in keys):
            raise ValueError(f"Invalid line-delimited 40-hex doc_key allowlist in {path_str}")
        return frozenset(keys)
    payload = json.loads(raw.decode("utf-8"))
    keys = payload.get("doc_keys") if isinstance(payload, dict) else payload
    if not isinstance(keys, list) or not all(isinstance(k, str) and _HEX40_RE.fullmatch(k) for k in keys):
        raise ValueError(f"Invalid doc_key allowlist in {path_str}")
    return frozenset(keys)


def _check_env_allowlist(document: dict[str, Any], path_var: str, sha_var: str) -> bool:
    path_str = os.environ.get(path_var)
    if not path_str:
        raise RuntimeError(f"Qwen-selected filter requires {path_var} pointing to a pinned doc_key allowlist JSON")
    sha_str = os.environ.get(sha_var, "")
    if not sha_str:
        raise RuntimeError(f"Qwen-selected filter requires {sha_var} SHA-256 pin")
    return doc_key(document) in _load_pinned_allowlist(path_str, sha_str)


def _assistant_starts_with_python_fence(document: dict[str, Any]) -> bool:
    msgs = document.get("messages")
    if not isinstance(msgs, list) or len(msgs) != 2 or not isinstance(msgs[1], dict):
        return False
    asst_text = msgs[1].get("content")
    return isinstance(asst_text, str) and asst_text.lstrip().startswith("```python")


def _has_single_top_def(document: dict[str, Any]) -> bool:
    msgs = document.get("messages")
    if not isinstance(msgs, list) or len(msgs) != 2 or not isinstance(msgs[1], dict):
        return False
    asst_text = msgs[1].get("content")
    if not isinstance(asst_text, str) or "```python" not in asst_text:
        return False
    code = extract_program(asst_text)
    info = analyze_python_synth_code(code)
    return info is not None and info["num_top_defs"] == 1


def _gsm8k_clean_call_count(document: dict[str, Any], record: dict[str, Any] | None = None) -> int | None:
    """Return exact count of verified binary-op calculator calls in a clean GSM8K trace, or None.

    Requires:
      - `keep_gsm8k(document, record)` (train split + zero same-context contradiction)
      - >= 1 structured `(python, python_output)` calculator calls
      - Every calculator call is exact (`arithmetic(expr) == number(out)`) and a binary op (`_BINARY_OP`)
      - Single `#### <final>` marker with `final == last_out`
      - Zero uncalled binary equations inside assistant `"text"` parts (incl. Unicode `−`/`–` and `$`).
    """
    if not keep_gsm8k(document, record):
        return None
    msgs = document.get("messages")
    if not isinstance(msgs, list) or len(msgs) != 2 or not isinstance(msgs[1], dict):
        return None
    parts = msgs[1].get("content")
    if not isinstance(parts, list) or not parts or not isinstance(parts[-1], dict) or parts[-1].get("type") != "text":
        return None
    last_text = parts[-1].get("text")
    if not isinstance(last_text, str):
        return None
    label = _FINAL_LABEL.search(last_text)
    final = _sft_number(label[1]) if label else None
    if final is None:
        return None
    calls: list[tuple[str, str]] = []
    labels = 0
    for i, part in enumerate(parts):
        if not isinstance(part, dict):
            return None
        kind = part.get("type")
        if kind == "text":
            text = part.get("text")
            if not isinstance(text, str):
                return None
            labels += text.count("####")
            if _GSM8K_UNCALLED_BINOP_EQ_RE.search(text):
                return None
        elif kind == "python_output":
            if i == 0 or not isinstance(parts[i - 1], dict) or parts[i - 1].get("type") != "python":
                return None
        elif kind == "python":
            if i + 1 >= len(parts) or not isinstance(parts[i + 1], dict) or parts[i + 1].get("type") != "python_output":
                return None
            p_expr = part.get("text")
            p_out = parts[i + 1].get("text")
            if not isinstance(p_expr, str) or not isinstance(p_out, str):
                return None
            calls.append((p_expr, p_out))
        else:
            return None
    if labels != 1 or not calls:
        return None
    last_out = None
    for expr, out_text in calls:
        val = _sft_arithmetic(expr)
        out = _sft_number(out_text)
        if val is None or out is None or val != out:
            return None
        if _BINARY_OP.search(expr) is None:
            return None
        last_out = out
    if final != last_out:
        return None
    return len(calls)


def keep_gsm8k_1_2call_clean(document: dict[str, Any], record: dict[str, Any] | None = None) -> bool:
    """Deterministic GSM8K filter selecting clean 1- or 2-call calculator traces with zero mental-math bypass."""
    n_calls = _gsm8k_clean_call_count(document, record)
    return n_calls is not None and 1 <= n_calls <= 2


def keep_gsm8k_1call_clean(document: dict[str, Any], record: dict[str, Any] | None = None) -> bool:
    """Deterministic GSM8K filter selecting clean exact-1-call calculator traces with zero mental-math bypass.

    Strict subset of `keep_gsm8k_1_2call_clean` requiring exact `n_calls == 1` structured
    `(python, python_output)` calculator call (0 uncalled text equations, 0 content edits).
    """
    return _gsm8k_clean_call_count(document, record) == 1


def keep_gsm8k_2call_clean(document: dict[str, Any], record: dict[str, Any] | None = None) -> bool:
    """Deterministic GSM8K filter selecting clean exact-2-call calculator traces with zero mental-math bypass.

    Strictly disjoint from `keep_gsm8k_1call_clean` and `keep_gsm8k_3plus_clean`;
    satisfies `1call_clean U 2call_clean == 1_2call_clean` with zero content edits.
    """
    return _gsm8k_clean_call_count(document, record) == 2


def keep_gsm8k_3plus_clean(document: dict[str, Any], record: dict[str, Any] | None = None) -> bool:
    """Deterministic GSM8K filter selecting clean 3+-call calculator traces with zero mental-math bypass.

    Strictly disjoint from `keep_gsm8k_1call_clean` and `keep_gsm8k_2call_clean` (zero content edits).
    """
    n_calls = _gsm8k_clean_call_count(document, record)
    return n_calls is not None and n_calls >= 3


MAX_SMOLTALK_1DEF_MBPP_USER_CHARS = 600
MAX_SMOLTALK_1DEF_MBPP_ASST_CHARS = 500
MAX_MAGICODER_1DEF_MBPP_ASST_CHARS = 750

# Verified TinyGSM meta-prompt leak regexes ONLY.
# Explicitly excludes `hint:` / `(hint` (preserves genuine geometry/discount hints)
# and `Student: <problem>` (preserves legitimate TinyGSM prompts).
_TINYGSM_META_PROMPT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "poss_sample_q_prog",
        re.compile(r"(?i)\b(?:poss(?:ible)?|sample)\b[^\n]{0,60}\bquestions?\s+and\s+(?:python\s+)?programs?\b"),
    ),
    (
        "poss_sample_math_q",
        re.compile(r"(?i)\b(?:poss(?:ible)?|sample)\b[^\n]{0,60}\bmath\s+questions?\b"),
    ),
    ("lead_dash", re.compile(r"^\s*-(?!\d)")),
    ("sep_dump", re.compile(r"(?:={4,}|-{4,}|\*{4,}|#{4,})|^\s*_{10,}")),
    ("note_meta", re.compile(r"(?im)(?:^|\n)\s*-?\s*note\s*:|\(\s*note\s*:")),
    ("answer_num", re.compile(r"(?i)\banswer\s*:\s*-?\$?\d")),
    ("make_sure_that", re.compile(r"(?i)\bmake\s+sure\s+that\s*:")),
)


def tinygsm_meta_prompt_leak_reason(question: str) -> str | None:
    """Return verified TinyGSM meta-prompt leak category, or None if clean.

    Explicitly preserves genuine `hint:` / `(hint` hints and `Student: <problem>` wrappers.
    """
    if not isinstance(question, str):
        return "invalid_question"
    for label, pat in _TINYGSM_META_PROMPT_PATTERNS:
        if pat.search(question):
            return label
    return None


def tinygsm_code_hygiene_defect_reason(response: str) -> str | None:
    """Fast pure-AST check for TinyGSM code hygiene defects (`//`, `//=`, `int(a / b)`, `print(...)`)."""
    if not isinstance(response, str):
        return "invalid_response"
    if response.startswith(PY_OPEN) and response.endswith(PY_CLOSE):
        src = response[len(PY_OPEN) : -len(PY_CLOSE)]
    else:
        src = extract_program(response)
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError):
        return "syntax_error"
    for node in ast.walk(tree):
        if isinstance(node, (ast.BinOp, ast.AugAssign)) and isinstance(node.op, ast.FloorDiv):
            return "floor_div"
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "print":
                return "print_call"
            if (
                node.func.id == "int"
                and len(node.args) >= 1
                and isinstance(node.args[0], ast.BinOp)
                and isinstance(node.args[0].op, ast.Div)
            ):
                return "int_div"
    return None


def _code_blocks_have_classdef(asst_text: str) -> bool:
    """True iff any extracted Python code block (or primary extracted program) contains `ast.ClassDef`."""
    blocks = _PROMPT_CODE_BLOCK_RE.findall(asst_text)
    primary = extract_program(asst_text)
    candidates = list(blocks)
    if primary and primary not in candidates:
        candidates.append(primary)
    if not candidates:
        return True
    parsed_any = False
    for code in candidates:
        try:
            tree = ast.parse(code)
        except (SyntaxError, ValueError):
            continue
        parsed_any = True
        if any(isinstance(node, ast.ClassDef) for node in ast.walk(tree)):
            return True
    return not parsed_any


def _is_mbpp_shaped_1def(document: dict[str, Any]) -> bool:
    msgs = document.get("messages")
    if not isinstance(msgs, list) or len(msgs) != 2 or not isinstance(msgs[0], dict) or not isinstance(msgs[1], dict):
        return False
    user_text = msgs[0].get("content")
    asst_text = msgs[1].get("content")
    if not isinstance(user_text, str) or not isinstance(asst_text, str):
        return False
    if len(user_text) > MAX_SMOLTALK_1DEF_MBPP_USER_CHARS or len(asst_text) > MAX_SMOLTALK_1DEF_MBPP_ASST_CHARS:
        return False
    if "```python" not in asst_text:
        return False
    return not _code_blocks_have_classdef(asst_text)


def keep_tinygsm_qwen_selected(document: dict[str, Any], record: dict[str, Any] | None = None) -> bool:
    """prepare_data filter admitting ONLY deterministic-clean + Qwen-selected TinyGSM doc_keys."""
    return _check_env_allowlist(document, "CS433_TINYGSM_ALLOWLIST", "CS433_TINYGSM_ALLOWLIST_SHA256") and keep_tinygsm_clean_pool(document, record)


# Surgical Wave 5 v2 TinyGSM meta-prompt leak regexes (100%-precision audited on RCP corpus).
# Drops v1's blanket `lead_dash` (`^\s*-(?!\d)`) to preserve ~1,700 clean bulleted word problems,
# while catching verified GPT-3.5 meta-instruction leaks and preserving genuine `hint:` / `Student:`.
_TINYGSM_SURG_META_PROMPT_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "poss_sample_q_prog",
        re.compile(r"(?i)\b(?:poss(?:ible)?|sample)\b[^\n]{0,60}\bquestions?\s+and\s+(?:python\s+)?programs?\b"),
    ),
    (
        "poss_sample_math_q",
        re.compile(r"(?i)\b(?:poss(?:ible)?|sample)\b[^\n]{0,60}\bmath\s+questions?\b"),
    ),
    ("sep_dump", re.compile(r"(?:={4,}|-{4,}|\*{4,}|#{4,})|^\s*_{10,}")),
    ("note_meta", re.compile(r"(?im)(?:^|\n)\s*-?\s*note\s*:|\(\s*note\s*:")),
    ("answer_num", re.compile(r"(?i)\banswer\s*:\s*-?\$?\d")),
    ("make_sure_that", re.compile(r"(?i)\bmake\s+sure\s+that\s*:")),
    (
        "meta_gen_instruction",
        re.compile(
            r"(?i)(?:"
            r"\bwrite\s+(?:a\s+)?python\s+function\b"
            r"|\bgenerate\b[^\n]{0,40}\b(?:new\s+|different\s+|similar\s+|more\s+|additional\s+|\d+\s+|ten\s+|math\s+)?questions?\b"
            r"|\b(?:poss(?:ible)?|sample)\b[^\n]{0,60}\bquestions?\b"
            r"(?:\s+and\s+(?:their\s+)?(?:corresponding\s+)?(?:python\s+)?(?:programs?|codes?|solutions?|answers?))?\s*(?::|\bare\b)"
            r"|<\|(?:start|end)\|>"
            r")"
        ),
    ),
    (
        "dash_meta_label",
        re.compile(r"(?i)^\s*-\s*(?:example(?:\s+output)?|sample\s+format|solution|answer|questions?\s+\d+\s*[-–]\s*\d+)\s*:"),
    ),
    (
        "dash_instr_stem",
        re.compile(
            r"(?i)^\s*-\s*(?:"
            r"before\s+starting"
            r"|follow\s+the\s+same\s+format"
            r"|check\s+the\s+indentation"
            r"|use\s+\*\*"
            r"|make\s+sure"
            r"|write\s+at\s+least"
            r"|you\s+can\s+use\s+any\s+python"
            r"|put\s+a\s+separator"
            r"|maintain\s+a\s+consistent"
            r"|each\s+question\s+should"
            r"|pay\s+attention\s+to\s+the\s+units"
            r"|skip\s+one\s+line"
            r"|begin\s+enumerating"
            r"|do\s+not\s+use\s+the\s+same"
            r"|your\s+\d+\s+different\s+questions"
            r"|in\s+total,\s+you\s+should\s+have\s+created"
            r")"
        ),
    ),
    (
        "meta_example_header",
        re.compile(
            r"(?i)(?:"
            r"^\s*-?\s*\**\s*(?:"
            r"here\s+(?:is|are)\s+(?:an?\s+example(?:\s+format)?|some\s+(?:possible|examples))"
            r"|below\s+(?:is|are)\s+(?:some\s+possible|a\s+detailed\s+example|\d+\s+examples?\s+of\s+math\s+questions?)"
            r"|below\s+i\s+will\s+give\s+\d+\s+new\s+questions?"
            r"|the\s+following\s+are\s+some\s+possible\s+questions?"
            r"|following\s+is\s+an\s+example\s+solution"
            r"|a\s+possible\s+(?:answer|solution)\s+for\s+the\s+original\s+question\s+is"
            r"|example\s+(?:question\s+and\s+(?:code|program|solution|answer)|answer|for\s+the\s+original\s+question|of\s+(?:a\s+new\s+question|what\s+i\s+would\s+do))"
            r"|example\s*:\s*question\s*:"
            r"|another\s+example\s*:"
            r"|see\s+this\s+example\s*:"
            r"|sample\s+output\s*:"
            r"|solution\s+to\s+the\s+original\s+question\s*:"
            r"|question\s+\d+\s*\(\s*example\s*\)\s*:"
            r"|possible\s+(?:questions?,\s*(?:python\s+)?programs?|python\s+programs?\s+to\s+solve)"
            r")"
            r"|^\s*-\s*(?:for\s+example\s*[:,]|q\d+\s*(?::|is\s+provided\s+as\s+an\s+example)|corrected\s*:|more\s+info\s+about\s+the\s+question\s*:|input\s*:\s*completed!)"
            r")"
        ),
    ),
    (
        "meta_instr_leak",
        re.compile(
            r"(?i)(?:"
            r"^\s*-?\s*\**\s*(?:"
            r"do\s+not\s+(?:repeat|copy|summarize|change\s+the\s+format\s+of)\b[^\n]{0,60}\b(?:question|original|format|names?|numbers?|relations?|seed|comments?)"
            r"|please\s+(?:do\s+not\s+use\s+the\s+same|use\s+different\s+names|refer\s+to\s+the\s+original\s+question|make\s+sure\s+each\s+question)"
            r"|use\s+(?:different\s+(?:names?|variables?|fruit\s+names?)|meaningful(?:\s+and\s+descriptive)?\s+variable\s+names?|the\s+(?:same\s+)?variable\s+names?|simple\s+and\s+clear\s+variable\s+names?|proper\s+indentation|integers?\s+for\s+all\s+values|a\s+\*\*numbering\s+system\*\*|the\s+\*\*round\(\)\*\*\s+function|the\s+following\s+number\s+for\s+testing|['\"]?print(?:\(\))?['\"]?\s+to\s+print|similar\s+concepts\s+and\s+formats?\s+as\s+the\s+example\s+question)"
            r"|put\s+each\s+(?:new\s+)?question\b"
            r"|start\s+(?:each|the\s+first)\s+question\s+with\b"
            r"|separate\s+each\s+question[- ]answer\s+pair\b"
            r"|between\s+each\s+question\s+and\s+program\b"
            r"|capitalize\s+the\s+first\s+letter\s+of\s+each\s+question\b"
            r"|counting\s+begins\s+from\s+question\s+\d+"
            r"|copy\s+and\s+paste\s+this\s+format\b"
            r"|format\s+your\s+answer\s+as\s+follows\s*:"
            r"|each\s+(?:new|of\s+your)\s+question\b[^\n]{0,40}\b(?:should|and\s+program)"
            r"|the\s+(?:new\s+questions?|questions?\s+and\s+programs?|order\s+of\s+numbers\s+in\s+each\s+question|variables,\s+values,\s+and\s+discounts\s+in\s+the\s+new\s+questions?)\s+should\b"
            r"|questions?\s+and\s+programs?\s+should\s+be\b"
            r"|new\s+question\s+should\s+use\b"
            r"|the\s+provided\s+question\s+has\s+been\b"
            r"|for\s+each\s+question,\s+(?:ensure|make\s+sure)\b"
            r"|avoid\s+using\s+(?:fancy|round\s+numbers?\s+in\s+your\s+questions?)"
            r"|try\s+to\s+(?:use\s+different\s+numbers|change\s+the\s+\*\*context)"
            r"|write\s+(?:down\s+the\s+solutions?\s+in\s+the\s+comments|your\s+questions?\s+in\s+your\s+own\s+words)"
            r"|you\s+can\s+(?:use\s+(?:any\s+names|different\s+names|comments\s+to\s+explain)|\*\*use\s+variables\s+and\s+expressions\*\*|test\s+your\s+python\s+code\s+online)"
            r"|as\s+much\s+as\s+possible,\s+use\s+different\s+units\b"
            r"|it\s+is\s+required\s+to\s+make\s+the\s+units\s+of\s+quantities\s+consistent"
            r"|note\s+that\s+python\s+code\s+for\s+each\s+question\b"
            r"|suggestions?\s+for\s+different\s+question\s+topics\s*:"
            r"|some\s+tips\s*:\s*1\."
            r"|\(optional\)\s+in\s+the\s+comments\s+of\s+the\s+python\s+script"
            r"|if\s+your\s+input\s+does\s+not\s+meet\s+the\s+requirements"
            r")"
            r"|\*\*make\s+sure\s+to\s+use\s+different\s+numbers"
            r")"
        ),
    ),
)


def tinygsm_surg_meta_prompt_leak_reason(question: str) -> str | None:
    r"""Return 100%-precision Wave 5 v2 TinyGSM meta-prompt leak category, or None if clean.

    Explicitly preserves clean `^\s*-\s+` bulleted word problems, genuine `hint:` / `(hint` hints,
    and `Student: <problem>` wrappers.
    """
    if not isinstance(question, str):
        return "invalid_question"
    for label, pat in _TINYGSM_SURG_META_PROMPT_PATTERNS:
        if pat.search(question):
            return label
    return None


class _FloorDivToDivTransformer(ast.NodeTransformer):
    """Rewrite both `ast.BinOp(FloorDiv)` and `ast.AugAssign(FloorDiv)` to `ast.Div()`."""

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.op, ast.FloorDiv):
            node.op = ast.Div()
        return node

    def visit_AugAssign(self, node: ast.AugAssign) -> ast.AST:
        self.generic_visit(node)
        if isinstance(node.op, ast.FloorDiv):
            node.op = ast.Div()
        return node


class _UnwrapIntDivTransformer(ast.NodeTransformer):
    """Unwrap single-positional-arg `int(a / b)` calls (no keywords) to `a / b`."""

    def visit_Call(self, node: ast.Call) -> ast.AST:
        self.generic_visit(node)
        if (
            isinstance(node.func, ast.Name)
            and node.func.id == "int"
            and len(node.args) == 1
            and not node.keywords
            and isinstance(node.args[0], ast.BinOp)
            and isinstance(node.args[0].op, ast.Div)
        ):
            return node.args[0]
        return node


def _tinygsm_returns_match(r_orig: Fraction, r_alt: Fraction) -> bool:
    """Exact Fraction match or relative float tolerance `<= 1e-6 * max(1, |r_orig|)`."""
    if r_orig == r_alt:
        return True
    try:
        f_orig = float(r_orig)
        f_alt = float(r_alt)
    except OverflowError:
        return False
    return math.isfinite(f_orig) and math.isfinite(f_alt) and abs(f_alt - f_orig) <= 1e-6 * max(1.0, abs(f_orig))


def tinygsm_surg_code_hygiene_defect_reason(
    response: str,
    *,
    r_orig: Fraction | None = None,
    is_static: bool | None = None,
) -> str | None:
    """Surgical AST hygiene check for Wave 5 v2 TinyGSM:

    Drops ONLY:
      - `print` calls (`ast.Call` to `print`, including space-formatted `print (result)`)
      - Gratuitous `FloorDiv` (`//` or `//=`) where rewriting to `/` yields an equal static return
        (FAIL-SAFE KEEP whenever `r_orig` is non-static or `r_div is None`, preserving genuine `//`)
      - Gratuitous `int(a / b)` (tested independently of `FloorDiv`, single positional arg, no keywords)
        where unwrapping `int(...)` yields an equal static return (FAIL-SAFE KEEP if `r_unw is None`).
    """
    if not isinstance(response, str):
        return "invalid_response"
    # Safe token pre-screen: never use `"print("` because 95%+ are `print (result)`.
    if "print" not in response and "//" not in response and not ("int" in response and "/" in response):
        return None
    if response.startswith(PY_OPEN) and response.endswith(PY_CLOSE):
        src = response[len(PY_OPEN) : -len(PY_CLOSE)]
    else:
        src = extract_program(response)
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError):
        return "syntax_error"

    has_print = False
    has_fdiv = False
    has_intdiv = False
    for node in ast.walk(tree):
        if isinstance(node, (ast.BinOp, ast.AugAssign)) and isinstance(node.op, ast.FloorDiv):
            has_fdiv = True
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id == "print":
                has_print = True
            elif (
                node.func.id == "int"
                and len(node.args) == 1
                and not node.keywords
                and isinstance(node.args[0], ast.BinOp)
                and isinstance(node.args[0].op, ast.Div)
            ):
                has_intdiv = True

    if has_print:
        return "print_call"
    if not has_fdiv and not has_intdiv:
        return None

    if is_static is None:
        r_orig = extract_dual_static_return(response)
        is_static = r_orig is not None
    if not is_static or r_orig is None:
        # Fail-safe KEEP for non-static rows with // or int(a/b)
        return None

    if has_fdiv:
        t_div = _FloorDivToDivTransformer().visit(ast.parse(src))
        ast.fix_missing_locations(t_div)
        r_div = extract_dual_static_return(PY_OPEN + ast.unparse(t_div) + PY_CLOSE)
        if r_div is not None and _tinygsm_returns_match(r_orig, r_div):
            return "gratuitous_floor_div"

    if has_intdiv:
        t_unw = _UnwrapIntDivTransformer().visit(ast.parse(src))
        ast.fix_missing_locations(t_unw)
        r_unw = extract_dual_static_return(PY_OPEN + ast.unparse(t_unw) + PY_CLOSE)
        if r_unw is not None and _tinygsm_returns_match(r_orig, r_unw):
            return "gratuitous_int_div"

    return None


def keep_tinygsm_qwen_hyg(document: dict[str, Any], record: dict[str, Any] | None = None) -> bool:
    """Deterministic Wave 5 pure-selection hygiene subset of `keep_tinygsm_qwen_selected`.

    Drops:
      - ALL `ast.FloorDiv` (`//` and `//=`) via pure AST walk
      - `int(a / b)` silent floor-truncation calls
      - `print(...)` calls
      - Negative returns (`return_val < 0`) via static AST + SHA-256 verified `tinygsm_exec_cache`
      - Verified meta-prompt leaks ONLY (preserving genuine `hint:`/`(hint` and `Student:` prompts).
    """
    if not keep_tinygsm_qwen_selected(document, record):
        return False
    prompt = document["messages"][0]["content"]
    resp = document["messages"][1]["content"]
    question = prompt.removeprefix(_TINY_PREFIX).strip()
    if tinygsm_meta_prompt_leak_reason(question) is not None:
        return False
    if tinygsm_code_hygiene_defect_reason(resp) is not None:
        return False
    exec_map = _load_env_exec_cache()
    ret, _ = extract_tinygsm_return(
        resp,
        exec_return_map=exec_map,
        doc_key_hex=doc_key(document),
        allow_live_exec=(exec_map is None),
    )
    return ret is not None and ret >= 0


def keep_tinygsm_qwen_surg(document: dict[str, Any], record: dict[str, Any] | None = None) -> bool:
    """Zero-starvation surgical Wave 5 v2 pure-selection subset of `keep_tinygsm_qwen_selected`.

    Uses single-pass `_keep_tinygsm_clean_pool_with_return` so `extract_dual_static_return` runs once
    per row, enforces fail-closed SHA-256 verification on `CS433_TINYGSM_EXEC_CACHE`, and drops ONLY:
      - Verified 100%-precision meta-prompt leaks (NO blanket `lead_dash` FP; preserves clean bullets,
        genuine `hint:` / `(hint`, and `Student:` prompts)
      - `print` calls (`ast.Call` to `print`, including `print (result)`)
      - Negative returns (`return_val < 0`, both static and SHA-verified exec cache)
      - Gratuitous-only `FloorDiv` (`//` and `//=`) where rewriting to `/` gives an equal static return
      - Gratuitous-only `int(a / b)` (tested independently) where unwrapping gives an equal static return.
    """
    if not _check_env_allowlist(document, "CS433_TINYGSM_ALLOWLIST", "CS433_TINYGSM_ALLOWLIST_SHA256"):
        return False
    # Enforce fail-closed exec-cache SHA-256 verification whenever env var is configured (even on static rows).
    _load_env_exec_cache()
    ok, r_orig, is_static = _keep_tinygsm_clean_pool_with_return(document, record)
    if not ok or r_orig is None or r_orig < 0:
        return False
    prompt = document["messages"][0]["content"]
    resp = document["messages"][1]["content"]
    question = prompt.removeprefix(_TINY_PREFIX).strip()
    if tinygsm_surg_meta_prompt_leak_reason(question) is not None:
        return False
    return tinygsm_surg_code_hygiene_defect_reason(resp, r_orig=r_orig, is_static=is_static) is None


def keep_smoltalk_py_qwen_selected(document: dict[str, Any], record: dict[str, Any] | None = None) -> bool:
    """prepare_data filter admitting ONLY deterministic-clean + Qwen-selected SmolTalk Python doc_keys."""
    return _check_env_allowlist(document, "CS433_SMOLTALK_PY_ALLOWLIST", "CS433_SMOLTALK_PY_ALLOWLIST_SHA256") and keep_smoltalk_python_synth(document, record)


def keep_smoltalk_py_qwen_bare(document: dict[str, Any], record: dict[str, Any] | None = None) -> bool:
    """prepare_data filter for bare-fence (`pre_prose == 0`) Qwen-selected SmolTalk Python rows."""
    return (
        _check_env_allowlist(document, "CS433_SMOLTALK_PY_ALLOWLIST", "CS433_SMOLTALK_PY_ALLOWLIST_SHA256")
        and _assistant_starts_with_python_fence(document)
        and keep_smoltalk_python_synth(document, record)
    )


def keep_smoltalk_py_qwen_1def(document: dict[str, Any], record: dict[str, Any] | None = None) -> bool:
    """prepare_data filter for single-top-def (`num_top_defs == 1`) concise Qwen-selected SmolTalk Python rows."""
    return (
        _check_env_allowlist(document, "CS433_SMOLTALK_PY_ALLOWLIST", "CS433_SMOLTALK_PY_ALLOWLIST_SHA256")
        and _has_single_top_def(document)
        and keep_smoltalk_python_synth(document, record)
    )


def keep_smoltalk_py_qwen_1def_mbpp(document: dict[str, Any], record: dict[str, Any] | None = None) -> bool:
    """prepare_data filter for concise MBPP-shaped single-top-def Qwen-selected SmolTalk Python rows.

    Strict subset of `keep_smoltalk_py_qwen_1def` enforcing:
      - Zero `ast.ClassDef` nodes in extracted Python code block(s)
      - `len(user) <= 600` and `len(assistant) <= 500`
      - Zero content edits (pure deterministic row selection).
    """
    return (
        _check_env_allowlist(document, "CS433_SMOLTALK_PY_ALLOWLIST", "CS433_SMOLTALK_PY_ALLOWLIST_SHA256")
        and _is_mbpp_shaped_1def(document)
        and _has_single_top_def(document)
        and keep_smoltalk_python_synth(document, record)
    )


def keep_magicoder_py_qwen_selected(document: dict[str, Any], record: dict[str, Any] | None = None) -> bool:
    """prepare_data filter admitting ONLY deterministic-clean + Qwen-selected Magicoder Python doc_keys."""
    return _check_env_allowlist(document, "CS433_MAGICODER_PY_ALLOWLIST", "CS433_MAGICODER_PY_ALLOWLIST_SHA256") and keep_magicoder_python_synth(document, record)


def keep_magicoder_py_qwen_purebare(document: dict[str, Any], record: dict[str, Any] | None = None) -> bool:
    """prepare_data filter for bare-fence (`pre_prose == 0`) Qwen-selected Magicoder Python rows."""
    return (
        _check_env_allowlist(document, "CS433_MAGICODER_PY_ALLOWLIST", "CS433_MAGICODER_PY_ALLOWLIST_SHA256")
        and _assistant_starts_with_python_fence(document)
        and keep_magicoder_python_synth(document, record)
    )


def keep_magicoder_py_qwen_1def_mbpp(document: dict[str, Any], record: dict[str, Any] | None = None) -> bool:
    """Deterministic Wave 5 concise MBPP-shaped single-top-def subset of `keep_magicoder_py_qwen_purebare`.

    Enforces:
      - `keep_magicoder_py_qwen_purebare(document, record)`
      - Single top-level `def` (`_has_single_top_def`)
      - Zero `ast.ClassDef` nodes (`not _code_blocks_have_classdef`)
      - Single fenced code block (`not is_multi_block_python_response`)
      - Concise assistant length (`len(asst_text) <= 750`).
    """
    if not keep_magicoder_py_qwen_purebare(document, record):
        return False
    asst_text = document["messages"][1]["content"]
    if not isinstance(asst_text, str) or len(asst_text) > MAX_MAGICODER_1DEF_MBPP_ASST_CHARS:
        return False
    if is_multi_block_python_response(asst_text):
        return False
    if _code_blocks_have_classdef(asst_text):
        return False
    return _has_single_top_def(document)


def keep_metamath_qwen_selected(document: dict[str, Any], record: dict[str, Any] | None = None) -> bool:
    """prepare_data filter admitting ONLY deterministic-clean + Lane 5 Qwen-selected MetaMathQA doc_keys.

    Checks the uncapped deterministic-clean MetaMathQA pool (`keep_metamath_clean_pool_uncapped`)
    rather than the arbitrary SHA-256 `cap<=2` fallback subset so Qwen Lane 5 can promote better
    rows per parent from across the entire ~121K clean candidate pool while still enforcing parent
    holdout isolation, arithmetic verification, 0-FLOP hygiene, and `<= 1,025` BPE length.
    """
    return _check_env_allowlist(document, "CS433_METAMATH_ALLOWLIST", "CS433_METAMATH_ALLOWLIST_SHA256") and keep_metamath_clean_pool_uncapped(document, record)


def required_datapipe_val_buffer(selected_count: int, val_fraction: float) -> int:
    """Exact minimum extra Qwen-admitted buffer rows so `train.jsonl` keeps >= `selected_count` rows.

    Matches fixed `nanochat/datapipe.py:362`:
      `n_val = min(500, max(1, int(float(val_fraction) * total))) if total > 20 else 0`.
    """
    if selected_count <= 0:
        return 0
    if val_fraction < 0.0 or val_fraction >= 1.0:
        raise ValueError(f"val_fraction must be in [0, 1); got {val_fraction!r}")
    for extra in range(502):
        total = selected_count + extra
        n_val = min(500, max(1, int(float(val_fraction) * total))) if total > 20 else 0
        if total - n_val >= selected_count:
            return extra
    return 500


def write_pinned_allowlist(
    out_path: str | Path,
    selected_doc_keys: list[str],
    *,
    sentinel_buffer_key: str | None = None,
    val_buffer_keys: list[str] | None = None,
) -> dict[str, Any]:
    """Write a pinned doc_key allowlist JSON, including Qwen-admitted val-split buffer keys.

    Because fixed `nanochat/datapipe.py:361-363` shuffles `kept_sft` and splits off
    `n_val = min(500, max(1, int(val_fraction * len)))` rows into `val.jsonl` whenever `len > 20`,
    including `required_datapipe_val_buffer(selected_count, val_fraction)` extra verified Qwen-admitted
    buffer keys guarantees that post-build `train.jsonl` retains >= `len(selected_doc_keys)` clean rows
    while `val.jsonl` supplies enough held-out rows for 8-GPU `match_validation(..., world_size=8)`.
    Note: `compile_reviewed_sft_plan` always builds `ordered_rows` strictly from post-build
    `train.jsonl` (never pre-build `selected_doc_keys`), since `datapipe.py` randomly partitions `val.jsonl`.
    """
    keys = list(dict.fromkeys(selected_doc_keys))
    selected_unique = len(keys)
    extra_pool: list[str] = []
    if sentinel_buffer_key is not None:
        extra_pool.append(sentinel_buffer_key)
    if val_buffer_keys:
        extra_pool.extend(val_buffer_keys)
    buffer_added = 0
    for k in extra_pool:
        if k not in keys:
            keys.append(k)
            buffer_added += 1
    payload = {
        "schema_version": 1,
        "selected_count": selected_unique,
        "val_buffer_count": buffer_added,
        "has_datapipe_val_sentinel_buffer": buffer_added > 0,
        "doc_keys": keys,
    }
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    Path(out_path).write_bytes(raw)
    return {
        "path": str(out_path),
        "sha256": sha256(raw).hexdigest(),
        "total_keys": len(keys),
        "selected_count": selected_unique,
        "val_buffer_count": buffer_added,
        "has_datapipe_val_sentinel_buffer": buffer_added > 0,
    }


def emit_qwen_sft_data_config(
    out_path: str | Path,
    *,
    tinygsm_data_flops: int | None = None,
    smoltalk_py_data_flops: int | None = None,
    magicoder_py_data_flops: int | None = None,
    tinygsm_qwen_passed: bool = True,
    python_synth_qwen_passed: bool = True,
    metamath_qwen_passed: bool = False,
    metamath_allowlist_path: str | Path | None = None,
    metamath_data_flops: int | None = None,
    ab_preflight_data_flops: int = 0,
    tinygsm_ab_data_flops: int | None = None,
    python_synth_ab_data_flops: int | None = None,
    metamath_ab_data_flops: int | None = None,
    oversupplied_val_fraction: float = DEFAULT_OVERSUPPLIED_SFT_VAL_FRACTION,
    notes: str = "",
) -> dict[str, Any]:
    """Emit a `scripts/prepare_data.py` SFT data config with metered `data_flops` (C_data) and per-lane fallback.

    Top-level keys are strictly `{"comment", "sft"}` to satisfy fixed §7 `scripts/prepare_data.py:195`.
    Sets `val_fraction: 0.0` ONLY on scarce native pools (`final_gsm8k`, `final_mbpp`), losing only
    `datapipe.py:362`'s 1-row minimum each, and sets `val_fraction: oversupplied_val_fraction` (default
    `0.003`) on the 4 large oversupplied pools, yielding >=150 internal `val.jsonl` rows across all 6
    aliases so 8-GPU `scripts/chat_sft.py` `match_validation(..., world_size=8)` passes cleanly.

    Per-lane automatic fallback (3 SFT Qwen lanes: Lane 1 TinyGSM, Lane 2 Python-Synth, Lane 5 MetaMathQA):
      - `tinygsm_qwen_passed=True`: emits `final_tinygsm_qwen` (`keep_tinygsm_qwen_selected`, positive int `data_flops`).
      - `tinygsm_qwen_passed=False`: falls back to `final_tinygsm_clean` (`keep_tinygsm_clean_pool`, `data_flops: 0`).
      - `python_synth_qwen_passed=True`: emits `final_smoltalk_py_qwen` & `final_magicoder_py_qwen` (positive int `data_flops`).
      - `python_synth_qwen_passed=False`: falls back to `final_smoltalk_py_clean` (`keep_smoltalk_python_synth`) &
        `final_magicoder_py_clean` (`keep_magicoder_python_synth`) with `data_flops: 0`.
      - `metamath_qwen_passed=True`: emits `final_metamath_qwen` (`keep_metamath_qwen_selected`, positive int `data_flops`).
      - `metamath_qwen_passed=False`: falls back to `final_metamath_arith` (`keep_metamath_parent_clean_arith`, `data_flops: 0`).

    When `ab_preflight_data_flops > 0` (the incremental SFT thinking A/B pre-flight arm), allocates
    every single integer FLOP cleanly across the active SFT Qwen source manifests (recording the
    breakdown in `"comment"` and per-source `"notes"`) so the declared SFT + PT `data_flops` sum
    equals the exact integer combined `C_data` FLOPs with zero drift.
    """
    if type(tinygsm_qwen_passed) is not bool:
        raise ValueError(f"tinygsm_qwen_passed must be bool (got {tinygsm_qwen_passed!r})")
    if type(python_synth_qwen_passed) is not bool:
        raise ValueError(f"python_synth_qwen_passed must be bool (got {python_synth_qwen_passed!r})")
    if type(metamath_qwen_passed) is not bool:
        raise ValueError(f"metamath_qwen_passed must be bool (got {metamath_qwen_passed!r})")

    if tinygsm_qwen_passed:
        if type(tinygsm_data_flops) is not int or tinygsm_data_flops <= 0:
            raise ValueError(
                f"tinygsm_data_flops must be a positive integer FLOP count when tinygsm_qwen_passed=True (got {tinygsm_data_flops!r})"
            )
    elif tinygsm_data_flops is not None and (type(tinygsm_data_flops) is not int or tinygsm_data_flops != 0):
        raise ValueError(
            f"tinygsm_data_flops must be None or integer 0 when tinygsm_qwen_passed=False (got {tinygsm_data_flops!r})"
        )
    if python_synth_qwen_passed:
        for name, val in (
            ("smoltalk_py_data_flops", smoltalk_py_data_flops),
            ("magicoder_py_data_flops", magicoder_py_data_flops),
        ):
            if type(val) is not int or val <= 0:
                raise ValueError(
                    f"{name} must be a positive integer FLOP count when python_synth_qwen_passed=True (got {val!r})"
                )
    else:
        for name, val in (
            ("smoltalk_py_data_flops", smoltalk_py_data_flops),
            ("magicoder_py_data_flops", magicoder_py_data_flops),
        ):
            if val is not None and (type(val) is not int or val != 0):
                raise ValueError(
                    f"{name} must be None or integer 0 when python_synth_qwen_passed=False (got {val!r})"
                )
    if metamath_qwen_passed:
        if type(metamath_data_flops) is not int or metamath_data_flops <= 0:
            raise ValueError(
                f"metamath_data_flops must be a positive integer FLOP count when metamath_qwen_passed=True (got {metamath_data_flops!r})"
            )
    elif metamath_data_flops is not None and (type(metamath_data_flops) is not int or metamath_data_flops != 0):
        raise ValueError(
            f"metamath_data_flops must be None or integer 0 when metamath_qwen_passed=False (got {metamath_data_flops!r})"
        )
    if type(ab_preflight_data_flops) is not int or ab_preflight_data_flops < 0:
        raise ValueError(f"ab_preflight_data_flops must be a non-negative integer (got {ab_preflight_data_flops!r})")
    if not (0.0 < oversupplied_val_fraction <= 0.05):
        raise ValueError(f"oversupplied_val_fraction must be in (0, 0.05]; got {oversupplied_val_fraction!r}")

    tg_ab = 0
    smol_ab = 0
    mag_ab = 0
    mm_ab = 0
    if (
        tinygsm_ab_data_flops is not None
        or python_synth_ab_data_flops is not None
        or metamath_ab_data_flops is not None
    ):
        for ab_name, ab_val in (
            ("tinygsm_ab_data_flops", tinygsm_ab_data_flops),
            ("python_synth_ab_data_flops", python_synth_ab_data_flops),
            ("metamath_ab_data_flops", metamath_ab_data_flops),
        ):
            if ab_val is not None and (type(ab_val) is not int or ab_val < 0):
                raise ValueError(f"{ab_name} must be a non-negative integer (got {ab_val!r})")
        tg_ab = 0 if tinygsm_ab_data_flops is None else tinygsm_ab_data_flops
        py_ab = 0 if python_synth_ab_data_flops is None else python_synth_ab_data_flops
        mm_ab = 0 if metamath_ab_data_flops is None else metamath_ab_data_flops
        if not tinygsm_qwen_passed and tg_ab > 0:
            raise ValueError(
                f"tinygsm_ab_data_flops must be 0 or None when tinygsm_qwen_passed=False (got {tg_ab!r})"
            )
        if not python_synth_qwen_passed and py_ab > 0:
            raise ValueError(
                f"python_synth_ab_data_flops must be 0 or None when python_synth_qwen_passed=False (got {py_ab!r})"
            )
        if not metamath_qwen_passed and mm_ab > 0:
            raise ValueError(
                f"metamath_ab_data_flops must be 0 or None when metamath_qwen_passed=False (got {mm_ab!r})"
            )
        if ab_preflight_data_flops > 0 and (tg_ab + py_ab + mm_ab) != ab_preflight_data_flops:
            raise ValueError(
                f"tinygsm_ab_data_flops ({tg_ab}) + python_synth_ab_data_flops ({py_ab}) "
                f"+ metamath_ab_data_flops ({mm_ab}) != ab_preflight_data_flops ({ab_preflight_data_flops})"
            )
        if py_ab > 0:
            py_denom = int(smoltalk_py_data_flops) + int(magicoder_py_data_flops)
            smol_ab = (py_ab * int(smoltalk_py_data_flops)) // py_denom
            mag_ab = py_ab - smol_ab
    elif ab_preflight_data_flops > 0:
        active_weights: list[tuple[str, int]] = []
        if tinygsm_qwen_passed:
            active_weights.append(("tg", int(tinygsm_data_flops)))
        if python_synth_qwen_passed:
            active_weights.append(("smol", int(smoltalk_py_data_flops)))
            active_weights.append(("mag", int(magicoder_py_data_flops)))
        if metamath_qwen_passed:
            active_weights.append(("mm", int(metamath_data_flops)))
        if not active_weights:
            raise ValueError(
                "ab_preflight_data_flops must be 0 when all Qwen SFT lanes are False"
            )
        denom = sum(w for _, w in active_weights)
        alloc: dict[str, int] = {}
        rem = ab_preflight_data_flops
        for k, w in active_weights[1:]:
            share = (ab_preflight_data_flops * w) // denom
            alloc[k] = share
            rem -= share
        alloc[active_weights[0][0]] = rem
        tg_ab = alloc.get("tg", 0)
        smol_ab = alloc.get("smol", 0)
        mag_ab = alloc.get("mag", 0)
        mm_ab = alloc.get("mm", 0)

    total_ab = tg_ab + smol_ab + mag_ab + mm_ab
    ab_comment_suffix = (
        f" Incremental SFT A/B pre-flight FLOPs allocated: tinygsm={tg_ab:,}, smoltalk_py={smol_ab:,}, "
        f"magicoder_py={mag_ab:,}"
        + (f", metamath={mm_ab:,}" if mm_ab > 0 else "")
        + f" (total={total_ab:,})."
        if total_ab > 0
        else ""
    )

    sft_sources: dict[str, dict[str, Any]] = {
        "final_gsm8k": {
            "registry": "gsm8k",
            "filter": "scripts.data_audit.reviewed_sft:keep_gsm8k",
            "val_fraction": 0.0,
            "data_flops": 0,
        },
        "final_mbpp": {
            "registry": "mbpp",
            "filter": "scripts.data_audit.reviewed_sft:keep_mbpp",
            "val_fraction": 0.0,
            "data_flops": 0,
        },
    }

    if metamath_qwen_passed:
        mm_allow_note = (
            f" (allowlist_path={Path(metamath_allowlist_path)})"
            if metamath_allowlist_path is not None
            else ""
        )
        sft_sources["final_metamath_qwen"] = {
            "registry": "metamathqa",
            "filter": "scripts.data_audit.reviewed_sft_clean:keep_metamath_qwen_selected",
            "val_fraction": oversupplied_val_fraction,
            "data_flops": int(metamath_data_flops) + mm_ab,
            "notes": (
                notes
                or (
                    "Lane 5 Qwen4-35B-A3B semantic audit & quality ranking over parent-clean "
                    f"MetaMathQA (cap<=2/parent, original_question constraint check){mm_allow_note}"
                )
            )
            + (f" (+{mm_ab:,} incremental A/B FLOPs)" if mm_ab > 0 else ""),
        }
    else:
        sft_sources["final_metamath_arith"] = {
            "registry": "metamathqa",
            "filter": "scripts.data_audit.reviewed_sft_clean:keep_metamath_parent_clean_arith",
            "val_fraction": oversupplied_val_fraction,
            "data_flops": 0,
        }

    if tinygsm_qwen_passed:
        sft_sources["final_tinygsm_qwen"] = {
            "registry": "tinygsm",
            "filter": "scripts.data_audit.reviewed_sft_clean:keep_tinygsm_qwen_selected",
            "val_fraction": oversupplied_val_fraction,
            "data_flops": int(tinygsm_data_flops) + tg_ab,
            "notes": (notes or "Qwen4-35B-A3B blind-question pre-packing selection over sandbox-verified TinyGSM")
            + (f" (+{tg_ab:,} incremental A/B FLOPs)" if tg_ab > 0 else ""),
        }
    else:
        sft_sources["final_tinygsm_clean"] = {
            "registry": "tinygsm",
            "filter": "scripts.data_audit.reviewed_sft_clean:keep_tinygsm_clean_pool",
            "val_fraction": oversupplied_val_fraction,
            "data_flops": 0,
            "notes": notes or (
                "Automatic fallback to deterministically cleaned TinyGSM pool "
                "(Lane 1 Qwen check gate did not pass; no allowlist required)"
            ),
        }

    if python_synth_qwen_passed:
        sft_sources["final_smoltalk_py_qwen"] = {
            "registry": "smoltalk",
            "filter": "scripts.data_audit.reviewed_sft_clean:keep_smoltalk_py_qwen_selected",
            "val_fraction": oversupplied_val_fraction,
            "data_flops": int(smoltalk_py_data_flops) + smol_ab,
            "notes": (notes or "Qwen4-35B-A3B spec+logic pre-packing selection over concise pure-stdlib SmolTalk Python")
            + (f" (+{smol_ab:,} incremental A/B FLOPs)" if smol_ab > 0 else ""),
        }
        sft_sources["final_magicoder_py_qwen"] = {
            "registry": "magicoder",
            "filter": "scripts.data_audit.reviewed_sft_clean:keep_magicoder_py_qwen_selected",
            "val_fraction": oversupplied_val_fraction,
            "data_flops": int(magicoder_py_data_flops) + mag_ab,
            "notes": (notes or "Qwen4-35B-A3B spec+logic pre-packing selection over concise sandbox-clean Magicoder Python")
            + (f" (+{mag_ab:,} incremental A/B FLOPs)" if mag_ab > 0 else ""),
        }
    else:
        sft_sources["final_smoltalk_py_clean"] = {
            "registry": "smoltalk",
            "filter": "scripts.data_audit.reviewed_sft_clean:keep_smoltalk_python_synth",
            "val_fraction": oversupplied_val_fraction,
            "data_flops": 0,
            "notes": notes or (
                "Automatic fallback to deterministically cleaned SmolTalk Python pool "
                "(Lane 2 Qwen check gate did not pass; no allowlist required)"
            ),
        }
        sft_sources["final_magicoder_py_clean"] = {
            "registry": "magicoder",
            "filter": "scripts.data_audit.reviewed_sft_clean:keep_magicoder_python_synth",
            "val_fraction": oversupplied_val_fraction,
            "data_flops": 0,
            "notes": notes or (
                "Automatic fallback to deterministically cleaned Magicoder Python pool "
                "(Lane 2 Qwen check gate did not pass; no allowlist required)"
            ),
        }

    cfg = {
        "comment": (
            "SFT data config with Qwen4-35B-A3B pre-packing selection (Lanes 1, 2, 5), per-lane automatic "
            "deterministic fallback, and metered C_data (data_flops, incl. incremental SFT thinking A/B "
            "pre-flight FLOPs). Scarce native pools (final_gsm8k, final_mbpp) use val_fraction=0.0; "
            f"oversupplied pools use val_fraction={oversupplied_val_fraction} so 8-GPU "
            "chat_sft.py match_validation(..., world_size=8) retains all sources. "
            f"Lane status: tinygsm_qwen_passed={tinygsm_qwen_passed}, "
            f"python_synth_qwen_passed={python_synth_qwen_passed}, "
            f"metamath_qwen_passed={metamath_qwen_passed}."
            + ab_comment_suffix
        ),
        "sft": sft_sources,
    }
    Path(out_path).write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return cfg


STAGE_B2C_TINYGSM_FULL_DATA_FLOPS = 1_317_370_964_931_379_200
STAGE_B2C_SMOLTALK_PY_DATA_FLOPS = 138_640_796_193_089_125
STAGE_B2C_MAGICODER_PY_DATA_FLOPS = 43_781_304_060_975_515


def build_stage_b2c_sft_data_config(
    *,
    tinygsm_full_data_flops: int = STAGE_B2C_TINYGSM_FULL_DATA_FLOPS,
    smoltalk_py_bare_data_flops: int = STAGE_B2C_SMOLTALK_PY_DATA_FLOPS,
    smoltalk_py_1def_data_flops: int = 0,
    magicoder_py_purebare_data_flops: int = STAGE_B2C_MAGICODER_PY_DATA_FLOPS,
    oversupplied_val_fraction: float = DEFAULT_OVERSUPPLIED_SFT_VAL_FRACTION,
) -> dict[str, Any]:
    """Build Stage B.2C `scripts/prepare_data.py` SFT config with deduplicated `C_data` accounting.

    Top-level keys are strictly `{"comment", "sft"}` per fixed `scripts/prepare_data.py:195`.
    By default (Wave 1), `final_smoltalk_py_b2c_bare` carries the full Lane-2 SmolTalk Python
    Qwen `data_flops` (`138,640,796,193,089,125`) and `final_smoltalk_py_qwen_1def` declares
    `data_flops: 0` so `scripts/make_submission.py` never double-counts shared Lane-2 receipts.
    `b2c_w0_cpu` always passes `--only` for `new_sft_sources` so pre-existing reused sources are
    never rebuilt or modified on disk.
    """
    for name, val in (
        ("tinygsm_full_data_flops", tinygsm_full_data_flops),
        ("smoltalk_py_bare_data_flops", smoltalk_py_bare_data_flops),
        ("smoltalk_py_1def_data_flops", smoltalk_py_1def_data_flops),
        ("magicoder_py_purebare_data_flops", magicoder_py_purebare_data_flops),
    ):
        if type(val) is not int or val < 0:
            raise ValueError(f"{name} must be a non-negative integer (got {val!r})")
    if not (0.0 < oversupplied_val_fraction <= 0.05):
        raise ValueError(f"oversupplied_val_fraction must be in (0, 0.05]; got {oversupplied_val_fraction!r}")
    return {
        "comment": (
            "Stage B.2C SFT catalog data config with deduplicated Qwen4-35B-A3B C_data accounting. "
            "Scarce native pools (final_gsm8k, final_gsm8k_1_2call_clean, final_mbpp) use val_fraction=0.0; "
            f"oversupplied Qwen-selected pools use val_fraction={oversupplied_val_fraction}. "
            "Wave-1 deduplication assigns full Lane-2 SmolTalk Python C_data to final_smoltalk_py_b2c_bare "
            "and 0 to final_smoltalk_py_qwen_1def to prevent double-counting in make_submission.py. "
            "b2c_w0_cpu always invokes scripts.prepare_data with --only for new_sft_sources (never touching reused sources)."
        ),
        "sft": {
            "final_gsm8k": {
                "registry": "gsm8k",
                "filter": "scripts.data_audit.reviewed_sft:keep_gsm8k",
                "val_fraction": 0.0,
                "data_flops": 0,
            },
            "final_gsm8k_1_2call_clean": {
                "registry": "gsm8k",
                "filter": "scripts.data_audit.reviewed_sft_clean:keep_gsm8k_1_2call_clean",
                "val_fraction": 0.0,
                "data_flops": 0,
                "notes": "Deterministic 1-2 call exact binary-op GSM8K traces with zero uncalled text equations",
            },
            "final_gsm8k_1call_clean": {
                "registry": "gsm8k",
                "filter": "scripts.data_audit.reviewed_sft_clean:keep_gsm8k_1call_clean",
                "val_fraction": 0.0,
                "data_flops": 0,
                "notes": "Deterministic exact-1-call binary-op GSM8K traces with zero uncalled text equations (strict subset of final_gsm8k_1_2call_clean)",
            },
            "final_mbpp": {
                "registry": "mbpp",
                "filter": "scripts.data_audit.reviewed_sft:keep_mbpp",
                "val_fraction": 0.0,
                "data_flops": 0,
            },
            "final_tinygsm_qwen_full": {
                "registry": "tinygsm",
                "filter": "scripts.data_audit.reviewed_sft_clean:keep_tinygsm_qwen_selected",
                "val_fraction": oversupplied_val_fraction,
                "data_flops": tinygsm_full_data_flops,
                "notes": "Uncapped Qwen4-35B-A3B blind-solve selection over sandbox-verified TinyGSM",
            },
            "final_smoltalk_py_b2c_bare": {
                "registry": "smoltalk",
                "filter": "scripts.data_audit.reviewed_sft_clean:keep_smoltalk_py_qwen_bare",
                "val_fraction": oversupplied_val_fraction,
                "data_flops": smoltalk_py_bare_data_flops,
                "notes": "Stage B.2C bare-fence (pre_prose == 0) Qwen4-35B-A3B SmolTalk Python subset (carries Lane-2 SmolTalk C_data)",
            },
            "final_smoltalk_py_qwen_1def": {
                "registry": "smoltalk",
                "filter": "scripts.data_audit.reviewed_sft_clean:keep_smoltalk_py_qwen_1def",
                "val_fraction": oversupplied_val_fraction,
                "data_flops": smoltalk_py_1def_data_flops,
                "notes": "Single-top-def (num_top_defs == 1) concise Qwen4-35B-A3B SmolTalk Python subset (C_data deduplicated on final_smoltalk_py_b2c_bare)",
            },
            "final_smoltalk_py_qwen_1def_mbpp": {
                "registry": "smoltalk",
                "filter": "scripts.data_audit.reviewed_sft_clean:keep_smoltalk_py_qwen_1def_mbpp",
                "val_fraction": oversupplied_val_fraction,
                "data_flops": 0,
                "notes": "MBPP-shaped (no ClassDef, len(user)<=600, len(assistant)<=500) single-top-def Qwen4-35B-A3B SmolTalk Python subset (C_data deduplicated on final_smoltalk_py_b2c_bare)",
            },
            "final_magicoder_py_qwen_purebare": {
                "registry": "magicoder",
                "filter": "scripts.data_audit.reviewed_sft_clean:keep_magicoder_py_qwen_purebare",
                "val_fraction": oversupplied_val_fraction,
                "data_flops": magicoder_py_purebare_data_flops,
                "notes": "Bare-fence (pre_prose == 0) Qwen4-35B-A3B Magicoder Python subset",
            },
        },
    }


def emit_stage_b2c_sft_data_config(out_path: str | Path, **kwargs: Any) -> dict[str, Any]:
    """Write Stage B.2C SFT data config JSON to `out_path` and return the config dict."""
    cfg = build_stage_b2c_sft_data_config(**kwargs)
    Path(out_path).write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return cfg


def build_stage_b4_w5_sft_data_config(
    *,
    tinygsm_hyg_data_flops: int = STAGE_B2C_TINYGSM_FULL_DATA_FLOPS,
    magicoder_1def_mbpp_data_flops: int = STAGE_B2C_MAGICODER_PY_DATA_FLOPS,
    oversupplied_val_fraction: float = DEFAULT_OVERSUPPLIED_SFT_VAL_FRACTION,
) -> dict[str, Any]:
    """Build Stage B.4 Wave 5 `scripts/prepare_data.py` SFT config for the 4 pure-selection lanes.

    Designed for additive `--only` builds without touching any existing SFT lanes on disk.
    Top-level keys are strictly `{"comment", "sft"}` per fixed `scripts/prepare_data.py:195`.
    """
    for name, val in (
        ("tinygsm_hyg_data_flops", tinygsm_hyg_data_flops),
        ("magicoder_1def_mbpp_data_flops", magicoder_1def_mbpp_data_flops),
    ):
        if type(val) is not int or val < 0:
            raise ValueError(f"{name} must be a non-negative integer (got {val!r})")
    if not (0.0 < oversupplied_val_fraction <= 0.05):
        raise ValueError(f"oversupplied_val_fraction must be in (0, 0.05]; got {oversupplied_val_fraction!r}")
    return {
        "comment": (
            "Stage B.4 Wave 5 additive pure-selection SFT lanes (zero text edits). "
            "Invoke scripts.prepare_data with --only to build only these 4 lanes without modifying existing lanes. "
            "Scarce disjoint GSM8K lanes use val_fraction=0.0 and data_flops=0; "
            f"Qwen-derived oversupplied lanes use val_fraction={oversupplied_val_fraction} with accurate metered data_flops."
        ),
        "sft": {
            "final_gsm8k_3plus_clean": {
                "registry": "gsm8k",
                "filter": "scripts.data_audit.reviewed_sft_clean:keep_gsm8k_3plus_clean",
                "val_fraction": 0.0,
                "data_flops": 0,
                "notes": "Deterministic 3+-call exact binary-op GSM8K traces with zero uncalled text equations (disjoint from 1call_clean and 2call_clean)",
            },
            "final_gsm8k_2call_clean": {
                "registry": "gsm8k",
                "filter": "scripts.data_audit.reviewed_sft_clean:keep_gsm8k_2call_clean",
                "val_fraction": 0.0,
                "data_flops": 0,
                "notes": "Deterministic exact-2-call binary-op GSM8K traces with zero uncalled text equations (disjoint from 1call_clean and 3plus_clean)",
            },
            "final_tinygsm_qwen_hyg": {
                "registry": "tinygsm",
                "filter": "scripts.data_audit.reviewed_sft_clean:keep_tinygsm_qwen_hyg",
                "val_fraction": oversupplied_val_fraction,
                "data_flops": tinygsm_hyg_data_flops,
                "notes": "Pure-selection hygiene subset of final_tinygsm_qwen_full (drops FloorDiv // and //=, int(a/b), print(), return<0, verified meta-prompt leaks; preserves hint: and Student:)",
            },
            "final_magicoder_py_qwen_1def_mbpp": {
                "registry": "magicoder",
                "filter": "scripts.data_audit.reviewed_sft_clean:keep_magicoder_py_qwen_1def_mbpp",
                "val_fraction": oversupplied_val_fraction,
                "data_flops": magicoder_1def_mbpp_data_flops,
                "notes": "Pure-selection concise MBPP-shaped subset of final_magicoder_py_qwen_purebare (1 top def, no ClassDef, single fence block, len(assistant)<=750)",
            },
        },
    }


def emit_stage_b4_w5_sft_data_config(out_path: str | Path, **kwargs: Any) -> dict[str, Any]:
    """Write Stage B.4 Wave 5 SFT data config JSON to `out_path` and return the config dict."""
    cfg = build_stage_b4_w5_sft_data_config(**kwargs)
    Path(out_path).write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return cfg


def build_stage_b4_w5v2_sft_data_config(
    *,
    tinygsm_surg_data_flops: int = STAGE_B2C_TINYGSM_FULL_DATA_FLOPS,
    oversupplied_val_fraction: float = DEFAULT_OVERSUPPLIED_SFT_VAL_FRACTION,
) -> dict[str, Any]:
    """Build Stage B.4 Wave 5 v2 `scripts/prepare_data.py` SFT config for `final_tinygsm_qwen_surg`.

    Designed for additive `--only final_tinygsm_qwen_surg` builds without touching any existing lanes.
    Top-level keys are strictly `{"comment", "sft"}` per fixed `scripts/prepare_data.py:195`.
    """
    if type(tinygsm_surg_data_flops) is not int or tinygsm_surg_data_flops < 0:
        raise ValueError(f"tinygsm_surg_data_flops must be a non-negative integer (got {tinygsm_surg_data_flops!r})")
    if not (0.0 < oversupplied_val_fraction <= 0.05):
        raise ValueError(f"oversupplied_val_fraction must be in (0, 0.05]; got {oversupplied_val_fraction!r}")
    return {
        "comment": (
            "Stage B.4 Wave 5 v2 additive surgical pure-selection TinyGSM SFT lane (zero text edits). "
            "Invoke scripts.prepare_data with --only final_tinygsm_qwen_surg to build without modifying existing lanes. "
            f"Uses val_fraction={oversupplied_val_fraction} with accurate metered data_flops."
        ),
        "sft": {
            "final_tinygsm_qwen_surg": {
                "registry": "tinygsm",
                "filter": "scripts.data_audit.reviewed_sft_clean:keep_tinygsm_qwen_surg",
                "val_fraction": oversupplied_val_fraction,
                "data_flops": tinygsm_surg_data_flops,
                "notes": (
                    "Zero-starvation surgical pure-selection subset of final_tinygsm_qwen_full "
                    "(drops verified 100%-precision meta-prompt leaks without lead_dash FP, print calls including "
                    "'print (x)', return<0, gratuitous-only FloorDiv // and //=, and gratuitous-only int(a/b); "
                    "preserves genuine/non-static FloorDiv, clean bulleted word problems, hint:, and Student:)"
                ),
            },
        },
    }


def emit_stage_b4_w5v2_sft_data_config(out_path: str | Path, **kwargs: Any) -> dict[str, Any]:
    """Write Stage B.4 Wave 5 v2 SFT data config JSON to `out_path` and return the config dict."""
    cfg = build_stage_b4_w5v2_sft_data_config(**kwargs)
    Path(out_path).write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return cfg
