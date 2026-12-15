"""TinyGSM deterministic execution, hygiene, and pure-selection SFT filters."""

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
from tasks.eval_suite import extract_program

_TINYGSM_COMPUTE_NODES = (ast.BinOp, ast.AugAssign, ast.Call, ast.UnaryOp, ast.Compare)
_TINYGSM_PLACEHOLDER_LEAK_RE = re.compile(
    r"(?i)(?:#\s*replace\s+\w+|actual\s+program\s+result|replace\s+0\s+with\s+actual)"
)
_TINYGSM_STUDENT_PREFIX_RE = re.compile(r"(?i)^\s*student\s*:\s*\d")
_TINYGSM_BOILERPLATE_RETURN_VARS = frozenset({"result", "answer", "ans"})


def execute_tinygsm_solution(response: str, *, timeout: float = 3.0) -> Fraction | None:
    """Execute `float(solution())` in nanochat's sandbox; return exact finite Fraction or None."""
    if not isinstance(response, str) or not (response.startswith(PY_OPEN) and response.endswith(PY_CLOSE)):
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
    """Return `(Fraction, source)` via dual static AST or sandbox execution, or `(None, 'exec_fail')`."""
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
    """True iff `solution()` assigns >=1 non-boilerplate local variable and ALL are single-letter names."""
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
    """Single-pass deterministic TinyGSM pool filter returning `(ok, return_val, is_static)`."""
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
    if _facade("rendered_sft_token_length", rendered_sft_token_length)(document) > MAX_SFT_BPE_TOKENS:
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
    """Deterministic TinyGSM pool filter (0 FLOPs) enforcing hygiene, length, and finite execution."""
    ok, _, _ = _keep_tinygsm_clean_pool_with_return(document, record)
    return ok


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
    """Return verified TinyGSM meta-prompt leak category, or None if clean."""
    if not isinstance(question, str):
        return "invalid_question"
    for label, pat in _TINYGSM_META_PROMPT_PATTERNS:
        if pat.search(question):
            return label
    return None


def tinygsm_code_hygiene_defect_reason(response: str) -> str | None:
    """Pure-AST check for TinyGSM code hygiene defects (`//`, `//=`, `int(a / b)`, `print(...)`)."""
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


def keep_tinygsm_qwen_selected(document: dict[str, Any], record: dict[str, Any] | None = None) -> bool:
    """prepare_data filter admitting ONLY deterministic-clean + Qwen-selected TinyGSM doc_keys."""
    return _check_env_allowlist(document, "CS433_TINYGSM_ALLOWLIST", "CS433_TINYGSM_ALLOWLIST_SHA256") and keep_tinygsm_clean_pool(document, record)


# High-precision TinyGSM meta-prompt leak patterns preserving clean bulleted word problems,
# genuine `hint:` / `(hint` hints, and `Student: <problem>` wrappers.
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
    r"""Return high-precision surgical TinyGSM meta-prompt leak category, or None if clean."""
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
    """Surgical AST hygiene check dropping `print` calls and gratuitous `//` or `int(a / b)`."""
    if not isinstance(response, str):
        return "invalid_response"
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

    static_fn = _facade("extract_dual_static_return", extract_dual_static_return)
    if is_static is None:
        r_orig = static_fn(response)
        is_static = r_orig is not None
    if not is_static or r_orig is None:
        return None

    if has_fdiv:
        t_div = _FloorDivToDivTransformer().visit(ast.parse(src))
        ast.fix_missing_locations(t_div)
        r_div = static_fn(PY_OPEN + ast.unparse(t_div) + PY_CLOSE)
        if r_div is not None and _tinygsm_returns_match(r_orig, r_div):
            return "gratuitous_floor_div"

    if has_intdiv:
        t_unw = _UnwrapIntDivTransformer().visit(ast.parse(src))
        ast.fix_missing_locations(t_unw)
        r_unw = static_fn(PY_OPEN + ast.unparse(t_unw) + PY_CLOSE)
        if r_unw is not None and _tinygsm_returns_match(r_orig, r_unw):
            return "gratuitous_int_div"

    return None


def keep_tinygsm_qwen_hyg(document: dict[str, Any], record: dict[str, Any] | None = None) -> bool:
    """Pure-selection hygiene subset of `keep_tinygsm_qwen_selected` dropping `//`, `int(a/b)`, `print()`, negative returns, and meta-prompt leaks."""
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
    """Zero-starvation surgical pure-selection subset of `keep_tinygsm_qwen_selected`."""
    if not _check_env_allowlist(document, "CS433_TINYGSM_ALLOWLIST", "CS433_TINYGSM_ALLOWLIST_SHA256"):
        return False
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
