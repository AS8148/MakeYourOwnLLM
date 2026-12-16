"""Static and sandboxed checks behind the SmolTalk and Magicoder Python SFT filters.

The configured filters `keep_smoltalk_py_qwen_1def_mbpp` and `keep_magicoder_py_qwen_purebare`
(re-exported by `reviewed_sft_clean`) live here. A conversation is kept when it is on the train
side of `sft_partition`, its doc_key is in the Qwen allowlist named by environment variables,
and its answer is a short, self-contained, standard-library Python function (the shape the
evaluation's `python_math` and `mbpp_easy` problems ask for). Tests embedded in the answer are
run in nanochat's sandbox; a row whose own tests fail is dropped.
"""

from __future__ import annotations

import ast
import builtins
import io
import json
import re
import symtable
import sys
import tokenize
import warnings
from typing import Any

from nanochat.execution import execute_code
from scripts.data_audit._sft_clean_io import (
    MAX_PYTHON_SYNTH_FIRST_BLOCK_BPE,
    MAX_PYTHON_SYNTH_PRE_PROSE_BPE,
    MAX_SFT_BPE_TOKENS,
    _check_env_allowlist,
    _facade,
    _get_tok,
    rendered_sft_token_length,
)
from scripts.data_v1_filters import sft_partition
from tasks.eval_suite import extract_program

# Names that are always defined, so they never count as undefined globals.
_PYTHON_BUILTINS = frozenset(dir(builtins)) | frozenset(
    {"__name__", "__doc__", "__file__", "__package__"}
)
# Imports must come from the standard library: the evaluation sandbox has nothing else.
_STDLIB_MODULES = frozenset(getattr(sys, "stdlib_module_names", ()) or ()) | frozenset(
    {"typing_extensions"}
)
# Calls that read files or the keyboard; evaluation problems are pure functions.
_IO_CALLS = frozenset({"open", "input"})
# Calls that make an answer depend on its environment, run strings as code or wait.
_DISALLOWED_PYTHON_SYNTH_CALLS = _IO_CALLS | frozenset({"eval", "exec", "sleep"})
# Modules for files, processes, network and the environment: not pure-function answers.
_IO_AND_ENV_MODULES = frozenset(
    {
        "os",
        "sys",
        "pathlib",
        "shutil",
        "subprocess",
        "socket",
        "urllib",
        "http",
        "requests",
        "sqlite3",
        "pickle",
        "glob",
        "io",
        "tempfile",
        "ctypes",
        "multiprocessing",
        "threading",
        "asyncio",
        "logging",
        "argparse",
        "getpass",
    }
)
# Also no test frameworks, clocks or user interfaces in a training answer.
_DISALLOWED_PYTHON_SYNTH_MODULES = _IO_AND_ENV_MODULES | frozenset(
    {
        "unittest",
        "time",
        "tkinter",
        "turtle",
        "curses",
        "_curses",
        "webbrowser",
    }
)
# Nodes reported as control flow (`has_control_flow`) by `analyze_python_synth_code`.
_CONTROL_FLOW_NODES = (
    ast.If,
    ast.IfExp,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.Try,
    ast.With,
    ast.AsyncWith,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
)

# Prompts that ask for tests rather than for a function: the answer is not a solution.
UNIT_TEST_WRITING_PROMPT_RE = re.compile(
    r"(?i)(?:"
    r"\b(?:write|create|implement|add|provide|generate|design|build|develop|include|make|"
    r"supply|construct)\s+"
    r"(?:a\s+few\s+|a\s+set\s+of\s+|additional\s+|more\s+|a\s+|some\s+|comprehensive\s+|"
    r"complete\s+|thorough\s+|simple\s+|basic\s+|few\s+|several\s+|the\s+|your\s+own\s+)?"
    r"(?:python\s+)?(?:unit\s+tests?|test\s+cases?|test\s+suite|test\s+functions?|"
    r"pytest\s+tests?|unittest(?:s)?|assertions?)\b"
    r"|\b(?:write|create|implement|add|define)\s+(?:a\s+|the\s+)?(?:python\s+)?(?:function"
    r"\s+)?`?test_[a-zA-Z0-9_]+`?\b"
    r"|\b(?:write|create|implement)\s+(?:a\s+|the\s+)?(?:python\s+)?function\s+to\s+(?:test"
    r"|verify)\b"
    r"|\b(?:using|with)\s+(?:the\s+)?(?:`?unittest`?|unittest\s+module|`?pytest`?)\b"
    r"|\bunittest\.TestCase\b"
    r"|\bTDD(?:-like)?\b"
    r"|\b(?:must|should)\s+(?:also\s+)?(?:have|include|contain)\s+(?:a\s+|some\s+|"
    r"additional\s+)?(?:unit\s+tests?|test\s+cases?|test\s+suite|test\s+function|"
    r"assertions?)\b"
    r"|\btest\s+(?:it|the\s+function|your\s+function|this\s+function)\s+(?:with|"
    r"using)\s+(?:a\s+|some\s+)?(?:unit\s+tests?|test\s+cases?|test\s+function|"
    r"assert(?:ion)?s?|unittest|pytest)\b"
    r")"
)
# Prompts that only ask to document existing code: the answer is not a solution.
DOCSTRING_ONLY_PROMPT_RE = re.compile(
    r"(?i)(?:"
    r"^\s*(?:please\s+)?(?:write|add|create|generate|provide|complete)\s+"
    r"(?:a\s+|the\s+|an?\s+|detailed\s+|comprehensive\s+|multiline\s+|multi-line\s+|"
    r"google-style\s+|numpy-style\s+|clear\s+)*"
    r"docstrings?\b"
    r"|your\s+task\s+is\s+to\s+(?:write|add|create|provide)\s+"
    r"(?:a\s+|the\s+|an?\s+|detailed\s+|comprehensive\s+|multiline\s+|multi-line\s+)*docstrings?\b"
    r")"
)
# A fenced Python (or untagged) code block; group 1 is the code.
_PROMPT_CODE_BLOCK_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
# A `print(call)  # Output: value` line, an example the prompt gives as a test.
_PRINT_OUTPUT_LINE_RE = re.compile(
    r"^print\((.+)\)\s*#\s*(?:output|expected(?:\s+output)?|returns?)\s*:\s*(.+)$",
    re.IGNORECASE,
)
# A comment that marks unfinished code (for example 'your code here').
_PLACEHOLDER_STUB_COMMENT_RE = re.compile(
    r"(?i)(?:placeholder|\btodo\b|\bto\s+do\b|\bimplement\b|your\s+code\s+here)"
)
# Any fenced code block, whatever its language tag.
_CODE_FENCE_BLOCK_RE = re.compile(r"```[^\n]*\n[\s\S]*?```")

# Length caps that keep only MBPP-sized prompts and answers from SmolTalk.
MAX_SMOLTALK_1DEF_MBPP_USER_CHARS = 600
MAX_SMOLTALK_1DEF_MBPP_ASST_CHARS = 500

# Appended to code with TestCase classes: runs them and exits non-zero when one fails.
_UNITTEST_RUNNER_SNIPPET = (
    "\nimport unittest as _cs433_ut\n"
    "_cs433_suite = _cs433_ut.TestSuite([\n"
    "    _cs433_ut.defaultTestLoader.loadTestsFromTestCase(_v)\n"
    "    for _v in list(globals().values())\n"
    "    if isinstance(_v, type) and issubclass(_v, _cs433_ut.TestCase) and _v is not "
    "_cs433_ut.TestCase\n"
    "])\n"
    "_cs433_res = _cs433_ut.TextTestRunner(verbosity=0).run(_cs433_suite)\n"
    "assert _cs433_res.wasSuccessful() and _cs433_res.testsRun > 0\n"
)

# Runs the code and prints, as JSON, where an uncaught error was raised (template for .format).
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

# Errors from a missing file, module or stub say nothing about the logic of a function.
_NON_LOGIC_RUNTIME_EXCS = frozenset(
    {
        "FileNotFoundError",
        "OSError",
        "ModuleNotFoundError",
        "NotImplementedError",
        "ImportError",
    }
)


def _is_main_guard(node: ast.AST) -> bool:
    """True for an `if` statement whose test mentions `__main__`."""
    if not isinstance(node, ast.If):
        return False
    try:
        return "__main__" in ast.unparse(node.test)
    except (AttributeError, TypeError, ValueError, RecursionError):
        return False


def _is_zero_arg_callable(fn: ast.FunctionDef) -> bool:
    """True iff `fn()` can be invoked with zero positional or keyword arguments."""
    pos_count = len(fn.args.posonlyargs) + len(fn.args.args)
    if pos_count > len(fn.args.defaults):
        return False
    return not any(d is None for d in fn.args.kw_defaults)


def _is_test_func_with_assert(node: ast.AST) -> bool:
    """True for a zero-argument function whose name contains `test` and that has an assert."""
    return (
        isinstance(node, ast.FunctionDef)
        and "test" in node.name.lower()
        and _is_zero_arg_callable(node)
        and any(isinstance(x, ast.Assert) for x in ast.walk(node))
    )


def _is_unittest_testcase_class(node: ast.AST) -> bool:
    """True for a class with a base whose source mentions `TestCase`."""
    if not isinstance(node, ast.ClassDef):
        return False
    for base in node.bases:
        try:
            if "TestCase" in ast.unparse(base):
                return True
        except (AttributeError, TypeError, ValueError, RecursionError):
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
        """Collect global names that no scope assigns, imports or gets from builtins."""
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
            except (AttributeError, TypeError, ValueError, RecursionError):
                pass
        elif _is_main_guard(node):
            cleaned_inner = _strip_unittest_main_calls(node.body)
            if cleaned_inner:
                out.append(ast.If(test=node.test, body=cleaned_inner, orelse=node.orelse))
            continue
        out.append(node)
    return out


def extract_python_unit_test_harness(code: str) -> tuple[str, str] | None:
    """Split a Python snippet with executable unit tests into `(solution_code, harness)`."""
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
        _is_main_guard(n) and any(isinstance(x, ast.Assert) for x in ast.walk(n)) for n in tree.body
    )
    has_unittest_tc = any(_is_unittest_testcase_class(n) for n in tree.body)
    if not (
        has_top_assert
        or has_zero_test_fn
        or has_called_param_test_fn
        or has_main_assert
        or has_unittest_tc
    ):
        return None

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
            elif "test" in node.name.lower() and any(
                isinstance(x, ast.Assert) for x in ast.walk(node)
            ):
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
    except (AttributeError, TypeError, ValueError, RecursionError):
        return None

    for tfn in zero_test_fn_names:
        if tfn not in called_in_tests:
            harness += f"\n{tfn}()"
    if has_unittest_tc:
        harness += _UNITTEST_RUNNER_SNIPPET
    return sol_src, harness


def extract_prompt_assert_harness(user_text: str, code: str) -> tuple[str, int] | None:
    """Extract self-contained prompt-specified `assert` harness preserving exact statement order."""
    if not isinstance(user_text, str) or "assert " not in user_text:
        return None
    try:
        code_tree = ast.parse(code)
    except SyntaxError:
        return None
    def_names = {
        n.name for n in code_tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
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
            elif isinstance(
                node, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.Import, ast.ImportFrom)
            ):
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


def extract_prompt_example_harness(user_text: str, code: str) -> tuple[str, int] | None:
    """Extract at least two independent assertions written in the prompt.

    They may be `assert` lines, `print(...)  # Output:` pairs or doctests.
    """
    ext = extract_prompt_assert_harness(user_text, code)
    if ext is not None and ext[1] >= 2:
        return ext
    if not isinstance(user_text, str):
        return None
    try:
        code_tree = ast.parse(code)
    except SyntaxError:
        return None
    def_names = {
        n.name for n in code_tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    if not def_names:
        return None
    stmts: list[str] = []
    n_asserts = 0
    for m in _PROMPT_CODE_BLOCK_RE.finditer(user_text):
        lines = m.group(1).splitlines()
        has_doctest = any(ln.strip().startswith(">>>") for ln in lines)
        if has_doctest and any(
            ln.strip().startswith("... ") or ln.strip() == "..." for ln in lines
        ):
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
                    called = {
                        s.func.id
                        for s in ast.walk(et)
                        if isinstance(s, ast.Call) and isinstance(s.func, ast.Name)
                    }
                    if called & def_names:
                        stmts.append(f"assert ({expr}) == ({exp})")
                        n_asserts += 1
                except (SyntaxError, ValueError, TypeError, MemoryError, RecursionError):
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
                if not expr or len(out_lines) != 1:
                    return None
                exp = out_lines[0]
                try:
                    et = ast.parse(expr, mode="eval")
                    ast.literal_eval(exp)
                except (SyntaxError, ValueError, TypeError, MemoryError, RecursionError):
                    return None
                called = {
                    s.func.id
                    for s in ast.walk(et)
                    if isinstance(s, ast.Call) and isinstance(s.func, ast.Name)
                }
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
    """True when the asserts are at least two distinct ones with at least two distinct outputs."""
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
    """Statically analyze Python snippet for MBPP-style pure-stdlib function synthesis (0 FLOPs)."""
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
        n
        for n in top_defs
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
    uses_mock = any(
        m == "mock" or m == "unittest.mock" or m.startswith("unittest.mock.") for m in full_imports
    )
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
        _is_main_guard(n) and any(isinstance(x, ast.Assert) for x in ast.walk(n)) for n in tree.body
    )
    has_executable_assert = bool(
        has_top_assert
        or test_fn_names
        or (param_test_fn_names & top_called_names)
        or has_main_assert
    )
    has_top_level_call = any(
        not isinstance(
            n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom)
        )
        and any(isinstance(sub, ast.Call) for sub in ast.walk(n))
        for n in tree.body
    )
    def_lines = sum(
        (n.end_lineno - n.lineno + 1) for n in non_test_defs if getattr(n, "end_lineno", None)
    )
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
    """Unified sandbox verifier for Python snippets with embedded tests/top-level calls."""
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
        except (AttributeError, TypeError, ValueError, RecursionError):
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
    """Enforce eval-compatible conciseness matching the fixed 512-token greedy solver."""
    start = asst_text.find("```python")
    if start < 0:
        return False
    end_fence = asst_text.find("```", start + 9)
    if end_fence < 0:
        return False
    tok = _facade("_get_tok", _get_tok)() if tokenizer is None else tokenizer
    if start > 0 and len(tok.encode(asst_text[:start])) > max_pre_prose_bpe:
        return False
    return len(tok.encode(asst_text[: end_fence + 3])) <= max_first_block_bpe


def detect_in_function_runtime_bug(code: str, *, timeout: float = 3.0) -> dict[str, Any] | None:
    """Run the code and report an uncaught error raised inside one of its functions."""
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
                info = json.loads(ln[len("CS433_BUG_PROBE:") :])
            except (json.JSONDecodeError, TypeError, ValueError):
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
    """True when the prompt only asks to write a docstring for an existing function."""
    return isinstance(user_text, str) and bool(DOCSTRING_ONLY_PROMPT_RE.search(user_text))


def is_trivial_constant_return_stub(code: str) -> bool:
    """True when every non-test function only returns a constant (None, a bool) or passes."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    non_test_defs = [
        n
        for n in tree.body
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        and not ("test" in n.name.lower() and any(isinstance(x, ast.Assert) for x in ast.walk(n)))
    ]
    if not non_test_defs:
        return False
    for fn in non_test_defs:
        stmts = [
            s
            for s in fn.body
            if not (
                isinstance(s, ast.Expr)
                and isinstance(s.value, ast.Constant)
                and isinstance(s.value.value, str)
            )
        ]
        if not stmts:
            continue
        if all(
            isinstance(s, ast.Pass)
            or (
                isinstance(s, ast.Expr)
                and isinstance(s.value, ast.Constant)
                and s.value.value is Ellipsis
            )
            for s in stmts
        ):
            continue
        if len(stmts) == 1 and isinstance(stmts[0], ast.Return):
            val = stmts[0].value
            if val is None or (
                isinstance(val, ast.Constant) and (val.value is None or type(val.value) is bool)
            ):
                continue
        return False
    return True


def has_comment_annotated_placeholder_stub(code: str) -> bool:
    """True when a function holds a stub (pass, ..., NotImplementedError) and a placeholder note."""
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
            if (
                isinstance(sub, ast.Expr)
                and isinstance(sub.value, ast.Constant)
                and sub.value.value is Ellipsis
            ):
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
    """True iff top-level code outside `def`/`async def`/`class` calls `print(...)`."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return False
    for stmt in tree.body:
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for sub in ast.walk(stmt):
            if (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Name)
                and sub.func.id == "print"
            ):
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
    if not _facade("assistant_python_conciseness_ok", assistant_python_conciseness_ok)(asst_text):
        return False
    if (
        _facade("rendered_sft_token_length", rendered_sft_token_length)(document)
        > MAX_SFT_BPE_TOKENS
    ):
        return False
    if info["has_executable_assert"] or info["has_top_level_call"]:
        return sandbox_verify_python_snippet(code)
    return True


def _keep_python_synth_common(document: dict[str, Any]) -> bool:
    """Train-side quality check shared by the SmolTalk and Magicoder Python filters."""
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


def keep_smoltalk_python_synth(
    document: dict[str, Any], record: dict[str, Any] | None = None
) -> bool:
    """Keep a train-side SmolTalk row whose answer is a concise standard-library Python function."""
    return _keep_python_synth_common(document)


def keep_magicoder_python_synth(
    document: dict[str, Any], record: dict[str, Any] | None = None
) -> bool:
    """Keep a train-side Magicoder row whose answer is a concise standard-library function."""
    return _keep_python_synth_common(document)


def _assistant_starts_with_python_fence(document: dict[str, Any]) -> bool:
    """True when the answer opens with a ```python fence (no prose before the code)."""
    msgs = document.get("messages")
    if not isinstance(msgs, list) or len(msgs) != 2 or not isinstance(msgs[1], dict):
        return False
    asst_text = msgs[1].get("content")
    return isinstance(asst_text, str) and asst_text.lstrip().startswith("```python")


def _has_single_top_def(document: dict[str, Any]) -> bool:
    """True when the answer's program defines exactly one top-level function."""
    msgs = document.get("messages")
    if not isinstance(msgs, list) or len(msgs) != 2 or not isinstance(msgs[1], dict):
        return False
    asst_text = msgs[1].get("content")
    if not isinstance(asst_text, str) or "```python" not in asst_text:
        return False
    code = extract_program(asst_text)
    info = analyze_python_synth_code(code)
    return info is not None and info["num_top_defs"] == 1


def _code_blocks_have_classdef(asst_text: str) -> bool:
    """True when a code block of the answer defines a class, or no block parses."""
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
    """True for a short prompt and short answer with Python code and no class, like MBPP."""
    msgs = document.get("messages")
    if (
        not isinstance(msgs, list)
        or len(msgs) != 2
        or not isinstance(msgs[0], dict)
        or not isinstance(msgs[1], dict)
    ):
        return False
    user_text = msgs[0].get("content")
    asst_text = msgs[1].get("content")
    if not isinstance(user_text, str) or not isinstance(asst_text, str):
        return False
    if (
        len(user_text) > MAX_SMOLTALK_1DEF_MBPP_USER_CHARS
        or len(asst_text) > MAX_SMOLTALK_1DEF_MBPP_ASST_CHARS
    ):
        return False
    if "```python" not in asst_text:
        return False
    return not _code_blocks_have_classdef(asst_text)


def keep_smoltalk_py_qwen_selected(
    document: dict[str, Any], record: dict[str, Any] | None = None
) -> bool:
    """Keep a SmolTalk Python row that is in the Qwen allowlist and passes the quality checks."""
    return _check_env_allowlist(
        document, "CS433_SMOLTALK_PY_ALLOWLIST", "CS433_SMOLTALK_PY_ALLOWLIST_SHA256"
    ) and keep_smoltalk_python_synth(document, record)


def keep_smoltalk_py_qwen_1def_mbpp(
    document: dict[str, Any], record: dict[str, Any] | None = None
) -> bool:
    """Keep an allowlisted SmolTalk row shaped like MBPP: short, one top-level function, clean."""
    return (
        _check_env_allowlist(
            document, "CS433_SMOLTALK_PY_ALLOWLIST", "CS433_SMOLTALK_PY_ALLOWLIST_SHA256"
        )
        and _is_mbpp_shaped_1def(document)
        and _has_single_top_def(document)
        and keep_smoltalk_python_synth(document, record)
    )


def keep_magicoder_py_qwen_selected(
    document: dict[str, Any], record: dict[str, Any] | None = None
) -> bool:
    """Keep a Magicoder Python row that is in the Qwen allowlist and passes the quality checks."""
    return _check_env_allowlist(
        document, "CS433_MAGICODER_PY_ALLOWLIST", "CS433_MAGICODER_PY_ALLOWLIST_SHA256"
    ) and keep_magicoder_python_synth(document, record)


def keep_magicoder_py_qwen_purebare(
    document: dict[str, Any], record: dict[str, Any] | None = None
) -> bool:
    """Keep an allowlisted Magicoder row whose answer starts with the code fence and is clean."""
    return (
        _check_env_allowlist(
            document, "CS433_MAGICODER_PY_ALLOWLIST", "CS433_MAGICODER_PY_ALLOWLIST_SHA256"
        )
        and _assistant_starts_with_python_fence(document)
        and keep_magicoder_python_synth(document, record)
    )
