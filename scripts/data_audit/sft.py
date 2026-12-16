"""Read-only audit of the raw SFT sources and of the SFT data built from them.

It reads the cached publisher files and the built `train.jsonl`/`val.jsonl` of the sources named
in a data config, checks every conversation (roles, calculator traces, code that parses and
defines the expected entry point, final answers) and counts problem families shared across
sources. Nothing is downloaded and no code from the data is run. The JSON report has aggregate
counts plus a few sampled excerpts per flag, for a person to review.

Usage:
    python -m scripts.data_audit sft --config configs/data/final_sft_stageC.json \\
        --sources final_gsm8k,final_mbpp
"""

import argparse
import ast
import json
import multiprocessing
import operator
import os
import random
import re
import sqlite3
from collections import Counter, deque
from concurrent.futures import CancelledError, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import closing, nullcontext
from fractions import Fraction
from hashlib import sha256
from itertools import islice
from pathlib import Path
from tempfile import TemporaryDirectory

# Publisher, config, splits and task name of each SFT source, as in prepare_data._sft_registry.
CATALOG = {
    "gsm8k": ("openai/gsm8k", "main", ("train",), "gsm8k", "GSM8K", "ds"),
    "mbpp": (
        "google-research-datasets/mbpp",
        "full",
        ("train", "prompt", "validation"),
        "mbpp",
        "MBPP",
        "rows",
    ),
    "tinygsm": ("TinyGSM/TinyGSM", "default", ("train",), "tinygsm", "TinyGSM", "table"),
    "metamathqa": ("meta-math/MetaMathQA", "default", ("train",), "metamath", "MetaMathQA", "rows"),
    "magicoder": (
        "ise-uiuc/Magicoder-OSS-Instruct-75K",
        "default",
        ("train",),
        "magicoder",
        "Magicoder",
        "rows",
    ),
    "smoltalk": (
        "HuggingFaceTB/smol-smoltalk",
        "default",
        ("train",),
        "smoltalk",
        "SmolTalk",
        "ds",
    ),
}
RAW_FIELDS = {
    "gsm8k": ("question", "answer"),
    "mbpp": ("text", "code", "test_list", "task_id"),
    "tinygsm": ("question", "code"),
    "metamathqa": ("query", "response", "original_question", "type"),
    "magicoder": ("problem", "solution", "lang"),
    "smoltalk": ("messages", "source"),
}
# One sentence per source, printed in the report: why the source is in the SFT mix.
RECIPE_HYPOTHESES = {
    "gsm8k": "Keep a calculator-format anchor. Distinguish wrong tool results from legitimate "
    "questions without tool calls before trying a trace-clean variant.",
    "mbpp": "Keep an MBPP-format anchor, but compare upweighting against broader Python coverage: "
    "repeated exposure to a few weakly specified references need not improve hidden-test "
    "robustness.",
    "tinygsm": "Use this for solution() alignment; compare a smaller structurally valid set to a "
    "larger slice if malformed functions or repeated templates are common.",
    "metamathqa": "If augmentations concentrate on a few originals or disagree on the same prompt, "
    "compare less MetaMathQA exposure to extra GSM8K at equal SFT compute.",
    "magicoder": "If many completions are fragmentary, multi-program, or lose supervision at the "
    "context limit, compare a compact Python subset against unfiltered exposure; judge "
    "transfer on code validation.",
    "smoltalk": "Treat general dialogue as a capped control. Compare reduced/no exposure against "
    "math/code at equal SFT compute if general turns consume most of its supervision.",
}
# Final-answer markers and number formats of the math sources.
FINAL_MARKER = {
    "gsm8k": re.compile(r"^[ \t]*####[ \t]*([^\r\n]*)", re.MULTILINE),
    "metamathqa": re.compile(r"\bThe answer is[ \t]*:[ \t]*([^\r\n]*)", re.IGNORECASE),
}
NUMBER = r"[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]+)?|[0-9]+(?:\.[0-9]+)?|\.[0-9]+)"
ANSWER_NUMBER = re.compile(rf"\$?({NUMBER})(?:\s*/\s*({NUMBER}))?\.?")
TEMPLATE_NUMBER = re.compile(rf"(?<![\w.]){NUMBER}")
ARITHMETIC = re.compile(r"[0-9*+/.() -]+")
OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}
# A single ```python block, and code blocks inside a prompt.
FENCE = re.compile(r"^\s*```(?:python|py)?[ \t]*\n(.*?)\n[ \t]*```\s*$", re.DOTALL | re.IGNORECASE)
PROMPT_FENCE = re.compile(
    r"^```(?:python|py)?[ \t]*\n(.*?)^```[ \t]*$", re.MULTILINE | re.DOTALL | re.IGNORECASE
)
# Longest code parsed, and rows per formatter batch.
PYTHON_SIZE_LIMIT = 64_000
BATCH_SIZE = 256
# Flags that mark a broken row; UNCHECKABLE_FLAGS mark rows the audit cannot judge.
DEFECT_FLAGS = frozenset(
    {
        "blank_assistant_turn",
        "blank_turn",
        "catalog_subset_tag_missing",
        "code_completion_not_string",
        "empty_extracted_python",
        "expected_single_python_fence_missing",
        "explicit_label_markers_disagree",
        "forbidden_or_unknown_mbpp_task_id",
        "invalid_built_json",
        "invalid_messages",
        "invalid_system_content",
        "invalid_turn_content",
        "missing_user_assistant_pair",
        "official_formatter_rejected_row",
        "orphan_tool_output",
        "python_parse_failed",
        "raw_mbpp_tests_missing",
        "raw_python_blank_or_nontext",
        "raw_question_blank_or_nontext",
        "required_solution_entrypoint_missing",
        "role_order_invalid",
        "solution_requires_arguments",
        "tool_arithmetic_mismatch",
        "tool_call_without_output",
    }
)
UNCHECKABLE_FLAGS = frozenset(
    {
        "explicit_final_not_simple_numeric",
        "multiple_magicoder_prompt_definitions",
        "python_parse_size_limit",
        "tool_expression_uncheckable",
        "tool_output_not_numeric",
        "visible_mbpp_entrypoint_unresolved",
    }
)


class Scan:
    """Per-source counters of flags and tokens, with reservoir-sampled excerpts per flag."""

    def __init__(self, seed, size):
        self.seed = seed
        self.size = size
        self.counts = Counter()
        self.defects = Counter()
        self.uncheckable = Counter()
        self.review_flags = Counter()
        self.review = {}
        self.tokens = Counter()

    def add(self, locator, issues, conversation=None, raw=None):
        """Count the flags of one record and keep it as a sample with reservoir sampling."""
        self.defects.update(issues & DEFECT_FLAGS)
        self.uncheckable.update(issues & UNCHECKABLE_FLAGS)
        self.review_flags.update(issues - DEFECT_FLAGS - UNCHECKABLE_FLAGS)
        for bucket in ("random", *sorted(issues)):
            if bucket not in self.review:
                self.review[bucket] = (random.Random(f"{self.seed}:{bucket}"), 0, [])
            rng, seen, samples = self.review[bucket]
            limit = self.size if bucket == "random" else min(self.size, 3)
            slot = seen if seen < limit else rng.randrange(seen + 1)
            if slot < limit:
                packet = {"locator": locator, "flags": sorted(issues)}
                messages = conversation.get("messages") if isinstance(conversation, dict) else None
                if isinstance(messages, list):
                    packet["messages"] = [preview(m, 1400) for m in messages[:2]]
                    if len(messages) > 2:
                        packet["messages"].append(preview(messages[-1], 1400))
                        packet["omitted_turns"] = len(messages) - 3
                if raw:
                    packet["raw"] = {k: preview(v, 850) for k, v in raw.items()}
                if slot == len(samples):
                    samples.append(packet)
                else:
                    samples[slot] = packet
            self.review[bucket] = (rng, seen + 1, samples)

    def report(self, tokenizer):
        """Return the counts and the sampled excerpts as a JSON-ready dict."""
        return {
            "counts": dict(self.counts),
            "defect_records": dict(self.defects),
            "uncheckable_records": dict(self.uncheckable),
            "review_flag_records": dict(self.review_flags),
            "tokens": dict(self.tokens) if tokenizer is not None else None,
            "random_review": self.review.get("random", (None, 0, []))[2],
            "targeted_review": {
                key: entry[2] for key, entry in self.review.items() if key != "random"
            },
        }


def preview(value, limit):
    """Shorten a value (or a message's content) to at most `limit` characters, keeping both ends."""
    if isinstance(value, dict) and isinstance(value.get("role"), str) and "content" in value:
        return {"role": value["role"], "content": preview(value["content"], limit)}
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
    if len(text) <= limit:
        return text
    half = limit // 2
    return text[:half] + "\n[...excerpt...]\n" + text[-half:]


def number(text):
    """Parse a final or tool-output number (commas, $ and a/b allowed) as a Fraction."""
    if len(text) > 128:
        return None
    match = ANSWER_NUMBER.fullmatch(text.strip())
    if match is None:
        return None
    try:
        value = Fraction(match[1].replace(",", ""))
        return value / Fraction(match[2].replace(",", "")) if match[2] else value
    except (ValueError, ZeroDivisionError):
        return None


def arithmetic(expression):
    """Evaluate a calculator expression of + - * / on exact fractions, or None."""
    text = expression.replace(",", "").strip()
    if len(text) > 256 or not ARITHMETIC.fullmatch(text):
        return None

    def calculate(node):
        """Evaluate one AST node with the literals read from the source text."""
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return Fraction(text[node.col_offset : node.end_col_offset])
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = calculate(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
            return OPERATORS[type(node.op)](calculate(node.left), calculate(node.right))
        raise ValueError("not restricted arithmetic")

    try:
        return calculate(ast.parse(text, mode="eval").body)
    except (SyntaxError, ValueError, ZeroDivisionError):
        return None


def check_traces(parts, final, counts, issues):
    """Flag calculator calls without output, wrong results and echoes that disagree."""
    last = None
    for i, part in enumerate(parts):
        if part["type"] == "python_output" and (not i or parts[i - 1]["type"] != "python"):
            issues.add("orphan_tool_output")
        if part["type"] != "python":
            continue
        counts["tool_calls"] += 1
        last = None
        if i + 1 == len(parts) or parts[i + 1]["type"] != "python_output":
            issues.add("tool_call_without_output")
            continue
        last = number(parts[i + 1]["text"])
        expected = arithmetic(part["text"])
        if last is None:
            issues.add("tool_output_not_numeric")
        if expected is None:
            issues.add("tool_expression_uncheckable")
        if last is None or expected is None:
            continue
        counts["tool_calls_compared"] += 1
        if abs(last - expected) > max(Fraction(1), abs(expected)) / 10**9:
            counts["tool_call_mismatches"] += 1
            issues.add("tool_arithmetic_mismatch")
        if i + 2 < len(parts) and parts[i + 2]["type"] == "text":
            echo = re.match(rf"[ \t]*\$?({NUMBER})", parts[i + 2]["text"])
            echoed = number(echo[1]) if echo else None
            if echoed is not None and echoed != last:
                issues.add("tool_prose_echo_mismatch_candidate")
    if last is not None and final is not None and last != final:
        issues.add("last_tool_and_final_differ_candidate")


def prompt_entrypoints(prompt):
    """Function names called in the MBPP prompt's visible assert."""
    visible = prompt.rpartition("\nYour code should pass this test:\n")[2]
    if not visible or len(visible) > PYTHON_SIZE_LIMIT:
        return set()
    try:
        tree = ast.parse(visible)
    except (SyntaxError, RecursionError, ValueError):
        return set()
    return {
        node.func.id
        for stmt in tree.body
        if isinstance(stmt, ast.Assert)
        for node in ast.walk(stmt.test)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }


def magicoder_entrypoints(prompt):
    """Function names defined in the code blocks of a Magicoder prompt."""
    if len(prompt) > PYTHON_SIZE_LIMIT:
        return set()
    names = set()
    for match in PROMPT_FENCE.finditer(prompt):
        try:
            tree = ast.parse(match[1])
        except (SyntaxError, RecursionError, ValueError):
            continue
        names.update(
            stmt.name
            for stmt in tree.body
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
        )
    return names


def check_solution_signature(function, issues):
    """Flag a TinyGSM `solution()` that needs arguments or returns a non-scalar."""
    args = function.args
    if len(args.posonlyargs) + len(args.args) > len(args.defaults) or None in args.kw_defaults:
        issues.add("solution_requires_arguments")
    assignments = {}
    for stmt in function.body:
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, ast.Name):
                    assignments[target.id] = stmt.value
        elif isinstance(stmt, ast.Return):
            value = stmt.value
            if isinstance(value, ast.Name):
                value = assignments.get(value.id)
            if isinstance(value, (ast.Tuple, ast.List, ast.Set, ast.Dict)) or (
                isinstance(value, ast.Constant) and type(value.value) not in (int, float)
            ):
                issues.add("solution_nonscalar_return_candidate")


def check_code(source, prompt, completion, counts, issues):
    """Flag code answers that do not parse or lack the expected entry point."""
    from tasks.eval_suite import extract_program

    if len(completion) > PYTHON_SIZE_LIMIT:
        issues.add("python_parse_size_limit")
        return
    if source in ("mbpp", "tinygsm") and not FENCE.fullmatch(completion):
        issues.add("expected_single_python_fence_missing")
    if source == "magicoder" and completion.count("```") > 2:
        issues.add("multiple_code_fences_candidate")
    program = extract_program(completion)
    if not program.strip():
        issues.add("empty_extracted_python")
        return
    counts["python_parse_attempted"] += 1
    try:
        tree = ast.parse(program)
    except (SyntaxError, ValueError, RecursionError):
        issues.add("python_parse_failed")
        return
    counts["python_ast_parsed"] += 1
    if source == "tinygsm":
        expected = {"solution"}
    elif source == "mbpp":
        expected = prompt_entrypoints(prompt)
    else:
        expected = magicoder_entrypoints(prompt)
    if len(expected) != 1:
        if source == "mbpp":
            issues.add("visible_mbpp_entrypoint_unresolved")
        elif len(expected) > 1:
            issues.add("multiple_magicoder_prompt_definitions")
        return
    counts["entrypoint_checked"] += 1
    kinds = (ast.FunctionDef,) if source == "tinygsm" else (ast.FunctionDef, ast.AsyncFunctionDef)
    functions = [stmt for stmt in tree.body if isinstance(stmt, kinds) and stmt.name in expected]
    if not functions:
        issues.add(
            "required_solution_entrypoint_missing"
            if source == "tinygsm"
            else "top_level_entrypoint_missing_candidate"
        )
    elif source == "tinygsm":
        check_solution_signature(functions[-1], issues)


def check_conversation(source, conversation, scan, issues, tokenizer, context, cached_tokens=None):
    """Check one conversation; return (prompt, final answer, token counts) or Nones."""
    messages = conversation.get("messages") if isinstance(conversation, dict) else None
    if (
        not isinstance(messages, list)
        or not messages
        or not all(isinstance(m, dict) for m in messages)
    ):
        issues.add("invalid_messages")
        return None, None, None
    body = messages[1:] if messages[0].get("role") == "system" else messages
    valid = len(body) >= 2
    if not valid:
        issues.add("missing_user_assistant_pair")
    if body is not messages:
        system_content = messages[0].get("content")
        if not isinstance(system_content, str):
            issues.add("invalid_system_content")
            valid = False
        elif not system_content.strip():
            issues.add("blank_system_turn")
    for i, m in enumerate(body):
        role, content = m.get("role"), m.get("content")
        if role != ("assistant" if i % 2 else "user"):
            issues.add("role_order_invalid")
            valid = False
        if isinstance(content, str):
            if not content.strip():
                issues.add("blank_turn")
        elif (
            role == "assistant"
            and isinstance(content, list)
            and all(
                isinstance(p, dict)
                and p.get("type") in ("text", "python", "python_output")
                and isinstance(p.get("text"), str)
                for p in content
            )
        ):
            if source != "gsm8k":
                issues.add("unexpected_typed_content")
            if not any(p["text"].strip() for p in content if p["type"] != "python_output"):
                issues.add("blank_assistant_turn")
        else:
            issues.add("invalid_turn_content")
            valid = False
    if not valid:
        return None, None, None
    if len(body) % 2:
        issues.add("trailing_user_turn")
    scan.counts["renderable_records"] += 1
    scan.counts["assistant_turns"] += len(body) // 2
    token_counts = cached_tokens
    if tokenizer is not None:
        if token_counts is None:
            _, mask = tokenizer.render_conversation(conversation, max_tokens=context + 1)
            token_counts = (len(mask) - 1, sum(islice(mask, 1, None)))
            scan.tokens["tokenizer_renders"] += 1
        else:
            scan.tokens["exact_raw_count_reuses"] += 1
        targets, supervised = token_counts
        scan.tokens.update(
            {
                "records": 1,
                "in_context_target_tokens": targets,
                "in_context_supervised_tokens": supervised,
                "at_row_capacity_records": targets == context,
                "no_supervision_in_context_records": supervised == 0,
            }
        )
        if targets == context:
            issues.add("at_row_capacity")
    prompt = body[0]["content"]
    # For general chat, later user messages can change the intent; only the opener is grouped.
    response = body[1]["content"]
    final = None
    if source in FINAL_MARKER:
        text = (
            response
            if isinstance(response, str)
            else "".join(p["text"] for p in response if p["type"] == "text")
        )
        markers = list(FINAL_MARKER[source].finditer(text))
        scan.counts["explicit_final_checked"] += 1
        if not markers:
            issues.add("explicit_final_marker_missing")
        else:
            if len(markers) > 1:
                issues.add("multiple_explicit_final_markers")
            if text[markers[-1].end() :].strip():
                issues.add("final_marker_not_last_line")
            final = number(markers[-1][1])
            if final is None:
                issues.add("explicit_final_not_simple_numeric")
            else:
                scan.counts["simple_numeric_finals"] += 1
                if "/" in markers[-1][1]:
                    from tasks.eval_suite import extract_math_answer

                    if number(extract_math_answer(text) or "") != final:
                        issues.add("fraction_label_differs_from_official_extraction")
                if source == "metamathqa":
                    gsm_markers = list(FINAL_MARKER["gsm8k"].finditer(text))
                    hash_label = number(gsm_markers[-1][1]) if gsm_markers else None
                    if hash_label is not None and hash_label != final:
                        issues.add("explicit_label_markers_disagree")
        if source == "gsm8k":
            if not isinstance(response, list):
                issues.add("gsm8k_tool_parts_missing")
            else:
                if "<<" in text or ">>" in text:
                    issues.add("unparsed_tool_marker_candidate")
                if any(p["type"] == "python" for p in response):
                    scan.counts["records_with_tool_calls"] += 1
                check_traces(response, final, scan.counts, issues)
    elif source in ("mbpp", "tinygsm", "magicoder"):
        if isinstance(response, str):
            check_code(source, prompt, response, scan.counts, issues)
        else:
            issues.add("code_completion_not_string")
    return prompt, final, token_counts


def normalized(text):
    """Collapse whitespace."""
    return " ".join(text.split())


def digest(value):
    """SHA-256 of a value's canonical JSON, for problem-family keys."""
    return sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).digest()


INSERT_FAMILY = """INSERT INTO families VALUES (?, ?, ?, ?, 1, ?, NULL)
    ON CONFLICT(view, kind, key, answer) DO UPDATE
    SET n=n+1, second_locator=coalesce(second_locator,excluded.locator)"""
INSERT_RENDERED = """INSERT INTO rendered VALUES (?, ?, 1, ?, ?, ?)
    ON CONFLICT(source, digest) DO UPDATE SET n=n+1"""


def add_families(rows, view, source, prompt, final, locator, raw=None):
    """Record the problem identity and family of a row in the family database."""
    if not prompt or not prompt.strip():
        return
    question = normalized(prompt)
    families = [("prompt", question, str(final) if final is not None else "")]
    if source == "tinygsm":
        question = normalized(prompt.partition("\n")[2]) or question
    if source in ("gsm8k", "metamathqa", "tinygsm"):
        template, substitutions = TEMPLATE_NUMBER.subn("<number>", question)
        if substitutions:
            families.append(("number_masked_template", template, ""))
    if (
        source == "metamathqa"
        and raw
        and isinstance(raw.get("original_question"), str)
        and raw["original_question"].strip()
    ):
        families.append(("original_question", normalized(raw["original_question"]), ""))
    encoded_locator = json.dumps(locator)
    rows.extend(
        (view, kind, digest(key), answer, encoded_locator) for kind, key, answer in families
    )


def summarize_families(db, view, source, size):
    """Count problem families shared across sources and splits."""
    reports = {}
    for kind, families, repeated, records, conflicting in db.execute(
        """SELECT kind, count(*), sum(total > 1), sum(CASE WHEN total > 1 THEN total ELSE 0 END), sum(labels > 1)
           FROM (SELECT kind, sum(n) total, sum(answer != '') labels FROM families WHERE view=? GROUP BY kind, key)
           GROUP BY kind""",
        (view,),
    ):
        reports[kind] = {
            "distinct": families,
            "repeated_families": repeated,
            "records_in_repeated_families": records,
        }
        if kind == "prompt":
            reports[kind]["numeric_conflict_candidates"] = (
                conflicting if source in FINAL_MARKER else None
            )
        samples = []
        for key, total, labels in db.execute(
            """SELECT key, sum(n), sum(answer != '') FROM families WHERE view=? AND kind=?
               GROUP BY key HAVING sum(n)>1 ORDER BY sum(answer != '')>1 DESC, sum(n) DESC, key LIMIT ?""",
            (view, kind, size),
        ):
            examples = [
                {
                    "answer": a or None,
                    "records": n,
                    "locators": [json.loads(loc) for loc in (first, second) if loc],
                }
                for a, n, first, second in db.execute(
                    "SELECT answer,n,locator,second_locator FROM families WHERE view=? AND "
                    "kind=? AND key=? "
                    "ORDER BY answer='' ASC, n DESC, answer LIMIT 4",
                    (view, kind, key),
                )
            ]
            samples.append(
                {
                    "family_sha256": key.hex(),
                    "records": total,
                    "distinct_numeric_labels": labels,
                    "examples": examples,
                }
            )
        reports[kind]["targeted_families"] = samples
    return reports


def locate_shards(base, source, split):
    """List the cached publisher files of a source split."""
    repo, subset, *_ = CATALOG[source]
    root = base / "task_data" / repo.replace("/", "--")
    if source == "tinygsm":
        path = root / "00000.parquet"
        return [path] if path.is_file() else []
    root = root / subset / split
    manifest = root / "manifest.json"
    if not manifest.is_file():
        return []
    filenames = json.loads(manifest.read_text(encoding="utf-8"))
    if (
        not isinstance(filenames, list)
        or not filenames
        or not all(
            isinstance(name, str) and re.fullmatch(r"[0-9]+\.parquet", name) for name in filenames
        )
        or len(set(filenames)) != len(filenames)
    ):
        raise ValueError(f"invalid catalog shard manifest {manifest}")
    return [root / name for name in filenames]


def upstream_format(source, row, split, task, field, batch_index):
    """Drive the official formatter without its loading or shuffling constructor."""
    issues = set()
    if source == "mbpp":
        task_id = row.get("task_id")
        if type(task_id) is not int or not (
            1 <= task_id <= 10 if split == "prompt" else 511 <= task_id <= 974
        ):
            return None, {"forbidden_or_unknown_mbpp_task_id"}, True
        if not row.get("test_list"):
            issues.add("raw_mbpp_tests_missing")
        if not isinstance(row.get("text"), str) or not row["text"].strip():
            issues.add("raw_question_blank_or_nontext")
    elif source == "tinygsm":
        if not isinstance(row.get("question"), str) or not row["question"].strip():
            issues.add("raw_question_blank_or_nontext")
        if not isinstance(row.get("code"), str) or not row["code"].strip():
            issues.add("raw_python_blank_or_nontext")
    try:
        if source == "tinygsm":
            return task.get_example(batch_index), issues, False
        setattr(task, field, (row,))
        return task.get_example(0), issues, False
    except (AssertionError, AttributeError, IndexError, KeyError, TypeError, ValueError):
        issues.add("official_formatter_rejected_row")
        return None, issues, True


_WORKER_TOKENIZER = None


def init_check_worker(tokenizer_dir):
    """Load the tokenizer once in each worker process."""
    global _WORKER_TOKENIZER

    # Spawned workers parallelize conversations, not native kernels within each conversation.
    for variable in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "RAYON_NUM_THREADS",
        "ARROW_NUM_THREADS",
    ):
        os.environ[variable] = "1"
    if tokenizer_dir is not None:
        from nanochat.tokenizer import RustBPETokenizer

        _WORKER_TOKENIZER = RustBPETokenizer.from_directory(tokenizer_dir)


def check_raw_batch(source, conversations, context):
    """Check a batch of raw conversations in a worker; return counts and per-row results."""
    scan = Scan(0, 0)
    results = []
    for conversation in conversations:
        if conversation is None:
            results.append(None)
        else:
            issues = set()
            prompt, final, tokens = check_conversation(
                source, conversation, scan, issues, _WORKER_TOKENIZER, context
            )
            results.append((prompt is not None, final, tokens, issues))
    return scan.counts, scan.tokens, results


class _MaterializedColumn:
    """Reuse Python values while exposing the stock formatter's scalar interface."""

    __slots__ = ("_value", "values")

    def __init__(self, column):
        self.values = column.to_pylist()
        self._value = None

    def __getitem__(self, index):
        # TinyGSM.get_example calls .as_py() immediately after indexing.
        """Return the row's value wrapped like a pyarrow scalar."""
        self._value = self.values[index]
        return self

    def as_py(self):
        """The Python value of the scalar."""
        return self._value


def _tinygsm_batch_rows(batch, task):
    """Rows of a TinyGSM batch for the official formatter."""
    names = batch.schema.names
    columns = {name: batch.column(i) for i, name in enumerate(names)}
    if len(names) != 2 or len(columns) != 2:
        # Leave missing or duplicate fields to the original Arrow/formatter path.
        task.table = columns
        return batch.to_pylist()
    task.table = {name: _MaterializedColumn(column) for name, column in columns.items()}
    return (
        dict(zip(names, values))
        for values in zip(*(col.values for col in task.table.values()), strict=True)
    )


def format_raw_batches(path, source, split, task, field):
    """Yield (batch start, conversations) by running the course formatter on the cached files."""
    import pyarrow.parquet as pq

    fields = RAW_FIELDS[source]
    eligibility_field = {"metamathqa": "type", "magicoder": "lang"}.get(source)
    parquet = pq.ParquetFile(path)
    columns = [column for column in fields if column in parquet.schema_arrow.names]
    index = 0
    for batch in parquet.iter_batches(batch_size=BATCH_SIZE, columns=columns):
        counts = Counter(cache_rows=batch.num_rows)
        rows = []
        raw_rows = _tinygsm_batch_rows(batch, task) if source == "tinygsm" else batch.to_pylist()
        for batch_index, row in enumerate(raw_rows):
            locator = {"upstream_split": split, "path": str(path), "row_0_based": index}
            index += 1
            if eligibility_field:
                tag = row.get(eligibility_field)
                if not isinstance(tag, str):
                    rows.append(
                        (locator, {eligibility_field: tag}, None, {"catalog_subset_tag_missing"})
                    )
                    counts["hard_defects"] += 1
                    continue
                if not (tag.startswith("GSM") if source == "metamathqa" else tag == "python"):
                    counts["outside_catalog_subset"] += 1
                    continue
                locator[eligibility_field] = tag
            if source == "metamathqa":
                original = row.get("original_question")
                if not isinstance(original, str) or not original.strip():
                    counts["original_question_unavailable"] += 1
            if source == "mbpp":
                locator["task_id"] = row.get("task_id")
            counts["catalog_eligible_rows"] += 1
            conversation, issues, hard = upstream_format(
                source, row, split, task, field, batch_index
            )
            counts["hard_defects"] += hard
            if conversation is not None:
                counts["officially_formatted_rows"] += 1
            rows.append((locator, row, conversation, issues))
        yield index - batch.num_rows, counts, rows


class RawCheckError(RuntimeError):
    """A submission or result error with a physical upstream batch location."""


def raw_check_result(start, counts, rows, future):
    """Return a finished batch check with its counts and rows."""
    try:
        return counts, rows, future.result()
    except (CancelledError, KeyError, OSError, RuntimeError, TypeError, ValueError) as exc:
        end = start + counts["cache_rows"] - 1
        raise RawCheckError(
            f"rows {start}-{end} (0-based), result: {type(exc).__name__}: {exc}"
        ) from exc


def ordered_raw_checks(batches, pool, workers, source, context):
    """Run the batch checks in a process pool and yield the results in file order."""
    if pool is None:
        for _, counts, rows in batches:
            yield counts, rows, None
        return

    # Consume in physical order so first representatives and seeded reservoirs do not depend
    # on the number of workers.
    pending = deque()
    for start, counts, rows in batches:
        if len(pending) == 2 * workers:
            yield raw_check_result(*pending.popleft())
        try:
            future = pool.submit(check_raw_batch, source, [row[2] for row in rows], context)
        except (BrokenProcessPool, OSError) as exc:
            end = start + counts["cache_rows"] - 1
            raise RawCheckError(
                f"rows {start}-{end} (0-based), submit: {type(exc).__name__}: {exc}"
            ) from exc
        pending.append((start, counts, rows, future))
    for job in pending:
        yield raw_check_result(*job)


def audit_raw(args, db, source, tokenizer, index_built, errors, pool=None):
    """Audit the raw rows of one source and return its report."""
    repo, subset, splits, module, name, field = CATALOG[source]
    report = {"repo": repo, "subset": subset, "expected_splits": splits, "splits": {}}
    view = f"catalog:{source}"
    workers = getattr(args, "scan_workers", 1)
    for split in splits:
        if report.get("worker_check_failed"):
            report["splits"][split] = {"status": "skipped_worker_failure", "counts": None}
            continue
        try:
            shards = locate_shards(args.base_dir, source, split)
        except (OSError, ValueError) as exc:
            errors.append(f"{source}/{split}: {exc}")
            report["splits"][split] = {"status": "unreadable"}
            continue
        if not shards:
            report["splits"][split] = {"status": "unavailable", "counts": None}
            continue
        from importlib import import_module

        import pyarrow as pa

        cls = getattr(import_module(f"tasks.{module}"), name)
        task = cls.__new__(cls)
        scan = Scan(f"{args.seed}:{view}:{split}", args.sample_size)
        complete = True
        family_rows, rendered_rows = [], []

        def readable_batches(path, split=split, task=task):
            """Yield batches of the source, recording unreadable files as errors."""
            nonlocal complete
            try:
                yield from format_raw_batches(path, source, split, task, field)
            except (OSError, pa.ArrowException) as exc:
                # Let the consumer finish already-read batches before marking the split partial.
                complete = False
                errors.append(f"{source}/{split}: cannot read {path}: {exc}")

        for path in shards:
            try:
                batches = readable_batches(path)
                for counts, rows, checked in ordered_raw_checks(
                    batches, pool, workers, source, args.max_seq_len
                ):
                    scan.counts.update(counts)
                    if checked is not None:
                        check_counts, token_counts, results = checked
                        scan.counts.update(check_counts)
                        scan.tokens.update(token_counts)
                    for i, (locator, row, conversation, issues) in enumerate(rows):
                        if conversation is not None:
                            if checked is None:
                                prompt, final, tokens = check_conversation(
                                    source,
                                    conversation,
                                    scan,
                                    issues,
                                    tokenizer,
                                    args.max_seq_len,
                                )
                            else:
                                valid, final, tokens, check_issues = results[i]
                                issues.update(check_issues)
                                messages = conversation["messages"] if valid else None
                                prompt = (
                                    messages[1 if messages[0].get("role") == "system" else 0][
                                        "content"
                                    ]
                                    if valid
                                    else None
                                )
                            if prompt is None:
                                scan.counts["hard_defects"] += 1
                            else:
                                add_families(family_rows, view, source, prompt, final, locator, row)
                                if index_built:
                                    rendered_rows.append(
                                        (
                                            source,
                                            digest(conversation["messages"]),
                                            json.dumps(locator),
                                            *(tokens if tokens is not None else (None, None)),
                                        )
                                    )
                        scan.add(
                            locator,
                            issues,
                            conversation,
                            {k: v for k, v in row.items() if k != "messages"},
                        )
                    db.executemany(INSERT_FAMILY, family_rows)
                    family_rows.clear()
                    if rendered_rows:
                        db.executemany(INSERT_RENDERED, rendered_rows)
                        rendered_rows.clear()
            except RawCheckError as exc:
                complete = False
                report["worker_check_failed"] = True
                exited = isinstance(exc.__cause__, BrokenProcessPool)
                if exited:
                    report["worker_pool_broken"] = True
                failure = "worker exited" if exited else "worker batch failed"
                errors.append(
                    f"{source}/{split}: SFT check {failure}; raw audit incomplete at {path}: {exc}"
                )
                break
        if scan.counts["hard_defects"]:
            errors.append(
                f"{source}/{split}: {scan.counts['hard_defects']} raw rows could not be "
                f"verified/formatted"
            )
        report["splits"][split] = {
            "status": "complete" if complete else "partial",
            "shards": len(shards),
            **scan.report(tokenizer),
        }
        db.commit()
    report["families"] = summarize_families(db, view, source, args.sample_size)
    return report


def plan_built(args, name, source, spec, errors):
    """Find the built splits of one config source and their row counts."""
    root = args.base_dir / "data" / "sft" / name
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file() and not root.exists():
        return {"status": "unavailable", "splits": None}, {}
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest_spec = manifest["spec"]
        if (
            manifest["kind"] != "sft"
            or manifest["name"] != name
            or manifest_spec["registry"] != source
        ):
            raise ValueError("manifest identifies a different SFT source")
        expected = {split: int(manifest["counts"][split]) for split in ("train", "val")}
        outputs = {entry["file"]: entry["content_sha256"] for entry in manifest["outputs"]}
        if len(outputs) != len(manifest["outputs"]):
            raise ValueError("duplicate files in SFT manifest outputs")
        fingerprint = manifest["fingerprint"]
    except (OSError, ValueError, TypeError, KeyError) as exc:
        errors.append(f"{name}: cannot identify official build at {manifest_path}: {exc}")
        return {"status": "unreadable", "splits": None}, {}
    matching = spec is None or spec == manifest_spec
    if not matching:
        errors.append(f"{name}: built SFT manifest spec does not match config")
    report = {
        "status": "available" if matching else "config_mismatch",
        "fingerprint": fingerprint,
        "splits": {},
    }
    splits = {
        root / f"{split}.jsonl": (count, outputs.get(f"{split}.jsonl"), f"{split}.jsonl" in outputs)
        for split, count in expected.items()
    }
    return report, splits


def lookup_rendered(db, source, keys):
    """Look up already rendered rows in the family database by key."""
    if not keys:
        return {}
    params = ",".join("?" for _ in keys)
    return {
        key: (count, locator, (targets, supervised) if targets is not None else None)
        for key, count, locator, targets, supervised in db.execute(
            f"SELECT digest,n,locator,targets,supervised FROM rendered WHERE source=? AND "
            f"digest IN ({params})",
            (source, *keys),
        )
    }


def audit_built(args, db, name, source, plan, raw_status, tokenizer, errors):
    """Audit the built splits of one config source against its raw rows."""
    report, splits = plan
    if not splits:
        return report
    report["upstream_linkage"] = raw_status
    trace_raw = raw_status in ("complete", "partial")
    for path, (count, expected_hash, declared) in splits.items():
        split = path.stem
        view = f"built:{name}:{split}"
        scan = Scan(f"{args.seed}:{view}", args.sample_size)
        if not path.is_file():
            missing = count or declared
            if missing:
                errors.append(f"{name}/{split}: missing declared output {path}")
            report["splits"][split] = {
                "status": "missing" if missing else "empty_by_manifest",
                "manifest_rows": count,
            }
            continue
        file_hasher = sha256()
        try:
            invalid_json = object()
            with path.open("rb") as handle:
                line_number = 0
                while lines := list(islice(handle, BATCH_SIZE)):
                    rows, keys = [], set()
                    for line in lines:
                        line_number += 1
                        file_hasher.update(line)
                        scan.counts["jsonl_rows"] += 1
                        locator = {
                            "path": str(path),
                            "line_1_based": line_number,
                            "built_split": split,
                        }
                        try:
                            conversation = json.loads(line.decode("utf-8"))
                        except ValueError:
                            rows.append((locator, invalid_json, None))
                            continue
                        key = None
                        if (
                            trace_raw
                            and isinstance(conversation, dict)
                            and isinstance(conversation.get("messages"), list)
                        ):
                            key = digest(conversation["messages"])
                            keys.add(key)
                        rows.append((locator, conversation, key))
                    matches = lookup_rendered(db, source, keys)
                    family_rows = []
                    for locator, conversation, key in rows:
                        if conversation is invalid_json:
                            scan.add(locator, {"invalid_built_json"})
                            scan.counts["hard_defects"] += 1
                            continue
                        match = matches.get(key)
                        cached_tokens = match[2] if match is not None else None
                        issues = set()
                        prompt, final, _ = check_conversation(
                            source,
                            conversation,
                            scan,
                            issues,
                            tokenizer,
                            args.max_seq_len,
                            cached_tokens,
                        )
                        if prompt is None:
                            scan.counts["hard_defects"] += 1
                        else:
                            if match is not None:
                                scan.counts["exact_cached_raw_matches"] += 1
                                locator["raw_candidate"] = json.loads(match[1])
                                locator["cached_raw_match_count"] = match[0]
                            elif trace_raw:
                                scan.counts["no_exact_match_in_scanned_raw"] += 1
                            add_families(family_rows, view, source, prompt, final, locator)
                        scan.add(locator, issues, conversation)
                    db.executemany(INSERT_FAMILY, family_rows)
        except OSError as exc:
            errors.append(f"{name}/{split}: cannot read {path}: {exc}")
            status = "partial"
            actual_hash = None
        else:
            status = "scanned"
            actual_hash = file_hasher.hexdigest()
            if actual_hash != expected_hash:
                status = "integrity_error"
                errors.append(
                    f"{name}/{split}: JSONL content SHA-256 {actual_hash} does not match "
                    f"manifest {expected_hash!r}"
                )
            if scan.counts["jsonl_rows"] != count:
                status = "integrity_error"
                errors.append(
                    f"{name}/{split}: scanned {scan.counts['jsonl_rows']} JSONL lines, "
                    f"manifest declares {count}"
                )
        if scan.counts["hard_defects"]:
            errors.append(
                f"{name}/{split}: {scan.counts['hard_defects']} unusable conversation records"
            )
        report["splits"][split] = {
            "status": status,
            "manifest_rows": count,
            "content_sha256": actual_hash,
            "manifest_content_sha256": expected_hash,
            **scan.report(tokenizer),
            "families": summarize_families(db, view, source, args.sample_size),
        }
        db.commit()
    return report


def cross_math_overlap(db, raw, size):
    """Count math problems that appear in more than one source."""
    if not {"gsm8k", "metamathqa"} <= raw.keys() or not all(
        raw[source]["families"].get("prompt") for source in ("gsm8k", "metamathqa")
    ):
        return None
    report = {}
    for kind in ("prompt", "original_question"):
        joins = (
            "FROM families a JOIN families b USING(key) WHERE a.view='catalog:gsm8k' AND "
            "a.kind='prompt' "
            "AND b.view='catalog:metamathqa' AND b.kind=?"
        )
        count, conflicts = db.execute(
            "SELECT count(DISTINCT key), count(DISTINCT CASE WHEN a.answer!='' AND "
            "b.answer!='' AND a.answer!=b.answer "
            "THEN key END) " + joins,
            (kind,),
        ).fetchone()
        examples = [
            {
                "gsm8k": json.loads(a),
                "metamathqa": json.loads(b),
                "gsm8k_label": x or None,
                "metamathqa_label": y or None,
            }
            for a, b, x, y in db.execute(
                "SELECT a.locator,b.locator,a.answer,b.answer "
                + joins
                + " ORDER BY (a.answer!='' AND b.answer!='' AND a.answer!=b.answer) DESC,b.n "
                "DESC,key,a.answer,b.answer LIMIT ?",
                (kind, size),
            )
        ]
        report[kind] = {
            "overlapping_families": count,
            "cross_source_numeric_conflict_candidates": conflicts if kind == "prompt" else None,
            "targeted_examples": examples,
        }
    return report


def audit(args: argparse.Namespace) -> dict:
    """Audit raw and built SFT datasets for formatting, arithmetic/code integrity, and overlap."""
    config = json.loads(Path(args.config).read_text(encoding="utf-8")).get("sft", {})
    names = args.sources if args.sources is not None else config
    errors, sources, raw = [], {}, {}
    if not names:
        errors.append("SFT audit has no selected sources")
    plans = {}
    indexed_registries = set()
    for name in dict.fromkeys(names):
        spec = config.get(name)
        source = spec.get("registry") if spec is not None else name
        if source not in CATALOG:
            errors.append(f"{name}: not a configured alias or approved SFT registry name")
            continue
        plan = plan_built(args, name, source, spec, errors)
        plans[name] = (source, plan)
        if any(path.is_file() for path in plan[1]):
            indexed_registries.add(source)
    tokenizer_dir = args.base_dir / "tokenizer"
    tokenizer = None
    token_status = (
        "unavailable: no cached curriculum tokenizer.pkl; no approximate token metrics substituted"
    )
    if (tokenizer_dir / "tokenizer.pkl").is_file():
        from nanochat.tokenizer import RustBPETokenizer

        tokenizer = RustBPETokenizer.from_directory(tokenizer_dir)
        token_status = (
            f"official renderer, cached artifact at {tokenizer_dir}; tokenizer build lineage "
            f"not reverified"
        )
    workers = getattr(args, "scan_workers", 1)
    executor = (
        ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=init_check_worker,
            initargs=(tokenizer_dir if tokenizer is not None else None,),
        )
        if workers > 1
        else nullcontext()
    )
    with (
        executor as pool,
        TemporaryDirectory(prefix="sft-audit-", dir=args.scratch_dir) as scratch,
        closing(sqlite3.connect(Path(scratch) / "index.sqlite3")) as db,
    ):
        db.executescript("""
            CREATE TABLE families(view TEXT, kind TEXT, key BLOB, answer TEXT, n INTEGER,
                                  locator TEXT, second_locator TEXT, PRIMARY KEY(view,kind,key,answer)) WITHOUT ROWID;
            CREATE TABLE rendered(source TEXT, digest BLOB, n INTEGER, locator TEXT,
                                  targets INTEGER, supervised INTEGER,
                                  PRIMARY KEY(source,digest)) WITHOUT ROWID;
        """)
        worker_check_failed = False
        for name, (source, plan) in plans.items():
            indexed = source in indexed_registries
            if source not in raw:
                if worker_check_failed:
                    repo, subset, splits, *_ = CATALOG[source]
                    raw[source] = {
                        "repo": repo,
                        "subset": subset,
                        "expected_splits": splits,
                        "families": {},
                        "splits": {
                            split: {"status": "skipped_worker_failure", "counts": None}
                            for split in splits
                        },
                    }
                else:
                    raw[source] = audit_raw(args, db, source, tokenizer, indexed, errors, pool)
                    worker_check_failed = raw[source].get("worker_check_failed", False)
            available = [s["status"] for s in raw[source]["splits"].values()]
            if all(status == "complete" for status in available):
                raw_status = "complete"
            elif any(status in ("complete", "partial") for status in available):
                raw_status = "partial"
            else:
                raw_status = "unavailable"
            built = audit_built(
                args,
                db,
                name,
                source,
                plan,
                raw_status if indexed else "not_indexed",
                tokenizer,
                errors,
            )
            if raw_status == "complete":
                coverage = "raw_to_official_formatter"
            elif raw_status == "partial":
                coverage = "partial_raw_to_official_formatter"
            elif built["status"] == "available" and any(
                split["status"] == "scanned" for split in built["splits"].values()
            ):
                coverage = "formatted_only_no_raw_provenance"
            else:
                coverage = "unavailable"
                errors.append(
                    f"{name}: no readable approved raw cache or matching official SFT build"
                )
            sources[name] = {
                "registry": source,
                "coverage": coverage,
                "built": built,
                "recipe_hypothesis": RECIPE_HYPOTHESES[source],
            }
        overlap = cross_math_overlap(db, raw, args.sample_size)
    return {
        "errors": errors,
        "seed": args.seed,
        "sample_size": args.sample_size,
        "context_tokens": args.max_seq_len,
        "tokenizer_status": token_status,
        "sources": sources,
        "raw_by_registry": raw,
        "gsm8k_metamathqa_overlap": overlap,
        "limits": [
            "Reads only the official task_data parquet cache and manifest-backed built "
            "JSONL. It does not fetch data, inspect other HF caches, or read the "
            "evaluation suite.",
            "Raw reviews use physical shard order, not the catalog's shuffled order. Only "
            "get_example and approved subset selection are replayed; filtering, "
            "deduplication, decontamination and build caps are not replayed.",
            "Parallel raw checks consume batches in physical order; the parent retains "
            "formatting, seeded selection, hashing and SQLite writes. Built reads and "
            "hashes are not parallelized here.",
            "Built JSONL SHA-256 and line counts are checked against the manifest while "
            "tracing each built split. Formatted-only coverage requires a matching "
            "manifest and at least one split that passes both checks. An exact "
            "JSON-content match adds one upstream cache candidate, not authoritative "
            "lineage; missing shards, multiple matches, and source revisions limit "
            "attribution.",
            "An omitted count in a scanned split means that check did not fire; "
            "unavailable splits have no observed counts. Defects are observed structural "
            "failures or checked inconsistencies, not a semantic grade. Review flags and "
            "uncheckable cases are counted separately.",
            "Entrypoint checks cover top-level Python definitions: TinyGSM solution(), one "
            "inferred bare call in the MBPP visible assert, or one inferred function name "
            "in Magicoder prompt fences. An alternating conversation ending with a user "
            "turn is accepted and flagged for review.",
            "Calculator comparisons cover bounded literal +, -, *, / arithmetic, without "
            "evaluating dataset code; uncheckable expressions and prose/last-result "
            "disagreements are not proof of wrong answers.",
            "Python parsing checks the official extracted text, not behavior, compile-time "
            "context rules, import availability, or test correctness. The TinyGSM "
            "nonscalar-return check looks only at direct returns and preceding simple "
            "assignments. No dataset program or test is run.",
            "Exact prompt families normalize whitespace only; chat families use openers, "
            "MBPP includes its visible test. Number-masked templates can conflate problems;"
            " MetaMathQA original-question families need cached upstream metadata.",
            "Numeric conflicts use distinct explicit simple decimal/fraction labels on the "
            "same normalized prompt, not template families; rounding, ambiguous wording, "
            "different units, and semantic errors require human review.",
            "Reviews are bounded excerpts with physical locators. Random reservoirs are "
            "uniform within reported splits; flagged reservoirs are capped at three per "
            "flag per split; families are ranked by conflict then size with up to four "
            "label representatives.",
            "Token counts use the official context+1 render and shifted target mask, "
            "without simulated batch packing. At-capacity records can be exactly full or "
            "truncated; this scan does not measure the discarded suffix.",
            "Exact raw-to-built content matches reuse cached counts from the same renderer;"
            " lookup and counting happen during the same pass as the built content hash.",
        ],
    }
