"""Inspect failed development evaluation items from archived outputs with optional replay."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any
from unittest.mock import patch

from . import decision as official
from ._common import (
    decode_json,
    make_receipt,
    read_json,
    require,
    sha256_file,
    source_revision,
)

_MAX_TARGETS = 8
_MATH_FORMATS = (
    ("hashes", r"####\s*([^\n]*)"),
    ("answer_is", r"answer is[:\s]*([^\n]*)"),
    ("boxed", r"\\boxed\{([^}]*)\}"),
)
_CODE_FENCE = r"```(?:python|py)?[^\n]*\n"
_EXCEPTION_RE = re.compile(r"([A-Za-z_][\w.]*)\b(?::.*)?\Z", re.ASCII)
_TRACEBACK_FRAME_RE = re.compile(r'^  File "([^"\n]+)", line (\d+)(?:, in .*|)$', re.MULTILINE)


def _observed(**fields: Any) -> dict[str, Any]:
    return {"status": "observed", **fields}


def _missing(reason: str) -> dict[str, Any]:
    return {"status": "not_observed", "reason": reason}


def _load_suite_items(suite_dir: Path) -> dict[tuple[str, str], dict[str, Any]]:
    items: dict[tuple[str, str], dict[str, Any]] = {}
    for name in sorted(suite_dir.glob("*.jsonl")):
        for line in name.read_bytes().splitlines():
            if not line.strip():
                continue
            item = decode_json(line)
            items[official.item_key(item)] = item
    return items


def _check_archive(item: dict[str, Any], row: dict[str, Any]) -> dict[str, Any]:
    from tasks.eval_suite import extract_program, score_item

    if row["family"] == "math":
        correct, extracted = score_item(item, row["output"])
        require((bool(correct) and not row["over_allowance"]) == row["correct"], "archived math score mismatch")
    else:
        extracted = extract_program(row["output"])
    require(extracted == row["extracted"], "archived extraction differs from exact scorer input")
    return _observed(extracted=extracted)


def _check_syntax(item: dict[str, Any], extracted: str) -> dict[str, Any]:
    if item["family"] != "code" or not extracted.strip():
        return _missing("no_nonempty_code_to_compile")
    from tasks.eval_suite import build_program

    try:
        compile(build_program(item, extracted, item["test"]), "<llm>", "exec", dont_inherit=True)
    except SyntaxError as exc:
        return _observed(kind="syntax_error", exception_type=type(exc).__name__, line=exc.lineno, column=exc.offset)
    except (OverflowError, RecursionError):
        return _missing("compiler_resource_limit")
    return _observed(kind="compiled")


def _check_parser(item: dict[str, Any], row: dict[str, Any], raw: str) -> dict[str, Any]:
    from tasks.eval_suite import (
        NUMBER_RE,
        extract_math_answer,
        extract_program,
        score_item,
    )

    labels: list[str] = []
    alternatives: list[dict[str, Any]] = []
    if item["family"] == "math":
        extracted = extract_math_answer(raw)
        if extracted is None:
            labels.append("missing_extractable_answer")
        elif extracted == row["extracted"] and not score_item(item, row["output"])[0]:
            candidates = [
                (kind, extract_math_answer(match.group(0)))
                for kind, pattern in _MATH_FORMATS
                for match in re.finditer(pattern, raw, flags=re.IGNORECASE)
            ]
            trailing = list(NUMBER_RE.finditer(raw))
            if trailing:
                candidates.append(("trailing_number", extract_math_answer(trailing[-1].group(0))))
            for kind, value in dict.fromkeys(candidates):
                if value is not None and value != extracted and score_item(item, f"#### {value}")[0]:
                    alternatives.append({"format": kind, "value": value})
            if alternatives:
                labels.append("parser_precedence")
    else:
        extracted = extract_program(raw)
        if not row["extracted"].strip():
            labels.append("empty_extracted_program")
        if re.search(_CODE_FENCE + r"(?:[^`]|`(?!``))*\Z", raw) and not re.search(_CODE_FENCE + r".*?```", raw, re.DOTALL):
            labels.append("unterminated_code_fence")
    return _observed(
        raw_extracted=extracted,
        scorer_extracted=row["extracted"],
        format_observations=labels,
        matching_alternatives=alternatives,
    )


def _classify_execution(item: dict[str, Any], code: str, result: Any) -> dict[str, Any]:
    from tasks.eval_suite import build_program

    exception_type = origin = line = None
    if not result.success and not result.timeout and result.stderr.startswith("Traceback (most recent call last):"):
        frames = _TRACEBACK_FRAME_RE.findall(result.stderr)
        candidate = _EXCEPTION_RE.fullmatch(result.error or "")
        if frames and candidate:
            exception_type = candidate[1]
            filename, raw_line = frames[-1]
            if filename == "<llm>":
                line = int(raw_line)
                test_start = build_program(item, code, "").count("\n")
                origin = "test" if line >= test_start else "imports_or_candidate"
            else:
                origin = "external"
    return _observed(
        success=result.success,
        timeout=result.timeout,
        memory_exceeded=result.memory_exceeded,
        exception_type=exception_type,
        failure_origin=origin,
        failure_line=line,
    )


def _replay_score_code(item: dict[str, Any], output: str) -> dict[str, Any]:
    from tasks import eval_suite

    if item["family"] != "code" or not eval_suite.extract_program(output).strip():
        return _missing("no_executable_code")
    observed: list[Any] = []
    real_exec = eval_suite.execute_code

    def record(*args: Any, **kwargs: Any) -> Any:
        res = real_exec(*args, **kwargs)
        observed.append(res)
        return res

    with patch.object(eval_suite, "execute_code", record):
        _, extracted = eval_suite.score_item(item, output)
    require(len(observed) == 1, "scorer did not execute exactly once")
    return _classify_execution(item, extracted, observed[0])


def _labels_for_evidence(evidence: dict[str, Any]) -> list[str]:
    labels = list(evidence["parser"].get("format_observations", []))
    syntax = evidence["syntax"].get("kind") == "syntax_error"
    if syntax:
        labels.append("syntax_error")
    execution = evidence["execution"]
    if execution.get("timeout"):
        labels.append("execution_timeout")
    if execution.get("memory_exceeded"):
        labels.append("memory_limit_reported")
    exc = execution.get("exception_type")
    if exc is not None and exc != "SyntaxError" and not syntax and not execution.get("timeout"):
        if execution.get("failure_origin") == "test" and exc == "AssertionError":
            labels.append("test_assertion_failure")
        else:
            labels.append("execution_exception")
    return labels


def _diagnose_command(args: Any) -> dict[str, Any]:
    """Inspect failed items from an archived eval JSONL, optionally replaying code execution."""
    summary = read_json(args.summary)
    rows = official.read_official_rows(args.rows)
    official.validate_official(summary, rows)
    suite_items = _load_suite_items(args.suite)

    failed_rows = [(key, row) for key, row in sorted(rows.items()) if not row["correct"]]
    if args.item_id:
        wanted = set(args.item_id)
        selected = [(key, row) for key, row in failed_rows if key[1] in wanted]
        require(len(selected) == len(wanted), "requested --item-id not found among failed rows")
    else:
        selected = failed_rows[: min(args.limit, _MAX_TARGETS)]

    findings: list[dict[str, Any]] = []
    for key, row in selected:
        item = suite_items[key]
        archive_info = _check_archive(item, row)
        syntax_info = _check_syntax(item, archive_info["extracted"])
        parser_info = _check_parser(item, row, row["output"])
        exec_info = _replay_score_code(item, row["output"]) if args.replay else _missing("archive_mode_only")
        evidence = {
            "archive": archive_info,
            "syntax": syntax_info,
            "parser": parser_info,
            "execution": exec_info,
        }
        findings.append({
            "subset": key[0],
            "id": key[1],
            "family": row["family"],
            "tokens": row.get("tokens"),
            "over_allowance": row.get("over_allowance"),
            "labels": _labels_for_evidence(evidence),
            "evidence": evidence,
        })

    return make_receipt(
        "diagnose",
        args.run_id,
        status="ok",
        scope="replayed_failure_diagnosis" if args.replay else "archived_failure_diagnosis",
        source_revision=source_revision(),
        model=summary.get("model"),
        rows_sha256=sha256_file(args.rows),
        failed_total=len(failed_rows),
        inspected_count=len(findings),
        findings=findings,
    )


def register(subparsers: Any) -> None:
    """Register the `diagnose` subcommand."""
    cmd = subparsers.add_parser("diagnose", help="classify failed eval items from archive or optional replay")
    cmd.add_argument("--summary", type=Path, required=True)
    cmd.add_argument("--rows", type=Path, required=True)
    cmd.add_argument("--suite", type=Path, required=True)
    cmd.add_argument("--item-id", action="append", help="specific failed item ID(s) to inspect")
    cmd.add_argument("--limit", type=int, default=_MAX_TARGETS)
    cmd.add_argument("--replay", action="store_true", help="execute extracted code against item tests")
    cmd.set_defaults(handler=_diagnose_command)
