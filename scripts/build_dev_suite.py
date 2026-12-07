"""
Build a `scripts.evaluate`-compatible zero-leakage dev suite JSONL from:
  1. Exported clean holdout `gsm8k.jsonl` (subsets: `gsm8k_dev_short`, `gsm8k_dev_long`)
  2. Exported clean holdout `tinygsm.jsonl` (subset: `python_math_dev`)
  3. Raw `MBPP(splits=("train", "prompt", "validation")).rows` filtered by
     `sft_partition == "holdout"` + `mbpp_reason is None` + `data/val` decontamination,
     preserving ALL hidden `test_list` assertions, `test_setup_code`, and AST `entry_point`
     (subset: `mbpp_dev`).

Examples:
    python -m scripts.build_dev_suite --holdout-dir /path/to/holdout --out /path/to/dev_suite
    python -m scripts.evaluate --model sft:d12 --suite /path/to/dev_suite
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import os
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from nanochat.common import get_base_dir
from nanochat.datapipe import NGRAM, NGRAM_SHORT, doc_key, doc_text
from nanochat.rl import message_text, python_math_reference
from scripts.data_audit.reviewed_sft import mbpp_reason
from scripts.data_audit.reviewed_sft_mbpp_rules import reference_reason
from scripts.data_v1_filters import sft_partition
from scripts.decontaminate import build_index, doc_hits
from tasks.eval_suite import (
    extract_math_answer,
    load_suite,
    render_mbpp_question,
    render_python_math_question,
)

ID_KEY_DIGITS = 16
MAX_SHORT_CALLS = 2
PYTHON_MATH_PREFIX = render_python_math_question("")


def item_id(subset: str, conversation: dict[str, Any]) -> str:
    """Stable item ID: <subset>/<first 16 hex digits of doc_key>."""
    return f"{subset}/{doc_key(conversation)[:ID_KEY_DIGITS]}"


def count_calculator_calls(conversation: dict[str, Any]) -> int:
    """Count calculator tool calls in a GSM8K conversation's assistant message."""
    content = conversation["messages"][-1]["content"]
    if isinstance(content, list):
        return sum(1 for part in content if isinstance(part, dict) and part.get("type") == "python")
    if isinstance(content, str):
        return content.count("<|python_start|>")
    return 0


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def math_items_from_gsm8k(conversations: Iterable[dict[str, Any]]) -> tuple[list[dict[str, Any]], int]:
    """Convert exported holdout GSM8K conversations into scripts.evaluate math items."""
    items: list[dict[str, Any]] = []
    dropped = 0
    for conv in conversations:
        answer = extract_math_answer(message_text(conv["messages"][-1]["content"]))
        if answer is None:
            dropped += 1
            continue
        subset = "gsm8k_dev_short" if count_calculator_calls(conv) <= MAX_SHORT_CALLS else "gsm8k_dev_long"
        items.append(
            {
                "id": item_id(subset, conv),
                "family": "math",
                "subset": subset,
                "question": conv["messages"][0]["content"],
                "answer": answer,
            }
        )
    return items, dropped


def python_math_test(reference: float) -> str:
    """Hidden test for a python_math item, matching data/val and nanochat/rl.py tolerance."""
    return (
        "_answer = solution()\n"
        f"assert abs(float(_answer) - ({reference!r})) <= 1e-6 * max(1.0, abs({reference!r})), "
        "_answer\n"
    )


def code_items_from_tinygsm(
    conversations: list[dict[str, Any]],
    *,
    num_workers: int = 8,
) -> tuple[list[dict[str, Any]], int]:
    """Convert exported holdout TinyGSM conversations into scripts.evaluate python_math_dev items."""
    if not conversations:
        return [], 0
    if num_workers > 1:
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            references = list(pool.map(python_math_reference, conversations))
    else:
        references = [python_math_reference(c) for c in conversations]

    items: list[dict[str, Any]] = []
    dropped = 0
    for conv, ref in zip(conversations, references, strict=True):
        if ref is None or not math.isfinite(ref):
            dropped += 1
            continue
        question = conv["messages"][0]["content"]
        prompt = question.removeprefix(PYTHON_MATH_PREFIX).strip()
        items.append(
            {
                "id": item_id("python_math_dev", conv),
                "family": "code",
                "subset": "python_math_dev",
                "question": question,
                "prompt": prompt,
                "entry_point": "solution",
                "visible_tests": [],
                "test": python_math_test(ref),
                "imports": "",
            }
        )
    return items, dropped


def extract_mbpp_entry_point(code: str, test_list: list[str]) -> str | None:
    """Extract the tested top-level function name from MBPP solution AST + test_list."""
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError, TypeError, RecursionError):
        return None
    top_defs = [
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    if not top_defs:
        return None
    if len(top_defs) == 1:
        return top_defs[0]

    # Prefer a defined function that is directly called in test_list
    called: list[str] = []
    for test_stmt in test_list:
        try:
            t_tree = ast.parse(test_stmt)
        except (SyntaxError, ValueError, TypeError, RecursionError):
            continue
        for node in ast.walk(t_tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                called.append(node.func.id)
    for name in called:
        if name in top_defs:
            return name
    return top_defs[-1]


def mbpp_row_to_conversation(row: dict[str, Any]) -> dict[str, Any]:
    """Canonical MBPP SFT conversation matching tasks/mbpp.py:MBPP.get_example."""
    code = row["code"].replace("\r\n", "\n").strip("\n")
    return {
        "messages": [
            {"role": "user", "content": render_mbpp_question(row["text"], row["test_list"][:1])},
            {"role": "assistant", "content": f"```python\n{code}\n```"},
        ]
    }


def code_items_from_mbpp_rows(
    rows: Iterable[dict[str, Any]],
    *,
    suite_dir: str = "data/val",
    val_index: dict[str, Any] | None = None,
    base_dir: str | Path | None = None,
) -> tuple[list[dict[str, Any]], int]:
    """Build mbpp_dev items from raw MBPP rows with hidden test_list, test_setup_code, and AST entry_point."""
    if val_index is None:
        val_index = build_index(load_suite(suite_dir), NGRAM, NGRAM_SHORT)

    items: list[dict[str, Any]] = []
    dropped = 0
    seen_keys: set[str] = set()

    for row in rows:
        test_list = list(row.get("test_list") or [])
        if not test_list:
            dropped += 1
            continue
        conv = mbpp_row_to_conversation(row)
        key = doc_key(conv)
        if key in seen_keys:
            continue
        # Partition & quality & decontamination gates
        if sft_partition(conv) != "holdout":
            continue
        if mbpp_reason(conv, base=base_dir) is not None or reference_reason(row) is not None:
            dropped += 1
            continue
        if doc_hits(doc_text(conv), val_index, NGRAM, NGRAM_SHORT) or doc_hits(
            row["text"], val_index, NGRAM, NGRAM_SHORT
        ):
            dropped += 1
            continue

        code = row["code"].replace("\r\n", "\n").strip("\n")
        entry_point = extract_mbpp_entry_point(code, test_list)
        if entry_point is None:
            dropped += 1
            continue

        seen_keys.add(key)
        setup_code = (row.get("test_setup_code") or "").replace("\r\n", "\n").strip()
        items.append(
            {
                "id": item_id("mbpp_dev", conv),
                "family": "code",
                "subset": "mbpp_dev",
                "question": render_mbpp_question(row["text"], test_list[:1]),
                "prompt": row["text"].strip(),
                "entry_point": entry_point,
                "visible_tests": list(test_list[:1]),
                "test": "\n".join(test_list),
                "imports": setup_code,
            }
        )
    return items, dropped


def write_items(items: list[dict[str, Any]], path: str | Path) -> None:
    """Write evaluation suite JSONL sorted by unique item id."""
    ids = [item["id"] for item in items]
    if len(set(ids)) != len(ids):
        raise ValueError(f"{path}: duplicate item ids found")
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for item in sorted(items, key=lambda it: it["id"]):
            f.write(json.dumps(item, ensure_ascii=False) + "\n")


def build_dev_suite(
    holdout_dir: str | Path,
    out_dir: str | Path,
    *,
    suite_dir: str = "data/val",
    num_workers: int = 8,
    mbpp_rows: Iterable[dict[str, Any]] | None = None,
    base_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Build math_dev.jsonl and code_dev.jsonl (python_math_dev + mbpp_dev) in out_dir."""
    h_dir = Path(holdout_dir)
    gsm_path = h_dir / "gsm8k.jsonl"
    tiny_path = h_dir / "tinygsm.jsonl"
    if not gsm_path.exists():
        raise FileNotFoundError(f"Exported gsm8k holdout not found: {gsm_path}")
    if not tiny_path.exists():
        raise FileNotFoundError(f"Exported tinygsm holdout not found: {tiny_path}")

    gsm_convs = read_jsonl(gsm_path)
    tiny_convs = read_jsonl(tiny_path)

    if mbpp_rows is None:
        from tasks.mbpp import MBPP

        mbpp_task = MBPP(splits=("train", "prompt", "validation"))
        mbpp_rows = mbpp_task.rows

    math_list, math_dropped = math_items_from_gsm8k(gsm_convs)
    tiny_list, tiny_dropped = code_items_from_tinygsm(tiny_convs, num_workers=num_workers)
    mbpp_list, mbpp_dropped = code_items_from_mbpp_rows(
        mbpp_rows, suite_dir=suite_dir, base_dir=base_dir
    )
    code_list = tiny_list + mbpp_list

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_items(math_list, out / "math_dev.jsonl")
    write_items(code_list, out / "code_dev.jsonl")

    return {
        "out_dir": str(out),
        "subsets": {
            "math/gsm8k_dev_short": sum(it["subset"] == "gsm8k_dev_short" for it in math_list),
            "math/gsm8k_dev_long": sum(it["subset"] == "gsm8k_dev_long" for it in math_list),
            "code/python_math_dev": len(tiny_list),
            "code/mbpp_dev": len(mbpp_list),
        },
        "dropped": {
            "gsm8k": math_dropped,
            "tinygsm": tiny_dropped,
            "mbpp": mbpp_dropped,
        },
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build scripts.evaluate-compatible dev suite from holdout gsm8k/tinygsm + raw MBPP holdout"
    )
    parser.add_argument(
        "--holdout-dir",
        type=str,
        default=None,
        help="directory containing exported gsm8k.jsonl and tinygsm.jsonl (default: $NANOCHAT_BASE_DIR/dev_holdout)",
    )
    parser.add_argument(
        "--out",
        type=str,
        default=None,
        help="output dev suite directory (default: $NANOCHAT_BASE_DIR/dev_suite)",
    )
    parser.add_argument("--suite", type=str, default="data/val", help="evaluation suite for decontamination")
    parser.add_argument("--num-workers", type=int, default=8, help="workers for TinyGSM reference execution")
    args = parser.parse_args(argv)

    base = get_base_dir()
    holdout_dir = args.holdout_dir or os.path.join(base, "dev_holdout")
    out_dir = args.out or os.path.join(base, "dev_suite")

    summary = build_dev_suite(
        holdout_dir,
        out_dir,
        suite_dir=args.suite,
        num_workers=args.num_workers,
    )
    print(f"Dev suite written to {summary['out_dir']}")
    for subset, count in summary["subsets"].items():
        print(f"  {subset:24s}: {count:,} items")
    print(f"  dropped: {summary['dropped']}")


if __name__ == "__main__":
    main()
