"""Tests for `scripts/diagnostics/diagnosis.py` (`diagnose`)."""

from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from pathlib import Path

from scripts.diagnostics import decision, diagnosis


class DiagnosisTests(unittest.TestCase):
    def _fixture(self, root: Path) -> tuple[Path, Path, Path]:
        suite_dir = root / "suite"
        suite_dir.mkdir()
        math_items = [
            {
                "id": "a_1", "family": "math", "subset": "arithmetic",
                "prompt": "Compute 1 + 1.", "answer": "2",
            },
            {
                "id": "math_1", "family": "math", "subset": "gsm8k_easy",
                "prompt": "What is 2 + 2?", "answer": "4",
            },
        ]
        code_items = [
            {
                "id": "p_1", "family": "code", "subset": "python_math",
                "prompt": "Write sq(x).", "entry_point": "sq", "test": "assert sq(3) == 9\n",
            },
            {
                "id": "code_1", "family": "code", "subset": "mbpp_easy",
                "prompt": "Write add(a, b).", "entry_point": "add", "test": "assert add(1, 2) == 3\n",
            },
            {
                "id": "code_2", "family": "code", "subset": "mbpp_easy",
                "prompt": "Write mul(a, b).", "entry_point": "mul", "test": "assert mul(2, 3) == 6\n",
            },
        ]
        (suite_dir / "math_val.jsonl").write_text("".join(json.dumps(x) + "\n" for x in math_items), encoding="utf-8")
        (suite_dir / "code_val.jsonl").write_text("".join(json.dumps(x) + "\n" for x in code_items), encoding="utf-8")

        rows = [
            {
                "family": "math", "subset": "arithmetic", "id": "a_1",
                "correct": True, "output": "#### 2", "extracted": "2",
                "tokens": 8, "flops": 1e9, "over_allowance": False,
            },
            {
                "family": "math", "subset": "gsm8k_easy", "id": "math_1",
                "correct": False, "output": "The answer is 5.", "extracted": "5",
                "tokens": 10, "flops": 1e9, "over_allowance": False,
            },
            {
                "family": "code", "subset": "python_math", "id": "p_1",
                "correct": True, "output": "```python\ndef sq(x):\n    return x * x\n```",
                "extracted": "def sq(x):\n    return x * x",
                "tokens": 12, "flops": 1e9, "over_allowance": False,
            },
            {
                "family": "code", "subset": "mbpp_easy", "id": "code_1",
                "correct": False, "output": "```python\ndef add(a, b):\n    return a - b\n```",
                "extracted": "def add(a, b):\n    return a - b",
                "tokens": 14, "flops": 1e9, "over_allowance": False,
            },
            {
                "family": "code", "subset": "mbpp_easy", "id": "code_2",
                "correct": False, "output": "```python\ndef mul(a, b)\n    return a * b\n```",
                "extracted": "def mul(a, b)\n    return a * b",
                "tokens": 14, "flops": 1e9, "over_allowance": False,
            },
        ]
        rows_path = root / "rows.jsonl"
        rows_path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

        subsets_summary = {
            "math/arithmetic": {"n": 1, "accuracy": 1.0},
            "math/gsm8k_easy": {"n": 1, "accuracy": 0.0},
            "code/python_math": {"n": 1, "accuracy": 1.0},
            "code/mbpp_easy": {"n": 2, "accuracy": 0.0},
        }
        summary_path = root / "summary.json"
        summary_path.write_text(json.dumps({
            "model": "sft:test:10",
            "suite": str(suite_dir),
            "config": decision.OFFICIAL_CONFIG,
            "summary": {
                "num_problems": 5,
                "subsets": subsets_summary,
                "families": {"math": 0.5, "code": 0.5},
                "final_score": 0.5,
                "inference_tokens_per_problem": {
                    "mean": sum(r["tokens"] for r in rows) / len(rows),
                    "max": max(r["tokens"] for r in rows),
                    "allowance": decision.ALLOWANCE,
                    "over_allowance": 0,
                },
                "inference_flops_per_problem": 1e9,
            },
        }), encoding="utf-8")
        return suite_dir, summary_path, rows_path

    def test_archive_diagnosis_classifies_syntax_and_never_executes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            suite_dir, summary_path, rows_path = self._fixture(Path(td))
            receipt = diagnosis._diagnose_command(argparse.Namespace(
                run_id="diag-arch", summary=summary_path, rows=rows_path,
                suite=suite_dir, item_id=None, limit=8, replay=False,
            ))
            self.assertEqual(receipt["status"], "ok")
            self.assertEqual(receipt["scope"], "archived_failure_diagnosis")
            self.assertEqual(receipt["inspected_count"], 3)
            by_id = {f["id"]: f for f in receipt["findings"]}
            self.assertIn("syntax_error", by_id["code_2"]["labels"])
            self.assertEqual(by_id["code_1"]["evidence"]["execution"]["status"], "not_observed")

    def test_replay_diagnosis_identifies_test_assertion_failure_and_item_filter(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            suite_dir, summary_path, rows_path = self._fixture(Path(td))
            receipt = diagnosis._diagnose_command(argparse.Namespace(
                run_id="diag-rep", summary=summary_path, rows=rows_path,
                suite=suite_dir, item_id=["code_1"], limit=8, replay=True,
            ))
            self.assertEqual(receipt["status"], "ok")
            self.assertEqual(receipt["scope"], "replayed_failure_diagnosis")
            self.assertEqual(receipt["inspected_count"], 1)
            self.assertIn("test_assertion_failure", receipt["findings"][0]["labels"])

            with self.assertRaises(ValueError):
                diagnosis._diagnose_command(argparse.Namespace(
                    run_id="diag-missing", summary=summary_path, rows=rows_path,
                    suite=suite_dir, item_id=["nonexistent"], limit=8, replay=False,
                ))


if __name__ == "__main__":
    unittest.main()
