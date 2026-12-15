"""Tests for `scripts/diagnostics/decision.py` (`partition`, `official-eval`, `paired-eval`)."""

from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.diagnostics import decision


def _write_eval_pair(
    root: Path,
    prefix: str,
    model: str,
    outcomes: list[tuple[str, str, str, bool]],
) -> tuple[Path, Path]:
    rows_path = root / f"{prefix}_rows.jsonl"
    by_subset: dict[str, list[bool]] = {}
    tokens_list: list[int] = []
    flops_list: list[float] = []
    with rows_path.open("w", encoding="utf-8") as fh:
        for family, subset, item_id, ok in outcomes:
            full = f"{family}/{subset}"
            by_subset.setdefault(full, []).append(ok)
            tokens_list.append(12)
            flops_list.append(1e9)
            fh.write(json.dumps({
                "family": family,
                "subset": subset,
                "id": item_id,
                "correct": ok,
                "output": "#### 42" if family == "math" else "def f():\n    return 1\n",
                "extracted": "42" if family == "math" else "def f():\n    return 1",
                "tokens": 12,
                "flops": 1e9,
                "over_allowance": False,
            }) + "\n")
    subsets_summary = {
        sub: {"n": len(vals), "accuracy": sum(vals) / len(vals)}
        for sub, vals in by_subset.items()
    }
    families_summary = {
        fam: sum(v["accuracy"] for k, v in subsets_summary.items() if k.startswith(f"{fam}/")) / 2
        for fam in ("math", "code")
    }
    macro_score = sum(v["accuracy"] for v in subsets_summary.values()) / len(subsets_summary)
    summary_path = root / f"{prefix}_summary.json"
    summary_path.write_text(json.dumps({
        "model": model,
        "suite": "dev",
        "config": decision.OFFICIAL_CONFIG,
        "summary": {
            "num_problems": len(outcomes),
            "subsets": subsets_summary,
            "families": families_summary,
            "final_score": macro_score,
            "inference_tokens_per_problem": {
                "mean": sum(tokens_list) / len(tokens_list),
                "max": max(tokens_list),
                "allowance": decision.ALLOWANCE,
                "over_allowance": 0,
            },
            "inference_flops_per_problem": sum(flops_list) / len(flops_list),
        },
    }), encoding="utf-8")
    return summary_path, rows_path


class DecisionTests(unittest.TestCase):
    def test_partition_is_deterministic_and_disjoint_on_released_suite(self) -> None:
        released = Path(__file__).resolve().parents[1] / "data" / "val"
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "panels"
            res = decision._partition_command(argparse.Namespace(run_id="part-1", released=released, out_dir=out_dir))
            self.assertEqual(res["status"], "ok")
            full_total = sum(res["panels"]["full"]["counts"].values())
            dev_total = sum(res["panels"]["development"]["counts"].values())
            audit_total = sum(res["panels"]["audit"]["counts"].values())
            self.assertEqual(full_total, 638)
            self.assertEqual(dev_total + audit_total, 638)
            self.assertEqual(dev_total, 480)
            self.assertEqual(audit_total, 158)
            self.assertTrue((out_dir / "development" / "math_val.jsonl").is_file())
            self.assertTrue((out_dir / "audit" / "code_val.jsonl").is_file())

    def test_official_eval_and_paired_bootstrap(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base_items = [
                ("math", "arithmetic", "a1", True),
                ("math", "gsm8k_easy", "m1", False),
                ("code", "python_math", "p1", False),
                ("code", "mbpp_easy", "c1", False),
            ]
            cand_items = [
                ("math", "arithmetic", "a1", True),
                ("math", "gsm8k_easy", "m1", True),
                ("code", "python_math", "p1", True),
                ("code", "mbpp_easy", "c1", False),
            ]
            b_sum, b_rows = _write_eval_pair(root, "base", "sft:base:10", base_items)
            c_sum, c_rows = _write_eval_pair(root, "cand", "rl:cand:20", cand_items)

            with patch.object(decision, "check_course_files", return_value={"scripts/evaluate.py": "a" * 64}):
                ev = decision._official_eval_command(argparse.Namespace(
                    run_id="ev-1", summary=c_sum, rows=c_rows, execute=False, model=None, suite=None,
                ))
            self.assertEqual(ev["status"], "ok")
            self.assertAlmostEqual(ev["final_score"], 0.75)

            paired = decision._paired_eval_command(argparse.Namespace(
                run_id="pair-1",
                baseline_summary=b_sum, baseline_rows=b_rows,
                candidate_summary=c_sum, candidate_rows=c_rows,
                draws=200, seed=42,
            ))
            self.assertEqual(paired["status"], "ok")
            self.assertAlmostEqual(paired["baseline_macro"], 0.25)
            self.assertAlmostEqual(paired["candidate_macro"], 0.75)
            self.assertAlmostEqual(paired["delta_macro"], 0.50)
            lo, hi = paired["bootstrap_ci_95"]
            self.assertLessEqual(lo, paired["delta_macro"])
            self.assertGreaterEqual(hi, paired["delta_macro"])

            bad_sum = json.loads(b_sum.read_text(encoding="utf-8"))
            bad_sum["summary"]["subsets"]["math/gsm8k_easy"]["accuracy"] = 1.0
            with self.assertRaises(ValueError):
                decision.validate_official(bad_sum, decision.read_official_rows(b_rows))


if __name__ == "__main__":
    unittest.main()
