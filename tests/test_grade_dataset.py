import json
import sqlite3
import tempfile
import unittest
from contextlib import closing, redirect_stderr
from io import StringIO
from hashlib import sha256
from pathlib import Path
from unittest.mock import patch

from scripts.data_audit import grade_prompt
from scripts.data_audit.grade_dataset import (
    MODEL, PILOT_MIN_ATTEMPTS, PILOT_ROWS, _checked_panel, _pilot_gate, analyze, build_plan, main,
)
from scripts.data_audit.grade_go import _SCHEMA


def row(key, source="finemath", partition="random", weight=0.1):
    return {"id": key, "source": source, "partition": partition, "stratum": "worked_example",
            "fields": {"text": key}, "locator": {"row": 0}, "sha256": key,
            "sampling": {"source_population": 100, "representative_inclusion_probability": weight}}


class Counter:
    def count(self, rows):
        return [len(r["fields"]["text"]) for r in rows]


def verdict(key, correctness, signal, issue="none", evidence=""):
    return {"id": key, "correctness": correctness, "signal": signal, "issue": issue, "evidence": evidence}


def write_ledger(plan, results, rows, outcomes, billings, **settings):
    settings["plan_sha256"] = sha256(plan.read_bytes()).hexdigest()
    with closing(sqlite3.connect(results)) as db, db:
        db.executescript(_SCHEMA)
        db.executemany("INSERT INTO run_metadata VALUES (?, ?)", settings.items())
        for item in rows:
            if item["id"] not in outcomes:
                continue
            status, grade, prompt, completion = outcomes[item["id"]]
            db.execute("""INSERT INTO grades
                (id, source, partition, stratum, status, verdict_json, input_tokens, reserved_input_tokens,
                 reserved_cost_nanodollars, prompt_tokens, completion_tokens, reasoning_tokens, allowance, billing_source)
                VALUES (?, ?, ?, ?, ?, ?, 15, 150, 200000, ?, ?, ?, ?, ?)""",
                (item["id"], item["source"], item["partition"], json.dumps(item["stratum"]), status,
                 json.dumps(grade) if grade is not None else None, prompt, completion,
                 5 if completion is not None else None, 0.001 if completion is not None else None,
                 billings.get(item["id"])))


def report_inputs(path, rows, outcomes, billings=None):
    plan, results = path / "plan.jsonl", path / "out.sqlite"
    plan.write_text("".join(json.dumps(item) + "\n" for item in rows))
    write_ledger(plan, results, rows, outcomes, billings or {})
    return plan, results


class GradeDatasetTest(unittest.TestCase):
    def test_plan_separates_holdout_and_puts_multiple_sources_in_pilot(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "campaign"
            rows = [row("alpha"), row("beta"), row("gamma", "codeparrot"),
                    row("delta", "mbpp", "census"), row("epsilon", partition="holdout")]
            info = build_plan(iter(rows), Counter(), dest, seed=433, max_input_tokens=100, provenance={})
            _, discovery = _checked_panel(dest, "discovery")
            _, holdout = _checked_panel(dest, "holdout")
            found = [json.loads(line) for line in discovery.read_text().splitlines()]
            self.assertEqual({item["source"] for item in found[:3]}, {"finemath", "codeparrot", "mbpp"})
            self.assertEqual({item["id"] for item in found}, {"alpha", "beta", "gamma", "delta"})
            self.assertEqual({item["fields"]["text"] for item in found}, {"alpha", "beta", "gamma", "delta"})
            self.assertEqual(json.loads(holdout.read_text())["id"], "epsilon")
            self.assertEqual(info["input_tokens"], sum(len(item["id"]) for item in rows))
            discovery.write_text("{}\n")
            with self.assertRaisesRegex(ValueError, "Plan changed"):
                _checked_panel(dest, "discovery")

    def test_pilot_rotates_raw_targeted_strata(self):
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "campaign"
            rows = [row(str(i), partition="targeted") for i in range(8)]
            rows[-1]["stratum"] = "unsolved_problem"
            build_plan(iter(rows), Counter(), dest, seed=433, max_input_tokens=100, provenance={})
            with (dest / "discovery.jsonl").open() as stream:
                first_two = [json.loads(next(stream)) for _ in range(2)]
            self.assertEqual({item["stratum"] for item in first_two}, {"worked_example", "unsolved_problem"})

    def test_census_is_preserved_under_input_cap_and_duplicate_ids_fail(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rows = [row("long-row"), row("mbpp", "mbpp", "census")]
            info = build_plan(iter(rows), Counter(), root / "limited", seed=433, max_input_tokens=4, provenance={})
            self.assertEqual(info["panels"]["discovery"]["rows"], 1)
            self.assertEqual(json.loads((root / "limited/discovery.jsonl").read_text())["id"], "mbpp")
            self.assertEqual(info["rows_omitted_at_token_cap"], 1)
            with self.assertRaisesRegex(ValueError, "Duplicate sample ID"):
                build_plan(iter(rows * 2), Counter(), root / "dup", seed=433, max_input_tokens=100, provenance={})
            self.assertFalse((root / "dup").exists())

    def test_large_and_repeat_runs_cannot_bypass_campaign_pilot(self):
        with tempfile.TemporaryDirectory() as tmp, patch(
            "scripts.data_audit.grade_dataset._credential", side_effect=AssertionError("must not read credentials"),
        ):
            root = Path(tmp)
            campaign = root / "full"
            rows = [row(f"item-{i}") for i in range(PILOT_ROWS + 1)] + [row("reserved", partition="holdout")]
            rubric = sha256(Path(grade_prompt.__file__).read_bytes()).hexdigest()
            build_plan(iter(rows), Counter(), campaign, seed=433, max_input_tokens=10_000,
                       provenance={"scale": 1.0, "effort": "none", "cache_root": str(root / "cache"),
                                   "rubric_sha256": rubric})
            cli = ["run", "--campaign", str(campaign), "--max-allowance-usd", "1", "--extra-usage-off"]
            confirmations = ["--confirm-pilot-reviewed", "--confirm-go-bulk-eligible"]

            def expect_rejection(extra, message):
                stderr = StringIO()
                with redirect_stderr(stderr), self.assertRaises(SystemExit):
                    main(cli + extra)
                self.assertIn(message, stderr.getvalue())

            expect_rejection(["--all"], "Bulk grading requires")
            expect_rejection(["--all", *confirmations], "campaign's discovery ledger first")
            expect_rejection(["--limit", str(PILOT_ROWS + 1)], "--limit must be between")
            expect_rejection(["--panel", "holdout"], "--confirm-holdout-frozen")
            expect_rejection(["--results", str(root / "alternate.sqlite")], "unrecognized arguments")

            plan = campaign / "discovery.jsonl"
            first = [json.loads(line) for line in plan.read_text().splitlines()[:PILOT_ROWS]]
            outcomes = {r["id"]: ("graded", verdict(r["id"], "correct", "ordinary"), 20, 10) for r in first}
            ledger = campaign / "discovery.sqlite"
            write_ledger(plan, ledger, first, outcomes, dict.fromkeys(outcomes, "go"),
                         model=MODEL, effort="none", max_output_tokens="256", rubric_sha256=rubric)
            expect_rejection(["--limit", "1"], "Pilot request cap reached")

    def test_pilot_gate_checks_grade_quality_and_billing_from_discovery(self):
        with tempfile.TemporaryDirectory() as tmp:
            rows = [row(f"item-{i:03}", "finemath" if i % 2 else "fineweb") for i in range(PILOT_MIN_ATTEMPTS)]
            outcomes = {r["id"]: ("graded", verdict(r["id"], "correct", "ordinary"), 20, 10) for r in rows}
            plan, results = report_inputs(Path(tmp), rows, outcomes, dict.fromkeys(outcomes, "go"))
            discovery = {"rows": len(rows) + PILOT_ROWS, "by_source": {"finemath": {}, "fineweb": {}}}
            expected = {"plan_sha256": sha256(plan.read_bytes()).hexdigest()}
            _pilot_gate(results, expected, discovery)
            with self.assertRaisesRegex(ValueError, "different plan"):
                _pilot_gate(results, {"plan_sha256": "another-plan"}, discovery)
            with closing(sqlite3.connect(results)) as db, db:
                db.execute("UPDATE grades SET status = 'invalid' WHERE id < 'item-011'")
            with self.assertRaisesRegex(ValueError, "90% valid grades"):
                _pilot_gate(results, expected, discovery)
            with closing(sqlite3.connect(results)) as db, db:
                db.execute("UPDATE grades SET status = 'graded', billing_source = NULL WHERE id = 'item-000'")
            with self.assertRaisesRegex(ValueError, "missing/non-Go billing"):
                _pilot_gate(results, expected, discovery)

    def test_report_separates_targeted_findings_and_handles_partial_accounting(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            rows = [row("bad", weight=0.1), row("good", weight=0.5), row("targeted", partition="targeted"),
                    row("invalid", "tinygsm"), row("partial-usage", weight=0.25), row("unsent", "fineweb")]
            outcomes = {
                "bad": ("graded", verdict("bad", "wrong", "low", "arithmetic", "3 + 4 is 7, not 9"), 20, 10),
                "good": ("graded", verdict("good", "correct", "substantive", evidence="Uses an invariant"), 20, 10),
                "targeted": ("graded", verdict("targeted", "wrong", "low", "reasoning", "Divides by zero"), 20, 10),
                "invalid": ("invalid", None, 20, 10),
                "partial-usage": ("error", None, 1_000, None),
            }
            billings = {"bad": "go", "good": "go-plus", "invalid": "go", "partial-usage": "balance"}
            plan, results = report_inputs(path, rows, outcomes, billings)
            report = analyze(plan, results)
            self.assertEqual(report["api_usage_by_source"]["tinygsm"]["data_flops"], 640_000_000_000)
            usage = report["api_usage_by_source"]["finemath"]
            self.assertEqual(report["billing_source_counts"], {"go": 2, "go-plus": 1, "missing": 1, "balance": 1})
            self.assertEqual(usage["billing_source_counts"], {"go": 1, "go-plus": 1, "missing": 1, "balance": 1})
            self.assertEqual((usage["prompt_tokens"], usage["completion_tokens"]), (1_060, 30))
            self.assertEqual(usage["reasoning_tokens_included_in_completion"], 15)
            self.assertEqual(usage["responses_with_flops_estimate"], 3)
            self.assertEqual(usage["data_flops"], 3 * 640_000_000_000)
            with self.assertRaisesRegex(ValueError, "different grading plan"):
                analyze(plan, results, plan_digest="wrong")
            stats = report["representative_quality_by_source"]["finemath"]
            self.assertEqual(stats["wrong_share_of_graded"], 0.5)
            self.assertAlmostEqual(stats["weighted_wrong_share_of_graded"], 10 / 12)
            self.assertAlmostEqual(stats["weighted_grade_coverage"], 12 / 16)
            self.assertEqual(report["representative_quality_by_source"]["tinygsm"]["status"], {"invalid": 1})
            self.assertEqual(report["representative_quality_by_source"]["fineweb"]["status"], {"not_sent": 1})
            self.assertEqual(report["targeted_findings_by_stratum"]["finemath"]["worked_example"]["graded"], 1)
            examples = report["targeted_examples"]["finemath"]["worked_example/defect"]
            self.assertEqual([(item["id"], item["issue"], item["evidence"]) for item in examples],
                             [("targeted", "reasoning", "Divides by zero")])
            decisions = path / "decisions.jsonl"
            decisions.write_text("")
            with self.assertRaisesRegex(ValueError, "only be evaluated on the holdout"):
                analyze(plan, results, decisions)

    def test_holdout_paired_transitions_separate_salvaged_useful_and_missed_defects(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            rows = [row(key, "fineweb", "holdout") for key in ("wrong", "useful", "artifact")]
            outcomes = {key: ("graded", grade, 20, 10) for key, grade in {
                "wrong": verdict("wrong", "wrong", "ordinary", "factual_error", "Contradicts its source quote"),
                "useful": verdict("useful", "not_applicable", "substantive", evidence="Concrete pruning example"),
                "artifact": verdict("artifact", "not_applicable", "low", "artifact", "Cookie banner with no article"),
            }.items()}
            plan, results = report_inputs(path, rows, outcomes)
            decisions = path / "decisions.jsonl"
            with decisions.open("w") as stream:
                for key, old_keep, new_keep in (("wrong", True, False), ("useful", False, True), ("artifact", True, True)):
                    stream.write(json.dumps({"id": key, "old_keep": old_keep, "new_keep": new_keep}) + "\n")
            report = analyze(plan, results, decisions)["holdout_filter_comparison_by_source"]["fineweb"]
            self.assertEqual(report["old"]["useful_rejection_rate"], 1)
            self.assertEqual(report["new"]["useful_rejection_rate"], 0)
            self.assertEqual(report["new"]["wrong_rejection_rate"], 1)
            self.assertEqual(report["new"]["defect_rejection_rate"], 0.5)
            self.assertEqual(report["transitions"]["rejected_to_kept"]["useful"], 1)
            self.assertEqual(report["transitions"]["kept_to_kept"]["defect"], 1)
            self.assertEqual(report["baseline_examples"]["old_rejected_useful"][0]["id"], "useful")
            with decisions.open("a") as stream:
                stream.write('{"id":"not-holdout","old_keep":false,"new_keep":true}\n')
            with self.assertRaisesRegex(ValueError, "outside the supplied holdout"):
                analyze(plan, results, decisions)


if __name__ == "__main__":
    unittest.main()
