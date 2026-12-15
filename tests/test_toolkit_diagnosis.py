import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from nanochat.execution import ExecutionResult
from scripts.diagnostics import decision, diagnosis


class DiagnosisTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.released = self.root / "released"
        self.released.mkdir()
        by_family = {"math": [], "code": []}
        examples_per_subset = 88  # The development partition spans two official batches.
        for key in decision.SUBSETS:
            family, subset = key.split("/")
            for index in range(examples_per_subset):
                item = {"family": family, "subset": subset, "id": f"{key}:{index}", "question": "Synthetic"}
                if family == "math":
                    item["answer"] = "42"
                else:
                    item["test"] = "assert f() == 42"
                by_family[family].append(item)
        for family, items in by_family.items():
            self._jsonl(self.released / f"{family}_val.jsonl", items)
        for attr, value in (("SUBSETS", dict.fromkeys(decision.SUBSETS, examples_per_subset)),
                            ("RELEASED_SHA256", {p.name: decision.sha256(p) for p in self.released.iterdir()})):
            p = patch.object(decision, attr, value)
            p.start()
            self.addCleanup(p.stop)
        self.revision = "test-revision"
        p = patch.object(diagnosis, "source_revision", return_value=self.revision)
        p.start()
        self.addCleanup(p.stop)
        manifest, bodies = decision.build_partitions(self.released)
        self.panel = manifest["panels"]["development"]
        self.suite = self.root / "development"
        self.suite.mkdir()
        for filename, body in bodies["development"].items():
            (self.suite / filename).write_bytes(body)
        self.rows = []
        for family in by_family.values():
            for item in family:
                if item["id"] not in self.panel["membership"][f"{item['family']}/{item['subset']}"]:
                    continue
                row = {k: item[k] for k in ("family", "subset", "id")}
                value = "def f(:\n    pass" if row["family"] == "code" else "1"
                row.update(output=value, extracted=value, correct=False, flops=16.0, tokens=9, over_allowance=False)
                self.rows.append(row)
        self.math = next(r for r in self.rows if r["family"] == "math")
        self.code = next(r for r in self.rows if r["family"] == "code")
        self.rows_path = self.root / "official.jsonl"
        self._jsonl(self.rows_path, self.rows)
        self.summary = self.root / "official.json"
        self.stdout = self.root / "official.log"
        self.stdout.write_text("Synthetic launch output", encoding="utf-8")
        self._json(self.summary, {"suite": str(self.suite), "model": "sft:toy:1", "config": decision.OFFICIAL_CONFIG,
                                  "summary": {"num_problems": len(self.rows), "final_score": 0,
                                              "families": dict.fromkeys(by_family, 0),
                                              "subsets": {s: {"n": n, "accuracy": 0} for s, n in self.panel["counts"].items()},
                                              "inference_flops_per_problem": 16.0,
                                              "inference_tokens_per_problem": {"mean": 9, "max": 9, "over_allowance": 0,
                                                                               "allowance": decision.ALLOWANCE}}})
        self.before = {k: {"path": str(self.root / k), "sha256": str(i) * 64}
                       for i, k in enumerate(sorted(diagnosis._INPUT_FILES))}
        self.before["checkpoint"] = {"path": str(self.root / "model_000001.pt"),
                                     **dict.fromkeys(decision._FILE_IDENTITY_FIELDS, 0)}
        self.launch = self.root / "launch.json"
        self.layout = {"batch_size": 256, "world_size": 1, "device_type": "cpu", "torch_version": "test",
                           "backend": "PyTorch SDPA", "dtype": "torch.float32", "device": "cpu:test"}
        sources = diagnosis.fixed_source_sha256()
        course_sources = decision.check_course_files(decision.EVALUATOR_COURSE_PATHS)
        self.receipt = {"tool": "official-eval", "schema_version": 1, "status": "ok", "run_id": "official",
                            "scope": "measured_unchanged_official_evaluator_launch", "panel": "development",
                            "panel_sha256": self.panel["panel_sha256"], "source_revision": self.revision,
                            "fixed_source_sha256": sources, "suite": str(self.suite), "course_revision": decision.COURSE_REVISION,
                            "protected_course_sha256": course_sources, "editable_model_sha256": sources["nanochat/gpt.py"],
                            "suite_file_sha256": self.panel["file_sha256"], "checkpoint_id": "sft:toy:1", "resolved_model": "sft:toy:1",
                            "before": self.before, "after": self.before, "layout": self.layout,
                            "metadata_sha256": self.before["metadata"]["sha256"]}
        self._pin_outputs()

    @staticmethod
    def _json(path, value):
        path.write_text(json.dumps(value), encoding="utf-8")

    @staticmethod
    def _jsonl(path, rows):
        path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def _pin_outputs(self):
        for key, path in (("summary", self.summary), ("rows", self.rows_path), ("stdout", self.stdout)):
            self.receipt.update({key: str(path), f"{key}_sha256": decision.sha256(path)})
        self._json(self.launch, self.receipt)

    def _args(self, *rows, **options):
        args = {"released": self.released, "suite": self.suite, "trace_dir": self.root / "traces", "run_id": "diagnosis",
                    "output": self.root / "index.json", "replay": False, "isolated_offline": False, "execute_code": False,
                    "target": [(self.launch, decision.sha256(self.launch), row["id"]) for row in rows]}
        args.update(options)
        return SimpleNamespace(**args)

    def test_archive_never_executes_or_claims_score_parity_for_code(self):
        args = self._args(self.code)
        original = self.rows_path.read_bytes()
        with patch("tasks.eval_suite.execute_code", side_effect=AssertionError("must not execute")):
            result = diagnosis._diagnose(args)
        self.assertEqual(result["panel"], "development")
        ref, = result["observations"]
        self.assertEqual(decision.sha256(Path(ref["trace"])), ref["trace_sha256"])
        trace = decision.read_object(Path(ref["trace"]))
        self.assertEqual(trace["official_row"], self.code)
        self.assertIsNone(trace["replayed_official_row"])
        self.assertEqual(trace["parity"], "not_observed")
        self.assertEqual(trace["observed_labels"], [])
        self.assertEqual(trace["evidence"]["syntax"]["exception_type"], "SyntaxError")
        self.assertEqual(trace["evidence"]["termination"]["status"], "not_observed")
        self.assertEqual(self.rows_path.read_bytes(), original)

    def test_rejects_wrong_id_wrong_extraction_and_wrong_order(self):
        with self.assertRaisesRegex(ValueError, "unique, failed development row"):
            diagnosis._diagnose(self._args({"id": "wrong"}))
        self.math["extracted"] = "17"
        self._jsonl(self.rows_path, self.rows)
        self._pin_outputs()
        with self.assertRaisesRegex(ValueError, "archived extraction differs"):
            diagnosis._diagnose(self._args(self.math))
        self._jsonl(self.rows_path, reversed(self.rows))
        self._pin_outputs()
        with self.assertRaisesRegex(ValueError, "archived output order differs"):
            diagnosis._diagnose(self._args(self.math))

    def test_rejects_stale_trace_directory_and_tampered_artifacts(self):
        args = self._args(self.code)
        args.trace_dir.mkdir()
        old = args.trace_dir / "trace-000.json"
        old.write_text("stale", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "do not reuse stale traces"):
            diagnosis._diagnose(args)
        self.assertEqual(old.read_text(encoding="utf-8"), "stale")
        args.trace_dir = self.root / "fresh"
        self.stdout.write_text("tampered", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "artifact digest mismatch"):
            diagnosis._diagnose(args)
        self.assertFalse(args.trace_dir.exists())

    def test_rejects_audit_sources_wrong_layout_and_checkpoint_without_loading(self):
        for name, replacement, error in (("panel", "audit", "pinned development launch"),
                                          ("source_revision", "other", "pinned development launch"),
                                          ("course_revision", "other", "pinned development launch"),
                                          ("protected_course_sha256", {}, "pinned development launch"),
                                          ("editable_model_sha256", "f" * 64, "pinned development launch"),
                                          ("layout", dict(self.layout, batch_size=128), "invalid evaluation layout"),
                                          ("metadata_sha256", "9" * 64, "inconsistent checkpoint")):
            with self.subTest(name=name):
                self._json(self.launch, dict(self.receipt, **{name: replacement}))
                with self.assertRaisesRegex(ValueError, error):
                    diagnosis._diagnose(self._args(self.code))
        self._json(self.launch, self.receipt)
        with self.assertRaisesRegex(ValueError, "requires --isolated-offline"):
            diagnosis._diagnose(self._args(self.code, replay=True))

    def test_protected_source_preflight_rejects_before_native_replay(self):
        args = self._args(self.code, replay=True, isolated_offline=True)
        with (patch.dict("os.environ", clear=True),
              patch.object(decision, "check_course_files", side_effect=ValueError("protected course file drift")),
              patch.object(diagnosis, "_replay") as replay,
              self.assertRaisesRegex(ValueError, "protected course file drift")):
            diagnosis._diagnose(args)
        replay.assert_not_called()
        self.assertFalse(args.trace_dir.exists())

    def test_distributed_replay_is_unsupported_not_exact(self):
        self.receipt["layout"] = dict(self.layout, world_size=2, device_type="cuda")
        self._jsonl(self.rows_path, self.rows[::2] + self.rows[1::2])
        self._pin_outputs()
        args = self._args(self.math, replay=True, isolated_offline=True)
        with patch.dict("os.environ", clear=True), patch.object(diagnosis, "_replay") as replay:
            result = diagnosis._diagnose(args)
        replay.assert_not_called()
        trace = decision.read_object(Path(result["observations"][0]["trace"]))
        self.assertEqual(trace["parity"], "not_observed")
        self.assertEqual(trace["parity_reason"], "distributed_native_replay_not_supported")
        self.assertEqual(trace["evidence"]["termination"]["status"], "not_observed")

    def test_parser_precedence_retains_exact_native_and_official_values(self):
        raw = "#### 1\nThe answer is: 42"
        row = dict(self.math, output="#### 1", extracted="1")
        actual = diagnosis._parser(dict(row, answer="42"), row, raw)
        self.assertEqual(actual["raw_completion"], raw)
        self.assertEqual(actual["raw_extracted"], "1")
        self.assertEqual(actual["scorer_extracted"], "1")
        self.assertTrue(actual["normalization_changed"])
        self.assertEqual(actual["format_observations"], ["parser_precedence"])
        self.assertIn({"format": "answer_is", "value": "42"}, actual["matching_alternatives"])
        self.assertEqual(diagnosis._parser(dict(row, answer="99"), row, raw)["format_observations"], [])

    def test_short_response_alone_is_not_eos_and_cap_requires_native_steps(self):
        terminals = {7: "assistant_end", 8: "bos"}
        self.assertEqual(diagnosis._termination([1], 1, 64, 1, terminals, ["context"])["status"], "not_observed")
        self.assertEqual(diagnosis._termination([1], 2, 64, 1, terminals, ["context"])["status"], "not_observed")
        eos = diagnosis._termination([1], 2, 2, 7, terminals, ["context"])
        self.assertEqual((eos["kind"], eos["terminal_token"]), ("terminal_token", "assistant_end"))
        cap = diagnosis._termination([1, 2], 2, 2, 2, terminals, ["context"])
        self.assertEqual((cap["kind"], cap["terminal_token"]), ("generation_cap", None))
        self.assertEqual(diagnosis._termination([1, 2], 2, 2, 7, terminals, ["context"])["status"], "not_observed")

    def test_syntax_is_not_assertion_and_assertion_origin_matters(self):
        item = dict(self.code, test="assert f() == 42")
        code = "def f():\n    return 1"
        syntax = diagnosis._syntax(item, "def f(:\n    pass")
        self.assertEqual(syntax["kind"], "syntax_error")
        self.assertEqual(diagnosis._syntax(item, code)["kind"], "compiled")
        evidence = {"syntax": diagnosis._syntax(item, code), "termination": {}, "calculator": {}, "parser": {}}
        for line, error, label in (
            (6, "AssertionError", "test_assertion_failure"),
            (4, "AssertionError", "execution_exception"),
            (6, "NameError: name 'test_helper' is not defined", "execution_exception"),
        ):
            with self.subTest(line=line, error=error):
                stderr = f'Traceback (most recent call last):\n  File "<llm>", line {line}, in <module>\n{error}\n'
                evidence["execution"] = diagnosis._execution(item, code, ExecutionResult(False, "", stderr, error))
                exc = error.split(":", 1)[0]
                self.assertEqual(evidence["execution"]["exception_type"], exc)
                self.assertEqual(evidence["execution"]["failure_line"], line)
                self.assertEqual(diagnosis._labels(evidence), [label])
        evidence["syntax"] = syntax
        evidence["execution"] = {}
        self.assertEqual(diagnosis._labels(evidence), ["syntax_error"])

    def test_meter_rejects_wrong_output_and_exact_token_or_flop_mismatch(self):
        row = self.math
        meter = SimpleNamespace(flops=0.0, tokens=0, flops_by_key={row["id"]: 16.0}, tokens_by_key={row["id"]: 9})
        rows = {decision._key(row): row}
        replayed, mismatch = diagnosis._meter_match([row], ["1"], meter, rows)
        self.assertIsNone(mismatch)
        self.assertEqual(replayed[row["id"]]["tokens"], 9)
        _, mismatch = diagnosis._meter_match([row], ["2"], meter, rows)
        self.assertEqual(mismatch, {"id": row["id"], "fields": {"output": {"archived": "1", "replayed": "2"}}})
        meter.flops_by_key[row["id"]] += 1e-13
        _, mismatch = diagnosis._meter_match([row], ["1"], meter, rows)
        self.assertIn("flops", mismatch["fields"])

    def test_exact_score_evidence_distinguishes_correct_answer_from_over_allowance(self):
        item = dict(self.math, answer="42")
        row = dict(self.math, output="42", extracted="42", tokens=decision.ALLOWANCE + 1,
                   correct=False, over_allowance=True)
        key = item["id"]
        trace = {"official_row": row, "evidence": {"syntax": {}}}
        lm = SimpleNamespace(flops=0, tokens=row["tokens"], flops_by_key={key: row["flops"]},
                             tokens_by_key={}, reset=lambda: None)
        native = {key: ("42", diagnosis._missing("fixture"), diagnosis._observed(calls=[]), 31, 3, 2)}
        with patch.object(diagnosis, "_native_capture", return_value=(["42"], native)):
            diagnosis._replay_batches(lm, None, [item], 1, {0: {key}}, {key: trace},
                                      {decision._key(row): row}, False)
        self.assertEqual(trace["parity"], "exact")
        self.assertEqual(trace["evidence"]["score"],
                         diagnosis._observed(kind="exact", correct=False, extracted="42", correct_before_allowance=True))

    def test_generation_only_routes_truncated_code_and_preserves_other_batch_drift(self):
        good, bad, companion = self.code, self.rows[256], self.rows[257]
        good.update(output="def f():\n    return 1", extracted="def f():\n    return 1")
        self._jsonl(self.rows_path, self.rows)
        self._pin_outputs()
        args = self._args(good, bad, replay=True, isolated_offline=True)
        rows = {decision._key(row): row for row in self.rows}
        meter = SimpleNamespace(flops=0.0, tokens=0, reset=lambda: None)

        def native_capture(lm, solver, batch, selected):
            selected_id, = selected
            lm.tokens_by_key = {item["id"]: 9 for item in batch}
            lm.flops_by_key = {item["id"]: 16.0 for item in batch}
            if selected_id == bad["id"]:
                lm.tokens_by_key[companion["id"]] = 10
            raw = "```python\n" + next(item["output"] for item in self.rows if item["id"] == selected_id)
            cap = diagnosis._termination([1] * 6, 6, 6, 1, {7: "assistant_end"}, ["context"])
            native = {selected_id: (raw, cap, diagnosis._observed(calls=[]), 31, 3, 6)}
            return [rows[decision._key(item)]["output"] for item in batch], native

        def replay(binding, items, plan, traces, execute_code):
            diagnosis._replay_batches(meter, None, items, 256, plan, traces, binding["rows"], execute_code)

        with (patch.dict("os.environ", clear=True),
              patch.object(diagnosis, "_replay", side_effect=replay),
              patch.object(diagnosis, "_native_capture", side_effect=native_capture),
              patch("tasks.eval_suite.execute_code", side_effect=AssertionError("must not execute"))):
            index = diagnosis._diagnose(args)
        self.assertEqual(index["status"], "partial")
        records = [decision.read_object(Path(ref["trace"])) for ref in index["observations"]]
        by_id = {record["official_row"]["id"]: record for record in records}
        matched, drifted = by_id[good["id"]], by_id[bad["id"]]
        self.assertEqual(matched["generation_parity"], "exact")
        self.assertEqual(matched["scorer_parity"], "not_observed")
        self.assertIsNone(matched["replayed_official_row"])
        self.assertCountEqual(matched["observed_labels"], ["observed_generation_cap", "unterminated_code_fence"])
        self.assertEqual(drifted["generation_parity"], "drift")
        self.assertEqual(drifted["observed_labels"], [])
        mismatch = {"id": companion["id"], "fields": {"tokens": {"archived": 9, "replayed": 10}}}
        self.assertEqual(drifted["evidence"]["batch"]["first_mismatch"], mismatch)

        arm = {k: self.receipt[k] for k in (
            "checkpoint_id", "metadata_sha256", "summary_sha256", "rows_sha256", "layout",
            "course_revision", "protected_course_sha256", "editable_model_sha256",
        )}
        arm["launch_sha256"] = decision.sha256(self.launch)
        identity = self.receipt["checkpoint_id"]
        self._json(args.output, index)
        opponents = {identity: {decision._key(row): {"correct": True} for row in (good, bad)}}
        evidence = decision._diagnoses(args.output, self.panel["panel_sha256"], {identity: (arm, rows)}, self.revision, opponents)
        consumed = {record["id"]: record for record in evidence["items"]}
        self.assertEqual(consumed[bad["id"]]["drift"]["first_mismatch"], mismatch)
        self.assertEqual(consumed[bad["id"]]["parity_reason"], "official_batch_drift")
        self.assertEqual(consumed[bad["id"]]["observed_labels"], [])
        findings = [f"trace_{label}" for label in evidence["regression_label_counts"][identity]]
        self.assertEqual(decision._next_experiment([], {"findings": findings})["branch"], "response_fit_regression")


if __name__ == "__main__":
    unittest.main()
