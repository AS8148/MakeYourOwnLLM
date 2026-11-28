from contextlib import contextmanager
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.diagnostics import decision, release as r


def write_json(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def replace_after_binary_read(path, replacement):
    original_open = Path.open

    @contextmanager
    def open_and_replace(candidate, mode="r", *args, **kwargs):
        with original_open(candidate, mode, *args, **kwargs) as stream:
            yield stream
        if candidate == path and mode == "rb" and replacement.exists():
            replacement.replace(path)

    return patch.object(Path, "open", open_and_replace)


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.root = self.base / "package"
        self.policy = self.root / "policy"
        self.tokenizer = self.policy / "tokenizer"
        self.tokenizer.mkdir(parents=True)
        self.ident = "base:frozen:4"
        self.layout = {"world_size": 1, "microbatch_size": 1, "accumulation": 2, "sequence_len": 8,
                       "dtype": "float32", "backend": "math"}
        file_content = "a" * 64
        spec = {"data_flops": 15}
        source_fingerprint = hashlib.sha256(json.dumps({"spec": spec, "version": 2,
            "outputs": [("train_000.parquet", file_content)]}, sort_keys=True).encode()).hexdigest()
        source = {"name": "fineweb", "kind": "pretrain", "spec": spec, "pipeline_version": 2,
                  "fingerprint": source_fingerprint, "data_flops": 15.0, "counts": {"train": 17, "contaminated": 2},
                  "outputs": [{"file": "train_000.parquet", "content_sha256": file_content}]}
        self.metadata = {"step": 4, "model_config": {"sequence_len": 8, "n_embd": 4},
                         "user_config": {"matrix_lr": .02}, "compute_ledger": {"stages": [
            {"stage": "base_train", "uid": "a" * 32, "finished_at": "2026-03-02T10:00:00+00:00", "run": "original",
             "model_tag": "frozen", "step": 4, "tokens": 64, "flops": 1000.0, "mixture": {"fineweb": 1.0},
             "init_from": None, "data": {"pretrain": {"fineweb": source_fingerprint}}}], "train_flops": 1000.0}}
        self.model_path = self.policy / "model_000004.pt"
        self.meta_path = self.policy / "meta_000004.json"
        self.model_path.write_bytes(b"synthetic weight artifact (never deserialized)")
        write_json(self.meta_path, self.metadata)
        write_json(self.root / "submission.json", {"models": {"policy": "policy"}, "data_card": "data_card.json",
                                               "data_manifest": "data_manifest.json", "runner": "experiment.sh"})
        self.sources_path = write_json(self.root / "data_manifest.json", {"sources": [source], "problems": []})
        write_json(self.root / "data_card.json", {"team": "Test Team", "notes": "Synthetic manifest evidence only.",
            "data_flops": 15.0, "sources": [{"name": "fineweb", "kind": "pretrain", "spec": spec, "train_docs": 17,
                                         "contaminated_removed": 2, "data_flops": 15.0, "how_used": "Pretraining fixture."}]})
        (self.root / "experiment.sh").write_text("#!/bin/bash\nexit 42\n", encoding="utf-8")
        seal_inputs = {f"data/val/{key}": value for key, value in r.RELEASED_SHA256.items()}
        self.seal = {"repository_inputs": {"files": seal_inputs}, "sources": {"pretrain": {"fineweb": source_fingerprint}}}
        for name, seal_key in r.TOKENIZER.items():
            path = self.tokenizer / name
            path.write_bytes(name.encode())
            self.seal[seal_key] = r.sha256(path)
        self.seal_path = write_json(self.base / "seal.json", self.seal)
        self.manifest = self.base / "frozen.json"
        self.panel = "e" * 64
        self.config = {"schema_version": 1, "source_revision": "rev", "checkpoint_id": self.ident,
                       "panel_sha256": self.panel, "parity_rule": "exact_item_outcomes",
                       "files": self._pins()}
        self.development_panel = "d" * 64
        self.freeze = {"schema_version": 1, "tool": "after-round", "status": "partial", "source_revision": "rev",
                       "panel_sha256": self.development_panel, "selected_checkpoint": self.ident,
                       "eligible_order": [self.ident], "trials": [{"checkpoint_id": self.ident,
                           "checkpoint_sha256": r.sha256(self.model_path), "checkpoint_metadata_sha256": r.sha256(self.meta_path),
                           "lineage_flops": 1000, "eligible": True}]}
        self.freeze_path = self.base / "after-round.json"
        self._pin_freeze()
        p = patch.object(r, "SEAL_SHA256", r.sha256(self.seal_path))
        q = patch.object(r, "build_partitions", return_value=({"panels": {
            "full": {"panel_sha256": self.panel}, "development": {"panel_sha256": self.development_panel}}}, {}))
        for replacement in (p, q):
            replacement.start()
            self.addCleanup(replacement.stop)

    def _pin_freeze(self):
        write_json(self.freeze_path, self.freeze)
        self.config["freeze"] = {"receipt": str(self.freeze_path), "receipt_sha256": r.sha256(self.freeze_path)}

    def _pins(self):
        return {path.relative_to(self.root).as_posix(): r.sha256(path) for path in self.root.rglob("*") if path.is_file()}

    def _audit(self):
        write_json(self.manifest, self.config)
        return r._release(SimpleNamespace(package=self.root, manifest=self.manifest, seal=self.seal_path,
                                          released=self.base / "unused", run_id="frozen"))

    def _command(self):
        write_json(self.manifest, self.config)
        return r._release_command(SimpleNamespace(package=self.root, manifest=self.manifest, seal=self.seal_path,
                                                  released=self.base / "unused", run_id="frozen"))

    def test_bad_auxiliary_evidence_cannot_turn_a_valid_package_into_a_compliance_failure(self):
        self.config["parity_rule"] = "typo"
        with self.assertRaisesRegex(ValueError, "preregister a release evaluation parity rule"):
            self._command()
        self.config["parity_rule"] = "exact_item_outcomes"
        wall = write_json(self.base / "wall.json", {})
        self.config["wall_time"] = {"receipt": str(wall), "receipt_sha256": "0" * 64}
        with self.assertRaisesRegex(ValueError, "artifact digest mismatch"):
            self._command()

    def test_only_actual_frozen_package_violations_can_authorize_fallback(self):
        fallback = "base:fallback:2"
        self.freeze["compliance_fallback_checkpoint"] = fallback
        self.freeze["eligible_order"].append(fallback)
        self.freeze["trials"].append({"checkpoint_id": fallback, "checkpoint_sha256": "1" * 64,
                                      "checkpoint_metadata_sha256": "2" * 64, "eligible": True})
        self._pin_freeze()
        (self.policy / "unexpected.pt").touch()
        result = self._command()
        self.assertEqual((result["scope"], result["status"]), (r._COMPLIANCE_SCOPE, "failed"))
        self.assertEqual(result["failed_check"], "unexpected or missing policy entry")
        failure_path = write_json(self.base / "failure.json", result)
        self.config["compliance_failure"] = {"receipt": str(failure_path), "receipt_sha256": r.sha256(failure_path)}
        bound = r._freeze(self.base, self.config, fallback, "1" * 64, "2" * 64, self.development_panel)
        self.assertEqual(bound["compliance_failure_sha256"], r.sha256(failure_path))
        write_json(failure_path, dict(result, scope="contradicted_pinned_release_attempt"))
        self.config["compliance_failure"]["receipt_sha256"] = r.sha256(failure_path)
        with self.assertRaisesRegex(ValueError, "fallback lacks a bound, failed winner compliance receipt"):
            r._freeze(self.base, self.config, fallback, "1" * 64, "2" * 64, self.development_panel)
        replacement = write_json(self.base / "replacement-failure.json", result)
        with replace_after_binary_read(failure_path, replacement), \
                self.assertRaisesRegex(ValueError, "fallback lacks a bound, failed winner compliance receipt"):
            r._freeze(self.base, self.config, fallback, "1" * 64, "2" * 64, self.development_panel)
        self.assertFalse(replacement.exists())
        self.model_path.write_bytes(b"other model with the same claimed pins")
        with self.assertRaisesRegex(ValueError, "package digest mismatch"):
            self._command()

    def test_static_package_reconciles_cost_and_reports_unknown_runtime(self):
        result = self._audit()
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["lineage_flops"], 1000)
        self.assertEqual(result["data_flops"], 15)
        self.assertIsNone(result["wall_time"])
        self.assertIsNone(result["runtime"])
        self.assertIn("a100_public_workload_qualification", result["missing_evidence"])
        self.assertFalse(result["strict_cap_verified"])

    def test_legal_package_for_nonselected_checkpoint_is_rejected(self):
        self.freeze["selected_checkpoint"] = "base:other:4"
        self._pin_freeze()
        with self.assertRaisesRegex(ValueError, "does not contain the frozen development winner"):
            self._audit()

    def test_freeze_selection_is_read_from_the_verified_bytes(self):
        replacement = write_json(self.base / "replacement-freeze.json", self.freeze)
        self.freeze["selected_checkpoint"] = "base:other:4"
        self._pin_freeze()
        with replace_after_binary_read(self.freeze_path, replacement), \
                self.assertRaisesRegex(ValueError, "does not contain the frozen development winner"):
            self._audit()
        self.assertFalse(replacement.exists())

    def test_package_json_preserves_strict_duplicate_and_nonfinite_checks(self):
        submission = self.root / "submission.json"
        card = self.root / "data_card.json"
        for path, prefix, error in ((submission, '"models": {},', "duplicate JSON object key"),
                                    (card, '"extra": NaN,', "invalid JSON number NaN")):
            with self.subTest(path=path):
                original = path.read_text(encoding="utf-8")
                path.write_text("{" + prefix + original[1:], encoding="utf-8")
                self.config["files"] = self._pins()
                receipt = self._command()
                self.assertEqual((receipt["scope"], receipt["status"]), (r._COMPLIANCE_SCOPE, "failed"))
                self.assertIn(error, receipt["failed_check"])
                path.write_text(original, encoding="utf-8")

    def test_runner_header_comes_from_the_bytes_under_its_hash(self):
        runner = self.root / "experiment.sh"
        replacement = self.base / "replacement.sh"
        replacement.write_bytes(b"not a shebang\n")
        with replace_after_binary_read(runner, replacement):
            self.assertEqual(self._command()["status"], "partial")
        self.assertFalse(replacement.exists())
        with self.assertRaisesRegex(ValueError, "package digest mismatch: experiment.sh"):
            self._command()
        self.config["files"] = self._pins()
        receipt = self._command()
        self.assertEqual((receipt["scope"], receipt["status"]), (r._COMPLIANCE_SCOPE, "failed"))
        self.assertEqual(receipt["failed_check"], "runner lacks its interpreter line")

    def test_ledger_cost_must_match_checkpoint_graph_estimator(self):
        model_sha, meta_sha = r.sha256(self.model_path), r.sha256(self.meta_path)
        rate = write_json(self.base / "runtime-estimator.json", {
            "schema_version": 1, "tool": "runtime", "source_revision": "rev", "status": "ok",
            "checkpoint": {"stage": "base", "tag": "frozen", "step": 4, "model_sha256": model_sha, "meta_sha256": meta_sha},
            "model": {"config": self.metadata["model_config"], "official_matmul_parameters": 2, "windows_left_distance": [4]},
            "runtime": {"length": 4}, "counts": {"train": {"official_estimate_flops": 816,
                        "reconciled_within_tolerance": True, "unreconciled_flops": 0}},
            "ledger_semantics": {"stage_flops_per_padded_position": 204},
        })
        self.config["stages"] = [{"checkpoint_id": self.ident, "layout": self.layout,
                                  "checkpoint_sha256": model_sha, "metadata_sha256": meta_sha,
                                  "estimator": {"receipt": str(rate), "receipt_sha256": r.sha256(rate)}}]
        with self.assertRaisesRegex(ValueError, "declared training FLOPs differ"):
            self._audit()

    def test_extra_policy_and_symlink_reject_artifact(self):
        extra = self.policy / "model_000005.pt"
        extra.touch()
        with self.assertRaisesRegex(ValueError, "unexpected or missing policy entry"):
            self._audit()
        extra.unlink()
        original = self.base / self.model_path.name
        self.model_path.rename(original)
        self.model_path.symlink_to(original)
        with self.assertRaisesRegex(ValueError, "symbolic links"):
            self._audit()
        for path in ("../outside", "/absolute", "policy//file", "policy\\file"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                r._package_path(self.root, path)

    def test_bundle_hashes_and_pinned_tokenizer_are_independent_checks(self):
        (self.tokenizer / "tokenizer.pkl").write_bytes(b"different cache tokenizer")
        with self.assertRaisesRegex(ValueError, "package digest mismatch"):
            self._audit()
        self.config["files"] = self._pins()
        with self.assertRaisesRegex(ValueError, "differs from the training seal"):
            self._audit()

    def test_source_manifest_mismatch_and_warning_fail_even_when_repinned(self):
        observed = decision.read_object(self.sources_path)
        observed["problems"].append("warning")
        write_json(self.sources_path, observed)
        self.config["files"] = self._pins()
        with self.assertRaisesRegex(ValueError, "data warnings"):
            self._audit()
        observed["problems"].clear()
        observed["sources"][0]["outputs"][0]["content_sha256"] = "0" * 64
        write_json(self.sources_path, observed)
        self.config["files"] = self._pins()
        with self.assertRaisesRegex(ValueError, "fingerprint mismatch"):
            self._audit()

    def test_fresh_runner_requires_independent_ids_and_semantic_ledger_parity(self):
        fresh = self.base / "fresh"
        fresh.mkdir()
        fresh_model = fresh / self.model_path.name
        fresh_meta = fresh / self.meta_path.name
        fresh_model.write_bytes(self.model_path.read_bytes())  # Exact bytes are possible, but not proof on their own.
        reproduced = deepcopy(self.metadata)
        recreated = reproduced["compute_ledger"]["stages"][0]
        recreated.update(uid="b" * 32, finished_at="2026-03-03T10:00:00+00:00", run="fresh")
        write_json(fresh_meta, reproduced)
        runner_log = fresh / "runner.log"
        runner_log.write_text("external fresh-runner log fixture\n", encoding="utf-8")
        stage = {"checkpoint_id": self.ident, "checkpoint_sha256": r.sha256(self.model_path),
                 "metadata_sha256": r.sha256(self.meta_path), "layout": self.layout}
        self.config["stages"] = [stage]
        fresh_stage = dict(stage, checkpoint=str(fresh_model), metadata=str(fresh_meta), metadata_sha256=r.sha256(fresh_meta))
        self.config["fresh_reproduction"] = {"stages": [fresh_stage], "runner_log": str(runner_log),
            "runner_log_sha256": r.sha256(runner_log), "runner_sha256": self.config["files"]["experiment.sh"],
            "seal_sha256": r.SEAL_SHA256, "source_revision": "rev", "fresh_cache": True}
        receipt = self._audit()
        self.assertTrue(receipt["reproduced"]["semantic_ledger_matches"])
        self.assertFalse(receipt["reproduced"]["official_parity_checked"])
        replacement = runner_log.with_name("replacement.log")
        runner_log.rename(replacement)
        runner_log.touch()
        fresh_config = self.config["fresh_reproduction"]
        fresh_config["runner_log_sha256"] = r.sha256(runner_log)
        with replace_after_binary_read(runner_log, replacement), \
                self.assertRaisesRegex(ValueError, "fresh runner receipt does not bind"):
            self._audit()
        self.assertFalse(replacement.exists())
        fresh_config["runner_log_sha256"] = r.sha256(runner_log)
        recreated["uid"] = "a" * 32
        write_json(fresh_meta, reproduced)
        fresh_stage["metadata_sha256"] = r.sha256(fresh_meta)
        with self.assertRaisesRegex(ValueError, "reuses original ledger stage IDs"):
            self._audit()
        recreated.update(uid="b" * 32, tokens=68)
        write_json(fresh_meta, reproduced)
        fresh_stage["metadata_sha256"] = r.sha256(fresh_meta)
        with self.assertRaisesRegex(ValueError, "fresh stage ledger differs"):
            self._audit()

    def test_strict_budget_and_fixed_rl_integral_float_tokens(self):
        meta = deepcopy(self.metadata)
        ledger = meta["compute_ledger"]
        ledger["stages"].append({"stage": "rl", "uid": "c" * 32, "model_tag": "rl_child", "step": 1,
            "parent": self.ident, "data": {"rl": {"fixed_math": "c" * 64}}, "flops": 100.0,
            "rollout_flops": 5.0, "math_tokens": 256.0, "code_tokens": 0.0})
        ledger["train_flops"] = 1100.0
        del meta["step"]  # Fixed RL metadata stores it in the last ledger stage.
        self.assertEqual(r._completed_metadata(meta)[-1], 1100)
        ledger["stages"][-1]["parent"] = "base:wrong:3"
        with self.assertRaisesRegex(ValueError, "ledger parent mismatch"):
            r._completed_metadata(meta)
        ledger["stages"][-1].update(parent=self.ident, flops=3.01e18)
        ledger["train_flops"] = ledger["stages"][0]["flops"] + ledger["stages"][-1]["flops"]
        with self.assertRaisesRegex(ValueError, "strict 3e18"):
            r._completed_metadata(meta)

    def test_local_runtime_does_not_claim_a100_qualification(self):
        layout = {"batch_size": 256, "world_size": 1, "device": "CPU", "dtype": "float32", "backend": "math"}
        evaluation = {"rows_sha256": "b" * 64, "summary_sha256": "c" * 64, "layout": layout,
                      "evaluation_seconds_rounded": 9, "process_elapsed_seconds": None}
        log = self.base / "environment.log"
        log.write_text("isolated CPU test fixture\n", encoding="utf-8")
        record = write_json(self.base / "runtime.json", {"source_revision": "rev", "checkpoint_sha256": "a" * 64,
            "run_id": "frozen", "scope": "measured", "rows_sha256": evaluation["rows_sha256"],
            "summary_sha256": evaluation["summary_sha256"], "layout": layout, "process_elapsed_seconds": 10,
            "network_off": True, "external_caches_absent": True, "secrets_absent": True,
            "environment_log": str(log), "environment_log_sha256": r.sha256(log)})
        result = r._check_runtime(self.base, {"receipt": str(record), "receipt_sha256": r.sha256(record)},
                                  evaluation, "rev", "a" * 64, "frozen")
        self.assertTrue(result["offline"])
        self.assertIsNone(result["a100_qualification"])
        self.assertEqual(result["process_elapsed_seconds"], 10)

    def _full_evaluation_fixture(self):
        from scripts.diagnostics.decision import COURSE_REVISION, EVALUATOR_COURSE_PATHS, OFFICIAL_CONFIG, SUBSETS, check_course_files
        from scripts.diagnostics.diagnosis import fixed_source_sha256

        sources = fixed_source_sha256()

        suite = self.base / "local-full-suite"
        suite.mkdir()
        for family in ("math", "code"):
            (suite / f"{family}_val.jsonl").write_text("{}\n", encoding="utf-8")
        membership = {s: [s] for s in SUBSETS}
        panel = {"panel_sha256": self.panel, "membership": membership,
                 "file_sha256": {path.name: r.sha256(path) for path in suite.iterdir()}}

        def evaluation(label, model, device, correct, cd):
            rows_path = self.base / f"{label}.jsonl"
            rows = [{"family": s.split("/")[0], "subset": s.split("/")[1], "id": s,
                     "correct": correct, "tokens": 22, "flops": 30, "over_allowance": False,
                     "output": "1", "extracted": "1"} for s in membership]
            rows_path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            budget = {"pretrain_flops": 1000, "sft_flops": 0, "rl_flops": 0, "total_flops": 1000,
                      "budget_flops": r.CAP, "data_flops": cd, "within_budget": True}
            summary_path = write_json(self.base / f"{label}.json", {
                "model": model, "suite": str(suite), "config": OFFICIAL_CONFIG, "budget": budget,
                "summary": {"num_problems": len(rows), "final_score": int(correct),
                            "subsets": {s: {"n": 1, "accuracy": int(correct)} for s in membership},
                            "families": {"math": int(correct), "code": int(correct)},
                            "inference_tokens_per_problem": {"mean": 22, "max": 22, "allowance": 16384, "over_allowance": 0},
                            "inference_flops_per_problem": 30},
            })
            stdout = self.base / f"{label}.log"
            stdout.write_text("Evaluation time: 17s\n", encoding="utf-8")
            entry = {"checkpoint_sha256": r.sha256(self.model_path), "summary": str(summary_path),
                     "summary_sha256": r.sha256(summary_path), "rows": str(rows_path), "rows_sha256": r.sha256(rows_path),
                     "suite_dir": str(suite), "layout": {"batch_size": 256, "world_size": 1, "device": device,
                                                       "backend": "math", "dtype": "float32"}}
            metadata_sha = r.sha256(self.meta_path)
            snapshot = {"checkpoint": {"sha256": entry["checkpoint_sha256"]}, "metadata": {"sha256": metadata_sha},
                        "tokenizer": {"sha256": self.seal["tokenizer_sha256"]},
                        "token_bytes": {"sha256": self.seal["token_bytes_sha256"]}}
            launch = write_json(self.base / f"{label}-launch.json", {
                "tool": "official-eval", "schema_version": 1, "status": "ok", "source_revision": "rev", "panel_sha256": self.panel,
                "fixed_source_sha256": sources, "suite_file_sha256": panel["file_sha256"],
                "course_revision": COURSE_REVISION, "protected_course_sha256": check_course_files(EVALUATOR_COURSE_PATHS),
                "editable_model_sha256": sources["nanochat/gpt.py"], "panel": "full", "freeze_sha256": self.config["freeze"]["receipt_sha256"],
                "isolation": {"scope": "operator_attested_external_isolation", "network_disabled": True,
                              "isolated_from_host_and_secrets": True, "verified_by_tool": False},
                "checkpoint_id": self.ident, "metadata_sha256": metadata_sha, "before": snapshot, "after": snapshot,
                "resolved_model": model, "stdout": str(stdout), "stdout_sha256": r.sha256(stdout), "process_elapsed_seconds": 20,
                **{key: entry[key] for key in ("checkpoint_sha256", "summary_sha256", "rows_sha256", "layout")},
            })
            return dict(entry, launch={"receipt": str(launch), "receipt_sha256": r.sha256(launch)})
        return panel, suite, evaluation

    def test_cross_layout_package_and_runner_scores_are_reported_separately(self):
        panel, _, evaluation = self._full_evaluation_fixture()

        self.config["selected_evaluation"] = evaluation("selected", self.ident, "CPU", True, 0)
        self.config["package_evaluation"] = evaluation("packaged", str(self.policy), "A100 80GB", False, 15)
        with patch.object(r, "build_partitions", return_value=({"panels": {
                "full": panel, "development": {"panel_sha256": self.development_panel}}}, {})):
            result = self._audit()
            self.assertEqual(result["package_score_comparison"], {"same_layout": False,
                         "official_parity_checked": False, "macro_delta": -1})
            self.config["package_evaluation"] = evaluation("packaged-local", str(self.policy), "CPU", False, 15)
            with self.assertRaisesRegex(ValueError, "official item outcomes differ"):
                self._audit()

    def _a100_evaluation(self, seconds):
        panel, _, evaluation = self._full_evaluation_fixture()
        package_eval = evaluation("packaged", str(self.policy), "A100 80GB", True, 15)
        launch = package_eval["launch"]
        launch_path = Path(launch["receipt"])
        write_json(launch_path, dict(decision.read_object(launch_path), process_elapsed_seconds=seconds))
        launch["receipt_sha256"] = r.sha256(launch_path)
        self.config["package_evaluation"] = package_eval
        environment = self.base / "environment.log"
        environment.write_text("offline A100 runtime fixture\n", encoding="utf-8")
        runtime = write_json(self.base / "runtime.json", {
            "scope": "measured", "source_revision": "rev", "run_id": "frozen",
            "network_off": True, "external_caches_absent": True, "secrets_absent": True,
            "device_memory_bytes": 80 << 30, "peak_reserved_bytes": 10 << 30,
            "environment_log": str(environment), "environment_log_sha256": r.sha256(environment),
            **{key: package_eval[key] for key in ("checkpoint_sha256", "rows_sha256", "summary_sha256", "layout")},
        })
        self.config["runtime"] = {"receipt": str(runtime), "receipt_sha256": r.sha256(runtime)}
        return panel, package_eval, launch_path

    def test_measured_a100_public_workload_over_limit_is_an_explicit_compliance_failure(self):
        panel, _, _ = self._a100_evaluation(7200)
        with patch.object(r, "build_partitions", return_value=({"panels": {
                "full": panel, "development": {"panel_sha256": self.development_panel}}}, {})):
            result = self._command()
        self.assertEqual((result["scope"], result["status"]), (r._COMPLIANCE_SCOPE, "failed"))
        self.assertFalse(result["runtime"]["a100_qualification"]["public_workload_under_two_hours"])
        self.assertIn("two hours", result["failed_check"])

    def test_a100_timing_from_a_replaced_launch_receipt_cannot_authorize_fallback(self):
        panel, _, launch_path = self._a100_evaluation(7190)
        replacement = write_json(self.base / "replacement-launch.json",
                                 dict(decision.read_object(launch_path), process_elapsed_seconds=7210))
        with (patch.object(r, "build_partitions", return_value=({"panels": {
                "full": panel, "development": {"panel_sha256": self.development_panel}}}, {})),
              replace_after_binary_read(launch_path, replacement)):
            result = self._command()
        self.assertFalse(replacement.exists())
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["runtime"]["process_elapsed_seconds"], 7190)
        self.assertTrue(result["runtime"]["a100_qualification"]["public_workload_under_two_hours"])

    def test_official_outputs_are_consumed_from_their_verified_snapshots(self):
        panel, package_eval, launch_path = self._a100_evaluation(7190)
        stdout = Path(decision.read_object(launch_path)["stdout"])
        for path, content in ((Path(package_eval["summary"]), b"{}"), (Path(package_eval["rows"]), b"{}\n"),
                              (stdout, b"Evaluation time: 7201s\n")):
            with self.subTest(path=path):
                original = path.read_bytes()
                replacement = self.base / "replacement-output"
                replacement.write_bytes(content)
                with (patch.object(r, "build_partitions", return_value=({"panels": {
                        "full": panel, "development": {"panel_sha256": self.development_panel}}}, {})),
                      replace_after_binary_read(path, replacement)):
                    result = self._command()
                self.assertFalse(replacement.exists())
                self.assertEqual(result["package_evaluation"]["evaluation_seconds_rounded"], 17)
                self.assertTrue(result["runtime"]["a100_qualification"]["public_workload_under_two_hours"])
                path.write_bytes(original)

    def test_fresh_reproduction_authorizes_both_weight_cases_and_rejects_wrong_lineage(self):
        from scripts.diagnostics import decision as d

        panel, suite, fixture_eval = self._full_evaluation_fixture()
        selected = fixture_eval("selected", self.ident, "CPU", True, 0)
        self.config["selected_evaluation"] = selected
        self.config["stages"] = [{"checkpoint_id": self.ident, "checkpoint_sha256": r.sha256(self.model_path),
                                  "metadata_sha256": r.sha256(self.meta_path), "layout": self.layout}]
        panels = {"panels": {"full": panel, "development": {"panel_sha256": self.development_panel}}}
        authorizations = set()
        for label in ("same-weights", "different-weights", "wrong-lineage", "fallback", "false-fallback"):
            with self.subTest(label=label):
                if label in ("fallback", "false-fallback"):
                    winner = dict(self.freeze["trials"][0], checkpoint_id="base:original:4",
                                  checkpoint_sha256="1" * 64, checkpoint_metadata_sha256="2" * 64)
                    if label == "fallback":
                        self.freeze.update(selected_checkpoint=winner["checkpoint_id"], compliance_fallback_checkpoint=self.ident)
                        self.freeze["trials"].insert(0, winner)
                        self.freeze["eligible_order"].insert(0, winner["checkpoint_id"])
                        self._pin_freeze()
                        selected = fixture_eval("selected-fallback", self.ident, "CPU", True, 0)
                        self.config["selected_evaluation"] = selected
                    failure = write_json(self.base / f"{label}-failure.json", {
                        "schema_version": 1, "tool": "release-audit", "status": "failed", "source_revision": "rev",
                        "scope": r._COMPLIANCE_SCOPE, "failed_check": "synthetic package violation",
                        "checkpoint_id": winner["checkpoint_id"], "checkpoint_sha256": winner["checkpoint_sha256"],
                        "metadata_sha256": winner["checkpoint_metadata_sha256"] if label == "fallback" else "3" * 64,
                        "freeze_sha256": self.config["freeze"]["receipt_sha256"],
                    })
                    self.config["compliance_failure"] = {"receipt": str(failure), "receipt_sha256": r.sha256(failure)}
                directory = self.base / label
                directory.mkdir()
                model = directory / self.model_path.name
                model.write_bytes(self.model_path.read_bytes() if label == "same-weights" else label.encode())
                fresh_metadata = deepcopy(self.metadata)
                row = fresh_metadata["compute_ledger"]["stages"][0]
                row.update(uid="b" * 32, finished_at="2026-03-03T10:00:00+00:00")
                if label == "wrong-lineage":
                    row["tokens"] += 4
                metadata = write_json(directory / self.meta_path.name, fresh_metadata)
                log = directory / "runner.log"
                log.write_text("independent fresh runner fixture\n", encoding="utf-8")
                fresh = {"source_revision": "rev", "fresh_cache": True, "runner_sha256": self.config["files"]["experiment.sh"],
                         "runner_log": str(log), "runner_log_sha256": r.sha256(log), "seal_sha256": r.SEAL_SHA256,
                         "stages": [{"checkpoint_id": self.ident, "checkpoint": str(model), "checkpoint_sha256": r.sha256(model),
                                     "metadata": str(metadata), "metadata_sha256": r.sha256(metadata), "layout": self.layout}]}
                self.config["fresh_reproduction"] = fresh
                write_json(self.manifest, self.config)
                arguments = SimpleNamespace(
                    execute=True, isolated_offline=True, world_size=1, model=self.ident, submission=None, checkpoint_id=None,
                    suite=suite, released=suite, panel="full", freeze=self.freeze_path,
                    freeze_sha256=self.config["freeze"]["receipt_sha256"], expect_checkpoint_sha256=r.sha256(model),
                    reproduction_package=self.root, reproduction_manifest=self.manifest,
                    reproduction_manifest_sha256=r.sha256(self.manifest), reproduction_seal=self.seal_path,
                    run_id=label, device_type="cpu", output=None, summary=directory / "full.json",
                    rows=directory / "full.jsonl", stdout=directory / "full.log",
                )
                files = {"checkpoint": model, "metadata": metadata, "tokenizer": self.tokenizer / "tokenizer.pkl",
                         "token_bytes": self.tokenizer / "token_bytes.pt"}

                def evaluator(command, stdout, stderr, check, cwd):
                    arguments.summary.write_bytes(Path(selected["summary"]).read_bytes())
                    arguments.rows.write_bytes(Path(selected["rows"]).read_bytes())
                    stdout.write("Evaluation time: 0s\n")
                    return SimpleNamespace(returncode=0)

                with (patch.object(d, "build_partitions", return_value=(panels, {})),
                      patch.object(r, "build_partitions", return_value=(panels, {})),
                      patch("scripts.diagnostics.runtime.source_revision", return_value="rev"),
                      patch.object(d, "_official_target", return_value=(self.ident, files)),
                      patch.object(r, "_verify_tagged_runner") as tagged_runner,
                      patch.object(d, "_official_layout", return_value=selected["layout"]),
                      patch.object(d, "_stream_sha256", wraps=d._stream_sha256) as read,
                      patch.object(d.subprocess, "run", side_effect=evaluator) as launch):
                    if label == "wrong-lineage":
                        with self.assertRaisesRegex(ValueError, "fresh stage ledger differs"):
                            d._capture_eval(arguments)
                        launch.assert_not_called()
                        continue
                    if label == "false-fallback":
                        with self.assertRaisesRegex(ValueError, "fallback lacks a bound, failed winner compliance receipt"):
                            d._capture_eval(arguments)
                        launch.assert_not_called()
                        continue
                    result = d._capture_eval(arguments)
                    launch.assert_called_once()
                    # Read the scored weights before and after launch, not again during authorization.
                    self.assertEqual(sum(call.args[0].name == str(model) for call in read.call_args_list), 2)
                    tagged_runner.assert_called_once_with("rev", self.config["files"]["experiment.sh"])
                    self.assertEqual(result["metadata_sha256"], r.sha256(metadata))
                    proof = result["reproduction_authorization_sha256"]
                    self.assertTrue(r.digest(proof))
                    authorizations.add(proof)
                    receipt = write_json(directory / "launch.json", result)
                    fresh["evaluation"] = {**{k: result[k] for k in ("checkpoint_sha256", "summary", "summary_sha256",
                                           "rows", "rows_sha256", "layout")}, "suite_dir": str(suite),
                                           "launch": {"receipt": str(receipt), "receipt_sha256": r.sha256(receipt)}}
                    self.assertTrue(self._audit()["reproduced"]["official_parity_checked"])
                    with self.assertRaisesRegex(ValueError, "reproduction-only scores cannot enter paired"):
                        d._arm(directory, dict(fresh["evaluation"], checkpoint=str(model), checkpoint_id=self.ident,
                                             run_id=label), panel, "rev")
        self.assertEqual(len(authorizations), 3)

    def test_tagged_runner_compares_original_git_blob_not_working_copy(self):
        original = b"#!/bin/bash\nexit 0\n"
        revision = "a" * 40
        pin = hashlib.sha256(original).hexdigest()
        with patch.object(r.subprocess, "check_output", return_value=original) as read_git:
            r._verify_tagged_runner(revision, pin)
            self.assertEqual(read_git.call_args.args[0], ["git", "show", f"{revision}:runs/experiment.sh"])
            with self.assertRaisesRegex(ValueError, "packaged runner differs"):
                r._verify_tagged_runner(revision, "b" * 64)

    def test_closed_form_rollout_matches_independent_exact_loop(self):
        from nanochat.compute import generation_flops

        windows, width, matmuls = [0, 1, 7, 64, 1024], 16, 213
        model = {"config": {"n_embd": width}, "official_matmul_parameters": matmuls,
                 "windows_left_distance": windows}
        baseline = SimpleNamespace(
            estimate_prefill_flops=lambda n: 2 * matmuls * n
                         + 4 * width * sum(min(w, t) for w in windows for t in range(1, n + 1)),
            estimate_decode_flops=lambda n: 2 * matmuls + 4 * width * sum(min(w, n) for w in windows),
        )
        for prompt in (1, 6, 7, 64, 1000):
            for steps in (0, 1, 7, 64, 256):
                with self.subTest(prompt=prompt, steps=steps):
                    expected = generation_flops(baseline, prompt, 16, steps)
                    self.assertEqual(r._generation_flops(model, {"prompt_tokens": prompt,
                                     "samples": 16, "decode_steps": steps}), expected)
