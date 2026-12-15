import hashlib
import json
import subprocess
import unittest
from contextlib import contextmanager
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from scripts.diagnostics import decision
from scripts.diagnostics import release as r

SYNTHETIC_WEIGHTS = b"synthetic weight artifact (never deserialized)"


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


def reject_payload_reads(*paths):
    original_open = Path.open
    forbidden = {path.resolve() for path in paths}

    def checked_open(path, mode="r", *args, **kwargs):
        if ("r" in mode or "+" in mode) and path.resolve() in forbidden:
            raise AssertionError(f"opened checkpoint payload: {path}")
        return original_open(path, mode, *args, **kwargs)

    return patch.object(Path, "open", checked_open)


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
        self.model_path.write_bytes(SYNTHETIC_WEIGHTS)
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
        self.config = {"schema_version": 1, "source_revision": "rev", "release_revision": "release", "checkpoint_id": self.ident,
                       "panel_sha256": self.panel, "parity_rule": "exact_item_outcomes",
                       "files": self._pins()}
        self.development_panel = "d" * 64
        self.freeze = {"schema_version": 1, "tool": "after-round", "status": "partial", "source_revision": "rev",
                       "panel_sha256": self.development_panel, "selected_checkpoint": self.ident,
                       "eligible_order": [self.ident], "trials": [{"checkpoint_id": self.ident,
                           "checkpoint_metadata_sha256": r.sha256(self.meta_path),
                           "lineage_flops": 1000, "eligible": True}]}
        self.freeze_path = self.base / "after-round.json"
        self._pin_freeze()
        p = patch.object(r, "focused_lock_sha256", return_value=r.sha256(self.seal_path))
        q = patch.object(r, "build_partitions", return_value=({"panels": {
            "full": {"panel_sha256": self.panel}, "development": {"panel_sha256": self.development_panel}}}, {}))
        self.verify_source = r._verify_release_source
        self.verify_runner = r._verify_tagged_runner
        for replacement in (p, q, patch.object(r, "_verify_release_source"), patch.object(r, "_verify_tagged_runner"),
                            patch.object(r, "_verify_release_checkout")):
            replacement.start()
            self.addCleanup(replacement.stop)

    def _pin_freeze(self):
        write_json(self.freeze_path, self.freeze)
        self.config["freeze"] = {"receipt": str(self.freeze_path), "receipt_sha256": r.sha256(self.freeze_path)}

    def _pins(self):
        return {path.relative_to(self.root).as_posix(): r.sha256(path)
                for path in self.root.rglob("*") if path != self.model_path and path.is_file()}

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

    def _a100_observation(self, winner, files, termination="deadline_exceeded"):
        layout = {"batch_size": 256, "world_size": 1, "device": "NVIDIA A100-SXM4-80GB",
                  "device_type": "cuda", "backend": "PyTorch SDPA", "dtype": "torch.bfloat16", "torch_version": "2.9"}
        expected = r._failure_identity("rev", "release", winner["checkpoint_id"],
                                       winner["checkpoint_metadata_sha256"], self.config["freeze"]["receipt_sha256"],
                                       self.panel, r.digest_json(files), layout)
        record = dict(expected, schema_version=1, scope=r._A100_OBSERVATION_SCOPE, operator="operator", observer="reviewer",
                      network_off=True, external_caches_absent=True, secrets_absent=True,
                      stock_full_package_invocation=True, evaluation_started=True, clean_release_checkout=True, exclusive_gpu=True,
                      cuda_capability=[8, 0], device_memory_bytes=80 << 30, dtype_override_absent=True, attention_override_absent=True,
                      termination=termination, deadline_seconds=7200,
                      process_elapsed_seconds=7200 if termination == "deadline_exceeded" else 17)
        for field in ("process_log", "environment_log"):
            log = self.base / f"{field}.log"
            log.write_text(f"synthetic independent {field}\n", encoding="utf-8")
            record[field], record[f"{field}_sha256"] = str(log), r.sha256(log)
        path = write_json(self.base / "observer.json", record)
        return expected, {"receipt": str(path), "receipt_sha256": r.sha256(path)}

    def _pin_independent_charge(self):
        charge = 64 * 252
        ledger = self.metadata["compute_ledger"]
        ledger["train_flops"] = ledger["stages"][0]["flops"] = charge
        write_json(self.meta_path, self.metadata)
        self.config["files"] = self._pins()
        meta_sha = r.sha256(self.meta_path)
        self.freeze["trials"][0].update(checkpoint_metadata_sha256=meta_sha, lineage_flops=charge)
        self._pin_freeze()
        estimator = write_json(self.base / "independent-charge.json", {
            "schema_version": 1, "tool": "runtime", "source_revision": "rev", "status": "ok",
            "checkpoint": {"stage": "base", "tag": "frozen", "step": 4, "meta_sha256": meta_sha},
            "model": {"config": self.metadata["model_config"], "official_matmul_parameters": 2, "windows_left_distance": [4]},
            "runtime": {"length": 4}, "counts": {"train": {"official_estimate_flops": 1008,
                        "reconciled_within_tolerance": True, "unreconciled_flops": 0}},
            "ledger_semantics": {"stage_flops_per_padded_position": 252},
        })
        self.config["stages"] = [{"checkpoint_id": self.ident, "metadata_sha256": meta_sha,
                                  "layout": self.layout, "estimator": {"receipt": str(estimator), "receipt_sha256": r.sha256(estimator)}}]

    def test_only_bound_a100_timeout_or_oom_on_the_frozen_winner_authorizes_fallback(self):
        fallback = "base:fallback:2"
        self.freeze["compliance_fallback_checkpoint"] = fallback
        self.freeze["eligible_order"].append(fallback)
        self.freeze["trials"].append({"checkpoint_id": fallback, "checkpoint_metadata_sha256": "2" * 64, "eligible": True})
        self._pin_freeze()
        failure_path = self.base / "failure.json"

        def authorize(receipt):
            write_json(failure_path, receipt)
            config = dict(self.config, compliance_failure={"receipt": str(failure_path), "receipt_sha256": r.sha256(failure_path)})
            return r._freeze(self.base, config, fallback, "2" * 64, self.development_panel,
                             full_panel_sha=self.panel)

        winner = self.freeze["trials"][0]
        extra = self.policy / "unexpected.pt"
        extra.touch()
        defect = self._command()
        self.assertEqual((defect["scope"], defect["status"]), (r._COMPLIANCE_SCOPE, "failed"))
        with self.assertRaisesRegex(ValueError, "fallback lacks a bound, failed winner A100 receipt"):
            authorize(defect)
        extra.unlink()
        expected, slot = self._a100_observation(winner, self.config["files"])
        self.config.update(a100_layout=expected["layout"], a100_failure=slot)
        with self.assertRaisesRegex(ValueError, "requires independent strict-cap verification"):
            self._command()
        self._pin_independent_charge()
        ranking = self.freeze_path.read_bytes()
        for termination in ("deadline_exceeded", "torch.cuda.OutOfMemoryError"):
            with self.subTest(termination=termination):
                expected, slot = self._a100_observation(winner, self.config["files"], termination)
                self.config.update(a100_layout=expected["layout"], a100_failure=slot)
                receipt = self._command()
                self.assertEqual((receipt["scope"], receipt["status"]), (r._A100_FAILURE_SCOPE, "failed"))
                self.assertEqual(receipt["a100_failure"]["termination"], termination)
                self.assertNotIn("package_evaluation", receipt)
                self.assertTrue(receipt["strict_cap_verified"])
                self.assertEqual(authorize(receipt)["compliance_failure_sha256"], r.sha256(failure_path))
                with self.assertRaisesRegex(ValueError, "fallback lacks a bound, failed winner A100 receipt"):
                    authorize(dict(receipt, freeze_sha256="f" * 64))
                with self.assertRaisesRegex(ValueError, "reconciled independent strict-cap proof"):
                    authorize(dict(receipt, strict_cap_verified=False))
                with self.assertRaisesRegex(ValueError, "verified package roster and non-weight files"):
                    authorize(dict(receipt, files=dict(receipt["files"], **{"data_card.json": "f" * 64})))
                wrong_layout = dict(expected["layout"], backend="different")
                with self.assertRaisesRegex(ValueError, "exact offline A100-80GB grader layout"):
                    authorize(dict(receipt, a100_failure=dict(receipt["a100_failure"], layout=wrong_layout)))
        self.assertEqual(self.freeze_path.read_bytes(), ranking)
        self.freeze["eligible_order"].insert(1, "base:second:2")
        self._pin_freeze()
        with self.assertRaisesRegex(ValueError, "not the next eligible checkpoint"):
            authorize(receipt)
        self.freeze["eligible_order"].pop(1)
        self._pin_freeze()
        expected, slot = self._a100_observation(winner, self.config["files"], "nonzero_exit")
        self.config.update(a100_layout=expected["layout"], a100_failure=slot)
        with self.assertRaisesRegex(ValueError, "only an independently observed A100"):
            self._command()
        self.meta_path.write_bytes(b"other metadata with the same claimed pins")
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

    def test_package_model_is_required_but_not_opened_or_pinned(self):
        model_name = self.model_path.relative_to(self.root).as_posix()
        metadata_name = self.meta_path.relative_to(self.root).as_posix()
        self.model_path.write_bytes(b"nonempty packaged weight fixture")
        with reject_payload_reads(self.model_path):
            result = self._audit()
            self.assertEqual((result["checkpoint_id"], result["metadata_sha256"]),
                             (self.ident, self.config["files"][metadata_name]))
            self.assertNotIn(model_name, result["files"])
            self.config["files"][model_name] = "0" * 64
            with self.assertRaisesRegex(ValueError, "non-weight package files"):
                self._audit()
            del self.config["files"][model_name]
            self.model_path.write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "expected nonempty package model"):
                self._audit()
            self.model_path.unlink()
            with self.assertRaisesRegex(ValueError, "expected nonempty package model"):
                self._audit()

    def test_package_metadata_must_match_frozen_selection_even_if_repinned(self):
        self.metadata["user_config"]["matrix_lr"] = .03
        write_json(self.meta_path, self.metadata)
        self.config["files"] = self._pins()
        with self.assertRaisesRegex(ValueError, "package checkpoint metadata differs"):
            self._audit()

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
        meta_sha = r.sha256(self.meta_path)
        for unit, error in ((204, "invalid independently observed estimator"), (252, "declared training FLOPs differ")):
            with self.subTest(unit=unit):
                rate = write_json(self.base / "runtime-estimator.json", {
                    "schema_version": 1, "tool": "runtime", "source_revision": "rev", "status": "ok",
                    "checkpoint": {"stage": "base", "tag": "frozen", "step": 4, "meta_sha256": meta_sha},
                    "model": {"config": self.metadata["model_config"], "official_matmul_parameters": 2, "windows_left_distance": [4]},
                    "runtime": {"length": 4}, "counts": {"train": {"official_estimate_flops": 4 * unit,
                                "reconciled_within_tolerance": True, "unreconciled_flops": 0}},
                    "ledger_semantics": {"stage_flops_per_padded_position": unit},
                })
                self.config["stages"] = [{"checkpoint_id": self.ident, "layout": self.layout,
                                          "metadata_sha256": meta_sha,
                                          "estimator": {"receipt": str(rate), "receipt_sha256": r.sha256(rate)}}]
                with self.assertRaisesRegex(ValueError, error):
                    self._audit()

    def test_sft_charge_uses_actual_rows_and_model_context_rate(self):
        for model_context in (8, 16):
            with self.subTest(model_context=model_context):
                model_config = {"sequence_len": model_context, "n_embd": 4}
                unit = 12 + 48 * model_context
                layout = self.layout  # SFT always uses length-eight rows.
                positions = 2 * 2 * layout["sequence_len"]
                charge = positions * unit
                parent = deepcopy(self.metadata)
                parent["model_config"] = model_config
                parent["compute_ledger"]["stages"][0]["tokens"] = 4 * 2 * model_context
                write_json(self.meta_path, parent)
                stage = {"stage": "sft", "parent": self.ident, "model_tag": "readout", "step": 2, "uid": "b" * 32,
                         "tokens": positions, "flops": charge, "data": {"sft": {"v9": "c" * 64}}, "mixture": "v9:1"}
                terminal = {"step": 2, "model_config": model_config, "max_seq_len": 8, "device_batch_size": 1,
                            "batch_size": 2, "total_batch_size": 16,
                            "compute_ledger": {"stages": [*parent["compute_ledger"]["stages"], stage],
                                               "train_flops": parent["compute_ledger"]["train_flops"] + charge}}
                meta = write_json(self.base / "meta_000002.json", terminal)
                descriptors = [{"checkpoint_id": self.ident, "checkpoint": str(self.model_path),
                                "metadata": str(self.meta_path),
                                "metadata_sha256": r.sha256(self.meta_path)},
                               {"checkpoint_id": "sft:readout:2",
                                "metadata_sha256": r.sha256(meta), "layout": layout}]
                child = descriptors[-1]
                meta_pin = child["metadata_sha256"]
                observed, _ = r._stage_files(self.base, descriptors, terminal, package_metadata_sha256=meta_pin)
                estimator = write_json(self.base / "readout-estimator.json", {
                    "schema_version": 1, "tool": "runtime", "source_revision": "rev", "status": "ok",
                    "checkpoint": {"stage": "sft", "tag": "readout", "step": 2, "meta_sha256": meta_pin},
                    "model": {"config": model_config, "official_matmul_parameters": 2, "windows_left_distance": [-1]},
                    "runtime": {"length": 4}, "counts": {"train": {"official_estimate_flops": 4 * unit,
                                "reconciled_within_tolerance": True, "unreconciled_flops": 0}},
                    "ledger_semantics": {"stage_flops_per_padded_position": unit},
                })
                child["estimator"] = {"receipt": str(estimator), "receipt_sha256": r.sha256(estimator)}
                self.assertEqual(r._compute_proof(self.base, stage, child, "rev", observed[-1], terminal, self.seal),
                                 {"flops": charge, "padded_positions": 32, "flops_per_padded_position": unit})
                if model_context != layout["sequence_len"]:
                    child["layout"] = layout | {"sequence_len": model_context}
                    with self.assertRaisesRegex(ValueError, "stage layout disagrees with charged positions"):
                        r._stage_files(self.base, descriptors, terminal, package_metadata_sha256=meta_pin)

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
        for name in r.TOKENIZER:
            with self.subTest(name=name):
                path = self.tokenizer / name
                path.write_bytes(b"different tokenizer input")
                with self.assertRaisesRegex(ValueError, "package digest mismatch"):
                    self._audit()
                self.config["files"] = self._pins()
                with self.assertRaisesRegex(ValueError, "differs from the training seal"):
                    self._audit()
                path.write_bytes(name.encode())
                self.config["files"] = self._pins()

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
        fresh_model.write_bytes(SYNTHETIC_WEIGHTS)
        reproduced = deepcopy(self.metadata)
        recreated = reproduced["compute_ledger"]["stages"][0]
        recreated.update(uid="b" * 32, finished_at="2026-03-03T10:00:00+00:00", run="fresh")
        write_json(fresh_meta, reproduced)
        runner_log = fresh / "runner.log"
        runner_log.write_text("external fresh-runner log fixture\n", encoding="utf-8")
        stage = {"checkpoint_id": self.ident, "metadata_sha256": r.sha256(self.meta_path), "layout": self.layout}
        self.config["stages"] = [stage]
        fresh_stage = dict(stage, checkpoint=str(fresh_model), metadata=str(fresh_meta), metadata_sha256=r.sha256(fresh_meta))
        self.config["fresh_reproduction"] = {"stages": [fresh_stage], "runner_log": str(runner_log),
            "runner_log_sha256": r.sha256(runner_log), "runner_sha256": self.config["files"]["experiment.sh"],
            "seal_sha256": r.focused_lock_sha256(), "source_revision": "release", "fresh_cache": True}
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

    def _capture_pins(self, directory, stage, revision, run):
        layout = {"seq_len": 8, "microbatch": 1, "world_size": 1, "accumulation": 2}
        capture = write_json(directory / "consumed.json", {
            "schema_version": 1, "basis": "consumed", "stage": "base", "layout": layout, "run_id": run,
            "source_revision": revision, "completed_step": 4, "start_step": 0, "rank": 0,
            "checkpoint_meta_sha256": stage["metadata_sha256"], "inputs_sha256": "f" * 64,
            "batch_digests": {str(i): {"x": "a" * 64, "y": "b" * 64, "mask": None} for i in range(1, 9)},
        })
        telemetry = write_json(directory / "metrics.jsonl", {
            "schema_version": 1, "tool": "telemetry", "scope": "measured", "stage": "base_train",
            "source_revision": revision, "run_id": run, "checkpoint_tag": "frozen", "world_size": 1,
            "launch_id": f"synthetic-{run}", "loop_index": 1, "record_type": "step",
        })
        return {"consumed_receipts": [{"path": str(capture), "sha256": r.sha256(capture)}],
                "telemetry": {"path": str(telemetry), "sha256": r.sha256(telemetry)}}

    def test_fresh_observer_destinations_do_not_change_inputs_but_each_capture_must_bind(self):
        fresh = self.base / "different-destination"
        fresh.mkdir()
        fresh_model = fresh / self.model_path.name
        fresh_model.write_bytes(b"fresh weights")
        fresh_meta = fresh / self.meta_path.name
        old = self.metadata
        newer = deepcopy(old)
        newer["compute_ledger"]["stages"][0]["uid"] = "b" * 32
        for meta, directory, run in ((old, self.base, "original"), (newer, fresh, "fresh")):
            meta["user_config"].update(consumed_receipts=str(directory / "consumed"), diagnostics_run_id=run,
                                       telemetry=str(directory / "metrics.jsonl"), telemetry_start=1, telemetry_steps=1)
        write_json(self.meta_path, old)
        self.config["files"] = self._pins()
        self.freeze["trials"][0]["checkpoint_metadata_sha256"] = r.sha256(self.meta_path)
        self._pin_freeze()
        original_stage = {"checkpoint_id": self.ident, "metadata_sha256": r.sha256(self.meta_path), "layout": self.layout}
        original_stage.update(self._capture_pins(self.base, original_stage, "rev", "original"))
        self.config["stages"] = [original_stage]
        fresh_stage = {"checkpoint_id": self.ident, "checkpoint": str(fresh_model),
                       "metadata": str(fresh_meta), "layout": self.layout}

        def refresh():
            write_json(fresh_meta, newer)
            fresh_stage["metadata_sha256"] = r.sha256(fresh_meta)
            fresh_stage.update(self._capture_pins(fresh, fresh_stage, "release", "fresh"))

        refresh()
        log = fresh / "runner.log"
        log.write_text("independent synthetic runner\n", encoding="utf-8")
        self.config["fresh_reproduction"] = {"stages": [fresh_stage], "runner_log": str(log), "runner_log_sha256": r.sha256(log),
            "runner_sha256": self.config["files"]["experiment.sh"], "seal_sha256": r.focused_lock_sha256(),
            "source_revision": "release", "fresh_cache": True}
        result = self._audit()["reproduced"]
        self.assertTrue(result["semantic_ledger_matches"])
        self.assertIn("observer_evidence", result["stages"][0])
        newer["user_config"]["matrix_lr"] = .01
        refresh()
        with self.assertRaisesRegex(ValueError, "fresh stage training_inputs differs"):
            self._audit()
        newer["user_config"]["matrix_lr"] = .02
        refresh()
        fresh_stage["consumed_receipts"] = original_stage["consumed_receipts"]
        with self.assertRaisesRegex(ValueError, "consumed receipt identity, provenance or checkpoint boundary differs"):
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
        record = write_json(self.base / "runtime.json", {"source_revision": "rev", "checkpoint_id": self.ident, "metadata_sha256": "a" * 64,
            "run_id": "frozen", "scope": "measured", "rows_sha256": evaluation["rows_sha256"],
            "summary_sha256": evaluation["summary_sha256"], "layout": layout, "process_elapsed_seconds": 10,
            "network_off": True, "external_caches_absent": True, "secrets_absent": True,
            "environment_log": str(log), "environment_log_sha256": r.sha256(log)})
        result = r._check_runtime(self.base, {"receipt": str(record), "receipt_sha256": r.sha256(record)},
                                  evaluation, "rev", self.ident, "a" * 64, "frozen")
        self.assertTrue(result["offline"])
        self.assertIsNone(result["a100_qualification"])
        self.assertEqual(result["process_elapsed_seconds"], 10)
        for ident, metadata in (("base:wrong:4", "a" * 64), (self.ident, "b" * 64)):
            with self.subTest(ident=ident, metadata=metadata), \
                    self.assertRaisesRegex(ValueError, "runtime receipt does not match"):
                r._check_runtime(self.base, {"receipt": str(record), "receipt_sha256": r.sha256(record)},
                                 evaluation, "rev", ident, metadata, "frozen")

    def _full_evaluation_fixture(self):
        from scripts.diagnostics.decision import (
            COURSE_REVISION,
            EVALUATOR_COURSE_PATHS,
            OFFICIAL_CONFIG,
            SUBSETS,
            check_course_files,
        )
        from scripts.diagnostics.diagnosis import fixed_source_sha256

        sources = fixed_source_sha256()

        suite = self.base / "local-full-suite"
        suite.mkdir()
        for family in ("math", "code"):
            (suite / f"{family}_val.jsonl").write_text("{}\n", encoding="utf-8")
        membership = {s: [s] for s in SUBSETS}
        panel = {"panel_sha256": self.panel, "membership": membership,
                 "file_sha256": {path.name: r.sha256(path) for path in suite.iterdir()}}

        def evaluation(label, model, device, correct, cd, *, layout=None):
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
            entry = {"summary": str(summary_path),
                     "summary_sha256": r.sha256(summary_path), "rows": str(rows_path), "rows_sha256": r.sha256(rows_path),
                     "suite_dir": str(suite), "layout": layout or {"batch_size": 256, "world_size": 1, "device": device,
                                                                  "backend": "math", "dtype": "float32"}}
            snapshot = decision._snapshot({"checkpoint": self.model_path, "metadata": self.meta_path,
                                           "tokenizer": self.tokenizer / "tokenizer.pkl",
                                           "token_bytes": self.tokenizer / "token_bytes.pt"})
            metadata_sha = snapshot["metadata"]["sha256"]
            launch = write_json(self.base / f"{label}-launch.json", {
                "tool": "official-eval", "schema_version": 1, "status": "ok", "panel_sha256": self.panel,
                "source_revision": "release" if label.startswith("packaged") else "rev",
                "fixed_source_sha256": sources, "suite_file_sha256": panel["file_sha256"],
                "course_revision": COURSE_REVISION, "protected_course_sha256": check_course_files(EVALUATOR_COURSE_PATHS),
                "editable_model_sha256": sources["nanochat/gpt.py"], "panel": "full", "freeze_sha256": self.config["freeze"]["receipt_sha256"],
                "isolation": {"scope": "operator_attested_external_isolation", "network_disabled": True,
                              "isolated_from_host_and_secrets": True, "verified_by_tool": False},
                "checkpoint_id": self.ident, "metadata_sha256": metadata_sha, "before": snapshot, "after": snapshot,
                "resolved_model": model, "stdout": str(stdout), "stdout_sha256": r.sha256(stdout), "process_elapsed_seconds": 20,
                **{key: entry[key] for key in ("summary_sha256", "rows_sha256", "layout")},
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

    def _a100_evaluation(self, seconds, **layout_overrides):
        panel, _, evaluation = self._full_evaluation_fixture()
        layout = {"batch_size": 256, "world_size": 1, "device": "NVIDIA A100-SXM4-80GB", "device_type": "cuda",
                  "dtype": "torch.bfloat16", "backend": "PyTorch SDPA", "torch_version": "2.9"} | layout_overrides
        package_eval = evaluation("packaged", str(self.policy), layout["device"], True, 15, layout=layout)
        launch = package_eval["launch"]
        launch_path = Path(launch["receipt"])
        write_json(launch_path, dict(decision.read_object(launch_path), process_elapsed_seconds=seconds))
        launch["receipt_sha256"] = r.sha256(launch_path)
        self.config["package_evaluation"] = package_eval
        environment = self.base / "environment.log"
        environment.write_text("offline A100 runtime fixture\n", encoding="utf-8")
        runtime = write_json(self.base / "runtime.json", {
            "scope": "measured", "source_revision": "release", "run_id": "frozen",
            "checkpoint_id": self.ident, "metadata_sha256": r.sha256(self.meta_path),
            "network_off": True, "external_caches_absent": True, "secrets_absent": True,
            "device_memory_bytes": 80 << 30, "peak_reserved_bytes": 10 << 30,
            "environment_log": str(environment), "environment_log_sha256": r.sha256(environment),
            **{key: package_eval[key] for key in ("rows_sha256", "summary_sha256", "layout")},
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

    def test_successful_off_layout_a100_score_and_timing_are_not_qualification(self):
        panel, package_eval, _ = self._a100_evaluation(78, backend="FA3")
        with patch.object(r, "build_partitions", return_value=({"panels": {
                "full": panel, "development": {"panel_sha256": self.development_panel}}}, {})):
            result = self._command()
        self.assertEqual(result["package_evaluation"]["macro"], 1)
        self.assertEqual(result["runtime"]["layout"], package_eval["layout"])
        self.assertEqual(result["runtime"]["process_elapsed_seconds"], 78)
        self.assertEqual(result["runtime"]["peak_reserved_bytes"], 10 << 30)
        self.assertIsNone(result["runtime"]["a100_qualification"])
        self.assertIn("a100_public_workload_qualification", result["missing_evidence"])

    def test_grade_layout_rejects_mig_wrong_geometry_dtype_and_non_cuda(self):
        _, package_eval, _ = self._a100_evaluation(78)
        layout = package_eval["layout"]
        self.assertTrue(r._a100_grader_layout(layout))
        for change in ({"world_size": 2}, {"batch_size": 255}, {"device_type": "cpu"}, {"dtype": "torch.float32"},
                       {"device": "NVIDIA A100-SXM4-80GB MIG 7g.80gb"}, {"device": "NVIDIA A100-SXM4-40GB"}):
            with self.subTest(change=change):
                self.assertFalse(r._a100_grader_layout(layout | change))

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

    def test_fresh_reproduction_authorizes_without_reading_weights_and_rejects_mismatches(self):
        from scripts.diagnostics import decision as d

        panel, suite, fixture_eval = self._full_evaluation_fixture()
        selected = fixture_eval("selected", self.ident, "CPU", True, 0)
        self.config["selected_evaluation"] = selected
        self.config["stages"] = [{"checkpoint_id": self.ident, "metadata_sha256": r.sha256(self.meta_path), "layout": self.layout}]
        panels = {"panels": {"full": panel, "development": {"panel_sha256": self.development_panel}}}
        authorizations = {}
        labels = ("same-weights", "different-weights", "wrong-lineage", "wrong-path", "wrong-metadata", "fallback", "false-fallback")
        for label in labels:
            with self.subTest(label=label):
                if label in ("fallback", "false-fallback"):
                    winner = dict(self.freeze["trials"][0], checkpoint_id="base:original:4",
                                  checkpoint_metadata_sha256="2" * 64)
                    if label == "fallback":
                        self.freeze.update(selected_checkpoint=winner["checkpoint_id"], compliance_fallback_checkpoint=self.ident)
                        self.freeze["trials"].insert(0, winner)
                        self.freeze["eligible_order"].insert(0, winner["checkpoint_id"])
                        self._pin_freeze()
                        selected = fixture_eval("selected-fallback", self.ident, "CPU", True, 0)
                        self.config["selected_evaluation"] = selected
                    winner_files = dict(self.config["files"], **{"policy/meta_000004.json": winner["checkpoint_metadata_sha256"]})
                    expected, slot = self._a100_observation(winner, winner_files)
                    observation = r._a100_failure(self.base, expected, slot)
                    failure = write_json(self.base / f"{label}-failure.json", {
                        "schema_version": 1, "tool": "release-audit", "status": "failed",
                        "scope": r._A100_FAILURE_SCOPE, "release_manifest_sha256": "3" * 64,
                        "files": winner_files, "a100_failure": observation,
                        "strict_cap_verified": True, "stage_ids": [winner["checkpoint_id"]],
                        "independent_compute_by_checkpoint": {winner["checkpoint_id"]: {"flops": winner["lineage_flops"]}},
                        **{k: v for k, v in expected.items() if k != "layout"},
                        "metadata_sha256": winner["checkpoint_metadata_sha256"] if label == "fallback" else "4" * 64,
                    })
                    self.config["compliance_failure"] = {"receipt": str(failure), "receipt_sha256": r.sha256(failure)}
                directory = self.base / label
                directory.mkdir()
                model = directory / self.model_path.name
                model.write_bytes(SYNTHETIC_WEIGHTS if label == "same-weights" else label.encode())
                fresh_metadata = deepcopy(self.metadata)
                row = fresh_metadata["compute_ledger"]["stages"][0]
                row.update(uid="b" * 32, finished_at="2026-03-03T10:00:00+00:00")
                if label == "wrong-lineage":
                    row["tokens"] += 4
                metadata = write_json(directory / self.meta_path.name, fresh_metadata)
                log = directory / "runner.log"
                log.write_text("independent fresh runner fixture\n", encoding="utf-8")
                fresh = {"source_revision": "release", "fresh_cache": True, "runner_sha256": self.config["files"]["experiment.sh"],
                         "runner_log": str(log), "runner_log_sha256": r.sha256(log), "seal_sha256": r.focused_lock_sha256(),
                         "stages": [{"checkpoint_id": self.ident, "checkpoint": str(model),
                                     "metadata": str(metadata), "metadata_sha256": r.sha256(metadata), "layout": self.layout}]}
                if label == "wrong-path":
                    fresh["stages"][0]["checkpoint"] = str(self.model_path)
                if label == "wrong-metadata":
                    fresh["stages"][0]["metadata_sha256"] = "0" * 64
                self.config["fresh_reproduction"] = fresh
                write_json(self.manifest, self.config)
                arguments = SimpleNamespace(
                    execute=True, isolated_offline=True, world_size=1, model=self.ident, submission=None, checkpoint_id=None,
                    suite=suite, released=suite, panel="full", freeze=self.freeze_path,
                    freeze_sha256=self.config["freeze"]["receipt_sha256"],
                    reproduction_package=self.root, reproduction_manifest=self.manifest,
                    reproduction_manifest_sha256=r.sha256(self.manifest), reproduction_seal=self.seal_path,
                    run_id=label, device_type="cpu", output=None, summary=directory / "full.json",
                    rows=directory / "full.jsonl", stdout=directory / "full.log",
                )
                files = {"checkpoint": model, "metadata": metadata, "tokenizer": self.tokenizer / "tokenizer.pkl",
                         "token_bytes": self.tokenizer / "token_bytes.pt"}

                def evaluator(command, stdout, stderr, check, cwd, arguments=arguments, selected=selected):
                    arguments.summary.write_bytes(Path(selected["summary"]).read_bytes())
                    arguments.rows.write_bytes(Path(selected["rows"]).read_bytes())
                    stdout.write("Evaluation time: 0s\n")
                    return SimpleNamespace(returncode=0)

                with (patch.object(d, "build_partitions", return_value=(panels, {})),
                      patch.object(r, "build_partitions", return_value=(panels, {})),
                      patch("scripts.diagnostics.runtime.source_revision", return_value="release"),
                      patch.object(d, "_official_target", return_value=(self.ident, files)),
                      patch.object(d, "_official_layout", return_value=selected["layout"]),
                      reject_payload_reads(self.model_path, model),
                      patch.object(d.subprocess, "run", side_effect=evaluator) as launch):
                    if label == "wrong-lineage":
                        with self.assertRaisesRegex(ValueError, "fresh stage ledger differs"):
                            d._capture_eval(arguments)
                        launch.assert_not_called()
                        continue
                    if label in ("wrong-path", "wrong-metadata"):
                        with self.assertRaisesRegex(ValueError, "resolved evaluation files differ"):
                            d._capture_eval(arguments)
                        launch.assert_not_called()
                        continue
                    if label == "false-fallback":
                        with self.assertRaisesRegex(ValueError, "fallback lacks a bound, failed winner A100 receipt"):
                            d._capture_eval(arguments)
                        launch.assert_not_called()
                        continue
                    result = d._capture_eval(arguments)
                    launch.assert_called_once()
                    r._verify_tagged_runner.assert_called_with("release", self.config["files"]["experiment.sh"])
                    self.assertEqual(result["metadata_sha256"], r.sha256(metadata))
                    proof = result["reproduction_authorization_sha256"]
                    self.assertTrue(r.digest(proof))
                    authorizations[label] = proof
                    receipt = write_json(directory / "launch.json", result)
                    fresh["evaluation"] = {**{k: result[k] for k in ("summary", "summary_sha256",
                                           "rows", "rows_sha256", "layout")}, "suite_dir": str(suite),
                                           "launch": {"receipt": str(receipt), "receipt_sha256": r.sha256(receipt)}}
                    self.assertTrue(self._audit()["reproduced"]["official_parity_checked"])
                    with self.assertRaisesRegex(ValueError, "reproduction-only scores cannot enter paired"):
                        d._arm(directory, dict(fresh["evaluation"], checkpoint=str(model), checkpoint_id=self.ident,
                                             metadata_sha256=r.sha256(metadata), run_id=label), panel, "release")
        self.assertEqual(authorizations["same-weights"], authorizations["different-weights"])
        self.assertNotEqual(authorizations["fallback"], authorizations["same-weights"])

    def test_tagged_runner_compares_original_git_blob_not_working_copy(self):
        original = b"#!/bin/bash\nexit 0\n"
        revision = "a" * 40
        pin = hashlib.sha256(original).hexdigest()
        with patch.object(r.subprocess, "check_output", return_value=original) as read_git:
            self.verify_runner(revision, pin)
            self.assertEqual(read_git.call_args.args[0], ["git", "show", f"{revision}:runs/experiment.sh"])
            with self.assertRaisesRegex(ValueError, "packaged runner differs"):
                self.verify_runner(revision, "b" * 64)

    def test_only_release_runner_and_declared_non_inputs_may_change_after_development(self):
        repo = self.base / "repo"
        repo.mkdir()

        def git(*args):
            return subprocess.check_output(["git", "-c", "user.name=Test", "-c", "user.email=test@example.org",
                                            "-c", "commit.gpgsign=false", *args], cwd=repo).strip()

        git("init", "-q")
        model = repo / "model.py"
        model.write_text("original model inputs\n", encoding="utf-8")
        git("add", model.name)
        git("commit", "-qm", "development")
        development = git("rev-parse", "HEAD").decode()
        runner = repo / r.RUNNER_PATH
        runner.parent.mkdir()
        runner.write_text("#!/bin/bash\n", encoding="utf-8")
        git("add", r.RUNNER_PATH)
        git("commit", "-qm", "archive release runner")
        release = git("rev-parse", "HEAD").decode()
        self.verify_source(development, release, root=repo)
        self.verify_runner(release, r.sha256(runner), root=repo)
        with self.assertRaisesRegex(ValueError, "must descend"):
            self.verify_source(release, development, root=repo)
        model.write_text("changed model inputs\n", encoding="utf-8")
        git("add", model.name)
        git("commit", "-qm", "change executable training inputs")
        with self.assertRaisesRegex(ValueError, "changes executable or undeclared inputs"):
            self.verify_source(development, git("rev-parse", "HEAD").decode(), root=repo)

    def _audit_stage(self, tag, step, charge, parent=None, *, mixture="v9", model_context=None, model_treatment=None, **flags):
        folder = self.base / tag
        folder.mkdir()
        kind = "sft" if parent else "base"
        ident = f"{kind}:{tag}:{step}"
        model = folder / f"model_{step:06d}.pt"
        model.write_bytes(tag.encode())
        ledger = [] if parent is None else decision.read_object(Path(parent["metadata"]))["compute_ledger"]["stages"]
        stage = {"stage": "sft" if parent else "base_train", "model_tag": tag, "step": step,
                 "uid": hashlib.md5(tag.encode(), usedforsecurity=False).hexdigest(), "tokens": step * 16, "flops": charge,
                 "mixture": {mixture if parent else "fineweb": 1},
                 "data": {"sft" if parent else "pretrain": {"fixture": "a" * 64}}}
        if parent:
            stage["parent"] = parent["checkpoint_id"]
        model_config = self.metadata["model_config"]
        if model_context is not None:
            model_config = model_config | {"sequence_len": model_context}
        if model_treatment:
            model_config = model_config | model_treatment
        metadata = write_json(folder / f"meta_{step:06d}.json", {
            "step": step, "model_config": model_config,
            "user_config": {"num_iterations": step, **({"mixture": mixture} if parent else {}), **flags},
            "compute_ledger": {"stages": [*ledger, stage], "train_flops": sum(row["flops"] for row in ledger) + charge},
        })
        return {"checkpoint_id": ident, "checkpoint": str(model),
                "metadata": str(metadata), "metadata_sha256": r.sha256(metadata)}

    def _audit_origin(self, archives, reference=None, cap=None, action=None, model_treatment=None):
        trail = []
        for pin in archives:
            metadata = decision.read_object(Path(pin["metadata"]))
            trail.append((pin, metadata["compute_ledger"], metadata["user_config"]))
        terminal, ledger, _ = trail[-1]
        action = action or ("sft" if len(trail) > 1 else "train")
        name = terminal["checkpoint_id"].split(":")[1]
        protocol = {key: self.seal[key] for key in ("tokenizer_sha256", "token_bytes_sha256")}
        binding = {"schema_version": 1, "action": action, "run_id": name, "source_revision": "rev", "lock_sha256": r.focused_lock_sha256(),
                   "seed": 42, "model_config": metadata["model_config"], "reference_checkpoint_id": reference, "selection_bound": True}
        binding.update(candidate="C0", layout={"device": "cpu", "dtype": "float32", "backend": "PyTorch SDPA", "world_size": 1})
        if model_treatment is not None:
            binding["model_treatment"] = model_treatment
        hashes = {"manifest_sha256": "a" * 64, "approval_sha256": "b" * 64}
        plan = {**binding, **protocol, "scope": "resolved_plan_not_execution_evidence", "effective_pt_cap_flops": cap, "stages": []}
        if action == "sft":
            plan["parent"] = trail[0][0] | {"lineage_flops": trail[0][1]["train_flops"]}
        endpoints = trail if action == "train" else trail[-1:]
        for pin, stage_ledger, flags in endpoints:
            row = stage_ledger["stages"][-1]
            plan["stages"].append({"checkpoint_id": pin["checkpoint_id"], "positions": row["tokens"], "flops": row["flops"],
                                   "data": row["data"], "parent": row.get("parent"), "user_config": flags, "accumulation": 2})
        attempt = write_json(self.base / f"{name}-attempt.json", {**hashes, "scope": "attempt_not_completion_evidence", "plan": plan})
        result = write_json(self.base / f"{name}-result.json", {
            **binding, **hashes, "scope": "completed_explicit_experiment_launch",
            "runtime_layout": {"device_type": "cpu", "dtype": "torch.float32", "backend": "PyTorch SDPA", "world_size": 1},
            "checkpoints": [pin | {"lineage_flops": stage_ledger["train_flops"]} for pin, stage_ledger, _ in endpoints],
        })
        record = {"checkpoint_id": terminal["checkpoint_id"],
                  "checkpoint_metadata_sha256": terminal["metadata_sha256"], "lineage_flops": ledger["train_flops"],
                  "source_and_tokenizer": protocol, "eligible": True}
        origin = {"receipt": str(result), "receipt_sha256": r.sha256(result), "attempt": str(attempt),
                  "attempt_sha256": r.sha256(attempt), "stages": archives}
        return record, origin

    def _reference(self, chosen, control):
        winner, origin = chosen
        ref, ref_origin = control
        winner.update(reference_checkpoint_id=ref["checkpoint_id"], reference_metadata_sha256=ref["checkpoint_metadata_sha256"])
        return r._audit_reference(self.base, winner, ref, {winner["checkpoint_id"]: origin,
                                  ref["checkpoint_id"]: ref_origin}, "rev", {})

    def test_reference_authenticates_equal_planned_cap_not_equal_pt_steps_or_realized_flops(self):
        candidate = self._audit_stage("candidate", 4, 1000)
        control = self._audit_stage("control", 5, 1050)
        reference = self._audit_origin([control], cap=1100)
        chosen = self._audit_origin([candidate], reference=control["checkpoint_id"], cap=1100)
        proof = self._reference(chosen, reference)
        self.assertEqual(proof["basis"], "same_planned_rung")
        self.assertEqual(proof["endpoints"]["reference"]["stages"][-1]["metadata_sha256"], control["metadata_sha256"])
        mismatched = self._audit_origin([control], cap=1110)
        self.assertEqual(self._reference(chosen, mismatched), {"invalid_reason": "different_planned_rung"})
        winner, origin = chosen
        ref, ref_origin = mismatched
        winner["reference_checkpoint_id"] = ref["checkpoint_id"]
        for row in (winner, ref):
            row.update(checkpoint_layout=None, receipt_sha256={}, missing_evidence=[], exclusions=[])
        round_manifest = write_json(self.base / "round.json", {
            "schema_version": 1, "source_revision": "rev", "panel_sha256": self.development_panel,
            "trials": [{"origin": origin}, {"origin": ref_origin}],
        })
        panels = {"panels": {"development": {"panel_sha256": self.development_panel},
                             "full": {"panel_sha256": self.panel}, "audit": {"panel_sha256": "a" * 64}}}
        with (patch.object(decision, "build_partitions", return_value=(panels, {})),
              patch.object(decision, "_trial", side_effect=[(winner, 1), (ref, 0)]),
              patch.object(decision, "_next_experiment", return_value={})):
            freeze = decision._after_round(SimpleNamespace(round=round_manifest, released=self.base, run_id="freeze"))
        self.assertEqual(freeze["selected_checkpoint"], winner["checkpoint_id"])
        self.assertEqual(freeze["eligible_order"], [winner["checkpoint_id"], ref["checkpoint_id"]])
        self.assertIsNone(freeze["audit_reference"])
        self.assertEqual(freeze["audit_reference_status"], "invalid")
        self.assertEqual(freeze["audit_reference_invalid_reason"], "different_planned_rung")
        Path(ref_origin["attempt"]).write_text("unusable optional attempt\n", encoding="utf-8")
        with (patch.object(decision, "build_partitions", return_value=(panels, {})),
              patch.object(decision, "_trial", side_effect=[(winner, 1), (ref, 0)]),
              patch.object(decision, "_next_experiment", return_value={})):
            without_archive = decision._after_round(SimpleNamespace(round=round_manifest, released=self.base, run_id="freeze"))
        self.assertEqual(without_archive["selected_checkpoint"], freeze["selected_checkpoint"])
        self.assertEqual(without_archive["eligible_order"], freeze["eligible_order"])
        self.assertEqual(without_archive["audit_reference_invalid_reason"], "audit_archives_unusable")
        Path(origin["receipt"]).write_text("tampered required result\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "receipt digest mismatch"):
            decision._trial_origin(self.base, {"origin": origin}, {}, "base", "rev", {})
        mismatched[0]["eligible"] = False
        self.assertIsNone(self._reference(chosen, mismatched))

    def test_treatment_only_audit_pair_requires_declaration_and_preserves_development_ranking(self):
        stock = {"rope_base": 100000.0, "qk_norm": True, "qk_scale": 1.2, "attn_output_init_std": 0.0,
                 "mlp_output_init_std": 0.0, "logit_softcap": 15.0}
        treatment = {"logit_softcap": None}
        control = self._audit_stage("treatment-control", 4, 1000, model_treatment=stock, matrix_lr=0.02)
        clean = self._audit_stage("treatment-clean", 4, 1000, model_treatment=stock | treatment, matrix_lr=0.02)
        confounded = self._audit_stage("treatment-confounded", 4, 1000, model_treatment=stock | treatment, matrix_lr=0.01)
        reference = self._audit_origin([control], cap=1100)
        undeclared = self._audit_origin([clean], reference=control["checkpoint_id"], cap=1100)
        self.assertEqual(self._reference(undeclared, reference), {"invalid_reason": "different_matched_controls"})
        ref, ref_origin = reference
        for endpoint, authenticated in ((clean, True), (confounded, False)):
            with self.subTest(endpoint=endpoint["checkpoint_id"]):
                winner, origin = self._audit_origin([endpoint], reference=control["checkpoint_id"], cap=1100,
                                                   model_treatment=treatment)
                winner.update(reference_checkpoint_id=ref["checkpoint_id"],
                              reference_metadata_sha256=ref["checkpoint_metadata_sha256"])
                for row in (winner, ref):
                    row.update(checkpoint_layout=None, receipt_sha256={}, missing_evidence=[], exclusions=[])
                round_manifest = write_json(self.base / "round.json", {
                    "schema_version": 1, "source_revision": "rev", "panel_sha256": self.development_panel,
                    "trials": [{"origin": origin}, {"origin": ref_origin}],
                })
                panels = {"panels": {"development": {"panel_sha256": self.development_panel},
                                     "full": {"panel_sha256": self.panel}, "audit": {"panel_sha256": "a" * 64}}}
                with (patch.object(decision, "build_partitions", return_value=(panels, {})),
                      patch.object(decision, "_trial", side_effect=[(winner, 1), (ref, 0)]),
                      patch.object(decision, "_next_experiment", return_value={})):
                    freeze = decision._after_round(SimpleNamespace(round=round_manifest, released=self.base, run_id="freeze"))
                self.assertEqual(freeze["eligible_order"], [winner["checkpoint_id"], ref["checkpoint_id"]])
                self.assertEqual(freeze["selected_checkpoint"], winner["checkpoint_id"])
                if authenticated:
                    self.assertEqual(freeze["audit_reference_status"], "authenticated_pair")
                    self.assertEqual(freeze["audit_reference"], ref["checkpoint_id"])
                else:
                    self.assertEqual(freeze["audit_reference_invalid_reason"], "different_matched_controls")
                    self.assertIsNone(freeze["audit_reference"])

    def test_reference_requires_exact_archived_parent_of_sft_siblings(self):
        base = self._audit_stage("base", 4, 1000)
        other_base = self._audit_stage("wrong-parent", 4, 1000)
        candidate = self._audit_stage("extra-sft", 2, 200, base)
        control = self._audit_stage("baseline-sft", 2, 200, base, mixture="coverage")
        wrong = self._audit_stage("wrong-sft", 2, 200, other_base)
        winner = self._audit_origin([base, candidate], reference=control["checkpoint_id"])
        reference = self._audit_origin([base, control])
        with reject_payload_reads(*(Path(stage["checkpoint"]) for stage in (base, candidate, control))):
            self.assertEqual(self._reference(winner, reference)["basis"], "same_parent")
        control_parent = deepcopy(base)
        parent_payload = decision.read_object(Path(base["metadata"]))
        folder = self.base / "relocated-parent"
        folder.mkdir()
        model = folder / Path(base["checkpoint"]).name
        model.write_bytes(b"relocated checkpoint fixture")
        parent_meta = write_json(folder / Path(base["metadata"]).name, parent_payload)
        control_parent.update(checkpoint=str(model), metadata=str(parent_meta))
        self.assertEqual(self._reference(winner, self._audit_origin([control_parent, control]))["basis"], "same_parent")
        parent_payload["user_config"]["matrix_lr"] = .04
        write_json(parent_meta, parent_payload)
        control_parent["metadata_sha256"] = r.sha256(parent_meta)
        self.assertEqual(self._reference(winner, self._audit_origin([control_parent, control])),
                         {"invalid_reason": "different_parent"})
        winner = self._audit_origin([base, candidate], reference=wrong["checkpoint_id"])
        self.assertEqual(self._reference(winner, self._audit_origin([other_base, wrong])), {"invalid_reason": "different_parent"})
        candidate_path = Path(candidate["checkpoint"])
        candidate_path.unlink()
        self.assertEqual(self._reference(winner, self._audit_origin([other_base, wrong])),
                         {"invalid_reason": "audit_archives_unusable"})

    def test_equal_rung_does_not_authenticate_a_different_sft_roster(self):
        pa = self._audit_stage("base-a", 4, 1000)
        pb = self._audit_stage("base-b", 5, 1050)
        a = self._audit_stage("v9", 2, 200, pa)
        b = self._audit_stage("coverage", 2, 200, pb, mixture="coverage")
        chosen = self._audit_origin([pa, a], reference=b["checkpoint_id"], cap=1100, action="train")
        self.assertEqual(self._reference(chosen, self._audit_origin([pb, b], cap=1100, action="train")),
                         {"invalid_reason": "different_matched_controls"})

    def test_fixed_sft_rows_do_not_authorize_an_audit_pair_across_model_contexts(self):
        short_pt = self._audit_stage("short-context-pt", 4, 1000, model_context=8)
        long_pt = self._audit_stage("long-context-pt", 5, 1050, model_context=16)
        short_sft = self._audit_stage("short-context-sft", 2, 200, short_pt, model_context=8, max_seq_len=8)
        long_sft = self._audit_stage("long-context-sft", 2, 300, long_pt, model_context=16, max_seq_len=8)
        chosen = self._audit_origin([long_pt, long_sft], reference=short_sft["checkpoint_id"], cap=1100, action="train")
        control = self._audit_origin([short_pt, short_sft], cap=1100, action="train")
        self.assertEqual(self._reference(chosen, control), {"invalid_reason": "different_matched_controls"})

    def test_audit_preflight_rejects_tokenizer_scorer_layout_and_no_pair_before_launch(self):
        from scripts.diagnostics.diagnosis import fixed_source_sha256

        audit_panel, suite, _ = self._full_evaluation_fixture()
        panels = {"panels": {"audit": audit_panel, "development": {"panel_sha256": self.development_panel}}}
        files = {"checkpoint": self.model_path, "metadata": self.meta_path, "tokenizer": self.tokenizer / "tokenizer.pkl",
                 "token_bytes": self.tokenizer / "token_bytes.pt"}
        layout = {"batch_size": 256, "world_size": 1, "device": "cpu:x", "backend": "PyTorch SDPA", "dtype": "torch.float32"}
        trial = self.freeze["trials"][0]
        protocol = r._scorer_protocol(decision._snapshot(files), fixed_source_sha256())
        reference = "base:reference:4"
        trial.update(checkpoint_layout=layout, source_and_tokenizer=protocol, origin_receipt_sha256="1" * 64,
                     reference_checkpoint_id=reference, reference_metadata_sha256="4" * 64)
        control = dict(trial, checkpoint_id=reference, checkpoint_metadata_sha256="4" * 64,
                       origin_receipt_sha256="2" * 64)
        self.freeze["trials"].append(control)
        self.freeze["eligible_order"].append(reference)
        endpoints = {role: {"receipt_sha256": row["origin_receipt_sha256"], "attempt_sha256": "5" * 64,
                            "stages": [{"checkpoint_id": row["checkpoint_id"],
                                        "metadata_sha256": row["checkpoint_metadata_sha256"]}]}
                     for role, row in (("candidate", trial), ("reference", control))}
        self.freeze.update(audit_reference=reference, audit_reference_status="authenticated_pair",
                           audit_reference_evidence={"checkpoint_id": reference, "basis": "same_planned_rung", "endpoints": endpoints})
        args = SimpleNamespace(execute=True, isolated_offline=True, world_size=1, model=self.ident, submission=None,
                               checkpoint_id=None, suite=suite, released=suite, panel="audit", freeze=self.freeze_path,
                               run_id="audit", device_type="cpu", output=None,
                               summary=self.base / "audit-summary", rows=self.base / "audit-rows", stdout=self.base / "audit.log")
        with (patch.object(decision, "build_partitions", return_value=(panels, {})),
              patch("scripts.diagnostics.runtime.source_revision", return_value="rev"),
              patch.object(decision, "_official_target", return_value=(self.ident, files)),
              patch.object(decision, "_official_layout", return_value=layout),
              patch.object(decision.subprocess, "run", return_value=SimpleNamespace(returncode=99)) as launch):
            def capture():
                self._pin_freeze()
                args.freeze_sha256 = r.sha256(self.freeze_path)
                decision._capture_eval(args)

            for field in ("tokenizer_sha256", "token_bytes_sha256", "scorer_sources_sha256"):
                trial["source_and_tokenizer"] = protocol | {field: "f" * 64}
                with self.assertRaisesRegex(ValueError, "scorer or tokenizer differs"):
                    capture()
            trial["source_and_tokenizer"] = protocol
            trial["checkpoint_layout"] = dict(layout, world_size=2)
            with self.assertRaisesRegex(ValueError, "checkpoint or layout is not"):
                capture()
            trial["checkpoint_layout"] = layout
            edge = self.freeze.pop("audit_reference_evidence")
            with self.assertRaisesRegex(ValueError, "no authenticated pair"):
                capture()
            self.freeze["audit_reference_evidence"] = edge
            endpoints["reference"]["stages"][0]["metadata_sha256"] = "f" * 64
            with self.assertRaisesRegex(ValueError, "frozen audit archive differs"):
                capture()
            endpoints["reference"]["stages"][0]["metadata_sha256"] = control["checkpoint_metadata_sha256"]
            launch.assert_not_called()
            with self.assertRaisesRegex(ValueError, "official evaluator exited 99"):
                capture()
            launch.assert_called_once()

    def test_post_freeze_d07_receipts_are_not_a_development_ranking_input(self):
        request = {"checkpoint_id": self.ident, "metadata_sha256": r.sha256(self.meta_path), "run_id": "ranking",
                   "evidence": {"release-audit": {"status": "failed", "scope": r._A100_FAILURE_SCOPE}}}
        with self.assertRaisesRegex(ValueError, "unknown diagnostic evidence slot"):
            decision._trial(self.base, request, "rev", {}, {})
        round_manifest = write_json(self.base / "round.json", {
            "schema_version": 1, "source_revision": "rev", "panel_sha256": self.development_panel,
            "trials": [request], "runner_smoke": {"status": "failed"},
        })
        with (patch.object(decision, "build_partitions", return_value=({"panels": {
                  "development": {"panel_sha256": self.development_panel}, "full": {"panel_sha256": self.panel}}}, {})),
              self.assertRaisesRegex(ValueError, "not a development ranking input")):
            decision._after_round(SimpleNamespace(round=round_manifest, released=self.base, run_id="ranking"))

    def test_next_eligible_is_the_only_freezable_named_fallback(self):
        ids = ["base:winner:4", "base:runner-up:4", "base:third:4"]
        rows = [{"checkpoint_id": ident, "eligible": True, "lineage_flops": 1000, "reference_checkpoint_id": None,
                 "checkpoint_layout": None, "receipt_sha256": {}, "missing_evidence": [], "exclusions": []} for ident in ids]
        panels = {"panels": {"development": {"panel_sha256": self.development_panel},
                             "full": {"panel_sha256": self.panel}, "audit": {"panel_sha256": "a" * 64}}}
        for fallback, expected in ((ids[2], None), (ids[1], ids[1])):
            with self.subTest(fallback=fallback):
                request = write_json(self.base / "round.json", {
                    "schema_version": 1, "source_revision": "rev", "panel_sha256": self.development_panel,
                    "trials": [{} for _ in rows], "compliance_fallback_checkpoint": fallback,
                })
                with (patch.object(decision, "build_partitions", return_value=(panels, {})),
                      patch.object(decision, "_trial", side_effect=list(zip(rows, (.9, .7, .6), strict=True))),
                      patch.object(decision, "_next_experiment", return_value={})):
                    freeze = decision._after_round(SimpleNamespace(round=request, released=self.base, run_id="freeze"))
                self.assertEqual(freeze["eligible_order"], ids)
                self.assertEqual(freeze["selected_checkpoint"], ids[0])
                self.assertEqual(freeze["compliance_fallback_checkpoint"], expected)

    def test_closed_form_rollout_matches_independent_exact_loop(self):
        from nanochat.compute import generation_flops

        windows, width, matmuls = [-1, 0, 1, 7, 64, 1024], 16, 213
        model = {"config": {"n_embd": width, "sequence_len": 1024}, "official_matmul_parameters": matmuls,
                 "windows_left_distance": windows}
        def active_keys(context):
            return context + sum(min(w, context) for w in (1, 2, 8, 65, 1024))
        baseline = SimpleNamespace(
            estimate_prefill_flops=lambda n: 2 * matmuls * n
                         + 4 * width * sum(active_keys(t) for t in range(1, n + 1)),
            estimate_decode_flops=lambda n: 2 * matmuls + 4 * width * active_keys(n),
        )
        for prompt in (1, 6, 7, 64, 1000):
            for steps in (0, 1, 7, 64, 256):
                with self.subTest(prompt=prompt, steps=steps):
                    expected = generation_flops(baseline, prompt, 16, steps)
                    self.assertEqual(r._generation_flops(model, {"prompt_tokens": prompt,
                                     "samples": 16, "decode_steps": steps}), expected)
