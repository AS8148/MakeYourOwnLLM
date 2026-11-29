import json
import tempfile
import unittest
from pathlib import Path

from scripts.diagnostics import decision


REVISION = "a" * 40
PT_ID = "base:pt:3"
SFT_ID = "sft:v9:2"


class AncestorTelemetryTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        parent = {"stage": "base_train", "model_tag": "pt", "step": 3, "flops": 100}
        ledger = {"stages": [parent, {"stage": "sft", "model_tag": "v9", "step": 2, "flops": 25}],
                  "train_flops": 125}
        model = self.root / "model_000003.pt"
        model.write_bytes(b"synthetic checkpoint")
        meta = self.write("meta_000003.json", {"user_config": {"diagnostics_run_id": "pt-run"},
                                              "compute_ledger": {"stages": [parent], "train_flops": 100}})
        self.parent = {"checkpoint_id": PT_ID, "checkpoint": model.name, "metadata": meta.name,
                       "checkpoint_sha256": decision.sha256(model), "metadata_sha256": decision.sha256(meta)}
        self.trial = {"checkpoint_id": SFT_ID, "checkpoint_sha256": "b" * 64, "run_id": "sft-run",
                      "stage_pins": [self.parent], "feasibility": {}, "evidence": {}}
        self.trial["evidence"]["runtime"] = self.slot("runtime", "sft-run", checkpoint={
            "stage": "sft", "tag": "v9", "step": 2, "model_sha256": "b" * 64, "compute_ledger": ledger})

    def write(self, name, document):
        path = self.root / name
        path.write_text(json.dumps(document), encoding="utf-8")
        return path

    def slot(self, tool, run, **extra):
        path = self.write(f"{tool}.json", {"schema_version": 1, "tool": tool, "source_revision": REVISION,
                                          "status": "ok", "run_id": run, **extra})
        return {"receipt": path.name, "receipt_sha256": decision.sha256(path), "run_id": run}

    def telemetry(self, *, pt=True, run=None, native_run=None, index=2, tag=None, overflow=False, samples=(), named_gradients=()):
        if run is None:
            run = "pt-run" if pt else "sft-run"
        tag = tag or ("pt" if pt else "v9")
        native_run = run if native_run is None else native_run
        slot = self.slot("telemetry", run, scope="measured", stage="base_train" if pt else "sft",
                         launch_id="window", source_run_id=native_run,
                         steps=[{"checkpoint_tag": tag, "loop_index": index, "run_id": native_run,
                         "overflow": overflow, "rank_zero_tensor_samples": list(samples),
                         "rank_zero_named_gradients": list(named_gradients)}])
        if pt:
            slot.update({key: self.parent[key] for key in ("checkpoint_id", "checkpoint_sha256", "metadata_sha256")})
        self.trial["evidence"]["telemetry"] = slot
        return slot

    def record(self):
        return decision._trial(self.root, self.trial, REVISION, {}, {})[0]

    def test_ancestor_pt_window_keeps_stage_and_reports_only_actual_signals(self):
        self.telemetry(samples=[{"group": 0, "elements": 8, "grad_nonfinite_elements": 1, "delta_l2": None},
                                {"group": 1, "elements": 8, "grad_nonfinite_elements": 0, "delta_l2": 1e25},
                                {"group": 2, "elements": 8, "grad_nonfinite_elements": None}], overflow=True)
        record = self.record()
        self.assertEqual(record["update_observations"], [
            {"finding": "observed_update_overflow", "checkpoint_id": PT_ID, "loop_index": 2, "group": None},
            {"finding": "observed_sampled_nonfinite_gradient", "checkpoint_id": PT_ID, "loop_index": 2, "group": 0},
            {"finding": "observed_sampled_nonfinite_update_norm", "checkpoint_id": PT_ID, "loop_index": 2, "group": 0},
        ])
        # Isolate the instability route from unrelated evidence omitted by this fixture.
        focus = {"findings": record["findings"], "update_observations": record["update_observations"]}
        self.assertIn("PT evidence", decision._next_experiment([focus], focus)["action"])
        self.assertFalse(record["exclusions"])

    def test_named_only_nonfinite_ancestor_gradient_routes_with_its_physical_name(self):
        name = "transformer.h.2.attn.c_q.weight"
        benign = [
            {"name": "lm_head.weight", "grad_nonfinite_elements": 0, "rank_local_pre_reduce_grad_l2": 1e25},
            {"name": "transformer.h.2.attn.c_k.weight", "grad_nonfinite_elements": 0, "rank_local_pre_reduce_grad_l2": 0.0},
            {"name": "transformer.h.2.attn.c_v.weight", "grad_nonfinite_elements": 0, "rank_local_pre_reduce_grad_l2": None},
        ]
        self.telemetry(named_gradients=benign)
        self.assertEqual(self.record()["update_observations"], [])
        self.telemetry(named_gradients=[*benign, {"name": name, "grad_nonfinite_elements": 1,
                                                "rank_local_pre_reduce_grad_l2": None}])
        record = self.record()
        finding = "observed_sampled_nonfinite_gradient"
        observations = [{"finding": finding, "checkpoint_id": PT_ID, "loop_index": 2, "name": name}]
        self.assertIn(finding, record["findings"])
        self.assertEqual(record["update_observations"], observations)
        focus = {"findings": record["findings"], "update_observations": record["update_observations"]}
        route = decision._next_experiment([focus], focus)
        self.assertEqual(route["branch"], "update_instability")
        self.assertEqual(route["observations"], observations)
        self.assertIn("PT evidence", route["action"])

    def test_named_terminal_telemetry_requires_the_native_training_run(self):
        gradient = [{"name": "lm_head.weight", "grad_nonfinite_elements": 1, "rank_local_pre_reduce_grad_l2": None}]
        self.telemetry(pt=False, index=1, run="legacy-report-alias", native_run="other-native-run")
        self.assertEqual(self.record()["update_observations"], [])
        for run in ("legacy-report-alias", self.trial["run_id"]):
            with self.subTest(run=run), self.assertRaisesRegex(ValueError, "named terminal telemetry run differs"):
                self.telemetry(pt=False, index=1, run=run, native_run="other-native-run", named_gradients=gradient)
                self.record()
        self.telemetry(pt=False, index=1, named_gradients=gradient)
        self.assertEqual(self.record()["update_observations"], [
            {"finding": "observed_sampled_nonfinite_gradient", "checkpoint_id": SFT_ID, "loop_index": 1,
             "name": "lm_head.weight"},
        ])

    def test_ancestor_requires_correct_run_model_metadata_and_sample_boundary(self):
        for expected, make_slot in (
            ("differs from the pinned ancestor", lambda: self.telemetry(run="other-run")),
            ("tag or boundary mismatch", lambda: self.telemetry(index=3)),
            ("tag or boundary mismatch", lambda: self.telemetry(tag="other-stage")),
            ("bytes differ from the ancestor pin", lambda: self.telemetry().update(checkpoint_sha256="c" * 64)),
            ("exact pinned ancestor model and metadata", lambda: self.telemetry().update(metadata_sha256="d" * 64)),
        ):
            with self.subTest(expected=expected), self.assertRaisesRegex(ValueError, expected):
                make_slot()
                self.record()
        self.telemetry()
        self.trial["stage_pins"] = []
        with self.assertRaisesRegex(ValueError, "exact pinned ancestor model and metadata"):
            self.record()

    def test_large_finite_sft_sample_does_not_trigger_and_overflow_routes_to_sft(self):
        self.telemetry(pt=False, index=1, samples=[{"group": 0, "elements": 8, "delta_l2": 1e25,
                                                   "delta_over_weight_l2": None, "grad_nonfinite_elements": 0}])
        self.assertEqual(self.record()["update_observations"], [])
        self.telemetry(pt=False, index=1, overflow=True)
        record = self.record()
        focus = {"findings": record["findings"], "update_observations": record["update_observations"]}
        self.assertIn("same-parent initial-LR contrast", decision._next_experiment([focus], focus)["action"])


class NextDiagnosticTests(unittest.TestCase):
    def pair(self, challenger):
        c0 = {"checkpoint_id": "sft:c0:127", "candidate_recipe": "C0", "eligible": True,
              "reference_checkpoint_id": None, "paired_macro_change": None, "findings": []}
        other = {"checkpoint_id": f"sft:{challenger.lower()}:127", "candidate_recipe": challenger,
                 "eligible": True, "reference_checkpoint_id": c0["checkpoint_id"], "findings": [],
                 "paired_macro_change": {"delta": -.01, "material": True, "receipt_sha256": "c" * 64}}
        return c0, other

    def exposure(self, records, *, stage="base", result="match", consumed=True, share_shift=False):
        return {"stage": stage, "status": "ok" if consumed else "not_observed",
                "receipt_sha256": ("a" if stage == "base" else "b") * 64,
                "matched_flops": {"within_tolerance": True}, "endpoints": {
                    side: {"trial": record["checkpoint_id"], "padded_positions": positions}
                    for side, positions, record in zip(("left", "right"),
                        (16, 24) if stage == "base" else (8, 8), records, strict=True)},
                "shared_prefix": {"comparison": {"result": result, "inputs_identical": True}},
                "follow_up": ("verify_consumed_before_follow_up" if not consumed else
                              "localize_consumed_prefix_divergence" if result == "mismatch" else
                              "matched_position_contrast" if share_shift else None)}

    def test_c3_material_score_needs_clean_pt_and_sft_but_not_share_shift(self):
        pair = self.pair("C3")
        pt = self.exposure(pair)
        sft = self.exposure(pair, stage="sft")
        for delta in (-.01, .01):
            pair[1]["paired_macro_change"]["delta"] = delta
            decision_report = decision._next_experiment(pair, pair[1], [pt, sft])
            self.assertEqual(decision_report["branch"], "matched_position_contrast")
            self.assertEqual(decision_report["score_trigger"]["delta"], delta)
            self.assertEqual(decision_report["sft_exposure_receipt_sha256"], "b" * 64)
        for report, expected in (([pt], "matched_exposure_unresolved"),
                                 ([self.exposure(pair, consumed=False), sft], "matched_exposure_unresolved"),
                                 ([pt, self.exposure(pair, stage="sft", result="mismatch")], "matched_exposure_divergence")):
            self.assertEqual(decision._next_experiment(pair, pair[1], report)["branch"], expected)
        pair[1]["paired_macro_change"].update(delta=.002, material=False)
        route = decision._next_experiment(pair, pair[1], [self.exposure(pair, share_shift=True), sft])
        self.assertEqual(route["branch"], "c3_position_trigger_unresolved")
        self.assertIn("measured native KV bottleneck", route["action"])

    def test_c8_tail_is_intentional_but_prefix_mismatch_is_not(self):
        pair = self.pair("C8")
        pt = self.exposure(pair, share_shift=True)
        self.assertEqual(decision._next_experiment(pair, pair[1], [pt])["branch"], "intentional_allocation_tail")
        mismatch = self.exposure(pair, result="mismatch")
        self.assertEqual(decision._next_experiment(pair, pair[1], [mismatch])["branch"], "matched_exposure_divergence")

    def test_parseable_regression_keeps_drift_or_unsupported_and_does_not_order_replay(self):
        for parity, reason in (("drift", "official_batch_drift"), ("drift", "official_scorer_drift"),
                               ("not_observed", "distributed_native_replay_not_supported")):
            trace = {"id": "regression", "parity": parity, "parity_reason": reason}
            focus = {"findings": ["more_parseable_code_boolean_failures"], "code_regression_traces": [trace]}
            route = decision._next_experiment([focus], focus)
            self.assertEqual(route["branch"], "code_scorer_failure_unresolved")
            self.assertEqual(route["code_regression_traces"], [trace])
            self.assertIn("Inspect the archived", route["action"])

    def test_data_symptom_precedes_graph_followup_and_loop_signal_uses_archived_evidence(self):
        pair = self.pair("C3")
        pair[1]["findings"] = ["trace_observed_generation_cap"]
        route = decision._next_experiment(pair, pair[1], [self.exposure(pair), self.exposure(pair, stage="sft")])
        self.assertEqual(route["branch"], "response_fit_regression")
        self.assertIn("If the rosters separate the measured supervision problem", route["action"])
        focus = {"findings": ["loop_improved_frozen_target_nll"], "paired_macro_change": {"delta": 0.0}}
        route = decision._next_experiment([focus], focus)
        self.assertIn("same-item hypotheses receipt", route["action"])
        self.assertIn("archived greedy flips against both controls", route["action"])


if __name__ == "__main__":
    unittest.main()
