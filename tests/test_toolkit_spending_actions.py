"""Test spending decisions with receipt fixtures, without running training or scoring."""

from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from scripts import experiment as ex
from scripts.diagnostics import decision as d
from scripts.diagnostics import spending as s

REVISION = "b" * 40
DEV, FULL, AUDIT = "d" * 64, "f" * 64, "2" * 64
ENV = "e" * 64
AS_OF = datetime(2026, 5, 1, tzinfo=timezone.utc)
SCORER_SOURCES = {"fixture-scorer": "c" * 64}
PROTOCOL = {"scorer_sources_sha256": d.digest_json(SCORER_SOURCES),
            "tokenizer_sha256": "a" * 64, "token_bytes_sha256": "b" * 64}
FULL_WINDOWS = [[500, 510], [510, 520]]
AUDIT_WINDOWS = {"audit_winner": [[520, 525], [525, 530]], "audit_reference": [[530, 535], [535, 540]]}
FRESH_WINDOWS = [[700, 710], [710, 720]]
A100_WINDOWS = [[750, 8050], [8050, 15350]]
GPU = {"device_type": "cuda", "device": "Fixture GPU", "world_size": 1, "dtype": "torch.bfloat16",
       "backend": "PyTorch SDPA", "batch_size": 256, "torch_version": "fixture"}
CPU = dict(GPU, device_type="cpu", device="cpu:x86_64", dtype="torch.float32")
A100 = dict(GPU, device="NVIDIA A100-SXM4-80GB")
LADDER = {"cheap_rung_ids": ["early", "cheap"], "anchor_rung_id": "anchor",
          "reference_candidate": "C0", "candidate": "C1"}


def registration(kind, rung, index, seeds):
    return {"kind": kind, "rung_id": rung, "rung_index": index, "seeds": seeds}


def observed(rung, index, seeds=(42,), interval=(.02, .10)):
    return {"rung_id": rung, "rung_index": index, "seed_deltas": dict.fromkeys(seeds, .05), "macro_delta": .05,
            "item_interval_95": interval}


class SpendingPolicyTests(unittest.TestCase):
    def setUp(self):
        self.registrations = [registration("replicate", "early", 0, [137]),
                              registration("replicate", "anchor", 2, [137]),
                              registration("replicate", "cheap", 1, [137]),
                              registration("replicate", "cheap", 1, [271]),
                              registration("higher_rung", "later", 3, [137]),
                              registration("higher_rung", "later", 3, [42, 271]),
                              registration("complete_rung", "cheap", 1, [42])]

    def route(self, history, calibration, status_for=lambda _: "affordable"):
        called = []

        def quote(_, proposal):
            called.append(proposal)
            return {"status": status_for(proposal)}

        result = d._spend_next({"contrast_id": "shape", "planned_seeds": [42, 137, 271], "ladder": LADDER,
                                "registered_actions": self.registrations, "calibration": calibration,
                                "history": history}, quote)
        return result, called

    def test_weak_adjacent_rung_not_earlier_rung_or_unused_anchor_seed(self):
        history = [observed("early", 0), observed("cheap", 1), observed("anchor", 2)]
        result, called = self.route(history, {"status": "directional_only", "unresolved_rung_ids": ["cheap"]},
                                    lambda p: "unaffordable" if p["seeds"] == [137] else "affordable")
        self.assertEqual(result["branch"], "matched_replication")
        self.assertEqual(result["proposal"]["seeds"], [271])
        self.assertEqual([(q["rung_id"], q["seeds"]) for q in called], [("cheap", [137]), ("cheap", [271])])

    def test_missing_adjacent_rung_requires_exact_missing_seed_42_pair(self):
        history = [observed("early", 0), observed("anchor", 2)]
        calibration = {"status": "missing", "reasons": ["missing_completed_rungs"], "missing_rung_ids": ["cheap"]}
        result, called = self.route(history, calibration)
        self.assertEqual(result["branch"], "matched_rung_completion")
        self.assertEqual([(q["rung_id"], q["seeds"]) for q in called], [("cheap", [42])])
        history[-1]["rung_index"] = 3  # The missing rung is no longer adjacent to the anchor.
        result, called = self.route(history, calibration)
        self.assertEqual(result["branch"], "spending_unresolved")
        self.assertFalse(called)

    def test_nonadjacent_seen_rungs_cannot_be_fixed_with_more_seeds(self):
        history = [observed("early", 0), observed("cheap", 1), observed("anchor", 3)]
        result, called = self.route(history, {"status": "directional_only", "unresolved_rung_ids": ["cheap"]})
        self.assertEqual(result["blocker_rung_ids"], ["cheap", "anchor"])
        self.assertFalse(called)

    def test_weak_earlier_rung_does_not_prevent_supported_promotion_and_seed_42_is_required(self):
        history = [observed("early", 0, interval=(-.01, .02)), observed("cheap", 1), observed("anchor", 2, (42, 137))]
        calibration = {"status": "supported", "direction": "candidate_gain"}
        result, called = self.route(history, calibration)
        self.assertEqual(result["branch"], "consider_matched_higher_rung")
        self.assertEqual([q["seeds"] for q in called], [[42, 271]])
        self.registrations.remove(registration("higher_rung", "later", 3, [42, 271]))
        result, called = self.route(history, calibration)
        self.assertEqual(result["branch"], "spending_unresolved")
        self.assertEqual(result["discriminating_action"]["required_seed"], 42)
        self.assertFalse(called)

    def test_adjacent_material_losses_stop_further_spending(self):
        history = [observed(r, i, interval=(-.05, -.02)) for i, r in enumerate(("early", "cheap", "anchor"))]
        result, called = self.route(history, {"status": "supported", "direction": "candidate_loss"})
        self.assertEqual(result["branch"], "stop_further_spending")
        self.assertFalse(called)


class QuoteTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.counter = 0
        source = patch.object(ex, "source_revision", return_value=REVISION)
        source.start()
        self.addCleanup(source.stop)
        clock = patch.object(s, "_utc_now", return_value=AS_OF)
        clock.start()
        self.addCleanup(clock.stop)

    def pin(self, value, name=None):
        self.counter += 1
        path = self.root / (name or f"receipt-{self.counter}.json")
        path.write_text(json.dumps(value), encoding="utf-8")
        return {"receipt": str(path), "receipt_sha256": d.sha256(path)}

    def manifest(self, recipe, seed, cap, label, *, bound=True):
        manifest = d.read_object(ex.ROOT / "configs/plans/step4-c0.json")
        tag = f"{recipe.lower()}-{seed}-{label}"
        return manifest | {"candidate": recipe, "seed": seed, "source_revision": REVISION, "run_id": tag,
                           "cache_dir": str(self.root / "cache"), "evidence_dir": str(self.root / tag),
                           "selection_bound": bound, "pt": manifest["pt"] | {"tag": tag + "-pt", "cap_flops": cap},
                           "sft": manifest["sft"] | {"tag": tag + "-sft"}}

    def pair(self, cap, label, seed=42):
        return [{"manifest": self.pin(self.manifest(recipe, seed, cap, label))} for recipe in ("C0", "C1")]

    def resolved(self, slots):
        return [s._resolve_branch(self.root, slot["manifest"], REVISION, {}) for slot in slots]

    def test_strictly_higher_means_paid_positions_not_new_label_or_higher_nominal_cap(self):
        baseline_cap = 250_000_000_000_000_000
        baseline = self.resolved(self.pair(baseline_cap, "baseline"))
        completed = {role: plan["controls"] | {k: plan[k] for k in ("pt_cap_flops", "pt_flops", "pt_positions")}
                     | {"checkpoint_id": plan["checkpoint_ids"][1], "pt_checkpoint_id": plan["checkpoint_ids"][0],
                        "planned_layout": plan["layout"], "training_layout": GPU, "protocol": [GPU, None]}
                     for role, plan in zip(("reference", "candidate"), baseline, strict=True)}
        history = [{"rung_index": 2, "endpoints": {42: completed}}]
        proposal = registration("higher_rung", "higher", 3, [42])
        records = [{"checkpoint_id": completed["candidate"]["checkpoint_id"], "checkpoint_layout": GPU, "eligible": False}]
        for cap in (baseline_cap, baseline_cap + 1, 500_000_000_000_000_000):
            with self.subTest(cap=cap):
                slots = self.pair(cap, "new")
                quote = s.quote_action(self.root, {"branches": slots}, proposal, LADDER, history, records, REVISION, DEV, {})
                self.assertEqual(quote["status"], "unpriced")
                if cap < 500_000_000_000_000_000:
                    self.assertIn("whole-update endpoints", quote["reason"])
                else:
                    self.assertEqual(quote["reason"], "missing_resource_calendar")
                    self.assertTrue(all(new["pt_positions"] > old["pt_positions"]
                                        for new, old in zip(quote["branches"], baseline, strict=True)))
        wrong_seeds = self.pair(500_000_000_000_000_000, "wrong-seed", seed=137)
        quote = s.quote_action(self.root, {"branches": wrong_seeds}, proposal, LADDER, history, records, REVISION, DEV, {})
        self.assertIn("every arm and seed", quote["reason"])

    def test_triad_requires_all_registered_arms_and_does_not_change_primary_pair(self):
        cap = 250_000_000_000_000_000
        proposal = registration("replicate", "anchor", 2, [137]) | {"additional_candidate": "C9"}
        slots = self.pair(cap, "triad", seed=137)
        records = [{"checkpoint_id": "sft:archive:127", "checkpoint_layout": GPU, "eligible": False}]
        short = s.quote_action(self.root, {"branches": slots}, proposal, LADDER, [], records, REVISION, DEV, {})
        self.assertIn("every arm and seed", short["reason"])
        slots.append({"manifest": self.pin(self.manifest("C9", 137, cap, "triad"))})
        quote = s.quote_action(self.root, {"branches": slots}, proposal, LADDER, [], records, REVISION, DEV, {})
        self.assertEqual(quote["reason"], "missing_resource_calendar")
        self.assertEqual([b["candidate"] for b in quote["branches"]], ["C0", "C1", "C9"])

    def test_ladder_quote_matches_resolved_geometry_not_frozen_defaults(self):
        cap = 250_000_000_000_000_000
        proposal = registration("replicate", "anchor", 2, [137])
        records = [{"checkpoint_id": "sft:archive:127", "checkpoint_layout": GPU, "eligible": False}]
        for context, row_length, mismatch in ((2048, 1024, False), (1024, 1024, True), (2048, 2048, True)):
            with self.subTest(context=context, row_length=row_length):
                slots = []
                for recipe, model_context, sft_length in (("C0", 2048, 1024), ("C1", context, row_length)):
                    manifest = self.manifest(recipe, 137, cap, "geometry")
                    manifest["model_context"] = model_context
                    manifest["sft"]["max_seq_len"] = sft_length
                    slots.append({"manifest": self.pin(manifest)})
                branches = self.resolved(slots)
                self.assertEqual(branches[0]["training_geometry"],
                                 {"model_context_tokens": 2048, "sft_sequence_tokens": 1024})
                quote = s.quote_action(self.root, {"branches": slots}, proposal, LADDER, [], records, REVISION, DEV, {})
                self.assertEqual(quote["status"], "unpriced")
                self.assertEqual(quote["reason"], "proposed ladder bundle needs matching model contexts and SFT row lengths"
                                 if mismatch else "missing_resource_calendar")

    def timer(self, phase, workload, resource, layout, seconds, *, model_config=None):
        folder = self.root / f"timer-{self.counter}"
        folder.mkdir()
        log = folder / "occupied.log"
        log.write_text(f"elapsed_seconds={seconds}\nexit_status=0\n", encoding="ascii")
        receipt = {"schema_version": 1, "scope": "measured_occupied_process", "operator": "Fixture operator",
                   "source_revision": REVISION, "phase": phase, "layout": layout, "environment_sha256": ENV,
                   "workload_sha256": workload, "log": str(log), "log_sha256": d.sha256(log)}
        if phase == "development":
            metadata = self.pin({"model_config": model_config})
            before = {"checkpoint": {"sha256": "c" * 64},
                      "tokenizer": {"sha256": PROTOCOL["tokenizer_sha256"]},
                      "token_bytes": {"sha256": PROTOCOL["token_bytes_sha256"]},
                      "metadata": {"path": metadata["receipt"], "sha256": metadata["receipt_sha256"]}}
            receipt["official_eval"] = self.pin({"schema_version": 1, "tool": "official-eval", "status": "ok",
                "scope": "measured_unchanged_official_evaluator_launch", "source_revision": REVISION,
                "panel": "development", "panel_sha256": DEV, "fixed_source_sha256": SCORER_SOURCES,
                "layout": layout, "before": before, "after": before, "process_elapsed_seconds": seconds,
                "metadata_sha256": metadata["receipt_sha256"],
                "isolation": {"network_disabled": True, "isolated_from_host_and_secrets": True}})
        return {"resource": resource, "timing": self.pin(receipt)}

    def envelope(self, phase, workload, resource, layout, windows, calendar, *, panel=FULL):
        return {"resource": resource, "booking": self.pin({
            "schema_version": 1, "scope": "operator_booked_phase_envelope", "status": "booked",
            "operator": "Fixture operator", "source_revision": REVISION, "phase": phase, "workload_sha256": workload,
            "panel_sha256": panel, "scorer_protocol_sha256": d.digest_json(PROTOCOL), "calendar_sha256": calendar["receipt_sha256"],
            "resource": resource, "layout": layout, "environment_sha256": ENV, "windows": windows,
        })}

    def priced_action(self, slots, plans, layout, seconds, *, a100=True, incurred=None, slot_seconds=1,
                      single_full=False, audit=False, original_layout=None, fresh_layout=None, a100_layout=A100):
        fresh_windows = FULL_WINDOWS if single_full else FRESH_WINDOWS
        full_windows = FULL_WINDOWS if single_full or fresh_layout is not None else FULL_WINDOWS + fresh_windows
        original_layout = original_layout or layout
        pools = [("train", layout, [[0, 1000]]), ("cpu", CPU, [[0, 1000]]), ("full", original_layout, full_windows)]
        if audit:
            pools.append(("audit", layout, [w for windows in AUDIT_WINDOWS.values() for w in windows]))
        if fresh_layout is not None:
            pools.append(("fresh", fresh_layout, fresh_windows))
        if a100:
            pools.append(("a100", a100_layout, A100_WINDOWS))
        resources = {name: {"layout": observed, "environment_sha256": ENV, "allocated_gpus": int(name != "cpu"),
                            "windows": windows} for name, observed, windows in pools}
        data = {"schema_version": 1, "scope": "operator_attested_serial_resource_calendar",
                "operator": "Fixture operator", "source_revision": REVISION,
                "start_utc": AS_OF.isoformat(), "verified_at_utc": AS_OF.isoformat(),
                "availability_valid_until_utc": (AS_OF + timedelta(minutes=5)).isoformat(),
                "deadline_seconds": 16000, "slot_seconds": slot_seconds, "gpu_seconds_limit": 14700, "resources": resources}
        if incurred is not None:
            data["incurred_gpu_seconds"] = incurred
        calendar = self.pin(data)
        release = {}
        for slot, plan in zip(slots, plans, strict=True):
            work = plan["workload_sha256"]
            dev = d.digest_json({"train_workload_sha256": work, "panel_sha256": DEV})
            slot["jobs"] = {"train": self.timer("train", work, "train", layout, seconds),
                            "development": self.timer("development", dev, "train", layout, 3,
                                                      model_config=plan["controls"]["shape_and_decay"][0])}
            release[work] = {phase: self.timer(phase, work, resource, observed, elapsed)
                             for phase, resource, observed, elapsed in (
                                 ("fresh_prepare", "cpu", CPU, 3), ("train", "train", layout, seconds),
                                 ("package", "cpu", CPU, 3))}
            release[work]["full_release_eval"] = self.envelope(
                "full_release_eval", work, "full", original_layout, FULL_WINDOWS, calendar)
            release[work]["fresh_full_eval"] = self.envelope(
                "fresh_full_eval", work, "fresh" if fresh_layout is not None else "full",
                fresh_layout or original_layout, fresh_windows, calendar)
            release[work]["a100_acceptance"] = self.envelope(
                "a100_acceptance", work, "a100", a100_layout, A100_WINDOWS, calendar)
            if audit:
                release[work]["paired_audit"] = {"panel_sha256": AUDIT}
                for phase, windows in AUDIT_WINDOWS.items():
                    role_work = d.digest_json({"release_workload_sha256": work, "role": phase})
                    release[work]["paired_audit"][phase] = self.envelope(
                        phase, role_work, "audit", layout, windows, calendar, panel=AUDIT)
        return {"branches": slots, "calendar": calendar, "release": release, "evaluation_layout": layout,
                "evaluation_protocol": PROTOCOL}

    def test_pre_freeze_bookings_price_release_without_full_scores_and_use_measured_layout(self):
        cap = 250_000_000_000_000_000
        slots = self.pair(cap, "price")
        plans = self.resolved(slots)
        fast = self.priced_action(slots, plans, GPU, 20)
        proposal = registration("complete_rung", "cheap", 1, [42])
        records = [{"checkpoint_id": "sft:unrelated:127", "checkpoint_layout": GPU, "eligible": None,
                    "source_and_tokenizer": PROTOCOL}]
        report = s.quote_action(self.root, fast, proposal, LADDER, [], records, REVISION, DEV, {}, full_panel=FULL)
        self.assertEqual(report["status"], "affordable")
        self.assertEqual(report["affordability_basis"], "conditional_on_booked_release_phase_envelopes")
        self.assertEqual(report["proposal"], proposal)
        self.assertEqual([b["manifest_sha256"] for b in report["branches"]],
                         [slot["manifest"]["receipt_sha256"] for slot in slots])
        worst = report["most_occupied_scenario"]["bookings"]
        self.assertEqual(report["most_occupied_scenario"]["occupied_gpu_seconds"], 14686)
        self.assertEqual(sum(row["phase"].startswith("restart_") for row in worst), 1)
        self.assertEqual([(row["phase"], row["seconds"], row["observed_seconds"]) for row in worst if row.get("booking_sha256")],
                         [("full_release_eval", 10, None), ("fresh_full_eval", 10, None),
                          ("restart_a100_acceptance", 7300, None), ("a100_acceptance", 7300, None)])
        self.assertTrue(all(row["basis"] == "booked_phase_envelope_not_measured"
                            for row in worst if row.get("booking_sha256")))
        self.assertEqual(s.price(self.root, fast | {"training_layout": GPU | {"device": "other device"}}, plans, [],
                                 REVISION, DEV, {}, full_panel=FULL)["status"], "unpriced")
        slow = self.priced_action(slots, plans, GPU | {"device": "Measured slower GPU"}, 90)
        self.assertEqual(s.price(self.root, slow, plans, [], REVISION, DEV, {}, full_panel=FULL)["status"], "unaffordable")
        no_a100 = self.priced_action(slots, plans, GPU, 20, a100=False)
        report = s.price(self.root, no_a100, plans, [], REVISION, DEV, {}, full_panel=FULL)
        self.assertEqual(report["status"], "unpriced")
        self.assertEqual({item["phase"] for item in report["missing"]}, {"a100_acceptance"})

    def test_release_booking_workload_binds_eligible_checkpoint_and_metadata(self):
        slots = self.pair(250_000_000_000_000_000, "eligible")
        plans = self.resolved(slots)
        action = self.priced_action(slots, plans, GPU, 20)
        eligible = {"checkpoint_id": "sft:frozen:127", "checkpoint_metadata_sha256": "a" * 64,
                    "origin_receipt_sha256": "b" * 64, "lineage_flops": 550_000_000_000_000_000}
        report = s.price(self.root, action, plans, [eligible], REVISION, DEV, {}, full_panel=FULL)
        self.assertEqual(report["status"], "unpriced")
        self.assertEqual({row["workload_sha256"] for row in report["missing"]}, {d.digest_json(eligible)})
        self.assertIn("full_release_eval", {row["phase"] for row in report["missing"]})

    def test_calendar_for_original_full_and_retry_cannot_also_fund_fresh_full(self):
        slots = self.pair(250_000_000_000_000_000, "single-full")
        plans = self.resolved(slots)
        action = self.priced_action(slots, plans, GPU, 20, single_full=True)
        report = s.price(self.root, action, plans, [], REVISION, DEV, {}, full_panel=FULL)
        self.assertEqual(report["status"], "unaffordable")
        self.assertEqual(report["limiting_scenario"]["phase"], "fresh_full_eval")
        wrong_layout = self.priced_action(slots, plans, GPU, 20, fresh_layout=GPU | {"device": "Other GPU"})
        report = s.price(self.root, wrong_layout, plans, [], REVISION, DEV, {}, full_panel=FULL)
        self.assertEqual(report["status"], "unpriced")
        self.assertEqual({row["phase"] for row in report["missing"]}, {"fresh_full_eval"})

    def test_optional_audit_reserves_two_bound_scorer_jobs(self):
        slots = self.pair(250_000_000_000_000_000, "audit")
        plans = self.resolved(slots)
        full_layout = GPU | {"device": "Full-score GPU", "torch_version": "full-runtime"}
        action = self.priced_action(slots, plans, GPU, 20, audit=True, original_layout=full_layout)
        report = s.price(self.root, action, plans, [], REVISION, DEV, {}, full_panel=FULL, audit_panel=AUDIT)
        self.assertEqual(report["status"], "affordable")
        worst = report["most_occupied_scenario"]
        self.assertEqual(worst["occupied_gpu_seconds"], 14696)
        audit_jobs = [row for row in worst["bookings"] if row["phase"] in AUDIT_WINDOWS]
        self.assertEqual([(row["phase"], row["seconds"]) for row in audit_jobs], [("audit_winner", 5), ("audit_reference", 5)])
        self.assertEqual([row["resource"] for row in audit_jobs], ["audit", "audit"])
        self.assertEqual([row["resource"] for row in worst["bookings"] if row["phase"] in
                          {"full_release_eval", "fresh_full_eval", "a100_acceptance"}], ["full", "full", "a100"])
        self.assertNotEqual(audit_jobs[0]["workload_sha256"], audit_jobs[1]["workload_sha256"])
        del action["release"][plans[0]["workload_sha256"]]["paired_audit"]["audit_reference"]
        report = s.price(self.root, action, plans, [], REVISION, DEV, {}, full_panel=FULL, audit_panel=AUDIT)
        self.assertEqual(report["status"], "unpriced")
        self.assertEqual({row["phase"] for row in report["missing"]}, {"audit_reference"})

    def test_attested_audit_panel_cannot_override_partition(self):
        slots = self.pair(250_000_000_000_000_000, "wrong-audit")
        plans = self.resolved(slots)
        action = self.priced_action(slots, plans, GPU, 20, audit=True)
        audit = action["release"][plans[0]["workload_sha256"]]["paired_audit"]
        audit["panel_sha256"] = wrong = "3" * 64
        for phase in AUDIT_WINDOWS:
            slot = audit[phase]
            booking = d.read_object(Path(slot["booking"]["receipt"]))
            slot["booking"] = self.pin(booking | {"panel_sha256": wrong})
        report = s.price(self.root, action, plans, [], REVISION, DEV, {}, full_panel=FULL, audit_panel=AUDIT)
        self.assertEqual(report["status"], "unpriced")
        self.assertEqual({row["phase"] for row in report["missing"]}, {"paired_audit"})

    def test_a100_booking_rejects_non_grader_layouts(self):
        slots = self.pair(250_000_000_000_000_000, "a100-layout")
        plans = self.resolved(slots)
        for changes in ({"backend": "FA3"}, {"dtype": "torch.float32"}, {"device": A100["device"] + " MIG"},
                        {"device": "NVIDIA A100-SXM4-40GB"}):
            with self.subTest(changes=changes):
                action = self.priced_action(slots, plans, GPU, 20, a100_layout=A100 | changes)
                report = s.price(self.root, action, plans, [], REVISION, DEV, {}, full_panel=FULL)
                self.assertEqual(report["status"], "unpriced")
                self.assertEqual({row["phase"] for row in report["missing"]}, {"a100_acceptance"})

    def test_mismatched_or_absent_booking_is_unpriced(self):
        slots = self.pair(250_000_000_000_000_000, "booking")
        plans = self.resolved(slots)
        action = self.priced_action(slots, plans, GPU, 20)
        case = action["release"][plans[0]["workload_sha256"]]
        original = case["full_release_eval"]
        original_receipt = d.read_object(Path(original["booking"]["receipt"]))
        defects = (None, {"status": "requested"}, {"phase": "a100_acceptance"}, {"workload_sha256": "3" * 64},
                   {"scorer_protocol_sha256": "4" * 64}, {"windows": [[500, 509]]}, {"environment_sha256": "5" * 64})
        for patch_fields in defects:
            with self.subTest(defect=patch_fields):
                if patch_fields is None:
                    del case["full_release_eval"]
                else:
                    case["full_release_eval"] = original | {"booking": self.pin(original_receipt | patch_fields)}
                report = s.price(self.root, action, plans, [], REVISION, DEV, {}, full_panel=FULL)
                self.assertEqual(report["status"], "unpriced")
                self.assertEqual({item["phase"] for item in report["missing"]}, {"full_release_eval"})

    def test_current_clock_clips_windows_and_debits_incurred_budget(self):
        slots = self.pair(250_000_000_000_000_000, "as-of")
        plans = self.resolved(slots)
        action = self.priced_action(slots, plans, GPU, 20, incurred=130, slot_seconds=5)
        live = AS_OF + timedelta(milliseconds=100)
        report = s.price(self.root, action, plans, [], REVISION, DEV, {}, full_panel=FULL, as_of=live)
        self.assertEqual(report["status"], "unaffordable")
        self.assertEqual(report["as_of_utc"], live.isoformat())
        self.assertEqual(report["current_offset_seconds"], 5)
        self.assertEqual(report["remaining_gpu_seconds"], 14570)
        self.assertEqual(report["limiting_scenario"]["bookings"][0]["start_seconds"], 5)
        report = s.price(self.root, action, plans, [], REVISION, DEV, {}, full_panel=FULL, as_of=AS_OF + timedelta(minutes=6))
        self.assertEqual(report["status"], "unpriced")
        self.assertIn("not current", report["reason"])

    def test_dev_measurement_cannot_transfer_across_model_geometry(self):
        slots = self.pair(250_000_000_000_000_000, "scorer-geometry")
        plans = self.resolved(slots)
        action = self.priced_action(slots, plans, GPU, 20)
        work = d.digest_json({"train_workload_sha256": plans[0]["workload_sha256"], "panel_sha256": DEV})
        slots[0]["jobs"]["development"] = self.timer("development", work, "train", GPU, 3,
                                                      model_config=plans[1]["controls"]["shape_and_decay"][0])
        report = s.price(self.root, action, plans, [], REVISION, DEV, {}, full_panel=FULL)
        self.assertEqual(report["status"], "unpriced")
        self.assertEqual({item["phase"] for item in report["missing"]}, {"development"})

    def test_observer_off_steady_windows_price_strictly_longer_plan(self):
        original = self.manifest("C0", 42, 250_000_000_000_000_000, "native", bound=False)
        planned = s._resolve_branch(self.root, self.pin(self.manifest("C0", 137, 500_000_000_000_000_000, "later")), REVISION, {})
        plan = ex.resolve(original)
        source = {"manifest_sha256": "a" * 64, "approval_sha256": "b" * 64}
        attempt = self.pin(source | {"scope": "attempt_not_completion_evidence", "plan": plan})
        result = self.pin(source | {k: plan[k] for k in ("source_revision", "run_id", "candidate", "model_config", "layout",
                                                       "lock_sha256", "seed", "action")}
                          | {"scope": "completed_explicit_experiment_launch", "runtime_layout": GPU})
        evidence_dir = Path(plan["evidence_dir"])
        evidence_dir.mkdir()
        timing = {}
        for i, (short, native) in enumerate((("pt", "base"), ("sft", "sft"))):
            log = evidence_dir / f"{native}.log"
            log.write_text("".join(f"step {x + i} (fixture) | loss: 1 | lrm: 1 | dt: 250ms | tok/sec: 100\n"
                                   for x in range(20, 80)), encoding="ascii")
            timing[short + "_updates"] = {"attempt": attempt, "result": result, "start": 20, "window_steps": 20,
                                          "environment_sha256": ENV, "log_sha256": d.sha256(log)}
            for suffix in ("setup_and_save", "validation", "capture_update"):
                phase = short + "_" + suffix
                timing[phase] = self.timer(phase, planned["stage_profiles"][i], "train", GPU, 2)["timing"]
        timing["runner_setup"] = self.timer("runner_setup", planned["stage_profiles"][0], "train", GPU, 2)["timing"]
        resource = {"layout": GPU, "environment_sha256": ENV}
        report = s._train_timing(self.root, timing, planned, resource, REVISION, {})
        self.assertEqual([row["planned_updates"] for row in report["steady_windows"]], planned["steps"])
        self.assertGreater(planned["steps"][0], plan["stages"][0]["user_config"]["num_iterations"])
        expected = .25 * sum(planned["steps"]) + 2 * (3 + sum(planned["validation_calls"]) + sum(planned["capture_updates"]))
        self.assertEqual(report["seconds"], expected)
        self.assertIsNone(s._train_timing(self.root, timing, planned, resource | {"layout": A100}, REVISION, {}))
        del timing["sft_validation"]
        self.assertIsNone(s._train_timing(self.root, timing, planned, resource, REVISION, {}))
