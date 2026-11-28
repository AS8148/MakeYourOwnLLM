import argparse
import builtins
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import pickle
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.diagnostics import decision as d, hypotheses, strata
from tests import test_toolkit_decision as fixtures


class HypothesesTests(unittest.TestCase):
    _fixture_panels = fixtures.DecisionTests._fixture_panels
    _base_meta = fixtures.DecisionTests._base_meta
    _arm = fixtures.DecisionTests._arm
    _row = fixtures.DecisionTests._row
    _pair = fixtures.DecisionTests._pair

    def setUp(self):
        import tiktoken
        from nanochat.tokenizer import SPECIAL_TOKENS

        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self._fixture_panels(self.root, (8, 8, 12, 12))
        self.bound = {"schema_version": 1, "panel": "development", "panel_sha256": self.panel["panel_sha256"],
                      "source_revision": fixtures.REVISION}
        encoding = tiktoken.Encoding(name="hypotheses-byte-fixture", pat_str=r"(?s).",
                                    mergeable_ranks={bytes([i]): i for i in range(256)},
                                    special_tokens={token: 256 + i for i, token in enumerate(SPECIAL_TOKENS)})
        self.tokenizer = self.root / "tokenizer.pkl"
        self.tokenizer.write_bytes(pickle.dumps(encoding))
        self.tokenizer_pin = d.sha256(self.tokenizer)
        for replacement in (patch.object(strata, "_focused_tokenizer_sha256", return_value=self.tokenizer_pin),
                            patch("scripts.diagnostics.runtime.source_revision", return_value=fixtures.REVISION)):
            replacement.start()
            self.addCleanup(replacement.stop)
        parser = argparse.ArgumentParser()
        parser.set_defaults(run_id="hypothesis", output=None)
        hypotheses.register(parser.add_subparsers(required=True))
        self.parser = parser

    def _slot(self, filename, content):
        path = fixtures.write_json(self.root / filename, content)
        return {"receipt": path.name, "receipt_sha256": d.sha256(path)}

    def _run(self, config):
        slot = self._slot("hypothesis.json", self.bound | {"seed": 42} | config)
        args = self.parser.parse_args(["hypotheses", "--manifest", str(self.root / slot["receipt"]),
                                       "--manifest-sha256", slot["receipt_sha256"], "--released", str(self.released)])
        return args.handler(args)

    def _prepare(self, subset, refs, name="examples"):
        roster = fixtures.write_json(self.root / f"{name}-references.json", {
            "schema_version": 1, "panel_sha256": self.bound["panel_sha256"], "subset": subset, "items": refs})
        path = self.root / f"{name}.json"
        args = self.parser.parse_args(["hypothesis-examples", "--references", str(roster), "--references-sha256",
                                       d.sha256(roster), "--released", str(self.released), "--tokenizer", str(self.tokenizer),
                                       "--tokenizer-sha256", self.tokenizer_pin, "--examples", str(path)])
        return path, args.handler(args)

    def _strata_plans(self, examples_sha256):
        subset = "math/arithmetic"
        ids = self.panel["membership"][subset]
        annotations = fixtures.write_json(self.root / "annotations.json", self.bound | {"items": [
            {"family": "math", "subset": "arithmetic", "id": item_id, "operations": ["add"] * n, "note": "synthetic"}
            for item_id, n in zip(ids, (1, 1, 3, 3, 2), strict=False)]})
        table = strata.prepare(SimpleNamespace(released=self.released, tokenizer=self.tokenizer,
                               tokenizer_sha256=self.tokenizer_pin, annotations=annotations,
                               annotations_sha256=d.sha256(annotations), run_id="annotations"))
        table_slot = self._slot("strata.json", table)
        return tuple(fixtures.write_json(self.root / f"strata-{ref}.json", self.bound | {
            "declared_at_utc": "2020-01-01T00:00:00Z", "attested_before_outcomes": True, "contrast_id": ref,
            "pairs": [{"seed": 42, "candidate": "base:full:2", "reference": f"base:{ref}:2"}],
            "strata": table_slot, "contrast": {"subset": subset, "axis": "operation_count", "low_max": 1,
                                                "high_min": 3, "min_items": 2},
            **({"loop_examples_sha256": examples_sha256} if examples_sha256 else {})}) for ref in ("dense", "middle"))

    def _training_slot(self, name, recipe, arm, model_config, fpp, decay, seed, *, sft_sequence=None):
        from scripts.diagnostics.release import SEAL_SHA256

        binding = {"schema_version": 1, "action": "train", "run_id": name, "source_revision": fixtures.REVISION,
                   "lock_sha256": SEAL_SHA256, "cache_dir": str(self.root), "candidate": recipe, "seed": seed,
                   "layout": {"device": "cpu", "world_size": 1, "dtype": "float32", "backend": "math"},
                   "model_config": model_config}
        runtime = {"device_type": "cpu", "world_size": 1, "dtype": "torch.float32", "backend": "math"}
        approvals = {"manifest_sha256": "a" * 64, "approval_sha256": "b" * 64}
        checks, stages, cumulative = [], [], 0
        for kind, batch, ck, flags in (
            ("base", 512, {k: arm[k] for k in ("checkpoint_id", "checkpoint_sha256", "metadata_sha256")},
             {"seed": seed, "model_tag": name, "weight_decay": decay, "mixture": "fixed"}),
            ("sft", 32, {"checkpoint_id": f"sft:{name}-sft:2", "checkpoint_sha256": "c" * 64, "metadata_sha256": "d" * 64},
             {"model_tag": name, "output_tag": f"{name}-sft", "model_step": 2, "mixture": "fixed_sft"}),
        ):
            seq_len = (sft_sequence or model_config["sequence_len"]) if kind == "sft" else model_config["sequence_len"]
            if kind == "sft":
                flags["max_seq_len"] = seq_len
            positions = 2 * seq_len * batch
            charge = positions * fpp
            stages.append({"checkpoint_id": ck["checkpoint_id"], "parent": checks[-1]["checkpoint_id"] if checks else None,
                           "positions": positions, "flops": charge, "accumulation": batch,
                           "data": {kind: {"fixed": "e" * 64}},
                           "user_config": flags | {"device_batch_size": 1, "batch_size": batch, "num_iterations": 2}})
            cumulative += charge
            checks.append(ck | {"lineage_flops": cumulative})
        attempt = self._slot(f"{name}-attempt.json", approvals | {"scope": "attempt_not_completion_evidence",
            "plan": binding | {"scope": "resolved_plan_not_execution_evidence", "stages": stages, "flops_per_position": fpp,
                               "tokenizer_sha256": self.tokenizer_pin,
                               "token_bytes_sha256": hashlib.sha256(b"toy byte-map pin").hexdigest()}})
        result = self._slot(f"{name}-result.json", binding | approvals | {"scope": "completed_explicit_experiment_launch",
                                                                       "runtime_layout": runtime, "checkpoints": checks})
        return result | {"attempt": attempt["receipt"], "attempt_sha256": attempt["receipt_sha256"]}

    def test_native_sft_origin_binds_paid_rows_separately_from_graph(self):
        from scripts.experiment import _model

        graph, rate, _, decay = _model("C0")
        context = graph["sequence_len"]
        row_length = context // 2
        arm = {"checkpoint_id": "base:short-rows:2", "checkpoint_sha256": "a" * 64, "metadata_sha256": "b" * 64}
        origin = self._training_slot("short-rows", "C0", arm, graph, rate, decay, 42, sft_sequence=row_length)
        terminal = d.read_object(self.root / origin["receipt"])["checkpoints"][-1] | {
            "run_id": "short-rows", "source_and_tokenizer": {"tokenizer_sha256": self.tokenizer_pin,
                                                       "token_bytes_sha256": hashlib.sha256(b"toy byte-map pin").hexdigest()}}
        result, controls = hypotheses._training_origin(self.root, origin, terminal, "C0", fixtures.REVISION, {})
        self.assertTrue(result["checks"]["registered_graph"])
        self.assertEqual(controls[-1]["positions"], 2 * 32 * row_length)
        self.assertEqual(result["lineage_flops"], 2 * (512 * context + 32 * row_length) * rate)

    def _recurrence_pairs(self, examples_pin=None, flop_gap=0, mixed_controls=False, *, middle_seed=42,
                          dense_wrong_graph=False):
        from scripts.experiment import _model
        plans = self._strata_plans(examples_pin)
        subset = "math/arithmetic"
        receipts = []
        full = None
        origins = {}
        for name, recipe, fpp, positions, plan, seed in (
            ("full", "C9", 2**34, (2, 3, 4), plans, 42),
            ("dense", "C0", 2**34, (0, 1, 4), plans[0], 42),
            ("middle", "C5", 2**34 + flop_gap, (2, 3, 5) if mixed_controls else (0, 1, 4), plans[1], middle_seed),
        ):
            graph, _, _, decay = _model(recipe)
            if name == "dense" and dense_wrong_graph:
                graph = graph | {"mid_depth_read": True}
            metadata = self._base_meta(name, 2 * 512 * graph["sequence_len"] * fpp) | {"model_config": graph}
            arm = self._arm(name, lambda s, j: s == subset and j in positions, metadata=metadata,
                            strata_plan=plan, tokenizer_bytes=self.tokenizer.read_bytes())
            origins[name] = self._training_slot(name, recipe, arm, graph, fpp, decay, seed)
            if name == "full":
                full = arm
                continue
            receipt = self._pair([{"seed": 42, "candidate": full, "reference": arm}], contrast_id=name,
                                 strata_prerun={"manifest": plan.name, "manifest_sha256": d.sha256(plan)})
            receipts.append(receipt)
        slots = {f"full_vs_{k}": self._slot(f"paired-{k}.json", receipt)
                 for k, receipt in zip(("dense", "middle"), receipts, strict=True)}
        return slots | {"training_origins": origins}, full, receipts

    def _loop_slot(self, path, full):
        rows = []
        for j, example in enumerate(json.loads(path.read_bytes())):
            one, two, gains, losses = (2, 1, 1, 0) if j == 0 else (1, 2, 0, 1)
            rows.append({"id": example["id"], "valid_targets": sum(example["mask"]), "one_pass_nll_sum": one,
                         "two_pass_nll_sum": two, "wrong_to_correct_targets": gains, "correct_to_wrong_targets": losses,
                         "token_ids_sha256": hashlib.sha256(json.dumps(example["tokens"], separators=(",", ":")).encode()).hexdigest(),
                         "target_mask_sha256": hashlib.sha256(bytes(example["mask"][1:])).hexdigest(),
                         "max_abs_log_probability_change": 1, "two_pass_vs_stock_max_abs_logit_error": 0})
        receipt = self.bound | {"tool": "loop-probe", "status": "ok", "example_source": {"sha256": d.sha256(path)},
            "examples": rows, "absolute_tolerance": 1e-5, "two_pass_stock_parity": True,
            "checkpoint": {"stage": "base", "tag": "full", "step": 2, "model_sha256": full["checkpoint_sha256"],
                           "meta_sha256": full["metadata_sha256"], "tokenizer_sha256": self.tokenizer_pin},
            "valid_targets": 2, "wrong_to_correct_targets": 1, "correct_to_wrong_targets": 1,
            "second_pass_effect": "changed_distribution_without_material_nll_change", "delta_nll_per_target": 0}
        return self._slot("loop.json", receipt) | {"examples": path.name, "examples_sha256": d.sha256(path),
                  "tokenizer": self.tokenizer.name, "tokenizer_sha256": self.tokenizer_pin}, receipt

    def test_same_macro_hides_operation_count_and_same_item_probe_opposition(self):
        ids = self.panel["membership"]["math/arithmetic"]
        examples, prepared = self._prepare("math/arithmetic", [{"id": i, "reference": "1"} for i in ids[2:4]])
        slots, full, receipts = self._recurrence_pairs(prepared["examples_sha256"])
        loop, _ = self._loop_slot(examples, full)
        report = self._run(slots | {"loop": loop})
        recurrence = report["recurrence"]
        self.assertEqual(report["status"], "ok")
        self.assertTrue(all(r["comparison"]["macro"]["delta"] == 0 for r in receipts))
        self.assertEqual(recurrence["official_signal"], "supports")
        self.assertEqual(recurrence["teacher_forced_signal"], "mixed_same_item_signals")
        self.assertEqual(recurrence["strata"]["high"]["joint_directions"], {"win/win/improved": 1, "win/win/worsened": 1})
        self.assertEqual(recurrence["strata"]["high"]["delta_nll_per_target"], 0)
        self.assertEqual(recurrence["strata"]["low"]["official"]["full_vs_dense"]["loss"], 2)
        self.assertEqual(recurrence["strata"]["unknown"]["unprobed_items"], 1)
        self.assertEqual(recurrence["strata"]["middle"]["n"], 1)
        self.assertEqual([x["id"] for x in recurrence["items"] if x["teacher_forced"]], sorted(ids[2:4]))
        self.assertEqual(recurrence["compute_match"]["absolute_gap"], 0)
        self.assertIsNotNone(recurrence["next_matched_experiment"])

    def test_exact_archived_flops_and_inconsistent_controls_do_not_imply_support(self):
        slots, _, receipts = self._recurrence_pairs(flop_gap=1, mixed_controls=True)
        self.assertTrue(all(r["comparison"]["macro"]["delta"] == 0 for r in receipts))
        recurrence = self._run(slots)["recurrence"]
        self.assertEqual(recurrence["compute_match"]["absolute_gap"], 2 * 512 * 1024)
        self.assertEqual(recurrence["official_signal"], "compute_or_context_confounded")
        self.assertEqual(recurrence["strata"]["high"]["official"]["full_vs_middle"]["tie"], 2)
        self.assertEqual(recurrence["teacher_forced_signal"], "not_observed")

    def test_actual_training_seed_and_canonical_graph_are_not_pair_labels(self):
        slots, _, receipts = self._recurrence_pairs(middle_seed=137, dense_wrong_graph=True)
        self.assertTrue(all(r["seeds"][0]["seed"] == 42 for r in receipts))
        report = self._run(slots)["recurrence"]
        training = report["training_controls"]
        self.assertEqual(report["official_signal"], "training_controls_mismatched")
        self.assertEqual(training["arms"]["middle"]["seed"], 137)
        self.assertFalse(training["arms"]["middle"]["checks"]["declared_seed"])
        self.assertFalse(training["arms"]["dense"]["checks"]["registered_graph"])
        self.assertEqual(report["strata"]["high"]["official"]["full_vs_dense"]["win"], 2)
        self.assertEqual(report["strata"]["high"]["official"]["full_vs_middle"]["win"], 2)
        without_origins = self._run({k: v for k, v in slots.items() if k != "training_origins"})["recurrence"]
        self.assertEqual(without_origins["official_signal"], "training_controls_unavailable")
        self.assertEqual(without_origins["items"], report["items"])

    def test_rejects_different_item_wrong_mask_and_changed_full_score(self):
        ids = self.panel["membership"]["math/arithmetic"]
        path, prepared = self._prepare("math/arithmetic", [{"id": i, "reference": "1"} for i in ids[2:4]])
        slots, full, receipts = self._recurrence_pairs(prepared["examples_sha256"])
        loop, observed = self._loop_slot(path, full)
        for field, value, error in (
            ("id", ids[0], "item IDs differ"), ("target_mask_sha256", "e" * 64, "shifted answer mask"),
        ):
            changed = deepcopy(observed)
            changed["examples"][0][field] = value
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, error):
                self._run(slots | {"loop": loop | self._slot("wrong-loop.json", changed)})
        receipts[1]["item_strata"]["seeds"][0]["items"][0]["candidate_correct"] = True
        bad = self._slot("mismatched-pair.json", receipts[1])
        with self.assertRaisesRegex(ValueError, "official full outcome"):
            self._run(slots | {"full_vs_middle": bad, "loop": loop})

    def test_python_fork_uses_exact_candidate_loss_traces_and_never_guesses(self):
        subset = "code/python_math"
        ids = self.panel["membership"][subset]
        ref = self._arm("python-ref", lambda s, j: s == subset and j < 7)
        candidate = self._arm("python-candidate", lambda *_: False, row_changes=lambda s, j: (
            {"extracted": "def solution("} if s == subset and j == 0 else
            {"extracted": ""} if s == subset and j == 3 else {}))
        rows = d.read_official_rows(Path(candidate["rows"]), self.panel)
        observations = []
        for j, label, stage, evidence, complete in (
            (0, "observed_generation_cap", "termination", {"kind": "generation_cap", "steps": 8, "limit": 8,
              "terminal_token": None, "limit_sources": ["remaining_context"]}, False),
            (1, "test_assertion_failure", "execution", {"exception_type": "AssertionError", "failure_origin": "test"}, True),
            (2, "execution_exception", "execution", {"exception_type": "AssertionError", "failure_origin": "imports_or_candidate"}, True),
            (5, "execution_exception", "execution", {"exception_type": "NameError", "failure_origin": "external"}, True),
            (6, "execution_exception", "execution", {"exception_type": "MemoryError", "failure_origin": "imports_or_candidate",
                                                    "memory_exceeded": True}, True),
        ):
            row = rows[subset, ids[j]]
            parity = "exact" if complete else "not_observed"
            path = fixtures.write_json(self.root / f"trace-{j}.json", self.bound | {"tool": "diagnosis-trace",
                "layout": candidate["layout"], "checkpoint_id": candidate["checkpoint_id"],
                "checkpoint_sha256": candidate["checkpoint_sha256"], "metadata_sha256": candidate["metadata_sha256"],
                "official_launch_sha256": candidate["launch"]["receipt_sha256"], "official_rows_sha256": candidate["rows_sha256"],
                "official_summary_sha256": candidate["summary_sha256"], "official_row": row,
                "replayed_official_row": row if complete else None,
                "replayed_generation_row": {k: row[k] for k in d._GENERATION_ROW_FIELDS}, "generation_parity": "exact",
                "scorer_parity": parity, "parity": parity,
                "observed_labels": [label, "memory_limit_reported"] if j == 6 else [label],
                "evidence": {stage: {"status": "observed", **evidence}}})
            observations.append({"trace": path.name, "trace_sha256": d.sha256(path)})
        index = fixtures.write_json(self.root / "diagnosis.json", self.bound | {
            "tool": "diagnose", "status": "partial", "observations": observations})
        receipt = self._pair([{"seed": 42, "candidate": candidate, "reference": ref}], diagnosis=index)
        result = self._run({"python_pair": self._slot("python-pair.json", receipt)})
        fork = result["python_regressions"]
        self.assertIsNone(result["recurrence"])
        self.assertEqual(fork["denominator"], 7)
        self.assertEqual(fork["counts"], {"observed_generation_cap": 1, "verified_test_assertion_failure": 1,
            "verified_program_exception": 1, "malformed_syntax_or_extraction": 1, "unknown_or_other": 3})
        cases = {case["id"]: case for case in fork["cases"]}
        self.assertEqual(cases[ids[0]]["branch"], "observed_generation_cap")
        self.assertEqual(cases[ids[0]]["archived_output_state"], "syntactically_invalid_extracted_program")
        self.assertEqual(cases[ids[1]]["branch"], "verified_test_assertion_failure")
        self.assertEqual(cases[ids[2]]["branch"], "verified_program_exception")
        self.assertEqual(cases[ids[4]]["branch"], "unknown_or_other")
        self.assertIsNone(cases[ids[4]]["trace_sha256"])
        self.assertEqual(cases[ids[5]]["execution_failure_origin"], "external")
        self.assertEqual(cases[ids[6]]["observed_labels"], ["execution_exception", "memory_limit_reported"])
        self.assertEqual(cases[ids[6]]["branch"], "unknown_or_other")

    def test_example_prep_reports_missing_and_overlong_without_truncation(self):
        ids = self.panel["membership"]["code/python_math"]
        path, report = self._prepare("code/python_math", [{"id": ids[0]}, {"id": ids[1], "reference": "x" * 258},
                                                          {"id": ids[2], "reference": "abc"}])
        self.assertEqual(report["status"], "partial")
        self.assertEqual(report["omitted"], [{"id": ids[0], "reason": "reference_unavailable"},
                                              {"id": ids[1], "reason": "exceeds_loop_probe_token_bound"}])
        row, = json.loads(path.read_bytes())
        self.assertEqual(row["mask"], [0] * row["answer_start"] + [1, 1, 1])
        self.assertEqual(row["tokens"][-3:], list(b"abc"))

    def test_reference_commands_disable_cached_cuda_detection_at_the_protected_import(self):
        import torch

        subset = "math/arithmetic"
        ids = self.panel["membership"][subset][2:4]
        actual_import = builtins.__import__
        guarded = []

        def import_on_simulated_gpu(name, globals=None, locals=None, fromlist=(), level=0):
            if name == "nanochat.inference" and "MeteredLM" in fromlist:
                # Simulate the protected attention module's first-import decision on a
                # host whose CUDA availability was cached before the environment changed.
                self.assertFalse(torch.cuda.is_available(), "FA3 import would probe CUDA and may fetch a kernel")
                self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "")
                self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
                guarded.append(name)
            return actual_import(name, globals, locals, fromlist, level)

        with (patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "3", "HF_HUB_OFFLINE": "0"}),
              patch.object(torch.cuda, "is_available", return_value=True)):
            with patch.object(builtins, "__import__", new=import_on_simulated_gpu):
                path, prep = self._prepare(subset, [{"id": item_id, "reference": "1"} for item_id in ids])
            self.assertTrue(torch.cuda.is_available())
            self.assertEqual((os.environ["CUDA_VISIBLE_DEVICES"], os.environ["HF_HUB_OFFLINE"]), ("3", "0"))
            with strata._cpu_offline_imports():
                slots, full, _ = self._recurrence_pairs(prep["examples_sha256"])
            loop, _ = self._loop_slot(path, full)
            slots.pop("training_origins")  # Exercise the renderer's import guard without native planning.
            with patch.object(builtins, "__import__", new=import_on_simulated_gpu):
                report = self._run(slots | {"loop": loop})["recurrence"]
            self.assertTrue(torch.cuda.is_available())
            self.assertEqual((os.environ["CUDA_VISIBLE_DEVICES"], os.environ["HF_HUB_OFFLINE"]), ("3", "0"))
        self.assertEqual(guarded, ["nanochat.inference"] * 2)
        self.assertIsNone(report["teacher_forced_unavailable"])
        tokenizer = strata._trusted_tokenizer(self.tokenizer, self.tokenizer_pin)
        _, bodies = hypotheses._development(self.released)
        items = hypotheses._released_items(bodies, subset, set(ids))
        for example in json.loads(path.read_bytes()):
            messages = [{"role": "user", "content": items[example["id"]]["question"]}, {"role": "assistant", "content": ""}]
            prefix = tokenizer.render_for_completion({"messages": messages})
            self.assertEqual(example["tokens"], prefix + tokenizer.encode("1"))
            self.assertEqual(example["mask"], [0] * len(prefix) + [1])
