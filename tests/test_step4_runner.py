"""Validate manifests and render commands without training, benchmarking, or network access."""

from copy import deepcopy
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from scripts import experiment as ex
from scripts.diagnostics import decision, release
from scripts.pt_schedule import muon_momentum

REVISION = "b" * 40
EXAMPLE = ex.ROOT / "configs/plans/step4-c0.json"


def render(manifest):
    return ex.resolve(manifest, revision=REVISION)


def flag(argv, name):
    return argv[argv.index("--" + name) + 1]


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return ex.sha256(path)


def write_built_sources(base, sources):
    for kind, pins in sources.items():
        directory = base / "data" if kind == "pretrain" else base / "data" / kind
        for name, pin in pins.items():
            path = directory / name / "manifest.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            write_json(path, {"fingerprint": pin})


class RunnerTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.tmp = Path(directory.name).resolve()
        self.manifest = decision.read_object(EXAMPLE)
        self.manifest.update(source_revision=REVISION, cache_dir=str(self.tmp / "model cache"),
                             evidence_dir=str(self.tmp / "evidence space; no shell"))

    def test_primary_and_deliberate_solo_manifests_capture_exact_endpoints(self):
        first, second, solo = (render(decision.read_object(EXAMPLE.with_name(f"step4-{name}.json")))
                               for name in ("c0", "c1", "c0-solo"))
        for plan, other, pt_steps in ((first, second, 616), (second, first, 659)):
            pt, sft = plan["stages"]
            self.assertTrue(plan["selection_bound"])
            self.assertEqual(plan["reference_checkpoint_id"], other["stages"][1]["checkpoint_id"])
            self.assertEqual(sft["parent"], pt["checkpoint_id"])
            self.assertEqual((pt["positions"], sft["positions"]), (pt_steps * 524288, 127 * 32768))
            for stage, steps in ((pt, pt_steps), (sft, 127)):
                kind = stage["checkpoint_id"].split(":")[0]
                self.assertEqual(flag(stage["argv"], "consumed-max-steps"), str(steps))
                self.assertEqual(flag(stage["argv"], "consumed-receipts"), str(Path(plan["evidence_dir"]) / f"{kind}-consumed"))
        self.assertNotIn("reference_checkpoint_id", solo)
        self.assertEqual(solo["stages"], first["stages"])
        self.assertEqual(solo["planned_lineage_flops"], first["planned_lineage_flops"])

    def test_c0_context_pair_uses_one_nominal_lineage_cap_and_identical_sft_replay_geometry(self):
        manifests = [decision.read_object(EXAMPLE.with_name(f"step4-c0-ctx{context}.json"))
                     for context in (1024, 2048)]
        plans = [render(manifest) for manifest in manifests]
        short, long = plans
        cap = 253_144_686_886_649_856
        cases = (
            (short, long, 1024, 616, 773_851_824, 322_961_408, 249_924_274_662_408_192,
             3_220_412_224_241_664, cap, 0),
            (long, short, 2048, 536, 887_098_032, 281_018_368, 249_290_841_208_651_776,
             3_691_690_395_697_152, 252_982_531_604_348_928, 162_155_282_300_928),
        )
        for plan, other, context, updates, rate, pt_positions, pt_flops, sft_flops, actual, unused in cases:
            with self.subTest(context=context):
                pt, sft = plan["stages"]
                self.assertFalse(plan["source_revision_pinned"])
                self.assertTrue(plan["selection_bound"])
                self.assertEqual((plan["candidate"], plan["seed"]), ("C0", 42))
                self.assertEqual(plan["reference_checkpoint_id"], other["stages"][1]["checkpoint_id"])
                self.assertEqual(plan["lineage_cap_flops"], cap)
                self.assertEqual(plan["effective_pt_cap_flops"], cap - sft_flops)
                self.assertEqual(plan["pt_shortfall_flops"], unused)
                self.assertEqual(plan["planned_lineage_flops"], actual)
                self.assertEqual(plan["flops_per_position"], rate)
                self.assertEqual(plan["model_config"]["sequence_len"], context)
                self.assertEqual(plan["model_config"]["window_pattern"], "L")
                self.assertEqual(flag(pt["argv"], "max-seq-len"), str(context))
                self.assertEqual(flag(pt["argv"], "batch-size"), str(524288 // context))
                self.assertEqual(flag(pt["argv"], "num-iterations"), str(updates))
                self.assertEqual(pt["positions"], pt_positions)
                self.assertEqual(pt["flops"], pt_flops)
                self.assertEqual(ex._stage_layout(plan, pt), {
                    "seq_len": context, "microbatch": 2, "world_size": 1, "accumulation": 524288 // context // 2})
                self.assertEqual(sft["parent"], pt["checkpoint_id"])
                self.assertEqual(flag(sft["argv"], "load-optimizer"), "1")
                self.assertEqual(flag(sft["argv"], "max-seq-len"), "1024")
                self.assertEqual(flag(sft["argv"], "num-iterations"), "127")
                self.assertEqual(sft["positions"], 4_161_536)
                self.assertEqual(sft["flops"], sft_flops)
                self.assertEqual(ex._stage_layout(plan, sft), {
                    "seq_len": 1024, "microbatch": 2, "world_size": 1, "accumulation": 16})
        self.assertEqual(short["layout"], long["layout"])
        self.assertEqual(short["cache_dir"], long["cache_dir"])
        self.assertNotEqual(short["run_id"], long["run_id"])
        self.assertNotEqual(short["evidence_dir"], long["evidence_dir"])
        self.assertEqual(len({stage["checkpoint_id"] for plan in plans for stage in plan["stages"]}), 4)
        # The identical locked roster and SFT loader inputs fix the expected tensor/mask stream.
        first, second = [plan["stages"][1] for plan in plans]
        self.assertEqual(first["data"], second["data"])
        excluded = {"model_step", "model_tag", "output_tag", "diagnostics_run_id", "consumed_receipts"}
        self.assertEqual({k: v for k, v in first["user_config"].items() if k not in excluded},
                         {k: v for k, v in second["user_config"].items() if k not in excluded})

    def test_context_fields_validate_token_batch_and_native_sft_row_range(self):
        for invalid, pattern in ((True, "integer >= 2"), (1, "integer >= 2"), (1536, "divide the fixed PT token batch")):
            with self.subTest(context=invalid), self.assertRaisesRegex(ValueError, pattern):
                render(self.manifest | {"model_context": invalid})
        for invalid, pattern in ((True, "integer >= 2"), (1, "integer >= 2"), (2049, "exceed the model context")):
            with self.subTest(sft_row=invalid), self.assertRaisesRegex(ValueError, pattern):
                render(self.manifest | {"model_context": 2048, "sft": self.manifest["sft"] | {"max_seq_len": invalid}})
        with self.assertRaisesRegex(ValueError, "global batch does not admit"):
            render(self.manifest | {"model_context": 2048, "pt": self.manifest["pt"] | {"device_batch_size": 512}})
        plan = render(self.manifest | {"model_context": 2048})
        self.assertEqual(ex._stage_layout(plan, plan["stages"][1])["seq_len"], 2048)

    def test_timing_only_opt_out_has_no_tensor_capture(self):
        for stage in render(self.manifest | {"selection_bound": False})["stages"]:
            self.assertNotIn("--consumed-receipts", stage["argv"])
            self.assertNotIn("--consumed-max-steps", stage["argv"])
        implicit = {k: v for k, v in self.manifest.items() if k != "selection_bound"}
        compared = render(implicit)
        self.assertTrue(compared["selection_bound"])
        self.assertEqual(flag(compared["stages"][0]["argv"], "consumed-max-steps"), "616")
        del implicit["reference_checkpoint_id"]
        self.assertFalse(render(implicit)["selection_bound"])
        with self.assertRaisesRegex(ValueError, "selection_bound must be a boolean"):
            render(self.manifest | {"selection_bound": 1})
        with self.assertRaisesRegex(ValueError, "equal to planned steps"):
            render(self.manifest | {"pt": self.manifest["pt"] | {"observe": {"consumed_max_steps": 615}}})

    def test_pt_save_every_is_an_interior_save_not_a_new_endpoint_or_capture_boundary(self):
        default = render(self.manifest)
        pt, sft = default["stages"]
        self.assertEqual(flag(pt["argv"], "save-every"), "-1")
        manifest = self.manifest | {"pt": self.manifest["pt"] | {"save_every": 400}}
        scheduled = render(manifest)
        checkpoint, readout = scheduled["stages"]
        self.assertEqual(flag(checkpoint["argv"], "save-every"), "400")
        self.assertIn("--consumed-terminal-only", checkpoint["argv"])
        self.assertEqual(checkpoint["user_config"], pt["user_config"] | {
            "save_every": 400, "consumed_terminal_only": True})
        self.assertEqual(readout, sft)
        self.assertEqual({k: checkpoint[k] for k in pt.keys() - {"argv", "user_config"}},
                         {k: pt[k] for k in pt.keys() - {"argv", "user_config"}})
        self.assertEqual(scheduled["planned_lineage_flops"], default["planned_lineage_flops"])
        unobserved = render(manifest | {"selection_bound": False})
        self.assertNotIn("--consumed-terminal-only", unobserved["stages"][0]["argv"])
        for invalid in (True, 1.5, 0, -1, 616, 617):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "pt.save_every"):
                render(self.manifest | {"pt": self.manifest["pt"] | {"save_every": invalid}})

    def test_real_model_estimates_and_commands(self):
        cases = (
            ("C0", 773851824, {"depth": "12", "aspect-ratio": "64"}),
            ("C1", 723520464, {"depth": "16", "aspect-ratio": "40"}),
            ("C2", 726665328, {"depth": "8", "aspect-ratio": "112"}),
            ("C3", 717226992, {"n-kv-head": "2"}),
            ("C4", 773851824, {"mlp-type": "swiglu"}),
            ("C5", 773851824, {"shared-depth": True}),
            ("C6", 773856432, {"mid-depth-read": True}),
            ("C7", 717226992, {"n-kv-head": "2", "mlp-type": "swiglu"}),
            ("C8", 499386264, {"depth": "10", "aspect-ratio": "64", "n-kv-head": "5"}),
            ("C9", 773851824, {"full-depth-cycle": True}),
            ("C10", 710233776, {"window-pattern": "SSSL", "depth": "12", "aspect-ratio": "64"}),
            ("C11", 773851824, {"laplacian-heads": "3"}),
        )
        lock = decision.read_object(ex.ROOT / ex.LOCK)
        for candidate, unit, architecture in cases:
            with self.subTest(candidate=candidate):
                manifest = self.manifest | {"candidate": candidate, "seed": 53}
                if candidate == "C8":
                    manifest["pt"] = manifest["pt"] | {"cap_flops": 1_100_000_000_000_000_000}
                plan = render(manifest)
                base, sft = plan["stages"]
                self.assertEqual(plan["flops_per_position"], unit)
                self.assertEqual(plan["scope"], "resolved_plan_not_execution_evidence")
                self.assertFalse(Path(plan["cache_dir"]).exists())
                self.assertFalse(Path(plan["evidence_dir"]).exists())
                for name, expected in architecture.items():
                    if expected is True:
                        self.assertIn("--" + name, base["argv"])
                    else:
                        self.assertEqual(flag(base["argv"], name), expected)
                pt_steps, remainder = divmod(manifest["pt"]["cap_flops"], unit * 524288)
                if candidate == "C8":
                    self.assertEqual(plan["model_config"]["n_embd"], 640)
                    self.assertEqual(plan["model_config"]["n_head"], 5)
                    self.assertEqual(base["checkpoint_id"], f"base:{manifest['pt']['tag']}:4201")
                    self.assertEqual(base["positions"], 2_202_533_888)
                    self.assertEqual(base["flops"], 1_099_915_169_661_714_432)
                if candidate == "C10":
                    self.assertEqual(pt_steps, 671)
                    self.assertEqual(plan["model_config"]["window_pattern"], "SSSL")
                    self.assertEqual(base["positions"], 351_797_248)
                    self.assertEqual(base["flops"], 249_858_287_833_448_448)
                    self.assertEqual(sft["flops"], 2_955_663_427_239_936)
                if candidate == "C11":
                    self.assertEqual(plan["model_config"]["laplacian_heads"], 3)
                    self.assertNotIn("--laplacian-heads", sft["argv"])
                    self.assertEqual(base["positions"], 322_961_408)
                    self.assertEqual(plan["planned_lineage_flops"], 253_144_686_886_649_856)
                if candidate in {"C0", "C5", "C9"}:
                    self.assertEqual(plan["model_config"]["n_layer"], 12)
                    for key, owner in (("shared_depth", "C5"), ("full_depth_cycle", "C9")):
                        self.assertIs(plan["model_config"][key], candidate == owner)
                        switch = "--" + key.replace("_", "-")
                        self.assertEqual(base["argv"].count(switch), int(candidate == owner))
                        self.assertNotIn(switch, sft["argv"])  # SFT rebuilds its pinned PT parent's graph.
                    self.assertEqual(pt_steps, 616)
                    self.assertEqual(base["positions"], 322_961_408)
                    self.assertEqual(base["flops"], 249_924_274_662_408_192)
                    self.assertEqual(sft["flops"], 3_220_412_224_241_664)
                    self.assertEqual(plan["planned_lineage_flops"], 253_144_686_886_649_856)
                self.assertEqual(plan["pt_shortfall_flops"], remainder)
                self.assertEqual(flag(base["argv"], "num-iterations"), str(pt_steps))
                self.assertEqual(flag(base["argv"], "seed"), "53")
                self.assertEqual(flag(base["argv"], "window-pattern"), "SSSL" if candidate == "C10" else "L")
                self.assertNotIn("--fp8", base["argv"])
                self.assertEqual(flag(sft["argv"], "source"), "base")
                self.assertEqual(flag(sft["argv"], "model-step"), str(pt_steps))
                self.assertEqual(flag(sft["argv"], "num-iterations"), "127")
                self.assertEqual(flag(sft["argv"], "val-every"), "-1")
                self.assertEqual(sft["parent"], base["checkpoint_id"])
                self.assertEqual(sft["positions"], 127 * 32768)
                self.assertEqual(sft["accumulation"], 16)
                self._assert_sft_lrs(sft)
                self.assertEqual(plan["planned_lineage_flops"], unit * (base["positions"] + sft["positions"]))
                self.assertEqual(flag(sft["argv"], "mixture"), lock["sft_mixture"]["spec"])
                self._assert_decay(plan, base["argv"])

    def _assert_sft_lrs(self, stage):
        for name, value in (("embedding_lr", 0.3), ("unembedding_lr", 0.008), ("matrix_lr", 0.02)):
            switch = name.replace("_", "-")
            self.assertEqual(stage["argv"].count("--" + switch), 1)
            self.assertEqual(flag(stage["argv"], switch), str(value))
            self.assertEqual(stage["user_config"][name], value)

    def _assert_decay(self, plan, argv):
        import torch
        from nanochat.gpt import GPT, GPTConfig, build_scaling_reference_config

        config = GPTConfig(**plan["model_config"])
        reference = build_scaling_reference_config(config, aspect_ratio=int(flag(argv, "aspect-ratio")))
        with torch.device("meta"):
            candidate_counts = GPT(config).num_scaling_params()
            reference_counts = GPT(reference).num_scaling_params()
        candidate_scale = candidate_counts["transformer_matrices"] + candidate_counts["lm_head"]
        reference_scale = reference_counts["transformer_matrices"] + reference_counts["lm_head"]
        self.assertAlmostEqual(float(flag(argv, "weight-decay")) * reference_scale / candidate_scale, 0.28)

    def test_rank_layout_reserve_and_observer_flags(self):
        manifest = self.manifest
        manifest["layout"]["world_size"] = 2
        f = 773851824
        del manifest["pt"]["cap_flops"]
        manifest["pt"]["from_lineage_cap"] = True
        per_update = f * 524288
        manifest["lineage_cap_flops"] = 3 * per_update + 127 * 32768 * f + 11
        manifest["pt"]["observe"] = {"telemetry": {"start": 1, "steps": 2, "update_elements": 64}, "consumed_max_steps": 3}
        manifest["pt"]["matrix_lr"] = 0.013
        plan = render(manifest)
        base, sft = plan["stages"]
        self.assertEqual(plan["effective_pt_cap_flops"], 3 * per_update + 11)
        self.assertEqual(plan["planned_lineage_flops"], manifest["lineage_cap_flops"] - 11)
        self.assertEqual(plan["pt_shortfall_flops"], 11)
        self.assertEqual((base["accumulation"], sft["accumulation"]), (128, 8))
        self.assertEqual(base["argv"][3:8], ["torch.distributed.run", "--standalone", "--nproc-per-node=2", "--module", "scripts.base_train"])
        self.assertEqual(flag(base["argv"], "num-iterations"), "3")
        self.assertEqual(sft["parent"], base["checkpoint_id"])
        self.assertEqual(flag(sft["argv"], "model-step"), "3")
        self.assertEqual(flag(sft["argv"], "num-iterations"), "127")
        self.assertEqual(flag(base["argv"], "matrix-lr"), "0.013")
        self.assertEqual(base["user_config"]["matrix_lr"], 0.013)
        self.assertEqual(flag(base["argv"], "telemetry"), str(Path(plan["evidence_dir"]) / "base-metrics.jsonl"))
        self.assertEqual(flag(base["argv"], "telemetry-update-elements"), "64")
        self.assertEqual(base["user_config"]["telemetry_update_elements"], 64)
        self.assertEqual(flag(base["argv"], "consumed-max-steps"), "3")
        self.assertEqual(flag(base["argv"], "diagnostics-run-id"), plan["run_id"])
        self.assertNotIn("--telemetry", sft["argv"])
        with self.assertRaisesRegex(ValueError, "telemetry update_elements must be at most 4096"):
            render(manifest | {"pt": manifest["pt"] | {"observe": {"telemetry": {"start": 1, "steps": 2, "update_elements": 4097}}}})
        with self.assertRaisesRegex(ValueError, "matrix_lr must be finite and positive"):
            render(manifest | {"pt": manifest["pt"] | {"matrix_lr": float("inf")}})
        manifest["sft"]["device_batch_size"] = 3
        with self.assertRaisesRegex(ValueError, "accumulation"):
            render(manifest)

    def test_named_telemetry_is_forwarded_to_each_trainer_and_prices_the_observer(self):
        from scripts.diagnostics import spending

        pt_names = ["transformer.h.0.attn.c_q.weight", "transformer.h.0.mlp.c_proj.weight"]
        sft_names = ["lm_head.weight"]
        for kind, names in (("pt", pt_names), ("sft", sft_names)):
            self.manifest[kind]["observe"] = {"telemetry": {"start": 0, "steps": 1, "gradient_names": names}}
        plan = render(self.manifest)
        for stage, names in zip(plan["stages"], (pt_names, sft_names), strict=True):
            csv = ",".join(names)
            self.assertEqual(flag(stage["argv"], "telemetry-gradient-names"), csv)
            self.assertEqual(stage["user_config"]["telemetry_gradient_names"], csv)
        self.manifest["pt"]["observe"]["telemetry"]["gradient_names"] = ["transformer.h.0.attn.c_v.weight"]
        different = render(self.manifest)
        self.assertEqual(spending.plan_controls(plan), spending.plan_controls(different))
        self.assertNotEqual(spending._workload(plan), spending._workload(different))
        for invalid in ("lm_head.weight", [], [""], ["x,y"], [" x"], ["x\0"], ["x", "x"], [False]):
            with self.subTest(invalid=invalid):
                self.manifest["sft"]["observe"]["telemetry"]["gradient_names"] = invalid
                with self.assertRaisesRegex(ValueError, "telemetry gradient_names"):
                    render(self.manifest)

    def test_shared_depth_named_telemetry_resolves_only_physical_parameter_names(self):
        self.manifest["candidate"] = "C5"
        telemetry = {"start": 0, "steps": 1, "gradient_names": ["transformer.h.2.attn.c_proj.weight"]}
        for kind in ("pt", "sft"):
            self.manifest[kind]["observe"] = {"telemetry": telemetry.copy()}
        self.assertEqual(flag(render(self.manifest)["stages"][1]["argv"], "telemetry-gradient-names"),
                         "transformer.h.2.attn.c_proj.weight")
        self.manifest["sft"]["observe"]["telemetry"]["gradient_names"] = ["transformer.h.6.attn.c_proj.weight"]
        with self.assertRaisesRegex(ValueError, r"sft:.*unknown model parameters: transformer\.h\.6\.attn\.c_proj\.weight"):
            render(self.manifest)

    def test_model_qk_scale_must_fit_the_declared_layout(self):
        import torch

        with (patch("nanochat.gpt.COMPUTE_DTYPE", torch.float32),
              self.assertRaisesRegex(ValueError, r"qk_scale.*bfloat16")):
            render(self.manifest | {"model_treatment": {"qk_scale": 3.4e38}})

    def test_model_treatment_changes_the_pt_graph_without_changing_c0_shape_or_cost(self):
        stock = render(self.manifest)
        self.assertEqual({name: stock["model_config"][name] for name in ex.MODEL_TREATMENT_FIELDS},
                         dict(rope_base=100000.0, qk_norm=True, qk_scale=1.2, attn_output_init_std=0.0,
                              mlp_output_init_std=0.0, logit_softcap=15.0))
        treatment = dict(rope_base=None, qk_norm=False, qk_scale=1, attn_output_init_std=0.003,
                         mlp_output_init_std=0.005, logit_softcap=None)
        self.manifest["model_treatment"] = treatment
        plan = render(self.manifest)
        pt, sft = plan["stages"]
        self.assertEqual(plan["model_config"], stock["model_config"] | treatment)
        self.assertIs(type(plan["model_config"]["qk_scale"]), float)
        self.assertIn("--no-qk-norm", pt["argv"])
        for name, value in {"rope-base": "none", "qk-scale": "1.0", "attn-output-init-std": "0.003",
                            "mlp-output-init-std": "0.005", "logit-softcap": "none"}.items():
            self.assertEqual(flag(pt["argv"], name), value)
            self.assertNotIn("--" + name, sft["argv"])
        self.assertNotIn("--no-qk-norm", sft["argv"])
        self.assertEqual(sft["parent"], pt["checkpoint_id"])
        self.assertEqual(plan["planned_lineage_flops"], stock["planned_lineage_flops"])
        self.assertEqual(plan["flops_per_position"], stock["flops_per_position"])
        self.assertEqual(flag(pt["argv"], "weight-decay"), flag(stock["stages"][0]["argv"], "weight-decay"))

        self.assertEqual(plan["model_treatment"], treatment)
        treatment["rope_base"] = 10000
        another = render(self.manifest)
        self.assertEqual(flag(another["stages"][0]["argv"], "rope-base"), "10000.0")
        another["model_config"]["rope_base"] = 20000.0
        self.assertIsNone(plan["model_config"]["rope_base"])
        self.assertEqual(render(self.manifest)["model_config"]["rope_base"], 10000.0)

    def test_rejects_invalid_treatment_shape_or_values(self):
        invalid = (None, [], {"depth": 8}, {"rope_base": 0}, {"rope_base": "none"}, {"rope_base": True},
                   {"rope_base": [10000]}, {"qk_norm": 1}, {"qk_norm": None}, {"qk_scale": None}, {"qk_scale": 0},
                   {"attn_output_init_std": -0.1}, {"mlp_output_init_std": float("inf")},
                   {"logit_softcap": float("nan")}, {"logit_softcap": -1})
        for value in invalid:
            with self.subTest(value=value), self.assertRaises(ValueError):
                render(self.manifest | {"model_treatment": value})

    def test_pt_warmdown_override_changes_only_pt_schedule(self):
        control = render(self.manifest)
        probe = render(self.manifest | {"pt": self.manifest["pt"] | {"warmdown_ratio": 0.20}})
        base, sft = control["stages"]
        self.assertEqual(flag(base["argv"], "warmdown-ratio"), "0.65")
        argv = base["argv"].copy()
        argv[argv.index("--warmdown-ratio") + 1] = "0.2"
        changed_base = base | {"argv": argv, "user_config": base["user_config"] | {"warmdown_ratio": 0.20}}
        self.assertEqual(probe, control | {"stages": [changed_base, sft]})

    def test_pt_muon_ramp_override_preserves_the_comparison_budget(self):
        control = render(self.manifest)
        base, sft = control["stages"]
        for steps in (40, 0):
            with self.subTest(steps=steps):
                probe = render(self.manifest | {"pt": self.manifest["pt"] | {"muon_momentum_warmup_steps": steps}})
                probe_base, probe_sft = probe["stages"]
                self.assertEqual(flag(probe_base["argv"], "muon-momentum-warmup-steps"), str(steps))
                self.assertEqual(probe_base["user_config"]["muon_momentum_warmup_steps"], steps)
                self.assertEqual(probe["planned_lineage_flops"], control["planned_lineage_flops"])
                self.assertEqual(probe_base["positions"], base["positions"])
                self.assertEqual(probe_sft, sft)

    def test_default_muon_ramp_keeps_the_adamw_comparison_matched(self):
        manifest = self.manifest | {"sft": self.manifest["sft"] | {"load_optimizer": 0}}
        adamw = render(manifest | {"pt": manifest["pt"] | {
            "matrix_optimizer": "adamw", "matrix_lr": 0.002, "matrix_weight_decay": 0.01,
        }})
        adamw["runtime_layout"] = adamw["layout"]
        for override, matched in (({}, True), ({"muon_momentum_warmup_steps": 400}, True),
                                  ({"muon_momentum_warmup_steps": 40}, False)):
            muon = render(manifest | {"pt": manifest["pt"] | override})
            muon["runtime_layout"] = muon["layout"]
            with self.subTest(override=override):
                self.assertEqual(release._audit_train_controls(muon, adamw, 2), matched)

    def test_arena_pricing_uses_the_mini_graph_and_restricted_view(self):
        from nanochat.dataset import load_mixture
        from scripts.mini_views import prepare_views
        from tests.test_mini_views import conversations, write_parent

        self.manifest.pop("reference_checkpoint_id", None)
        self.manifest["selection_bound"] = False
        cache = Path(self.manifest["cache_dir"])
        lock = decision.read_object(ex.ROOT / ex.LOCK)
        v9 = lock["sft_mixture"]["spec"]
        pt_pins = {alias: write_parent(cache, alias, "pt", [f"example {i}" for i in range(64)], ["held out"])
                   for alias in lock["sources"]["pretrain"]}
        _, aliases = ex._sft_recipe({"recipe": "v9"}, lock)
        sft_pins = {alias: write_parent(cache, alias, "sft", conversations(i, 70), conversations(i, 2, 80))
                    for i, alias in enumerate(aliases)}
        lock["sources"] = {"pretrain": pt_pins, "sft": sft_pins}
        with patch.dict(os.environ, {"NANOCHAT_BASE_DIR": str(cache)}):
            mixture = load_mixture(str(ex.ROOT / ex.MIXTURE))
            path, pin = prepare_views(self.tmp / "view", pt_mixture=mixture, sft_mixture=v9, fingerprints=lock["sources"])
        manifest = self.manifest | {
            "mini": {"head_dim": 32, "pt_batch_size": 32, "pt_eval_tokens": 4096, "sft_eval_tokens": 4096,
                     "train_view": {"path": str(path), "sha256": pin}},
            "pt": {"tag": "arena_c0", "device_batch_size": 2, "steps": 512},
            "sft": self.manifest["sft"] | {"recipe": "v9-quarter", "steps": 24},
        }
        with patch.object(ex, "_recipe", return_value=lock):
            plan = render(manifest)
            c0, sft = plan["stages"]
            c8 = render(manifest | {"candidate": "C8", "pt": {"tag": "arena_c8", "device_batch_size": 2,
                                                            "cap_flops": c0["flops"]}})["stages"][0]
        self.assertEqual(plan["trainable_parameters"], 55_640_546)
        self.assertEqual(plan["flops_per_position"], 97_913_520)
        self.assertEqual((c0["positions"], sft["positions"]), (16_777_216, 786_432))
        self.assertEqual(c8["positions"], 720 * 32768)
        self.assertLess(c8["flops"], c0["flops"])
        self.assertAlmostEqual(float(flag(c0["argv"], "weight-decay")), 1.12)
        self.assertEqual(flag(c0["argv"], "muon-momentum-warmup-steps"), "40")
        self.assertEqual(flag(sft["argv"], "mixture"), v9)
        for stage in (c0, sft, c8):
            self.assertEqual(flag(stage["argv"], "train-view-sha256"), pin)
        with self.assertRaisesRegex(ValueError, "requires pinned mini replay"):
            ex._authorize(plan, "a" * 64, None, None, allow_downloads=False, isolated_offline=False)

    def _mini_replay_fixture(self):
        from nanochat.dataset import load_mixture
        from scripts.diagnostics import exposure
        from scripts.mini_views import prepare_views
        from tests.test_mini_views import ToyTokenizer, conversations, write_parent

        base = self.tmp / "arena cache"
        tok_dir = base / "tokenizer"
        tok_dir.mkdir(parents=True)
        tokenizer_pins = {}
        for filename, key in (("tokenizer.pkl", "tokenizer_sha256"), ("token_bytes.pt", "token_bytes_sha256")):
            path = tok_dir / filename
            path.write_bytes(filename.encode())
            tokenizer_pins[key] = ex.sha256(path)
        pt_mixture = self.tmp / "pt.json"
        write_json(pt_mixture, {"sources": {"pt_z": 7, "pt_a": 3}})
        sft_mixture = "toy_sft:1"
        fingerprints = {
            "pretrain": {alias: write_parent(base, alias, "pt", [f"{20 + i} {300 + offset}" for i in range(128)])
                         for offset, alias in enumerate(("pt_z", "pt_a"))},
            "sft": {"toy_sft": write_parent(base, "toy_sft", "sft", conversations(1, 80))},
        }
        with patch.dict(os.environ, {"NANOCHAT_BASE_DIR": str(base)}):
            view, view_pin = prepare_views(self.tmp / "view", pt_mixture=load_mixture(str(pt_mixture)),
                                           sft_mixture=sft_mixture, fingerprints=fingerprints, pt_exponent=1)
        plan = dict(action="train", cache_dir=str(base), evidence_dir=self.manifest["evidence_dir"],
                    run_id="paying-arm", source_revision=REVISION, layout={"world_size": 2},
                    model_config={"sequence_len": 8}, mini={}, mini_replay={}, stages=[], **tokenizer_pins)
        for stage, kind, mixture in (("base", "pretrain", str(pt_mixture)), ("sft", "sft", sft_mixture)):
            plan["stages"].append({
                "checkpoint_id": f"{stage}:arena_{stage}:2", "data": {kind: fingerprints[kind]}, "accumulation": 2,
                "user_config": dict(num_iterations=2, mixture=mixture, device_batch_size=1, train_view=str(view),
                                    train_view_sha256=view_pin,
                                    consumed_receipts=str(Path(plan["evidence_dir"]) / f"{stage}-consumed")),
            })

        def emit(kind, steps, *milestones):
            stage = "base" if kind == "pt" else "sft"
            args = SimpleNamespace(command=f"exposure-{kind}", stage=stage, run_id="other-arm-emitter",
                                   mixture=str(pt_mixture) if kind == "pt" else sft_mixture,
                                   horizon=steps, max_batches=steps * 2 + 1, milestone=milestones, start_batch=1,
                                   num_iterations=steps, resume_meta=None, seq_len=8, microbatch=1, world_size=2,
                                   accumulation=2, train_view=str(view), train_view_sha256=view_pin)
            with (patch.dict(os.environ, {"NANOCHAT_BASE_DIR": str(base)}),
                  patch.object(exposure, "source_revision", return_value=REVISION),
                  patch("nanochat.tokenizer.get_tokenizer", return_value=ToyTokenizer()),
                  patch("nanochat.tokenizer.get_token_bytes", return_value=SimpleNamespace(tolist=lambda: [1] * 512))):
                return exposure._run_exposure(args)

        def pin(kind, value):
            path = self.tmp / f"replay-{kind}.json"
            plan["mini_replay"][kind] = {"path": str(path), "sha256": write_json(path, value)}

        return plan, emit, pin

    def test_mini_pt_replay_shares_declared_prefix_with_exact_native_lookahead(self):
        plan, emit, pin = self._mini_replay_fixture()
        exact_pt, longest_pt, sft = emit("pt", 2), emit("pt", 3, 2), emit("sft", 2)
        pt, _ = plan["stages"]
        base = Path(plan["cache_dir"])
        pin("sft", sft)
        pin("pt", exact_pt)
        mixture, exact = ex._train_inputs(plan, self.manifest, ex.ROOT, base)
        self.assertEqual(mixture, [("pt_z", 0.7), ("pt_a", 0.3)])
        pin("pt", longest_pt)
        _, shared = ex._train_inputs(plan, self.manifest, ex.ROOT, base)
        self.assertEqual(shared, exact)
        longer_stage = pt | {"user_config": pt["user_config"] | {"num_iterations": 3}}
        with patch.dict(os.environ, {"NANOCHAT_BASE_DIR": str(base)}):
            _, _, longest = ex._mini_replay(plan, longer_stage, "pt", mixture, ex.ROOT)
        _, view, borrowed = shared["base"]
        for rank, (paid, lookahead) in borrowed.items():
            self.assertEqual(set(paid), {"1", "2", "3", "4"})
            self.assertEqual(lookahead, longest[rank][0]["5"])
            self.assertEqual(set(longest[rank][0]), {"1", "2", "3", "4", "5", "6"})

        directory = Path(pt["user_config"]["consumed_receipts"])
        directory.mkdir(parents=True)
        meta_sha = "b" * 64
        for rank, exact_rank in exact_pt["stream"]["per_rank"].items():
            batches = exact_rank["batch_digests"].copy()
            lookahead = batches.pop("5")
            receipt = dict(schema_version=1, basis="consumed", stage="base", start_step=0, completed_step=2,
                           rank=int(rank), layout=exact_pt["layout"], run_id=plan["run_id"], source_revision=REVISION,
                           checkpoint_meta_sha256=meta_sha, inputs_sha256=exact_pt["inputs_sha256"], train_view=view,
                           batch_digests=batches, lookahead_batch_digest=lookahead)
            path = directory / f"consumed_base_000002_rank{rank}.json"
            write_json(path, receipt)
        self.assertEqual(len(ex._consumed_pins(plan, pt, "base", 2, meta_sha, shared["base"])), 2)
        for change in ({"lookahead_batch_digest": dict(lookahead, y="0" * 64)},
                       {"batch_digests": batches | {"4": dict(batches["4"], x="0" * 64)}},
                       {"train_view": dict(view, sha256="0" * 64)}):
            with self.subTest(change=tuple(change)):
                write_json(path, receipt | change)
                with self.assertRaisesRegex(ValueError, "consumed tensors differ.*rank 1"):
                    ex._consumed_pins(plan, pt, "base", 2, meta_sha, shared["base"])

    def test_mini_replay_rejects_invalid_evidence_before_any_run(self):
        from scripts.diagnostics.exposure import _hash_json

        plan, emit, pin = self._mini_replay_fixture()
        pt, sft = emit("pt", 3, 2), emit("sft", 2)

        def rejects(kind, report, message, bad_pin=None):
            pin("pt", pt)
            pin("sft", sft)
            pin(kind, report)
            if bad_pin is not None:
                plan["mini_replay"][kind]["sha256"] = bad_pin
            with (patch.object(ex, "_authorize", return_value={"scope": ex.APPROVAL_SCOPE}),
                  patch.object(ex, "_source_gate"), patch.object(ex, "_environment", return_value={}),
                  patch.object(ex, "_run") as run, self.assertRaisesRegex(ValueError, message)):
                ex.execute(plan, self.manifest, "a" * 64, None, None)
            run.assert_not_called()
            self.assertFalse(Path(plan["evidence_dir"]).exists())

        def rank_one(receipt):
            return receipt["stream"]["per_rank"]["1"]

        for replacement in ("01", "999"):
            with self.subTest(replacement=replacement):
                wrong = deepcopy(pt)
                b = rank_one(wrong)["batch_digests"]
                b[replacement] = b.pop("1")
                rejects("pt", wrong, "rank 1, batch 1")
        wrong = deepcopy(pt)
        rank_one(wrong)["batch_digests"]["5"]["y"] = "not a hash"
        rejects("pt", wrong, "rank 1, batch 5")
        wrong = deepcopy(sft)
        rank_one(wrong)["batch_digests"]["2"]["mask"] = None
        rejects("sft", wrong, "rank 1, batch 2")
        wrong = deepcopy(pt)
        del wrong["stream"]["horizons"]["2"]
        rejects("pt", wrong, "milestone at step 2")
        wrong = deepcopy(pt)
        del rank_one(wrong)["horizons"]["2"]
        rejects("pt", wrong, "milestone on rank 1 at step 2")

        rejects("pt", pt, "missing SHA-256 pin", bad_pin="not a hash")
        rejects("pt", pt, "digest mismatch", bad_pin="0" * 64)
        rejects("pt", pt | {"inputs_sha256": "0" * 64}, "exact input descriptor")
        for change in ({"mixture": list(reversed(pt["inputs"]["mixture"]))},
                       {"mixture": [["pt_z", 0.6], ["pt_a", 0.4]]},
                       {"sources": pt["inputs"]["sources"] | {
                           "pt_z": pt["inputs"]["sources"]["pt_z"] | {"manifest_sha256": "0" * 64}}},
                       {"tokenizer_sha256": "0" * 64}):
            with self.subTest(descriptor_field=tuple(change)):
                inputs = pt["inputs"] | change
                rejects("pt", pt | {"inputs": inputs, "inputs_sha256": _hash_json(inputs)}, "exact input descriptor")

        rejects("sft", emit("sft", 3, 2), "exact training cap")
        for change in ({"first_stop_flag_batch": 3},
                       {"terminal_state": rank_one(sft)["terminal_state"] | {"approx_progress": 5 / 6}}):
            wrong = deepcopy(sft)
            rank_one(wrong).update(change)
            rejects("sft", wrong, "wrong native stop or cap progress on rank 1")

    def test_pt_muon_ramp_requires_nonnegative_integer_and_muon(self):
        for value in (-1, True, 40.0, None):
            manifest = self.manifest | {"pt": self.manifest["pt"] | {"muon_momentum_warmup_steps": value}}
            with self.subTest(value=value), self.assertRaisesRegex(ValueError, "must be an integer >= 0"):
                render(manifest)
        manifest = self.manifest | {"pt": self.manifest["pt"] | {"matrix_optimizer": "adamw", "muon_momentum_warmup_steps": 40}}
        with self.assertRaisesRegex(ValueError, "only for Muon PT"):
            render(manifest)

    def test_muon_momentum_at_ramp_and_cooldown_boundaries(self):
        # 512 updates, 65% cooldown: the short ramp reaches the plateau before
        # cooldown, and the legacy ramp still follows its original branch order.
        for steps, expected in (
            (40, {0: 0.85, 20: 0.91, 40: 0.97, 179: 0.97, 399: 0.92375375, 400: 0.92354354}),
            (400, {399: 0.9697, 400: 0.92354354}),
            (0, {0: 0.97, 179: 0.97, 400: 0.92354354}),
        ):
            for step, value in expected.items():
                with self.subTest(steps=steps, step=step):
                    self.assertAlmostEqual(muon_momentum(step, steps, 179, 333), value)
        self.assertAlmostEqual(muon_momentum(511, 40, 512, 0), 0.97)

    def test_sft_initial_lr_override_changes_only_sft_schedule(self):
        control = render(self.manifest)
        probe = render(self.manifest | {"sft": self.manifest["sft"] | {"init_lr_frac": 0.4}})
        base, sft = control["stages"]
        self.assertEqual(flag(sft["argv"], "init-lr-frac"), "0.8")
        argv = sft["argv"].copy()
        argv[argv.index("--init-lr-frac") + 1] = "0.4"
        changed_sft = sft | {"argv": argv, "user_config": sft["user_config"] | {"init_lr_frac": 0.4}}
        self.assertEqual(probe, control | {"stages": [base, changed_sft]})

    def test_schedule_fraction_domains_are_finite_and_numeric(self):
        for key, field in (("pt", "warmdown_ratio"), ("sft", "init_lr_frac")):
            for value in (True, "0.2", -0.01, 1.01, float("inf"), float("nan")):
                with self.subTest(stage=key, field=field, value=value):
                    with self.assertRaisesRegex(ValueError, rf"{key}\.{field} must be a finite number"):
                        render(self.manifest | {key: self.manifest[key] | {field: value}})
        with self.assertRaisesRegex(ValueError, r"sft\.init_lr_frac must be a finite number"):
            render(self.manifest | {"sft": self.manifest["sft"] | {"init_lr_frac": 0}})

    def test_local_window_same_position_plan_blocks_sdpa_training(self):
        pt = {"tag": self.manifest["pt"]["tag"], "device_batch_size": 2, "steps": 616}
        plan = render(self.manifest | {"candidate": "C10", "pt": pt})
        base, sft = plan["stages"]
        self.assertEqual(base["positions"], 322_961_408)
        self.assertEqual(base["flops"], 229_378_100_306_116_608)
        self.assertEqual(sft["flops"], 2_955_663_427_239_936)
        with self.assertRaisesRegex(ValueError, "C10 training requires native window backend FA3"):
            ex.execute(plan, self.manifest, "a" * 64, None, None)

    def test_c10_requires_pinned_fa3_window_receipt_on_observed_hardware(self):
        manifest = self.manifest | {"candidate": "C10", "layout": self.manifest["layout"] | {"backend": "FA3"}}
        plan = render(manifest)
        approval, qualification = self.tmp / "approval.json", self.tmp / "native-window.json"
        manifest_sha = "a" * 64
        doc = dict(schema_version=1, scope="operator_attested_independent_launch_review", manifest_sha256=manifest_sha,
                   operator="Operator", reviewer="Independent reviewer", basis="Synthetic receipt test only",
                   checks=dict.fromkeys(ex.APPROVAL_CHECKS["train"], True), occupied_gpu_seconds=1, release_reserve_gpu_seconds=1)
        layout = dict(device_type="cuda", dtype="torch.bfloat16", backend="FA3", world_size=1,
                      batch_size=256, device="fixture CUDA", torch_version="fixture torch")
        receipt = dict(schema_version=1, tool="fa3-window", scope="native_fa3_c10_synthetic_window_launch_qualification",
                       status="ok", source_revision=REVISION, config=plan["model_config"], layout=layout,
                       fa3_kernel_sha256="f" * 64,
                       checks=dict.fromkeys(("training", "prefill", "ordinary_decode", "ragged_decode"), True))

        def execute():
            ex.execute(plan, manifest, manifest_sha, approval, write_json(approval, doc))

        with self.assertRaisesRegex(ValueError, "fa3_window"):
            execute()
        doc["fa3_window"] = {"path": qualification.name, "sha256": "b" * 64}
        write_json(qualification, receipt)
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            execute()
        for updates in ({"source_revision": "c" * 40},
                        {"config": plan["model_config"] | {"window_pattern": "L"}},
                        {"status": "partial"},
                        {"layout": layout | {"backend": "PyTorch SDPA"}},
                        {"fa3_kernel_sha256": None},
                        {"checks": receipt["checks"] | {"ragged_decode": False}}):
            with self.subTest(updates=updates):
                doc["fa3_window"]["sha256"] = write_json(qualification, receipt | updates)
                with self.assertRaisesRegex(ValueError, "successful native BF16 FA3 window qualification"):
                    execute()

        doc["fa3_window"]["sha256"] = write_json(qualification, receipt)
        with patch.object(ex, "_source_gate"), patch.object(ex, "_tokenizer"), \
                patch.object(ex, "_runtime_gate", return_value=(layout | {"device": "wrong CUDA"}, "f" * 64)), \
                patch.object(ex, "_run") as run:
            with self.assertRaisesRegex(ValueError, "hardware or runtime layout differs"):
                execute()
            run.assert_not_called()
        plan["evidence_dir"] = str(self.tmp / "wrong-kernel")
        with patch.object(ex, "_source_gate"), patch.object(ex, "_tokenizer"), \
                patch.object(ex, "_runtime_gate", return_value=(layout, "e" * 64)), patch.object(ex, "_run") as run:
            with self.assertRaisesRegex(ValueError, "loaded FA3 kernel differs"):
                execute()
            run.assert_not_called()
        plan["evidence_dir"] = str(self.tmp / "accepted")
        with patch.object(ex, "_source_gate"), patch.object(ex, "_tokenizer"), \
                patch.object(ex, "_runtime_gate", return_value=(layout, "f" * 64)), \
                patch.object(ex, "_train_action", return_value=[]) as train:
            result = ex.execute(plan, manifest, manifest_sha, approval, write_json(approval, doc))
            self.assertEqual(result["fa3_kernel_sha256"], "f" * 64)
            self.assertEqual(result["runtime_layout"], layout)
            train.assert_called_once()

    def test_adamw_pt_is_explicit_and_requires_fresh_sft(self):
        pt = self.manifest["pt"] | {"matrix_optimizer": "adamw", "matrix_weight_decay": 0.1, "matrix_lr": 0.0006}
        sft = self.manifest["sft"] | {"load_optimizer": 0}
        manifest = self.manifest | {"pt": pt, "sft": sft}
        plan = render(manifest)
        base, stage = plan["stages"]
        for name, value in (("matrix_optimizer", "adamw"), ("matrix_weight_decay", 0.1), ("matrix_lr", 0.0006)):
            self.assertEqual(flag(base["argv"], name.replace("_", "-")), str(value))
            self.assertEqual(base["user_config"][name], value)
        self.assertNotIn("--weight-decay", base["argv"])
        self.assertNotIn("weight_decay", base["user_config"])
        self.assertNotIn("--matrix-optimizer", stage["argv"])
        self.assertEqual(flag(stage["argv"], "load-optimizer"), "0")
        self._assert_sft_lrs(stage)
        self.assertEqual(plan["planned_lineage_flops"], 253_144_686_886_649_856)
        with self.assertRaisesRegex(ValueError, "requires fresh SFT optimizer"):
            render(manifest | {"sft": self.manifest["sft"]})
        for key, error in (("matrix_lr", "explicit pt.matrix_lr"), ("matrix_weight_decay", "finite nonnegative")):
            with self.subTest(missing=key), self.assertRaisesRegex(ValueError, error):
                render(manifest | {"pt": {name: value for name, value in pt.items() if name != key}})
        with self.assertRaisesRegex(ValueError, "only for AdamW PT"):
            render(manifest | {"pt": pt | {"matrix_optimizer": "muon"}})

    def test_pt_cap_is_not_silently_reduced_to_fit_lineage(self):
        with self.assertRaisesRegex(ValueError, "planned PT/SFT exceeds strict lineage cap"):
            render(self.manifest | {"lineage_cap_flops": 10**17})

    def test_manifest_rejects_ambiguous_or_unpinned_config(self):
        cases = (
            ("lineage_cap_flops", 3e18, "integer"),
            ("lineage_cap_flops", 3 * 10**18 + 1, "strict course cap"),
            ("lock_sha256", "0" * 64, "active focused recipe"),
            ("source_revision", "f" * 40, "checkout"),
            ("seed", True, "torch initialization integer"),
            ("cache_dir", "runs/cache", "remain separate"),
        )
        for field, value, message in cases:
            with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, message):
                render(self.manifest | {field: value})

    def test_fresh_cache_commands_and_separate_authorization(self):
        manifest = {k: self.manifest[k] for k in (*ex.COMMON, "source_revision")}
        manifest.update(action="prepare", workers=3, prepare_rl=True)
        plan = render(manifest)
        commands = plan["commands"]
        self.assertEqual(list(commands), ["fineweb", "tokenizer", "election", "remaining", "fixed_rl_inputs"])
        self.assertEqual(flag(commands["fineweb"], "only"), "fineweb")
        self.assertEqual(commands["election"][3], "catalog_pt_code_election")
        self.assertNotIn("fineweb", flag(commands["remaining"], "only").split(","))
        self.assertIn("--rl", commands["fixed_rl_inputs"])
        with self.assertRaisesRegex(ValueError, "allow-downloads"):
            ex.execute(plan, manifest, "a" * 64, None, None)

        manifest_sha = "a" * 64
        approval = self.tmp / "prepare-approval.json"
        pin = write_json(approval, dict(
            schema_version=1, scope=ex.APPROVAL_SCOPE, manifest_sha256=manifest_sha,
            operator="Operator", reviewer="Reviewer", basis="Synthetic cache preparation",
            checks=dict.fromkeys(ex.APPROVAL_CHECKS["prepare"], True),
            occupied_gpu_seconds=0, release_reserve_gpu_seconds=0,
        ))

        def prepare_child(_root, _env, argv, _log):
            if argv == commands["remaining"]:
                write_built_sources(Path(plan["cache_dir"]), plan["data"])
            return 0

        with patch.object(ex, "_source_gate"), patch.object(ex, "_tokenizer"), \
                patch.object(ex, "_run", side_effect=prepare_child) as run, \
                patch.object(ex, "_fixed_rl_manifest_pins", return_value={"gsm8k": "e" * 64}) as fixed_rl:
            result = ex.execute(plan, manifest, manifest_sha, approval, pin, allow_downloads=True)
        self.assertEqual([call.args[2] for call in run.call_args_list], list(commands.values()))
        self.assertEqual(result["phase_elapsed_seconds"], dict.fromkeys(commands, 0))
        self.assertEqual(result["prepared_rl_source_fingerprints"], fixed_rl.return_value)
        fixed_rl.assert_called_once()
        self.assertEqual(decision.read_object(Path(plan["cache_dir"]) / ".focused-preparation.json"),
                         {"manifest_sha256": manifest_sha})

    def test_prepare_does_not_publish_completion_for_missing_or_stale_manifest_metadata(self):
        manifest = {k: self.manifest[k] for k in (*ex.COMMON, "source_revision")}
        manifest.update(action="prepare", workers=1, prepare_rl=False)
        for change, reason in (("missing", "missing built source manifest"), ("stale", "built source fingerprint differs")):
            with self.subTest(change=change):
                spec = manifest | {"cache_dir": str(self.tmp / f"cache-{change}"),
                                   "evidence_dir": str(self.tmp / f"evidence-{change}")}
                plan = render(spec)
                base, evidence = (Path(plan[key]) for key in ("cache_dir", "evidence_dir"))

                def prepare_child(_root, _env, argv, _log):
                    if argv == plan["commands"]["remaining"]:
                        pins = deepcopy(plan["data"])
                        if change == "missing":
                            del pins["pretrain"]["fineweb"]
                        else:
                            pins["sft"][next(iter(pins["sft"]))] = "0" * 64
                        write_built_sources(base, pins)
                    return 0

                with (patch.object(ex, "_authorize", return_value={"scope": ex.APPROVAL_SCOPE}),
                      patch.object(ex, "_source_gate"), patch.object(ex, "_tokenizer"),
                      patch.object(ex, "_run", side_effect=prepare_child) as run,
                      self.assertRaisesRegex(ValueError, reason)):
                    ex.execute(plan, spec, "a" * 64, None, None, allow_downloads=True)
                self.assertEqual(run.call_count, len(plan["commands"]))
                self.assertTrue((evidence / "attempt.json").is_file())
                self.assertFalse((evidence / "result.json").exists())

    def test_authorize_requires_manifest_bound_independent_review(self):
        plan = render(self.manifest)
        manifest_sha = "a" * 64
        approval = self.tmp / "review.json"
        doc = dict(schema_version=1, scope="operator_attested_independent_launch_review", manifest_sha256=manifest_sha,
                   operator="Operator A", reviewer="Independent reviewer B", basis="Synthetic unit test only",
                   checks=dict.fromkeys(ex.APPROVAL_CHECKS["train"], True), occupied_gpu_seconds=1, release_reserve_gpu_seconds=1)
        pin = write_json(approval, doc)

        def validate(*, digest=manifest_sha, key=pin):
            return ex._authorize(plan, digest, approval, key, allow_downloads=False, isolated_offline=False)

        self.assertEqual(validate(), doc)
        no_reserve = doc | {"release_reserve_gpu_seconds": None}
        with self.assertRaisesRegex(ValueError, "release_reserve_gpu_seconds must be an integer"):
            validate(key=write_json(approval, no_reserve))
        self.assertEqual(write_json(approval, doc), pin)
        with self.assertRaisesRegex(ValueError, "exact manifest"):
            validate(digest="d" * 64)
        doc["reviewer"] = "operator a"
        changed_pin = write_json(approval, doc)
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            validate()
        with self.assertRaisesRegex(ValueError, "independent"):
            validate(key=changed_pin)
        plan["source_revision_pinned"] = False
        with self.assertRaisesRegex(ValueError, "explicit source_revision"):
            validate()

    def test_exploration_approval_requires_explicit_nonselection_and_local_budget(self):
        manifest = deepcopy(self.manifest)
        manifest["selection_bound"] = False
        manifest["pt"]["observe"] = {"consumed_max_steps": 616}
        manifest["sft"]["observe"] = {"consumed_max_steps": 127}
        plan = render(manifest)
        self.assertFalse(plan["selection_bound"])
        self.assertEqual(plan["reference_checkpoint_id"], manifest["reference_checkpoint_id"])
        self.assertEqual([flag(stage["argv"], "consumed-max-steps") for stage in plan["stages"]], ["616", "127"])
        manifest_sha = "a" * 64
        approval = self.tmp / "exploration-approval.json"
        checks = (ex.APPROVAL_CHECKS["train"] - {"occupied_time_and_release_reserve"}) | {"occupied_local_time"}
        receipt = dict(schema_version=1, scope="operator_attested_independent_development_exploration",
                       manifest_sha256=manifest_sha, operator="Operator", reviewer="Independent reviewer",
                       basis="Synthetic local development-only evidence", checks=dict.fromkeys(checks, True),
                       occupied_gpu_seconds=7, release_reserve_gpu_seconds=None)

        def authorize(draft, document=receipt):
            return ex._authorize(draft, manifest_sha, approval, write_json(approval, document), allow_downloads=False,
                                 isolated_offline=draft["action"] in ("rl", "evaluate"))

        self.assertEqual(authorize(plan), receipt)
        implicit = {k: v for k, v in manifest.items() if k not in {"selection_bound", "reference_checkpoint_id"}}
        self.assertFalse(render(implicit)["selection_bound"])
        for draft in (render(self.manifest), render(implicit), *(plan | {"action": action}
                     for action in ("sft", "rl", "evaluate"))):
            with self.assertRaisesRegex(ValueError, "train manifest with explicit selection_bound=false"):
                authorize(draft)
        for update, message in (({"occupied_gpu_seconds": 0}, "occupied_gpu_seconds must be an integer >= 1"),
                                ({"release_reserve_gpu_seconds": 0}, "requires null release_reserve_gpu_seconds"),
                                ({"checks": dict.fromkeys(ex.APPROVAL_CHECKS["train"], True)}, "checks are incomplete"),
                                ({"manifest_sha256": "e" * 64}, "exact manifest bytes"),
                                ({"reviewer": "operator"}, "independent launch review")):
            with self.subTest(update=update), self.assertRaisesRegex(ValueError, message):
                authorize(plan, receipt | update)

        approval_sha = write_json(approval, receipt)
        with self.assertRaisesRegex(ValueError, "opt-out differs from the approved manifest"):
            ex.execute(plan, self.manifest, manifest_sha, approval, approval_sha)
        with patch.object(ex, "_source_gate"), patch.object(ex, "_tokenizer"), \
                patch.object(ex, "_runtime_gate", return_value=({}, None)), patch.object(ex, "_train_action", return_value=[]):
            result = ex.execute(plan, manifest, manifest_sha, approval, approval_sha)
        attempt = decision.read_object(Path(plan["evidence_dir"]) / "attempt.json")
        self.assertEqual(attempt["approval"], receipt)
        self.assertEqual(result["approval_scope"], receipt["scope"])
        self.assertEqual(attempt["approval_sha256"], result["approval_sha256"])
        self.assertEqual(result["approval_sha256"], approval_sha)
        self.assertFalse(result["selection_bound"])

    def test_gpu_train_and_sft_need_no_raw_archives_or_dataset_scan(self):
        base = Path(self.manifest["cache_dir"])
        train_spec = self.manifest | {"selection_bound": False}
        train = render(train_spec)
        weights = decision.read_object(ex.ROOT / ex.MIXTURE)["sources"]
        total_weight = sum(weights.values())
        mixture = {name: weight / total_weight for name, weight in weights.items()}
        for stage in train["stages"]:
            write_built_sources(base, stage["data"])
        complement = base / "data" / "sft" / ex.COMPLEMENT / "manifest.json"
        count = 12345
        write_json(complement, decision.read_object(complement) | {"counts": {"train": count}})
        tokenizer = base / "tokenizer"
        tokenizer.mkdir()
        (tokenizer / "tokenizer.pkl").write_bytes(b"fixture tokenizer")
        (tokenizer / "token_bytes.pt").write_bytes(b"fixture token bytes")
        approval = self.tmp / "approval.json"
        layout = dict(device_type="cuda", dtype="torch.bfloat16", backend="PyTorch SDPA", world_size=1)

        def reject_checkpoint_reads(opener):
            def guarded(path, mode="r", *args, **kwargs):
                if isinstance(path, (str, os.PathLike)) and ("r" in mode or "+" in mode):
                    name = Path(path).name
                    if name.endswith(".pt") and name.startswith(("model_", "optim_")):
                        self.fail(f"runner reads a checkpoint payload for evidence: {path}")
                return opener(path, mode, *args, **kwargs)
            return guarded

        def launch(plan, spec):
            evidence = Path(plan["evidence_dir"])
            plan.update(tokenizer_sha256=ex.sha256(tokenizer / "tokenizer.pkl"),
                        token_bytes_sha256=ex.sha256(tokenizer / "token_bytes.pt"))
            manifest_sha = write_json(self.tmp / "manifest.json", spec)
            approval_pin = write_json(approval, dict(
                schema_version=1, scope=ex.APPROVAL_SCOPE, manifest_sha256=manifest_sha,
                operator="Operator", reviewer="Reviewer", basis="Synthetic CUDA launch contract",
                checks=dict.fromkeys(ex.APPROVAL_CHECKS[plan["action"]], True),
                occupied_gpu_seconds=1, release_reserve_gpu_seconds=1,
            ))
            stages = plan["stages"]
            pending = iter(stages)
            ledger = []
            if "parent" in plan:
                parent = decision.read_object(Path(plan["parent"]["metadata_file"]))
                ledger.extend(parent["compute_ledger"]["stages"])

            def child(_root, env, argv, log):
                self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "0")
                self.assertEqual(env["NANOCHAT_DTYPE"], "bfloat16")
                self.assertEqual(env["NANOCHAT_BASE_DIR"], str(base))
                if log == evidence / "runtime-layout.log":
                    self.assertEqual(argv[-2:], ["cuda", "1"])
                    write_json(log, {"layout": layout, "fa3_kernel_sha256": None})
                    return 0.25
                stage = next(pending)
                self.assertEqual(argv, stage["argv"])
                self.assertEqual(flag(argv, "device-type"), "cuda")
                kind, tag, step = ex._identity(stage["checkpoint_id"])
                self.assertEqual(log, evidence / f"{kind}.log")
                config = stage["user_config"]
                tail = dict(step=step, stage="base_train" if kind == "base" else "sft", model_tag=tag,
                            flops=stage["flops"], tokens=stage["positions"], data=stage["data"])
                if kind == "base":
                    config = config | {"resume_from_step": -1, "fp8": False}
                    tail["mixture"] = mixture
                else:
                    tail.update(parent=stage["parent"], mixture=config["mixture"])
                ledger.append(tail)
                model, meta = ex._checkpoint_paths(base, stage["checkpoint_id"])
                model.write_bytes(f"fixture {tag}".encode())
                model.with_name(f"optim_{step:06d}_rank0.pt").write_bytes(b"fixture optimizer shard")
                write_json(meta, dict(step=step, model_config=plan["model_config"],
                                      max_seq_len=ex._stage_seq_len(plan, config), batch_size=config["batch_size"],
                                      device_batch_size=config["device_batch_size"], total_batch_size=stage["positions"] // step,
                                      user_config=config, compute_ledger=dict(stages=ledger, train_flops=sum(s["flops"] for s in ledger))))
                log.write_text("Loaded optimizer state from pretrained checkpoint" if config.get("load_optimizer") else "")
                return 0.25

            with (patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "0"}), patch.object(ex, "_source_gate"),
                  patch("builtins.open", reject_checkpoint_reads(open)),
                  patch("io.open", reject_checkpoint_reads(io.open)),
                  patch.object(ex, "_run", side_effect=child) as run):
                result = ex.execute(plan, spec, manifest_sha, approval, approval_pin)
            self.assertEqual(run.call_count, 1 + len(stages))
            self.assertEqual(result["layout"], spec["layout"])
            self.assertEqual(result["runtime_layout"], layout)
            self.assertEqual(set(result["phase_elapsed_seconds"]), {ex._identity(s["checkpoint_id"])[0] for s in stages})
            self.assertFalse((evidence / "recipe.json").exists())
            self.assertEqual(len(result["checkpoints"]), len(stages))
            for stage, record in zip(stages, result["checkpoints"], strict=True):
                self.assertEqual(record["checkpoint_id"], stage["checkpoint_id"])
                model, meta = ex._checkpoint_paths(base, record["checkpoint_id"])
                self.assertTrue(model.is_file())
                self.assertEqual(record["metadata_sha256"], ex.sha256(meta))
            self.assertEqual(result["checkpoints"][-1]["lineage_flops"], plan["planned_lineage_flops"])
            return result

        train_result = launch(train, train_spec)
        parent = train_result["checkpoints"][-1]
        result_path = Path(train["evidence_dir"]) / "result.json"
        fork = {k: self.manifest[k] for k in (*ex.COMMON, *ex.LINEAGE, "source_revision")}
        fork.update(action="sft", evidence_dir=str(self.tmp / "SFT fork"), reference_checkpoint_id=parent["checkpoint_id"],
                    selection_bound=False, parent={k: parent[k] for k in ex.CHECKPOINT_BINDING} |
                    {"result": {"path": str(result_path), "sha256": ex.sha256(result_path)}},
                    sft=dict(tag="extra_sft", recipe="expansion", complement_train_count=count,
                             device_batch_size=2, load_optimizer=1, steps=1))
        fork_plan = render(fork)
        parent_model, _ = ex._checkpoint_paths(base, parent["checkpoint_id"])
        step = ex._identity(parent["checkpoint_id"])[2]
        shard = parent_model.with_name(f"optim_{step:06d}_rank0.pt")
        unexpected = shard.with_name(f"optim_{step:06d}_rank1.pt")
        for replacement in (unexpected, shard.with_suffix(".bak")):
            with self.subTest(shard=replacement.name):
                shard.rename(replacement)
                try:
                    with (patch.object(ex, "_run") as run,
                          self.assertRaisesRegex(ValueError, "wrong optimizer shard roster")):
                        ex._train_action(fork_plan, fork, ex.ROOT, {}, base, Path(fork_plan["evidence_dir"]), {})
                    run.assert_not_called()
                finally:
                    replacement.rename(shard)
        result = launch(fork_plan, fork)
        self.assertEqual(result["checkpoints"][0]["warm_start"], {"requested": True, "rank_zero_reported_load": True})
        self.assertFalse((base / "raw").exists())
        self.assertFalse((base / "task_data").exists())

    def test_missing_or_stale_planned_source_stops_both_trainers_before_launch(self):
        plan = render(self.manifest)
        base, evidence = (Path(plan[key]) for key in ("cache_dir", "evidence_dir"))
        for stage in plan["stages"]:
            (kind, pins), = stage["data"].items()
            source = next(iter(pins))
            for change, reason in (("missing", "missing built source manifest"), ("stale", "built source fingerprint differs")):
                with self.subTest(kind=kind, change=change):
                    directory = base / "data" if kind == "pretrain" else base / "data" / kind
                    path = directory / source / "manifest.json"
                    for planned in plan["stages"]:
                        write_built_sources(base, planned["data"])
                    if change == "missing":
                        path.unlink()
                    else:
                        write_json(path, {"fingerprint": "0" * 64})
                    with (patch.object(ex, "_run") as run, self.assertRaisesRegex(ValueError, reason)):
                        ex._train_action(plan, self.manifest, ex.ROOT, {}, base, evidence, {})
                    run.assert_not_called()

    def _pinned_checkpoint(self, *, kind="sft", matrix_optimizer="muon"):
        """Make a synthetic checkpoint reference for render and provenance rejection tests."""
        plan = render(self.manifest)
        stage = plan["stages"][0 if kind == "base" else 1]
        base = Path(plan["cache_dir"])
        model, meta = ex._checkpoint_paths(base, stage["checkpoint_id"])
        model.parent.mkdir(parents=True)
        model.write_bytes(b"synthetic-not-a-real-checkpoint")
        _, tag, step = ex._identity(stage["checkpoint_id"])
        lineage = stage["flops"] if kind == "base" else plan["planned_lineage_flops"]
        write_json(meta, {"step": step, "model_config": plan["model_config"], "matrix_optimizer": matrix_optimizer,
                          "compute_ledger": {"train_flops": lineage, "stages": [
                              {"stage": "base_train" if kind == "base" else "sft", "step": step, "model_tag": tag},
                          ]}})
        pins = dict(checkpoint_id=stage["checkpoint_id"], metadata_sha256=ex.sha256(meta))
        result = self.tmp / "synthetic-result.json"
        receipt = {k: plan[k] for k in ("schema_version", "run_id", "source_revision", "action", "lock_sha256",
                                       "cache_dir", "candidate", "seed", "model_config", "layout")}
        receipt.update(scope="completed_explicit_experiment_launch", checkpoints=[pins | {"lineage_flops": lineage}])
        return pins | {"result": {"path": str(result), "sha256": write_json(result, receipt)}}

    def _development_evaluation(self, checkpoint):
        suite = self.tmp / "only development; no shell"
        suite.mkdir()
        panel, bodies = decision.build_partitions(ex.ROOT / ex.RELEASED)
        for name, body in bodies["development"].items():
            (suite / name).write_bytes(body)
        evaluation = {k: self.manifest[k] for k in (*ex.COMMON, "source_revision", "layout")}
        evaluation.update(action="evaluate", checkpoint=checkpoint, development={
            "path": str(suite), "panel_sha256": panel["panels"]["development"]["panel_sha256"],
        })
        return evaluation, panel

    def test_development_mapping_and_artifact_drift(self):
        checkpoint = self._pinned_checkpoint()
        evaluation, panel = self._development_evaluation(checkpoint)
        strata = self.tmp / "pinned strata prerun.json"
        prerun_sha = write_json(strata, {"fixture": "the native command validates its contents"})
        evaluation["strata_prerun"] = {"path": str(strata), "sha256": prerun_sha}
        plan = render(evaluation)
        command = plan["commands"]["official"]
        self.assertEqual(flag(command, "panel"), "development")
        self.assertEqual(flag(command, "suite"), evaluation["development"]["path"])
        self.assertEqual(flag(command, "model"), checkpoint["checkpoint_id"])
        self.assertEqual(flag(command, "run-id"), self.manifest["run_id"])
        self.assertEqual(flag(command, "strata-prerun"), str(strata))
        self.assertEqual(flag(command, "strata-prerun-sha256"), prerun_sha)
        self.assertNotIn("--expect-checkpoint-sha256", command)
        self.assertEqual(flag(command, "expect-metadata-sha256"), checkpoint["metadata_sha256"])
        self.assertEqual(flag(command, "expect-tokenizer-sha256"), plan["tokenizer_sha256"])
        self.assertEqual(flag(command, "expect-token-bytes-sha256"), plan["token_bytes_sha256"])
        self.assertEqual(flag(command, "expect-dtype"), "torch.bfloat16")
        self.assertEqual(flag(command, "expect-backend"), "PyTorch SDPA")
        self.assertEqual(flag(command, "device-type"), "cuda")
        self.assertEqual(flag(command, "world-size"), "1")
        with self.assertRaisesRegex(ValueError, "originating checkpoint"):
            render(evaluation | {"run_id": "different-origin"})
        self.assertNotIn("--execute", command)
        self.assertNotIn("--isolated-offline", command)
        with self.assertRaisesRegex(ValueError, "isolated-offline"):
            ex.execute(plan, evaluation, "a" * 64, None, None)
        evaluation["development"]["panel_sha256"] = panel["panels"]["audit"]["panel_sha256"]
        with self.assertRaisesRegex(ValueError, "development-only"):
            render(evaluation)
        evaluation["development"]["panel_sha256"] = panel["panels"]["development"]["panel_sha256"]
        result = Path(checkpoint["result"]["path"])
        receipt = decision.read_object(result)
        receipt["scope"] = "synthetic_diagnostic_only"
        checkpoint["result"]["sha256"] = write_json(result, receipt)
        with self.assertRaisesRegex(ValueError, "completed pinned launch"):
            render(evaluation)
        receipt["scope"] = "completed_explicit_experiment_launch"
        checkpoint["result"]["sha256"] = write_json(result, receipt)
        _, meta = ex._checkpoint_paths(Path(self.manifest["cache_dir"]), checkpoint["checkpoint_id"])
        meta.write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            render(evaluation)

    def test_development_execution_uses_one_native_capture_and_binds_its_layout(self):
        evaluation, _ = self._development_evaluation(self._pinned_checkpoint())
        manifest_sha = "a" * 64
        approval = self.tmp / "approval.json"
        approval_sha = write_json(approval, dict(
            schema_version=1, scope="operator_attested_independent_launch_review", manifest_sha256=manifest_sha,
            operator="Operator", reviewer="Reviewer", basis="Synthetic receipt test only",
            checks=dict.fromkeys(ex.APPROVAL_CHECKS["evaluate"], True),
            occupied_gpu_seconds=1, release_reserve_gpu_seconds=1,
        ))
        observed = dict(device_type="cuda", dtype="torch.bfloat16", backend="PyTorch SDPA", world_size=1,
                        batch_size=256, device="fixture CUDA", torch_version="fixture torch")
        for layout in (observed, observed | {"backend": "FA3"}):
            with self.subTest(layout=layout):
                plan = render(evaluation | {"evidence_dir": str(self.tmp / layout["backend"])})
                evidence = Path(plan["evidence_dir"])
                checkpoint = plan["checkpoint"]
                snapshot = {name: {"sha256": plan[f"{name}_sha256"]} for name in ("tokenizer", "token_bytes")}

                def capture(_root, _env, argv, log):
                    self.assertEqual(argv, [*plan["commands"]["official"], "--execute", "--isolated-offline"])
                    self.assertEqual(log, evidence / "capture.log")
                    write_json(evidence / "official.json", {
                        "tool": "official-eval", "status": "ok", "source_revision": REVISION, "run_id": plan["run_id"],
                        "panel": "development", "panel_sha256": plan["development"]["panel_sha256"], "layout": layout,
                        "before": snapshot, "after": snapshot, **{key: checkpoint[key] for key in ex.CHECKPOINT_BINDING},
                    })
                    return 0.25

                with patch.object(ex, "_source_gate") as source_gate, patch.object(ex, "_tokenizer") as tokenizer, \
                        patch.object(ex, "_run", side_effect=capture) as run:
                    if layout == observed:
                        result = ex.execute(plan, evaluation, manifest_sha, approval, approval_sha, isolated_offline=True)
                        self.assertEqual(result["runtime_layout"], observed)
                        self.assertEqual(result["phase_elapsed_seconds"], {"official": 0.25})
                        self.assertEqual(result["official_eval"]["sha256"], ex.sha256(evidence / "official.json"))
                        self.assertEqual(source_gate.call_count, 2)
                        tokenizer.assert_called_once_with(plan, Path(plan["cache_dir"]))
                    else:
                        with self.assertRaisesRegex(ValueError, "runtime layout differs from plan"):
                            ex.execute(plan, evaluation, manifest_sha, approval, approval_sha, isolated_offline=True)
                        self.assertFalse((evidence / "result.json").exists())
                    run.assert_called_once()

    def test_development_launcher_binds_approved_plan_attempt_and_native_receipt(self):
        evaluation, _ = self._development_evaluation(self._pinned_checkpoint())
        executable = self.tmp / "operator launcher"
        executable.write_bytes(b"synthetic launcher; never executed")
        executable.chmod(0o700)
        policy = self.tmp / "operator policy.json"
        launcher_policy = {"argv_prefix": [str(executable), "literal metadata; no shell"],
                           "executable_sha256": ex.sha256(executable)}
        policy_pin = write_json(policy, launcher_policy)
        evaluation["development_launcher"] = {"path": str(policy), "sha256": policy_pin}
        plan = render(evaluation)
        launcher = plan["development_launcher"]
        official = plan["commands"]["official"]
        self.assertEqual(flag(official, "development-launcher"), str(policy))
        self.assertEqual(flag(official, "development-launcher-sha256"), policy_pin)
        self.assertNotIn(str(executable), official)  # Custody capture remains unwrapped.
        self.assertEqual(launcher["launch_argv"], [*launcher_policy["argv_prefix"], "--", *launcher["native_argv"]])
        self.assertIn("scripts.evaluate", launcher["native_argv"])
        manifest_sha = "a" * 64
        approval = self.tmp / "approval.json"
        approval_sha = write_json(approval, dict(
            schema_version=1, scope="operator_attested_independent_launch_review", manifest_sha256=manifest_sha,
            operator="Operator", reviewer="Reviewer", basis="Synthetic receipt test only",
            checks=dict.fromkeys(ex.APPROVAL_CHECKS["evaluate"], True),
            occupied_gpu_seconds=1, release_reserve_gpu_seconds=1,
        ))
        observed = dict(device_type="cuda", dtype="torch.bfloat16", backend="PyTorch SDPA", world_size=1,
                        batch_size=256, device="fixture CUDA", torch_version="fixture torch")
        for case in ("success", "receipt", "attempt", "layout"):
            with self.subTest(case=case):
                evidence = self.tmp / f"capture-{case}"
                spec = evaluation | {"evidence_dir": str(evidence)}
                plan = render(spec)
                launcher = plan["development_launcher"]

                def capture(_root, _env, argv, log):
                    self.assertEqual(argv, [*plan["commands"]["official"], "--execute", "--isolated-offline",
                                            "--experiment-manifest-sha256", manifest_sha])
                    self.assertEqual(log, evidence / "capture.log")
                    snapshot = {name: {"sha256": plan[f"{name}_sha256"]} for name in ("tokenizer", "token_bytes")}
                    receipt = {
                        "tool": "official-eval", "status": "ok", "source_revision": REVISION, "run_id": plan["run_id"],
                        "panel": "development", "panel_sha256": plan["development"]["panel_sha256"], "layout": observed,
                        "before": snapshot, "after": snapshot, "development_launcher": launcher,
                        "experiment_manifest_sha256": manifest_sha,
                        "scorer_layout_evidence": {"scope": "operator_reviewed_launcher_pre_exec",
                                                   "layout": observed, "device_uuids": ["GPU-fixture"]},
                        **{key: plan["checkpoint"][key] for key in ex.CHECKPOINT_BINDING},
                    }
                    if case == "receipt":
                        receipt["development_launcher"] = launcher | {"launch_argv": launcher["native_argv"]}
                    elif case == "attempt":
                        write_json(evidence / "attempt.json", {})
                    elif case == "layout":
                        del receipt["scorer_layout_evidence"]
                    write_json(evidence / "official.json", receipt)
                    return 0.25

                with patch.object(ex, "_source_gate"), patch.object(ex, "_tokenizer"), \
                        patch.object(ex, "_run", side_effect=capture):
                    if case == "success":
                        result = ex.execute(plan, spec, manifest_sha, approval, approval_sha, isolated_offline=True)
                        attempt = Path(result["attempt"]["path"])
                        self.assertEqual(result["attempt"]["sha256"], ex.sha256(attempt))
                        archived = decision.read_object(attempt)
                        self.assertEqual(archived["plan"]["development_launcher"], launcher)
                        self.assertEqual(archived["approval"]["manifest_sha256"], manifest_sha)
                    else:
                        message = {"receipt": "launcher or evaluation manifest binding", "attempt": "digest mismatch",
                                   "layout": "isolated scorer layout evidence binding"}[case]
                        with self.assertRaisesRegex(ValueError, message):
                            ex.execute(plan, spec, manifest_sha, approval, approval_sha, isolated_offline=True)
                        self.assertFalse((evidence / "result.json").exists())
        with patch.object(ex, "_run") as run:
            unapproved = spec | {"development_launcher": {"path": str(policy), "sha256": "e" * 64}}
            with self.assertRaisesRegex(ValueError, "differs from the approved manifest"):
                ex.execute(plan, unapproved, manifest_sha, approval, approval_sha, isolated_offline=True)
            run.assert_not_called()

    def test_development_launcher_rejects_relative_executable_and_drift_at_resolve(self):
        evaluation, _ = self._development_evaluation(self._pinned_checkpoint())
        policy = self.tmp / "invalid policy.json"
        executable = self.tmp / "wrapper"
        executable.write_bytes(b"unapproved")
        executable.chmod(0o700)
        for name, message in (("relative", "absolute executable file"), (str(executable), "executable digest mismatch")):
            pin = write_json(policy, {"argv_prefix": [name], "executable_sha256": "e" * 64})
            with self.assertRaisesRegex(ValueError, message):
                render(evaluation | {"development_launcher": {"path": str(policy), "sha256": pin}})

    def test_development_passes_all_strata_pins_without_rescoring(self):
        checkpoint = self._pinned_checkpoint()
        evaluation, _ = self._development_evaluation(checkpoint)
        slots = []
        for name in ("c5-c0", "c9-c5"):
            path = self.tmp / name
            slots.append({"path": str(path), "sha256": write_json(path, {"contrast": name})})
        evaluation["strata_preruns"] = slots
        argv = render(evaluation)["commands"]["official"]
        self.assertEqual(argv[-6:], ["--strata-preruns", slots[0]["path"], slots[0]["sha256"],
                                     "--strata-preruns", slots[1]["path"], slots[1]["sha256"]])
        with self.assertRaisesRegex(ValueError, "not both"):
            render(evaluation | {"strata_prerun": slots[0]})
        Path(slots[1]["path"]).write_text("{}")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            render(evaluation)
        # A branch registered as solo cannot add a post hoc reference.
        result = Path(checkpoint["result"]["path"])
        checkpoint["result"]["sha256"] = write_json(result, decision.read_object(result) | {"selection_bound": True})
        del evaluation["strata_preruns"]
        with self.assertRaisesRegex(ValueError, "keep the completed branch's preregistered reference"):
            render(evaluation | {"reference_checkpoint_id": "sft:post_hoc:127"})
        self.assertNotIn("reference_checkpoint_id", render(evaluation))

    def test_extra_sft_and_stock_rl_keep_same_pinned_parent(self):
        checkpoint = self._pinned_checkpoint()
        follow = {k: self.manifest[k] for k in (*ex.COMMON, *ex.LINEAGE, "source_revision")}
        follow.update(action="sft", parent=checkpoint, reference_checkpoint_id=checkpoint["checkpoint_id"])
        follow["sft"] = dict(tag="extra_sft", recipe="locked-aliases", device_batch_size=2, load_optimizer=1,
                             cap_flops=2 * 773851824 * 32768 + 9, mixture="audit_magicoder_lifo:1,audit_magicoder_lifo:0.5")
        stage = render(follow)["stages"][0]
        self.assertEqual(flag(stage["argv"], "source"), "sft")
        self.assertEqual(flag(stage["argv"], "model-step"), "127")
        self.assertEqual(flag(stage["argv"], "mixture"), follow["sft"]["mixture"])
        self.assertEqual(flag(stage["argv"], "num-iterations"), "2")
        self.assertEqual(stage["shortfall_flops"], 9)
        self._assert_sft_lrs(stage)
        lock = decision.read_object(ex.ROOT / ex.LOCK)
        v9 = lock["sft_mixture"]["spec"]
        follow["sft"] |= {"mixture": ",".join([v9] * 8), "cap_flops": 824 * 773851824 * 32768 + 9}
        long_stage = render(follow)["stages"][0]
        self.assertEqual(flag(long_stage["argv"], "mixture"), ",".join([v9] * 8))
        self.assertEqual(flag(long_stage["argv"], "num-iterations"), "824")
        self.assertEqual(long_stage["shortfall_flops"], 9)
        follow["sft"]["mixture"] = "non_catalog:1"
        with self.assertRaisesRegex(ValueError, "not in the active lock"):
            render(follow)
        del follow["sft"]
        follow.update(action="rl", rl=dict(tag="fixed_rl", math_tokens=200000, code_tokens=0, data_fingerprints={"gsm8k": "e" * 64}))
        plan = render(follow)
        self.assertEqual(plan["rl_launch"]["parent_checkpoint_id"], checkpoint["checkpoint_id"])
        self.assertEqual(plan["rl_launch"]["parent_metadata_sha256"], checkpoint["metadata_sha256"])
        self.assertEqual(plan["rl_launch"]["budget"], {"math": 200000, "code": 0})
        self.assertIn("rl-accounting-preflight", plan["commands"]["preflight"])
        self.assertIn("rl-accounting-capture", plan["commands"]["capture_after_pinning_preflight"])
        self.assertNotIn("--execute", plan["commands"]["capture_after_pinning_preflight"])
        follow["rl"]["data_fingerprints"]["mbpp"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "each active official prepared stream"):
            render(follow)

    def test_arena_rl_uses_both_domains_without_the_credit_gate(self):
        checkpoint = self._pinned_checkpoint()
        result_path = Path(checkpoint["result"]["path"])
        result = decision.read_object(result_path)
        base = Path(result["cache_dir"])
        model_path, meta_path = ex._checkpoint_paths(base, checkpoint["checkpoint_id"])
        config, *_ = ex._model_details("C0", head_dim=32)
        metadata = decision.read_object(meta_path) | {"model_config": config}
        checkpoint["metadata_sha256"] = write_json(meta_path, metadata)
        result["checkpoints"][0]["metadata_sha256"] = checkpoint["metadata_sha256"]
        result["checkpoints"][0]["model_file_identity"] = list(decision._stat_identity(model_path.stat()))
        checkpoint["result"]["sha256"] = write_json(result_path, result | {
            "scope": ex.MINI_RESULT_SCOPE, "mini": {"head_dim": 32}, "model_config": config,
        })
        with self.assertRaisesRegex(ValueError, "completed pinned launch"):
            ex._checkpoint(ex.ROOT, base, checkpoint, REVISION)
        follow = {key: self.manifest[key] for key in (*ex.COMMON, *ex.LINEAGE, "source_revision")}
        follow.update(action="rl", parent=checkpoint, reference_checkpoint_id=checkpoint["checkpoint_id"])
        follow["rl"] = {"tag": "arena_rl", "math_tokens": 1_100_000, "code_tokens": 1_100_000,
                        "data_fingerprints": {alias: "e" * 64 for alias in ("gsm8k", "tinygsm", "mbpp")}}
        plan = render(follow)
        self.assertEqual(plan["model_config"], config)
        self.assertEqual(plan["rl_launch"]["budget"], {"math": 1_100_000, "code": 1_100_000})
        self.assertNotIn("D06_usable_credit", ex._approval_checks(plan))
        self.assertIn("native_fixed_rl_geometry", ex._approval_checks(plan))
        with self.assertRaisesRegex(ValueError, "pinned rl qualification"):
            ex._authorize(plan, "a" * 64, None, None, allow_downloads=False, isolated_offline=True)
        follow["rl"]["code_tokens"] = 0
        with self.assertRaisesRegex(ValueError, "both fixed RL domains"):
            render(follow)
        follow["rl"]["code_tokens"] = 1_100_000
        model_path.write_bytes(b"synthetic-replacement-weights")
        with self.assertRaisesRegex(ValueError, "arena checkpoint weights changed"):
            render(follow)

    def test_model_treatment_is_inherited_and_conflicting_declarations_or_result_are_rejected(self):
        self.manifest["model_treatment"] = dict(rope_base=None, qk_norm=False, qk_scale=1, logit_softcap=20)
        parent = self._pinned_checkpoint()
        result_path = Path(parent["result"]["path"])
        result = decision.read_object(result_path)
        config = result["model_config"]
        follow = {k: self.manifest[k] for k in (*ex.COMMON, *ex.LINEAGE, "source_revision")}
        actions = [
            follow | {"action": "sft", "parent": parent, "reference_checkpoint_id": parent["checkpoint_id"],
                      "sft": self.manifest["sft"] | {"tag": "treated_sft_fork"}},
            follow | {"action": "rl", "parent": parent, "reference_checkpoint_id": parent["checkpoint_id"],
                      "rl": dict(tag="treated_rl_fork", math_tokens=200000, code_tokens=0,
                                 data_fingerprints={"gsm8k": "e" * 64})},
        ]
        for manifest in actions:
            with self.subTest(action=manifest["action"]):
                self.assertEqual(render(manifest)["model_config"], config)
                self.assertEqual(render(manifest | {"model_treatment": {"rope_base": None}})["model_config"], config)
                with self.assertRaisesRegex(ValueError, "declared model_treatment differs from pinned parent"):
                    render(manifest | {"model_treatment": {"rope_base": 100000}})

        evaluation = {k: self.manifest[k] for k in (*ex.COMMON, "source_revision", "layout")}
        evaluation.update(action="evaluate", checkpoint=parent, development={})
        with patch.object(ex, "_suite", return_value=(self.tmp / "synthetic_suite", {"panel_sha256": "e" * 64})):
            plan = render(evaluation)
            self.assertEqual(plan["model_config"], config)
            self.assertEqual(flag(plan["commands"]["official"], "model"), parent["checkpoint_id"])
            self.assertEqual(flag(plan["commands"]["official"], "expect-metadata-sha256"), parent["metadata_sha256"])
            for name in ("config", "rope-base", "qk-scale", "logit-softcap"):
                self.assertNotIn("--" + name, plan["commands"]["official"])
            with self.assertRaisesRegex(ValueError, "unknown fields.*model_treatment"):
                render(evaluation | {"model_treatment": {"logit_softcap": 15}})

        result["model_config"] = config | {"qk_scale": 1.2}
        parent["result"]["sha256"] = write_json(result_path, result)
        with self.assertRaisesRegex(ValueError, "metadata identity or model config mismatch"):
            render(actions[0])

    def test_evaluate_rejects_a_repinned_current_config_missing_its_window_pattern(self):
        self.manifest["candidate"] = "C10"
        checkpoint = self._pinned_checkpoint()
        _, meta_path = ex._checkpoint_paths(Path(self.manifest["cache_dir"]), checkpoint["checkpoint_id"])
        meta = decision.read_object(meta_path)
        self.assertEqual(meta["model_config"].pop("window_pattern"), "SSSL")
        checkpoint["metadata_sha256"] = write_json(meta_path, meta)
        result_path = Path(checkpoint["result"]["path"])
        result = decision.read_object(result_path)
        result["model_config"] = meta["model_config"]
        result["checkpoints"][0]["metadata_sha256"] = checkpoint["metadata_sha256"]
        checkpoint["result"]["sha256"] = write_json(result_path, result)
        evaluation = {k: self.manifest[k] for k in (*ex.COMMON, "source_revision", "layout")}
        evaluation.update(action="evaluate", checkpoint=checkpoint, development={})
        with patch.object(ex, "_suite", return_value=(self.tmp / "synthetic_suite", {"panel_sha256": "e" * 64})):
            with self.assertRaisesRegex(ValueError, "not fully resolved"):
                render(evaluation)

    def test_extra_sft_prices_short_rows_at_pinned_parent_model_context(self):
        self.manifest["model_context"] = 2048
        self.manifest["sft"]["max_seq_len"] = 1024
        parent = self._pinned_checkpoint()
        follow = {k: self.manifest[k] for k in (*ex.COMMON, *ex.LINEAGE, "source_revision")}
        update_flops = 887_098_032 * 32 * 1024
        follow.update(action="sft", parent=parent, reference_checkpoint_id=parent["checkpoint_id"],
                      sft=dict(tag="extra_short_sft", recipe="v9", device_batch_size=2, load_optimizer=1,
                               max_seq_len=1024, cap_flops=2 * update_flops + 9))
        with self.assertRaisesRegex(ValueError, "parent candidate, seed or model config differs"):
            render(follow)
        plan = render(follow | {"model_context": 2048})
        (stage,) = plan["stages"]
        self.assertEqual(plan["parent"]["model_config"]["sequence_len"], 2048)
        self.assertEqual(stage["parent"], parent["checkpoint_id"])
        self.assertEqual(stage["positions"], 2 * 32 * 1024)
        self.assertEqual(stage["flops"], 2 * update_flops)
        self.assertEqual(stage["shortfall_flops"], 9)
        self.assertEqual(plan["planned_lineage_flops"], plan["parent"]["lineage_flops"] + 2 * update_flops)

    def test_rl_capture_pin_covers_the_preflight_bytes_checked_against_run_cap(self):
        parent = self._pinned_checkpoint()
        manifest = {k: self.manifest[k] for k in (*ex.COMMON, *ex.LINEAGE, "source_revision")}
        sources = {"gsm8k": "e" * 64}
        cap = ex.CAP - 1
        manifest.update(action="rl", parent=parent, reference_checkpoint_id=parent["checkpoint_id"],
                        lineage_cap_flops=cap,
                        rl=dict(tag="fixed_rl", math_tokens=200000, code_tokens=0, data_fingerprints=sources))
        plan = render(manifest)
        base, evidence = (Path(plan[key]) for key in ("cache_dir", "evidence_dir"))
        evidence.mkdir()
        preflight = evidence / "rl-preflight.json"
        receipt = {"status": "ok", "scope": ex.rl_accounting.PREFLIGHT_SCOPE,
                   "model": {"config": plan["model_config"]}, "inherited_flops": plan["parent"]["lineage_flops"],
                   "bound": {"upper_lineage_flops": cap}}
        over_cap = receipt | {"bound": {"upper_lineage_flops": cap + 1}}

        def replace_after_read(read):
            def read_and_replace(path, *args, **kwargs):
                content = read(path, *args, **kwargs)
                if path == preflight:
                    write_json(preflight, over_cap)
                return content
            return read_and_replace

        def run(_root, _env, argv, _log):
            if "rl-accounting-preflight" in argv:
                write_json(preflight, receipt)
            elif "rl-accounting-capture" in argv:
                ex.rl_accounting._object(preflight, expected_sha256=flag(argv, "preflight-sha256"))
            else:
                self.fail("capture should have refused the changed preflight")
            return 0.0

        with patch.object(ex, "_fixed_rl_manifest_pins", return_value=sources), patch.object(ex, "_run", side_effect=run), \
                patch.object(Path, "read_bytes", replace_after_read(Path.read_bytes)), \
                patch.object(Path, "read_text", replace_after_read(Path.read_text)):
            with self.assertRaisesRegex(ValueError, "RL accounting SHA-256 pin mismatch"):
                ex._rl_action(plan, ex.ROOT, {}, base, evidence, {})

    def _rl_priced_sft(self):
        parent = self._pinned_checkpoint()
        context = render(self.manifest)
        cap = 823 * context["flops_per_position"] * 32768 + 9
        lineage = context["planned_lineage_flops"] + cap
        terminal = dict(checkpoint_id="rl:fixed_probe:3", metadata_sha256="d" * 64)
        result = {k: context[k] for k in ("schema_version", "source_revision", "cache_dir", "lock_sha256", "candidate",
                                           "seed", "model_config", "layout")}
        result.update(action="rl", run_id="fixed_probe", scope="completed_explicit_experiment_launch", sft_v9_max_copies=2,
                      checkpoints=[terminal | {"lineage_flops": lineage, "rl_manifest_sha256": "e" * 64}])
        accounting = terminal | dict(
            schema_version=1, tool="rl-accounting", status="ok", scope="observed_fixed_rl_full_stream",
            selected_checkpoint_is_terminal=True, terminal_checkpoint_id=terminal["checkpoint_id"],
            run_id=result["run_id"], source_revision=REVISION, world_size=1, tokenizer_sha256=context["tokenizer_sha256"],
            manifest_sha256="e" * 64, flops=cap, rollout_flops=cap - 32, policy_gradient_flops=32,
            lineage_flops_using_inherited_ledger=lineage, parent={k: parent[k] for k in ex.CHECKPOINT_BINDING},
        )
        follow = {k: self.manifest[k] for k in (*ex.COMMON, *ex.LINEAGE, "source_revision")}
        follow.update(action="sft", parent=parent, reference_checkpoint_id=parent["checkpoint_id"],
                      selection_bound=True, run_id="extra_v9", sft=dict(tag="extra_v9", recipe="v9",
                         device_batch_size=2, load_optimizer=1))
        if "model_context" in self.manifest:
            follow["model_context"] = self.manifest["model_context"]
            follow["sft"]["max_seq_len"] = self.manifest["sft"]["max_seq_len"]
        return follow, result, accounting

    def _pin_rl_cost(self, follow, result, accounting, *, stem="fixture"):
        path = self.tmp / f"{stem}-reconciled-rl.json"
        result["rl_accounting"] = {"path": str(path), "sha256": write_json(path, accounting)}
        path = self.tmp / f"{stem}-completed-rl.json"
        follow["sft"]["rl_cost"] = {"path": str(path), "sha256": write_json(path, result)}
        return follow

    def test_rl_cost_is_exact_digest_pinned_and_cannot_cross_siblings(self):
        follow, result, accounting = self._rl_priced_sft()
        plan = render(self._pin_rl_cost(follow, result, accounting))
        (stage,) = plan["stages"]
        self.assertEqual(flag(stage["argv"], "num-iterations"), "823")
        self.assertEqual(flag(stage["argv"], "consumed-max-steps"), "823")
        self.assertEqual(stage["shortfall_flops"], 9)
        self.assertEqual(plan["rl_cost"]["flops"], accounting["flops"])
        self.assertEqual(plan["rl_cost"]["parent"], accounting["parent"])
        with self.assertRaisesRegex(ValueError, "successful pinned V9 replay"):
            ex.execute(plan, follow, "a" * 64, None, None)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            render(follow | {"sft": follow["sft"] | {"cap_flops": accounting["flops"]}})
        for key in ex.CHECKPOINT_BINDING:
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "exact same SFT parent"):
                render(self._pin_rl_cost(follow, result, accounting | {"parent": accounting["parent"] | {key: "different"}}))
        with self.assertRaisesRegex(ValueError, "reconciled terminal"):
            render(self._pin_rl_cost(follow, result, accounting | {"status": "partial"}))
        with self.assertRaisesRegex(ValueError, "incremental and inherited"):
            render(self._pin_rl_cost(follow, result, accounting | {"flops": accounting["flops"] + 1}))
        self._pin_rl_cost(follow, result, accounting)
        Path(result["rl_accounting"]["path"]).write_text("{}")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            render(follow)

    def _write_v9_replay_fixture(self, plan, argv, *, covered):
        (stage,) = plan["stages"]
        layout = {"seq_len": 1024, "microbatch": 2, "world_size": 1, "accumulation": 16}
        steps = stage["user_config"]["num_iterations"]
        stop = steps if covered else 127
        batches = stop * layout["accumulation"]
        write_json(Path(flag(argv, "output")), {
            "schema_version": 1, "tool": "exposure-sft", "stage": "sft", "basis": "emitted", "resume": None,
            "status": "ok" if covered else "partial", "layout": layout, "stock_sft_num_iterations": steps,
            "run_id": plan["run_id"], "source_revision": REVISION,
            "stream": {"stock_sft_completed_loop_steps_inferred": stop, "min_batches_per_rank": batches + 1,
                       "training_comparable_through_batch": batches},
            "inputs": {"mixture": flag(argv, "mixture"), "tokenizer_sha256": plan["tokenizer_sha256"],
                       "token_bytes_sha256": plan["token_bytes_sha256"],
                       "sources": {k: {"fingerprint": v} for k, v in stage["data"]["sft"].items()}},
        })
        return 0.25

    def test_rl_cost_replay_requires_clean_source_at_capture_and_publication(self):
        follow, result, accounting = self._rl_priced_sft()
        plan = render(self._pin_rl_cost(follow, result, accounting))
        dirty = b" M scripts/diagnostics/exposure.py\n"
        with patch.object(ex, "source_revision", return_value=REVISION), \
                patch.object(ex, "_tokenizer"), patch.object(ex.subprocess, "check_output", return_value=dirty), \
                patch.object(ex, "_run") as run:
            directory = self.tmp / "blocked-before-start"
            with self.assertRaisesRegex(ValueError, "committed, clean executable source tree"):
                ex._plan_rl_sft_replay(plan, follow, directory)
            run.assert_not_called()
            self.assertFalse(directory.exists())
        for covered in (True, False):
            with self.subTest(covered=covered), patch.object(ex, "source_revision", return_value=REVISION), \
                    patch.object(ex, "_tokenizer"), \
                    patch.object(ex.subprocess, "check_output", side_effect=[b"", dirty]) as status, \
                    patch.object(ex, "_run", side_effect=lambda root, env, argv, log:
                                 self._write_v9_replay_fixture(plan, argv, covered=covered)) as run:
                directory = self.tmp / f"blocked-before-publication-{covered}"
                with self.assertRaisesRegex(ValueError, "committed, clean executable source tree"):
                    ex._plan_rl_sft_replay(plan, follow, directory)
                self.assertEqual(status.call_count, 2)
                self.assertEqual(run.call_count, 1 if covered else 2)
                self.assertEqual(list(directory.iterdir()), [])

    def test_rl_cost_replay_does_not_publish_after_recipe_drift(self):
        follow, result, accounting = self._rl_priced_sft()
        plan = render(self._pin_rl_cost(follow, result, accounting))
        directory = self.tmp / "recipe-drift"
        with patch.object(ex, "_source_gate"), patch.object(ex, "_tokenizer"), \
                patch.object(ex, "_recipe", side_effect=[None, ValueError("digest mismatch: recipe input")]), \
                patch.object(ex, "_run", side_effect=lambda root, env, argv, log:
                             self._write_v9_replay_fixture(plan, argv, covered=True)) as run:
            with self.assertRaisesRegex(ValueError, "digest mismatch: recipe input"):
                ex._plan_rl_sft_replay(plan, follow, directory)
            run.assert_called_once()
        self.assertEqual(list(directory.iterdir()), [])

    def test_rl_cost_replay_stops_at_first_feasible_copy_or_reports_infeasible(self):
        self.manifest["model_context"] = 2048
        self.manifest["sft"]["max_seq_len"] = 1024
        follow, result, accounting = self._rl_priced_sft()
        plan = render(self._pin_rl_cost(follow, result, accounting))
        (stage,) = plan["stages"]
        self.assertEqual(plan["v9_replay"], {"max_copies": 2})
        v9 = stage["user_config"]["mixture"]
        layout = {"seq_len": 1024, "microbatch": 2, "world_size": 1, "accumulation": 16}
        sized = 823 * layout["accumulation"]
        mixtures = []

        def generate(root, env, argv, log):
            self.assertEqual(env["CUDA_VISIBLE_DEVICES"], "")
            self.assertEqual(env["NANOCHAT_BASE_DIR"], plan["cache_dir"])
            self.assertIn("exposure-sft", argv)
            self.assertEqual(flag(argv, "seq-len"), str(layout["seq_len"]))
            self.assertEqual(flag(argv, "max-batches"), str(sized + 1))
            self.assertEqual(log, Path(flag(argv, "output")).with_suffix(".log"))
            mixture = flag(argv, "mixture")
            mixtures.append(mixture)
            return self._write_v9_replay_fixture(plan, argv, covered=mixture == v9 + "," + v9)

        with patch.object(ex, "source_revision", return_value=REVISION), patch.object(ex, "_tokenizer"), \
                patch.object(ex.subprocess, "check_output", return_value=b""), patch.object(ex, "_run", side_effect=generate):
            final = ex._plan_rl_sft_replay(plan, follow, self.tmp / "replays")
            self.assertEqual(mixtures, [v9, v9 + "," + v9])
            resolved = render(final)
            self.assertEqual(resolved["v9_replay"]["copies"], 2)
            self.assertEqual(resolved["stages"][0]["user_config"]["mixture"], mixtures[-1])
            self.assertEqual(resolved["stages"][0]["shortfall_flops"], 9)
            summary = decision.read_object(self.tmp / "replays" / "replay-plan.json")
            self.assertEqual(summary["selected_copies"], 2)
            self.assertEqual([attempt["elapsed_seconds"] for attempt in summary["attempts"]], [0.25, 0.25])
            self.assertEqual(summary["attempts"][-1]["min_emitted_batches_per_rank"], sized + 1)
            bounded = self._pin_rl_cost(deepcopy(follow), result | {"sft_v9_max_copies": 1}, accounting, stem="short")
            with self.assertRaisesRegex(ValueError, "selected V9 replay exceeds the preregistered"):
                render(bounded | {"sft": bounded["sft"] | {"v9_replay": final["sft"]["v9_replay"]}})
            mixtures.clear()
            with self.assertRaisesRegex(ValueError, "infeasible.*within 1 copies"):
                ex._plan_rl_sft_replay(render(bounded), bounded, self.tmp / "exhausted")
            self.assertEqual(mixtures, [v9])
            self.assertEqual(decision.read_object(self.tmp / "exhausted" / "replay-plan.json")["status"], "infeasible")
        pinned = final["sft"]["v9_replay"]["receipt"]
        Path(pinned["path"]).write_text("{}")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            render(final)

    def test_base_parent_sft_receipt_can_feed_stock_rl(self):
        self.manifest["model_treatment"] = {"logit_softcap": 20}
        checkpoint = self._pinned_checkpoint(kind="base")
        follow = {key: self.manifest[key] for key in (*ex.COMMON, *ex.LINEAGE, "source_revision")}
        follow.update(action="sft", parent=checkpoint, reference_checkpoint_id="sft:control_v9:127",
                      sft=self.manifest["sft"] | {"tag": "v9_lr40", "init_lr_frac": 0.4,
                                                  "observe": {"consumed_max_steps": 127}})
        plan = render(follow)
        (stage,) = plan["stages"]
        self.assertEqual(flag(stage["argv"], "source"), "base")
        self.assertEqual(flag(stage["argv"], "model-step"), "616")
        self.assertEqual(flag(stage["argv"], "init-lr-frac"), "0.4")
        self.assertEqual(flag(stage["argv"], "consumed-max-steps"), "127")
        parent_meta = decision.read_object(Path(plan["parent"]["metadata_file"]))
        lineage = parent_meta["compute_ledger"]["train_flops"] + stage["flops"]
        self.assertEqual(plan["planned_lineage_flops"], lineage)
        cap_sft = {k: v for k, v in follow["sft"].items() if k != "steps"} | {"cap_flops": stage["flops"]}
        with self.assertRaisesRegex(ValueError, "initial SFT must specify"):
            render(follow | {"sft": cap_sft})

        base = Path(plan["cache_dir"])
        model_file, meta_file = ex._checkpoint_paths(base, stage["checkpoint_id"])
        model_file.parent.mkdir(parents=True)
        model_file.write_bytes(b"synthetic test fixture")
        model_file.with_name("optim_000127_rank0.pt").write_bytes(b"synthetic shard fixture")
        cfg = stage["user_config"]
        tail = dict(step=127, tokens=stage["positions"], stage="sft", model_tag="v9_lr40", flops=stage["flops"],
                    data=stage["data"], parent=checkpoint["checkpoint_id"], mixture=cfg["mixture"])
        ledger = dict(train_flops=lineage, stages=parent_meta["compute_ledger"]["stages"] + [tail])
        write_json(meta_file, dict(step=127, model_config=plan["model_config"], max_seq_len=1024, batch_size=32,
                                   device_batch_size=2, total_batch_size=32 * 1024, user_config=cfg, compute_ledger=ledger))
        consumed = Path(cfg["consumed_receipts"]) / "consumed_sft_000127_rank0.json"
        consumed.parent.mkdir(parents=True)
        sealed = dict(schema_version=1, basis="consumed", stage="sft", start_step=0, completed_step=127, rank=0,
                      run_id=plan["run_id"], source_revision=REVISION,
                      layout={"seq_len": 1024, "microbatch": 2, "world_size": 1, "accumulation": 16},
                      inputs_sha256="e" * 64, checkpoint_meta_sha256=ex.sha256(meta_file))
        for invalid in ({"start_step": 1}, {"layout": sealed["layout"] | {"accumulation": 8}}, {"rank": False}):
            with self.subTest(invalid=invalid):
                write_json(consumed, sealed | invalid)
                with self.assertRaisesRegex(ValueError, "launched rank, layout and endpoint"):
                    ex._checked_stage(plan, stage, base, parent_meta, None)
        write_json(consumed, sealed | {"checkpoint_meta_sha256": "0" * 64})
        with self.assertRaisesRegex(ValueError, "saved metadata differs from the consumed checkpoint seal"):
            ex._checked_stage(plan, stage, base, parent_meta, None)
        write_json(consumed, sealed | {"inputs_sha256": None})
        with self.assertRaisesRegex(ValueError, "input descriptor"):
            ex._checked_stage(plan, stage, base, parent_meta, None)
        write_json(consumed, sealed)
        record, _ = ex._checked_stage(plan, stage, base, parent_meta, None)
        self.assertEqual(record["consumed_receipts"], [{"path": str(consumed), "sha256": ex.sha256(consumed)}])
        self.assertEqual(record["lineage_flops"], lineage)
        meta = decision.read_object(meta_file)
        changed = meta | {"model_config": meta["model_config"] | {"logit_softcap": 15.0}}
        write_json(consumed, sealed | {"checkpoint_meta_sha256": write_json(meta_file, changed)})
        with self.assertRaisesRegex(ValueError, "realized stage metadata/ledger does not match intended endpoint"):
            ex._checked_stage(plan, stage, base, parent_meta, None)
        write_json(meta_file, meta)
        write_json(consumed, sealed)
        result = {k: plan[k] for k in ("schema_version", "action", "run_id", "source_revision", "cache_dir",
                                      "lock_sha256", "candidate", "seed", "model_config", "layout")}
        result.update(scope="completed_explicit_experiment_launch", checkpoints=[record])
        result_path = self.tmp / "sft-fork-result.json"
        pins = {k: record[k] for k in ex.CHECKPOINT_BINDING}
        pins["result"] = {"path": str(result_path), "sha256": write_json(result_path, result)}
        del follow["sft"]
        follow.update(action="rl", parent=pins, reference_checkpoint_id=pins["checkpoint_id"],
                      rl=dict(tag="rl_from_lr40", math_tokens=200_000, code_tokens=0, data_fingerprints={"gsm8k": "e" * 64}))
        child = render(follow)
        self.assertEqual(child["rl_launch"]["parent_checkpoint_id"], "sft:v9_lr40:127")
        self.assertEqual(child["rl_launch"]["parent_metadata_sha256"], pins["metadata_sha256"])
        self.assertEqual(child["parent"]["lineage_flops"], lineage)

    def test_base_parent_adamw_requires_fresh_sft(self):
        checkpoint = self._pinned_checkpoint(kind="base", matrix_optimizer="adamw")
        follow = {key: self.manifest[key] for key in (*ex.COMMON, *ex.LINEAGE, "source_revision")}
        follow.update(action="sft", parent=checkpoint, reference_checkpoint_id="sft:control_v9:127",
                      sft=self.manifest["sft"])
        with self.assertRaisesRegex(ValueError, "fresh optimizer when starting from AdamW PT"):
            render(follow)
        follow["sft"] = follow["sft"] | {"load_optimizer": 0}
        self.assertEqual(flag(render(follow)["stages"][0]["argv"], "load-optimizer"), "0")

    def test_repeated_vs_expanded_prefixes(self):
        lock = decision.read_object(ex.ROOT / ex.LOCK)
        repeated, _ = ex._sft_recipe({"recipe": "repeat"}, lock)
        expanded, _ = ex._sft_recipe({"recipe": "expansion", "complement_train_count": 12345}, lock)
        too_short = int(12345 * float(ex.COVERAGE_WEIGHT))
        repeat_parts = repeated.split(",")
        expand_parts = expanded.split(",")
        self.assertEqual([part for part in repeat_parts if not part.startswith(ex.COMPLEMENT)],
                         [part for part in expand_parts if not part.startswith(ex.COMPLEMENT)])
        self.assertEqual(len([part for part in repeat_parts if part.startswith(ex.COMPLEMENT)]), 2)
        [new] = [part for part in expand_parts if part.startswith(ex.COMPLEMENT)]
        self.assertEqual(int(12345 * float(new.split(":")[1])), 2 * too_short)

    def test_subprocess_takes_argv_and_keeps_space_as_data(self):
        path = self.tmp / "name with spaces; not a command"
        argv = ["python", "-m", "scripts.evaluate", "--suite", str(path)]
        env = {"NANOCHAT_BASE_DIR": str(self.tmp)}
        with patch.object(ex.subprocess, "Popen") as spawn:
            spawn.return_value.wait.return_value = 0
            ex._run(ex.ROOT, env, argv, self.tmp / "stdout")
            spawn.assert_called_once()
        self.assertEqual(spawn.call_args.args, (argv,))
        self.assertEqual(spawn.call_args.kwargs["env"], env)
        self.assertIs(spawn.call_args.kwargs["start_new_session"], True)
        self.assertFalse(spawn.call_args.kwargs.get("shell"))

    @unittest.skipUnless(os.name == "posix", "POSIX launcher signals")
    def test_interrupt_reaches_grandchild_and_prevents_completion(self):
        for signum in (signal.SIGINT, signal.SIGTERM):
            for during_spawn in (False, True):
                with self.subTest(signum=signum, during_spawn=during_spawn):
                    directory = self.tmp / f"{signum.name}-{during_spawn}"
                    directory.mkdir()
                    self._assert_interrupted_process_group(directory, signum, during_spawn)

    def _assert_interrupted_process_group(self, directory, signum, during_spawn):
        ready, observed, completed = (directory / name for name in ("ready", "observed", "completed"))
        worker = f"""
import signal, time
from pathlib import Path
def finish(signum, _frame):
    Path({str(observed)!r}).write_text(str(signum))
    raise SystemExit(0)
signal.signal(signal.SIGTERM, finish)
signal.signal(signal.SIGINT, finish)
Path({str(ready)!r}).touch()
time.sleep(3)
"""
        intermediate = f"""
import signal, subprocess, sys, time
child = None
def finish(_signum, _frame):
    child.wait(timeout=2)
    raise SystemExit(0)
signal.signal(signal.SIGTERM, finish)
signal.signal(signal.SIGINT, finish)
child = subprocess.Popen([sys.executable, '-c', {worker!r}])
time.sleep(3.5)
child.wait(timeout=1)
"""
        wrapper = f"""
import os, signal, sys, time
from pathlib import Path
from scripts import experiment as runner
if {during_spawn!r}:
    popen = runner.subprocess.Popen
    def interrupt_before_handle_return(*args, **kwargs):
        child = popen(*args, **kwargs)
        ready = Path({str(ready)!r})
        deadline = time.monotonic() + 3
        while not ready.exists() and child.poll() is None and time.monotonic() < deadline:
            time.sleep(0.01)
        if not ready.exists():
            child.wait(timeout=5)
            raise RuntimeError('startup fixture never reached the grandchild')
        os.kill(os.getpid(), {int(signum)})
        return child
    runner.subprocess.Popen = interrupt_before_handle_return
try:
    runner._run(Path.cwd(), os.environ, [sys.executable, '-c', {intermediate!r}], Path({str(directory / 'job.log')!r}))
except KeyboardInterrupt as error:
    raise SystemExit(128 + (error.args[0] if isinstance(error, runner._Terminated) else signal.SIGINT))
Path({str(completed)!r}).touch()
"""
        with subprocess.Popen([sys.executable, "-B", "-c", wrapper], cwd=ex.ROOT) as process:
            try:
                if not during_spawn:
                    deadline = time.monotonic() + 3
                    while not ready.exists() and process.poll() is None and time.monotonic() < deadline:
                        time.sleep(0.01)
                    self.assertTrue(ready.exists(), "signal fixture never reached the grandchild")
                    process.send_signal(signum)
                self.assertEqual(process.wait(timeout=5), 128 + signum)
            finally:
                if process.poll() is None:
                    process.kill()
        self.assertEqual(observed.read_text(), str(int(signum)))
        self.assertFalse(completed.exists())

    def test_exact_tag_never_uses_latest_and_rejects_symlink(self):
        checkpoint = self._pinned_checkpoint()
        base = Path(self.manifest["cache_dir"])
        model, metadata = ex._checkpoint_paths(base, checkpoint["checkpoint_id"])
        later = deepcopy(checkpoint)
        later["checkpoint_id"] = later["checkpoint_id"].rsplit(":", 1)[0] + ":128"
        with self.assertRaisesRegex(ValueError, "checkpoint/metadata pins"):
            ex._checkpoint(ex.ROOT, base, later, REVISION)
        target = model.with_name("alternate.pt")
        model.rename(target)
        model.symlink_to(target)
        with self.assertRaisesRegex(ValueError, "missing exact checkpoint"):
            ex._checkpoint(ex.ROOT, base, checkpoint, REVISION)
        self.assertTrue(metadata.is_file())
