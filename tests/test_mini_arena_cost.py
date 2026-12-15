import json
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from scripts.mini_arena_cost import arena_window_controls_match, main, quote_mini_arena

_SDPA = "PyTorch SDPA"
_FA3 = "FA3"
_ENV = "c" * 64
_KERNEL = "d" * 64
_BUDGET = {"math": 1_000_000, "code": 1_000_000}
_SOURCES = {"gsm8k": "6" * 64, "tinygsm": "7" * 64, "mbpp": "8" * 64}


def _plan(candidate, backend=_SDPA, *, world_size=1):
    run = f"{candidate}-{'fa3' if backend == _FA3 else 'sdpa'}"
    layout = {"device": "cuda", "dtype": "bfloat16", "backend": backend, "world_size": world_size}
    cfg = {"sequence_len": 1024, "n_layer": 12, "n_head": 6, "n_kv_head": 6, "n_embd": 192,
           "window_pattern": "SSSL" if candidate == "C10" else "L"}
    stage_cfg = {"device_batch_size": 2, "batch_size": 32, "max_seq_len": 1024, "eval_tokens": 4_097, "matrix_lr": 0.02}
    pt = {"warmdown_ratio": 0.65, "muon_momentum_warmup_steps": 40}
    sft = {"warmdown_ratio": 0.5, "init_lr_frac": 0.8, "load_optimizer": 1}
    stages = [{"checkpoint_id": f"{label}:{run}:{steps}", "accumulation": 16 // world_size,
               "positions": steps * 32 * 1024, "flops": steps * 123_456, "data": {label: "same locked data"},
               "user_config": stage_cfg | recipe | {"num_iterations": steps, "eval_every": steps if label == "base" else -1}}
              for label, steps, recipe in (("base", 1_152, pt), ("sft", 24, sft))]
    return {"run_id": run, "action": "train", "selection_bound": False,
            "mini": {"head_dim": 32, "train_view": {"sha256": "e" * 64}},
            "candidate": candidate, "source_revision": "a" * 40, "lock_sha256": "1" * 64,
            "tokenizer_sha256": "2" * 64, "token_bytes_sha256": "3" * 64, "seed": 42,
            "layout": layout, "model_config": cfg, "stages": stages,
            "trainable_parameters": 55_640_546, "flops_per_position": 97_913_520,
            "planned_lineage_flops": sum(stage["flops"] for stage in stages)}


def _resource(backend, *, world_size=1):
    resource = {"layout": {"batch_size": 256, "world_size": world_size, "device": "fixture GPU",
                           "device_type": "cuda", "dtype": "torch.bfloat16", "backend": backend,
                           "torch_version": "fixture"}, "allocated_gpus": world_size, "environment_sha256": _ENV}
    if backend == _FA3:
        resource["fa3_kernel_sha256"] = _KERNEL
    return resource


def _accounting(plans, *, budget=_BUDGET):
    arms = {}
    for plan in plans:
        layout = plan["layout"]
        train = _resource(layout["backend"], world_size=layout["world_size"])
        rl = _resource(layout["backend"])
        if layout["backend"] == _FA3:
            rl["fa3_kernel_sha256"] = "b" * 64
        entry = {"train": train, "rl_layout": layout | {"world_size": 1},
                 "rl": rl | {"workload_sha256": "f" * 64, "source_fingerprints": dict(_SOURCES),
                             "requested_tokens_by_domain": budget},
                 "rl_accounting": {"allocated_gpus": 0, "environment_sha256": _ENV}}
        if plan["candidate"] == "C10":
            entry["fa3_window"] = {"schema_version": 1, "tool": "fa3-window", "status": "ok",
                                   "scope": "native_fa3_c10_synthetic_window_launch_qualification",
                                   "source_revision": plan["source_revision"], "config": plan["model_config"],
                                   "layout": train["layout"], "fa3_kernel_sha256": _KERNEL,
                                   "observations": {"training_batch_size": 2},
                                   "checks": dict.fromkeys(("training", "prefill", "ordinary_decode", "ragged_decode"), True)}
        arms[plan["run_id"]] = entry
    return {"arms": arms, "requested_tokens_by_domain": budget,
            "prepare": {"workload_sha256": "0" * 64, "allocated_gpus": 0, "environment_sha256": _ENV},
            "scorer": _resource(_SDPA) | {"panel_sha256": "4" * 64, "protocol_sha256": "5" * 64}}


def _measured(report):
    phases = [report["prepare"], *(p for arm in report["arms"] for p in arm["phases"])]
    return [{"scope": "measured_mini_phase", "phase": phase["phase"], "operator": "fixture",
             "workload_sha256": phase["workload_sha256"], "measurement_sha256": "9" * 64,
             "occupied_seconds": 1.5} for phase in phases]


class MiniArenaCostTests(unittest.TestCase):
    def test_coverage_when_c10_is_omitted_or_lacks_matched_control(self):
        sdpa = [_plan(f"C{i}") for i in range(12) if i != 10]
        short = quote_mini_arena(sdpa)
        self.assertEqual(short["coverage"]["rl_jobs_both_domains"], 11)
        self.assertEqual(short["coverage"]["development_items"], 10_560)
        self.assertEqual(short["coverage"]["missing_candidates_by_seed"], [{"seed": 42, "candidates": ["C10"]}])
        self.assertIsNone(short["complete_slate_total_including_restart"])

        mixed = quote_mini_arena([*sdpa, _plan("C10", _FA3)])
        self.assertEqual(mixed["coverage"]["development_items"], 11_520)
        self.assertEqual(mixed["native_comparisons"][0]["status"], "missing_exact_fa3_all_l_c0")
        self.assertFalse(mixed["coverage"]["full_slate_planned"])
        self.assertEqual(mixed["status"], "unpriced")

    def test_native_control_must_match_observed_layout_kernel_and_exposure(self):
        plans = [_plan("C0"), _plan("C0", _FA3), _plan("C10", _FA3)]
        self.assertEqual(quote_mini_arena(plans)["native_comparisons"][0]["status"],
                         "unverified_native_layout_or_qualification")
        accounting = _accounting(plans)
        proof = quote_mini_arena(plans, accounting=accounting)["native_comparisons"][0]
        self.assertEqual(proof["matched_fa3_all_l_c0_run_id"], "C0-fa3")
        observed = accounting["arms"]["C10-fa3"]["fa3_window"]["observations"]
        observed["training_batch_size"] = 1
        too_small = quote_mini_arena(plans, accounting=accounting)["native_comparisons"][0]
        self.assertIsNone(too_small["matched_fa3_all_l_c0_run_id"])
        observed["training_batch_size"] = 2

        accounting["arms"]["C0-fa3"]["rl"]["fa3_kernel_sha256"] = "7" * 64
        wrong_kernel = quote_mini_arena(plans, accounting=accounting)["native_comparisons"][0]
        self.assertIsNone(wrong_kernel["matched_fa3_all_l_c0_run_id"])
        plans[1]["stages"][0]["positions"] += 32_768
        wrong_positions = quote_mini_arena(plans, accounting=accounting)["native_comparisons"][0]
        self.assertEqual(wrong_positions["status"], "missing_exact_fa3_all_l_c0")

    def test_native_control_compares_optimizer_schedule_and_separate_rl_layout(self):
        window, control = (_plan(candidate, _FA3, world_size=2) for candidate in ("C10", "C0"))
        plans = [window, control]
        accounting = _accounting(plans)
        entries = accounting["arms"]
        w, c = (entries[p["run_id"]] for p in plans)

        def match():
            return arena_window_controls_match(window, control, c10_train=w["train"], c0_train=c["train"],
                                               c10_rl=w["rl"], c0_rl=c["rl"])

        self.assertTrue(match())
        report = quote_mini_arena(plans, accounting=accounting)
        self.assertEqual(report["native_comparisons"][0]["matched_fa3_all_l_c0_run_id"], "C0-fa3")
        self.assertEqual(report["arms"][0]["rl"]["source_fingerprints"], _SOURCES)
        for index, key, wrong in ((0, "warmdown_ratio", 0.5), (0, "muon_momentum_warmup_steps", 50),
                                  (1, "init_lr_frac", 0.25), (1, "device_batch_size", 4)):
            cfg = control["stages"][index]["user_config"]
            previous = cfg[key]
            cfg[key] = wrong
            with self.subTest(key=key):
                self.assertFalse(match())
            cfg[key] = previous
        c["rl"]["requested_tokens_by_domain"] = _BUDGET | {"math": 2_000_000}
        self.assertFalse(match())
        with self.assertRaisesRegex(ValueError, "common arena budget"):
            quote_mini_arena(plans, accounting=accounting)
        c["rl"]["requested_tokens_by_domain"] = _BUDGET
        c["rl"]["source_fingerprints"]["mbpp"] = "c" * 64
        self.assertFalse(match())
        c["rl_layout"]["world_size"] = 2
        with self.assertRaisesRegex(ValueError, "resolved launch layout"):
            quote_mini_arena(plans, accounting=accounting)

    def test_complete_slate_prices_all_phases_and_both_development_endpoints(self):
        plans = [_plan(f"C{i}", _FA3 if i == 10 else _SDPA) for i in range(12)] + [_plan("C0", _FA3)]
        accounting = _accounting(plans)
        draft = quote_mini_arena(plans, accounting=accounting)
        self.assertEqual(draft["coverage"]["development_scorers"], 26)
        self.assertEqual(draft["coverage"]["development_items"], 12_480)
        self.assertEqual(draft["coverage"]["requested_rl_tokens"], {"math": 13_000_000, "code": 13_000_000})
        self.assertEqual(draft["coverage"]["audit_scorers"], 0)
        self.assertEqual(draft["coverage"]["internal_validation_positions"], {"pt": 13 * 8192, "sft": 13 * 4096})
        self.assertIsNone(draft["quoted_total_including_restart"])

        measured = _measured(draft)
        report = quote_mini_arena(plans, accounting=accounting, quotes=measured)
        self.assertEqual(report["status"], "measured")
        self.assertEqual(report["measured_subtotal"], {"occupied_seconds": 198.0, "occupied_gpu_seconds": 177.0})
        self.assertEqual(report["restart_reserve_one_full_arm"],
                         {"occupied_seconds": 16.5, "occupied_gpu_seconds": 15.0})
        self.assertEqual(report["complete_slate_total_including_restart"],
                         {"occupied_seconds": 214.5, "occupied_gpu_seconds": 192.0})
        for arm in report["arms"]:
            phases = {phase["phase"]: phase for phase in arm["phases"]}
            self.assertEqual(phases["rl"]["required"]["requested_tokens"], {"math": 1_000_000, "code": 1_000_000})
            self.assertEqual(phases["sft_development"]["required"]["items"], 480)
            self.assertEqual(phases["rl_development"]["required"]["child_of"], arm["rl"]["sft_parent"])

        omitted = next(row for row in measured if row["phase"] == "rl_development")
        incomplete = quote_mini_arena(plans, accounting=accounting, quotes=[row for row in measured if row is not omitted])
        self.assertEqual(incomplete["unresolved_phases"],
                         [{"run_id": "C0-sdpa", "phase": "rl_development", "status": "missing_matching_measurement"}])
        self.assertIsNone(incomplete["quoted_total_including_restart"])

    def test_measured_time_must_match_environment_and_workload(self):
        plans = [_plan("C0")]
        accounting = _accounting(plans)
        measured = _measured(quote_mini_arena(plans, accounting=accounting))
        accounting["scorer"]["environment_sha256"] = "8" * 64
        report = quote_mini_arena(plans, accounting=accounting, quotes=measured)
        self.assertEqual([row["phase"] for row in report["unresolved_phases"]], ["sft_development", "rl_development"])
        self.assertIsNone(report["quoted_total_including_restart"])
        for seconds in (True, 0, float("nan"), float("inf")):
            with self.subTest(seconds=seconds), self.assertRaisesRegex(ValueError, "positive measured occupied seconds"):
                quote_mini_arena(plans, accounting=accounting, quotes=[measured[0] | {"occupied_seconds": seconds}])

    def test_cli_reads_exact_plans_budgets_and_quotes(self):
        plans = [_plan("C0")]
        accounting = _accounting(plans, budget={"math": 1_250_000, "code": 1_500_000})
        quotes = _measured(quote_mini_arena(plans, accounting=accounting))
        with TemporaryDirectory() as tmp, redirect_stdout(StringIO()) as stdout:
            paths = [Path(tmp) / name for name in ("plan.json", "accounting.json", "quotes.json")]
            for path, doc in zip(paths, (plans[0], accounting, quotes)):
                path.write_text(json.dumps(doc), encoding="utf-8")
            main([str(paths[0]), "--accounting", str(paths[1]), "--quotes", str(paths[2])])
        report = json.loads(stdout.getvalue())
        self.assertEqual(report["status"], "measured")
        self.assertEqual(report["coverage"]["requested_rl_tokens"], {"math": 1_250_000, "code": 1_500_000})


if __name__ == "__main__":
    unittest.main()
