import argparse
import json
import sys
import unittest
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
from typing import ClassVar
from unittest.mock import patch

import torch

from nanochat.gpt import GPT, GPTConfig, Linear
from scripts.diagnostics.runtime import (
    MODEL_TREATMENT_FIELDS,
    _c10_fa3_config,
    _eval_workload,
    _independent_window_attention,
    _load_runtime_checkpoint,
    _probe_eval_feasibility,
    _run,
    _run_eval_feasibility,
    _run_fa3_window,
    _window_cache_checks,
    causal_pairs,
    fa3_kernel_identity,
    probe_model,
    provision_model,
    sha256_file,
)


class TinyTokenizer:
    """Controlled tokens for exercising the actual Engine calculator state machine."""
    specials: ClassVar[dict[str, int]] = {f"<|{name}|>": i for i, name in enumerate(
        ("bos", "assistant_end", "python_start", "python_end", "output_start", "output_end"))}

    def encode_special(self, name):
        return self.specials[name]

    def get_bos_token_id(self):
        return 0

    def encode(self, text):
        return {"1+1": [6, 7, 6], "2": [8]}[text]

    def decode(self, ids):
        if ids == [6, 7, 6]:
            return "1+1"
        raise ValueError(f"unexpected test expression IDs: {ids}")


def config(**updates):
    values = asdict(GPTConfig(sequence_len=6, vocab_size=128, n_layer=2, n_head=2,
                             n_kv_head=1, n_embd=48, window_pattern="L"))
    values.update(updates)
    return values


class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, old_threads)

    def test_actual_grouped_graph_and_engine_tool_termination(self):
        model = provision_model(config(), "cpu", 42)
        model.train()
        report = probe_model(model, length=6, tokenizer=TinyTokenizer())
        self.assertEqual(report["status"], "ok", report)
        self.assertTrue(model.training)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertEqual(report["counts"]["prefill"]["sdpa_calls"][0]["q"], [1, 2, 6, 24])
        self.assertEqual(report["model"]["config"]["n_kv_head"], 1)
        self.assertEqual(report["counts"]["prefill"]["sdpa_calls"][0]["logical_query_key_pairs"], 21)
        self.assertEqual(report["parity"]["cache_shape"], [2, 1, 6, 1, 24])
        self.assertTrue(report["parity"]["ordinary"]["one_token_prompt_and_all_decode_prefixes"]["ok"])
        self.assertTrue(report["parity"]["ordinary"]["one_token_prompt_logits"]["ok"])
        integrity = report["parity"]["cache_integrity"]
        for path in ("ordinary", "ragged"):
            for check in ("cache_offsets", "past_k", "written_k", "untouched_k",
                          "past_v", "written_v", "untouched_v", "attended_positions"):
                self.assertTrue(integrity[path][check]["ok"], (path, check, integrity))
        self.assertTrue(integrity["ragged"]["transferred_k"]["ok"])
        self.assertTrue(integrity["ragged"]["transferred_v"]["ok"])
        self.assertEqual(report["parity"]["additional_model_paths"]["uncached_one_token"]["status"], "not_observed")
        self.assertEqual(report["parity"]["additional_model_paths"]["chunked_prefill_across_existing_prefix"]["status"], "not_observed")
        engine = report["parity"]["engine"]["scripted_tool_and_terminals"]
        self.assertEqual(engine["logical_columns"], [9, 1])
        self.assertEqual(engine["forced_columns"], 3)
        self.assertGreater(engine["physical_ragged_decode_rows"], sum(engine["logical_columns"]))
        for check in ("greedy", "native_greedy"):
            self.assertTrue(report["parity"]["engine"][check]["active_tokens_match_including_terminals"])
        json.dumps(report, allow_nan=False)

    def test_resolved_model_provision_accepts_legacy_stock_or_explicit_treatment_not_partial_fields(self):
        stock = config()
        legacy = {key: value for key, value in stock.items() if key not in MODEL_TREATMENT_FIELDS}
        self.assertEqual(asdict(provision_model(legacy, "cpu", 42).config), stock)
        treated = stock | {"rope_base": None, "qk_norm": False, "qk_scale": 1.0, "logit_softcap": None}
        model = provision_model(treated, "cpu", 42)
        self.assertEqual(asdict(model.config), treated)
        self.assertIsNone(model.cos)
        self.assertIsNone(model.sin)
        self.assertEqual(probe_model(model, length=6, tokenizer=TinyTokenizer())["status"], "ok")
        invalid_configs = (legacy | {"qk_scale": 1.0}, treated | {"typo": 1},
                           {key: value for key, value in treated.items() if key != "laplacian_heads"})
        for invalid in invalid_configs:
            with self.assertRaisesRegex(ValueError, "exactly the resolved"):
                provision_model(invalid, "cpu", 42)

    def test_programmatic_injection_counts_an_additional_executed_projection(self):
        class InjectedGPT(GPT):
            def __init__(self, cfg):
                super().__init__(cfg)
                self.extra_projection = Linear(cfg.vocab_size, cfg.vocab_size, bias=False)
                self.lm_head.register_forward_hook(lambda _head, _args, out: self.extra_projection(out))

            def init_weights(self):
                super().init_weights()
                torch.nn.init.eye_(self.extra_projection.weight)

            def num_scaling_params(self):
                return {"transformer_matrices": sum(p.numel() for p in self.transformer.h.parameters()),
                        "lm_head": self.lm_head.weight.numel() + self.extra_projection.weight.numel()}

        with patch("nanochat.gpt.GPT", InjectedGPT):
            model = provision_model(config(), "cpu", 7)
        report = probe_model(model, length=4)
        self.assertEqual(report["status"], "partial", report)
        self.assertTrue(report["model"]["type"].endswith("InjectedGPT"))
        self.assertIn("extra_projection", [p["module"] for p in report["counts"]["train"]["projections"]])
        self.assertEqual(report["counts"]["train"]["unreconciled_flops"], 0)
        self.assertEqual(report["counts"]["prefill"]["unreconciled_flops"], 0)

    def test_injected_bad_cost_or_ragged_logits_fail(self):
        model = provision_model(config(), "cpu", 17)
        original = model.forward

        def corrupt_ragged(ids, targets=None, kv_cache=None, **kwargs):
            logits = original(ids, targets, kv_cache, **kwargs)
            return logits + 10 if kv_cache is not None and kv_cache.ragged else logits

        with patch.object(model, "forward", side_effect=corrupt_ragged):
            report = probe_model(model, length=4)
        self.assertEqual(report["status"], "failed")
        self.assertFalse(report["parity"]["ragged"][0]["checks"]["logits"]["ok"])
        with patch.object(model, "estimate_flops", return_value=1):
            report = probe_model(model, length=4)
        self.assertEqual(report["status"], "failed")
        self.assertFalse(report["counts"]["train"]["reconciled_within_tolerance"])

    def test_streaming_prefix_reduction_localizes_first_bad_position(self):
        model = provision_model(config(), "cpu", 9)
        original = model.forward

        def corrupt_third(ids, targets=None, kv_cache=None, **kwargs):
            result = original(ids, targets, kv_cache, **kwargs)
            if kv_cache is not None and not kv_cache.ragged and ids.shape[1] == 1 and kv_cache.get_pos() == 3:
                return result + 1
            return result

        with patch.object(model, "forward", side_effect=corrupt_third):
            report = probe_model(model, length=6)
        ordinary = report["parity"]["ordinary"]
        self.assertTrue(ordinary["one_token_prompt_logits"]["ok"])
        self.assertEqual(ordinary["one_token_prompt_and_all_decode_prefixes"]["first_mismatch_position"], 3)
        self.assertAlmostEqual(ordinary["one_token_prompt_and_all_decode_prefixes"]["max_abs"], 1, places=5)
        self.assertEqual(report["status"], "failed")

    def test_cross_shape_values_are_measured_separately_from_exact_writes(self):
        model = provision_model(config(), "cpu", 21)
        attention = model.transformer.h[-1].attn
        with torch.no_grad():
            # Isolate a shape-dependent value residual from the output logits.
            attention.c_proj.weight.zero_()
        with attention.c_v.register_forward_hook(
            lambda _module, args, out: out + 1 if args[0].shape[1] == 1 else out
        ):
            report = probe_model(model, length=6)
        self.assertEqual(report["status"], "partial", report)
        parity = report["parity"]
        self.assertTrue(parity["cache_integrity"]["ordinary"]["written_v"]["ok"])
        self.assertTrue(parity["cache_integrity"]["ragged"]["written_v"]["ok"])
        value = parity["cross_shape_kv"]["ordinary"]["v"]
        self.assertFalse(value["within_logit_tolerance"])
        self.assertGreater(value["max_abs"], 0.5)
        self.assertTrue(any(not row["v"]["within_logit_tolerance"] for row in parity["cross_shape_kv"]["ragged"]))

    def test_externally_corrupted_cache_regions_fail_even_after_attention(self):
        model = provision_model(config(), "cpu", 9)
        original = model.forward

        for region, index in (("past", 0), ("written", 1), ("untouched", 2)):
            with self.subTest(region=region):
                def corrupt(ids, targets=None, kv_cache=None, index=index, **kwargs):
                    logits = original(ids, targets, kv_cache, **kwargs)
                    if kv_cache is not None and not kv_cache.ragged and ids.shape[1] == 1 and kv_cache.get_pos() == 2:
                        kv_cache.k_cache[0, 0, index].add_(1)
                    return logits

                with patch.object(model, "forward", side_effect=corrupt):
                    report = probe_model(model, length=6)
                self.assertEqual(report["status"], "failed")
                self.assertFalse(report["parity"]["cache_integrity"]["ordinary"][f"{region}_k"]["ok"])
                if region == "untouched":
                    self.assertTrue(report["parity"]["ordinary"]["one_token_prompt_and_all_decode_prefixes"]["ok"])

    def test_wrong_attended_values_fail_without_a_cache_write_error(self):
        from nanochat import flash_attention

        model = provision_model(config(), "cpu", 9)
        original = flash_attention._sdpa_attention

        def wrong_key_order(q, k, v, window_size, enable_gqa):
            if q.shape[-2] == 1 and k.shape[-2] == 3:
                k = k.roll(1, dims=-2)
            return original(q, k, v, window_size, enable_gqa)

        with patch.object(flash_attention, "_sdpa_attention", side_effect=wrong_key_order):
            report = probe_model(model, length=6)
        cache = report["parity"]["cache_integrity"]["ordinary"]
        self.assertEqual(report["status"], "failed")
        self.assertTrue(cache["written_k"]["ok"])
        self.assertTrue(cache["attended_positions"]["ok"])
        self.assertFalse(cache["attended_k"]["ok"])

    def test_mask_check_rejects_same_number_of_wrong_keys(self):
        from torch.nn import functional as F

        from nanochat import flash_attention

        model = provision_model(config(), "cpu", 11)
        original = flash_attention._sdpa_attention

        def displaced(q, k, v, window_size, enable_gqa):
            if q.shape[-2] == k.shape[-2] == 4:
                mask = torch.ones((4, 4), dtype=torch.bool, device=q.device).tril().roll(1, dims=1)
                return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=enable_gqa)
            return original(q, k, v, window_size, enable_gqa)

        with patch.object(flash_attention, "_sdpa_attention", side_effect=displaced):
            report = probe_model(model, length=4)
        calls = report["counts"]["prefill"]["sdpa_calls"]
        self.assertEqual([call["logical_query_key_pairs"] for call in calls], [10, 10])
        self.assertTrue(all(not call["matches_independent_causal_window"] for call in calls))
        self.assertEqual(report["status"], "failed")

    def test_detects_inclusive_window_edge_and_strict_config(self):
        self.assertEqual(causal_pairs(4, -1), 10)
        self.assertEqual(causal_pairs(4, 2), 7)
        cfg = config()
        cfg.pop("n_kv_head")
        with self.assertRaisesRegex(ValueError, "exactly the resolved"):
            provision_model(cfg, "cpu", 42)
        model = provision_model(config(), "cpu", 42)
        model.window_sizes[0] = (1, 0)
        report = probe_model(model, length=6)
        self.assertEqual(report["status"], "partial", report)
        calls = report["counts"]["prefill"]["sdpa_calls"]
        self.assertEqual([call["logical_query_key_pairs"] for call in calls], [11, 21])
        self.assertEqual(report["counts"]["decode"]["sdpa_calls"][0]["k"][-2], 2)
        counts = report["counts"]
        projection = 2 * model.num_matmul_params()
        qkav = 4 * model.config.n_embd
        rate = 3 * (projection + qkav * (2 + model.config.sequence_len))
        self.assertEqual(report["ledger_semantics"]["stage_flops_per_padded_position"], rate)
        self.assertEqual(counts["train"]["official_estimate_flops"], 6 * rate)
        self.assertEqual(counts["prefill"]["logical_attention_flops_including_current"], qkav * (11 + 21))
        self.assertEqual(counts["prefill"]["official_estimate_flops"], 6 * projection + qkav * (11 + 21))
        self.assertEqual(counts["decode"]["logical_attention_flops_including_current"], qkav * (2 + 4))
        self.assertEqual(counts["decode"]["official_estimate_flops"], projection + qkav * (2 + 4))
        for phase, projections in (("train", 18 * projection), ("prefill", 6 * projection), ("decode", projection)):
            with self.subTest(phase=phase):
                count = counts[phase]
                self.assertEqual(count["short_shape_reconciled_estimate_flops"],
                                 projections + count["shape_dense_attention_flops"])
        self.assertGreater(counts["prefill"]["shape_dense_attention_flops"],
                           counts["prefill"]["logical_attention_flops_including_current"])

    def test_checkpoint_receipt_binds_loaded_inputs_and_rejects_replacement(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            model_path = root / "model_000007.pt"
            meta_path = root / "meta_000007.json"
            tokenizer_path = root / "tokenizer" / "tokenizer.pkl"
            model_path.write_bytes(b"fixture weights")
            graph = SimpleNamespace(config=GPTConfig(**config()))
            meta_path.write_text(json.dumps({"step": 7, "model_config": config()}))
            tokenizer_path.parent.mkdir()
            tokenizer_path.write_bytes(b"fixture tokenizer")
            args = argparse.Namespace(checkpoint="base:fixture:7", tokenizer_dir=None, device="cpu",
                                      length=4, tolerance=0.05, seed=42, run_id="fixture")
            with (patch("nanochat.checkpoint_manager.checkpoint_dir_of", return_value=root),
                  patch("nanochat.common.get_base_dir", return_value=root),
                  patch("scripts.diagnostics.runtime.sha256_file", wraps=sha256_file) as hash_file,
                  patch("nanochat.checkpoint_manager.build_model", return_value=(graph, object(), {})) as load,
                  patch("scripts.diagnostics.runtime.probe_model", return_value={"status": "ok"}) as probe):
                result = _run(args)["checkpoint"]
                self.assertEqual((result["stage"], result["tag"], result["step"]), ("base", "fixture", 7))
                self.assertNotIn("model_sha256", result)
                self.assertEqual([result[key] for key in ("meta_sha256", "tokenizer_sha256")],
                                 [sha256_file(path) for path in (meta_path, tokenizer_path)])
                hash_file.assert_called_once_with(tokenizer_path)
                probe.reset_mock()
                pins = {key: result[key] for key in ("meta_sha256", "tokenizer_sha256")}
                load.reset_mock()
                with self.assertRaisesRegex(ValueError, "digest differs from the expected pins"):
                    _load_runtime_checkpoint(args.checkpoint, torch.device("cpu"), expected_digests=pins | {"meta_sha256": "a" * 64})
                load.assert_not_called()
                restored, _, _ = _load_runtime_checkpoint(args.checkpoint, torch.device("cpu"), expected_digests=pins)
                self.assertIs(restored, graph)

                legacy = {key: value for key, value in config().items() if key not in MODEL_TREATMENT_FIELDS}
                legacy.pop("window_pattern")
                meta_path.write_text(json.dumps({"step": 7, "model_config": legacy}))
                self.assertIs(_load_runtime_checkpoint(args.checkpoint, torch.device("cpu"))[0], graph)
                mixed = {key: value for key, value in config().items() if key != "window_pattern"}
                for invalid in (legacy | {"qk_scale": 1.0}, config(unknown=1), mixed):
                    meta_path.write_text(json.dumps({"step": 7, "model_config": invalid}))
                    load.reset_mock()
                    with self.assertRaisesRegex(ValueError, "not fully resolved"):
                        _load_runtime_checkpoint(args.checkpoint, torch.device("cpu"))
                    load.assert_not_called()
                meta_path.write_text(json.dumps({"step": 7, "model_config": config(logit_softcap=None)}))
                with self.assertRaisesRegex(ValueError, "Loaded graph differs from the recorded"):
                    _load_runtime_checkpoint(args.checkpoint, torch.device("cpu"))
                meta_path.write_text(json.dumps({"step": 7, "model_config": config()}))

                def replace_during_load(*args, **kwargs):
                    model_path.write_bytes(b"replacement weights")
                    return graph, object(), {}

                load.side_effect = replace_during_load
                with self.assertRaisesRegex(ValueError, "changed while sealing"):
                    _run(args)
                probe.assert_not_called()

    def test_eval_feasibility_exercises_stock_engine_at_exact_mixed_geometry(self):
        from nanochat.engine import COMPUTE_DTYPE
        from scripts.diagnostics.__main__ import main

        groups = [(240, 2, 4), (16, 5, 1)]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps(config()))
            output = Path(tmp) / "receipt.json"
            with patch("nanochat.engine.use_calculator", side_effect=AssertionError("unexpected tool use")) as calc:
                status = main(["--run-id", "fixture", "--output", str(output), "eval-feasibility",
                               "--config", str(path), "--device", "cpu", "--decode-iterations", "2",
                               *[part for group in groups for part in ("--group", *map(str, group))]])
            self.assertEqual(status, 0)
            report = json.loads(output.read_text())
            calc.assert_not_called()
            self.assertEqual(report["origin"]["config_sha256"], sha256_file(path))
        self.assertEqual(report["status"], "partial", report)
        self.assertIsNone(report["target"]["hardware_observed"])
        self.assertIsNone(report["target"]["backend"])
        self.assertIsNone(report["failure"])
        self.assertEqual(report["timing"]["layout"]["world_size"], 1)
        self.assertEqual(report["timing"]["layout"]["device_type"], "cpu")
        self.assertEqual(report["timing"]["workload"]["dense_cache_sequence_len"], 10)
        self.assertEqual(report["cache"]["observed_shape_per_k_or_v"], [2, 256, 10, 1, 24])
        self.assertEqual(report["cache"]["observed_k_plus_v_bytes"],
                         2 * 2 * 256 * 10 * 24 * (torch.finfo(COMPUTE_DTYPE).bits // 8))
        for phase, iterations in (("ragged_cache_allocation", 1), ("prefill", 256), ("decode", 2)):
            row = report["timing"]["phases"][phase]
            self.assertEqual((row["status"], row["attempted_iterations"], row["iterations"]), ("ok", iterations, iterations))
            self.assertGreater(row["elapsed_seconds"], 0)
            self.assertIsNone(row["peak_allocated_bytes"])
            self.assertIsNone(row["peak_reserved_bytes"])
        json.dumps(report, allow_nan=False)

    def test_eval_feasibility_distinguishes_allocator_oom_and_infrastructure(self):
        model = provision_model(config(), "cpu", 42)
        workload = _eval_workload([(240, 2, 4), (16, 5, 1)], 2)
        stock_zeros = torch.zeros
        for error, kind in ((torch.OutOfMemoryError, "ragged_cache_allocator_oom"), (RuntimeError, "infrastructure")):
            with self.subTest(kind=kind):
                def injected_alloc(*shape, error=error, **kwargs):
                    if shape == (2, 256, 10, 1, 24):
                        raise error("allocation out of memory")
                    return stock_zeros(*shape, **kwargs)

                with patch("torch.zeros", side_effect=injected_alloc):
                    cache, phases, failure = _probe_eval_feasibility(model, workload)
                self.assertEqual(failure["kind"], kind)
                self.assertEqual(failure["phase"], "ragged_cache_allocation")
                self.assertEqual(cache["planned_shape_per_k_or_v"], [2, 256, 10, 1, 24])
                self.assertIsNone(cache["observed_shape_per_k_or_v"])
                self.assertEqual(phases["ragged_cache_allocation"]["status"], "failed")
                self.assertEqual(phases["ragged_cache_allocation"]["attempted_iterations"], 1)
                self.assertEqual(phases["ragged_cache_allocation"]["iterations"], 0)
                self.assertEqual(phases["prefill"]["status"], "not_observed")
                self.assertEqual(phases["decode"]["status"], "not_observed")

        with patch.object(model, "forward", side_effect=torch.OutOfMemoryError("prefill")):
            cache, phases, failure = _probe_eval_feasibility(model, workload)
        self.assertEqual(failure["kind"], "phase_oom")
        self.assertEqual(failure["phase"], "prefill")
        self.assertEqual(phases["ragged_cache_allocation"]["iterations"], 1)
        self.assertEqual(phases["prefill"]["attempted_iterations"], 1)

    def test_eval_feasibility_rejects_invalid_geometry_before_provisioning(self):
        with self.assertRaisesRegex(ValueError, "256 rows"):
            _eval_workload([(128, 2, 4), (127, 5, 1)], 2)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps(config()))
            args = argparse.Namespace(config=path, checkpoint=None, device="cpu", run_id="fixture",
                                      group=[(240, 2, 4), (16, 5, 2)], decode_iterations=2)
            with (patch("scripts.diagnostics.runtime.provision_model") as provision,
                  self.assertRaisesRegex(ValueError, "fit the model context")):
                _run_eval_feasibility(args)
            provision.assert_not_called()

    def test_eval_feasibility_records_unavailable_cuda_without_claiming_oom(self):
        args = argparse.Namespace(device="cuda", run_id="fixture", group=[(240, 2, 4), (16, 5, 1)],
                                  decode_iterations=2)
        with patch("torch.cuda.is_available", return_value=False):
            report = _run_eval_feasibility(args)
        self.assertEqual(report["status"], "not_observed")
        self.assertEqual(report["failure"]["kind"], "infrastructure")
        self.assertIsNone(report["target"]["hardware_observed"])
        self.assertIsNone(report["target"]["backend"])
        self.assertIsNone(report["timing"]["layout"])

    def test_cli_rejects_existing_output_before_running_a_probe(self):
        from contextlib import redirect_stderr
        from io import StringIO

        from scripts.diagnostics.__main__ import main

        with TemporaryDirectory() as tmp:
            output_path = Path(tmp) / "existing.json"
            output_path.write_text("old receipt")
            with patch("scripts.diagnostics.runtime._run") as run, redirect_stderr(StringIO()) as stderr:
                code = main(["--run-id", "fixture", "--output", str(output_path), "runtime", "--config", "unused"])
            self.assertEqual(code, 2)
            self.assertIn("output already exists", stderr.getvalue())
            self.assertEqual(output_path.read_text(), "old receipt")
            run.assert_not_called()

    def test_fa3_window_exact_registered_graphs(self):
        from nanochat.gpt import build_model_config

        for width in (192, 384, 768):
            exact = asdict(build_model_config(aspect_ratio=width // 12, head_dim=width // 6, window_pattern="SSSL"))
            self.assertEqual(asdict(_c10_fa3_config(exact)), exact)
            for change in ({"window_pattern": "L"}, {"n_kv_head": 3}, {"n_head": 8},
                           {"sequence_len": 2048}, {"sequence_len": 1024.0}, {"n_layer": 8},
                           {"qk_scale": 0.9}, {"n_embd": 256}):
                with self.subTest(width=width, change=change), self.assertRaisesRegex(ValueError, "exact resolved"):
                    _c10_fa3_config(exact | change)
        with self.assertRaisesRegex(ValueError, "exact resolved"):
            _c10_fa3_config([])

    def test_fa3_window_command_refuses_cpu_and_sdpa_without_loading_a_model(self):
        args = argparse.Namespace(world_size=1)
        with patch("torch.cuda.is_available") as cuda, self.assertRaisesRegex(ValueError, "--microbatch"):
            _run_fa3_window(argparse.Namespace(world_size=1, microbatch=0))
        cuda.assert_not_called()
        with patch("torch.cuda.is_available", return_value=False), \
                self.assertRaisesRegex(ValueError, "requires BF16 CUDA and stock FA3"):
            _run_fa3_window(args)
        with patch("torch.cuda.is_available", return_value=True), \
                patch("nanochat.flash_attention.HAS_FA3", True), \
                patch("nanochat.flash_attention.USE_FA3", False), \
                patch("nanochat.common.COMPUTE_DTYPE", torch.bfloat16), \
                self.assertRaisesRegex(ValueError, "SDPA is not a qualification fallback"):
            _run_fa3_window(args)

    def test_fa3_kernel_identity_binds_wrapper_and_native_bytes_not_checkout_path(self):
        def fingerprint(root, binary, wrapper=b"stock wrapper", load_native=True):
            package = ModuleType("fa3_kernel_identity_fixture")
            package.__file__ = str(root / "__init__.py")
            interface = ModuleType(package.__name__ + ".flash_attn_interface")
            interface.__package__ = package.__name__
            interface.__file__ = str(root / "flash_attn_interface.py")
            native = ModuleType(package.__name__ + "._C")
            native.__file__ = str(root / "_C.abi3.so")
            for module, data in ((package, b"init"), (interface, wrapper), (native, binary)):
                Path(module.__file__).write_bytes(data)
            modules = [package, interface, native] if load_native else [package, interface]
            with patch.dict(sys.modules, {m.__name__: m for m in modules}), \
                    patch("nanochat.flash_attention._fa3", interface), \
                    patch("nanochat.flash_attention.USE_FA3", True):
                return fa3_kernel_identity()

        with TemporaryDirectory() as first, TemporaryDirectory() as second:
            a, b = Path(first), Path(second)
            original = fingerprint(a, b"FA3 binary v1")
            self.assertRegex(original, "^[0-9a-f]{64}$")
            self.assertEqual(original, fingerprint(b, b"FA3 binary v1"))
            self.assertNotEqual(original, fingerprint(a, b"FA3 binary v2"))
            self.assertNotEqual(original, fingerprint(a, b"FA3 binary v1", wrapper=b"new wrapper"))
            with self.assertRaisesRegex(ValueError, "compiled artifact"):
                fingerprint(a, b"on disk but not loaded", load_native=False)

    def test_fa3_window_refuses_dirty_executable_source_before_qualification(self):
        from nanochat.gpt import build_model_config

        revision = "1" * 40
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "config.json"
            path.write_text(json.dumps(asdict(build_model_config(window_pattern="SSSL"))))
            args = argparse.Namespace(world_size=1, config=path)
            with (patch("torch.cuda.is_available", return_value=True),
                  patch("nanochat.flash_attention.HAS_FA3", True),
                  patch("nanochat.flash_attention.USE_FA3", True),
                  patch("nanochat.common.COMPUTE_DTYPE", torch.bfloat16),
                  patch("scripts.diagnostics.decision._official_layout"),
                  patch("scripts.diagnostics.runtime.source_revision", return_value=revision),
                  patch("scripts.diagnostics.runtime.subprocess.check_output", return_value=b" M scripts/base_train.py\n") as status,
                  patch("scripts.diagnostics.runtime.fa3_kernel_identity") as identity,
                  patch("scripts.diagnostics.runtime.provision_model") as provision,
                  self.assertRaisesRegex(ValueError, "committed, clean executable source")):
                _run_fa3_window(args)
            self.assertEqual(status.call_args.args[0][:3], ["git", "status", "--porcelain"])
            identity.assert_not_called()
            provision.assert_not_called()

    def test_fa3_window_reference_uses_inclusive_edge(self):
        # QK=0 means the output is the unweighted mean of each exact key interval.
        q = k = torch.zeros(1, 5, 1, 1)
        v = torch.tensor([0., 1., 2., 3., 9.]).view_as(q)
        local = _independent_window_attention(q, k, v, causal=True, window_size=(2, 0))
        full = _independent_window_attention(q, k, v, causal=True, window_size=(5, 0))
        torch.testing.assert_close(local.flatten(), torch.tensor([0, 0.5, 1, 2, 14/3]))
        torch.testing.assert_close(full.flatten(), torch.tensor([0, 0.5, 1, 1.5, 3]))

    def test_fa3_window_comparison_logic_cpu_does_not_claim_native_evidence(self):
        from torch.nn.attention import SDPBackend, sdpa_kernel

        model = provision_model(config(n_kv_head=2), "cpu", 42).eval()
        model.window_sizes[0] = (2, 0)
        ids = torch.tensor([[1, 3, 4, 5, 6, 7], [7, 5, 6, 4, 3, 1]])
        with patch("nanochat.flash_attention.USE_FA3", False), sdpa_kernel(SDPBackend.MATH):
            details = _window_cache_checks(model, ids, left=2, atol=0.002, rtol=0.02)
            self.assertEqual({phase: len(rows) for phase, rows in details.items()},
                             {"prefill": 1, "ordinary_decode": 6, "ragged_decode": 4})
            self.assertTrue(all(row["ok"] for rows in details.values() for row in rows))
            original_forward = model.forward

            def corrupt_ragged(ids, *, kv_cache=None):
                logits = original_forward(ids, kv_cache=kv_cache)
                return logits + 1 if kv_cache is not None and kv_cache.ragged else logits

            with patch.object(model, "forward", corrupt_ragged):
                details = _window_cache_checks(model, ids, left=2, atol=0.002, rtol=0.02)
            self.assertTrue(all(row["ok"] for row in details["prefill"] + details["ordinary_decode"]))
            self.assertTrue(all(not row["ok"] for row in details["ragged_decode"]))


if __name__ == "__main__":
    unittest.main()
