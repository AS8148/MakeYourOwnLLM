import json
import math
import os
import platform
import unittest
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from nanochat import flash_attention
from nanochat.checkpoint_manager import save_checkpoint
from nanochat.common import COMPUTE_DTYPE
from nanochat.gpt import GPT, GPTConfig
from nanochat.tokenizer import SPECIAL_TOKENS, RustBPETokenizer
from scripts.diagnostics import runtime
from scripts.diagnostics.__main__ import main
from scripts.diagnostics.defaults_probe import (
    _key_spans,
    _Observation,
    _validate_examples,
)
from scripts.diagnostics.runtime import sha256_file


class DefaultsProbeTests(unittest.TestCase):
    def test_direct_assign_rejects_invalid_compute_dtype_before_loading_weights(self):
        with patch("nanochat.gpt.COMPUTE_DTYPE", torch.float16):
            config = GPTConfig(qk_scale=1e-5)  # Valid as a structural FP32 value.
            with (patch.object(torch, "load", side_effect=AssertionError("must validate before loading weights")),
                  self.assertRaisesRegex(ValueError, r"qk_scale.*torch\.float16")):
                runtime._assign_checkpoint_weights(None, config, torch.device("cpu"))

    def test_attention_merges_valid_spans_without_converting_gaps(self):
        spans = list(_key_spans([(1, 2), (2, 4), (0, 8)], 2))
        self.assertEqual(spans, [(0, 5, [(1, 0, 2), (2, 2, 4)]), (6, 9, [(0, 6, 8)])])

    def test_attention_uses_only_selected_causal_window_keys_with_exact_gqa_mapping(self):
        example = {"id": "gqa", "tokens": [0, 0, 0, 0, 0], "queries": [
            {"position": 3, "relevant_keys": [0, 1, 4]}, {"position": 1, "relevant_keys": [4]},
        ]}
        observation = _Observation(example, (0, 1), 15.0, "cpu")
        q = torch.full((1, 5, 4, 2), torch.nan)
        q[0, 1] = 0
        q[0, 3] = torch.tensor([[1., 0], [-1., 0], [1., 0], [-1., 0]]) * math.sqrt(2)
        k = torch.zeros(1, 5, 2, 2)
        k[0, (0, 4), :, 0] = 100
        k[0, 1, :, 0] = torch.tensor([math.log(3), math.log(5)])
        observation.attention(0, q, k, (2, 0))
        observation.attention(1, q, k, (-1, 0))
        report = observation.finish()
        window, full = report["attention"]
        selected, excluded = window["queries"]
        self.assertEqual((selected["first_valid_key_position"], selected["valid_key_count"],
                          selected["eligible_relevant_key_count"]), (1, 3, 1))
        self.assertEqual(selected["uniform_relevant_key_mass"], 1 / 3)
        torch.testing.assert_close(torch.tensor(selected["relevant_key_mass_by_head"]),
                                   torch.tensor([3 / 5, 1 / 7, 5 / 7, 1 / 11]))
        torch.testing.assert_close(torch.tensor(selected["mean_attended_lag_by_head"]),
                                   torch.tensor([7 / 5, 5 / 7, 11 / 7, 7 / 11]))
        self.assertEqual(excluded["relevant_key_mass_by_head"], [0.0] * 4)
        self.assertEqual(full["queries"][0]["eligible_relevant_key_count"], 2)
        self.assertEqual(report["queries"][0]["relevant_keys"], [
            {"position": 0, "token_lag": 3}, {"position": 1, "token_lag": 2}, {"position": 4, "token_lag": -1},
        ])

    def test_attention_and_projection_metrics_preserve_extreme_finite_inputs(self):
        example = {"id": "finite", "tokens": [0, 0], "queries": [{"position": 1, "relevant_keys": [0]}]}
        observation = _Observation(example, (0,), None, "cpu")
        q = torch.tensor([[[[0.]], [[1e20]]]])
        k = torch.tensor([[[[1e20]], [[1e-30]]]])
        observation.attention(0, q, k, (-1, 0))
        observe = observation.projection_hook(0, "attn", "transformer.h.0.attn.c_proj")
        observe(None, (q.flatten(2),), k.flatten(2))
        report = observation.finish()
        self.assertEqual(report["status"], "ok")
        attention = report["attention"][0]["queries"][0]
        self.assertEqual(attention["relevant_key_mass_by_head"], [1.0])
        self.assertEqual(attention["query_rms_by_head"], [q[0, 1, 0, 0].item()])
        self.assertEqual(attention["current_key_rms_by_kv_head"], [k[0, 1, 0, 0].item()])
        features, = report["projection_features"]
        self.assertEqual(features["input_rms"], attention["query_rms_by_head"])
        self.assertEqual(features["output_rms"], attention["current_key_rms_by_kv_head"])

    def test_attention_fails_when_softmax_would_hide_a_nonfinite_key(self):
        example = {"id": "invalid", "tokens": [0, 0], "queries": [{"position": 1, "relevant_keys": [0]}]}
        q = torch.ones(1, 2, 1, 1)
        k = torch.tensor([[[[-torch.inf]], [[0.]]]])
        observation = _Observation(example, (0,), None, "cpu")
        observation.attention(0, q, k, (-1, 0))
        self.assertEqual(observation.finish()["status"], "failed")

    def test_readout_margin_preserves_opposite_sign_finite_fp32_extremes(self):
        example = {"id": "margin", "tokens": [0, 0], "queries": [{"position": 1, "relevant_keys": [0]}]}
        raw = torch.tensor([[[0., 0.], [3e38, -3e38]]], dtype=torch.float32)
        observation = _Observation(example, (), None, "cpu")
        observation.logits(raw, raw)
        report = observation.finish()
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["logits"][0]["raw"]["top_margin"], 2 * raw[0, 1, 0].item())

    def test_readout_distinguishes_existing_ties_from_finite_precision_cap_ties(self):
        example = {"id": "logits", "tokens": [2, 1, 0], "queries": [
            {"position": 2, "relevant_keys": [1], "target_token_id": 1},
            {"position": 0, "relevant_keys": [0]},
        ]}
        raw = torch.tensor([[[6., 6., 1., 0.], [torch.nan, 0., 0., 0.], [500., 510., -550., 1.]]])
        observation = _Observation(example, (), 15.0, "cpu")
        observation.logits(raw, 15 * (raw / 15).tanh())
        report = observation.finish()
        json.dumps(report, allow_nan=False)
        saturated, existing = report["logits"]
        self.assertEqual(saturated["position"], 2)
        self.assertEqual(saturated["raw"], {"top_token_id": 1, "top_margin": 10., "top_tie_count": 1,
                                            "max_abs_logit": 550.})
        self.assertEqual(saturated["effective"], {"top_token_id": 0, "top_margin": 0., "top_tie_count": 2,
                                                  "max_abs_logit": 15.})
        self.assertTrue(saturated["top_token_changed"])
        self.assertEqual(saturated["top_margin_retained_fraction"], 0.)
        self.assertEqual(saturated["fraction_cap_derivative_le_half"], .75)
        self.assertEqual(saturated["target"], {"token_id": 1, "raw_logit": 510., "effective_logit": 15.,
                                               "cap_derivative": 0.})
        self.assertEqual(existing["raw"]["top_tie_count"], 2)
        self.assertEqual(existing["effective"]["top_tie_count"], 2)
        self.assertIsNone(existing["top_margin_retained_fraction"])

        nonfinite = _Observation(example | {"queries": [{"position": 1, "relevant_keys": [0]}]}, (), None, "cpu")
        nonfinite.logits(raw, raw)
        self.assertEqual(nonfinite.finish()["status"], "failed")

    def test_enforces_frozen_example_bounds_and_strict_positions(self):
        config = GPTConfig(sequence_len=32, vocab_size=4)
        example = {"id": "bounded", "tokens": [0] * 32, "queries": [{"position": 1, "relevant_keys": [0]}]}
        _validate_examples([example], config)
        failures = [
            ([], "frozen development token examples"),
            ([example | {"tokens": [0] * 33}], "over-limit token ID"),
            ([example | {"queries": [{"position": 32, "relevant_keys": [0]}]}], "distinct zero-based"),
            ([example | {"queries": [{"position": True, "relevant_keys": [0]}]}], "distinct zero-based"),
            ([example | {"queries": [{"position": 1, "relevant_keys": [0, 0]}]}], "relevant_keys"),
            ([example | {"queries": [{"position": 1, "relevant_keys": [0], "target_token_id": 4}]}], "target_token_id"),
        ]
        for data, error in failures:
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                _validate_examples(data, config)

    def test_accepts_long_context_and_caller_selected_annotation_counts(self):
        config = GPTConfig(sequence_len=2048, vocab_size=4)
        queries = [{"position": pos, "relevant_keys": [*range(33), 2047]} for pos in range(2031, 2048)]
        examples = [{"id": f"long-{i}", "tokens": [0] * config.sequence_len, "queries": queries} for i in range(9)]
        _validate_examples(examples, config)

    def test_cli_strictly_loads_pinned_snapshot_and_reports_named_shared_visits(self):
        tokenizer = RustBPETokenizer.train_from_iterator(["synthetic probe fixture"], 256 + len(SPECIAL_TOKENS))
        config = GPTConfig(sequence_len=8, vocab_size=tokenizer.get_vocab_size(), n_layer=12, n_head=4, n_kv_head=2,
                           n_embd=32, window_pattern="S", shared_depth=True, rope_base=10_000., qk_scale=0.75,
                           logit_softcap=None)
        with TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]):
            root = Path(tmp)
            tokenizer.save(root / "tokenizer")
            checkpoint = root / "chatsft_checkpoints" / "tiny"
            torch.manual_seed(91)
            model = GPT(config)
            model.init_weights()
            model.eval()
            with torch.no_grad():
                model.transformer.h[2].mlp.c_proj.weight.fill_(0.01)
                with patch.object(flash_attention, "USE_FA3", False):
                    inputs = torch.tensor([[9, 8, 7, 6, 5, 4]])
                    expected_logits = model(inputs)
            save_checkpoint(checkpoint, 7, model.state_dict(), None, {"step": 7, "model_config": asdict(config)})
            examples = root / "frozen.json"
            examples.write_text(json.dumps([{"id": "frozen", "tokens": [9, 8, 7, 6, 5, 4], "queries": [
                {"position": 5, "relevant_keys": [1, 3], "target_token_id": 7},
                {"position": 2, "relevant_keys": [0, 4]},
            ]}]), encoding="utf-8")
            paths = {"metadata": checkpoint / "meta_000007.json",
                     "tokenizer": root / "tokenizer" / "tokenizer.pkl"}
            pins = {name: sha256_file(path) for name, path in paths.items()}
            argv = ["--run-id", "test", "defaults-probe", "--checkpoint", "sft:tiny:7", "--examples", str(examples)]
            for name, digest in pins.items():
                argv.extend([f"--expect-{name}-sha256", digest])

            def load_offline(*args, **kwargs):
                self.assertFalse(torch.cuda.is_available())
                self.assertFalse(flash_attention.USE_FA3)
                self.assertEqual(os.environ["CUDA_VISIBLE_DEVICES"], "")
                self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
                restored, binding = runtime._load_pinned_diagnostic_checkpoint(*args, **kwargs)
                with torch.inference_mode():
                    torch.testing.assert_close(restored(inputs), expected_logits, atol=0, rtol=0)
                return restored, binding

            weights = checkpoint / "model_000007.pt"
            open_file = open

            def guarded_open(path, *args, **kwargs):
                stream = open_file(path, *args, **kwargs)
                if path in (weights, str(weights)):
                    for name in ("read", "readinto"):
                        orig_read = getattr(stream, name)

                        def guarded_read(*args, read=orig_read, **kwargs):
                            self.assertTrue(torch_load.called, "checkpoint payload read before torch.load")
                            return read(*args, **kwargs)

                        setattr(stream, name, guarded_read)
                return stream

            with (patch.dict("os.environ", {"NANOCHAT_BASE_DIR": tmp}),
                  patch.object(torch.cuda, "is_available", return_value=True),
                  patch.object(GPT, "init_weights", side_effect=AssertionError("checkpoint load must not initialize scratch weights")),
                  patch("nanochat.checkpoint_manager.build_model", side_effect=AssertionError("must use diagnostic assign loader")),
                  patch("builtins.open", guarded_open), patch("io.open", guarded_open),
                  patch.object(torch, "load", wraps=torch.load) as torch_load,
                  patch("scripts.diagnostics.defaults_probe._load_pinned_diagnostic_checkpoint", side_effect=load_offline),
                  patch("scripts.diagnostics.defaults_probe.source_revision", return_value="fixture")):
                stdout, stderr = StringIO(), StringIO()
                with redirect_stdout(stdout), redirect_stderr(stderr):
                    self.assertEqual(main(argv), 0, stderr.getvalue())
                torch_load.assert_called_once()
                self.assertEqual(Path(torch_load.call_args.args[0].name), weights)
                torch_load.reset_mock()
                report = json.loads(stdout.getvalue())
                for artifact in pins:
                    with self.subTest(artifact=artifact):
                        bad_argv = argv.copy()
                        bad_argv[bad_argv.index(f"--expect-{artifact}-sha256") + 1] = "0" * 64
                        stderr = StringIO()
                        with redirect_stderr(stderr):
                            self.assertEqual(main(bad_argv), 2)
                        self.assertIn("digest", stderr.getvalue())
                torch_load.assert_not_called()

            from huggingface_hub import constants

            def require_cached_cuda(*args, **kwargs):
                self.assertEqual(args[1].type, "cuda")
                self.assertTrue(constants.HF_HUB_OFFLINE)
                self.assertEqual(os.environ["HF_HUB_OFFLINE"], "1")
                raise FileNotFoundError("no cached checkpoint fixture")

            stderr = StringIO()
            with (patch.object(constants, "HF_HUB_OFFLINE", False),
                  patch.dict(os.environ, {"HF_HUB_OFFLINE": "0"}),
                  patch.object(torch.cuda, "get_device_name", return_value="fixture"),
                  patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)),
                  patch("scripts.diagnostics.defaults_probe._load_pinned_diagnostic_checkpoint", side_effect=require_cached_cuda),
                  redirect_stderr(stderr)):
                self.assertEqual(main([*argv, "--device", "cuda"]), 2)
                self.assertFalse(constants.HF_HUB_OFFLINE)
                self.assertEqual(os.environ["HF_HUB_OFFLINE"], "0")
            self.assertIn("no cached checkpoint fixture", stderr.getvalue())

        self.assertEqual(tuple(report["checkpoint"][key] for key in ("stage", "tag", "step")), ("sft", "tiny", 7))
        self.assertNotIn("model_sha256", report["checkpoint"])
        self.assertEqual(report["checkpoint"]["meta_sha256"], pins["metadata"])
        self.assertEqual(report["checkpoint"]["tokenizer_sha256"], pins["tokenizer"])
        self.assertEqual(report["model_config"], asdict(config))
        self.assertEqual(report["rotary_buffers_present"], {"cos": True, "sin": True})
        self.assertEqual(report["forward_attention_backend"], "automatic SDPA")
        self.assertEqual(report["runtime"]["compute_dtype"], str(COMPUTE_DTYPE))
        self.assertEqual(report["runtime"]["torch_version"], str(torch.__version__))
        self.assertEqual(report["runtime"]["hardware"]["architecture"], platform.machine())
        row, = report["examples"]
        self.assertNotIn("tokens", row)
        self.assertEqual(len(row["attention"]), config.n_layer)
        self.assertEqual(len(row["projection_features"]), 2 * config.n_layer)
        for visit in row["projection_features"]:
            slot, owner, branch = visit["slot"], visit["matrix_owner"], visit["branch"]
            self.assertEqual(owner, model.block_sources[slot])
            self.assertEqual(visit["projection"], f"transformer.h.{owner}.{branch}.c_proj")
            self.assertEqual(len(visit["input_rms"]), 2)
            self.assertTrue(all(rms > 0 for rms in visit["input_rms"]))
            if owner == 2 and branch == "mlp":
                self.assertEqual(len(visit["output_rms"]), 2)
                self.assertTrue(all(rms > 0 for rms in visit["output_rms"]))
            else:
                self.assertEqual(visit["output_rms"], [0., 0.])
        for layer in row["attention"]:
            self.assertEqual([q["position"] for q in layer["queries"]], [5, 2])
            for query in layer["queries"]:
                self.assertEqual(len(query["query_rms_by_head"]), 4)
                for rms in query["query_rms_by_head"] + query["current_key_rms_by_kv_head"]:
                    self.assertAlmostEqual(rms, 0.75, delta=0.02)
        self.assertEqual([q["position"] for q in row["logits"]], [5, 2])
        first = row["logits"][0]
        self.assertEqual(first["target"]["raw_logit"], expected_logits[0, 5, 7].item())
        for logits in row["logits"]:
            self.assertEqual(logits["raw"], logits["effective"])
            self.assertEqual(logits["cap_derivative_mean"], 1.)
            self.assertEqual(logits["fraction_cap_derivative_le_half"], 0.)


if __name__ == "__main__":
    unittest.main()
