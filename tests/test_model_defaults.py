"""Regression tests for default model architecture flags and checkpoint metadata parity."""

import argparse
import unittest
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from nanochat.checkpoint_manager import build_model as load_checkpoint_model
from nanochat.checkpoint_manager import save_checkpoint
from nanochat.common import COMPUTE_DTYPE
from nanochat.engine import KVCache
from nanochat.gpt import (
    GPT,
    GPTConfig,
    add_model_architecture_arguments,
    apply_rotary_emb,
    build_model_config,
    model_architecture_argv,
)
from nanochat.tokenizer import SPECIAL_TOKENS, RustBPETokenizer

TINY = {"depth": 2, "aspect_ratio": 16, "head_dim": 8, "max_seq_len": 8, "n_kv_head": 2}
IDS = torch.tensor([[1, 3, 14, 31, 28, 47]])
STOCK = {"rope_base": 100_000.0, "qk_norm": True, "qk_scale": 1.2, "attn_output_init_std": 0.0,
             "mlp_output_init_std": 0.0, "logit_softcap": 15.0}


def make_model(config, seed=42):
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device="cpu")
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        model.init_weights()
        final_rng = torch.random.get_rng_state()
    return model.eval(), final_rng


class Recorder:
    def __init__(self):
        self.attention_calls = []
        self.readout = None

    def attention(self, slot, q, k, window_size):
        self.attention_calls.append((slot, q, k, window_size))

    def logits(self, raw, effective):
        self.readout = raw, effective


class ModelDefaultsTest(unittest.TestCase):
    def test_native_cli_roundtrip_and_validation(self):
        parser = argparse.ArgumentParser()
        add_model_architecture_arguments(parser)
        for key, value in STOCK.items():
            self.assertEqual(getattr(GPTConfig(), key), value)
            self.assertEqual(getattr(parser.parse_args([]), key), value)
        self.assertEqual(model_architecture_argv(**STOCK), ["--depth", "12"])
        disabled = {"rope_base": None, "qk_norm": False, "qk_scale": 1, "logit_softcap": None}
        self.assertEqual(model_architecture_argv(**disabled), [
            "--depth", "12", "--rope-base", "none", "--no-qk-norm",
            "--qk-scale", "1", "--logit-softcap", "none",
        ])
        for options in (disabled, {"rope_base": 10_000, "attn_output_init_std": 0.03,
                                       "mlp_output_init_std": 0.04, "logit_softcap": 20}):
            direct = build_model_config(**TINY, **options)
            parsed = parser.parse_args(model_architecture_argv(**TINY, **options))
            resolved = build_model_config(**vars(parsed))
            self.assertEqual(direct, resolved)
            for name in STOCK.keys() - {"qk_norm"}:
                value = getattr(resolved, name)
                if value is not None:
                    self.assertIs(type(value), float)
        for name, value in (
            ("rope_base", 0), ("rope_base", "none"), ("rope_base", float("inf")), ("qk_norm", 1),
            ("qk_norm", None), ("qk_scale", None), ("qk_scale", -1), ("qk_scale", float("nan")),
            ("attn_output_init_std", -0.01), ("attn_output_init_std", False),
            ("mlp_output_init_std", float("inf")), ("mlp_output_init_std", None),
            ("logit_softcap", 0), ("logit_softcap", True),
            ("qk_scale", 1e100), ("attn_output_init_std", 1e-100), ("mlp_output_init_std", 1e100),
            ("logit_softcap", 1e-100), ("logit_softcap", 1e100),
        ):
            with self.subTest(name=name, value=value), self.assertRaisesRegex(ValueError, name):
                build_model_config(**{name: value})

    def test_qk_gain_validation_distinguishes_meta_planning_from_native_init(self):
        with patch("nanochat.gpt.COMPUTE_DTYPE", torch.float16):
            for gain in (1e-10, 1e8):
                with self.subTest(gain=gain):
                    config = build_model_config(**TINY, vocab_size=64, qk_scale=gain)
                    self.assertEqual(config.qk_scale, gain)
                    with torch.device("meta"):
                        model = GPT(config)
                    self.assertGreater(model.estimate_flops(), 0)
                    model.to_empty(device="cpu")
                    with (patch("torch.nn.init.normal_") as normal_init,
                          self.assertRaisesRegex(ValueError, r"qk_scale.*torch.float16")):
                        model.init_weights()
                    normal_init.assert_not_called()
            self.assertEqual(build_model_config(**TINY, qk_scale=0.75).qk_scale, 0.75)
            self.assertEqual(build_model_config(**TINY).qk_scale, 1.2)

    def test_rotary_range_depends_on_frequency_and_last_cached_position(self):
        for base in (1e-100, 1e-49):
            with self.subTest(base=base), self.assertRaisesRegex(ValueError, r"rope_base.*finite FP32"):
                make_model(build_model_config(**TINY, vocab_size=64, rope_base=base))

        # At base 1e-49 the fastest frequency fits FP32; the 80-position
        # cache above overflows but the 40-position cache remains finite.
        for base in (1e-49, 1e100):
            with self.subTest(base=base):
                config = build_model_config(**(TINY | {"max_seq_len": 4}), vocab_size=64, rope_base=base)
                model, _ = make_model(config)
                self.assertTrue(model.cos.isfinite().all())
                self.assertTrue(model.sin.isfinite().all())
                if base > 1:
                    slow_phase = base ** (-2 / TINY["head_dim"])
                    expected = torch.tensor(slow_phase, dtype=COMPUTE_DTYPE).item()
                    self.assertEqual(model.sin[0, 1, 0, 1].item(), expected)

    def test_named_init_streams_leave_all_other_draws_intact(self):
        config = build_model_config(depth=12, aspect_ratio=2, head_dim=8, max_seq_len=8,
                                    vocab_size=64, full_depth_cycle=True)
        stock, rng = make_model(config)
        std = 0.025
        attention, attn_rng = make_model(replace(config, attn_output_init_std=std))
        feedforward, mlp_rng = make_model(replace(config, mlp_output_init_std=std))
        both_config = replace(config, attn_output_init_std=std, mlp_output_init_std=std)
        both, both_rng = make_model(both_config)
        repeated, _ = make_model(both_config)
        another_seed, _ = make_model(both_config, seed=137)
        for rng_after in (attn_rng, mlp_rng, both_rng):
            torch.testing.assert_close(rng_after, rng, atol=0, rtol=0)
        self.assertEqual(both.block_sources, tuple(range(6)) * 2)
        self.assertEqual(stock.num_scaling_params(), both.num_scaling_params())
        self.assertEqual(stock.num_matmul_params(), both.num_matmul_params())
        self.assertEqual(stock.num_stored_matmul_params(), both.num_stored_matmul_params())
        self.assertEqual(stock.estimate_flops(), both.estimate_flops())
        a, m, b, same, other = (model.state_dict() for model in (attention, feedforward, both, repeated, another_seed))
        attn_names, mlp_names = [], []
        for name, baseline in stock.state_dict().items():
            self.assertTrue(torch.equal(b[name], same[name]), name)
            if name.endswith("attn.c_proj.weight"):
                attn_names.append(name)
                self.assertTrue(torch.equal(b[name], a[name]), name)
                self.assertTrue(torch.equal(baseline, m[name]), name)
            elif name.endswith("mlp.c_proj.weight"):
                mlp_names.append(name)
                self.assertTrue(torch.equal(b[name], m[name]), name)
                self.assertTrue(torch.equal(baseline, a[name]), name)
            else:
                for state in (a, m, b):
                    self.assertTrue(torch.equal(baseline, state[name]), name)
                continue
            self.assertEqual(torch.count_nonzero(baseline), 0, name)
            self.assertAlmostEqual(b[name].std().item(), std, delta=0.005)
            self.assertFalse(torch.equal(b[name], other[name]), name)
        self.assertEqual(len(attn_names), 6)
        self.assertEqual(len(mlp_names), 6)
        for attn, mlp in zip(attn_names, mlp_names, strict=True):
            self.assertFalse(torch.equal(b[attn].flatten(), b[mlp].flatten()[:b[attn].numel()]))

    @torch.inference_mode()
    def test_observer_matches_native_qk_and_readout(self):
        variations = ({}, {"rope_base": 10_000, "qk_norm": False, "qk_scale": 0.75, "logit_softcap": 20},
                      {"rope_base": None, "qk_norm": False, "qk_scale": 1.0, "logit_softcap": None})
        for variation in variations:
            expected = STOCK | variation
            with self.subTest(variation=variation), patch("nanochat.flash_attention.USE_FA3", False):
                config = build_model_config(**TINY, vocab_size=49, **variation)
                model, _ = make_model(config)
                model.lm_head.weight.mul_(10_000)
                observer = Recorder()
                captured = {}
                first = model.transformer.h[0].attn
                with ExitStack() as hooks, sdpa_kernel(SDPBackend.MATH):
                    for name, module in (("q", first.c_q), ("k", first.c_k), ("logits", model.lm_head)):
                        hooks.enter_context(module.register_forward_hook(
                            lambda _m, _args, result, name=name, captured=captured: captured.__setitem__(name, result)))
                    output = model._forward_logits(IDS, None, defaults_observer=observer)
                self.assertEqual(len(observer.attention_calls), config.n_layer)
                self.assertEqual([entry[0] for entry in observer.attention_calls], list(range(config.n_layer)))
                self.assertEqual([entry[3] for entry in observer.attention_calls], model.window_sizes)
                if expected["rope_base"] is None:
                    self.assertIsNone(model.cos)
                    self.assertIsNone(model.sin)
                else:
                    inv_freq = 1.0 / expected["rope_base"] ** (torch.arange(0, TINY["head_dim"], 2) / TINY["head_dim"])
                    phase = torch.outer(torch.arange(IDS.size(1), dtype=torch.float32), inv_freq)
                    cos = phase.cos().to(COMPUTE_DTYPE)[None, :, None, :]
                    sin = phase.sin().to(COMPUTE_DTYPE)[None, :, None, :]
                    torch.testing.assert_close(model.cos[:, :IDS.size(1)], cos, atol=0, rtol=0)
                    torch.testing.assert_close(model.sin[:, :IDS.size(1)], sin, atol=0, rtol=0)
                for actual, name in zip(observer.attention_calls[0][1:3], ("q", "k"), strict=True):
                    reference = captured[name].view_as(actual)
                    if expected["rope_base"] is not None:
                        reference = apply_rotary_emb(reference, cos, sin)
                    if expected["qk_norm"]:
                        reference = F.rms_norm(reference, (TINY["head_dim"],))
                    reference = reference * expected["qk_scale"]
                    torch.testing.assert_close(actual, reference, atol=0, rtol=0)
                raw, effective = observer.readout
                self.assertEqual(raw.dtype, torch.float32)
                torch.testing.assert_close(raw, captured["logits"][..., :config.vocab_size].float(), atol=0, rtol=0)
                self.assertIs(effective, output)
                if expected["logit_softcap"] is None:
                    self.assertIs(raw, effective)
                else:
                    cap = expected["logit_softcap"]
                    self.assertGreater(raw.abs().max().item(), cap)
                    torch.testing.assert_close(effective, cap * torch.tanh(raw / cap), atol=0, rtol=0)
                with sdpa_kernel(SDPBackend.MATH):
                    torch.testing.assert_close(model(IDS), output, atol=0, rtol=0)

    @torch.inference_mode()
    def test_nope_reload_and_native_cached_forwards_skip_rotation(self):
        tokenizer = RustBPETokenizer.train_from_iterator(["synthetic fixture"], 256 + len(SPECIAL_TOKENS))
        config = build_model_config(**TINY, vocab_size=tokenizer.get_vocab_size(), rope_base=None, qk_norm=False,
                                    logit_softcap=None, attn_output_init_std=0.025, mlp_output_init_std=0.025)

        def cache(rows=1, *, ragged=False):
            return KVCache(rows, config.n_kv_head, config.sequence_len, TINY["head_dim"], config.n_layer,
                           device="cpu", dtype=COMPUTE_DTYPE, ragged=ragged)

        tol = {"atol": 1e-6, "rtol": 2e-5} if COMPUTE_DTYPE == torch.float32 else {"atol": 3e-4, "rtol": 1e-2}
        with (TemporaryDirectory() as tmp, torch.random.fork_rng(devices=[]), sdpa_kernel(SDPBackend.MATH),
              patch("nanochat.flash_attention.USE_FA3", False),
              patch.object(GPT, "_precompute_rotary_embeddings", side_effect=AssertionError("rotary allocation")),
              patch("nanochat.gpt.apply_rotary_emb", side_effect=AssertionError("rotary computation"))):
            fresh, _ = make_model(config)
            fresh.smear_lambda.fill_(0.5)
            full = fresh(IDS)
            tokenizer_dir = Path(tmp) / "tokenizer"
            tokenizer.save(tokenizer_dir)
            save_checkpoint(tmp, 1, fresh.state_dict(), None, {"step": 1, "model_config": asdict(config)})
            model, _, _ = load_checkpoint_model(tmp, 1, torch.device("cpu"), "eval", tokenizer_dir=tokenizer_dir)
            self.assertEqual(model.config, config)
            self.assertIsNone(model.cos)
            self.assertIsNone(model.sin)
            torch.testing.assert_close(model(IDS), full, atol=0, rtol=0)

            ordinary = cache()
            with self.assertRaisesRegex(ValueError, "uncached"):
                model._forward_logits(IDS, ordinary, defaults_observer=Recorder())
            self.assertEqual(ordinary.get_pos(), 0)
            torch.testing.assert_close(model(IDS[:, :3], kv_cache=ordinary), full[:, :3], **tol)
            for i in range(3, IDS.size(1)):
                torch.testing.assert_close(model(IDS[:, i:i+1], kv_cache=ordinary), full[:, i:i+1], **tol)
            self.assertEqual(ordinary.get_pos(), IDS.size(1))

            ragged = cache(rows=2, ragged=True)
            for row, length in enumerate((1, 3)):
                prefix = cache()
                model(IDS[:, :length], kv_cache=prefix)
                ragged.prefill_rows(prefix, row, row + 1)
            new_token = torch.tensor([[8], [19]])
            actual = model(new_token, kv_cache=ragged)
            for row, length in enumerate((1, 3)):
                sequence = torch.cat((IDS[:, :length], new_token[row:row+1]), dim=1)
                torch.testing.assert_close(actual[row:row+1], model(sequence)[:, -1:], **tol)
            self.assertEqual(ragged.cache_seqlens.tolist(), [2, 4])
