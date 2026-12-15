"""Tests for `scripts/diagnostics/runtime.py` (`runtime` and `eval-feasibility`)."""

from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from nanochat.checkpoint_manager import save_checkpoint
from nanochat.gpt import GPT, build_model_config
from scripts.diagnostics import runtime


class RuntimeTests(unittest.TestCase):
    def test_causal_pairs_full_and_windowed(self) -> None:
        self.assertEqual(runtime.causal_pairs(4, -1), 10)
        self.assertEqual(runtime.causal_pairs(4, 2), 7)
        self.assertEqual(runtime.causal_pairs(259, 257), 259 * 260 // 2 - 3)

    def test_probe_model_w6b_swiglu_attn_res_and_kv_cache_parity(self) -> None:
        cfg = build_model_config(
            depth=4, aspect_ratio=12, head_dim=16, n_kv_head=3,
            max_seq_len=32, vocab_size=64, mlp_type="swiglu", attn_res_blocks=2, window_pattern="L",
        )
        model = GPT(cfg)
        model.init_weights()
        with sdpa_kernel(SDPBackend.MATH):
            report = runtime.probe_model(model, device=torch.device("cpu"), seq_len=32, check_train=True)
        self.assertEqual(report["status"], "ok")
        self.assertTrue(report["kv_cache_parity"]["passed"])
        self.assertTrue(report["counts"]["train"]["reconciled_within_tolerance"])
        self.assertEqual(report["counts"]["forward"]["attention_calls"], 4)
        self.assertGreater(report["ledger_semantics"]["stage_flops_per_padded_position"], 0)

    def test_runtime_and_eval_feasibility_from_saved_checkpoint(self) -> None:
        cfg = build_model_config(depth=2, aspect_ratio=16, head_dim=16, max_seq_len=32, vocab_size=64, mlp_type="swiglu")
        model = GPT(cfg)
        model.init_weights()
        with tempfile.TemporaryDirectory() as td, sdpa_kernel(SDPBackend.MATH):
            root = Path(td)
            ckpt_dir = root / "ckpt"
            save_checkpoint(ckpt_dir, 3, model.state_dict(), None, {"step": 3, "model_config": asdict(cfg)})
            model_pt = ckpt_dir / "model_000003.pt"
            meta_json = ckpt_dir / "meta_000003.json"

            rt_res = runtime._run_runtime(argparse.Namespace(
                run_id="rt-ckpt", checkpoint=model_pt, metadata=meta_json, device="cpu", probe_length=32, no_train=False,
            ))
            self.assertEqual(rt_res["status"], "ok")
            self.assertEqual(rt_res["checkpoint"]["step"], 3)
            self.assertEqual(rt_res["model"], asdict(cfg))

            ef_res = runtime._run_eval_feasibility(argparse.Namespace(
                run_id="ef-ckpt", checkpoint=model_pt, metadata=meta_json, device="cpu",
                batch_size=2, prompt_len=8, decode_steps=2,
            ))
            self.assertIn(ef_res["status"], {"ok", "failed"})
            self.assertEqual(ef_res["tool"], "eval-feasibility")
            self.assertEqual(ef_res["workload"], {"batch_size": 2, "prompt_len": 8, "decode_steps": 2})
            self.assertGreater(ef_res["projected_eval_seconds"], 0.0)

            # Unknown config field must fail loudly
            bad_meta = root / "bad_meta.json"
            bad_meta.write_text(json.dumps({"step": 3, "model_config": {**asdict(cfg), "bogus": 1}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                runtime._run_runtime(argparse.Namespace(
                    run_id="rt-bad", checkpoint=model_pt, metadata=bad_meta, device="cpu", probe_length=8, no_train=True,
                ))

    def test_runtime_without_checkpoint_uses_build_model_config_head_rounding(self) -> None:
        with sdpa_kernel(SDPBackend.MATH):
            res = runtime._run_runtime(argparse.Namespace(
                run_id="rt-geom", checkpoint=None, metadata=None, device="cpu",
                depth=2, aspect_ratio=25, head_dim=32, max_seq_len=16,
                vocab_size=64, window_pattern="L", mlp_type="swiglu", attn_res_blocks=0,
                probe_length=8, no_train=True,
            ))
        self.assertEqual(res["status"], "ok")
        self.assertEqual(res["model"]["n_head"], 2)
        self.assertEqual(res["model"]["n_embd"], 64)


if __name__ == "__main__":
    unittest.main()
