"""Tests for `scripts/diagnostics/defaults_probe.py`."""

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
from scripts.diagnostics import defaults_probe as dp


class DefaultsProbeTests(unittest.TestCase):
    def test_key_spans_merges_overlapping_windows_and_splits_gaps(self) -> None:
        spans = list(dp._key_spans([(0, 2), (1, 3), (2, 10)], left=2))
        self.assertEqual(
            spans,
            [
                (0, 4, [(0, 0, 2), (1, 1, 3)]),
                (8, 11, [(2, 8, 10)]),
            ],
        )
        full_spans = list(dp._key_spans([(0, 2), (1, 10)], left=-1))
        self.assertEqual(full_spans, [(0, 11, [(0, 0, 2), (1, 0, 10)])])

    def test_attention_metrics_gqa_and_nonfinite_key(self) -> None:
        q = torch.randn(4, 8)
        keys = torch.randn(2, 8, 5)
        metrics = dp._attention_metrics(q, keys, [1, 3])
        self.assertEqual(tuple(metrics["relevant_key_mass_by_head"].shape), (4,))
        self.assertEqual(tuple(metrics["current_key_rms_by_kv_head"].shape), (2,))
        for val in metrics["relevant_key_mass_by_head"].tolist():
            self.assertGreaterEqual(val, 0.0)
            self.assertLessEqual(val, 1.0 + 1e-6)

        bad_keys = keys.clone()
        bad_keys[0, 0, 1] = float("nan")
        bad_metrics = dp._attention_metrics(q, bad_keys, [1])
        self.assertTrue(torch.isnan(bad_metrics["peak_key_mass_by_head"][0]).item())

    def test_top_metrics_exact_ties(self) -> None:
        logits = torch.tensor([[5.0, 5.0, 1.0, -3.0], [2.0, -1.0, 0.5, 0.0]])
        m = dp._top_metrics(logits)
        self.assertEqual(m["top_margin"][0].item(), 0.0)
        self.assertEqual(m["top_tie_count"][0].item(), 2)
        self.assertEqual(m["top_token_id"][1].item(), 0)
        self.assertAlmostEqual(m["top_margin"][1].item(), 1.5)
        self.assertEqual(m["top_tie_count"][1].item(), 1)

    def test_defaults_probe_end_to_end_on_saved_checkpoint(self) -> None:
        cfg = build_model_config(
            depth=2, aspect_ratio=16, head_dim=16, n_kv_head=2,
            max_seq_len=16, vocab_size=64, mlp_type="swiglu", attn_res_blocks=2, window_pattern="L",
        )
        model = GPT(cfg)
        model.init_weights()
        with tempfile.TemporaryDirectory() as td, sdpa_kernel(SDPBackend.MATH):
            root = Path(td)
            ckpt_dir = root / "ckpt"
            save_checkpoint(ckpt_dir, 2, model.state_dict(), None, {"step": 2, "model_config": asdict(cfg)})
            examples = [
                {
                    "id": "ex-1",
                    "tokens": [1, 5, 9, 13, 17, 21],
                    "queries": [{"position": 4, "relevant_keys": [1, 2], "target_token_id": 17}],
                }
            ]
            ex_path = root / "examples.json"
            ex_path.write_text(json.dumps(examples), encoding="utf-8")

            receipt = dp._run(argparse.Namespace(
                run_id="dp-test",
                checkpoint=ckpt_dir / "model_000002.pt",
                metadata=ckpt_dir / "meta_000002.json",
                examples=ex_path,
                device="cpu",
            ))
            self.assertEqual(receipt["status"], "ok")
            self.assertEqual(receipt["tool"], "defaults-probe")
            self.assertEqual(len(receipt["examples"]), 1)
            ex_out = receipt["examples"][0]
            self.assertEqual(len(ex_out["attention"]), 2)
            self.assertEqual(len(ex_out["projection_features"]), 4)
            self.assertEqual(len(ex_out["logits"]), 1)

            bad_ex = root / "bad_examples.json"
            bad_ex.write_text(
                json.dumps([{"id": "bad", "tokens": [1, 999], "queries": [{"position": 1, "relevant_keys": [0]}]}]),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                dp._run(argparse.Namespace(
                    run_id="dp-bad",
                    checkpoint=ckpt_dir / "model_000002.pt",
                    metadata=ckpt_dir / "meta_000002.json",
                    examples=bad_ex,
                    device="cpu",
                ))


if __name__ == "__main__":
    unittest.main()
