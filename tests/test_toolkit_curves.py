"""Tests for Stage-C-native `scripts/diagnostics/curves.py` (`checkpoint-curve-freeze` & `checkpoint-curve`)."""

from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import torch
from tiktoken import Encoding
from torch.nn.attention import SDPBackend, sdpa_kernel

from nanochat.checkpoint_manager import save_checkpoint
from nanochat.gpt import GPT, build_model_config
from nanochat.tokenizer import SPECIAL_TOKENS, RustBPETokenizer
from scripts.diagnostics import curves


def _byte_tokenizer() -> RustBPETokenizer:
    ranks = {bytes([i]): i for i in range(256)}
    specials = {tok: 256 + i for i, tok in enumerate(SPECIAL_TOKENS)}
    return RustBPETokenizer(Encoding(name="curves-test", pat_str=r"(?s).+", mergeable_ranks=ranks, special_tokens=specials), "<|bos|>")


class CheckpointCurvesTest(unittest.TestCase):
    def test_domain_classification_for_stageC_aliases(self) -> None:
        self.assertEqual(curves._domain_for_alias("final_finemath_checked"), "math")
        self.assertEqual(curves._domain_for_alias("final_finemath_complement"), "math")
        self.assertEqual(curves._domain_for_alias("final_codeparrot_clean"), "python")
        self.assertEqual(curves._domain_for_alias("fineweb_pt15"), "web")

    def test_freeze_and_score_stageC_mixture_end_to_end(self) -> None:
        tok = _byte_tokenizer()
        with tempfile.TemporaryDirectory() as td, sdpa_kernel(SDPBackend.MATH):
            base = Path(td)
            tok_dir = base / "tokenizer"
            tok.save(tok_dir)
            specials = {tok.encode_special(s) for s in tok.get_special_tokens()}
            tbytes = [0 if i in specials else len(tok.decode_single_token_bytes(i)) for i in range(tok.get_vocab_size())]
            torch.save(torch.tensor(tbytes, dtype=torch.int32), tok_dir / "token_bytes.pt")

            for alias, text in (
                ("final_finemath_checked", "Problem: compute 12 + 30 = 42 and verify carefully. " * 6),
                ("final_codeparrot_clean", "def solve(xs):\n    return sum(x * x for x in xs)\n" * 6),
            ):
                val_dir = base / "data" / alias / "val"
                val_dir.mkdir(parents=True)
                pq.write_table(pa.table({"text": [text] * 4}), val_dir / "00000.parquet")

            mix_path = base / "mix.json"
            mix_path.write_text(json.dumps({"final_finemath_checked": 0.5, "final_codeparrot_clean": 0.5}), encoding="utf-8")

            frozen = curves._freeze_command(argparse.Namespace(
                run_id="curve-freeze",
                mixture=mix_path,
                aliases=None,
                base_dir=base,
                seq_len=16,
                sequences_per_alias=2,
            ))
            self.assertEqual(frozen["status"], "ok")
            self.assertEqual(set(frozen["streams"].keys()), {"final_finemath_checked", "final_codeparrot_clean"})
            self.assertEqual(frozen["streams"]["final_finemath_checked"]["domain"], "math")
            self.assertEqual(frozen["streams"]["final_codeparrot_clean"]["domain"], "python")
            self.assertEqual(frozen["streams"]["final_finemath_checked"]["sequence_count"], 2)

            frozen_path = base / "frozen.json"
            frozen_path.write_text(json.dumps(frozen), encoding="utf-8")

            cfg = build_model_config(
                depth=2, aspect_ratio=16, head_dim=16, max_seq_len=32,
                vocab_size=tok.get_vocab_size(), mlp_type="swiglu",
            )
            model = GPT(cfg)
            model.init_weights()
            ckpt_dir = base / "base_checkpoints" / "w6b"
            save_checkpoint(ckpt_dir, 5, model.state_dict(), None, {"step": 5, "model_config": asdict(cfg)})

            curve = curves._curve_command(argparse.Namespace(
                run_id="curve-eval",
                frozen=frozen_path,
                checkpoint=[f"{ckpt_dir / 'model_000005.pt'},{ckpt_dir / 'meta_000005.json'}"],
                base_dir=base,
                device="cpu",
                batch_size=2,
            ))
            self.assertEqual(curve["status"], "ok")
            self.assertEqual(curve["frozen_stream_sha256"], frozen["stream_sha256"])
            self.assertEqual(len(curve["points"]), 1)
            pt = curve["points"][0]
            self.assertEqual(pt["step"], 5)
            for alias in ("final_finemath_checked", "final_codeparrot_clean"):
                self.assertGreater(pt["metrics"][alias]["bpb"], 0.0)
                self.assertGreater(pt["metrics"][alias]["scored_bytes"], 0)


if __name__ == "__main__":
    unittest.main()
