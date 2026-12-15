"""Tests for `scripts/diagnostics/exposure.py` (`exposure-pt`, `exposure-sft`, `exposure-match`, `replay`)."""

from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from tiktoken import Encoding

from nanochat.tokenizer import SPECIAL_TOKENS, RustBPETokenizer
from scripts.diagnostics import exposure


def _byte_tokenizer() -> RustBPETokenizer:
    ranks = {bytes([i]): i for i in range(256)}
    specials = {tok: 256 + i for i, tok in enumerate(SPECIAL_TOKENS)}
    return RustBPETokenizer(Encoding(name="exp-test", pat_str=r"(?s).+", mergeable_ranks=ranks, special_tokens=specials), "<|bos|>")


class _TinySFTDataset:
    def __init__(self, count: int = 16) -> None:
        self._rows = [
            {
                "messages": [
                    {"role": "user", "content": f"Add {i} and {i + 1}."},
                    {"role": "assistant", "content": f"The answer is {2 * i + 1}."},
                ]
            }
            for i in range(count)
        ]

    def __len__(self) -> int:
        return len(self._rows)

    def __getitem__(self, idx: int) -> dict:
        return self._rows[idx]


class ExposureTests(unittest.TestCase):
    def test_layout_validation(self) -> None:
        layout = exposure.Layout(seq_len=16, microbatch=2, world_size=2, accumulation=2)
        self.assertEqual(layout.positions_per_step, 128)
        with self.assertRaises(ValueError):
            exposure.Layout(seq_len=0, microbatch=2, world_size=1, accumulation=1)

    def test_lossless_and_bestfit_pt_traces_with_annealing_and_replay(self) -> None:
        tok = _byte_tokenizer()
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            tok.save(base / "tokenizer")
            src_a = base / "data" / "src_a" / "train"
            src_b = base / "data" / "src_b" / "train"
            src_a.mkdir(parents=True)
            src_b.mkdir(parents=True)
            (base / "data" / "src_a" / "manifest.json").write_text('{"fingerprint":"' + "a" * 64 + '"}', encoding="utf-8")
            (base / "data" / "src_b" / "manifest.json").write_text('{"fingerprint":"' + "b" * 64 + '"}', encoding="utf-8")
            pq.write_table(pa.table({"text": [f"Alpha math doc {i}: 2 + 2 = 4. " * 4 for i in range(24)]}), src_a / "00000.parquet")
            pq.write_table(pa.table({"text": [f"def beta_{i}(x):\n    return x + {i}\n" * 4 for i in range(24)]}), src_b / "00000.parquet")

            layout = exposure.Layout(seq_len=16, microbatch=2, world_size=2, accumulation=2)
            source_paths = {"src_a": [str(src_a / "00000.parquet")], "src_b": [str(src_b / "00000.parquet")]}

            # Lossless packing with annealing switch at 50% of horizon=4 (start_batch = round(0.5 * 4) * 2 = 4)
            t1 = exposure._trace_lossless_pt(
                tok,
                [("src_a", 1.0)],
                layout,
                steps=4,
                data_seed=42,
                final_mixture=[("src_b", 1.0)],
                final_mixture_start=0.5,
                horizon=4,
                source_paths=source_paths,
            )
            t2 = exposure._trace_lossless_pt(
                tok,
                [("src_a", 1.0)],
                layout,
                steps=4,
                data_seed=42,
                final_mixture=[("src_b", 1.0)],
                final_mixture_start=0.5,
                horizon=4,
                source_paths=source_paths,
            )
            self.assertEqual(t1["packing"], "lossless")
            self.assertEqual(t1["final_mixture_start_batch"], 4)
            self.assertEqual(t1["stream_sha256"], t2["stream_sha256"])
            self.assertEqual(len(set(t1["step_digests"])), 4)
            self.assertIn("src_a", t1["target_tokens_by_source"])
            self.assertIn("src_b", t1["target_tokens_by_source"])
            self.assertTrue(exposure.compare_streams(t1, t2)["exact_match"])

            # Different seed diverges at step 0
            t3 = exposure._trace_lossless_pt(
                tok,
                [("src_a", 0.5), ("src_b", 0.5)],
                layout,
                steps=4,
                data_seed=7,
                source_paths=source_paths,
            )
            diff = exposure.compare_streams(t1, t3)
            self.assertFalse(diff["exact_match"])
            self.assertEqual(diff["first_divergent_step"], 0)

            # BOS-bestfit + CLI replay & exposure-match commands
            bf = exposure._trace_bestfit_pt(tok, [("src_a", 0.5), ("src_b", 0.5)], layout, steps=2, data_seed=42, source_paths=source_paths)
            self.assertEqual(bf["packing"], "bos_bestfit")
            self.assertEqual(bf["total_positions"], 256)

            rep = exposure._replay_command(argparse.Namespace(
                run_id="rep-1",
                mixture="src_a:0.5,src_b:0.5",
                steps=2,
                seq_len=16,
                microbatch=2,
                world_size=1,
                accumulation=1,
                data_seed=42,
                lossless_packing=True,
                final_mixture=None,
                final_mixture_start=None,
                horizon=None,
                base_dir=base,
            ))
            self.assertEqual(rep["status"], "ok")
            self.assertTrue(rep["exact_match"])

            left_path, right_path = base / "left.json", base / "right.json"
            left_path.write_text(json.dumps(t1), encoding="utf-8")
            right_path.write_text(json.dumps(t3), encoding="utf-8")
            match_res = exposure._exposure_match_command(argparse.Namespace(run_id="m-1", left=left_path, right=right_path))
            self.assertEqual(match_res["status"], "failed")
            self.assertEqual(match_res["first_divergent_step"], 0)

            with self.assertRaises(ValueError):
                exposure._trace_lossless_pt(
                    tok, [("src_a", 1.0)], layout, steps=2, data_seed=42,
                    final_mixture=[("src_b", 1.0)], final_mixture_start=None, source_paths=source_paths,
                )

    def test_trace_sft_supervised_targets_and_determinism(self) -> None:
        tok = _byte_tokenizer()
        ds = _TinySFTDataset(16)
        layout = exposure.Layout(seq_len=48, microbatch=2, world_size=1, accumulation=2)
        s1 = exposure._trace_sft(tok, ds, layout, steps=2, finite=True)
        s2 = exposure._trace_sft(tok, ds, layout, steps=2, finite=True)
        self.assertEqual(s1["packing"], "sft_bos_bestfit")
        self.assertEqual(s1["stream_sha256"], s2["stream_sha256"])
        self.assertGreater(s1["supervised_targets"], 0)
        self.assertEqual(s1["supervised_targets"] + s1["padded_positions"], s1["total_positions"])
        self.assertGreater(s1["placed_examples"], 0)


if __name__ == "__main__":
    unittest.main()
