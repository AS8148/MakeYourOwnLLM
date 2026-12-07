"""Tests for MBPP raw SHA-256 fast-path and canonical row-content SHA-256 fallback."""

from __future__ import annotations

import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pyarrow as pa
import pyarrow.parquet as pq

from nanochat.datapipe import sha256_file
from scripts.data_audit import reviewed_sft

LOCAL_MBPP_ROOT = Path("/home/mlstuff/.cache/nanochat/task_data/google-research-datasets--mbpp/full")


def _stage_mbpp_copy(dst_base: Path) -> Path:
    dst_root = dst_base / "task_data" / "google-research-datasets--mbpp" / "full"
    for split in ("train", "prompt", "validation"):
        src = LOCAL_MBPP_ROOT / split / "00000.parquet"
        dst = dst_root / split / "00000.parquet"
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    return dst_root


def _repack_parquet_different_bytes(path: Path) -> None:
    """Re-write parquet with identical rows but different compression & metadata so raw SHA changes."""
    table = pq.read_table(path)
    new_meta = dict(table.schema.metadata or {})
    new_meta[b"cs433_repacked_test"] = b"1"
    repacked = table.replace_schema_metadata(new_meta)
    pq.write_table(repacked, path, compression="gzip")


@unittest.skipUnless(
    all((LOCAL_MBPP_ROOT / s / "00000.parquet").is_file() for s in ("train", "prompt", "validation")),
    "Local cached MBPP parquets not available",
)
class ReviewedSftMbppFallbackTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="mbpp_fallback_test_")
        self.root = Path(self._tmp.name)
        reviewed_sft._mbpp_index.cache_clear()

    def tearDown(self) -> None:
        reviewed_sft._mbpp_index.cache_clear()
        self._tmp.cleanup()

    def _sample_train_doc(self) -> dict:
        table = pq.read_table(
            LOCAL_MBPP_ROOT / "train" / "00000.parquet",
            columns=["text", "code", "test_list", "test_setup_code"],
        )
        row = table.to_pylist()[0]
        from tasks.eval_suite import render_mbpp_question

        prompt = render_mbpp_question(row["text"], row["test_list"][:1])
        response = "```python\n" + row["code"].replace("\r\n", "\n").strip("\n") + "\n```"
        return {"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}]}

    def test_raw_sha_fast_path_and_repacked_canonical_content_fallback(self) -> None:
        raw_base = self.root / "raw_base"
        raw_root = _stage_mbpp_copy(raw_base)
        self.assertTrue(reviewed_sft.mbpp_provenance_ready(raw_base))
        raw_rows = reviewed_sft._approved_mbpp_rows(raw_base)
        self.assertIsNotNone(raw_rows)
        assert raw_rows is not None
        self.assertGreater(len(raw_rows), 400)

        # Repack all three parquets with gzip + custom metadata -> raw SHA differs, row content identical.
        repacked_base = self.root / "repacked_base"
        repacked_root = _stage_mbpp_copy(repacked_base)
        for split, (_count, raw_sha) in reviewed_sft._MBPP_PINS.items():
            p = repacked_root / split / "00000.parquet"
            self.assertEqual(sha256_file(p), raw_sha)
            _repack_parquet_different_bytes(p)
            self.assertNotEqual(sha256_file(p), raw_sha)

        self.assertTrue(reviewed_sft.mbpp_provenance_ready(repacked_base))
        repacked_rows = reviewed_sft._approved_mbpp_rows(repacked_base)
        self.assertEqual(repacked_rows, raw_rows)

        doc = self._sample_train_doc()
        self.assertEqual(
            reviewed_sft.mbpp_reason(doc, base=raw_base),
            reviewed_sft.mbpp_reason(doc, base=repacked_base),
        )
        # Exercise keep_mbpp end-to-end with repacked base via NANOCHAT_BASE_DIR.
        with (
            mock.patch.dict(os.environ, {"NANOCHAT_BASE_DIR": str(repacked_base)}),
            mock.patch.object(reviewed_sft, "sft_partition", return_value="train"),
        ):
            res = reviewed_sft.keep_mbpp(doc)
            self.assertIsInstance(res, bool)

        # Confirm raw_root still passes too
        self.assertTrue(reviewed_sft.mbpp_provenance_ready(raw_root.parents[2]))

    def test_tampered_row_content_or_row_count_or_corrupt_file_rejected(self) -> None:
        # 1. Tamper 1 character in code of row 0 in prompt split -> MUST reject!
        tampered_base = self.root / "tampered_base"
        tampered_root = _stage_mbpp_copy(tampered_base)
        prompt_path = tampered_root / "prompt" / "00000.parquet"
        rows = pq.read_table(prompt_path).to_pylist()
        rows[0]["code"] = rows[0]["code"] + " "
        pq.write_table(pa.Table.from_pylist(rows), prompt_path)

        self.assertFalse(reviewed_sft.mbpp_provenance_ready(tampered_base))
        doc = self._sample_train_doc()
        with (
            mock.patch.dict(os.environ, {"NANOCHAT_BASE_DIR": str(tampered_base)}),
            mock.patch.object(reviewed_sft, "sft_partition", return_value="train"),
            self.assertRaises(RuntimeError),
        ):
            reviewed_sft.keep_mbpp(doc)

        # 2. Drop 1 row in validation split -> MUST reject!
        short_base = self.root / "short_base"
        short_root = _stage_mbpp_copy(short_base)
        val_path = short_root / "validation" / "00000.parquet"
        val_rows = pq.read_table(val_path).to_pylist()[:-1]
        pq.write_table(pa.Table.from_pylist(val_rows), val_path)
        self.assertFalse(reviewed_sft.mbpp_provenance_ready(short_base))

        # 3. Corrupt parquet bytes -> MUST reject cleanly (no uncaught ArrowInvalid)!
        corrupt_base = self.root / "corrupt_base"
        corrupt_root = _stage_mbpp_copy(corrupt_base)
        (corrupt_root / "prompt" / "00000.parquet").write_bytes(b"not a parquet file at all")
        self.assertFalse(reviewed_sft.mbpp_provenance_ready(corrupt_base))
        with (
            mock.patch.dict(os.environ, {"NANOCHAT_BASE_DIR": str(corrupt_base)}),
            mock.patch.object(reviewed_sft, "sft_partition", return_value="train"),
            self.assertRaises(RuntimeError),
        ):
            reviewed_sft.keep_mbpp(doc)

        # 4. Parquet with expected row counts but null/malformed column values -> MUST reject cleanly (no uncaught TypeError)!
        null_base = self.root / "null_base"
        null_root = _stage_mbpp_copy(null_base)
        null_rows = [{"text": None, "code": None, "test_list": None, "test_setup_code": None} for _ in range(10)]
        pq.write_table(pa.Table.from_pylist(null_rows), null_root / "prompt" / "00000.parquet")
        self.assertFalse(reviewed_sft.mbpp_provenance_ready(null_base))
        with (
            mock.patch.dict(os.environ, {"NANOCHAT_BASE_DIR": str(null_base)}),
            mock.patch.object(reviewed_sft, "sft_partition", return_value="train"),
            self.assertRaises(RuntimeError),
        ):
            reviewed_sft.keep_mbpp(doc)


if __name__ == "__main__":
    unittest.main()
