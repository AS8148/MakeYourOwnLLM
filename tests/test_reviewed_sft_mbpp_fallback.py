"""Tests for MBPP raw SHA-256 fast-path and canonical row-content SHA-256 fallback."""

from __future__ import annotations

from hashlib import sha256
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
from tasks.eval_suite import render_mbpp_question


def _synthetic_mbpp_splits() -> dict[str, list[dict[str, object]]]:
    return {
        "train": [
            {
                "text": "Write a function to add two numbers.",
                "code": "def add_nums(a, b):\n    return a + b\n",
                "test_list": ["assert add_nums(1, 2) == 3", "assert add_nums(-1, 5) == 4"],
                "test_setup_code": "",
            },
            {
                "text": "Write a function to multiply two numbers.",
                "code": "def mul_nums(a, b):\n    return a * b\n",
                "test_list": ["assert mul_nums(2, 3) == 6", "assert mul_nums(0, 7) == 0"],
                "test_setup_code": "",
            },
            {
                "text": "Write a function to square a number.",
                "code": "def sq_num(x):\n    return x * x\n",
                "test_list": ["assert sq_num(3) == 9", "assert sq_num(-4) == 16"],
                "test_setup_code": "",
            },
        ],
        "prompt": [
            {
                "text": "Write a function to negate an integer.",
                "code": "def neg_num(x):\n    return -x\n",
                "test_list": ["assert neg_num(5) == -5", "assert neg_num(0) == 0"],
                "test_setup_code": "",
            },
            {
                "text": "Write a function to double an integer.",
                "code": "def dbl_num(x):\n    return 2 * x\n",
                "test_list": ["assert dbl_num(4) == 8", "assert dbl_num(-2) == -4"],
                "test_setup_code": "",
            },
        ],
        "validation": [
            {
                "text": "Write a function to compute the absolute value of a number.",
                "code": "def abs_val(x):\n    return x if x >= 0 else -x\n",
                "test_list": ["assert abs_val(-3) == 3", "assert abs_val(2) == 2"],
                "test_setup_code": "",
            },
            {
                "text": "Write a function to return the larger of two numbers.",
                "code": "def max_two(a, b):\n    return a if a >= b else b\n",
                "test_list": ["assert max_two(1, 9) == 9", "assert max_two(5, 2) == 5"],
                "test_setup_code": "",
            },
        ],
    }


def _repack_parquet_different_bytes(path: Path) -> None:
    """Re-write parquet with identical rows but different compression & metadata so raw SHA changes."""
    table = pq.read_table(path)
    new_meta = dict(table.schema.metadata or {})
    new_meta[b"cs433_repacked_test"] = b"1"
    repacked = table.replace_schema_metadata(new_meta)
    pq.write_table(repacked, path, compression="gzip")


class ReviewedSftMbppFallbackTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="mbpp_fallback_test_")
        self.root = Path(self._tmp.name)
        reviewed_sft._mbpp_index.cache_clear()

        self.splits = _synthetic_mbpp_splits()
        self.fixture_root = self.root / "fixture_mbpp"
        raw_pins: dict[str, tuple[int, str]] = {}
        content_pins: dict[str, str] = {}
        for split, rows in self.splits.items():
            p = self.fixture_root / split / "00000.parquet"
            p.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.Table.from_pylist(rows), p)
            raw_pins[split] = (len(rows), sha256_file(p))
            h = sha256()
            for row in rows:
                h.update(reviewed_sft._canonical_mbpp_row_bytes(row))
                h.update(b"\n")
            content_pins[split] = h.hexdigest()

        self._raw_pins = raw_pins
        self._content_pins = content_pins
        self._patch_raw = mock.patch.object(reviewed_sft, "_MBPP_PINS", raw_pins)
        self._patch_content = mock.patch.object(reviewed_sft, "_MBPP_CONTENT_PINS", content_pins)
        self._patch_raw.start()
        self._patch_content.start()

    def tearDown(self) -> None:
        self._patch_content.stop()
        self._patch_raw.stop()
        reviewed_sft._mbpp_index.cache_clear()
        self._tmp.cleanup()

    def _stage_mbpp_copy(self, dst_base: Path) -> Path:
        dst_root = dst_base / "task_data" / "google-research-datasets--mbpp" / "full"
        for split in ("train", "prompt", "validation"):
            src = self.fixture_root / split / "00000.parquet"
            dst = dst_root / split / "00000.parquet"
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
        return dst_root

    def _sample_train_doc(self) -> dict[str, object]:
        row = self.splits["train"][0]
        prompt = render_mbpp_question(row["text"], row["test_list"][:1])
        response = "```python\n" + str(row["code"]).replace("\r\n", "\n").strip("\n") + "\n```"
        return {"messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}]}

    def test_raw_sha_fast_path_and_repacked_canonical_content_fallback(self) -> None:
        raw_base = self.root / "raw_base"
        raw_root = self._stage_mbpp_copy(raw_base)
        self.assertTrue(reviewed_sft.mbpp_provenance_ready(raw_base))
        raw_rows = reviewed_sft._approved_mbpp_rows(raw_base)
        self.assertIsNotNone(raw_rows)
        assert raw_rows is not None
        self.assertEqual(len(raw_rows), sum(len(v) for v in self.splits.values()))

        # Repack all three parquets with gzip + custom metadata -> raw SHA differs, row content identical.
        repacked_base = self.root / "repacked_base"
        repacked_root = self._stage_mbpp_copy(repacked_base)
        for split, (_count, raw_sha) in self._raw_pins.items():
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

        # Confirm raw_root still passes too.
        self.assertTrue(reviewed_sft.mbpp_provenance_ready(raw_root.parents[2]))

    def test_tampered_row_content_or_row_count_or_corrupt_file_rejected(self) -> None:
        # 1. Tamper 1 character in code of row 0 in prompt split -> MUST reject!
        tampered_base = self.root / "tampered_base"
        tampered_root = self._stage_mbpp_copy(tampered_base)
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
        short_root = self._stage_mbpp_copy(short_base)
        val_path = short_root / "validation" / "00000.parquet"
        val_rows = pq.read_table(val_path).to_pylist()[:-1]
        pq.write_table(pa.Table.from_pylist(val_rows), val_path)
        self.assertFalse(reviewed_sft.mbpp_provenance_ready(short_base))

        # 3. Corrupt parquet bytes -> MUST reject cleanly (no uncaught ArrowInvalid)!
        corrupt_base = self.root / "corrupt_base"
        corrupt_root = self._stage_mbpp_copy(corrupt_base)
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
        null_root = self._stage_mbpp_copy(null_base)
        null_rows = [
            {"text": None, "code": None, "test_list": None, "test_setup_code": None}
            for _ in range(len(self.splits["prompt"]))
        ]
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
