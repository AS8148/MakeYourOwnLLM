"""Tests of the Python SFT filters (Magicoder and SmolTalk) and of their Qwen allowlists.

The conversations are written by hand; the allowlists are built in a temporary directory.
"""

from __future__ import annotations

import copy
import gzip
import json
import os
import tempfile
import unittest
from hashlib import sha256
from pathlib import Path
from unittest import mock

from nanochat.datapipe import doc_key
from scripts.data_audit import reviewed_sft_clean as rsc
from scripts.data_v1_filters import sft_partition


def _find_train_partition_doc(make_doc) -> dict:
    for i in range(200):
        doc = make_doc(i)
        if sft_partition(doc) == "train":
            return doc
    raise AssertionError("Could not find a train-partition document")


class _FakeTok:
    def encode(self, text: str) -> list[int]:
        return list(range(len(text.split())))

    def render_conversation(self, doc: dict, max_tokens=None):
        total = sum(len(str(m["content"]).split()) for m in doc["messages"]) + 6
        return list(range(total)), [1] * total


class PythonSFTFilterTests(unittest.TestCase):
    """Allowlist loading and the Python SFT filters of scripts/data_audit/reviewed_sft_clean.py."""

    def test_load_pinned_allowlist_json_json_gz_and_txt_gz(self) -> None:
        k1 = "a" * 40
        k2 = "0123456789abcdef0123456789abcdef01234567"
        with tempfile.TemporaryDirectory(prefix="allowlist_gz_") as td:
            root = Path(td)
            # 1. Uncompressed .json
            p_json = root / "a.json"
            raw_json = json.dumps({"doc_keys": [k1, k2]}).encode("utf-8")
            p_json.write_bytes(raw_json)
            self.assertEqual(
                rsc._load_pinned_allowlist(str(p_json), sha256(raw_json).hexdigest()),
                frozenset({k1, k2}),
            )

            # 2. Compressed .json.gz (SHA-256 checked on compressed bytes BEFORE gunzip!)
            p_jgz = root / "b.json.gz"
            raw_jgz = gzip.compress(raw_json)
            p_jgz.write_bytes(raw_jgz)
            self.assertEqual(
                rsc._load_pinned_allowlist(str(p_jgz), sha256(raw_jgz).hexdigest()),
                frozenset({k1, k2}),
            )
            # Wrong SHA must raise ValueError BEFORE attempting gzip.decompress
            # (even on corrupt gzip bytes)
            p_corrupt = root / "corrupt.json.gz"
            p_corrupt.write_bytes(b"not-valid-gzip-bytes")
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                rsc._load_pinned_allowlist(str(p_corrupt), "0" * 64)

            # 3. Line-delimited 40-hex .txt.gz
            p_tgz = root / "c.txt.gz"
            raw_tgz = gzip.compress(f"{k1}\n\n{k2}\n".encode())
            p_tgz.write_bytes(raw_tgz)
            self.assertEqual(
                rsc._load_pinned_allowlist(str(p_tgz), sha256(raw_tgz).hexdigest()),
                frozenset({k1, k2}),
            )

            # Invalid non-hex 40-char keys in .json and .json.gz must raise ValueError
            non_hex_40 = "z" * 40
            p_bad_json = root / "bad.json"
            raw_bad_json = json.dumps({"doc_keys": [k1, non_hex_40]}).encode("utf-8")
            p_bad_json.write_bytes(raw_bad_json)
            with self.assertRaisesRegex(ValueError, "Invalid doc_key allowlist"):
                rsc._load_pinned_allowlist(str(p_bad_json), sha256(raw_bad_json).hexdigest())

            p_bad_jgz = root / "bad.json.gz"
            raw_bad_jgz = gzip.compress(raw_bad_json)
            p_bad_jgz.write_bytes(raw_bad_jgz)
            with self.assertRaisesRegex(ValueError, "Invalid doc_key allowlist"):
                rsc._load_pinned_allowlist(str(p_bad_jgz), sha256(raw_bad_jgz).hexdigest())

            # Missing "doc_keys" in dict JSON/.json.gz must raise ValueError (not KeyError)
            p_missing_key = root / "missing_key.json"
            raw_missing_key = json.dumps({"other": [k1]}).encode("utf-8")
            p_missing_key.write_bytes(raw_missing_key)
            with self.assertRaisesRegex(ValueError, "Invalid doc_key allowlist"):
                rsc._load_pinned_allowlist(str(p_missing_key), sha256(raw_missing_key).hexdigest())

            p_missing_key_gz = root / "missing_key.json.gz"
            raw_missing_key_gz = gzip.compress(raw_missing_key)
            p_missing_key_gz.write_bytes(raw_missing_key_gz)
            with self.assertRaisesRegex(ValueError, "Invalid doc_key allowlist"):
                rsc._load_pinned_allowlist(
                    str(p_missing_key_gz), sha256(raw_missing_key_gz).hexdigest()
                )

            # Invalid non-hex line in .txt.gz must raise ValueError
            p_bad_tgz = root / "bad.txt.gz"
            raw_bad_tgz = gzip.compress(f"{k1}\nNOT_A_VALID_40_HEX_KEY\n".encode())
            p_bad_tgz.write_bytes(raw_bad_tgz)
            with self.assertRaisesRegex(ValueError, "Invalid line-delimited 40-hex"):
                rsc._load_pinned_allowlist(str(p_bad_tgz), sha256(raw_bad_tgz).hexdigest())

    def test_smoltalk_bare_1def_and_magicoder_purebare_filters(self) -> None:
        bare_1def_multiblock = _find_train_partition_doc(
            lambda i: {
                "messages": [
                    {
                        "role": "user",
                        "content": f"Write a Python function square_{i}(n) returning n*n.",
                    },
                    {
                        "role": "assistant",
                        "content": (
                            "```python\n"
                            f"def square_{i}(n):\n"
                            "    return n * n\n"
                            "```\n\n"
                            "Example:\n"
                            "```python\n"
                            f"square_{i}(3)\n"
                            "```"
                        ),
                    },
                ]
            }
        )
        prose_1def = _find_train_partition_doc(
            lambda i: {
                "messages": [
                    {
                        "role": "user",
                        "content": f"Write a Python function cube_{i}(n) returning n**3.",
                    },
                    {
                        "role": "assistant",
                        "content": (
                            "Here is the solution:\n"
                            "```python\n"
                            f"def cube_{i}(n):\n"
                            "    return n ** 3\n"
                            "```"
                        ),
                    },
                ]
            }
        )
        bare_2def = _find_train_partition_doc(
            lambda i: {
                "messages": [
                    {"role": "user", "content": f"Write a Python function sum_sq_{i}(n)."},
                    {
                        "role": "assistant",
                        "content": (
                            "```python\n"
                            f"def _helper_{i}(x):\n"
                            "    return x * x\n\n"
                            f"def sum_sq_{i}(n):\n"
                            f"    return sum(_helper_{i}(k) for k in range(n))\n"
                            "```"
                        ),
                    },
                ]
            }
        )

        bloated_1def = _find_train_partition_doc(
            lambda i: {
                "messages": [
                    {"role": "user", "content": f"Write a Python function bloated_{i}(n)."},
                    {
                        "role": "assistant",
                        "content": (
                            "```python\n"
                            f"def bloated_{i}(n):\n"
                            + "".join(f"    x_{k} = n + {k}\n" for k in range(200))
                            + "    return x_199\n"
                            "```"
                        ),
                    },
                ]
            }
        )

        all_keys = [
            doc_key(bare_1def_multiblock),
            doc_key(prose_1def),
            doc_key(bare_2def),
            doc_key(bloated_1def),
        ]
        with tempfile.TemporaryDirectory(prefix="py_filters_") as td:
            root = Path(td)
            smol_path = root / "smol.txt.gz"
            smol_raw = gzip.compress(("\n".join(all_keys) + "\n").encode("utf-8"))
            smol_path.write_bytes(smol_raw)
            smol_sha = sha256(smol_raw).hexdigest()

            mag_path = root / "mag.json.gz"
            mag_raw = gzip.compress(json.dumps({"doc_keys": all_keys}).encode("utf-8"))
            mag_path.write_bytes(mag_raw)
            mag_sha = sha256(mag_raw).hexdigest()

            env_patch = {
                "CS433_SMOLTALK_PY_ALLOWLIST": str(smol_path),
                "CS433_SMOLTALK_PY_ALLOWLIST_SHA256": smol_sha,
                "CS433_MAGICODER_PY_ALLOWLIST": str(mag_path),
                "CS433_MAGICODER_PY_ALLOWLIST_SHA256": mag_sha,
            }
            with (
                mock.patch.dict(os.environ, env_patch, clear=False),
                mock.patch.object(rsc, "_get_tok", return_value=_FakeTok()),
            ):
                # keep_magicoder_py_qwen_purebare: keeps pre_prose == 0, rejects prose
                self.assertTrue(rsc.keep_magicoder_py_qwen_purebare(bare_1def_multiblock))
                self.assertTrue(rsc.keep_magicoder_py_qwen_purebare(bare_2def))
                self.assertFalse(rsc.keep_magicoder_py_qwen_purebare(prose_1def))

                # Malformed non-dict assistant message must return False cleanly
                # (not AttributeError)
                malformed_doc = {"messages": [{"role": "user", "content": "hi"}, "not-a-dict"]}
                self.assertFalse(rsc._assistant_starts_with_python_fence(malformed_doc))
                self.assertFalse(rsc._has_single_top_def(malformed_doc))

    def test_smoltalk_py_qwen_1def_mbpp_filter_and_zero_edits(self) -> None:
        good_doc = _find_train_partition_doc(
            lambda i: {
                "messages": [
                    {
                        "role": "user",
                        "content": f"Write a Python function add_one_{i}(x) that returns x + 1.",
                    },
                    {
                        "role": "assistant",
                        "content": (f"```python\ndef add_one_{i}(x):\n    return x + 1\n```"),
                    },
                ]
            }
        )
        classdef_doc = _find_train_partition_doc(
            lambda i: {
                "messages": [
                    {"role": "user", "content": f"Write a counter class and helper_{i}(n)."},
                    {
                        "role": "assistant",
                        "content": (
                            "```python\n"
                            "class Counter:\n"
                            "    def __init__(self, n):\n"
                            "        self.n = n\n\n"
                            f"def helper_{i}(n):\n"
                            "    return Counter(n).n\n"
                            "```"
                        ),
                    },
                ]
            }
        )
        classdef_second_block = _find_train_partition_doc(
            lambda i: {
                "messages": [
                    {"role": "user", "content": f"Write a function fn_{i}(x)."},
                    {
                        "role": "assistant",
                        "content": (
                            "```python\n"
                            f"def fn_{i}(x):\n"
                            "    return x + 1\n"
                            "```\n"
                            "```python\n"
                            "class Wrapper:\n"
                            "    pass\n"
                            "```"
                        ),
                    },
                ]
            }
        )
        long_user_doc = _find_train_partition_doc(
            lambda i: {
                "messages": [
                    {"role": "user", "content": f"Write fn_{i}(x). " + ("a" * 600)},
                    {
                        "role": "assistant",
                        "content": f"```python\ndef fn_{i}(x):\n    return x\n```",
                    },
                ]
            }
        )
        long_asst_doc = _find_train_partition_doc(
            lambda i: {
                "messages": [
                    {"role": "user", "content": f"Write fn_{i}(x)."},
                    {
                        "role": "assistant",
                        "content": (
                            f"```python\ndef fn_{i}(x):\n    return x\n```\n"
                            + ("Explanation text. " * 30)
                        ),
                    },
                ]
            }
        )
        multi_def_doc = _find_train_partition_doc(
            lambda i: {
                "messages": [
                    {"role": "user", "content": f"Write two helpers and f_{i}(x)."},
                    {
                        "role": "assistant",
                        "content": (
                            "```python\n"
                            f"def h_{i}(x):\n    return x + 1\n"
                            f"def f_{i}(x):\n    return h_{i}(x)\n"
                            "```"
                        ),
                    },
                ]
            }
        )

        docs = [
            good_doc,
            classdef_doc,
            classdef_second_block,
            long_user_doc,
            long_asst_doc,
            multi_def_doc,
        ]
        snaps = [copy.deepcopy(d) for d in docs]
        self.assertLessEqual(len(good_doc["messages"][0]["content"]), 600)
        self.assertLessEqual(len(good_doc["messages"][1]["content"]), 500)
        self.assertGreater(len(long_user_doc["messages"][0]["content"]), 600)
        self.assertGreater(len(long_asst_doc["messages"][1]["content"]), 500)

        all_keys = [doc_key(d) for d in docs]
        with tempfile.TemporaryDirectory(prefix="smol_1def_mbpp_") as td:
            smol_path = Path(td) / "smol.txt.gz"
            smol_raw = gzip.compress(("\n".join(all_keys) + "\n").encode("utf-8"))
            smol_path.write_bytes(smol_raw)
            smol_sha = sha256(smol_raw).hexdigest()
            env_patch = {
                "CS433_SMOLTALK_PY_ALLOWLIST": str(smol_path),
                "CS433_SMOLTALK_PY_ALLOWLIST_SHA256": smol_sha,
            }
            with (
                mock.patch.dict(os.environ, env_patch, clear=False),
                mock.patch.object(rsc, "_get_tok", return_value=_FakeTok()),
            ):
                self.assertTrue(rsc.keep_smoltalk_py_qwen_1def_mbpp(good_doc))
                self.assertFalse(rsc.keep_smoltalk_py_qwen_1def_mbpp(classdef_doc))
                self.assertFalse(rsc.keep_smoltalk_py_qwen_1def_mbpp(classdef_second_block))
                self.assertFalse(rsc.keep_smoltalk_py_qwen_1def_mbpp(long_user_doc))
                self.assertFalse(rsc.keep_smoltalk_py_qwen_1def_mbpp(long_asst_doc))
                self.assertFalse(rsc.keep_smoltalk_py_qwen_1def_mbpp(multi_def_doc))

                for d, snap in zip(docs, snaps, strict=True):
                    self.assertEqual(d, snap)


if __name__ == "__main__":
    unittest.main()
