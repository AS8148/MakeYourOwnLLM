"""Unit tests for Stage B.4 Wave 5 pure-selection SFT filters and SHA-256 exec-cache verification."""

from __future__ import annotations

import copy
import gzip
import json
import os
import tempfile
import unittest
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from unittest import mock

from nanochat.datapipe import doc_key
from scripts import prepare_data
from scripts.data_audit import reviewed_sft_clean as rsc
from scripts.data_audit.reviewed_sft import _TINY_PREFIX
from scripts.data_v1_filters import sft_partition

REPO_ROOT = Path(__file__).resolve().parents[1]


class _FakeTok:
    def encode(self, text: str) -> list[int]:
        return list(range(len(text.split())))

    def render_conversation(self, doc: dict, max_tokens=None):
        total = sum(len(str(m["content"]).split()) for m in doc["messages"]) + 6
        return list(range(total)), [1] * total


def _find_train_partition_doc(builder, limit: int = 200) -> dict:
    for i in range(limit):
        doc = builder(i)
        if sft_partition(doc) == "train":
            return doc
    raise AssertionError("Failed to find train-partition document")


class StageB4Wave5SftFilterTests(unittest.TestCase):
    def test_gsm8k_disjoint_clean_lanes_and_exact_union_match(self) -> None:
        def make_gsm(parts: list[dict[str, str]], salt: str) -> dict:
            return {
                "messages": [
                    {"role": "user", "content": f"A bakery packs boxes ({salt}). How many total?"},
                    {"role": "assistant", "content": parts},
                ]
            }

        doc_0call = _find_train_partition_doc(
            lambda i: make_gsm([{"type": "text", "text": "The answer is 10.\n#### 10"}], f"0c-{i}")
        )
        doc_1call = _find_train_partition_doc(
            lambda i: make_gsm(
                [
                    {"type": "text", "text": "Multiply 12 * 4 = "},
                    {"type": "python", "text": "12*4"},
                    {"type": "python_output", "text": "48"},
                    {"type": "text", "text": "48.\n#### 48"},
                ],
                f"1c-{i}",
            )
        )
        doc_2call = _find_train_partition_doc(
            lambda i: make_gsm(
                [
                    {"type": "text", "text": "First 12 + 8 = "},
                    {"type": "python", "text": "12+8"},
                    {"type": "python_output", "text": "20"},
                    {"type": "text", "text": "20. Then 20 * 3 = "},
                    {"type": "python", "text": "20*3"},
                    {"type": "python_output", "text": "60"},
                    {"type": "text", "text": "60.\n#### 60"},
                ],
                f"2c-{i}",
            )
        )
        doc_3call = _find_train_partition_doc(
            lambda i: make_gsm(
                [
                    {"type": "text", "text": "Step 1: 5 + 3 = "},
                    {"type": "python", "text": "5+3"},
                    {"type": "python_output", "text": "8"},
                    {"type": "text", "text": "8. Step 2: 8 * 4 = "},
                    {"type": "python", "text": "8*4"},
                    {"type": "python_output", "text": "32"},
                    {"type": "text", "text": "32. Step 3: 32 - 7 = "},
                    {"type": "python", "text": "32-7"},
                    {"type": "python_output", "text": "25"},
                    {"type": "text", "text": "25.\n#### 25"},
                ],
                f"3c-{i}",
            )
        )
        doc_3call_uncalled = _find_train_partition_doc(
            lambda i: make_gsm(
                [
                    {"type": "text", "text": "Note 2 + 2 = 4. Step 1: 5 + 3 = "},
                    {"type": "python", "text": "5+3"},
                    {"type": "python_output", "text": "8"},
                    {"type": "text", "text": "8. Step 2: 8 * 4 = "},
                    {"type": "python", "text": "8*4"},
                    {"type": "python_output", "text": "32"},
                    {"type": "text", "text": "32. Step 3: 32 - 7 = "},
                    {"type": "python", "text": "32-7"},
                    {"type": "python_output", "text": "25"},
                    {"type": "text", "text": "25.\n#### 25"},
                ],
                f"3c-unc-{i}",
            )
        )
        doc_2call_mismatch = _find_train_partition_doc(
            lambda i: make_gsm(
                [
                    {"type": "text", "text": "First 12 + 8 = "},
                    {"type": "python", "text": "12+8"},
                    {"type": "python_output", "text": "20"},
                    {"type": "text", "text": "20. Then 20 * 3 = "},
                    {"type": "python", "text": "20*3"},
                    {"type": "python_output", "text": "60"},
                    {"type": "text", "text": "60.\n#### 61"},
                ],
                f"2c-mis-{i}",
            )
        )

        docs = [doc_0call, doc_1call, doc_2call, doc_3call, doc_3call_uncalled, doc_2call_mismatch]
        snaps = [copy.deepcopy(d) for d in docs]

        # Exact membership
        self.assertEqual(rsc._gsm8k_clean_call_count(doc_0call), None)
        self.assertEqual(rsc._gsm8k_clean_call_count(doc_1call), 1)
        self.assertEqual(rsc._gsm8k_clean_call_count(doc_2call), 2)
        self.assertEqual(rsc._gsm8k_clean_call_count(doc_3call), 3)
        self.assertEqual(rsc._gsm8k_clean_call_count(doc_3call_uncalled), None)
        self.assertEqual(rsc._gsm8k_clean_call_count(doc_2call_mismatch), None)

        # Pairwise disjointness across 1call, 2call, 3plus AND exact 1call U 2call == 1_2call_clean
        for d in docs:
            k1 = rsc.keep_gsm8k_1call_clean(d)
            k2 = rsc.keep_gsm8k_2call_clean(d)
            k3 = rsc.keep_gsm8k_3plus_clean(d)
            k12 = rsc.keep_gsm8k_1_2call_clean(d)
            self.assertLessEqual(int(k1) + int(k2) + int(k3), 1)
            self.assertEqual(k1 or k2, k12)

        self.assertTrue(rsc.keep_gsm8k_1call_clean(doc_1call))
        self.assertTrue(rsc.keep_gsm8k_2call_clean(doc_2call))
        self.assertTrue(rsc.keep_gsm8k_3plus_clean(doc_3call))
        self.assertFalse(rsc.keep_gsm8k_3plus_clean(doc_3call_uncalled))
        self.assertFalse(rsc.keep_gsm8k_2call_clean(doc_2call_mismatch))

        # Zero content mutations
        for d, snap in zip(docs, snaps, strict=True):
            self.assertEqual(d, snap)

    def test_tinygsm_exec_cache_sha256_verification_fails_closed(self) -> None:
        data = {"a" * 40: "42", "b" * 40: "-5"}
        raw_bytes = gzip.compress(json.dumps(data).encode("utf-8"), mtime=0)
        good_sha = sha256(raw_bytes).hexdigest()
        bad_sha = "0" * 64

        with tempfile.TemporaryDirectory(prefix="exec_sha_") as td:
            p = Path(td) / "custom_exec_cache.json.gz"
            p.write_bytes(raw_bytes)
            loaded = rsc._load_exec_cache(str(p), expected_sha256=good_sha)
            self.assertEqual(loaded, {"a" * 40: Fraction(42), "b" * 40: Fraction(-5)})

            with self.assertRaisesRegex(ValueError, "Exec cache SHA-256 mismatch"):
                rsc._load_exec_cache(str(p), expected_sha256=bad_sha)

            with self.assertRaisesRegex(ValueError, "Exec cache SHA-256 pin must be non-empty"):
                rsc._load_exec_cache(str(p), expected_sha256="")

            # Canonical filename auto-enforces pinned TINYGSM_EXEC_CACHE_SHA256 even if expected_sha256 omitted
            canon_fake = Path(td) / "tinygsm_exec_cache.json.gz"
            canon_fake.write_bytes(raw_bytes)
            with self.assertRaisesRegex(ValueError, "Exec cache SHA-256 mismatch"):
                rsc._load_exec_cache(str(canon_fake))

            # Env helper requires CS433_TINYGSM_EXEC_CACHE_SHA256 when CS433_TINYGSM_EXEC_CACHE is set
            with mock.patch.dict(os.environ, {"CS433_TINYGSM_EXEC_CACHE": str(p)}, clear=False):
                os.environ.pop("CS433_TINYGSM_EXEC_CACHE_SHA256", None)
                with self.assertRaisesRegex(RuntimeError, "CS433_TINYGSM_EXEC_CACHE_SHA256"):
                    rsc._load_env_exec_cache()

            with (
                mock.patch.dict(
                    os.environ,
                    {"CS433_TINYGSM_EXEC_CACHE": str(p), "CS433_TINYGSM_EXEC_CACHE_SHA256": bad_sha},
                    clear=False,
                ),
                self.assertRaisesRegex(ValueError, "Exec cache SHA-256 mismatch"),
            ):
                rsc._load_env_exec_cache()

            with mock.patch.dict(
                os.environ,
                {"CS433_TINYGSM_EXEC_CACHE": str(p), "CS433_TINYGSM_EXEC_CACHE_SHA256": good_sha},
                clear=False,
            ):
                self.assertEqual(rsc._load_env_exec_cache(), loaded)

    def test_keep_tinygsm_qwen_hyg_filters_defects_and_preserves_hint_and_student(self) -> None:
        def make_tg(question: str, body: str) -> dict:
            return {
                "messages": [
                    {"role": "user", "content": _TINY_PREFIX + question},
                    {"role": "assistant", "content": f"```python\ndef solution():\n{body}\n```"},
                ]
            }

        clean_doc = _find_train_partition_doc(
            lambda i: make_tg(
                f"Alice has {10 + i} apples and buys 5 more. How many apples does she have?",
                f"    total = {10 + i} + 5\n    return total",
            )
        )
        hint_doc = _find_train_partition_doc(
            lambda i: make_tg(
                f"Find the area of a circle of radius {3 + i}. (Hint: Area of a circle = pi * radius^2)",
                f"    radius = {3 + i}\n    area = 3.14 * radius * radius\n    return area",
            )
        )
        hint_colon_doc = _find_train_partition_doc(
            lambda i: make_tg(
                f"A jacket costs ${50 + i} with a 20% discount. Hint: multiply by 0.8. What is the sale price?",
                f"    price = {50 + i}\n    sale = price * 0.8\n    return sale",
            )
        )
        student_doc = _find_train_partition_doc(
            lambda i: make_tg(
                f"Student: Ben has {12 + i} marbles and gets 4 more. How many marbles does Ben have?",
                f"    total = {12 + i} + 4\n    return total",
            )
        )
        fill_blank_doc = _find_train_partition_doc(
            lambda i: make_tg(
                f"A rectangular box with dimensions {2 + i} cm by 6 cm by 8 cm has a volume of ____ cubic cm.",
                f"    vol = {2 + i} * 6 * 8\n    return vol",
            )
        )
        floordiv_binop = _find_train_partition_doc(
            lambda i: make_tg(
                f"Share {20 + i} candies equally among 3 kids. How many per kid?",
                f"    ans = {20 + i} // 3\n    return ans",
            )
        )
        floordiv_aug = _find_train_partition_doc(
            lambda i: make_tg(
                f"Divide {20 + i} coins into groups of 4. How many groups?",
                f"    ans = {20 + i}\n    ans //= 4\n    return ans",
            )
        )
        int_div_doc = _find_train_partition_doc(
            lambda i: make_tg(
                f"How many full boxes of 3 fit in {20 + i} items?",
                f"    ans = int({20 + i} / 3)\n    return ans",
            )
        )
        print_doc = _find_train_partition_doc(
            lambda i: make_tg(
                f"Compute {10 + i} plus 2.",
                f"    ans = {10 + i} + 2\n    print(ans)\n    return ans",
            )
        )
        neg_static_doc = _find_train_partition_doc(
            lambda i: make_tg(
                f"In town_{i}, temperature starts at 5 and drops by {10 + i}. What is the new temperature?",
                f"    ans = 5 - {10 + i}\n    return ans",
            )
        )
        neg_exec_cache_doc = _find_train_partition_doc(
            lambda i: make_tg(
                f"In lab_{i}, loop sum drops below zero for offset {i}.",
                f"    vals = [-10, -{i + 1}]\n    total = 0\n    for x in vals:\n        total += x\n    return total",
            )
        )
        meta_q_prog = _find_train_partition_doc(
            lambda i: make_tg(
                f"Possible questions and programs are: Sam has {4 + i} books and buys 2 more. How many books?",
                f"    ans = {4 + i} + 2\n    return ans",
            )
        )
        meta_math_q = _find_train_partition_doc(
            lambda i: make_tg(
                f"Sample math questions: Lea has {4 + i} pens and buys 3 more. How many pens?",
                f"    ans = {4 + i} + 3\n    return ans",
            )
        )
        meta_lead_dash = _find_train_partition_doc(
            lambda i: make_tg(
                f"-Skip one line after each question. Bob has {5 + i} hats and buys 2 more.",
                f"    ans = {5 + i} + 2\n    return ans",
            )
        )
        meta_sep_dump = _find_train_partition_doc(
            lambda i: make_tg(
                f"==== Max_{i} has {6 + i} cards and gets 2 more. How many cards?",
                f"    ans = {6 + i} + 2\n    return ans",
            )
        )
        meta_note = _find_train_partition_doc(
            lambda i: make_tg(
                f"Note: multiple solutions exist. Mia_{i} has {7 + i} cups and buys 1 more. How many cups?",
                f"    ans = {7 + i} + 1\n    return ans",
            )
        )
        meta_answer = _find_train_partition_doc(
            lambda i: make_tg(
                f"Answer: 150 A store_{i} has {8 + i} bags and sells 2. How many left?",
                f"    ans = {8 + i} - 2\n    return ans",
            )
        )
        meta_make_sure = _find_train_partition_doc(
            lambda i: make_tg(
                f"Make sure that: each question is unique. Dan_{i} has {9 + i} dogs and adopts 1 more.",
                f"    ans = {9 + i} + 1\n    return ans",
            )
        )

        keep_docs = [clean_doc, hint_doc, hint_colon_doc, student_doc, fill_blank_doc]
        drop_docs = [
            floordiv_binop,
            floordiv_aug,
            int_div_doc,
            print_doc,
            neg_static_doc,
            neg_exec_cache_doc,
            meta_q_prog,
            meta_math_q,
            meta_lead_dash,
            meta_sep_dump,
            meta_note,
            meta_answer,
            meta_make_sure,
        ]
        all_docs = keep_docs + drop_docs
        snaps = [copy.deepcopy(d) for d in all_docs]
        all_keys = [doc_key(d) for d in all_docs]

        with tempfile.TemporaryDirectory(prefix="tg_hyg_") as td:
            root = Path(td)
            allow_p = root / "tg_allow.json.gz"
            allow_raw = gzip.compress(json.dumps({"doc_keys": all_keys}).encode("utf-8"), mtime=0)
            allow_p.write_bytes(allow_raw)
            allow_sha = sha256(allow_raw).hexdigest()

            # Put non-static neg_exec_cache_doc and floordiv/int_div/print into exec_cache
            exec_payload = {
                doc_key(neg_exec_cache_doc): "-11",
                doc_key(floordiv_binop): "6",
                doc_key(floordiv_aug): "5",
                doc_key(int_div_doc): "6",
                doc_key(print_doc): "12",
            }
            exec_p = root / "tg_exec.json.gz"
            exec_raw = gzip.compress(json.dumps(exec_payload).encode("utf-8"), mtime=0)
            exec_p.write_bytes(exec_raw)
            exec_sha = sha256(exec_raw).hexdigest()

            env_patch = {
                "CS433_TINYGSM_ALLOWLIST": str(allow_p),
                "CS433_TINYGSM_ALLOWLIST_SHA256": allow_sha,
                "CS433_TINYGSM_EXEC_CACHE": str(exec_p),
                "CS433_TINYGSM_EXEC_CACHE_SHA256": exec_sha,
            }
            with mock.patch.dict(os.environ, env_patch, clear=False), mock.patch.object(rsc, "_get_tok", return_value=_FakeTok()):
                for d in keep_docs:
                    self.assertTrue(rsc.keep_tinygsm_qwen_selected(d), f"Expected selected: {d}")
                    self.assertTrue(rsc.keep_tinygsm_qwen_hyg(d), f"Expected hyg keep: {d}")
                for d in drop_docs:
                    self.assertFalse(rsc.keep_tinygsm_qwen_hyg(d), f"Expected hyg drop: {d}")
                # Verify neg_exec_cache_doc actually passed base selected filter and was dropped specifically by ret < 0
                self.assertTrue(rsc.keep_tinygsm_qwen_selected(neg_exec_cache_doc))
                self.assertFalse(rsc.keep_tinygsm_qwen_hyg(neg_exec_cache_doc))

        for d, snap in zip(all_docs, snaps, strict=True):
            self.assertEqual(d, snap)

    def test_keep_magicoder_py_qwen_1def_mbpp_filter_and_zero_edits(self) -> None:
        clean_1def = _find_train_partition_doc(
            lambda i: {
                "messages": [
                    {"role": "user", "content": f"Write a Python function double_{i}(x) returning 2*x."},
                    {"role": "assistant", "content": f"```python\ndef double_{i}(x):\n    return 2 * x\n```"},
                ]
            }
        )
        def _make_border_750(i: int) -> dict:
            prefix = f"```python\ndef pad_{i}(x):\n    # "
            suffix = "\n    return x\n```"
            fill = "a" * (750 - len(prefix) - len(suffix))
            return {
                "messages": [
                    {"role": "user", "content": f"Write a function pad_{i}(x)."},
                    {"role": "assistant", "content": prefix + fill + suffix},
                ]
            }

        border_750 = _find_train_partition_doc(_make_border_750)
        over_750 = _find_train_partition_doc(
            lambda i: {
                "messages": [
                    {"role": "user", "content": f"Write a function long_{i}(x)."},
                    {
                        "role": "assistant",
                        "content": (
                            f"```python\ndef long_{i}(x):\n"
                            f"    # {'b' * 740}\n"
                            "    return x\n```"
                        ),
                    },
                ]
            }
        )
        classdef_doc = _find_train_partition_doc(
            lambda i: {
                "messages": [
                    {"role": "user", "content": f"Write class + helper_{i}(n)."},
                    {
                        "role": "assistant",
                        "content": (
                            "```python\n"
                            "class Box:\n"
                            "    def __init__(self, n):\n"
                            "        self.n = n\n\n"
                            f"def helper_{i}(n):\n"
                            "    return Box(n).n\n```"
                        ),
                    },
                ]
            }
        )
        multi_def_doc = _find_train_partition_doc(
            lambda i: {
                "messages": [
                    {"role": "user", "content": f"Write helper + main_{i}(x)."},
                    {
                        "role": "assistant",
                        "content": (
                            "```python\n"
                            f"def _h_{i}(x):\n    return x + 1\n\n"
                            f"def main_{i}(x):\n    return _h_{i}(x)\n```"
                        ),
                    },
                ]
            }
        )
        multi_block_doc = _find_train_partition_doc(
            lambda i: {
                "messages": [
                    {"role": "user", "content": f"Write fn_{i}(x) and example."},
                    {
                        "role": "assistant",
                        "content": (
                            f"```python\ndef fn_{i}(x):\n    return x + 1\n```\n"
                            "Example:\n```python\n# usage\n```"
                        ),
                    },
                ]
            }
        )
        pre_prose_doc = _find_train_partition_doc(
            lambda i: {
                "messages": [
                    {"role": "user", "content": f"Write fn_{i}(x)."},
                    {
                        "role": "assistant",
                        "content": f"Here is the solution:\n```python\ndef fn_{i}(x):\n    return x + 1\n```",
                    },
                ]
            }
        )

        self.assertEqual(len(border_750["messages"][1]["content"]), 750)
        self.assertGreater(len(over_750["messages"][1]["content"]), 750)

        docs = [clean_1def, border_750, over_750, classdef_doc, multi_def_doc, multi_block_doc, pre_prose_doc]
        snaps = [copy.deepcopy(d) for d in docs]
        all_keys = [doc_key(d) for d in docs]

        with tempfile.TemporaryDirectory(prefix="mag_1def_") as td:
            mag_p = Path(td) / "mag.json.gz"
            mag_raw = gzip.compress(json.dumps({"doc_keys": all_keys}).encode("utf-8"), mtime=0)
            mag_p.write_bytes(mag_raw)
            mag_sha = sha256(mag_raw).hexdigest()
            env_patch = {
                "CS433_MAGICODER_PY_ALLOWLIST": str(mag_p),
                "CS433_MAGICODER_PY_ALLOWLIST_SHA256": mag_sha,
            }
            with mock.patch.dict(os.environ, env_patch, clear=False), mock.patch.object(rsc, "_get_tok", return_value=_FakeTok()):
                self.assertTrue(rsc.keep_magicoder_py_qwen_1def_mbpp(clean_1def))
                self.assertTrue(rsc.keep_magicoder_py_qwen_1def_mbpp(border_750))
                self.assertTrue(rsc.keep_magicoder_py_qwen_purebare(over_750))
                self.assertFalse(rsc.keep_magicoder_py_qwen_1def_mbpp(over_750))
                self.assertFalse(rsc.keep_magicoder_py_qwen_1def_mbpp(classdef_doc))
                self.assertFalse(rsc.keep_magicoder_py_qwen_1def_mbpp(multi_def_doc))
                self.assertFalse(rsc.keep_magicoder_py_qwen_1def_mbpp(multi_block_doc))
                self.assertFalse(rsc.keep_magicoder_py_qwen_1def_mbpp(pre_prose_doc))

        for d, snap in zip(docs, snaps, strict=True):
            self.assertEqual(d, snap)

    def test_wave5_sft_data_config_matches_builder_and_catalog(self) -> None:
        cfg_path = REPO_ROOT / "configs" / "data" / "final_sft_b4_w5.json"
        self.assertTrue(cfg_path.is_file())
        on_disk = json.loads(cfg_path.read_text(encoding="utf-8"))
        built = rsc.build_stage_b4_w5_sft_data_config()
        self.assertEqual(on_disk, built)
        self.assertEqual(set(built.keys()), {"comment", "sft"})
        sft = built["sft"]
        self.assertEqual(
            set(sft.keys()),
            {
                "final_gsm8k_3plus_clean",
                "final_gsm8k_2call_clean",
                "final_tinygsm_qwen_hyg",
                "final_magicoder_py_qwen_1def_mbpp",
            },
        )
        for name, spec in sft.items():
            prepare_data.check_catalog("sft", name, spec)
        self.assertEqual(sft["final_gsm8k_3plus_clean"]["data_flops"], 0)
        self.assertEqual(sft["final_gsm8k_3plus_clean"]["val_fraction"], 0.0)
        self.assertEqual(sft["final_gsm8k_2call_clean"]["data_flops"], 0)
        self.assertEqual(sft["final_gsm8k_2call_clean"]["val_fraction"], 0.0)
        self.assertEqual(sft["final_tinygsm_qwen_hyg"]["data_flops"], 1_317_370_964_931_379_200)
        self.assertEqual(sft["final_tinygsm_qwen_hyg"]["val_fraction"], 0.003)
        self.assertEqual(sft["final_magicoder_py_qwen_1def_mbpp"]["data_flops"], 43_781_304_060_975_515)
        self.assertEqual(sft["final_magicoder_py_qwen_1def_mbpp"]["val_fraction"], 0.003)


if __name__ == "__main__":
    unittest.main()
