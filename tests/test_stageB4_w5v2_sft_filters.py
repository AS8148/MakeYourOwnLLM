"""Unit tests for Stage B.4 Wave 5 v2 surgical TinyGSM pure-selection filter and data config."""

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


def _make_tg(question: str, body: str) -> dict:
    return {
        "messages": [
            {"role": "user", "content": _TINY_PREFIX + question},
            {"role": "assistant", "content": f"```python\ndef solution():\n{body}\n```"},
        ]
    }


class StageB4Wave5v2SurgicalTinyGsmTests(unittest.TestCase):
    def test_surgical_filter_keeps_clean_bullets_hints_student_and_genuine_floordiv_and_drops_defects(self) -> None:
        # --- MUST KEEP ---
        clean_doc = _find_train_partition_doc(
            lambda i: _make_tg(
                f"Alice has {10 + i} apples and buys 5 more. How many apples does she have?",
                f"    total = {10 + i} + 5\n    return total",
            )
        )
        clean_bullet_doc = _find_train_partition_doc(
            lambda i: _make_tg(
                f"- Beth works seven hours a day and earns ${9 + i}.50 per hour. How much does she earn in 2 days?",
                f"    daily = 7 * ({9 + i} + 0.5)\n    return daily * 2",
            )
        )
        clean_nospace_bullet_doc = _find_train_partition_doc(
            lambda i: _make_tg(
                f"-Ben earns ${15 + i} per hour for working at a bookstore for 4 hours. How much does he earn?",
                f"    total = ({15 + i}) * 4\n    return total",
            )
        )
        hint_paren_doc = _find_train_partition_doc(
            lambda i: _make_tg(
                f"Find the area of a circle of radius {3 + i}. (Hint: Area of a circle = pi * radius^2)",
                f"    radius = {3 + i}\n    area = 3.14 * radius * radius\n    return area",
            )
        )
        hint_colon_doc = _find_train_partition_doc(
            lambda i: _make_tg(
                f"A jacket costs ${50 + i} with a 20% discount. Hint: multiply by 0.8. What is the sale price?",
                f"    price = {50 + i}\n    sale = price * 0.8\n    return sale",
            )
        )
        student_doc = _find_train_partition_doc(
            lambda i: _make_tg(
                f"Student: Ben has {12 + i} marbles and gets 4 more. How many marbles does Ben have?",
                f"    total = {12 + i} + 4\n    return total",
            )
        )
        genuine_fdiv_doc = _find_train_partition_doc(
            lambda i: _make_tg(
                f"How many full crates of 45 bottles fit in {1000 + i} bottles?",
                f"    crates = {1000 + i} // 45\n    return crates",
            )
        )
        genuine_fdiv_aug_doc = _find_train_partition_doc(
            lambda i: _make_tg(
                f"A baker packs {100 + 3 * i + 1} cookies into full boxes of 3. How many full boxes?",
                f"    boxes = {100 + 3 * i + 1}\n    boxes //= 3\n    return boxes",
            )
        )
        range_fdiv_doc = _find_train_partition_doc(
            lambda i: _make_tg(
                f"Count total stickers over {36 + 12 * i} months in yearly cycles.",
                f"    n = {36 + 12 * i}\n    total = 0\n    for k in range(n // 12):\n        total += k + 1\n    return total",
            )
        )
        pow_fdiv_doc = _find_train_partition_doc(
            lambda i: _make_tg(
                f"Bacteria doubles every 5 hours over {20 + 5 * i} hours starting at 1.",
                f"    time = {20 + 5 * i}\n    return 2 ** (time // 5)",
            )
        )
        genuine_int_div_doc = _find_train_partition_doc(
            lambda i: _make_tg(
                f"How many full packs of 3 fit in {10 + 3 * i} pencils?",
                f"    packs = int({10 + 3 * i} / 3)\n    return packs",
            )
        )
        genuine_both_doc = _find_train_partition_doc(
            lambda i: _make_tg(
                f"Combine full groups of 45 from {1000 + i} and full packs of 3 from 10.",
                f"    a = {1000 + i} // 45\n    b = int(10 / 3)\n    return a + b",
            )
        )

        # --- MUST DROP ---
        print_space_doc = _find_train_partition_doc(
            lambda i: _make_tg(
                f"Compute {10 + i} plus 2.",
                f"    result = {10 + i} + 2\n    print (result)\n    return result",
            )
        )
        print_tight_doc = _find_train_partition_doc(
            lambda i: _make_tg(
                f"Compute {20 + i} plus 3.",
                f"    result = {20 + i} + 3\n    print(result)\n    return result",
            )
        )
        grat_fdiv_doc = _find_train_partition_doc(
            lambda i: _make_tg(
                f"Divide {27 + 3 * i} apples equally among 3 baskets.",
                f"    ans = {27 + 3 * i} // 3\n    return ans",
            )
        )
        grat_fdiv_aug_doc = _find_train_partition_doc(
            lambda i: _make_tg(
                f"Divide {30 + 3 * i} coins into 3 equal piles.",
                f"    ans = {30 + 3 * i}\n    ans //= 3\n    return ans",
            )
        )
        grat_int_div_doc = _find_train_partition_doc(
            lambda i: _make_tg(
                f"Divide {12 + 4 * i} cakes among 4 tables.",
                f"    ans = int({12 + 4 * i} / 4)\n    return ans",
            )
        )
        genuine_fdiv_plus_grat_int_doc = _find_train_partition_doc(
            lambda i: _make_tg(
                f"Mix genuine 1000//45 with gratuitous int(12/4) for item {i}.",
                f"    a = {1000 + i} // 45\n    b = int(12 / 4)\n    return a + b",
            )
        )
        neg_static_doc = _find_train_partition_doc(
            lambda i: _make_tg(
                f"In town_{i}, temperature starts at 5 and drops by {10 + i}. What is the new temperature?",
                f"    ans = 5 - {10 + i}\n    return ans",
            )
        )
        neg_exec_cache_doc = _find_train_partition_doc(
            lambda i: _make_tg(
                f"In lab_{i}, loop sum drops below zero for offset {i}.",
                f"    vals = [-10, -{i + 1}]\n    total = 0\n    for x in vals:\n        total += x\n    return total",
            )
        )
        meta_poss_q_doc = _find_train_partition_doc(
            lambda i: _make_tg(
                f"Possible questions are: Lily_{i} has 3 boxes of 12 cookies. How many cookies?",
                f"    return 3 * 12 + {i}",
            )
        )
        meta_gen_tokens_doc = _find_train_partition_doc(
            lambda i: _make_tg(
                f"-Before starting question 1, write <|start|> Lexi_{i} bakes 6 cookies for 4 friends.",
                f"    return 6 * 4 + {i}",
            )
        )
        meta_dash_label_doc = _find_train_partition_doc(
            lambda i: _make_tg(
                f"-Example output: Nina_{i} bought 4 packs of oranges at $3 each.",
                f"    return 4 * 3 + {i}",
            )
        )
        meta_dash_stem_doc = _find_train_partition_doc(
            lambda i: _make_tg(
                f"-Make sure to use proper Python syntax and indentations. Anna_{i} has 120 beads and buys 5 more.",
                f"    return 120 + 5 + {i}",
            )
        )
        meta_example_code_doc = _find_train_partition_doc(
            lambda i: _make_tg(
                f"-Example question and code: Question: Stacy_{i} bought 6 items at $15 each.",
                f"    return 6 * 15 + {i}",
            )
        )
        meta_use_print_doc = _find_train_partition_doc(
            lambda i: _make_tg(
                f"-Use print() to print out the answer in **every single step**. Adam_{i} uses 600 g of flour and 250 g of chips.",
                f"    return 600 + 250 + {i}",
            )
        )
        meta_here_example_doc = _find_train_partition_doc(
            lambda i: _make_tg(
                f"Here is an example: Laura_{i} bought 15 bags of apples with 8 apples each.",
                f"    return 15 * 8 + {i}",
            )
        )
        meta_no_repeat_doc = _find_train_partition_doc(
            lambda i: _make_tg(
                f"-Do not repeat my seed question or any of the new questions. Amy_{i} has 5 flower pots and buys 3 more.",
                f"    return 5 + 3 + {i}",
            )
        )

        # Ensure genuine_fdiv_doc actually has a non-zero remainder (1000 + i not divisible by 45)
        self.assertNotEqual((1000 + int(genuine_fdiv_doc["messages"][1]["content"].split("crates = ")[1].split(" //")[0]) - 1000) % 45, 0)

        keep_docs = [
            clean_doc,
            clean_bullet_doc,
            clean_nospace_bullet_doc,
            hint_paren_doc,
            hint_colon_doc,
            student_doc,
            genuine_fdiv_doc,
            genuine_fdiv_aug_doc,
            range_fdiv_doc,
            pow_fdiv_doc,
            genuine_int_div_doc,
            genuine_both_doc,
        ]
        drop_docs = [
            print_space_doc,
            print_tight_doc,
            grat_fdiv_doc,
            grat_fdiv_aug_doc,
            grat_int_div_doc,
            genuine_fdiv_plus_grat_int_doc,
            neg_static_doc,
            neg_exec_cache_doc,
            meta_poss_q_doc,
            meta_gen_tokens_doc,
            meta_dash_label_doc,
            meta_dash_stem_doc,
            meta_example_code_doc,
            meta_use_print_doc,
            meta_here_example_doc,
            meta_no_repeat_doc,
        ]
        all_docs = keep_docs + drop_docs
        snaps = [copy.deepcopy(d) for d in all_docs]
        all_keys = [doc_key(d) for d in all_docs]

        with tempfile.TemporaryDirectory(prefix="tg_surg_") as td:
            root = Path(td)
            allow_p = root / "tg_allow.json.gz"
            allow_raw = gzip.compress(json.dumps({"doc_keys": all_keys}).encode("utf-8"), mtime=0)
            allow_p.write_bytes(allow_raw)
            allow_sha = sha256(allow_raw).hexdigest()

            exec_payload = {
                doc_key(neg_exec_cache_doc): "-11",
                doc_key(range_fdiv_doc): "6",
                doc_key(pow_fdiv_doc): "16",
                doc_key(print_space_doc): "12",
                doc_key(print_tight_doc): "23",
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
            with (
                mock.patch.dict(os.environ, env_patch, clear=False),
                mock.patch.object(rsc, "_get_tok", return_value=_FakeTok()),
            ):
                for d in keep_docs:
                    self.assertTrue(rsc.keep_tinygsm_qwen_selected(d), f"Expected selected: {d}")
                    self.assertTrue(rsc.keep_tinygsm_qwen_surg(d), f"Expected surg keep: {d}")
                for d in drop_docs:
                    self.assertFalse(rsc.keep_tinygsm_qwen_surg(d), f"Expected surg drop: {d}")

                # Verify single-pass: extract_dual_static_return called ONCE on a clean static doc
                with mock.patch.object(
                    rsc, "extract_dual_static_return", wraps=rsc.extract_dual_static_return
                ) as spy_static:
                    self.assertTrue(rsc.keep_tinygsm_qwen_surg(clean_doc))
                    self.assertEqual(spy_static.call_count, 1)

                # Verify fail-closed on pow_fdiv_doc when r_div is None (2 ** (time / 5) -> float exponent or non-static)
                self.assertIsNone(rsc.tinygsm_surg_code_hygiene_defect_reason(pow_fdiv_doc["messages"][1]["content"]))

            # Verify SHA-256 mismatch on exec cache fails closed even on static rows
            bad_env = {**env_patch, "CS433_TINYGSM_EXEC_CACHE_SHA256": "0" * 64}
            with (
                mock.patch.dict(os.environ, bad_env, clear=False),
                mock.patch.object(rsc, "_get_tok", return_value=_FakeTok()),
                self.assertRaisesRegex(ValueError, "Exec cache SHA-256 mismatch"),
            ):
                rsc.keep_tinygsm_qwen_surg(clean_doc)

        for d, snap in zip(all_docs, snaps, strict=True):
            self.assertEqual(d, snap)

    def test_pow_floordiv_rdiv_none_fails_safe_keep(self) -> None:
        """Explicitly verify that when rewritten `//` -> `/` yields `r_div is None`, filter keeps the row."""
        resp = "```python\ndef solution():\n    time = 20\n    return 2 ** (time // 5)\n```"
        orig = rsc.extract_dual_static_return(resp)
        self.assertIsNotNone(orig)
        with mock.patch.object(rsc, "extract_dual_static_return", return_value=None):
            self.assertIsNone(
                rsc.tinygsm_surg_code_hygiene_defect_reason(resp, r_orig=orig, is_static=True)
            )

    def test_wave5v2_sft_data_config_matches_builder_and_catalog(self) -> None:
        cfg_path = REPO_ROOT / "configs" / "data" / "final_sft_b4_w5v2.json"
        self.assertTrue(cfg_path.is_file())
        on_disk = json.loads(cfg_path.read_text(encoding="utf-8"))
        built = rsc.build_stage_b4_w5v2_sft_data_config()
        self.assertEqual(on_disk, built)
        self.assertEqual(set(built.keys()), {"comment", "sft"})
        sft = built["sft"]
        self.assertEqual(set(sft.keys()), {"final_tinygsm_qwen_surg"})
        for name, spec in sft.items():
            prepare_data.check_catalog("sft", name, spec)
        self.assertEqual(sft["final_tinygsm_qwen_surg"]["data_flops"], 1_317_370_964_931_379_200)
        self.assertEqual(sft["final_tinygsm_qwen_surg"]["val_fraction"], 0.003)


if __name__ == "__main__":
    unittest.main()
