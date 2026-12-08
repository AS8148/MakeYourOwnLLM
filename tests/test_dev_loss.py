import json
import math
import os
import tempfile
import unittest
from pathlib import Path

import torch

from nanochat.dataset import write_parquet_docs
from nanochat.gpt import GPT, GPTConfig
from scripts.data_audit.reviewed_sft_clean import (
    _keep_python_synth_common,
    _list_parquet_files_recursive,
    _python_synth_quality_ok,
)
from scripts.data_v1_filters import sft_partition
from scripts.evaluate_dev_loss import (
    _extract_pt_mixture_from_meta,
    compute_weighted_dev_loss,
    evaluate_conversations_bpb,
    evaluate_fineweb_val_bpb,
    export_holdout_slices,
)


class TinyCharTokenizer:
    """Minimal deterministic tokenizer supporting render_conversation and encode on CPU tests."""

    BOS = 0
    USER_START = 1
    USER_END = 2
    ASST_START = 3
    ASST_END = 4
    VOCAB = 64

    def get_bos_token_id(self) -> int:
        return self.BOS

    def _encode_str(self, text: str) -> list[int]:
        return [5 + (ord(ch) % (self.VOCAB - 5)) for ch in text]

    def encode(self, texts, *, prepend=None, num_threads=1):
        if isinstance(texts, str):
            out = self._encode_str(texts)
            return ([prepend] + out) if prepend is not None else out
        return [([prepend] if prepend is not None else []) + self._encode_str(t) for t in texts]

    def render_conversation(self, conversation, max_tokens=None):
        ids = [self.BOS]
        mask = [0]
        for msg in conversation["messages"]:
            content = msg["content"]
            if isinstance(content, list):
                text = "".join(p["text"] for p in content)
            else:
                text = content
            toks = self._encode_str(text)
            if msg["role"] == "user":
                ids.extend([self.USER_START, *toks, self.USER_END])
                mask.extend([0] * (len(toks) + 2))
            else:
                ids.extend([self.ASST_START, *toks, self.ASST_END])
                mask.extend([0] + [1] * (len(toks) + 1))
        if max_tokens is not None:
            ids = ids[:max_tokens]
            mask = mask[:max_tokens]
        return ids, mask


def _find_doc_with_partition(make_doc, target_partition: str, limit: int = 500) -> dict:
    for i in range(limit):
        doc = make_doc(i)
        if sft_partition(doc) == target_partition:
            return doc
    raise RuntimeError(f"Could not find synthetic doc with sft_partition == {target_partition!r}")


class DevLossTests(unittest.TestCase):
    def _small_model(self) -> tuple[GPT, torch.Tensor]:
        torch.manual_seed(0)
        cfg = GPTConfig(
            sequence_len=64,
            vocab_size=TinyCharTokenizer.VOCAB,
            n_layer=2,
            n_head=2,
            n_kv_head=2,
            n_embd=32,
            window_pattern="L",
        )
        model = GPT(cfg)
        model.init_weights()
        model.eval()
        # Special tokens 0..4 have 0 bytes; normal tokens 5..63 have 1..3 bytes
        token_bytes = torch.tensor([0, 0, 0, 0, 0] + [1 + (i % 3) for i in range(5, cfg.vocab_size)], dtype=torch.int64)
        return model, token_bytes

    def test_weighted_dev_loss_formula(self):
        bpbs = {"gsm8k": 1.2, "tinygsm": 0.8, "mbpp": 1.0, "python_synth": 0.6}
        expected = 0.50 * 1.2 + 0.25 * 0.8 + 0.25 * (0.50 * 1.0 + 0.50 * 0.6)
        self.assertAlmostEqual(compute_weighted_dev_loss(bpbs), expected, places=12)
        with self.assertRaisesRegex(ValueError, "Missing holdout slice BPBs"):
            compute_weighted_dev_loss({"gsm8k": 1.0, "tinygsm": 1.0})

    def test_right_padded_single_conversation_bpb_batch_size_invariance(self):
        model, token_bytes = self._small_model()
        tok = TinyCharTokenizer()
        convs = [
            {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello world"}]},
            {"messages": [{"role": "user", "content": "compute 2+2 quickly"}, {"role": "assistant", "content": "4"}]},
            {"messages": [{"role": "user", "content": "x" * 20}, {"role": "assistant", "content": "def f(a):\n return a+1"}]},
            {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a" * 80}]},  # truncated at 64
            {"messages": [{"role": "user", "content": "short"}, {"role": "assistant", "content": "ok fine thanks"}]},
        ]
        ref = evaluate_conversations_bpb(model, tok, convs, token_bytes, max_seq_len=64, device_batch_size=1, device="cpu")
        self.assertTrue(math.isfinite(ref["bpb"]) and ref["bpb"] > 0)
        self.assertEqual(ref["truncated_conversations"], 1)
        self.assertEqual(ref["conversations"], len(convs))

        for bs in (2, 3, 5, 8):
            with self.subTest(device_batch_size=bs):
                got = evaluate_conversations_bpb(model, tok, convs, token_bytes, max_seq_len=64, device_batch_size=bs, device="cpu")
                self.assertEqual(got["scored_tokens"], ref["scored_tokens"])
                self.assertEqual(got["scored_bytes"], ref["scored_bytes"])
                self.assertEqual(got["truncated_conversations"], ref["truncated_conversations"])
                self.assertAlmostEqual(got["bpb"], ref["bpb"], places=5)

    def test_lossless_fineweb_val_bpb_deterministic(self):
        model, token_bytes = self._small_model()
        tok = TinyCharTokenizer()
        with tempfile.TemporaryDirectory() as tmp:
            p0 = Path(tmp) / "part_00000.parquet"
            p1 = Path(tmp) / "part_00001.parquet"
            write_parquet_docs(["alpha beta gamma delta " * 5, "epsilon zeta eta theta " * 5], str(p0))
            write_parquet_docs(["iota kappa lambda mu " * 5, "nu xi omicron pi " * 5], str(p1))
            r1 = evaluate_fineweb_val_bpb(
                model, tok, token_bytes, max_seq_len=32, device_batch_size=2,
                eval_tokens=128, source_name="fineweb_pt15", parquet_paths=[p0, p1], device="cpu",
            )
            r2 = evaluate_fineweb_val_bpb(
                model, tok, token_bytes, max_seq_len=32, device_batch_size=2,
                eval_tokens=128, source_name="fineweb_pt15", parquet_paths=[p0, p1], device="cpu",
            )
        self.assertEqual(r1["fineweb_val_bpb"], r2["fineweb_val_bpb"])
        self.assertTrue(math.isfinite(r1["fineweb_val_bpb"]) and r1["fineweb_val_bpb"] > 0)
        self.assertEqual(r1["fineweb_val_tokens"], 128)
        self.assertEqual(r1["fineweb_val_steps"], 2)

    def test_export_holdout_zero_leakage_and_decontamination(self):
        # Build synthetic eval suite with one math question that we will intentionally leak to test decontamination
        leaked_q = "A baker makes twelve cinnamon rolls and sells five of them at the village market today"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            suite_dir = root / "suite"
            suite_dir.mkdir()
            (suite_dir / "math_val.jsonl").write_text(
                json.dumps({"id": "gsm8k_easy/0", "family": "math", "subset": "gsm8k_easy", "question": leaked_q, "answer": "7"}) + "\n"
            )
            (suite_dir / "code_val.jsonl").write_text(
                json.dumps({
                    "id": "mbpp_easy/0", "family": "code", "subset": "mbpp_easy",
                    "question": "Write a python function to triple a value",
                    "prompt": "Write a python function to triple a value",
                    "entry_point": "triple", "visible_tests": ["assert triple(2) == 6"],
                    "test": "assert triple(2) == 6", "imports": "",
                }) + "\n"
            )

            def make_gsm(i: int) -> dict:
                return {
                    "messages": [
                        {"role": "user", "content": f"Synthetic holdout math problem variant_{i} with alpha_{i} items and beta_{i} boxes."},
                        {"role": "assistant", "content": [{"type": "text", "text": "#### 10"}]},
                    ]
                }

            gsm_holdout = _find_doc_with_partition(make_gsm, "holdout")
            gsm_train = _find_doc_with_partition(make_gsm, "train")
            gsm_leaked = {
                "messages": [
                    {"role": "user", "content": leaked_q},
                    {"role": "assistant", "content": [{"type": "text", "text": "#### 7"}]},
                ]
            }

            train_jsonl = root / "train.jsonl"
            train_jsonl.write_text(json.dumps(gsm_train) + "\n")

            out_dir = root / "holdout"
            manifest = export_holdout_slices(
                out_dir,
                suite_dir=str(suite_dir),
                train_jsonl_paths=[train_jsonl],
                gsm8k_docs=[gsm_holdout, gsm_train, gsm_leaked],
                mbpp_items=[],
                tinygsm_docs=[],
                python_synth_docs=[],
                check_tinygsm_token_length=False,
            )
            self.assertEqual(manifest["slices"]["gsm8k"]["rows"], 1)
            self.assertEqual(manifest["train_disjoint_check"]["external_rows"], 1)
            exported = [json.loads(line) for line in (out_dir / "gsm8k.jsonl").read_text().splitlines() if line.strip()]
            self.assertEqual(len(exported), 1)
            self.assertEqual(sft_partition(exported[0]), "holdout")

    def test_python_synth_quality_ok_and_symlink_safe_parquet_walker(self):
        # Verify _python_synth_quality_ok accepts clean holdout row while _keep_python_synth_common rejects it
        def make_py(i: int) -> dict:
            return {
                "messages": [
                    {"role": "user", "content": f"Write a Python function compute_val_{i}(xs) that sums squared integers for scenario tag_{i}."},
                    {"role": "assistant", "content": f"```python\ndef compute_val_{i}(xs):\n    return sum(x * x for x in xs)\n```"},
                ]
            }

        py_holdout = _find_doc_with_partition(make_py, "holdout")
        py_train = _find_doc_with_partition(make_py, "train")
        # Patch rendered_sft_token_length so this unit test runs cleanly without requiring a local tokenizer cache
        from unittest.mock import patch

        with patch("scripts.data_audit.reviewed_sft_clean.rendered_sft_token_length", return_value=64), \
             patch("scripts.data_audit.reviewed_sft_clean.assistant_python_conciseness_ok", return_value=True):
            self.assertTrue(_python_synth_quality_ok(py_holdout))
            self.assertFalse(_keep_python_synth_common(py_holdout))
            self.assertTrue(_python_synth_quality_ok(py_train))
            self.assertTrue(_keep_python_synth_common(py_train))

        # Verify _list_parquet_files_recursive follows symlinks AND handles symlink cycles safely
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target_dir = root / "real_shards"
            target_dir.mkdir()
            pq_file = target_dir / "shard_000.parquet"
            pq_file.write_bytes(b"PAR1")

            scan_root = root / "scan"
            scan_root.mkdir()
            os.symlink(target_dir, scan_root / "linked")
            os.symlink(scan_root, target_dir / "cycle_back")
            os.symlink(root / "does_not_exist.parquet", scan_root / "dangling.parquet")

            found = _list_parquet_files_recursive(scan_root)
            self.assertEqual([p.name for p in found], ["shard_000.parquet"])

    def test_extract_pt_mixture_prefers_base_train_ledger_and_empty_verify_fails(self):
        # Ledger base_train mixture takes precedence over top-level SFT mixture
        meta = {
            "mixture": {"gsm8k": 4.0, "mbpp": 8.0},
            "compute_ledger": {
                "stages": [
                    {"stage": "base_train", "mixture": {"fineweb_pt15": 0.3, "final_codeparrot_clean": 0.7}},
                    {"stage": "sft", "mixture": "gsm8k:4,mbpp:8"},
                ]
            },
        }
        self.assertEqual(
            _extract_pt_mixture_from_meta(meta),
            {"fineweb_pt15": 0.3, "final_codeparrot_clean": 0.7},
        )

        # Passing an empty --verify-train-jsonl must fail loudly instead of silently skipping verification
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            suite_dir = root / "suite"
            suite_dir.mkdir()
            (suite_dir / "math_val.jsonl").write_text(
                json.dumps({"id": "gsm8k_easy/0", "family": "math", "subset": "gsm8k_easy", "question": "q", "answer": "1"}) + "\n"
            )
            (suite_dir / "code_val.jsonl").write_text(
                json.dumps({
                    "id": "mbpp_easy/0", "family": "code", "subset": "mbpp_easy",
                    "question": "q", "prompt": "q", "entry_point": "f",
                    "visible_tests": [], "test": "assert f() == 1", "imports": "",
                }) + "\n"
            )
            empty_train = root / "empty_train.jsonl"
            empty_train.write_text("")
            with self.assertRaisesRegex(ValueError, "nonempty"):
                export_holdout_slices(
                    root / "out",
                    suite_dir=str(suite_dir),
                    train_jsonl_paths=[empty_train],
                    gsm8k_docs=[],
                    mbpp_items=[],
                    tinygsm_docs=[],
                    python_synth_docs=[],
                )

    def test_export_holdout_slices_lazy_task_loading_no_late_binding_bug(self):
        """Regression test for late-binding `task` closure bug when default lazy loaders are used."""
        from unittest.mock import patch

        def _alpha_tag(i: int) -> str:
            return f"tok{chr(97 + (i % 26))}{chr(97 + ((i // 26) % 26))}"

        def make_gsm(i: int) -> dict:
            tag = _alpha_tag(i)
            return {
                "messages": [
                    {"role": "user", "content": f"Lazy GSM8K unique problem {tag}: compute {i + 5} plus 3."},
                    {"role": "assistant", "content": [{"type": "text", "text": f"The sum is {i + 8}.\n#### {i + 8}"}]},
                ]
            }

        def make_mbpp(i: int) -> tuple[dict, dict]:
            tag = _alpha_tag(i)
            doc = {
                "messages": [
                    {
                        "role": "user",
                        "content": f"Write a function add_const_{tag}(x) that returns x + {i + 1}.\nYour code should pass this test:\nassert add_const_{tag}(2) == {i + 3}",
                    },
                    {
                        "role": "assistant",
                        "content": f"```python\ndef add_const_{tag}(x):\n    return x + {i + 1}\n```",
                    },
                ]
            }
            raw_row = {
                "text": f"Write a function add_const_{tag}(x) that returns x + {i + 1}.",
                "code": f"def add_const_{tag}(x):\n    return x + {i + 1}\n",
                "test_list": [f"assert add_const_{tag}(2) == {i + 3}"],
            }
            return doc, raw_row

        def make_tinygsm(i: int) -> dict:
            tag = _alpha_tag(i)
            return {
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Write a Python function `solution()` that computes and returns the numerical answer "
                            f"to this problem.\nAlice collects {i + 4} {tag}marbles and buys 6 more {tag}marbles. How many {tag}marbles does she have?"
                        ),
                    },
                    {
                        "role": "assistant",
                        "content": f"```python\ndef solution():\n    a = {i + 4}\n    b = 6\n    return a + b\n```",
                    },
                ]
            }

        def make_py(i: int) -> dict:
            tag = _alpha_tag(i)
            return {
                "messages": [
                    {"role": "user", "content": f"Write a Python function sq_sum_{tag}(xs) that sums squares for case_{tag}."},
                    {"role": "assistant", "content": f"```python\ndef sq_sum_{tag}(xs):\n    return sum(v * v for v in xs)\n```"},
                ]
            }

        gsm_hold = _find_doc_with_partition(make_gsm, "holdout")
        mbpp_doc, mbpp_row = None, None
        for idx in range(500):
            cand_doc, cand_row = make_mbpp(idx)
            if sft_partition(cand_doc) == "holdout":
                mbpp_doc, mbpp_row = cand_doc, cand_row
                break
        assert mbpp_doc is not None and mbpp_row is not None
        tiny_hold = _find_doc_with_partition(make_tinygsm, "holdout")
        smol_hold = _find_doc_with_partition(make_py, "holdout")
        mag_hold = _find_doc_with_partition(lambda j: make_py(300 + j), "holdout")

        class FakeGSM8K:
            def __init__(self, subset="main", split="train"):
                self._items = [gsm_hold]

            def __len__(self):
                return len(self._items)

            def __getitem__(self, idx):
                return self._items[idx]

        class FakeMBPP:
            def __init__(self, splits=("train", "prompt", "validation")):
                self._docs = [mbpp_doc]
                self.rows = [mbpp_row]

            def __len__(self):
                return len(self._docs)

            def get_example(self, idx):
                return self._docs[idx]

        class FakeTinyGSM:
            def __init__(self):
                self._items = [tiny_hold]

            def __len__(self):
                return len(self._items)

            def __getitem__(self, idx):
                return self._items[idx]

        class FakeSmolTalk:
            def __init__(self, split="train"):
                self._items = [smol_hold]

            def __len__(self):
                return len(self._items)

            def __getitem__(self, idx):
                return self._items[idx]

        class FakeMagicoder:
            def __init__(self):
                self._items = [mag_hold]

            def __len__(self):
                return len(self._items)

            def __getitem__(self, idx):
                return self._items[idx]

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            suite_dir = root / "suite"
            suite_dir.mkdir()
            (suite_dir / "math_val.jsonl").write_text(
                json.dumps({"id": "gsm8k_easy/0", "family": "math", "subset": "gsm8k_easy", "question": "unrelated z", "answer": "999"}) + "\n"
            )
            (suite_dir / "code_val.jsonl").write_text(
                json.dumps({
                    "id": "mbpp_easy/0", "family": "code", "subset": "mbpp_easy",
                    "question": "unrelated code", "prompt": "unrelated code", "entry_point": "unrelated_fn",
                    "visible_tests": [], "test": "assert unrelated_fn() == 0", "imports": "",
                }) + "\n"
            )
            out_dir = root / "holdout"
            with patch("tasks.gsm8k.GSM8K", FakeGSM8K), \
                 patch("tasks.mbpp.MBPP", FakeMBPP), \
                 patch("tasks.tinygsm.TinyGSM", FakeTinyGSM), \
                 patch("tasks.smoltalk.SmolTalk", FakeSmolTalk), \
                 patch("tasks.magicoder.Magicoder", FakeMagicoder), \
                 patch("scripts.evaluate_dev_loss.reference_reason", return_value=None), \
                 patch("scripts.data_audit.reviewed_sft_clean.rendered_sft_token_length", return_value=64), \
                 patch("scripts.data_audit.reviewed_sft_clean.assistant_python_conciseness_ok", return_value=True):
                manifest = export_holdout_slices(
                    out_dir,
                    suite_dir=str(suite_dir),
                    check_tinygsm_token_length=False,
                )

            self.assertEqual(manifest["slices"]["gsm8k"]["rows"], 1)
            self.assertEqual(manifest["slices"]["mbpp"]["rows"], 1)
            self.assertEqual(manifest["slices"]["tinygsm"]["rows"], 1)
            self.assertEqual(manifest["slices"]["python_synth"]["rows"], 2)

            exported_gsm = json.loads((out_dir / "gsm8k.jsonl").read_text().strip())
            exported_mbpp = json.loads((out_dir / "mbpp.jsonl").read_text().strip())
            exported_tiny = json.loads((out_dir / "tinygsm.jsonl").read_text().strip())
            self.assertIn("Lazy GSM8K unique problem", exported_gsm["messages"][0]["content"])
            self.assertIn("def add_const_", exported_mbpp["messages"][1]["content"])
            self.assertIn("def solution():", exported_tiny["messages"][1]["content"])


if __name__ == "__main__":
    unittest.main()
