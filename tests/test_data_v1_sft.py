import json
import os
import random
import unittest
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import tiktoken
import torch

from nanochat.datapipe import fingerprints
from nanochat.tokenizer import SPECIAL_TOKENS, RustBPETokenizer
from scripts.data_v1_sft import load_sft_optimizer_state, preflight
from tasks.registry import build_sft_mixture, mixture_sources


def _tokenizer():
    return RustBPETokenizer(tiktoken.Encoding(
        "sft-test-bytes", pat_str=r"(?s).+",
        mergeable_ranks={bytes([i]): i for i in range(256)},
        special_tokens={name: i for i, name in enumerate(SPECIAL_TOKENS, 256)},
    ), "<|bos|>")


def _messages(task):
    return [tuple(message["content"] for message in task[i]["messages"]) for i in range(len(task))]


class DataV1SftTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        scope = patch.dict(os.environ, {"NANOCHAT_BASE_DIR": str(self.root)})
        scope.start()
        self.addCleanup(scope.stop)
        # CustomJSON keeps lazy handles open for the lifetime of each task.
        files = ExitStack()
        self.addCleanup(files.close)
        tracked_open = patch("tasks.customjson.open", create=True,
                             new=lambda *args, **kwargs: files.enter_context(open(*args, **kwargs)))  # noqa: SIM115
        tracked_open.start()
        self.addCleanup(tracked_open.stop)

    def _lane(self, alias, size, answer=None, val_size=0):
        lane = self.root / "data" / "sft" / alias
        lane.mkdir(parents=True)
        (lane / "manifest.json").write_text(json.dumps({"fingerprint": alias}), encoding="utf-8")
        for split, count in (("train", size), ("val", val_size)):
            if count:
                with (lane / f"{split}.jsonl").open("w", encoding="utf-8") as output:
                    for i in range(count):
                        row = {"question": str(i), "answer": f"{alias}-{split}" if answer is None else answer}
                        output.write(json.dumps(row) + "\n")

    def _preflight(self, spec, *, seq_len=8, microbatch=1, batch_size=1, world_size=1, num_iterations=1, data_seed=3):
        train, _, _ = build_sft_mixture(spec, data_seed=data_seed)
        return preflight(train, _tokenizer(), mixture=spec, data_seed=data_seed, seq_len=seq_len,
                         microbatch=microbatch, batch_size=batch_size, world_size=world_size,
                         num_iterations=num_iterations, source_fingerprints=fingerprints(mixture_sources(spec), "sft"))

    def test_default_order_matches_legacy_mixture_and_seed_only_changes_train(self):
        self._lane("a", 9, val_size=3)
        self._lane("b", 8, val_size=2)
        spec = "a:2,b:0.5"
        train, val, _ = build_sft_mixture(spec)
        expected = [(str(i), "a-train") for i in range(9)] * 2 + [(str(i), "b-train") for i in range(4)]
        random.Random(42).shuffle(expected)
        self.assertEqual(_messages(train), expected)
        self.assertEqual(_messages(build_sft_mixture(spec, data_seed=42)[0]), expected)
        seeded, seeded_val, _ = build_sft_mixture(spec, data_seed=-17)
        self.assertCountEqual(_messages(seeded), expected)
        self.assertNotEqual(_messages(seeded), expected)
        self.assertEqual(_messages(seeded), _messages(build_sft_mixture(spec, data_seed=-17)[0]))
        self.assertEqual(_messages(val), _messages(seeded_val))

    def test_exact_lanes_select_independent_nested_distinct_subsets(self):
        self._lane("a", 31)
        self._lane("b", 11)
        self._lane("unused", 3)
        spec = "a:@5,b:@7,unused:@0"
        self.assertEqual(mixture_sources(spec), ["a", "b", "unused"])
        small, _, _ = build_sft_mixture(spec, data_seed=20)
        small = _messages(small)
        large = _messages(build_sft_mixture("b:@7,a:@10", data_seed=20)[0])
        changed = _messages(build_sft_mixture(spec, data_seed=21)[0])
        self.assertEqual(Counter(answer for _, answer in small), {"a-train": 5, "b-train": 7})
        self.assertEqual(len(set(small)), 12)
        self.assertLess(set(small), set(large))
        self.assertEqual({r for r in small if r[1] == "b-train"}, {r for r in large if r[1] == "b-train"})
        self.assertNotEqual(set(small), set(changed))
        self.assertEqual(small, _messages(build_sft_mixture(spec, data_seed=20)[0]))

    def test_malformed_exact_counts_and_insufficient_supply_fail_clearly(self):
        self._lane("few", 3)
        with self.assertRaisesRegex(ValueError, "'few' requests 4 distinct rows, but only 3 are available"):
            build_sft_mixture("few:@4")
        for spec in ("few:@1.5", "few:@-1", "few:@", "few:@1,few:1", "few:1,few:@1"):
            with self.subTest(spec=spec):
                for parse in (mixture_sources, build_sft_mixture):
                    with self.assertRaisesRegex(ValueError, "exact SFT lane|Exact-count SFT lane"):
                        parse(spec)

    def test_exact_accounting_has_correct_padding_truncation_and_targets(self):
        for alias, answer, seq_len, charged, padding, targets, placed, truncated in (
            ("padding", "", 8, 6, 2, 1, 1, 0),
            ("cropped", "abcdefgh", 8, 8, 0, 4, 1, 1),
            ("exact", "abc", 8, 8, 0, 4, 1, 0),
            ("paired", "", 11, 11, 0, 2, 2, 0),
        ):
            with self.subTest(alias=alias):
                self._lane(alias, 8, answer)
                report = self._preflight(f"{alias}:@8", seq_len=seq_len)
                self.assertEqual(report["completed_steps"], 1)
                self.assertEqual(report["planned"], {"charged_positions": seq_len, "lane_rows": {alias: 8}})
                digest = report["consumed"].pop("paid_batch_sha256_by_rank")
                self.assertRegex(digest["0"], r"^[0-9a-f]{64}$")
                self.assertEqual(report["consumed"], {
                    "charged_positions": seq_len, "padding_positions": padding, "assistant_targets": targets,
                    "lanes": {alias: {"charged_positions": charged, "assistant_targets": targets,
                                      "placed_conversations": placed, "complete_conversations": placed - truncated,
                                      "truncated_conversations": truncated, "unique_conversations": placed,
                                      "repeated_conversations": 0}},
                })

    def test_last_real_batch_is_payable_at_accumulation_one(self):
        self._lane("full", 2, "")
        report = self._preflight("full:@2", seq_len=5, num_iterations=2)
        self.assertEqual(report["completed_steps"], 2)
        self.assertEqual(report["consumed"]["lanes"]["full"]["unique_conversations"], 2)

    def test_short_accumulation_does_not_wrap_to_make_an_update(self):
        self._lane("short", 3, "")
        with self.assertRaisesRegex(ValueError, "exhausted at step 0.*rank 0 has 3 of 4 required microbatches"):
            self._preflight("short:@3", seq_len=5, batch_size=4)

    def test_final_partial_microbatch_can_pad_remaining_sequences(self):
        self._lane("partial", 3, "")
        report = self._preflight("partial:@3", seq_len=5, microbatch=2, batch_size=2, num_iterations=2)
        self.assertEqual(report["consumed"]["padding_positions"], 5)
        self.assertEqual(report["consumed"]["assistant_targets"], 3)
        self.assertEqual(report["consumed"]["lanes"]["partial"]["unique_conversations"], 3)

    def test_distributed_cardinality_keeps_only_declared_repeats(self):
        self._lane("repeat", 3, "")
        layout = {"seq_len": 5, "world_size": 2, "batch_size": 6}
        report = self._preflight("repeat:2", **layout)
        counts = report["consumed"]["lanes"]["repeat"]
        self.assertEqual(report["consumed"]["charged_positions"], 30)
        self.assertEqual(counts["complete_conversations"], 6)
        self.assertEqual(counts["unique_conversations"], 3)
        self.assertEqual(counts["repeated_conversations"], 3)
        self.assertEqual(set(report["consumed"]["paid_batch_sha256_by_rank"]), {"0", "1"})
        with self.assertRaisesRegex(ValueError, "exhausted at step 1 before the required endpoint of 2"):
            self._preflight("repeat:2", num_iterations=2, **layout)

    def test_paid_digest_binds_row_order_and_token_values_not_just_counts(self):
        self._lane("same", 2, "x")
        path = self.root / "data" / "sft" / "same" / "train.jsonl"
        identical_rows = json.dumps({"question": "q", "answer": "x"}) + "\n"
        path.write_text(identical_rows * 2, encoding="utf-8")

        def measure(seed):
            consumed = self._preflight("same:@2", seq_len=6, num_iterations=2, data_seed=seed)["consumed"]
            digest = consumed.pop("paid_batch_sha256_by_rank")
            return digest, consumed

        digest, counts = measure(0)
        self.assertEqual(measure(0), (digest, counts))
        # Both streams render identical X/Y, so only the physical IDs distinguish their order.
        reverse_digest, reverse_counts = measure(1)
        self.assertEqual(reverse_counts, counts)
        self.assertNotEqual(reverse_digest, digest)
        # The physical IDs and geometry stay fixed, but a same-length token edit changes X/Y.
        path.write_text(identical_rows + identical_rows.replace('"x"', '"y"'), encoding="utf-8")
        edited_digest, edited_counts = measure(0)
        self.assertEqual(edited_counts, counts)
        self.assertNotEqual(edited_digest, digest)

    def test_ignored_targets_reject_paid_batch_but_not_unpaid_next_batch(self):
        self._lane("mask", 2, "")
        path = self.root / "data" / "sft" / "mask" / "train.jsonl"
        short = json.dumps({"question": "q", "answer": ""}) + "\n"
        long = json.dumps({"question": "long prompt", "answer": ""}) + "\n"
        path.write_text(short + long, encoding="utf-8")
        prefix = self._preflight("mask:@2", seq_len=5, data_seed=0)
        self.assertEqual(prefix["consumed"]["assistant_targets"], 1)
        with self.assertRaisesRegex(ValueError, "no supervised targets at step 1, rank 0, microbatch 2"):
            self._preflight("mask:@2", seq_len=5, batch_size=2, data_seed=0)
        with self.assertRaisesRegex(ValueError, "no supervised targets at step 1, rank 1, microbatch 1"):
            self._preflight("mask:@2", seq_len=5, batch_size=2, world_size=2, data_seed=0)
        path.write_text(short * 2, encoding="utf-8")
        replay = self._preflight("mask:@2", seq_len=5, data_seed=0)
        self.assertEqual(prefix["consumed"], replay["consumed"])

    def test_required_warm_start_requires_the_requested_shard(self):
        checkpoint = self.root / "base_checkpoints" / "parent"
        checkpoint.mkdir(parents=True)
        options = {"rank": 1, "model_tag": "parent", "step": 7}
        state = {"state": {}, "param_groups": []}
        torch.save(state, checkpoint / "optim_000007_rank0.pt")
        self.assertIsNone(load_sft_optimizer_state("base", "cpu", required=False, **options))
        with self.assertRaisesRegex(FileNotFoundError, "optimizer checkpoint shard is missing for rank 1"):
            load_sft_optimizer_state("base", "cpu", required=True, **options)
        torch.save(state, checkpoint / "optim_000007_rank1.pt")
        self.assertEqual(load_sft_optimizer_state("base", "cpu", required=True, **options), state)


if __name__ == "__main__":
    unittest.main()
