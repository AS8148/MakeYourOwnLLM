"""Tests of the SFT mixture (order, seeds, exact row counts) and of the exact-step SFT stream.

The SFT sources are small jsonl files written in a temporary directory.
"""

import json
import os
import random
import unittest
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import tiktoken
import torch

from nanochat.tokenizer import SPECIAL_TOKENS, RustBPETokenizer
from scripts.data_v1_sft import ExactSFTStream, load_sft_optimizer_state, require_exact_endpoint
from tasks.registry import build_sft_mixture, mixture_sources


def _tokenizer():
    """Return a byte-level tokenizer with the special tokens of the real one."""
    return RustBPETokenizer(
        tiktoken.Encoding(
            "sft-test-bytes",
            pat_str=r"(?s).+",
            mergeable_ranks={bytes([i]): i for i in range(256)},
            special_tokens={name: i for i, name in enumerate(SPECIAL_TOKENS, 256)},
        ),
        "<|bos|>",
    )


def _messages(task):
    """Return the message texts of every conversation of a task, in order."""
    return [tuple(message["content"] for message in task[i]["messages"]) for i in range(len(task))]


class SFTMixtureAndExactStreamTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        scope = patch.dict(os.environ, {"NANOCHAT_BASE_DIR": str(self.root)})
        scope.start()
        self.addCleanup(scope.stop)
        files = ExitStack()
        self.addCleanup(files.close)
        tracked_open = patch(
            "tasks.customjson.open",
            create=True,
            new=lambda *args, **kwargs: files.enter_context(open(*args, **kwargs)),
        )  # noqa: SIM115
        tracked_open.start()
        self.addCleanup(tracked_open.stop)

    def _source(self, alias, size, answer=None, val_size=0):
        """Write a built SFT source with size training rows and val_size held-out rows."""
        source = self.root / "data" / "sft" / alias
        source.mkdir(parents=True)
        (source / "manifest.json").write_text(json.dumps({"fingerprint": alias}), encoding="utf-8")
        for split, count in (("train", size), ("val", val_size)):
            if count:
                with (source / f"{split}.jsonl").open("w", encoding="utf-8") as output:
                    for i in range(count):
                        row = {
                            "question": str(i),
                            "answer": f"{alias}-{split}" if answer is None else answer,
                        }
                        output.write(json.dumps(row) + "\n")

    def test_default_order_is_the_starter_order_and_seed_only_changes_train(self):
        self._source("a", 9, val_size=3)
        self._source("b", 8, val_size=2)
        spec = "a:2,b:0.5"
        train, val, _ = build_sft_mixture(spec)
        expected = [(str(i), "a-train") for i in range(9)] * 2 + [
            (str(i), "b-train") for i in range(4)
        ]
        random.Random(42).shuffle(expected)
        self.assertEqual(_messages(train), expected)
        self.assertEqual(_messages(build_sft_mixture(spec, data_seed=42)[0]), expected)
        seeded, seeded_val, _ = build_sft_mixture(spec, data_seed=-17)
        self.assertCountEqual(_messages(seeded), expected)
        self.assertNotEqual(_messages(seeded), expected)
        # Another seed gives the same shuffle as the starter's TaskMixture with that seed
        reordered = [(str(i), "a-train") for i in range(9)] * 2 + [
            (str(i), "b-train") for i in range(4)
        ]
        random.Random(-17).shuffle(reordered)
        self.assertEqual(_messages(seeded), reordered)
        self.assertEqual(_messages(seeded), _messages(build_sft_mixture(spec, data_seed=-17)[0]))
        self.assertEqual(_messages(val), _messages(seeded_val))

    def test_exact_counts_select_independent_nested_distinct_subsets(self):
        self._source("a", 31)
        self._source("b", 11)
        self._source("unused", 3)
        spec = "a:@5,b:@7,unused:@0"
        self.assertEqual(mixture_sources(spec), ["a", "b", "unused"])
        small, _, _ = build_sft_mixture(spec, data_seed=20)
        small = _messages(small)
        large = _messages(build_sft_mixture("b:@7,a:@10", data_seed=20)[0])
        changed = _messages(build_sft_mixture(spec, data_seed=21)[0])
        self.assertEqual(Counter(answer for _, answer in small), {"a-train": 5, "b-train": 7})
        self.assertEqual(len(set(small)), 12)
        self.assertLess(set(small), set(large))
        self.assertEqual(
            {r for r in small if r[1] == "b-train"}, {r for r in large if r[1] == "b-train"}
        )
        self.assertNotEqual(set(small), set(changed))
        self.assertEqual(small, _messages(build_sft_mixture(spec, data_seed=20)[0]))

    def test_malformed_exact_counts_and_insufficient_supply_fail_clearly(self):
        self._source("few", 3)
        with self.assertRaisesRegex(
            ValueError, "'few' requests 4 distinct rows, but only 3 are available"
        ):
            build_sft_mixture("few:@4")
        for spec in ("few:@1.5", "few:@-1", "few:@", "few:@1,few:1", "few:1,few:@1"):
            with self.subTest(spec=spec):
                for parse in (mixture_sources, build_sft_mixture):
                    with self.assertRaisesRegex(
                        ValueError, "exact SFT source|Exact-count SFT source"
                    ):
                        parse(spec)

    def test_exact_stream_reads_updates_and_rejects_short_or_unsupervised(self):
        self._source("full", 3, "")
        train, _, _ = build_sft_mixture("full:@3", data_seed=3)
        state = SimpleNamespace(last_step=False, current_epoch=1, approx_progress=0.0)
        stream = ExactSFTStream(
            train,
            _tokenizer(),
            seq_len=5,
            microbatch=1,
            accumulation=1,
            rank=0,
            world_size=1,
            num_iterations=2,
            device="cpu",
            state=state,
        )
        batches0 = stream.read_update(0)
        self.assertEqual(len(batches0), 1)
        self.assertEqual(batches0[0][0].shape, (1, 5))
        self.assertEqual(batches0[0][1].shape, (1, 5))
        stream.close()
        require_exact_endpoint(2, 2)
        with self.assertRaisesRegex(
            ValueError, "exhausted at step 1 before the required endpoint of 2"
        ):
            require_exact_endpoint(1, 2)

        short_stream = ExactSFTStream(
            train,
            _tokenizer(),
            seq_len=5,
            microbatch=1,
            accumulation=4,
            rank=0,
            world_size=1,
            num_iterations=1,
            device="cpu",
            state=SimpleNamespace(last_step=False, current_epoch=1, approx_progress=0.0),
        )
        with self.assertRaisesRegex(ValueError, "exhausted at step 0"):
            short_stream.read_update(0)

    def test_required_warm_start_requires_the_requested_shard(self):
        checkpoint = self.root / "base_checkpoints" / "parent"
        checkpoint.mkdir(parents=True)
        options = {"rank": 1, "model_tag": "parent", "step": 7}
        state = {"state": {}, "param_groups": []}
        torch.save(state, checkpoint / "optim_000007_rank0.pt")
        self.assertIsNone(load_sft_optimizer_state("base", "cpu", required=False, **options))
        with self.assertRaisesRegex(
            FileNotFoundError, "optimizer checkpoint shard is missing for rank 1"
        ):
            load_sft_optimizer_state("base", "cpu", required=True, **options)
        torch.save(state, checkpoint / "optim_000007_rank1.pt")
        self.assertEqual(load_sft_optimizer_state("base", "cpu", required=True, **options), state)


if __name__ == "__main__":
    unittest.main()
