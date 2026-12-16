"""Tests of the pretraining loaders: lossless packing, seeded order, final mixture, exact resume.

Documents are hand-written lists of integers; a tiny tokenizer maps each to its tokens. The last
test runs scripts/base_train.py end to end on CPU and checks that a resumed run is identical.
"""

import json
import os
import pickle
import subprocess
import sys
import tempfile
import unittest
from contextlib import closing, contextmanager
from itertools import cycle, islice
from pathlib import Path
from unittest.mock import patch

import tiktoken

from nanochat.dataloader import (
    ordered_data_identity,
    summarize_lossless_packing,
    tokenizing_distributed_data_loader_with_state_bos_bestfit,
    tokenizing_distributed_data_loader_with_state_lossless,
)
from nanochat.datapipe import content_sha256
from nanochat.dataset import write_parquet_docs
from nanochat.tokenizer import RustBPETokenizer


REPO_ROOT = Path(__file__).resolve().parents[1]


class IntegerTokenizer:
    """Tokenizer of documents written as space-separated integers; BOS is 0."""

    def get_bos_token_id(self):
        return 0

    def encode(self, texts, *, prepend, num_threads):
        return [[prepend, *map(int, text.split())] for text in texts]


def snapshot(batch):
    """Return a batch as plain lists, comparable with ==."""
    inputs, targets, state = batch
    return inputs.tolist(), targets.tolist(), state


class LosslessPackingTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.sources = {}

    def write(self, name, docs, *, group_size=1024):
        paths = self.sources.setdefault(name, [])
        path = self.directory / f"{name}-{len(paths)}.parquet"
        write_parquet_docs(
            [" ".join(map(str, doc)) for doc in docs], str(path), row_group_size=group_size
        )
        paths.append(path)

    def write_tokenizer(self, *, swap=False):
        ranks = {bytes([token]): token for token in range(256)}
        if swap:
            ranks[b"x"], ranks[b"y"] = ranks[b"y"], ranks[b"x"]
        encoding = tiktoken.Encoding(
            name="ordered-pt-test",
            pat_str=r"(?s).",
            mergeable_ranks=ranks,
            special_tokens={"<|bos|>": 256},
        )
        path = self.directory / "tokenizer.pkl"
        path.write_bytes(pickle.dumps(encoding))
        return path

    @contextmanager
    def loader(self, mixture=(("a", 1.0),), *, B=1, T=1, rank=0, world=1, seed=None, state=None):
        with (
            patch.dict(
                os.environ, {"RANK": str(rank), "LOCAL_RANK": str(rank), "WORLD_SIZE": str(world)}
            ),
            closing(
                tokenizing_distributed_data_loader_with_state_lossless(
                    IntegerTokenizer(),
                    B,
                    T,
                    mixture,
                    device="cpu",
                    tokenizer_batch_size=2,
                    source_paths=self.sources,
                    data_seed=seed,
                    resume_state_dict=state,
                )
            ) as batches,
        ):
            yield batches

    def test_long_document_and_bos_boundaries_preserve_every_target_pair(self):
        docs = [list(range(1, 17)), [30, 31], [45, 46, 47]]
        self.write("a", docs)
        corpus = [token for doc in docs for token in [0, *doc]]
        stream = list(islice(cycle(corpus), 25))
        with self.loader(B=2, T=4) as batches:
            for batch_idx in range(3):
                inputs, targets, state = snapshot(next(batches))
                for row_idx in range(2):
                    start = 4 * (2 * batch_idx + row_idx)
                    self.assertEqual(inputs[row_idx], stream[start : start + 4])
                    self.assertEqual(targets[row_idx], stream[start + 1 : start + 5])
                self.assertEqual(state["target_tokens"], {"a": 8 * (batch_idx + 1)})
                self.assertEqual(state["wraps"], {"a": int(batch_idx == 2)})

    def test_rank_shared_group_shuffle_and_row_sharding_across_tiny_files(self):
        for number in range(1, 5):
            self.write("a", [[number]])
        self.write("b", [[number] for number in range(10, 26)], group_size=2)

        def first_epoch(name, rank, world, seed):
            first_epoch_tokens = []
            with self.loader(((name, 1.0),), rank=rank, world=world, seed=seed) as batches:
                # Bound the walk so a failure to advance epochs cannot hang this test.
                for _, targets, state in islice(batches, 60):
                    if state["wraps"][name]:
                        return first_epoch_tokens
                    first_epoch_tokens.extend(
                        token for row in targets.tolist() for token in row if token
                    )
            self.fail("source exhausted its fixture without advancing to the next epoch")

        tiny_order = first_epoch("a", 0, 1, 47)
        self.assertCountEqual(tiny_order, [1, 2, 3, 4])
        self.assertNotEqual(tiny_order, first_epoch("a", 0, 1, 2))
        group_order = first_epoch("b", 0, 1, 47)
        self.assertCountEqual(group_order, range(10, 26))
        self.assertNotEqual(group_order, first_epoch("b", 0, 1, 2))
        for rank in range(4):
            self.assertEqual(first_epoch("a", rank, 4, 47), [tiny_order[rank]])
            self.assertEqual(
                first_epoch("b", rank, 4, 47),
                group_order[2 * rank : 2 * rank + 2]
                + group_order[2 * (rank + 4) : 2 * (rank + 4) + 2],
            )

    def test_large_file_group_sharding_advances_rank_phase_and_resumes(self):
        self.write("a", [[1], [2], [3]], group_size=1)
        self.write("a", [[4], [5], [6]], group_size=1)
        with self.loader(seed=47) as unsharded:
            order = [y.item() for _, y, _ in islice(unsharded, 11) if y.item()]
        self.assertCountEqual(order, range(1, 7))
        for rank in range(2):
            with self.subTest(rank=rank), self.loader(rank=rank, world=2, seed=47) as batches:
                rank_batches = [snapshot(batch) for batch in islice(batches, 12)]
                first_epoch = [
                    y[0][0] for _, y, state in rank_batches if not state["wraps"]["a"] and y[0][0]
                ]
                self.assertEqual(first_epoch, order[rank::2])
                # Resume once before the file boundary and once in the second file.
                for idx in (0, 4 if rank == 0 else 2):
                    state = json.loads(json.dumps(rank_batches[idx][2]))
                    with self.loader(rank=rank, world=2, seed=47, state=state) as resumed:
                        self.assertEqual(
                            [snapshot(batch) for batch in islice(resumed, 7)],
                            rank_batches[idx + 1 : idx + 8],
                        )

    def test_resume_rejects_regrouped_documents_and_reordered_shards(self):
        path = self.write_tokenizer()
        self.write("a", [[i] for i in range(6)], group_size=3)
        self.write("a", [[6], [7]], group_size=1)
        identity = json.loads(json.dumps({"identity": ordered_data_identity(self.sources, path)}))
        ordered_data_identity(self.sources, path, resume_state_dict=identity)
        with self.assertRaisesRegex(ValueError, "exact training Parquet layout"):
            ordered_data_identity({"a": self.sources["a"][::-1]}, path, resume_state_dict=identity)

        shard = self.sources["a"][0]
        original_content = content_sha256(str(shard))
        write_parquet_docs([str(i) for i in range(6)], str(shard), row_group_size=4)
        # Both layouts have the same two groups, file list and content digest;
        # only the row boundary between groups moved.
        self.assertEqual(content_sha256(str(shard)), original_content)
        with self.assertRaisesRegex(ValueError, "exact training Parquet layout"):
            ordered_data_identity(self.sources, path, resume_state_dict=identity)

    def test_resume_rejects_same_vocab_tokenizer_replacement(self):
        path = self.write_tokenizer()
        self.write("a", [[1], [2]])
        original = RustBPETokenizer.from_directory(self.directory)
        identity = {"identity": ordered_data_identity(self.sources, path)}
        self.write_tokenizer(swap=True)
        replaced = RustBPETokenizer.from_directory(self.directory)
        self.assertEqual(replaced.get_vocab_size(), original.get_vocab_size())
        self.assertNotEqual(replaced.encode("xy"), original.encode("xy"))
        with self.assertRaisesRegex(ValueError, "tokenizer.pkl bytes"):
            ordered_data_identity(self.sources, path, resume_state_dict=identity)

    def test_data_seed_shuffles_starter_bestfit_without_turning_off_cropping(self):
        for start in range(1, 16, 3):
            self.write("a", [[i, 99] for i in range(start, start + 3)], group_size=1)

        def load(seed=None, state=None):
            return tokenizing_distributed_data_loader_with_state_bos_bestfit(
                IntegerTokenizer(),
                1,
                1,
                "train",
                (("a", 1.0),),
                device="cpu",
                buffer_size=1,
                tokenizer_batch_size=1,
                source_paths=self.sources,
                data_seed=seed,
                resume_state_dict=state,
            )

        with patch.dict(os.environ, {"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "1"}):
            with closing(load()) as baseline, closing(load(seed=47)) as shuffled:
                original = [y.item() for _, y, _ in islice(baseline, 15)]
                prefix = [snapshot(batch) for batch in islice(shuffled, 5)]
                expected = [snapshot(batch) for batch in islice(shuffled, 10)]
            with closing(load(seed=47, state=prefix[-1][2])) as resumed:
                self.assertEqual([snapshot(batch) for batch in islice(resumed, 10)], expected)
        order = [y[0][0] for _, y, _ in prefix + expected]
        self.assertEqual(original, list(range(1, 16)))
        self.assertCountEqual(order, original)
        self.assertNotEqual(order, original)

    def test_empty_rank_shard_fails_instead_of_repeating_a_peers_row(self):
        self.write("a", [[1]])
        with (
            self.loader(rank=1, world=2) as batches,
            self.assertRaisesRegex(ValueError, "no documents on rank 1/2"),
        ):
            next(batches)

    def test_unequal_weights_follow_delivered_rows_even_for_a_tiny_source(self):
        mixture = (("a", 0.62), ("b", 0.27), ("c", 0.11))
        for name, token, length in [("a", 1, 23), ("b", 2, 2), ("c", 3, 53)]:
            self.write(name, [[token] * length])
        delivered = dict.fromkeys(dict(mixture), 0)
        total = 0
        with self.loader(mixture, B=3, T=5) as batches:
            for _, targets, state in islice(batches, 24):
                for row in targets.tolist():
                    (token,) = set(row) - {0}
                    delivered["abc"[token - 1]] += len(row)
                    total += len(row)
                    for name, weight in mixture:
                        self.assertLess(abs(delivered[name] - weight * total), 10)
                self.assertEqual(state["target_tokens"], delivered)
        self.assertGreater(state["wraps"]["b"], state["wraps"]["a"])
        self.assertEqual(state["wraps"]["c"], 0)

    def test_serialized_batch_cursor_resumes_deep_inside_a_document(self):
        self.write("a", [list(range(1, 5001)), [51, 52, 53]])
        with self.loader(B=2, T=7) as batches:
            for _, _, state in islice(batches, 30):
                pass
            encoded = json.dumps(state)
            expected = [snapshot(batch) for batch in islice(batches, 4)]
        # A compact cursor cannot contain the 4,000+ unconsumed tokens.
        self.assertLess(len(encoded), 1024)
        with self.loader(B=2, T=7, state=json.loads(encoded)) as resumed:
            self.assertEqual([snapshot(batch) for batch in islice(resumed, 4)], expected)

    def test_trainer_boundary_regenerates_prefetch_on_each_rank(self):
        mixture = (("a", 0.71), ("b", 0.29))
        for name, start in [("a", 1), ("b", 120)]:
            self.write(
                name,
                [list(range(i, i + (i % 5) + 1)) for i in range(start, start + 90, 10)],
                group_size=3,
            )
            self.write(name, [[start + 100]], group_size=1)
        B, T, world, step = 2, 5, 2, 2
        for accumulation in (1, 3):
            with self.subTest(accumulation=accumulation):
                states, expected = [], []
                trained_targets = dict.fromkeys(dict(mixture), 0)
                for rank in range(world):
                    with self.loader(
                        mixture, B=B, T=T, seed=-31, rank=rank, world=world
                    ) as batches:
                        pending = next(batches)
                        for _ in range(step):
                            for _ in range(accumulation):
                                # Model base_train: charge the consumed batch,
                                # then prefetch before saving at the optimizer boundary.
                                for row in pending[1].tolist():
                                    (name,) = {
                                        "a" if token < 120 else "b" for token in row if token
                                    }
                                    trained_targets[name] += len(row)
                                consumed_state = pending[2]
                                pending = next(batches)
                        states.append(consumed_state)
                        expected.append(
                            [snapshot(pending)] + [snapshot(batch) for batch in islice(batches, 12)]
                        )
                metadata = json.loads(
                    json.dumps(
                        {
                            "dataloader_state_dict": {"by_rank": states},
                            "lossless_packing": summarize_lossless_packing(states),
                        }
                    )
                )
                self.assertEqual(metadata["lossless_packing"]["target_tokens"], trained_targets)
                self.assertEqual(sum(trained_targets.values()), step * accumulation * B * T * world)
                for rank, state in enumerate(metadata["dataloader_state_dict"]["by_rank"]):
                    with self.loader(
                        mixture, B=B, T=T, seed=-31, rank=rank, world=world, state=state
                    ) as resumed:
                        continuation = [snapshot(batch) for batch in islice(resumed, 13)]
                    self.assertEqual(continuation, expected[rank])
                    self.assertNotEqual(
                        [batch[1] for batch in continuation],
                        [batch[1] for batch in expected[1 - rank]],
                    )

    def test_annealing_validation_and_val_ignore(self):
        self.write("a", [[1, 2, 3, 4]])
        self.write("b", [[10, 11, 12, 13]])
        with self.assertRaisesRegex(ValueError, "provided together"):
            next(
                tokenizing_distributed_data_loader_with_state_lossless(
                    IntegerTokenizer(),
                    1,
                    2,
                    (("a", 1.0),),
                    device="cpu",
                    source_paths=self.sources,
                    final_mixture=(("b", 1.0),),
                )
            )
        with self.assertRaisesRegex(ValueError, "provided together"):
            next(
                tokenizing_distributed_data_loader_with_state_lossless(
                    IntegerTokenizer(),
                    1,
                    2,
                    (("a", 1.0),),
                    device="cpu",
                    source_paths=self.sources,
                    final_mixture_start_batch=2,
                )
            )
        with self.assertRaisesRegex(ValueError, "nonnegative integer"):
            next(
                tokenizing_distributed_data_loader_with_state_lossless(
                    IntegerTokenizer(),
                    1,
                    2,
                    (("a", 1.0),),
                    device="cpu",
                    source_paths=self.sources,
                    final_mixture=(("b", 1.0),),
                    final_mixture_start_batch=-1,
                )
            )
        with self.assertRaisesRegex(ValueError, "nonnegative integer"):
            next(
                tokenizing_distributed_data_loader_with_state_lossless(
                    IntegerTokenizer(),
                    1,
                    2,
                    (("a", 1.0),),
                    device="cpu",
                    source_paths=self.sources,
                    final_mixture=(("b", 1.0),),
                    final_mixture_start_batch=True,
                )
            )
        with self.assertRaisesRegex(ValueError, "nonnegative integer"):
            next(
                tokenizing_distributed_data_loader_with_state_bos_bestfit(
                    IntegerTokenizer(),
                    1,
                    2,
                    "train",
                    (("a", 1.0),),
                    device="cpu",
                    buffer_size=1,
                    source_paths=self.sources,
                    final_mixture=(("b", 1.0),),
                    final_mixture_start_batch=1.5,
                )
            )
        with self.assertRaisesRegex(ValueError, "provided together"):
            next(
                tokenizing_distributed_data_loader_with_state_bos_bestfit(
                    IntegerTokenizer(),
                    1,
                    2,
                    "train",
                    (("a", 1.0),),
                    device="cpu",
                    buffer_size=1,
                    source_paths=self.sources,
                    final_mixture=(("b", 1.0),),
                )
            )
        # split="val" must ignore both final_mixture and final_mixture_start_batch
        with (
            patch.dict(os.environ, {"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "1"}),
            closing(
                tokenizing_distributed_data_loader_with_state_bos_bestfit(
                    IntegerTokenizer(),
                    1,
                    2,
                    "val",
                    (("a", 1.0),),
                    device="cpu",
                    buffer_size=1,
                    source_paths=self.sources,
                    final_mixture=(("b", 1.0),),
                    final_mixture_start_batch=0,
                )
            ) as val_batches,
        ):
            _, targets, state = snapshot(next(val_batches))
        self.assertEqual(set(state["tokens"]), {"a"})
        self.assertNotIn("final_mixture_start_tokens", state)
        self.assertTrue(all(tok in (0, 1, 2, 3, 4) for tok in targets[0]))

    def test_lossless_annealing_before_at_after_switch_and_phase2_only_source(self):
        self.write("a", [[1] * 25])
        self.write("b", [[2] * 25])
        self.write("c", [[3] * 25])
        phase1 = (("a", 0.75), ("b", 0.25))
        phase2 = (("b", 0.50), ("c", 0.50))
        switch_batch = 4
        B, T = 2, 4
        with (
            patch.dict(os.environ, {"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "1"}),
            closing(
                tokenizing_distributed_data_loader_with_state_lossless(
                    IntegerTokenizer(),
                    B,
                    T,
                    phase1,
                    device="cpu",
                    tokenizer_batch_size=2,
                    source_paths=self.sources,
                    final_mixture=phase2,
                    final_mixture_start_batch=switch_batch,
                )
            ) as batches,
        ):
            snaps = [snapshot(batch) for batch in islice(batches, 12)]

        # Before switch: batches 0..3 -> c is untouched, phase2 snapshot is None
        for idx in range(switch_batch):
            _, _, state = snaps[idx]
            self.assertEqual(state["next_batch_index"], idx + 1)
            self.assertIsNone(state["final_mixture_start_target_tokens"])
            self.assertEqual(state["target_tokens"]["c"], 0)
            self.assertIsNone(state["sources"]["c"]["cursor"])
        phase1_end_tokens = snaps[switch_batch - 1][2]["target_tokens"]
        self.assertEqual(phase1_end_tokens["a"], 24)
        self.assertEqual(phase1_end_tokens["b"], 8)
        self.assertEqual(phase1_end_tokens["c"], 0)

        # At and after switch: batches 4..11 -> snapshot frozen at phase1_end_tokens, a stops,
        # b/c split 50/50
        for idx in range(switch_batch, len(snaps)):
            _, _, state = snaps[idx]
            self.assertEqual(state["next_batch_index"], idx + 1)
            self.assertEqual(state["final_mixture_start_target_tokens"], phase1_end_tokens)
            self.assertEqual(state["target_tokens"]["a"], phase1_end_tokens["a"])
        final_tokens = snaps[-1][2]["target_tokens"]
        p2_b = final_tokens["b"] - phase1_end_tokens["b"]
        p2_c = final_tokens["c"] - phase1_end_tokens["c"]
        self.assertEqual(p2_b + p2_c, (len(snaps) - switch_batch) * B * T)
        self.assertEqual(p2_b, p2_c)

    def test_lossless_annealing_exact_resume_across_switch_multirank(self):
        for name, base in [("a", 1), ("b", 50), ("c", 100)]:
            self.write(
                name, [list(range(base + i, base + i + 6)) for i in range(0, 30, 5)], group_size=2
            )
        phase1 = (("a", 0.70), ("b", 0.30))
        phase2 = (("a", 0.20), ("b", 0.30), ("c", 0.50))
        switch_batch = 5
        B, T, world = 2, 4, 2
        for rank in range(world):
            with patch.dict(
                os.environ, {"RANK": str(rank), "LOCAL_RANK": str(rank), "WORLD_SIZE": str(world)}
            ):
                with closing(
                    tokenizing_distributed_data_loader_with_state_lossless(
                        IntegerTokenizer(),
                        B,
                        T,
                        phase1,
                        device="cpu",
                        tokenizer_batch_size=2,
                        source_paths=self.sources,
                        data_seed=47,
                        final_mixture=phase2,
                        final_mixture_start_batch=switch_batch,
                    )
                ) as batches:
                    full = [snapshot(batch) for batch in islice(batches, 12)]
                # Resume before switch (idx=2), right at switch boundary (idx=4 -> next=5),
                # immediately after switch (idx=5), and deep inside phase 2 (idx=7).
                for idx in (2, switch_batch - 1, switch_batch, 7):
                    with self.subTest(rank=rank, resume_after_batch=idx):
                        saved_state = json.loads(json.dumps(full[idx][2]))
                        with closing(
                            tokenizing_distributed_data_loader_with_state_lossless(
                                IntegerTokenizer(),
                                B,
                                T,
                                phase1,
                                device="cpu",
                                tokenizer_batch_size=2,
                                source_paths=self.sources,
                                data_seed=47,
                                resume_state_dict=saved_state,
                                final_mixture=phase2,
                                final_mixture_start_batch=switch_batch,
                            )
                        ) as resumed:
                            got = [
                                snapshot(batch) for batch in islice(resumed, len(full) - idx - 1)
                            ]
                        self.assertEqual(got, full[idx + 1 :])

    def test_ordered_identity_covers_phase2_only_source(self):
        tok_path = self.write_tokenizer()
        self.write("a", [[1, 2, 3]], group_size=1)
        self.write("c", [[4, 5], [6, 7]], group_size=1)
        all_paths = {"a": self.sources["a"], "c": self.sources["c"]}
        identity = {"identity": ordered_data_identity(all_paths, tok_path)}
        # Reordering all_sources must be rejected on ordered resume
        with self.assertRaisesRegex(ValueError, "exact training Parquet layout"):
            ordered_data_identity(
                {"c": self.sources["c"], "a": self.sources["a"]},
                tok_path,
                resume_state_dict=identity,
            )

    def test_bos_bestfit_annealing_seeded_and_unseeded_resume(self):
        self.write("a", [[1, 1, 1] for _ in range(12)], group_size=1)
        self.write("b", [[2, 2, 2] for _ in range(12)], group_size=1)
        self.write("c", [[3, 3, 3] for _ in range(12)], group_size=1)
        phase1 = (("a", 0.5), ("b", 0.5))
        phase2 = (("c", 1.0),)
        switch_batch = 3

        def make_loader(seed=None, state=None):
            return tokenizing_distributed_data_loader_with_state_bos_bestfit(
                IntegerTokenizer(),
                1,
                2,
                "train",
                phase1,
                device="cpu",
                buffer_size=1,
                tokenizer_batch_size=1,
                source_paths=self.sources,
                data_seed=seed,
                resume_state_dict=state,
                final_mixture=phase2,
                final_mixture_start_batch=switch_batch,
            )

        with patch.dict(os.environ, {"RANK": "0", "LOCAL_RANK": "0", "WORLD_SIZE": "1"}):
            # Seeded: resumes from next_batch_index (completed state)
            with closing(make_loader(seed=47)) as seeded:
                prefix = [snapshot(batch) for batch in islice(seeded, 5)]
                expected = [snapshot(batch) for batch in islice(seeded, 4)]
            self.assertEqual(prefix[switch_batch - 1][2]["batch_index"], switch_batch - 1)
            self.assertEqual(prefix[switch_batch - 1][2]["next_batch_index"], switch_batch)
            self.assertIsNone(prefix[switch_batch - 1][2]["final_mixture_start_tokens"])
            self.assertEqual(prefix[switch_batch - 1][2]["tokens"]["c"], 0)
            self.assertIsNotNone(prefix[switch_batch][2]["final_mixture_start_tokens"])
            self.assertGreater(prefix[-1][2]["tokens"]["c"], 0)
            with closing(
                make_loader(seed=47, state=json.loads(json.dumps(prefix[-1][2])))
            ) as resumed_seeded:
                got_seeded = [snapshot(batch) for batch in islice(resumed_seeded, 4)]
            self.assertEqual(got_seeded, expected)

            # Unseeded: resumes from batch_index (prefetched state)
            with closing(make_loader(seed=None)) as unseeded:
                unseeded_snaps = [snapshot(batch) for batch in islice(unseeded, 5)]
            prefetched_state = json.loads(json.dumps(unseeded_snaps[switch_batch][2]))
            self.assertEqual(prefetched_state["batch_index"], switch_batch)
            self.assertEqual(prefetched_state["next_batch_index"], switch_batch + 1)
            with closing(make_loader(seed=None, state=prefetched_state)) as resumed_unseeded:
                first_resumed = snapshot(next(resumed_unseeded))
            self.assertEqual(first_resumed[2]["batch_index"], switch_batch)
            self.assertEqual(first_resumed[2]["next_batch_index"], switch_batch + 1)
            self.assertEqual(
                first_resumed[2]["final_mixture_start_tokens"],
                prefetched_state["final_mixture_start_tokens"],
            )

    def test_base_train_annealing_end_to_end_resume_and_rejections(self):
        from hashlib import sha256

        import torch

        from nanochat.tokenizer import RustBPETokenizer

        def run_bt(argv: list[str], env: dict[str, str]) -> tuple[int, str]:
            res = subprocess.run(
                [sys.executable, "-m", "scripts.base_train", *argv],
                cwd=REPO_ROOT,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            return res.returncode, res.stderr

        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            docs_a = [f"Alpha doc {i}: red blue green yellow " * 4 for i in range(40)]
            docs_b = [f"Beta doc {i}: one two three four five " * 4 for i in range(40)]
            docs_c = [f"Gamma doc {i}: python math code test " * 4 for i in range(40)]
            tok = RustBPETokenizer.train_from_iterator(
                iter(docs_a + docs_b + docs_c), vocab_size=288
            )
            tok.save(base / "tokenizer")
            specials = {tok.encode_special(s) for s in tok.get_special_tokens()}
            sizes = [
                0 if i in specials else len(tok.decode_single_token_bytes(i))
                for i in range(tok.get_vocab_size())
            ]
            torch.save(
                torch.tensor(sizes, dtype=torch.int32), base / "tokenizer" / "token_bytes.pt"
            )
            for name, docs in [("src_a", docs_a), ("src_b", docs_b), ("src_c", docs_c)]:
                root = base / "data" / name
                tp = root / "train" / "00000.parquet"
                vp = root / "val" / "00000.parquet"
                write_parquet_docs(docs, str(tp), row_group_size=10)
                write_parquet_docs(docs[:4], str(vp), row_group_size=4)
                fp = sha256(
                    (
                        sha256(tp.read_bytes()).hexdigest() + sha256(vp.read_bytes()).hexdigest()
                    ).encode()
                ).hexdigest()
                (root / "manifest.json").write_text(
                    json.dumps({"fingerprint": fp}), encoding="utf-8"
                )

            env = {
                **os.environ,
                "NANOCHAT_BASE_DIR": str(base),
                "CUDA_VISIBLE_DEVICES": "",
                "NANOCHAT_DTYPE": "float32",
                "TORCH_COMPILE_DISABLE": "1",
                "OMP_NUM_THREADS": "1",
                "WANDB_MODE": "disabled",
            }
            common = [
                "--device-type",
                "cpu",
                "--depth",
                "2",
                "--aspect-ratio",
                "16",
                "--head-dim",
                "16",
                "--max-seq-len",
                "16",
                "--device-batch-size",
                "1",
                "--batch-size",
                "2",
                "--warmup-steps",
                "1",
                "--eval-every",
                "-1",
                "--sample-every",
                "-1",
                "--seed",
                "42",
                "--lossless-packing",
                "--data-seed",
                "42",
                "--mixture",
                "src_a:0.75,src_b:0.25",
                "--final-mixture",
                "src_b:0.5,src_c:0.5",
                "--final-mixture-start",
                "0.5",
            ]
            # 1. Uninterrupted 4 steps vs save at step 2 + resume to step 4
            rc1, err1 = run_bt(common + ["--num-iterations", "4", "--model-tag", "full4"], env)
            self.assertEqual(rc1, 0, msg=err1)
            rc2, err2 = run_bt(
                common + ["--num-iterations", "4", "--save-every", "2", "--model-tag", "split4"],
                env,
            )
            self.assertEqual(rc2, 0, msg=err2)
            for p in (base / "base_checkpoints" / "split4").glob("*000004*"):
                p.unlink()
            rc3, err3 = run_bt(
                common
                + ["--num-iterations", "4", "--resume-from-step", "2", "--model-tag", "split4"],
                env,
            )
            self.assertEqual(rc3, 0, msg=err3)

            meta2 = json.loads(
                (base / "base_checkpoints" / "split4" / "meta_000002.json").read_text(
                    encoding="utf-8"
                )
            )
            meta4_full = json.loads(
                (base / "base_checkpoints" / "full4" / "meta_000004.json").read_text(
                    encoding="utf-8"
                )
            )
            meta4_split = json.loads(
                (base / "base_checkpoints" / "split4" / "meta_000004.json").read_text(
                    encoding="utf-8"
                )
            )
            self.assertEqual(meta2["lossless_packing"]["target_tokens"]["src_c"], 0)
            self.assertGreater(meta4_full["lossless_packing"]["target_tokens"]["src_c"], 0)
            self.assertEqual(meta4_full["lossless_packing"], meta4_split["lossless_packing"])
            self.assertEqual(meta4_full["final_mixture"], {"src_b": 0.5, "src_c": 0.5})
            self.assertEqual(meta4_full["final_mixture_step"], 2)
            self.assertEqual(
                meta4_full["compute_ledger"]["stages"][-1]["final_mixture"],
                {"src_b": 0.5, "src_c": 0.5},
            )
            self.assertEqual(meta4_full["compute_ledger"]["stages"][-1]["final_mixture_step"], 2)
            self.assertEqual(
                set(meta4_full["compute_ledger"]["stages"][-1]["data"]["pretrain"]),
                {"src_a", "src_b", "src_c"},
            )

            w_full = torch.load(
                base / "base_checkpoints" / "full4" / "model_000004.pt", map_location="cpu"
            )
            w_split = torch.load(
                base / "base_checkpoints" / "split4" / "model_000004.pt", map_location="cpu"
            )
            for k in w_full:
                self.assertTrue(torch.equal(w_full[k], w_split[k]), f"weight mismatch in {k}")

            # 2. Resume rejections: reordered final_mixture, wrong start step, omitted final_mixture
            bad_order = [a if a != "src_b:0.5,src_c:0.5" else "src_c:0.5,src_b:0.5" for a in common]
            self.assertNotEqual(
                run_bt(
                    bad_order
                    + ["--num-iterations", "4", "--resume-from-step", "2", "--model-tag", "split4"],
                    env,
                )[0],
                0,
            )
            bad_start = [a if a != "0.5" else "0.25" for a in common]
            self.assertNotEqual(
                run_bt(
                    bad_start
                    + ["--num-iterations", "4", "--resume-from-step", "2", "--model-tag", "split4"],
                    env,
                )[0],
                0,
            )
            no_final = [
                a
                for a in common
                if a
                not in ("--final-mixture", "src_b:0.5,src_c:0.5", "--final-mixture-start", "0.5")
            ]
            self.assertNotEqual(
                run_bt(
                    no_final
                    + ["--num-iterations", "4", "--resume-from-step", "2", "--model-tag", "split4"],
                    env,
                )[0],
                0,
            )


if __name__ == "__main__":
    unittest.main()
