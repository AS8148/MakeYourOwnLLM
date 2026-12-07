import json
import os
import pickle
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


class IntegerTokenizer:
    def get_bos_token_id(self):
        return 0

    def encode(self, texts, *, prepend, num_threads):
        return [[prepend, *map(int, text.split())] for text in texts]


def snapshot(batch):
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
        write_parquet_docs([" ".join(map(str, doc)) for doc in docs], str(path), row_group_size=group_size)
        paths.append(path)

    def write_tokenizer(self, *, swap=False):
        ranks = {bytes([token]): token for token in range(256)}
        if swap:
            ranks[b"x"], ranks[b"y"] = ranks[b"y"], ranks[b"x"]
        encoding = tiktoken.Encoding(name="ordered-pt-test", pat_str=r"(?s).", mergeable_ranks=ranks,
                                     special_tokens={"<|bos|>": 256})
        path = self.directory / "tokenizer.pkl"
        path.write_bytes(pickle.dumps(encoding))
        return path

    @contextmanager
    def loader(self, mixture=(("a", 1.0),), *, B=1, T=1, rank=0, world=1, seed=None, state=None):
        with patch.dict(os.environ, {"RANK": str(rank), "LOCAL_RANK": str(rank), "WORLD_SIZE": str(world)}), closing(
            tokenizing_distributed_data_loader_with_state_lossless(
                IntegerTokenizer(), B, T, mixture, device="cpu", tokenizer_batch_size=2,
                source_paths=self.sources, data_seed=seed, resume_state_dict=state,
            )
        ) as batches:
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
                    self.assertEqual(inputs[row_idx], stream[start:start + 4])
                    self.assertEqual(targets[row_idx], stream[start + 1:start + 5])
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
                    first_epoch_tokens.extend(token for row in targets.tolist() for token in row if token)
            self.fail("source exhausted its fixture without advancing to the next epoch")

        tiny_order = first_epoch("a", 0, 1, 47)
        self.assertCountEqual(tiny_order, [1, 2, 3, 4])
        self.assertNotEqual(tiny_order, first_epoch("a", 0, 1, 2))
        group_order = first_epoch("b", 0, 1, 47)
        self.assertCountEqual(group_order, range(10, 26))
        self.assertNotEqual(group_order, first_epoch("b", 0, 1, 2))
        for rank in range(4):
            self.assertEqual(first_epoch("a", rank, 4, 47), [tiny_order[rank]])
            self.assertEqual(first_epoch("b", rank, 4, 47), group_order[2 * rank:2 * rank + 2]
                             + group_order[2 * (rank + 4):2 * (rank + 4) + 2])

    def test_large_file_group_sharding_advances_rank_phase_and_resumes(self):
        self.write("a", [[1], [2], [3]], group_size=1)
        self.write("a", [[4], [5], [6]], group_size=1)
        with self.loader(seed=47) as unsharded:
            order = [y.item() for _, y, _ in islice(unsharded, 11) if y.item()]
        self.assertCountEqual(order, range(1, 7))
        for rank in range(2):
            with self.subTest(rank=rank), self.loader(rank=rank, world=2, seed=47) as batches:
                rank_batches = [snapshot(batch) for batch in islice(batches, 12)]
                first_epoch = [y[0][0] for _, y, state in rank_batches if not state["wraps"]["a"] and y[0][0]]
                self.assertEqual(first_epoch, order[rank::2])
                # Resume once before the file boundary and once in the second file.
                for idx in (0, 4 if rank == 0 else 2):
                    state = json.loads(json.dumps(rank_batches[idx][2]))
                    with self.loader(rank=rank, world=2, seed=47, state=state) as resumed:
                        self.assertEqual([snapshot(batch) for batch in islice(resumed, 7)], rank_batches[idx + 1:idx + 8])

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
        # Both layouts have the same two groups, file roster and content digest;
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

    def test_data_seed_shuffles_legacy_bestfit_without_turning_off_cropping(self):
        for start in range(1, 16, 3):
            self.write("a", [[i, 99] for i in range(start, start + 3)], group_size=1)

        def load(seed=None, state=None):
            return tokenizing_distributed_data_loader_with_state_bos_bestfit(
                IntegerTokenizer(), 1, 1, "train", (("a", 1.0),), device="cpu", buffer_size=1,
                tokenizer_batch_size=1, source_paths=self.sources, data_seed=seed, resume_state_dict=state,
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
        with self.loader(rank=1, world=2) as batches, self.assertRaisesRegex(ValueError, "no documents on rank 1/2"):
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
            self.write(name, [list(range(i, i + (i % 5) + 1)) for i in range(start, start + 90, 10)], group_size=3)
            self.write(name, [[start + 100]], group_size=1)
        B, T, world, step = 2, 5, 2, 2
        for accumulation in (1, 3):
            with self.subTest(accumulation=accumulation):
                states, expected = [], []
                trained_targets = dict.fromkeys(dict(mixture), 0)
                for rank in range(world):
                    with self.loader(mixture, B=B, T=T, seed=-31, rank=rank, world=world) as batches:
                        pending = next(batches)
                        for _ in range(step):
                            for _ in range(accumulation):
                                # Model base_train: charge the consumed batch,
                                # then prefetch before saving at the optimizer boundary.
                                for row in pending[1].tolist():
                                    (name,) = {"a" if token < 120 else "b" for token in row if token}
                                    trained_targets[name] += len(row)
                                consumed_state = pending[2]
                                pending = next(batches)
                        states.append(consumed_state)
                        expected.append([snapshot(pending)] + [snapshot(batch) for batch in islice(batches, 12)])
                metadata = json.loads(json.dumps({
                    "dataloader_state_dict": {"by_rank": states},
                    "lossless_packing": summarize_lossless_packing(states),
                }))
                self.assertEqual(metadata["lossless_packing"]["target_tokens"], trained_targets)
                self.assertEqual(sum(trained_targets.values()), step * accumulation * B * T * world)
                for rank, state in enumerate(metadata["dataloader_state_dict"]["by_rank"]):
                    with self.loader(mixture, B=B, T=T, seed=-31, rank=rank, world=world, state=state) as resumed:
                        continuation = [snapshot(batch) for batch in islice(resumed, 13)]
                    self.assertEqual(continuation, expected[rank])
                    self.assertNotEqual([batch[1] for batch in continuation], [batch[1] for batch in expected[1 - rank]])


if __name__ == "__main__":
    unittest.main()
