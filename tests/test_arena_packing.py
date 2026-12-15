import json
import unittest
from collections import OrderedDict
from contextlib import closing
from itertools import count
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from nanochat import dataloader, sft_packing
from nanochat._packing import LengthBuckets
from scripts.mini_views import TrainView, sft_train_view


class Tokens:
    def __init__(self):
        self.rendered = []

    def get_bos_token_id(self):
        return 0

    def encode(self, texts, *, prepend, num_threads):
        return [[prepend, *range(marker, marker + length - 1)] for marker, length in texts]

    def render_conversation(self, conversation, max_tokens):
        self.rendered.append(conversation["ids"][1])
        return conversation["ids"][:max_tokens], conversation["mask"][:max_tokens]


def scan_fit(buffer, remaining, length):
    best, best_size = None, 0
    for i, entry in enumerate(buffer):
        size = length(entry)
        if best_size < size <= remaining:
            best, best_size = i, size
    return best


def scan_pt(source_batches, mixture, *, seq_len, microbatch, buffer_size):
    sources = {name: source_batches(name, "train", None, 4) for name, _ in mixture}
    tokens = dict.fromkeys(sources, 0)
    states = {}
    buffer = []
    while True:
        rows = []
        for _ in range(microbatch):
            row = []
            while len(row) < seq_len + 1:
                while len(buffer) < buffer_size:
                    total = sum(tokens.values()) + 1
                    name = max(mixture, key=lambda pair: pair[1] * total - tokens[pair[0]])[0]
                    docs, states[name] = next(sources[name])
                    for marker, length in docs:
                        buffer.append([0, *range(marker, marker + length - 1)])
                        tokens[name] += length
                remaining = seq_len + 1 - len(row)
                idx = scan_fit(buffer, remaining, len)
                if idx is None:
                    idx = min(range(len(buffer)), key=lambda i: len(buffer[i]))
                row.extend(buffer.pop(idx)[:remaining])
            rows.append(row)
        yield [row[:-1] for row in rows], [row[1:] for row in rows], {
            "tokens": tokens.copy(),
            "sources": {name: states.get(name, {"pq_idx": 0, "rg_idx": 0, "epoch": 1}) for name in sources},
        }


def conversation(marker, length, mask=None):
    return {"messages": [], "ids": [0, *range(marker, marker + length - 1)],
            "mask": mask if mask is not None else [0, 0] + [1] * (length - 2)}


def compact_dataset(root, rows, order):
    data = bytearray()
    locations = []
    for ordinal, row in enumerate(rows):
        locations.append((ordinal, len(data)))
        data.extend(json.dumps(row).encode() + b"\n")
    path = Path(root) / "train.jsonl"
    path.write_bytes(data)
    path.chmod(0o444)
    metadata = {"file": {"path": path.name}, "order": order, "sources": {"lane": {"rows": locations}}}
    return sft_train_view(TrainView(path.with_name("view.json"), "", "sft", metadata, {}))


def scan_sft(dataset, tokenizer, *, seq_len, microbatch, rank, world_size, accumulation, num_iterations, buffer_size):
    cursor = consumed = rank
    epoch = 1
    capacity = seq_len + 1
    buffer = []
    for batch in count(1):
        inputs, targets, masks = [], [], []
        for _ in range(microbatch):
            row, mask = [], []
            while len(row) < capacity:
                while len(buffer) < buffer_size:
                    buffer.append(tokenizer.render_conversation(dataset[cursor], max_tokens=capacity))
                    cursor += world_size
                    if cursor >= len(dataset):
                        cursor %= len(dataset)
                        epoch += 1
                remaining = capacity - len(row)
                idx = scan_fit(buffer, remaining, lambda pair: len(pair[0]))
                if idx is None:
                    row.extend([0] * remaining)
                    mask.extend([0] * remaining)
                    break
                ids, flags = buffer.pop(idx)
                row.extend(ids)
                mask.extend(flags)
                consumed += world_size
            inputs.append(row[:-1])
            targets.append([token if flag else -1 for token, flag in zip(row[1:], mask[1:], strict=True)])
            masks.append([bool(flag) for flag in mask[1:]])
        stop = num_iterations * accumulation
        progress = batch / stop if num_iterations > 0 else consumed / len(dataset)
        yield inputs, targets, masks, (consumed >= len(dataset) or 0 < stop <= batch, progress, epoch)


class ArenaPackingTests(unittest.TestCase):
    def test_index_never_caps_original_lengths_and_reinserts_empty_buckets(self):
        buffer = LengthBuckets()
        for item in ((10**9, "long-first"), (4, "fit-first"), (4, "fit-second"),
                     (10**8, "short-first"), (10**8, "short-second")):
            buffer.append(*item)
        self.assertEqual(buffer.pop_fit(5), "fit-first")
        self.assertEqual(buffer.pop_fit(4), "fit-second")
        self.assertIsNone(buffer.pop_fit(4))
        self.assertEqual(buffer.pop_shortest(), "short-first")
        buffer.append(4, "fit-new")
        self.assertEqual(buffer.pop_fit(4), "fit-new")
        self.assertEqual(buffer.pop_shortest(), "short-second")
        self.assertEqual(buffer.pop_shortest(), "long-first")
        self.assertEqual(len(buffer), 0)

    def test_pt_native_stream_matches_scan_with_whole_refills_and_crops(self):
        batches = {
            "alpha": [[(100, 12), (200, 10), (300, 10), (400, 14)], [(900, 1), (910, 8)], [(950, 2)]],
            "beta": [[(500, 5), (600, 5), (700, 3), (800, 3)], [(1100, 15)], [(1200, 1), (1210, 7), (1250, 2)]],
        }

        def source(name, _split, _resume, _batch_size):
            for epoch in count(1):
                for group, docs in enumerate(batches[name]):
                    yield docs, {"pq_idx": 0, "rg_idx": group, "epoch": epoch}

        mixture = [("alpha", 0.625), ("beta", 0.375)]
        reference = scan_pt(source, mixture, seq_len=7, microbatch=2, buffer_size=3)
        with patch.object(dataloader, "_source_batches", source), closing(
            dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit(
                Tokens(), 2, 7, "train", mixture, tokenizer_batch_size=4, device="cpu", buffer_size=3,
            )
        ) as native:
            for batch in range(10):
                x, y, state = next(native)
                self.assertEqual((x.tolist(), y.tolist(), state), next(reference))
                if batch == 0:
                    # The first source overshot the threshold by one; no beta refill yet.
                    self.assertEqual(state["tokens"], {"alpha": 46, "beta": 0})
                    self.assertEqual(x[:, 1].tolist(), [200, 300])
                if batch == 1:
                    self.assertEqual(x[:, 1].tolist(), [500, 600])
                    self.assertEqual(x[:, 6].tolist(), [700, 800])

    def test_compact_sft_matches_scan_at_paid_and_lookahead_batches(self):
        rows = [conversation(101, 5, [0, 0, 1, 0, 1]), conversation(201, 5), conversation(301, 3),
                conversation(401, 12), conversation(501, 6), conversation(601, 3)]
        order = [5, 0, 4, 1, 2, 2, 0, 3, 1, 4, 3, 0, 2, 5, 1]
        config = {"seq_len": 7, "microbatch": 2, "rank": 1, "world_size": 2, "accumulation": 2, "num_iterations": 1, "buffer_size": 3}
        with TemporaryDirectory() as root, closing(compact_dataset(root, rows, order)) as dataset:
            for reuse in (True, False):
                with self.subTest(reuse=reuse):
                    expected_tokens, native_tokens = Tokens(), Tokens()
                    expected = scan_sft([rows[i] for i in order], expected_tokens, **config)
                    state = sft_packing.SFTPackingState()
                    staged = []

                    def stage(x, y, *, mask, staged=staged):
                        staged.append((x.tolist(), y.tolist(), mask.tolist()))

                    with closing(sft_packing.sft_data_generator_bos_bestfit(
                        "train", dataset, native_tokens, device="cpu", state=state, stage_batch=stage,
                        cache_rendered=reuse, **config,
                    )) as native:
                        for batch in range(5):
                            x, y = next(native)
                            ex, ey, em, es = next(expected)
                            self.assertEqual((x.tolist(), y.tolist()), (ex, ey))
                            self.assertEqual(staged[batch], (ex, ey, em))
                            self.assertEqual((state.last_step, state.approx_progress, state.current_epoch), es)
                            if batch == 0:
                                self.assertEqual(ex[0], [0, 101, 102, 103, 104, 0, 301])
                                self.assertEqual(ey[0], [-1, 102, -1, 104, -1, -1, 302])
                                self.assertEqual(ey[1][-1], 407)  # truncation at the native row cap
                                self.assertFalse(state.last_step)
                            if batch == 1:
                                self.assertEqual(ey[0][-2:], [-1, -1])  # padding in the lookahead
                                self.assertEqual(es, (True, 1.0, 2))
                    self.assertGreater(len(expected_tokens.rendered), len(rows))
                    renders = list(dict.fromkeys(expected_tokens.rendered)) if reuse else expected_tokens.rendered
                    self.assertEqual(native_tokens.rendered, renders)

    def test_sft_cache_is_byte_bounded_and_released_on_close(self):
        rows = [conversation(101, 16), conversation(201, 16)]
        order = [0, 0, 1, 1, 0, 0]
        with TemporaryDirectory() as root, closing(compact_dataset(root, rows, order)) as dataset:
            for _ in range(2):
                cache = OrderedDict()
                tokenizer = Tokens()
                # Fits one such rendered entry but not two, including the LRU tables.
                with (patch.object(sft_packing, "_RENDERED_CACHE_BYTES", 2000),
                      patch.object(sft_packing, "OrderedDict", return_value=cache),
                      closing(sft_packing.sft_data_generator_bos_bestfit(
                          "train", dataset, tokenizer, seq_len=15, microbatch=1, rank=0, world_size=1,
                          accumulation=1, num_iterations=-1, device="cpu", state=sft_packing.SFTPackingState(),
                          buffer_size=1,
                      )) as native):
                    self.assertEqual([int(next(native)[0][0, 1]) for _ in order], [101, 101, 201, 201, 101, 101])
                    self.assertEqual(tokenizer.rendered, [101, 201, 101])
                    self.assertEqual(list(cache), [0])
                self.assertFalse(cache)

    def test_sft_plain_dataset_renders_each_occurrence(self):
        row = conversation(101, 3)
        tokenizer = Tokens()
        with closing(sft_packing.sft_data_generator_bos_bestfit(
            "train", [row], tokenizer, seq_len=2, microbatch=1, rank=0, world_size=1,
            accumulation=1, num_iterations=-1, device="cpu", state=sft_packing.SFTPackingState(), buffer_size=1,
        )) as native:
            self.assertEqual(next(native)[0].tolist(), [[0, 101]])
            row["ids"][1] = 201
            self.assertEqual(next(native)[0].tolist(), [[0, 201]])
        self.assertEqual(tokenizer.rendered, [101, 201])


if __name__ == "__main__":
    unittest.main()
