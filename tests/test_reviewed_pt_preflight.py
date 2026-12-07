from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from nanochat import dataloader
from nanochat.dataset import write_parquet_docs
from scripts.data_audit import reviewed_pt_preflight as preflight


class IntegerTokenizer:
    def get_bos_token_id(self):
        return 0

    def encode(self, texts, *, prepend, num_threads):
        return [[prepend, *map(int, text.split())] for text in texts]


class ReviewedPTPreflightTests(unittest.TestCase):
    def test_cutoff_spans_and_wraps_match_seeded_stock_prefix(self):
        weights = {"reference": {"web": .75, "code": .25}, "challenger": {"web": .50, "code": .50}}
        docs = {
            "web": [[11, 12, 13, 14], [21, 22, 23, 24], [31, 32],
                    [41, 42, 43, 44], [51, 52, 53], [61, 62]],
            "code": [[100 + 10 * row + j for j in range(6)] for row in range(5)],
        }
        group_sizes = {"web": 3, "code": 5}  # exercise both group and row sharding
        paid_packets, microbatch, context, world, seed = 4, 2, 4, 2, 42
        cuts = {arm: preflight._cuts(weight, paid_packets, microbatch, context) for arm, weight in weights.items()}
        self.assertEqual(cuts["reference"]["paid"], {"web": 12, "code": 4})
        self.assertEqual(cuts["challenger"]["paid"], {"web": 8, "code": 8})

        with TemporaryDirectory() as directory:
            paths, files, prefixes = {}, {}, {}
            for name, rows in docs.items():
                path = Path(directory) / f"{name}.parquet"
                group_size = group_sizes[name]
                write_parquet_docs([" ".join(map(str, row)) for row in rows], str(path), group_size)
                paths[name] = [path]
                files[name] = [[preflight._Group(path.name, i, start, min(group_size, len(rows) - start))
                                for i, start in enumerate(range(0, len(rows), group_size))]]
                prefixes[name] = np.cumsum([0, *(1 + len(row) for row in rows)], dtype="<i8")

            capacities = set()
            for rank in range(world):
                with self.subTest(rank=rank):
                    native = {}
                    for arm, weight in weights.items():
                        with patch.object(dataloader, "get_dist_info", return_value=(True, rank, rank, world)), closing(
                            dataloader.tokenizing_distributed_data_loader_with_state_lossless(
                                IntegerTokenizer(), microbatch, context, list(weight.items()), device="cpu",
                                source_paths=paths, data_seed=seed, tokenizer_batch_size=2,
                            )
                        ) as loader:
                            emitted = []
                            for _ in range(paid_packets // microbatch):
                                _, targets, paid = next(loader)
                                emitted.extend(targets.flatten().tolist())
                            _, _, prefetched = next(loader)
                        native[arm] = paid, prefetched, emitted
                    for name in weights["reference"]:
                        result = preflight._lane(prefixes[name], files[name], name, rank, world, seed, cuts)
                        for arm, (paid, prefetched, _) in native.items():
                            self.assertEqual(result["arms"][arm], {
                                "paid_targets": paid["target_tokens"][name], "paid_wraps": paid["wraps"][name],
                                "targets_with_prefetch": prefetched["target_tokens"][name],
                                "wraps_with_prefetch": prefetched["wraps"][name],
                            })
                        marginal = result["marginal_paid"]
                        longer = "reference" if name == "web" else "challenger"
                        shorter = "challenger" if name == "web" else "reference"
                        self.assertEqual(marginal["only_in"], longer)
                        self.assertEqual(marginal["targets"], 4)
                        got = []
                        for span in marginal["spans"]:
                            self.assertEqual(span["file"], paths[name][0].name)
                            for row in range(span["first_row"], span["last_row"] + 1, span["row_stride"]):
                                physical = span["row_group"] * group_sizes[name] + row
                                tokens = [0, *docs[name][physical]]
                                start = span["first_token_offset"] if row == span["first_row"] else 0
                                stop = span["last_token_exclusive"] if row == span["last_row"] else len(tokens)
                                got.extend(tokens[start:stop])
                        pick = (lambda t: 0 < t < 100) if name == "web" else (lambda t: t >= 100)
                        expected = Counter(filter(pick, native[longer][2])) - Counter(filter(pick, native[shorter][2]))
                        self.assertEqual(Counter(filter(pick, got)), expected)
                        self.assertEqual(len(got), 4)  # also accounts for the shared BOS token ID
                        if name == "web":
                            capacity = result["first_epoch_targets_before_wrap"]
                            capacities.add(capacity)
                            self.assertEqual(result["arms"]["reference"]["paid_wraps"], int(capacity < 12))
                            self.assertEqual(result["arms"]["reference"]["wraps_with_prefetch"], 1)
                            if capacity == 12:  # exact end is not a wrap; earlier cutoff is inside a document
                                (span,) = marginal["spans"]
                                self.assertEqual((span["first_row"], span["first_token_offset"],
                                                  span["last_row"], span["last_token_exclusive"]), (1, 4, 2, 3))
                            else:
                                self.assertEqual([span["epoch"] for span in marginal["spans"]], [1, 2])
            self.assertEqual(capacities, {11, 12})

    def test_receipt_digest_does_not_qualify_a_proxy_or_wrong_raw_origin(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "receipt.json"
            for basis, raw_pin, error in (("sampled-native-reach", "correct", "not a native"),
                                          (preflight.BASIS, "wrong", "provenance")):
                with self.subTest(basis=basis):
                    data = json.dumps({"basis": basis, "pins": {"raw": raw_pin}, "sources": {"web": {}}}).encode()
                    path.write_bytes(data)
                    with self.assertRaisesRegex(ValueError, error):
                        preflight._receipt(path, sha256(data).hexdigest(), {"raw": "correct"}, {"web"})

    def test_unavailable_origin_does_not_emit_a_wrap_verdict(self):
        with TemporaryDirectory() as directory, patch.object(preflight, "PAID_PACKETS", 4):
            report = preflight._audit(Path(directory), None, None, None)
        self.assertEqual(report["status"], "not_observed")
        self.assertNotIn("no_wrap", report)
        self.assertIn("fineweb_pt15", report["blockers"][0])
        self.assertIn("native BOS-prefix receipt", report["blockers"][1])
        self.assertIn("microbatch", report["blockers"][2])
        self.assertIsNone(report["scheduled_targets_each_rank"][preflight.REFERENCE_ARM]["with_prefetch"])

    def test_approved_mix_uses_the_measured_paid_counts(self):
        _, _, _, weights = preflight._plan()
        actual = preflight._cuts(weights[preflight.REFERENCE_ARM], preflight.PAID_PACKETS, None, preflight.CONTEXT)
        self.assertEqual({name: n * preflight.WORLD_SIZE for name, n in actual["paid"].items()}, {
            preflight.WEB: 1_731_854_336,
            "reviewed_finemath_complement": 1_028_087_808,
            "reviewed_finemath_checked": 120_102_912,
            preflight.CODE: 947_257_344,
        })

    def test_final_scoring_config_binds_compute_without_changing_approved_sources(self):
        with TemporaryDirectory() as directory:
            config = Path(directory) / "scored.json"
            final = json.loads(preflight.CONFIG.read_bytes())
            web = final["pretrain"][preflight.WEB]
            web["data_flops"] = 49_092_000_000_000
            config.write_text(json.dumps(final))
            _, raw, pins, weights = preflight._plan()
            scored_spec, scored_raw, scored_pins, scored_weights = preflight._plan(config)
            self.assertEqual(scored_spec[preflight.WEB]["data_flops"], web["data_flops"])
            self.assertEqual((scored_raw, scored_weights), (raw, weights))
            self.assertEqual(scored_pins, pins | {
                "reviewed_config_sha256": sha256(config.read_bytes()).hexdigest(),
            })

            web["num_shards"] -= 1
            config.write_text(json.dumps(final))
            with self.assertRaisesRegex(ValueError, "may only add FineWeb data_flops"):
                preflight._plan(config)
