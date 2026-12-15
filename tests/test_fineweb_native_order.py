import json
import tempfile
import unittest
from contextlib import closing, contextmanager
from copy import deepcopy
from hashlib import sha256
from itertools import chain, islice
from pathlib import Path
from typing import ClassVar
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from nanochat.compute import ledger_add_stage, ledger_from_meta, new_ledger
from nanochat.dataloader import (
    _ordered_indices,
    ordered_data_identity,
    tokenizing_distributed_data_loader_with_state_lossless,
)
from nanochat.pt_order import (
    SCHEMA,
    SOURCE,
    load_pt_order_manifest,
    validate_pt_order_resume,
)
from scripts.make_submission import data_lineage


class IntegerTokenizer:
    def get_bos_token_id(self):
        return 0

    def encode(self, texts, *, prepend, num_threads):
        return [[prepend, *map(int, text.split())] for text in texts]


def _hash(text):
    return sha256(text.encode("utf-8")).hexdigest()


def _batches(loader, count):
    return [(x.tolist(), y.tolist(), state) for x, y, state in islice(loader, count)]


def _targets(batches):
    return list(chain.from_iterable(y[0] for _, y, _ in batches))


class FineWebNativeOrderTests(unittest.TestCase):
    seed = 42
    mixture: ClassVar[list[tuple[str, float]]] = [(SOURCE, 1.0)]
    world = 2
    batch = 1
    context = 3
    iterations = 2
    data_flops = 123456789
    fingerprints: ClassVar[dict[str, str]] = {SOURCE: "b" * 64}

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.paths = {SOURCE: [self.root / f"part-{i}.parquet" for i in range(4)]}
        self.tokenizer = self.root / "tokenizer.pkl"
        self.tokenizer.write_bytes(b"test tokenizer identity")
        self.sidecar = self.root / "pt-order.json"
        pre, self.strided_file, large_a, self.group_sharded_file = _ordered_indices(4, self.seed, SOURCE, 1, "files")
        self.strided_texts = ["11 12 13", "21 22", "31 32 33 34", "41 42", "51 52 53", "61 62"]
        self.write(pre, ["90"], 1)  # leaves the strided file's physical row zero on rank 1
        self.write(self.strided_file, self.strided_texts, 6)
        self.write(large_a, list(map(str, range(101, 110))), 3)  # carries group phase 1 into the next file
        self.write(self.group_sharded_file, list(map(str, range(201, 210))), 3)
        self.file_rows = {SOURCE: []}
        self.identity = ordered_data_identity(self.paths, self.tokenizer, file_rows=self.file_rows)
        self.manifest = {
            "schema": SCHEMA,
            "run": {"mixture": [[SOURCE, (1.0).hex()]], "data_seed": self.seed, "world_size": self.world,
                    "context": self.context, "device_batch_size": self.batch,
                    "global_sequences_per_step": self.world * self.batch, "num_iterations": self.iterations},
            "data": {"identity": self.identity, "fingerprints": self.fingerprints, "fineweb_data_flops": self.data_flops},
            "proof": {key: str(i) * 64 for i, key in enumerate(
                ("preflight_sha256", "worker_sha256", "calibration_sha256", "election_sha256", "combined_replay_sha256"), 1)},
            "groups": [{"rank": 1, "file": self.strided_file, "group": 0, "first": 0, "stride": 2,
                        "physical_rows": 6, "moves": [[1, 2, _hash("51 52 53")], [2, 1, _hash("31 32 33 34")]]}],
        }

    def write(self, file, texts, group_size):
        pq.write_table(pa.table({"text": texts}), self.paths[SOURCE][file], row_group_size=group_size,
                       compression="NONE", use_dictionary=False, write_statistics=False)

    def seal(self, manifest):
        raw = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("utf-8")
        self.sidecar.write_bytes(raw)
        return sha256(raw).hexdigest()

    def load(self, digest, *, path=None, **overrides):
        kwargs = {"mixture": self.mixture, "data_seed": self.seed, "world_size": self.world, "context": self.context,
                  "device_batch_size": self.batch, "num_iterations": self.iterations, "source_paths": self.paths,
                  "file_rows": self.file_rows[SOURCE], "ordered_identity": self.identity,
                  "fingerprints": self.fingerprints, "fineweb_data_flops": float(self.data_flops)}
        return load_pt_order_manifest(path or self.sidecar, digest, **(kwargs | overrides))

    @contextmanager
    def loader(self, rank, *, plan=None, state=None):
        with patch("nanochat.dataloader.get_dist_info", return_value=(True, rank, rank, self.world)), closing(
            tokenizing_distributed_data_loader_with_state_lossless(
                IntegerTokenizer(), self.batch, self.context, self.mixture, tokenizer_batch_size=2,
                device="cpu", data_seed=self.seed, source_paths=self.paths, order_plan=plan, resume_state_dict=state,
            )
        ) as batches:
            yield batches

    def test_paid_original_changes_only_on_the_elected_rank_and_epoch(self):
        plan = self.load(self.seal(self.manifest))
        with self.loader(1) as loader:
            stock = _batches(loader, 16)
        with self.loader(1, plan=plan) as loader:
            selected = _batches(loader, 16)
        self.assertEqual(_targets(stock[:self.iterations]), [11, 12, 13, 0, 31, 32])
        self.assertEqual(_targets(selected[:self.iterations]), [11, 12, 13, 0, 51, 52])
        # Compare the full reordered group, including the deferred original.
        self.assertEqual(_targets(selected[:4]), [11, 12, 13, 0, 51, 52, 53, 0, 31, 32, 33, 34])
        self.assertEqual(stock[self.iterations - 1][2]["target_tokens"], selected[self.iterations - 1][2]["target_tokens"])
        wrap = next(i for i, (_, _, state) in enumerate(selected) if state["wraps"][SOURCE])
        self.assertEqual(selected[wrap:], stock[wrap:])
        with self.loader(0) as loader:
            other_rank = _batches(loader, 16)
        with self.loader(0, plan=plan) as loader:
            self.assertEqual(_batches(loader, 16), other_rank)

    def test_resume_regenerates_prefetch_for_stock_and_selected_ranks(self):
        digest = self.seal(self.manifest)
        relocated = self.root / "released-order.json"
        self.sidecar.rename(relocated)
        plan = self.load(digest, path=relocated)
        for active in (None, plan):
            order_fields = active.checkpoint_fields() if active is not None else {}
            ledger = ledger_add_stage(new_ledger(), "base_train", 1.0,
                                      data={"pretrain": self.fingerprints}, **order_fields)
            runs = []
            for rank in range(self.world):
                with self.loader(rank, plan=active) as loader:
                    runs.append(_batches(loader, 14))
            for rank, uninterrupted in enumerate(runs):
                # The two-update horizon is inside a moved document on rank 1.
                # A later split hits the end of the edited group and the next prefetch.
                if active and rank == 1:
                    stream = uninterrupted[1][2]["sources"][SOURCE]
                    self.assertEqual((stream["cursor"]["row"], stream["offset"], stream["previous"]), (1, 3, 52))
                    self.assertEqual(uninterrupted[3][2]["sources"][SOURCE]["cursor"]["row"], 3)
                    self.assertNotEqual(uninterrupted[4][2]["sources"][SOURCE]["cursor"]["pq_idx"], 1)
                for consumed in (2, 3, 4):
                    with self.subTest(selected=bool(active), rank=rank, consumed=consumed):
                        checkpoint = json.loads(json.dumps({
                            "dataloader_state_dict": {"by_rank": [run[consumed - 1][2] for run in runs], **order_fields},
                            "user_config": order_fields,
                            "compute_ledger": ledger,
                        }))
                        validate_pt_order_resume(digest if active else None, checkpoint=checkpoint)
                        state = checkpoint["dataloader_state_dict"]["by_rank"][rank]
                        with self.loader(rank, plan=active, state=state) as loader:
                            self.assertEqual(_batches(loader, 4), uninterrupted[consumed:consumed + 4])

    def test_group_sharded_edit_uses_the_carried_phase(self):
        file = self.group_sharded_file
        group = _ordered_indices(3, self.seed, SOURCE, 1, "groups", file)[0]
        left, right = 202 + group * 3, 203 + group * 3
        manifest = deepcopy(self.manifest)
        entry = {"rank": 1, "file": file, "group": group, "first": 0, "stride": 1, "physical_rows": 3,
                 "moves": [[1, 2, _hash(str(right))], [2, 1, _hash(str(left))]]}
        manifest["groups"] = [entry]
        plan = self.load(self.seal(manifest))
        with self.loader(1) as loader:
            stock = _targets(_batches(loader, 9))
        with self.loader(1, plan=plan) as loader:
            selected = _batches(loader, 9)
        self.assertEqual(stock[21:24], [left, 0, right])
        self.assertEqual(_targets(selected), stock[:21] + [right, 0, left] + stock[24:])
        with self.loader(1, plan=plan, state=selected[6][2]) as loader:
            self.assertEqual(_batches(loader, 2), selected[7:])
        entry["rank"] = 0
        with self.assertRaisesRegex(ValueError, "not owned"):
            self.load(self.seal(manifest))

    def test_same_footer_payload_drift_is_refused_even_on_resume(self):
        digest = self.seal(self.manifest)
        plan = self.load(digest)
        with self.loader(1, plan=plan) as loader:
            _, _, state = _batches(loader, 3)[-1]
        path = self.paths[SOURCE][self.strided_file]

        def footer_bytes():
            raw = path.read_bytes()
            return raw[-int.from_bytes(raw[-8:-4], "little") - 8:]

        previous_footer = footer_bytes()
        # Row 4 donated to logical slot 1, before the resumed cursor in slot 2.
        self.strided_texts[4] = "51 52 59"
        self.write(self.strided_file, self.strided_texts, 6)
        self.assertEqual(footer_bytes(), previous_footer)
        actual_identity = ordered_data_identity(self.paths, self.tokenizer)
        self.assertEqual(actual_identity, self.identity)
        plan = self.load(digest, ordered_identity=actual_identity)
        for resume in (None, state):
            with self.loader(1, plan=plan, state=resume) as loader, self.assertRaisesRegex(ValueError, "different original text bytes"):
                next(loader)

    def test_preflight_refuses_unbound_or_invalid_manifest(self):
        digest = self.seal(self.manifest)
        with self.assertRaisesRegex(ValueError, "SHA256 does not match"):
            self.load("f" * 64)
        for kwargs, message in (({"num_iterations": 3}, "num_iterations"),
                                ({"fineweb_data_flops": 0.0}, "data FLOPs"),
                                ({"fingerprints": {SOURCE: "c" * 64}}, "fingerprints"),
                                ({"ordered_identity": {"tokenizer_sha256": "d" * 64}}, "tokenizer")):
            with self.subTest(**kwargs), self.assertRaisesRegex(ValueError, message):
                self.load(digest, **kwargs)
        with self.assertRaisesRegex(ValueError, "global sequences"):
            self.load(digest).validate_batch_size(4)
        for update, message in (({"file": "../part-0.parquet"}, "physical group"), ({"rank": True}, "rank"),
                                ({"group": 1}, "physical group"), ({"first": 1}, "stock traversal"),
                                ({"stride": 1}, "stock traversal"), ({"physical_rows": 5}, "footer"),
                                ({"moves": [[1, 2, "f" * 64], [2, 0, "e" * 64]]}, "same rank-local slots")):
            with self.subTest(**update), self.assertRaisesRegex(ValueError, message):
                bad = deepcopy(self.manifest)
                bad["groups"][0].update(update)
                self.load(self.seal(bad))
        raw = b'{"schema":"nanochat-pt-order-v1",' + self.sidecar.read_bytes()[1:]
        self.sidecar.write_bytes(raw)
        with self.assertRaisesRegex(ValueError, "Duplicate PT order field: schema"):
            self.load(sha256(raw).hexdigest())

    def test_packaged_descendants_retain_the_exact_fineweb_order(self):
        digest = self.seal(self.manifest)
        order_fields = self.load(digest).checkpoint_fields()
        pt = ledger_add_stage(new_ledger(), "base_train", 1.0, data={"pretrain": self.fingerprints}, **order_fields)
        pt_checkpoint = {"compute_ledger": pt, "user_config": order_fields}
        sft = ledger_add_stage(ledger_from_meta(pt_checkpoint), "sft", 2.0, data={"sft": {"math": "c" * 64}})
        sft_checkpoint = json.loads(json.dumps({"compute_ledger": sft, "user_config": {"run": "sft"}}))
        rl = ledger_add_stage(ledger_from_meta(sft_checkpoint), "rl", 3.0, data={"rl": {"gsm": "d" * 64}})
        packaged = json.loads(json.dumps({"compute_ledger": rl, "user_config": {"run": "rl"}}))
        self.assertEqual(packaged["compute_ledger"]["stages"][0]["pt_order"],
                         {"schema": SCHEMA, "manifest_sha256": digest})
        self.assertEqual(data_lineage([packaged]), {
            ("pretrain", SOURCE): self.fingerprints[SOURCE], ("sft", "math"): "c" * 64, ("rl", "gsm"): "d" * 64,
        })

    def test_resume_rejects_adding_dropping_or_switching_order(self):
        digest = self.seal(self.manifest)
        selected = self.load(digest).checkpoint_fields()
        for pin, state, config, ledger_fields in (
            (digest, {}, {}, {}), (None, selected, selected, selected),
            ("e" * 64, selected, selected, selected), (digest, selected, {}, selected),
            (digest, {}, selected, selected), (digest, selected, selected, {}),
            (None, {}, {}, selected),
            (digest, selected, selected, {"pt_order": {"schema": SCHEMA, "manifest_sha256": "f" * 64}}),
        ):
            with self.subTest(pin=pin, state=state, config=config, ledger=ledger_fields):
                checkpoint = {
                    "dataloader_state_dict": state,
                    "user_config": config,
                    "compute_ledger": ledger_add_stage(new_ledger(), "base_train", 1.0, **ledger_fields),
                }
                with self.assertRaisesRegex(ValueError, "exact PT order manifest digest"):
                    validate_pt_order_resume(pin, checkpoint=checkpoint)
