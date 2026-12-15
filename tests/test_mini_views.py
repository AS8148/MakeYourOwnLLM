import json
import os
import unittest
from collections import Counter
from contextlib import closing
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import pyarrow.parquet as pq
import torch

from nanochat import dataloader
from nanochat.datapipe import PIPELINE_VERSION, content_sha256
from nanochat.dataset import write_parquet_docs
from nanochat.sft_packing import SFTPackingState, sft_data_generator_bos_bestfit
from scripts.diagnostics import exposure
from scripts.mini_views import (
    PT_BLOCK_ROWS,
    PT_ROW_GROUP_ROWS,
    build_sft_view,
    prepare_views,
    read_view,
    sft_qualified_cap,
)
from tasks.customjson import CustomJSON
from tasks.registry import TaskView, build_sft_mixture


def close_stock_jsonl(task):
    if isinstance(task, CustomJSON):
        if task._file is not None:
            task._file.close()
    elif isinstance(task, TaskView):
        close_stock_jsonl(task.task)
    else:
        for component in task.tasks:
            close_stock_jsonl(component)


def write_parent(cache, alias, kind, train_rows, val_rows=()):
    """Build small stock-format synthetic fixtures, returning their authentic fingerprint."""
    kind = {"pt": "pretrain", "sft": "sft"}[kind]
    root = Path(cache) / "data"
    root = root / alias if kind == "pretrain" else root / kind / alias
    root.mkdir(parents=True)
    for split, rows in (("train", train_rows), ("val", val_rows)):
        if kind == "pretrain":
            for i, offset in enumerate(range(0, len(rows), 5371)):
                path = root / split / f"part_{i:05d}.parquet"
                write_parquet_docs(rows[offset:offset + 5371], str(path), row_group_size=997)
        elif rows:
            with (root / f"{split}.jsonl").open("w", encoding="utf-8") as output:
                for row in rows:
                    output.write(json.dumps(row, ensure_ascii=False) + "\n")
    outputs = [{"file": path.relative_to(root).as_posix(), "bytes": path.stat().st_size,
                "content_sha256": content_sha256(str(path))} for path in sorted(root.rglob("*.*"))]
    spec = {"dataset": "synthetic", "alias": alias}
    hashed = {"spec": spec, "version": PIPELINE_VERSION, "outputs": [(item["file"], item["content_sha256"]) for item in outputs]}
    fingerprint = sha256(json.dumps(hashed, sort_keys=True).encode()).hexdigest()
    manifest = {"name": alias, "kind": kind, "pipeline_version": PIPELINE_VERSION, "spec": spec, "outputs": outputs,
                "fingerprint": fingerprint, "counts": {"train": len(train_rows), "val": len(val_rows)}}
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return fingerprint


def conversations(alias_index, count, start=0):
    return [{"messages": [{"role": "user", "content": str(100 * alias_index + i)},
                          {"role": "assistant", "content": "réponse"}]}
            for i in range(start, start + count)]


class ToyTokenizer:
    def get_bos_token_id(self):
        return 0

    def get_vocab_size(self):
        return 512

    def encode(self, texts, *, prepend, num_threads):
        return [[prepend, *map(int, text.split())] for text in texts]

    def encode_special(self, name):
        return {"<|assistant_end|>": 2, "<|python_start|>": 3, "<|python_end|>": 4,
                "<|output_start|>": 5, "<|output_end|>": 6}[name]

    def render_conversation(self, conversation, max_tokens):
        user = int(conversation["messages"][0]["content"])
        return [0, 1, user, 1, 7, 2][:max_tokens], [0, 0, 0, 0, 1, 1][:max_tokens]


class MiniViewTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.work = Path(temp.name)
        self.cache = self.work / "cache"
        environment = patch.dict(os.environ, {"NANOCHAT_BASE_DIR": str(self.cache)})
        environment.start()
        self.addCleanup(environment.stop)
        self.pt = [("pt_lane", 1.0)]
        self.sft = "core:1.5,small:1"
        self.pins = {"pretrain": {}, "sft": {}}

    def _pt(self, size=128):
        data = [str(20 + i % 200) for i in range(size)]
        self.pins["pretrain"]["pt_lane"] = write_parent(self.cache, "pt_lane", "pt", data, ["500"])
        return data

    def _sft(self):
        for alias, code, size in (("core", 1, 40), ("small", 2, 3)):
            rows = conversations(code, size)
            if alias == "small":
                rows[0] = {"question": str(100 * code), "answer": "réponse"}
            self.pins["sft"][alias] = write_parent(self.cache, alias, "sft", rows, conversations(code, 2, 50))

    def _prepare(self, exponent=6, tag="view"):
        return prepare_views(self.work / tag, pt_mixture=self.pt, sft_mixture=self.sft,
                             fingerprints=self.pins, pt_exponent=exponent)

    def _view(self, kind, path, digest):
        return read_view(path, digest, kind=kind, fingerprints=self.pins)

    def _remove_parent_train(self):
        for path in (self.cache / "data").rglob("*.*"):
            if path.name == "train.jsonl" or path.parent.name == "train":
                path.unlink()

    def test_pt_nested_readonly_views_and_canonical_locators(self):
        # Distinct Unicode text crosses canonical file, row-group, and 8,192-row window boundaries.
        parent = [f"row {i} — café" for i in range(2 * PT_BLOCK_ROWS + 139)]
        self.pins["pretrain"]["pt_lane"] = write_parent(self.cache, "pt_lane", "pt", parent, ["500"])
        self._sft()
        all_ordinals = []
        last_view = None
        for exponent in (6, 5, 4, 3):
            path, digest = self._prepare(exponent, f"denom-{1 << exponent}")
            view = self._view("pt", path, digest)
            paths = view.pt_paths(2)
            with pq.ParquetFile(paths["pt_lane"][0]) as parquet:
                previous_count = 0
                ordinals = [int(text.split()[1]) for text in parquet.read().column("text").to_pylist()]
                self.assertEqual(ordinals, sorted(set(ordinals)))
                self.assertEqual(len(ordinals), 2 * (PT_BLOCK_ROWS >> exponent) + (139 >> exponent))
                sharded_rows = parquet.num_row_groups < 2
                for group in range(parquet.num_row_groups):
                    count = parquet.metadata.row_group(group).num_rows
                    self.assertEqual(count, min(PT_ROW_GROUP_ROWS, len(ordinals) - previous_count))
                    for rank in range(2):
                        expected = list(enumerate(ordinals[previous_count:previous_count + count]))
                        expected = expected[rank::2] if sharded_rows else expected if group % 2 == rank else []
                        self.assertEqual([view.pt_locator("pt_lane", 0, group, j, rank, 2) for j in range(len(expected))],
                                         [ordinal for _, ordinal in expected])
                    previous_count += count
            self.assertEqual(pq.read_table(paths["pt_lane"][0]).column("text").to_pylist(), [parent[i] for i in ordinals])
            self.assertTrue(not all_ordinals or set(all_ordinals[-1]) < set(ordinals))
            all_ordinals.append(ordinals)
            last_view = view
        self._remove_parent_train()
        self.assertEqual(last_view.validation_paths()["pt_lane"][0].name, "part_00000.parquet")
        with closing(dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit(
            ToyTokenizer(), 1, 2, "val", self.pt, device="cpu", buffer_size=2,
            source_paths=last_view.validation_paths(),
        )) as val:
            self.assertEqual(next(val)[0].tolist(), [[0, 500]])

    def test_sft_filters_stock_permutation_and_never_reopens_canonical_train(self):
        self._pt()
        self._sft()
        stock, canonical_val, _ = build_sft_mixture(self.sft)
        self.addCleanup(close_stock_jsonl, stock)
        self.addCleanup(close_stock_jsonl, canonical_val)
        expected_val = [canonical_val[i] for i in range(len(canonical_val))]
        roster = [stock[i] for i in range(len(stock))]
        path, digest = self._prepare()
        self._remove_parent_train()
        view = self._view("sft", path, digest)
        compact_path = path.parent / "sft/train.jsonl"
        real_open = Path.open

        def forbid_scan(file, *args, **kwargs):
            if file == compact_path:
                raise AssertionError("initialization scanned the compact JSONL instead of using stored offsets")
            return real_open(file, *args, **kwargs)

        with patch.object(Path, "open", forbid_scan):
            native, validation, _ = build_sft_view(view)
        self.addCleanup(close_stock_jsonl, validation)
        try:
            ids = [native.identify(i) for i in range(len(native))]
            copies = Counter(ids)
            self.assertEqual(Counter(copies.values()), {1: 8, 2: 5})
            self.assertEqual({i for alias, i in ids if alias == "small"}, {0, 1, 2})
            self.assertEqual({i for (alias, i), n in copies.items() if alias == "core" and n == 2},
                             {i for alias, i in ids if alias == "core" and i < 20})
            kept = {100 * (1 if alias == "core" else 2) + i for alias, i in ids}
            self.assertEqual([native[i] for i in range(len(native))],
                             [row for row in roster if int(row["messages"][0]["content"]) in kept])
            self.assertEqual([validation[i] for i in range(len(validation))], expected_val)
            self.assertEqual(len(compact_path.read_bytes().splitlines()), len(copies))
            self.assertEqual(view.metadata["canonical_occurrences"], 63)
            self.assertEqual(view.metadata["eligible_occurrences"], 18)
        finally:
            native.close()

    def test_rejects_empty_alias_wrong_pins_mutable_or_extra_files_and_parent_tamper(self):
        self._pt(63)
        self._sft()
        with self.assertRaisesRegex(ValueError, "positive-weight alias empty"):
            self._prepare()
        path, digest = self._prepare(5)
        with self.assertRaisesRegex(ValueError, "fewer rows than ranks"):
            self._view("pt", path, digest).pt_paths(2)
        with self.assertRaisesRegex(ValueError, "SHA-256 differs"):
            self._view("pt", path, "f" * 64)
        with self.assertRaisesRegex(ValueError, "fingerprint differs"):
            read_view(path, digest, kind="pt", fingerprints={"pt_lane": "f" * 64})
        payload = path.parent / "pt/pt_lane.parquet"
        payload.chmod(0o644)
        with self.assertRaisesRegex(ValueError, "read-only mode differs"):
            self._view("pt", path, digest)
        payload.chmod(0o444)
        extra = path.parent / "pt/excluded.parquet"
        extra.touch()
        with self.assertRaisesRegex(ValueError, "compact train roster differs"):
            self._view("pt", path, digest)
        extra.unlink()
        canonical = self.cache / "data/sft/core/train.jsonl"
        canonical.write_bytes(canonical.read_bytes().replace(b'"100"', b'"101"', 1))
        with self.assertRaisesRegex(ValueError, "canonical train count or content hash differs"):
            self._prepare(5, "tampered")
        self.assertFalse((self.work / "tampered").exists())

    def test_preparation_authenticates_validation_and_pins_local_snapshot(self):
        self._pt()
        self._sft()
        validation = self.cache / "data/sft/core/val.jsonl"
        original = validation.read_bytes()
        validation.write_bytes(original.replace(b'"150"', b'"151"', 1))
        with self.assertRaisesRegex(ValueError, "canonical validation content hash differs"):
            self._prepare()
        validation.write_bytes(original)
        path, digest = self._prepare()
        view = self._view("sft", path, digest)
        validation.write_bytes(original.replace(b'"150"', b'"151"', 1))
        with self.assertRaisesRegex(ValueError, "prepared file stat identity differs"):
            view.validation_paths()
        validation.write_bytes(original)
        with self.assertRaisesRegex(ValueError, "prepared file stat identity differs"):
            self._view("sft", path, digest)
        payload = path.parent / "sft/train.jsonl"
        replacement = path.parent / "sft/replacement"
        replacement.write_bytes(payload.read_bytes())
        replacement.chmod(0o444)
        replacement.replace(payload)
        with self.assertRaisesRegex(ValueError, "prepared file stat identity differs"):
            view.recheck_compact()

    def test_sft_validation_never_falls_back_to_train(self):
        self._pt()
        self.sft = "small:1"
        self.pins["sft"]["small"] = write_parent(self.cache, "small", "sft", conversations(2, 16))
        path, digest = self._prepare()
        view = self._view("sft", path, digest)
        self.assertEqual(view.metadata["eligible_distinct"], 16)
        with self.assertRaisesRegex(ValueError, "train fallback is not allowed"):
            build_sft_view(view)

    def test_native_loader_receipts_bind_view_paid_tensors_and_lookahead(self):
        self._pt(256)
        self._sft()
        path, digest = self._prepare()
        self._remove_parent_train()
        token_dir = self.cache / "tokenizer"
        token_dir.mkdir()
        (token_dir / "tokenizer.pkl").write_bytes(b"toy token identity")
        (token_dir / "token_bytes.pt").write_bytes(b"toy map identity")
        layout = exposure.Layout(8, 2, 1, 2)
        for kind, stage, mixture in (("pt", "base", self.pt), ("sft", "sft", self.sft)):
            with self.subTest(kind=kind):
                view = self._view(kind, path, digest)
                receipt_dir = self.work / f"receipts-{kind}"
                command = f"exposure-{kind}"
                args = SimpleNamespace(stage=stage, command=command, mixture="pt_lane:1" if kind == "pt" else self.sft,
                                       train_view=str(path), train_view_sha256=digest, run_id="tiny", resume_meta=None,
                                       seq_len=8, microbatch=2, world_size=1, accumulation=2, horizon=1, max_batches=3,
                                       num_iterations=1, milestone=[], start_batch=1, diagnostics_run_id="borrower",
                                       consumed_max_steps=1, consumed_receipts=str(receipt_dir), max_seq_len=8,
                                       device_batch_size=2)
                with (patch("nanochat.tokenizer.get_tokenizer", return_value=ToyTokenizer()),
                      patch("nanochat.tokenizer.get_token_bytes", return_value=torch.ones(512, dtype=torch.int32)),
                      patch.object(exposure, "source_revision", return_value="toy-revision")):
                    emitted = exposure._run_exposure(args)
                    writer = exposure.open_consumed_writer(args, stage=stage, rank=0, world_size=1,
                                                          accumulation=2, start_step=0, resolved_mixture=mixture,
                                                          train_view=view)
                self.assertEqual(emitted["status"], "ok")
                self.assertEqual(emitted["inputs"]["train_view"], view.identity)
                self.assertTrue(emitted["horizons"]["1"]["native_lookahead_observed"])
                self.assertEqual(emitted["stream"]["training_comparable_through_batch"], 2)
                if kind == "pt":
                    loader = dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit(
                        ToyTokenizer(), 2, 8, "train", self.pt, device="cpu", source_paths=view.pt_paths(1), stage_batch=writer.stage_batch)
                else:
                    self.assertEqual(emitted["mini_sft_qualified_cap"], 1)
                    dataset, _, _ = build_sft_view(view)
                    self.addCleanup(dataset.close)
                    loader = sft_data_generator_bos_bestfit("train", dataset, ToyTokenizer(), seq_len=8, microbatch=2,
                                                           rank=0, world_size=1, accumulation=2, num_iterations=1,
                                                           device="cpu", state=SFTPackingState(), stage_batch=writer.stage_batch)
                with closing(loader):
                    current = next(loader)
                    for _ in range(2):
                        writer.observe(*current[:2])
                        current = next(loader)
                writer.complete(1)
                checkpoint_path = self.work / f"checkpoint-{kind}"
                checkpoint_path.mkdir()
                (checkpoint_path / "model_000001.pt").touch()
                meta_path = checkpoint_path / "meta_000001.json"
                (checkpoint_path / "optim_000001_rank0.pt").touch()
                config = {"diagnostics_run_id": "borrower", "train_view_sha256": digest, "mixture": self.sft, "num_iterations": 1}
                source_kind = "pretrain" if kind == "pt" else "sft"
                terminal = {"stage": "base_train" if kind == "pt" else "sft", "step": 1, "model_tag": kind,
                            "flops": 100, "tokens": layout.positions_per_step, "data": {source_kind: self.pins[source_kind]}}
                meta_path.write_text(json.dumps({"step": 1, "user_config": config, "max_seq_len": 8,
                                     "device_batch_size": 2, "batch_size": 4, "total_batch_size": layout.positions_per_step,
                                     "world_size": 1, "mixture": dict(self.pt), "compute_ledger": {"stages": [terminal]}}), encoding="utf-8")
                with patch("scripts.mini_views._validate_section", side_effect=AssertionError("seal revalidated the decoded roster")):
                    writer.seal(checkpoint_path, 1)
                receipt_path = receipt_dir / f"consumed_{stage}_000001_rank0.json"
                receipt = json.loads(receipt_path.read_bytes())
                self.assertEqual(set(receipt["batch_digests"]), {"1", "2"})
                checkpoint = {"step": 1, "meta_sha256": sha256(meta_path.read_bytes()).hexdigest()}
                with self.assertRaisesRegex(ValueError, "checkpoint's diagnostics run ID"):
                    exposure.verify_consumed([receipt], emitted, checkpoint)
                verified = exposure.verify_consumed([receipt], emitted, checkpoint, checkpoint_user_config=config)
                self.assertEqual(verified["native_lookahead_batch"], 3)
                self.assertEqual(verified["padded_positions"], layout.positions_per_step)
                wrong = deepcopy(receipt)
                wrong["lookahead_batch_digest"]["x"] = "0" * 64
                with self.assertRaisesRegex(ValueError, "lookahead digest differs"):
                    exposure.verify_consumed([wrong], emitted, checkpoint, checkpoint_user_config=config)
                if kind == "pt":
                    validation = view.validation_paths()["pt_lane"][0]
                    replacement = validation.with_suffix(".replacement")
                    replacement.write_bytes(validation.read_bytes())
                    replacement.replace(validation)
                    with self.assertRaisesRegex(ValueError, "prepared file stat identity differs"):
                        writer.seal(checkpoint_path, 1)
                if kind == "sft":
                    shared = self.work / "shared-d04.json"
                    shared.write_text(json.dumps(emitted), encoding="utf-8")
                    replay = SimpleNamespace(left=shared, right=shared, checkpoint_meta=meta_path,
                                             consumed_receipt=[receipt_path], expect="match", run_id="borrower")
                    with patch.object(exposure, "source_revision", return_value="toy-revision"):
                        report = exposure._run_replay(replay)
                    self.assertEqual(report["status"], "ok")
                    self.assertTrue(report["fresh_consumed_comparison"])
                    self.assertEqual(report["comparison"]["native_lookahead"]["result"], "match")
                    match_args = SimpleNamespace(left=shared, right=shared, left_checkpoint_meta=meta_path,
                                                 right_checkpoint_meta=meta_path, left_consumed_receipt=[receipt_path],
                                                 right_consumed_receipt=[receipt_path], flop_relative_tolerance=0,
                                                 minimum_share_shift=0.01, run_id="borrower")
                    match = exposure._run_exposure_match(match_args)
                    self.assertEqual(match["status"], "ok")
                    self.assertEqual(match["arms"]["left"]["consumed_boundary"]["run_id"], "borrower")
                    self.assertEqual(match["shared_prefix"]["comparison"]["native_lookahead"]["result"], "match")
                    wrong_trace = deepcopy(emitted)
                    wrong_trace["stream"]["per_rank"]["0"]["batch_digests"]["3"]["y"] = "0" * 64
                    altered = self.work / "altered-d04.json"
                    altered.write_text(json.dumps(wrong_trace), encoding="utf-8")
                    replay.left = altered
                    report = exposure._run_replay(replay)
                    self.assertEqual(report["status"], "failed")
                    self.assertEqual(report["comparison"]["native_lookahead"]["mismatched_ranks"], [0])

    def test_qualified_cap_requires_native_stop_and_lookahead_on_all_ranks(self):
        ranks = {str(i): {"batches_replayed": 385, "first_stop_flag_batch": stop,
                          "batch_digests": {str(k): {} for k in range(1, 386)}}
                 for i, stop in enumerate((370, 384))}
        report = {"tool": "exposure-sft", "stage": "sft", "resume": None, "stock_sft_num_iterations": 24,
                  "layout": {"accumulation": 16, "world_size": 2},
                  "inputs": {"train_view": {"kind": "sft", "sha256": "1" * 64}},
                  "stream": {"first_retained_batch": 1, "per_rank": ranks}}
        self.assertEqual(sft_qualified_cap(report), 24)
        ranks["0"]["first_stop_flag_batch"] = 369
        self.assertEqual(sft_qualified_cap(report), 23)
        ranks["0"]["first_stop_flag_batch"] = None
        ranks["1"]["batches_replayed"] = 384
        self.assertEqual(sft_qualified_cap(report), 23)
        del ranks["0"]["batch_digests"]["369"]
        with self.assertRaisesRegex(ValueError, "lacks paid or native lookahead"):
            sft_qualified_cap(report)
        report["stock_sft_num_iterations"] = 25
        for rank in ranks.values():
            rank.update(batches_replayed=401, first_stop_flag_batch=400,
                        batch_digests={str(k): {} for k in range(1, 402)})
        self.assertEqual(sft_qualified_cap(report, ceiling=25), 25)
        self.assertEqual(sft_qualified_cap(report), 24)


if __name__ == "__main__":
    unittest.main()
