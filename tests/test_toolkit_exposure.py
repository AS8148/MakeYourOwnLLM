import io
import json
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from itertools import islice
from pathlib import Path
from random import Random
from struct import pack
from tempfile import TemporaryDirectory
from threading import Barrier, local
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import patch

import torch

from nanochat import dataloader, sft_packing
from nanochat.dataset import write_parquet_docs
from scripts.diagnostics import exposure
from scripts.diagnostics.exposure import (
    ConsumedReceipt,
    Layout,
    _pt_batches,
    _run_exposure_match,
    _run_replay,
    _sft_batches,
    batch_digest,
    compare_streams,
    open_consumed_writer,
    trace_batches,
    verify_consumed,
)


@contextmanager
def reject_checkpoint_reads():
    def guard(opener):
        def guarded(path, mode="r", *args, **kwargs):
            if isinstance(path, (str, os.PathLike)) and ("r" in mode or "+" in mode):
                name = Path(path).name
                if name.endswith(".pt") and name.startswith(("model_", "optim_")):
                    raise AssertionError(f"exposure reads a checkpoint payload for evidence: {path}")
            return opener(path, mode, *args, **kwargs)
        return guarded

    with patch("builtins.open", guard(open)), patch("io.open", guard(io.open)):
        yield


class PTTokens:
    def get_bos_token_id(self):
        return 0

    def encode(self, texts, *, prepend, num_threads):
        return [[prepend, *map(int, text.split())] for text in texts]


class SFTTokens:
    specials: ClassVar[dict[str, int]] = {"assistant_start": 1, "assistant_end": 2, "python_start": 3, "python_end": 4, "output_start": 5, "output_end": 6}

    def get_bos_token_id(self):
        return 0

    def encode_special(self, name):
        return self.specials[name[2:-2]]

    def render_conversation(self, conversation, max_tokens):
        return conversation["ids"][:max_tokens], conversation["mask"][:max_tokens]


class ExposureTests(unittest.TestCase):
    def test_diagnostic_pt_buffer_preserves_oldest_fit_and_crop(self):
        rng = Random(8128)
        index = exposure._PTBuffer()
        reference = []
        lengths = [1, 60, 60, 320, 1025, 2000, 2000, 10**9]

        def add(n, length):
            entry = (range(length), n)
            index.append(entry)
            reference.append(entry)

        for n in range(1000):
            add(n, lengths[n % len(lengths)])
        for n in range(1000, 1200):
            add(n, rng.choice(lengths))
            remaining = rng.choice([1, 59, 60, 100, 321, 1024, 1025])
            fitting = [i for i, (tokens, _) in enumerate(reference) if len(tokens) <= remaining]
            pick = max(fitting, key=lambda i: len(reference[i][0])) if fitting else min(
                range(len(reference)), key=lambda i: len(reference[i][0]))
            self.assertEqual(index.take(remaining), reference.pop(pick))
            self.assertEqual(len(index), len(reference))
        # Drain to exercise removal/reinsertion of length bins and shortest crops.
        while reference:
            pick = min(range(len(reference)), key=lambda i: len(reference[i][0]))
            self.assertEqual(index.take(0), reference.pop(pick))
        self.assertFalse(list(index))
        add(0, 60)
        self.assertEqual(index.take(59), (range(60), 0))

    def test_real_stock_pt_refills_two_ranks_count_crop_and_shift(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"NANOCHAT_BASE_DIR": tmp}):
            root = Path(tmp) / "data/example/train"
            root.mkdir(parents=True)
            write_parquet_docs(["1 2 3 4 5 6", "2 3 4 5 6 7", "8 9 10 11 12", "9 10 11 12 13"],
                               str(root / "00000.parquet"), row_group_size=2)
            layout = Layout(4, 1, 2, 1)

            def make(rank):
                return _pt_batches(PTTokens(), [("example", 1.0)], layout, rank, None,
                                   buffer_size=2, tokenizer_batch_size=2)

            stream = trace_batches(stage="base", layout=layout, horizon=3, max_batches=2, rank_factory=make, milestones=[1])
            self.assertEqual(stream["status"], "partial")
            self.assertFalse(stream["horizons"]["3"]["emitted_prefix_observed"])
            self.assertEqual(stream["horizons"]["1"]["observed_global_totals"]["padded_target_positions"], 8)
            left, right = [stream["per_rank"][str(rank)] for rank in (0, 1)]
            self.assertNotEqual(left["batch_digests"]["1"], right["batch_digests"]["1"])
            counts = left["horizons"]["1"]["sources"]["example"]
            self.assertEqual((counts["input_positions"], counts["target_positions"]), (4, 4))
            self.assertEqual((counts["cropped_records"], counts["discarded_crop_tokens"]), (1, 2))
            self.assertEqual(counts["placed_tokens"] + counts["buffered_tokens"] + counts["discarded_crop_tokens"], counts["fetched_tokens"])

            stock = dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit
            def corrupt(*args, **kwargs):
                for x, y, state in stock(*args, **kwargs):
                    y[0, 1] += 1
                    yield x, y, state
            with patch.object(dataloader, "tokenizing_distributed_data_loader_with_state_bos_bestfit", corrupt), self.assertRaisesRegex(ValueError, "differs from stock tensors"):
                trace_batches(stage="base", layout=layout, horizon=1, max_batches=1, rank_factory=make)

    def test_pt_resume_exposure_rejects_rank_cursors_and_replays_legacy_cursor(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"NANOCHAT_BASE_DIR": tmp}):
            root = Path(tmp) / "data/example"
            train = root / "train"
            train.mkdir(parents=True)
            write_parquet_docs(["1 2 3 4 5"] * 1024 + ["6 7 8 9 10"] * 1024,
                               str(train / "00000.parquet"), row_group_size=1024)
            (root / "manifest.json").write_text(json.dumps({"fingerprint": sha256(b"fixture").hexdigest()}))
            tok = Path(tmp) / "tokenizer"
            tok.mkdir()
            (tok / "tokenizer.pkl").write_bytes(b"fixture")
            (tok / "token_bytes.pt").write_bytes(b"fixture")
            meta = Path(tmp) / "meta_000001.json"
            args = SimpleNamespace(stage="base", seq_len=4, microbatch=1, world_size=1, accumulation=1,
                                   resume_meta=meta, mixture="example:1", horizon=1, max_batches=1, milestone=[],
                                   start_batch=1, command="exposure-pt", run_id="test-stock-resume")
            state = {"sources": {"example": {"pq_idx": 0, "rg_idx": 0, "epoch": 1}}, "tokens": {"example": 0}}
            with patch("nanochat.tokenizer.get_tokenizer", return_value=PTTokens()):
                meta.write_text(json.dumps({"step": 1, "dataloader_state_dict": {"by_rank": [state]}}))
                with self.assertRaisesRegex(ValueError, "--resume-meta supports only legacy best-fit checkpoints"):
                    exposure._run_exposure(args)
                meta.write_text(json.dumps({"step": 1, "dataloader_state_dict": state}))
                result = exposure._run_exposure(args)
            expected = batch_digest(torch.tensor([[0, 6, 7, 8]]), torch.tensor([[6, 7, 8, 9]]),
                                    stage="base", layout=Layout(4, 1, 1, 1))
            self.assertEqual(result["stream"]["per_rank"]["0"]["batch_digests"], {"2": expected})

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_pt_staging_pins_cuda_device_forms_and_preserves_stream(self):
        def source(*_):
            for group in range(4):
                doc = " ".join(str(i) for i in range(4 * group + 1, 4 * group + 5))
                yield [doc], {"pq_idx": 0, "rg_idx": group, "epoch": 1}

        def batches(device):
            loader = dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit(
                PTTokens(), 1, 4, "train", [("example", 1.0)], device=device, buffer_size=1,
            )
            # The loader reuses the device buffer. Snapshot on the same stream
            # without synchronizing between batches.
            return [(x.clone(), y.clone(), state) for x, y, state in islice(loader, 4)]

        with patch.object(dataloader, "_source_batches", side_effect=source):
            cpu = batches(torch.device("cpu"))
            for device in ("cuda", torch.device("cuda"), torch.device("cuda", torch.cuda.current_device())):
                with self.subTest(device=repr(device)):
                    with patch.object(torch, "empty", wraps=torch.empty) as allocate:
                        cuda = batches(device)
                    self.assertEqual([call.kwargs["pin_memory"] for call in allocate.call_args_list
                                      if "pin_memory" in call.kwargs], [True])
                    for (cx, cy, cs), (gx, gy, gs) in zip(cpu, cuda, strict=True):
                        self.assertEqual((gx.device.type, gy.device.type), ("cuda", "cuda"))
                        self.assertTrue(torch.equal(cx, gx.cpu()))
                        self.assertTrue(torch.equal(cy, gy.cpu()))
                        self.assertEqual(cs, gs)

    def test_resumed_stock_loader_advances_past_saved_group(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"NANOCHAT_BASE_DIR": tmp}):
            root = Path(tmp) / "data/example/train"
            root.mkdir(parents=True)
            write_parquet_docs(["1 2 3", "4 5 6", "7 8 9", "10 11 12"],
                               str(root / "00000.parquet"), row_group_size=2)
            layout = Layout(3, 1, 1, 1)

            def trace(resume=None):
                def make(rank):
                    return _pt_batches(PTTokens(), [("example", 1.0)], layout, rank, resume,
                                       buffer_size=1, tokenizer_batch_size=2)
                return trace_batches(stage="base", layout=layout, horizon=2, max_batches=2,
                                     rank_factory=make, origin_step=1 if resume else 0)

            uninterrupted = trace()
            saved_prefetch = uninterrupted["per_rank"]["0"]["terminal_state"]
            self.assertEqual(saved_prefetch["sources"]["example"]["rg_idx"], 0)
            resumed = trace(saved_prefetch)
            fixture = {"schema_version": 1, "tool": "exposure-pt", "stage": "base",
                       "status": "ok", "layout": asdict(layout)}
            comparison = compare_streams({**fixture, "stream": uninterrupted}, {**fixture, "stream": resumed})
            self.assertEqual(comparison["common_batches_per_rank"], {"0": 1})
            self.assertEqual(comparison["first_mismatch"], {"batch": 2, "rank": 0, "fields": ["x", "y"]})

    def test_real_stock_sft_padding_truncation_positive_bytes_and_prefetch(self):
        short = {"ids": [0, 11, 12, 1, 40, 2], "mask": [0, 0, 0, 0, 1, 1]}
        long = {"ids": [0, 11, 12, 1, 3, 40, 40, 40, 40, 4, 5, 41, 6, 2],
                "mask": [0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 0, 0, 0, 1]}
        token_bytes = [0] * 40 + [3, 12]
        layout = Layout(8, 1, 1, 1)

        def trace(dataset, num_iterations=-1):
            def make(rank):
                return _sft_batches(dataset, SFTTokens(), token_bytes,
                                    lambda i: ("example", i), layout, rank, num_iterations, buffer_size=2)
            return trace_batches(stage="sft", layout=layout, horizon=1, max_batches=2, rank_factory=make)

        padded = trace([short] * 6)
        sample = padded["per_rank"]["0"]["horizons"]["1"]
        self.assertEqual(sample["pad_input_positions"], 2)
        self.assertEqual(sample["pad_target_positions"], 3)
        self.assertEqual(sample["loss_valid_targets"], 2)
        self.assertEqual(sample["sources"]["example"]["supervised_positive_byte_positions"], 1)
        self.assertEqual(sample["sources"]["example"]["conditioning_inputs"], 4)
        self.assertIsNone(padded["stock_sft_completed_loop_steps_inferred"])
        self.assertEqual(padded["training_comparable_through_batch"], 1)
        self.assertFalse(padded["horizons"]["1"]["beyond_stock_stop"])
        capped = trace([short] * 6, num_iterations=1)
        self.assertEqual(capped["stock_sft_completed_loop_steps_inferred"], 0)
        self.assertEqual(capped["training_comparable_through_batch"], 0)
        self.assertTrue(capped["horizons"]["1"]["beyond_stock_stop"])
        self.assertEqual(trace([short])["stock_sft_completed_loop_steps_inferred"], 0)
        fixture = {"schema_version": 1, "tool": "exposure-sft", "stage": "sft", "layout": asdict(layout)}
        active = {**fixture, "status": "ok", "stream": padded}
        stopped = {**fixture, "status": "partial", "stream": capped}
        self.assertEqual(compare_streams(active, active)["common_batches_per_rank"], {"0": 1})
        self.assertEqual(compare_streams(stopped, stopped)["result"], "diagnostic_only")
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "post-stop.json"
            path.write_text(json.dumps(stopped), encoding="utf-8")
            args = SimpleNamespace(left=path, right=path, checkpoint_meta=None, consumed_receipt=[],
                                   run_id="test", expect="match")
            self.assertEqual(_run_replay(args)["status"], "not_observed")
        sample = trace([long] * 6)["per_rank"]["0"]["horizons"]["1"]
        counts = sample["sources"]["example"]
        self.assertEqual(counts["tool_calls_partial_blocks"], 1)
        self.assertEqual(counts["supervised_targets_cropped"], 2)
        self.assertEqual(counts["assistant_ends_cropped"], 1)
        self.assertEqual(counts["supervised_bytes"], 12)
        self.assertEqual(counts["conditioning_inputs"], 4)
        self.assertEqual(counts["cropped_records"], 1)

        stock = sft_packing.sft_data_generator_bos_bestfit
        def corrupt(*args, **kwargs):
            for x, y in stock(*args, **kwargs):
                y[0, -1] = 0  # leak a padded target into the loss
                yield x, y
        with patch.object(sft_packing, "sft_data_generator_bos_bestfit", corrupt), self.assertRaisesRegex(ValueError, "shifted tokens/mask"):
            trace([short] * 6)

    def _assert_sft_staging(self, device):
        dataset = [
            {"ids": [0, 11, 12, 1, 40, 2], "mask": [0, 0, 0, 0, 1, 1]},
            {"ids": [0, 13, 1, 3, 42, 4, 5, 43, 6, 2],
             "mask": [0, 0, 0, 1, 1, 1, 0, 0, 0, 1]},
            {"ids": [0, 21, 22, 1, 50, 2], "mask": [0, 0, 0, 0, 1, 1]},
            {"ids": [0, 23, 1, 3, 52, 4, 5, 53, 6, 2],
             "mask": [0, 0, 0, 1, 1, 1, 0, 0, 0, 1]},
        ]
        state = sft_packing.SFTPackingState()
        batches = sft_packing.sft_data_generator_bos_bestfit(
            "train", dataset, SFTTokens(), seq_len=8, microbatch=2, rank=0, world_size=1,
            accumulation=2, num_iterations=2, device=device, state=state, buffer_size=1,
        )
        first = next(batches)
        self.assertEqual(asdict(state), {"last_step": False, "approx_progress": 0.25, "current_epoch": 1})
        second = next(batches)
        self.assertEqual(asdict(state), {"last_step": True, "approx_progress": 0.5, "current_epoch": 2})
        # Keep both batches alive while subsequent staging buffers can be reused.
        for _ in range(8):
            next(batches)
        for (x, y), base in ((first, 10), (second, 20)):
            self.assertEqual(x.dtype, torch.int32)
            self.assertEqual(y.dtype, torch.int64)
            self.assertEqual((x.device.type, y.device.type), (device, device))
            self.assertTrue(x.is_contiguous() and y.is_contiguous())
            self.assertEqual(x.tolist(), [[0, base + 1, base + 2, 1, base + 30, 2, 0, 0],
                                          [0, base + 3, 1, 3, base + 32, 4, 5, base + 33]])
            self.assertEqual(y.tolist(), [[-1, -1, -1, base + 30, 2, -1, -1, -1],
                                          [-1, -1, 3, base + 32, 4, -1, -1, -1]])

    def test_sft_staging_emits_contiguous_shifted_targets_on_cpu(self):
        self._assert_sft_staging("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_sft_staging_keeps_pinned_cuda_copies_valid(self):
        self._assert_sft_staging("cuda")

    def test_consumed_replay_compares_the_exact_checkpoint_prefix_of_reusable_traces(self):
        layout = Layout(4, 1, 2, 2)
        inputs_sha = "a" * 64
        inputs = {"mixture": [["example", 1]], "sources": {"example": {"fingerprint": "b" * 64}}}
        revision, run_id = "test-revision", "run"

        def tensors(rank, batch, *, change=False):
            values = torch.full((layout.microbatch, layout.seq_len), batch + rank, dtype=torch.int64)
            return values, values + (100 if change else 1)

        def emitted(last, *, changed_batch, skip_first=False, status="ok"):
            ranks = {
                str(rank): {"batch_digests": {
                    str(batch): batch_digest(*tensors(rank, batch, change=rank == 1 and batch == changed_batch),
                                             stage="base", layout=layout)
                    for batch in range(2 if skip_first and rank == 1 else 1, last + 1)
                }} for rank in range(layout.world_size)
            }
            return {"schema_version": 1, "tool": "exposure-pt", "stage": "base", "status": status,
                    "basis": "emitted", "run_id": run_id, "source_revision": revision, "layout": asdict(layout),
                    "inputs": inputs, "inputs_sha256": inputs_sha,
                    "stream": {"training_comparable_through_batch": last,
                               "stock_sft_completed_loop_steps_inferred": None, "per_rank": ranks}}

        with TemporaryDirectory() as tmp, patch("scripts.diagnostics.exposure.source_revision", return_value=revision):
            root = Path(tmp)

            def save(filename, document):
                path = root / filename
                path.write_text(json.dumps(document), encoding="utf-8")
                return path

            meta = save("meta_000001.json", {
                "step": 1, "max_seq_len": layout.seq_len, "device_batch_size": layout.microbatch,
                "batch_size": layout.microbatch * layout.world_size * layout.accumulation,
                "world_size": layout.world_size,
                "total_batch_size": layout.positions_per_step, "mixture": dict(inputs["mixture"]),
                "compute_ledger": {"stages": [
                    {"stage": "base_train", "data": {"pretrain": {"example": "b" * 64}}}]},
            })
            model = root / "model_000001.pt"
            model.write_bytes(b"fixture model")
            meta_sha = sha256(meta.read_bytes()).hexdigest()
            consumed = []
            for rank in range(layout.world_size):
                (root / f"optim_000001_rank{rank}.pt").touch()
                record = ConsumedReceipt(stage="base", rank=rank, layout=layout, start_step=0, run_id=run_id,
                                         source_revision=revision, inputs_sha256=inputs_sha)
                for batch in range(1, layout.accumulation + 1):
                    record.observe(*tensors(rank, batch))
                record.complete(1)
                consumed.append(save(f"consumed-{rank}.json", record.artifact(checkpoint_meta_sha256=meta_sha)))

            right = save("right-longer.json", emitted(4, changed_batch=None))
            left = save("left-future-divergence.json", emitted(3, changed_batch=3, status="partial"))
            args = SimpleNamespace(left=left, right=right, checkpoint_meta=meta, consumed_receipt=consumed,
                                   run_id=run_id, expect="match")
            with reject_checkpoint_reads():
                complete = _run_replay(args)
            self.assertEqual(complete["status"], "ok")
            self.assertEqual(complete["checkpoint"], {
                "step": 1, "meta_sha256": meta_sha, "model_present": True,
                "optimizer_shards_present": ["optim_000001_rank0.pt", "optim_000001_rank1.pt"],
            })
            self.assertTrue(complete["fresh_consumed_comparison"])
            self.assertEqual(complete["comparison"]["checkpoint_bounded_through_batch"], 2)
            self.assertEqual(complete["comparison"]["common_batches_per_rank"], {"0": 2, "1": 2})
            self.assertEqual(complete["comparison"]["result"], "match")

            unbound = _run_replay(SimpleNamespace(**(vars(args) | {"checkpoint_meta": None, "consumed_receipt": []})))
            self.assertEqual(unbound["status"], "failed")
            self.assertNotIn("checkpoint_bounded_through_batch", unbound["comparison"])
            self.assertEqual(unbound["comparison"]["first_mismatch"], {"batch": 3, "rank": 1, "fields": ["y"]})

            args.left = save("left-incomplete.json", emitted(3, changed_batch=3, skip_first=True))
            incomplete = _run_replay(args)
            self.assertEqual(incomplete["status"], "partial")
            self.assertFalse(incomplete["fresh_consumed_comparison"])
            self.assertEqual(incomplete["comparison"]["common_batches_per_rank"], {"0": 2, "1": 1})
            self.assertEqual(incomplete["comparison"]["result"], "match")

            args.left = save("left-prefix-divergence.json", emitted(3, changed_batch=2))
            args.expect = "difference"
            different = _run_replay(args)
            self.assertEqual(different["status"], "ok")
            self.assertTrue(different["fresh_consumed_comparison"])
            self.assertEqual(different["comparison"]["result"], "mismatch")
            self.assertEqual(different["comparison"]["first_mismatch"], {"batch": 2, "rank": 1, "fields": ["y"]})

            wrong_world = json.loads(meta.read_text(encoding="utf-8")) | {"world_size": 1}
            save(meta.name, wrong_world)
            mismatched = _run_replay(SimpleNamespace(**(vars(args) | {"left": right, "consumed_receipt": [],
                                                                      "expect": "match"})))
            self.assertEqual(mismatched["status"], "failed")
            self.assertEqual(mismatched["checkpoint_layout"]["world_size"],
                             {"trace": 2, "checkpoint": 1, "matches": False})

    def test_comparison_counts_offset_and_diagnostic_ranges_and_breaks_mismatch_ties_by_rank(self):
        layout = asdict(Layout(4, 1, 2, 1))
        match = {"x": "a" * 64, "y": "b" * 64, "mask": None}
        mismatch = dict(match, y="c" * 64)

        def emitted(indices, through, changed=None):
            return {"schema_version": 1, "tool": "exposure-pt", "stage": "base", "status": "ok",
                    "layout": layout, "inputs_sha256": "d" * 64,
                    "stream": {"training_comparable_through_batch": through,
                               "per_rank": {rank: {"batch_digests": {
                                   str(i): mismatch if i == changed else match for i in indices
                               }} for rank in ("1", "0")}}}

        left = emitted((4, 3, 2, 1), 3)
        right = emitted((6, 5, 4, 3, 2), 5, changed=3)
        result = compare_streams(left, right, through_batch=3)
        self.assertEqual(result["first_mismatch"], {"batch": 3, "rank": 0, "fields": ["y"]})
        self.assertEqual(result["common_batches_per_rank"], {"1": 2, "0": 2})
        self.assertEqual(result["left_only_batches_per_rank"], {"1": 1, "0": 1})
        self.assertEqual(result["right_only_batches_per_rank"], {"1": 0, "0": 0})
        self.assertEqual(result["common_diagnostic_only_batches_excluded_per_rank"], {"1": 1, "0": 1})
        self.assertEqual(compare_streams(left, right, through_batch=1)["result"], "diagnostic_only")
        self.assertEqual(compare_streams(left, emitted((5, 6), 6))["result"], "no_overlap")
        with self.assertRaisesRegex(ValueError, "index roster contains a gap"):
            compare_streams(left, emitted((2, 3, 5), 3), through_batch=3)
        with self.assertRaisesRegex(ValueError, "invalid batch index roster"):
            compare_streams(left, emitted((2, "03"), 3))
        right["stream"]["per_rank"]["0"]["batch_digests"]["6"] = {}
        with self.assertRaisesRegex(ValueError, "malformed tensor digest"):
            compare_streams(left, right, through_batch=3)

    def test_tensor_digest_uses_exact_little_endian_bytes_and_stage_sentinels(self):
        layout = Layout(3, 1, 1, 1)
        for stage, dtype, fmt, first in (("base", torch.int64, "q", 0), ("sft", torch.int32, "i", -1)):
            with self.subTest(stage=stage):
                x = torch.tensor([[0, 1, 256]], dtype=dtype)
                y = torch.tensor([[first, 2, 1024]], dtype=torch.int64)
                expected = {
                    "x": sha256(f'["{dtype}",[1,3]]'.encode() + b"\0" + pack(f"<3{fmt}", 0, 1, 256)).hexdigest(),
                    "y": sha256(b'["torch.int64",[1,3]]\0' + pack("<3q", first, 2, 1024)).hexdigest(),
                    "mask": sha256(b'["torch.bool",[1,3]]\0\x00\x01\x01').hexdigest() if stage == "sft" else None,
                }
                self.assertEqual(batch_digest(x, y, stage=stage, layout=layout), expected)
                with self.assertRaisesRegex(ValueError, "batch tensors must both have shape"):
                    batch_digest(x[:, :0], y[:, :0], stage=stage, layout=layout)
                with self.assertRaisesRegex(ValueError, "stock stage layout"):
                    batch_digest(x.float(), y, stage=stage, layout=layout)
                x[0, -1] = -1
                with self.assertRaisesRegex(ValueError, "invalid input token or target sentinel"):
                    batch_digest(x, y, stage=stage, layout=layout)
                x[0, -1] = 256
                y[0, -1] = first - 1
                with self.assertRaisesRegex(ValueError, "invalid input token or target sentinel"):
                    batch_digest(x, y, stage=stage, layout=layout)

    def test_immediate_tensor_digest_and_exact_all_rank_consumed_boundary(self):
        layout = Layout(3, 1, 2, 2)
        x = torch.tensor([[0, 1, 2]], dtype=torch.int32)
        y = torch.tensor([[-1, 2, 3]], dtype=torch.int64)
        one = batch_digest(x, y, stage="sft", layout=layout)
        checkpoint = {"step": 1, "meta_sha256": "b" * 64}
        receipts = []
        for rank in range(2):
            recorder = ConsumedReceipt(stage="sft", rank=rank, layout=layout, start_step=0,
                                       run_id="run", source_revision="rev", inputs_sha256="c" * 64)
            recorder.observe(x, y)
            with self.assertRaisesRegex(ValueError, "exactly one accumulation"):
                recorder.complete(1)
            x.add_(1)
            recorder.observe(x, y)
            x.sub_(1)
            recorder.complete(1)
            receipts.append(recorder.artifact(checkpoint_meta_sha256=checkpoint["meta_sha256"]))
        self.assertEqual(receipts[0]["batch_digests"]["1"], one)
        self.assertNotEqual(receipts[0]["batch_digests"]["2"]["x"], one["x"])
        exposure = {"schema_version": 1, "tool": "exposure-sft", "status": "partial", "stage": "sft",
                    "layout": asdict(layout), "run_id": "run", "source_revision": "rev", "inputs_sha256": "c" * 64,
                    "stream": {"training_comparable_through_batch": 2,
                               "per_rank": {str(i): {"batch_digests": r["batch_digests"].copy()}
                                            for i, r in enumerate(receipts)}}}
        exposure, receipts = json.loads(json.dumps([exposure, receipts], allow_nan=False))
        verified = verify_consumed(iter(receipts), exposure, checkpoint)
        self.assertEqual((verified["basis"], verified["padded_positions"]), ("consumed", 12))
        with self.assertRaisesRegex(ValueError, "cover every rank"):
            verify_consumed(receipts[:1], exposure, checkpoint)
        leaked = deepcopy(receipts)
        leaked[1]["batch_digests"]["3"] = one
        with self.assertRaisesRegex(ValueError, "possibly prefetched"):
            verify_consumed(leaked, exposure, checkpoint)
        altered = deepcopy(exposure)
        altered["stream"]["per_rank"]["1"]["batch_digests"]["2"]["mask"] = "f" * 64
        outcome = compare_streams(exposure, altered)
        self.assertEqual(outcome["first_mismatch"], {"batch": 2, "rank": 1, "fields": ["mask"]})
        with self.assertRaisesRegex(ValueError, "tensor/mask"):
            verify_consumed(receipts, altered, checkpoint)
        altered["stream"]["stock_sft_completed_loop_steps_inferred"] = 0
        with self.assertRaisesRegex(ValueError, "after the stock SFT"):
            verify_consumed(receipts, altered, checkpoint)
        with self.assertRaisesRegex(ValueError, "stock stage layout"):
            batch_digest(x.long(), y, stage="sft", layout=layout)
        y[0, 0] = -2
        with self.assertRaisesRegex(ValueError, "target sentinel"):
            batch_digest(x, y, stage="sft", layout=layout)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA pinned staging")
    def test_cuda_stages_reused_loader_buffers_before_overwrite_for_both_stages(self):
        layout = Layout(3, 1, 1, 3)
        stream = torch.cuda.Stream()
        for stage, dtype in (("base", torch.int64), ("sft", torch.int32)):
            with self.subTest(stage=stage), torch.cuda.stream(stream):
                recorder = ConsumedReceipt(stage=stage, rank=0, layout=layout, start_step=0,
                                           run_id="run", source_revision="rev", inputs_sha256="c" * 64)
                x = torch.empty((1, 3), dtype=dtype, device="cuda")
                y = torch.empty((1, 3), dtype=torch.int64, device="cuda")
                expected = {}
                for step in (1, 2):
                    for i in range(layout.accumulation):
                        k = (step - 1) * layout.accumulation + i + 1
                        cpu_x = torch.tensor([[k, k + 1, k + 2]], dtype=dtype, device="cpu")
                        cpu_y = torch.tensor([[k + 1, -1 if stage == "sft" and i % 2 else k + 2, k + 3]],
                                             dtype=torch.int64, device="cpu")
                        x.copy_(cpu_x)
                        y.copy_(cpu_y)
                        expected[str(k)] = batch_digest(cpu_x, cpu_y, stage=stage, layout=layout)
                        recorder.observe(x, y)
                        x.fill_(100)
                        y.fill_(200)
                    recorder.complete(step)
                receipt = recorder.artifact(checkpoint_meta_sha256="b" * 64)
                self.assertEqual(receipt["batch_digests"], expected)

    def test_opt_in_writer_seals_exact_checkpoint_and_stops_at_cap(self):
        with TemporaryDirectory() as tmp, patch.dict(os.environ, {"NANOCHAT_BASE_DIR": tmp}):
            root = Path(tmp)
            source = root / "data/sft/example"
            source.mkdir(parents=True)
            (source / "manifest.json").write_text(json.dumps({"fingerprint": "a" * 64}), encoding="utf-8")
            (source / "train.jsonl").write_text("{}\n", encoding="utf-8")
            tokenizer = root / "tokenizer"
            tokenizer.mkdir()
            (tokenizer / "tokenizer.pkl").write_bytes(b"fixture tokenizer")
            byte_map = tokenizer / "token_bytes.pt"
            byte_map.write_bytes(b"fixture byte map")
            checkpoint_dir = root / "checkpoint"
            checkpoint_dir.mkdir()
            meta_bytes = b'{"step": 1}\n'
            (checkpoint_dir / "meta_000001.json").write_bytes(meta_bytes)
            options = {"stage": "sft", "rank": 0, "world_size": 1, "accumulation": 1, "start_step": 0, "resolved_mixture": "example"}
            disabled = SimpleNamespace(consumed_receipts=None)
            with patch("scripts.diagnostics.exposure._read_inputs") as read_inputs:
                self.assertIsNone(open_consumed_writer(disabled, **options))
                read_inputs.assert_not_called()
            directory = root / "receipts"
            args = SimpleNamespace(consumed_receipts=directory, diagnostics_run_id="test",
                                   consumed_max_steps=1, max_seq_len=3, device_batch_size=1)
            with patch("scripts.diagnostics.exposure.source_revision", return_value="test-revision"):
                writer = open_consumed_writer(args, **options)
            x = torch.tensor([[0, 1, 2]], dtype=torch.int32)
            y = torch.tensor([[-1, 2, 3]], dtype=torch.int64)
            writer.observe(x, y)
            writer.complete(1)
            with reject_checkpoint_reads():
                with self.assertRaisesRegex(ValueError, "saved checkpoint model file is missing"):
                    writer.seal(checkpoint_dir, 1)
                (checkpoint_dir / "model_000001.pt").write_bytes(b"fixture checkpoint bytes")
                writer.seal(checkpoint_dir, 1)
            path = directory / "consumed_sft_000001_rank0.json"
            artifact = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(artifact["checkpoint_meta_sha256"], sha256(meta_bytes).hexdigest())
            self.assertEqual(artifact["batch_digests"]["1"], batch_digest(x, y, stage="sft", layout=Layout(3, 1, 1, 1)))
            self.assertEqual(artifact["source_revision"], "test-revision")
            writer.observe(None, None)  # capped: must not touch the tensors
            writer.complete(2)
            writer.seal(checkpoint_dir, 2)
            self.assertEqual(list(directory.iterdir()), [path])
            byte_map.write_bytes(b"changed byte map")
            with self.assertRaisesRegex(ValueError, "input descriptor changed"):
                writer.seal(checkpoint_dir, 1)


    def test_two_rank_save_and_receipt_write_failures_reach_both_workers(self):
        from torch import distributed as dist

        # Bounded deterministic in-process rendezvous for the actual writer code.
        # Every gather has a barrier after publishing and after all ranks read it.
        rank_state = local()
        gate = Barrier(2, timeout=5)
        mailbox = [None, None]

        def gather(outcomes, value):
            mailbox[rank_state.rank] = value
            gate.wait()
            outcomes[:] = mailbox
            gate.wait()

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "model_000001.pt").write_bytes(b"fixture model")
            (root / "meta_000001.json").write_bytes(b'{"step": 1}\n')

            def run_case(directory, save_error=None):
                args = SimpleNamespace(consumed_receipts=directory, diagnostics_run_id="test",
                                       consumed_max_steps=1, max_seq_len=3, device_batch_size=1)

                def worker(rank):
                    rank_state.rank = rank
                    writer = open_consumed_writer(args, stage="base", rank=rank, world_size=2,
                                                   accumulation=1, start_step=0, resolved_mixture=[("example", 1.0)])
                    values = torch.tensor([[0, 1, 2]], dtype=torch.int64)
                    writer.observe(values, values)
                    writer.complete(1)
                    try:
                        writer.seal(root, 1, checkpoint_save_error=save_error if rank == 1 else None)
                    except ValueError as exc:
                        return str(exc)
                    return None

                with (patch.object(dist, "is_initialized", return_value=True),
                      patch.object(dist, "get_world_size", return_value=2),
                      patch.object(dist, "get_rank", side_effect=lambda: rank_state.rank),
                      patch.object(dist, "all_gather_object", side_effect=gather),
                      patch("scripts.diagnostics.exposure._read_inputs", return_value={"fixture": 1}),
                      patch("scripts.diagnostics.exposure.source_revision", return_value="test-revision"),
                      ThreadPoolExecutor(max_workers=2) as pool):
                    futures = [pool.submit(worker, rank) for rank in range(2)]
                    errors = [future.result(timeout=15) for future in futures]
                self.assertEqual(errors[0], errors[1])
                self.assertIsNotNone(errors[0])
                self.assertIn("rank 1", errors[0])
                return errors[0]

            writes = root / "write-error"
            writes.mkdir()
            existing = writes / "consumed_base_000001_rank1.json"
            existing.write_text("previous receipt\n", encoding="utf-8")
            self.assertIn(str(existing), run_case(writes))
            self.assertEqual(existing.read_text(encoding="utf-8"), "previous receipt\n")
            saves = root / "save-error"
            shard = root / "optim_000001_rank1.pt"
            self.assertIn(str(shard), run_case(saves, OSError(f"could not save {shard}")))
            self.assertEqual(list(saves.iterdir()), [])

    def test_matched_flops_identical_prefix_does_not_hide_repeated_masked_extension(self):
        layout = Layout(8, 1, 1, 1)
        short = {"ids": [0, 11, 12, 1, 40, 2], "mask": [0, 0, 0, 0, 1, 1]}
        long = {"ids": [0, 11, 12, 12, 12, 12, 12, 12, 12], "mask": [0] * 9}
        dataset = [short, long, long, short, long, short]
        locators = [0, 1, 1, 2, 3, 4]  # repeated source row in a stock-style roster
        inputs_sha, fingerprint = "c" * 64, "d" * 64

        def make(rank, roster):
            return _sft_batches(roster, SFTTokens(), [0] * 40 + [3], lambda i: ("example", locators[i]),
                                layout, rank, buffer_size=1)

        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            def arm(tag, step, roster=dataset, *, flops=2400, descriptor=inputs_sha):
                directory = root / tag
                directory.mkdir()
                stream = trace_batches(stage="sft", layout=layout, horizon=step, max_batches=step,
                                       rank_factory=lambda rank: make(rank, roster), milestones=[1])
                artifact = {"schema_version": 1, "tool": "exposure-sft", "stage": "sft", "basis": "emitted",
                            "status": stream.pop("status"), "layout": asdict(layout), "run_id": tag,
                            "source_revision": "test-revision", "inputs_sha256": descriptor,
                            "stock_sft_num_iterations": -1, "stream": stream,
                            "inputs": {"mixture": "example", "sources": {"example": {"fingerprint": fingerprint}}}}
                trace = directory / "exposure.json"
                trace.write_text(json.dumps(artifact, allow_nan=False), encoding="utf-8")
                model_path = directory / f"model_{step:06d}.pt"
                model_path.write_bytes(tag.encode())
                meta = {"step": step, "max_seq_len": 8, "device_batch_size": 1, "batch_size": 1, "total_batch_size": 8,
                        "user_config": {"mixture": "example", "num_iterations": -1},
                        "compute_ledger": {"stages": [{"stage": "sft", "step": step, "model_tag": tag, "tokens": 8 * step,
                                                      "flops": flops, "data": {"sft": {"example": fingerprint}}}]}}
                meta_path = directory / f"meta_{step:06d}.json"
                metadata_bytes = json.dumps(meta).encode()
                meta_path.write_bytes(metadata_bytes)
                consumed = ConsumedReceipt(stage="sft", rank=0, layout=layout, start_step=0, run_id=tag,
                                           source_revision="test-revision", inputs_sha256=descriptor)
                with closing(make(0, roster)) as batches:
                    for i, (x, y, *_rest) in enumerate(islice(batches, step), 1):
                        consumed.observe(x, y)
                        consumed.complete(i)
                receipt = directory / "consumed.json"
                receipt.write_text(json.dumps(consumed.artifact(checkpoint_meta_sha256=sha256(metadata_bytes).hexdigest())),
                                   encoding="utf-8")
                return trace, meta_path, receipt

            left, lm, lr = arm("short", 1)
            right, rm, rr = arm("long", 3)
            args = SimpleNamespace(left=left, right=right, left_checkpoint_meta=lm, right_checkpoint_meta=rm,
                                   left_consumed_receipt=[], right_consumed_receipt=[], run_id="paired",
                                   flop_relative_tolerance=0.0, minimum_share_shift=0.01)
            report = _run_exposure_match(args)
            self.assertEqual(report["status"], "partial")
            self.assertEqual(report["follow_up"]["recommendation"], "verify_consumed_before_follow_up")
            args.left_consumed_receipt, args.right_consumed_receipt = [lr], [rr]
            with reject_checkpoint_reads():
                report = _run_exposure_match(args)
            self.assertEqual(report["status"], "ok")
            self.assertEqual(report["arms"]["right"]["checkpoint_id"], "sft:long:3")
            self.assertEqual(report["endpoint_evidence_scope"], "matched_to_consumed_receipts")
            self.assertEqual(report["shared_prefix"]["comparison"]["result"], "match")
            self.assertTrue(report["shared_prefix"]["complete"])
            self.assertEqual(report["shared_prefix"]["completed_step"], 1)
            self.assertEqual(report["endpoint_delta"]["padded_positions_delta"], 16)
            self.assertEqual(report["endpoint_delta"]["sft_masks"]["loss_valid_targets"]["count_delta_beyond_left_rate"], -4)
            self.assertEqual(report["extensions_from_shared_prefix"]["right"]["sources"]["example"]["repeat_placement_share"]["count_delta"], 1)
            self.assertEqual(report["follow_up"]["recommendation"], "matched_position_contrast")

            same, same_meta, same_receipt = arm("same-masks-different-charge", 1, flops=2556)
            uneven = _run_exposure_match(SimpleNamespace(**(vars(args) | {
                "right": same, "right_checkpoint_meta": same_meta, "right_consumed_receipt": [same_receipt]})))
            self.assertEqual(uneven["status"], "ok")
            self.assertFalse(uneven["matched_flops"]["within_tolerance"])
            self.assertEqual(uneven["shared_prefix"]["comparison"]["result"], "match")
            self.assertEqual(uneven["endpoint_delta"]["padded_positions_delta"], 0)
            self.assertEqual(uneven["endpoint_delta"]["sft_masks"]["loss_valid_targets"]["count_delta"], 0)
            self.assertIsNone(uneven["follow_up"]["recommendation"])
            for tag, options in (("different-charge", {"flops": 2556}),
                                 ("different-inputs", {"descriptor": "e" * 64})):
                with self.subTest(reason=tag):
                    path, metadata, capture = arm(tag, 3, **options)
                    unqualified = _run_exposure_match(SimpleNamespace(**(vars(args) | {
                        "right": path, "right_checkpoint_meta": metadata, "right_consumed_receipt": [capture]})))
                    self.assertEqual(unqualified["status"], "ok")
                    self.assertEqual(unqualified["shared_prefix"]["comparison"]["result"], "match")
                    self.assertEqual(unqualified["endpoint_delta"]["padded_positions_delta"], 16)
                    self.assertTrue(unqualified["follow_up"]["observed_shifts"])
                    self.assertIsNone(unqualified["follow_up"]["recommendation"])

            changed = {**short, "ids": [0, 11, 13, 1, 40, 2]}
            args.right, args.right_checkpoint_meta, rr = arm("changed", 3, [changed, *dataset[1:]])
            args.left_consumed_receipt, args.right_consumed_receipt = [], []
            emitted = _run_exposure_match(args)
            self.assertEqual(emitted["follow_up"]["recommendation"], "localize_emitted_prefix_divergence")
            args.left_consumed_receipt, args.right_consumed_receipt = [lr], [rr]
            diverged = _run_exposure_match(args)
            self.assertEqual(diverged["status"], "ok")  # A complete observation can record a mismatch.
            self.assertTrue(diverged["matched_flops"]["within_tolerance"])
            self.assertTrue(diverged["shared_prefix"]["complete"])
            self.assertEqual(diverged["shared_prefix"]["comparison"]["first_mismatch"],
                             {"batch": 1, "rank": 0, "fields": ["x"]})
            self.assertTrue(diverged["follow_up"]["observed_shifts"])
            self.assertEqual(diverged["follow_up"]["recommendation"], "localize_consumed_prefix_divergence")


if __name__ == "__main__":
    unittest.main()
