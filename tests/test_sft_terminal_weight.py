import argparse
import json
import os
import unittest
from contextlib import ExitStack, closing
from copy import deepcopy
from datetime import timedelta
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import ClassVar
from unittest.mock import patch

import tiktoken
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.multiprocessing import spawn

from nanochat.datapipe import PIPELINE_VERSION, doc_key
from nanochat.sft_packing import SFTPackingState
from nanochat.tokenizer import SPECIAL_TOKENS, RustBPETokenizer
from scripts.data_v1_filters import sft_partition
from scripts.data_v1_sft import ExactSFTStream, SFTExposure
from scripts.sft_selected_roster import build_sft_roster
from scripts.sft_terminal_weight import (
    add_terminal_weight_arguments,
    batch_sha256,
    load_terminal_weights,
    require_terminal_weight_agreement,
    terminal_weight_options,
    terminal_weighted_loss,
)


def _rank_agreement_worker(rank, rendezvous, first, second):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2, timeout=timedelta(seconds=10))
    try:
        require_terminal_weight_agreement(None)
        require_terminal_weight_agreement(first)
        for pins in ((first, second), (None, second), (first, None)):
            with unittest.TestCase().assertRaisesRegex(ValueError, "presence and SHA-256 must agree across all ranks"):
                require_terminal_weight_agreement(pins[rank])
        with unittest.TestCase().assertRaisesRegex(RuntimeError, "rank 1: ValueError: invalid local plan"):
            require_terminal_weight_agreement(first if rank == 0 else None,
                                              error=ValueError("invalid local plan") if rank == 1 else None)
    finally:
        dist.destroy_process_group()


def _original(question, answer):
    return {"messages": [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]}


class TerminalSFTWeightsTest(unittest.TestCase):
    layout: ClassVar[dict[str, int]] = {"seq_len": 9, "microbatch": 2, "batch_size": 8, "world_size": 2, "num_iterations": 128}
    accumulation = 2
    alias = "reviewed_tinygsm_fixture"
    mixture = f"{alias}:2"

    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.root = Path(stack.enter_context(TemporaryDirectory()))
        stack.enter_context(patch.dict(os.environ, {"NANOCHAT_BASE_DIR": str(self.root)}))
        self.tokenizer = RustBPETokenizer(tiktoken.Encoding(
            "sft-terminal-weight-fixture", pat_str=r"(?s).+",
            mergeable_ranks={bytes([i]): i for i in range(256)},
            special_tokens={name: i for i, name in enumerate(SPECIAL_TOKENS, 256)},
        ), "<|bos|>")
        tokenizer_dir = self.root / "tokenizer"
        self.tokenizer.save(tokenizer_dir)
        self.tokenizer_path = tokenizer_dir / "tokenizer.pkl"
        self.artifact = self.root / "weights.json"

        train = []
        for n in range(26 ** 4):
            question = "".join(chr(97 + (n // 26 ** k) % 26) for k in (3, 2, 1, 0))
            doc = _original(question, chr(65 + n % 26))
            if sft_partition(doc) == "train":
                train.append(doc)
                if len(train) == self.layout["batch_size"] * self.layout["num_iterations"]:
                    break
        source = self.root / "data" / "sft" / self.alias
        source.mkdir(parents=True)
        outputs = []
        for split, docs in (("train", train), ("val", [_original("distinct fitted validation question", "F")])):
            raw = b"".join(json.dumps(doc).encode() + b"\n" for doc in docs)
            filename = f"{split}.jsonl"
            (source / filename).write_bytes(raw)
            outputs.append({"file": filename, "bytes": len(raw), "content_sha256": sha256(raw).hexdigest()})
        spec = {"registry": "tinygsm"}
        fingerprint = sha256(json.dumps({"spec": spec, "version": PIPELINE_VERSION,
                                             "outputs": [(o["file"], o["content_sha256"]) for o in outputs]},
                                       sort_keys=True).encode()).hexdigest()
        (source / "manifest.json").write_text(json.dumps({
            "name": self.alias, "kind": "sft", "pipeline_version": PIPELINE_VERSION, "fingerprint": fingerprint,
            "spec": spec, "outputs": outputs, "counts": {"train": len(train), "val": 1},
        }), encoding="utf-8")
        self.rows = [[self.alias, ordinal, doc_key(doc)] for ordinal, doc in enumerate(train)]
        # The same original also occurs earlier on rank 1; only its terminal occurrence is weighted.
        self.rows[1] = self.rows[645]
        roster = self.root / "roster.json"
        pins = {self.alias: fingerprint}
        raw = json.dumps({"schema_version": 1, "source_fingerprints": pins, "rows": self.rows}).encode()
        roster.write_bytes(raw)
        roster_sha = sha256(raw).hexdigest()
        self.dataset, _, _ = build_sft_roster(self.mixture, path=roster, expected_sha256=roster_sha)
        self.addCleanup(self.dataset.tasks[0].task._file.close)

        with closing(self._stream(1)) as stream:
            for step in range(79):
                stream.read_update(step)
            other_inputs, _ = stream.read_update(79)[1]
            batches = stream.read_update(80)
        self.wrong_inputs_digest = batch_sha256(other_inputs, batches[1][1])
        selections = []
        for micro, rows in enumerate(([1], [0, 1])):
            inputs, targets = batches[micro]
            selections.append({"rank": 1, "update": 81, "micro": micro, "row_batch_sha256": batch_sha256(inputs, targets),
                                   "original_targets": int((targets != -1).sum()), "occurrences": [
                                       self._occurrence(micro, row) for row in rows
                                   ]})
        self.plan = {"schema": "sft-terminal-weight-v1", "roster_sha256": roster_sha, "source_fingerprints": pins,
                         "tokenizer_sha256": sha256(self.tokenizer_path.read_bytes()).hexdigest(), "layout": self.layout.copy(),
                         "proof_sha256": sha256(b"reviewed fixture proof receipt").hexdigest(), "batches": selections}

    def _stream(self, rank, *, tokenizer=None, exposure=None, transform=None):
        return ExactSFTStream(self.dataset, self.tokenizer if tokenizer is None else tokenizer,
                              **{k: v for k, v in self.layout.items() if k != "batch_size"},
                              rank=rank, accumulation=self.accumulation, device="cpu", state=SFTPackingState(),
                              exposure=exposure, target_transform=transform)

    def _exposure(self):
        return SFTExposure(self.dataset, seq_len=self.layout["seq_len"], microbatch=self.layout["microbatch"])

    def _occurrence(self, micro, row):
        index = 641 + 4 * micro + 2 * row  # rank 1, update 81, equal-length FIFO conversations
        alias, ordinal, key = self.rows[index]
        return {"index": index, "alias": alias, "ordinal": ordinal, "key": key, "row": row, "begin": 0,
                    "end": self.layout["seq_len"], "removed": 2, "rule": "off_integer_lattice"}

    def _load(self, plan=None):
        raw = json.dumps(self.plan if plan is None else plan).encode()
        self.artifact.write_bytes(raw)
        return load_terminal_weights(self.artifact, sha256(raw).hexdigest())

    def _bind(self, weights, **overrides):
        return weights.bind(self.dataset, **({"tokenizer_path": self.tokenizer_path, "layout": self.layout} | overrides))

    def _assert_losses(self, originals, weighted, normalizers, vocab_size):
        for micro, ((_, stock), (inputs, masked)) in enumerate(zip(originals, weighted, strict=True)):
            logits = torch.linspace(-1, 1, stock.numel() * vocab_size).reshape(*stock.shape, vocab_size).requires_grad_()

            def objective(_, labels, *, loss_reduction, logits=logits):
                return F.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=-1, reduction=loss_reduction)

            paid = terminal_weighted_loss(objective, inputs, masked, normalizers[micro])
            actual_grad, = torch.autograd.grad(paid, logits, retain_graph=True)
            if micro == 0:
                stock_grad, = torch.autograd.grad(objective(inputs, stock, loss_reduction="mean"), logits)
                torch.testing.assert_close(actual_grad[0], stock_grad[0])
                self.assertGreater(int(actual_grad[0].count_nonzero()), 0)
                torch.testing.assert_close(actual_grad[1], torch.zeros_like(actual_grad[1]))
            else:
                self.assertEqual(paid.item(), 0.0)
                torch.testing.assert_close(actual_grad, torch.zeros_like(actual_grad))

    def test_weighted_and_stock_native_streams_keep_inputs_and_original_paid_provenance(self):
        weights = self._load()
        tokenizer = self._bind(weights)
        stock_summaries, weighted_summaries = [], []
        for rank in range(2):
            stock_exposure, weighted_exposure = self._exposure(), self._exposure()
            with (closing(self._stream(rank, exposure=stock_exposure)) as stock_stream,
                  closing(self._stream(rank, tokenizer=tokenizer, exposure=weighted_exposure,
                                       transform=weights.transform)) as weighted_stream):
                for step in range(128):
                    originals, weighted = stock_stream.read_update(step), weighted_stream.read_update(step)
                    selected = rank == 1 and step == 80
                    self.assertEqual(weighted_stream.loss_normalizers, {0: 4, 1: 4} if selected else {})
                    for micro, ((stock_x, stock_y), (weighted_x, weighted_y)) in enumerate(zip(originals, weighted, strict=True)):
                        torch.testing.assert_close(weighted_x, stock_x)
                        expected = stock_y.clone() if selected else stock_y
                        if selected:
                            expected[1].fill_(-1)
                            if micro == 1:
                                expected[0].fill_(-1)
                        torch.testing.assert_close(weighted_y, expected)
                        stock_exposure.pay_batch()
                        weighted_exposure.pay_batch()
                    if selected:
                        self._assert_losses(originals, weighted, weighted_stream.loss_normalizers, tokenizer.get_vocab_size())
            stock_summaries.append(stock_exposure.rank_summary())
            weighted_summaries.append(weighted_exposure.rank_summary())
        kwargs = {"mode": "training", "mixture": self.mixture, "data_seed": None, "layout": self.layout,
                      "requested_steps": 128, "completed_steps": 128, "source_fingerprints": self.dataset.source_fingerprints}
        stock_report = stock_exposure.report(stock_summaries, **kwargs)
        weighted_report = weighted_exposure.report(weighted_summaries, **kwargs)
        self.assertEqual(stock_report["consumed"], weighted_report["consumed"])
        original = stock_report["consumed"]["assistant_targets"]
        self.assertEqual(weights.exposure_summary(original), {
            "sft_terminal_weights_sha256": weights.digest, "original_assistant_targets": original,
            "suppressed_assistant_targets": 6, "effective_assistant_targets": original - 6,
        })

    def test_rejected_second_microbatch_does_not_pay_a_partial_update(self):
        cases = [
            ("SHA-256 mismatch", {"row_batch_sha256": self.wrong_inputs_digest}, {}),
            ("original target count mismatch", {"original_targets": 5}, {}),
            ("removed target count mismatch", {}, {"removed": 1}),
            ("is not terminal", {}, {"removed": 1, "end": 8}),
        ]
        for message, batch_changes, occurrence_changes in cases:
            with self.subTest(message=message):
                plan = deepcopy(self.plan)
                plan["batches"][1].update(batch_changes)
                plan["batches"][1]["occurrences"][0].update(occurrence_changes)
                weights = self._load(plan)
                exposure = self._exposure()
                with closing(self._stream(1, tokenizer=self._bind(weights), exposure=exposure,
                                          transform=weights.transform)) as stream:
                    for step in range(80):
                        for _ in stream.read_update(step):
                            exposure.pay_batch()
                    before = exposure.rank_summary()
                    with self.assertRaisesRegex(ValueError, message):
                        for _ in stream.read_update(80):
                            exposure.pay_batch()
                    self.assertIsNone(stream.loss_normalizers)
                    self.assertEqual(exposure.rank_summary(), before)

    def test_bound_layout_source_roster_and_tokenizer_cannot_drift(self):
        for field, value, message in [
            ("source_fingerprints", {self.alias: "f" * 64}, "source fingerprints"),
            ("roster_sha256", "f" * 64, "roster SHA-256"),
            ("tokenizer_sha256", "f" * 64, "tokenizer SHA-256"),
        ]:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, message):
                self._bind(self._load(self.plan | {field: value}))
        with self.assertRaisesRegex(ValueError, "resolved training layout"):
            self._bind(self._load(), layout=self.layout | {"seq_len": 10})
        plan = deepcopy(self.plan)
        plan["batches"][0]["occurrences"][0]["ordinal"] -= 1
        with self.assertRaisesRegex(ValueError, "roster locator"):
            self._bind(self._load(plan))

    def test_rejects_ineligible_or_unpinned_artifacts(self):
        invalid_batches = (
            {"rank": True}, {"update": 80}, {"update": 128}, {"micro": 2},
            {"occurrences": [self._occurrence(0, 1) | {"index": 642}]},
            {"occurrences": [self._occurrence(0, 1) | {"rule": "model_score"}]},
            {"occurrences": [self._occurrence(0, 1) | {"raw_answer": "not a field"}]},
            {"occurrences": [self._occurrence(0, 1), self._occurrence(0, 1)]},
        )
        for changes in invalid_batches:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                self._load(self.plan | {"batches": [self.plan["batches"][0] | changes]})
        with self.assertRaisesRegex(ValueError, "unique batch coordinates and batch SHA-256"):
            first, second = self.plan["batches"]
            self._load(self.plan | {"batches": [first, second | {"row_batch_sha256": first["row_batch_sha256"]}]})
        with self.assertRaisesRegex(ValueError, "proof SHA-256"):
            self._load(self.plan | {"proof_sha256": ""})
        self._load()
        with self.assertRaisesRegex(ValueError, "differs from --sft-terminal-weights-sha256"):
            load_terminal_weights(self.artifact, "0" * 64)
        raw = self.artifact.read_bytes().replace(b'"schema":', b'"schema": "duplicate", "schema":', 1)
        self.artifact.write_bytes(raw)
        with self.assertRaisesRegex(ValueError, "duplicate object field"):
            load_terminal_weights(self.artifact, sha256(raw).hexdigest())

    def test_plan_requires_positive_selected_updates_and_a_zero_final_update(self):
        weights = self._load()
        weights.require_positive_schedule(lambda progress: 1 - progress)
        for schedule in (lambda _: 0, lambda _: 1):
            with self.assertRaisesRegex(ValueError, "positive learning rate.*exact zero"):
                weights.require_positive_schedule(schedule)

    @unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), "requires Gloo")
    def test_distributed_startup_rejects_different_valid_plans_and_mixed_presence(self):
        first = self._load()
        second = self._load(self.plan | {"batches": self.plan["batches"][:1]})
        self._bind(first)
        self._bind(second)
        spawn(_rank_agreement_worker, args=((self.root / "rank-agreement").as_uri(), first.digest, second.digest),
              nprocs=2, join=True)


class TerminalSFTWeightOptionsTest(unittest.TestCase):
    def test_flags_are_paired_and_require_native_exact_schedule(self):
        parser = argparse.ArgumentParser()
        add_terminal_weight_arguments(parser)
        parser.set_defaults(consumed_receipts=None, num_iterations=128, init_lr_frac=0.8,
                            warmup_ratio=0.0, warmdown_ratio=0.5, final_lr_frac=0)
        self.assertIsNone(terminal_weight_options(parser.parse_args([]), explicit_roster=False))
        path, pin = ["--sft-terminal-weights", "weights.json"], ["--sft-terminal-weights-sha256", "a" * 64]
        for flags in (path, pin):
            with self.assertRaisesRegex(ValueError, "supplied together"):
                terminal_weight_options(parser.parse_args(flags), explicit_roster=True)
        args = parser.parse_args(path + pin)
        with self.assertRaisesRegex(ValueError, "explicit native"):
            terminal_weight_options(args, explicit_roster=False)
        for changes in ({"train_view": "legacy"}, {"consumed_receipts": "legacy"}, {"num_iterations": 127},
                        {"final_lr_frac": 0.01}, {"warmdown_ratio": 0}, {"warmup_ratio": 0.75}, {"init_lr_frac": 0}):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                terminal_weight_options(argparse.Namespace(**(vars(args) | changes)), explicit_roster=True)
        self.assertEqual(terminal_weight_options(args, explicit_roster=True),
                         {"path": "weights.json", "expected_sha256": "a" * 64})


if __name__ == "__main__":
    unittest.main()
