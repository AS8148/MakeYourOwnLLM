import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from scripts.diagnostics import telemetry


class TrainingTelemetryTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "metrics.jsonl"
        self.param = torch.nn.Parameter(torch.tensor([2.0, 0.0, 1.0]))
        self.optimizer = torch.optim.SGD([self.param], lr=0.5)
        self.args = argparse.Namespace(telemetry=self.path, telemetry_start=0, telemetry_steps=3,
                                       telemetry_update_elements=2, run="synthetic")

    def _open(self, *, start=0, loss_contract="cross_entropy_ignore_minus_one"):
        return telemetry.open_training_telemetry(
            self.args, stage="sft", start_index=start, optimizer=self.optimizer, device=self.param.device,
            rank=0, world_size=1, dtype=torch.float32, checkpoint_tag="fixture", loss_contract=loss_contract,
            resumed_from_step=start if start else None,
        )

    def _read(self):
        return [json.loads(line) for line in self.path.read_text().splitlines()]

    @staticmethod
    def _finish(recorder, *, scaler=False, loss=2):
        recorder.finish(step_seconds=0.5, charged_positions=24, accumulation=3,
                        scaler_enabled=scaler, last_microbatch_loss=loss, lr_multiplier=1.0)

    def test_off_by_default_opens_nothing(self):
        self.args.telemetry = None
        self.assertIsNone(self._open())
        self.assertFalse(self.path.exists())

    def test_numerator_weights_only_shifted_supervised_targets(self):
        recorder = self._open()
        self.assertTrue(recorder.begin(0))
        recorder.loss(torch.tensor(6.0), torch.tensor([[9, -1, -1, -1]]))
        recorder.loss(torch.tensor(2.0), torch.tensor([[-1, 0, 5, 6]]))
        recorder.loss(torch.tensor(float("nan")), torch.full((1, 4), -1))
        self.param.grad = torch.tensor([2.0, 0.0, 1.0])
        with patch.object(telemetry, "perf_counter", side_effect=[3, 3.125, 4, 4.25]):
            for _ in range(2):
                recorder.phase_start("input_prefetch_host")
                recorder.phase_end("input_prefetch_host")
        recorder.before_update()
        self.optimizer.step()
        self._finish(recorder)
        recorder.close()
        row, = self._read()
        self.assertEqual(row["valid_targets"], 4)
        self.assertEqual(row["empty_target_microbatches_rank_sum"], 1)
        self.assertEqual(row["status"], "partial")
        self.assertEqual(row["loss_nats_sum"], 12)
        self.assertEqual(row["loss_nats_per_target"], 3)
        self.assertEqual(row["charged_positions_per_second"], 48)
        self.assertEqual(row["supervised_positions_per_second"], 8)
        self.assertEqual(row["timing"], {"step_wall": 0.5, "input_prefetch_host": 0.375})
        self.assertIsNone(row["cuda_memory_bytes_rank_max"])
        group, = row["rank_zero_tensor_samples"]
        self.assertEqual((group["elements"], group["weight_l2"], group["delta_l2"]), (2, 2.0, 1.0))
        self.assertEqual(group["grad_zero_elements"], 1)
        self.assertEqual(group["delta_over_weight_l2"], 0.5)

    def test_resume_unknown_prior_success_and_scaler_skip(self):
        self.args.telemetry_start = 10
        self.args.diagnostics_run_id = "r"
        recorder = self._open(start=10, loss_contract=None)
        self.assertFalse(recorder.begin(9))
        scaler = torch.amp.GradScaler("cpu")
        # Exercise both real GradScaler branches; the optimizer post-hook fires only when it executes SGD.
        for index, factor in enumerate((float("inf"), 1.0), 10):
            recorder.begin(index)
            scaler.scale(self.param.sum() * factor).backward()
            scaler.unscale_(self.optimizer)
            recorder.before_update()
            scaler.step(self.optimizer)
            scaler.update()
            self.optimizer.zero_grad(set_to_none=True)
            self._finish(recorder, scaler=True)
        self.assertTrue(recorder.begin(12))
        recorder.finish_terminal()
        recorder.close()
        overflow, update, terminal = self._read()
        self.assertEqual([r["attempted_updates"] for r in (overflow, update, terminal)], [11, 12, 12])
        self.assertEqual([r["completed_updates_since_launch"] for r in (overflow, update, terminal)], [0, 1, 1])
        self.assertEqual([r["attempted_updates_since_launch"] for r in (overflow, update, terminal)], [1, 2, 2])
        self.assertEqual(update["resumed_from_step"], 10)
        self.assertEqual(overflow["optimizer_call_state"], "skipped_overflow")
        self.assertEqual(update["optimizer_call_state"], "executed")
        self.assertTrue(overflow["overflow"])
        self.assertFalse(update["overflow"])
        self.assertIsNone(update["completed_updates"])
        self.assertIsNone(update["valid_targets"])
        self.assertEqual(terminal["record_type"], "terminal")
        result = telemetry._telemetry_command(argparse.Namespace(metrics=[self.path], log=None, stage=None, run_id="r"))
        self.assertEqual(result["source_run_id"], "r")
        with self.assertRaisesRegex(ValueError, "does not match --run-id"):
            telemetry._telemetry_command(argparse.Namespace(metrics=[self.path], log=None, stage=None, run_id="other"))
        self.assertEqual(result["update_counts"], {"sampled_attempts": 2, "sampled_successful_optimizer_calls": 1,
                                                  "sampled_overflow_skips": 1})
        self.assertEqual(result["timing"]["steady_state"]["attempts"], 1)
        self.assertEqual(len(result["terminal"]), 1)

    def test_all_masked_second_rank_counts_even_when_rank_zero_loss_is_finite(self):
        recorder = self._open()
        recorder.begin(0)
        recorder.loss(torch.tensor(4.0), torch.tensor([[0, -1]]))

        def readings(values):
            local = values.tolist()
            remote = local.copy()
            remote[0] = 0.75
            remote[-3:] = [0.0, 0, 1]  # zero token loss/count, one empty microbatch
            return [local, remote]

        with patch.object(recorder, "_rank_readings", side_effect=readings):
            self._finish(recorder)
        recorder.close()
        row, = self._read()
        self.assertEqual(row["empty_target_microbatches_rank_sum"], 1)
        self.assertEqual(row["valid_targets"], 1)
        self.assertEqual(row["loss_nats_sum"], 4)
        self.assertEqual(row["charged_positions_per_second"], 32)
        self.assertEqual(row["status"], "partial")

    def test_rejects_disjoint_samples_from_distinct_launches_of_same_tag(self):
        first_path = self.path
        recorder = self._open()
        recorder.begin(0)
        self._finish(recorder)
        recorder.close()

        self.path = self.args.telemetry = first_path.with_name("other.jsonl")
        recorder = self._open()
        recorder.begin(1)
        self._finish(recorder)
        recorder.close()
        args = argparse.Namespace(metrics=[first_path, self.path], log=None, stage=None, run_id="r")
        with self.assertRaisesRegex(ValueError, "distinct telemetry launches"):
            telemetry._telemetry_command(args)

    def test_rejects_nonmeasured_rows_and_conflicting_terminal_boundaries(self):
        recorder = self._open()
        self.addCleanup(recorder.close)
        recorder.begin(0)
        self._finish(recorder)
        recorder.begin(1)
        recorder.finish_terminal()
        recorder.close()
        step, terminal = self._read()
        args = argparse.Namespace(metrics=[self.path], log=None, stage=None, run_id="r")
        for bad, error in (([dict(step, scope="derived")], "measured step or terminal"),
                           ([dict(step, record_type="unknown")], "measured step or terminal"),
                           ([step, dict(terminal, loop_index=0)], "terminal boundary"),
                           ([step, terminal, terminal], "terminal boundary")):
            self.path.write_text("".join(json.dumps(row) + "\n" for row in bad))
            with self.assertRaisesRegex(ValueError, error):
                telemetry._telemetry_command(args)

    def test_native_sft_stdout_index_and_timing_units(self):
        self.path.write_text("step 00011 (20.00%) | loss: 2.000000 | lrm: 1.00 | dt: 100.00ms | tok/sec: 5,000 | mfu: 0\n"
                             "step 00012 (20.00%) | loss: 2.000000 | lrm: 1.00 | dt: 50.00ms | tok/sec: 10,000 | mfu: 0\n")
        args = argparse.Namespace(metrics=None, log=self.path, stage="sft", run_id="r")
        result = telemetry._telemetry_command(args)
        self.assertEqual(result["status"], "partial")
        self.assertEqual([r["loop_index"] for r in result["steps"]], [10, 11])
        self.assertEqual(result["timing"]["steady_state"]["step_wall_seconds_mean"], 0.05)
        self.assertIsNone(result["timing"]["steady_state"]["charged_positions_per_second"])
        self.assertIsNone(result["steps"][1]["completed_updates"])
        args.stage = None
        with self.assertRaisesRegex(ValueError, "requires --stage"):
            telemetry._telemetry_command(args)


class ConsumedBoundaryTest(unittest.TestCase):
    def test_stock_sft_does_not_count_terminal_prefetch_and_verifies_checkpoint_binding(self):
        from dataclasses import asdict

        from nanochat.sft_packing import SFTPackingState, sft_data_generator_bos_bestfit
        from scripts.diagnostics.exposure import ConsumedReceipt, Layout, batch_digest, verify_consumed

        class Tokenizer:
            def get_bos_token_id(self):
                return 0

            def render_conversation(self, row, *, max_tokens):
                return [0, row, row + 1], [0, 0, 1]

        layout = Layout(seq_len=2, microbatch=1, world_size=1, accumulation=1)
        packing = SFTPackingState()
        loader = sft_data_generator_bos_bestfit(
            "train", [2, 4, 6], Tokenizer(), seq_len=2, microbatch=1, rank=0, world_size=1,
            accumulation=1, num_iterations=2, device="cpu", state=packing, buffer_size=1,
        )
        receipt = ConsumedReceipt(stage="sft", rank=0, layout=layout, start_step=0, run_id="synthetic",
                                  source_revision="fixture", inputs_sha256="1" * 64)
        batch = next(loader)
        self.assertFalse(packing.last_step)
        first = batch_digest(*batch, stage="sft", layout=layout)
        receipt.observe(*batch)
        with self.assertRaisesRegex(ValueError, "nonempty completed boundary"):
            receipt.artifact(checkpoint_model_sha256="2" * 64, checkpoint_meta_sha256="3" * 64)
        with self.assertRaisesRegex(ValueError, "skips a boundary"):
            receipt.complete(2)
        prefetched = next(loader)
        self.assertTrue(packing.last_step)
        receipt.complete(1)
        artifact = receipt.artifact(checkpoint_model_sha256="2" * 64, checkpoint_meta_sha256="3" * 64)
        self.assertEqual(artifact["batch_digests"], {"1": first})
        expected = {"stage": "sft", "layout": asdict(layout), "run_id": "synthetic",
                    "source_revision": "fixture", "inputs_sha256": "1" * 64,
                    "stream": {"stock_sft_completed_loop_steps_inferred": 1,
                               "training_comparable_through_batch": 1,
                               "per_rank": {"0": {"batch_digests": {
                                   "1": first, "2": batch_digest(*prefetched, stage="sft", layout=layout)}}}}}
        checkpoint = {"step": 1, "model_sha256": "2" * 64, "meta_sha256": "3" * 64}
        self.assertEqual(verify_consumed([artifact], expected, checkpoint)["padded_positions"], 2)
        with self.assertRaisesRegex(ValueError, "checkpoint boundary differs"):
            verify_consumed([artifact], expected, {**checkpoint, "meta_sha256": "4" * 64})
        artifact["batch_digests"]["2"] = expected["stream"]["per_rank"]["0"]["batch_digests"]["2"]
        with self.assertRaisesRegex(ValueError, "possibly prefetched"):
            verify_consumed([artifact], expected, checkpoint)
