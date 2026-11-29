import argparse
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from scripts.diagnostics import telemetry


class TrainingTelemetryTest(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "metrics.jsonl"
        self.param = torch.nn.Parameter(torch.tensor([2.0, 0.0, 1.0]))
        self.model = torch.nn.Module()
        self.model.register_parameter("weight", self.param)
        self.optimizer = torch.optim.SGD([self.param], lr=0.5)
        self.args = argparse.Namespace(telemetry=self.path, telemetry_start=0, telemetry_steps=3,
                                       telemetry_update_elements=2, run="synthetic")

    def _open(self, *, start=0, loss_contract="cross_entropy_ignore_minus_one", stage="sft", dtype=torch.float32):
        return telemetry.open_training_telemetry(
            self.args, stage=stage, start_index=start, optimizer=self.optimizer, model=self.model,
            device=self.param.device, rank=0, world_size=1, dtype=dtype,
            checkpoint_tag="fixture", loss_contract=loss_contract, resumed_from_step=start if start else None,
        )

    def _read(self):
        return [json.loads(line) for line in self.path.read_text().splitlines()]

    @staticmethod
    def _finish(recorder, *, scaler=False, loss=2, accumulation=3):
        recorder.finish(step_seconds=0.5, charged_positions=24, accumulation=accumulation,
                        scaler_enabled=scaler, last_microbatch_loss=loss, lr_multiplier=1.0)

    def test_off_by_default_opens_nothing(self):
        self.args.telemetry = None
        self.assertIsNone(self._open())
        self.assertFalse(self.path.exists())

    def test_native_wrappers_advertise_gradient_flag(self):
        root = Path(__file__).resolve().parents[1]
        for module in ("scripts.base_train", "scripts.chat_sft"):
            with self.subTest(module=module):
                result = subprocess.run(
                    [sys.executable, "-m", module, "--help"], cwd=root, capture_output=True, text=True,
                    env={**os.environ, "CUDA_VISIBLE_DEVICES": ""}, check=True,
                )
                self.assertIn("--telemetry-gradient-names", result.stdout)

    def test_gradient_names_are_literal_opt_in(self):
        parser = argparse.ArgumentParser()
        telemetry.add_training_arguments(parser)
        self.assertFalse(hasattr(parser.parse_args([]), "telemetry_gradient_names"))
        self.assertEqual(parser.parse_args(["--telemetry-gradient-names", "a,b"]).telemetry_gradient_names, "a,b")
        for selector in ("", "weight,", "weight, weight", "weight,weight"):
            with self.subTest(selector=selector), self.assertRaisesRegex(ValueError, "unique, nonempty exact names"):
                self.args.telemetry_gradient_names = selector
                self._open()
        self.args.telemetry_gradient_names = "wei*"
        with self.assertRaisesRegex(ValueError, "unknown model parameters"):
            self._open()
        self.args.telemetry = None
        self.args.telemetry_gradient_names = "weight"
        with self.assertRaisesRegex(ValueError, "requires --telemetry"):
            self._open()
        self.assertFalse(self.path.exists())

    def test_gradient_norms_preserve_small_and_large_finite_values(self):
        self.args.telemetry_gradient_names = "weight"
        self.args.telemetry_update_elements = 3
        recorder = self._open(loss_contract=None)
        self.addCleanup(recorder.close)
        expected = []
        for index, magnitude in enumerate((1e20, 1e-30)):
            features = self.param.new_tensor([magnitude, -magnitude, 0])
            expected.append(float(features[0]) * 2**0.5)
            self.assertTrue(recorder.begin(index))
            (self.param @ features).backward()
            recorder.before_update()
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            self._finish(recorder)
        recorder.close()
        for row, l2 in zip(self._read(), expected, strict=True):
            with self.subTest(l2=l2):
                for field in ("rank_zero_named_gradients", "rank_zero_tensor_samples"):
                    gradient, = row[field]
                    self.assertFalse(gradient["grad_absent"])
                    self.assertEqual(gradient["grad_nonfinite_elements"], 0)
                    self.assertEqual(gradient["grad_zero_elements"], 1)
                    self.assertAlmostEqual(gradient["rank_local_pre_reduce_grad_l2"] / l2, 1.0, places=12)
        self.assertAlmostEqual(self._read()[0]["rank_zero_tensor_samples"][0]["delta_l2"] / expected[0], .5)

    def test_real_accumulated_early_branch_gradients_in_both_stages(self):
        from nanochat.gpt import GPT, GPTConfig

        names = ["transformer.h.0." + suffix for suffix in (
            "attn.c_q.weight", "attn.c_v.weight", "attn.c_proj.weight", "mlp.c_fc.weight", "mlp.c_proj.weight",
        )] + ["transformer.wte.weight", "unused"]
        config = GPTConfig(sequence_len=4, vocab_size=32, n_layer=1, n_head=3, n_kv_head=3,
                           n_embd=24, window_pattern="L")
        ids = torch.tensor([[2, 5, 9, 1], [7, 3, 11, 8]])
        for stage, contract in (("base_train", "all_next_tokens"), ("sft", "cross_entropy_ignore_minus_one")):
            with self.subTest(stage=stage), torch.random.fork_rng(devices=[]), \
                    patch("nanochat.gpt.COMPUTE_DTYPE", torch.bfloat16), \
                    patch("nanochat.flash_attention.USE_FA3", False), sdpa_kernel(SDPBackend.MATH):
                torch.manual_seed(7)
                with torch.device("meta"):
                    self.model = GPT(config)
                self.model.to_empty(device="cpu")
                self.model.init_weights()
                self.model.register_parameter("unused", torch.nn.Parameter(torch.ones(2)))
                self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.5)
                self.path = self.args.telemetry = self.path.with_name(f"{stage}.jsonl")
                self.args.telemetry_gradient_names = ",".join(names)
                self.args.telemetry_steps = 2
                self.args.telemetry_update_elements = 0
                recorder = self._open(stage=stage, loss_contract=contract, dtype=torch.bfloat16)
                self.addCleanup(recorder.close)
                self.assertFalse(recorder.begin(-1))
                expected = []
                for index in range(2):
                    self.assertTrue(recorder.begin(index))
                    for x in ids.split(1):
                        y = x.roll(-1, dims=1)
                        if stage == "sft":
                            y[0, 1] = -1
                        loss = self.model(x, y)
                        recorder.loss(loss, y)
                        (loss / 2).backward()
                    expected.append([
                        (param.grad.float().norm().item(), (param.grad == 0).sum().item()) if param.grad is not None
                        else (None, None) for param in (self.model.get_parameter(name) for name in names)
                    ])
                    recorder.before_update()
                    self.optimizer.step()
                    self.model.zero_grad(set_to_none=True)
                    self._finish(recorder, loss=loss.item(), accumulation=2)
                self.assertFalse(recorder.begin(2))
                fresh, updated = self._read()
                self.assertEqual([fresh["loop_index"], updated["loop_index"]], [0, 1])
                for row, reference in zip((fresh, updated), expected):
                    gradients = row["rank_zero_named_gradients"]
                    self.assertEqual([g["name"] for g in gradients], names)
                    for g, (norm, zero) in zip(gradients, reference):
                        self.assertEqual(g["grad_absent"], norm is None)
                        if norm is None:
                            self.assertIsNone(g["rank_local_pre_reduce_grad_l2"])
                        else:
                            self.assertAlmostEqual(g["rank_local_pre_reduce_grad_l2"], norm, places=6)
                        self.assertEqual(g["grad_zero_elements"], zero)
                        self.assertEqual(g["grad_nonfinite_elements"], None if norm is None else 0)
                before = fresh["rank_zero_named_gradients"]
                after = updated["rank_zero_named_gradients"]
                for i in (0, 1, 3):  # Inputs behind zero attention/MLP outputs.
                    self.assertEqual(before[i]["grad_zero_elements"], before[i]["elements"])
                    self.assertGreater(after[i]["rank_local_pre_reduce_grad_l2"], 0)
                for i in (2, 4):  # Both zero output maps already receive gradients.
                    self.assertGreater(before[i]["rank_local_pre_reduce_grad_l2"], 0)

    def test_shared_projection_and_slot_gate_have_distinct_provenance(self):
        from nanochat.gpt import GPT, GPTConfig

        self.args.telemetry_update_elements = 0
        for mechanism, slot in (("shared_depth", 7), ("full_depth_cycle", 9)):
            with self.subTest(mechanism=mechanism), torch.device("meta"):
                self.model = GPT(GPTConfig(sequence_len=4, vocab_size=32, n_head=3, n_kv_head=3,
                                           n_embd=24, **{mechanism: True}))
                self.optimizer = torch.optim.SGD(self.model.parameters(), lr=0.5)
                self.path = self.args.telemetry = self.path.with_name(f"{mechanism}.jsonl")
                self.args.telemetry_gradient_names = f"transformer.h.{slot}.attn.c_q.weight"
                with self.assertRaisesRegex(ValueError, "unknown model parameters"):
                    self._open(loss_contract=None)
                self.args.telemetry_gradient_names = (
                    f"transformer.h.3.attn.c_q.weight,transformer.h.{slot}.attn.ve_gate.weight"
                )
                recorder = self._open(loss_contract=None)
                self.addCleanup(recorder.close)
                self.assertTrue(recorder.begin(0))
                recorder.before_update()
                self._finish(recorder)
                recorder.close()
                row, = self._read()
                projection, gate = row["rank_zero_named_gradients"]
                self.assertEqual((projection["physical_owner_layer"], projection["logical_layers"]), (3, [3, slot]))
                self.assertEqual((gate["physical_owner_layer"], gate["logical_layers"]), (slot, [slot]))
                for g in (projection, gate):
                    self.assertTrue(g["grad_absent"])
                    self.assertIsNone(g["grad_zero_elements"])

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
        self.assertNotIn("rank_zero_named_gradients", row)
        self.assertEqual((group["elements"], group["weight_l2"], group["delta_l2"]), (2, 2.0, 1.0))
        self.assertEqual(group["grad_zero_elements"], 1)
        self.assertEqual(group["delta_over_weight_l2"], 0.5)

    def test_loss_weighting_preserves_finite_means_with_large_numerators(self):
        for contract, targets in (("all_next_tokens", [[0, 1, 2, 3]]),
                                  ("cross_entropy_ignore_minus_one", [[0, -1, 2, 3]])):
            with self.subTest(contract=contract):
                self.path = self.args.telemetry = self.path.with_name(f"{contract}.jsonl")
                recorder = self._open(loss_contract=contract)
                self.addCleanup(recorder.close)
                recorder.begin(0)
                mean = torch.tensor(2e38, dtype=torch.float32)
                y = torch.tensor(targets)
                recorder.loss(mean, y)
                self._finish(recorder, loss=mean.item())
                recorder.close()
                row, = self._read()
                count = (y != -1).sum().item()
                self.assertEqual(row["status"], "ok")
                self.assertEqual(row["valid_targets"], count)
                self.assertEqual(row["loss_nats_sum"], mean.item() * count)
                self.assertEqual(row["loss_nats_per_target"], mean.item())

    def test_resume_unknown_prior_success_and_scaler_skip(self):
        self.args.telemetry_start = 10
        self.args.diagnostics_run_id = "r"
        self.args.telemetry_gradient_names = "weight"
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
        invalid, valid = (r["rank_zero_named_gradients"][0] for r in (overflow, update))
        self.assertFalse(invalid["grad_absent"])
        self.assertEqual(invalid["grad_nonfinite_elements"], 3)
        self.assertIsNone(invalid["rank_local_pre_reduce_grad_l2"])
        self.assertEqual(valid["grad_nonfinite_elements"], 0)
        self.assertAlmostEqual(valid["rank_local_pre_reduce_grad_l2"], 3**0.5, places=6)
        self.assertNotIn("rank_zero_named_gradients", terminal)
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
