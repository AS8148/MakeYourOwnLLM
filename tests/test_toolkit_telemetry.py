"""Tests for `scripts/diagnostics/telemetry.py`."""

from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from pathlib import Path

import torch

from scripts import base_train, chat_sft
from scripts.diagnostics import telemetry


class TelemetryTests(unittest.TestCase):
    def test_in_process_training_parsers_register_telemetry_flags(self) -> None:
        for builder, req in (
            (base_train.build_arg_parser, ["--num-iterations", "10"]),
            (chat_sft.build_arg_parser, ["--num-iterations", "10"]),
        ):
            args = builder().parse_args([
                *req,
                "--telemetry", "trace.jsonl",
                "--telemetry-start", "2",
                "--telemetry-steps", "5",
                "--telemetry-update-elements", "8",
                "--telemetry-gradient-names", "lm_head.weight",
            ])
            self.assertEqual(args.telemetry, "trace.jsonl")
            self.assertEqual(args.telemetry_start, 2)
            self.assertEqual(args.telemetry_steps, 5)
            self.assertEqual(args.telemetry_update_elements, 8)
            self.assertEqual(args.telemetry_gradient_names, "lm_head.weight")

    def test_recorder_off_by_default_and_named_gradients_and_summary(self) -> None:
        model = torch.nn.Linear(4, 3, bias=False)
        opt = torch.optim.SGD(model.parameters(), lr=0.1)

        # Off by default
        off_args = argparse.Namespace(
            telemetry=None, telemetry_start=0, telemetry_steps=5, telemetry_update_elements=0, run="off",
        )
        self.assertIsNone(telemetry.open_training_telemetry(
            off_args, stage="base", start_index=0, optimizer=opt, model=model,
            device=torch.device("cpu"), rank=0, world_size=1, dtype=torch.float32,
            checkpoint_tag="t", loss_contract="all_next_tokens",
        ))

        # Gradient names without --telemetry rejected
        bad_args = argparse.Namespace(
            telemetry=None, telemetry_start=0, telemetry_steps=5, telemetry_update_elements=0,
            telemetry_gradient_names="weight", run="bad",
        )
        with self.assertRaises(ValueError):
            telemetry.open_training_telemetry(
                bad_args, stage="base", start_index=0, optimizer=opt, model=model,
                device=torch.device("cpu"), rank=0, world_size=1, dtype=torch.float32,
                checkpoint_tag="t", loss_contract="all_next_tokens",
            )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            jsonl_path = root / "steps.jsonl"
            on_args = argparse.Namespace(
                telemetry=str(jsonl_path),
                telemetry_start=0,
                telemetry_steps=2,
                telemetry_update_elements=4,
                telemetry_gradient_names="weight",
                run="run-42",
                device_batch_size=2,
                max_seq_len=16,
            )
            rec = telemetry.open_training_telemetry(
                on_args, stage="base", start_index=0, optimizer=opt, model=model,
                device=torch.device("cpu"), rank=0, world_size=1, dtype=torch.float32,
                checkpoint_tag="w6b", loss_contract="all_next_tokens",
            )
            assert rec is not None
            try:
                self.assertTrue(rec.begin(0))
                rec.phase_start("forward")
                loss = model(torch.ones(2, 4)).pow(2).mean()
                loss.backward()
                rec.phase_end("forward")
                rec.loss(loss, torch.zeros(2, 4, dtype=torch.long))
                rec.before_update()
                opt.step()
                rec.finish(step_seconds=0.05, charged_positions=8, accumulation=1, grad_norm=1.2, lr_multiplier=1.0)
                rec.finish_terminal(loop_index=1, elapsed_seconds=0.1, extra={"done": True})
            finally:
                rec.close()

            rows = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(rows), 2)
            step_row, term_row = rows
            self.assertEqual(step_row["record_type"], "step")
            self.assertEqual(step_row["run_id"], "run-42")
            self.assertTrue(step_row["step_completed"])
            self.assertFalse(step_row["scaler_skipped"])
            self.assertEqual(step_row["named_gradients"][0]["name"], "weight")
            self.assertGreater(step_row["named_gradients"][0]["rank_local_pre_reduce_grad_l2"], 0.0)
            self.assertEqual(len(step_row["updates"]), 1)
            self.assertGreater(step_row["updates"][0]["update_norm"], 0.0)
            self.assertEqual(term_row["record_type"], "terminal")

            # Summarize command on both JSONL and stdout log
            log_path = root / "train.log"
            log_path.write_text("step 00001/00010 | loss: 2.345\nstep 00002/00010 | loss: 2.100\n", encoding="utf-8")
            summary = telemetry._summarize_telemetry_command(argparse.Namespace(
                run_id="sum-1", jsonl=jsonl_path, stdout_log=log_path,
            ))
            self.assertEqual(summary["status"], "ok")
            self.assertEqual(summary["step_record_count"], 1)
            self.assertEqual(summary["stdout_step_count"], 2)
            self.assertEqual(summary["scaler_skip_count"], 0)
            self.assertEqual(summary["nonfinite_loss_count"], 0)

            nan_log = root / "nan.log"
            nan_log.write_text("step 00001/00010 | loss: nan\nstep 00002/00010 | loss: inf\n", encoding="utf-8")
            nan_summary = telemetry._summarize_telemetry_command(argparse.Namespace(
                run_id="sum-nan", jsonl=None, stdout_log=nan_log,
            ))
            self.assertEqual(nan_summary["status"], "failed")
            self.assertEqual(nan_summary["nonfinite_loss_count"], 2)


if __name__ == "__main__":
    unittest.main()
