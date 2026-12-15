"""Tests for `scripts/diagnostics/rl_accounting.py` (`rl-accounting` and `rl-freeze-pool`)."""

from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from pathlib import Path

from scripts.diagnostics import rl_accounting


class RLAccountingTests(unittest.TestCase):
    def _write_ckpt(self, root: Path, *, step: int = 3) -> tuple[Path, Path]:
        ckpt = root / f"model_{step:06d}.pt"
        ckpt.write_bytes(b"weights")
        meta = root / f"meta_{step:06d}.json"
        meta.write_text(json.dumps({
            "step": step,
            "compute_ledger": {
                "train_flops": 2.5e18,
                "stages": [{
                    "stage": "rl",
                    "model_tag": "w6b_rl",
                    "step": step,
                    "flops": 1.0e16,
                    "rollout_flops": 6.0e15,
                    "math_tokens": 2000,
                    "code_tokens": 1500,
                }],
            },
        }), encoding="utf-8")
        return ckpt, meta

    def test_audit_rl_checkpoint_partial_and_full_stream(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ckpt, meta = self._write_ckpt(root, step=3)

            # Stock ledger-only partial receipt
            partial = rl_accounting.audit_rl_checkpoint(ckpt, meta, run_id="rl-part")
            self.assertEqual(partial["status"], "partial")
            self.assertEqual(partial["scope"], rl_accounting.LEDGER_ONLY_SCOPE)
            self.assertEqual(partial["checkpoint_id"], "rl:w6b_rl:3")
            self.assertTrue(partial["stock_lineage_within_cap"])

            # Full step records stream
            records_path = root / "steps.jsonl"
            records = [
                {"domain": "math", "valid_targets": 100, "nonzero_credit_targets": 60, "lr_multiplier": 0.9},
                {"domain": "code", "valid_targets": 80, "nonzero_credit_targets": 0, "lr_multiplier": 0.5},
                {"domain": "code", "valid_targets": 90, "nonzero_credit_targets": 45, "lr_multiplier": 0.0},
            ]
            records_path.write_text("".join(json.dumps(r) + "\n" for r in records), encoding="utf-8")
            full = rl_accounting.audit_rl_checkpoint(ckpt, meta, run_id="rl-full", step_records_path=records_path)
            self.assertEqual(full["status"], "ok")
            self.assertEqual(full["scope"], rl_accounting.FULL_STREAM_SCOPE)
            credit = full["trajectory_credit"]["domains"]
            self.assertEqual(credit["math"]["positive_lr_nonzero_credit_updates"], 1)
            self.assertEqual(credit["math"]["positive_lr_nonzero_credit_targets"], 60)
            self.assertEqual(credit["code"]["updates"], 2)
            self.assertEqual(credit["code"]["positive_lr_updates"], 1)
            self.assertEqual(credit["code"]["positive_lr_nonzero_credit_updates"], 0)
            self.assertEqual(credit["code"]["nonzero_credit_targets"], 45)

            # Wrong step count fails
            bad_records = root / "bad_steps.jsonl"
            bad_records.write_text(json.dumps(records[0]) + "\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                rl_accounting.audit_rl_checkpoint(ckpt, meta, run_id="rl-bad", step_records_path=bad_records)

    def test_freeze_rl_pool_is_deterministic_and_rejects_missing_source(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            for src in ("gsm8k", "mbpp"):
                sdir = base / "data" / "rl" / src
                sdir.mkdir(parents=True)
                (sdir / "train.jsonl").write_text(
                    "".join(json.dumps({"id": f"{src}_{i}", "prompt": f"q{i}"}) + "\n" for i in range(10)),
                    encoding="utf-8",
                )

            p1 = rl_accounting._freeze_pool_command(argparse.Namespace(
                run_id="pool-1", base_dir=base, per_source=4, seed=42, sources=["gsm8k", "mbpp"],
            ))
            p2 = rl_accounting._freeze_pool_command(argparse.Namespace(
                run_id="pool-2", base_dir=base, per_source=4, seed=42, sources=["gsm8k", "mbpp"],
            ))
            self.assertEqual(p1["status"], "ok")
            self.assertEqual(p1["pool_sha256"], p2["pool_sha256"])
            self.assertEqual(p1["counts"], {"gsm8k": 4, "mbpp": 4})

            with self.assertRaises(ValueError):
                rl_accounting.freeze_rl_pool(base, per_source=4, seed=42, sources=("tinygsm",))


if __name__ == "__main__":
    unittest.main()
