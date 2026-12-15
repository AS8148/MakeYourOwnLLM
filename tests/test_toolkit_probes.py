"""Tests for `scripts/diagnostics/probes.py` (`rl-probe` and `loop-probe`)."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

from torch.nn.attention import SDPBackend, sdpa_kernel

from nanochat import rl as stock_rl
from nanochat.checkpoint_manager import save_checkpoint
from nanochat.gpt import GPT, build_model_config
from scripts.diagnostics import probes, rl_accounting


class ProbesTests(unittest.TestCase):
    def test_rl_probe_from_verified_accounting_receipt_and_digest_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            acct = {
                "schema_version": 1,
                "tool": "rl-accounting",
                "run_id": "rl-run-1",
                "status": "ok",
                "scope": rl_accounting.FULL_STREAM_SCOPE,
                "source_revision": "a" * 40,
                "checkpoint_id": "rl:w6b_rl:4",
                "metadata_sha256": "b" * 64,
                "steps": 4,
                "ledger": {"step": 4, "flops": 1000.0, "rollout_flops": 600.0},
                "trajectory_credit": {
                    "scope": rl_accounting.CREDIT_SCOPE,
                    "domains": {
                        "math": {
                            "updates": 2,
                            "positive_lr_updates": 2,
                            "valid_targets": 200,
                            "nonzero_credit_targets": 120,
                            "positive_lr_nonzero_credit_updates": 2,
                            "positive_lr_nonzero_credit_targets": 120,
                        },
                        "code": {
                            "updates": 2,
                            "positive_lr_updates": 1,
                            "valid_targets": 180,
                            "nonzero_credit_targets": 90,
                            "positive_lr_nonzero_credit_updates": 1,
                            "positive_lr_nonzero_credit_targets": 60,
                        },
                    },
                },
            }
            acct_path = root / "acct.json"
            raw = json.dumps(acct).encode("utf-8")
            acct_path.write_bytes(raw)
            digest = hashlib.sha256(raw).hexdigest()

            res = probes._rl_command(argparse.Namespace(
                run_id="rl-run-1",
                accounting=acct_path,
                accounting_sha256=digest,
                observations=None,
                log=None,
                metadata=None,
            ))
            self.assertEqual(res["status"], "ok")
            self.assertEqual(res["trajectory_credit"], "observed")
            self.assertEqual(res["domains"]["math"]["nonzero_credit_targets"], 120)
            self.assertEqual(res["domains"]["code"]["positive_lr_nonzero_credit_updates"], 1)

            # Wrong digest rejected
            with self.assertRaises(ValueError):
                probes._rl_command(argparse.Namespace(
                    run_id="rl-run-1",
                    accounting=acct_path,
                    accounting_sha256="0" * 64,
                    observations=None,
                    log=None,
                    metadata=None,
                ))

            # Ledger-only partial accounting yields partial probe receipt
            partial_acct = {
                **acct,
                "status": "partial",
                "scope": rl_accounting.LEDGER_ONLY_SCOPE,
                "trajectory_credit": {"scope": "not_observed", "domains": None},
            }
            partial_path = root / "partial.json"
            partial_path.write_text(json.dumps(partial_acct), encoding="utf-8")
            part_res = probes._rl_command(argparse.Namespace(
                run_id="rl-run-1",
                accounting=partial_path,
                accounting_sha256=None,
                observations=None,
                log=None,
                metadata=None,
            ))
            self.assertEqual(part_res["status"], "partial")
            self.assertEqual(part_res["trajectory_credit"], "not_observed")

            # Dot-traversal checkpoint_id rejected
            dot_path = root / "dot.json"
            dot_path.write_text(json.dumps({**partial_acct, "checkpoint_id": "rl:..:4"}), encoding="utf-8")
            with self.assertRaises(ValueError):
                probes._rl_command(argparse.Namespace(
                    run_id="rl-run-1", accounting=dot_path, accounting_sha256=None,
                    observations=None, log=None, metadata=None,
                ))

    def test_rl_probe_observations_log_and_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            special = {"assistant_end": 100, "python_end": 101, "output_start": 102, "output_end": 103}
            completions = [[5, 6] for _ in range(stock_rl.NUM_SAMPLES)]
            rewards = [1] + [0] * (stock_rl.NUM_SAMPLES - 1)
            obs = {
                "schema_version": 1,
                "mode": "frozen_replay",
                "world_size": 1,
                "special": special,
                "steps": [
                    {
                        "step": 1,
                        "domain": "math",
                        "groups": [
                            {
                                "id": "gsm_1",
                                "source": "gsm8k",
                                "rank": 0,
                                "prompt": [1, 2, 3],
                                "completions": completions,
                                "rewards": rewards,
                                "decode_steps": 3,
                            }
                        ],
                    }
                ],
            }
            obs_path = root / "obs.json"
            obs_path.write_text(json.dumps(obs), encoding="utf-8")
            log_path = root / "rl.log"
            log_path.write_text("Step 1 | math | mean reward 0.25 | math 100/1000 code 0/1000 tokens | 4s\n", encoding="utf-8")
            meta_path = root / "meta.json"
            meta_path.write_text(json.dumps({
                "compute_ledger": {
                    "stages": [{
                        "stage": "rl", "step": 1, "flops": 500.0, "rollout_flops": 300.0,
                        "math_tokens": 100, "code_tokens": 0, "model_tag": "w6b", "parent": "sft:w6b:10",
                    }]
                }
            }), encoding="utf-8")

            res = probes._rl_command(argparse.Namespace(
                run_id="rl-obs", accounting=None, accounting_sha256=None,
                observations=obs_path, log=log_path, metadata=meta_path,
            ))
            self.assertEqual(res["status"], "ok")
            self.assertEqual(res["domains"]["math"]["steps"], 1)
            self.assertGreater(res["domains"]["math"]["nonzero_credit_targets"], 0)
            self.assertEqual(res["ledger"]["policy_gradient_flops"], 200.0)
            self.assertEqual(len(res["native_stdout"]), 1)

    def test_loop_probe_stability_accepts_list_and_dict_examples(self) -> None:
        cfg = build_model_config(depth=2, aspect_ratio=16, head_dim=16, max_seq_len=32, vocab_size=64, mlp_type="swiglu")
        model = GPT(cfg)
        model.init_weights()
        with tempfile.TemporaryDirectory() as td, sdpa_kernel(SDPBackend.MATH):
            root = Path(td)
            ckpt_dir = root / "ckpt"
            save_checkpoint(ckpt_dir, 4, model.state_dict(), None, {"step": 4, "model_config": asdict(cfg)})
            ex_path = root / "examples.json"
            ex_path.write_text(json.dumps([[1, 2, 3, 4], {"tokens": [5, 6, 7, 8]}]), encoding="utf-8")

            res = probes._loop_command(argparse.Namespace(
                run_id="loop-1",
                checkpoint=ckpt_dir / "model_000004.pt",
                metadata=ckpt_dir / "meta_000004.json",
                examples=ex_path,
                device="cpu",
                tolerance=1e-5,
            ))
            self.assertEqual(res["status"], "ok")
            self.assertTrue(res["passed"])
            self.assertEqual(res["sequence_count"], 2)
            self.assertEqual(res["top1_agreement"], 1.0)
            self.assertEqual(res["max_abs_diff"], 0.0)


if __name__ == "__main__":
    unittest.main()
