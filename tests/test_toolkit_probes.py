import argparse
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar
from unittest.mock import call, patch

import torch

from scripts.diagnostics import probes

_SPECIAL = {"assistant_end": 30, "python_end": 31, "output_start": 32, "output_end": 33}


def _group(source="gsm8k", *, idx=0, rank=0, mixed=True):
    # Below-cap completions terminated after the returned tokens. Calculator outputs
    # are context, including both output delimiters; a bare output_start isn't forced.
    return {"id": f"{source}-{idx}", "source": source, "rank": rank, "prompt": [8, 9],
            "completions": [[31, 32, 6, 33, 7]] + [[32]] + [[] for _ in range(14)], "decode_steps": 6,
            "rewards": [1] + [int(not mixed)] * 15, "generation_flops": 200}


class FixedRLProbeTest(unittest.TestCase):
    def test_shifted_policy_credit_and_rank_denominator(self):
        from nanochat import rl

        rows, stats = probes._group_stats(_group(), _SPECIAL, rl)
        self.assertEqual(rows[0][1], [0, 0, 1, 0, 0, 0, 1, 1])
        self.assertEqual(rows[1][1], [0, 0, 1, 1])
        self.assertEqual(sum(row[2] for row in rows), 0.0)
        self.assertEqual(rows[0][2], 15 / 16)
        self.assertEqual(rows[1][2], -1 / 16)
        self.assertEqual(stats["valid_targets"], 19)
        self.assertEqual(stats["nonzero_credit_targets"], 19)
        self.assertEqual(stats["policy_masked_tool_output_tokens"], 3)
        self.assertEqual(stats["debit_tokens"], 54)
        self.assertEqual(stats["synthetic_assistant_end_tokens"], 16)
        layout = probes._rank_policy_layout([len(tokens) for tokens, _, _ in rows], stats["valid_targets"], rl.TRAIN_ROWS)
        self.assertEqual(layout, (112, 19))
        self.assertEqual(probes._rank_policy_layout([1], 0, 32), (0, 1))

    def test_sorting_uses_rank_local_microbatch_width_not_global_max(self):
        lengths = [5] * 16 + [3] * 32
        self.assertEqual(probes._rank_policy_layout(lengths, 128, 32), (128, 128))

    def test_reward_equals_credit_zero_even_for_all_correct(self):
        from nanochat import rl

        group = _group(mixed=False)
        _, stats = probes._group_stats(group, _SPECIAL, rl)
        self.assertEqual(stats["reward_class"], "all_correct")
        self.assertEqual(stats["nonzero_credit_targets"], 0)
        group["rewards"] = [0] * 16
        _, stats = probes._group_stats(group, _SPECIAL, rl)
        self.assertEqual(stats["reward_class"], "all_wrong")
        self.assertEqual(stats["nonzero_credit_targets"], 0)

    def test_decode_columns_must_match_engine_terminal_and_cap_rules(self):
        from nanochat import rl

        group = _group()
        group["completions"] = [[] for _ in range(16)]
        group["decode_steps"] = 200
        with self.assertRaisesRegex(ValueError, "Decode columns"):
            probes._group_stats(group, _SPECIAL, rl)
        group["decode_steps"] = 1
        _, empty = probes._group_stats(group, _SPECIAL, rl)
        self.assertEqual(empty["returned_completion_tokens"], 0)
        self.assertEqual(empty["synthetic_assistant_end_tokens"], 16)
        group["completions"][0] = [1] * rl.MAX_NEW_TOKENS
        group["decode_steps"] = rl.MAX_NEW_TOKENS
        _, capped = probes._group_stats(group, _SPECIAL, rl)
        self.assertEqual(capped["at_completion_cap"], 1)
        self.assertEqual(capped["synthetic_assistant_end_tokens"], 15)

    def test_post_debit_schedule_and_per_domain_credit_intersection(self):
        def step(index, domain, source, *, mixed):
            return {"step": index, "domain": domain, "groups": [
                _group(source, idx=i, rank=i % 2, mixed=mixed) for i in range(16)
            ]}

        doc = {"schema_version": 1, "mode": "trajectory", "special": _SPECIAL, "world_size": 2,
               "budget": {"math": 1, "code": 1000}, "initial_lrs": {"head": 0.2}, "policy_flops_per_position": 3,
               "steps": [step(1, "math", "gsm8k", mixed=False), step(2, "code", "mbpp", mixed=True),
                         step(3, "code", "tinygsm", mixed=True)]}
        # A sibling prompt keeps all rows physically active longer on rank zero.
        longer = doc["steps"][1]["groups"][0]
        longer["decode_steps"] = 7
        longer["completions"][0].append(10)
        longer["completions"][1] = []
        mode, receipts = probes._rl_observations(doc)
        summary = probes._domain_summary(receipts, [], mode)
        self.assertGreater(receipts[0]["effective_lrs"]["head"], 0)
        self.assertEqual(receipts[1]["effective_lrs"]["head"], 0)
        self.assertEqual(receipts[1]["domain_cumulative_tokens"], {"math": 864, "code": 864})
        self.assertEqual(receipts[1]["global_token_debit"], 864)
        self.assertEqual(receipts[1]["rank_loss_denominators"], {0: 152, 1: 152})
        self.assertEqual(receipts[1]["policy_gradient_flops"], 3 * receipts[1]["padded_policy_input_positions"])
        self.assertEqual(receipts[1]["generation_flops"], 3200)
        self.assertEqual(receipts[1]["unmetered_idle_prompt_row_columns"], 7 * 16)
        self.assertEqual(summary["math"]["positive_lr_updates"], 1)
        self.assertEqual(summary["math"]["nonzero_credit_targets"], 0)
        self.assertEqual(summary["code"]["updates"], 2)
        self.assertEqual(summary["code"]["positive_lr_updates"], 0)
        self.assertEqual(summary["code"]["nonzero_credit_targets"], 608)
        self.assertEqual(summary["code"]["positive_lr_nonzero_credit_updates"], 0)
        ledger = {"step": 2, "math_tokens": 864, "code_tokens": 864,
                  "rollout_flops": 6400, "policy_gradient_flops": sum(r["policy_gradient_flops"] for r in receipts[:2])}
        native_first = {"step": 1, "domain": "math", "mean_reward_rounded": 1.0,
                        "domain_cumulative_tokens_rounded": {"math": 864, "code": 0},
                        "domain_budget_rounded": doc["budget"].copy()}
        self.assertEqual(probes._check_rl_sources(receipts, [native_first], ledger, doc["budget"]), [])
        native_first["domain_budget_rounded"]["code"] *= 2
        self.assertEqual(probes._check_rl_sources(receipts, [native_first], ledger, doc["budget"]),
                         ["Trajectory budgets do not reconcile with the rounded native log"])
        ledger["code_tokens"] = 863
        self.assertEqual(probes._check_rl_sources(receipts, [], ledger, doc["budget"]),
                         ["code tokens at checkpoint do not reconcile"])
        doc["steps"][0]["groups"][0]["rewards"] = [1] + [0] * 15
        mode, receipts = probes._rl_observations(doc)
        self.assertEqual(probes._domain_summary(receipts, [], mode)["math"]["positive_lr_nonzero_credit_updates"], 1)
        doc["steps"][1]["groups"][0]["source"] = "gsm8k"
        with self.assertRaisesRegex(ValueError, "does not belong"):
            probes._rl_observations(doc)

    def test_replay_never_claims_update_or_global_denominator(self):
        doc = {"schema_version": 1, "mode": "frozen_replay", "special": _SPECIAL, "world_size": 1,
               "steps": [{"step": 67, "domain": "math", "groups": [_group()]}]}
        mode, receipts = probes._rl_observations(doc)
        row, = receipts
        self.assertIsNone(row["rank_loss_denominators"])
        self.assertEqual(row["sampled_layout_loss_denominators"], {0: 19})
        self.assertIsNone(row["lr_multiplier"])
        self.assertIsNone(probes._domain_summary(receipts, [], mode)["math"]["positive_lr_nonzero_credit_updates"])

    def test_native_log_keeps_seconds_and_unknown_exact_counts(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "stdout"
            path.write_text("Step 1 | code | mean reward 0.342 | math 0/1e+06 code 7e+03/2.4e+06 tokens | 6s\n")
            receipt = probes._rl_command(argparse.Namespace(observations=None, log=path, metadata=None, run_id="r"))
        self.assertEqual(receipt["native_stdout"][0]["elapsed_seconds_rounded"], 6)
        self.assertEqual(receipt["domains"]["code"]["native_updates_observed"], 1)
        self.assertIsNone(receipt["domains"]["code"]["positive_lr_updates"])
        self.assertIsNone(receipt["domains"]["math"]["nonzero_credit_targets"])
        self.assertEqual(receipt["status"], "partial")

    def test_accounting_binds_selected_checkpoint_and_metadata(self):
        from scripts.diagnostics.rl_accounting import LEDGER_ONLY_SCOPE

        doc = {"schema_version": 1, "tool": "rl-accounting", "run_id": "r", "status": "partial",
               "scope": LEDGER_ONLY_SCOPE, "steps": 7, "checkpoint_id": "rl:tiny:7", "metadata_sha256": "a" * 64}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "accounting.json"
            payload = json.dumps(doc).encode()
            path.write_bytes(payload)
            args = argparse.Namespace(accounting=path, accounting_sha256=hashlib.sha256(payload).hexdigest(),
                                      observations=None, log=None, metadata=None, run_id="r")
            receipt = probes._rl_command(args)
        self.assertEqual(receipt["checkpoint_id"], doc["checkpoint_id"])
        self.assertEqual(receipt["metadata_sha256"], doc["metadata_sha256"])
        self.assertNotIn("checkpoint_sha256", receipt)

    def test_metadata_only_binds_the_terminal_rl_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "meta_000007.json"
            payload = json.dumps({"compute_ledger": {"stages": [
                {"stage": "rl", "model_tag": "tiny", "step": 7, "parent": "sft:parent:4",
                 "flops": 100, "rollout_flops": 70, "math_tokens": 20, "code_tokens": 10},
            ]}}).encode()
            path.write_bytes(payload)
            args = argparse.Namespace(observations=None, log=None, metadata=path, run_id="r")
            receipt = probes._rl_command(args)

            # A frozen replay may sample from the SFT parent, not the RL ledger's checkpoint.
            args.observations = path.with_name("replay.json")
            args.observations.write_text(json.dumps({
                "schema_version": 1, "mode": "frozen_replay", "special": _SPECIAL, "world_size": 1,
                "checkpoint_id": "sft:parent:4", "metadata_sha256": "a" * 64,
                "steps": [{"step": 1, "domain": "math", "groups": [_group()]}],
            }))
            replay = probes._rl_command(args)
        self.assertEqual(receipt["checkpoint_id"], "rl:tiny:7")
        self.assertEqual(receipt["metadata_sha256"], hashlib.sha256(payload).hexdigest())
        self.assertEqual(receipt["ledger"]["policy_gradient_flops"], 30)
        self.assertEqual(replay["checkpoint_id"], "sft:parent:4")
        self.assertEqual(replay["metadata_sha256"], "a" * 64)
        self.assertEqual(replay["sources"]["metadata"]["sha256"], receipt["metadata_sha256"])


class _Loop(torch.nn.Module):
    config = SimpleNamespace(sequence_len=5, vocab_size=4)

    def __init__(self, useful=False, wrong_stock=False):
        super().__init__()
        self.useful, self.wrong_stock = useful, wrong_stock
        self.calls = []

    def forward(self, tokens):
        logits = self._logits(tokens, 2)
        if self.wrong_stock:
            # Change only conditioning positions, which NLL excludes.
            logits[0, 0, 3] += 1
        return logits

    def _logits(self, tokens, passes):
        logits = torch.zeros((*tokens.shape, 4))
        # This large change at the first target should disappear under the loss mask.
        logits[0, 0, 3] = 32 * passes
        if self.useful and passes == 2:
            logits[0, 1, 2] = 4
        return logits + passes

    def diagnostic_loop_logits(self, tokens, *, passes):
        self.calls.append((tokens.tolist(), passes))
        return probes.LoopOutput(self._logits(tokens, passes), (1.0,) * passes, 0.25 if passes == 2 else None)


class LoopProbeTest(unittest.TestCase):
    _examples: ClassVar[list[dict[str, Any]]] = [{"id": "fixed", "tokens": [0, 1, 2], "mask": [1, 0, 1]}]

    def test_marks_nonrecurrent_unknown_without_a_hook(self):
        result = probes.compare_loop(torch.nn.Identity(), self._examples, "cpu")
        self.assertEqual(result["status"], "not_observed")
        self.assertFalse(result["loop_extension"])

    def test_explicit_stock_checkpoint_is_classified_without_running_forward(self):
        from nanochat.gpt import GPT, GPTConfig
        from scripts.diagnostics.runtime import sha256_file

        with torch.device("meta"):
            stock = GPT(GPTConfig(n_layer=1))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            model_file = root / "model_000007.pt"
            model_file.write_bytes(b"model bytes")
            meta_file = root / "meta_000007.json"
            meta_file.write_bytes(b'{"step":7}')
            (root / "tokenizer").mkdir()
            tokenizer_file = root / "tokenizer" / "tokenizer.pkl"
            tokenizer_file.write_bytes(b"tokenizer bytes")
            examples_file = root / "examples.json"
            examples_file.write_text(json.dumps(self._examples))
            args = argparse.Namespace(model="base:c0:7", examples=examples_file, device="cpu", tolerance=1e-5, run_id="r")
            with (patch("nanochat.common.get_base_dir", return_value=root),
                  patch("nanochat.checkpoint_manager.checkpoint_dir_of", return_value=root) as resolve,
                  patch("scripts.diagnostics.runtime.sha256_file", wraps=sha256_file) as hash_file,
                  patch("nanochat.checkpoint_manager.build_model", return_value=(stock, None, {"step": 7})) as load):
                result = probes._loop_command(args)
                resolve.assert_called_once_with("base", "c0")
                load.assert_called_once_with(root, 7, torch.device("cpu"), phase="eval")
                self.assertEqual(hash_file.call_args_list, [call(meta_file), call(tokenizer_file)])
                load.return_value = (stock, None, {"step": 6})
                with self.assertRaisesRegex(ValueError, "metadata step"):
                    probes._loop_command(args)

                def replace_during_load(*_, **__):
                    model_file.write_bytes(b"replaced model bytes")
                    return stock, None, {"step": 7}

                load.side_effect = replace_during_load
                with self.assertRaisesRegex(ValueError, "changed while sealing"):
                    probes._loop_command(args)
            self.assertEqual(result["example_source"]["sha256"], hashlib.sha256(examples_file.read_bytes()).hexdigest())
        self.assertEqual(result["status"], "not_observed")
        self.assertEqual(result["graph_classification"], "non_recurrent")
        self.assertEqual(result["checkpoint"], {
            "stage": "base", "tag": "c0", "step": 7,
            "meta_sha256": hashlib.sha256(b'{"step":7}').hexdigest(),
            "tokenizer_sha256": hashlib.sha256(b"tokenizer bytes").hexdigest(),
        })

    def test_aligned_mask_and_functionally_no_op_second_pass(self):
        graph = _Loop()
        result = probes.compare_loop(graph, self._examples, "cpu")
        self.assertEqual(graph.calls, [([[0, 1]], 1), ([[0, 1]], 2)])
        self.assertTrue(result["two_pass_stock_parity"])
        self.assertEqual(result["valid_targets"], 1)
        self.assertEqual(result["second_pass_effect"], "no_distribution_change_within_tolerance")

    def test_mixed_target_flips_respect_shifted_nonadjacent_mask(self):
        class MixedLoop(_Loop):
            def _logits(self, tokens, passes):
                logits = torch.zeros((*tokens.shape, 4))
                if passes == 1:
                    logits[0, 0, 1] = 4  # correct → wrong
                    logits[0, 1, 2] = 4  # same change, but not supervised
                else:
                    logits[0, 2, 3] = 4  # wrong → correct
                return logits

        example = {"id": "offsets", "tokens": [0, 1, 2, 3], "mask": [0, 1, 0, 1]}
        result = probes.compare_loop(MixedLoop(), [example], "cpu")
        item, = result["examples"]
        self.assertEqual(item["id"], "offsets")
        self.assertEqual(item["valid_targets"], 2)
        self.assertEqual(item["target_mask_sha256"], hashlib.sha256(b"\x01\x00\x01").hexdigest())
        self.assertEqual((item["wrong_to_correct_targets"], item["correct_to_wrong_targets"]), (1, 1))
        self.assertEqual((result["wrong_to_correct_targets"], result["correct_to_wrong_targets"]), (1, 1))
        self.assertEqual(result["second_pass_effect"], "changed_distribution_without_material_nll_change")

    def test_detects_useful_second_pass_and_wrong_stock_path(self):
        result = probes.compare_loop(_Loop(useful=True), self._examples, "cpu")
        self.assertEqual(result["second_pass_effect"], "improved_frozen_target_nll")
        self.assertEqual(result["examples"][0]["two_pass_top1_correct"], 1)
        self.assertEqual(result["examples"][0]["one_pass_top1_correct"], 0)
        self.assertEqual(result["examples"][0]["visit_activation_rms"], [[1.0], [1.0, 1.0]])
        self.assertEqual(result["examples"][0]["second_pass_delta_rms"], 0.25)
        self.assertEqual(result["examples"][0]["logical_visits"], [None, None])
        self.assertGreater(result["examples"][0]["one_pass_seconds"], 0)
        result = probes.compare_loop(_Loop(useful=True, wrong_stock=True), self._examples, "cpu")
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["second_pass_effect"], "stock_parity_failed")

    def test_nonfinite_unscored_conditioning_positions_fail(self):
        class BrokenLoop(_Loop):
            def _logits(self, tokens, passes):
                logits = super()._logits(tokens, passes)
                if passes == 1:
                    logits[0, 0, 3] = float("-inf")
                return logits

        result = probes.compare_loop(BrokenLoop(), self._examples, "cpu")
        self.assertEqual(result["status"], "failed")
        self.assertIn("Non-finite", result["reason"])

    def test_rejects_nonfinite_optional_visit_measurement(self):
        class BrokenVisit(_Loop):
            def diagnostic_loop_logits(self, tokens, *, passes, return_metrics=False):
                self.requested_metrics = return_metrics
                return {
                    "logits": self._logits(tokens, passes),
                    "logical_visits": ({"slot": 2, "matrix_owner": 2, "output_rms": 1.0,
                                        "residual_change_rms": float("nan")},),
                }

        graph = BrokenVisit()
        result = probes.compare_loop(graph, self._examples, "cpu")
        self.assertTrue(graph.requested_metrics)
        self.assertEqual(result["status"], "failed")
        self.assertIn("visit residual-change RMS must be finite", result["reason"])
