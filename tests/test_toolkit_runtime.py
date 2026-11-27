import json
from dataclasses import asdict
import unittest
from unittest.mock import patch

import torch

from nanochat.gpt import GPT, GPTConfig, Linear
from scripts.diagnostics.runtime import causal_pairs, probe_model, provision_model


class TinyTokenizer:
    """Controlled tokens for exercising the actual Engine calculator state machine."""
    specials = {f"<|{name}|>": i for i, name in enumerate(
        ("bos", "assistant_end", "python_start", "python_end", "output_start", "output_end"))}

    def encode_special(self, name):
        return self.specials[name]

    def get_bos_token_id(self):
        return 0

    def encode(self, text):
        return {"1+1": [6, 7, 6], "2": [8]}[text]

    def decode(self, ids):
        if ids == [6, 7, 6]:
            return "1+1"
        raise ValueError(f"unexpected test expression IDs: {ids}")


def config(**updates):
    values = asdict(GPTConfig(sequence_len=6, vocab_size=128, n_layer=2, n_head=2,
                             n_kv_head=1, n_embd=48, window_pattern="L"))
    values.update(updates)
    return values


class RuntimeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.addClassCleanup(torch.set_num_threads, old_threads)

    def test_actual_grouped_graph_and_engine_tool_termination(self):
        model = provision_model(config(), "cpu", 42)
        model.train()
        report = probe_model(model, length=6, tokenizer=TinyTokenizer())
        self.assertEqual(report["status"], "ok", report)
        self.assertTrue(model.training)
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertEqual(report["counts"]["prefill"]["sdpa_calls"][0]["q"], [1, 2, 6, 24])
        self.assertEqual(report["model"]["config"]["n_kv_head"], 1)
        self.assertEqual(report["counts"]["prefill"]["sdpa_calls"][0]["logical_query_key_pairs"], 21)
        self.assertEqual(report["parity"]["cache_shape"], [2, 1, 6, 1, 24])
        self.assertTrue(report["parity"]["ordinary"]["one_token_prompt_and_all_decode_prefixes"]["ok"])
        self.assertTrue(report["parity"]["ordinary"]["one_token_prompt_logits"]["ok"])
        self.assertEqual(report["parity"]["additional_model_paths"]["uncached_one_token"]["status"], "not_observed")
        self.assertEqual(report["parity"]["additional_model_paths"]["chunked_prefill_across_existing_prefix"]["status"], "not_observed")
        engine = report["parity"]["engine"]["scripted_tool_and_terminals"]
        self.assertEqual(engine["logical_columns"], [9, 1])
        self.assertEqual(engine["forced_columns"], 3)
        self.assertGreater(engine["physical_ragged_decode_rows"], sum(engine["logical_columns"]))
        json.dumps(report, allow_nan=False)

    def test_programmatic_injection_counts_an_additional_executed_projection(self):
        class InjectedGPT(GPT):
            def __init__(self, cfg):
                super().__init__(cfg)
                self.extra_projection = Linear(cfg.vocab_size, cfg.vocab_size, bias=False)
                self.lm_head.register_forward_hook(lambda _head, _args, out: self.extra_projection(out))

            def init_weights(self):
                super().init_weights()
                torch.nn.init.eye_(self.extra_projection.weight)

            def num_scaling_params(self):
                return {"transformer_matrices": sum(p.numel() for p in self.transformer.h.parameters()),
                        "lm_head": self.lm_head.weight.numel() + self.extra_projection.weight.numel()}

        with patch("nanochat.gpt.GPT", InjectedGPT):
            model = provision_model(config(), "cpu", 7)
        report = probe_model(model, length=4)
        self.assertEqual(report["status"], "partial", report)
        self.assertTrue(report["model"]["type"].endswith("InjectedGPT"))
        self.assertIn("extra_projection", [p["module"] for p in report["counts"]["train"]["projections"]])
        self.assertEqual(report["counts"]["train"]["unreconciled_flops"], 0)
        self.assertEqual(report["counts"]["prefill"]["unreconciled_flops"], 0)

    def test_injected_bad_cost_or_ragged_logits_fail(self):
        model = provision_model(config(), "cpu", 17)
        original = model.forward

        def corrupt_ragged(ids, targets=None, kv_cache=None, **kwargs):
            logits = original(ids, targets, kv_cache, **kwargs)
            return logits + 10 if kv_cache is not None and kv_cache.ragged else logits

        with patch.object(model, "forward", side_effect=corrupt_ragged):
            report = probe_model(model, length=4)
        self.assertEqual(report["status"], "failed")
        self.assertFalse(report["parity"]["ragged"][0]["checks"]["logits"]["ok"])
        with patch.object(model, "estimate_flops", return_value=1):
            report = probe_model(model, length=4)
        self.assertEqual(report["status"], "failed")
        self.assertFalse(report["counts"]["train"]["reconciled_within_tolerance"])

    def test_streaming_prefix_reduction_localizes_first_bad_position(self):
        model = provision_model(config(), "cpu", 9)
        original = model.forward

        def corrupt_third(ids, targets=None, kv_cache=None, **kwargs):
            result = original(ids, targets, kv_cache, **kwargs)
            if kv_cache is not None and not kv_cache.ragged and ids.shape[1] == 1 and kv_cache.get_pos() == 3:
                return result + 1
            return result

        with patch.object(model, "forward", side_effect=corrupt_third):
            report = probe_model(model, length=6)
        ordinary = report["parity"]["ordinary"]
        self.assertTrue(ordinary["one_token_prompt_logits"]["ok"])
        self.assertEqual(ordinary["one_token_prompt_and_all_decode_prefixes"]["first_mismatch_position"], 3)
        self.assertAlmostEqual(ordinary["one_token_prompt_and_all_decode_prefixes"]["max_abs"], 1, places=5)
        self.assertEqual(report["status"], "failed")

    def test_mask_check_rejects_same_number_of_wrong_keys(self):
        from nanochat import flash_attention
        from torch.nn import functional as F

        model = provision_model(config(), "cpu", 11)
        original = flash_attention._sdpa_attention

        def displaced(q, k, v, window_size, enable_gqa):
            if q.shape[-2] == k.shape[-2] == 4:
                mask = torch.ones((4, 4), dtype=torch.bool, device=q.device).tril().roll(1, dims=1)
                return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=enable_gqa)
            return original(q, k, v, window_size, enable_gqa)

        with patch.object(flash_attention, "_sdpa_attention", side_effect=displaced):
            report = probe_model(model, length=4)
        calls = report["counts"]["prefill"]["sdpa_calls"]
        self.assertEqual([call["logical_query_key_pairs"] for call in calls], [10, 10])
        self.assertTrue(all(not call["matches_independent_causal_window"] for call in calls))
        self.assertEqual(report["status"], "failed")

    def test_detects_inclusive_window_edge_and_strict_config(self):
        self.assertEqual(causal_pairs(4, -1), 10)
        self.assertEqual(causal_pairs(4, 2), 7)
        cfg = config()
        cfg.pop("n_kv_head")
        with self.assertRaisesRegex(ValueError, "exactly the resolved"):
            provision_model(cfg, "cpu", 42)
        model = provision_model(config(), "cpu", 42)
        model.window_sizes[0] = (1, 0)
        report = probe_model(model, length=6)
        self.assertEqual(report["status"], "partial", report)
        calls = report["counts"]["prefill"]["sdpa_calls"]
        self.assertEqual([call["logical_query_key_pairs"] for call in calls], [11, 21])
        self.assertEqual(report["counts"]["decode"]["sdpa_calls"][0]["k"][-2], 2)
        self.assertGreater(report["counts"]["prefill"]["shape_dense_attention_flops"],
                           report["counts"]["prefill"]["logical_attention_flops_including_current"])


if __name__ == "__main__":
    unittest.main()
