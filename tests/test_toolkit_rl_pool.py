"""Exercise frozen collection and replay without real reward programs or inference."""

from contextlib import nullcontext
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from scripts.diagnostics import probes, rl_pool


class FrozenPoolTest(unittest.TestCase):
    def launch(self, **changes):
        return {"schema_version": 1, "run_id": "fixture", "source_revision": "1" * 40,
                "parent_checkpoint_id": "sft:parent:25",
                "parent_metadata_sha256": "3" * 64, "tokenizer_sha256": "4" * 64,
                "groups_per_domain": {"math": 1, "code": 1}, "device_type": "cpu",
                "data_fingerprints": {"gsm8k": "5" * 64, "tinygsm": "6" * 64, "mbpp": "7" * 64}} | changes

    def test_no_authorization_or_isolation_never_reads_inputs_or_samples(self):
        with patch.object(rl_pool.accounting, "_object", side_effect=AssertionError("input read")), \
             patch.object(rl_pool, "_execute", side_effect=AssertionError("executed")):
            with self.assertRaisesRegex(ValueError, "explicit --execute"):
                rl_pool._command(NS(execute=False, isolated_offline=True))
            with self.assertRaisesRegex(ValueError, "--isolated-offline"):
                rl_pool._command(NS(execute=True, isolated_offline=False))

    def test_requires_exact_source_pins_and_bounded_group_request(self):
        with self.assertRaisesRegex(ValueError, "exact active stock source"):
            rl_pool._launch(self.launch(data_fingerprints={"gsm8k": "5" * 64}), "fixture")
        with self.assertRaisesRegex(ValueError, "groups per domain"):
            rl_pool._launch(self.launch(groups_per_domain={"math": 5, "code": 1}), "fixture")

    def test_parent_preflight_checks_metadata_without_opening_weights(self):
        launch = self.launch()
        with tempfile.TemporaryDirectory() as directory:
            base = Path(directory)
            checkpoint, metadata = rl_pool.accounting._paths(base, launch["parent_checkpoint_id"])
            checkpoint.parent.mkdir(parents=True)
            checkpoint.write_bytes(b"synthetic checkpoint, only the stock loader may read it")
            metadata.write_bytes(b"{}")
            with patch.object(rl_pool.accounting, "_base_dir", return_value=base), \
                 patch.object(rl_pool.accounting, "_check_tokenizer", side_effect=RuntimeError("parent preflight passed")):
                with self.assertRaisesRegex(ValueError, "SHA-256 pin mismatch"):
                    rl_pool._execute(NS(), launch, {})
                launch["parent_metadata_sha256"] = rl_pool.sha256_file(metadata)
                with patch("builtins.open", side_effect=AssertionError("parent payload opened during preflight")):
                    with self.assertRaisesRegex(RuntimeError, "parent preflight passed"):
                        rl_pool._execute(NS(), launch, {})

    def draw(self, launch):
        from nanochat import rl

        def build(name, kind):
            self.assertEqual(kind, "rl")
            return [f"{name}/{i}" for i in range(12)], None

        def make_problem(source, index, conversation):
            return {"source": source, "id": f"{source}/{index}", "conversation": conversation}

        def manifest(name, kind):
            self.assertEqual(kind, "rl")
            return {"spec": rl.PROBLEM_SOURCES[name], "decontamination": {"exclude": "synthetic"},
                    "fingerprint": self.launch()["data_fingerprints"][name]}

        with patch.object(rl, "make_problem", side_effect=make_problem), \
             patch.object(rl, "excluded_problems", return_value=frozenset()):
            return rl_pool._draw(launch, rl, build, manifest, lambda _: "synthetic")

    def test_roster_uses_exact_stock_domain_seed_order_and_checks_mismatch(self):
        import random

        def first(seed):
            order = list(range(12))
            random.Random(seed).shuffle(order)
            return order[0]

        _, roster, attempts = self.draw(self.launch())
        self.assertEqual(roster, {"math": [f"gsm8k/{first(1234)}"], "code": [f"tinygsm/{first(1235)}"]})
        self.assertEqual(attempts, {"math": 1, "code": 1})
        with self.assertRaisesRegex(ValueError, "first eligible draws differ"):
            self.draw(self.launch(expected_roster=roster | {"code": ["tinygsm/different"]}))
        wrong = self.launch()
        wrong["data_fingerprints"]["mbpp"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "fingerprint differs"):
            self.draw(wrong)
        code = self.launch(groups_per_domain={"math": 0, "code": 1})
        del code["data_fingerprints"]["gsm8k"]
        _, roster, _ = self.draw(code)
        self.assertEqual(roster, {"math": [], "code": [f"tinygsm/{first(1234)}"]})

    def test_uncheckable_stream_aborts_at_diagnostic_attempt_limit(self):
        from nanochat import rl

        stream = rl.ProblemStream("math", {"gsm8k": ["fixture"]}, seed=1234)
        with patch.object(rl, "make_problem", return_value=None) as make:
            with self.assertRaisesRegex(ValueError, "too few eligible problems"):
                rl_pool._take(stream, 1)
        self.assertEqual(make.call_count, rl_pool.MAX_CANDIDATES)

    def test_stock_sampler_and_training_rows_replay_are_directly_consumable(self):
        from nanochat import rl

        selected, _, _ = self.draw(self.launch())
        special = {"assistant_end": 30, "python_end": 31, "output_start": 32, "output_end": 33}
        prompt = [8, 9]
        tokenizer = NS(encode_special=lambda key: special[key[2:-2]], render_for_completion=lambda _: prompt,
                       decode=lambda tokens: "credit" if len(tokens) == 5 else "wrong")
        completions = [[31, 32, 6, 33, 7], [32]] + [[] for _ in range(14)]
        calls = []

        def generate_multi(prompts, **flags):
            calls.append((prompts, flags))
            return [completions], [6]

        engine = NS(generate_multi=generate_multi)
        with patch.object(rl, "reward", side_effect=lambda problem, text: float(text == "credit")) as reward:
            doc = rl_pool._sample(selected, object(), tokenizer, engine, rl, lambda model, p, n, c: p + n * c, nullcontext)
        self.assertEqual(reward.call_count, 32)
        for i, ((domain, problems), (prompts, flags)) in enumerate(zip(selected.items(), calls, strict=True)):
            self.assertEqual(prompts, [prompt])
            self.assertEqual(flags, {"num_samples": 16, "max_tokens": 256, "temperature": 1.0, "top_k": 50,
                                     "seeds": [rl.rollout_seed(problems[0], i)]})
            self.assertEqual(doc["steps"][i]["domain"], domain)
            self.assertEqual(doc["steps"][i]["groups"][0]["rewards"], [1.0] + [0.0] * 15)
        doc.update(source_revision="1" * 40, checkpoint_id="sft:parent:25", metadata_sha256="3" * 64)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "frozen.json"
            path.write_bytes(rl_pool.accounting._encode(doc))
            result = probes._rl_command(NS(observations=path, log=None, metadata=None, run_id="fixture"))
        self.assertEqual((result["scope"], result["status"]), ("frozen_replay", "partial"))
        self.assertEqual((result["checkpoint_id"], result["metadata_sha256"]), ("sft:parent:25", "3" * 64))
        for domain in ("math", "code"):
            self.assertIsNone(result["domains"][domain]["positive_lr_updates"])
            self.assertEqual(result["domains"][domain]["nonzero_credit_targets"], 19)
        for step in result["steps"]:
            self.assertEqual(step["groups"][0]["policy_masked_tool_output_tokens"], 3)
            self.assertEqual(step["groups"][0]["decode_steps"], 6)
            self.assertIsNone(step["global_token_debit"])


if __name__ == "__main__":
    unittest.main()
