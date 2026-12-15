import json
import unittest
from collections import Counter, defaultdict
from dataclasses import asdict
from math import log
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import torch

from nanochat.gpt import GPT, GPTConfig
from scripts.data_audit import sft_holdout as holdout
from scripts.diagnostics.rl_accounting import (
    FORMAT,
    FULL_STREAM_SCOPE,
    ISOLATION,
    _paths,
)
from tasks.eval_suite import render_mbpp_question, render_python_math_question


def conversation(prompt, answer="An answer", *, system=None):
    messages = [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]
    if system is not None:
        messages.insert(0, {"role": "system", "content": system})
    return {"messages": messages}


def candidate(i, doc, registry="gsm8k", *, truncated=False, targets=None):
    targets = [4, -1, 5] if targets is None else targets
    keys, scope = holdout._key_profile(doc)
    return holdout.Candidate("fixture", registry, i, str(i), keys, [0, *(1 if y == -1 else y for y in targets)],
                             targets, truncated, scope)


class TokenizerFixture:
    def render_conversation(self, _doc, *, max_tokens):
        return [0, 1, 4, 5][:max_tokens], [0, 0, 1, 1][:max_tokens]

    def get_bos_token_id(self):
        return 0


class SFTHoldoutTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name).resolve()
        self.cache = self.root / "cache"
        self.cache.mkdir()
        self.diagnostics = self.cache / "diagnostics" / "sft-holdout"
        self.widths = torch.tensor([0, 0, 0, 0, 2] + [0] * 27)
        self.lock = {"tokenizer_sha256": "c" * 64, "token_bytes_sha256": "e" * 64}
        self.config = GPTConfig(sequence_len=8, n_layer=2, n_head=2, n_kv_head=1, n_embd=48,
                                vocab_size=32, window_pattern="L")

    def _model(self):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            model = GPT(self.config)
            model.init_weights()
        return model.eval()

    def test_cross_alias_and_cross_pool_screen_preserves_every_overlap_kind_and_first_locator(self):
        exact = conversation("Exact matching example")
        norm = conversation("Normalize  the prompt", "Same answer")
        rendered = conversation("Solve this", "New answer", system="Policy text")
        formatted = conversation(render_python_math_question("A different number problem?"))
        rows = [candidate(i, doc) for i, doc in enumerate(
            (exact, norm, rendered, formatted, conversation("Other untouched user request")))]
        screen = holdout.Screen(rows)
        screen.observe("sft", "optional", 7, exact)
        screen.observe("sft", "optional", 21, exact)
        screen.observe("rl", "gsm8k", 9, conversation("Normalize the prompt", "Same answer"))
        screen.observe("sft", "active", 25, conversation("Policy text\n\nSolve this", "Old answer"))
        screen.observe("rl", "gsm8k", 42, conversation("A different number problem?"))
        selected, decisions = screen.choose()
        self.assertEqual(selected, [4])
        self.assertEqual(decisions[0]["matches"], {kind: {"sft/optional": 7} for kind in (
            "exact", "normalized", "conditioning", "rendered_conditioning", "task_prompt")})
        self.assertNotIn("exact", decisions[1]["matches"])
        self.assertEqual(decisions[1]["matches"]["normalized"], {"rl/gsm8k": 9})
        self.assertNotIn("conditioning", decisions[2]["matches"])
        self.assertEqual(decisions[2]["matches"]["rendered_conditioning"], {"sft/active": 25})
        self.assertEqual(decisions[3]["matches"]["task_prompt"], {"rl/gsm8k": 42})
        self.assertEqual(decisions[4]["scope"], holdout.UNKNOWN)

    def test_template_overlap_and_representation_are_transitive_but_distinct_from_identity(self):
        triangle = "A triangle has a base of 6 cm and a height of 4 cm. What is its area?"
        changed = conversation(triangle.replace("6 cm", "8 cm"), "16")
        rows = [candidate(0, conversation(triangle, "12")), candidate(1, changed),
                candidate(2, conversation(triangle.replace("cm", "inches"), "12")),
                candidate(3, conversation("How many red objects did Kim borrow?", "12"))]
        screen = holdout.Screen(rows)
        selected, decisions = screen.choose()
        self.assertEqual(selected, [0, 2, 3])
        self.assertEqual(decisions[1]["status"], "validation_family_duplicate")
        self.assertEqual(screen.choose(), (selected, decisions))
        screen.observe("rl", "gsm8k", 10, changed)
        selected, decisions = screen.choose()
        self.assertEqual(selected, [2, 3])
        self.assertEqual(set(decisions[0]["matches"]), {holdout.TEMPLATE})
        self.assertEqual(decisions[0]["status"], "training_identity")
        self.assertEqual(decisions[0]["evidence_row"], rows[1].locator)
        self.assertIn("task_identity", decisions[1]["matches"])

    def test_prompt_family_matches_across_registries_without_relying_on_reference(self):
        rooms = ("If Ada's apartment has 6 rooms and Bob's apartment has 2 times as many rooms as Ada's apartment, "
                 "then Cal's apartment has 1/3 the number of rooms as Bob's apartment. How many rooms does Cal's apartment have?")
        parity = "Is 31 an odd number or is 31 an even number?"
        remainder = "What is the remainder when 13 is divided by 5?"
        for registry, prompt, other, train_pool in (
            ("metamathqa", rooms, render_python_math_question(rooms.replace("6 rooms", "9 rooms")), "rl/tinygsm"),
            ("smoltalk", parity, parity.replace("31", "29"), "sft/focused_gsm8k"),
            ("smoltalk", remainder, "What is the remainder of 17 / 4?", "rl/gsm8k"),
        ):
            with self.subTest(prompt=prompt):
                row = candidate(0, conversation(prompt, "An unrelated response"), registry)
                screen = holdout.Screen([row])
                pool, alias = train_pool.split("/")
                screen.observe(pool, alias, 8, conversation(other, "Incorrect or differently formatted reference"))
                selected, decisions = screen.choose()
                self.assertEqual(selected, [])
                self.assertEqual(decisions[0]["scope"], holdout.STRONG)
                self.assertEqual(decisions[0]["status"], "training_template")
                self.assertEqual(decisions[0]["matches"], {holdout.TEMPLATE: {train_pool: 8}})

    def test_exact_arithmetic_expression_is_screened_without_grouping_equal_results(self):
        rows = [candidate(0, conversation("Calculate 2+3", "5"), "smoltalk"),
                candidate(1, conversation("What is 1 + 4?", "5"), "gsm8k")]
        screen = holdout.Screen(rows)
        screen.observe("rl", "gsm8k", 12, conversation("What is 2 + 3?", "A different or wrong reference"))
        selected, decisions = screen.choose()
        self.assertEqual(selected, [1])
        self.assertEqual(decisions[0]["matches"], {"task_identity": {"rl/gsm8k": 12}})
        self.assertEqual(decisions[0]["scope"], holdout.UNKNOWN)

    def test_ambiguous_mbpp_intent_does_not_equate_conflicting_tests(self):
        answer = "```python\ndef number(x):\n    return 1\n```"
        def doc(want):
            return conversation(render_mbpp_question("Write a function to count balls.", [f"assert number([]) == {want}"]), answer)
        first, second = (candidate(i, doc(i + 1), "mbpp") for i in range(2))
        selected, decisions = holdout.Screen([first, second]).choose()
        self.assertEqual(selected, [])
        self.assertEqual({d["status"] for d in decisions}, {"ambiguous_cluster"})
        self.assertEqual({kind for kind, _ in first.keys & second.keys}, {holdout.TEMPLATE, holdout.AMBIGUOUS})

    def test_context_policy_does_not_trade_truncation_for_a_duplicate_or_empty_result(self):
        doc = conversation("Example with duplicate output")
        rows = [candidate(0, doc, truncated=True), candidate(1, doc),
                candidate(2, conversation("Unsupervised after shift"), targets=[-1])]
        selected, decisions = holdout.Screen(rows).choose()
        self.assertEqual(selected, [1])
        self.assertEqual([d["status"] for d in decisions], ["context_truncated", "selected", "no_targets"])
        self.assertEqual(holdout.Screen([]).choose(), ([], []))

    def _seal(self, parent, rl):
        launch = {"schema_version": 1, "run_id": "fixed", "source_revision": "e" * 40,
                  "parent_checkpoint_id": parent[0], "output_tag": "learned", "world_size": 1,
                  "parent_metadata_sha256": parent[1],
                  "tokenizer_sha256": self.lock["tokenizer_sha256"], "budget": {"math": 2, "code": 0},
                  "data_fingerprints": {"gsm8k": "d" * 64}}
        return {"schema_version": 1, "format": FORMAT, "rank_sha256": ["f" * 64],
                "origin": {"launch": launch, "preflight_sha256": "e" * 64, "isolation": ISOLATION}, "final": rl}

    def test_terminal_rl_pair_must_use_same_tokenizer_and_screened_pool(self):
        b, d = (x * 64 for x in "bd")
        parent, rl = ["sft:parent:1", b], ["rl:learned:2", d]
        seal = self._seal(parent, rl)
        receipt = {"pins": self.lock, "inputs": {"rl": {"gsm8k": {"fingerprint": d}}}}
        self.assertEqual(holdout._bound_pair(seal, receipt), (tuple(parent), tuple(rl)))
        with self.assertRaisesRegex(ValueError, "output tag"):
            holdout._bound_pair({**seal, "final": ["rl:other:2", d]}, receipt)
        with self.assertRaisesRegex(ValueError, "screened fixed pool"):
            holdout._bound_pair(seal, {**receipt, "inputs": {"rl": {"gsm8k": {"fingerprint": b}}}})

    def test_native_loss_batches_masks_positive_byte_denominator_and_empty_group(self):
        rows = [candidate(i, conversation(f"Sample {i}"), targets=targets)
                for i, targets in enumerate(([4, -1, 5], [4, -1], [4]))]
        path = self.root / "diagnostic.jsonl"
        spec = holdout._stream(self.root, rows, path.name, 2)
        self.assertEqual(spec["batch_widths"], [3, 2])
        self.assertEqual(spec["right_padded_positions"], 2)
        groups = defaultdict(Counter)
        for row in rows:
            for group in holdout._group_names(row.alias, row.registry, row.scope):
                groups[group].update(holdout._geometry(row, self.widths.tolist()))
        groups["domain/code"] = Counter()
        receipt = {"geometry": {"context": 8, "padding_token": 0, "batch_size": 2},
                   "summary": {"diagnostic": groups}, "streams": {"diagnostic": spec}}
        calls = iter((
            ([[0, 4, 1], [0, 4, 0]], [[4, -1, 5], [4, -1, -1]], [2, 100, 6, 4, 100, 100]),
            ([[0, 0]], [[4, -1]], [8, 100]),
        ))
        model = self._model()

        def loss(x, y, *, loss_reduction):
            expect_x, expect_y, values = next(calls)
            self.assertEqual(x.tolist(), expect_x)
            self.assertEqual(y.tolist(), expect_y)
            self.assertEqual(loss_reduction, "none")
            self.assertTrue(torch.isfinite(model(x, y, loss_reduction="none")).all())
            return torch.tensor(values, dtype=torch.float32)

        result = holdout._model_losses(loss, {"diagnostic": path}, receipt, self.widths, "cpu")["diagnostic"]
        self.assertEqual(result["all"], holdout._reduce(20.0, 14.0, 4, 3, 6))
        self.assertAlmostEqual(result["all"]["bits_per_byte"], 14 / (log(2) * 6))
        self.assertIsNone(result["domain/code"]["bits_per_byte"])
        self.assertIsNone(result["domain/code"]["nats_per_target"])
        self.assertIsNone(next(calls, None))

    def _fixture_build(self, name, *, outside=None):
        def artifact(alias, train=(), val=()):
            root = self.root / alias
            root.mkdir(exist_ok=True)
            specs = {}
            for split, docs in (("train", train), ("val", val)):
                if docs:
                    filename = f"{split}.jsonl"
                    path = root / filename
                    path.write_bytes(b"".join(holdout.canonical(doc) + b"\n" for doc in docs))
                    specs[filename] = {"bytes": path.stat().st_size, "content_sha256": holdout.sha256_file(path)}
            return root, {"train": len(train), "val": len(val)}, specs, {"fingerprint": "a" * 64}

        math, optional = "example_math", holdout.OPTIONAL
        stock = conversation("A unique example in stock validation")
        exemplar = conversation("A unique example from optional code validation")
        leaky = conversation("Exact overlap across optional code and math aliases")
        sft = {math: artifact(math, train=(leaky,), val=(stock,)), optional: artifact(optional, val=(exemplar, leaky))}
        specs = {math: {"registry": "gsm8k"}, optional: {"registry": "magicoder"}}
        fixed = artifact("fixed_rl", train=(conversation("Unrelated fixed RL item"),))
        fixed[-1]["fingerprint"] = "d" * 64
        rl = {"gsm8k": fixed}
        rl_pins = {"gsm8k": (1, fixed[2]["train.jsonl"]["content_sha256"], "c" * 64)}
        prior = dict.fromkeys(holdout.PRIOR_CORRECTED, 0) | {"rows": 1}
        out = outside if outside is not None else self.diagnostics / name
        with patch.object(holdout, "_roster", return_value=(specs, [math], sft, rl, self.lock, {})), \
                patch.object(holdout, "RL_PINS", rl_pins), \
                patch.object(holdout, "_tokenizer_inputs", return_value=(TokenizerFixture(), self.widths)), \
                patch.object(holdout, "PRIOR_CORRECTED", prior):
            holdout.main(["--base-dir", str(self.cache), "--context", "4", "--batch-size", "2", "--output-dir", str(out)])
        return out

    def test_fixture_cli_freezes_contributions_and_stays_in_verified_cache(self):
        outside = self.root / "unsafe"
        with self.assertRaisesRegex(ValueError, "validation streams must stay"):
            self._fixture_build("ignored", outside=outside)
        self.assertFalse(outside.exists())
        self.diagnostics.parent.mkdir()
        target = self.root / "escapes"
        target.mkdir()
        self.diagnostics.symlink_to(target, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "validation streams must stay"):
            self._fixture_build("unsafe")
        self.assertEqual(list(target.iterdir()), [])
        self.diagnostics.unlink()
        first, second = self._fixture_build("first"), self._fixture_build("second")
        for name in ("receipt.json", *holdout.STREAM_NAMES.values()):
            self.assertEqual((first / name).read_bytes(), (second / name).read_bytes())
        receipt = json.loads((first / "receipt.json").read_bytes())
        stream = [json.loads(line) for line in (first / "diagnostic.jsonl").read_bytes().splitlines()]
        self.assertEqual([row["locator"][:2] for row in stream], [["example_math", 0], [holdout.OPTIONAL, 0]])
        self.assertEqual(receipt["coverage"][f"registry_scope/magicoder/{holdout.UNKNOWN}"]["rows"], 1)
        self.assertEqual(receipt["coverage"][f"registry_scope/mbpp/{holdout.STRONG}"]["state"], "unsupported")
        self.assertEqual(receipt["summary"]["stock_control"]["domain/code"]["rows"], 0)
        self.assertEqual(receipt["summary"]["optional_candidates"]["domain/code"]["rows"], 2)
        self.assertEqual(receipt["summary"]["screened_out"]["domain/code"]["targets"], 2)

    def test_approved_staged_alias_is_allowed_but_escaped_matching_children_are_not_opened(self):
        physical = self.root / "approved-staging" / "sft-alias"
        physical.mkdir(parents=True)
        declared = self.cache / "data" / "sft" / "fixture"
        declared.parent.mkdir(parents=True)
        declared.symlink_to(physical, target_is_directory=True)
        payload = physical / "train.jsonl"
        payload.write_bytes(holdout.canonical(conversation("Physically in the staged alias")) + b"\n")
        payload_pin = holdout.sha256_file(payload)
        spec = {"registry": "gsm8k"}
        fingerprint = holdout._fingerprint(spec, "1.1", {"train.jsonl": payload_pin})
        manifest = physical / "manifest.json"
        manifest.write_bytes(holdout.canonical({
            "name": "fixture", "kind": "sft", "spec": spec, "pipeline_version": "1.1",
            "counts": {"train": 1, "val": 0}, "fingerprint": fingerprint,
            "outputs": [{"file": "train.jsonl", "bytes": payload.stat().st_size, "content_sha256": payload_pin}],
        }))
        manifest_pin = holdout.sha256_file(manifest)
        root, counts, files, observed = holdout._manifest(self.cache, "sft", "fixture", spec, fingerprint, manifest_pin)
        self.assertEqual(root, physical)
        self.assertEqual(len(list(holdout._rows(root, counts, files, "train", observed))), 1)
        for path in (payload, manifest):
            target = self.root / path.name
            path.rename(target)
            path.symlink_to(target)
        with patch.object(holdout, "_stable_file", side_effect=AssertionError("must not open an escaped child")):
            with self.assertRaisesRegex(ValueError, "escapes its approved physical alias root"):
                next(holdout._rows(root, counts, files, "train", observed))
            with self.assertRaisesRegex(ValueError, "escapes its approved physical alias root"):
                holdout._manifest(self.cache, "sft", "fixture", spec, fingerprint, manifest_pin)

    def _checkpoint(self, identity, stages, model):
        path, meta_path = _paths(self.cache, identity)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), path)
        meta = {"model_config": asdict(self.config), "compute_ledger": {"stages": stages,
                "train_flops": sum(stage["flops"] for stage in stages)}}
        meta_path.write_bytes(holdout.canonical(meta))
        return [identity, holdout.sha256_file(meta_path)]

    def test_loss_cli_accepts_exact_sft_parent_and_rejects_inherited_rl(self):
        directory = self._fixture_build("fixed")
        receipt_path = directory / "receipt.json"
        deployment = {"stage": "sft", "step": 1, "model_tag": "parent", "uid": "a" * 32,
                      "flops": 4, "data": {"sft": {"example_math": "a" * 64}}}
        rl_stage = {"stage": "rl", "step": 2, "model_tag": "learned", "uid": "b" * 32, "flops": 4,
                    "parent": "sft:parent:1", "data": {"rl": {"gsm8k": "d" * 64}},
                    "math_tokens": 1, "code_tokens": 0, "rollout_flops": 1}
        model = self._model()
        def invoke(stages, output, *, proof_changes=None, include_rank_pins=True):
            parent = self._checkpoint("sft:parent:1", stages, model)
            rl = self._checkpoint("rl:learned:2", [*stages, rl_stage], model)
            seal_path = self.root / "seal.json"
            seal = self._seal(parent, rl)
            if not include_rank_pins:
                del seal["rank_sha256"]
            seal_path.write_bytes(holdout.canonical(seal))
            seal_sha = holdout.sha256_file(seal_path)
            launch = seal["origin"]["launch"]
            fields = ("checkpoint_id", "metadata_sha256")
            accounting = {
                "schema_version": 1, "tool": "rl-accounting", "status": "ok", "scope": FULL_STREAM_SCOPE,
                "selected_checkpoint_is_terminal": True, "terminal_checkpoint_id": rl[0], "terminal_steps": 2,
                "steps": 2, "ledger": rl_stage, "parent": dict(zip(fields, parent, strict=True)),
                "manifest_sha256": seal_sha, "preflight_sha256": "e" * 64, "isolation": ISOLATION,
                **dict(zip(fields, rl, strict=True)),
                **{k: launch[k] for k in ("tokenizer_sha256", "world_size", "run_id", "source_revision")},
            }
            accounting.update(proof_changes or {})
            accounting_path = self.root / "rl-accounting.json"
            accounting_path.write_bytes(holdout.canonical(accounting))
            with patch.object(holdout, "_tokenizer_inputs", return_value=(TokenizerFixture(), self.widths)):
                holdout.main(["--base-dir", str(self.cache), "--evaluate", str(directory), "--batch-size", "2",
                              "--receipt-sha256", holdout.sha256_file(receipt_path), "--rl-seal", str(seal_path),
                              "--rl-seal-sha256", seal_sha, "--rl-accounting", str(accounting_path),
                              "--rl-accounting-sha256", holdout.sha256_file(accounting_path), "--device", "cpu",
                              "--loss-output", str(output)])

        good = self.root / "loss.json"
        invoke([deployment], good)
        value = json.loads(good.read_bytes())
        self.assertEqual(value["native_sft_loss_eligible_aliases"], ["example_math"])
        self.assertEqual(value["rl_minus_parent"]["diagnostic"]["all"]["bits_per_byte"], 0)
        self.assertEqual(value["rl_accounting_sha256"], holdout.sha256_file(self.root / "rl-accounting.json"))
        for arm, identity in (("parent", "sft:parent:1"), ("rl", "rl:learned:2")):
            _, metadata = _paths(self.cache, identity)
            self.assertEqual(value[arm], {"checkpoint_id": identity, "metadata_sha256": holdout.sha256_file(metadata)})
        for name, changes in (
            ("unaccounted_seal", {"include_rank_pins": False}),
            ("not_terminal", {"proof_changes": {"selected_checkpoint_is_terminal": False}}),
            ("different_seal", {"proof_changes": {"manifest_sha256": "a" * 64}}),
            ("different_metadata", {"proof_changes": {"metadata_sha256": "a" * 64}}),
            ("different_parent", {"proof_changes": {"parent": {}}}),
        ):
            with self.subTest(name=name):
                destination = self.root / f"{name}.json"
                with self.assertRaisesRegex(ValueError, "rank-stream|pinned coordinator accounting"):
                    invoke([deployment], destination, **changes)
                self.assertFalse(destination.exists())
        bad = self.root / "inherited.json"
        with self.assertRaisesRegex(ValueError, "prior RL exposure"):
            invoke([{"stage": "rl", "uid": "f" * 32, "flops": 4}, deployment], bad)
        self.assertFalse(bad.exists())

    def test_checkpoint_path_replacement_during_load_is_refused(self):
        path = self.root / "model.pt"
        replacement = self.root / "replacement.pt"
        torch.save(self._model().state_dict(), path)
        torch.save({"wrong": torch.ones(1)}, replacement)
        original_load = torch.load

        def replace_then_load(handle, *args, **kwargs):
            self.assertEqual(Path(handle.name), path)
            replacement.replace(path)
            weights = original_load(handle, *args, **kwargs)
            self.assertNotIn("wrong", weights)
            return weights

        with patch.object(torch, "load", side_effect=replace_then_load), self.assertRaisesRegex(ValueError, "file changed"):
            holdout._load_model(path, asdict(self.config), torch.device("cpu"))
