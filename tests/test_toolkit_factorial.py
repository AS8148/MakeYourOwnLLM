"""Exercise the four-arm comparison on synthetic archives without running a scorer or trainer."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts import experiment
from scripts.diagnostics import decision, factorial, release
from scripts.diagnostics.__main__ import main
from tests import test_toolkit_decision as fixtures


INTERACTION = "(C7-C3)-(C4-C0)"
REVISION = "b" * 40


def _digest(data):
    return sha256(data.encode()).hexdigest()


class JointInteractionTest(unittest.TestCase):
    def test_nonzero_pair_effects_and_common_item_covariance(self):
        membership = {s: list(range(12)) for s in decision.SUBSETS}

        def rows(c7):
            return {role: {(s, i): {"correct": outcome(i)} for s, ids in membership.items() for i in reversed(ids)}
                    for role, outcome in zip(factorial._ARMS, (lambda _: False, lambda _: False, lambda i: i < 6, c7))}

        correlated = rows(lambda i: i < 6)
        uncorrelated = rows(lambda i: i % 2 == 0)
        same, _ = factorial._statistics(membership, {42: correlated, 137: correlated})
        mixed, separate = factorial._statistics(membership, {42: uncorrelated, 137: uncorrelated})
        for name in ("C4-C0", "C7-C3"):
            self.assertEqual(same[name]["macro"]["exact_delta"], [1, 2])
            self.assertEqual(mixed[name]["macro"]["exact_delta"], [1, 2])
        self.assertEqual(same[INTERACTION]["macro"], {"delta": 0.0, "exact_delta": [0, 1], "item_interval_95": [0, 0]})
        low, high = mixed[INTERACTION]["macro"]["item_interval_95"]
        self.assertLess(low, -0.1)
        self.assertGreater(high, 0.1)
        self.assertEqual(mixed[INTERACTION]["macro"], factorial._statistics(membership, {42: uncorrelated})[0][INTERACTION]["macro"])
        self.assertEqual(separate[42][INTERACTION]["macro"]["exact_delta"], [0, 1])

    def test_exact_estimand_is_macro_not_pooled_item_mean(self):
        membership = {s: list(range(n)) for s, n in zip(decision.SUBSETS, (2, 3, 4, 7))}
        first = next(iter(membership))
        empty = {(s, i): {"correct": False} for s, ids in membership.items() for i in ids}
        one = empty | {(first, 0): {"correct": True}}
        base = {role: empty for role in factorial._ARMS}
        with patch.object(decision, "DRAW_COUNT", 100):
            pooled, seeds = factorial._statistics(membership, {42: base | {"C7": one}, 137: base})
        self.assertEqual(seeds[42][INTERACTION]["macro"]["exact_delta"], [1, 8])
        self.assertEqual(pooled[INTERACTION]["macro"]["exact_delta"], [1, 16])


class FactorialEvidenceTest(unittest.TestCase):
    _fixture_panels = fixtures.DecisionTests._fixture_panels
    _arm = fixtures.DecisionTests._arm
    _row = fixtures.DecisionTests._row

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self._fixture_panels(self.root, (8, 8, 8, 8))
        # Use the real graph and control resolver with pins for the
        # fixture's tokenizer blobs.
        lock = decision.read_object(experiment.ROOT / experiment.LOCK)
        lock.update(tokenizer_sha256=_digest("toy tokenizer pin"), token_bytes_sha256=_digest("toy byte-map pin"))
        lock_path = fixtures.write_json(self.root / "lock.json", lock)
        lock_pin = decision.sha256(lock_path)
        for module, attr, value in ((experiment, "LOCK", lock_path), (experiment, "SEAL_SHA256", lock_pin),
                                    (factorial, "SEAL_SHA256", lock_pin), (release, "SEAL_SHA256", lock_pin),
                                    (fixtures, "REVISION", REVISION)):
            override = patch.object(module, attr, value)
            override.start()
            self.addCleanup(override.stop)
        template = decision.read_object(experiment.ROOT / "configs/plans/step4-c0.json")
        del template["reference_checkpoint_id"]
        arms = {}
        for role in factorial._ARMS:
            tag = f"fixture-{role}"
            spec = template | {"candidate": role, "run_id": tag, "lock_sha256": lock_pin,
                               "cache_dir": str(self.root / "cache"), "evidence_dir": str(self.root / f"{role}-evidence"),
                               "layout": {"device": "cpu", "dtype": "float32", "backend": "PyTorch SDPA", "world_size": 1},
                               "pt": {"tag": f"{tag}-pt", "steps": 2, "device_batch_size": 512},
                               "sft": {"tag": tag, "steps": 2, "device_batch_size": 16, "recipe": "v9", "load_optimizer": 1}}
            if role == "C7":
                spec["pt"]["save_every"] = 1  # A different save cadence should preserve the match.
            plan = experiment.resolve(spec, revision=REVISION)
            entry = self._arm(tag, lambda _, i: role in ("C4", "C7") and i < 3, stage="sft", eval_expectations={},
                              metadata={"compute_ledger": {"train_flops": plan["planned_lineage_flops"]}})
            checkpoints = []
            for kind, stage in zip(("base", "sft"), plan["stages"], strict=True):
                ck = {"checkpoint_id": stage["checkpoint_id"], "checkpoint_sha256": _digest(f"{tag}-pt-model"),
                      "metadata_sha256": _digest(f"{tag}-pt-meta"), "lineage_flops": stage["flops"]}
                if kind == "sft":
                    ck.update({key: entry[key] for key in experiment.CHECKPOINT_BINDING}, lineage_flops=plan["planned_lineage_flops"],
                              warm_start={"requested": True, "rank_zero_reported_load": True})
                capture = {"schema_version": 1, "basis": "consumed", "stage": kind, "rank": 0, "start_step": 0,
                           "completed_step": 2, "layout": experiment._stage_layout(plan, stage), "run_id": tag,
                           "source_revision": REVISION, "inputs_sha256": _digest(kind),
                           "checkpoint_model_sha256": ck["checkpoint_sha256"], "checkpoint_meta_sha256": ck["metadata_sha256"],
                           "batch_digests": {str(i): {"x": _digest(f"x-{i}"), "y": _digest(f"y-{i}"),
                                                      "mask": _digest(f"m-{i}") if kind == "sft" else None}
                                             for i in range(1, 2 * stage["accumulation"] + 1)}}
                path = fixtures.write_json(self.root / f"{tag}-{kind}-consumed.json", capture)
                ck["consumed_receipts"] = [{"path": str(path), "sha256": decision.sha256(path)}]
                checkpoints.append(ck)
            pins = {"manifest_sha256": _digest(tag), "approval_sha256": _digest(f"approved-{tag}")}
            attempt = fixtures.write_json(self.root / f"{tag}-attempt.json", pins | {
                "scope": "attempt_not_completion_evidence", "plan": plan})
            result = fixtures.write_json(self.root / f"{tag}-result.json", pins | {
                key: plan[key] for key in ("schema_version", "action", "run_id", "source_revision", "lock_sha256", "cache_dir",
                                          "candidate", "seed", "layout", "model_config")}
                | {"scope": "completed_explicit_experiment_launch", "checkpoints": checkpoints,
                   "runtime_layout": {"device_type": "cpu", "device": "fixture-cpu", "dtype": "torch.float32",
                                      "backend": "PyTorch SDPA", "world_size": 1}})
            arms[role] = entry | {"origin": {"receipt": str(result), "receipt_sha256": decision.sha256(result),
                                              "attempt": str(attempt), "attempt_sha256": decision.sha256(attempt)}}
        self.config = {"schema_version": 1, "source_revision": REVISION, "panel": "development",
                       "panel_sha256": self.panel["panel_sha256"], "paired_seeds": [42], "seeds": [{"seed": 42, "arms": arms}]}

    def _input(self, config):
        path = fixtures.write_json(self.root / "factorial.json", config)
        return ["factorial-eval", "--manifest", str(path), "--manifest-sha256", decision.sha256(path),
                "--released", str(self.released)]

    def _run(self, config):
        manifest = fixtures.write_json(self.root / "factorial.json", config)
        return factorial._run(SimpleNamespace(run_id="factorial", manifest=manifest, manifest_sha256=decision.sha256(manifest),
                                              released=self.released))

    def test_command_joins_native_evidence_and_cancels_nonzero_pair_effects(self):
        output = self.root / "result.json"
        self.assertEqual(main(["--run-id", "factorial", "--output", str(output), *self._input(self.config)]), 0)
        report = decision.read_object(output)
        self.assertEqual(report["scope"], "development_factorial_diagnostic_not_official_ranking")
        self.assertEqual(report["contrasts"][INTERACTION]["macro"]["item_interval_95"], [0, 0])
        self.assertEqual(report["contrasts"]["C7-C3"]["macro"]["exact_delta"], [1, 2])
        self.assertEqual(report["seeds"][0]["matched_consumed"]["sft"]["padded_positions"], 2 * 32768)
        arms = report["seeds"][0]["arms"]
        self.assertEqual(arms["C4"]["stages"]["base"]["realized_charge"], arms["C0"]["stages"]["base"]["realized_charge"])
        self.assertLess(arms["C7"]["stages"]["base"]["realized_charge"], arms["C0"]["stages"]["base"]["realized_charge"])
        self.assertNotIn("selected_checkpoint", report)

    def test_rejects_wrong_graph_seed_layout_positions_or_mask(self):
        def wrong_graph(plan, result):
            plan["model_config"]["n_kv_head"] = result["model_config"]["n_kv_head"] = 6

        def wrong_seed(plan, result):
            plan["seed"] = result["seed"] = 137

        def wrong_layout(plan, result):
            result["runtime_layout"]["device"] = "another-cpu"

        def wrong_position(plan, result):
            plan["stages"][0]["positions"] += 1

        def wrong_mask(plan, result):
            pin, = result["checkpoints"][1]["consumed_receipts"]
            capture = decision.read_object(Path(pin["path"]))
            capture["batch_digests"]["1"]["mask"] = _digest("changed mask")
            path = fixtures.write_json(self.root / "different-mask.json", capture)
            pin.update(path=str(path), sha256=decision.sha256(path))

        for change, message in ((wrong_graph, "runner graph"), (wrong_seed, "completed runner launch"),
                                (wrong_layout, "layout or scoring protocol differs"), (wrong_position, "schedule positions"),
                                (wrong_mask, "tensors or masks differ")):
            with self.subTest(change=change.__name__):
                config = deepcopy(self.config)
                slot = config["seeds"][0]["arms"]["C7"]["origin"]
                attempt, result = (decision.read_object(Path(slot[key])) for key in ("attempt", "receipt"))
                change(attempt["plan"], result)
                for key, value in (("attempt", attempt), ("receipt", result)):
                    path = fixtures.write_json(self.root / f"changed-{key}.json", value)
                    slot.update({key: str(path), f"{key}_sha256": decision.sha256(path)})
                with self.assertRaisesRegex(ValueError, message):
                    self._run(config)

    def test_rejects_unpinned_origin_missing_item_and_missing_arm(self):
        config = deepcopy(self.config)
        arm = config["seeds"][0]["arms"]["C4"]
        pin = arm["origin"]["receipt_sha256"]
        arm["origin"]["receipt_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            self._run(config)
        arm["origin"]["receipt_sha256"] = pin

        rows = self.root / "missing-row.jsonl"
        rows.write_bytes(b"".join(Path(arm["rows"]).read_bytes().splitlines(keepends=True)[1:]))
        arm.update(rows=str(rows), rows_sha256=decision.sha256(rows))
        launch = decision.read_object(Path(arm["launch"]["receipt"])) | {"rows_sha256": arm["rows_sha256"]}
        launch_path = fixtures.write_json(self.root / "missing-row-launch.json", launch)
        arm["launch"].update(receipt=str(launch_path), receipt_sha256=decision.sha256(launch_path))
        with self.assertRaisesRegex(ValueError, "missing 1 frozen items"):
            self._run(config)
        del config["seeds"][0]["arms"]["C4"]
        with self.assertRaisesRegex(ValueError, "exactly C0/C3/C4/C7"):
            self._run(config)
