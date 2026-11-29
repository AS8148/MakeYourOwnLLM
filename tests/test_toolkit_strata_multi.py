import json
from itertools import combinations
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.diagnostics import decision, strata


class MultiStrataLaunchTests(unittest.TestCase):
    def test_strata_keeps_the_lowest_ids_for_each_bounded_replay_direction(self):
        subset = "math/arithmetic"
        keys = [(subset, i) for i in ("z", "y", "c", "b", "a", "x")]
        members = dict.fromkeys(keys, ("low", 1, 8, False))
        reference = {key: {"correct": n % 2 == 0, "over_allowance": False,
                           "family": "math", "extracted": None} for n, key in enumerate(keys)}
        candidate = {key: dict(row, correct=not row["correct"]) for key, row in reference.items()}
        arms = [{"checkpoint_id": f"base:{role}:1", "metadata_sha256": pin * 64,
                 "launch_sha256": pin * 64, "model_context_tokens": 1024, "layout": {"world_size": 1}}
                for role, pin in (("reference", "a"), ("candidate", "b"))]
        slots = [{"launch": {"receipt": role}} for role in ("reference", "candidate")]
        with patch("scripts.diagnostics.diagnosis._MAX_TARGETS", 2):
            report, _ = strata.compare_seed(members, arms, (reference, candidate), 42, slots, Path())
        low = report["cells"]["low"]
        self.assertEqual((low["n"], low["wins"], low["losses"]), (6, 3, 3))
        for field, ids, arm in (("regression_targets", ["a", "c"], arms[1]),
                                ("reference_regression_targets", ["b", "x"], arms[0])):
            self.assertEqual([row["id"] for row in low[field]], ids)
            self.assertEqual({row["checkpoint_id"] for row in low[field]}, {arm["checkpoint_id"]})
            self.assertEqual({row["metadata_sha256"] for row in low[field]}, {arm["metadata_sha256"]})

    def test_three_official_launches_supply_all_three_pinned_pairwise_contrasts(self):
        with TemporaryDirectory() as directory:
            self._exercise_ladder(Path(directory))

    def _exercise_ladder(self, root):
        def dump(path, value):
            path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")
            return path

        revision = "fixture-revision"
        layout = {"batch_size": 256, "world_size": 1, "backend": "math", "dtype": "torch.float32", "device": "CPU"}
        released = root / "released"
        released.mkdir()
        suite = root / "development"
        suite.mkdir()
        membership = {subset: [f"{subset}-{i}" for i in range(2)] for subset in decision.SUBSETS}
        for family in ("math", "code"):
            name = f"{family}_val.jsonl"
            payload = "".join(json.dumps(strata._identity((s, i))) + "\n"
                              for s, ids in membership.items() if s.startswith(f"{family}/") for i in ids)
            (released / name).write_text(payload, encoding="utf-8")
            (suite / name).write_text(payload, encoding="utf-8")
        panel = {"membership": membership, "counts": dict.fromkeys(membership, 2),
                 "file_sha256": {p.name: decision.sha256(p) for p in suite.iterdir()}}
        panel["panel_sha256"] = decision.digest_json(panel)
        partition = {"panels": {"development": panel}}
        manifest = dump(root / "partition.json", partition)
        tokenizer = root / "tokenizer.pkl"
        tokenizer.write_bytes(b"fixture committed tokenizer")
        token_bytes = root / "token_bytes.pt"
        token_bytes.write_bytes(b"fixture byte lengths")
        tokenizer_sha = decision.sha256(tokenizer)
        table = dump(root / "strata.json", {
            "schema_version": 1, "tool": "item-strata", "status": "ok", "panel": "development",
            "panel_sha256": panel["panel_sha256"], "source_revision": revision,
            "renderer_sources_sha256": strata._renderer_pins(), "tokenizer_sha256": tokenizer_sha,
            "annotations_sha256": "a" * 64,
            "items": [{**strata._identity((subset, i)), "prompt_tokens": 24, "renderer_truncated": False,
                       "operation_count": j + 1} for subset, ids in membership.items() for j, i in enumerate(ids)],
        })
        tags = ("c0", "c5", "c9")
        identities = {tag: f"sft:{tag}:2" for tag in tags}

        def preregister(reference, candidate, label):
            return dump(root / f"{label}.json", {
                "schema_version": 1, "panel": "development", "panel_sha256": panel["panel_sha256"],
                "source_revision": revision, "declared_at_utc": "2020-01-01T00:00:00Z",
                "attested_before_outcomes": True, "contrast_id": label,
                "pairs": [{"seed": 42, "reference": identities[reference], "candidate": identities[candidate]}],
                "strata": {"receipt": table.name, "receipt_sha256": decision.sha256(table)},
                "contrast": {"subset": "math/arithmetic", "axis": "operation_count", "low_max": 1, "high_min": 2,
                             "min_items": 2},
            })

        plans = {(a, b): preregister(a, b, f"{a}-{b}") for a, b in combinations(tags, 2)}
        unbound = preregister("c5", "c9", "alternate-composition")
        pins = {pair: decision.sha256(plan) for pair, plan in plans.items()}
        registrations = {tag: [(str(path), pins[pair]) for pair, path in plans.items() if tag in pair] for tag in tags}
        # This contrast is unbound because only c5 registered it.
        registrations["c5"].append((str(unbound), decision.sha256(unbound)))
        duplicate_seed_arm = decision.read_object(plans["c0", "c5"])
        duplicate_seed_arm["pairs"].append({"seed": 137, "reference": identities["c0"], "candidate": identities["c9"]})
        duplicate_plan = dump(root / "duplicate-seed-arm.json", duplicate_seed_arm)
        with self.assertRaisesRegex(ValueError, "checkpoint IDs cannot be reused"):
            strata.load(root, {"manifest": duplicate_plan.name, "manifest_sha256": decision.sha256(duplicate_plan)},
                        panel, revision)

        def capture(tag):
            folder = root / tag
            folder.mkdir()
            checkpoint = folder / "model_000002.pt"
            checkpoint.write_bytes(tag.encode())
            meta = dump(folder / "meta_000002.json", {"model_config": {"sequence_len": 2048}})
            args = SimpleNamespace(
                execute=True, isolated_offline=True, panel="development", world_size=1, device_type="cpu",
                model=identities[tag], checkpoint_id=None, submission=None, summary=folder / "result.json",
                rows=folder / "rows.jsonl", stdout=folder / "official.log", output=None, run_id=tag,
                released=released, suite=suite,
                strata_preruns=registrations[tag],
            )
            rows = {(s, i): {**strata._identity((s, i)), "correct": tag == "c9", "tokens": 16, "flops": 32,
                            "over_allowance": False, "extracted": "1", "output": "1"}
                    for s, ids in membership.items() for i in ids}
            accuracy = float(tag == "c9")
            summary = {"model": args.model, "suite": str(suite), "config": decision.OFFICIAL_CONFIG,
                       "budget": {"total_flops": 100}, "summary": {
                           "num_problems": len(rows), "final_score": accuracy,
                           "subsets": {s: {"n": 2, "accuracy": accuracy} for s in membership},
                           "families": dict.fromkeys(("math", "code"), accuracy),
                           "inference_tokens_per_problem": {"mean": 16, "max": 16, "allowance": decision.ALLOWANCE,
                                                            "over_allowance": 0},
                           "inference_flops_per_problem": 32,
                       }}

            def evaluator(*unused_args, **unused_options):
                dump(args.summary, summary)
                args.rows.write_text("".join(json.dumps(row) + "\n" for row in rows.values()), encoding="utf-8")
                return SimpleNamespace(returncode=0)

            files = {"checkpoint": checkpoint, "metadata": meta, "tokenizer": tokenizer, "token_bytes": token_bytes}
            with (patch.object(decision, "_official_target", return_value=(args.model, files)),
                  patch.object(decision.subprocess, "run", side_effect=evaluator) as launch_process):
                launch = decision._capture_eval(args)
            launch_process.assert_called_once()
            self.assertEqual(set(launch["strata_bindings"]), {pin for _, pin in registrations[tag]})
            self.assertNotIn("strata_binding", launch)
            launch_path = dump(folder / "launch.json", launch)
            return {key: launch[key] for key in ("checkpoint_id", "metadata_sha256", "run_id", "layout",
                                                 "summary", "summary_sha256", "rows", "rows_sha256")} | {
                "checkpoint": str(checkpoint), "suite_dir": str(suite),
                "launch": {"receipt": str(launch_path), "receipt_sha256": decision.sha256(launch_path)},
            }

        def compare(reference, candidate, plan):
            config = dump(root / "pair.json", {"schema_version": 1, "panel_sha256": panel["panel_sha256"],
                "source_revision": revision, "contrast_id": plan.stem, "paired_seeds": [42],
                "pairs": [{"seed": 42, "reference": arms[reference], "candidate": arms[candidate]}],
                "strata_prerun": {"manifest": plan.name, "manifest_sha256": decision.sha256(plan)}})
            return decision._paired(SimpleNamespace(released=released, manifest=manifest, panel="development",
                                                    pairs=config, diagnosis=None, run_id=plan.stem))

        with (patch.object(strata, "_focused_tokenizer_sha256", return_value=tokenizer_sha),
              patch.object(decision, "DRAW_COUNT", 32),
              patch.object(decision, "build_partitions", return_value=(partition, {})),
              patch.object(decision, "_official_layout", return_value=layout),
              patch("scripts.diagnostics.runtime.source_revision", return_value=revision)):
            arms = {tag: capture(tag) for tag in tags}
            with patch.object(decision.subprocess, "run", side_effect=AssertionError("archived rows only")):
                for pair, plan in plans.items():
                    with self.subTest(pair=pair):
                        report = compare(*pair, plan)
                        self.assertEqual(report["item_strata"]["binding"]["manifest_sha256"], pins[pair])
                        self.assertEqual(report["seeds"][0]["reference"]["rows_sha256"], arms[pair[0]]["rows_sha256"])
                        self.assertEqual(report["seeds"][0]["candidate"]["rows_sha256"], arms[pair[1]]["rows_sha256"])
                        self.assertEqual(report["comparison"]["macro"]["delta"], float(pair[1] == "c9"))
                with self.assertRaisesRegex(ValueError, "official launch did not bind this strata prerun"):
                    compare("c5", "c9", unbound)
