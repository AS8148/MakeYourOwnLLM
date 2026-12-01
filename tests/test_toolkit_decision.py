import contextlib
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import pickle
from random import Random
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from scripts.diagnostics import decision as d, release


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True), encoding="utf-8")
    return path


LAYOUT = {"batch_size": 256, "world_size": 1, "backend": "math", "dtype": "float32", "device": "CPU"}
REVISION = "test-revision"


class DecisionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self._fixture_panels(self.root, (4, 5, 6, 7))
        self.locked_tokenizer_pins = {name: hashlib.sha256(value).hexdigest() for name, value in (
            ("tokenizer_sha256", b"toy tokenizer pin"), ("token_bytes_sha256", b"toy byte-map pin"))}
        lock = patch.object(release, "_selection_tokenizer_pins", return_value=self.locked_tokenizer_pins)
        lock.start()
        self.addCleanup(lock.stop)

    def _fixture_panels(self, directory, subset_sizes):
        self.released = directory / "released"
        self.released.mkdir(parents=True)
        self.counts = dict(zip(d.SUBSETS, subset_sizes, strict=True))
        for family in ("math", "code"):
            path = self.released / f"{family}_val.jsonl"
            with path.open("wb") as stream:
                for subset, n in self.counts.items():
                    if not subset.startswith(f"{family}/"):
                        continue
                    for i in reversed(range(n)):
                        item = {"id": f"{subset}/{i}-é", "family": family, "subset": subset.split("/")[1],
                                "question": "Use é exactly.\n" + "x " * (i * 8)}
                        stream.write(json.dumps(item, ensure_ascii=False, separators=(",", ": ")).encode() + b"\r\n")
        pins = {p.name: d.sha256(p) for p in self.released.iterdir()}
        for attribute, value in (("SUBSETS", self.counts), ("RELEASED_SHA256", pins), ("DRAW_COUNT", 100)):
            replacement = patch.object(d, attribute, value)
            replacement.start()
            self.addCleanup(replacement.stop)
        self.partitions = directory / "partitions"
        d._partition(SimpleNamespace(released=self.released, write=self.partitions, verify=None, run_id="freeze"))
        self.manifest = self.partitions / "manifest.json"
        self.panel = d.read_object(self.manifest)["panels"]["development"]

    def test_partition_matches_exact_hashed_selection_and_preserves_row_bytes(self):
        partitions = d.read_object(self.manifest)["panels"]
        for subset, n in self.counts.items():
            full = partitions["full"]["membership"][subset]
            ranked = sorted(full, key=lambda i: (hashlib.sha256(
                f"cs433-exp-v1-audit|{subset.replace('/', '|')}|{i}".encode()).digest(), i))
            audit = set(ranked[:n // 4])
            self.assertEqual(partitions["audit"]["membership"][subset], [i for i in full if i in audit])
            self.assertEqual(partitions["development"]["membership"][subset], [i for i in full if i not in audit])
        for original in self.released.iterdir():
            raw = original.read_bytes().splitlines(keepends=True)
            parts = [(self.partitions / p / original.name).read_bytes().splitlines(keepends=True) for p in ("development", "audit")]
            self.assertCountEqual(raw, parts[0] + parts[1])
        args = SimpleNamespace(released=self.released, write=None, verify=self.partitions, run_id="verify")
        self.assertEqual(d._partition(args)["status"], "ok")
        with (self.partitions / "audit" / "code_val.jsonl").open("ab") as stream:
            stream.write(b"\n")
        with self.assertRaisesRegex(ValueError, "panel file digest mismatch"):
            d._partition(args)

    def _row(self, subset, item_id, passed):
        family, name = subset.split("/")
        extracted = "1" if family == "math" else "def solution():\n    return 1\n"
        return {"family": family, "subset": name, "id": item_id, "correct": passed, "tokens": 16,
                "flops": 32, "over_allowance": False, "output": extracted, "extracted": extracted}

    def _base_meta(self, tag, flops=100):
        return {"step": 2, "max_seq_len": 8, "device_batch_size": 1, "batch_size": 1, "total_batch_size": 8,
                "mixture": {"fineweb": 1}, "compute_ledger": {"train_flops": flops, "stages": [
                    {"stage": "base_train", "model_tag": tag, "step": 2, "flops": flops,
                     "data": {"pretrain": {"fineweb": "a" * 64}}}]}}

    def _seed_meta(self, tag, seed, **flags):
        return self._base_meta(tag) | {"user_config": {"seed": seed, "resume_from_step": -1, "init_from": None} | flags}

    def _arm(self, tag, outcome, stage="base", metadata=None, swap_during_launch=False, full_authorization=None,
             strata_plan=None, row_changes=None, tokenizer_bytes=b"toy tokenizer pin", eval_expectations=None,
             tokenizer_link=False, launcher_drift=None):
        directory = self.root / tag
        directory.mkdir()
        checkpoint = directory / "model_000002.pt"
        checkpoint.write_bytes(tag.encode())
        metadata = metadata or self._base_meta(tag)
        meta_path = write_json(directory / "meta_000002.json", metadata)
        tokenizer, token_bytes = directory / "tokenizer.pkl", directory / "token_bytes.pt"
        if tokenizer_link:
            real = directory / "real-tokenizer.pkl"
            real.write_bytes(tokenizer_bytes)
            tokenizer.symlink_to(real)
        else:
            tokenizer.write_bytes(tokenizer_bytes)
        token_bytes.write_bytes(b"toy byte-map pin")
        ident = f"{stage}:{tag}:2"
        panel_name = "full" if full_authorization else "development"
        panel = d.read_object(self.manifest)["panels"][panel_name]
        suite = self.released if full_authorization else self.partitions / "development"
        rows = {(s, i): self._row(s, i, outcome(s, j)) | (row_changes(s, j) if row_changes else {})
                for s, ids in panel["membership"].items() for j, i in enumerate(ids)}
        rows_file = directory / "results.jsonl"
        rows_file.write_text("".join(json.dumps(row) + "\n" for row in reversed(list(rows.values()))), encoding="utf-8")
        counts = d.official_counts(rows)
        accuracies = {s: {"n": c["n"], "accuracy": c["correct"] / c["n"]} for s, c in counts.items()}
        summary = write_json(directory / "summary.json", {"model": ident, "suite": str(suite), "config": d.OFFICIAL_CONFIG,
            "budget": {"total_flops": metadata["compute_ledger"]["train_flops"]},
            "summary": {"num_problems": len(rows), "final_score": float(d.macro(counts)),
                    "subsets": accuracies, "families": {f: sum(c["accuracy"] for s, c in accuracies.items() if s.startswith(f + "/")) / 2
                                                       for f in ("math", "code")},
                    "inference_tokens_per_problem": {"mean": 16, "max": 16, "allowance": 16384, "over_allowance": 0},
                    "inference_flops_per_problem": 32}})
        args = SimpleNamespace(execute=True, isolated_offline=True, world_size=1, model=ident, checkpoint_id=None, submission=None,
                               released=self.released, panel=panel_name, suite=suite,
                               summary=directory / "captured.json", rows=directory / "captured.jsonl",
                               stdout=directory / "captured.log", output=None, run_id=tag, device_type="cpu",
                               freeze_sha256=None)
        if launcher_drift is not None:
            executable = directory / "operator wrapper"
            executable.write_bytes(b"synthetic operator wrapper, never executed")
            executable.chmod(0o700)
            prefix = [str(executable), "literal arg; never shell parsed"]
            policy = write_json(directory / "launch-policy.json", {
                "argv_prefix": prefix, "executable_sha256": d.sha256(executable)})
            args.development_launcher = policy
            args.development_launcher_sha256 = d.sha256(policy)
            args.experiment_manifest_sha256 = "e" * 64
        if eval_expectations is not None:
            vars(args).update({
                "expect_metadata_sha256": d.sha256(meta_path), "expect_tokenizer_sha256": d.sha256(tokenizer),
                "expect_token_bytes_sha256": d.sha256(token_bytes), "expect_dtype": LAYOUT["dtype"],
                "expect_backend": LAYOUT["backend"],
            } | eval_expectations)
        if strata_plan is not None:
            if isinstance(strata_plan, tuple):
                args.strata_preruns = [(path, d.sha256(path)) for path in strata_plan]
            else:
                args.strata_prerun = strata_plan
                args.strata_prerun_sha256 = d.sha256(strata_plan)
        if full_authorization:
            current = {"checkpoint_id": ident, "eligible": True,
                       "checkpoint_metadata_sha256": d.sha256(meta_path)}
            other = dict(current, checkpoint_id="base:original:2", checkpoint_metadata_sha256="a" * 64)
            winner = current if full_authorization == "selected" else other
            frozen = {"schema_version": 1, "tool": "after-round", "status": "ok", "source_revision": REVISION,
                      "panel_sha256": self.panel["panel_sha256"], "selected_checkpoint": winner["checkpoint_id"],
                      "eligible_order": [winner["checkpoint_id"]], "trials": [winner]}
            if full_authorization == "fallback":
                frozen["compliance_fallback_checkpoint"] = ident
                frozen["eligible_order"].append(ident)
                frozen["trials"].append(current)
            args.freeze = write_json(directory / "freeze.json", frozen)
            args.freeze_sha256 = d.sha256(args.freeze)
            if full_authorization == "fallback":
                args.compliance_failure = write_json(directory / "failure.json", {
                    "schema_version": 1, "scope": "verified_pinned_release_compliance_violation",
                    "failed_check": "synthetic measured violation",
                    "tool": "release-audit", "status": "failed", "source_revision": REVISION,
                    "checkpoint_id": winner["checkpoint_id"],
                    "metadata_sha256": winner["checkpoint_metadata_sha256"], "freeze_sha256": args.freeze_sha256,
                })
                args.compliance_failure_sha256 = d.sha256(args.compliance_failure)

        def evaluator(command, stdout, stderr, check, cwd):
            self.assertIn("scripts.evaluate", command)
            self.assertNotIn("--config", command)
            self.assertNotIn("--max-problems", command)
            if launcher_drift is not None:
                native = [sys.executable, "-m", "scripts.evaluate", "--suite", str(suite),
                          "--output", str(args.summary), "--save-outputs", str(args.rows),
                          "--device-type", "cpu", "--batch-size", "256", "--model", ident]
                self.assertEqual(command, [*prefix, "--", *native])
                if launcher_drift == "executable":
                    executable.write_bytes(b"changed launcher")
                elif launcher_drift == "policy":
                    policy.write_bytes(b"changed policy")
                if launcher_drift != "missing-layout":
                    isolated = LAYOUT | {"device_uuids": []}
                    if launcher_drift == "mismatched-layout":
                        isolated["dtype"] = "bfloat16"
                    stdout.write("CS433_SCORER_LAYOUT " + json.dumps(isolated) + "\n")
            args.summary.write_bytes(summary.read_bytes())
            args.rows.write_bytes(rows_file.read_bytes())
            stdout.write("Evaluation time: 0s\n")
            if swap_during_launch:
                checkpoint.write_bytes(b"changed during the evaluator launch")
            return SimpleNamespace(returncode=0)

        with (patch("scripts.diagnostics.runtime.source_revision", return_value=REVISION),
              patch.object(d, "_official_target", return_value=(ident, {
                  "checkpoint": checkpoint, "metadata": meta_path, "tokenizer": tokenizer, "token_bytes": token_bytes})),
              patch.object(d, "_official_layout", return_value=LAYOUT),
              patch.object(d.subprocess, "run", side_effect=evaluator)):
            archived = d._capture_eval(args)
        launch = write_json(directory / "launch.json", archived)
        return {key: archived[key] for key in ("checkpoint_id", "run_id", "layout", "summary", "summary_sha256", "rows",
                                               "rows_sha256", "metadata_sha256")} | {
            "checkpoint": str(checkpoint), "metadata": str(meta_path), "suite_dir": str(suite),
            "launch": {"receipt": str(launch), "receipt_sha256": d.sha256(launch)},
        }

    def _pair(self, rows, diagnosis=None, **extra):
        path = write_json(self.root / "pairs.json", {"schema_version": 1, "source_revision": REVISION,
            "panel_sha256": self.panel["panel_sha256"], "paired_seeds": [row["seed"] for row in rows], "pairs": rows, **extra})
        return d._paired(SimpleNamespace(released=self.released, manifest=self.manifest, panel="development",
                                         pairs=path, diagnosis=diagnosis, run_id="comparison"))

    def test_scores_bind_metadata_without_opening_checkpoint_weights(self):
        open_file = Path.open

        def without_weight_reads(path, mode="r", *args, **kwargs):
            if path.suffix == ".pt" and path.name != "token_bytes.pt" and mode.startswith("r"):
                self.fail(f"unexpected checkpoint payload read: {path}")
            return open_file(path, mode, *args, **kwargs)

        with patch.object(Path, "open", without_weight_reads):
            candidate = self._arm("candidate", lambda s, j: True)
            launch = d.read_object(Path(candidate["launch"]["receipt"]))
            self.assertEqual(set(launch["before"]["checkpoint"]), {"path", *d._FILE_IDENTITY_FIELDS})
            self.assertEqual(launch["before"], launch["after"])
            # Relocation is supported: the capture's inode belongs to the live launch only.
            archive = self.root / "archive"
            archive.mkdir()
            checkpoint = archive / "renamed.pt"
            checkpoint.touch()
            metadata = self.root / "archived-metadata.json"
            metadata.write_bytes(Path(candidate["metadata"]).read_bytes())
            archived = [{"seed": 42, "reference": None,
                         "candidate": dict(candidate, checkpoint=str(checkpoint), metadata=str(metadata))}]
            score = self._pair(archived)["seeds"][0]["candidate"]
            self.assertEqual(score["metadata_sha256"], d.sha256(metadata))
            metadata.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "checkpoint metadata digest mismatch"):
                self._pair(archived)
            checkpoint.unlink()
            with self.assertRaisesRegex(ValueError, "paired checkpoint file is missing"):
                self._pair(archived)
            with self.assertRaisesRegex(ValueError, "resolved evaluation inputs changed"):
                self._arm("during_launch", lambda s, j: True, swap_during_launch=True)

    def test_runner_pins_are_checked_before_scoring(self):
        self._arm("planned", lambda *_: True, eval_expectations={})
        cases = (
            ("metadata_sha256", "0" * 64, "metadata does not match"),
            ("tokenizer_sha256", "0" * 64, "tokenizer does not match"),
            ("token_bytes_sha256", "0" * 64, "token_bytes does not match"),
            ("dtype", "unexpected", "runtime layout differs"),
            ("backend", "unexpected", "runtime layout differs"),
            ("backend", None, "expectations require"),
        )
        for i, (key, value, message) in enumerate(cases):
            tag = f"bad-pins-{i}"
            with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, message):
                self._arm(tag, lambda *_: True, eval_expectations={f"expect_{key}": value})
            self.assertFalse((self.root / tag / "captured.log").exists())
        with self.assertRaisesRegex(ValueError, "unsafe evaluation tokenizer path"):
            self._arm("linked-tokenizer", lambda *_: True, eval_expectations={}, tokenizer_link=True)
        self.assertFalse((self.root / "linked-tokenizer" / "captured.log").exists())

    def test_launch_rejects_metadata_replaced_during_snapshot(self):
        hash_stream = d._stream_sha256

        def replace_after_read(stream):
            pin = hash_stream(stream)
            path = Path(stream.name)
            if path.name == "meta_000002.json":
                replacement = path.with_suffix(".tmp")
                replacement.write_text("{}", encoding="utf-8")
                replacement.replace(path)
            return pin

        with patch.object(d, "_stream_sha256", replace_after_read):
            with self.assertRaisesRegex(ValueError, "evaluation input changed while hashing"):
                self._arm("replaced-metadata", lambda *_: True)
        self.assertFalse((self.root / "replaced-metadata" / "captured.log").exists())

    def test_cumulative_histogram_bootstrap_preserves_fixed_seed_draws(self):
        membership = self.panel["membership"]
        rows = [{(s, i): {"correct": (j + n) % 3 == 0} for s, ids in membership.items()
                 for j, i in enumerate(ids)} for n in range(3)]
        pairs = [(rows[0], rows[1]), (rows[0], rows[2])]
        rng = Random(8128)
        subset = {}
        for s, ids in membership.items():
            histogram = Counter(sum(b[s, i]["correct"] - a[s, i]["correct"] for a, b in pairs) for i in ids)
            values = sorted(histogram)
            subset[s] = [sum(rng.choices(values, [histogram[v] for v in values], k=len(ids))) / (len(ids) * len(pairs))
                         for _ in range(d.DRAW_COUNT)]
        expected = sorted(sum(draw) / 4 for draw in zip(*subset.values()))
        self.assertEqual(d._bootstrap(membership, pairs)["macro"], [d._quantile(expected, .025), d._quantile(expected, .975)])

    def test_seed_coupling_reuses_items_and_correct_macro_weights(self):
        changed = lambda s, j: s == "math/arithmetic" and j == 0
        receipt = self._pair([
            {"seed": 42, "reference": self._arm("ref", lambda s, j: False, metadata=self._seed_meta("ref", None)),
             "candidate": self._arm("win", changed, metadata=self._seed_meta("win", 42))},
            {"seed": 137, "reference": self._arm("win137", changed, metadata=self._seed_meta("win137", 137)),
             "candidate": self._arm("ref137", lambda s, j: False, metadata=self._seed_meta("ref137", 137))},
        ])
        self.assertAlmostEqual(receipt["seeds"][0]["macro_delta"], 1 / 12)
        self.assertNotAlmostEqual(receipt["seeds"][0]["macro_delta"], 1 / sum(self.panel["counts"].values()))
        self.assertEqual(receipt["seeds"][0]["subsets"]["math/arithmetic"]["wins"], 1)
        self.assertEqual(receipt["seeds"][1]["subsets"]["math/arithmetic"]["losses"], 1)
        self.assertEqual(receipt["comparison"]["macro"], {"delta": 0, "item_interval_95": [0, 0]})
        self.assertEqual(receipt["comparison"]["training_seed_delta_range"], [-1 / 12, 1 / 12])
        self.assertEqual(receipt["comparison"]["training_seed_provenance"], "standalone_metadata_diagnostic")
        self.assertEqual([row["candidate"]["training_seed_binding"]["seed"] for row in receipt["seeds"]], [42, 137])

    def test_distinct_checkpoint_tags_do_not_prove_distinct_initialization_seeds(self):
        reference = self._arm("control", lambda *_: False, metadata=self._seed_meta("control", 42))
        candidate = self._arm("branch", lambda *_: True, metadata=self._seed_meta("branch", 42))
        reference137 = self._arm("control137", lambda *_: False, metadata=self._seed_meta("control137", 137))
        for saved, flags, error in ((42, {}, "declared initialization seed 137"),
                                    (137, {"init_from": "branch:2"}, "resumed or inherited initialization"),
                                    (137, {"resume_from_step": 1}, "resumed or inherited initialization")):
            tag = f"branch137-{len(flags)}-{next(iter(flags), saved)}"
            with self.subTest(seed=saved, flags=flags):
                branch = self._arm(tag, lambda *_: True, metadata=self._seed_meta(tag, saved, **flags))
                with self.assertRaisesRegex(ValueError, error):
                    self._pair([{"seed": 42, "reference": reference, "candidate": candidate},
                                {"seed": 137, "reference": reference137, "candidate": branch}])
        diagnostic = self._pair([{"seed": 137, "reference": reference137, "candidate": candidate}])
        self.assertIsNone(diagnostic["comparison"]["training_seed_delta_range"])
        self.assertNotIn("training_seed_binding", diagnostic["seeds"][0]["candidate"])

    def test_native_seed_binding_follows_fork_to_pinned_pt_metadata(self):
        from scripts.diagnostics.release import SEAL_SHA256

        model_config = {"sequence_len": 8}
        pt = self._arm("native-pt", lambda *_: False,
                       metadata=self._seed_meta("native-pt", 137) | {"model_config": model_config})
        pt_ledger = d.read_object(Path(pt["metadata"]))["compute_ledger"]["stages"]

        def sft(tag, parent, prefix):
            return self._arm(tag, lambda *_: True, stage="sft", metadata={
                "step": 2, "model_config": model_config,
                "compute_ledger": {"train_flops": 100 * (len(prefix) + 1), "stages": prefix + [
                    {"stage": "sft", "model_tag": tag, "step": 2, "flops": 100, "parent": parent["checkpoint_id"]}]},
            })

        def origin(action, arm, records, stages, parent=None, parent_origin=None, seed=137, *, arena=False):
            launch = d.read_object(Path(arm["launch"]["receipt"]))
            shared = {"action": action, "run_id": arm["run_id"], "source_revision": REVISION, "schema_version": 1,
                      "lock_sha256": SEAL_SHA256, "cache_dir": str(self.root), "seed": seed, "model_config": model_config}
            if arena:
                shared.update(candidate="C0", mini={"head_dim": 32})
            pins = {"manifest_sha256": "a" * 64, "approval_sha256": "b" * 64}
            plan = shared | {"scope": "resolved_plan_not_execution_evidence", "stages": stages, "parent": parent,
                             **{f"{key}_sha256": launch["before"][key]["sha256"] for key in ("tokenizer", "token_bytes")}}
            attempt = write_json(self.root / f"{arm['run_id']}-{seed}-attempt.json",
                                 pins | {"scope": "attempt_not_completion_evidence", "plan": plan})
            receipt = write_json(self.root / f"{arm['run_id']}-{seed}-result.json", pins | shared | {
                "scope": d.ARENA_RESULT_SCOPE if arena else "completed_explicit_experiment_launch", "checkpoints": [
                    {k: row[k] for k in ("checkpoint_id", "metadata_sha256")} | (
                        {"model_file_identity": list(d._stat_identity(Path(row["checkpoint"]).stat()))} if arena else {})
                    for row in records]})
            return {"receipt": str(receipt), "receipt_sha256": d.sha256(receipt), "attempt": str(attempt),
                    "attempt_sha256": d.sha256(attempt), "stages": records,
                    **({"parent": parent_origin} if parent_origin is not None else {})}

        readout = sft("native-readout", pt, pt_ledger)
        fork = sft("native-fork", readout, d.read_object(Path(readout["metadata"]))["compute_ledger"]["stages"])

        def fork_with_seed(seed):
            train = origin("train", readout, [pt, readout], [
                {"checkpoint_id": pt["checkpoint_id"], "parent": None, "user_config": {"seed": seed}},
                {"checkpoint_id": readout["checkpoint_id"], "parent": pt["checkpoint_id"]}], seed=seed)
            parent = readout | {"result_sha256": train["receipt_sha256"], "metadata_file": readout["metadata"]}
            return fork | {"origin": origin("sft", fork, [fork], [
                {"checkpoint_id": fork["checkpoint_id"], "parent": readout["checkpoint_id"]}], parent, train, seed)}

        arm, _ = d._arm(self.root, fork_with_seed(137), self.panel, REVISION, seed=137)
        self.assertEqual(arm["training_seed_binding"]["initialization_checkpoint"],
                         {k: pt[k] for k in ("checkpoint_id", "metadata_sha256")})
        with self.assertRaisesRegex(ValueError, "declared initialization seed 42"):
            d._arm(self.root, fork_with_seed(42), self.panel, REVISION, seed=42)

        train = origin("train", readout, [pt, readout], [
            {"checkpoint_id": pt["checkpoint_id"], "parent": None, "user_config": {"seed": 137}},
            {"checkpoint_id": readout["checkpoint_id"], "parent": pt["checkpoint_id"]},
        ], arena=True)
        parent = readout | {"result_sha256": train["receipt_sha256"], "metadata_file": readout["metadata"],
                            "model_file_identity": list(d._stat_identity(Path(readout["checkpoint"]).stat()))}
        prefix = d.read_object(Path(readout["metadata"]))["compute_ledger"]["stages"]
        child = self._arm("arena-child", lambda *_: True, stage="rl", metadata={
            "step": 2, "model_config": model_config,
            "compute_ledger": {"train_flops": 300, "stages": prefix + [
                {"stage": "rl", "model_tag": "arena-child", "step": 2, "flops": 100, "parent": readout["checkpoint_id"]}]},
        })
        child = child | {"origin": origin("rl", child, [child], [], parent, train, arena=True)}
        pair = [{"seed": 137, "reference": readout | {"origin": train}, "candidate": child}]
        result = self._pair(pair, arena=True)
        self.assertEqual(result["comparison"]["training_seed_provenance"], "verified_native_ancestry")
        with self.assertRaisesRegex(ValueError, "arena comparisons require pinned training origins"):
            self._pair([pair[0] | {"reference": readout}], arena=True)

    def test_pinned_item_strata_expose_cancellation_and_select_only_a_diagnostic(self):
        import tiktoken
        from nanochat.tokenizer import SPECIAL_TOKENS
        from scripts.diagnostics import strata

        # No BPE merges: the rendered question body is one token per UTF-8 byte,
        # plus the four fixed chat framing tokens.
        enc = tiktoken.Encoding(name="strata-fixture", pat_str=r"(?s).",
                                mergeable_ranks={bytes([i]): i for i in range(256)},
                                special_tokens={token: 256 + i for i, token in enumerate(SPECIAL_TOKENS)})
        tokenizer_bytes = pickle.dumps(enc)
        tokenizer = self.root / "tokenizer.pkl"
        tokenizer.write_bytes(tokenizer_bytes)
        tokenizer_sha = d.sha256(tokenizer)
        subset = "code/python_math"
        ids = self.panel["membership"][subset]
        annotated = [{"family": "code", "subset": "python_math", "id": item_id,
                      "constraints": [{"start": 0, "end": 13, "text": "Use é exactly"}],
                      "operations": ["add"] if j < 2 else ["add", "multiply"],
                      "carry": False if j == 0 else None, "conditional": j == 3,
                      "note": "Fixture derivation"} for j, item_id in enumerate(ids[:4])]
        raw_annotations = {"schema_version": 1, "panel_sha256": self.panel["panel_sha256"], "items": annotated}
        annotations = write_json(self.root / "annotations.json", raw_annotations)

        def prepare():
            return strata.prepare(SimpleNamespace(run_id="strata", released=self.released, tokenizer=tokenizer,
                                                   tokenizer_sha256=tokenizer_sha, annotations=annotations,
                                                   annotations_sha256=d.sha256(annotations)))

        def compare(plan_path, pairs):
            return self._pair(pairs, contrast_id="compose",
                              strata_prerun={"manifest": str(plan_path), "manifest_sha256": d.sha256(plan_path)})

        with (patch.object(strata, "_focused_tokenizer_sha256", return_value=tokenizer_sha),
              patch("scripts.diagnostics.runtime.source_revision", return_value=REVISION)):
            table = prepare()
            measured = {row["id"]: row for row in table["items"]}
            for item_id in ids[:2]:
                raw_index = int(item_id.removesuffix("-é").rsplit("/", 1)[1])
                question = "Use é exactly.\n" + "x " * (raw_index * 8)
                self.assertEqual(measured[item_id]["prompt_tokens"], len(question.encode()) + 4)
                self.assertEqual(measured[item_id]["constraint_distance_chars"], len(question) - 13)
            self.assertNotEqual(measured[ids[0]]["prompt_tokens"], measured[ids[1]]["prompt_tokens"])
            self.assertEqual(measured[ids[0]]["carry"], False)
            self.assertIsNone(measured[ids[-1]]["operation_count"])
            table_path = write_json(self.root / "strata.json", table)
            doc = {"schema_version": 1, "panel": "development", "panel_sha256": self.panel["panel_sha256"],
                   "source_revision": REVISION, "declared_at_utc": "2020-01-01T00:00:00Z",
                   "attested_before_outcomes": True, "contrast_id": "compose",
                   "pairs": [{"seed": 42, "reference": "base:control:2", "candidate": "base:candidate:2"},
                             {"seed": 137, "reference": "base:control137:2", "candidate": "base:candidate137:2"}],
                   "strata": {"receipt": str(table_path), "receipt_sha256": d.sha256(table_path)},
                   "contrast": {"axis": "operation_count", "subset": subset, "low_max": 1, "high_min": 2, "min_items": 2}}
            plan = write_json(self.root / "prerun.json", doc)
            metadata = lambda tag, seed=42: self._seed_meta(tag, seed) | {"model_config": {"sequence_len": 2048}}
            extra_win = ("math/arithmetic", 0)
            ref = self._arm("control", lambda s, j: (s, j) in ((subset, 2), extra_win), metadata=metadata("control"),
                            strata_plan=plan, tokenizer_bytes=tokenizer_bytes)
            candidate = self._arm("candidate", lambda s, j: (s, j) == (subset, 0), metadata=metadata("candidate"),
                                  strata_plan=plan, tokenizer_bytes=tokenizer_bytes,
                                  row_changes=lambda s, j: {"extracted": "def solution(", "output": "def solution("}
                                  if (s, j) == (subset, 2) else {})
            ref137 = self._arm("control137", lambda s, j: (s, j) == (subset, 2), metadata=metadata("control137", 137),
                               strata_plan=plan, tokenizer_bytes=tokenizer_bytes)
            candidate137 = self._arm("candidate137", lambda s, j: (s, j) in ((subset, 0), extra_win),
                                     metadata=metadata("candidate137", 137), strata_plan=plan, tokenizer_bytes=tokenizer_bytes)
            pairs = [{"seed": 42, "reference": ref, "candidate": candidate},
                     {"seed": 137, "reference": ref137, "candidate": candidate137}]
            receipt = compare(plan, pairs)
            strata_report = receipt["item_strata"]
            cells = strata_report["seeds"][0]["cells"]
            self.assertEqual(receipt["comparison"]["macro"]["delta"], 0)
            self.assertEqual(receipt["comparison"], self._pair(pairs)["comparison"])
            self.assertEqual(strata_report["status"], "opposite_directions")
            self.assertFalse(strata_report["chronology"]["independent_chronology_proven"])
            self.assertEqual((cells["low"]["n"], cells["low"]["wins"], cells["high"]["n"], cells["high"]["losses"]),
                             (2, 1, 2, 1))
            self.assertEqual(cells["unknown"]["n"], len(ids) - 4)
            self.assertEqual(cells["high"]["output_transitions"][
                "standalone_syntax_valid -> syntactically_invalid_extracted_program"], 1)
            for status, changes in (
                ("context_or_rendering_confounded", {"context_headroom_limited": None}),
                ("sparse", {"n": 1}),
                ("no_membership", {"n": 0}),
            ):
                seed = strata_report["seeds"][0]
                revised = {tier: cell | changes if tier in ("low", "high") else cell for tier, cell in cells.items()}
                self.assertEqual(strata.report(doc, strata_report["binding"], [seed | {"cells": revised}])["status"], status)
            target = cells["high"]["regression_targets"][0]
            self.assertEqual((target["family"], target["subset"], target["id"], target["launch_sha256"]),
                             ("code", "python_math", ids[2], candidate["launch"]["receipt_sha256"]))
            arms = [(candidate, ref), (ref, candidate)]
            self.locked_tokenizer_pins["tokenizer_sha256"] = tokenizer_sha
            baseline = self._round(receipt, arms, strata_pin=d.sha256(plan))
            planned = self._round(receipt, arms, strata_pin=d.sha256(plan),
                                  extra={"diagnose_checkpoint": candidate["checkpoint_id"]})
            self.assertLess(receipt["seeds"][0]["macro_delta"], 0)
            self.assertEqual(baseline["selected_checkpoint"], ref["checkpoint_id"])
            self.assertEqual(baseline["next_experiment"]["focus_checkpoint"], ref["checkpoint_id"])
            self.assertEqual(planned["selected_checkpoint"], ref["checkpoint_id"])
            self.assertEqual(planned["next_experiment"]["focus_checkpoint"], candidate["checkpoint_id"])
            self.assertNotEqual(planned["next_experiment"]["branch"], baseline["next_experiment"]["branch"])
            self.assertEqual(planned["next_experiment"]["branch"], "localize_predeclared_stratum_regression")
            self.assertEqual(planned["next_experiment"]["evidence"]["targets"], [target])
            with self.assertRaisesRegex(ValueError, "strata prerun SHA differs"):
                self._round(receipt, arms, strata_pin="f" * 64)

            table_path.write_text("{}", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "strata artifact digest mismatch"):
                compare(plan, pairs)
            audit_sha = d.read_object(self.manifest)["panels"]["audit"]["panel_sha256"]
            wrong_table = write_json(self.root / "audit-table.json", table | {"panel_sha256": audit_sha})
            wrong = write_json(self.root / "wrong.json", doc | {"strata": {
                "receipt": str(wrong_table), "receipt_sha256": d.sha256(wrong_table)}})
            with self.assertRaisesRegex(ValueError, "receipt panel, source, or pins differ"):
                compare(wrong, pairs)
            annotated[0]["operations"] = ["add", "multiply"]
            write_json(annotations, raw_annotations)
            swapped_table = write_json(table_path, prepare())
            switched = write_json(self.root / "switched.json", doc | {"strata": {
                "receipt": str(swapped_table), "receipt_sha256": d.sha256(swapped_table)}})
            with self.assertRaisesRegex(ValueError, "official launch did not bind this strata prerun"):
                compare(switched, pairs)
            annotated[0]["constraints"][0]["text"] = "Use e exactly"
            write_json(annotations, raw_annotations)
            with self.assertRaisesRegex(ValueError, "span does not exactly match"):
                prepare()

    def test_official_rows_reject_missing_and_duplicate_keys(self):
        entry = self._arm("arm", lambda s, j: False)
        rows = Path(entry["rows"])
        data = rows.read_bytes().splitlines(keepends=True)
        rows.write_bytes(b"".join(data[:-1]))
        with self.assertRaisesRegex(ValueError, "missing 1 frozen items"):
            d.read_official_rows(rows, self.panel)
        rows.write_bytes(b"".join(data + data[:1]))
        with self.assertRaisesRegex(ValueError, "duplicate item"):
            d.read_official_rows(rows, self.panel)

    def test_paired_archive_hashes_the_same_launch_and_output_bytes_it_decodes(self):
        entry = self._arm("arm", lambda s, j: False)
        launch = Path(entry["launch"]["receipt"])
        summary, rows = (Path(entry[field]) for field in ("summary", "rows"))
        arms = [{"seed": 42, "reference": None, "candidate": entry}]

        with patch.object(d, "sha256", wraps=d.sha256) as hash_file:
            self.assertEqual(self._pair(arms)["status"], "ok")
        hashed_separately = {call.args[0] for call in hash_file.call_args_list}
        self.assertTrue({launch, summary, rows}.isdisjoint(hashed_separately))

        for path in (launch, summary, rows):
            with self.subTest(path=path):
                saved = path.read_bytes()
                path.write_bytes(saved.rstrip(b"\n") + b" \n")
                with self.assertRaisesRegex(ValueError, "artifact digest mismatch"):
                    self._pair(arms)
                path.write_bytes(saved)

    def test_observable_failures_do_not_execute_or_guess_termination(self):
        code = {"family": "code", "correct": False, "over_allowance": False, "extracted": "raise RuntimeError('do not execute')"}
        self.assertEqual(d._failure(code), "other_boolean_failure")
        self.assertEqual(d._failure(dict(code, extracted="def bad(")), "syntactically_invalid_extracted_program")
        self.assertEqual(d._failure(dict(code, extracted="\n")), "empty_extracted_program")
        with patch.object(d, "_output_state", return_value="standalone_syntax_inconclusive"):
            self.assertEqual(d._failure(code), "standalone_syntax_inconclusive")
        self.assertEqual(d._failure(dict(code, family="math", extracted=None)), "missing_extracted_number")
        self.assertEqual(d._failure(dict(code, family="math", extracted="3")), "wrong_extracted_number")
        self.assertEqual(d._failure(dict(code, over_allowance=True)), "over_allowance")

    def _round_origin(self, arm, ref, **overrides):
        from scripts.diagnostics.release import SEAL_SHA256

        run = arm["run_id"]
        stage = arm["checkpoint_id"].split(":", 1)[0]
        pin = {k: arm[k] for k in ("checkpoint_id", "metadata_sha256")}
        model_config = d.read_object(Path(arm["metadata"])).get("model_config")
        origin = {"schema_version": 1, "scope": "completed_explicit_experiment_launch",
                  "action": "rl" if stage == "rl" else "train", "run_id": run, "source_revision": REVISION,
                  "lock_sha256": SEAL_SHA256, "seed": 42, "checkpoints": [pin],
                  "manifest_sha256": "a" * 64, "approval_sha256": "b" * 64}
        origin["model_config"] = model_config
        if stage != "rl":
            origin["selection_bound"] = True
        if ref:
            origin["reference_checkpoint_id"] = ref["checkpoint_id"]
        path = write_json(self.root / f"{run}-result.json", origin | overrides)
        return {"receipt": str(path), "receipt_sha256": d.sha256(path)}

    def _round(self, receipt, arms, override=None, extra=None, strata_pin=None, training_world_size=1,
               replay_options=None, origin_overrides=None):
        from scripts.diagnostics.telemetry import _telemetry_command

        def slot(path, doc):
            write_json(path, doc)
            return {"receipt": str(path), "receipt_sha256": d.sha256(path)}
        rows = []
        paired_slot = slot(self.root / "contrast.json", receipt)
        for candidate, ref in arms:
            run = candidate["run_id"]
            checkpoint = candidate["checkpoint_id"]
            stage, checkpoint_tag, raw_step = checkpoint.split(":")
            step = int(raw_step)
            metadata = d.read_object(Path(candidate["metadata"]))
            ledger = metadata["compute_ledger"]
            evidence = {"paired-eval": paired_slot}
            tools = ["runtime", "replay", "exposure-pt", "telemetry"]
            if stage == "sft":
                tools.append("exposure-sft")
            for tool in tools:
                if tool == "telemetry":
                    metrics = self.root / f"{run}-metrics.jsonl"
                    identity = {
                        "schema_version": 1, "tool": "telemetry", "scope": "measured",
                        "launch_id": run, "run_id": run, "run_id_is_explicit": True, "source_revision": REVISION,
                        "stage": "base_train" if stage == "base" else stage, "checkpoint_tag": checkpoint_tag,
                        "initial_loop_index": 0, "resumed_from_step": None, "world_size": training_world_size,
                        "device_batch_size": metadata["device_batch_size"], "sequence_length": metadata["max_seq_len"],
                    }
                    boundary = dict(attempted_updates=step, attempted_updates_since_launch=step,
                                    completed_updates=step, completed_updates_since_launch=step)
                    positions = metadata["total_batch_size"]
                    accumulation = metadata["batch_size"] // (metadata["device_batch_size"] * training_world_size)
                    measured_step = dict(
                        identity, **boundary, record_type="step", loop_index=step - 1, status="ok",
                        optimizer_step_called=True, optimizer_call_state="executed", scaler_enabled=False, overflow=False,
                        timing={"step_wall": 1.0}, charged_positions=positions, accumulation=accumulation,
                        loss_nats_sum=2 * positions, valid_targets=positions, lr_multiplier=1.0,
                    )
                    terminal = dict(identity, **boundary, record_type="terminal", loop_index=step, status="ok", timing={})
                    metrics.write_text("".join(json.dumps(r) + "\n" for r in (measured_step, terminal)), encoding="utf-8")
                    doc = _telemetry_command(SimpleNamespace(metrics=[metrics], log=None, stage=None, run_id=run))
                else:
                    doc = {"tool": tool, "schema_version": 1, "scope": "measured", "status": "ok", "run_id": run,
                           "source_revision": REVISION}
                if tool == "runtime":
                    doc["checkpoint"] = {"stage": stage, "tag": checkpoint_tag, "step": step,
                                         "meta_sha256": candidate["metadata_sha256"], "compute_ledger": ledger}
                elif tool == "replay":
                    doc, observed = self._make_replay(candidate, world_size=training_world_size,
                                                      **(replay_options or {}).get(run, {}))
                elif tool == "exposure-pt":
                    doc = observed if stage == "base" else doc | {"stage": "base", "inputs": {"sources": {
                        key: {"fingerprint": fingerprint} for key, fingerprint in ledger["stages"][0]["data"]["pretrain"].items()
                    }}}
                elif tool == "exposure-sft":
                    doc = observed
                if override:
                    override(run, tool, doc)
                evidence[tool] = slot(self.root / f"{run}-{tool}.json", doc)
            rows.append({"checkpoint_id": checkpoint, "metadata_sha256": candidate["metadata_sha256"], "run_id": run,
                         "reference_checkpoint_id": ref["checkpoint_id"] if ref else None,
                         "reference_metadata_sha256": ref["metadata_sha256"] if ref else None,
                         "comparison_run_id": "comparison", "evidence": evidence,
                         "feasibility": {"legal": True, "reproducible": True, "selected_path_admitted": True}})
            changes = (origin_overrides or {}).get(run, {})
            if changes is not None:
                rows[-1]["origin"] = self._round_origin(candidate, ref, **changes)
            if strata_pin is not None:
                rows[-1]["strata_prerun_sha256"] = strata_pin
        config = write_json(self.root / "round.json", {"schema_version": 1, "source_revision": REVISION,
            "panel_sha256": self.panel["panel_sha256"], "trials": rows, **(extra or {})})
        return d._after_round(SimpleNamespace(round=config, released=self.released, run_id="round"))

    @staticmethod
    def _native_rank_capture(layout, stage, rank, step, run, inputs_sha, meta_sha, *, start=0, change=False):
        import torch
        from scripts.diagnostics.exposure import ConsumedReceipt

        capture = ConsumedReceipt(stage=stage, rank=rank, layout=layout, start_step=start,
                                  run_id=run, source_revision=REVISION, inputs_sha256=inputs_sha)
        input_dtype = torch.int64 if stage == "base" else torch.int32
        shape = (layout.microbatch, layout.seq_len)
        for update in range(start + 1, step + 1):
            for microbatch in range(layout.accumulation):
                token = update * layout.accumulation + microbatch + rank
                x = torch.full(shape, token, dtype=input_dtype)
                y = torch.full(shape, token + 1, dtype=torch.int64)
                if stage == "sft":
                    y[0, 0] = -1
                if change and update == 1 and microbatch == 0:
                    y[0, 0] = token + 2
                capture.observe(x, y)
            capture.complete(update)
        return capture.artifact(checkpoint_meta_sha256=meta_sha)

    def _make_replay(self, ancestor, *, world_size=1, divergence=False, capture_from=0, capture=True):
        from dataclasses import asdict
        from scripts.diagnostics.exposure import Layout, _run_replay

        folder = Path(ancestor["checkpoint"]).parent
        run = ancestor["run_id"]
        stage, _, raw_step = ancestor["checkpoint_id"].split(":")
        step = int(raw_step)
        data = {"fineweb": "a" * 64} if stage == "base" else {"v9": "a" * 64}
        metadata = Path(ancestor["metadata"])
        saved = d.read_object(metadata)
        for rank in range(world_size):
            (folder / f"optim_{step:06d}_rank{rank}.pt").touch()
        micro = saved["device_batch_size"]
        accumulation = saved["batch_size"] // (micro * world_size)
        batches = step * accumulation
        layout = Layout(saved["max_seq_len"], micro, world_size, accumulation)
        inputs = {"mixture": [["fineweb", 1]] if stage == "base" else "v9:1",
                  "sources": {key: {"fingerprint": fp} for key, fp in data.items()}}
        bytes_digest = d.digest_json(inputs)

        def observed(rank, **options):
            return self._native_rank_capture(layout, stage, rank, step, run, bytes_digest,
                                             ancestor["metadata_sha256"], **options)
        artifact = {
            "schema_version": 1, "scope": "measured emitted stock CPU loader prefix", "status": "ok",
            "tool": "exposure-pt" if stage == "base" else "exposure-sft", "stage": stage,
            "run_id": run, "source_revision": REVISION, "stock_sft_num_iterations": step if stage == "sft" else None,
            "layout": asdict(layout), "inputs": inputs, "inputs_sha256": bytes_digest,
            "stream": {"min_batches_per_rank": batches, "training_comparable_through_batch": batches,
                       "stock_sft_completed_loop_steps_inferred": None,
                       "per_rank": {str(rank): {"batch_digests": observed(rank)["batch_digests"]} for rank in range(world_size)}},
        }
        trace = write_json(folder / "trace.json", artifact)
        left = trace
        if divergence:
            other = dict(artifact, stream=dict(artifact["stream"], per_rank={
                str(rank): {"batch_digests": observed(rank, change=rank == 0)["batch_digests"]}
                for rank in range(world_size)}))
            left = write_json(folder / "alternate-emitted.json", other)
        consumed = ([write_json(folder / f"consumed-rank{rank}.json", observed(rank, start=capture_from))
                     for rank in range(world_size)] if capture else [])
        with patch("scripts.diagnostics.exposure.source_revision", return_value=REVISION):
            result = _run_replay(SimpleNamespace(left=left, right=trace, checkpoint_meta=metadata,
                                                 consumed_receipt=consumed, run_id=run, expect="difference" if divergence else "match"))
        self.assertEqual(result["status"], "ok" if capture else "partial")
        return result, artifact

    def test_spending_calibrates_only_from_bound_completed_ladder_without_changing_freeze(self):
        from scripts.diagnostics.exposure import Layout
        from scripts.diagnostics.release import SEAL_SHA256

        self._fixture_panels(self.root / "ladder-fixture", (40, 5, 6, 7))
        training_layout = {"device": "cuda", "dtype": "bfloat16", "backend": "PyTorch SDPA", "world_size": 2}
        observed_training = {"device_type": "cuda", "dtype": "torch.bfloat16", "backend": "PyTorch SDPA", "world_size": 2,
                             "device": "fixture dual GPU", "torch_version": "fixture", "batch_size": 256}

        def compare_round(receipt, arms, **extra):
            return self._round(receipt, arms, extra=extra, training_world_size=training_layout["world_size"])

        def rung(name, index, cap, direction, *, variant="shared", seeds=(42,)):
            def build_pair(seed):
                ends, slots = {}, {"seed": seed}
                for role, recipe, price in (("reference", "C0", 5), ("candidate", "C1", 6)):
                    tag = f"{name}-{direction}-{variant}-{recipe}-{seed}"
                    context = 16 if role == "candidate" and variant == "context" else 8
                    sft_sequence = 4 if variant == "short_sft" or (role == "candidate" and variant == "sft_length") else 8
                    model_config = {"n_layer": price, "sequence_len": context}
                    pt_batch = 32
                    pt_rows = pt_batch // context
                    pt_cost, sft_cost = price * pt_batch, price * 4 * sft_sequence
                    pt_steps = cap // pt_cost
                    flops = pt_steps * pt_cost + 2 * sft_cost
                    parent_id = f"base:{tag}-pt:{pt_steps}"
                    sft_data = {"sft": {"v9": "a" * 64}}
                    different_lr = role == "candidate" and variant == "lr"
                    micro = 2 if role == "candidate" and variant == "sft_layout" else 1
                    sft_accumulation = 2 // micro
                    metadata = self._base_meta(tag, flops)
                    pt_data = metadata["compute_ledger"]["stages"][0]["data"]
                    pt = metadata["compute_ledger"]["stages"][0]
                    pt.update(model_tag=f"{tag}-pt", step=pt_steps, flops=pt_steps * pt_cost, tokens=pt_steps * pt_batch)
                    metadata["compute_ledger"]["stages"].append(
                        {"stage": "sft", "model_tag": tag, "step": 2, "flops": 2 * sft_cost, "data": sft_data,
                         "tokens": 8 * sft_sequence, "parent": parent_id, "mixture": "v9:1"})
                    metadata.update(model_config=model_config, max_seq_len=sft_sequence, batch_size=4,
                                    device_batch_size=micro, total_batch_size=4 * sft_sequence,
                                    user_config={"mixture": "v9:1", "num_iterations": 2, "max_seq_len": sft_sequence,
                                                 "batch_size": 4, "device_batch_size": micro})
                    correct_role = "candidate" if direction > 0 else "reference" if direction < 0 else None
                    ends[role] = arm = self._arm(
                        tag, lambda s, j: role == correct_role and s == "math/arithmetic" and (variant != "noisy" or j == 0),
                        stage="sft", metadata=metadata)
                    stages = [
                        {"checkpoint_id": parent_id, "positions": pt_steps * pt_batch, "flops": pt_steps * pt_cost,
                         "accumulation": pt_rows // 2, "data": pt_data, "parent": None,
                         "user_config": {"matrix_lr": .01 if different_lr else .02,
                                         "weight_decay": .28 if role == "reference" else .31,
                                         "batch_size": pt_rows, "device_batch_size": 1,
                                         "model_tag": f"{tag}-pt", "num_iterations": pt_steps, "seed": seed}},
                        {"checkpoint_id": arm["checkpoint_id"], "positions": 8 * sft_sequence, "flops": 2 * sft_cost,
                         "accumulation": sft_accumulation, "data": sft_data, "parent": parent_id,
                         "user_config": {"source": "base", "model_tag": f"{tag}-pt", "model_step": pt_steps, "output_tag": tag,
                                         "num_iterations": 2, "max_seq_len": sft_sequence, "batch_size": 4,
                                         "device_batch_size": micro, "mixture": "v9:1"}},
                    ]
                    fields = {"schema_version": 1, "action": "train", "source_revision": REVISION, "lock_sha256": SEAL_SHA256,
                              "run_id": tag, "cache_dir": str(self.root), "candidate": recipe, "seed": seed,
                              "layout": training_layout, "model_config": model_config}
                    launch = d.read_object(Path(arm["launch"]["receipt"]))
                    plan = dict(fields, scope="resolved_plan_not_execution_evidence", stages=stages, effective_pt_cap_flops=cap,
                                flops_per_position=price, planned_lineage_flops=flops,
                                **{f"{key}_sha256": launch["before"][key]["sha256"] for key in ("tokenizer", "token_bytes")})
                    pins = {"manifest_sha256": d.digest_json(plan), "approval_sha256": "e" * 64}
                    folder = Path(arm["checkpoint"]).parent
                    pt_folder = folder / "parent"
                    pt_folder.mkdir()
                    pt_weights = pt_folder / f"model_{pt_steps:06d}.pt"
                    pt_weights.write_bytes(parent_id.encode())
                    pt_meta = write_json(pt_folder / f"meta_{pt_steps:06d}.json", {
                        "step": pt_steps, "model_config": model_config,
                        "user_config": stages[0]["user_config"] | {"resume_from_step": -1, "init_from": None},
                        "compute_ledger": {"train_flops": pt["flops"], "stages": [pt]},
                    })
                    checkpoints = [
                        {"checkpoint_id": parent_id, "lineage_flops": pt_steps * pt_cost,
                         "metadata_sha256": d.sha256(pt_meta)},
                        {k: arm[k] for k in ("checkpoint_id", "metadata_sha256")} | {"lineage_flops": flops},
                    ]
                    for kind, ck, stage in zip(("base", "sft"), checkpoints, stages):
                        layout = Layout(context if kind == "base" else sft_sequence,
                                        stage["user_config"]["device_batch_size"], 2, stage["accumulation"])
                        step = stage["user_config"]["num_iterations"]
                        ck["consumed_receipts"] = []
                        for rank in range(layout.world_size):
                            changed_arm = seed == 137 and role == "candidate" and kind == "sft" and rank == 1
                            capture = self._native_rank_capture(layout, kind, rank, step, tag, d.digest_json(stage["data"]),
                                                                ck["metadata_sha256"],
                                                                change=changed_arm and variant == "mismatch")
                            path = write_json(folder / f"consumed_{kind}_{step:06d}_rank{rank}.json", capture)
                            ck["consumed_receipts"].append({"path": str(path), "sha256": d.sha256(path)})
                            if changed_arm and variant == "missing":
                                path.unlink()  # The completed result retains the pin, but this archived file is absent.
                    result = dict(fields, **pins, scope="completed_explicit_experiment_launch",
                                  runtime_layout=observed_training, checkpoints=checkpoints)
                    result_path = write_json(folder / "result.json", result)
                    attempt_path = write_json(folder / "attempt.json", dict(pins, scope="attempt_not_completion_evidence", plan=plan))
                    slots[role] = {"receipt": str(result_path), "receipt_sha256": d.sha256(result_path),
                                   "attempt": str(attempt_path), "attempt_sha256": d.sha256(attempt_path)}
                    arm["origin"] = slots[role] | {"stages": [
                        checkpoints[0] | {"checkpoint": str(pt_weights), "metadata": str(pt_meta)},
                    ]}
                return ends, slots

            pairs = {seed: build_pair(seed) for seed in seeds}
            receipt = self._pair([{"seed": seed, **pairs[seed][0]} for seed in seeds], contrast_id="shape", rung_id=name)
            if len(seeds) > 1:
                self.assertEqual(receipt["comparison"]["training_seed_provenance"], "verified_native_ancestry")
            path = write_json(self.root / f"ladder-{name}-{direction}-{variant}.json", receipt)
            return ({"rung_id": name, "rung_index": index, "receipt": str(path), "receipt_sha256": d.sha256(path),
                     "endpoints": [slots for _, slots in pairs.values()]}, receipt, pairs[42][0])

        cheap, _, _ = rung("cheap", 0, 800, 1)
        middle, _, _ = rung("middle", 1, 1600, 1)
        anchor, receipt, ends = rung("anchor", 2, 3200, 1)
        reversed_middle, _, _ = rung("middle", 1, 1600, -1)
        tied_middle, _, _ = rung("middle", 1, 1600, 0)
        arms = [(ends["candidate"], ends["reference"]), (ends["reference"], ends["candidate"])]
        spending = {
            "contrast_id": "shape", "planned_seeds": [42, 137],
            "ladder": {"cheap_rung_ids": ["cheap", "middle"], "anchor_rung_id": "anchor",
                       "reference_candidate": "C0", "candidate": "C1"},
            "manual_estimate": {"gpu_hours": 3, "calendar_hours": 5},
            "actions": [{"kind": "replicate", "rung_id": "anchor", "rung_index": 2, "seeds": [137]}],
        }
        for history, status, branch in (
            ([cheap, middle], "missing", "spending_unresolved"),
            ([cheap, middle, dict(anchor, calibrated=True, endpoints=[])], "missing", "spending_unresolved"),
            ([cheap, reversed_middle, anchor], "reversed", "spending_ladder_reversed"),
            ([cheap, tied_middle, anchor], "unresolved", "spending_unresolved"),
            ([cheap, middle, anchor], "supported", "spending_unresolved"),
        ):
            with self.subTest(calibration=status, branch=branch):
                report = compare_round(receipt, arms, spending=dict(spending, history=history))
                self.assertEqual(report["selected_checkpoint"], ends["candidate"]["checkpoint_id"])
                self.assertIsNone(report["audit_reference"])
                self.assertEqual(report["spending_evidence"]["calibration"]["status"], status)
                self.assertEqual(report["next_spend"]["branch"], branch)
                if status == "supported":
                    route = report["next_spend"]
                    self.assertEqual(route["unapproved_actions"][0]["proposal"]["seeds"], [137])
                    self.assertEqual(route["unapproved_actions"][0]["quote"]["status"], "unpriced")
                    self.assertEqual(report["spending_evidence"]["manual_estimates_only"]["scope"],
                                     "not_executable_spending_evidence")
                    latest = report["spending_evidence"]["history"][-1]
                    self.assertEqual(latest["receipt_sha256"], anchor["receipt_sha256"])
                    self.assertEqual(latest["endpoints"][42]["candidate"]["training_layout"], observed_training)
                    self.assertEqual(receipt["seeds"][0]["candidate"]["layout"]["world_size"], 1)
                    exposure = report["spending_evidence"]["history"][0]["consumed_exposures"][42]
                    self.assertEqual(exposure["base"]["common_prefix"]["result"], "match")
                    self.assertEqual(exposure["base"]["charge_delta"], -32)
                    self.assertEqual(exposure["base"]["positions_after_common_prefix"], {"reference": 32, "candidate": 0})
                    self.assertEqual(exposure["sft"]["common_prefix"]["result"], "match")
                    self.assertEqual(exposure["sft"]["position_delta"], 0)
                    self.assertEqual(exposure["sft"]["charge_delta"], 64)
                    self.assertEqual(exposure["sft"]["arms"]["candidate"]["realized_charge"], 384)
                    self.assertEqual(exposure["sft"]["arms"]["candidate"]["expected_charge"], 384)
        noisy_cheap, early_receipt, _ = rung("cheap", 0, 800, 1, variant="noisy")
        noisy_middle, noisy_receipt, _ = rung("middle", 1, 1600, 1, variant="noisy")
        repeated_anchor, _, _ = rung("anchor", 2, 3200, 1, variant="replicated", seeds=(42, 137))
        noisy = noisy_receipt["comparison"]["macro"]
        self.assertGreater(noisy["delta"], 0)
        self.assertLess(noisy["delta"], .01)
        self.assertLessEqual(noisy["item_interval_95"][0], 0)
        self.assertEqual(early_receipt["comparison"]["macro"]["item_interval_95"], noisy["item_interval_95"])
        promotion = dict(spending, actions=[
            *spending["actions"],
            {"kind": "replicate", "rung_id": "middle", "rung_index": 1, "seeds": [137]},
            {"kind": "higher_rung", "rung_id": "higher", "rung_index": 3, "seeds": [42, 137]},
        ])
        for history, status, expected_rung in (
            ([cheap, noisy_middle, repeated_anchor], "directional_only", "middle"),
            ([cheap, noisy_middle, anchor], "directional_only", "middle"),
            ([noisy_cheap, middle, repeated_anchor], "supported", "higher"),
        ):
            with self.subTest(uncertainty=status, rung=expected_rung):
                report = compare_round(receipt, arms, spending=dict(promotion, history=history))
                self.assertEqual(report["selected_checkpoint"], ends["candidate"]["checkpoint_id"])
                self.assertIsNone(report["audit_reference"])
                self.assertEqual(report["next_spend"]["branch"], "spending_unresolved")
                calibration = report["spending_evidence"]["calibration"]
                self.assertEqual(calibration["status"], status)
                self.assertEqual(calibration["direction"], "candidate_gain")
                self.assertEqual(set(calibration["calibration_pair_item_intervals_95"]), {"middle", "anchor"})
                self.assertEqual(calibration["unresolved_rung_ids"], ["middle"] if status == "directional_only" else [])
                actions = report["next_spend"]["unapproved_actions"]
                self.assertEqual([a["proposal"]["rung_id"] for a in actions], [expected_rung])
        more_seeds = dict(spending, planned_seeds=[42, 137, 271], history=[cheap, noisy_middle, repeated_anchor],
                          actions=[{"kind": "replicate", "rung_id": "anchor", "rung_index": 2, "seeds": [271]}])
        unresolved = compare_round(receipt, arms, spending=more_seeds)
        self.assertEqual(unresolved["next_spend"]["branch"], "spending_unresolved")
        self.assertEqual(unresolved["next_spend"]["discriminating_action"]["rung_ids"], ["middle"])
        self.assertEqual(unresolved["next_spend"]["unapproved_actions"], [])
        nonadjacent = compare_round(receipt, arms, spending=dict(
            promotion, history=[cheap, middle, dict(repeated_anchor, rung_index=3)]))
        self.assertEqual(nonadjacent["next_spend"]["branch"], "spending_unresolved")
        self.assertEqual(nonadjacent["next_spend"]["blocker_rung_ids"], ["middle", "anchor"])
        self.assertEqual(nonadjacent["spending_evidence"]["calibration"]["reasons"], ["last_cheap_and_anchor_not_adjacent"])
        for variant, status, key in (("missing", "missing", "missing_exposure"),
                                     ("mismatch", "unresolved", "nonmatching_exposure")):
            with self.subTest(extra_seed_exposure=variant):
                repeated_anchor, _, _ = rung("anchor", 2, 3200, 1, variant=variant, seeds=(42, 137))
                report = compare_round(receipt, arms, spending=dict(spending, history=[cheap, middle, repeated_anchor]))
                self.assertEqual(report["selected_checkpoint"], ends["candidate"]["checkpoint_id"])
                self.assertEqual(report["next_spend"]["branch"], "spending_unresolved")
                evidence = report["spending_evidence"]
                self.assertEqual(evidence["calibration"]["status"], status)
                self.assertEqual(evidence["calibration"][key], {"anchor": {137: ["sft"]}})
                common = evidence["history"][-1]["consumed_exposures"][137]["sft"]["common_prefix"]
                if variant == "mismatch":
                    self.assertEqual(common["first_mismatch"], {"batch": 1, "rank": 1, "fields": ["y", "mask"]})
                else:
                    self.assertEqual(common["result"], "missing_capture")
        wrong = dict(anchor, endpoints=[dict(anchor["endpoints"][0], candidate=middle["endpoints"][0]["candidate"])])
        with self.assertRaisesRegex(ValueError, "realized lineage differs from the scored terminal checkpoint"):
            compare_round(receipt, arms, spending=dict(spending, history=[cheap, middle, wrong]))
        pair = anchor["endpoints"][0]
        endpoint = pair["candidate"]
        completed = d.read_object(Path(endpoint["receipt"]))
        attempt = d.read_object(Path(endpoint["attempt"]))
        attempt["plan"]["flops_per_position"] += 1
        unpriced = write_json(self.root / "altered-pricing-attempt.json", attempt)
        wrong_charge = dict(anchor, endpoints=[dict(pair, candidate=dict(
            endpoint, attempt=str(unpriced), attempt_sha256=d.sha256(unpriced)))])
        with self.assertRaisesRegex(ValueError, "stage charge differ from the resolved pricing"):
            compare_round(receipt, arms, spending=dict(spending, history=[cheap, middle, wrong_charge]))

        def anchor_with_layout(**changes):
            alternate = write_json(self.root / "alternate-training-layout.json",
                                   dict(completed, runtime_layout=observed_training | changes))
            return dict(anchor, endpoints=[dict(pair, candidate=dict(
                endpoint, receipt=str(alternate), receipt_sha256=d.sha256(alternate)))])

        invalid_layout = anchor_with_layout(world_size=1)
        with self.assertRaisesRegex(ValueError, "training runtime layout differs from its planned layout"):
            compare_round(receipt, arms, spending=dict(spending, history=[cheap, middle, invalid_layout]))
        changed_device = anchor_with_layout(device="different fixture GPUs")
        unmatched = compare_round(receipt, arms, spending=dict(spending, history=[cheap, middle, changed_device]))
        self.assertEqual(unmatched["spending_evidence"]["calibration"]["reasons"], ["training_runtime_layout_differs"])
        self.assertEqual(unmatched["next_spend"]["branch"], "spending_unresolved")
        self.assertEqual(unmatched["selected_checkpoint"], ends["candidate"]["checkpoint_id"])
        for variant, reason in (("lr", "pt_nominal_controls_differ"), ("sft_layout", "sft_readout_controls_differ")):
            with self.subTest(mismatched_control=variant):
                varied_cheap, _, _ = rung("cheap", 0, 800, 1, variant=variant)
                varied_middle, _, _ = rung("middle", 1, 1600, 1, variant=variant)
                varied_anchor, varied_receipt, varied_ends = rung("anchor", 2, 3200, 1, variant=variant)
                varied_arms = [(varied_ends["candidate"], varied_ends["reference"]),
                               (varied_ends["reference"], varied_ends["candidate"])]
                baseline = compare_round(varied_receipt, varied_arms)
                varied = compare_round(varied_receipt, varied_arms,
                                       spending=dict(spending, history=[varied_cheap, varied_middle, varied_anchor]))
                calibration = varied["spending_evidence"]["calibration"]
                self.assertEqual(calibration["status"], "unresolved")
                reasons = [reason] if variant == "lr" else [reason, "unmatched_consumed_stage_exposure"]
                self.assertEqual(calibration["reasons"], reasons)
                self.assertEqual(varied["next_spend"]["branch"], "spending_unresolved")
                self.assertNotIn("quote", varied["next_spend"])
                self.assertNotIn("proposal", varied["next_spend"])
                self.assertEqual(baseline["selected_checkpoint"], varied_ends["candidate"]["checkpoint_id"])
                for field in ("selected_checkpoint", "audit_reference", "eligible_order"):
                    self.assertEqual(varied[field], baseline[field])
        for variant, expected in (("context", "different_model_context"),
                                  ("sft_length", "different_sft_sequence_length"), ("short_sft", "match")):
            with self.subTest(geometry=variant):
                low, _, _ = rung("cheap", 0, 800, 1, variant=variant)
                mid, _, _ = rung("middle", 1, 1600, 1, variant=variant)
                high, scores, endpoints = rung("anchor", 2, 3200, 1, variant=variant)
                compared = compare_round(scores, [(endpoints["candidate"], endpoints["reference"]),
                                                  (endpoints["reference"], endpoints["candidate"])],
                                         spending=dict(spending, history=[low, mid, high]))
                self.assertEqual(compared["selected_checkpoint"], endpoints["candidate"]["checkpoint_id"])
                self.assertIsNone(compared["audit_reference"])
                self.assertIsNone(compared["compliance_fallback_checkpoint"])
                self.assertEqual([row["model_context_tokens"] for row in compared["trials"]],
                                 [16 if variant == "context" else 8, 8])
                self.assertEqual([row["training_sequence_tokens"] for row in compared["trials"]],
                                 [8 if variant == "context" else 4, 4 if variant == "short_sft" else 8])
                self.assertEqual([row["checkpoint_layout"] for row in compared["trials"]], [LAYOUT, LAYOUT])
                evidence = compared["spending_evidence"]
                self.assertEqual(evidence["calibration"]["status"], "supported" if expected == "match" else "unresolved")
                stages = evidence["history"][-1]["consumed_exposures"][42]
                for stage in stages.values():
                    self.assertEqual(stage["common_prefix"]["result"], expected)
                sft = stages["sft"]
                self.assertEqual(sft["position_delta"], -32 if variant == "sft_length" else 0)
                self.assertEqual(sft["charge_delta"], {"context": 64, "sft_length": -128, "short_sft": 32}[variant])
                if variant == "context":
                    with self.assertRaisesRegex(ValueError, "origin model context differs from the scored metadata"):
                        self._round(scores, [(endpoints["candidate"], endpoints["reference"])], training_world_size=2,
                                    origin_overrides={endpoints["candidate"]["run_id"]: {"model_config": {"sequence_len": 8}}})
        other_anchor, _, _ = rung("anchor", 2, 3200, 1, variant="different")
        bad = lambda run, tool, doc: doc.update(status="failed") if (run, tool) == (
            ends["reference"]["run_id"], "runtime") else None
        extra = {"diagnose_checkpoint": ends["reference"]["checkpoint_id"]}
        with patch("scripts.diagnostics.spending.quote_action", return_value={"status": "affordable"}) as quote:
            report = self._round(receipt, arms, bad, training_world_size=2, extra={
                **extra, "spending": dict(spending, history=[cheap, middle, other_anchor])})
        self.assertEqual(report["selected_checkpoint"], ends["candidate"]["checkpoint_id"])
        self.assertEqual(report["next_experiment"]["branch"], "parity_failure")
        self.assertEqual(report["next_spend"]["branch"], "matched_replication")
        self.assertEqual(report["next_spend"]["proposal"]["rung_id"], "anchor")
        quote.assert_called_once()
        with patch("scripts.diagnostics.spending.quote_action") as quote:
            report = self._round(receipt, arms, bad, training_world_size=2, extra={
                **extra, "spending": dict(spending, history=[cheap, middle, anchor])})
        self.assertEqual(report["next_experiment"]["branch"], "parity_failure")
        self.assertEqual(report["next_spend"]["blocker_checkpoints"], [ends["reference"]["checkpoint_id"]])
        quote.assert_not_called()

    def test_item_typed_assertion_and_format_observations_route_differently(self):
        a = self._arm("model", lambda subset, i: subset.startswith("math/"))
        b = self._arm("reference", lambda subset, i: subset == "code/mbpp_easy" and i == 0)
        pairs = [{"seed": 42, "candidate": a, "reference": b}]
        no_trace = self._round(self._pair(pairs), [(a, b), (b, a)])
        self.assertEqual(no_trace["next_experiment"]["branch"], "code_scorer_failure_unresolved")
        row = d.read_official_rows(Path(a["rows"]), self.panel)["code/mbpp_easy", self.panel["membership"]["code/mbpp_easy"][0]]
        for label, evidence, expected_parity, branch in (
            ("test_assertion_failure", {"execution": {"status": "observed", "exception_type": "AssertionError", "failure_origin": "test"}},
             "exact", "code_test_contract_regression"),
            ("execution_exception", {"execution": {"status": "observed", "exception_type": "NameError", "failure_origin": "test"}},
             "exact", "code_execution_regression"),
            ("unterminated_code_fence", {"parser": {"status": "observed", "format_observations": ["unterminated_code_fence"]}},
             "not_observed", "observed_extraction_regression"),
            ("observed_generation_cap", {"termination": {"status": "observed", "kind": "generation_cap", "terminal_token": None,
                                                          "steps": 8, "limit": 8, "limit_sources": ["remaining_context"]}},
             "not_observed", "response_fit_regression"),
            ("syntax_error", {"syntax": {"status": "observed", "kind": "syntax_error"}},
             "not_observed", "code_syntax_regression"),
        ):
            index_keys = {"schema_version": 1, "panel": "development", "panel_sha256": self.panel["panel_sha256"],
                          "source_revision": REVISION}
            trace = write_json(self.root / "trace.json", {**index_keys, "tool": "diagnosis-trace", "layout": LAYOUT,
                "checkpoint_id": a["checkpoint_id"], "metadata_sha256": a["metadata_sha256"],
                "official_launch_sha256": a["launch"]["receipt_sha256"], "official_rows_sha256": a["rows_sha256"],
                "official_summary_sha256": a["summary_sha256"], "official_row": row,
                "replayed_official_row": row if expected_parity == "exact" else None,
                "replayed_generation_row": {k: row[k] for k in d._GENERATION_ROW_FIELDS},
                "generation_parity": "exact", "scorer_parity": expected_parity,
                "parity": expected_parity, "observed_labels": [label], "evidence": evidence})
            index = write_json(self.root / "diagnosis.json", {**index_keys, "tool": "diagnose", "status": "ok",
                "observations": [{"trace": str(trace), "trace_sha256": d.sha256(trace)}]})
            receipt = self._pair(pairs, diagnosis=index)
            self.assertEqual(receipt["diagnoses"]["items"][0]["id"], row["id"])
            report = self._round(receipt, [(a, b), (b, a)])
            self.assertEqual(report["next_experiment"]["branch"], branch)
            self.assertEqual(report["selected_checkpoint"], a["checkpoint_id"])
        partial = self._round(dict(receipt, status="partial"), [(a, b), (b, a)],
                              extra={"diagnose_checkpoint": a["checkpoint_id"]})
        self.assertEqual(partial["trials"][0]["typed_regression_counts"], {})
        self.assertEqual(partial["next_experiment"]["branch"], "missing_evidence")

    def test_mixed_loop_target_flips_route_despite_equal_aggregate_accuracy(self):
        import torch
        from scripts.diagnostics.probes import LoopOutput, compare_loop

        class Loop(torch.nn.Module):
            config = SimpleNamespace(sequence_len=8, vocab_size=3)

            def diagnostic_loop_logits(self, tokens, passes):
                logits = torch.zeros(*tokens.shape, 3, device=tokens.device)
                logits[..., passes] = 5.0
                return logits

            def forward(self, tokens):
                return self.diagnostic_loop_logits(tokens, passes=2)

        examples = [{"id": "composition", "tokens": [0, 1, 2], "mask": [0, 1, 1]}]
        frozen = write_json(self.root / "loop-examples.json", examples)
        checkpoint = {"stage": "base", "tag": "loop", "step": 2, "meta_sha256": "b" * 64}
        loop = compare_loop(Loop(), examples, "cpu")
        def bind(probe):
            probe.update(schema_version=1, tool="loop-probe", run_id="loop", source_revision=REVISION,
                         checkpoint=checkpoint, example_source={"sha256": d.sha256(frozen)})
            path = write_json(self.root / "loop-receipt.json", probe)
            slot = {"examples": str(frozen), "examples_sha256": d.sha256(frozen),
                    "receipt": str(path), "receipt_sha256": d.sha256(path)}
            pinned = d._bound_receipt(self.root, slot, "loop-probe", REVISION, "loop", {})
            return d._loop_evidence(self.root, slot, pinned, checkpoint)

        bound = bind(loop)
        self.assertEqual(bound["effect"], "mixed_target_flips")
        self.assertEqual(bound["examples"][0]["wrong_to_correct_targets"], 1)
        self.assertEqual(bound["examples"][0]["correct_to_wrong_targets"], 1)
        focus = {"findings": [f"loop_{bound['effect']}"], "missing_evidence": [], "exclusions": []}
        self.assertEqual(d._next_experiment([focus], focus)["branch"], "loop_mixed_target_flips")
        self.assertEqual(bound["activation"]["status"], "not_observed")

        class LoopWithMovement(Loop):
            def diagnostic_loop_logits(self, tokens, passes):
                visits = [{"slot": 0, "matrix_owner": 0, "output_rms": 1.0, "residual_change_rms": 0.25}]
                if passes == 2:
                    visits.append(dict(visits[0], slot=1))
                return LoopOutput(super().diagnostic_loop_logits(tokens, passes=2), logical_visits=tuple(visits),
                                  second_pass_delta_rms=0.5 if passes == 2 else None)

            def forward(self, tokens):
                return self.diagnostic_loop_logits(tokens, passes=2).logits

        noop = compare_loop(LoopWithMovement(), examples, "cpu")
        bound = bind(noop)
        self.assertEqual(bound["activation"]["status"], "observed")
        self.assertEqual(bound["activation"]["complete_examples"], 1)
        self.assertEqual(bound["activation"]["receipt_sha256"], d.sha256(Path(bound["activation"]["receipt"])))
        focus = dict(focus, findings=[f"loop_{bound['effect']}"], loop_evidence=bound)
        recommendation = d._next_experiment([focus], focus)
        self.assertEqual(recommendation["branch"], "loop_second_pass_noop")
        self.assertEqual(recommendation["activation_evidence"], bound["activation"])
        self.assertIn("same-cost non-recurrent control", recommendation["action"])
        self.assertIn("backout boundary", recommendation["action"])
        noop["examples"][0]["logical_visits"][1][0]["matrix_owner"] = 9
        with self.assertRaisesRegex(ValueError, "matching loop visit owners differ"):
            bind(noop)

    def test_only_consumed_matched_endpoints_justify_position_matched_followup(self):
        left, right = "base:left:2", "base:right:3"
        records = [{"checkpoint_id": i, "reference_checkpoint_id": ref, "lineage_checkpoint_pins": {
                       i: {"meta_sha256": char * 64}},
                    "findings": [], "missing_evidence": [], "exclusions": []}
                   for i, ref, char in ((left, right, "a"), (right, left, "b"))]
        endpoints = {side: {"checkpoint_id": route["checkpoint_id"], "source_revision": REVISION,
                            "checkpoint": route["lineage_checkpoint_pins"][route["checkpoint_id"]],
                            "charged_positions": n, "endpoint": {"totals": {"padded_positions": n}}}
                     for route, side, n in zip(records, ("left", "right"), (16, 24), strict=True)}
        receipt = {"tool": "exposure-match", "schema_version": 1, "status": "ok", "stage": "base", "run_id": "match",
                   "source_revision": REVISION, "arms": endpoints, "endpoint_evidence_scope": "matched_to_consumed_receipts",
                   "matched_flops": {"within_tolerance": True}, "shared_prefix": {"complete": True,
                       "comparison": {"result": "match", "inputs_identical": True}, "scope": "matched_to_consumed_receipts"},
                   "endpoint_delta": {"padded_positions_delta": 8, "sft_masks": {}, "sources": {
                       "web": {"repeat_placement_share": {"expected_count_delta_at_left_rate": 1, "count_delta_beyond_left_rate": 3}}}},
                   "extensions_from_shared_prefix": {}, "follow_up": {"recommendation": "matched_position_contrast"}}
        path = self.root / "matched.json"
        cases = (
            (receipt, "matched_position_contrast"),
            (dict(receipt, matched_flops={"within_tolerance": False}), "no_diagnostic_follow_up"),
            (dict(receipt, shared_prefix=receipt["shared_prefix"] | {
                 "comparison": {"result": "match", "inputs_identical": False}}), "no_diagnostic_follow_up"),
            (dict(receipt, endpoint_evidence_scope="emitted_or_unobserved"), "matched_exposure_unresolved"),
        )
        matches = []
        for current, branch in cases:
            write_json(path, current)
            match = d._matched_exposures(self.root, [{"run_id": "match", "receipt": str(path),
                                         "receipt_sha256": d.sha256(path)}], records, REVISION, {})
            self.assertEqual(match[0]["endpoint_delta"]["padded_positions_delta"], 8)
            self.assertEqual(d._next_experiment(records, records[1], match)["branch"], branch)
            matches.extend(match)
        divergence = dict(matches[0], follow_up="localize_consumed_prefix_divergence", receipt_sha256="e" * 64)
        recommendation = d._next_experiment(records, records[1], [matches[-1], *matches[:1], divergence])
        self.assertEqual(recommendation["branch"], "matched_exposure_divergence")
        self.assertEqual(recommendation["exposure_receipt_sha256"], divergence["receipt_sha256"])

    def test_native_fixed_rl_metadata_can_freeze_using_parent_replay(self):
        from scripts.diagnostics.probes import _rl_command

        parent_metadata = self._base_meta("parent", 80)
        parent = self._arm("parent", lambda s, i: False, metadata=parent_metadata)
        ledger = {"train_flops": 100, "stages": [*parent_metadata["compute_ledger"]["stages"],
            {"stage": "rl", "model_tag": "child", "step": 2, "flops": 20, "rollout_flops": 5,
             "math_tokens": 1024.0, "code_tokens": 0.0, "parent": parent["checkpoint_id"],
             "data": {"rl": {"fixed_math": "b" * 64}}},
        ]}
        child = self._arm("child", lambda s, i: True, stage="rl", metadata={"model_config": {}, "compute_ledger": ledger})
        paired = self._pair([{"seed": 42, "reference": parent, "candidate": child}])
        replay, exposure = self._make_replay(parent)
        native_meta = Path(child["metadata"])
        rl = _rl_command(SimpleNamespace(observations=None, log=None, metadata=native_meta, run_id="child"))
        self.assertEqual(rl["status"], "partial")  # No trajectory data was captured.
        runtime = {"schema_version": 1, "tool": "runtime", "status": "ok", "run_id": "child", "source_revision": REVISION,
                   "checkpoint": {"stage": "rl", "tag": "child", "step": 2,
                                  "meta_sha256": d.sha256(native_meta), "compute_ledger": ledger}}
        slots = {}
        for tool, receipt in (("runtime", runtime), ("rl-probe", rl), ("replay", replay), ("exposure-pt", exposure), ("paired-eval", paired)):
            path = write_json(self.root / f"{tool}.json", receipt)
            slots[tool] = {"receipt": str(path), "receipt_sha256": d.sha256(path)}
        slots["replay"].update(run_id="parent", checkpoint_id=parent["checkpoint_id"])
        slots["replay"].update({k: parent[k] for k in ("checkpoint", "metadata", "metadata_sha256")})
        slots["exposure-pt"]["run_id"] = "parent"
        trial = {"checkpoint_id": child["checkpoint_id"], "metadata_sha256": child["metadata_sha256"], "run_id": "child",
                 "reference_checkpoint_id": parent["checkpoint_id"], "reference_metadata_sha256": parent["metadata_sha256"],
                 "comparison_run_id": "comparison", "evidence": slots,
                 "origin": self._round_origin(child, parent),
                 "feasibility": {"legal": True, "reproducible": True, "selected_path_admitted": True}}
        trial["stage_pins"] = [{k: parent[k] for k in
                                ("checkpoint_id", "checkpoint", "metadata", "metadata_sha256")}]
        config = {"schema_version": 1, "source_revision": REVISION, "panel_sha256": self.panel["panel_sha256"], "trials": [trial]}
        path = write_json(self.root / "round.json", config)
        args = SimpleNamespace(round=path, released=self.released, run_id="round")
        with patch.object(d, "_stream_sha256", wraps=d._stream_sha256) as read:
            report = d._after_round(args)
        self.assertFalse(any(call.args[0].name == parent["checkpoint"] for call in read.call_args_list))
        self.assertEqual(report["selected_checkpoint"], child["checkpoint_id"])
        self.assertNotIn("rl_ledger_binding", report["trials"][0]["missing_evidence"])
        self.assertIsNone(report["audit_reference"])  # The parent's separate feasibility was not supplied.
        # Even an internally consistent probe must agree with the trial's metadata pin.
        rl["metadata_sha256"] = rl["sources"]["metadata"]["sha256"] = "0" * 64
        rl_receipt = write_json(Path(slots["rl-probe"]["receipt"]), rl)
        slots["rl-probe"]["receipt_sha256"] = d.sha256(rl_receipt)
        write_json(path, config)
        with self.assertRaises(ValueError):
            d._after_round(args)
        # The real D04 verifier can attest a different file under the same stage/tag/step;
        # it still cannot be substituted for the selected child's ancestor.
        rl["metadata_sha256"] = rl["sources"]["metadata"]["sha256"] = d.sha256(native_meta)
        write_json(rl_receipt, rl)
        slots["rl-probe"]["receipt_sha256"] = d.sha256(rl_receipt)
        wrong_metadata = self._base_meta("parent", 81)
        write_json(Path(parent["metadata"]), wrong_metadata)
        alternate = dict(parent, metadata_sha256=d.sha256(Path(parent["metadata"])))
        alternate_replay, _ = self._make_replay(alternate)
        replay_path = write_json(Path(slots["replay"]["receipt"]), alternate_replay)
        slots["replay"].update(metadata_sha256=alternate["metadata_sha256"], receipt_sha256=d.sha256(replay_path))
        write_json(path, config)
        with self.assertRaisesRegex(ValueError, "D04 ancestor metadata differs from the child ledger prefix"):
            d._after_round(args)

    def test_score_wins_despite_zero_item_lower_bound_and_failed_arm_is_excluded(self):
        a = self._arm("a", lambda s, j: s == "code/mbpp_easy" and j == 0)
        b = self._arm("b", lambda s, j: False)
        receipt = self._pair([{"seed": 42, "reference": b, "candidate": a}])
        receipt["comparison"]["macro"]["item_interval_95"] = [-.01, .1]
        self.assertEqual(self._round(receipt, [(a, b), (b, a)])["selected_checkpoint"], a["checkpoint_id"])
        failed = lambda run, tool, doc: doc.update(status="failed") if (run, tool) == ("a", "runtime") else None
        report = self._round(receipt, [(a, b), (b, a)], failed)
        self.assertEqual(report["selected_checkpoint"], b["checkpoint_id"])
        self.assertIsNone(report["audit_reference"])
        self.assertIn("runtime_failure", report["trials"][0]["exclusions"])
        self.assertEqual(report["next_experiment"]["focus_checkpoint"], b["checkpoint_id"])
        self.assertNotEqual(report["next_experiment"]["branch"], "parity_failure")
        diagnosed = self._round(receipt, [(a, b), (b, a)], failed,
                                extra={"diagnose_checkpoint": a["checkpoint_id"]})
        self.assertEqual(diagnosed["selected_checkpoint"], b["checkpoint_id"])
        self.assertEqual(diagnosed["next_experiment"]["branch"], "parity_failure")

    def test_selection_needs_matching_fresh_consumed_replay_even_when_diagnostic_is_ok(self):
        arm = self._arm("a", lambda s, j: True)
        receipt = self._pair([{"seed": 42, "reference": None, "candidate": arm}])
        for options in ({"divergence": True}, {"capture_from": 1}, {"capture": False}):
            with self.subTest(options=options):
                report = self._round(receipt, [(arm, None)], replay_options={"a": options})
                self.assertIsNone(report["selected_checkpoint"])
                self.assertEqual(report["eligible_order"], [])
                trial = report["trials"][0]
                self.assertEqual(trial["macro"], 1)
                if options.get("divergence"):
                    self.assertIn("fresh_consumed_replay_mismatch", trial["exclusions"])
                    self.assertEqual(trial["replay_first_mismatch"], {"batch": 1, "rank": 0, "fields": ["y"]})
                    self.assertEqual(report["next_experiment"]["branch"], "exposure_divergence")
                else:
                    self.assertIn("fresh_consumed_replay_match", trial["missing_evidence"])
                    self.assertEqual(report["next_experiment"]["branch"], "parity_unresolved")

    def test_legacy_replay_fresh_flag_without_an_exact_checkpoint_bound_does_not_freeze(self):
        arm = self._arm("a", lambda s, j: True)
        receipt = self._pair([{"seed": 42, "reference": None, "candidate": arm}])
        for bound in (None, 1, 3):
            with self.subTest(bound=bound):
                def override(_run, tool, doc):
                    if tool == "replay":
                        self.assertTrue(doc["fresh_consumed_comparison"])
                        self.assertEqual(doc["comparison"]["checkpoint_bounded_through_batch"], 2)
                        if bound is None:
                            doc["comparison"].pop("checkpoint_bounded_through_batch")
                        else:
                            doc["comparison"]["checkpoint_bounded_through_batch"] = bound

                report = self._round(receipt, [(arm, None)], override=override)
                self.assertIsNone(report["selected_checkpoint"])
                self.assertIn("fresh_consumed_replay_match", report["trials"][0]["missing_evidence"])
                self.assertEqual(report["next_experiment"]["branch"], "parity_unresolved")

    def test_exact_development_ties_use_realized_flops_then_checkpoint_id(self):
        a = self._arm("a", lambda s, j: False, metadata=self._base_meta("a", 101))
        b = self._arm("b", lambda s, j: False)
        c = self._arm("c", lambda s, j: False)

        def without_runtime_metadata(arm):
            def override(run_id, tool, doc):
                if run_id == arm["run_id"] and tool == "runtime":
                    doc["checkpoint"].pop("meta_sha256")
            return override

        for other in (a, c):
            with self.subTest(other=other["checkpoint_id"]):
                receipt = self._pair([{"seed": 42, "reference": other, "candidate": b}])
                report = self._round(receipt, [(other, b), (b, other)])
                self.assertEqual(report["eligible_order"], [b["checkpoint_id"], other["checkpoint_id"]])
                lower = self._round(receipt, [(other, b), (b, other)], without_runtime_metadata(other))
                self.assertEqual(lower["selected_checkpoint"], b["checkpoint_id"])
                self.assertEqual(lower["next_experiment"]["focus_checkpoint"], b["checkpoint_id"])
                self.assertEqual(lower["next_experiment"]["branch"], "no_diagnostic_follow_up")
                diagnosed = self._round(receipt, [(other, b), (b, other)], without_runtime_metadata(other),
                                        extra={"diagnose_checkpoint": other["checkpoint_id"]})
                self.assertEqual(diagnosed["next_experiment"]["branch"], "parity_unresolved")
                higher = self._round(receipt, [(other, b), (b, other)], without_runtime_metadata(b))
                self.assertIsNone(higher["selected_checkpoint"])
                self.assertEqual(higher["best_verified_checkpoint"], other["checkpoint_id"])

    def test_solo_development_score_requires_both_locked_tokenizer_artifacts(self):
        arm = self._arm("wrong-tokenizer", lambda s, i: True, tokenizer_bytes=b"wrong tokenizer")
        comparison = self._pair([{"seed": 42, "reference": None, "candidate": arm}])
        with self.assertRaisesRegex(ValueError, "score tokenizer or token-byte map differs"):
            self._round(comparison, [(arm, None)])
        locked = self._arm("right-tokenizer", lambda s, i: True)
        comparison = self._pair([{"seed": 42, "reference": None, "candidate": locked}])
        comparison["seeds"][0]["candidate"]["source_and_tokenizer"]["token_bytes_sha256"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "score tokenizer or token-byte map differs"):
            self._round(comparison, [(locked, None)])

    def test_singleton_has_no_audit_reference_and_receipt_mismatch_refused(self):
        arm = self._arm("a", lambda s, j: False)
        receipt = self._pair([{"seed": 42, "reference": None, "candidate": arm}])
        self.assertIsNone(receipt["comparison"])
        report = self._round(receipt, [(arm, None)])
        self.assertEqual(report["selected_checkpoint"], arm["checkpoint_id"])
        self.assertIsNone(report["audit_reference"])
        mismatch = lambda run, tool, doc: doc.update(source_revision="other") if tool == "replay" else None
        with self.assertRaisesRegex(ValueError, "source revision mismatch"):
            self._round(receipt, [(arm, None)], mismatch)

    def test_score_rows_cannot_be_relabelled_as_another_seed_or_reference(self):
        arm = self._arm("winner", lambda s, j: True)
        original = self._arm("original", lambda s, j: False)
        alternate = self._arm("alternate", lambda s, j: False)
        solo = self._pair([{"seed": 42, "reference": None, "candidate": arm}])
        paired = self._pair([{"seed": 42, "reference": original, "candidate": arm}])
        reused = self._pair([{"seed": 42, "reference": alternate, "candidate": arm}])
        solo_result = self._round(solo, [(arm, None)])
        self.assertEqual(solo_result["selected_checkpoint"], arm["checkpoint_id"])
        self.assertIsNone(solo_result["audit_reference"])
        reciprocal = self._round(paired, [(arm, original), (original, arm)])
        self.assertEqual(reciprocal["selected_checkpoint"], arm["checkpoint_id"])
        self.assertIsNone(reciprocal["audit_reference"])
        self.assertEqual(reciprocal["audit_reference_status"], "reference_archives_unavailable")
        self.assertTrue(d.digest(reciprocal["trials"][0]["origin_receipt_sha256"]))

        for original_reference in (None, original["checkpoint_id"]):
            with self.subTest(original_reference=original_reference), self.assertRaisesRegex(
                ValueError, "trial reference differs from the completed runner's preregistered reference"
            ):
                self._round(reused, [(arm, alternate)], origin_overrides={
                    arm["run_id"]: {"reference_checkpoint_id": original_reference},
                })
        failures = (
            (None, "scored trial requires a completed runner origin"),
            ({"seed": 137}, "actual seed 42"),
            ({"selection_bound": False}, "does not bind a preregistered reference decision"),
            ({"lock_sha256": "0" * 64}, "active lock"),
            ({"checkpoints": [{"checkpoint_id": arm["checkpoint_id"],
                               "metadata_sha256": "0" * 64}]}, "scored checkpoint and metadata binding"),
        )
        for change, message in failures:
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, message):
                self._round(solo, [(arm, None)], origin_overrides={arm["run_id"]: change})

    def test_cli_emits_one_json_receipt_and_clean_input_error(self):
        from scripts.diagnostics.__main__ import main

        stdout, stderr = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            self.assertEqual(main(["--run-id", "test", "partition", "--released", str(self.released)]), 0)
            self.assertEqual(main(["--run-id", "test", "partition", "--released", str(self.root / "missing")]), 2)
        self.assertEqual(json.loads(stdout.getvalue())["tool"], "partition")
        self.assertNotIn("Traceback", stderr.getvalue())

    def test_explicit_official_launch_refuses_missing_isolation_before_any_run(self):
        with patch.object(d.subprocess, "run") as launch:
            with self.assertRaisesRegex(ValueError, "isolated-offline"):
                d._capture_eval(SimpleNamespace(execute=True, isolated_offline=False))
        launch.assert_not_called()

    def test_development_launcher_is_pinned_around_exact_native_command_and_not_a_sandbox_claim(self):
        self._arm("wrapped", lambda s, i: False, launcher_drift="unchanged")
        launch = d.read_object(self.root / "wrapped" / "launch.json")
        binding = launch["development_launcher"]
        self.assertEqual(binding["sha256"], d.sha256(Path(binding["path"])))
        self.assertEqual(binding["executable_sha256"], d.sha256(Path(binding["argv_prefix"][0])))
        self.assertEqual(binding["launch_argv"], [*binding["argv_prefix"], "--", *binding["native_argv"]])
        self.assertEqual(launch["experiment_manifest_sha256"], "e" * 64)
        self.assertEqual(launch["scorer_layout_evidence"], {
            "scope": "operator_reviewed_launcher_pre_exec", "layout": LAYOUT, "device_uuids": []})
        self.assertEqual(launch["isolation"]["scope"], "operator_attested_external_isolation")
        self.assertFalse(launch["isolation"]["verified_by_tool"])
        for component in ("policy", "executable"):
            with self.assertRaisesRegex(ValueError, f"{component} digest mismatch"):
                self._arm(f"changed-{component}", lambda s, i: False, launcher_drift=component)
            self.assertFalse((self.root / f"changed-{component}" / "launch.json").exists())
        for kind, message in (("missing-layout", "did not emit the first CS433_SCORER_LAYOUT"),
                              ("mismatched-layout", "isolated scorer layout differs")):
            with self.assertRaisesRegex(ValueError, message):
                self._arm(kind, lambda s, i: False, launcher_drift=kind)
            self.assertFalse((self.root / kind / "launch.json").exists())

    def test_development_launcher_options_cannot_enter_audit_or_full_capture(self):
        with patch.object(d.subprocess, "run") as launch:
            for panel in ("audit", "full"):
                args = SimpleNamespace(execute=True, isolated_offline=True, world_size=1, panel=panel,
                                       checkpoint_id=None, submission=None, development_launcher=self.root / "policy.json",
                                       development_launcher_sha256="c" * 64, experiment_manifest_sha256="e" * 64)
                with self.assertRaisesRegex(ValueError, "launcher requires an explicit development model"):
                    d._capture_eval(args)
        launch.assert_not_called()

    def test_full_suite_refuses_pre_freeze_before_starting_evaluator(self):
        with patch.object(d.subprocess, "run") as launch:
            with self.assertRaisesRegex(ValueError, "full evaluation requires a pinned development freeze"):
                d._capture_eval(SimpleNamespace(execute=True, isolated_offline=True, world_size=1, panel="full",
                                                checkpoint_id=None, submission=None, freeze=None, freeze_sha256=None))
        launch.assert_not_called()

    def test_full_suite_accepts_exact_winner_but_rejects_legacy_fallback(self):
        self._arm("selected", lambda s, i: False, full_authorization="selected")
        capture = d.read_object(self.root / "selected" / "launch.json")
        self.assertEqual(capture["freeze_sha256"], d.sha256(self.root / "selected" / "freeze.json"))
        with self.assertRaisesRegex(ValueError, "fallback lacks a bound, failed winner A100 receipt"):
            self._arm("fallback", lambda s, i: False, full_authorization="fallback")
        self.assertFalse((self.root / "fallback" / "captured.log").exists())
        with self.assertRaisesRegex(ValueError, "does not contain the frozen development winner"):
            self._arm("unselected", lambda s, i: True, full_authorization="unselected")
        self.assertFalse((self.root / "unselected" / "captured.log").exists())

    def test_stable_modified_scorer_is_refused_before_any_launch(self):
        scorer = self.root / "modified" / "scripts" / "evaluate.py"
        scorer.parent.mkdir(parents=True)
        scorer.write_text("print('different evaluator')\n", encoding="utf-8")
        verify = d.check_course_files
        with (patch.object(d, "check_course_files", side_effect=lambda paths: verify(("scripts/evaluate.py",), root=scorer.parent.parent)),
              patch("scripts.diagnostics.runtime.source_revision", return_value=REVISION),
              patch.object(d.subprocess, "run") as launch):
            with self.assertRaisesRegex(ValueError, "protected course source differs"):
                d._capture_eval(SimpleNamespace(execute=True, isolated_offline=True, world_size=1, panel="development",
                                                checkpoint_id=None, submission=None))
        launch.assert_not_called()
