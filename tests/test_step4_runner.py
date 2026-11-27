"""Manifest consumer checks: render only, no training, benchmark or network."""

from copy import deepcopy
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import unittest
from tempfile import TemporaryDirectory
from unittest.mock import patch

from scripts import experiment as ex
from scripts.diagnostics import decision

REVISION = "b" * 40
EXAMPLE = ex.ROOT / "configs/plans/step4-c0.json"


def render(manifest):
    return ex.resolve(manifest, revision=REVISION)


def flag(argv, name):
    return argv[argv.index("--" + name) + 1]


def write_json(path, value):
    path.write_text(json.dumps(value), encoding="utf-8")
    return ex.sha256(path)


class RunnerTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.tmp = Path(directory.name)
        self.manifest = decision.read_object(EXAMPLE)
        self.manifest.update(source_revision=REVISION, cache_dir=str(self.tmp / "model cache"),
                             evidence_dir=str(self.tmp / "evidence space; no shell"))

    def test_real_model_estimates_and_commands(self):
        cases = (
            ("C0", 773851824, {"depth": "12", "aspect-ratio": "64"}),
            ("C1", 723520464, {"depth": "16", "aspect-ratio": "40"}),
            ("C2", 726665328, {"depth": "8", "aspect-ratio": "112"}),
            ("C3", 717226992, {"n-kv-head": "2"}),
            ("C4", 773851824, {"mlp-type": "swiglu"}),
            ("C5", 773851824, {"shared-depth": True}),
            ("C6", 773856432, {"mid-depth-read": True}),
            ("C7", 717226992, {"n-kv-head": "2", "mlp-type": "swiglu"}),
            ("C8", 499386264, {"depth": "10", "aspect-ratio": "64", "n-kv-head": "5"}),
        )
        lock = decision.read_object(ex.ROOT / ex.LOCK)
        for candidate, unit, architecture in cases:
            with self.subTest(candidate=candidate):
                manifest = self.manifest | {"candidate": candidate, "seed": 53}
                if candidate == "C8":
                    manifest["pt"] = manifest["pt"] | {"cap_flops": 1_100_000_000_000_000_000}
                plan = render(manifest)
                base, sft = plan["stages"]
                self.assertEqual(plan["flops_per_position"], unit)
                self.assertEqual(plan["scope"], "resolved_plan_not_execution_evidence")
                self.assertFalse(Path(plan["cache_dir"]).exists())
                self.assertFalse(Path(plan["evidence_dir"]).exists())
                for name, expected in architecture.items():
                    if expected is True:
                        self.assertIn("--" + name, base["argv"])
                    else:
                        self.assertEqual(flag(base["argv"], name), expected)
                pt_steps, remainder = divmod(manifest["pt"]["cap_flops"], unit * 524288)
                if candidate == "C8":
                    self.assertEqual(plan["model_config"]["n_embd"], 640)
                    self.assertEqual(plan["model_config"]["n_head"], 5)
                    self.assertEqual(base["checkpoint_id"], f"base:{manifest['pt']['tag']}:4201")
                    self.assertEqual(base["positions"], 2_202_533_888)
                    self.assertEqual(base["flops"], 1_099_915_169_661_714_432)
                self.assertEqual(plan["pt_shortfall_flops"], remainder)
                self.assertEqual(flag(base["argv"], "num-iterations"), str(pt_steps))
                self.assertEqual(flag(base["argv"], "seed"), "53")
                self.assertEqual(flag(base["argv"], "window-pattern"), "L")
                self.assertNotIn("--fp8", base["argv"])
                self.assertEqual(flag(sft["argv"], "source"), "base")
                self.assertEqual(flag(sft["argv"], "model-step"), str(pt_steps))
                self.assertEqual(flag(sft["argv"], "num-iterations"), "127")
                self.assertEqual(flag(sft["argv"], "val-every"), "-1")
                self.assertEqual(sft["parent"], base["checkpoint_id"])
                self.assertEqual(sft["positions"], 127 * 32768)
                self.assertEqual(sft["accumulation"], 16)
                self.assertEqual(plan["planned_lineage_flops"], unit * (base["positions"] + sft["positions"]))
                self.assertEqual(flag(sft["argv"], "mixture"), lock["sft_mixture"]["spec"])
                self._assert_decay(plan, base["argv"])

    def _assert_decay(self, plan, argv):
        import torch
        from nanochat.gpt import GPT, GPTConfig, build_scaling_reference_config

        config = GPTConfig(**plan["model_config"])
        reference = build_scaling_reference_config(config, aspect_ratio=int(flag(argv, "aspect-ratio")))
        with torch.device("meta"):
            candidate_counts = GPT(config).num_scaling_params()
            reference_counts = GPT(reference).num_scaling_params()
        candidate_scale = candidate_counts["transformer_matrices"] + candidate_counts["lm_head"]
        reference_scale = reference_counts["transformer_matrices"] + reference_counts["lm_head"]
        self.assertAlmostEqual(float(flag(argv, "weight-decay")) * reference_scale / candidate_scale, 0.28)

    def test_rank_layout_reserve_and_observer_flags(self):
        manifest = self.manifest
        manifest["layout"]["world_size"] = 2
        f = 773851824
        del manifest["pt"]["cap_flops"]
        manifest["pt"]["from_lineage_cap"] = True
        per_update = f * 524288
        manifest["lineage_cap_flops"] = 3 * per_update + 127 * 32768 * f + 11
        manifest["pt"]["observe"] = {"telemetry": {"start": 1, "steps": 2}, "consumed_max_steps": 3}
        manifest["pt"]["matrix_lr"] = 0.013
        plan = render(manifest)
        base, sft = plan["stages"]
        self.assertEqual(plan["pt_shortfall_flops"], 11)
        self.assertEqual((base["accumulation"], sft["accumulation"]), (128, 8))
        self.assertEqual(base["argv"][3:8], ["torch.distributed.run", "--standalone", "--nproc-per-node=2", "--module", "scripts.base_train"])
        self.assertEqual(flag(base["argv"], "num-iterations"), "3")
        self.assertEqual(flag(base["argv"], "matrix-lr"), "0.013")
        self.assertEqual(base["user_config"]["matrix_lr"], 0.013)
        self.assertEqual(flag(base["argv"], "telemetry"), str(Path(plan["evidence_dir"]) / "base-metrics.jsonl"))
        self.assertEqual(flag(base["argv"], "consumed-max-steps"), "3")
        self.assertEqual(flag(base["argv"], "diagnostics-run-id"), plan["run_id"])
        self.assertNotIn("--telemetry", sft["argv"])
        with self.assertRaisesRegex(ValueError, "matrix_lr must be finite and positive"):
            render(manifest | {"pt": manifest["pt"] | {"matrix_lr": float("inf")}})
        manifest["sft"]["device_batch_size"] = 3
        with self.assertRaisesRegex(ValueError, "accumulation"):
            render(manifest)

    def test_pt_cap_is_not_silently_reduced_to_fit_lineage(self):
        with self.assertRaisesRegex(ValueError, "planned PT/SFT exceeds strict lineage cap"):
            render(self.manifest | {"lineage_cap_flops": 10**17})

    def test_manifest_rejects_ambiguous_or_unpinned_config(self):
        cases = (
            ("lineage_cap_flops", 3e18, "integer"),
            ("lineage_cap_flops", 3 * 10**18 + 1, "strict course cap"),
            ("lock_sha256", "0" * 64, "active focused recipe"),
            ("source_revision", "f" * 40, "checkout"),
            ("seed", True, "torch initialization integer"),
            ("cache_dir", "runs/cache", "remain separate"),
        )
        for field, value, message in cases:
            with self.subTest(field=field, value=value), self.assertRaisesRegex(ValueError, message):
                render(self.manifest | {field: value})

    def test_fresh_cache_commands_and_separate_authorization(self):
        manifest = {k: self.manifest[k] for k in (*ex.COMMON, "source_revision")}
        manifest.update(action="prepare", workers=3, prepare_rl=True)
        plan = render(manifest)
        commands = plan["commands"]
        self.assertEqual(list(commands), ["fineweb", "tokenizer", "election", "remaining", "fixed_rl_inputs", "recipe"])
        self.assertEqual(flag(commands["fineweb"], "only"), "fineweb")
        self.assertEqual(commands["election"][3], "catalog_pt_code_election")
        self.assertNotIn("fineweb", flag(commands["remaining"], "only").split(","))
        self.assertIn("--rl", commands["fixed_rl_inputs"])
        self.assertIn("--verify-exposure", commands["recipe"])
        with self.assertRaisesRegex(ValueError, "allow-downloads"):
            ex.execute(plan, manifest, "a" * 64, None, None)

    def test_authorize_requires_manifest_bound_independent_review(self):
        plan = render(self.manifest)
        manifest_sha = "a" * 64
        approval = self.tmp / "review.json"
        doc = dict(schema_version=1, scope="operator_attested_independent_launch_review", manifest_sha256=manifest_sha,
                   operator="Operator A", reviewer="Independent reviewer B", basis="Synthetic unit test only",
                   checks=dict.fromkeys(ex.APPROVAL_CHECKS["train"], True), occupied_gpu_seconds=1, release_reserve_gpu_seconds=1)
        pin = write_json(approval, doc)

        def validate(*, digest=manifest_sha, key=pin):
            return ex._authorize(plan, digest, approval, key, allow_downloads=False, isolated_offline=False)

        self.assertEqual(validate(), doc)
        with self.assertRaisesRegex(ValueError, "exact manifest"):
            validate(digest="d" * 64)
        doc["reviewer"] = "operator a"
        changed_pin = write_json(approval, doc)
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            validate()
        with self.assertRaisesRegex(ValueError, "independent"):
            validate(key=changed_pin)
        plan["source_revision_pinned"] = False
        with self.assertRaisesRegex(ValueError, "explicit source_revision"):
            validate()

    def _pinned_sft(self):
        """A synthetic reference for render/provenance rejection; not execution evidence."""
        plan = render(self.manifest)
        stage = plan["stages"][-1]
        base = Path(plan["cache_dir"])
        model, meta = ex._checkpoint_paths(base, stage["checkpoint_id"])
        model.parent.mkdir(parents=True)
        model.write_bytes(b"synthetic-not-a-real-checkpoint")
        write_json(meta, {"step": 127, "model_config": plan["model_config"], "compute_ledger": {
            "train_flops": plan["planned_lineage_flops"],
            "stages": [{"stage": "sft", "step": 127, "model_tag": self.manifest["sft"]["tag"]}],
        }})
        pins = dict(checkpoint_id=stage["checkpoint_id"], checkpoint_sha256=ex.sha256(model), metadata_sha256=ex.sha256(meta))
        result = self.tmp / "synthetic-result.json"
        receipt = {k: plan[k] for k in ("schema_version", "run_id", "source_revision", "action", "lock_sha256",
                                       "cache_dir", "candidate", "seed", "model_config", "layout")}
        receipt.update(scope="completed_explicit_experiment_launch", checkpoints=[pins | {"lineage_flops": plan["planned_lineage_flops"]}])
        return pins | {"result": {"path": str(result), "sha256": write_json(result, receipt)}}

    def test_development_mapping_and_artifact_drift(self):
        checkpoint = self._pinned_sft()
        suite = self.tmp / "only development; no shell"
        suite.mkdir()
        panel, bodies = decision.build_partitions(ex.ROOT / ex.RELEASED)
        for name, body in bodies["development"].items():
            (suite / name).write_bytes(body)
        evaluation = {k: self.manifest[k] for k in (*ex.COMMON, "source_revision", "layout")}
        evaluation.update(action="evaluate", checkpoint=checkpoint, development={
            "path": str(suite), "panel_sha256": panel["panels"]["development"]["panel_sha256"],
        })
        strata = self.tmp / "pinned strata prerun.json"
        prerun_sha = write_json(strata, {"fixture": "the native command validates its contents"})
        evaluation["strata_prerun"] = {"path": str(strata), "sha256": prerun_sha}
        plan = render(evaluation)
        command = plan["commands"]["official"]
        self.assertEqual(flag(command, "panel"), "development")
        self.assertEqual(flag(command, "suite"), str(suite))
        self.assertEqual(flag(command, "model"), checkpoint["checkpoint_id"])
        self.assertEqual(flag(command, "run-id"), self.manifest["run_id"])
        self.assertEqual(flag(command, "strata-prerun"), str(strata))
        self.assertEqual(flag(command, "strata-prerun-sha256"), prerun_sha)
        with self.assertRaisesRegex(ValueError, "originating checkpoint"):
            render(evaluation | {"run_id": "different-origin"})
        self.assertNotIn("--execute", command)
        self.assertNotIn("--isolated-offline", command)
        with self.assertRaisesRegex(ValueError, "isolated-offline"):
            ex.execute(plan, evaluation, "a" * 64, None, None)
        evaluation["development"]["panel_sha256"] = panel["panels"]["audit"]["panel_sha256"]
        with self.assertRaisesRegex(ValueError, "development-only"):
            render(evaluation)
        evaluation["development"]["panel_sha256"] = panel["panels"]["development"]["panel_sha256"]
        result = Path(checkpoint["result"]["path"])
        receipt = decision.read_object(result)
        receipt["scope"] = "synthetic_diagnostic_only"
        checkpoint["result"]["sha256"] = write_json(result, receipt)
        with self.assertRaisesRegex(ValueError, "completed pinned launch"):
            render(evaluation)
        receipt["scope"] = "completed_explicit_experiment_launch"
        checkpoint["result"]["sha256"] = write_json(result, receipt)
        _, meta = ex._checkpoint_paths(Path(self.manifest["cache_dir"]), checkpoint["checkpoint_id"])
        meta.write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "digest mismatch"):
            render(evaluation)

    def test_extra_sft_and_stock_rl_keep_same_pinned_parent(self):
        checkpoint = self._pinned_sft()
        follow = {k: self.manifest[k] for k in (*ex.COMMON, *ex.LINEAGE, "source_revision")}
        follow.update(action="sft", parent=checkpoint, reference_checkpoint_id=checkpoint["checkpoint_id"])
        follow["sft"] = dict(tag="extra_sft", recipe="locked-aliases", device_batch_size=2, load_optimizer=1,
                             cap_flops=2 * 773851824 * 32768 + 9, mixture="audit_magicoder_lifo:1,audit_magicoder_lifo:0.5")
        stage = render(follow)["stages"][0]
        self.assertEqual(flag(stage["argv"], "source"), "sft")
        self.assertEqual(flag(stage["argv"], "model-step"), "127")
        self.assertEqual(flag(stage["argv"], "mixture"), follow["sft"]["mixture"])
        self.assertEqual(flag(stage["argv"], "num-iterations"), "2")
        self.assertEqual(stage["shortfall_flops"], 9)
        follow["sft"]["mixture"] = "non_catalog:1"
        with self.assertRaisesRegex(ValueError, "not in the active lock"):
            render(follow)
        del follow["sft"]
        follow.update(action="rl", rl=dict(tag="fixed_rl", math_tokens=200000, code_tokens=0, data_fingerprints={"gsm8k": "e" * 64}))
        plan = render(follow)
        self.assertEqual(plan["rl_launch"]["parent_checkpoint_id"], checkpoint["checkpoint_id"])
        self.assertEqual(plan["rl_launch"]["parent_metadata_sha256"], checkpoint["metadata_sha256"])
        self.assertEqual(plan["rl_launch"]["budget"], {"math": 200000, "code": 0})
        self.assertIn("rl-accounting-preflight", plan["commands"]["preflight"])
        self.assertIn("rl-accounting-capture", plan["commands"]["capture_after_pinning_preflight"])
        self.assertNotIn("--execute", plan["commands"]["capture_after_pinning_preflight"])
        follow["rl"]["data_fingerprints"]["mbpp"] = "f" * 64
        with self.assertRaisesRegex(ValueError, "each active official prepared stream"):
            render(follow)

    def test_repeated_vs_expanded_prefixes(self):
        lock = decision.read_object(ex.ROOT / ex.LOCK)
        repeated, _ = ex._sft_recipe({"recipe": "repeat"}, lock)
        expanded, _ = ex._sft_recipe({"recipe": "expansion", "complement_train_count": 12345}, lock)
        too_short = int(12345 * float(ex.COVERAGE_WEIGHT))
        repeat_parts = repeated.split(",")
        expand_parts = expanded.split(",")
        self.assertEqual([part for part in repeat_parts if not part.startswith(ex.COMPLEMENT)],
                         [part for part in expand_parts if not part.startswith(ex.COMPLEMENT)])
        self.assertEqual(len([part for part in repeat_parts if part.startswith(ex.COMPLEMENT)]), 2)
        [new] = [part for part in expand_parts if part.startswith(ex.COMPLEMENT)]
        self.assertEqual(int(12345 * float(new.split(":")[1])), 2 * too_short)

    def test_subprocess_takes_argv_and_keeps_space_as_data(self):
        path = self.tmp / "name with spaces; not a command"
        argv = ["python", "-m", "scripts.evaluate", "--suite", str(path)]
        env = {"NANOCHAT_BASE_DIR": str(self.tmp)}
        with patch.object(ex.subprocess, "Popen") as spawn:
            spawn.return_value.wait.return_value = 0
            ex._run(ex.ROOT, env, argv, self.tmp / "stdout")
            spawn.assert_called_once()
        self.assertEqual(spawn.call_args.args, (argv,))
        self.assertEqual(spawn.call_args.kwargs["env"], env)
        self.assertIs(spawn.call_args.kwargs["start_new_session"], True)
        self.assertFalse(spawn.call_args.kwargs.get("shell"))

    @unittest.skipUnless(os.name == "posix", "POSIX launcher signals")
    def test_interrupt_reaches_grandchild_and_prevents_completion(self):
        for signum in (signal.SIGINT, signal.SIGTERM):
            for during_spawn in (False, True):
                with self.subTest(signum=signum, during_spawn=during_spawn):
                    directory = self.tmp / f"{signum.name}-{during_spawn}"
                    directory.mkdir()
                    self._assert_interrupted_process_group(directory, signum, during_spawn)

    def _assert_interrupted_process_group(self, directory, signum, during_spawn):
        ready, observed, completed = (directory / name for name in ("ready", "observed", "completed"))
        worker = f"""
import signal, time
from pathlib import Path
def finish(signum, _frame):
    Path({str(observed)!r}).write_text(str(signum))
    raise SystemExit(0)
signal.signal(signal.SIGTERM, finish)
signal.signal(signal.SIGINT, finish)
Path({str(ready)!r}).touch()
time.sleep(3)
"""
        intermediate = f"""
import signal, subprocess, sys, time
child = None
def finish(_signum, _frame):
    child.wait(timeout=2)
    raise SystemExit(0)
signal.signal(signal.SIGTERM, finish)
signal.signal(signal.SIGINT, finish)
child = subprocess.Popen([sys.executable, '-c', {worker!r}])
time.sleep(3.5)
child.wait(timeout=1)
"""
        wrapper = f"""
import os, signal, sys, time
from pathlib import Path
from scripts import experiment as runner
if {during_spawn!r}:
    popen = runner.subprocess.Popen
    def interrupt_before_handle_return(*args, **kwargs):
        child = popen(*args, **kwargs)
        ready = Path({str(ready)!r})
        deadline = time.monotonic() + 3
        while not ready.exists() and child.poll() is None and time.monotonic() < deadline:
            time.sleep(0.01)
        if not ready.exists():
            child.wait(timeout=5)
            raise RuntimeError('startup fixture never reached the grandchild')
        os.kill(os.getpid(), {int(signum)})
        return child
    runner.subprocess.Popen = interrupt_before_handle_return
try:
    runner._run(Path.cwd(), os.environ, [sys.executable, '-c', {intermediate!r}], Path({str(directory / 'job.log')!r}))
except KeyboardInterrupt as error:
    raise SystemExit(128 + (error.args[0] if isinstance(error, runner._Terminated) else signal.SIGINT))
Path({str(completed)!r}).touch()
"""
        with subprocess.Popen([sys.executable, "-B", "-c", wrapper], cwd=ex.ROOT) as process:
            try:
                if not during_spawn:
                    deadline = time.monotonic() + 3
                    while not ready.exists() and process.poll() is None and time.monotonic() < deadline:
                        time.sleep(0.01)
                    self.assertTrue(ready.exists(), "signal fixture never reached the grandchild")
                    process.send_signal(signum)
                self.assertEqual(process.wait(timeout=5), 128 + signum)
            finally:
                if process.poll() is None:
                    process.kill()
        self.assertEqual(observed.read_text(), str(int(signum)))
        self.assertFalse(completed.exists())

    def test_exact_tag_never_uses_latest_and_rejects_symlink(self):
        checkpoint = self._pinned_sft()
        base = Path(self.manifest["cache_dir"])
        model, metadata = ex._checkpoint_paths(base, checkpoint["checkpoint_id"])
        later = deepcopy(checkpoint)
        later["checkpoint_id"] = later["checkpoint_id"].rsplit(":", 1)[0] + ":128"
        with self.assertRaisesRegex(ValueError, "checkpoint/metadata pins"):
            ex._checkpoint(ex.ROOT, base, later, REVISION)
        target = model.with_name("alternate.pt")
        model.rename(target)
        model.symlink_to(target)
        with self.assertRaisesRegex(ValueError, "missing exact checkpoint"):
            ex._checkpoint(ex.ROOT, base, checkpoint, REVISION)
        self.assertTrue(metadata.is_file())
