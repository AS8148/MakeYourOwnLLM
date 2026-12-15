"""Tests for `runs/experiment.sh`, `configs/plans/final_w6b_stageC.json`, and `chat_sft --seed` alias."""

from __future__ import annotations

import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_SCRIPT = REPO_ROOT / "runs" / "experiment.sh"
PLAN_FILE = REPO_ROOT / "configs" / "plans" / "final_w6b_stageC.json"


def _write_fake_pt(path: Path, *, valid: bool = True, empty: bool = False) -> None:
    if empty:
        path.write_bytes(b"")
    elif valid:
        path.write_bytes(b"PK\x03\x04fake-pytorch-zip-payload")
    else:
        path.write_bytes(b"CORRUPT_HEADER")


class ExperimentRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="exp_runner_test_")
        cls.root = Path(cls._tmp.name)

        def _base_env(base_dir: Path | None = None) -> dict[str, str]:
            env = dict(os.environ)
            for k in list(env):
                if k in {"RANK", "LOCAL_RANK", "WORLD_SIZE", "NPROC", "PT_NPROC", "SFT_NPROC", "RL_NPROC"} or k.startswith(
                    ("SFT_", "RL_", "PT_", "FINAL_", "SKIP_", "DATA_ONLY", "KEEP_CKPT", "LOCAL_STAGE")
                ):
                    env.pop(k, None)
            env["NANOCHAT_BASE_DIR"] = str(base_dir or (cls.root / "base"))
            env["PYTHON_BIN"] = sys.executable
            env["DRY_RUN"] = "1"
            env["LOCAL_STAGE_DIR"] = ""
            return env

        def _run_exp(overrides: dict[str, str] | None = None, base_dir: Path | None = None) -> subprocess.CompletedProcess[str]:
            env = _base_env(base_dir)
            if overrides:
                env.update(overrides)
            return subprocess.run(
                ["bash", str(EXPERIMENT_SCRIPT)],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )

        cls._run_exp_fn = staticmethod(_run_exp)

        base_dir = cls.root / "resume_base"
        ckpt_dir = base_dir / "base_checkpoints" / "w6b_final_s42"
        ckpt_dir.mkdir(parents=True)
        (ckpt_dir / "meta_005500.json").write_text(json.dumps({"step": 5500, "world_size": 2}), encoding="utf-8")
        _write_fake_pt(ckpt_dir / "model_005500.pt")
        for r in range(2):
            _write_fake_pt(ckpt_dir / f"optim_005500_rank{r}.pt")
        (ckpt_dir / "meta_002000.json").write_text(json.dumps({"step": 2000, "world_size": 4}), encoding="utf-8")
        _write_fake_pt(ckpt_dir / "model_002000.pt")
        for r in range(2):
            _write_fake_pt(ckpt_dir / f"optim_002000_rank{r}.pt")
        (ckpt_dir / "meta_001500.json").write_text("{corrupt", encoding="utf-8")
        _write_fake_pt(ckpt_dir / "model_001500.pt")
        for r in range(2):
            _write_fake_pt(ckpt_dir / f"optim_001500_rank{r}.pt")
        (ckpt_dir / "meta_001000.json").write_text(json.dumps({"step": 1000, "world_size": 2}), encoding="utf-8")
        _write_fake_pt(ckpt_dir / "model_001000.pt")
        _write_fake_pt(ckpt_dir / "optim_001000_rank0.pt")
        _write_fake_pt(ckpt_dir / "optim_001000_rank1.pt", empty=True)
        (ckpt_dir / "meta_000500.json").write_text(json.dumps({"step": 500, "world_size": 2}), encoding="utf-8")
        _write_fake_pt(ckpt_dir / "model_000500.pt")
        for r in range(2):
            _write_fake_pt(ckpt_dir / f"optim_000500_rank{r}.pt")

        base_done = cls.root / "resume_base_done"
        ckpt_done = base_done / "base_checkpoints" / "w6b_final_s42"
        ckpt_done.mkdir(parents=True)
        (ckpt_done / "meta_005100.json").write_text(json.dumps({"step": 5100, "world_size": 2}), encoding="utf-8")
        _write_fake_pt(ckpt_done / "model_005100.pt")
        for r in range(2):
            _write_fake_pt(ckpt_done / f"optim_005100_rank{r}.pt")

        with ThreadPoolExecutor(max_workers=9) as pool:
            f_full = pool.submit(_run_exp, {"PT_NPROC": "4", "SFT_NPROC": "1", "RL_NPROC": "1", "SEED": "42"})
            f_norl = pool.submit(_run_exp, {"NPROC": "4", "SKIP_RL": "1"})
            f_data = pool.submit(_run_exp, {"NPROC": "4", "DATA_ONLY": "1"})
            f_arch = pool.submit(
                _run_exp,
                {
                    "NPROC": "4",
                    "PT_PACKING": "lossless",
                    "ATTN_RES_BLOCKS": "8",
                    "ANNEAL_FINAL_LR_FRAC": "0.0",
                    "SFT_DOC_MASK": "1",
                    "SFT_WEIGHT_DECAY": "0.05",
                    "SFT_MUON_MOMENTUM_WARMUP_STEPS": "0",
                    "SFT_SWA_LAST_K": "4",
                    "SFT_SWA_START_FRAC": "0.75",
                },
            )
            f_swa0 = pool.submit(_run_exp, {"NPROC": "4", "SFT_SWA_LAST_K": "0", "SFT_SWA_START_FRAC": "0.75"})
            f_res = pool.submit(_run_exp, {"NPROC": "2"}, base_dir)
            f_done = pool.submit(_run_exp, {"NPROC": "2"}, base_done)
            cls.res_full = f_full.result()
            cls.res_norl = f_norl.result()
            cls.res_data = f_data.result()
            cls.res_arch = f_arch.result()
            cls.res_swa0 = f_swa0.result()
            cls.res_resume = f_res.result()
            cls.res_done = f_done.result()

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _run_exp(self, overrides: dict[str, str] | None = None, base_dir: Path | None = None) -> subprocess.CompletedProcess[str]:
        return self._run_exp_fn(overrides, base_dir)

    def test_syntax_executable_and_make_submission_check_runner(self) -> None:
        mode = EXPERIMENT_SCRIPT.stat().st_mode
        self.assertTrue(bool(mode & stat.S_IXUSR), "runs/experiment.sh must be executable")
        chk = subprocess.run(["bash", "-n", str(EXPERIMENT_SCRIPT)], cwd=str(REPO_ROOT), capture_output=True, text=True, check=False)
        self.assertEqual(chk.returncode, 0, chk.stderr)

        from scripts.make_submission import check_runner

        buf = io.StringIO()
        with redirect_stdout(buf):
            check_runner(str(EXPERIMENT_SCRIPT))
        self.assertNotIn("WARNING runner:", buf.getvalue())

    def test_stageC_plan_budget_within_cap(self) -> None:
        from scripts.plan_budget import cost

        plan = json.loads(PLAN_FILE.read_text(encoding="utf-8"))
        report = cost(plan)
        self.assertTrue(report["within"])
        ratio = report["total"] / report["budget"]
        self.assertGreater(ratio, 0.90)
        self.assertLessEqual(ratio, 0.98)

    def test_chat_sft_seed_alias_and_conflict(self) -> None:
        from scripts import chat_sft

        parser = chat_sft.build_arg_parser()
        args = parser.parse_args(["--seed", "99"])
        self.assertEqual(args.seed, 99)
        self.assertEqual(chat_sft.validate_args(args)[0], 99)

        args_same = parser.parse_args(["--seed", "99", "--data-seed", "99"])
        self.assertEqual(chat_sft.validate_args(args_same)[0], 99)

        for bad_argv in (["--seed", "42", "--data-seed", "7"], ["--seed", "99", "--data-seed", "42"]):
            with self.assertRaisesRegex(ValueError, "conflicts with --data-seed"):
                bad_args = parser.parse_args(bad_argv)
                chat_sft.validate_args(bad_args)

    def test_dry_run_modes_and_flags(self) -> None:
        res_full, res_norl, res_data, res_arch = self.res_full, self.res_norl, self.res_data, self.res_arch

        self.assertEqual(res_full.returncode, 0, res_full.stderr)
        for token in (
            "=== Stage 2:",
            "=== Stage 3: Pretraining",
            "=== Stage 4: SFT",
            "=== Stage 5: RL",
            "=== Stage 6a: Evaluation",
            "--lossless-packing",
            "--attn-res-blocks=8",
            "--doc-mask",
            "final_pt_stageC.json",
            "final_sft_stageC.json",
        ):
            self.assertIn(token, res_full.stdout)

        self.assertEqual(res_norl.returncode, 0, res_norl.stderr)
        self.assertNotIn("scripts.chat_rl", res_norl.stdout.split("=== Stage 4: SFT", 1)[1])

        self.assertEqual(res_data.returncode, 0, res_data.stderr)
        self.assertNotIn("=== Stage 3: Pretraining", res_data.stdout)

        self.assertEqual(res_arch.returncode, 0, res_arch.stderr)
        self.assertIn("--anneal-final-lr-frac=0.0", res_arch.stdout)
        self.assertIn("--muon-momentum-warmup-steps=0", res_arch.stdout)
        self.assertIn("--swa-last-k=4", res_arch.stdout)
        self.assertIn("--swa-start-frac=0.75", res_arch.stdout)

        # Default Stage C SFT flags and SWA=0 omission
        s4_def = res_full.stdout.split("=== Stage 4: SFT", 1)[1].split("=== Stage 5:", 1)[0]
        for flag in ("--doc-mask", "--weight-decay=0.1", "--muon-momentum-warmup-steps=300"):
            self.assertIn(flag, s4_def)
        for absent in ("--swa-last-k=", "--swa-start-frac="):
            self.assertNotIn(absent, res_full.stdout)
        self.assertEqual(self.res_swa0.returncode, 0, self.res_swa0.stderr)
        self.assertNotIn("--swa-start-frac=", self.res_swa0.stdout)

    def test_downward_checkpoint_validator_skips_corrupted_and_skips_when_done(self) -> None:
        res, res_done = self.res_resume, self.res_done
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("--resume-from-step=500", res.stdout)
        self.assertEqual(res_done.returncode, 0, res_done.stderr)
        stage3_out = res_done.stdout.split("=== Stage 3: Pretraining", 1)[1].split("=== Stage 4: SFT", 1)[0]
        self.assertNotIn("scripts.base_train", stage3_out)

    def test_invalid_env_knobs_rejected(self) -> None:
        bad_cases = [
            ({"NPROC": "4", "SFT_DEVICE_BATCH": "7"}, "SFT_DEVICE_BATCH"),
            ({"FINAL_MIXTURE": "configs/mixtures/final_pt_stageC_anneal.json", "FINAL_MIXTURE_START": "6000"}, "FINAL_MIXTURE_START"),
            ({"FINAL_MIXTURE": "configs/mixtures/final_pt_stageC_anneal.json", "FINAL_MIXTURE_START": ""}, "FINAL_MIXTURE"),
            ({"PT_PACKING": "greedy"}, "PT_PACKING"),
            ({"MLP_TYPE": "gelu"}, "MLP_TYPE"),
            ({"HEAD_DIM": "63"}, "HEAD_DIM"),
            ({"WINDOW_PATTERN": "XYZ"}, "WINDOW_PATTERN"),
            ({"SFT_SOURCE": "rl"}, "SFT_SOURCE"),
            ({"SFT_SOURCE": "sft", "SFT_PARENT_TAG": ""}, "SFT_PARENT_TAG"),
            ({"SFT_INIT_LR_FRAC": "0"}, "SFT_INIT_LR_FRAC"),
            ({"SFT_WARMUP_RATIO": "1.5"}, "SFT_WARMUP_RATIO"),
            ({"WEIGHT_DECAY": "-0.1"}, "WEIGHT_DECAY"),
            ({"KEEP_CKPT_STEPS": "6000,bad"}, "KEEP_CKPT_STEPS"),
        ]
        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = [(pool.submit(self._run_exp, ov), ov, tok) for ov, tok in bad_cases]
            results = [(f.result(), ov, tok) for f, ov, tok in futs]
        for res, overrides, token in results:
            with self.subTest(overrides=overrides):
                self.assertEqual(res.returncode, 2, f"Expected rc=2 for {overrides}, got {res.returncode}: {res.stderr}")
                self.assertIn(token, res.stderr)


if __name__ == "__main__":
    unittest.main()
