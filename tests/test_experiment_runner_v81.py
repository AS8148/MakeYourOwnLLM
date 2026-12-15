"""Regression tests for v8.1 runs/experiment.sh, final_d12 budget cap, and chat_sft --seed alias."""

from __future__ import annotations

import io
import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from nanochat.common import get_base_dir

REPO_ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT_SCRIPT = REPO_ROOT / "runs" / "experiment.sh"
PLAN_FILE = REPO_ROOT / "configs" / "plans" / "final_d12.json"


def _write_fake_pt(path: Path, *, valid: bool = True, empty: bool = False) -> None:
    if empty:
        path.write_bytes(b"")
    elif valid:
        path.write_bytes(b"PK\x03\x04fake-pytorch-zip-payload")
    else:
        path.write_bytes(b"CORRUPT_HEADER_NOT_ZIP_OR_PICKLE")


class ExperimentRunnerV81Tests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="exp_v81_test_")
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _base_env(self, base_dir: Path | None = None) -> dict[str, str]:
        env = dict(os.environ)
        for key in (
            "RANK",
            "LOCAL_RANK",
            "WORLD_SIZE",
            "NPROC",
            "PT_NPROC",
            "SFT_NPROC",
            "RL_NPROC",
            "SEED",
            "DATA_SEED",
            "DEPTH",
            "MAX_SEQ_LEN",
            "COMPILED_DIR",
            "PT_DATA_CONFIG",
            "SFT_DATA_CONFIG",
            "ALLOWLISTS_ENV",
            "DATA_CARD",
            "PLAN_FILE",
            "TAG",
            "MODEL_TAG",
            "PT_MIXTURE",
            "FINAL_MIXTURE",
            "FINAL_MIXTURE_START",
            "PT_FINAL_MIXTURE",
            "PT_FINAL_MIXTURE_START",
            "PT_ANNEAL_FINAL_LR_FRAC",
            "SFT_MIXTURE",
            "ASPECT_RATIO",
            "HEAD_DIM",
            "N_KV_HEAD",
            "MLP_TYPE",
            "DEPTH_READ_GATE",
            "LAPLACIAN_HEADS",
            "ATTN_RES_BLOCKS",
            "WEIGHT_DECAY",
            "PT_WEIGHT_DECAY",
            "PT_MATRIX_LR",
            "PT_EMBEDDING_LR",
            "PT_UNEMBEDDING_LR",
            "PT_SCALAR_LR",
            "PT_WARMUP_STEPS",
            "PT_MUON_MOMENTUM_WARMUP_STEPS",
            "PT_BATCH",
            "PT_BATCH_SIZE",
            "PT_DEVICE_BATCH",
            "PT_DEVICE_BATCH_SIZE",
            "WINDOW_PATTERN",
            "PT_PACKING",
            "PT_LOSSLESS_PACKING",
            "WARMDOWN_RATIO",
            "PT_WARMDOWN_RATIO",
            "FINAL_LR_FRAC",
            "PT_FINAL_LR_FRAC",
            "ANNEAL_FINAL_LR_FRAC",
            "SFT_BATCH",
            "SFT_BATCH_SIZE",
            "SFT_DEVICE_BATCH_SIZE",
            "SFT_STEPS",
            "SFT_INIT_LR_FRAC",
            "SFT_LOAD_OPTIMIZER",
            "SFT_WARMUP_RATIO",
            "SFT_WARMDOWN_RATIO",
            "SFT_FINAL_LR_FRAC",
            "SFT_EMBEDDING_LR",
            "SFT_UNEMBEDDING_LR",
            "SFT_MATRIX_LR",
            "SFT_SAVE_EVERY",
            "SFT_VAL_EVERY",
            "SFT_DOC_MASK",
            "SFT_WEIGHT_DECAY",
            "SFT_MUON_MOMENTUM_WARMUP_STEPS",
            "SFT_SOURCE",
            "SFT_PARENT_TAG",
            "SFT_PARENT_STEP",
            "SFT_ROSTER",
            "SFT_ROSTER_SHA256",
            "SFT2_STEPS",
            "SFT2_TAG",
            "SFT2_BATCH",
            "SFT2_BATCH_SIZE",
            "SFT2_DEVICE_BATCH",
            "SFT2_DEVICE_BATCH_SIZE",
            "SFT2_MIXTURE",
            "SFT2_INIT_LR_FRAC",
            "SFT2_LOAD_OPTIMIZER",
            "SFT2_WARMUP_RATIO",
            "SFT2_WARMDOWN_RATIO",
            "SFT2_FINAL_LR_FRAC",
            "SFT2_EMBEDDING_LR",
            "SFT2_UNEMBEDDING_LR",
            "SFT2_MATRIX_LR",
            "SFT2_SAVE_EVERY",
            "SFT2_VAL_EVERY",
            "SFT2_DOC_MASK",
            "SFT2_WEIGHT_DECAY",
            "SFT2_MUON_MOMENTUM_WARMUP_STEPS",
            "SFT2_SEED",
            "SFT2_ROSTER",
            "SFT2_ROSTER_SHA256",
            "RL_MATH_TOKENS",
            "RL_CODE_TOKENS",
            "RL_SAVE_EVERY",
            "KEEP_CKPT_STEPS",
            "PT_SAMPLE_EVERY",
            "PRETRAIN_STEPS",
            "SFT_DEVICE_BATCH",
            "SKIP_RL",
            "SKIP_PRETRAIN",
            "SKIP_SFT",
            "SKIP_EVAL",
            "SKIP_SUBMISSION",
            "DATA_ONLY",
            "SHARED_RAW_DIR",
            "SHARED_TASK_DATA_DIR",
        ):
            env.pop(key, None)
        env["NANOCHAT_BASE_DIR"] = str(base_dir or (self.root / "base"))
        env["LOCAL_STAGE_DIR"] = ""
        env["PYTHON_BIN"] = sys.executable
        env["DRY_RUN"] = "1"
        return env

    def test_syntax_executable_and_make_submission_check_runner(self) -> None:
        mode = EXPERIMENT_SCRIPT.stat().st_mode
        self.assertTrue(bool(mode & stat.S_IXUSR), "runs/experiment.sh must be executable")

        chk = subprocess.run(
            ["bash", "-n", str(EXPERIMENT_SCRIPT)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(chk.returncode, 0, chk.stderr)

        from scripts.make_submission import check_runner

        buf = io.StringIO()
        with redirect_stdout(buf):
            check_runner(str(EXPERIMENT_SCRIPT))
        self.assertNotIn("WARNING runner:", buf.getvalue())

    def test_final_d12_plan_budget_within_98_percent_cap(self) -> None:
        from scripts.plan_budget import cost

        plan = json.loads(PLAN_FILE.read_text(encoding="utf-8"))
        pt_stage = next(s for s in plan["train"] if s.get("stage") == "pretraining")
        self.assertEqual(pt_stage["steps"], 7146)
        report = cost(plan)
        self.assertTrue(report["within"])
        ratio = report["total"] / report["budget"]
        self.assertLessEqual(ratio, 0.9805)
        self.assertGreater(ratio, 0.975)

        cli = subprocess.run(
            [sys.executable, "-m", "scripts.plan_budget", "--plan", str(PLAN_FILE)],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(cli.returncode, 0, cli.stderr)
        self.assertIn("within budget", cli.stdout.lower())

    def test_chat_sft_seed_alias_and_conflict(self) -> None:
        help_res = subprocess.run(
            [sys.executable, "-m", "scripts.chat_sft", "--help"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(help_res.returncode, 0, help_res.stderr)
        self.assertIn("--seed", help_res.stdout)

        conflict = subprocess.run(
            [sys.executable, "-m", "scripts.chat_sft", "--seed", "42", "--data-seed", "7"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(conflict.returncode, 0)
        self.assertIn("--seed (42) conflicts with --data-seed (7)", conflict.stderr)

        # Also test conflict when --data-seed explicitly equals default 42 while --seed is 99!
        conflict_default = subprocess.run(
            [sys.executable, "-m", "scripts.chat_sft", "--seed", "99", "--data-seed", "42"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(conflict_default.returncode, 0)
        self.assertIn("--seed (99) conflicts with --data-seed (42)", conflict_default.stderr)

        # Verify --seed 99 alone resolves data_seed=99 (reaches study_data check against --train-view)
        # and --seed 99 --data-seed 99 is accepted without conflict!
        seed_only = subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.chat_sft",
                "--seed",
                "99",
                "--train-view",
                "/nonexistent/view.json",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(seed_only.returncode, 0)
        self.assertIn("--data-seed, exact row counts", seed_only.stderr)
        self.assertNotIn("conflicts with --data-seed", seed_only.stderr)

        seed_matching = subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.chat_sft",
                "--seed",
                "99",
                "--data-seed",
                "99",
                "--train-view",
                "/nonexistent/view.json",
            ],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(seed_matching.returncode, 0)
        self.assertIn("--data-seed, exact row counts", seed_matching.stderr)
        self.assertNotIn("conflicts with --data-seed", seed_matching.stderr)

    def test_dry_run_zero_flop_and_skip_rl_and_data_only(self) -> None:
        env = self._base_env()
        env.update({"NPROC": "4", "SEED": "42"})
        res = subprocess.run(
            ["bash", str(EXPERIMENT_SCRIPT)],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
        out = res.stdout
        out_unq = out.replace("\\,", ",")
        self.assertIn("configs/plans/final_w6b_stageC.json", out)
        self.assertIn("Sourcing compiled allowlists: configs/allowlists/allowlists.env", out)
        self.assertIn("scripts.prepare_data --config configs/data/baseline.json --only fineweb", out)
        self.assertIn("scripts.tok_train --mixture fineweb", out)
        self.assertIn("scripts.prepare_data --config configs/data/final_pt_stageC.json", out)
        self.assertIn("scripts.prepare_data --config configs/data/final_sft_stageC.json --rl", out)
        self.assertIn("--nproc_per_node=4 -m scripts.base_train --", out)
        for flag in (
            "--depth=16",
            "--aspect-ratio=48",
            "--head-dim=128",
            "--max-seq-len=1024",
            "--window-pattern=L",
            "--mlp-type=swiglu",
            "--attn-res-blocks=8",
            "--num-iterations=5100",
            "--batch-size=512",
            "--device-batch-size=32",
            "--weight-decay=0.484807",
            "--matrix-lr=0.02",
            "--embedding-lr=0.3",
            "--unembedding-lr=0.008",
            "--scalar-lr=0.5",
            "--warmup-steps=40",
            "--muon-momentum-warmup-steps=400",
            "--warmdown-ratio=0.65",
            "--final-lr-frac=0.05",
            "--lossless-packing",
            "--mixture=fineweb_pt15:0.32,final_finemath_complement:0.285,final_finemath_checked:0.075,final_codeparrot_clean:0.32",
            "--final-mixture=fineweb_pt15:0.1,final_finemath_complement:0.38,final_finemath_checked:0.2,final_codeparrot_clean:0.32",
            "--final-mixture-start=0.8",
            "--anneal-final-lr-frac=0.0",
            "--seed=42",
            "--data-seed=42",
        ):
            self.assertIn(flag, out_unq)
        stage4 = out_unq.split("=== Stage 4: SFT", 1)[1].split("=== Stage 4b: Stage-2 SFT", 1)[0]
        stage4b = out_unq.split("=== Stage 4b: Stage-2 SFT", 1)[1].split("=== Stage 5:", 1)[0]
        stage5 = out_unq.split("=== Stage 5:", 1)[1].split("=== Stage 6a:", 1)[0]
        for flag in (
            "--num-iterations=1280",
            "--batch-size=128",
            "--device-batch-size=32",
            "--load-optimizer=0",
            "--init-lr-frac=0.1",
            "--warmup-ratio=0.05",
            "--warmdown-ratio=0.5",
            "--final-lr-frac=0.0",
            "--weight-decay=0.1",
            "--muon-momentum-warmup-steps=300",
            "--doc-mask",
            "--val-every=-1",
            "--save-every=-1",
            "--require-exact-steps",
            "--mixture=final_tinygsm_qwen_full:1.8201,final_smoltalk_py_qwen_1def:2.194,final_magicoder_py_qwen_purebare:2.4974,final_gsm8k:7.1345,final_mbpp:7.1209",
        ):
            self.assertIn(flag, stage4)
        self.assertNotIn("--require-optimizer-state", stage4)
        for flag in (
            "--source=sft",
            "--model-tag=w6b_final_s42",
            "--model-step=1280",
            "--output-tag=w6b_final_s42_sft2",
            "--num-iterations=96",
            "--batch-size=128",
            "--device-batch-size=32",
            "--load-optimizer=0",
            "--init-lr-frac=0.045",
            "--warmup-ratio=0.05",
            "--warmdown-ratio=0.5",
            "--final-lr-frac=0.0",
            "--weight-decay=0.05",
            "--muon-momentum-warmup-steps=0",
            "--doc-mask",
            "--val-every=-1",
            "--save-every=-1",
            "--mixture=final_tinygsm_qwen_full:0.1043,final_gsm8k:1.2945,final_gsm8k_1_2call_clean:3.214,final_gsm8k_1call_clean:5.8976,final_smoltalk_py_b2c_bare:5.5435,final_magicoder_py_qwen_purebare:0.2688,final_mbpp:3.3333",
        ):
            self.assertIn(flag, stage4b)
        for flag in (
            "scripts.chat_rl",
            "--source=sft",
            "--model-tag=w6b_final_s42_sft2",
            "--model-step=96",
            "--output-tag=w6b_final_s42",
            "--math-tokens=3000000",
            "--code-tokens=3000000",
            "--save-every=10000",
        ):
            self.assertIn(flag, stage5)
        self.assertIn("scripts.evaluate --model rl:w6b_final_s42", out)
        self.assertIn(
            "scripts.make_submission --model rl:w6b_final_s42 --runner runs/experiment.sh --out submission/w6b_final_s42 --data-card configs/data/data_card_stageC.json",
            out,
        )

        # Per-stage parallelism: PT_NPROC=4 SFT_NPROC=1 RL_NPROC=1
        env_split = self._base_env()
        env_split.update({"PT_NPROC": "4", "SFT_NPROC": "1", "RL_NPROC": "1"})
        res_split = subprocess.run(
            ["bash", str(EXPERIMENT_SCRIPT)],
            cwd=str(REPO_ROOT),
            env=env_split,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_split.returncode, 0, res_split.stderr)
        s3_sp = res_split.stdout.split("=== Stage 3: Pretraining", 1)[1].split("=== Stage 4: SFT", 1)[0]
        s4_sp = res_split.stdout.split("=== Stage 4: SFT", 1)[1].split("=== Stage 4b: Stage-2 SFT", 1)[0]
        s4b_sp = res_split.stdout.split("=== Stage 4b: Stage-2 SFT", 1)[1].split("=== Stage 5:", 1)[0]
        s5_sp = res_split.stdout.split("=== Stage 5:", 1)[1].split("=== Stage 6a:", 1)[0]
        self.assertIn("--nproc_per_node=4 -m scripts.base_train --", s3_sp)
        self.assertNotIn("torchrun", s4_sp)
        self.assertIn("-m scripts.chat_sft", s4_sp)
        self.assertNotIn("torchrun", s4b_sp)
        self.assertIn("-m scripts.chat_sft", s4b_sp)
        self.assertNotIn("torchrun", s5_sp)
        self.assertIn("-m scripts.chat_rl", s5_sp)

        # SKIP_RL=1 -> no --rl, FINAL_SPEC=sft:w6b_final_s42_sft2, NPROC=8 auto-caps SFT device batch to 16
        env_no_rl = self._base_env()
        env_no_rl.update({"NPROC": "8", "SKIP_RL": "1"})
        res_no_rl = subprocess.run(
            ["bash", str(EXPERIMENT_SCRIPT)],
            cwd=str(REPO_ROOT),
            env=env_no_rl,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_no_rl.returncode, 0, res_no_rl.stderr)
        self.assertIn("--num-iterations=5100", res_no_rl.stdout)
        self.assertIn("--device-batch-size=16", res_no_rl.stdout)  # min(32, 128/8) = 16
        self.assertIn("=== Stage 5: RL disabled", res_no_rl.stdout)
        stage5_onward = res_no_rl.stdout.split("=== Stage 5:", 1)[1]
        self.assertNotIn("scripts.chat_rl", stage5_onward)
        self.assertIn("--model sft:w6b_final_s42_sft2", res_no_rl.stdout)

        # DATA_ONLY=1 exits before Stage 3
        env_data = self._base_env()
        env_data["DATA_ONLY"] = "1"
        res_data = subprocess.run(
            ["bash", str(EXPERIMENT_SCRIPT)],
            cwd=str(REPO_ROOT),
            env=env_data,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_data.returncode, 0, res_data.stderr)
        self.assertIn("scripts.prepare_data", res_data.stdout)
        self.assertNotIn("=== Stage 3: Pretraining", res_data.stdout)

    def test_dry_run_compiled_qwen_mode_and_annealing(self) -> None:
        compiled = self.root / "compiled"
        compiled.mkdir()
        (compiled / "final_pt.json").write_text(json.dumps({"pretrain": {}}), encoding="utf-8")
        (compiled / "final_sft.json").write_text(
            json.dumps({
                "sft": {
                    "final_gsm8k": {},
                    "final_mbpp": {},
                    "final_tinygsm_qwen": {},
                    "final_smoltalk_py_qwen": {},
                    "final_magicoder_py_qwen": {},
                    "final_metamath_qwen": {},
                }
            }),
            encoding="utf-8",
        )
        (compiled / "allowlists.env").write_text(
            "export CS433_TEST_SOURCED=1\n",
            encoding="utf-8",
        )
        env = self._base_env()
        env.update({
            "COMPILED_DIR": str(compiled),
            "FINAL_MIXTURE": "configs/mixtures/final_pt.json",
            "FINAL_MIXTURE_START": "0.85",
        })
        res = subprocess.run(
            ["bash", str(EXPERIMENT_SCRIPT)],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        out = res.stdout
        self.assertIn(f"Sourcing compiled allowlists: {compiled / 'allowlists.env'}", out)
        self.assertIn(f"scripts.prepare_data --config {compiled / 'final_pt.json'}", out)
        self.assertIn(f"scripts.prepare_data --config {compiled / 'final_sft.json'}", out)
        self.assertIn("--final-mixture=configs/mixtures/final_pt.json", out)
        self.assertIn("--final-mixture-start=0.85", out)
        self.assertIn(
            "Resolved SFT mixture: final_gsm8k:8,final_mbpp:8,final_tinygsm_qwen:@23000,"
            "final_smoltalk_py_qwen:@11850,final_magicoder_py_qwen:@3650,final_metamath_qwen:1",
            out,
        )
        self.assertIn(
            "--mixture=final_gsm8k:8,final_mbpp:8,final_tinygsm_qwen:@23000,"
            "final_smoltalk_py_qwen:@11850,final_magicoder_py_qwen:@3650,final_metamath_qwen:1",
            out.replace("\\,", ","),
        )

    def test_downward_checkpoint_validator_skips_corrupted_and_empty_shards(self) -> None:
        base_dir = self.root / "resume_base"
        ckpt_dir = base_dir / "base_checkpoints" / "w6b_final_s42"
        ckpt_dir.mkdir(parents=True)

        # Step 5500: exceeds PRETRAIN_STEPS=5100 -> must skip!
        (ckpt_dir / "meta_005500.json").write_text(json.dumps({"step": 5500, "world_size": 2}), encoding="utf-8")
        _write_fake_pt(ckpt_dir / "model_005500.pt")
        for r in range(2):
            _write_fake_pt(ckpt_dir / f"optim_005500_rank{r}.pt")

        # Step 2500: extra optimizer rank2 shard alongside NPROC=2 -> must skip (base_train exact rank roster)!
        (ckpt_dir / "meta_002500.json").write_text(json.dumps({"step": 2500, "world_size": 2}), encoding="utf-8")
        _write_fake_pt(ckpt_dir / "model_002500.pt")
        for r in range(3):
            _write_fake_pt(ckpt_dir / f"optim_002500_rank{r}.pt")

        # Step 2000: world_size mismatch (4 != NPROC=2) -> must skip
        (ckpt_dir / "meta_002000.json").write_text(json.dumps({"step": 2000, "world_size": 4}), encoding="utf-8")
        _write_fake_pt(ckpt_dir / "model_002000.pt")
        for r in range(2):
            _write_fake_pt(ckpt_dir / f"optim_002000_rank{r}.pt")

        # Step 1500: corrupted JSON -> must skip
        (ckpt_dir / "meta_001500.json").write_text("{corrupt json", encoding="utf-8")
        _write_fake_pt(ckpt_dir / "model_001500.pt")
        for r in range(2):
            _write_fake_pt(ckpt_dir / f"optim_001500_rank{r}.pt")

        # Step 1000: empty rank1 optimizer shard -> must skip
        (ckpt_dir / "meta_001000.json").write_text(json.dumps({"step": 1000, "world_size": 2}), encoding="utf-8")
        _write_fake_pt(ckpt_dir / "model_001000.pt")
        _write_fake_pt(ckpt_dir / "optim_001000_rank0.pt")
        _write_fake_pt(ckpt_dir / "optim_001000_rank1.pt", empty=True)

        # Step 750: bad magic bytes on model -> must skip
        (ckpt_dir / "meta_000750.json").write_text(json.dumps({"step": 750, "world_size": 2}), encoding="utf-8")
        _write_fake_pt(ckpt_dir / "model_000750.pt", valid=False)
        for r in range(2):
            _write_fake_pt(ckpt_dir / f"optim_000750_rank{r}.pt")

        # Step 500: completely valid -> MUST resume from 500!
        (ckpt_dir / "meta_000500.json").write_text(json.dumps({"step": 500, "world_size": 2}), encoding="utf-8")
        _write_fake_pt(ckpt_dir / "model_000500.pt")
        for r in range(2):
            _write_fake_pt(ckpt_dir / f"optim_000500_rank{r}.pt")

        env = self._base_env(base_dir)
        env["NPROC"] = "2"
        res = subprocess.run(
            ["bash", str(EXPERIMENT_SCRIPT)],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("--resume-from-step=500", res.stdout)

        # Now add valid terminal step 5100 -> must SKIP pretraining completely!
        (ckpt_dir / "meta_005100.json").write_text(json.dumps({"step": 5100, "world_size": 2}), encoding="utf-8")
        _write_fake_pt(ckpt_dir / "model_005100.pt")
        for r in range(2):
            _write_fake_pt(ckpt_dir / f"optim_005100_rank{r}.pt")

        res_done = subprocess.run(
            ["bash", str(EXPERIMENT_SCRIPT)],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_done.returncode, 0, res_done.stderr)
        self.assertIn("skipping pretraining", res_done.stdout.lower())
        stage3_out = res_done.stdout.split("=== Stage 3: Pretraining", 1)[1].split("=== Stage 4: SFT", 1)[0]
        self.assertNotIn("scripts.base_train", stage3_out)

    def test_invalid_sft_device_batch_and_annealing_rejected(self) -> None:
        env = self._base_env()
        env.update({"NPROC": "4", "SFT_DEVICE_BATCH": "7"})
        res = subprocess.run(
            ["bash", str(EXPERIMENT_SCRIPT)],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 2)
        self.assertIn("SFT_DEVICE_BATCH", res.stderr)

        env_bad_anneal = self._base_env()
        env_bad_anneal.update({"FINAL_MIXTURE": "configs/mixtures/final_pt.json", "FINAL_MIXTURE_START": "6000"})
        res_anneal = subprocess.run(
            ["bash", str(EXPERIMENT_SCRIPT)],
            cwd=str(REPO_ROOT),
            env=env_bad_anneal,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_anneal.returncode, 2)
        self.assertIn("FINAL_MIXTURE_START", res_anneal.stderr)

        env_half_anneal = self._base_env()
        env_half_anneal.update({"FINAL_MIXTURE": "configs/mixtures/final_pt.json", "FINAL_MIXTURE_START": ""})
        res_half = subprocess.run(
            ["bash", str(EXPERIMENT_SCRIPT)],
            cwd=str(REPO_ROOT),
            env=env_half_anneal,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_half.returncode, 2)
        self.assertIn("FINAL_MIXTURE", res_half.stderr)

    def _extract_shell_functions(self) -> str:
        """Extract pure helper function definitions from runs/experiment.sh without running Stage 1+."""
        lines = EXPERIMENT_SCRIPT.read_text(encoding="utf-8").splitlines()
        marker = "# Stage 1: Budget pre-check"
        body = []
        for ln in lines:
            if marker in ln:
                break
            body.append(ln)
        return "\n".join(body) + "\n"

    def test_live_helpers_stage_readonly_tree_prune_and_rl_resume(self) -> None:
        # Run extracted helpers in a subshell with DRY_RUN=0 against temp directories.
        src_raw = self.root / "shared_raw"
        (src_raw / "ds_a" / "train").mkdir(parents=True)
        (src_raw / "ds_a" / "train" / "00000.parquet").write_bytes(b"parquet-a")
        linked_target = self.root / "external_ds"
        linked_target.mkdir()
        (linked_target / "00001.parquet").write_bytes(b"parquet-b")
        os.symlink(linked_target, src_raw / "ds_linked")

        dst_raw = self.root / "staged_raw"

        base_ckpt = self.root / "base_ckpts"
        base_ckpt.mkdir()
        for step in (500, 1000, 1500, 7146):
            (base_ckpt / f"meta_{step:06d}.json").write_text(json.dumps({"step": step, "world_size": 2}), encoding="utf-8")
            _write_fake_pt(base_ckpt / f"model_{step:06d}.pt")
            for r in range(2):
                _write_fake_pt(base_ckpt / f"optim_{step:06d}_rank{r}.pt")

        rl_root = self.root / "chatrl_checkpoints"
        rl_dir = rl_root / "d12_final_s42"
        rl_dir.mkdir(parents=True)
        # Preempted run at step 100 with 5M math + 5M code
        (rl_dir / "meta_000100.json").write_text(
            json.dumps({
                "compute_ledger": {
                    "stages": [{"stage": "rl", "math_tokens": 5_000_000, "code_tokens": 5_000_000}]
                }
            }),
            encoding="utf-8",
        )
        _write_fake_pt(rl_dir / "model_000100.pt")

        helper_src = self._extract_shell_functions()
        harness = self.root / "helper_harness.sh"
        harness.write_text(
            helper_src
            + "\n"
            + "DRY_RUN=0\n"
            + f'stage_readonly_tree "{src_raw}" "{dst_raw}"\n'
            + f'prune_base_checkpoints "{base_ckpt}" 2 7146\n'
            + f'echo "RL1=$(inspect_rl_progress "{rl_root}" "d12_final_s42" 10000000 10000000)"\n'
            + f'stage_rl_resume_source "{rl_root}" "d12_final_s42" "d12_final_s42_resume_src" 100 "d12_final_s42"\n'
            + f'echo "RL2=$(inspect_rl_progress "{rl_root}" "d12_final_s42" 10000000 10000000)"\n',
            encoding="utf-8",
        )
        env = self._base_env()
        env["DRY_RUN"] = "0"
        res = subprocess.run(["bash", str(harness)], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")

        # 1. stage_readonly_tree: real writable subdirs, leaf file symlinks, symlinked dir traversed
        self.assertTrue((dst_raw / "ds_a" / "train").is_dir())
        self.assertFalse((dst_raw / "ds_a" / "train").is_symlink())
        self.assertTrue((dst_raw / "ds_a" / "train" / "00000.parquet").is_symlink())
        self.assertTrue((dst_raw / "ds_linked").is_dir())
        self.assertFalse((dst_raw / "ds_linked").is_symlink())
        self.assertTrue((dst_raw / "ds_linked" / "00001.parquet").is_symlink())

        # 2. prune_base_checkpoints: keep latest 2 (1500, 7146) + final 7146 with optimizer shards; delete 500, 1000
        self.assertFalse((base_ckpt / "model_000500.pt").exists())
        self.assertFalse((base_ckpt / "model_001000.pt").exists())
        self.assertTrue((base_ckpt / "model_001500.pt").exists())
        self.assertTrue((base_ckpt / "model_007146.pt").exists())
        self.assertTrue((base_ckpt / "optim_007146_rank0.pt").exists())
        self.assertTrue((base_ckpt / "optim_007146_rank1.pt").exists())

        # 3. RL resume staging: step 100 staged into _resume_src, main dir cleared so lower-step completed run wins!
        self.assertIn("RL1=resume d12_final_s42 100 5000000 5000000", res.stdout)
        self.assertIn("RL2=resume d12_final_s42_resume_src 100 5000000 5000000", res.stdout)
        self.assertFalse((rl_dir / "model_000100.pt").exists())
        self.assertTrue((rl_root / "d12_final_s42_resume_src" / "model_000100.pt").exists())

        # Simulate resumed chat_rl finishing in step 80 (< 100!) with cumulative 10M+10M in ledger
        (rl_dir / "meta_000080.json").write_text(
            json.dumps({
                "compute_ledger": {
                    "stages": [
                        {"stage": "rl", "math_tokens": 5_000_000, "code_tokens": 5_000_000},
                        {"stage": "rl", "math_tokens": 5_000_000, "code_tokens": 5_000_000},
                    ]
                }
            }),
            encoding="utf-8",
        )
        _write_fake_pt(rl_dir / "model_000080.pt")
        harness2 = self.root / "helper_harness2.sh"
        harness2.write_text(
            helper_src
            + f'\necho "RL3=$(inspect_rl_progress "{rl_root}" "d12_final_s42" 10000000 10000000)"\n',
            encoding="utf-8",
        )
        res2 = subprocess.run(["bash", str(harness2)], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False)
        self.assertEqual(res2.returncode, 0, res2.stderr)
        self.assertIn("RL3=done d12_final_s42 80 0 0", res2.stdout)
        from nanochat.checkpoint_manager import find_last_step
        self.assertEqual(find_last_step(str(rl_dir)), 80)

    def test_staged_resumable_dry_run_emits_source_by_source_and_persists_raw(self) -> None:
        env = self._base_env()
        stage_dir = self.root / "local_stage"
        env.update({
            "LOCAL_STAGE_DIR": str(stage_dir),
            "DATA_ONLY": "1",
            "PREPARE_DATA_WORKERS": "4",
        })
        res = subprocess.run(
            ["bash", str(EXPERIMENT_SCRIPT)],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
        out = res.stdout
        self.assertIn("persistent raw shard cache", out)
        for pt_src in ("fineweb_pt15", "final_finemath_complement", "final_finemath_checked", "final_codeparrot_clean"):
            self.assertIn(f"scripts.prepare_data --config configs/data/final_pt_stageC.json --only {pt_src} --num-workers 4", out)
        for sft_src in (
            "final_gsm8k",
            "final_gsm8k_1_2call_clean",
            "final_gsm8k_1call_clean",
            "final_mbpp",
            "final_tinygsm_qwen_full",
            "final_smoltalk_py_b2c_bare",
            "final_smoltalk_py_qwen_1def",
            "final_magicoder_py_qwen_purebare",
        ):
            self.assertIn(f"scripts.prepare_data --config configs/data/final_sft_stageC.json --only {sft_src} --num-workers 4", out)
        self.assertIn("scripts.prepare_data --rl --only ", out)
        self.assertNotIn("=== Stage 3: Pretraining", out)

    def test_live_staged_helpers_atomic_sync_skip_and_persistent_caches(self) -> None:
        from nanochat.datapipe import PIPELINE_VERSION, suite_signature

        # 1. stage_readonly_tree heals dangling symlinks and no-ops when src == dst
        shared_raw = self.root / "shared_raw"
        (shared_raw / "ds_x").mkdir(parents=True)
        (shared_raw / "ds_x" / "00000.parquet").write_bytes(b"real-shard-0")
        real_base = self.root / "real_base"
        (real_base / "raw" / "ds_x").mkdir(parents=True)
        os.symlink(self.root / "nonexistent_target", real_base / "raw" / "ds_x" / "00000.parquet")
        (real_base / "raw" / "ds_x" / "00004.parquet").write_bytes(b"persisted-new-shard-4")

        # 2. Build a valid source manifest + output file in staged_dir and test sync_source_atomic + source_is_up_to_date
        cfg_path = self.root / "mini_pt.json"
        pt_spec = {"registry": "fineweb", "num_shards": 15}
        cfg_path.write_text(json.dumps({"pretrain": {"fineweb_pt15": pt_spec}}), encoding="utf-8")

        staged_src = self.root / "staged_src"
        (staged_src / "train").mkdir(parents=True)
        payload = b"fake-parquet-payload-12345"
        (staged_src / "train" / "part_00000.parquet").write_bytes(payload)
        valid_manifest = {
            "name": "fineweb_pt15",
            "kind": "pretrain",
            "pipeline_version": PIPELINE_VERSION,
            "spec": pt_spec,
            "decontamination": {"suites": suite_signature(["data/val"])},
            "outputs": [{"file": "train/part_00000.parquet", "bytes": len(payload), "content_sha256": "deadbeef"}],
            "fingerprint": "abcdef0123456789",
        }
        (staged_src / "manifest.json").write_text(json.dumps(valid_manifest), encoding="utf-8")

        incomplete_src = self.root / "incomplete_src"
        incomplete_src.mkdir()
        (incomplete_src / "part_00000.parquet").write_bytes(b"no-manifest")

        # 3. sync_new_real_files skips symlinks, .lock, .tmp, copies real files with manifest.json last, and replaces with symlink
        shared_td = self.root / "shared_td"
        (shared_td / "task_a").mkdir(parents=True)
        (shared_td / "task_a" / "00000.parquet").write_bytes(b"shared-task-a")

        stage_td = self.root / "stage_td"
        (stage_td / "task_a").mkdir(parents=True)
        os.symlink(shared_td / "task_a" / "00000.parquet", stage_td / "task_a" / "00000.parquet")
        (stage_td / "task_b").mkdir(parents=True)
        (stage_td / "task_b" / "00000.parquet").write_bytes(b"new-task-b-data")
        (stage_td / "task_b" / "manifest.json").write_text('["00000.parquet"]', encoding="utf-8")
        (stage_td / "task_b" / "manifest.json.lock").write_text("", encoding="utf-8")
        (stage_td / "task_b" / "00001.parquet.tmp").write_bytes(b"partial")
        (stage_td / "task_b" / ".00000.parquet.tmp.99999").write_bytes(b"stale-stage-tmp")
        (stage_td / "task_b" / ".00000.parquet.link.99999").write_bytes(b"stale-stage-link")

        real_td = real_base / "task_data"
        (real_td / "task_b").mkdir(parents=True, exist_ok=True)
        (real_td / "task_b" / ".00000.parquet.tmp.88888").write_bytes(b"orphan-pvc-tmp")
        # Plant orphaned .syncing.<OLD_PID> and .stale.<OLD_PID> dirs from a simulated evicted pod
        (real_base / "data" / "fineweb_pt15.syncing.42424").mkdir(parents=True, exist_ok=True)
        (real_base / "data" / "fineweb_pt15.syncing.42424" / "partial.parquet").write_bytes(b"orphan-15gb")
        (real_base / "data" / "fineweb_pt15.stale.42424").mkdir(parents=True, exist_ok=True)

        # 4. Simulate cleanup_stage with symlinked raw -> real_base/raw
        stage_dir = self.root / "ephemeral_stage"
        stage_dir.mkdir()
        os.symlink((real_base / "raw").resolve(), stage_dir / "raw")

        helper_src = self._extract_shell_functions()
        harness = self.root / "staged_helpers_harness.sh"
        harness.write_text(
            helper_src
            + "\n"
            + "DRY_RUN=0\n"
            + f'stage_readonly_tree "{shared_raw}" "{real_base}/raw"\n'
            + f'stage_readonly_tree "{real_base}/raw" "{real_base}/raw"\n'
            + f'if sync_source_atomic "{incomplete_src}" "{real_base}/data/bad_src" 2>/dev/null; then echo "INCOMPLETE=UNEXPECTED_OK"; else echo "INCOMPLETE=REJECTED"; fi\n'
            + f'sync_source_atomic "{staged_src}" "{real_base}/data/fineweb_pt15"\n'
            + f'if source_is_up_to_date "{real_base}" "pretrain" "fineweb_pt15" "{cfg_path}"; then echo "UPTODATE1=YES"; else echo "UPTODATE1=NO"; fi\n'
            + f'sync_new_real_files "{stage_td}" "{real_td}"\n'
            + f'if [[ -L "{stage_dir}/raw" ]]; then rm -f "{stage_dir}/raw"; fi; rm -rf "{stage_dir}"\n',
            encoding="utf-8",
        )
        env = self._base_env()
        env["DRY_RUN"] = "0"
        res = subprocess.run(["bash", str(harness)], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")

        # Dangling symlink healed; persisted shard preserved even after stage_dir cleanup!
        self.assertTrue((real_base / "raw" / "ds_x" / "00000.parquet").is_symlink())
        self.assertEqual((real_base / "raw" / "ds_x" / "00000.parquet").read_bytes(), b"real-shard-0")
        self.assertEqual((real_base / "raw" / "ds_x" / "00004.parquet").read_bytes(), b"persisted-new-shard-4")
        self.assertFalse(stage_dir.exists())

        # Atomic sync rejected missing manifest and succeeded on valid source with zero leftover .syncing/.stale dirs
        self.assertIn("INCOMPLETE=REJECTED", res.stdout)
        self.assertIn("UPTODATE1=YES", res.stdout)
        self.assertEqual(
            (real_base / "data" / "fineweb_pt15" / "train" / "part_00000.parquet").read_bytes(),
            payload,
        )
        leftovers = [p.name for p in (real_base / "data").iterdir() if ".syncing." in p.name or ".stale." in p.name]
        self.assertEqual(leftovers, [])

        # Corrupt/truncate synced output -> source_is_up_to_date MUST return non-zero (forces rebuild!)
        (real_base / "data" / "fineweb_pt15" / "train" / "part_00000.parquet").write_bytes(b"trunc")
        harness2 = self.root / "staged_helpers_harness2.sh"
        harness2.write_text(
            helper_src
            + f'\nif source_is_up_to_date "{real_base}" "pretrain" "fineweb_pt15" "{cfg_path}"; then echo "UPTODATE2=YES"; else echo "UPTODATE2=NO"; fi\n',
            encoding="utf-8",
        )
        res2 = subprocess.run(["bash", str(harness2)], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False)
        self.assertEqual(res2.returncode, 0, res2.stderr)
        self.assertIn("UPTODATE2=NO", res2.stdout)

        # Corrupt/truncated manifest.json -> source_is_up_to_date MUST return non-zero cleanly with no Python traceback!
        (real_base / "data" / "fineweb_pt15" / "manifest.json").write_text("{corrupt-json", encoding="utf-8")
        res3 = subprocess.run(["bash", str(harness2)], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False)
        self.assertEqual(res3.returncode, 0, res3.stderr)
        self.assertIn("UPTODATE2=NO", res3.stdout)
        self.assertNotIn("Traceback", res3.stderr)

        # Relocated allowlist_path in spec.notes: identical SHA-256 -> UP-TO-DATE; different SHA-256 -> STALE!
        allow_a = self.root / "compiled_l345" / "allowlists" / "metamath_allowlist.json"
        allow_b = self.root / "compiled_all" / "allowlists" / "metamath_allowlist.json"
        allow_c = self.root / "compiled_bad" / "allowlists" / "metamath_allowlist.json"
        for p in (allow_a, allow_b, allow_c):
            p.parent.mkdir(parents=True, exist_ok=True)
        allow_a.write_text('{"keys":["k1","k2"]}\n', encoding="utf-8")
        allow_b.write_text('{"keys":["k1","k2"]}\n', encoding="utf-8")
        allow_c.write_text('{"keys":["k1","k3"]}\n', encoding="utf-8")
        mm_dir = real_base / "data" / "sft" / "final_metamath_qwen"
        mm_dir.mkdir(parents=True, exist_ok=True)
        mm_payload = b'{"messages":[]}\n'
        (mm_dir / "train.jsonl").write_bytes(mm_payload)
        mm_spec_old = {
            "registry": "metamathqa",
            "filter": "scripts.data_audit.reviewed_sft_clean:keep_metamath_qwen_selected",
            "val_fraction": 0.003,
            "data_flops": 148661503794216960,
            "notes": f"Lane 5 Qwen (allowlist_path={allow_a}) (+696 FLOPs)",
        }
        (mm_dir / "manifest.json").write_text(
            json.dumps({
                "name": "final_metamath_qwen",
                "kind": "sft",
                "pipeline_version": PIPELINE_VERSION,
                "spec": mm_spec_old,
                "decontamination": {"suites": suite_signature(["data/val"])},
                "outputs": [{"file": "train.jsonl", "bytes": len(mm_payload)}],
            }),
            encoding="utf-8",
        )
        cfg_same = self.root / "sft_same_allow.json"
        cfg_same.write_text(
            json.dumps({"sft": {"final_metamath_qwen": dict(mm_spec_old, notes=f"Lane 5 Qwen (allowlist_path={allow_b}) (+696 FLOPs)")}}),
            encoding="utf-8",
        )
        cfg_diff = self.root / "sft_diff_allow.json"
        cfg_diff.write_text(
            json.dumps({"sft": {"final_metamath_qwen": dict(mm_spec_old, notes=f"Lane 5 Qwen (allowlist_path={allow_c}) (+696 FLOPs)")}}),
            encoding="utf-8",
        )
        harness3 = self.root / "staged_helpers_harness3.sh"
        harness3.write_text(
            helper_src
            + f'\nif source_is_up_to_date "{real_base}" "sft" "final_metamath_qwen" "{cfg_same}"; then echo "ALLOW_SAME=YES"; else echo "ALLOW_SAME=NO"; fi\n'
            + f'if source_is_up_to_date "{real_base}" "sft" "final_metamath_qwen" "{cfg_diff}"; then echo "ALLOW_DIFF=YES"; else echo "ALLOW_DIFF=NO"; fi\n',
            encoding="utf-8",
        )
        res4 = subprocess.run(["bash", str(harness3)], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False)
        self.assertEqual(res4.returncode, 0, res4.stderr)
        self.assertIn("ALLOW_SAME=YES", res4.stdout)
        self.assertIn("ALLOW_DIFF=NO", res4.stdout)

        # sync_new_real_files persisted task_b real files (excluding .lock/.tmp/.tmp.*/.link.*), cleaned stale PVC tmp,
        # did not duplicate shared symlink task_a, and replaced staged real files with symlinks to persistent copy!
        self.assertFalse((real_td / "task_a" / "00000.parquet").exists())
        self.assertEqual((real_td / "task_b" / "00000.parquet").read_bytes(), b"new-task-b-data")
        self.assertEqual((real_td / "task_b" / "manifest.json").read_text(encoding="utf-8"), '["00000.parquet"]')
        self.assertFalse((real_td / "task_b" / "manifest.json.lock").exists())
        self.assertFalse((real_td / "task_b" / "00001.parquet.tmp").exists())
        self.assertFalse((real_td / "task_b" / ".00000.parquet.tmp.99999").exists())
        self.assertFalse((real_td / "task_b" / ".00000.parquet.link.99999").exists())
        self.assertFalse((real_td / "task_b" / ".00000.parquet.tmp.88888").exists())
        self.assertTrue((stage_td / "task_b" / "00000.parquet").is_symlink())
        self.assertEqual((stage_td / "task_b" / "00000.parquet").resolve(), (real_td / "task_b" / "00000.parquet").resolve())

        # NFSv4 safety: no rsync -t and no shutil.copy2 in runs/experiment.sh
        script_txt = EXPERIMENT_SCRIPT.read_text(encoding="utf-8")
        self.assertIn("rsync -rl --no-perms --no-owner --no-group --no-times", script_txt)
        self.assertNotIn("rsync -rlt", script_txt)
        self.assertNotIn("shutil.copy2(", script_txt)

    def test_live_end_to_end_staged_data_only_build_and_resume_skip(self) -> None:
        # Real end-to-end DATA_ONLY=1 test against cached MBPP (when local task_data exists) proving:
        # 1) source builds on local stage, syncs atomically to REAL_BASE_DIR, and cleans up stage dir;
        # 2) second run skips already-built source immediately without rebuilding.
        local_td = Path(get_base_dir()) / "task_data"
        if not (local_td / "google-research-datasets--mbpp" / "full").is_dir():
            self.skipTest("Local MBPP task_data cache not present")

        real_base = self.root / "e2e_base"
        (real_base / "tokenizer").mkdir(parents=True)
        (real_base / "tokenizer" / "tokenizer.pkl").write_bytes(b"fake-tok")
        (real_base / "tokenizer" / "token_bytes.pt").write_bytes(b"fake-bytes")

        compiled = self.root / "e2e_compiled"
        compiled.mkdir()
        (compiled / "final_pt.json").write_text(json.dumps({"pretrain": {}}), encoding="utf-8")
        (compiled / "final_sft.json").write_text(
            json.dumps({
                "sft": {
                    "final_mbpp": {
                        "registry": "mbpp",
                        "filter": "scripts.data_audit.reviewed_sft:keep_mbpp",
                        "val_fraction": 0.0,
                    }
                }
            }),
            encoding="utf-8",
        )

        stage1 = self.root / "e2e_stage_1"
        env = self._base_env(real_base)
        env.update({
            "DRY_RUN": "0",
            "DATA_ONLY": "1",
            "SKIP_RL": "1",
            "COMPILED_DIR": str(compiled),
            "LOCAL_STAGE_DIR": str(stage1),
            "SHARED_TASK_DATA_DIR": str(local_td),
            "PREPARE_DATA_WORKERS": "2",
        })
        res1 = subprocess.run(
            ["bash", str(EXPERIMENT_SCRIPT)],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res1.returncode, 0, f"STDOUT:\n{res1.stdout}\nSTDERR:\n{res1.stderr}")
        self.assertIn("[sft:final_mbpp] synced atomically", res1.stdout)
        self.assertTrue((real_base / "data" / "sft" / "final_mbpp" / "manifest.json").is_file())
        self.assertTrue((real_base / "data" / "sft" / "final_mbpp" / "train.jsonl").is_file())
        self.assertFalse(stage1.exists())

        # Second run with fresh stage dir MUST skip final_mbpp cleanly!
        stage2 = self.root / "e2e_stage_2"
        env["LOCAL_STAGE_DIR"] = str(stage2)
        res2 = subprocess.run(
            ["bash", str(EXPERIMENT_SCRIPT)],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res2.returncode, 0, f"STDOUT:\n{res2.stdout}\nSTDERR:\n{res2.stderr}")
        self.assertIn("[sft:final_mbpp] already built and verified", res2.stdout)
        self.assertNotIn("scripts.prepare_data --config", res2.stdout.split("final_mbpp", 1)[1])
        self.assertFalse(stage2.exists())

        # PERSIST_RAW_CACHE=0 MUST unlink a stale stage/raw -> real_base/raw symlink instead of writing into real_base/raw!
        shared_raw = self.root / "shared_raw_only"
        (shared_raw / "ds_y").mkdir(parents=True)
        (shared_raw / "ds_y" / "00000.parquet").write_bytes(b"shared-y")
        (real_base / "raw").mkdir(parents=True, exist_ok=True)
        stage3 = self.root / "e2e_stage_3"
        stage3.mkdir()
        os.symlink((real_base / "raw").resolve(), stage3 / "raw")
        env3 = dict(env)
        env3.update({
            "LOCAL_STAGE_DIR": str(stage3),
            "PERSIST_RAW_CACHE": "0",
            "SHARED_RAW_DIR": str(shared_raw),
        })
        res3 = subprocess.run(
            ["bash", str(EXPERIMENT_SCRIPT)],
            cwd=str(REPO_ROOT),
            env=env3,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res3.returncode, 0, f"STDOUT:\n{res3.stdout}\nSTDERR:\n{res3.stderr}")
        self.assertFalse((real_base / "raw" / "ds_y").exists())
        self.assertFalse(stage3.exists())

    def test_arch_sft_env_knobs_and_packing_overrides(self) -> None:
        # 1. Architecture, WSD schedule, bos_bestfit packing, and fresh-optimizer low-LR SFT
        env = self._base_env()
        env.update({
            "NPROC": "4",
            "DEPTH": "16",
            "ASPECT_RATIO": "40",
            "HEAD_DIM": "64",
            "N_KV_HEAD": "2",
            "MLP_TYPE": "swiglu",
            "DEPTH_READ_GATE": "1",
            "LAPLACIAN_HEADS": "0",
            "WEIGHT_DECAY": "0.457688",
            "WINDOW_PATTERN": "SSSL",
            "PT_PACKING": "bos_bestfit",
            "WARMDOWN_RATIO": "0.25",
            "FINAL_LR_FRAC": "0.0",
            "KEEP_CKPT_STEPS": "6000,6500",
            "SFT_BATCH": "512",
            "SFT_STEPS": "286",
            "SFT_INIT_LR_FRAC": "0.2",
            "SFT_LOAD_OPTIMIZER": "0",
            "SFT_WARMUP_RATIO": "0.05",
            "SFT_MIXTURE": "final_gsm8k:8,final_mbpp:8,final_tinygsm_clean:1",
            "SFT2_STEPS": "0",
            "SKIP_RL": "1",
        })
        res = subprocess.run(
            ["bash", str(EXPERIMENT_SCRIPT)],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
        out = res.stdout
        stage3 = out.split("=== Stage 3: Pretraining", 1)[1].split("=== Stage 4: SFT", 1)[0]
        stage4 = out.split("=== Stage 4: SFT", 1)[1].split("=== Stage 5:", 1)[0]

        self.assertNotIn("--lossless-packing", stage3)
        for flag in (
            "--depth=16",
            "--aspect-ratio=40",
            "--head-dim=64",
            "--n-kv-head=2",
            "--mlp-type=swiglu",
            "--mid-depth-read",
            "--laplacian-heads=0",
            "--weight-decay=0.457688",
            "--window-pattern=SSSL",
            "--warmdown-ratio=0.25",
            "--final-lr-frac=0.0",
            "keep_steps=6000,6500",
        ):
            self.assertIn(flag, stage3)

        self.assertNotIn("--require-optimizer-state", stage4)
        for flag in (
            "--source=base",
            "--batch-size=512",
            "--num-iterations=286",
            "--load-optimizer=0",
            "--init-lr-frac=0.2",
            "--warmup-ratio=0.05",
            "--mixture=final_gsm8k:8,final_mbpp:8,final_tinygsm_clean:1",
        ):
            self.assertIn(flag, stage4.replace("\\,", ","))

        # 2. Stage-2 SFT polish (--source=sft) with explicit parent tag/step and without step
        env_s2 = self._base_env()
        env_s2.update({
            "SKIP_PRETRAIN": "1",
            "SKIP_RL": "1",
            "TAG": "d12_polish_s42",
            "SFT_SOURCE": "sft",
            "SFT_PARENT_TAG": "d12_stage1_s42",
            "SFT_PARENT_STEP": "286",
            "SFT_STEPS": "48",
            "SFT_BATCH": "512",
            "SFT_INIT_LR_FRAC": "0.1",
            "SFT_LOAD_OPTIMIZER": "0",
            "SFT_WARMUP_RATIO": "0.05",
            "SFT2_STEPS": "0",
        })
        res_s2 = subprocess.run(
            ["bash", str(EXPERIMENT_SCRIPT)],
            cwd=str(REPO_ROOT),
            env=env_s2,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_s2.returncode, 0, f"STDOUT:\n{res_s2.stdout}\nSTDERR:\n{res_s2.stderr}")
        s4_s2 = res_s2.stdout.split("=== Stage 4: SFT", 1)[1].split("=== Stage 5:", 1)[0]
        self.assertIn("--source=sft", s4_s2)
        self.assertIn("--model-tag=d12_stage1_s42", s4_s2)
        self.assertIn("--model-step=286", s4_s2)
        self.assertIn("--output-tag=d12_polish_s42", s4_s2)

        env_s2_nostep = dict(env_s2)
        env_s2_nostep.pop("SFT_PARENT_STEP")
        res_s2_ns = subprocess.run(
            ["bash", str(EXPERIMENT_SCRIPT)],
            cwd=str(REPO_ROOT),
            env=env_s2_nostep,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_s2_ns.returncode, 0, res_s2_ns.stderr)
        s4_ns = res_s2_ns.stdout.split("=== Stage 4: SFT", 1)[1].split("=== Stage 5:", 1)[0]
        self.assertIn("--source=sft", s4_ns)
        self.assertNotIn("--model-step=", s4_ns)

        # 3. Explicit SFT_ROSTER + SFT_ROSTER_SHA256 forwarding
        env_roster = self._base_env()
        roster_sha = "a" * 64
        env_roster.update({
            "SKIP_PRETRAIN": "1",
            "SKIP_RL": "1",
            "SFT_ROSTER": "configs/sft/example_roster.json",
            "SFT_ROSTER_SHA256": roster_sha,
            "SFT2_STEPS": "0",
        })
        res_roster = subprocess.run(
            ["bash", str(EXPERIMENT_SCRIPT)],
            cwd=str(REPO_ROOT),
            env=env_roster,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_roster.returncode, 0, f"STDOUT:\n{res_roster.stdout}\nSTDERR:\n{res_roster.stderr}")
        s4_r = res_roster.stdout.split("=== Stage 4: SFT", 1)[1].split("=== Stage 5:", 1)[0]
        self.assertIn("--sft-roster=configs/sft/example_roster.json", s4_r)
        self.assertIn(f"--sft-roster-sha256={roster_sha}", s4_r)

    def test_invalid_arch_sft_knobs_rejected(self) -> None:
        bad_cases = [
            ({"PT_PACKING": "greedy"}, "PT_PACKING"),
            ({"MLP_TYPE": "gelu"}, "MLP_TYPE"),
            ({"HEAD_DIM": "63"}, "HEAD_DIM"),
            ({"WINDOW_PATTERN": "XYZ"}, "WINDOW_PATTERN"),
            ({"SFT_SOURCE": "rl"}, "SFT_SOURCE"),
            ({"SFT_SOURCE": "sft"}, "SFT_PARENT_TAG"),
            ({"SFT_SOURCE": "sft", "TAG": "same_tag", "SFT_PARENT_TAG": "same_tag"}, "SFT_PARENT_TAG"),
            ({"SFT_INIT_LR_FRAC": "0"}, "SFT_INIT_LR_FRAC"),
            ({"SFT_WARMUP_RATIO": "1.5"}, "SFT_WARMUP_RATIO"),
            ({"WEIGHT_DECAY": "-0.1"}, "WEIGHT_DECAY"),
            ({"KEEP_CKPT_STEPS": "6000,bad"}, "KEEP_CKPT_STEPS"),
            ({"SFT_ROSTER": "foo.json"}, "SFT_ROSTER"),
        ]
        for overrides, token in bad_cases:
            env = self._base_env()
            env.update(overrides)
            res = subprocess.run(
                ["bash", str(EXPERIMENT_SCRIPT)],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res.returncode, 2, f"Expected rc=2 for {overrides}, got {res.returncode}")
            self.assertIn(token, res.stderr, f"Expected {token} in stderr for {overrides}: {res.stderr}")

    def test_prune_base_checkpoints_preserves_keep_ckpt_steps(self) -> None:
        base_ckpt = self.root / "keep_steps_ckpts"
        base_ckpt.mkdir()
        for step in (500, 5500, 6000, 6500, 7000, 7146):
            (base_ckpt / f"meta_{step:06d}.json").write_text(json.dumps({"step": step, "world_size": 2}), encoding="utf-8")
            _write_fake_pt(base_ckpt / f"model_{step:06d}.pt")
            for r in range(2):
                _write_fake_pt(base_ckpt / f"optim_{step:06d}_rank{r}.pt")

        helper_src = self._extract_shell_functions()
        harness = self.root / "keep_steps_harness.sh"
        harness.write_text(
            helper_src
            + '\nDRY_RUN=0\n'
            + f'prune_base_checkpoints "{base_ckpt}" 2 7146 "6000,6500"\n',
            encoding="utf-8",
        )
        env = self._base_env()
        env["DRY_RUN"] = "0"
        res = subprocess.run(["bash", str(harness)], cwd=str(REPO_ROOT), env=env, capture_output=True, text=True, check=False)
        self.assertEqual(res.returncode, 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")

        # 500 and 5500 pruned; 6000 & 6500 preserved by KEEP_CKPT_STEPS; 7000 & 7146 preserved by keep_last=2 + final!
        for deleted in (500, 5500):
            self.assertFalse((base_ckpt / f"model_{deleted:06d}.pt").exists())
            self.assertFalse((base_ckpt / f"meta_{deleted:06d}.json").exists())
            self.assertFalse((base_ckpt / f"optim_{deleted:06d}_rank0.pt").exists())
        for kept in (6000, 6500, 7000, 7146):
            self.assertTrue((base_ckpt / f"model_{kept:06d}.pt").exists())
            self.assertTrue((base_ckpt / f"meta_{kept:06d}.json").exists())
            self.assertTrue((base_ckpt / f"optim_{kept:06d}_rank0.pt").exists())
            self.assertTrue((base_ckpt / f"optim_{kept:06d}_rank1.pt").exists())

    def test_stage_b2_knobs_and_two_stage_sft4b_wiring(self) -> None:
        # 1. ATTN_RES_BLOCKS, ANNEAL_FINAL_LR_FRAC, explicit SFT LRs/schedule/save_every, and Stage 4b -> Stage 5 RL
        env = self._base_env()
        env.update({
            "NPROC": "4",
            "TAG": "d12_b2_s42",
            "ATTN_RES_BLOCKS": "4",
            "FINAL_MIXTURE": "configs/mixtures/final_pt.json",
            "FINAL_MIXTURE_START": "0.80",
            "ANNEAL_FINAL_LR_FRAC": "0.0",
            "SFT_STEPS": "192",
            "SFT_SAVE_EVERY": "-1",
            "SFT_EMBEDDING_LR": "0.25",
            "SFT_UNEMBEDDING_LR": "0.006",
            "SFT_MATRIX_LR": "0.015",
            "SFT_WARMDOWN_RATIO": "0.4",
            "SFT_FINAL_LR_FRAC": "0.1",
            "SFT2_STEPS": "48",
            "SFT2_TAG": "d12_b2_s42_polish",
            "SFT2_BATCH": "256",
            "SFT2_MIXTURE": "final_gsm8k:8,final_mbpp:8",
            "SFT2_INIT_LR_FRAC": "0.15",
            "SFT2_LOAD_OPTIMIZER": "0",
            "SFT2_WARMUP_RATIO": "0.05",
            "SFT2_WARMDOWN_RATIO": "0.6",
            "SFT2_FINAL_LR_FRAC": "0.0",
            "SFT2_EMBEDDING_LR": "0.1",
            "SFT2_UNEMBEDDING_LR": "0.003",
            "SFT2_MATRIX_LR": "0.01",
            "SFT2_SAVE_EVERY": "24",
            "SFT2_SEED": "77",
        })
        res = subprocess.run(
            ["bash", str(EXPERIMENT_SCRIPT)],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}")
        out = res.stdout
        stage3 = out.split("=== Stage 3: Pretraining", 1)[1].split("=== Stage 4: SFT", 1)[0]
        stage4 = out.split("=== Stage 4: SFT", 1)[1].split("=== Stage 4b: Stage-2 SFT", 1)[0]
        stage4b = out.split("=== Stage 4b: Stage-2 SFT", 1)[1].split("=== Stage 5:", 1)[0]
        stage5 = out.split("=== Stage 5:", 1)[1].split("=== Stage 6a:", 1)[0]

        self.assertIn("--attn-res-blocks=4", stage3)
        self.assertIn("--final-mixture=configs/mixtures/final_pt.json", stage3)
        self.assertIn("--final-mixture-start=0.80", stage3)
        self.assertIn("--anneal-final-lr-frac=0.0", stage3)
        self.assertNotIn("--sample-every=", stage3)

        # PT_SAMPLE_EVERY passes --sample-every when set
        env_samp = self._base_env()
        env_samp.update({"NPROC": "4", "PT_SAMPLE_EVERY": "-1"})
        res_samp = subprocess.run(
            ["bash", str(EXPERIMENT_SCRIPT)],
            cwd=str(REPO_ROOT),
            env=env_samp,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_samp.returncode, 0, res_samp.stderr)
        stage3_samp = res_samp.stdout.split("=== Stage 3: Pretraining", 1)[1].split("=== Stage 4: SFT", 1)[0]
        self.assertIn("--sample-every=-1", stage3_samp)

        for flag in (
            "--save-every=-1",
            "--embedding-lr=0.25",
            "--unembedding-lr=0.006",
            "--matrix-lr=0.015",
            "--warmdown-ratio=0.4",
            "--final-lr-frac=0.1",
        ):
            self.assertIn(flag, stage4)

        for flag in (
            "--source=sft",
            "--model-tag=d12_b2_s42",
            "--model-step=192",
            "--output-tag=d12_b2_s42_polish",
            "--mixture=final_gsm8k:8,final_mbpp:8",
            "--data-seed=77",
            "--batch-size=256",
            "--device-batch-size=32",
            "--num-iterations=48",
            "--load-optimizer=0",
            "--init-lr-frac=0.15",
            "--warmup-ratio=0.05",
            "--warmdown-ratio=0.6",
            "--final-lr-frac=0.0",
            "--embedding-lr=0.1",
            "--unembedding-lr=0.003",
            "--matrix-lr=0.01",
            "--save-every=24",
        ):
            self.assertIn(flag, stage4b.replace("\\,", ","))
        self.assertNotIn("--require-optimizer-state", stage4b)

        # Stage 5 RL must dynamically reference Stage-2 SFT output tag & step!
        self.assertIn("--source=sft", stage5)
        self.assertIn("--model-tag=d12_b2_s42_polish", stage5)
        self.assertIn("--model-step=48", stage5)
        self.assertIn("--output-tag=d12_b2_s42", stage5)
        self.assertIn("--model rl:d12_b2_s42", out)

        # 2. When SKIP_RL=1 and SFT2_STEPS>0, FINAL_SPEC must point to sft:${SFT2_TAG}!
        env_no_rl = dict(env)
        env_no_rl["SKIP_RL"] = "1"
        env_no_rl.pop("SFT2_TAG")  # default ${TAG}_sft2
        res_no_rl = subprocess.run(
            ["bash", str(EXPERIMENT_SCRIPT)],
            cwd=str(REPO_ROOT),
            env=env_no_rl,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_no_rl.returncode, 0, res_no_rl.stderr)
        self.assertIn("--output-tag=d12_b2_s42_sft2", res_no_rl.stdout)
        self.assertIn("--model sft:d12_b2_s42_sft2", res_no_rl.stdout)

        # 3. Validation rejections for new Stage B.2 / Stage 4b knobs
        bad_b2_cases = [
            ({"ATTN_RES_BLOCKS": "-1"}, "ATTN_RES_BLOCKS"),
            ({"FINAL_MIXTURE": "", "FINAL_MIXTURE_START": "", "ANNEAL_FINAL_LR_FRAC": "0.0"}, "ANNEAL_FINAL_LR_FRAC"),
            ({"FINAL_MIXTURE": "configs/mixtures/final_pt.json", "FINAL_MIXTURE_START": "0.8", "ANNEAL_FINAL_LR_FRAC": "1.5"}, "ANNEAL_FINAL_LR_FRAC"),
            ({"SFT_EMBEDDING_LR": "0"}, "SFT_EMBEDDING_LR"),
            ({"SFT_UNEMBEDDING_LR": "-0.01"}, "SFT_UNEMBEDDING_LR"),
            ({"SFT_MATRIX_LR": "nan"}, "SFT_MATRIX_LR"),
            ({"SFT_WARMDOWN_RATIO": "1.2"}, "SFT_WARMDOWN_RATIO"),
            ({"SFT_FINAL_LR_FRAC": "-0.1"}, "SFT_FINAL_LR_FRAC"),
            ({"SFT_SAVE_EVERY": "abc"}, "SFT_SAVE_EVERY"),
            ({"PT_SAMPLE_EVERY": "abc"}, "PT_SAMPLE_EVERY"),
            ({"SFT2_STEPS": "10", "TAG": "same", "SFT2_TAG": "same"}, "SFT2_TAG"),
            ({"SFT2_STEPS": "10", "NPROC": "4", "SFT2_DEVICE_BATCH": "7"}, "SFT2_DEVICE_BATCH"),
            ({"SFT2_ROSTER": "foo.json"}, "SFT2_ROSTER"),
        ]
        for overrides, token in bad_b2_cases:
            bad_env = self._base_env()
            bad_env.update(overrides)
            r_bad = subprocess.run(
                ["bash", str(EXPERIMENT_SCRIPT)],
                cwd=str(REPO_ROOT),
                env=bad_env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(r_bad.returncode, 2, f"Expected rc=2 for {overrides}, got {r_bad.returncode}")
            self.assertIn(token, r_bad.stderr, f"Expected {token} in stderr for {overrides}: {r_bad.stderr}")

        # 4. SFT2_DEVICE_BATCH inherits user-lowered SFT_DEVICE_BATCH when unset and divisible
        env_db = self._base_env()
        env_db.update({
            "NPROC": "4",
            "SFT_BATCH": "128",
            "SFT_DEVICE_BATCH": "16",
            "SFT2_STEPS": "48",
        })
        res_db = subprocess.run(
            ["bash", str(EXPERIMENT_SCRIPT)],
            cwd=str(REPO_ROOT),
            env=env_db,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_db.returncode, 0, res_db.stderr)
        stage4b_db = res_db.stdout.split("=== Stage 4b: Stage-2 SFT", 1)[1].split("=== Stage 5:", 1)[0]
        self.assertIn("--device-batch-size=16", stage4b_db)

    def test_stage_4b_live_resumability_and_sft_mixture_inheritance(self) -> None:
        with tempfile.TemporaryDirectory(prefix="exp_v81_sft4b_resume_") as td:
            root = Path(td)
            base = root / "cache"
            (base / "tokenizer").mkdir(parents=True)
            (base / "tokenizer" / "tokenizer.pkl").write_bytes(b"tok")
            (base / "tokenizer" / "token_bytes.pt").write_bytes(b"tb")

            # Seed valid Stage 4 terminal checkpoint at step 192 so Stage 4 skips!
            sft1_dir = base / "chatsft_checkpoints" / "d12_res"
            sft1_dir.mkdir(parents=True)
            (sft1_dir / "meta_000192.json").write_text(json.dumps({"step": 192}), encoding="utf-8")
            (sft1_dir / "model_000192.pt").write_bytes(b"PK\x03\x04fake")

            log_file = root / "sft_calls.log"
            wrapper = root / "python_shim.sh"
            real_py = sys.executable
            wrapper.write_text(
                f"#!/usr/bin/env bash\n"
                f"for arg in \"$@\"; do\n"
                f"  if [[ \"$arg\" == \"scripts.chat_sft\" ]]; then\n"
                f"    printf '%s\\n' \"$*\" >> {str(log_file)!r}\n"
                f"    exit 0\n"
                f"  fi\n"
                f"  if [[ \"$arg\" == \"scripts.prepare_data\" ]]; then\n"
                f"    exit 0\n"
                f"  fi\n"
                f"done\n"
                f"exec {real_py!r} \"$@\"\n",
                encoding="utf-8",
            )
            wrapper.chmod(0o755)

            env = self._base_env()
            env.update({
                "NANOCHAT_BASE_DIR": str(base),
                "PYTHON_BIN": str(wrapper),
                "LOCAL_STAGE_DIR": "",
                "TAG": "d12_res",
                "SKIP_PRETRAIN": "1",
                "SKIP_RL": "1",
                "SKIP_EVAL": "1",
                "SKIP_SUBMISSION": "1",
                "SFT_STEPS": "192",
                "SFT_MIXTURE": "custom_sft_mix:8",
                "SFT2_STEPS": "48",
                "SFT2_MIXTURE": "",
                "DRY_RUN": "0",
            })
            # Run 1: Stage 4 skips (ckpt exists); Stage 4b runs and MUST inherit SFT_MIXTURE!
            res1 = subprocess.run(
                ["bash", str(EXPERIMENT_SCRIPT)],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res1.returncode, 0, f"STDOUT:\n{res1.stdout}\nSTDERR:\n{res1.stderr}")
            self.assertIn("skipping SFT", res1.stdout)
            calls1 = log_file.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(calls1), 1)
            self.assertIn("--output-tag=d12_res_sft2", calls1[0])
            self.assertIn("--mixture=custom_sft_mix:8", calls1[0])

            # Run 2: Seed valid Stage 4b terminal checkpoint at step 48 -> Stage 4b MUST skip!
            sft2_dir = base / "chatsft_checkpoints" / "d12_res_sft2"
            sft2_dir.mkdir(parents=True)
            (sft2_dir / "meta_000048.json").write_text(json.dumps({"step": 48}), encoding="utf-8")
            (sft2_dir / "model_000048.pt").write_bytes(b"PK\x03\x04fake")
            log_file.unlink()
            res2 = subprocess.run(
                ["bash", str(EXPERIMENT_SCRIPT)],
                cwd=str(REPO_ROOT),
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(res2.returncode, 0, f"STDOUT:\n{res2.stdout}\nSTDERR:\n{res2.stderr}")
            self.assertIn("skipping Stage-2 SFT", res2.stdout)
            self.assertFalse(log_file.exists(), "Expected Stage-2 SFT to be skipped when valid checkpoint exists")


if __name__ == "__main__":
    unittest.main()
