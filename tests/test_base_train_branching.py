"""End-to-end CPU parity and guard tests for base_train branching, early stop, phase-2 LR anneal, and chat_sft user_config."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

import torch

from nanochat.dataset import write_parquet_docs
from nanochat.tokenizer import RustBPETokenizer
from scripts.diagnostics import release

REPO_ROOT = Path(__file__).resolve().parents[1]


def _write_fixture(base: Path) -> None:
    docs_a = [f"Alpha doc {i}: red blue green yellow orange " * 4 for i in range(48)]
    docs_b = [f"Beta doc {i}: one two three four five six " * 4 for i in range(48)]
    docs_c = [f"Gamma doc {i}: python math code proof lemma " * 4 for i in range(48)]
    tok = RustBPETokenizer.train_from_iterator(iter(docs_a + docs_b + docs_c), vocab_size=288)
    tok.save(base / "tokenizer")
    specials = {tok.encode_special(s) for s in tok.get_special_tokens()}
    sizes = [0 if i in specials else len(tok.decode_single_token_bytes(i)) for i in range(tok.get_vocab_size())]
    torch.save(torch.tensor(sizes, dtype=torch.int32), base / "tokenizer" / "token_bytes.pt")

    for name, docs in [("src_a", docs_a), ("src_b", docs_b), ("src_c", docs_c)]:
        root = base / "data" / name
        tp = root / "train" / "00000.parquet"
        vp = root / "val" / "00000.parquet"
        write_parquet_docs(docs, str(tp), row_group_size=12)
        write_parquet_docs(docs[:4], str(vp), row_group_size=4)
        fp = sha256((sha256(tp.read_bytes()).hexdigest() + sha256(vp.read_bytes()).hexdigest()).encode()).hexdigest()
        (root / "manifest.json").write_text(json.dumps({"fingerprint": fp}), encoding="utf-8")

    sft_dir = base / "data" / "sft" / "sft_src"
    sft_dir.mkdir(parents=True, exist_ok=True)
    train_sft = sft_dir / "train.jsonl"
    val_sft = sft_dir / "val.jsonl"
    train_sft.write_text(
        "".join(json.dumps({"question": f"{i}+1", "answer": str(i + 1)}) + "\n" for i in range(64)),
        encoding="utf-8",
    )
    val_sft.write_text(json.dumps({"question": "2+2", "answer": "4"}) + "\n", encoding="utf-8")
    sft_fp = sha256(
        (sha256(train_sft.read_bytes()).hexdigest() + sha256(val_sft.read_bytes()).hexdigest()).encode()
    ).hexdigest()
    (sft_dir / "manifest.json").write_text(json.dumps({"fingerprint": sft_fp}), encoding="utf-8")


def _cpu_env(base: Path) -> dict[str, str]:
    return {
        **os.environ,
        "NANOCHAT_BASE_DIR": str(base),
        "CUDA_VISIBLE_DEVICES": "",
        "NANOCHAT_DTYPE": "float32",
        "TORCH_COMPILE_DISABLE": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "WANDB_MODE": "disabled",
    }


def _training_inputs(meta: dict) -> dict:
    return {k: v for k, v in meta["user_config"].items() if k not in release._OBSERVATION_FLAGS}


def _run_base_train(base: Path, extra_args: list[str]) -> subprocess.CompletedProcess[str]:
    cmd = [sys.executable, "-m", "scripts.base_train", *extra_args]
    return subprocess.run(cmd, cwd=str(REPO_ROOT), env=_cpu_env(base), capture_output=True, text=True, check=False)


class BaseTrainBranchingParityTests(unittest.TestCase):
    """Real CPU parity tests on d6 SwiGLU + attn_res_blocks=2 with grad_accum=2."""

    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = tempfile.TemporaryDirectory(prefix="branch_parity_")
        cls.root = Path(cls._tmp.name)
        cls.base_single = cls.root / "single"
        cls.base_branch = cls.root / "branch"
        cls.base_preempt = cls.root / "preempt"
        _write_fixture(cls.base_single)
        shutil.copytree(cls.base_single, cls.base_branch)
        shutil.copytree(cls.base_single, cls.base_preempt)

        # Tiny d6 SwiGLU (n_embd=24, 24 % 3 == 0) + attn_res_blocks=2, grad_accum=2 (batch=2, micro=1).
        cls.common = [
            "--device-type", "cpu",
            "--depth", "6",
            "--aspect-ratio", "4",
            "--head-dim", "12",
            "--max-seq-len", "16",
            "--mlp-type", "swiglu",
            "--attn-res-blocks", "2",
            "--device-batch-size", "1",
            "--batch-size", "2",
            "--num-iterations", "6",
            "--warmup-steps", "1",
            "--warmdown-ratio", "0.5",
            "--final-lr-frac", "0.05",
            "--eval-every", "2",
            "--eval-tokens", "16",
            "--sample-every", "-1",
            "--seed", "42",
            "--lossless-packing",
            "--data-seed", "42",
            "--mixture", "src_a:0.75,src_b:0.25",
        ]
        cls.anneal_flags = [
            "--final-mixture", "src_a:0.2,src_b:0.8",
            "--final-mixture-start", str(2 / 6),
            "--anneal-final-lr-frac", "0.0",
        ]
        cls.sub_common = [a if a != "-1" else "2" for a in cls.common]  # --sample-every 2
        cls.sub_anneal = [
            "--final-mixture", "src_b:1.0",
            "--final-mixture-start", str(2 / 6),
            "--anneal-final-lr-frac", "0.0",
        ]
        cls.aw_flags = ["--matrix-optimizer", "adamw", "--matrix-weight-decay", "0.01", "--matrix-lr", "0.001"]
        cls.anneal_inside_wd_args = [
            "--device-type", "cpu",
            "--depth", "6", "--aspect-ratio", "4", "--head-dim", "12", "--max-seq-len", "16",
            "--mlp-type", "swiglu", "--attn-res-blocks", "2",
            "--device-batch-size", "1", "--batch-size", "2",
            "--num-iterations", "10", "--warmup-steps", "1",
            "--warmdown-ratio", "0.8", "--final-lr-frac", "0.2",
            "--eval-every", "-1", "--sample-every", "-1",
            "--seed", "42", "--lossless-packing", "--data-seed", "42",
            "--mixture", "src_a:0.75,src_b:0.25",
            "--final-mixture", "src_a:0.2,src_b:0.8",
            "--final-mixture-start", "0.6",
            "--anneal-final-lr-frac", "0.0",
            "--model-tag", "anneal_inside_wd",
        ]

        # Run independent root base_train fixtures in parallel across distinct checkpoint tags.
        def _run_ann_trunk_and_branch() -> tuple[subprocess.CompletedProcess[str], subprocess.CompletedProcess[str]]:
            r_ann = _run_base_train(
                cls.base_branch,
                cls.common + cls.anneal_flags + ["--stop-at-step", "3", "--model-tag", "ann_trunk"],
            )
            r_from = (
                _run_base_train(cls.base_branch, cls.common + ["--branch-from", "ann_trunk:3", "--model-tag", "from_ann"])
                if r_ann.returncode == 0
                else r_ann
            )
            return r_ann, r_from

        with ThreadPoolExecutor(max_workers=min(12, os.cpu_count() or 4)) as pool:
            f_trunk = pool.submit(_run_base_train, cls.base_branch, cls.common + ["--stop-at-step", "2", "--model-tag", "trunk"])
            f_stop3 = pool.submit(_run_base_train, cls.base_branch, cls.common + ["--stop-at-step", "3", "--model-tag", "trunk_s3"])
            f_full_ctrl = pool.submit(_run_base_train, cls.base_single, cls.common + ["--model-tag", "cand_ctrl"])
            f_full_anneal = pool.submit(
                _run_base_train, cls.base_single, cls.common + cls.anneal_flags + ["--model-tag", "cand_anneal"]
            )
            f_inside_wd = pool.submit(_run_base_train, cls.base_single, cls.anneal_inside_wd_args)
            f_ann_chain = pool.submit(_run_ann_trunk_and_branch)
            f_sft_parent = pool.submit(
                _run_base_train,
                cls.base_single,
                cls.common + ["--num-iterations", "2", "--eval-every", "-1", "--matrix-lr", "0.015", "--model-tag", "sft_parent_base"],
            )
            f_sf = pool.submit(_run_base_train, cls.base_single, cls.sub_common + cls.sub_anneal + ["--model-tag", "cand_strict_sub"])
            f_st = pool.submit(_run_base_train, cls.base_branch, cls.sub_common + ["--stop-at-step", "2", "--model-tag", "trunk_samp"])
            f_af = pool.submit(_run_base_train, cls.base_single, cls.common + cls.aw_flags + ["--model-tag", "cand_adamw"])
            f_at = pool.submit(_run_base_train, cls.base_branch, cls.common + cls.aw_flags + ["--stop-at-step", "2", "--model-tag", "trunk_aw"])

            r_trunk = f_trunk.result()
            cls.r_stop3 = f_stop3.result()
            cls.r_full_ctrl = f_full_ctrl.result()
            cls.r_full_anneal = f_full_anneal.result()
            cls.r_anneal_inside_wd = f_inside_wd.result()
            cls.r_ann_trunk, cls.r_from_ann = f_ann_chain.result()
            cls.r_sft_parent = f_sft_parent.result()
            cls.r_sf = f_sf.result()
            cls.r_st = f_st.result()
            cls.r_af = f_af.result()
            cls.r_at = f_at.result()

        if r_trunk.returncode != 0:
            raise AssertionError(f"Trunk run failed:\nSTDOUT:\n{r_trunk.stdout}\nSTDERR:\n{r_trunk.stderr}")
        cls.trunk_stdout = r_trunk.stdout
        shutil.copytree(
            cls.base_branch / "base_checkpoints" / "trunk",
            cls.base_preempt / "base_checkpoints" / "trunk",
        )

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def _assert_weights_equal(self, path_a: Path, path_b: Path) -> None:
        wa = torch.load(path_a, map_location="cpu")
        wb = torch.load(path_b, map_location="cpu")
        self.assertEqual(set(wa.keys()), set(wb.keys()))
        for key in wa:
            self.assertTrue(torch.equal(wa[key], wb[key]), f"Bit-exact weight mismatch in {key}")

    def test_01_trunk_stop_at_step_state_and_clean_exit(self) -> None:
        trunk_dir = self.base_branch / "base_checkpoints" / "trunk"
        self.assertTrue((trunk_dir / "model_000002.pt").is_file())
        self.assertTrue((trunk_dir / "optim_000002_rank0.pt").is_file())
        self.assertTrue((trunk_dir / "meta_000002.json").is_file())
        self.assertFalse((trunk_dir / "model_000006.pt").exists())

        meta = json.loads((trunk_dir / "meta_000002.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["step"], 2)
        self.assertEqual(meta["model_config"]["n_layer"], 6)
        self.assertEqual(meta["model_config"]["n_embd"], 24)
        self.assertEqual(meta["model_config"]["mlp_type"], "swiglu")
        self.assertEqual(meta["model_config"]["attn_res_blocks"], 2)
        self.assertNotIn("stop_at_step", meta["user_config"])
        self.assertNotIn("branch_from", meta["user_config"])
        self.assertNotIn("anneal_final_lr_frac", meta["user_config"])
        self.assertEqual(meta["dataloader_state_dict"]["by_rank"][0]["next_batch_index"], 4)
        # FLOPs summary must report step=2, not num_iterations=6.
        stage_flops = meta["compute_ledger"]["stages"][-1]["flops"]
        self.assertIn(f"Training FLOPs of this run: {stage_flops:.3e}", self.trunk_stdout)

        # Also verify stop-at-step on a non-multiple of eval_every skips last_step eval pass!
        r_stop3 = self.r_stop3
        self.assertEqual(r_stop3.returncode, 0, msg=r_stop3.stderr)
        self.assertIn("Step 00002 | Validation bpb:", r_stop3.stdout)
        self.assertNotIn("Step 00003 | Validation bpb:", r_stop3.stdout)
        self.assertTrue((self.base_branch / "base_checkpoints" / "trunk_s3" / "model_000003.pt").is_file())

    def test_02_parity_trajectory_1_a0_ctrl(self) -> None:
        tag = "cand_ctrl"
        r_full = self.r_full_ctrl
        r_branch = _run_base_train(self.base_branch, self.common + ["--branch-from", "trunk:2", "--model-tag", tag])
        self.assertEqual(r_full.returncode, 0, msg=r_full.stderr)
        self.assertEqual(r_branch.returncode, 0, msg=r_branch.stderr)
        # Branch must skip duplicate validation pass at step 2 (start_step) and run step 4 and step 6.
        self.assertNotIn("Step 00002 | Validation bpb:", r_branch.stdout)
        self.assertIn("Step 00004 | Validation bpb:", r_branch.stdout)
        self.assertIn("Step 00006 | Validation bpb:", r_branch.stdout)

        dir_full = self.base_single / "base_checkpoints" / tag
        dir_branch = self.base_branch / "base_checkpoints" / tag
        self._assert_weights_equal(dir_full / "model_000006.pt", dir_branch / "model_000006.pt")

        meta_full = json.loads((dir_full / "meta_000006.json").read_text(encoding="utf-8"))
        meta_branch = json.loads((dir_branch / "meta_000006.json").read_text(encoding="utf-8"))
        release._completed_metadata(meta_branch)
        release._assert_semantic(meta_full, meta_branch)
        self.assertEqual(meta_full["user_config"], meta_branch["user_config"])
        self.assertEqual(_training_inputs(meta_full), _training_inputs(meta_branch))
        self.assertEqual(meta_full["lossless_packing"], meta_branch["lossless_packing"])
        self.assertEqual(meta_full["val_bpb"], meta_branch["val_bpb"])
        self.assertEqual(meta_full["loop_state"]["min_val_bpb"], meta_branch["loop_state"]["min_val_bpb"])
        self.assertNotIn("branch_from", meta_branch["user_config"])
        self.assertNotIn("stop_at_step", meta_branch["user_config"])
        self.assertNotIn("anneal_final_lr_frac", meta_branch["user_config"])

    def test_03_parity_trajectory_2_annealed_and_trajectory_3_preemption_resume(self) -> None:
        tag = "cand_anneal"
        r_full = self.r_full_anneal
        # Run Trajectory 2 (branch) and Trajectory 3 (mid) in parallel.
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_branch = pool.submit(
                _run_base_train,
                self.base_branch,
                self.common + self.anneal_flags + ["--branch-from", "trunk:2", "--model-tag", tag],
            )
            f_mid = pool.submit(
                _run_base_train,
                self.base_preempt,
                self.common + self.anneal_flags + ["--branch-from", "trunk:2", "--stop-at-step", "4", "--model-tag", tag],
            )
            r_branch, r_mid = f_branch.result(), f_mid.result()
        self.assertEqual(r_full.returncode, 0, msg=r_full.stderr)
        self.assertEqual(r_branch.returncode, 0, msg=r_branch.stderr)

        dir_full = self.base_single / "base_checkpoints" / tag
        dir_branch = self.base_branch / "base_checkpoints" / tag
        self._assert_weights_equal(dir_full / "model_000006.pt", dir_branch / "model_000006.pt")

        meta_full = json.loads((dir_full / "meta_000006.json").read_text(encoding="utf-8"))
        meta_branch = json.loads((dir_branch / "meta_000006.json").read_text(encoding="utf-8"))
        release._completed_metadata(meta_branch)
        release._assert_semantic(meta_full, meta_branch)
        self.assertEqual(meta_full["user_config"], meta_branch["user_config"])
        self.assertEqual(_training_inputs(meta_full), _training_inputs(meta_branch))
        self.assertEqual(meta_full["lossless_packing"], meta_branch["lossless_packing"])
        self.assertEqual(meta_full["val_bpb"], meta_branch["val_bpb"])
        self.assertEqual(meta_branch["user_config"]["anneal_final_lr_frac"], 0.0)
        self.assertEqual(meta_branch["anneal_final_lr_frac"], 0.0)
        self.assertEqual(meta_branch["compute_ledger"]["stages"][-1]["anneal_final_lr_frac"], 0.0)
        self.assertNotIn("branch_from", meta_branch["user_config"])
        self.assertNotIn("stop_at_step", meta_branch["user_config"])

        # Confirm _assert_semantic pins anneal_final_lr_frac (mutating it must fail).
        tampered = json.loads(json.dumps(meta_branch))
        tampered["compute_ledger"]["stages"][-1]["anneal_final_lr_frac"] = 0.1
        with self.assertRaises(ValueError):
            release._assert_semantic(meta_full, tampered)

        # Verify annealed weights actually differ from un-annealed control (if ctrl already ran).
        ctrl_path = self.base_single / "base_checkpoints" / "cand_ctrl" / "model_000006.pt"
        if ctrl_path.is_file():
            w_ctrl = torch.load(ctrl_path, map_location="cpu")
            w_ann = torch.load(dir_full / "model_000006.pt", map_location="cpu")
            self.assertTrue(any(not torch.equal(w_ctrl[k], w_ann[k]) for k in w_ctrl))

        # Verify LR multiplier schedule printed on stdout:
        # num_iterations=6, warmup=1, warmdown=round(0.5*6)=3 => warmdown_start=3.
        # final_mixture_step=2 (<= warmdown_start=3) => start_lrm = 1.0, linearly decays over [2, 6] to 0.0:
        # step 0: 1.00, step 1: 1.00, step 2: 1.00, step 3: 0.75, step 4: 0.50, step 5: 0.25.
        self.assertIn("step 00002/00006 (33.33%) |", r_branch.stdout)
        self.assertIn("lrm: 1.00 |", r_branch.stdout)
        self.assertIn("step 00003/00006 (50.00%) |", r_branch.stdout)
        self.assertIn("lrm: 0.75 |", r_branch.stdout)
        self.assertIn("step 00004/00006 (66.67%) |", r_branch.stdout)
        self.assertIn("lrm: 0.50 |", r_branch.stdout)
        self.assertIn("step 00005/00006 (83.33%) |", r_branch.stdout)
        self.assertIn("lrm: 0.25 |", r_branch.stdout)

        # Trajectory 3: trunk(0..2) -> branch(2..4, --stop-at-step 4) -> --resume-from-step 4 -> 6
        self.assertEqual(r_mid.returncode, 0, msg=r_mid.stderr)
        dir_preempt = self.base_preempt / "base_checkpoints" / tag
        self.assertTrue((dir_preempt / "model_000004.pt").is_file())
        self.assertFalse((dir_preempt / "model_000006.pt").exists())

        # Run read-only rejection checks on an isolated copy in parallel with the valid resume from step 4 to 6.
        base_preempt_ro = self.root / "preempt_ro"
        shutil.copytree(self.base_preempt, base_preempt_ro)
        anneal_no_lr = [a for a in self.anneal_flags if a not in ("--anneal-final-lr-frac", "0.0")]
        bad_resume_cases = (
            (anneal_no_lr, "anneal-final-lr-frac"),
            (anneal_no_lr + ["--anneal-final-lr-frac", "0.2"], "anneal-final-lr-frac"),
            (self.anneal_flags + ["--warmdown-ratio", "0.25"], "warmdown-ratio"),
            (self.anneal_flags + ["--embedding-lr", "0.1"], "embedding-lr"),
            (self.anneal_flags + ["--fp8"], "fp8"),
            (self.anneal_flags + ["--fp8-recipe", "rowwise"], "fp8-recipe"),
        )
        with ThreadPoolExecutor(max_workers=min(7, os.cpu_count() or 4)) as pool:
            f_res = pool.submit(
                _run_base_train,
                self.base_preempt,
                self.common + self.anneal_flags + ["--resume-from-step", "4", "--model-tag", tag],
            )
            bad_futures = [
                pool.submit(
                    _run_base_train,
                    base_preempt_ro,
                    self.common + bad_flags + ["--resume-from-step", "4", "--model-tag", tag],
                )
                for bad_flags, _err_token in bad_resume_cases
            ]
            bad_results = [f.result() for f in bad_futures]
            r_res = f_res.result()
        for (bad_flags, err_token), r_bad in zip(bad_resume_cases, bad_results, strict=True):
            self.assertNotEqual(r_bad.returncode, 0, f"Expected failure for {bad_flags}")
            self.assertIn(err_token, r_bad.stderr)

        self.assertEqual(r_res.returncode, 0, msg=r_res.stderr)
        # Resumed run must skip duplicate eval at step 4 and run terminal eval at step 6.
        self.assertNotIn("Step 00004 | Validation bpb:", r_res.stdout)
        self.assertIn("Step 00006 | Validation bpb:", r_res.stdout)

        self._assert_weights_equal(dir_full / "model_000006.pt", dir_preempt / "model_000006.pt")
        meta_preempt = json.loads((dir_preempt / "meta_000006.json").read_text(encoding="utf-8"))
        release._completed_metadata(meta_preempt)
        release._assert_semantic(meta_full, meta_preempt)
        self.assertEqual(meta_preempt["user_config"]["resume_from_step"], 4)
        self.assertEqual(
            {k: v for k, v in meta_preempt["user_config"].items() if k != "resume_from_step"},
            {k: v for k, v in meta_full["user_config"].items() if k != "resume_from_step"},
        )
        self.assertEqual(
            {k: v for k, v in _training_inputs(meta_preempt).items() if k != "resume_from_step"},
            {k: v for k, v in _training_inputs(meta_full).items() if k != "resume_from_step"},
        )
        self.assertEqual(meta_full["lossless_packing"], meta_preempt["lossless_packing"])
        self.assertEqual(meta_full["val_bpb"], meta_preempt["val_bpb"])

    def test_04_anneal_lr_from_inside_stock_warmdown(self) -> None:
        """When final_mixture_step > warmdown_start, anneal starts smoothly from _stock_lr_multiplier(final_mixture_step)."""
        # num_iterations=10, warmup=1, warmdown_ratio=0.8 => warmdown_iters=8, warmdown_start=2, final_lr_frac=0.2.
        # final_mixture_start=0.6 => final_mixture_step=6.
        # _stock_lr_multiplier(6) = ((10-6)/8)*1.0 + (1-0.5)*0.2 = 0.5 + 0.1 = 0.60.
        # Over [6, 10] with anneal_final_lr_frac=0.0: step 6 -> 0.60, step 7 -> 0.45, step 8 -> 0.30, step 9 -> 0.15.
        r = self.r_anneal_inside_wd
        self.assertEqual(r.returncode, 0, msg=r.stderr)
        for step_idx, expected_lrm in ((5, "0.70"), (6, "0.60"), (7, "0.45"), (8, "0.30"), (9, "0.15")):
            self.assertRegex(r.stdout, rf"step 0000{step_idx}/00010 .* lrm: {expected_lrm} \|")

    def test_05_branch_and_flag_rejection_guards(self) -> None:
        base_branch_cmd = self.common + ["--branch-from", "trunk:2", "--model-tag", "bad_branch"]

        def _replace(cmd: list[str], flag: str, value: str) -> list[str]:
            out = list(cmd)
            idx = out.index(flag)
            out[idx + 1] = value
            return out

        def _drop(cmd: list[str], *flags: str) -> list[str]:
            out = []
            skip_next = False
            for tok in cmd:
                if skip_next:
                    skip_next = False
                    continue
                if tok in flags:
                    if tok != "--lossless-packing":
                        skip_next = True
                    continue
                out.append(tok)
            return out

        bad_cases: list[tuple[str, list[str], str]] = [
            # Architecture mismatches
            ("attn_res_blocks mismatch", _replace(base_branch_cmd, "--attn-res-blocks", "0"), "architecture"),
            ("mlp_type mismatch", _replace(base_branch_cmd, "--mlp-type", "relu2"), "architecture"),
            ("depth mismatch", _replace(base_branch_cmd, "--depth", "4"), "architecture"),
            ("max_seq_len mismatch", _replace(base_branch_cmd, "--max-seq-len", "32"), "architecture"),
            # Optimizer / LR / WD / schedule / seed / layout mismatches
            ("matrix_lr mismatch", base_branch_cmd + ["--matrix-lr", "0.01"], "matrix-lr"),
            ("weight_decay mismatch", base_branch_cmd + ["--weight-decay", "0.1"], "weight-decay"),
            ("embedding_lr mismatch", base_branch_cmd + ["--embedding-lr", "0.1"], "embedding-lr"),
            ("unembedding_lr mismatch", base_branch_cmd + ["--unembedding-lr", "0.004"], "unembedding-lr"),
            ("scalar_lr mismatch", base_branch_cmd + ["--scalar-lr", "0.2"], "scalar-lr"),
            ("num_iterations mismatch", _replace(base_branch_cmd, "--num-iterations", "8"), "num-iterations"),
            ("warmup_steps mismatch", _replace(base_branch_cmd, "--warmup-steps", "2"), "warmup-steps"),
            ("warmdown_ratio mismatch", _replace(base_branch_cmd, "--warmdown-ratio", "0.25"), "warmdown-ratio"),
            ("final_lr_frac mismatch", _replace(base_branch_cmd, "--final-lr-frac", "0.1"), "final-lr-frac"),
            ("seed mismatch", _replace(base_branch_cmd, "--seed", "99"), "seed"),
            ("data_seed mismatch", _replace(base_branch_cmd, "--data-seed", "99"), "data-seed"),
            ("device_batch_size mismatch", _replace(base_branch_cmd, "--device-batch-size", "2"), "device-batch-size"),
            ("batch_size mismatch", _replace(base_branch_cmd, "--batch-size", "4"), "batch-size"),
            ("batch_size auto vs explicit", _replace(base_branch_cmd, "--batch-size", "-1"), "batch-size"),
            ("fp8 mismatch", base_branch_cmd + ["--fp8"], "fp8"),
            ("fp8_recipe mismatch", base_branch_cmd + ["--fp8-recipe", "rowwise"], "fp8-recipe"),
            # Missing lossless-packing / model-tag / parent == child
            ("missing lossless-packing", _drop(base_branch_cmd, "--lossless-packing"), "lossless-packing"),
            ("missing model-tag", _drop(base_branch_cmd, "--model-tag"), "model-tag"),
            ("empty model-tag", _replace(base_branch_cmd, "--model-tag", ""), "model-tag"),
            ("whitespace model-tag", _replace(base_branch_cmd, "--model-tag", "   "), "model-tag"),
            ("whitespace parent tag", _replace(base_branch_cmd, "--branch-from", "   :2"), "parent tag"),
            ("parent_dir == checkpoint_dir", _replace(base_branch_cmd, "--model-tag", "trunk"), "must differ"),
            # Mutual exclusions & syntax
            ("mutual exclusion resume", base_branch_cmd + ["--resume-from-step", "2"], "mutually exclusive"),
            ("mutual exclusion init-from", base_branch_cmd + ["--init-from", "trunk:2"], "mutually exclusive"),
            ("bad branch-from format", _replace(base_branch_cmd, "--branch-from", "trunk"), "format"),
            ("branch_step == 0", _replace(base_branch_cmd, "--branch-from", "trunk:0"), "branch_step"),
            ("branch_step == num_iterations", _replace(base_branch_cmd, "--branch-from", "trunk:6"), "branch_step"),
            # final_mixture guards on branch
            (
                "non-subset final_mixture",
                base_branch_cmd + ["--final-mixture", "src_b:0.5,src_c:0.5", "--final-mixture-start", str(2 / 6)],
                "subset",
            ),
            (
                "final_mixture_step != branch_step",
                base_branch_cmd + ["--final-mixture", "src_a:0.2,src_b:0.8", "--final-mixture-start", "0.5"],
                "final_mixture_step",
            ),
            # anneal_final_lr_frac guards
            ("anneal_lr without final_mixture", self.common + ["--anneal-final-lr-frac", "0.0", "--model-tag", "x"], "requires --final-mixture"),
            ("anneal_lr < 0", self.common + ["--final-mixture", "src_a:0.5,src_b:0.5", "--final-mixture-start", "0.5", "--anneal-final-lr-frac", "-0.1", "--model-tag", "x"], "finite float"),
            ("anneal_lr > 1", self.common + ["--final-mixture", "src_a:0.5,src_b:0.5", "--final-mixture-start", "0.5", "--anneal-final-lr-frac", "1.1", "--model-tag", "x"], "finite float"),
            (
                "anneal_lr final_mixture_step < warmup_steps",
                _replace(self.common, "--warmup-steps", "4") + ["--final-mixture", "src_a:0.5,src_b:0.5", "--final-mixture-start", str(2 / 6), "--anneal-final-lr-frac", "0.0", "--model-tag", "x"],
                "warmup-steps",
            ),
            # stop_at_step guards
            ("stop_at_step == 0", self.common + ["--stop-at-step", "0", "--model-tag", "x"], "stop-at-step"),
            ("stop_at_step == num_iterations", self.common + ["--stop-at-step", "6", "--model-tag", "x"], "stop-at-step"),
            ("stop_at_step <= branch_step", base_branch_cmd + ["--stop-at-step", "2"], "stop-at-step"),
        ]

        # Prepare independent tampered-metadata trunks before dispatching parallel subprocesses.
        tampered_dir = self.base_branch / "base_checkpoints" / "trunk_bad_idx"
        shutil.copytree(self.base_branch / "base_checkpoints" / "trunk", tampered_dir)
        meta_path = tampered_dir / "meta_000002.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["dataloader_state_dict"]["by_rank"][0]["next_batch_index"] = 999
        meta_path.write_text(json.dumps(meta), encoding="utf-8")

        tampered_float_dir = self.base_branch / "base_checkpoints" / "trunk_float_idx"
        shutil.copytree(self.base_branch / "base_checkpoints" / "trunk", tampered_float_dir)
        meta_float_path = tampered_float_dir / "meta_000002.json"
        meta_float = json.loads(meta_float_path.read_text(encoding="utf-8"))
        meta_float["dataloader_state_dict"]["by_rank"][0]["next_batch_index"] = 4.0
        meta_float_path.write_text(json.dumps(meta_float), encoding="utf-8")

        tampered_flops_dir = self.base_branch / "base_checkpoints" / "trunk_bad_flops"
        shutil.copytree(self.base_branch / "base_checkpoints" / "trunk", tampered_flops_dir)
        meta_path2 = tampered_flops_dir / "meta_000002.json"
        meta2 = json.loads(meta_path2.read_text(encoding="utf-8"))
        meta2["compute_ledger"]["stages"][-1]["flops"] += 1.0
        meta_path2.write_text(json.dumps(meta2), encoding="utf-8")

        with ThreadPoolExecutor(max_workers=min(16, os.cpu_count() or 8)) as pool:
            bad_futures = [pool.submit(_run_base_train, self.base_branch, cmd_args) for _, cmd_args, _ in bad_cases]
            f_bad_idx = pool.submit(
                _run_base_train,
                self.base_branch,
                self.common + ["--branch-from", "trunk_bad_idx:2", "--model-tag", "from_bad_idx"],
            )
            f_float_idx = pool.submit(
                _run_base_train,
                self.base_branch,
                self.common + ["--branch-from", "trunk_float_idx:2", "--model-tag", "from_float_idx"],
            )
            f_bad_flops = pool.submit(
                _run_base_train,
                self.base_branch,
                self.common + ["--branch-from", "trunk_bad_flops:2", "--model-tag", "from_bad_flops"],
            )
            results = [f.result() for f in bad_futures]
            r_bad_idx = f_bad_idx.result()
            r_float_idx = f_float_idx.result()
            r_bad_flops = f_bad_flops.result()

        for (label, _cmd_args, expected_err), res in zip(bad_cases, results, strict=True):
            with self.subTest(case=label):
                self.assertNotEqual(res.returncode, 0, f"Expected failure for {label}, got rc=0")
                self.assertIn(expected_err, res.stderr, f"Case {label}: missing {expected_err!r} in:\n{res.stderr}")

        # Branching from an already-annealed trunk must be rejected.
        self.assertEqual(self.r_ann_trunk.returncode, 0, msg=self.r_ann_trunk.stderr)
        self.assertNotEqual(self.r_from_ann.returncode, 0)
        self.assertIn("un-annealed", self.r_from_ann.stderr)

        # Tampered next_batch_index (int & float) and tampered FLOPs in trunk metadata must be rejected.
        self.assertNotEqual(r_bad_idx.returncode, 0)
        self.assertIn("next_batch_index", r_bad_idx.stderr)
        self.assertNotEqual(r_float_idx.returncode, 0)
        self.assertIn("next_batch_index", r_float_idx.stderr)
        self.assertNotEqual(r_bad_flops.returncode, 0)
        self.assertIn("FLOPs", r_bad_flops.stderr)

    def test_06_chat_sft_refreshes_user_config_after_inherit_parent_arg(self) -> None:
        # Train a tiny parent base checkpoint with explicit non-default matrix_lr=0.015.
        parent_tag = "sft_parent_base"
        r_pt = self.r_sft_parent
        self.assertEqual(r_pt.returncode, 0, msg=r_pt.stderr)

        # Run chat_sft WITHOUT passing --max-seq-len, --device-batch-size, --batch-size,
        # --embedding-lr, --unembedding-lr, or --matrix-lr -> all must be inherited and saved in user_config!
        sft_tag = "sft_inherited_cfg"
        sft_cmd = [
            sys.executable, "-m", "scripts.chat_sft",
            "--device-type", "cpu",
            "--source", "base",
            "--model-tag", parent_tag,
            "--model-step", "2",
            "--output-tag", sft_tag,
            "--mixture", "sft_src:1",
            "--data-seed", "42",
            "--num-iterations", "1",
            "--require-exact-steps",
            "--load-optimizer", "1",
            "--val-every", "-1",
            "--eval-every", "-1",
            "--eval-tokens", "16",
        ]
        r_sft = subprocess.run(
            sft_cmd, cwd=str(REPO_ROOT), env=_cpu_env(self.base_single), capture_output=True, text=True, check=False
        )
        self.assertEqual(r_sft.returncode, 0, msg=f"STDOUT:\n{r_sft.stdout}\nSTDERR:\n{r_sft.stderr}")

        sft_meta = json.loads(
            (self.base_single / "chatsft_checkpoints" / sft_tag / "meta_000001.json").read_text(encoding="utf-8")
        )
        uc = sft_meta["user_config"]
        self.assertEqual(uc["max_seq_len"], 16)
        self.assertEqual(uc["device_batch_size"], 1)
        self.assertEqual(uc["batch_size"], 2)
        self.assertEqual(uc["embedding_lr"], 0.3)
        self.assertEqual(uc["unembedding_lr"], 0.008)
        self.assertEqual(uc["matrix_lr"], 0.015)

        # Stage-2 SFT (--source sft) without explicit LR flags must inherit Stage-1's resolved
        # unembedding_lr=0.008 and matrix_lr=0.015 instead of falling back to 0.004 / 0.02!
        # Also verify --sft-exposure writes the exposure JSON while being stripped from meta["user_config"]
        # so D07 release-audit training_inputs equality is never broken by an output path.
        sft2_tag = "sft2_inherited_cfg"
        exp_path = self.root / "sft2_exposure.json"
        sft2_cmd = [
            sys.executable, "-m", "scripts.chat_sft",
            "--device-type", "cpu",
            "--source", "sft",
            "--model-tag", sft_tag,
            "--model-step", "1",
            "--output-tag", sft2_tag,
            "--mixture", "sft_src:1",
            "--data-seed", "43",
            "--num-iterations", "1",
            "--require-exact-steps",
            "--sft-exposure", str(exp_path),
            "--load-optimizer", "0",
            "--val-every", "-1",
            "--eval-every", "-1",
            "--eval-tokens", "16",
        ]
        sft2_noexp_tag = "sft2_inherited_cfg_noexp"
        sft2_noexp_cmd = [
            sys.executable, "-m", "scripts.chat_sft",
            "--device-type", "cpu",
            "--source", "sft",
            "--model-tag", sft_tag,
            "--model-step", "1",
            "--output-tag", sft2_noexp_tag,
            "--mixture", "sft_src:1",
            "--data-seed", "43",
            "--num-iterations", "1",
            "--require-exact-steps",
            "--load-optimizer", "0",
            "--val-every", "-1",
            "--eval-every", "-1",
            "--eval-tokens", "16",
        ]
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_sft2 = pool.submit(
                subprocess.run,
                sft2_cmd, cwd=str(REPO_ROOT), env=_cpu_env(self.base_single), capture_output=True, text=True, check=False,
            )
            f_sft2_noexp = pool.submit(
                subprocess.run,
                sft2_noexp_cmd, cwd=str(REPO_ROOT), env=_cpu_env(self.base_single), capture_output=True, text=True, check=False,
            )
            r_sft2, r_sft2_noexp = f_sft2.result(), f_sft2_noexp.result()
        self.assertEqual(r_sft2.returncode, 0, msg=f"STDOUT:\n{r_sft2.stdout}\nSTDERR:\n{r_sft2.stderr}")
        self.assertTrue(exp_path.is_file(), "Expected --sft-exposure JSON to be written")
        exp_doc = json.loads(exp_path.read_text(encoding="utf-8"))
        self.assertIsInstance(exp_doc, dict)
        self.assertIn("consumed", exp_doc)

        sft2_meta = json.loads(
            (self.base_single / "chatsft_checkpoints" / sft2_tag / "meta_000001.json").read_text(encoding="utf-8")
        )
        uc2 = sft2_meta["user_config"]
        self.assertNotIn("sft_exposure", uc2)
        self.assertNotIn("sft_exposure", _training_inputs(sft2_meta))
        self.assertEqual(uc2["max_seq_len"], 16)
        self.assertEqual(uc2["device_batch_size"], 1)
        self.assertEqual(uc2["batch_size"], 2)
        self.assertEqual(uc2["embedding_lr"], 0.3)
        self.assertEqual(uc2["unembedding_lr"], 0.008)
        self.assertEqual(uc2["matrix_lr"], 0.015)

        # Matched run without --sft-exposure must produce identical training_inputs (up to output_tag)
        self.assertEqual(r_sft2_noexp.returncode, 0, msg=f"STDOUT:\n{r_sft2_noexp.stdout}\nSTDERR:\n{r_sft2_noexp.stderr}")
        sft2_noexp_meta = json.loads(
            (self.base_single / "chatsft_checkpoints" / sft2_noexp_tag / "meta_000001.json").read_text(encoding="utf-8")
        )
        ti_exp = {k: v for k, v in _training_inputs(sft2_meta).items() if k != "output_tag"}
        ti_noexp = {k: v for k, v in _training_inputs(sft2_noexp_meta).items() if k != "output_tag"}
        self.assertEqual(ti_exp, ti_noexp)

    def test_07_adamw_strict_subset_and_sample_every_branch_parity(self) -> None:
        # 1. Strict-subset final_mixture (src_b:1.0) + sample_every=2 (divides branch_step=2) parity
        # 2. AdamW matrix optimizer parity + mismatch rejection
        tag_sub = "cand_strict_sub"
        sub_common = self.sub_common
        sub_anneal = self.sub_anneal
        tag_aw = "cand_adamw"
        aw_flags = self.aw_flags
        r_sf, r_st, r_af, r_at = self.r_sf, self.r_st, self.r_af, self.r_at
        self.assertEqual(r_sf.returncode, 0, msg=r_sf.stderr)
        self.assertEqual(r_st.returncode, 0, msg=r_st.stderr)
        self.assertEqual(r_af.returncode, 0, msg=r_af.stderr)
        self.assertEqual(r_at.returncode, 0, msg=r_at.stderr)

        with ThreadPoolExecutor(max_workers=3) as pool:
            f_sb = pool.submit(
                _run_base_train,
                self.base_branch,
                sub_common + sub_anneal + ["--branch-from", "trunk_samp:2", "--model-tag", tag_sub],
            )
            f_ab = pool.submit(
                _run_base_train,
                self.base_branch,
                self.common + aw_flags + ["--branch-from", "trunk_aw:2", "--model-tag", tag_aw],
            )
            f_aw_bad = pool.submit(
                _run_base_train,
                self.base_branch,
                self.common + ["--matrix-optimizer", "adamw", "--matrix-weight-decay", "0.02", "--matrix-lr", "0.001",
                               "--branch-from", "trunk_aw:2", "--model-tag", "cand_aw_bad"],
            )
            r_sb, r_ab, r_aw_bad = f_sb.result(), f_ab.result(), f_aw_bad.result()
        self.assertEqual(r_sb.returncode, 0, msg=r_sb.stderr)
        # Single-pass samples at steps 2, 4, 6 (3 times); trunk samples at 2 (1 time); branch skips 2 and samples at 4, 6 (2 times).
        self.assertEqual(r_sf.stdout.count("The capital of France is"), 3)
        self.assertEqual(r_st.stdout.count("The capital of France is"), 1)
        self.assertEqual(r_sb.stdout.count("The capital of France is"), 2)
        self._assert_weights_equal(
            self.base_single / "base_checkpoints" / tag_sub / "model_000006.pt",
            self.base_branch / "base_checkpoints" / tag_sub / "model_000006.pt",
        )
        meta_sf = json.loads((self.base_single / "base_checkpoints" / tag_sub / "meta_000006.json").read_text(encoding="utf-8"))
        meta_sb = json.loads((self.base_branch / "base_checkpoints" / tag_sub / "meta_000006.json").read_text(encoding="utf-8"))
        release._completed_metadata(meta_sb)
        release._assert_semantic(meta_sf, meta_sb)
        self.assertEqual(meta_sf["user_config"], meta_sb["user_config"])

        self.assertEqual(r_ab.returncode, 0, msg=r_ab.stderr)
        self._assert_weights_equal(
            self.base_single / "base_checkpoints" / tag_aw / "model_000006.pt",
            self.base_branch / "base_checkpoints" / tag_aw / "model_000006.pt",
        )
        self.assertNotEqual(r_aw_bad.returncode, 0)
        self.assertIn("matrix-weight-decay", r_aw_bad.stderr)


if __name__ == "__main__":
    unittest.main()
