"""Unit tests for `scripts.runner_utils` CLI helpers used by `runs/experiment.sh`."""

from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts import runner_utils as ru


def _write_pt(path: Path, payload: bytes = b"PK\x03\x04valid-zip-pt") -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)


class RunnerUtilsTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="runner_utils_test_")
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_is_valid_pt_file(self) -> None:
        zip_pt = self.root / "zip.pt"
        pkl_pt = self.root / "pkl.pt"
        bad_pt = self.root / "bad.pt"
        empty_pt = self.root / "empty.pt"
        _write_pt(zip_pt, b"PK\x03\x04payload")
        _write_pt(pkl_pt, b"\x80\x02pickle")
        _write_pt(bad_pt, b"NOT_VALID")
        _write_pt(empty_pt, b"")
        self.assertTrue(ru.is_valid_pt_file(zip_pt))
        self.assertTrue(ru.is_valid_pt_file(pkl_pt))
        self.assertFalse(ru.is_valid_pt_file(bad_pt))
        self.assertFalse(ru.is_valid_pt_file(empty_pt))
        self.assertFalse(ru.is_valid_pt_file(self.root / "missing.pt"))

    def test_validate_final_mixture_start_and_floats(self) -> None:
        ru.validate_final_mixture_start("0.8")
        for bad in ("0.0", "1.0", "-0.1", "nan", "inf", "abc"):
            with self.assertRaises(SystemExit):
                ru.validate_final_mixture_start(bad)

        valid = [
            "0.48", "0.65", "0.05", "0.0",
            "0.02", "0.3", "0.008", "0.5",
            "0.1", "0.05", "0.5", "0.0", "", "", "", "0.1", "",
        ]
        ru.validate_floats(valid)
        self.assertEqual(ru.main(["validate-floats", "--", *valid]), 0)

        env_map = {name: val for (name, *_), val in zip(ru._FLOAT_SPECS, valid, strict=True)}
        with patch.dict(os.environ, env_map, clear=False):
            self.assertEqual(ru.main(["validate-floats", "--from-env"]), 0)

        bad_neg = list(valid)
        bad_neg[0] = "-0.01"
        with self.assertRaises(SystemExit):
            ru.validate_floats(bad_neg)

        bad_strict = list(valid)
        bad_strict[8] = "0.0"
        with self.assertRaises(SystemExit):
            ru.validate_floats(bad_strict)

        bad_hi = list(valid)
        bad_hi[1] = "1.5"
        with self.assertRaises(SystemExit):
            ru.validate_floats(bad_hi)

    def test_stage_readonly_tree_and_sync_new_real_files(self) -> None:
        src = self.root / "src"
        dst = self.root / "dst"
        (src / "sub").mkdir(parents=True)
        (src / "sub" / "a.parquet").write_bytes(b"data-a")
        (dst / "sub").mkdir(parents=True)
        (dst / "sub" / "a.parquet").symlink_to(self.root / "dangling_target")

        ru.stage_readonly_tree(src, dst)
        self.assertTrue((dst / "sub" / "a.parquet").is_symlink())
        self.assertEqual((dst / "sub" / "a.parquet").read_bytes(), b"data-a")
        # No-op when src == dst
        ru.stage_readonly_tree(dst, dst)

        stage = self.root / "stage"
        persist = self.root / "persist"
        (stage / "t").mkdir(parents=True)
        (stage / "t" / "00000.parquet").write_bytes(b"real-parquet")
        (stage / "t" / "manifest.json").write_text("{}", encoding="utf-8")
        (stage / "t" / "ignore.lock").write_text("lock", encoding="utf-8")
        (stage / "t" / ".tmp.123").write_text("tmp", encoding="utf-8")

        ru.sync_new_real_files(stage, persist)
        self.assertTrue((persist / "t" / "00000.parquet").is_file())
        self.assertTrue((persist / "t" / "manifest.json").is_file())
        self.assertFalse((persist / "t" / "ignore.lock").exists())
        self.assertFalse((persist / "t" / ".tmp.123").exists())
        self.assertTrue((stage / "t" / "00000.parquet").is_symlink())
        self.assertEqual((stage / "t" / "00000.parquet").resolve(), (persist / "t" / "00000.parquet").resolve())

    def test_find_and_prune_base_checkpoints(self) -> None:
        ckpt = self.root / "base_ckpt"
        ckpt.mkdir()
        for step in (100, 200, 300, 400):
            (ckpt / f"meta_{step:06d}.json").write_text(json.dumps({"step": step, "world_size": 2}), encoding="utf-8")
            _write_pt(ckpt / f"model_{step:06d}.pt")
            _write_pt(ckpt / f"optim_{step:06d}_rank0.pt")
            _write_pt(ckpt / f"optim_{step:06d}_rank1.pt")
        # Corrupt step 400 rank1 so downward fallback picks 300
        (ckpt / "optim_000400_rank1.pt").write_bytes(b"CORRUPT")
        self.assertEqual(ru.find_highest_valid_base_ckpt(ckpt, 2, 400), 300)
        self.assertEqual(ru.find_highest_valid_base_ckpt(ckpt, 2, 250), 200)
        self.assertEqual(ru.find_highest_valid_base_ckpt(ckpt, 4, 400), -1)

        ru.prune_base_checkpoints(ckpt, keep_last=1, final_step=400, keep_steps_raw="200")
        remaining = {p.name for p in ckpt.iterdir()}
        self.assertIn("meta_000400.json", remaining)
        self.assertIn("meta_000200.json", remaining)
        self.assertNotIn("meta_000100.json", remaining)
        self.assertNotIn("meta_000300.json", remaining)

        # keep_last=0 keeps only final_step (and keep_steps_raw); negative keep_last must fail closed.
        ru.prune_base_checkpoints(ckpt, keep_last=0, final_step=400, keep_steps_raw="")
        self.assertEqual({p.name for p in ckpt.iterdir()}, {
            "meta_000400.json", "model_000400.pt", "optim_000400_rank0.pt", "optim_000400_rank1.pt",
        })
        with self.assertRaises(SystemExit):
            ru.prune_base_checkpoints(ckpt, keep_last=-1, final_step=400, keep_steps_raw="")

    def test_sft_ckpt_and_mixture_resolution(self) -> None:
        sft_dir = self.root / "sft"
        sft_dir.mkdir()
        (sft_dir / "meta_000010.json").write_text(json.dumps({"step": 10}), encoding="utf-8")
        _write_pt(sft_dir / "model_000010.pt")
        self.assertTrue(ru.is_valid_sft_ckpt(sft_dir, 10))
        self.assertFalse(ru.is_valid_sft_ckpt(sft_dir, 11))

        cfg = self.root / "sft_cfg.json"
        cfg.write_text(
            json.dumps({
                "sft": {
                    "final_gsm8k": {},
                    "final_mbpp": {},
                    "final_tinygsm_qwen_full": {},
                    "final_smoltalk_py_qwen_1def_mbpp": {},
                    "final_magicoder_py_qwen_purebare": {},
                }
            }),
            encoding="utf-8",
        )
        self.assertEqual(
            ru.resolve_sft_mixture(cfg),
            "final_tinygsm_qwen_full:1.9368,final_magicoder_py_qwen_purebare:2.0757,"
            "final_smoltalk_py_qwen_1def_mbpp:3.6482,final_mbpp:6.7303,final_gsm8k:6.1013",
        )

    def test_inspect_and_stage_rl_progress(self) -> None:
        rl_root = self.root / "rl"
        self.assertEqual(ru.inspect_rl_progress(rl_root, "tag1", 1000, 1000), "fresh tag1 -1 1000 1000")

        tag_dir = rl_root / "tag1"
        tag_dir.mkdir(parents=True)
        meta = {"step": 50, "compute_ledger": {"stages": [{"stage": "rl", "math_tokens": 400, "code_tokens": 250}]}}
        (tag_dir / "meta_000050.json").write_text(json.dumps(meta), encoding="utf-8")
        _write_pt(tag_dir / "model_000050.pt")
        self.assertEqual(ru.inspect_rl_progress(rl_root, "tag1", 1000, 1000), "resume tag1 50 600 750")

        # Stray subdirectories inside dst_dir must not crash stage_rl_resume_source.
        (rl_root / "tag1_resume_src" / "stray_dir").mkdir(parents=True)
        ru.stage_rl_resume_source(rl_root, "tag1", "tag1_resume_src", 50, "tag1")
        self.assertTrue((rl_root / "tag1_resume_src" / "model_000050.pt").is_file())
        self.assertTrue((rl_root / "tag1_resume_src" / "stray_dir").is_dir())
        self.assertEqual(list(tag_dir.iterdir()), [])
        self.assertEqual(ru.inspect_rl_progress(rl_root, "tag1", 1000, 1000), "resume tag1_resume_src 50 600 750")

        done_meta = {"step": 60, "compute_ledger": {"stages": [{"stage": "rl", "math_tokens": 1000, "code_tokens": 1000}]}}
        (tag_dir / "meta_000060.json").write_text(json.dumps(done_meta), encoding="utf-8")
        _write_pt(tag_dir / "model_000060.pt")
        self.assertEqual(ru.inspect_rl_progress(rl_root, "tag1", 1000, 1000), "done tag1 60 0 0")

    def test_specs_equivalent_and_list_sources(self) -> None:
        a_file = self.root / "a.txt"
        b_file = self.root / "b.txt"
        a_file.write_text("same-keys\n", encoding="utf-8")
        b_file.write_text("same-keys\n", encoding="utf-8")
        old = {"registry": "tinygsm", "data_flops": 0, "notes": f"desc (allowlist_path={a_file})"}
        new = {"registry": "tinygsm", "notes": f"desc (allowlist_path={b_file})"}
        self.assertTrue(ru._specs_equivalent(old, new))
        b_file.write_text("different-keys\n", encoding="utf-8")
        self.assertFalse(ru._specs_equivalent(old, new))

        cfg = self.root / "pt.json"
        cfg.write_text(json.dumps({"pretrain": {"a": {}, "b": {}}}), encoding="utf-8")
        self.assertEqual(ru.list_config_sources(str(cfg), "pretrain"), ["a", "b"])
        self.assertTrue(len(ru.list_config_sources("", "rl")) > 0)

    def test_check_budget_and_source_is_up_to_date(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        msg = ru.check_budget(repo_root / "configs/plans/final_w6b_stageC.json")
        self.assertIn("Budget check PASSED:", msg)

        with patch.dict(os.environ, {"NANOCHAT_BASE_DIR": str(self.root)}):
            cfg = self.root / "pt.json"
            cfg.write_text(json.dumps({"pretrain": {"s1": {"registry": "fineweb"}}}), encoding="utf-8")
            self.assertFalse(ru.source_is_up_to_date("pretrain", "s1", str(cfg)))


if __name__ == "__main__":
    unittest.main()
