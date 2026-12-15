"""Tests for Stage-C-native `scripts/diagnostics/release.py` (`release-audit`)."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.diagnostics import decision, release


def _source_entry(kind: str, name: str, data_flops: float) -> tuple[dict, str]:
    spec = {"dataset": f"hf/{name}", "data_flops": data_flops}
    outputs = [["00000.parquet", "a" * 64]]
    value = {"spec": spec, "version": "1", "outputs": outputs}
    fp = hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()
    entry = {
        "kind": kind,
        "name": name,
        "spec": spec,
        "pipeline_version": "1",
        "outputs": [{"file": "00000.parquet", "content_sha256": "a" * 64}],
        "counts": {"train": 100, "contaminated": 0},
        "data_flops": data_flops,
        "fingerprint": fp,
    }
    return entry, fp


def _build_package(
    root: Path,
    *,
    train_flops: float = 2.799e18,
    data_flops: float = 15_234_422_109_509_222_400,
    team: str = "CS433 Team",
) -> Path:
    pkg = root / "submission"
    (pkg / "policy" / "tokenizer").mkdir(parents=True)
    (pkg / "submission.json").write_text(json.dumps({
        "models": {"policy": "policy"},
        "data_card": "data_card.json",
        "data_manifest": "data_manifest.json",
        "runner": "experiment.sh",
    }), encoding="utf-8")
    (pkg / "experiment.sh").write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")
    (pkg / "policy" / "model_000010.pt").write_bytes(b"weights")
    (pkg / "policy" / "tokenizer" / "tokenizer.pkl").write_bytes(b"tok")
    (pkg / "policy" / "tokenizer" / "token_bytes.pt").write_bytes(b"tb")

    pt_src, pt_fp = _source_entry("pretrain", "final_finemath_checked", float(data_flops))
    sft_src, sft_fp = _source_entry("sft", "final_mbpp", 0.0)
    rl_src, rl_fp = _source_entry("rl", "gsm8k", 0.0)

    pt_flops = train_flops * 0.90
    sft_flops = train_flops * 0.05
    rl_flops = train_flops - pt_flops - sft_flops
    meta = {
        "step": 10,
        "model_config": {"n_layer": 16, "n_embd": 768},
        "user_config": {"depth": 16, "run": "stageC"},
        "compute_ledger": {
            "train_flops": train_flops,
            "stages": [
                {
                    "stage": "base_train", "model_tag": "w6b", "step": 100, "uid": "1" * 32,
                    "init_from": None, "flops": pt_flops, "tokens": 10000,
                    "mixture": "final_finemath_checked:1.0",
                    "data": {"pretrain": {"final_finemath_checked": pt_fp}},
                },
                {
                    "stage": "sft", "model_tag": "w6b_sft", "step": 20, "uid": "2" * 32,
                    "parent": "base:w6b:100", "flops": sft_flops, "tokens": 2000,
                    "mixture": "final_mbpp:1.0",
                    "data": {"sft": {"final_mbpp": sft_fp}},
                },
                {
                    "stage": "rl", "model_tag": "w6b_rl", "step": 10, "uid": "3" * 32,
                    "parent": "sft:w6b_sft:20", "flops": rl_flops, "rollout_flops": rl_flops * 0.6,
                    "math_tokens": 500, "code_tokens": 500,
                    "data": {"rl": {"gsm8k": rl_fp}},
                },
            ],
        },
    }
    (pkg / "policy" / "meta_000010.json").write_text(json.dumps(meta), encoding="utf-8")
    (pkg / "data_manifest.json").write_text(json.dumps({"problems": [], "sources": [pt_src, sft_src, rl_src]}), encoding="utf-8")
    (pkg / "data_card.json").write_text(json.dumps({
        "team": team,
        "notes": "Stage C one-policy submission",
        "data_flops": data_flops,
        "sources": [
            {
                "kind": src["kind"], "name": src["name"], "how_used": f"Used in {src['kind']}",
                "spec": src["spec"], "train_docs": 100, "contaminated_removed": 0, "data_flops": src["data_flops"],
            }
            for src in (pt_src, sft_src, rl_src)
        ],
    }), encoding="utf-8")
    return pkg


class ReleaseAuditTests(unittest.TestCase):
    def test_valid_stageC_package_with_large_data_flops_and_real_allowlists(self) -> None:
        repo_root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as td:
            pkg = _build_package(Path(td))
            with patch.object(release, "check_course_files", return_value={"scripts/evaluate.py": "a" * 64}):
                res = release._release_audit_command(argparse.Namespace(
                    run_id="rel-ok",
                    package=pkg,
                    allowlists_env=repo_root / "configs" / "allowlists" / "allowlists.env",
                    eval_summary=None,
                    eval_rows=None,
                    eval_wall_seconds=None,
                ))
            self.assertEqual(res["status"], "ok")
            self.assertTrue(res["strict_cap_verified"])
            self.assertEqual(res["checkpoint_id"], "rl:w6b_rl:10")
            self.assertEqual(len(res["allowlists_verified"]), 6)

    def test_rejects_over_cap_template_placeholder_symlink_and_slow_eval(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            # Over 3e18 FLOPs
            pkg_over = _build_package(root / "over", train_flops=3.1e18)
            with patch.object(release, "check_course_files", return_value={}):
                res_over = release._release_audit_command(argparse.Namespace(
                    run_id="rel-over", package=pkg_over, allowlists_env=None,
                    eval_summary=None, eval_rows=None, eval_wall_seconds=None,
                ))
            self.assertEqual(res_over["status"], "failed")
            self.assertIn("3e18", res_over["failed_check"])

            # Template placeholder in data_card
            pkg_tpl = _build_package(root / "tpl", team="<fill team>")
            with patch.object(release, "check_course_files", return_value={}):
                res_tpl = release._release_audit_command(argparse.Namespace(
                    run_id="rel-tpl", package=pkg_tpl, allowlists_env=None,
                    eval_summary=None, eval_rows=None, eval_wall_seconds=None,
                ))
            self.assertEqual(res_tpl["status"], "failed")
            self.assertIn("template", res_tpl["failed_check"])

            # Symlink inside package rejected
            pkg_sym = _build_package(root / "sym")
            (pkg_sym / "experiment.sh").unlink()
            outside = root / "outside.sh"
            outside.write_text("#!/usr/bin/env bash\n", encoding="utf-8")
            (pkg_sym / "experiment.sh").symlink_to(outside)
            with patch.object(release, "check_course_files", return_value={}):
                res_sym = release._release_audit_command(argparse.Namespace(
                    run_id="rel-sym", package=pkg_sym, allowlists_env=None,
                    eval_summary=None, eval_rows=None, eval_wall_seconds=None,
                ))
            self.assertEqual(res_sym["status"], "failed")
            self.assertIn("symlink", res_sym["failed_check"])

            # Eval wall time >= 7200s rejected
            pkg_eval = _build_package(root / "eval")
            rows_p = root / "rows.jsonl"
            rows_p.write_text(
                "".join(
                    json.dumps({
                        "family": fam, "subset": sub, "id": f"{sub}_1", "correct": True,
                        "output": "#### 1" if fam == "math" else "def f():\n    return 1\n",
                        "extracted": "1", "tokens": 10, "flops": 1e9, "over_allowance": False,
                    }) + "\n"
                    for fam, sub in (("math", "arithmetic"), ("math", "gsm8k_easy"), ("code", "python_math"), ("code", "mbpp_easy"))
                ),
                encoding="utf-8",
            )
            sum_p = root / "sum.json"
            sum_p.write_text(json.dumps({
                "model": "rl:w6b_rl:10", "suite": "full", "config": decision.OFFICIAL_CONFIG,
                "summary": {
                    "num_problems": 4,
                    "subsets": {k: {"n": 1, "accuracy": 1.0} for k in decision.SUBSETS},
                    "families": {"math": 1.0, "code": 1.0},
                    "final_score": 1.0,
                    "inference_tokens_per_problem": {"mean": 10.0, "max": 10, "allowance": decision.ALLOWANCE, "over_allowance": 0},
                    "inference_flops_per_problem": 1e9,
                },
            }), encoding="utf-8")
            with patch.object(release, "check_course_files", return_value={}):
                res_slow = release._release_audit_command(argparse.Namespace(
                    run_id="rel-slow", package=pkg_eval, allowlists_env=None,
                    eval_summary=sum_p, eval_rows=rows_p, eval_wall_seconds=7201.0,
                ))
            self.assertEqual(res_slow["status"], "failed")
            self.assertIn("7200s", res_slow["failed_check"])

            # Mismatched model/meta step filenames rejected
            pkg_step = _build_package(root / "step_mismatch")
            (pkg_step / "policy" / "model_000010.pt").rename(pkg_step / "policy" / "model_000001.pt")
            with patch.object(release, "check_course_files", return_value={}):
                res_step = release._release_audit_command(argparse.Namespace(
                    run_id="rel-step", package=pkg_step, allowlists_env=None,
                    eval_summary=None, eval_rows=None, eval_wall_seconds=None,
                ))
            self.assertEqual(res_step["status"], "failed")
            self.assertIn("mismatched", res_step["failed_check"])

            # Empty allowlists env rejected; half-specified eval args rejected
            empty_env = root / "empty.env"
            empty_env.write_text("# comment only\n", encoding="utf-8")
            with patch.object(release, "check_course_files", return_value={}):
                res_empty = release._release_audit_command(argparse.Namespace(
                    run_id="rel-empty", package=pkg_eval, allowlists_env=empty_env,
                    eval_summary=None, eval_rows=None, eval_wall_seconds=None,
                ))
            self.assertEqual(res_empty["status"], "failed")
            self.assertIn("no SHA-256 pins", res_empty["failed_check"])
            with patch.object(release, "check_course_files", return_value={}), self.assertRaises(ValueError):
                release._release_audit_command(argparse.Namespace(
                    run_id="rel-half", package=pkg_eval, allowlists_env=None,
                    eval_summary=sum_p, eval_rows=None, eval_wall_seconds=None,
                ))
            with patch.object(release, "check_course_files", return_value={}), self.assertRaises(ValueError):
                release._release_audit_command(argparse.Namespace(
                    run_id="rel-wall", package=pkg_eval, allowlists_env=None,
                    eval_summary=None, eval_rows=None, eval_wall_seconds=100.0,
                ))

    def test_assert_semantic_ignores_observation_flags(self) -> None:
        meta_a = {
            "model_config": {"n_layer": 16},
            "user_config": {"depth": 16, "run": "a", "telemetry": "t.jsonl"},
            "compute_ledger": {"stages": [{"stage": "base_train", "uid": "1" * 32, "run": "a", "flops": 10.0}]},
        }
        meta_b = {
            "model_config": {"n_layer": 16},
            "user_config": {"depth": 16, "run": "b"},
            "compute_ledger": {"stages": [{"stage": "base_train", "uid": "2" * 32, "run": "b", "flops": 10.0}]},
        }
        release._assert_semantic(meta_a, meta_b)
        meta_c = {**meta_b, "user_config": {"depth": 12, "run": "b"}}
        with self.assertRaises(ValueError):
            release._assert_semantic(meta_a, meta_c)


if __name__ == "__main__":
    unittest.main()
