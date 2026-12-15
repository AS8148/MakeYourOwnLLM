"""Unit tests for Stage C repo artifacts, .json.gz allowlist/cache loaders, and canonical-freeze verification."""

from __future__ import annotations

import gzip
import hashlib
import json
import subprocess
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path
from types import SimpleNamespace

from scripts.data_audit import reviewed_pretrain, reviewed_sft_clean
from scripts.diagnostics import release as r
from scripts.plan_budget import cost as plan_cost

REPO_ROOT = Path(__file__).resolve().parents[1]
ALLOWLISTS_DIR = REPO_ROOT / "configs" / "allowlists"
ALLOWLISTS_ENV = ALLOWLISTS_DIR / "allowlists.env"
PT_CONFIG = REPO_ROOT / "configs" / "data" / "final_pt_stageC.json"
SFT_CONFIG = REPO_ROOT / "configs" / "data" / "final_sft_stageC.json"
DATA_CARD = REPO_ROOT / "configs" / "data" / "data_card_stageC.json"
STAGE_C_PLAN = REPO_ROOT / "configs" / "plans" / "final_w6b_stageC.json"

EXPECTED_CDATA_FLOPS = 15_234_422_109_509_222_400


class StageCGzipLoaderTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="stagec_gz_test_")
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_load_pt_allowlist_supports_json_gz_and_json_with_sha256_pin(self) -> None:
        keys = ["a" * 40, "b" * 40, "0123456789abcdef" * 2 + "01234567"]
        payload = json.dumps({"schema_version": 1, "doc_count": len(keys), "doc_keys": keys}).encode("utf-8")

        gz_path = self.root / "pt_allow.json.gz"
        gz_bytes = gzip.compress(payload, mtime=0)
        gz_path.write_bytes(gz_bytes)
        gz_sha = hashlib.sha256(gz_bytes).hexdigest()

        loaded_gz = reviewed_pretrain._load_pt_allowlist(str(gz_path), gz_sha)
        self.assertEqual(loaded_gz, frozenset(keys))

        with self.assertRaisesRegex(ValueError, "PT allowlist SHA-256 mismatch"):
            reviewed_pretrain._load_pt_allowlist(str(gz_path), "0" * 64)

        raw_path = self.root / "pt_allow.json"
        raw_path.write_bytes(payload)
        raw_sha = hashlib.sha256(payload).hexdigest()
        loaded_raw = reviewed_pretrain._load_pt_allowlist(str(raw_path), raw_sha)
        self.assertEqual(loaded_raw, frozenset(keys))

    def test_load_exec_cache_supports_json_gz_and_json(self) -> None:
        data = {"a" * 40: "42", "b" * 40: "3.5", "c" * 40: "nan"}
        payload = json.dumps(data).encode("utf-8")

        gz_path = self.root / "exec_cache.json.gz"
        gz_path.write_bytes(gzip.compress(payload, mtime=0))
        loaded_gz = reviewed_sft_clean._load_exec_cache(str(gz_path))
        self.assertEqual(loaded_gz, {"a" * 40: Fraction(42), "b" * 40: Fraction(7, 2)})

        raw_path = self.root / "exec_cache.json"
        raw_path.write_bytes(payload)
        loaded_raw = reviewed_sft_clean._load_exec_cache(str(raw_path))
        self.assertEqual(loaded_raw, {"a" * 40: Fraction(42), "b" * 40: Fraction(7, 2)})


class StageCArtifactIntegrityTests(unittest.TestCase):
    def test_stageC_data_configs_zero_host_paths_and_exact_cdata(self) -> None:
        pt_text = PT_CONFIG.read_text(encoding="utf-8")
        sft_text = SFT_CONFIG.read_text(encoding="utf-8")
        for label, txt in (("final_pt_stageC.json", pt_text), ("final_sft_stageC.json", sft_text)):
            for forbidden in ("/mnt/", "/home/", "/tmp/"):
                self.assertNotIn(forbidden, txt, f"{label} contains forbidden host path {forbidden}")

        pt_cfg = json.loads(pt_text)
        sft_cfg = json.loads(sft_text)
        self.assertEqual(
            set(pt_cfg["pretrain"]),
            {"fineweb_pt15", "final_finemath_complement", "final_finemath_checked", "final_codeparrot_clean"},
        )
        # fineweb_pt15 must match RCP verbatim (no data_flops key)
        self.assertEqual(pt_cfg["pretrain"]["fineweb_pt15"], {"registry": "fineweb", "num_shards": 15})
        self.assertIn("enable_thinking=True", pt_cfg["pretrain"]["final_finemath_checked"]["notes"])
        self.assertIn(
            "configs/allowlists/finemath_complement_allowlist.json.gz",
            pt_cfg["pretrain"]["final_finemath_complement"]["notes"],
        )

        expected_sft_sources = {
            "final_gsm8k",
            "final_mbpp",
            "final_tinygsm_qwen_full",
            "final_smoltalk_py_qwen_1def_mbpp",
            "final_magicoder_py_qwen_purebare",
        }
        self.assertEqual(set(sft_cfg["sft"]), expected_sft_sources)
        for obsolete in (
            "final_gsm8k_1_2call_clean",
            "final_gsm8k_1call_clean",
            "final_smoltalk_py_b2c_bare",
            "final_smoltalk_py_qwen_1def",
        ):
            self.assertNotIn(obsolete, sft_cfg["sft"])
        self.assertEqual(sft_cfg["sft"]["final_smoltalk_py_qwen_1def_mbpp"]["data_flops"], 138_640_796_193_089_125)
        self.assertIn(
            "configs/allowlists/tinygsm_qwen_full_allowlist.json.gz",
            sft_cfg["sft"]["final_tinygsm_qwen_full"]["notes"],
        )

        total_cdata = sum(int(spec.get("data_flops", 0)) for spec in pt_cfg["pretrain"].values()) + sum(
            int(spec.get("data_flops", 0)) for spec in sft_cfg["sft"].values()
        )
        self.assertEqual(total_cdata, EXPECTED_CDATA_FLOPS)

    def test_stageC_data_card_has_all_12_lineage_sources_and_no_placeholders(self) -> None:
        raw_text = DATA_CARD.read_text(encoding="utf-8")
        self.assertNotIn("<", raw_text)
        self.assertNotIn(">", raw_text)
        for forbidden in ("/mnt/", "/home/", "/tmp/"):
            self.assertNotIn(forbidden, raw_text)

        card = json.loads(raw_text)
        self.assertTrue(isinstance(card.get("team"), str) and card["team"].strip())
        self.assertTrue(isinstance(card.get("notes"), str) and card["notes"].strip())
        sources = card["sources"]
        self.assertEqual(len(sources), 12)
        expected_keys = {
            ("pretrain", "fineweb_pt15"),
            ("pretrain", "final_finemath_complement"),
            ("pretrain", "final_finemath_checked"),
            ("pretrain", "final_codeparrot_clean"),
            ("sft", "final_gsm8k"),
            ("sft", "final_mbpp"),
            ("sft", "final_tinygsm_qwen_full"),
            ("sft", "final_smoltalk_py_qwen_1def_mbpp"),
            ("sft", "final_magicoder_py_qwen_purebare"),
            ("rl", "gsm8k"),
            ("rl", "mbpp"),
            ("rl", "tinygsm"),
        }
        actual_keys = {(s["kind"], s["name"]) for s in sources}
        self.assertEqual(actual_keys, expected_keys)
        for s in sources:
            self.assertTrue(isinstance(s.get("how_used"), str) and len(s["how_used"].strip()) >= 20)

    def test_allowlists_env_pins_match_on_disk_gz_files_and_load_cleanly(self) -> None:
        env_text = ALLOWLISTS_ENV.read_text(encoding="utf-8")
        for forbidden in ("/mnt/", "/home/", "/tmp/"):
            self.assertNotIn(forbidden, env_text)

        cmd = (
            "source configs/allowlists/allowlists.env && "
            "python3 -c 'import json, os; print(json.dumps({k: v for k, v in os.environ.items() if k.startswith(\"CS433_\")}))'"
        )
        res = subprocess.run(["bash", "-c", cmd], cwd=str(REPO_ROOT), capture_output=True, text=True, check=True)
        exported = json.loads(res.stdout)

        self.assertEqual(
            exported["CS433_FINEMATH_COMPLEMENT_ALLOWLIST_PATH"],
            exported["CS433_FINEMATH_COMPLEMENT_ALLOWLIST"],
        )

        pairs = [
            ("CS433_FINEMATH_CHECKED_ALLOWLIST", "CS433_FINEMATH_CHECKED_ALLOWLIST_SHA256"),
            ("CS433_FINEMATH_COMPLEMENT_ALLOWLIST_PATH", "CS433_FINEMATH_COMPLEMENT_ALLOWLIST_SHA256"),
            ("CS433_TINYGSM_ALLOWLIST", "CS433_TINYGSM_ALLOWLIST_SHA256"),
            ("CS433_SMOLTALK_PY_ALLOWLIST", "CS433_SMOLTALK_PY_ALLOWLIST_SHA256"),
            ("CS433_MAGICODER_PY_ALLOWLIST", "CS433_MAGICODER_PY_ALLOWLIST_SHA256"),
            ("CS433_TINYGSM_EXEC_CACHE", "CS433_TINYGSM_EXEC_CACHE_SHA256"),
        ]
        for path_var, sha_var in pairs:
            rel_path = exported[path_var]
            self.assertTrue(rel_path.startswith("configs/allowlists/"), f"{path_var}={rel_path!r} not repo-relative")
            self.assertTrue(rel_path.endswith(".json.gz"), f"{path_var}={rel_path!r} not .json.gz")
            full_path = REPO_ROOT / rel_path
            self.assertTrue(full_path.is_file(), f"Missing {full_path}")
            self.assertLess(full_path.stat().st_size, 50 * 1024 * 1024)
            actual_sha = hashlib.sha256(full_path.read_bytes()).hexdigest()
            self.assertEqual(actual_sha, exported[sha_var], f"SHA-256 mismatch for {path_var}")

        # Verify actual loaders parse the real .json.gz files
        pt_checked = reviewed_pretrain._load_pt_allowlist(
            str(REPO_ROOT / exported["CS433_FINEMATH_CHECKED_ALLOWLIST"]),
            exported["CS433_FINEMATH_CHECKED_ALLOWLIST_SHA256"],
        )
        self.assertEqual(len(pt_checked), 139_283)
        sft_magic = reviewed_sft_clean._load_pinned_allowlist(
            str(REPO_ROOT / exported["CS433_MAGICODER_PY_ALLOWLIST"]),
            exported["CS433_MAGICODER_PY_ALLOWLIST_SHA256"],
        )
        self.assertEqual(len(sft_magic), 6_630)
        exec_cache = reviewed_sft_clean._load_exec_cache(str(REPO_ROOT / exported["CS433_TINYGSM_EXEC_CACHE"]))
        self.assertEqual(len(exec_cache), 22_691)

    def test_stageC_w6b_plan_within_budget_and_exact_geometry(self) -> None:
        plan = json.loads(STAGE_C_PLAN.read_text(encoding="utf-8"))
        policy = plan["models"]["policy"]
        self.assertEqual(policy["depth"], 16)
        self.assertEqual(policy["aspect_ratio"], 48)
        self.assertEqual(policy["head_dim"], 128)
        self.assertEqual(policy["max_seq_len"], 1024)
        self.assertEqual(policy["window_pattern"], "L")
        self.assertEqual(policy["mlp_type"], "swiglu")
        self.assertEqual(policy["attn_res_blocks"], 8)

        self.assertEqual([st["stage"] for st in plan["train"]], ["pretraining", "sft", "rl"])
        self.assertEqual(plan["train"][0]["steps"], 5100)
        self.assertEqual(plan["train"][1]["steps"], 1280)
        self.assertEqual(plan["train"][2]["math_tokens"], 3_000_000)
        self.assertEqual(plan["train"][2]["code_tokens"], 3_000_000)

        report = plan_cost(plan)
        self.assertTrue(report["within"])
        ratio = report["total"] / report["budget"]
        self.assertGreater(ratio, 0.93)
        self.assertLess(ratio, 0.945)
        self.assertEqual(sum(row[3] for row in report["data_rows"]), EXPECTED_CDATA_FLOPS)

    def test_built_sources_accepts_all_12_stageC_sources_with_datapipe_float64_rounding(self) -> None:
        from nanochat.datapipe import PIPELINE_VERSION
        from nanochat.rl import PROBLEM_SOURCES

        pt_cfg = json.loads(PT_CONFIG.read_text(encoding="utf-8"))
        sft_cfg = json.loads(SFT_CONFIG.read_text(encoding="utf-8"))
        base_card = json.loads(DATA_CARD.read_text(encoding="utf-8"))
        how_used_by_name = {s["name"]: s["how_used"] for s in base_card["sources"]}

        # Confirm the exact >2^53 float64 rounding case is genuinely exercised
        for big_name in ("final_smoltalk_py_qwen_1def_mbpp", "final_magicoder_py_qwen_purebare"):
            exact_int = sft_cfg["sft"][big_name]["data_flops"]
            self.assertNotEqual(float(exact_int), exact_int)

        all_specs: list[tuple[str, str, dict]] = []
        for name, spec in pt_cfg["pretrain"].items():
            all_specs.append(("pretrain", name, spec))
        for name, spec in sft_cfg["sft"].items():
            all_specs.append(("sft", name, spec))
        for name, spec in PROBLEM_SOURCES.items():
            all_specs.append(("rl", name, spec))
        self.assertEqual(len(all_specs), 12)

        manifests = []
        required = {}
        declared: dict[str, dict[str, str]] = {"pretrain": {}, "sft": {}, "rl": {}}
        for idx, (kind, name, spec) in enumerate(all_specs):
            out_file = "train/part_00000.parquet" if kind == "pretrain" else "train.jsonl"
            content_sha = hashlib.sha256(f"{kind}:{name}:{idx}".encode()).hexdigest()
            fp = hashlib.sha256(
                json.dumps(
                    {"spec": spec, "version": PIPELINE_VERSION, "outputs": [(out_file, content_sha)]},
                    sort_keys=True,
                ).encode()
            ).hexdigest()
            # Match nanochat/datapipe.py:392 verbatim: float(spec.get("data_flops", 0.0))
            m = {
                "name": name,
                "kind": kind,
                "pipeline_version": PIPELINE_VERSION,
                "spec": spec,
                "counts": {"train": 100 + idx, "contaminated": 0},
                "data_flops": float(spec.get("data_flops", 0.0)),
                "outputs": [{"file": out_file, "content_sha256": content_sha}],
                "fingerprint": fp,
            }
            manifests.append(m)
            required[(kind, name)] = fp
            declared[kind][name] = fp

        card = {
            "team": base_card["team"],
            "notes": base_card["notes"],
            "data_flops": sum(m["data_flops"] for m in manifests),
            "sources": [
                {
                    "name": m["name"],
                    "kind": m["kind"],
                    "spec": m["spec"],
                    "train_docs": m["counts"]["train"],
                    "contaminated_removed": m["counts"]["contaminated"],
                    "data_flops": m["data_flops"],
                    "how_used": how_used_by_name[m["name"]],
                }
                for m in manifests
            ],
        }
        total = r._built_sources({"sources": manifests, "problems": []}, card, required, {}, declared)
        self.assertEqual(total, sum(float(spec.get("data_flops", 0.0)) for _, _, spec in all_specs))
        self.assertAlmostEqual(total, float(EXPECTED_CDATA_FLOPS), delta=1.0)


class StageCReleaseAuditTests(unittest.TestCase):
    """End-to-end Stage-C-native release-audit verification (layout, ledger, C_data, allowlists, tampering)."""

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="stagec_release_audit_")
        self.base = Path(self._tmp.name)
        self.pkg = self.base / "submission"
        self.pkg.mkdir()
        (self.pkg / "policy" / "tokenizer").mkdir(parents=True)
        (self.pkg / "policy" / "model_000004.pt").write_bytes(b"weights")
        (self.pkg / "policy" / "tokenizer" / "tokenizer.pkl").write_bytes(b"tok")
        (self.pkg / "policy" / "tokenizer" / "token_bytes.pt").write_bytes(b"bytes")
        (self.pkg / "experiment.sh").write_text("#!/usr/bin/env bash\necho ok\n", encoding="utf-8")
        (self.pkg / "submission.json").write_text(
            json.dumps({
                "models": {"policy": "policy"},
                "data_card": "data_card.json",
                "data_manifest": "data_manifest.json",
                "runner": "experiment.sh",
            }),
            encoding="utf-8",
        )

        cdata = EXPECTED_CDATA_FLOPS
        spec = {"registry": "finemath", "num_shards": 64, "data_flops": cdata}
        out_sha = "1" * 64
        fp = hashlib.sha256(
            json.dumps({"spec": spec, "version": 1, "outputs": [["shard_00000.parquet", out_sha]]}, sort_keys=True).encode()
        ).hexdigest()
        self.meta = {
            "step": 4,
            "model_config": {"n_layer": 16, "n_embd": 768},
            "compute_ledger": {
                "train_flops": 1_000_000.0,
                "stages": [
                    {
                        "stage": "base_train",
                        "model_tag": "w6b_stageC",
                        "step": 4,
                        "uid": "a" * 32,
                        "init_from": None,
                        "tokens": 4096,
                        "mixture": "final_finemath_checked:1.0",
                        "flops": 1_000_000.0,
                        "data": {"pretrain": {"final_finemath_checked": fp}},
                    }
                ],
            },
        }
        self.data_manifest = {
            "problems": [],
            "sources": [
                {
                    "kind": "pretrain",
                    "name": "final_finemath_checked",
                    "pipeline_version": 1,
                    "spec": spec,
                    "outputs": [{"file": "shard_00000.parquet", "content_sha256": out_sha}],
                    "counts": {"train": 1000, "contaminated": 0},
                    "data_flops": float(cdata),
                    "fingerprint": fp,
                }
            ],
        }
        self.data_card = {
            "team": "cs433-team",
            "notes": "Stage C W6-B release",
            "data_flops": cdata,
            "sources": [
                {
                    "kind": "pretrain",
                    "name": "final_finemath_checked",
                    "how_used": "PT Lane 3",
                    "spec": spec,
                    "train_docs": 1000,
                    "contaminated_removed": 0,
                    "data_flops": cdata,
                }
            ],
        }
        self._write_package_json()

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def _write_package_json(self) -> None:
        (self.pkg / "policy" / "meta_000004.json").write_text(json.dumps(self.meta), encoding="utf-8")
        (self.pkg / "data_manifest.json").write_text(json.dumps(self.data_manifest), encoding="utf-8")
        (self.pkg / "data_card.json").write_text(json.dumps(self.data_card), encoding="utf-8")

    def _audit(self, *, allowlists_env: Path | None = None) -> dict:
        args = SimpleNamespace(
            run_id="stagec-audit-test",
            package=self.pkg,
            allowlists_env=allowlists_env,
            eval_summary=None,
            eval_rows=None,
            eval_wall_seconds=None,
        )
        return r._release_audit_command(args)

    def test_valid_stageC_package_and_allowlists_env_pass(self) -> None:
        report = self._audit(allowlists_env=ALLOWLISTS_ENV)
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["checkpoint_id"], "base:w6b_stageC:4")
        self.assertEqual(report["lineage_flops"], 1_000_000.0)
        self.assertEqual(len(report["allowlists_verified"]), 6)

    def test_release_audit_rejects_budget_exceeded_template_card_and_tampered_layout(self) -> None:
        self.meta["compute_ledger"]["stages"][0]["flops"] = 3.1e18
        self.meta["compute_ledger"]["train_flops"] = 3.1e18
        self._write_package_json()
        bad_budget = self._audit()
        self.assertEqual(bad_budget["status"], "failed")
        self.assertIn("3e18", bad_budget["failed_check"])
        self.meta["compute_ledger"]["stages"][0]["flops"] = 1_000_000.0
        self.meta["compute_ledger"]["train_flops"] = 1_000_000.0

        self.data_card["team"] = "<TEAM>"
        self._write_package_json()
        bad_card = self._audit()
        self.assertEqual(bad_card["status"], "failed")
        self.assertIn("template", bad_card["failed_check"])
        self.data_card["team"] = "cs433-team"
        self._write_package_json()

        extra = self.pkg / "extra.txt"
        extra.write_text("oops", encoding="utf-8")
        bad_layout = self._audit()
        self.assertEqual(bad_layout["status"], "failed")
        extra.unlink()

        self.assertEqual(self._audit()["status"], "ok")


if __name__ == "__main__":
    unittest.main()
