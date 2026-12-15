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
from unittest.mock import patch

from scripts.data_audit import reviewed_pretrain, reviewed_sft_clean
from scripts.diagnostics import decision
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


class CanonicalFreezeTests(unittest.TestCase):
    def setUp(self) -> None:
        tmp = tempfile.TemporaryDirectory(prefix="canonical_freeze_test_")
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.root = self.base / "package"
        self.policy = self.root / "policy"
        self.tokenizer = self.policy / "tokenizer"
        self.tokenizer.mkdir(parents=True)

        self.ident = "base:w6b_final_s42:4"
        self.rev = "a" * 40
        self.release_rev = "b" * 40
        self.dev_panel = "d" * 64
        self.full_panel = "e" * 64

        file_content = "c" * 64
        spec = {"data_flops": 15}
        source_fp = hashlib.sha256(
            json.dumps({"spec": spec, "version": 2, "outputs": [("train_000.parquet", file_content)]}, sort_keys=True).encode()
        ).hexdigest()
        source = {
            "name": "fineweb",
            "kind": "pretrain",
            "spec": spec,
            "pipeline_version": 2,
            "fingerprint": source_fp,
            "data_flops": 15.0,
            "counts": {"train": 17, "contaminated": 0},
            "outputs": [{"file": "train_000.parquet", "content_sha256": file_content}],
        }
        self.metadata = {
            "step": 4,
            "model_config": {"sequence_len": 8, "n_embd": 4},
            "user_config": {"matrix_lr": 0.02},
            "compute_ledger": {
                "stages": [
                    {
                        "stage": "base_train",
                        "uid": "1" * 32,
                        "finished_at": "2026-12-13T00:00:00+00:00",
                        "run": "canonical",
                        "model_tag": "w6b_final_s42",
                        "step": 4,
                        "tokens": 64,
                        "flops": 1000.0,
                        "mixture": {"fineweb": 1.0},
                        "init_from": None,
                        "data": {"pretrain": {"fineweb": source_fp}},
                    }
                ],
                "train_flops": 1000.0,
            },
        }
        self.model_path = self.policy / "model_000004.pt"
        self.meta_path = self.policy / "meta_000004.json"
        self.model_path.write_bytes(b"synthetic-weights")
        self.meta_path.write_text(json.dumps(self.metadata), encoding="utf-8")
        (self.root / "submission.json").write_text(
            json.dumps({"models": {"policy": "policy"}, "data_card": "data_card.json", "data_manifest": "data_manifest.json", "runner": "experiment.sh"}),
            encoding="utf-8",
        )
        (self.root / "data_manifest.json").write_text(json.dumps({"sources": [source], "problems": []}), encoding="utf-8")
        (self.root / "data_card.json").write_text(
            json.dumps(
                {
                    "team": "CS-433 Option A",
                    "notes": "Canonical fixture.",
                    "data_flops": 15.0,
                    "sources": [
                        {
                            "name": "fineweb",
                            "kind": "pretrain",
                            "spec": spec,
                            "train_docs": 17,
                            "contaminated_removed": 0,
                            "data_flops": 15.0,
                            "how_used": "Pretraining fixture.",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        (self.root / "experiment.sh").write_text("#!/bin/bash\nexit 0\n", encoding="utf-8")

        seal_inputs = {f"data/val/{k}": v for k, v in r.RELEASED_SHA256.items()}
        self.seal = {"repository_inputs": {"files": seal_inputs}, "sources": {"pretrain": {"fineweb": source_fp}}}
        for name, seal_key in r.TOKENIZER.items():
            p = self.tokenizer / name
            p.write_bytes(name.encode())
            self.seal[seal_key] = r.sha256(p)
        self.seal_path = self.base / "seal.json"
        self.seal_path.write_text(json.dumps(self.seal), encoding="utf-8")

        self.official_sources = {"nanochat/gpt.py": "7" * 64, "scripts/evaluate.py": "8" * 64}
        self.files = {
            "checkpoint": self.model_path,
            "metadata": self.meta_path,
            "tokenizer": self.tokenizer / "tokenizer.pkl",
            "token_bytes": self.tokenizer / "token_bytes.pt",
        }
        self.snapshot = decision._snapshot(self.files)
        self.protocol = r._scorer_protocol(self.snapshot, self.official_sources)

        self.dev_launch = {
            "schema_version": 1,
            "tool": "official-eval",
            "status": "ok",
            "panel": "development",
            "panel_sha256": self.dev_panel,
            "source_revision": self.rev,
            "checkpoint_id": self.ident,
            "metadata_sha256": self.snapshot["metadata"]["sha256"],
            "course_revision": decision.COURSE_REVISION,
            "protected_course_sha256": decision.course_file_digests(decision.EVALUATOR_COURSE_PATHS),
            "isolation": {
                "scope": "operator_attested_external_isolation",
                "network_disabled": True,
                "isolated_from_host_and_secrets": True,
                "verified_by_tool": False,
            },
            "freeze_sha256": None,
            "reproduction_authorization_sha256": None,
            "summary_sha256": "3" * 64,
            "rows_sha256": "4" * 64,
            "stdout_sha256": "5" * 64,
            "before": self.snapshot,
            "after": self.snapshot,
            "fixed_source_sha256": self.official_sources,
            "editable_model_sha256": self.official_sources["nanochat/gpt.py"],
        }
        self.dev_launch_path = self.base / "dev_launch.json"
        self.dev_launch_path.write_text(json.dumps(self.dev_launch), encoding="utf-8")

        self.freeze_doc = {
            "schema_version": 1,
            "tool": "canonical-freeze",
            "status": "ok",
            "decision": "freeze",
            "eligible": True,
            "source_revision": self.rev,
            "panel_sha256": self.dev_panel,
            "selected_checkpoint": self.ident,
            "checkpoint_metadata_sha256": self.snapshot["metadata"]["sha256"],
            "lineage_flops": 1000.0,
            "source_and_tokenizer": self.protocol,
            "development_launch": {
                "receipt": self.dev_launch_path.name,
                "receipt_sha256": r.sha256(self.dev_launch_path),
            },
        }
        self.freeze_path = self.base / "canonical_freeze.json"
        self.manifest_path = self.base / "release_manifest.json"
        self.config = {
            "schema_version": 1,
            "source_revision": self.rev,
            "release_revision": self.release_rev,
            "checkpoint_id": self.ident,
            "panel_sha256": self.full_panel,
            "parity_rule": "exact_item_outcomes",
            "files": {
                p.relative_to(self.root).as_posix(): r.sha256(p)
                for p in self.root.rglob("*")
                if p != self.model_path and p.is_file()
            },
        }
        self._pin_freeze()

        for patcher in (
            patch.object(r, "focused_lock_sha256", return_value=r.sha256(self.seal_path)),
            patch.object(
                r,
                "build_partitions",
                return_value=(
                    {"panels": {"full": {"panel_sha256": self.full_panel}, "development": {"panel_sha256": self.dev_panel}}},
                    {},
                ),
            ),
            patch.object(r, "_verify_release_source"),
            patch.object(r, "_verify_tagged_runner"),
            patch.object(r, "_verify_release_checkout"),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def _pin_freeze(self) -> str:
        self.freeze_path.write_text(json.dumps(self.freeze_doc), encoding="utf-8")
        digest = r.sha256(self.freeze_path)
        self.config["freeze"] = {"receipt": self.freeze_path.name, "receipt_sha256": digest}
        self.manifest_path.write_text(json.dumps(self.config), encoding="utf-8")
        return digest

    def _call_authorize_full(self, *, snapshot=None, official_sources=None, identity=None, revision=None) -> None:
        freeze_sha = self._pin_freeze()
        args = SimpleNamespace(
            freeze=self.freeze_path,
            freeze_sha256=freeze_sha,
            submission=None,
            compliance_failure=None,
            compliance_failure_sha256=None,
        )
        r._authorize_full(
            args,
            revision or self.rev,
            snapshot or self.snapshot,
            official_sources or self.official_sources,
            {"development": {"panel_sha256": self.dev_panel}, "full": {"panel_sha256": self.full_panel}},
            identity or self.ident,
        )

    def _call_release_audit(self) -> dict:
        self._pin_freeze()
        return r._release(
            SimpleNamespace(
                package=self.root,
                manifest=self.manifest_path,
                seal=self.seal_path,
                released=self.base / "unused",
                run_id="canonical-test",
            )
        )

    def test_valid_canonical_freeze_accepted_by_authorize_full_and_release_audit(self) -> None:
        # 1. official-eval --panel full authorization succeeds
        self._call_authorize_full()

        # 2. release-audit accepts canonical-freeze and binds lineage_flops + freeze_sha256
        report = self._call_release_audit()
        self.assertEqual(report["tool"], "release-audit")
        self.assertEqual(report["checkpoint_id"], self.ident)
        self.assertEqual(report["lineage_flops"], 1000.0)
        self.assertEqual(report["freeze_sha256"], self.config["freeze"]["receipt_sha256"])

    def test_canonical_freeze_rejects_adversarial_tampering(self) -> None:
        # 1. Wrong source_revision in release-audit
        orig = self.freeze_doc["source_revision"]
        self.freeze_doc["source_revision"] = "f" * 40
        with self.assertRaisesRegex(ValueError, "invalid canonical freeze"):
            self._call_release_audit()
        self.freeze_doc["source_revision"] = orig

        # 2. Wrong development panel_sha256
        self.freeze_doc["panel_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "invalid canonical freeze"):
            self._call_authorize_full()
        self.freeze_doc["panel_sha256"] = self.dev_panel

        # 3. Wrong selected_checkpoint
        self.freeze_doc["selected_checkpoint"] = "base:other:4"
        with self.assertRaisesRegex(ValueError, "invalid canonical freeze"):
            self._call_authorize_full()
        self.freeze_doc["selected_checkpoint"] = self.ident

        # 4. Wrong checkpoint_metadata_sha256
        self.freeze_doc["checkpoint_metadata_sha256"] = "9" * 64
        with self.assertRaisesRegex(ValueError, "invalid canonical freeze"):
            self._call_authorize_full()
        self.freeze_doc["checkpoint_metadata_sha256"] = self.snapshot["metadata"]["sha256"]

        # 5. Wrong source_and_tokenizer (tokenizer mismatch against live target OR against dev launch receipt)
        self.freeze_doc["source_and_tokenizer"] = self.protocol | {"tokenizer_sha256": "0" * 64}
        with self.assertRaisesRegex(ValueError, "does not match frozen checkpoint or protocol"):
            self._call_authorize_full()
        self.freeze_doc["source_and_tokenizer"] = self.protocol

        bad_snapshot = json.loads(json.dumps(self.snapshot))
        bad_snapshot["tokenizer"]["sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "scorer or tokenizer differs"):
            self._call_authorize_full(snapshot=bad_snapshot)

        # 6. eligible != True
        self.freeze_doc["eligible"] = False
        with self.assertRaisesRegex(ValueError, "invalid canonical freeze"):
            self._call_authorize_full()
        self.freeze_doc["eligible"] = True

        # 7. decision != "freeze"
        self.freeze_doc["decision"] = "defer"
        with self.assertRaisesRegex(ValueError, "invalid canonical freeze"):
            self._call_authorize_full()
        self.freeze_doc["decision"] = "freeze"

        # 8. development_launch receipt tampered (wrong panel, course_revision, isolation, reproduction_auth, or missing digest)
        orig_dev_slot = self.freeze_doc["development_launch"]
        for tag, mutation in (
            ("panel", {"panel": "full"}),
            ("course_rev", {"course_revision": "0" * 40}),
            ("isolation", {"isolation": dict(self.dev_launch["isolation"], network_disabled=False)}),
            ("repro", {"reproduction_authorization_sha256": "a" * 64}),
            ("summary_sha", {"summary_sha256": "not-a-digest"}),
        ):
            bad_launch = dict(self.dev_launch, **mutation)
            bad_launch_path = self.base / f"bad_dev_launch_{tag}.json"
            bad_launch_path.write_text(json.dumps(bad_launch), encoding="utf-8")
            self.freeze_doc["development_launch"] = {
                "receipt": bad_launch_path.name,
                "receipt_sha256": r.sha256(bad_launch_path),
            }
            with self.assertRaisesRegex(ValueError, "development official-eval launch receipt"):
                self._call_authorize_full()
        self.freeze_doc["development_launch"] = orig_dev_slot

        # 9. lineage_flops mismatch with package ledger rejected by release-audit
        self.freeze_doc["lineage_flops"] = 2000.0
        with self.assertRaisesRegex(ValueError, "package ledger differs"):
            self._call_release_audit()
        self.freeze_doc["lineage_flops"] = 1000.0

        # 10. Clean restoration passes again
        self._call_authorize_full()


if __name__ == "__main__":
    unittest.main()
