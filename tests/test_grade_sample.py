import hashlib
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from scripts import prepare_data
from scripts.data_audit.grade_sample import iter_sample
from scripts.data_audit.sft import CATALOG


class GradeSampleTest(unittest.TestCase):
    def setUp(self):
        cache = TemporaryDirectory()
        self.addCleanup(cache.cleanup)
        self.base = Path(cache.name)
        self.config = {"pretrain": {}, "sft": {}}
        self.lock = {"raw_inputs": {"pretrain": {}, "sft": {}}}
        self.config_path = self.base / "config.json"
        self.lock_path = self.base / "lock.json"

    def _parquet(self, path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=7)
        return hashlib.sha256(path.read_bytes()).hexdigest()

    def _pretrain(self, source, rows, index=0):
        spec = prepare_data.SOURCES[source]
        repo, config, split = (spec[key] for key in ("repo", "config", "split"))
        directory = self.base / "raw" / repo.replace("/", "--") / config / split
        url = f"https://huggingface.co/api/datasets/{repo}/parquet/{config}/{split}/{index}.parquet"
        self.config["pretrain"][f"recipe_{source}"] = {
            "registry": source, "num_shards": index + 1, "filter": "should_not_import_this_module:callback",
        }
        pins = self.lock["raw_inputs"]["pretrain"].setdefault(source, [])
        pins.append({"url": url, "sha256": self._parquet(directory / f"{index:05d}.parquet", rows)})

    def _sft(self, source, rows, split="train", filename="00000.parquet"):
        repo, subset, *_ = CATALOG[source]
        root = self.base / "task_data" / repo.replace("/", "--")
        directory = root if source == "tinygsm" else root / subset / split
        digest = self._parquet(directory / filename, rows)
        self.config["sft"][f"recipe_{source}"] = {"registry": source, "filter": "should_not_import_this_module:callback"}
        pins = self.lock["raw_inputs"]["sft"].setdefault(source, {}).setdefault(split, [])
        pins.append({"file": filename, "sha256": digest})
        if source != "tinygsm":
            (directory / "manifest.json").write_text(json.dumps([pin["file"] for pin in pins]), encoding="utf-8")
        return directory

    def _sample(self, scale, seed=17):
        self.config_path.write_text(json.dumps(self.config), encoding="utf-8")
        self.lock_path.write_text(json.dumps(self.lock), encoding="utf-8")
        return list(iter_sample(self.base, self.lock_path, self.config_path, seed=seed, scale=scale))

    @staticmethod
    def _mbpp(task_id):
        return {"task_id": task_id, "text": f"Write a function to return {task_id}.",
                "code": f"def f():\n    return {task_id}", "test_list": [f"assert f() == {task_id}"]}

    def test_all_raw_layouts_and_eligibility(self):
        self._pretrain("fineweb", [{"text": f"Original web page {i}", "language_score": 0.99,
                                   "token_count": 300, "url": f"https://example.org/{i}"} for i in range(20)])
        self._pretrain("finemath", [{"text": f"An equation for {i}:\n{i} + 3 = {i + 3}"} for i in range(20)])
        self._pretrain("codeparrot", [{"content": f"def answer():\n    return {i}"} for i in range(20)])
        self._sft("tinygsm", [{"question": f"Count {i} items.", "code": f"def simple_math_problem():\n    return {i}"}
                              for i in range(20)])
        self._sft("smoltalk", [{"messages": [{"role": "user", "content": f"Question {i}"},
                                            {"role": "assistant", "content": "An answer."}], "source": "synthetic-fixture"}
                              for i in range(20)])
        meta = [{"query": f"MetaMath problem {i}", "response": f"The answer is: {i}",
                 "original_question": f"Original {i}", "type": "GSM_Rephrased"} for i in range(20)]
        self._sft("metamathqa", [{**meta[0], "type": "MATH_FOBAR"}, *meta])
        magic = [{"problem": f"Return {i}", "solution": f"def f():\n    return {i}", "lang": "python"} for i in range(20)]
        self._sft("magicoder", [{**magic[0], "lang": "rust"}, *magic, {**magic[0], "lang": None}])
        gsm = [{"question": f"What is {i} plus three?", "answer": f"<<{i}+3=99>>99\n#### 99"} for i in range(20)]
        directory = self._sft("gsm8k", gsm)
        (directory / "00099.parquet").write_bytes(b"not a pinned parquet file")
        self._sft("mbpp", [self._mbpp(602), self._mbpp(1000)])
        self._sft("mbpp", [self._mbpp(3)], "prompt")
        self._sft("mbpp", [self._mbpp(512)], "validation")

        rows = self._sample(0.0001)
        self.assertEqual({row["source"] for row in rows}, set(self.lock["raw_inputs"]["pretrain"]) | set(CATALOG))
        for row in rows:
            loc, fields = row["locator"], row["fields"]
            source = row["source"]
            self.assertNotIn("selector_results", row["rule_evidence"])
            self.assertEqual(len(row["id"]), 64)
            self.assertEqual(len(row["sha256"]), 64)
            if source == "metamathqa":
                self.assertEqual(loc["view"], "gsm8k_derived")
                self.assertEqual(loc["type"], "GSM_Rephrased")
                self.assertEqual(fields, {k: v for k, v in meta[loc["row_0_based"] - 1].items() if k != "type"})
                self.assertEqual(row["sampling"]["source_population"], 20)
                self.assertEqual(row["sampling"]["source_raw_population"], 21)
            elif source == "magicoder":
                self.assertEqual(loc["view"], "python")
                self.assertEqual(loc["lang"], "python")
                self.assertEqual(row["sampling"]["source_population"], 20)
                self.assertEqual(row["sampling"]["source_raw_population"], 22)
                self.assertEqual(row["sampling"]["source_missing_tags"], 1)
            elif source == "mbpp":
                self.assertIn(loc["split"], ("train", "prompt", "validation"))
                self.assertIn(loc["task_id"], (602, 3, 512))
                self.assertEqual(fields["test_list"], self._mbpp(loc["task_id"])["test_list"])
                self.assertNotEqual(row["partition"], "census")
            elif source == "gsm8k":
                self.assertEqual(loc["split"], "train")
                self.assertEqual(fields, gsm[loc["row_0_based"]])
                self.assertIn("calculator_arithmetic_disagrees", row["rule_evidence"]["flags"])
            elif source == "tinygsm":
                self.assertEqual(loc["view"], "python_math")
                self.assertIn("def simple_math_problem():", fields["code"])
            elif source == "codeparrot":
                self.assertEqual(loc["view"], "python")
                self.assertEqual(fields["content"], f"def answer():\n    return {loc['row_0_based']}")

    def test_representative_weights_holdout_isolation_and_reproducibility(self):
        # Repeat within each shard and across shards: exact payloads must stay in one cohort.
        raw = [{"text": ("Enable JavaScript; " if i % 5 == 0 else "") + f"Web sample {i}",
                "language_score": 0.8 if i % 3 == 0 else 0.99, "token_count": 300} for i in range(400)]
        self._pretrain("fineweb", raw)
        self._pretrain("fineweb", raw, 1)
        self.config["pretrain"]["one_shard_alias"] = {"registry": "fineweb", "num_shards": 1}
        rows = self._sample(0.01)
        self.assertEqual(rows, self._sample(0.01))
        self.assertNotEqual([row["id"] for row in rows], [row["id"] for row in self._sample(0.01, seed=18)])
        self.assertEqual(len({row["id"] for row in rows}), len(rows))
        self.assertEqual(len({(row["locator"]["path"], row["locator"]["row_0_based"]) for row in rows}), len(rows))
        representative = [row for row in rows if row["partition"] != "targeted"]
        self.assertEqual(len(representative), 130)
        holdout = {row["holdout_family"] for row in rows if row["partition"] == "holdout"}
        self.assertTrue(holdout)
        self.assertFalse(holdout & {row["holdout_family"] for row in rows if row["partition"] != "holdout"})
        targets = [row for row in rows if row["partition"] == "targeted"]
        self.assertEqual(len(targets), 50)
        self.assertEqual({row["stratum"].split("/")[0] for row in targets},
                         {"broad_or_unverified", "suspected_defect", "content_signal"})
        self.assertTrue(all("representative_inclusion_probability" not in row["sampling"] for row in targets))
        units = Counter(row["sampling"]["unit"] for row in representative)
        known_units = {row["sampling"]["unit"]: row["sampling"] for row in representative}
        self.assertEqual(sum(m["unit_population"] for m in known_units.values()), 800)
        for unit, m in known_units.items():
            self.assertEqual(m["source_population"], 800)
            self.assertEqual(m["unit_representative_n"], units[unit])
            self.assertEqual(m["representative_inclusion_probability"], units[unit] / m["unit_population"])
            self.assertLess(m["window_population"], m["unit_population"])
        smaller = self._sample(0.005)
        shared = {row["id"]: row for row in rows}
        common = [row for row in smaller if row["id"] in shared]
        self.assertTrue(common)
        for row in common:
            self.assertEqual((row["locator"], row["sha256"]), (shared[row["id"]]["locator"], shared[row["id"]]["sha256"]))

    def test_cross_registry_math_holdout_groups_augmentations_with_gsm8k(self):
        self._sft("metamathqa", [{"query": f"Variant {i} in family {i % 17}",
                                  "response": f"The answer is: {i}", "type": "GSM_AnsAug",
                                  "original_question": f"Family{' ' * (1 + i % 3)}{i % 17}"} for i in range(220)])
        self._sft("gsm8k", [{"question": f" Family   {i % 17}  ", "answer": f"#### {i}"} for i in range(220)])
        rows = self._sample(0.025)
        by_family = {}
        sampled_sources = {}
        for row in rows:
            fields = row["fields"]
            parent = " ".join(fields.get("original_question", fields.get("question")).split())
            sampled_sources.setdefault(parent, set()).add(row["source"])
            value = row["holdout_family"], row["partition"] == "holdout"
            self.assertEqual(by_family.setdefault(parent, value), value)
        self.assertGreater(len(by_family), 1)
        self.assertTrue(any(sources == {"metamathqa", "gsm8k"} for sources in sampled_sources.values()))
        self.assertEqual({held for _, held in by_family.values()}, {True, False})

    def test_mbpp_full_census_traces_each_allowed_split(self):
        splits = {"train": range(601, 975), "validation": range(511, 601), "prompt": range(1, 11)}
        for split, ids in splits.items():
            self._sft("mbpp", [self._mbpp(i) for i in ids], split)
        rows = self._sample(1)
        self.assertEqual(Counter(row["locator"]["split"] for row in rows), {split: len(ids) for split, ids in splits.items()})
        self.assertEqual({row["partition"] for row in rows}, {"census"})
        self.assertEqual({row["locator"]["task_id"] for row in rows}, {i for ids in splits.values() for i in ids})
        self.assertTrue(all(row["sampling"]["representative_inclusion_probability"] == 1 for row in rows))

    def test_cache_manifest_roster_cannot_silently_drift(self):
        directory = self._sft("gsm8k", [{"question": "An original", "answer": "#### 1"}])
        (directory / "manifest.json").write_text('["00001.parquet"]', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "shard roster differs"):
            self._sample(0.001)

    def test_raw_scope_survives_selector_and_annotation_changes(self):
        self._pretrain("fineweb", [{"text": f"Web sample {i}"} for i in range(20)])
        before = self._sample(0.0001)
        self.lock["repository_inputs"] = {
            "config": "config.json", "files": {"config.json": hashlib.sha256(self.config_path.read_bytes()).hexdigest()},
        }
        source = self.config["pretrain"]["recipe_fineweb"]
        source.update(filter="a_different_unimportable_module:select", notes="New selection notes")
        self.config["comment"] = "New recipe annotation"
        self.assertEqual(self._sample(0.0001), before)

        source["num_shards"] = 2
        with self.assertRaisesRegex(ValueError, "largest configured prefix"):
            self._sample(0.0001)
        source["num_shards"] = 1
        pin = self.lock["raw_inputs"]["pretrain"]["fineweb"][0]
        pin["url"] = "https://huggingface.co/api/datasets/HuggingFaceTB/finemath/parquet/finemath-4plus/train/0.parquet"
        with self.assertRaisesRegex(ValueError, "not a catalog repo/config/split"):
            self._sample(0.0001)

    def test_redirected_shard_verified_and_logical_identity_unchanged(self):
        raw = [{"text": f"Web sample {i}"} for i in range(20)]
        self._pretrain("fineweb", raw)
        original = self._sample(0.0001)
        path = self.base / original[0]["locator"]["path"]
        external = self.base / "shared-store" / "differently-named.parquet"
        external.parent.mkdir()
        path.rename(external)
        path.symlink_to(external)

        linked = self._sample(0.0001)
        self.assertEqual([row["locator"] for row in linked], [row["locator"] for row in original])
        self.assertEqual([row["id"] for row in linked], [row["id"] for row in original])
        self.assertEqual({row["sampling"]["shard_hash_status"] for row in linked}, {"verified_redirect"})
        self._parquet(external, [{"text": "A valid parquet with unpinned contents"}])
        with self.assertRaisesRegex(ValueError, "redirected shard SHA-256 differs"):
            self._sample(0.0001)
        external.unlink()
        with self.assertRaisesRegex(FileNotFoundError, "missing pinned shard"):
            self._sample(0.0001)

    def test_linked_sft_directory_uses_pinned_manifest_and_rows(self):
        rows = [{"problem": f"Return {i}", "solution": f"def f():\\n    return {i}", "lang": "python"}
                for i in range(20)]
        directory = self._sft("magicoder", rows)
        external = self.base / "shared-magicoder"
        directory.rename(external)
        directory.symlink_to(external, target_is_directory=True)
        sampled = self._sample(0.0001)
        self.assertTrue(all(row["sampling"]["shard_hash_status"] == "verified_redirect" for row in sampled))
        for row in sampled:
            self.assertEqual(row["fields"]["problem"], rows[row["locator"]["row_0_based"]]["problem"])


if __name__ == "__main__":
    unittest.main()
