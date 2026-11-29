import hashlib
import json
import os
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from nanochat.datapipe import PIPELINE_VERSION, content_sha256, doc_key, load_filter, sha256_file
from scripts.data_audit import pt_holdout as holdout


def _raw(base, registry, shard, texts, origins):
    path = holdout._raw_path(base, registry, shard)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table({"text": texts, "url": origins}), path, row_group_size=2)
    return {"url": f"https://example.org/{registry}/{shard}.parquet", "sha256": sha256_file(path)}


def _built(base, alias, spec, pins, train, val, suites=()):
    root = base / "data" / alias
    root.mkdir(parents=True, exist_ok=True)
    outputs, counts = [], {}
    for split, parts in (("train", train), ("val", val)):
        counts[split] = sum(map(len, parts))
        for i, texts in enumerate(parts):
            rel = f"{split}/part_{i:05d}.parquet"
            path = root / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.table({"text": texts}), path, row_group_size=2)
            outputs.append({"file": rel, "bytes": path.stat().st_size, "content_sha256": content_sha256(str(path))})
    fingerprint_input = {"spec": spec, "version": PIPELINE_VERSION,
                         "outputs": [(entry["file"], entry["content_sha256"]) for entry in outputs]}
    digest = hashlib.sha256(json.dumps(fingerprint_input, sort_keys=True).encode()).hexdigest()
    holdout._write_new(root / "manifest.json", {
        "name": alias, "kind": "pretrain", "pipeline_version": PIPELINE_VERSION, "spec": spec, "inputs": pins,
        "outputs": outputs, "fingerprint": digest, "counts": counts,
        "decontamination": {"suites": list(suites), "ngram": holdout.NGRAM, "ngram_short": holdout.NGRAM_SHORT},
    })
    return digest


def _positive_original(text, record):
    return text.startswith(record["prefix"])


class TestHoldout(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.tmp = Path(temp.name)
        self.base = base = self.tmp / "base"
        first = "https://www.first.example/first"
        later = "https://later.example/late"
        self.math_train = ["trim   here", "late math", "more late math", "extra math", "other math", "tail math"]
        raw = {
            "fineweb": [
                _raw(base, "fineweb", 0, ["clean val", "trim here", "earlier web", "ambiguous doc"], [first] * 4),
                _raw(base, "fineweb", 1, ["later unique", "ambiguous doc", "late second"], [later] * 3),
            ],
            "finemath": [
                _raw(base, "finemath", 0, ["math val", "trim   here"], [first] * 2),
                _raw(base, "finemath", 1, self.math_train[1:], [later] * 5),
            ],
        }
        self.specs = specs = {"fineweb": {"registry": "fineweb", "num_shards": 2},
                            "math": {"registry": "finemath", "num_shards": 2, "filter": f"{__name__}:_positive_original"}}
        weights = {"fineweb": 0.7, "math": 0.3}
        fingerprints = {
            "fineweb": _built(base, "fineweb", specs["fineweb"], raw["fineweb"],
                              [["later unique", "earlier web"], ["ambiguous doc", "late second"]], [["clean val", "trim here"]]),
            "math": _built(base, "math", specs["math"], raw["finemath"], [self.math_train], [["math val"]]),
        }
        tokenizer = base / "tokenizer/tokenizer.pkl"
        tokenizer.parent.mkdir()
        tokenizer.write_bytes(b"tokenizer fixture")
        self.lock = lock = {"sources": {"pretrain": fingerprints}, "raw_inputs": {"pretrain": raw},
                           "tokenizer_sha256": sha256_file(tokenizer), "token_bytes_sha256": "0" * 64,
                           "repository_inputs": {"files": {}}}
        lock_path, mixture_path = self.tmp / "lock.json", self.tmp / "mixture.json"
        holdout._write_new(lock_path, lock)
        holdout._write_new(mixture_path, {"sources": weights})

        class LengthTokenizer:
            def encode(self, texts, num_threads):
                return [text.split() for text in texts]

        for patcher in (
            patch.object(holdout, "LOCK", lock_path),
            patch.object(holdout, "MIXTURE", mixture_path),
            patch.object(holdout, "_focused", return_value=(lock, specs, weights)),
            patch.object(holdout.RustBPETokenizer, "from_directory", return_value=LengthTokenizer()),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.profile_path = self.tmp / "profile.json"
        self.verification_path = self.tmp / "verify.json"
        self.panels = self.base / holdout.PANEL_CACHE

    def _profile(self):
        report = holdout.profile(self.base, 4, 42)
        holdout._write_new(self.profile_path, report)
        return report
    def _run_verify(self, arms=(), **kwargs):
        return holdout.verify(self.profile_path, arms, profile_sha256=sha256_file(self.profile_path), **kwargs)

    def _pins(self, proof_path):
        return {"profile_sha256": sha256_file(self.profile_path), "verification_sha256": sha256_file(proof_path)}

    def _materialize(self, proof_path, panel, output, **kwargs):
        return holdout.materialize(self.profile_path, proof_path, panel, output, **self._pins(proof_path), **kwargs)


    def _verify(self):
        self._profile()
        verification = self._run_verify()
        holdout._write_new(self.verification_path, verification)
        return verification

    def _other_arm(self, *, name="additional", train=("clean   val", "something else")):
        alias = "arm_math"
        fingerprint = _built(self.base, alias, self.specs["math"], [], [list(train)] if train else [], [])
        path = self.tmp / "arm.json"
        holdout._write_new(path, {"name": name, "base": str(self.base), "mixture": {alias: 1},
                                "fingerprints": {alias: fingerprint}})
        return path

    def _plan(self):
        self._verify()
        output = self.tmp / "future"
        holdout.plan(self.profile_path, self.verification_path, "stratified_pool", output,
                     limit=1, **self._pins(self.verification_path))
        return output

    def test_compare_joins_raw_originals_not_chunks_and_reports_underfill(self):
        report = self._profile()
        self.assertEqual(report, holdout.profile(self.base, 4, 42))
        matched = report["panels"]["stratified_matched"]["summary"]
        self.assertEqual(report["panels"]["stock"]["summary"]["total"]["late_rows"], 0)
        self.assertEqual(matched["aliases"]["fineweb"]["late_rows"], 1)
        self.assertEqual(matched["aliases"]["fineweb"]["rows"], 2)
        rows = {row["sha256"]: row for row in report["records"]}
        late = rows[holdout._digest("later unique")]
        self.assertEqual((late["file"], late["shard"], late["origin"]),
                         ("train/part_00000.parquet", 1, "later.example"))
        ambiguous = rows[holdout._digest("ambiguous doc")]
        self.assertIsNone(ambiguous["shard"])
        self.assertIsNone(ambiguous["origin"])
        self.assertEqual({hit["shard"] for hit in ambiguous["raw_matches"]}, {0, 1})
        self.assertNotIn(ambiguous["id"], report["panels"]["stratified_pool"]["ids"])
        self.assertEqual(report["panels"]["stock_web"]["summary"]["total"]["rows"], 2)
        short = holdout.profile(self.base, 1, 42)
        self.assertEqual(short["panels"]["uniform_matched"]["underfill"], {"fineweb": 1})
        self.assertGreaterEqual(short["panels"]["stratified_matched"]["underfill"]["fineweb"], 1)

    def test_declared_arm_exclusion_and_verified_subset(self):
        verification = self._verify()
        stock = verification["panels"]["stock"]
        cost = stock["opportunity_cost"]["focused"]["math"]
        self.assertEqual(cost["matching_panel_rows"], 1)
        self.assertEqual(cost["exact_matching_panel_rows"], 0)
        self.assertEqual(cost["train_utf8_bytes_to_exclude"], len(b"trim   here"))
        self.assertEqual(len(stock["optimizer_and_tokenizer_exclusion_ids"]), 2)
        self.assertEqual(verification["panels"]["stratified_pool"]["optimizer_input_upper_bound_exclusion_ids"], [])
        self.assertEqual(verification["canonical_tokenizer_input_replay"]["originals_read"], 4)
        with self.assertRaisesRegex(ValueError, "matches in a declared"):
            self._materialize(self.verification_path, "stock", self.panels / "blocked")
        self.assertFalse((self.panels / "blocked").exists())
        output = self.panels / "allowed"
        self._materialize(self.verification_path, "stock", output, verified_subset=True)
        allowed = holdout._json(output / "panel.json")
        self.assertEqual(allowed["arms"], ["focused"])
        self.assertEqual(list(holdout._rows(output / allowed["aliases"]["fineweb"]["file"])), ["clean val"])
        combined = self._run_verify([self._other_arm()])
        self.assertEqual(len(combined["panels"]["stock"]["optimizer_and_tokenizer_exclusion_ids"]), 1)
        self.assertEqual(combined["panels"]["stock"]["opportunity_cost"]["additional"]["arm_math"]["train_rows_to_exclude"], 1)
        self.assertEqual(combined["arms"]["additional"]["evidence"], "declared_bytes_only")

    def test_parallel_file_receipt_matches_serial_with_unicode_and_prefix_crossing(self):
        self._profile()
        normalized_only = ("clean\u00a0\u2003val", "\u2028trim\u001fhere")
        arm = self._other_arm(train=normalized_only)
        prefix_type = holdout._TokenizerPrefix
        # The first file lands exactly on the cap. Stock includes the crossing
        # row in the next file, but excludes that file's second row.
        cap = len("later unique") + len("earlier web")
        with patch.object(holdout, "_TokenizerPrefix", side_effect=lambda: prefix_type(char_cap=cap)):
            serial = self._run_verify([arm])
            parallel = self._run_verify([arm], workers=2)
        self.assertEqual(json.dumps(parallel, sort_keys=True), json.dumps(serial, sort_keys=True))
        replay = parallel["canonical_tokenizer_input_replay"]
        self.assertEqual((replay["originals_read"], replay["characters"]), (3, cap + len("ambiguous doc")))
        self.assertIn(doc_key("ambiguous doc"), replay["matching_keys"])
        self.assertNotIn(doc_key("late second"), replay["matching_keys"])
        hits = parallel["arms"]["additional"]["sources"]["arm_math"]["normalized_hits"]
        for text in normalized_only:
            self.assertEqual(hits[doc_key(text)][0][2:], [holdout._digest(text), len(text.encode())])
        cost = parallel["panels"]["stock_web"]["opportunity_cost"]["additional"]["arm_math"]
        self.assertEqual((cost["matching_panel_rows"], cost["exact_matching_panel_rows"]), (2, 0))

    def test_limit_counts_only_eligible_rows_and_reports_shortfall(self):
        report = holdout.profile(self.base, 4, 42)
        rows = [report["records"][i] for i in report["panels"]["stock_web"]["ids"]]
        first, second = sorted(rows, key=lambda row: row["stock_key"] != doc_key("trim here"))
        first["raw_status"], first["raw_matches"] = "not_proven", []
        report["panels"]["stock_web"]["ids"] = [first["id"], second["id"]]
        holdout._write_new(self.profile_path, report)
        holdout._write_new(self.verification_path, self._run_verify())
        output = self.panels / "one"
        self._materialize(self.verification_path, "stock_web", output, limit=1, verified_subset=True)
        panel = holdout._json(output / "panel.json")
        self.assertEqual(panel["aliases"]["fineweb"]["ids"], [second["id"]])
        self.assertEqual(panel["selection"]["shortfalls"], {})

        output = self.panels / "two"
        self._materialize(self.verification_path, "stock_web", output, limit=2, verified_subset=True)
        self.assertEqual(holdout._json(output / "panel.json")["selection"]["shortfalls"], {"fineweb": 1})
        plan = self.tmp / "eligibility-plan"
        holdout.plan(self.profile_path, self.verification_path, "stock_web", plan,
                     limit=1, **self._pins(self.verification_path))
        self.assertEqual(holdout._json(plan / "plan.json")["selected_ids"], [second["id"]])

    def test_plan_filter_is_pinned_composed_and_preserves_old_val(self):
        output = self._plan()
        plan = holdout._json(output / "plan.json")
        spec = holdout._json(output / "config.json")["pretrain"]["pt_holdout_math"]
        self.assertEqual(list(holdout._json(output / "mixture.json")["sources"]), ["fineweb", "pt_holdout_math"])
        self.assertNotIn("val_docs", spec)
        self.assertEqual(plan["native_validation"]["first_shard_survivor_adequacy"], "unverified_pending_stock_build")
        self.assertEqual(spec["pt_holdout_exclusions_sha256"], plan["exclusions_sha256"])
        self.assertTrue(spec["filter"].endswith(plan["exclusions_sha256"]))
        with patch.dict(os.environ, plan["transcript_environment"]):
            keep = load_filter(spec["filter"])
            self.assertTrue(keep("legit new original", {"prefix": "legit"}))
            self.assertFalse(keep("legit new original", {"prefix": "reject"}))
            self.assertFalse(keep("trim\n   here", {"prefix": "trim"}))
            self.assertFalse(keep("math val", {"prefix": "math"}))
            with patch.dict(os.environ, {"NANOCHAT_PT_EXCLUSIONS_SHA256": "0" * 64}):
                with self.assertRaisesRegex(ValueError, "exclusion pin differs"):
                    load_filter(spec["filter"])

    def test_omitting_focused_does_not_skip_sampled_stock_key_authentication(self):
        self._profile()
        doc = holdout._json(self.profile_path)
        sample = next(row for row in doc["records"] if row["alias"] == "math" and row["file"].startswith("train/"))
        sample["stock_key"] = "a" * 40
        invalid = self.tmp / "forged-profile.json"
        holdout._write_new(invalid, doc)
        other = self._other_arm()
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            holdout.verify(invalid, [other], include_focused=False, profile_sha256=sha256_file(self.profile_path))
        with self.assertRaisesRegex(ValueError, "sampled text or stock key mismatch"):
            holdout.verify(invalid, [other], include_focused=False, profile_sha256=sha256_file(invalid))

    def test_planned_panel_requires_exact_prospective_arm_and_nonempty_val(self):
        output = self._plan()
        plan_path = output / "plan.json"
        plan = holdout._json(plan_path)
        other = self._other_arm(train=("independent unrelated arm",))
        wrong_proof = self.tmp / "unrelated.json"
        holdout._write_new(wrong_proof, self._run_verify([other], include_focused=False))
        with self.assertRaisesRegex(ValueError, "exact planned prospective arm"):
            self._materialize(wrong_proof, "stratified_pool", self.panels / "wrong", plan_path=plan_path)
        with self.assertRaisesRegex(ValueError, "exact planned arm and ordered mixture"):
            self._run_verify([other], include_focused=False, plan_path=plan_path)

        contract = plan["arm_contract"]
        replacement = "pt_holdout_math"
        spec = contract["replacements"][replacement]["spec"]
        keys = holdout._json(output / "exclusions.json")["stock_keys"]
        kept = [text for text in self.math_train if doc_key(text) not in keys]
        bad_base = self.tmp / "empty-val"
        bad_base.mkdir()
        bad = _built(bad_base, replacement, spec, self.lock["raw_inputs"]["pretrain"]["finemath"], [kept], [])
        descriptor = {"name": contract["name"], "base": str(bad_base),
                      "mixture": dict(contract["ordered_mixture"]),
                      "fingerprints": {**contract["retained"], replacement: bad}}
        bad_arm = self.tmp / "bad-variant.json"
        holdout._write_new(bad_arm, descriptor, ordered=True)
        with self.assertRaisesRegex(ValueError, "empty planned validation"):
            self._run_verify([bad_arm], include_focused=False, plan_path=plan_path)

        good = _built(self.base, replacement, spec, self.lock["raw_inputs"]["pretrain"]["finemath"],
                      [kept[1:]], [kept[:1]])
        arm = self.tmp / "variant.json"
        holdout._write_new(arm, {**descriptor, "base": str(self.base),
                                "fingerprints": {**contract["retained"], replacement: good}}, ordered=True)
        proof_path = self.tmp / "variant-verification.json"
        old_sha = sha256_file(self.verification_path)
        proof = self._run_verify([arm], include_focused=False, plan_path=plan_path,
                                 reuse_path=self.verification_path, reuse_sha256=old_sha)
        self.assertEqual(proof["reuse_sha256"], old_sha)
        self.assertTrue(proof["profile_sources"]["fineweb"]["proof"]["reused"])
        self.assertTrue(proof["profile_sources"]["math"]["proof"]["reused"])
        self.assertFalse(proof["arms"][contract["name"]]["sources"][replacement]["reused"])
        holdout._write_new(proof_path, proof)
        self._materialize(proof_path, "stratified_pool", self.panels / "future", plan_path=plan_path)
        self.assertTrue((self.panels / "future/panel.json").is_file())
        with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
            self._run_verify([arm], include_focused=False, plan_path=plan_path,
                             reuse_path=self.verification_path, reuse_sha256="0" * 64)

    def test_materialization_cache_boundary_and_transaction(self):
        self._verify()
        with self.assertRaisesRegex(ValueError, "output must be"):
            self._materialize(self.verification_path, "stock", self.tmp / "outside", verified_subset=True)
        self.assertFalse((self.tmp / "outside").exists())
        self.panels.mkdir(exist_ok=True)
        self.panels.joinpath("symlink").symlink_to(self.tmp, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, "output must be"):
            self._materialize(self.verification_path, "stock", self.panels / "symlink" / "outside", verified_subset=True)
        read_rows = holdout._read_rows

        def fail_second_alias(path, rows):
            if path.parent.parent.name == "math":
                raise ValueError("second alias rejected")
            return read_rows(path, rows)

        with patch.object(holdout, "_read_rows", side_effect=fail_second_alias):
            with self.assertRaisesRegex(ValueError, "second alias rejected"):
                self._materialize(self.verification_path, "stock", self.panels / "broken", verified_subset=True)
        self.assertEqual([p.name for p in self.panels.iterdir()], ["symlink"])

    def test_full_verifier_rejects_same_size_tampering(self):
        fingerprint = _built(self.tmp, "s", {"registry": "fineweb"}, [], [["aa", "bb"]], [])
        path = self.tmp / "data/s/train/part_00000.parquet"
        old_size = path.stat().st_size
        pq.write_table(pa.table({"text": ["aa", "cc"]}), path, row_group_size=2)
        self.assertEqual(path.stat().st_size, old_size)
        with self.assertRaisesRegex(ValueError, "content mismatch"):
            holdout._scan_source(self.tmp, "s", fingerprint, {doc_key("aa")})
        with self.assertRaisesRegex(ValueError, "content mismatch"):
            list(holdout._read_rows(path, [0], "0" * 64))

    def test_tokenizer_prefix_exact_stock_cutoff_and_cropping(self):
        tokenizer = holdout._TokenizerPrefix(char_cap=4, doc_cap=4)
        fingerprint = _built(self.tmp, "s", {"registry": "fineweb"}, [], [["abcd more", "after", "never"]], [])
        keys = {doc_key(s) for s in ("abcd", "abcd more", "after", "never")}
        model, tokenizer_hits = holdout._scan_source(self.tmp, "s", fingerprint, keys, tokenizer)
        self.assertEqual(set(model["normalized_hits"]), {doc_key(s) for s in ("abcd more", "after", "never")})
        self.assertEqual(set(tokenizer_hits), {doc_key(s) for s in ("abcd", "abcd more", "after")})
        self.assertEqual(tokenizer_hits[doc_key("abcd")][0][-1], "fed_prefix")
        self.assertEqual((tokenizer.rows, tokenizer.characters), (2, 8))

    def test_arm_rejects_missing_fingerprints_empty_train_and_focused_name(self):
        path = self.tmp / "bad.json"
        holdout._write_new(path, {"name": "bad", "base": str(self.base), "mixture": {"a": 1, "b": 1},
                                "fingerprints": {"a": "x"}})
        with self.assertRaisesRegex(ValueError, "cover exactly"):
            holdout._arm(path)
        with self.assertRaisesRegex(ValueError, "reserved"):
            holdout._arm(self._other_arm(name="focused"))
        empty = _built(self.base, "empty", self.specs["math"], [], [], [])
        with self.assertRaisesRegex(ValueError, "empty train"):
            holdout._source(self.base, "empty", empty)

    def test_finite_batch_reports_document_and_byte_coverage(self):
        path = self.tmp / "panel.parquet"
        pq.write_table(pa.table({"text": ["a", "abba"]}), path)

        class Tokenizer:
            def get_bos_token_id(self):
                return 0

            def encode(self, texts, num_threads):
                return [[1 if c == "a" else 2 for c in text] for text in texts]

        stats = Counter()
        batches = list(holdout._document_batches(path, 2, Tokenizer(), [0, 1, 1], 3, 2, "cpu", stats))
        self.assertEqual(len(batches), 1)
        x, y = batches[0]
        self.assertEqual(x.tolist(), [[0, 0, 0], [0, 1, 2]])
        self.assertEqual(y.tolist(), [[1, -1, -1], [1, 2, 2]])
        self.assertEqual(dict(stats), {"rows": 2, "original_bytes": 5, "original_tokens": 5, "complete_documents": 1,
                                      "evaluated_tokens": 4, "evaluated_bytes": 4})

    def test_evaluate_loads_selected_weights_once_and_requires_metadata_arm_binding(self):
        from dataclasses import asdict
        import torch
        from nanochat import flash_attention
        from nanochat.gpt import GPT, GPTConfig
        from nanochat.tokenizer import SPECIAL_TOKENS

        texts = ["panel fixture", "two documents"]
        tokenizer = holdout.RustBPETokenizer.train_from_iterator(texts, 256 + len(SPECIAL_TOKENS))
        tokenizer_dir = self.base / "tokenizer"
        tokenizer.save(tokenizer_dir)
        special = {tokenizer.encode_special(token) for token in SPECIAL_TOKENS}
        byte_map = torch.tensor([0 if token in special else len(tokenizer.decode_single_token_bytes(token))
                                 for token in range(tokenizer.get_vocab_size())])
        byte_map_path = tokenizer_dir / "token_bytes.pt"
        torch.save(byte_map, byte_map_path)
        pins = {"tokenizer_sha256": sha256_file(tokenizer_dir / "tokenizer.pkl"),
                "token_bytes_sha256": sha256_file(byte_map_path)}
        self.lock.update(pins)

        panel_dir = self.tmp / "panel"
        panel_dir.mkdir()
        panel_file = panel_dir / "fineweb.parquet"
        pq.write_table(pa.table({"text": texts}), panel_file)
        panel_path = panel_dir / "panel.json"
        fingerprints, mixture = {"fineweb": self.lock["sources"]["pretrain"]["fineweb"]}, {"fineweb": 1.0}
        holdout._write_new(panel_path, {
            "version": holdout.VERSION, "stage": "val-only", "base": str(self.base), **pins,
            "arm_data": {"focused": {"fingerprints": fingerprints, "ordered_mixture": [["fineweb", 1.0]],
                                     "evidence": "local_stock_cache"}},
            "aliases": {"fineweb": {"file": panel_file.name, "ids": ["first", "second"], "sha256": sha256_file(panel_file),
                                    "utf8_bytes": sum(len(text.encode()) for text in texts)}},
        })
        checkpoint_dir = self.tmp / "export"
        checkpoint_dir.mkdir()
        config = GPTConfig(sequence_len=4, vocab_size=tokenizer.get_vocab_size(), n_layer=1,
                           n_head=2, n_kv_head=1, n_embd=32, window_pattern="L")
        model = GPT(config)
        model.init_weights()
        model_path = checkpoint_dir / "model_000003.pt"
        torch.save(model.state_dict(), model_path)
        meta_path = checkpoint_dir / "meta_000003.json"
        meta = {"step": 3, "model_config": asdict(config), "mixture": mixture, **pins,
                "compute_ledger": {"stages": [{"stage": "base_train", "model_tag": "tiny", "step": 3,
                                               "data": {"pretrain": fingerprints}, "mixture": mixture}]},
                "parent_ledger": {"stages": []}, "user_config": {}}
        holdout._write_new(meta_path, meta)
        args = (panel_dir, sha256_file(panel_path), "focused", checkpoint_dir, 3)
        kwargs = {"device": "cpu", "length": 4, "batch_size": 2}
        with (patch.object(flash_attention, "USE_FA3", False),
              patch.object(torch, "load", wraps=torch.load) as load):
            result = holdout.evaluate(*args, sha256_file(meta_path), **kwargs)
            self.assertEqual([Path(c.args[0].name) for c in load.call_args_list], [model_path, byte_map_path])
            self.assertEqual(result["checkpoint_id"], "base:tiny:3")
            self.assertEqual(result["metadata_sha256"], sha256_file(meta_path))
            self.assertNotIn("checkpoint_sha256", result)
            self.assertEqual(result["aliases"]["fineweb"]["rows"], len(texts))
            self.assertGreater(result["byte_weighted_bpb"], 0.0)
            load.reset_mock()
            with self.assertRaisesRegex(ValueError, "checkpoint metadata digest mismatch"):
                holdout.evaluate(*args, "0" * 64, **kwargs)
            meta["compute_ledger"]["stages"][0]["data"]["pretrain"] = {}
            meta_path.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "metadata does not match the selected PT data arm"):
                holdout.evaluate(*args, sha256_file(meta_path), **kwargs)
            load.assert_not_called()

    def test_optional_fifth_has_own_control_and_is_not_clean_in_a_fifth_arm(self):
        optional = self.tmp / "fifth"
        alias = holdout.FIFTH_ALIAS
        append = ["fifth genuinely absent", "known body candidate"]
        raw = _raw(optional, "fineweb", 4, append, ["https://fifth.example/a"] * 2)
        pins = self.lock["raw_inputs"]["pretrain"]["fineweb"]
        fingerprint = _built(optional, alias, holdout.FIFTH_SPEC, [*pins, raw],
                             [["later unique", "earlier web", "ambiguous doc", "late second", *append]], [["clean val"]])
        manifest_path = optional / "data" / alias / "manifest.json"
        manifest = holdout._json(manifest_path)
        manifest["built_at"] = "2026-01-01T00:00:00+00:00"
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        descriptor = self.tmp / "fifth-holdout.json"
        coords = self.tmp / "fifth-coordinates.json"
        holdout._write_new(coords, [[1, "a" * 32, [[5, 1]]]])
        holdout._write_new(descriptor, {"canonical_fingerprint": self.lock["sources"]["pretrain"]["fineweb"],
                                       "acceptance_sha256": "0" * 64, "coordinates_sha256": sha256_file(coords),
                                       "append_starts_at": 4, "fingerprint": fingerprint,
                                       "counts": {"train": 6, "val": 1}})
        (optional / "tokenizer").symlink_to(self.base / "tokenizer", target_is_directory=True)
        with (patch.object(holdout, "FIFTH_DESCRIPTOR", descriptor),
              patch.object(holdout, "FIFTH_COORDINATES", coords),
              patch.object(holdout, "FIFTH_RAW", raw["sha256"])):
            report = holdout.profile(self.base, 4, 42, optional)
            holdout._write_new(self.profile_path, report)
            historical_manifest_sha = sha256_file(manifest_path)
            manifest["built_at"] = "2026-01-02T00:00:00+00:00"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
            self.assertNotEqual(sha256_file(manifest_path), historical_manifest_sha)
            self.assertEqual(holdout.profile(self.base, 4, 42, optional), report)
            self.assertEqual(report["optional_fifth"]["sampled_known_body_rows_skipped"], 1)
            self.assertEqual(report["panels"]["fifth_matched"]["underfill"], {alias: 1})
            stock = self._run_verify()["panels"]["fifth"]
            self.assertEqual(len(stock["optimizer_and_tokenizer_exclusion_ids"]), 1)
            arm = self.tmp / "fifth-arm.json"
            holdout._write_new(arm, {"name": "wider-web", "base": str(optional), "mixture": {alias: 1},
                                    "fingerprints": {alias: fingerprint}})
            comparison = self._run_verify([arm])["panels"]["fifth"]
            self.assertEqual(comparison["optimizer_and_tokenizer_exclusion_ids"], [])

            changed = [{**manifest["outputs"][0], "content_sha256": "0" * 64}, *manifest["outputs"][1:]]
            for outputs in (changed, list(reversed(manifest["outputs"]))):
                with self.subTest(outputs=outputs):
                    manifest_path.write_text(json.dumps({**manifest, "outputs": outputs}), encoding="utf-8")
                    with self.assertRaisesRegex(ValueError, f"fingerprint mismatch for {alias}"):
                        holdout.profile(self.base, 4, 42, optional)
                    with self.assertRaisesRegex(ValueError, f"fingerprint mismatch for {alias}"):
                        self._run_verify()
