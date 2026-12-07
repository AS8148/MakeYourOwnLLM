from hashlib import sha256
import json
import os
from pathlib import Path
import random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import tiktoken

from nanochat.tokenizer import RustBPETokenizer, SPECIAL_TOKENS
from scripts import data_v1_audit as audit
from scripts import data_v1_filters as filters
from scripts.prepare_data import SOURCES
from tasks.tinygsm import TinyGSM


def _write(base, name, columns, row_group_size):
    path = base / name
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.table(columns), path, row_group_size=row_group_size)
    return path


def _spec(registry, predicate=None):
    spec = {"registry": registry}
    if predicate:
        spec["filter"] = f"scripts.data_v1_filters:{predicate}"
    return spec


def _question(partition):
    for i in range(1000):
        question = f"Synthetic fixture case_{i}: find the result."
        doc = {"messages": [{"role": "user", "content": question},
                            {"role": "assistant", "content": "example"}]}
        if filters.sft_partition(doc) == partition:
            return question
    raise AssertionError(f"no fixture question in {partition}")


def _save_tokenizer(base, *, merge_xy=False):
    ranks = {bytes([i]): i for i in range(256)}
    if merge_xy:
        ranks[b"xy"] = len(ranks)
    special = {name: len(ranks) + i for i, name in enumerate(SPECIAL_TOKENS)}
    tokenizer = RustBPETokenizer(
        tiktoken.Encoding("audit-test", pat_str=r"(?s).+", mergeable_ranks=ranks, special_tokens=special),
        "<|bos|>",
    )
    tokenizer.save(base / "tokenizer")
    return tokenizer


class DataV1AuditTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.base = Path(directory.name)

    def assert_measure(self, value, sample, estimate):
        self.assertEqual(value, {"sample_rows": sample, "estimated_rows": estimate})

    def assert_conservation(self, report):
        for field in ("sample_rows", "estimated_rows"):
            raw = (report["sample"]["sampled_parquet_rows"] if field == "sample_rows"
                   else report["sample"]["cached_parquet_rows"])
            catalog = report["catalog_rows"][field]
            self.assertAlmostEqual(catalog + report["outside_catalog_rows"][field], raw)
            for alias in report["aliases"].values():
                self.assertAlmostEqual(sum(cell[field] for cell in alias["dispositions"].values()), catalog)
                self.assertAlmostEqual(alias["dispositions"]["kept"][field] + alias["discarded"][field], catalog)
            for pair in report["paired_overlap"]:
                self.assertAlmostEqual(sum(pair[cell][field] for cell in audit._PAIR_CELLS), catalog)
                self.assertAlmostEqual(pair["both"][field] + pair["left_only"][field],
                                       report["aliases"][pair["left"]]["dispositions"]["kept"][field])
                self.assertAlmostEqual(pair["both"][field] + pair["right_only"][field],
                                       report["aliases"][pair["right"]]["dispositions"]["kept"][field])

    def test_sparse_shards_weight_discard_and_overlap_to_population(self):
        # Ordinal strata of size four, split into row groups of sizes 1, 3 and 2, 2.
        # Only the first stratum is parseable; sample quotas are an unequal 1 and 2.
        content = "raise RuntimeError('PRIVATE_CODE_MUST_NOT_RUN_OR_APPEAR')"
        paths = (
            _write(self.base, "00000.parquet", {"content": [content]}, 1),
            _write(self.base, "00001.parquet", {"content": [content] * 3}, 3),
            _write(self.base, "00002.parquet", {"content": pa.array([], type=pa.string())}, 3),
            _write(self.base, "00003.parquet", {"content": [" ", "print 'legacy'"] * 2}, 2),
        )
        source = audit._Input("pretrain", "codeparrot", "codeparrot/codeparrot-clean", "default",
                              ("train",), paths, ("content",), SOURCES["codeparrot"]["fmt"])
        specs = [("parsed", _spec("codeparrot", "keep_code_parse")), ("broad", _spec("codeparrot"))]
        report = audit._audit_input(self.base, source, specs, 3, 7)
        self.assert_conservation(report)
        self.assertEqual(report["sample"]["sampled_row_groups"], 2)
        self.assertEqual(report["sample"]["nonempty_cached_row_groups"], 4)
        self.assertEqual(report["sample"]["cached_shards"], 4)
        self.assertEqual(report["sample"]["sampled_shards"], 2)
        self.assert_measure(report["aliases"]["parsed"]["dispositions"]["kept"], 1, 4)
        self.assert_measure(report["aliases"]["parsed"]["dispositions"]["predicate_rejected"], 1, 2)
        self.assert_measure(report["aliases"]["broad"]["dispositions"]["kept"], 2, 6)
        self.assert_measure(report["aliases"]["broad"]["discarded"], 1, 2)
        self.assertEqual(report["aliases"]["parsed"]["sample_keep_rate_of_catalog_rows"], 1 / 3)
        self.assertEqual(report["aliases"]["parsed"]["estimated_keep_rate_of_catalog_rows"], 1 / 2)
        self.assertNotIn("PRIVATE_CODE", json.dumps(report))

        groups = audit._metadata(paths)
        first_by_seed = {audit._plan(groups, 3, random.Random(seed))[0].group.path for seed in range(32)}
        self.assertEqual(first_by_seed, set(paths[:2]))
        self.assertEqual(audit._plan(groups, 3, random.Random(17)), audit._plan(groups, 3, random.Random(17)))

    def test_configured_magicoder_aliases_share_requested_tokenizer_and_sampling_frame(self):
        prompt = _question("train")
        compact = "  ```python\ndef reply():\n    return 1\n```  "
        static_reject = "PRIVATE_UNWANTED_TEXT: no Python function in this answer."
        fit_reject = "```python\ndef reply():\n    # " + "xy" * 300 + "\n    return 1\n```"
        path = _write(self.base, "task_data/ise-uiuc--Magicoder-OSS-Instruct-75K/default/train/00000.parquet", {
            "lang": ["python"] * 6 + ["java"] * 6,
            "problem": [prompt] * 6 + [None] * 6,
            "solution": [compact, static_reject, fit_reject] * 2 + [None] * 6,
        }, 3)
        (path.parent / "manifest.json").write_text(json.dumps([path.name]), encoding="utf-8")
        source = audit._open_input(self.base, "sft", "magicoder", None)
        config = json.loads(audit._CONFIG.read_text(encoding="utf-8"))
        broad, strict = "v1_magicoder_broad", "v1_magicoder_compact"
        specs = [(alias, config["sft"][alias]) for alias in (broad, strict)]

        _save_tokenizer(self.base)
        ambient_dir = self.base / "ambient"
        ambient = _save_tokenizer(ambient_dir, merge_xy=True)
        fit_doc = {"messages": [{"role": "user", "content": prompt},
                                {"role": "assistant", "content": fit_reject}]}
        # The exact same row passes even compact with the other encoding; its
        # rejection below must be due to requested-cache fit, not static shape.
        self.assertTrue(filters.keep_magicoder_compact(fit_doc, fit_doc, tokenizer=ambient))
        with patch.dict(os.environ, {"NANOCHAT_BASE_DIR": str(ambient_dir)}):
            report = audit._audit_input(self.base, source, specs, 6, 42)
            solo_reports = {alias: audit._audit_input(self.base, source, [(alias, spec)], 6, 42)
                            for alias, spec in specs}
            missing = self.base / "missing"
            with self.assertRaises(FileNotFoundError) as error:
                audit._bind_aliases(missing, specs)
            self.assertEqual(Path(error.exception.filename), missing / "tokenizer/tokenizer.pkl")
            self.assertEqual(os.environ["NANOCHAT_BASE_DIR"], str(ambient_dir))

        self.assert_conservation(report)
        tokenizer_path = self.base / "tokenizer/tokenizer.pkl"
        self.assertEqual(report["tokenizer"], {"path": "tokenizer/tokenizer.pkl",
                                              "sha256": sha256(tokenizer_path.read_bytes()).hexdigest()})
        self.assert_measure(report["outside_catalog_rows"], 3, 6)
        self.assert_measure(report["paired_overlap"][0]["both"], 1, 2)
        self.assert_measure(report["paired_overlap"][0]["left_only"], 1, 2)
        self.assert_measure(report["paired_overlap"][0]["neither"], 1, 2)
        self.assertNotIn("PRIVATE_UNWANTED_TEXT", json.dumps(report))
        for alias, solo in solo_reports.items():
            self.assertEqual(report["sample"], solo["sample"])
            self.assertEqual(report["tokenizer"], solo["tokenizer"])
            self.assertEqual(report["aliases"][alias], solo["aliases"][alias])

    def test_tinygsm_uses_fixed_formatter_and_tracks_shape_versus_reservation(self):
        question, reserved = _question("train"), _question("holdout")
        linear = "def simple_math_problem():\n    return 3"
        path = _write(self.base, "tiny.parquet", {
            "question": [question, question, question, reserved],
            "code": [linear, linear.replace("3", "sum([1, 2])"), "return 3", linear],
        }, 4)
        source = audit._Input("sft", "tinygsm", "TinyGSM/TinyGSM", "default", ("train",),
                              (path,), ("question", "code"), TinyGSM.get_example, "table")
        specs = [(shape, _spec("tinygsm", f"keep_tiny_{shape}")) for shape in ("random", "linear", "broader")]
        report = audit._audit_input(self.base, source, specs, 4, 42)
        self.assert_conservation(report)
        self.assert_measure(report["tiny_shape_by_partition"]["holdout"]["linear"], 1, 1)
        random_counts = report["aliases"]["random"]["dispositions"]
        self.assert_measure(random_counts["kept"], 2, 2)
        self.assert_measure(random_counts["external_holdout"], 1, 1)
        self.assert_measure(random_counts["predicate_rejected"], 1, 1)
        sides = report["paired_overlap"][-1]
        self.assert_measure(sides["both"], 0, 0)
        self.assert_measure(sides["left_only"], 1, 1)
        self.assert_measure(sides["right_only"], 1, 1)

    def test_mbpp_census_uses_only_approved_split_manifests(self):
        question = _question("train")
        for split, ids in (("train", range(601, 975)), ("prompt", range(1, 11)), ("validation", range(511, 601))):
            path = _write(self.base, f"task_data/google-research-datasets--mbpp/full/{split}/00000.parquet", {
                "task_id": list(ids), "text": [question] * len(ids), "code": ["def f():\n    return 1"] * len(ids),
                "test_list": [["assert f() == 1"]] * len(ids),
            }, 128)
            (path.parent / "manifest.json").write_text(json.dumps([path.name]), encoding="utf-8")
        never_open = path.parent.parent / "test" / "manifest.json"
        never_open.parent.mkdir()
        never_open.write_text("not a valid manifest", encoding="utf-8")
        source = audit._open_input(self.base, "sft", "mbpp", None)
        report = audit._audit_input(self.base, source, [("mbpp", _spec("mbpp", "keep_sft"))], 1, 42)
        self.assert_conservation(report)
        self.assertEqual(report["sample"]["method"], "census")
        self.assert_measure(report["aliases"]["mbpp"]["dispositions"]["kept"], 474, 474)


if __name__ == "__main__":
    unittest.main()
