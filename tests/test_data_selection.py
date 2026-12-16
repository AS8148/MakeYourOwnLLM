"""Tests of the FineMath and CodeParrot provenance rules (`pretrain_filters.py`) and of the
raw-data audits (`scripts/data_audit/pretrain.py`, `built.py`). Examples are written by hand,
except the LeetCode 1213 statement, which the rule for that problem must recognise."""

import json
import unittest
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from nanochat.datapipe import doc_key
from scripts.data_audit import built, pretrain
from scripts.data_audit.pretrain_filters import (
    keep_codeparrot_without_html_or_conflict,
    keep_finemath_no_republished_problem,
)


class PretrainSelectionTests(unittest.TestCase):
    def test_codeparrot_rejects_real_conflict_not_quoted_example(self):
        conflict = "<<<<<<< HEAD\nvalue = 1\n=======\nvalue = 2\n>>>>>>> topic\n"
        self.assertFalse(keep_codeparrot_without_html_or_conflict(conflict, {}))
        quoted = 'EXAMPLE = """\n' + conflict + '"""\n'
        self.assertTrue(keep_codeparrot_without_html_or_conflict(quoted, {}))
        self.assertFalse(keep_codeparrot_without_html_or_conflict(quoted + conflict, {}))
        quoted_opener = 'EXAMPLE = """\n<<<<<<< demonstration\n"""\n'
        embedded = conflict.replace("value = 1\n", quoted_opener)
        self.assertFalse(keep_codeparrot_without_html_or_conflict(embedded, {}))

    def test_codeparrot_accepts_operator_after_dedent_at_each_marker(self):
        conflict = "<<<<<<< HEAD\nvalue = 1\n=======\nvalue = 2\n>>>>>>> topic\n"
        block = "if choose:\n    value = 3\n"
        for marker in ("<<<<<<<", "=======", ">>>>>>>"):
            with self.subTest(marker=marker):
                document = conflict.replace(marker, block + marker)
                self.assertFalse(keep_codeparrot_without_html_or_conflict(document, {}))

    def test_codeparrot_conflict_gate_keeps_conservative_marker_scope(self):
        conflict = "<<<<<<< HEAD\nvalue = 1\n=======\nvalue = 2\n>>>>>>> topic\n"
        crlf = conflict.replace("=======\n", "======= \t\n").replace("\n", "\r\n").rstrip()
        indented = " " + conflict
        self.assertEqual(doc_key(conflict), doc_key(crlf))
        self.assertEqual(doc_key(conflict), doc_key(indented))
        self.assertFalse(keep_codeparrot_without_html_or_conflict(crlf, {}))
        self.assertTrue(keep_codeparrot_without_html_or_conflict(indented, {}))
        self.assertFalse(
            keep_codeparrot_without_html_or_conflict(
                conflict.replace("=======\n", "||||||| base\nvalue = 0\n=======\n"),
                {},
            )
        )
        for document in (
            "".join("# " + line for line in conflict.splitlines(keepends=True)),
            conflict.replace("=======\n", "======= not-a-separator\n"),
            conflict.replace("<<<<<<<", "<<<<<<<<"),
            conflict.replace("value = 2\n", "<<<<<<< nested\nvalue = 2\n"),
            'EXAMPLE = """\n' + conflict,
        ):
            with self.subTest(document=document):
                self.assertTrue(keep_codeparrot_without_html_or_conflict(document, {}))

    def test_codeparrot_rejects_html_document_not_python_string(self):
        html = "<!DOCTYPE html>\n<html><body><p>Example</p></body></html>\n"
        self.assertFalse(keep_codeparrot_without_html_or_conflict(html, {}))
        self.assertTrue(keep_codeparrot_without_html_or_conflict(f"PAGE = {html!r}\n", {}))

    def test_finemath_rejects_dated_contest_problem_headings(self):
        for date in ("2021 Fall ", "2021\u00a0"):
            with self.subTest(date=date):
                contest = f"# {date}AMC 10B Problems/Problem 23\n\n## Problem\nWrite an equation."
                self.assertFalse(keep_finemath_no_republished_problem(contest, {}))

    def test_finemath_requires_canonical_attribution_and_contiguous_mirror_content(self):
        url = "https://leetcode.ca/all/885.html"
        source = f"Formatted question description: {url}"
        title = "# 885. Grid Walk"
        body = "Given a row of cells, return its length.\n\nExample 1:\n\nInput: [1,2]\nOutput: 2"
        for header in (title, f"{title}\n\nMedium\n\n## Description", "## The Task", ""):
            with self.subTest(header=header):
                self.assertFalse(
                    keep_finemath_no_republished_problem(f"{source}\n\n{header}\n\n{body}", {})
                )
        self.assertFalse(
            keep_finemath_no_republished_problem(
                f"{title}\n\n{source}\n\nGiven a row of cells, return its length.\n\n"
                "Constraints:\n• 1 <= length <= 10",
                {},
            )
        )
        for document in (
            f"{source}\n\n{title.replace('885', '705')}\n\n{body}",
            f"{title.replace('885', '705')}\n\n{source}\n\n{body}",
            f"{title}\n\n## Description\n\n{body}\n\nSee {url} for another example.",
            f"{title}\n\n## Description\n\n{body}\n\n{source}",
            f"{source.replace(url, 'https://example.org/redirect?next=' + url)}\n\n"
            f"{title}\n\n{body}",
            f"{source}/extra\n\n{title}\n\n{body}",
            f"{source}\n\n{title}\n\nNo task is reproduced here.",
            f"{source}\n\n{title}\n\nThe grid is described here.\n\n## A separate task\n\n{body}",
            f"{title}\n\n{body}\n\nleetcode.ca",
        ):
            with self.subTest(document=document):
                self.assertTrue(keep_finemath_no_republished_problem(document, {}))

    def test_finemath_requires_both_site_provenance_and_problem_layout(self):
        notice = (
            "All contents and pictures on this website come from the Internet and are updated "
            "regularly "
            "every week. They are for personal study and research only, and should not be used for "
            "commercial purposes. Thank you for your cooperation."
        )
        title = "# 4201. Parcel Weights"
        statement = "Given each parcel's weight in grams, return the total weight."
        example = "Example 1:\n\n```Input: [12,8]\nOutput: 20\n```"
        constraints = "Constraints:\n\n• Each weight is between 1 and 30 grams."
        footer = "Easy\n\nleetcode.ca"
        page = f"{notice}\n\n{title}\n\n{statement}\n\n{example}\n\n{constraints}\n\n{footer}"
        self.assertFalse(keep_finemath_no_republished_problem(page, {}))
        self.assertFalse(
            keep_finemath_no_republished_problem(page.replace("\n", "\r\n") + "\r\n", {})
        )
        for omitted in (notice, title, statement, "Example 1:", "Output: 20", constraints):
            with self.subTest(omitted=omitted):
                self.assertTrue(keep_finemath_no_republished_problem(page.replace(omitted, ""), {}))
        for citation in (
            "Related reading: leetcode.ca",
            "leetcode.ca.example",
            "leetcode.ca\n\nMy own notes",
        ):
            with self.subTest(citation=citation):
                self.assertTrue(
                    keep_finemath_no_republished_problem(
                        page.removesuffix("leetcode.ca") + citation, {}
                    )
                )

    def test_finemath_holds_out_leetcode_1213_only_with_statement_and_both_examples(self):
        statement = (
            "Given three integer arrays `arr1`, `arr2` and `arr3`\u00a0**sorted** in **strictly "
            "increasing** order, "
            "return a sorted array of **only** the integers that appeared in **all** three arrays."
        )
        first = (
            "**Example 1:**\n\n```\n"
            "Input: arr1 = [1, 2, 3, 4, 5], arr2 = [1, 2, 5, 7, 9], arr3 = [1, 3, 4, 5, 8]\n"
            "Output: [1, 5]\nExplanation: Only 1 and 5 appeared in the three arrays.\n```"
        )
        second = (
            "**Example 2:**\n\n```\n"
            "Input: arr1 = [197,418,523,876,1356], arr2 = [501,880,1593,1710,1870], "
            "arr3 = [521,682,1337,1395,1764]\nOutput: []\n```"
        )
        copy = f"{statement}\n\n{first}\n\n{second}"
        self.assertFalse(keep_finemath_no_republished_problem(copy, {}))
        for control in (
            f"{statement}\n\n{first}",
            f"{statement}\n\n{second}",
            copy.replace("arr3 = [521,682,1337,1395,1764]", "arr3 = [521,682,1250,1395,1764]"),
            copy.replace("return a sorted array of", "count"),
            copy.replace(second, "## Independently chosen examples\n\n" + second),
        ):
            with self.subTest(control=control):
                self.assertTrue(keep_finemath_no_republished_problem(control, {}))

    def test_finemath_rejects_contest_revision_archive_not_article(self):
        article = (
            "A revision of a worked example\n\n"
            "This article explains how to check an equation by substitution."
        )
        archive = '# Difference between revisions of "2019 AMC 10A Problems"\n\n' + article
        self.assertFalse(keep_finemath_no_republished_problem(archive, {}))
        self.assertTrue(keep_finemath_no_republished_problem(article, {}))


class RawRepeatReportTests(unittest.TestCase):
    def test_example_cap_does_not_change_counts_or_digest_order(self):
        shards = [("finemath", 0), ("finemath", 1), ("codeparrot", 0)]
        rows = [
            (b"a", 0, 2, 1, 4),
            (b"a", 1, 1, 2, None),
            (b"a", 2, 3, 7, 8),
            (b"b", 0, 1, 9, None),
            (b"b", 2, 1, 10, None),
            (b"c", 1, 1, 0, None),
        ]
        limited, stats = pretrain._exact_repeats(iter(rows), shards, 9, 1)
        suppressed, no_examples = pretrain._exact_repeats(iter(rows), shards, 9, 0)
        self.assertEqual(
            limited["counts"],
            {
                "duplicate_groups": 2,
                "redundant_rows": 6,
                "cross_shard_groups": 2,
                "cross_registry_groups": 2,
            },
        )
        self.assertEqual(suppressed["counts"], limited["counts"])
        self.assertEqual(no_examples, stats)
        self.assertEqual(stats[0]["rows_in_repeat_groups"], 3)
        self.assertEqual(stats[0]["rows_with_match_in_other_registry"], 3)
        self.assertEqual(stats[2]["rows_redundant_within_shard"], 2)
        self.assertEqual(
            suppressed["examples_by_digest_order"],
            {
                "within_shard": [],
                "across_shards": [],
                "across_registries": [],
            },
        )
        first = {"registry": "finemath", "shard": 0, "row": 1}
        self.assertEqual(
            limited["examples_by_digest_order"],
            {
                "within_shard": [{"key": "61", "locations": [first, dict(first, row=4)]}],
                "across_shards": [
                    {
                        "key": "61",
                        "locations": [
                            first,
                            {"registry": "finemath", "shard": 1, "row": 2},
                        ],
                    }
                ],
                "across_registries": [
                    {
                        "key": "61",
                        "locations": [
                            first,
                            {"registry": "codeparrot", "shard": 0, "row": 7},
                        ],
                    }
                ],
            },
        )

    def test_alias_prefixes_share_shards_with_or_without_review_samples(self):
        with TemporaryDirectory() as temporary:
            base = Path(temporary)
            config = base / "config.json"
            config.write_text(
                json.dumps(
                    {
                        "pretrain": {
                            "cached": {"registry": "fineweb"},
                            "prefix": {"registry": "fineweb", "num_shards": 1},
                            "also_cached": {"registry": "fineweb", "num_shards": 0},
                        }
                    }
                ),
                encoding="utf-8",
            )
            raw = base / "raw" / "HuggingFaceFW--fineweb" / "sample-10BT" / "train"
            raw.mkdir(parents=True)
            text = "Cookie Policy\nPrivacy Policy\n\ufffd\ufffd\ufffd"
            pq.write_table(
                pa.table({"text": [text, None], "language_score": [0.9, None]}),
                raw / "00000.parquet",
            )
            pq.write_table(pa.table({"text": [text]}), raw / "00001.parquet")
            args = Namespace(
                config=config,
                base_dir=base,
                scratch_dir=base,
                sources=None,
                sample_size=2,
                seed=1337,
                max_seq_len=1024,
                scan_workers=1,
            )
            sampled = pretrain.audit(args)
            args.sample_size = 0
            unsampled = pretrain.audit(args)

        for report in (sampled, unsampled):
            self.assertEqual(report["errors"], [])
            self.assertEqual(list(report["sources"]), ["cached", "prefix", "also_cached"])
            for alias, indices, rows, status in (
                ("cached", [0, 1], 3, "partial"),
                ("prefix", [0], 2, "complete"),
                ("also_cached", [0, 1], 3, "partial"),
            ):
                source = report["sources"][alias]
                self.assertEqual(source["selected_shard_indices"], indices)
                self.assertEqual(source["rows_scanned"], rows)
                self.assertEqual(source["status"], status)
            self.assertEqual(report["exact_repeats"]["indexed_valid_rows"], 2)
            self.assertEqual(report["exact_repeats"]["counts"]["cross_shard_groups"], 1)

        shard = sampled["registries"]["fineweb"]["shards"][0]
        samples = shard["review_samples"]
        self.assertEqual([sample["locator"]["row"] for sample in samples], [0, 1])
        self.assertEqual(
            samples[0]["signals"],
            [
                "possible_garbling",
                "at_least_3_replacement_chars",
                "multiple_navigation_cues",
                "language_score_le_0_9",
            ],
        )
        self.assertEqual(shard["targeted_samples"]["null_text"], [samples[1]])
        no_review = unsampled["registries"]["fineweb"]["shards"][0]
        self.assertEqual(no_review["counts"], shard["counts"])
        self.assertEqual(no_review["review_samples"], [])
        self.assertEqual(no_review["targeted_samples"], {})

    def test_non_string_raw_schema_is_not_complete(self):
        with TemporaryDirectory() as temporary:
            base = Path(temporary)
            config = base / "config.json"
            config.write_text(
                '{"pretrain":{"fineweb":{"registry":"fineweb","num_shards":1}}}', encoding="utf-8"
            )
            raw = base / "raw" / "HuggingFaceFW--fineweb" / "sample-10BT" / "train"
            raw.mkdir(parents=True)
            pq.write_table(pa.table({"text": [1, 2]}), raw / "00000.parquet")
            report = pretrain.audit(
                Namespace(
                    config=config,
                    base_dir=base,
                    scratch_dir=base,
                    sources=None,
                    sample_size=0,
                    seed=1337,
                    max_seq_len=1024,
                    scan_workers=1,
                )
            )

        self.assertIn("Expected string", report["errors"][0])
        self.assertEqual(report["sources"]["fineweb"]["status"], "partial")
        shard = report["registries"]["fineweb"]["shards"][0]
        self.assertEqual(shard["status"], "invalid_schema")
        self.assertEqual(shard["counts"]["non_string_text"], 2)
        self.assertEqual(report["exact_repeats"]["status"], "partial")


class BuiltAuditSmokeTests(unittest.TestCase):
    def test_built_audit_reports_missing_manifest_cleanly(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            config = root / "config.json"
            config.write_text('{"sft":{"tiny":{"registry":"tinygsm"}}}', encoding="utf-8")
            args = Namespace(
                base_dir=root,
                scratch_dir=root,
                config=config,
                sources=None,
                seed=1337,
                sample_size=0,
                max_seq_len=1024,
            )
            with patch.object(built, "load_suite", return_value=[]):
                report = built.audit(args)
            self.assertEqual(report["status"], "failed")
            self.assertTrue(report["errors"])


if __name__ == "__main__":
    unittest.main()
