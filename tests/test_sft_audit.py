"""Unit tests for `scripts.data_audit.sft` raw and built SFT audit reporting."""

import argparse
import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq

from scripts.data_audit.sft import BATCH_SIZE, audit, format_raw_batches
from tasks.tinygsm import TinyGSM


class SFTAuditCoverage(unittest.TestCase):
    def test_formatted_only_requires_a_verified_output_split(self):
        name = "test_chat"
        spec = {"registry": "smoltalk"}
        conversation = {
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "Hi"},
            ]
        }
        line = (json.dumps(conversation) + "\n").encode()
        expected_hash = sha256(line).hexdigest()
        formatted_only = "formatted_only_no_raw_provenance"
        for title, contents, train_count, train_status, coverage in (
            ("missing output", None, 1, "missing", "unavailable"),
            ("bad hash", line + line, 2, "integrity_error", "unavailable"),
            ("bad count", line, 2, "integrity_error", "unavailable"),
            ("verified", line, 1, "scanned", formatted_only),
        ):
            with self.subTest(title=title), TemporaryDirectory() as directory:
                base = Path(directory)
                config = base / "config.json"
                config.write_text(json.dumps({"sft": {name: spec}}), encoding="utf-8")
                build = base / "data" / "sft" / name
                build.mkdir(parents=True)
                (build / "manifest.json").write_text(
                    json.dumps(
                        {
                            "kind": "sft",
                            "name": name,
                            "spec": spec,
                            "fingerprint": "synthetic",
                            "counts": {"train": train_count, "val": 0},
                            "outputs": [{"file": "train.jsonl", "content_sha256": expected_hash}],
                        }
                    ),
                    encoding="utf-8",
                )
                if contents is not None:
                    (build / "train.jsonl").write_bytes(contents)
                report = audit(
                    argparse.Namespace(
                        base_dir=base,
                        config=config,
                        max_seq_len=1024,
                        sample_size=0,
                        scan_workers=1,
                        scratch_dir=base,
                        seed=0,
                        sources=None,
                    )
                )
                source = report["sources"][name]
                self.assertEqual(source["built"]["splits"]["train"]["status"], train_status)
                self.assertEqual(source["built"]["splits"]["val"]["status"], "empty_by_manifest")
                self.assertEqual(source["coverage"], coverage)
                if title == "bad count":
                    self.assertIn(
                        f"{name}/train: scanned 1 JSONL lines, manifest declares 2",
                        report["errors"],
                    )


class TinyGSMRawAudit(unittest.TestCase):
    def test_batches_preserve_stock_formatting_and_raw_defects(self):
        rejected = "official_formatter_rejected_row"
        bad_question = "raw_question_blank_or_nontext"
        bad_code = "raw_python_blank_or_nontext"
        valid = [
            (
                {
                    "question": f"  Café problem {i}.\r\n",
                    "code": f"\n def simple_math_problem():\n    return {i}\n ",
                },
                set(),
            )
            for i in range(BATCH_SIZE)
        ]
        mixed = valid + [
            ({"question": "", "code": "  "}, {bad_question, bad_code}),
            ({"question": None, "code": "def solution():\n    return 0"}, {bad_question, rejected}),
            ({"question": "Has no code", "code": None}, {bad_code, rejected}),
            ({"question": "Nested fence", "code": "```py\n# simple_math_problem\n```"}, set()),
        ]
        for name, cases in (
            ("mixed", mixed),
            ("missing_code", [({"question": "Missing column"}, {bad_code, rejected})]),
            (
                "nontext",
                [
                    (
                        {"question": 7, "code": "def solution():\n    return 0"},
                        {bad_question, rejected},
                    )
                ],
            ),
        ):
            with self.subTest(name=name), TemporaryDirectory() as directory:
                path = Path(directory) / f"{name}.parquet"
                table = pa.Table.from_pylist([row for row, _ in cases])
                pq.write_table(table, path, row_group_size=BATCH_SIZE)
                stock = TinyGSM.__new__(TinyGSM)
                stock.table = pq.read_table(path)
                task = TinyGSM.__new__(TinyGSM)
                batches = list(format_raw_batches(path, "tinygsm", "train", task, "table"))
                self.assertEqual(
                    [start for start, _, _ in batches], list(range(0, len(cases), BATCH_SIZE))
                )
                for start, counts, rows in batches:
                    chunk = cases[start : start + BATCH_SIZE]
                    failures = sum(rejected in issues for _, issues in chunk)
                    self.assertEqual(
                        dict(counts),
                        {
                            "cache_rows": len(chunk),
                            "catalog_eligible_rows": len(chunk),
                            "hard_defects": failures,
                            **(
                                {"officially_formatted_rows": len(chunk) - failures}
                                if failures < len(chunk)
                                else {}
                            ),
                        },
                    )
                    for index, (
                        (locator, raw, conversation, issues),
                        (expected_raw, expected_issues),
                    ) in enumerate(zip(rows, chunk, strict=True), start=start):
                        self.assertEqual(
                            locator,
                            {"upstream_split": "train", "path": str(path), "row_0_based": index},
                        )
                        self.assertEqual(raw, expected_raw)
                        self.assertEqual(issues, expected_issues)
                        if rejected in expected_issues:
                            self.assertIsNone(conversation)
                        else:
                            self.assertEqual(conversation, stock.get_example(index))
