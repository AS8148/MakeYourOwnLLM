import argparse
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from scripts.data_audit.sft import audit


class SFTAuditCoverage(unittest.TestCase):
    def test_formatted_only_requires_a_verified_output_split(self):
        name = "test_chat"
        spec = {"registry": "smoltalk"}
        conversation = {"messages": [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
        ]}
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
                (build / "manifest.json").write_text(json.dumps({
                    "kind": "sft", "name": name, "spec": spec, "fingerprint": "synthetic",
                    "counts": {"train": train_count, "val": 0},
                    "outputs": [{"file": "train.jsonl", "content_sha256": expected_hash}],
                }), encoding="utf-8")
                if contents is not None:
                    (build / "train.jsonl").write_bytes(contents)
                report = audit(argparse.Namespace(
                    base_dir=base, config=config, max_seq_len=1024, sample_size=0,
                    scan_workers=1, scratch_dir=base, seed=0, sources=None,
                ))
                source = report["sources"][name]
                self.assertEqual(source["built"]["splits"]["train"]["status"], train_status)
                self.assertEqual(source["built"]["splits"]["val"]["status"], "empty_by_manifest")
                self.assertEqual(source["coverage"], coverage)
                if title == "bad count":
                    self.assertIn(f"{name}/train: scanned 1 JSONL lines, manifest declares 2", report["errors"])
