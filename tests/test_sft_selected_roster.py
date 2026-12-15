import json
import os
import unittest
from contextlib import ExitStack, redirect_stderr
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import tiktoken

from nanochat.datapipe import PIPELINE_VERSION, doc_key
from nanochat.sft_packing import SFTPackingState
from nanochat.tokenizer import SPECIAL_TOKENS, RustBPETokenizer
from scripts import data_v1_sft
from scripts.data_v1_filters import sft_partition
from scripts.sft_selected_roster import build_sft_roster
from scripts.sft_validation import match_validation


def _original(question, answer):
    return {"messages": [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]}


def _tokenizer():
    return RustBPETokenizer(tiktoken.Encoding(
        "selected-roster-fixture", pat_str=r"(?s).+",
        mergeable_ranks={bytes([i]): i for i in range(256)},
        special_tokens={name: i for i, name in enumerate(SPECIAL_TOKENS, 256)},
    ), "<|bos|>")


class SelectedSFTRosterTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self._enter_context(TemporaryDirectory()))
        self._enter_context(patch.dict(os.environ, {"NANOCHAT_BASE_DIR": str(self.root)}))
        files = self._enter_context(ExitStack())
        self._enter_context(patch("tasks.customjson.open", create=True,
                                  new=lambda *args, **kwargs: files.enter_context(open(*args, **kwargs))))  # noqa: SIM115
        self.originals = [doc for i in range(26)
                          if sft_partition(doc := _original(chr(97 + i), chr(65 + i))) == "train"]
        self.pins = {}
        self.train, self.val = {}, {}
        self._build("math", self.originals[:3], self.originals[4:7])
        self._build("code", self.originals[3:4], self.originals[7:8])
        self.mixture = "math:2,code:@1"
        self.manifest = self.root / "roster.json"

    def _enter_context(self, context):
        value = context.__enter__()
        self.addCleanup(context.__exit__, None, None, None)
        return value

    def _path(self, alias, split):
        return self.root / "data" / "sft" / alias / f"{split}.jsonl"

    def _build(self, alias, train, val):
        lane = self._path(alias, "train").parent
        lane.mkdir(parents=True, exist_ok=True)
        outputs = []
        for split, docs in (("train", train), ("val", val)):
            if docs:
                raw = b"".join(json.dumps(doc).encode() + b"\n" for doc in docs)
                self._path(alias, split).write_bytes(raw)
                outputs.append({"file": f"{split}.jsonl", "bytes": len(raw), "content_sha256": sha256(raw).hexdigest()})
        spec = {"dataset": alias}
        fingerprint_body = {"spec": spec, "version": PIPELINE_VERSION,
                                "outputs": [(item["file"], item["content_sha256"]) for item in outputs]}
        pin = sha256(json.dumps(fingerprint_body, sort_keys=True).encode()).hexdigest()
        (lane / "manifest.json").write_text(json.dumps({
            "name": alias, "kind": "sft", "pipeline_version": PIPELINE_VERSION, "fingerprint": pin, "spec": spec, "outputs": outputs,
            "counts": {"train": len(train), "val": len(val)},
        }), encoding="utf-8")
        self.train[alias], self.val[alias], self.pins[alias] = train, val, pin

    def _rows(self, *locators):
        return [[alias, ordinal, doc_key(self.train[alias][ordinal])] for alias, ordinal in locators]

    def _write_roster(self, rows, **overrides):
        raw = json.dumps({"schema_version": 1, "source_fingerprints": self.pins, "rows": rows} | overrides).encode()
        self.manifest.write_bytes(raw)
        return sha256(raw).hexdigest()

    def _resolve(self, digest, mixture=None):
        return build_sft_roster(mixture or self.mixture, path=self.manifest, expected_sha256=digest)

    def _preflight_cli(self, digest, output, *, include_path=True):
        argv = ["data_v1_sft", "--mixture", self.mixture, "--num-iterations", "2", "--max-seq-len", "6",
                "--device-batch-size", "1", "--batch-size", "2", "--world-size", "2", "--sft-exposure", str(output)]
        if include_path:
            argv += ["--sft-roster", str(self.manifest)]
        if digest is not None:
            argv += ["--sft-roster-sha256", digest]
        with patch("sys.argv", argv), patch("nanochat.tokenizer.get_tokenizer", _tokenizer):
            data_v1_sft.main()

    def _replay_training(self, dataset):
        rank_targets, summaries = [], []
        for rank in range(2):
            exposure = data_v1_sft.SFTExposure(dataset, seq_len=6, microbatch=1)
            stream = data_v1_sft.ExactSFTStream(
                dataset, _tokenizer(), seq_len=6, microbatch=1, rank=rank, world_size=2, accumulation=1,
                num_iterations=2, device="cpu", state=SFTPackingState(), exposure=exposure,
            )
            try:
                targets = []
                for step in range(2):
                    targets.append(stream.read_update(step)[0][1][0, -2].item())
                    exposure.pay_batch()
                rank_targets.append(targets)
                summaries.append(exposure.rank_summary())
            finally:
                stream.close()
        report = exposure.report(
            summaries, mode="training", mixture=self.mixture, data_seed=None,
            layout={"seq_len": 6, "microbatch": 1, "batch_size": 2, "world_size": 2, "accumulation": 1},
            requested_steps=2, completed_steps=2, source_fingerprints=dataset.source_fingerprints,
        )
        return rank_targets, report

    def test_pinned_selection_changes_paid_tokens_and_keeps_original_holdout(self):
        arms = (
            (("math", 2), ("code", 0), ("math", 0), ("math", 2)),
            (("math", 1), ("math", 2), ("math", 0), ("code", 0)),
        )
        receipts = []
        for index, arm in enumerate(arms):
            digest = self._write_roster(self._rows(*arm))
            dataset, validation, _ = self._resolve(digest)
            matched, validation_counts, missing = match_validation(dataset, validation, world_size=2)
            self.assertEqual(validation_counts, {"math": 3, "code": 1})
            self.assertEqual(missing, 0)
            self.assertCountEqual([matched[i] for i in range(len(matched))], self.val["math"] + self.val["code"])
            answer_token = [ord(self.train[alias][ordinal]["messages"][1]["content"]) for alias, ordinal in arm]
            targets, training_receipt = self._replay_training(dataset)
            self.assertEqual(targets, [answer_token[::2], answer_token[1::2]])
            output = self.root / f"paid-{index}.json"
            self._preflight_cli(digest, output)
            receipt = json.loads(output.read_text())
            self.assertEqual(receipt["sft_roster_sha256"], digest)
            self.assertEqual(training_receipt, receipt | {"mode": "training"})
            self.assertEqual(receipt["planned"]["lane_rows"], {"math": 3, "code": 1})
            self.assertEqual(receipt["consumed"]["lanes"]["math"]["repeated_conversations"], int(index == 0))
            receipts.append(receipt)
        for rank in ("0", "1"):
            self.assertNotEqual(*(r["consumed"]["paid_batch_sha256_by_rank"][rank] for r in receipts))

    def test_invalid_option_pair_and_roster_digest_do_not_train_default(self):
        valid = self._write_roster(self._rows(("math", 0), ("code", 0)))
        output = self.root / "unpaid.json"
        for digest, include_path, message in (
            (None, True, "must be supplied together"), (valid, False, "must be supplied together"),
            ("f" * 64, True, "SHA-256 differs"),
        ):
            with self.subTest(digest=digest, include_path=include_path), redirect_stderr(StringIO()) as error:
                with self.assertRaises(SystemExit):
                    self._preflight_cli(digest, output, include_path=include_path)
                self.assertIn(message, error.getvalue())
                self.assertFalse(output.exists())

    def test_strict_schema_and_canonical_row_links(self):
        good = self._rows(("math", 0), ("code", 0))
        for rows, overrides, message in (
            (good, {"schema_version": True}, "exact schema_version 1"),
            (good, {"contents": []}, "exact schema_version 1"),
            (good, {"source_fingerprints": {"math": self.pins["math"]}}, "fingerprint aliases"),
            (good, {"source_fingerprints": self.pins | {"math": "0" * 64}}, "pinned canonical fingerprint"),
            ([["other", 0, good[0][2]], good[1]], {}, "undeclared alias"),
            ([["math", True, good[0][2]], good[1]], {}, "Invalid SFT roster train locator"),
            ([["math", -1, good[0][2]], good[1]], {}, "train ordinal out of range"),
            ([["math", 3, good[0][2]], good[1]], {}, "train ordinal out of range"),
            ([["math", 0, doc_key(self.val["math"][0])], good[1]], {}, "stock document key differs"),
            ([good[0] + ["extra supplied text"], good[1]], {}, "Invalid SFT roster train locator"),
            ([good[0]] * 3 + [good[1]], {}, "declared repeat limit"),
            ([good[0]], {}, "exactly 1 distinct train rows"),
            ([good[0], good[1], good[1]], {}, "declared repeat limit"),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                self._resolve(self._write_roster(rows, **overrides))
        raw = self.manifest.read_bytes().replace(b'"schema_version": 1', b'"schema_version": 0, "schema_version": 1')
        self.manifest.write_bytes(raw)
        with self.assertRaisesRegex(ValueError, "duplicate object field"):
            self._resolve(sha256(raw).hexdigest())

    def test_manifest_pin_covers_tokenizing_bytes_not_just_stock_identity(self):
        before = self.train["math"][0]
        changed = _original(before["messages"][0]["content"] + " ", before["messages"][1]["content"])
        self.assertEqual(doc_key(changed), doc_key(before))
        digest = self._write_roster(self._rows(("math", 0), ("code", 0)))
        path = self._path("math", "train")
        path.write_bytes(path.read_bytes().replace(json.dumps(before).encode(), json.dumps(changed).encode(), 1))
        with self.assertRaisesRegex(ValueError, "train.jsonl content differs"):
            self._resolve(digest)

    def test_staff_and_reserved_family_training_locators_are_rejected(self):
        digest = self._write_roster(self._rows(("math", 0), ("code", 0)))
        with patch("scripts.data_v1_filters._staff_exclusions", return_value={doc_key(self.train["math"][0])}), self.assertRaisesRegex(ValueError, "staff_excluded original"):
            self._resolve(digest)
        reserved_prompt = next(f"holdout fixture {chr(i)}" for i in range(0x100, 0x500)
                               if sft_partition(_original(f"holdout fixture {chr(i)}", "held answer")) == "holdout")
        reserved_train = _original(reserved_prompt, "different original answer")
        self._build("math", [reserved_train], [_original(reserved_prompt, "held answer")])
        with self.assertRaisesRegex(ValueError, "holdout original"):
            self._resolve(self._write_roster(self._rows(("math", 0), ("code", 0))))

    def test_missing_fitted_holdout_does_not_use_training_proxy(self):
        self._build("unfitted", self.originals[:3], [])
        self.pins = {"unfitted": self.pins["unfitted"]}
        with self.assertRaisesRegex(ValueError, "no training-set proxy"):
            self._resolve(self._write_roster(self._rows(("unfitted", 1))), mixture="unfitted:@1")


if __name__ == "__main__":
    unittest.main()
