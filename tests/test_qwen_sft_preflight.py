"""The fixture exercises native bytes, ordinal joins, publisher formatting and stock rendering."""

import json
import pickle
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import tiktoken

from nanochat.datapipe import PIPELINE_VERSION, doc_key
from nanochat.tokenizer import SPECIAL_TOKENS
from scripts.data_audit import qwen_sft_preflight as preflight
from scripts.data_v1_filters import problem_family, sft_partition
from tasks.tinygsm import TinyGSM

TINY, GSM = "reviewed_tinygsm", "reviewed_gsm8k"
QUESTION = "Ari started with a secret number and accidentally omitted the rest of the calculation. What number did Ari end with?"
CONTROL = "The sum of three consecutive even integers is 12. What is the largest of the integers?"


def _hash(raw):
    return sha256(raw).hexdigest()


def _json_file(path, value):
    raw = json.dumps(value, sort_keys=True).encode()
    path.write_bytes(raw)
    return _hash(raw)


def _family(question):
    return _hash(problem_family(question).encode())


def _tiny_docs(raw):
    table = pa.table({"question": [q for q, _ in raw], "code": [source for _, source in raw]})
    task = TinyGSM.__new__(TinyGSM)
    task.table = table
    return table, [task.get_example(i) for i in range(len(table))]


def _chat(q):
    return {"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": "Worked answer."}]}


def _code(expression):
    return f"def simple_math_problem():\n    return {expression}"


def _train_question_and_doc(prefix):
    # Keep small fixture inputs valid even when a family is stock-reserved.
    for ending in ("basket", "box", "cart", "store", "hall"):
        question = f"{prefix} {ending}?"
        doc = _chat(question)
        if sft_partition(doc) == "train":
            return question, doc
    raise AssertionError("fixture needs a nonreserved family")


class QwenPreflightTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.config = self.base / "configs" / "data"
        self.config.mkdir(parents=True)
        self.specs = json.loads((preflight.ROOT / "configs/data/reviewed_sft.json").read_bytes())["sft"]
        _json_file(self.config / "reviewed_sft.json", {"sft": self.specs})
        tokenizer = self.base / "tokenizer" / "tokenizer.pkl"
        tokenizer.parent.mkdir()
        encoding = tiktoken.Encoding(name="qwen-preflight-fixture", pat_str=r"(?s).",
                                     mergeable_ranks={bytes([i]): i for i in range(256)},
                                     special_tokens={token: i for i, token in enumerate(SPECIAL_TOKENS, 256)})
        tokenizer.write_bytes(pickle.dumps(encoding))
        self.token_pin = _hash(tokenizer.read_bytes())
        self.shard = self.base / "task_data" / "TinyGSM--TinyGSM" / "00000.parquet"
        self.shard.parent.mkdir(parents=True)
        self.baseline, self.proposals, self.hold = (self.base / f"{name}.json" for name in ("baseline", "proposals", "hold"))
        self.gsm_question, self.gsm_doc = _train_question_and_doc("How many apples belong to the red")

    def _manifest(self, alias, train, val):
        root = self.base / "data" / "sft" / alias
        root.mkdir(parents=True, exist_ok=True)
        outputs = []
        for split, documents in (("train", train), ("val", val)):
            name = f"{split}.jsonl"
            raw = b"".join(json.dumps(doc).encode() + b"\n" for doc in documents)
            (root / name).write_bytes(raw)
            outputs.append({"file": name, "bytes": len(raw), "content_sha256": _hash(raw)})
        spec = self.specs[alias]
        pin = _hash(json.dumps({"spec": spec, "version": PIPELINE_VERSION,
                               "outputs": [(o["file"], o["content_sha256"]) for o in outputs]}, sort_keys=True).encode())
        _json_file(root / "manifest.json", {"name": alias, "kind": "sft", "spec": spec, "fingerprint": pin,
                                            "pipeline_version": PIPELINE_VERSION, "outputs": outputs,
                                            "counts": {"train": len(train), "val": len(val)}})
        return pin

    def _case(self, *, reserve="4 + 6", built_reserve=None, held_question=None, held_family=None, val_question=None,
              wrong_ordinal=False, incumbent_question=QUESTION, incumbent="4 + 4", reserve_question=None, unit=None,
              propose=True):
        if reserve_question is None:
            reserve_question = incumbent_question
        physical = [(f"\t{incumbent_question}\n", _code(incumbent)), (CONTROL, _code("int('6')")),
                    (reserve_question, _code(reserve))]
        table, (incumbent, control, official_reserve) = _tiny_docs(physical)
        pq.write_table(table, self.shard, row_group_size=1)
        lock_pin = _json_file(self.config / "focused.lock.json", {
            "tokenizer_sha256": self.token_pin,
            "raw_inputs": {"sft": {"tinygsm": {"train": [{"file": self.shard.name, "sha256": _hash(self.shard.read_bytes())}]}}},
        })
        candidate = official_reserve if built_reserve is None else _tiny_docs([(reserve_question, _code(built_reserve))])[1][0]
        val_doc = _tiny_docs([(val_question or "What is the value of a red ticket?", _code("13"))])[1][0]
        # Physical publisher row 2 is native train row 0; publisher order is not a train locator.
        tiny_pin = self._manifest(TINY, [candidate, incumbent, control], [val_doc])
        gsm_pin = self._manifest(GSM, [self.gsm_doc], [_chat("What is the color of the validation boat?")])
        baseline_pin = _json_file(self.baseline, {"schema_version": 1, "source_fingerprints": {TINY: tiny_pin, GSM: gsm_pin},
                                            "rows": [[GSM, 0, doc_key(self.gsm_doc)], [TINY, 1, doc_key(incumbent)],
                                                     [GSM, 0, doc_key(self.gsm_doc)]]})
        choices = [{"slot": 1, "incumbent_unit": unit, "reserve": [TINY, int(wrong_ordinal), doc_key(candidate)],
                    "reserve_unit": unit}] if propose else []
        proposal_pin = _json_file(self.proposals, {"schema_version": 1, "controls": [[TINY, 2, doc_key(control)]],
                                                  "choices": choices})
        held_pin = _json_file(self.hold, {"layout": "independent-fitted-layout", "held_exact_prompt": [
            _hash((held_question or "Another independent validation prompt").encode())], "held_families": [
            _family(held_family or "An unrelated held lexical family")]})
        with patch.multiple(preflight, ROOT=self.base, focused_lock_sha256=lambda: lock_pin):
            data, receipt = preflight.build(self.base, self.baseline, baseline_pin, self.proposals, proposal_pin,
                                            [("independent-fitted-layout", self.hold, held_pin)])
        return json.loads(data), json.loads(receipt), data

    def test_joins_exact_native_occurrence_and_publisher_original(self):
        pending, receipt, data = self._case()
        choice, = pending["choices"]
        self.assertEqual(choice["incumbent"]["question"], QUESTION)
        self.assertEqual(choice["incumbent"]["return_views"], ["8", "8"])
        self.assertEqual(choice["reserve"]["return_views"], ["10", "10"])
        self.assertEqual(pending["paid_families"][_family(self.gsm_question)], 2)
        self.assertEqual(pending["controls"][0]["expected"], "6")
        self.assertEqual(receipt["preflight_sha256"], _hash(data))
        joins = {(alias, native): publisher for alias, native, _, publisher in receipt["publisher_joins"]}
        self.assertEqual(joins[TINY, 0], 2)
        with self.assertRaisesRegex(ValueError, "ordinal|stock document key"):
            self._case(wrong_ordinal=True)
        with self.assertRaisesRegex(ValueError, "exactly join the pinned publisher"):
            self._case(built_reserve="4  + 6")  # Same stock key, different original bytes.

    def test_ignores_neither_precommitted_holdings_nor_native_validation(self):
        for change, reason in (({"held_question": QUESTION}, "held question"),
                               ({"held_family": QUESTION}, "held question family"),
                               ({"val_question": QUESTION}, "held question family")):
            with self.subTest(change=change), self.assertRaisesRegex(ValueError, reason):
                self._case(**change)

    def test_rejects_a_reserved_family_even_when_in_native_bytes(self):
        for i in range(256):
            suffix = chr(65 + i // 26) + chr(65 + i % 26)
            question = f"What number is hidden under the {suffix} cover?"
            if sft_partition(_chat(question)) == "holdout":
                break
        else:
            self.fail("fixture needs a reserved family")
        with self.assertRaisesRegex(ValueError, "holdout original is not eligible train"):
            self._case(reserve_question=question)

    def test_exact_fit_rejects_equal_length_different_operation(self):
        with self.assertRaisesRegex(ValueError, "changes exact extent, mask, or program profile"):
            self._case(reserve="4 * 6")

    def test_pi_only_blocks_pending_comparison_not_baseline_membership(self):
        for label in ("Garden", "Workshop", "Museum", "Studio"):
            question = f"{label} problem: A circle has a diameter of 16 cm. What is its area in square cm?"
            if sft_partition(_chat(question)) == "train":
                break
        else:
            self.fail("fixture needs a nonreserved circular family")
        options = {"incumbent_question": question, "incumbent": "64 * 3.1400", "reserve": "64 * 3.1416", "unit": "square cm"}
        with self.assertRaisesRegex(ValueError, "unbound pi approximation"):
            self._case(**options)
        pending, _, _ = self._case(propose=False, **options)
        self.assertEqual(pending["paid_families"][_family(question)], 1)

    def test_pi_guard_distinguishes_conventions_and_unrelated_dimensions(self):
        cases = (
            ("A sphere has radius 2 cm. What is its volume in cubic cm?", True),
            ("A circle's circumference is 32 cm. What is its diameter?", True),
            ("A circle has radius 8 cm. What is its area in terms of π?", True),
            ("A circle has radius 8 cm. What is its area? Give a decimal approximation.", True),
            ("A circle has radius 8 cm. What is its area? Use pi = 3.14. Round your answer.", True),
            ("A circle has radius 8 cm. What is its area? Use pi = 3.14 or 22/7.", True),
            ("A circle has radius 8 cm. What is its circumference? Use 22/7 for pi.", False),
            ("Using π = 3.14, what is the area of a circle with radius 8 cm?", False),
            ("A circle has radius 8 cm. What is its area? Round your answer to two decimal places.", False),
            ("A circle has radius 8 cm. What is its area? Give your answer to three significant figures.", False),
            ("A circle has a radius of 8 cm. What is its diameter in cm?", False),
            ("A square has a perimeter of 16 cm. A circle has diameter 8 cm. What is the radius of the circle?", False),
            ("A circle has radius 8 cm. A square has side 6 cm. What is the perimeter of the square?", False),
            ("A circle has radius 8 cm. A square has side 6 cm. What is the square's perimeter?", False),
            ("A circular pool is near a square patio. What is the distance around the square?", False),
            ("A rectangle has length 6 cm and width 8 cm. What is the distance around it?", False),
        )
        for text, abstain in cases:
            with self.subTest(question=text):
                self.assertEqual(preflight._unbound_pi_comparison(text), abstain)


if __name__ == "__main__":
    unittest.main()
