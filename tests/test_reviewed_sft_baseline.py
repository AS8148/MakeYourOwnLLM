import json
import os
import unittest
from collections import Counter
from contextlib import ExitStack, redirect_stdout
from hashlib import sha256
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from nanochat.datapipe import PIPELINE_VERSION, doc_key
from scripts.data_audit import reviewed_sft_baseline as baseline
from scripts.data_v1_filters import sft_partition
from scripts.sft_selected_roster import build_sft_roster
from tasks.eval_suite import render_python_math_question
from tasks.gsm8k import GSM8K


GSM, MBPP, TINY = "reviewed_gsm8k", "reviewed_mbpp", "reviewed_tinygsm"
META, MAGIC = "reviewed_metamath_price_inverse", "reviewed_magicoder_lifo"


def _document(question, answer):
    return {"messages": [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]}


def _tiny(question, expression):
    return _document(render_python_math_question(question), f"```python\ndef solution():\n    return {expression}\n```")


def _fixture(label, *, tiny=False, partition="train"):
    for codepoint in range(0x100, 0x500):
        question = f"{label} fixture {chr(codepoint)}"
        row = _tiny(question, 4) if tiny else _document(question, "fixture answer")
        if sft_partition(row) == partition:
            return row
    raise AssertionError(f"no fixture for {partition}")


class ReviewedSFTBaselineTest(unittest.TestCase):
    def setUp(self):
        scope = ExitStack()
        self.addCleanup(scope.close)
        scope.enter_context(patch.object(baseline, "_TINY_DISTINCT", 2))
        self.root = Path(scope.enter_context(TemporaryDirectory()))
        scope.enter_context(patch.dict(os.environ, {"NANOCHAT_BASE_DIR": str(self.root)}))
        handles = scope.enter_context(ExitStack())
        scope.enter_context(patch("tasks.customjson.open", create=True,
                                  new=lambda *args, **kwargs: handles.enter_context(open(*args, **kwargs))))
        self.specs = json.loads(baseline._CONFIG.read_text(encoding="utf-8"))["sft"]
        self.pins, self.train, self.val = {}, {}, {}
        self.plan = self.root / "final-plan.json"
        self._lane(GSM, [_fixture("unused GSM"), _fixture("selected GSM")], [_fixture("fitted GSM")])
        self._lane(MBPP, [_fixture("selected MBPP")], [_fixture("fitted MBPP")])
        self._lane(TINY, [_fixture(f"Tiny {letter}", tiny=True) for letter in "abc"], [_fixture("fitted Tiny", tiny=True)])
        self._lane(META, [_fixture("first Meta"), _fixture("second Meta")], [])
        self._lane(MAGIC, [_fixture("selected LIFO")], [])
        self.layout = [(TINY, 2), (GSM, 1), (META, 1), (MBPP, 0), (GSM, 1), (MAGIC, 0), (TINY, 0), (META, 0), (GSM, 1)]

    def _lane(self, alias, train, val, *, spec=None):
        root = self.root / "data" / "sft" / alias
        root.mkdir(parents=True, exist_ok=True)
        files = []
        for split, rows in (("train", train), ("val", val)):
            if not rows:
                continue
            content = "".join(json.dumps(row) + "\n" for row in rows).encode()
            name = f"{split}.jsonl"
            (root / name).write_bytes(content)
            files.append(dict(file=name, bytes=len(content), content_sha256=sha256(content).hexdigest()))
        spec = self.specs[alias] if spec is None else spec
        body = dict(spec=spec, version=PIPELINE_VERSION, outputs=[(o["file"], o["content_sha256"]) for o in files])
        pin = sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()
        manifest = dict(name=alias, kind="sft", pipeline_version=PIPELINE_VERSION, spec=spec, fingerprint=pin, outputs=files)
        (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        self.pins[alias], self.train[alias], self.val[alias] = pin, train, val

    def _rows(self):
        return [[alias, doc_key(self.train[alias][ordinal])] for alias, ordinal in self.layout]

    def _freeze(self, rows=None, **overrides):
        rows = self._rows() if rows is None else rows
        plan = dict(schema_version=1, source_fingerprints=self.pins,
                    distinct_rows=dict(Counter(alias for alias, _ in set(map(tuple, rows)))), rows=rows) | overrides
        raw = json.dumps(plan).encode()
        self.plan.write_bytes(raw)
        return sha256(raw).hexdigest()

    def test_cli_outputs_native_roster_with_exact_final_counts_and_order(self):
        pin = self._freeze()
        output = self.root / "roster.json"
        argv = ["baseline", "--plan", str(self.plan), "--plan-sha256", pin, "--out", str(output)]
        with patch("sys.argv", argv), redirect_stdout(StringIO()) as stream:
            baseline.main()
        receipt = json.loads(stream.getvalue())
        mixture = receipt["mixture"]
        self.assertEqual(mixture, f"{GSM}:3,{MBPP}:1,{TINY}:@2,{META}:@2,{MAGIC}:@1")
        raw = output.read_bytes()
        document = json.loads(raw)
        self.assertEqual(document["rows"], [[alias, ordinal, doc_key(self.train[alias][ordinal])]
                                             for alias, ordinal in self.layout])
        selected, validation, _ = build_sft_roster(mixture, path=output, expected_sha256=receipt["sft_roster_sha256"])
        self.assertEqual([selected[i] for i in range(len(selected))], [self.train[a][i] for a, i in self.layout])
        self.assertCountEqual([validation[i] for i in range(len(validation))], sum(self.val.values(), []))

    def test_wrong_alias_ambiguous_key_and_built_fingerprint_fail(self):
        wrong_source = self._rows()
        wrong_source[3][1] = doc_key(self.train[TINY][1])  # A real original, but in the wrong source.
        with self.assertRaisesRegex(ValueError, "absent from declared canonical train alias"):
            baseline.resolve_reviewed_sft_baseline(self.plan, expected_sha256=self._freeze(wrong_source))
        with self.assertRaisesRegex(ValueError, "pinned canonical fingerprint"):
            baseline.resolve_reviewed_sft_baseline(self.plan, expected_sha256=self._freeze(
                source_fingerprints=self.pins | {TINY: "0" * 64}))
        self._lane(TINY, self.train[TINY] + [self.train[TINY][2]], self.val[TINY])
        with self.assertRaisesRegex(ValueError, "Ambiguous frozen train key"):
            baseline.resolve_reviewed_sft_baseline(self.plan, expected_sha256=self._freeze())

    def test_fitted_holdout_never_pairs_even_with_train_mirror(self):
        val_only = self._rows()
        val_only[0][1] = doc_key(self.val[TINY][0])
        with self.assertRaisesRegex(ValueError, "belongs to fitted holdout"):
            baseline.resolve_reviewed_sft_baseline(self.plan, expected_sha256=self._freeze(val_only))
        self._lane(MBPP, self.train[MBPP], self.val[MBPP] + [self.train[TINY][2]])
        with self.assertRaisesRegex(ValueError, "belongs to fitted holdout"):
            baseline.resolve_reviewed_sft_baseline(self.plan, expected_sha256=self._freeze())

    def test_external_reservation_and_post_fit_proofs_still_gate_train(self):
        original = self.train[TINY]
        for substitute, error in (
            (_fixture("external", tiny=True, partition="holdout"), "holdout original"),
            (_tiny("There are 3 consecutive odd numbers with a sum of -3. Find the largest number?", -1),
             "explicit_parity_endpoint"),
        ):
            self._lane(TINY, original[:2] + [substitute], self.val[TINY])
            with self.subTest(error=error), self.assertRaisesRegex(ValueError, error):
                baseline.resolve_reviewed_sft_baseline(self.plan, expected_sha256=self._freeze())
        self._lane(TINY, original, self.val[TINY])
        source = {"question": "What is the total?", "answer": "The step gives 8 x 4 = <<7*4=28>>28.\n#### 53"}
        contradiction = GSM8K.get_example(SimpleNamespace(ds=[source]), 0)
        self._lane(GSM, self.train[GSM][:1] + [contradiction], self.val[GSM])
        with self.assertRaisesRegex(ValueError, "gsm_same_context_contradiction"):
            baseline.resolve_reviewed_sft_baseline(self.plan, expected_sha256=self._freeze())

    def test_plan_digest_repeat_counts_and_catalog_spec_are_not_inferred(self):
        self._freeze()
        with self.assertRaisesRegex(ValueError, "plan SHA-256 mismatch"):
            baseline.resolve_reviewed_sft_baseline(self.plan, expected_sha256="0" * 64)
        with self.assertRaisesRegex(ValueError, "exactly 3 occurrence"):
            baseline.resolve_reviewed_sft_baseline(self.plan, expected_sha256=self._freeze(self._rows()[:-1]))
        with self.assertRaisesRegex(ValueError, "distinct count differs"):
            baseline.resolve_reviewed_sft_baseline(self.plan, expected_sha256=self._freeze(distinct_rows={
                GSM: 1, MBPP: 1, TINY: 2, META: 3, MAGIC: 1}))
        self._lane(GSM, self.train[GSM], self.val[GSM], spec={"registry": "gsm8k", "filter": "placeholder:unreviewed"})
        with self.assertRaisesRegex(ValueError, "no substitute"):
            baseline.resolve_reviewed_sft_baseline(self.plan, expected_sha256=self._freeze())

    def test_an_earlier_tinygsm_dose_cannot_activate_as_the_reviewed_recipe(self):
        rows = self._rows() + [[TINY, doc_key(self.train[TINY][1])]]
        with self.assertRaisesRegex(ValueError, "requires exactly 2 distinct TinyGSM originals"):
            baseline.resolve_reviewed_sft_baseline(self.plan, expected_sha256=self._freeze(rows))


if __name__ == "__main__":
    unittest.main()
