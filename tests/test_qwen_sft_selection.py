import contextlib
import io
import json
import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from nanochat.datapipe import PIPELINE_VERSION, doc_key
from scripts.data_audit import qwen_sft_selection as selection
from scripts.data_audit.built import _fingerprint
from scripts.data_audit.qwen_selection_worker import Case, Receipt
from tasks.eval_suite import render_python_math_question


def pin(data):
    return sha256(data).hexdigest()


def write_json(path, data):
    content = (json.dumps(data, indent=2) + "\n").encode()
    path.write_bytes(content)
    return pin(content)


def doc(question, value):
    return {"messages": [{"role": "user", "content": render_python_math_question(question)},
                         {"role": "assistant", "content": f"```python\ndef solution():\n    return {value}\n```"}]}


class QwenSFTSelectionTest(unittest.TestCase):
    def setUp(self):
        self.sandbox = TemporaryDirectory()
        self.addCleanup(self.sandbox.cleanup)
        self.root = Path(self.sandbox.name)
        self.built = self.root / "sft"
        self.baseline = self.root / "baseline.json"
        self.preflight = self.root / "preflight.json"
        self.queue = self.root / "queue.jsonl"
        self.scores = self.root / "scores.jsonl"
        self.roster = self.root / "order.json"
        self.receipt = self.root / "policy-receipt.json"
        self.same = "Kim has nine marbles. How many marbles does Kim have?"
        self.cross_a = "Lee has six apples. How many apples does Lee have?"
        self.cross_b = "Ira has four books. How many books does Ira have?"
        self.control_q = "Zoe has two keys. How many keys does Zoe have?"
        self.control_outputs = {self.control_q: ("2", "keys")}
        for i, actor in enumerate(["Abe", "Ben", "Cal", "Dot", "Eli", "Flo", "Gus", "Hal", "Ina", "Jay", "Kay", "Lou", "Mel", "Ned", "Ora", "Pat", "Ray", "Sam", "Ted", "Val", "Wes"], start=3):
            self.control_outputs[f"{actor} has {i} keys. How many keys does {actor} have?"] = (str(i), "keys")
        native = {"messages": [{"role": "user", "content": "Constant control."}, {"role": "assistant", "content": "1"}]}
        a = [doc(self.same, 3), doc(self.cross_a, 1),
             *(doc(question, value) for question, (value, _) in self.control_outputs.items())]
        b = [doc(self.same, 9), doc(self.cross_b, 4)]
        sources = {"gsm-native": ("gsm8k", [native]), "tiny-paid": ("tinygsm", a), "tiny-reserve": ("tinygsm", b)}
        self.fingerprints = {}
        for alias, (registry, rows) in sources.items():
            lane = self.built / alias
            lane.mkdir(parents=True)
            train = ("\n\n".join(map(json.dumps, rows)) + "\n").encode()
            (lane / "train.jsonl").write_bytes(train)
            spec = {"registry": registry}
            train_pin = pin(train)
            self.fingerprints[alias] = _fingerprint(spec, PIPELINE_VERSION, {"train.jsonl": train_pin})
            write_json(lane / "manifest.json", {
                "name": alias, "kind": "sft", "pipeline_version": PIPELINE_VERSION, "spec": spec,
                "outputs": [{"file": "train.jsonl", "bytes": len(train), "content_sha256": train_pin}],
                "fingerprint": self.fingerprints[alias],
            })
        gsm = ["gsm-native", 0, doc_key(native)]
        self.base_data = {"schema_version": 1, "source_fingerprints": self.fingerprints,
                          "rows": [gsm, ["tiny-paid", 0, doc_key(a[0])], gsm, ["tiny-paid", 1, doc_key(a[1])]]}
        self.base_pin = write_json(self.baseline, self.base_data)

        def ref(alias, ordinal, row, question, family, unit, answer):
            return {"row": [alias, ordinal, doc_key(row)], "question": question, "family": pin(family.encode()), "unit": unit,
                    "return_views": [answer, answer + ".0"], "extent": 77, "mask_sha256": "a" * 64, "profile_sha256": "b" * 64}
        incumbent = ref("tiny-paid", 0, a[0], self.same, "same", "marbles", "3")
        alternate = ref("tiny-reserve", 0, b[0], self.same, "same", "marbles", "9")
        donor = ref("tiny-paid", 1, a[1], self.cross_a, "apples", "apples", "1")
        reserve = ref("tiny-reserve", 1, b[1], self.cross_b, "books", "books", "4")
        self.cross_choice = {"slot": 3, "incumbent": donor, "reserve": reserve}
        self.preflight_data = {"schema_version": 1, "baseline_sha256": self.base_pin,
                               "tinygsm_train_aliases": ["tiny-paid", "tiny-reserve"],
                               "paid_families": {incumbent["family"]: 1, donor["family"]: 1},
                               "held_families": [], "held_question_sha256": [],
                               "choices": [{"slot": 1, "incumbent": incumbent, "reserve": alternate}],
                               "controls": [{"row": ["tiny-paid", i, doc_key(a[i])], "question": question,
                                             "family": pin(question.encode()), "expected": value, "unit": unit}
                                            for i, (question, (value, unit)) in enumerate(self.control_outputs.items(), start=2)]}
        self.preflight_pin = write_json(self.preflight, self.preflight_data)

    def arguments(self, command):
        shared = ["--baseline", str(self.baseline), "--baseline-sha256", self.base_pin,
                  "--preflight", str(self.preflight), "--preflight-sha256", self.preflight_pin,
                  "--sft-root", str(self.built), "--queue", str(self.queue)]
        if command == "queue":
            return [command, *shared]
        return [command, *shared, "--queue-sha256", pin(self.queue.read_bytes()), "--scores", str(self.scores),
                "--scores-sha256", pin(self.scores.read_bytes()), "--out-roster", str(self.roster),
                "--out-receipt", str(self.receipt)]

    def worker_evidence(self, change=None):
        queue = self.queue.read_bytes()
        lines = queue.splitlines(keepends=True)
        records = [json.loads(x) for x in lines]
        outputs = {self.same: ("9", "MARBLES"), self.cross_a: ("6", "apples"),
                   self.cross_b: ("4", "books"), **self.control_outputs}
        cases = {r["id"]: Case(**r, row_sha256=pin(line)) for line, r in zip(lines, records, strict=True)}
        manifest = {"schema": "qwen-selection-v1", "queue_sha256": pin(queue), "case_count": len(cases)}
        with self.scores.open("w+b") as stream:
            receipt = Receipt(stream, manifest, cases)
            for case in cases.values():
                question, = (q for q in outputs if case.prompt.endswith(q))
                answer, unit = outputs[question]
                identity = receipt.identity(case)
                result = {"event": "complete", **identity, "status": "scored", "reason": None,
                          "score": {"answer": answer, "unit": unit}, "usage": None}
                result = change(question, case.mode, result) if change else result
                if result is None or result["event"] != "skip":
                    receipt.append({"event": "submit", **identity, "reserved_prompt_tokens": 42,
                                    "reserved_completion_tokens": case.max_completion_tokens})
                if result is not None:
                    receipt.append(result)
        return records

    def test_real_worker_receipt_elects_exact_loader_ordinals_and_preserves_native_copies(self):
        selection.main(self.arguments("queue"))
        queued = self.worker_evidence()
        self.assertEqual(len(queued), 46)  # 22 control questions and one sibling choice
        self.assertEqual(len({x["id"] for x in queued}), 46)
        for row in queued:
            self.assertNotIn("tiny-reserve", row["prompt"])
            self.assertNotIn("return 9", row["prompt"])
        selection.main(self.arguments("elect"))
        actual = json.loads(self.roster.read_bytes())
        expected = self.base_data["rows"].copy()
        expected[1] = self.preflight_data["choices"][0]["reserve"]["row"]
        self.assertEqual(actual, {**self.base_data, "rows": expected})
        self.assertEqual(json.loads(self.receipt.read_bytes())["accepted_replacements"], 1)

    def test_thirteen_usable_controls_preserve_exact_baseline_bytes(self):
        abstain = set(list(self.control_outputs)[13:])
        selection.main(self.arguments("queue"))
        self.worker_evidence(lambda q, m, x: dict(x, status="abstained", score=None) if q in abstain else x)
        selection.main(self.arguments("elect"))
        self.assertEqual(self.roster.read_bytes(), self.baseline.read_bytes())

    def test_ambiguous_unit_does_not_pay_reserve(self):
        selection.main(self.arguments("queue"))
        self.worker_evidence(lambda q, m, x: dict(x, score={"answer": "9", "unit": "marbles or stones"})
                             if q == self.same else x)
        selection.main(self.arguments("elect"))
        self.assertEqual(self.roster.read_bytes(), self.baseline.read_bytes())

    def test_single_clipped_reply_does_not_pay_reserve(self):
        selection.main(self.arguments("queue"))
        self.worker_evidence(lambda q, m, x: dict(x, status="unusable", reason="length", score=None)
                             if q == self.same and m == selection.MODES[1] else x)
        selection.main(self.arguments("elect"))
        self.assertEqual(self.roster.read_bytes(), self.baseline.read_bytes())

    def test_fourteen_usable_controls_allow_election_despite_explicit_skips(self):
        skipped = set(list(self.control_outputs)[14:])
        selection.main(self.arguments("queue"))
        self.worker_evidence(lambda q, m, x: dict(x, event="skip", status="unusable", reason="prompt_cap", score=None)
                             if q in skipped else x)
        selection.main(self.arguments("elect"))
        expected = self.base_data["rows"].copy()
        expected[1] = self.preflight_data["choices"][0]["reserve"]["row"]
        self.assertEqual(json.loads(self.roster.read_bytes())["rows"], expected)

    def test_missing_completion_fails_closed_even_if_other_choices_agree(self):
        selection.main(self.arguments("queue"))
        self.worker_evidence(lambda q, m, x: None if q == self.same and m == selection.MODES[1] else x)
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            selection.main(self.arguments("elect"))
        self.assertIn("lacks an expected completion", err.getvalue())
        self.assertFalse(self.roster.exists())

    def test_total_deadline_completion_does_not_elect_earlier_prefix(self):
        selection.main(self.arguments("queue"))
        self.worker_evidence(lambda q, m, x: dict(x, status="unusable", reason="deadline", score=None)
                             if q == self.same and m == selection.MODES[1] else x)
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            selection.main(self.arguments("elect"))
        self.assertIn("freeze a separate tranche", err.getvalue())
        self.assertFalse(self.roster.exists())

    def test_changed_train_bytes_are_rejected_even_if_stock_key_and_size_match(self):
        path = self.built / "tiny-reserve" / "train.jsonl"
        original = path.read_bytes()
        changed = original.replace(b'"role": "user"', b'"role" :"user"', 1)
        self.assertNotEqual(changed, original)
        self.assertEqual(len(changed), len(original))
        path.write_bytes(changed)
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            selection.main(self.arguments("queue"))
        self.assertIn("train size or SHA-256 mismatch", err.getvalue())
        self.assertFalse(self.queue.exists())

    def test_repinning_preflight_cannot_score_a_different_raw_question(self):
        choice = self.preflight_data["choices"][0]
        choice["incumbent"]["question"] = choice["reserve"]["question"] = "How many maps does Sal own?"
        self.preflight_pin = write_json(self.preflight, self.preflight_data)
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            selection.main(self.arguments("queue"))
        self.assertIn("raw question does not match built TinyGSM train row", err.getvalue())
        self.assertFalse(self.queue.exists())

    def test_held_control_rejected_before_a_queue_is_written(self):
        self.preflight_data["held_question_sha256"] = [pin(self.control_q.encode())]
        self.preflight_pin = write_json(self.preflight, self.preflight_data)
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            selection.main(self.arguments("queue"))
        self.assertIn("held question", err.getvalue())
        self.assertFalse(self.queue.exists())

    def test_repinning_wrong_reserve_ordinal_cannot_change_the_source_reference(self):
        self.preflight_data["choices"][0]["reserve"]["row"][1] = 6
        self.preflight_pin = write_json(self.preflight, self.preflight_data)
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            selection.main(self.arguments("queue"))
        self.assertIn("ordinal is outside", err.getvalue())
        self.assertFalse(self.queue.exists())

    def test_wrong_request_scope_never_elects_a_choice(self):
        selection.main(self.arguments("queue"))
        self.worker_evidence(lambda q, m, x: dict(x, mode="different-protocol") if q == self.same else x)
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            selection.main(self.arguments("elect"))
        self.assertIn("mismatched worker event", err.getvalue())
        self.assertFalse(self.roster.exists())

    def test_one_wrong_control_blocks_election_even_with_twenty_one_correct(self):
        selection.main(self.arguments("queue"))
        self.worker_evidence(lambda q, m, x: dict(x, score={"answer": "9", "unit": "keys"})
                             if q == self.control_q else x)
        selection.main(self.arguments("elect"))
        self.assertEqual(self.roster.read_bytes(), self.baseline.read_bytes())

    def test_available_controls_do_not_silently_reduce_the_frozen_plan(self):
        self.preflight_data["controls"] = self.preflight_data["controls"][:6]
        self.preflight_pin = write_json(self.preflight, self.preflight_data)
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            selection.main(self.arguments("queue"))
        self.assertIn("requires 14–22 frozen nonheld controls", err.getvalue())
        self.assertFalse(self.queue.exists())

    def test_freezing_fourteen_nonheld_controls_needs_no_padding(self):
        self.preflight_data["controls"] = self.preflight_data["controls"][:14]
        self.preflight_pin = write_json(self.preflight, self.preflight_data)
        selection.main(self.arguments("queue"))
        self.assertEqual(len(self.worker_evidence()), 30)
        selection.main(self.arguments("elect"))
        receipt = json.loads(self.receipt.read_bytes())
        self.assertEqual(receipt["control_outcomes"], {"right": 14})
        self.assertEqual(receipt["accepted_replacements"], 1)

    def test_more_than_twenty_two_controls_is_outside_frozen_run_cap(self):
        reserve = self.cross_choice["reserve"]
        self.preflight_data["controls"].append({k: reserve[k] for k in ("row", "question", "family", "unit")}
                                               | {"expected": reserve["return_views"][0]})
        self.preflight_pin = write_json(self.preflight, self.preflight_data)
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            selection.main(self.arguments("queue"))
        self.assertIn("requires 14–22 frozen nonheld controls", err.getvalue())
        self.assertFalse(self.queue.exists())

    def test_cross_question_election_is_available_in_memory_not_under_the_cli_narrow_gate(self):
        self.preflight_data["choices"].append(self.cross_choice)
        self.preflight_pin = write_json(self.preflight, self.preflight_data)
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            selection.main(self.arguments("queue"))
        self.assertIn("separately frozen stratum policy", err.getvalue())
        self.assertFalse(self.queue.exists())
        staged = selection.load_selection(self.baseline, self.base_pin, self.preflight, self.preflight_pin)
        queue = selection.queue_bytes(staged)
        self.queue.write_bytes(queue)
        self.worker_evidence()
        scores = selection.verified_scores(queue, self.scores.read_bytes(), pin(queue))
        with contextlib.redirect_stderr(io.StringIO()) as err, self.assertRaises(SystemExit):
            selection.main(self.arguments("elect"))
        self.assertIn("separately frozen stratum policy", err.getvalue())
        self.assertFalse(self.roster.exists())
        order, _ = selection.elect(staged, scores, minimum_usable_controls=14)
        self.assertEqual(order["rows"][3], self.cross_choice["reserve"]["row"])

    def test_normalizing_safe_unit_words_does_not_alias_symbols_or_convert_units(self):
        self.assertEqual(selection._score_value({"answer": "9", "unit": "Square  Meters"}, "square meters"), 9)
        self.assertIsNone(selection._score_value({"answer": "9", "unit": "MW"}, "mW"))
        self.assertIsNone(selection._score_value({"answer": "9", "unit": "centimeters"}, "meters"))
