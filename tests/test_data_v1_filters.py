from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tiktoken import Encoding

from nanochat.datapipe import doc_key, load_filter
from nanochat.tokenizer import RustBPETokenizer, SPECIAL_TOKENS, SPLIT_PATTERN
from scripts import data_v1_filters as filters
from tasks.eval_suite import render_mbpp_question, render_python_math_question


ROOT = Path(__file__).resolve().parents[1]


def conversation(question, answer):
    return {"messages": [{"role": "user", "content": question}, {"role": "assistant", "content": answer}]}


def sample_question(partition, template):
    # Vary lexical identity, not the quantity slots that are intentionally grouped.
    for i in range(1000):
        prompt = template.format(suffix=f"case_{i}")
        if filters.sft_partition(conversation(prompt, "reference")) == partition:
            return prompt
    raise AssertionError(f"fixture did not find a {partition} family")


def call(expression, result):
    return [{"type": "python", "text": expression}, {"type": "python_output", "text": result}]


def fence(code):
    return f"```python\n{code}\n```"


def fixture_tokenizer():
    ranks = {bytes([i]): i for i in range(256)}
    ranks["µ".encode()] = 256
    specials = {token: i for i, token in enumerate(SPECIAL_TOKENS, start=len(ranks))}
    return RustBPETokenizer(Encoding(name="test_data_v1", pat_str=SPLIT_PATTERN,
                                    mergeable_ranks=ranks, special_tokens=specials), SPECIAL_TOKENS[0])


def write_training_lane(cache, kind, alias, docs):
    root = cache / "data" / kind / alias
    root.mkdir(parents=True, exist_ok=True)
    raw = "".join(json.dumps(doc) + "\n" for doc in docs).encode()
    digest = sha256(raw).hexdigest()
    (root / "train.jsonl").write_bytes(raw)
    (root / "manifest.json").write_text(json.dumps({
        "kind": kind, "name": alias, "fingerprint": f"fixture-{alias}", "counts": {"train": len(docs)},
        "outputs": [{"file": "train.jsonl", "content_sha256": digest}],
    }))


class DataV1FiltersTests(unittest.TestCase):
    def test_fineweb_exact_control_and_catalog_predicates_load(self):
        baseline = json.loads((ROOT / "configs/data/baseline.json").read_text())
        v1 = json.loads((ROOT / "configs/data/data_v1.json").read_text())
        self.assertEqual(v1["pretrain"]["fineweb"], baseline["pretrain"]["fineweb"])
        for spec in (*v1["pretrain"].values(), *v1["sft"].values()):
            self.assertNotIn("max_docs", spec)
            if "filter" in spec:
                self.assertTrue(callable(load_filter(spec["filter"])))
        self.assertEqual({k: v for k, v in v1["pretrain"]["v1_code_parse"].items() if k != "filter"},
                         v1["pretrain"]["v1_code_broad"])

    def test_code_parse_without_running_imports_or_module_body(self):
        self.assertTrue(filters.keep_code_parse("import unavailable_package\nraise RuntimeError('not run')", {}))
        self.assertFalse(filters.keep_code_parse("print 'Python 2'", {}))
        self.assertFalse(filters.keep_code_parse("def broken(:\n    pass", {}))

    def test_shared_holdout_groups_wrappers_quantity_slots_and_actor_references(self):
        q = sample_question("holdout", "Ava has 4 crates. Ava bought 2 more. How many crates? {suffix}")
        variant = q.replace("Ava", "Suki").replace("4 crates", "812 crates").replace("2 more", "9 more")
        self.assertEqual(filters.problem_family(q), filters.problem_family(variant))
        self.assertEqual(filters.problem_identity(q), filters.problem_identity(q.lower()))
        self.assertEqual(filters.problem_identity(q), filters.problem_identity(render_python_math_question(q)))
        for prompt in (q, q.lower(), render_python_math_question(variant), render_mbpp_question(q, ["assert f() == 6"])):
            doc = conversation(prompt, fence("def solution():\n    return 6"))
            self.assertEqual(filters.sft_partition(doc), "holdout")
            for keep in (filters.keep_sft, filters.keep_gsm8k_short, filters.keep_gsm8k_other,
                         filters.keep_tiny_random, filters.keep_tiny_linear, filters.keep_tiny_broader,
                         filters.keep_magicoder_compact):
                self.assertFalse(keep(doc, {}))
        self.assertNotEqual(filters.problem_family(q), filters.problem_family(q.replace("Ava bought", "Liz bought")))

    def test_staff_exclusion_precedes_reservation_and_quality(self):
        q = sample_question("holdout", "Count the items. {suffix}")
        doc = conversation(q, fence("def solution():\n    return 6"))
        with patch.object(filters, "_staff_exclusions", return_value=frozenset({doc_key(doc)})):
            self.assertEqual(filters.sft_partition(doc), "staff_excluded")
            self.assertFalse(filters.keep_sft(doc, {}))
            self.assertFalse(filters.keep_tiny_linear(doc, {}))

    def test_external_preflight_rejects_leaks_from_unfiltered_controls(self):
        q = sample_question("holdout", "Ava has 4 crates. How many crates does Ava have? {suffix}")
        row = conversation(q, "6")
        variant = render_python_math_question(q.replace("Ava", "Suki").replace("4 crates", "806 crates"))
        for leaked, kind in ((row, "document key"), (conversation(q, "alternate"), "problem identity"),
                             (conversation(variant, "alternate"), "lexical family")):
            with self.subTest(kind=kind), self.assertRaisesRegex(ValueError, kind):
                filters.verify_external_holdout(iter([leaked]), iter([row]))
        distinct = conversation(sample_question("train", "Where are the birds? {suffix}"), "In the nest.")
        self.assertEqual(filters.verify_external_holdout([distinct], [row]),
                         {"train_rows": 1, "external_rows": 1, "external_problems": 1, "external_families": 1})
        with self.assertRaisesRegex(ValueError, "not in the staff-cleared"):
            filters.verify_external_holdout([row], [distinct])
        with self.assertRaisesRegex(ValueError, "nonempty"):
            filters.verify_external_holdout([], [row])

    def test_export_pins_originals_and_refuses_overlap_in_any_training_lane(self):
        kept_q = sample_question("holdout", "Rae has 7 apples. How many apples does Rae have? {suffix}")
        suite_q = sample_question("holdout", "What color is the ocean? {suffix}")
        original = conversation(kept_q, "  Original µ answer.\n")
        train = conversation(sample_question("train", "Which birds sing? {suffix}"), "Robins.")
        staff = conversation(kept_q, "Exclude this exact staff doc.")
        suite = conversation(suite_q, "Blue.")
        source = [original, train, staff, suite]
        parts = [({"registry": "gsm8k"}, lambda: iter(source))]
        leaked = conversation(render_python_math_question(kept_q.replace("Rae", "Kai").replace("7 apples", "9 apples")), "9")
        lanes = [("sft", "first"), ("sft", "second")]

        with TemporaryDirectory() as temp:
            root = Path(temp)
            for alias in ("first", "second"):
                write_training_lane(root, "sft", alias, [train])
            with patch.dict("os.environ", {"NANOCHAT_BASE_DIR": temp}), \
                 patch("scripts.prepare_data.sft_parts", return_value=(parts, lambda row: row)), \
                 patch("tasks.eval_suite.load_suite", return_value=[{"id": "fixture", "question": suite_q}]), \
                 patch.object(filters, "_staff_exclusions", return_value=frozenset({doc_key(staff)})):
                out = root / "diagnostics" / "panel"
                receipt = filters.export_external_holdout(out, ["gsm8k"], 1, lanes)
                raw = (out / "gsm8k.jsonl").read_bytes()
                self.assertEqual(json.loads(raw), original)
                self.assertEqual(receipt["sources"]["gsm8k"]["content_sha256"], sha256(raw).hexdigest())
                self.assertEqual(receipt["sources"]["gsm8k"]["counts"],
                                 {"raw": 4, "train": 1, "staff_excluded": 1, "holdout": 2,
                                  "suite_overlap": 1, "unselected": 0, "selected": 1})
                self.assertEqual([lane["alias"] for lane in receipt["training"]], ["first", "second"])
                for row, reason in ((original, "document key"), (leaked, "lexical family")):
                    with self.subTest(reason=reason), self.assertRaisesRegex(ValueError, reason):
                        write_training_lane(root, "sft", "second", [row])
                        filters.export_external_holdout(root / "blocked", ["gsm8k"], 1, lanes)
                    self.assertFalse((root / "blocked").exists())

    def test_export_refuses_the_packaged_tokenizer_tree_and_symlink_aliases(self):
        with TemporaryDirectory() as temp:
            cache = Path(temp) / "cache"
            tokenizer = cache / "tokenizer"
            tokenizer.mkdir(parents=True)
            alias = Path(temp) / "alias"
            alias.symlink_to(tokenizer, target_is_directory=True)
            other = Path(temp) / "elsewhere"
            other.mkdir()
            (tokenizer / "link").symlink_to(other, target_is_directory=True)
            with patch.dict("os.environ", {"NANOCHAT_BASE_DIR": str(cache)}), \
                 patch("tasks.eval_suite.load_suite", side_effect=AssertionError("refuse before importing rows")):
                for output in (tokenizer / "panel", alias / "panel", tokenizer / "link" / "panel"):
                    with self.subTest(output=output), self.assertRaisesRegex(ValueError, "packaged tokenizer tree"):
                        filters.export_external_holdout(output, ["gsm8k"], 1, [("sft", "v1_gsm8k")])

    def test_gsm_complement_covers_every_eligible_trace(self):
        question = sample_question("train", "Find the amount. {suffix}")
        prose = [{"type": "text", "text": "The amount is shown.\n#### 3"}]
        fixtures = (
            (call("0.1 + 0.2", ".3"), True),
            (call("1,500 - 500", "1,000") + call("1,000 / 4", "250"), True),
            (call("(12-20)//3", "-3"), True),
            ([], False),
            (call("1+2", "3") * 3, False),
            (call("8 / 0", "0"), False),
            (call("1/3", ".3333333333333333"), False),
            (call("1+2", "3") + call("16/4", "5"), False),
            (call("1+2", "3") + [{"type": "python", "text": "1+2"}], False),
            (call("1+2", "3") + [{"type": "text", "text": "<<2+2"}], False),
            (call("2**4", "16"), False),
            (call("1,23+1", "124"), False),
            (call("1.234,567", "1.234567"), False),
        )
        for trace, is_short in fixtures:
            with self.subTest(trace=trace):
                row = conversation(question, trace + prose)
                self.assertEqual((filters.keep_sft(row, {}), filters.keep_gsm8k_short(row, {}),
                                  filters.keep_gsm8k_other(row, {})), (True, is_short, not is_short))

    def test_tiny_unsupported_python_is_not_mislabeled_invalid(self):
        question = render_python_math_question(sample_question("train", "Find the count. {suffix}"))
        fixtures = (
            ('def solution():\n    """Steps."""\n    n = 3.25\n    n = n + (-0.25)\n    return n / 2', "linear"),
            ('def solution():\n    coût = 9\n    return coût / .5', "linear"),
            ('def solution(): return 1 / (0.10000000000000001 - 0.1)', "linear"),
            ('def solution(): return 10 // 3', "broader"),
            ('def solution(): return 10 % 3', "broader"),
            ('def solution(): return sum(range(4))', "broader"),
            ('def solution(): return 1 / 0', "broader"),
            ('def solution(): return missing_variable', "broader"),
            ('def solution(n=3): return n', "broader"),
            ('def solution():\n    for i in range(2):\n        if i == 1:\n            return i', "broader"),
            ('def solution():\n    for i in range(2):\n        break\n    return i', "broader"),
            ('raise RuntimeError("do not execute")\ndef solution(): return 3', "broader"),
            ('def solution(x): return x', "invalid"),
            ('def solution(*, x): return x', "invalid"),
            ('async def solution(): return 3', "invalid"),
            ('def solution():\n    def other(): return 4\n    return None', "invalid"),
            ('def solution():\n    yield 4\n    return 3', "invalid"),
            ('def solution(): return "3"', "invalid"),
            ('def solution(: return 3', "invalid"),
            ('def solution():\n    break\n    return 3', "invalid"),
        )
        for program, shape in fixtures:
            with self.subTest(program=program):
                row = conversation(question, fence(program))
                self.assertEqual((filters.keep_tiny_random(row, {}), filters.keep_tiny_linear(row, {}),
                                  filters.keep_tiny_broader(row, {})),
                                 (shape != "invalid", shape == "linear", shape == "broader"))

    @patch.object(filters, "_magicoder_tokenizer", return_value=fixture_tokenizer())
    def test_magicoder_compact_checks_first_block_signature_and_resolution(self, _tokenizer):
        prompt = sample_question("train", "Implement `def subtotal(values, /, *, extra=2)`. {suffix}")
        code = "def subtotal(values, /, *, extra=2):\n    return sum(values) + extra"
        row = conversation(prompt, f"Use built-in summation.\n{fence(code)}")
        self.assertTrue(filters.keep_magicoder_compact(row, {}))
        self.assertTrue(filters.keep_magicoder_compact(conversation(prompt, code), {}))
        call_prompt = sample_question("train", "Write a function `subtotal(values, /, *, extra=2)`. {suffix}")
        self.assertFalse(filters.keep_magicoder_compact(conversation(call_prompt, fence(code.replace("extra=2", "extra"))), {}))
        named_prompt = sample_question("train", "Write a Python function named subtotal. {suffix}")
        self.assertFalse(filters.keep_magicoder_compact(conversation(named_prompt, fence(code.replace("subtotal", "other"))), {}))
        for answer in (
            fence(code.replace("subtotal", "different_name")),
            fence(code.replace("extra=2", "extra")),
            fence(code.replace("extra=2", "extra=3")),
            fence(code.replace("sum(values)", "another_block(values)")) + "\n" + fence("def another_block(v): return sum(v)"),
            "```text\nUse the next block.\n```\n" + fence(code),
            fence("import pandas\n" + code),
            fence(code.replace("    return", "    import pandas\n    return")),
            fence("from .helpers import utility\n" + code),
        ):
            with self.subTest(answer=answer[:80]):
                other = conversation(prompt, answer)
                self.assertTrue(filters.keep_magicoder_broad(other, {}))
                self.assertFalse(filters.keep_magicoder_compact(other, {}))

    @patch.object(filters, "_magicoder_tokenizer", return_value=fixture_tokenizer())
    def test_magicoder_explicit_signature_handles_nested_defaults(self, _tokenizer):
        for parameters, wrong in (("items=(1, 2)", "items=(1, 3)"),
                                  ('items=([\n    ")", 2\n],)', 'items=([\n    ")", 3\n],)')):
            template = f"Implement `def f({parameters})`. {{suffix}}"
            prompt = sample_question("train", template)
            answer = fence(f"def f({parameters}):\n    return len(items)")
            near_miss = fence(f"def f({wrong}):\n    return len(items)")
            with self.subTest(parameters=parameters):
                self.assertTrue(filters.keep_magicoder_compact(conversation(prompt, answer), {}))
                self.assertTrue(filters.keep_magicoder_broad(conversation(prompt, near_miss), {}))
                self.assertFalse(filters.keep_magicoder_compact(conversation(prompt, near_miss), {}))

    @patch.object(filters, "_magicoder_tokenizer", side_effect=AssertionError("use the audit tokenizer"))
    def test_magicoder_arms_share_full_context_and_response_boundaries(self, _tokenizer):
        def prompt(length):
            # With the fixture BPE, µ is one token for two bytes.
            for i in range(1000):
                prefix = f"Implement a subtotal. case_{i:04d} "
                question = prefix + "µ" * (length - len(prefix))
                if filters.sft_partition(conversation(question, "reference")) == "train":
                    return question
            self.fail("fixture did not find a training prompt")

        body = "def subtotal(values):\n    return sum(values)\n# "
        answer = body + "x" * (511 - len(body))
        tokenizer = fixture_tokenizer()
        for question, completion, expected in ((prompt(509), answer, True),
                                                (prompt(510), answer, False),
                                                (prompt(50), answer + "x", False)):
            with self.subTest(prompt_tokens=len(question), answer_tokens=len(completion)):
                row = conversation(question, completion)
                self.assertEqual(filters.keep_magicoder_broad(row, {}, tokenizer=tokenizer), expected)
                self.assertEqual(filters.keep_magicoder_compact(row, {}, tokenizer=tokenizer), expected)


if __name__ == "__main__":
    unittest.main()
