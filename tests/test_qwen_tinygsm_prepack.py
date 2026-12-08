"""Tests for pre-packing Qwen TinyGSM independent check and stratified selection."""

import json
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

from scripts.data_audit import qwen_selection_worker as worker
from scripts.data_audit.qwen_tinygsm_check import (
    CHECK_SCHEMA,
    DIMENSION_CANONICAL_UNIT,
    MUTATION_CLASSES,
    SEMANTIC_REJECT_REASONS,
    SPECIFIC_UNIT_CANONICAL_LABEL,
    UNIT_SCALE_FACTORS,
    _is_natural_proved_correct,
    build_tinygsm_check_benchmark,
    classify_qwen_vs_code,
    clopper_pearson_lower,
    clopper_pearson_upper,
    detect_question_ask_unit,
    detect_specific_unit,
    evaluate_tinygsm_check,
    has_convertible_unit,
    load_tinygsm_replies_from_receipt,
    make_blind_question_prompt,
    write_tinygsm_worker_queue,
)
from scripts.data_audit.qwen_tinygsm_prepack import (
    TinyCandidate,
    build_coverage_first_sft_order,
    compile_reviewed_sft_plan,
    extract_tinygsm_candidate,
    price_tinygsm_scoring,
    select_tinygsm_prepack,
    verify_sft_packed_guards,
    write_reviewed_sft_roster,
)
from tasks.eval_suite import render_python_math_question
from tests.test_qwen_selection_worker import CHECKPOINT, REVISION, replicas
from tests.test_qwen_selection_worker import reply as worker_reply


def _make_tiny_doc(question: str, code: str) -> dict:
    return {
        "messages": [
            {"role": "user", "content": render_python_math_question(question)},
            {"role": "assistant", "content": f"```python\n{code.strip()}\n```"},
        ]
    }


def _make_gsm_doc(question: str, steps: list[tuple[str, str]], final: str) -> dict:
    parts = []
    for expr, out in steps:
        parts.append({"type": "text", "text": "Compute "})
        parts.append({"type": "python", "text": expr})
        parts.append({"type": "python_output", "text": out})
        parts.append({"type": "text", "text": ". "})
    parts.append({"type": "text", "text": f"\n#### {final}"})
    return {"messages": [{"role": "user", "content": question}, {"role": "assistant", "content": parts}]}


def _synthetic_corpus(n: int = 30):
    tiny_docs = []
    for i in range(1, n + 1):
        a = 10 + i
        b = 4 + (i % 7)
        c = 2 + (i % 5)
        q = f"A warehouse has {a} crates. A truck brings {b} more crates and then {c} crates are doubled in bins. What is the score {i}?"
        code = (
            "def solution():\n"
            f"    initial = {a}\n"
            f"    added = initial + {b}\n"
            f"    total = added * {c}\n"
            f"    total += {i}\n"
            "    return total\n"
        )
        tiny_docs.append(_make_tiny_doc(q, code))
    gsm_docs = []
    for i in range(1, 21):
        gsm_docs.append(_make_gsm_doc(
            f"Sam has {i * 3} marbles and buys {i + 5} more. How many marbles does Sam have?",
            [(f"{i * 3}+{i + 5}", str(i * 4 + 5))],
            str(i * 4 + 5),
        ))
        gsm_docs.append(_make_gsm_doc(
            f"Lina earns {i + 4} dollars per hour for 3 hours, spends 2 dollars, and triples the rest plus {i} dollars. How many dollars does she have?",
            [
                (f"{i + 4}*3", str((i + 4) * 3)),
                (f"{(i + 4) * 3}-2", str((i + 4) * 3 - 2)),
                (f"({(i + 4) * 3 - 2})*3+{i}", str(((i + 4) * 3 - 2) * 3 + i)),
            ],
            str(((i + 4) * 3 - 2) * 3 + i),
        ))
    return tiny_docs, gsm_docs


class TestQwenTinyGSMCheck(unittest.TestCase):
    def test_blind_prompt_forbids_code_leakage(self):
        prompt = make_blind_question_prompt("Alice has 5 apples and buys 3 more. How many?")
        self.assertIn("Alice has 5 apples", prompt)
        with self.assertRaises(ValueError):
            make_blind_question_prompt("Solve:\ndef solution():\n    return 8")
        with self.assertRaises(ValueError):
            make_blind_question_prompt("```python\ndef solution(): return 8\n```")
        with self.assertRaises(ValueError):
            make_blind_question_prompt("   ")

    def test_classify_qwen_vs_code_boundaries_and_unit_scale(self):
        r_code = Fraction(250)
        self.assertEqual(classify_qwen_vs_code({"status": "answer", "answer": "250", "unit": None}, r_code), "corroborated")
        self.assertEqual(classify_qwen_vs_code({"status": "answer", "answer": "250.0000001", "unit": None}, r_code), "corroborated")
        # Between 1x and 2x TOLERANCE -> borderline
        self.assertEqual(classify_qwen_vs_code({"status": "answer", "answer": "250.000375", "unit": None}, r_code), "borderline")
        # Genuine contradiction
        self.assertEqual(classify_qwen_vs_code({"status": "answer", "answer": "240", "unit": None}, r_code), "contradicted")
        # Exact 100x unit-scale mismatch ONLY when a convertible unit is present (dollars vs cents)
        self.assertEqual(classify_qwen_vs_code({"status": "answer", "answer": "2.5", "unit": "dollars"}, r_code), "unit_scale_mismatch")
        # Genuine x10/x100 arithmetic error on pure count / dimensionless problem MUST be 'contradicted'
        # EVEN IF the question contains the English preposition 'in' or premise units like '$'!
        self.assertFalse(has_convertible_unit(None, "How many apples are in the basket?"))
        self.assertEqual(
            classify_qwen_vs_code({"status": "answer", "answer": "70", "unit": None}, Fraction(700), question="How many apples are in the basket?"),
            "contradicted",
        )
        self.assertEqual(classify_qwen_vs_code({"status": "answer", "answer": "2.5", "unit": None}, r_code), "contradicted")
        self.assertEqual(classify_qwen_vs_code({"status": "answer", "answer": "25", "unit": "apples"}, r_code), "contradicted")
        # Cross-dimension bug (x7 days/week missing on 'dollars') MUST be 'contradicted', NEVER excused!
        self.assertEqual(
            classify_qwen_vs_code({"status": "answer", "answer": "10", "unit": "dollars"}, Fraction(70), question="How many dollars in a week?"),
            "contradicted",
        )
        # Weeks/days (7x) factor with matching time unit -> unit_scale_mismatch
        self.assertEqual(classify_qwen_vs_code({"status": "answer", "answer": "3", "unit": "weeks"}, Fraction(21)), "unit_scale_mismatch")
        # Nonsensical same-dimension factors MUST be 'contradicted' (miles*100, years*60, minutes*24)!
        self.assertEqual(classify_qwen_vs_code({"status": "answer", "answer": "5", "unit": "miles"}, Fraction(500)), "contradicted")
        self.assertEqual(classify_qwen_vs_code({"status": "answer", "answer": "2", "unit": "years"}, Fraction(120)), "contradicted")
        self.assertEqual(classify_qwen_vs_code({"status": "answer", "answer": "5", "unit": "minutes"}, Fraction(120)), "contradicted")
        # Compound rate units MUST be 'contradicted', NEVER excused as unit_scale_mismatch!
        self.assertIsNone(detect_specific_unit("dollars per week"))
        self.assertIsNone(detect_specific_unit("miles per hour"))
        self.assertIsNone(detect_specific_unit("pages a day"))
        self.assertEqual(classify_qwen_vs_code({"status": "answer", "answer": "10", "unit": "dollars per week"}, Fraction(70)), "contradicted")
        self.assertEqual(classify_qwen_vs_code({"status": "answer", "answer": "10", "unit": "dollars per week"}, Fraction(1000)), "contradicted")
        # English ordinal 'second' MUST NOT collide with time unit 'seconds'!
        self.assertIsNone(detect_specific_unit("second floor"))
        self.assertIsNone(detect_specific_unit("the second day"))
        self.assertIsNone(detect_question_ask_unit("On the second floor, how many students are there?"))
        self.assertEqual(classify_qwen_vs_code({"status": "answer", "answer": "10", "unit": "second place"}, Fraction(600)), "contradicted")
        # Premise/window units MUST NOT confuse interrogative ask!
        self.assertIsNone(detect_question_ask_unit("If the class has a budget of $350, how many students can go on the field trip?"))
        self.assertIsNone(detect_question_ask_unit("How many laps does she swim in five weeks?"))
        self.assertEqual(detect_question_ask_unit("After 5 days, how many miles have they both run?"), ("miles", "length"))
        self.assertEqual(detect_question_ask_unit("How many square miles do the plains have in total?"), ("sq_miles", "area"))
        # Sign flip is NOT a unit-scale mismatch
        self.assertEqual(classify_qwen_vs_code({"status": "answer", "answer": "-2.5", "unit": "dollars"}, r_code), "contradicted")
        # Semantic reject reasons must include area-relation & daily reading
        self.assertIn("other_geometry_perimeter_relation_area", SEMANTIC_REJECT_REASONS)
        self.assertIn("daily_reading_duration", SEMANTIC_REJECT_REASONS)
        for f in (3, 4, 7, 10, 12, 16, 24, 52, 60, 100, 365, 1000, 1440, 3600):
            self.assertIn(Fraction(f), UNIT_SCALE_FACTORS)
        # Abstain / missing / malformed
        self.assertEqual(classify_qwen_vs_code({"status": "abstain"}, r_code), "abstain")
        self.assertEqual(classify_qwen_vs_code(None, r_code), "abstain")
        self.assertEqual(classify_qwen_vs_code({"status": "answer", "answer": "NaN"}, r_code), "abstain")

    def test_clopper_pearson_exact_bounds(self):
        self.assertEqual(clopper_pearson_lower(0, 20), 0.0)
        self.assertEqual(clopper_pearson_upper(20, 20), 1.0)
        # For 20/20 at alpha=0.05, lower bound is 0.05^(1/20) ~= 0.86089
        self.assertAlmostEqual(clopper_pearson_lower(20, 20, 0.05), 0.05 ** (1 / 20), places=4)
        # For 0/20 at alpha=0.05, upper bound is 1 - 0.05^(1/20) ~= 0.13911
        self.assertAlmostEqual(clopper_pearson_upper(0, 20, 0.05), 1.0 - 0.05 ** (1 / 20), places=4)

    def test_benchmark_all_planted_classes_and_noncompensatory_gates(self):
        tiny_docs, gsm_docs = _synthetic_corpus(40)
        bench = build_tinygsm_check_benchmark(
            tiny_docs,
            gsm_docs,
            per_mutation_class=5,
            gsm8k_easy_count=10,
            gsm8k_hard_count=10,
            unit_scale_probes=8,
            seed=7,
        )
        self.assertEqual(bench["schema"], CHECK_SCHEMA)
        for cls in MUTATION_CLASSES:
            self.assertEqual(bench["planted_by_class"][cls], 5, f"missing planted class {cls}")
        # Every planted case must use a strictly distinct question (no duplicate trials).
        planted_cases = [c for c in bench["cases"] if c["channel"] == "planted_defect"]
        self.assertEqual(len(planted_cases), 25)
        self.assertEqual(len({c["question"] for c in planted_cases}), 25)
        self.assertEqual(bench["planted_unique_questions"], 25)

        # Oracle replies: answer with expected_answer (and exact specific unit on unit_scale_probe!)
        oracle = {}
        for c in bench["cases"]:
            if c["channel"] == "unit_scale_probe":
                st = c["subtype"]
                if ":" in st:
                    ukey = st.split(":", 1)[1].split("_x")[0]
                    u_label = SPECIFIC_UNIT_CANONICAL_LABEL[ukey]
                else:
                    dim = st.split("_x")[0]
                    u_label = DIMENSION_CANONICAL_UNIT[dim]
                oracle[c["case_id"]] = {"status": "answer", "answer": c["expected_answer"], "unit": u_label}
            elif c["expected_answer"] is not None:
                oracle[c["case_id"]] = {"status": "answer", "answer": c["expected_answer"], "unit": None}
            else:
                oracle[c["case_id"]] = {"status": "abstain"}
        # Default require_all_channels=True must REJECT a benchmark missing natural/convention channels!
        rep_strict = evaluate_tinygsm_check(bench, oracle)
        self.assertFalse(rep_strict["passed"])
        self.assertTrue(any("missing natural_wrong_semantic" in f for f in rep_strict["failures"]))

        rep = evaluate_tinygsm_check(bench, oracle, require_all_channels=False)
        self.assertTrue(rep["passed"], rep["failures"])
        self.assertEqual(rep["metrics"]["planted_overall"]["rate"], 1.0)
        self.assertEqual(rep["metrics"]["gsm8k_overall_fpr"]["rate"], 0.0)
        self.assertEqual(rep["metrics"]["unit_scale_separation"]["rate"], 1.0)
        self.assertEqual(rep["metrics"]["unit_scale_conditional_separation"]["rate"], 1.0)

        # Non-compensatory gate: break ONLY intermediate_return_hijack -> MUST FAIL!
        broken_hijack = dict(oracle)
        for c in bench["cases"]:
            if c["subtype"] == "intermediate_return_hijack":
                broken_hijack[c["case_id"]] = {"status": "answer", "answer": c["code_return"], "unit": None}
        rep_hijack = evaluate_tinygsm_check(bench, broken_hijack, require_all_channels=False)
        self.assertFalse(rep_hijack["passed"])
        self.assertTrue(any("intermediate_return_hijack" in f for f in rep_hijack["failures"]))

        # Non-compensatory gate: unit-blind scorer (omits unit on unit_scale_probe) -> MUST FAIL!
        unit_blind = dict(oracle)
        for c in bench["cases"]:
            if c["channel"] == "unit_scale_probe":
                unit_blind[c["case_id"]] = {"status": "answer", "answer": c["expected_answer"], "unit": None}
        rep_ub = evaluate_tinygsm_check(bench, unit_blind, require_all_channels=False)
        self.assertFalse(rep_ub["passed"])
        self.assertTrue(any("unit_scale_qwen_unit_fidelity" in f for f in rep_ub["failures"]))

        # Non-compensatory gate: difficulty bias (fail 20% of hard GSM8K, 0% of easy) -> MUST FAIL!
        biased = dict(oracle)
        hard_ids = [c["case_id"] for c in bench["cases"] if c.get("difficulty") == "hard"]
        for cid in hard_ids[:2]:  # 2/10 = 20% hard FPR vs 0% easy FPR -> gap 0.20 > 0.10 (overall 2/20 = 0.10)
            biased[cid] = {"status": "abstain"}
        rep_biased = evaluate_tinygsm_check(bench, biased, require_all_channels=False)
        self.assertFalse(rep_biased["passed"])
        self.assertTrue(any("difficulty_bias_gap" in f for f in rep_biased["failures"]))

    def test_natural_proved_correct_rejects_wrong_return_values(self):
        # A consecutive-integer question whose code returns the WRONG endpoint must NOT be labeled proved_correct!
        q = "The sum of three consecutive integers is 33. What is the largest of the three integers?"
        wrong_resp = "```python\ndef solution():\n    return 10\n```"
        right_resp = "```python\ndef solution():\n    return 12\n```"
        self.assertIsNone(_is_natural_proved_correct(q, wrong_resp))
        self.assertEqual(_is_natural_proved_correct(q, right_resp), "consecutive")

    def test_tinygsm_queue_worker_receipt_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            qpath = Path(tmp) / "tiny.jsonl"
            rpath = Path(tmp) / "tiny_receipt.jsonl"
            qmeta = write_tinygsm_worker_queue(
                [("c1", "Alice has 5 apples and buys 3 more. How many apples?"), ("c2", "Bob has 9 pens and loses 2. How many?")],
                qpath,
                max_prompt_tokens=256,
                max_completion_tokens=64,
            )
            answers = ['{"status":"answer","answer":"8","unit":null}', '{"status":"abstain"}']
            def gen(idx, req):
                return worker_reply(req["request_id"], answers[idx % len(answers)], completion=10, reasoning=6)
            with replicas(gen) as (endpoints, _):
                argv = [
                    "--queue", str(qpath), "--queue-sha256", qmeta["queue_sha256"],
                    "--receipt", str(rpath), "--schema", worker.SCHEMA,
                    "--checkpoint", CHECKPOINT, "--revision", REVISION,
                    "--max-prompt-tokens", str(qmeta["max_prompt_tokens_total"]),
                    "--max-completion-tokens", str(qmeta["max_completion_tokens_total"]),
                    "--wall-seconds", "10", "--request-timeout-seconds", "2",
                    *(v for ep in endpoints for v in ("--endpoint", ep)),
                ]
                self.assertEqual(worker.main(argv), 0)
            replies, usage = load_tinygsm_replies_from_receipt(rpath)
            self.assertEqual(replies["c1"], {"status": "answer", "answer": "8", "unit": None})
            self.assertEqual(replies["c2"], {"status": "abstain"})
            self.assertEqual(usage["scored"], 1)
            self.assertEqual(usage["abstained"], 1)
            self.assertGreater(usage["c_data_flops"], 0)


class TestQwenTinyGSMPrepack(unittest.TestCase):
    def test_refuses_selection_when_check_failed(self):
        cands = [
            TinyCandidate(f"r{i}", f"{i:040x}", f"Q{i}", f"fam{i}", (True, "short_1_4", False, "len_short"), Fraction(i), False)
            for i in range(1, 21)
        ]
        failed_check = {"schema": CHECK_SCHEMA, "passed": False, "failures": ["planted_overall_tpr 0.50 < 0.90"]}
        with self.assertRaises(ValueError):
            select_tinygsm_prepack(cands, {}, target_dose=10, check_report=failed_check)

    def test_stratified_selection_excludes_contradicted_and_preserves_strata(self):
        cands = []
        replies = {}
        # Build 400 candidates across 3 strata (including protected non-static stratum)
        for i in range(400):
            if i < 20:
                stratum = (False, "long_9plus", True, "len_long")
                r_code = None
            elif i < 210:
                stratum = (True, "short_1_4", False, "len_short")
                r_code = Fraction(i + 10)
            else:
                stratum = (True, "med_5_8", True, "len_med")
                r_code = Fraction(i + 10)
            cand = TinyCandidate(
                row_id=f"row_{i}",
                doc_key=f"{i:040x}",
                question=f"Question {i}",
                family=f"fam_{i}",
                stratum=stratum,
                r_code=r_code,
                unbound_convention=False,
                is_known_good=(i % 10 == 0),
            )
            cands.append(cand)
            if r_code is not None:
                # 20% genuine wrong rows (contradicted), 5% abstain, 75% corroborated
                if i % 5 == 1:
                    replies[cand.row_id] = {"status": "answer", "answer": str(r_code + 7), "unit": None}
                elif i % 20 == 2:
                    replies[cand.row_id] = {"status": "abstain"}
                else:
                    replies[cand.row_id] = {"status": "answer", "answer": str(r_code), "unit": None}

        passed_check = {"schema": CHECK_SCHEMA, "passed": True, "failures": []}
        res = select_tinygsm_prepack(cands, replies, target_dose=200, val_buffer_count=10, check_report=passed_check, seed=42)
        self.assertTrue(res["guards_passed"], res["guard_failures"])
        self.assertEqual(len(res["selected_row_ids"]), 200)
        self.assertEqual(len(set(res["selected_row_ids"])), 200)
        self.assertEqual(len(res["val_buffer_row_ids"]), 10)
        self.assertTrue(set(res["selected_row_ids"]).isdisjoint(res["val_buffer_row_ids"]))
        # ZERO contradicted rows may ever be selected!
        self.assertEqual(res["selected_verdict_breakdown"].get("contradicted", 0), 0)
        # Baseline had contradicted rows; selection removed all of them!
        self.assertGreater(res["baseline_verdict_breakdown"].get("contradicted", 0), 20)
        # Non-static protected stratum preserved proportionally (~10/200)
        self.assertGreater(res["selected_verdict_breakdown"].get("protected_nonstatic", 0), 0)
        self.assertLessEqual(res["stratum_tvd"], 0.05)

    def test_domain_contradiction_excluded_deterministically_before_qwen(self):
        # Fractional count of indivisible items (marbles) must be filtered out by extract_tinygsm_candidate
        bad_doc = _make_tiny_doc(
            "Alice has 5 marbles. She buys 2 more marbles. How many marbles does Alice have now?",
            "def solution():\n    return 5 / 3\n",
        )
        self.assertIsNone(extract_tinygsm_candidate("bad_0", bad_doc))
        good_doc = _make_tiny_doc(
            "Alice has 5 marbles. She buys 2 more marbles. How many marbles does Alice have now?",
            "def solution():\n    return 5 + 2\n",
        )
        cand = extract_tinygsm_candidate("good_0", good_doc)
        self.assertIsNotNone(cand)
        self.assertEqual(cand.r_code, Fraction(7))

    def test_pricing_within_96_h200_hours(self):
        price = price_tinygsm_scoring(num_scored_candidates=85_000, num_check_cases=625)
        self.assertTrue(price["enable_thinking"])
        self.assertGreaterEqual(price["max_completion_tokens_per_call"], 2048)
        self.assertTrue(price["within_96_h200_gpu_hours_realistic"])
        self.assertTrue(price["within_96_h200_gpu_hours_conservative"])
        self.assertGreater(price["c_data_expected_flops"], 0)
        self.assertLessEqual(price["c_data_expected_flops"], price["c_data_upper_flops"])
        with self.assertRaises(ValueError):
            price_tinygsm_scoring(num_scored_candidates=100, num_check_cases=10, enable_thinking=True, max_completion_tokens=256)

    def test_verify_sft_packed_guards_rejects_clipping(self):
        class _LongFakeTok:
            def get_bos_token_id(self):
                return 0

            def render_conversation(self, doc, max_tokens=None):
                ids = list(range(200))  # exceeds seq_len+1 = 129!
                mask = [0] * 40 + [1] * 160
                if max_tokens is not None:
                    ids, mask = ids[:max_tokens], mask[:max_tokens]
                return ids, mask

        tiny_docs, gsm_docs = _synthetic_corpus(20)
        mbpp_docs = [_make_tiny_doc(f"MBPP {i}", "def solution(): return 1") for i in range(2)]
        ordered = build_coverage_first_sft_order(gsm_docs[:4], mbpp_docs, tiny_docs, gsm_repeats=2, seed=42)
        rep = verify_sft_packed_guards(
            ordered,
            _LongFakeTok(),
            num_gsm8k=4,
            num_mbpp=2,
            world_size=2,
            batch_size=4,
            seq_len=128,
            num_updates=4,
        )
        self.assertGreater(rep["clipped_examples"], 0)
        self.assertFalse(rep["guards_passed"])

    def test_worker_extended_unit_and_number_parsing(self):
        valid_units = ["sq. ft.", "t-shirts", "U.S. dollars", "2-liter bottles", "men's shirts", "feet (ft)", "$", "m^2", "apples and oranges"]
        valid_nums = ["1,200", "$50", "1e5", "-2.5e-3", "3/4", "+12,345.67"]
        fake_case = worker.Case("c1", "q", "tinygsm", "m", 128, 128, "0" * 64, True)
        for u in valid_units:
            val = worker._scoring_value(fake_case, json.dumps({"status": "answer", "answer": "42", "unit": u}))
            self.assertEqual(val["unit"], u)
        for n in valid_nums:
            val = worker._scoring_value(fake_case, json.dumps({"status": "answer", "answer": n, "unit": None}))
            self.assertIsNotNone(Fraction(val["answer"]))
        # Reject huge exponents (>36 digits) that would break downstream canonical Fraction round-trip
        with self.assertRaises(ValueError):
            worker._scoring_value(fake_case, json.dumps({"status": "answer", "answer": "1e40", "unit": None}))
        # Reject vague qualifier words and unbalanced parens
        for bad_u in ("apples or pears", "about 5 meters", "feet (ft", "a" * 65):
            with self.assertRaises(ValueError):
                worker._scoring_value(fake_case, json.dumps({"status": "answer", "answer": "5", "unit": bad_u}))

    def test_coverage_first_order_places_all_native_first_visits_early(self):
        tiny_docs, gsm_docs = _synthetic_corpus(40)
        mbpp_docs = [_make_tiny_doc(f"MBPP {i}", "def solution(): return 1") for i in range(5)]
        ordered = build_coverage_first_sft_order(gsm_docs[:10], mbpp_docs, tiny_docs, gsm_repeats=3, seed=42)
        # Total occurrences: 10*3 + 5 + 40 = 75
        self.assertEqual(len(ordered), 75)
        # All 10 GSM first visits and all 5 MBPP first visits appear in wave 1 (first 15 rows)
        wave1 = ordered[:15]
        self.assertEqual(len({idx for src, idx, _ in wave1 if src == "gsm8k"}), 10)
        self.assertEqual(len({idx for src, idx, _ in wave1 if src == "mbpp"}), 5)

    def test_verify_sft_packed_guards_coverage_and_charge(self):
        class _FakeTok:
            def get_bos_token_id(self):
                return 0

            def render_conversation(self, doc, max_tokens=None):
                ids = list(range(64))
                mask = [0] * 24 + [1] * 40
                if max_tokens is not None:
                    ids, mask = ids[:max_tokens], mask[:max_tokens]
                return ids, mask

        tiny_docs, gsm_docs = _synthetic_corpus(40)
        mbpp_docs = [_make_tiny_doc(f"MBPP {i}", "def solution(): return 1") for i in range(4)]
        ordered = build_coverage_first_sft_order(gsm_docs[:8], mbpp_docs, tiny_docs, gsm_repeats=3, seed=42)
        rep = verify_sft_packed_guards(
            ordered,
            _FakeTok(),
            num_gsm8k=8,
            num_mbpp=4,
            world_size=2,
            batch_size=4,
            seq_len=128,
            num_updates=6,
            positive_lr_cutoff_update=5,
        )
        self.assertEqual(rep["packer"], "nanochat.sft_packing.sft_data_generator_bos_bestfit")
        self.assertTrue(rep["guards_passed"], rep)
        self.assertEqual(rep["charged_positions"], 6 * 4 * 128)
        self.assertEqual(rep["gsm8k_first_visit_positive_lr"], 8)
        self.assertEqual(rep["mbpp_first_visit_positive_lr"], 4)
        self.assertEqual(rep["non_train_leaks"], 0)
        self.assertLess(rep["max_gsm8k_first_update"], 5)
        self.assertLess(rep["max_mbpp_first_update"], 5)


    def test_compile_reviewed_sft_plan_passes_sft_selected_roster_loader(self):
        import os
        from hashlib import sha256

        from nanochat.datapipe import PIPELINE_VERSION, content_sha256, doc_key
        from scripts.sft_selected_roster import build_sft_roster
        from scripts.sft_validation import match_validation

        tiny_docs, gsm_docs = _synthetic_corpus(20)
        mbpp_docs = [_make_tiny_doc(f"MBPP {i}", f"def solution(): return {i + 1}") for i in range(6)]
        prev_env = os.environ.get("NANOCHAT_BASE_DIR")
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            os.environ["NANOCHAT_BASE_DIR"] = str(base)
            try:
                # Scarce native pools keep 1 val row (val_fraction=0.0); large oversupplied pool supplies >=6 val rows
                # so total val rows >= world_size=8 for 8-GPU chat_sft.py startup!
                sources = {
                    "final_gsm8k": (gsm_docs[:6], gsm_docs[6:7], 0.0),
                    "final_mbpp": (mbpp_docs[:3], mbpp_docs[3:4], 0.0),
                    "final_tinygsm_qwen": (tiny_docs[:8], tiny_docs[8:16], 0.003),
                }
                fps = {}
                key_to_ord = {}
                for alias, (tr, va, vf) in sources.items():
                    sdir = base / "data" / "sft" / alias
                    sdir.mkdir(parents=True, exist_ok=True)
                    tr_p = sdir / "train.jsonl"
                    va_p = sdir / "val.jsonl"
                    tr_p.write_text("".join(json.dumps(d) + "\n" for d in tr), encoding="utf-8")
                    va_p.write_text("".join(json.dumps(d) + "\n" for d in va), encoding="utf-8")
                    outputs = [
                        {"file": "train.jsonl", "bytes": tr_p.stat().st_size, "content_sha256": content_sha256(str(tr_p))},
                        {"file": "val.jsonl", "bytes": va_p.stat().st_size, "content_sha256": content_sha256(str(va_p))},
                    ]
                    spec = {"registry": alias, "val_fraction": vf}
                    fp = sha256(json.dumps({"spec": spec, "version": PIPELINE_VERSION, "outputs": [(o["file"], o["content_sha256"]) for o in outputs]}, sort_keys=True).encode()).hexdigest()
                    (sdir / "manifest.json").write_text(json.dumps({"name": alias, "kind": "sft", "pipeline_version": PIPELINE_VERSION, "spec": spec, "outputs": outputs, "fingerprint": fp}), encoding="utf-8")
                    fps[alias] = fp
                    key_to_ord[alias] = {doc_key(d): i for i, d in enumerate(tr)}

                ordered = build_coverage_first_sft_order(sources["final_gsm8k"][0], sources["final_mbpp"][0], sources["final_tinygsm_qwen"][0], gsm_repeats=2, mbpp_repeats=2, seed=42)
                roster = compile_reviewed_sft_plan(
                    ordered,
                    {"gsm8k": "final_gsm8k", "mbpp": "final_mbpp", "tinygsm": "final_tinygsm_qwen"},
                    fps,
                    alias_key_to_ordinal=key_to_ord,
                )
                self.assertEqual(set(roster.keys()), {"schema_version", "source_fingerprints", "rows"})
                self.assertNotIn("distinct_rows", roster)
                rpath = base / "roster.json"
                rmeta = write_reviewed_sft_roster(rpath, roster)
                ds, val_mix, desc = build_sft_roster("final_gsm8k:2,final_mbpp:2,final_tinygsm_qwen:@8", path=str(rpath), expected_sha256=rmeta["sha256"])
                self.assertEqual(len(ds), len(ordered))
                self.assertEqual(len(val_mix), 10)
                self.assertIn("explicit SFT roster", desc)
                # Live 8-GPU chat_sft.py startup check: match_validation(..., world_size=8) MUST pass cleanly!
                matched, counts, missing = match_validation(ds, val_mix, view=None, world_size=8)
                self.assertGreaterEqual(len(matched), 8)
                self.assertEqual(missing, 0)
                self.assertEqual(set(counts.keys()), {"final_gsm8k", "final_mbpp", "final_tinygsm_qwen"})
                # Regression guard: 1 val row per alias (3 total < 8) must fail loudly under world_size=8.
                from tasks.common import TaskMixture
                from tasks.customjson import CustomJSON
                one_vals = []
                for alias, (_, va, _) in sources.items():
                    p1 = base / "data" / "sft" / alias / "val_single.jsonl"
                    p1.write_text(json.dumps(va[0]) + "\n", encoding="utf-8")
                    one_vals.append(CustomJSON(filepath=str(p1)))
                with self.assertRaises(ValueError):
                    match_validation(ds, TaskMixture(one_vals), view=None, world_size=8)
            finally:
                if prev_env is None:
                    os.environ.pop("NANOCHAT_BASE_DIR", None)
                else:
                    os.environ["NANOCHAT_BASE_DIR"] = prev_env

    def test_tinygsm_unit_edge_cases_yen_for_each_and_ml_mg_typo(self):
        from scripts.data_audit.qwen_tinygsm_check import (
            classify_qwen_vs_code,
            detect_question_ask_unit,
            detect_specific_unit,
        )
        # Japanese yen has no cents -> must NOT match dollars (x100)
        self.assertIsNone(detect_specific_unit("¥"))
        self.assertEqual(
            classify_qwen_vs_code({"status": "answer", "answer": "50", "unit": "¥"}, Fraction(5000)),
            "contradicted",
        )
        # Compound 'for each' / trailing 'each' rate phrases must NOT match atomic unit
        self.assertIsNone(detect_specific_unit("dollars for each apple"))
        self.assertIsNone(detect_specific_unit("dollars each"))
        # Area abbreviations: 'sq feet', 'sq miles', 'sq. meters', etc. MUST parse as area, NOT length!
        self.assertEqual(detect_specific_unit("sq feet"), ("sq_feet", "area"))
        self.assertEqual(detect_specific_unit("sq. feet"), ("sq_feet", "area"))
        self.assertEqual(detect_specific_unit("sq miles"), ("sq_miles", "area"))
        self.assertEqual(detect_specific_unit("sq. miles"), ("sq_miles", "area"))
        self.assertEqual(detect_specific_unit("sq meters"), ("sq_meters", "area"))
        self.assertEqual(detect_specific_unit("sq inches"), ("sq_inches", "area"))
        self.assertEqual(detect_specific_unit("sq yards"), ("sq_yards", "area"))
        # 'in each <container>' ask phrase (e.g. P20 'How many mL of solution are in each beaker?') must NOT enter unit_scale_probe
        p20_beaker = "She mixes all of the solution and evenly distributes it into 3 beakers. How many mL of solution are in each beaker?"
        self.assertIsNone(detect_question_ask_unit(p20_beaker))
        # Premise ml vs ask milligrams typo (no density stated) must NOT enter unit_scale_probe
        ml_mg_typo = (
            "The instructions say for every kilogram of weight the child must be given 5 ml of medicine. "
            "The child weighs 30 kilograms and the full dose is given in 3 equal parts. "
            "How many milligrams will each part of the dose be?"
        )
        self.assertIsNone(detect_question_ask_unit(ml_mg_typo))

    def test_l1_rescue_rubric_cups_factor_unicode_sq_and_domain_diagnostic(self):
        from scripts.data_audit.qwen_tinygsm_check import (
            BLIND_RUBRIC,
            SPECIFIC_UNIT_FACTORS,
        )

        # 1. BLIND_RUBRIC avoids literal `"unit":null` anchoring, requires explicit units/currency/percent, and enforces ASCII unit notation
        self.assertNotIn('"unit":null', BLIND_RUBRIC)
        self.assertIn('"unit":"<exact requested unit phrase or null>"', BLIND_RUBRIC)
        self.assertIn("percentage from the question", BLIND_RUBRIC)
        self.assertIn("plain ASCII unit notation", BLIND_RUBRIC)
        self.assertIn("never Unicode superscripts", BLIND_RUBRIC)

        # 2. cups excludes Fraction(1, 2) (catches half-batch bugs) while keeping Fraction(1, 4)
        self.assertNotIn(Fraction(1, 2), SPECIFIC_UNIT_FACTORS["cups"])
        self.assertEqual(SPECIFIC_UNIT_FACTORS["cups"], (Fraction(16), Fraction(1, 4), Fraction(1, 16)))
        self.assertEqual(
            classify_qwen_vs_code({"status": "answer", "answer": "4", "unit": "cups"}, Fraction(2)),
            "contradicted",
        )
        self.assertEqual(
            classify_qwen_vs_code({"status": "answer", "answer": "4", "unit": "cups"}, Fraction(1)),
            "unit_scale_mismatch",
        )

        # 3. SPECIFIC_UNIT_PATTERNS handles Unicode superscript ² and ASCII `square cm` / `cm^2`
        self.assertEqual(detect_specific_unit("cm\u00b2"), ("sq_cm", "area"))
        self.assertEqual(detect_specific_unit("cm^2"), ("sq_cm", "area"))
        self.assertEqual(detect_specific_unit("square cm"), ("sq_cm", "area"))
        self.assertEqual(detect_specific_unit("m\u00b2"), ("sq_meters", "area"))
        self.assertEqual(detect_specific_unit("ft\u00b2"), ("sq_feet", "area"))
        self.assertEqual(detect_specific_unit("in\u00b2"), ("sq_inches", "area"))
        self.assertEqual(detect_specific_unit("square in."), ("sq_inches", "area"))
        self.assertEqual(detect_specific_unit("square in. "), ("sq_inches", "area"))
        self.assertEqual(detect_specific_unit("yd\u00b2"), ("sq_yards", "area"))
        self.assertEqual(detect_specific_unit("km\u00b2"), ("sq_km", "area"))
        self.assertEqual(detect_specific_unit("mi\u00b2"), ("sq_miles", "area"))
        self.assertIsNone(detect_specific_unit("square in"))
        self.assertIsNone(detect_specific_unit("a square in the park"))

        # 4. natural_wrong_domain is diagnostic-only (0-FLOP pre-screened), while natural_wrong_semantic stays hard-gated
        tiny_docs, gsm_docs = _synthetic_corpus(40)
        bench = build_tinygsm_check_benchmark(
            tiny_docs, gsm_docs, per_mutation_class=5, gsm8k_easy_count=10, gsm8k_hard_count=10, unit_scale_probes=8, seed=7
        )
        cases = list(bench["cases"])
        for i in range(5):
            cases.append({
                "case_id": f"natural:wrong_semantic:{i:03d}",
                "channel": "natural_wrong_semantic",
                "subtype": "closed_recipe_yield",
                "question": f"Recipe semantic bug {i}",
                "expected_answer": None,
                "code_return": "2",
                "expected_decision": "contradicted",
            })
            cases.append({
                "case_id": f"natural:wrong_domain:{i:03d}",
                "channel": "natural_wrong_domain",
                "subtype": "negative_count",
                "question": f"Domain contradiction {i}",
                "expected_answer": None,
                "code_return": "-3",
                "expected_decision": "contradicted",
            })
            cases.append({
                "case_id": f"natural:correct:{i:03d}",
                "channel": "natural_correct",
                "subtype": "consecutive",
                "question": f"Natural correct {i}",
                "expected_answer": "12",
                "code_return": "12",
                "expected_decision": "corroborated",
            })
            cases.append({
                "case_id": f"convention:unbound_pi:{i:03d}",
                "channel": "convention_control",
                "subtype": "unbound_pi",
                "question": f"Unbound pi {i}",
                "expected_answer": None,
                "code_return": "314",
                "expected_decision": "abstain_or_screen",
            })
        bench["cases"] = cases
        oracle = {}
        for c in cases:
            ch = c["channel"]
            if ch == "unit_scale_probe":
                ukey = c["subtype"].split(":", 1)[1].split("_x")[0]
                oracle[c["case_id"]] = {"status": "answer", "answer": c["expected_answer"], "unit": SPECIFIC_UNIT_CANONICAL_LABEL[ukey]}
            elif ch == "natural_wrong_semantic":
                oracle[c["case_id"]] = {"status": "answer", "answer": "4", "unit": "cups"}
            elif ch == "natural_wrong_domain":
                # Even if Qwen abstains on 100% of ill-posed domain contradictions, blind-solve gate MUST PASS
                oracle[c["case_id"]] = {"status": "abstain"}
            elif ch == "convention_control":
                oracle[c["case_id"]] = {"status": "abstain"}
            else:
                oracle[c["case_id"]] = {"status": "answer", "answer": c["expected_answer"], "unit": None}
        rep = evaluate_tinygsm_check(bench, oracle)
        self.assertTrue(rep["passed"], rep["failures"])
        self.assertNotIn("natural_wrong_domain", rep["metrics"])
        self.assertIn("natural_wrong_domain", rep["diagnostics"])
        self.assertFalse(rep["diagnostics"]["natural_wrong_domain"]["gated"])
        self.assertTrue(rep["diagnostics"]["natural_wrong_domain"]["pre_screened_at_zero_flops"])
        self.assertEqual(rep["diagnostics"]["natural_wrong_domain"]["abstained"], 5)
        self.assertEqual(rep["diagnostics"]["natural_wrong_domain"]["non_admit_rate"], 1.0)

        # Breaking natural_wrong_semantic MUST still fail hard gate!
        broken_sem = dict(oracle)
        for c in cases:
            if c["channel"] == "natural_wrong_semantic":
                broken_sem[c["case_id"]] = {"status": "answer", "answer": "2", "unit": "cups"}
        rep_sem_fail = evaluate_tinygsm_check(bench, broken_sem)
        self.assertFalse(rep_sem_fail["passed"])
        self.assertTrue(any("natural_wrong_semantic_tpr" in f for f in rep_sem_fail["failures"]))


if __name__ == "__main__":
    unittest.main()
