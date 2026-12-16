"""Tests for pre-packing Qwen FineMath CHECKED_ARITHMETIC check and stratified selection."""

import json
import tempfile
import unittest
from pathlib import Path

from scripts.data_audit import qwen_selection_worker as worker
from scripts.data_audit.qwen_finemath_check import (
    FINEMATH_CHECK_SCHEMA,
    FINEMATH_PLANTED_CLASSES,
    build_bounded_finemath_excerpt,
    build_finemath_check_benchmark,
    evaluate_finemath_check,
    load_finemath_replies_from_receipt,
    make_finemath_prompt,
    parse_finemath_verdict,
    write_finemath_worker_queue,
)
from scripts.data_audit.qwen_finemath_prepack import (
    FineMathCandidate,
    length_bucket,
    price_combined_qwen_budget,
    price_finemath_scoring,
    select_finemath_checked_prepack,
)
from scripts.data_audit.qwen_tinygsm_prepack import price_tinygsm_scoring
from tests.test_qwen_selection_worker import CHECKPOINT, REVISION, replicas
from tests.test_qwen_selection_worker import reply as worker_reply


def _make_gsm_doc(i: int) -> dict:
    a = 10 + i
    b = 3 + (i % 5)
    c = 2 + (i % 4)
    step1 = a + b
    step2 = step1 * c
    parts = [
        {"type": "text", "text": f"First add {a} and {b} to get "},
        {"type": "python", "text": f"{a}+{b}"},
        {"type": "python_output", "text": str(step1)},
        {"type": "text", "text": f". Next multiply by {c} to calculate "},
        {"type": "python", "text": f"{step1}*{c}"},
        {"type": "python_output", "text": str(step2)},
        {"type": "text", "text": f".\n#### {step2}"},
    ]
    return {
        "messages": [
            {
                "role": "user",
                "content": f"A store starts with {a} boxes, gets {b} more, and packs {c} items "
                f"per box (case {i}). How many items total?",
            },
            {"role": "assistant", "content": parts},
        ]
    }


def _make_noise_doc(i: int) -> dict:
    return {
        "text": (
            f"Site Navigation | Home | About | Contact Us | Cookie Policy | Page {i}\n"
            "FiltersShow / Hide - All Events - Sorry no tickets available today.\n"
            "Subscribe to our RSS feed or log in to manage your account preferences.\n"
        )
    }


class TestQwenFineMathCheck(unittest.TestCase):
    def test_verdict_parser_and_prompt(self):
        p = make_finemath_prompt("2 + 2 = 4 because we add two and two.")
        self.assertIn("answers_asked_question", p)
        with self.assertRaises(ValueError):
            make_finemath_prompt("   ")

        admit, fields = parse_finemath_verdict(
            {
                "status": "scored",
                "answers_asked_question": "yes",
                "reasoning_valid": "valid",
                "educational_substance": "high",
            }
        )
        self.assertEqual(admit, "admit")
        self.assertEqual(fields["educational_substance"], "high")

        # Answering wrong question -> reject even if reasoning_valid == valid!
        rej, _ = parse_finemath_verdict(
            {
                "status": "scored",
                "answers_asked_question": "no",
                "reasoning_valid": "valid",
                "educational_substance": "high",
            }
        )
        self.assertEqual(rej, "reject")

        # Low substance -> reject
        rej2, _ = parse_finemath_verdict(
            {
                "status": "scored",
                "answers_asked_question": "na",
                "reasoning_valid": "valid",
                "educational_substance": "low",
            }
        )
        self.assertEqual(rej2, "reject")

        # Abstain / missing / invalid / non-stop finish_reason
        self.assertEqual(parse_finemath_verdict({"status": "abstain"})[0], "abstain")
        self.assertEqual(parse_finemath_verdict(None)[0], "abstain")
        self.assertEqual(
            parse_finemath_verdict({"status": "scored", "answers_asked_question": "maybe"})[0],
            "abstain",
        )
        self.assertEqual(
            parse_finemath_verdict(
                {
                    "status": "scored",
                    "answers_asked_question": "yes",
                    "reasoning_valid": "valid",
                    "educational_substance": "high",
                    "finish_reason": "length",
                }
            )[0],
            "abstain",
        )

    def test_all_planted_defects_pass_arithmetic_witness_and_gates_enforce_modes(self):
        gsm_docs = [_make_gsm_doc(i) for i in range(1, 45)]
        noise_docs = [_make_noise_doc(i) for i in range(1, 20)]
        nat_neg = [
            ("rms_mean_square", "Calculate the mean-square speed. <v^2> = 8.8e4, RMS = 296 m/s.")
        ]
        nat_pos = [
            (
                f"socratic_pos_{i}",
                f"Question: Find 2 * {i} + 3. Because 2 * {i} = {2 * i}, adding 3 gives "
                f"{2 * i + 3}.",
            )
            for i in range(1, 7)
        ]
        bench = build_finemath_check_benchmark(
            checked_finemath_docs=[],
            gsm8k_docs=gsm_docs,
            fineweb_noise_docs=noise_docs,
            natural_negatives=nat_neg,
            natural_positives=nat_pos,
            per_planted_class=6,
            clean_gsm8k_positives=12,
            seed=42,
        )
        self.assertEqual(bench["schema"], FINEMATH_CHECK_SCHEMA)
        for cls in FINEMATH_PLANTED_CLASSES:
            self.assertEqual(bench["planted_by_class"][cls], 6, f"missing class {cls}")
        # CRITICAL INVARIANT: every planted defect passes keep_finemath_checked_arithmetic!
        for case in bench["cases"]:
            if case["channel"] == "planted_defect":
                self.assertTrue(case["passes_arithmetic_witness"], case["case_id"])
        # CRITICAL INVARIANT: GSM8K clean_positive controls MUST be strictly disjoint from planted
        # GSM8K cases!
        planted_qs = {
            c["document"].split("## Step-by-step Solution")[0].strip()
            for c in bench["cases"]
            if c["channel"] == "planted_defect"
            and c["subtype"] in ("swapped_question", "conclusion_hijack")
        }
        for c in bench["cases"]:
            if c["channel"] == "clean_positive" and c["subtype"] == "gsm8k_worked":
                self.assertNotIn(
                    c["document"].split("## Step-by-step Solution")[0].strip(), planted_qs
                )

        # Oracle replies
        oracle = {}
        for c in bench["cases"]:
            if c["expected_decision"] == "admit":
                oracle[c["case_id"]] = {
                    "status": "scored",
                    "answers_asked_question": "yes",
                    "reasoning_valid": "valid",
                    "educational_substance": "high",
                }
            else:
                oracle[c["case_id"]] = {
                    "status": "scored",
                    "answers_asked_question": "no",
                    "reasoning_valid": "flawed",
                    "educational_substance": "low",
                }
        rep = evaluate_finemath_check(bench, oracle)
        self.assertTrue(rep["passed"], rep["failures"])
        self.assertEqual(rep["metrics"]["planted_overall"]["rate"], 1.0)
        self.assertEqual(rep["metrics"]["clean_positive_fpr"]["rate"], 0.0)
        self.assertEqual(rep["metrics"]["real_finemath_positive_fpr"]["rate"], 0.0)

        # Format-biased scorer (admits ONLY GSM8K templates, rejects all real FineMath pages) ->
        # MUST FAIL!
        format_biased = dict(oracle)
        for c in bench["cases"]:
            if c["channel"] == "clean_positive" and c["subtype"] != "gsm8k_worked":
                format_biased[c["case_id"]] = {
                    "status": "scored",
                    "answers_asked_question": "no",
                    "reasoning_valid": "flawed",
                    "educational_substance": "low",
                }
        rep_fmt = evaluate_finemath_check(bench, format_biased)
        self.assertFalse(rep_fmt["passed"])
        self.assertTrue(any("real_finemath_positive_fpr" in f for f in rep_fmt["failures"]))

        # Break ONLY conclusion_hijack (RMS-vs-mean-square twin) -> MUST FAIL!
        broken = dict(oracle)
        for c in bench["cases"]:
            if c["subtype"] == "conclusion_hijack":
                broken[c["case_id"]] = {
                    "status": "scored",
                    "answers_asked_question": "yes",
                    "reasoning_valid": "valid",
                    "educational_substance": "high",
                }
        rep_bad = evaluate_finemath_check(bench, broken)
        self.assertFalse(rep_bad["passed"])
        self.assertTrue(any("conclusion_hijack" in f for f in rep_bad["failures"]))

    def test_windowed_excerpt_for_oversize_doc_and_worker_roundtrip(self):
        long_doc = "BEGIN " + ("x = 2 + 2 = 4\n" * 4000) + " END"
        excerpt, was_windowed = build_bounded_finemath_excerpt(
            long_doc, max_full_chars=5000, slice_chars=400
        )
        self.assertTrue(was_windowed)
        self.assertLess(len(excerpt), 2000)
        prompt = make_finemath_prompt(long_doc, max_doc_chars=5000)
        self.assertIn('"document_windowed":true', prompt)

        with tempfile.TemporaryDirectory() as tmp:
            qpath = Path(tmp) / "fm.jsonl"
            rpath = Path(tmp) / "fm_receipt.jsonl"
            qmeta = write_finemath_worker_queue(
                [("fm1", "2 + 2 = 4 because we add two and two."), ("fm2", long_doc)],
                qpath,
                max_prompt_tokens=18000,
                max_completion_tokens=192,
            )
            replies_out = [
                json.dumps(
                    {
                        "status": "scored",
                        "answers_asked_question": "yes",
                        "reasoning_valid": "valid",
                        "educational_substance": "high",
                    }
                ),
                json.dumps(
                    {
                        "status": "scored",
                        "answers_asked_question": "no",
                        "reasoning_valid": "flawed",
                        "educational_substance": "low",
                    }
                ),
            ]

            def gen(idx, req):
                return worker_reply(
                    req["request_id"],
                    replies_out[idx % len(replies_out)],
                    completion=18,
                    reasoning=6,
                )

            with replicas(gen) as (endpoints, _):
                argv = [
                    "--queue",
                    str(qpath),
                    "--queue-sha256",
                    qmeta["queue_sha256"],
                    "--receipt",
                    str(rpath),
                    "--schema",
                    worker.SCHEMA,
                    "--checkpoint",
                    CHECKPOINT,
                    "--revision",
                    REVISION,
                    "--max-prompt-tokens",
                    str(qmeta["max_prompt_tokens_total"]),
                    "--max-completion-tokens",
                    str(qmeta["max_completion_tokens_total"]),
                    "--wall-seconds",
                    "10",
                    "--request-timeout-seconds",
                    "2",
                    *(v for ep in endpoints for v in ("--endpoint", ep)),
                ]
                self.assertEqual(worker.main(argv), 0)
            parsed, usage = load_finemath_replies_from_receipt(rpath)
            self.assertEqual(parse_finemath_verdict(parsed["fm1"])[0], "admit")
            self.assertEqual(parse_finemath_verdict(parsed["fm2"])[0], "reject")
            self.assertEqual(usage["scored"], 2)
            self.assertGreater(usage["c_data_flops"], 0)


class TestQwenFineMathPrepack(unittest.TestCase):
    def test_refuses_when_check_failed(self):
        cands = [
            FineMathCandidate(f"d{i}", f"h{i % 10}.edu", 1000, length_bucket(1000), 4)
            for i in range(40)
        ]
        failed = {
            "schema": FINEMATH_CHECK_SCHEMA,
            "passed": False,
            "failures": ["planted_conclusion_hijack_tpr 0.0 < 0.85"],
        }
        with self.assertRaises(ValueError):
            select_finemath_checked_prepack(cands, {}, target_tokens=10_000, check_report=failed)

    def test_host_cap_length_guard_and_zero_rejects_admitted(self):
        cands = []
        replies = {}
        for i in range(300):
            # Host 0 tries to dominate admitted high-substance docs; host cap must prevent collapse
            host = "dominant.edu" if i < 120 else f"host_{i % 25}.org"
            toks = 400 if i % 3 == 0 else (1200 if i % 3 == 1 else 3000)
            c = FineMathCandidate(
                f"doc_{i}", host, toks, length_bucket(toks), 4, is_known_good=(i % 15 == 0)
            )
            cands.append(c)
            if i % 5 == 1:
                replies[c.doc_id] = {
                    "status": "scored",
                    "answers_asked_question": "no",
                    "reasoning_valid": "flawed",
                    "educational_substance": "low",
                }
            else:
                replies[c.doc_id] = {
                    "status": "scored",
                    "answers_asked_question": "yes",
                    "reasoning_valid": "valid",
                    "educational_substance": "high" if host == "dominant.edu" else "medium",
                }
        passed = {"schema": FINEMATH_CHECK_SCHEMA, "passed": True, "failures": []}
        res = select_finemath_checked_prepack(
            cands, replies, target_tokens=120_000, check_report=passed, seed=42
        )
        self.assertTrue(res["guards_passed"], res["guard_failures"])
        self.assertGreaterEqual(res["selected_tokens"], 120_000)
        self.assertEqual(res["selected_verdict_tokens"].get("reject", 0), 0)
        self.assertGreater(res["baseline_verdict_tokens"].get("reject", 0), 0)
        self.assertLessEqual(res["length_tvd"], 0.08)

    def test_combined_tinygsm_and_finemath_budget_under_96_h200_hours(self):
        tg_p = price_tinygsm_scoring(num_scored_candidates=85_000, num_check_cases=625)
        fm_p = price_finemath_scoring(num_scored_docs=70_000, num_check_cases=1_000)
        comb = price_combined_qwen_budget(tg_p, fm_p)
        self.assertTrue(comb["within_96_h200_gpu_hours_realistic"], comb)
        self.assertTrue(comb["within_96_h200_gpu_hours_conservative"], comb)

    def test_three_lane_full_coverage_finemath_budget_and_nothink_worker_roundtrip(self):
        from scripts.data_audit.qwen_finemath_check import compare_excerpt_window_recall
        from scripts.data_audit.qwen_finemath_prepack import (
            TARGET_CHECKED_MATH_TOKENS,
            price_sft_thinking_ab_preflight,
            price_three_lane_qwen_budget,
        )
        from scripts.data_audit.qwen_python_synth_prepack import (
            price_python_synth_scoring,
        )
        from scripts.data_audit.reviewed_pretrain import emit_qwen_pt_data_config

        self.assertEqual(TARGET_CHECKED_MATH_TOKENS, 458_898_801)
        tg_p = price_tinygsm_scoring(
            num_scored_candidates=65_000, num_check_cases=625, enable_thinking=True
        )
        py_p = price_python_synth_scoring(
            num_scored_candidates=37_500,
            num_check_cases=391,
            avg_prompt_tokens=660,
            enable_thinking=True,
        )
        fm_p = price_finemath_scoring(
            num_scored_docs=368_000,
            num_check_cases=174,
            avg_prompt_tokens=1240,
            enable_thinking=False,
        )
        ab_p = price_sft_thinking_ab_preflight(625, 391)
        comb3 = price_three_lane_qwen_budget(tg_p, py_p, fm_p, sft_ab_preflight_price=ab_p)
        self.assertTrue(comb3["within_96_h200_gpu_hours_realistic"], comb3)
        self.assertTrue(comb3["within_96_h200_gpu_hours_conservative"], comb3)
        self.assertLessEqual(comb3["conservative_h200_gpu_hours"], 96.0)
        self.assertLessEqual(ab_p["conservative_h200_gpu_hours"], 0.65)
        # Verify exact incremental A/B accounting (no check-arm double-counting) and exact FLOP == 2
        # * P * tokens parity!
        self.assertEqual(comb3["sft_ab_incremental_arm"], "enable_thinking_false_only")
        ap = tg_p["active_params"]
        self.assertEqual(
            comb3["combined_c_data_expected_flops"],
            2
            * ap
            * (comb3["combined_prompt_tokens"] + comb3["combined_expected_completion_tokens"]),
        )
        self.assertEqual(
            comb3["combined_c_data_conservative_flops"],
            2
            * ap
            * (comb3["combined_prompt_tokens"] + comb3["combined_conservative_completion_tokens"]),
        )
        self.assertEqual(
            comb3["combined_c_data_upper_flops"],
            2 * ap * (comb3["combined_prompt_tokens"] + comb3["combined_max_completion_tokens"]),
        )

        # Head+mid+tail preserves mid-document defects on long >6K-char docs whereas head+tail loses
        # 100%!
        long_doc = "Because 12 + 8 = 20, we solve step by step.\n" + (
            "Detailed derivation paragraph. " * 250
        )
        rec = compare_excerpt_window_recall([long_doc], max_docs=1)
        self.assertEqual(rec["tested_long_docs"], 1)
        self.assertEqual(rec["head_mid_tail_retained"], 1)
        self.assertEqual(rec["head_tail_retained"], 0)

        # Worker mock-HTTP round-trip with enable_thinking=False & omitted completion_tokens_details
        # (reasoning_tokens=None)!
        with tempfile.TemporaryDirectory() as tmp:
            qpath = Path(tmp) / "fm_nt.jsonl"
            rpath = Path(tmp) / "fm_nt_receipt.jsonl"
            qmeta = write_finemath_worker_queue(
                [("fm_nt1", "Because 5 + 7 = 12, the total is 12.")],
                qpath,
                max_prompt_tokens=3072,
                max_completion_tokens=96,
                enable_thinking=False,
            )
            self.assertFalse(qmeta["enable_thinking"])
            ans = json.dumps(
                {
                    "status": "scored",
                    "answers_asked_question": "yes",
                    "reasoning_valid": "valid",
                    "educational_substance": "high",
                }
            )

            def gen_nt(idx, req):
                self.assertFalse(req["chat_template_kwargs"]["enable_thinking"])
                self.assertFalse(req["include_reasoning"])
                rep = worker_reply(req["request_id"], ans, completion=22, reasoning=0)
                rep["usage"].pop("completion_tokens_details", None)
                return rep

            with replicas(gen_nt) as (endpoints, _):
                argv = [
                    "--queue",
                    str(qpath),
                    "--queue-sha256",
                    qmeta["queue_sha256"],
                    "--receipt",
                    str(rpath),
                    "--schema",
                    worker.SCHEMA,
                    "--checkpoint",
                    CHECKPOINT,
                    "--revision",
                    REVISION,
                    "--max-prompt-tokens",
                    str(qmeta["max_prompt_tokens_total"]),
                    "--max-completion-tokens",
                    str(qmeta["max_completion_tokens_total"]),
                    "--wall-seconds",
                    "10",
                    "--request-timeout-seconds",
                    "2",
                    *(v for ep in endpoints for v in ("--endpoint", ep)),
                ]
                self.assertEqual(worker.main(argv), 0)
            parsed, usage = load_finemath_replies_from_receipt(rpath)
            self.assertEqual(usage["scored"], 1)
            self.assertEqual(usage["unusable"], 0)
            self.assertEqual(parse_finemath_verdict(parsed["fm_nt1"])[0], "admit")

            # PT config emitter: active Qwen + automatic fallback validated live against §7
            # prepare_data.py
            from nanochat.datapipe import load_filter
            from scripts.prepare_data import build_config, check_catalog

            p_act = Path(tmp) / "pt_qwen.json"
            p_fb = Path(tmp) / "pt_fb.json"
            c_act = emit_qwen_pt_data_config(
                p_act, finemath_checked_data_flops=123456, finemath_qwen_passed=True
            )
            c_fb = emit_qwen_pt_data_config(p_fb, finemath_qwen_passed=False)
            for bad_passed in ("false", 1, 0, None):
                with self.assertRaises(ValueError):
                    emit_qwen_pt_data_config(
                        p_act, finemath_checked_data_flops=123456, finemath_qwen_passed=bad_passed
                    )
            for pt_cfg in (c_act, c_fb):
                self.assertEqual(set(pt_cfg.keys()), {"comment", "pretrain"})
                self.assertEqual(build_config(pt_cfg, only={"__none__"}), {})
                for name, spec in pt_cfg["pretrain"].items():
                    check_catalog("pretrain", name, spec)
                    if "filter" in spec:
                        self.assertTrue(callable(load_filter(spec["filter"])))
            self.assertEqual(c_act["pretrain"]["final_finemath_checked"]["data_flops"], 123456)
            self.assertIn(
                "keep_finemath_checked_qwen_selected",
                c_act["pretrain"]["final_finemath_checked"]["filter"],
            )
            self.assertEqual(c_fb["pretrain"]["final_finemath_checked"]["data_flops"], 0)
            self.assertIn(
                "keep_finemath_checked_clean", c_fb["pretrain"]["final_finemath_checked"]["filter"]
            )

    def test_host_diverse_fill_preserves_unique_hosts_under_30pct_rejection(self):
        cands = []
        replies = {}
        # 200 single-doc hosts + 200 multi-doc hosts across 3 length buckets, 30% rejected
        for i in range(400):
            host = f"unique_{i}.edu" if i < 200 else f"common_{i % 25}.org"
            toks = 400 if i % 3 == 0 else (1200 if i % 3 == 1 else 2800)
            c = FineMathCandidate(
                f"d_{i}", host, toks, length_bucket(toks), 5, is_known_good=(i < 20)
            )
            cands.append(c)
            if i % 10 in (1, 4, 7):
                replies[c.doc_id] = {
                    "status": "scored",
                    "answers_asked_question": "no",
                    "reasoning_valid": "flawed",
                    "educational_substance": "low",
                }
            else:
                replies[c.doc_id] = {
                    "status": "scored",
                    "answers_asked_question": "yes",
                    "reasoning_valid": "valid",
                    "educational_substance": "high",
                }
        passed = {"schema": FINEMATH_CHECK_SCHEMA, "passed": True, "failures": []}
        res = select_finemath_checked_prepack(
            cands,
            replies,
            target_tokens=280_000,
            check_report=passed,
            seed=42,
            max_length_tvd=0.05,
            min_unique_host_retention=0.85,
        )
        self.assertTrue(res["guards_passed"], res["guard_failures"])
        self.assertGreaterEqual(res["unique_host_retention"], 0.85)
        self.assertLessEqual(res["length_tvd"], 0.05)

    def test_evaluate_finemath_check_enforces_unusable_and_finish_reason_stop_gates(self):
        gsm_docs = [_make_gsm_doc(i) for i in range(1, 45)]
        noise_docs = [_make_noise_doc(i) for i in range(1, 20)]
        nat_neg = [
            ("rms_mean_square", "Calculate the mean-square speed. <v^2> = 8.8e4, RMS = 296 m/s.")
        ]
        nat_pos = [
            (
                f"socratic_pos_{i}",
                f"Question: Find 2 * {i} + 3. Because 2 * {i} = {2 * i}, adding 3 gives "
                f"{2 * i + 3}.",
            )
            for i in range(1, 7)
        ]
        bench = build_finemath_check_benchmark(
            checked_finemath_docs=[],
            gsm8k_docs=gsm_docs,
            fineweb_noise_docs=noise_docs,
            natural_negatives=nat_neg,
            natural_positives=nat_pos,
            per_planted_class=6,
            clean_gsm8k_positives=12,
            seed=42,
        )
        oracle = {}
        for c in bench["cases"]:
            if c["expected_decision"] == "admit":
                oracle[c["case_id"]] = {
                    "status": "scored",
                    "answers_asked_question": "yes",
                    "reasoning_valid": "valid",
                    "educational_substance": "high",
                }
            else:
                oracle[c["case_id"]] = {
                    "status": "scored",
                    "answers_asked_question": "no",
                    "reasoning_valid": "flawed",
                    "educational_substance": "low",
                }
        # 1) High unusable/non-stop replies (>5%) MUST FAIL evaluate_finemath_check!
        unusable_replies = dict(oracle)
        for idx, c in enumerate(bench["cases"]):
            if idx % 10 == 0:
                unusable_replies[c["case_id"]] = {"status": "unusable", "reason": "length"}
        rep_unusable = evaluate_finemath_check(bench, unusable_replies)
        self.assertFalse(rep_unusable["passed"])
        self.assertTrue(
            any("unusable_or_abstain_rate" in f for f in rep_unusable["failures"]),
            rep_unusable["failures"],
        )
        self.assertTrue(
            any("finish_reason_stop_rate" in f for f in rep_unusable["failures"]),
            rep_unusable["failures"],
        )

        # 2) Passing replies paired with low finish_reason_stop_rate in usage_summary MUST ALSO
        # FAIL!
        rep_bad_usage = evaluate_finemath_check(
            bench,
            oracle,
            usage_summary={
                "total_cases": len(bench["cases"]),
                "finish_reason_stop_rate": 0.90,
                "unusable_rate": 0.10,
            },
        )
        self.assertFalse(rep_bad_usage["passed"])
        self.assertTrue(
            any("finish_reason_stop_rate" in f for f in rep_bad_usage["failures"]),
            rep_bad_usage["failures"],
        )

        # 3) Reply log loader preserves unusable entries & reports finish_reason_stop_rate
        # accurately
        with tempfile.TemporaryDirectory() as tmp:
            rpath = Path(tmp) / "receipt.jsonl"
            rows = [
                {
                    "event": "complete",
                    "type": "finemath_audit",
                    "id": "c1",
                    "status": "scored",
                    "score": {
                        "answers_asked_question": "yes",
                        "reasoning_valid": "valid",
                        "educational_substance": "high",
                    },
                    "usage": {"prompt_tokens": 100, "completion_tokens": 20},
                },
                {
                    "event": "complete",
                    "type": "finemath_audit",
                    "id": "c2",
                    "status": "unusable",
                    "reason": "length",
                    "usage": {"prompt_tokens": 100, "completion_tokens": 96},
                },
            ]
            rpath.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            parsed, usage = load_finemath_replies_from_receipt(rpath)
            self.assertEqual(parsed["c2"]["status"], "unusable")
            self.assertEqual(parse_finemath_verdict(parsed["c2"])[0], "abstain")
            self.assertEqual(usage["finish_reason_stop_count"], 1)
            self.assertAlmostEqual(usage["finish_reason_stop_rate"], 0.5)
            self.assertAlmostEqual(usage["unusable_rate"], 0.5)

    def test_write_pt_allowlist_and_zero_wrap_build_allowlist_separation(self):
        import os

        from nanochat.datapipe import doc_key
        from scripts.data_audit.qwen_finemath_prepack import write_pt_allowlist
        from scripts.data_audit.reviewed_pretrain import (
            keep_finemath_checked_qwen_selected,
        )

        cands = []
        replies = {}
        texts = {}
        for i in range(400):
            txt = (
                f"Worked Example {i}: Since {10 + i} + 5 = {15 + i}, multiplying by 2 gives "
                f"{2 * (15 + i)}."
            )
            dk = doc_key(txt)
            host = f"unique_{i}.edu" if i < 200 else f"common_{i % 25}.org"
            toks = 400 if i % 3 == 0 else (1200 if i % 3 == 1 else 2800)
            c = FineMathCandidate(
                f"d_{i}", host, toks, length_bucket(toks), 5, is_known_good=(i < 20), doc_key=dk
            )
            cands.append(c)
            texts[c.doc_id] = txt
            if i % 10 in (1, 4, 7):
                replies[c.doc_id] = {
                    "status": "scored",
                    "answers_asked_question": "no",
                    "reasoning_valid": "flawed",
                    "educational_substance": "low",
                }
            else:
                replies[c.doc_id] = {
                    "status": "scored",
                    "answers_asked_question": "yes",
                    "reasoning_valid": "valid",
                    "educational_substance": "high",
                }

        passed = {"schema": FINEMATH_CHECK_SCHEMA, "passed": True, "failures": []}
        # Target is ~50% of pool -> ~70% admitted gives ~1.4x headroom in build_allowlist!
        res = select_finemath_checked_prepack(
            cands,
            replies,
            target_tokens=280_000,
            check_report=passed,
            seed=42,
            max_length_tvd=0.05,
            min_unique_host_retention=0.85,
        )
        self.assertTrue(res["guards_passed"], res["guard_failures"])
        ba = res["build_allowlist"]
        self.assertTrue(ba["meets_1p25x_zero_wrap_headroom"], ba)
        self.assertEqual(ba["reject_tokens"], 0)
        self.assertTrue(ba["all_fixed_dose_selected_included"])
        self.assertTrue(ba["doc_keys_populated"])
        self.assertGreater(ba["doc_count"], len(res["selected_doc_ids"]))

        admitted_id = res["build_allowlist_doc_ids"][0]
        rejected_id = next(
            c.doc_id for c in cands if c.doc_id not in set(res["build_allowlist_doc_ids"])
        )
        prev = {
            k: os.environ.get(k)
            for k in (
                "CS433_FINEMATH_CHECKED_ALLOWLIST",
                "CS433_FINEMATH_CHECKED_ALLOWLIST_SHA256",
                "CS433_FINEMATH_CHECKED_FALLBACK",
            )
        }
        try:
            with tempfile.TemporaryDirectory() as tmp:
                p = Path(tmp) / "pt_allow.json"
                meta = write_pt_allowlist(p, res["build_allowlist_doc_keys"])
                self.assertEqual(meta["doc_count"], ba["doc_count"])
                os.environ.pop("CS433_FINEMATH_CHECKED_FALLBACK", None)
                os.environ["CS433_FINEMATH_CHECKED_ALLOWLIST"] = str(p)
                os.environ["CS433_FINEMATH_CHECKED_ALLOWLIST_SHA256"] = meta["sha256"]
                self.assertTrue(
                    keep_finemath_checked_qwen_selected(
                        texts[admitted_id], {"text": texts[admitted_id]}
                    )
                )
                self.assertFalse(
                    keep_finemath_checked_qwen_selected(
                        texts[rejected_id], {"text": texts[rejected_id]}
                    )
                )
                os.environ["CS433_FINEMATH_CHECKED_ALLOWLIST_SHA256"] = "0" * 64
                with self.assertRaises(ValueError):
                    keep_finemath_checked_qwen_selected(
                        texts[admitted_id], {"text": texts[admitted_id]}
                    )
                os.environ["CS433_FINEMATH_CHECKED_FALLBACK"] = "1"
                self.assertTrue(
                    keep_finemath_checked_qwen_selected(
                        texts[rejected_id], {"text": texts[rejected_id]}
                    )
                )
        finally:
            for k, v in prev.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_three_lane_all_four_sft_thinking_modes_and_tokenizer_expansion_stress(self):
        import math

        from scripts.data_audit.qwen_finemath_prepack import (
            price_sft_thinking_ab_preflight,
            price_three_lane_qwen_budget,
        )
        from scripts.data_audit.qwen_python_synth_prepack import (
            price_python_synth_scoring,
        )

        tg_t = price_tinygsm_scoring(
            num_scored_candidates=60_000,
            num_check_cases=625,
            avg_prompt_tokens=198,
            enable_thinking=True,
        )
        tg_f = price_tinygsm_scoring(
            num_scored_candidates=60_000,
            num_check_cases=625,
            avg_prompt_tokens=198,
            max_completion_tokens=96,
            expected_completion_tokens=45,
            conservative_mean_completion_tokens=60,
            enable_thinking=False,
        )
        py_t = price_python_synth_scoring(
            num_scored_candidates=37_500,
            num_check_cases=391,
            avg_prompt_tokens=660,
            enable_thinking=True,
        )
        py_f = price_python_synth_scoring(
            num_scored_candidates=37_500,
            num_check_cases=391,
            avg_prompt_tokens=660,
            max_completion_tokens=96,
            expected_completion_tokens=45,
            conservative_mean_completion_tokens=60,
            enable_thinking=False,
        )
        fm_p = price_finemath_scoring(
            num_scored_docs=368_000,
            num_check_cases=174,
            avg_prompt_tokens=1175,
            enable_thinking=False,
        )
        ab_p = price_sft_thinking_ab_preflight(
            625, 391, tinygsm_avg_prompt_tokens=198, python_synth_avg_prompt_tokens=660
        )

        expected_arms = {
            (True, True): ("enable_thinking_false_only", 625 + 391),
            (True, False): ("tinygsm_false_and_python_synth_true", 625 + 391),
            (False, True): ("tinygsm_true_and_python_synth_false", 625 + 391),
            (False, False): ("enable_thinking_true_only", 625 + 391),
        }
        ap = tg_t["active_params"]
        for (tg_m, py_m), (exp_arm, exp_ab_calls) in expected_arms.items():
            tg_p = tg_t if tg_m else tg_f
            py_p = py_t if py_m else py_f
            comb = price_three_lane_qwen_budget(tg_p, py_p, fm_p, sft_ab_preflight_price=ab_p)
            self.assertEqual(comb["sft_ab_incremental_arm"], exp_arm)
            self.assertEqual(
                comb["combined_calls"],
                tg_p["total_calls"] + py_p["total_calls"] + fm_p["total_calls"] + exp_ab_calls,
            )
            self.assertEqual(
                comb["combined_c_data_expected_flops"],
                2
                * ap
                * (comb["combined_prompt_tokens"] + comb["combined_expected_completion_tokens"]),
            )
            self.assertEqual(
                comb["sft_ab_incremental_expected_flops"],
                comb["sft_ab_incremental_flops_by_lane"]["tinygsm"]["expected"]
                + comb["sft_ab_incremental_flops_by_lane"]["python_synth"]["expected"],
            )
            self.assertTrue(comb["within_96_h200_gpu_hours_conservative"], comb)

        # +10% Qwen tokenizer-expansion stress check MUST stay <= 96.0 conservative H200h (at real
        # 198/660/1175 prompt BPE)!
        mult = 1.10
        tg_s = price_tinygsm_scoring(
            num_scored_candidates=60_000,
            num_check_cases=625,
            avg_prompt_tokens=math.ceil(198 * mult),
            enable_thinking=True,
        )
        py_s = price_python_synth_scoring(
            num_scored_candidates=37_500,
            num_check_cases=391,
            avg_prompt_tokens=math.ceil(660 * mult),
            enable_thinking=True,
        )
        fm_s = price_finemath_scoring(
            num_scored_docs=368_000,
            num_check_cases=174,
            avg_prompt_tokens=math.ceil(1175 * mult),
            enable_thinking=False,
        )
        ab_s = price_sft_thinking_ab_preflight(
            625,
            391,
            tinygsm_avg_prompt_tokens=math.ceil(198 * mult),
            python_synth_avg_prompt_tokens=math.ceil(660 * mult),
        )
        comb_s = price_three_lane_qwen_budget(tg_s, py_s, fm_s, sft_ab_preflight_price=ab_s)
        self.assertTrue(comb_s["within_96_h200_gpu_hours_conservative"], comb_s)
        self.assertLessEqual(comb_s["conservative_h200_gpu_hours"], 96.0)

    def test_build_allowlist_length_strata_keep_high_and_guard_low_headroom(
        self,
    ):
        passed = {"schema": FINEMATH_CHECK_SCHEMA, "passed": True, "failures": []}

        # 1) Length-skewed rejection (50% short / 25% med / 10% long reject, ~35% high substance,
        # plus a dominant admitted host): stratified 1.35x build_allowlist MUST keep length_tvd <=
        # 0.05,
        # preserve high-substance share (beating unstratified dump-all by >10 pp!), and obey
        # fixed-point host cap!
        cands = []
        replies = {}
        idx = 0
        for bucket_tok, n_docs, rej_mod in ((400, 240, 2), (1200, 240, 4), (2800, 240, 10)):
            for j in range(n_docs):
                host = "dominant.edu" if j % 10 == 0 else f"h_{idx % 45}.org"
                c = FineMathCandidate(
                    f"skew_{idx}",
                    host,
                    bucket_tok,
                    length_bucket(bucket_tok),
                    5,
                    doc_key=f"{idx:040x}",
                )
                cands.append(c)
                if j % rej_mod == 0:
                    replies[c.doc_id] = {
                        "status": "scored",
                        "answers_asked_question": "no",
                        "reasoning_valid": "flawed",
                        "educational_substance": "low",
                    }
                elif (
                    j % 20 < 8
                ):  # ~35% of total pool admitted as high, remainder admitted as medium
                    replies[c.doc_id] = {
                        "status": "scored",
                        "answers_asked_question": "yes",
                        "reasoning_valid": "valid",
                        "educational_substance": "high",
                    }
                else:
                    replies[c.doc_id] = {
                        "status": "scored",
                        "answers_asked_question": "na",
                        "reasoning_valid": "valid",
                        "educational_substance": "medium",
                    }
                idx += 1

        res = select_finemath_checked_prepack(
            cands,
            replies,
            target_tokens=480_000,
            check_report=passed,
            seed=42,
            max_length_tvd=0.05,
            min_unique_host_retention=0.85,
        )
        ba = res["build_allowlist"]
        self.assertTrue(res["guards_passed"], res["guard_failures"])
        self.assertTrue(ba["meets_1p25x_zero_wrap_headroom"], ba)
        self.assertLessEqual(ba["length_tvd_vs_baseline"], 0.05, ba)
        self.assertLessEqual(ba["max_host_share"], 0.21, ba)
        self.assertEqual(ba["reject_tokens"], 0)
        self.assertEqual(ba["abstain_tokens"], 0)
        # Compare high-substance token share against what naive dump-all would have yielded
        all_admitted_toks = sum(
            c.token_count
            for c in cands
            if replies[c.doc_id]["educational_substance"] in ("high", "medium")
        )
        all_high_toks = sum(
            c.token_count for c in cands if replies[c.doc_id]["educational_substance"] == "high"
        )
        naive_dump_all_high_share = all_high_toks / all_admitted_toks
        self.assertGreater(
            ba["high_substance_token_share"],
            naive_dump_all_high_share + 0.10,
            (ba, naive_dump_all_high_share),
        )
        self.assertGreaterEqual(
            res["selected_high_substance_token_share"], ba["high_substance_token_share"]
        )

        # 2) Low headroom (1.10x < 1.25x): guards_passed MUST be False with explicit failure
        # message!
        low_cands = []
        low_replies = {}
        for i in range(200):
            host = f"host_{i % 30}.edu"
            c = FineMathCandidate(
                f"low_{i}", host, 1000, length_bucket(1000), 5, doc_key=f"{1000 + i:040x}"
            )
            low_cands.append(c)
            if i < 110:
                low_replies[c.doc_id] = {
                    "status": "scored",
                    "answers_asked_question": "yes",
                    "reasoning_valid": "valid",
                    "educational_substance": "high",
                }
            else:
                low_replies[c.doc_id] = {
                    "status": "scored",
                    "answers_asked_question": "no",
                    "reasoning_valid": "flawed",
                    "educational_substance": "low",
                }
        res_low = select_finemath_checked_prepack(
            low_cands, low_replies, target_tokens=100_000, check_report=passed, seed=42
        )
        self.assertFalse(res_low["build_allowlist"]["meets_1p25x_zero_wrap_headroom"])
        self.assertFalse(res_low["guards_passed"])
        self.assertTrue(
            any("build_allowlist_headroom" in f for f in res_low["guard_failures"]),
            res_low["guard_failures"],
        )

        # 3) Abstain backfill into selected -> build_allowlist MUST also fail guards_passed!
        abs_cands = []
        abs_replies = {}
        for i in range(200):
            host = f"host_{i % 30}.edu"
            c = FineMathCandidate(
                f"abs_{i}", host, 1000, length_bucket(1000), 5, doc_key=f"{2000 + i:040x}"
            )
            abs_cands.append(c)
            if i < 95:
                abs_replies[c.doc_id] = {
                    "status": "scored",
                    "answers_asked_question": "yes",
                    "reasoning_valid": "valid",
                    "educational_substance": "high",
                }
            else:
                abs_replies[c.doc_id] = {"status": "abstain"}
        res_abs = select_finemath_checked_prepack(
            abs_cands, abs_replies, target_tokens=100_000, check_report=passed, seed=42
        )
        self.assertGreater(res_abs["build_allowlist"]["abstain_tokens"], 0)
        self.assertFalse(res_abs["guards_passed"])
        self.assertTrue(
            any("build_allowlist_abstain_tokens" in f for f in res_abs["guard_failures"]),
            res_abs["guard_failures"],
        )

        # 4) build_headroom_multiplier validation rejects < 1.25, NaN, inf, and bool
        for bad_mult in (1.15, 1.0, 0.5, float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                select_finemath_checked_prepack(
                    cands,
                    replies,
                    target_tokens=480_000,
                    check_report=passed,
                    seed=42,
                    build_headroom_multiplier=bad_mult,
                )

        # 5) Adaptive quota pullback: when one bucket caps at ~1.20x supply and caller asks for
        # 1.50x,
        # pulling surplus bucket quotas smoothly toward 1.25x recovers guards_passed=True & TVD <=
        # 0.05!
        pb_cands, pb_replies = [], {}
        pidx = 0
        for btok, ndocs, rej_pct in ((500, 300, 0.40), (1000, 150, 0.10), (2500, 60, 0.10)):
            n_rej = round(ndocs * rej_pct)
            for j in range(ndocs):
                c = FineMathCandidate(
                    f"pb_{pidx}",
                    f"h_{pidx % 40}.edu",
                    btok,
                    length_bucket(btok),
                    5,
                    doc_key=f"{3000 + pidx:040x}",
                )
                pb_cands.append(c)
                if j < n_rej:
                    pb_replies[c.doc_id] = {
                        "status": "scored",
                        "answers_asked_question": "no",
                        "reasoning_valid": "flawed",
                        "educational_substance": "low",
                    }
                else:
                    pb_replies[c.doc_id] = {
                        "status": "scored",
                        "answers_asked_question": "yes",
                        "reasoning_valid": "valid",
                        "educational_substance": "high",
                    }
                pidx += 1
        res_pb = select_finemath_checked_prepack(
            pb_cands,
            pb_replies,
            target_tokens=225_000,
            check_report=passed,
            seed=42,
            build_headroom_multiplier=1.50,
        )
        self.assertTrue(res_pb["guards_passed"], res_pb["guard_failures"])
        self.assertTrue(
            res_pb["build_allowlist"]["meets_1p25x_zero_wrap_headroom"], res_pb["build_allowlist"]
        )
        self.assertLessEqual(
            res_pb["build_allowlist"]["length_tvd_vs_baseline"], 0.05, res_pb["build_allowlist"]
        )
        self.assertLess(
            res_pb["build_allowlist"]["effective_target_tokens"],
            res_pb["build_allowlist"]["target_tokens"],
        )

        # 6) Pass B2 dynamic min-fill-ratio top-off: when short bucket exhausts early and Pass B2
        # must
        # top off to 1.25x from both med & long surplus buckets, BOTH surplus buckets share the
        # top-off
        #    proportionally instead of dumping 100% into a single bucket!
        b2_cands, b2_replies = [], {}
        bidx = 0
        for btok, ndocs, rej_pct in ((500, 240, 0.50), (1000, 160, 0.10), (2500, 64, 0.10)):
            n_rej = round(ndocs * rej_pct)
            for j in range(ndocs):
                c = FineMathCandidate(
                    f"b2_{bidx}",
                    f"h_{bidx % 40}.edu",
                    btok,
                    length_bucket(btok),
                    5,
                    doc_key=f"{4000 + bidx:040x}",
                )
                b2_cands.append(c)
                if j < n_rej:
                    b2_replies[c.doc_id] = {
                        "status": "scored",
                        "answers_asked_question": "no",
                        "reasoning_valid": "flawed",
                        "educational_substance": "low",
                    }
                else:
                    b2_replies[c.doc_id] = {
                        "status": "scored",
                        "answers_asked_question": "yes",
                        "reasoning_valid": "valid",
                        "educational_substance": "high",
                    }
                bidx += 1
        res_b2 = select_finemath_checked_prepack(
            b2_cands,
            b2_replies,
            target_tokens=220_000,
            check_report=passed,
            seed=42,
            build_headroom_multiplier=1.25,
        )
        b2_ids = set(res_b2["build_allowlist_doc_ids"])
        med_toks = sum(
            c.token_count
            for c in b2_cands
            if c.doc_id in b2_ids and c.length_bucket == "med_600_2000"
        )
        long_toks = sum(
            c.token_count
            for c in b2_cands
            if c.doc_id in b2_ids and c.length_bucket == "long_2000_16384"
        )
        # Both med & long have equal 160k pool supply -> balanced Pass B2 keeps them within 5% of
        # each other
        self.assertLess(
            abs(med_toks - long_toks) / max(1, med_toks + long_toks), 0.05, (med_toks, long_toks)
        )

    def test_build_allowlist_host_cap_fixed_point_and_worker_truncated_receipt_fails_gate(self):
        # 1) Dominant admitted host MUST NOT exceed max_host_share_ceiling in build_allowlist!
        cands = []
        replies = {}
        for i in range(400):
            host = "dominant.com" if i < 60 else f"other_{i % 31}.edu"
            cands.append(
                FineMathCandidate(f"d_{i}", host, 1000, length_bucket(1000), 5, doc_key=f"{i:040x}")
            )
            if host == "dominant.com" or i % 3 == 0:
                replies[f"d_{i}"] = {
                    "status": "scored",
                    "answers_asked_question": "yes",
                    "reasoning_valid": "valid",
                    "educational_substance": "high",
                }
            else:
                replies[f"d_{i}"] = {
                    "status": "scored",
                    "answers_asked_question": "no",
                    "reasoning_valid": "flawed",
                    "educational_substance": "low",
                }
        passed = {"schema": FINEMATH_CHECK_SCHEMA, "passed": True, "failures": []}
        res = select_finemath_checked_prepack(
            cands, replies, target_tokens=100_000, check_report=passed, seed=42
        )
        self.assertTrue(res["guards_passed"], res["guard_failures"])
        self.assertLessEqual(
            res["build_allowlist"]["max_host_share"], 0.205, res["build_allowlist"]
        )

        # 2) Real worker mock-HTTP run with 10% truncated (finish_reason="length") replies MUST FAIL
        # Mode-0 gate!
        gsm_docs = [_make_gsm_doc(i) for i in range(1, 45)]
        noise_docs = [_make_noise_doc(i) for i in range(1, 20)]
        nat_neg = [
            ("rms_mean_square", "Calculate the mean-square speed. <v^2> = 8.8e4, RMS = 296 m/s.")
        ]
        nat_pos = [
            (
                f"socratic_pos_{i}",
                f"Question: Find 2 * {i} + 3. Because 2 * {i} = {2 * i}, adding 3 gives "
                f"{2 * i + 3}.",
            )
            for i in range(1, 7)
        ]
        bench = build_finemath_check_benchmark(
            checked_finemath_docs=[],
            gsm8k_docs=gsm_docs,
            fineweb_noise_docs=noise_docs,
            natural_negatives=nat_neg,
            natural_positives=nat_pos,
            per_planted_class=6,
            clean_gsm8k_positives=12,
            seed=42,
        )
        items = [(c["case_id"], c["document"]) for c in bench["cases"]]
        expected_by_id = {c["case_id"]: c["expected_decision"] for c in bench["cases"]}
        with tempfile.TemporaryDirectory() as tmp:
            qpath = Path(tmp) / "fm_trunc_q.jsonl"
            rpath = Path(tmp) / "fm_trunc_r.jsonl"
            qmeta = write_finemath_worker_queue(
                items,
                qpath,
                max_prompt_tokens=3072,
                max_completion_tokens=96,
                enable_thinking=False,
            )

            def gen_trunc(idx, req):
                if idx % 10 == 0:
                    ans = '{"status":"scored","answers_asked_question":"yes"'
                    rep = worker_reply(req["request_id"], ans, completion=96, reasoning=0)
                    rep["choices"][0]["finish_reason"] = "length"
                    rep["usage"].pop("completion_tokens_details", None)
                    return rep
                ans = json.dumps(
                    {
                        "status": "scored",
                        "answers_asked_question": "yes",
                        "reasoning_valid": "valid",
                        "educational_substance": "high",
                    }
                )
                rep = worker_reply(req["request_id"], ans, completion=22, reasoning=0)
                rep["usage"].pop("completion_tokens_details", None)
                return rep

            with replicas(gen_trunc) as (endpoints, _):
                argv = [
                    "--queue",
                    str(qpath),
                    "--queue-sha256",
                    qmeta["queue_sha256"],
                    "--receipt",
                    str(rpath),
                    "--schema",
                    worker.SCHEMA,
                    "--checkpoint",
                    CHECKPOINT,
                    "--revision",
                    REVISION,
                    "--max-prompt-tokens",
                    str(qmeta["max_prompt_tokens_total"]),
                    "--max-completion-tokens",
                    str(qmeta["max_completion_tokens_total"]),
                    "--wall-seconds",
                    "15",
                    "--request-timeout-seconds",
                    "2",
                    *(v for ep in endpoints for v in ("--endpoint", ep)),
                ]
                self.assertEqual(worker.main(argv), 0)
            parsed, usage = load_finemath_replies_from_receipt(rpath)
            self.assertGreater(usage["unusable"], 0)
            self.assertLess(usage["finish_reason_stop_rate"], 0.95)
            # Replace non-unusable replies with oracle so ONLY Mode-0 health fails
            for cid, exp_dec in expected_by_id.items():
                if parsed.get(cid, {}).get("status") != "unusable":
                    parsed[cid] = (
                        {
                            "status": "scored",
                            "answers_asked_question": "yes",
                            "reasoning_valid": "valid",
                            "educational_substance": "high",
                        }
                        if exp_dec == "admit"
                        else {
                            "status": "scored",
                            "answers_asked_question": "no",
                            "reasoning_valid": "flawed",
                            "educational_substance": "low",
                        }
                    )
            ev = evaluate_finemath_check(bench, parsed, usage_summary=usage)
            self.assertFalse(ev["passed"])
            self.assertTrue(
                any("finish_reason_stop_rate" in f for f in ev["failures"]), ev["failures"]
            )
            self.assertTrue(
                any("unusable_or_abstain_rate" in f for f in ev["failures"]), ev["failures"]
            )

    def test_oversize_bucket_abstain_does_not_poison_build_allowlist(self):
        """Regression test verifying Pass-1 bucket shortfall does not backfill abstain docs.

        Reproduces 38% reject + 2% abstain across a realistic 1.60M-equivalent (~2.45x raw supply)
        pool with a tiny `oversize_gt16384` (0.44% of docs) bucket whose admitted supply falls short
        of its Pass-1 bucket quota while total admitted supply across all buckets easily exceeds
        1.25x target_tokens. Verifies guards_passed == True, build_allowlist['abstain_tokens'] == 0,
        headroom >= 1.25x, and length_tvd <= 0.05 on both fixed-dose and build_allowlist.
        """
        import random

        rng = random.Random(2028)
        cands = []
        replies = {}
        # 2,000 docs: 9 oversize_gt16384 (0.45%), 250 long (12.5%), 741 med (37.05%), 1000 short
        # (50%)
        idx = 0
        # Explicitly make oversize_gt16384 fall short of Pass-1 budget with an abstain doc
        # available.
        for j in range(9):
            c = FineMathCandidate(
                f"ov_{idx}",
                f"uni_{j}.edu",
                20_000,
                length_bucket(20_000),
                5,
                windowed_excerpt=True,
                doc_key=f"{idx + 10000:040x}",
            )
            cands.append(c)
            if j < 3:
                replies[c.doc_id] = {
                    "status": "scored",
                    "answers_asked_question": "na",
                    "reasoning_valid": "valid",
                    "educational_substance": "high",
                }
            elif j == 3:
                replies[c.doc_id] = {"status": "abstain"}
            else:
                replies[c.doc_id] = {
                    "status": "scored",
                    "answers_asked_question": "no",
                    "reasoning_valid": "flawed",
                    "educational_substance": "low",
                }
            idx += 1

        for toks, count in ((400, 1000), (1200, 741), (3200, 250)):
            for _ in range(count):
                c = FineMathCandidate(
                    f"d_{idx}",
                    f"host_{idx % 120}.edu",
                    toks,
                    length_bucket(toks),
                    4,
                    windowed_excerpt=(toks > 1500),
                    doc_key=f"{idx + 10000:040x}",
                )
                cands.append(c)
                u = rng.random()
                if u < 0.38:
                    replies[c.doc_id] = {
                        "status": "scored",
                        "answers_asked_question": "no",
                        "reasoning_valid": "flawed",
                        "educational_substance": "low",
                    }
                elif u < 0.40:
                    replies[c.doc_id] = {"status": "abstain"}
                elif u < 0.75:
                    replies[c.doc_id] = {
                        "status": "scored",
                        "answers_asked_question": "na",
                        "reasoning_valid": "valid",
                        "educational_substance": "high",
                    }
                else:
                    replies[c.doc_id] = {
                        "status": "scored",
                        "answers_asked_question": "na",
                        "reasoning_valid": "valid",
                        "educational_substance": "medium",
                    }
                idx += 1

        total_toks = sum(c.token_count for c in cands)
        # ~2.45x raw supply ratio (matching 1.60M FineMath complement track draw over 994.3M target)
        target_tokens = round(total_toks / 2.45)
        passed = {"schema": FINEMATH_CHECK_SCHEMA, "passed": True, "failures": []}
        res = select_finemath_checked_prepack(
            cands,
            replies,
            target_tokens=target_tokens,
            check_report=passed,
            seed=42,
            max_length_tvd=0.05,
            min_unique_host_retention=0.85,
        )
        self.assertTrue(res["guards_passed"], res["guard_failures"])
        self.assertEqual(res["backfill_abstain_tokens"], 0)
        self.assertEqual(res["selected_verdict_tokens"].get("abstain", 0), 0)
        self.assertEqual(res["build_allowlist"]["abstain_tokens"], 0)
        self.assertEqual(res["build_allowlist"]["reject_tokens"], 0)
        self.assertGreaterEqual(res["build_allowlist"]["headroom_vs_target"], 1.25)
        self.assertLessEqual(res["length_tvd"], 0.05)
        self.assertLessEqual(res["build_allowlist"]["length_tvd_vs_baseline"], 0.05)

        # Edge case: admitted doc lies in a length bucket absent from baseline (e.g.
        # long_2000_16384)
        # while total host-feasible admit >= target_tokens -> Pass 2 MUST exhaust extra-bucket
        # admitted docs before abstain!
        ex_cands = []
        ex_replies = {}
        for i in range(120):
            c = FineMathCandidate(
                f"ex_m_{i}",
                f"ex_h_{i % 30}.edu",
                1000,
                length_bucket(1000),
                5,
                doc_key=f"{20000 + i:040x}",
            )
            ex_cands.append(c)
            if i < 95:
                ex_replies[c.doc_id] = {
                    "status": "scored",
                    "answers_asked_question": "yes",
                    "reasoning_valid": "valid",
                    "educational_substance": "high",
                }
            else:
                ex_replies[c.doc_id] = {"status": "abstain"}
        # 5,000-token long doc fits inside max_host_share_floor (8% * 100K = 8,000) and sits outside
        # baseline at seed 9
        ex_long = FineMathCandidate(
            "ex_long_0", "ex_uni_long.edu", 5_000, length_bucket(5_000), 5, doc_key=f"{29999:040x}"
        )
        ex_cands.append(ex_long)
        ex_replies["ex_long_0"] = {
            "status": "scored",
            "answers_asked_question": "yes",
            "reasoning_valid": "valid",
            "educational_substance": "high",
        }
        res_ex = select_finemath_checked_prepack(
            ex_cands, ex_replies, target_tokens=100_000, check_report=passed, seed=9
        )
        self.assertEqual(res_ex["backfill_abstain_tokens"], 0)
        self.assertEqual(res_ex["build_allowlist"]["abstain_tokens"], 0)
        self.assertIn("ex_long_0", res_ex["selected_doc_ids"])

    def test_attainable_and_absolute_host_retention_guards_with_single_doc_hosts(self):
        """Long-tail single-doc hosts rejected by Qwen cap attainable hosts; selector passes when
        retaining >=85% of attainable and >=50% raw, and fails on catastrophic host collapse."""
        passed = {"schema": FINEMATH_CHECK_SCHEMA, "passed": True, "failures": []}
        admit_r = {
            "status": "scored",
            "answers_asked_question": "yes",
            "reasoning_valid": "valid",
            "educational_substance": "high",
        }
        rej_r = {
            "status": "scored",
            "answers_asked_question": "no",
            "reasoning_valid": "flawed",
            "educational_substance": "low",
        }

        # 1) 40 admitted multi-doc hosts (4 docs each = 160 docs, 160K tok) + 30 rejected single-doc
        # junk hosts
        # Baseline picks ~50-60 hosts, admitted pool has exactly 40 hosts -> raw retention
        # ~0.67-0.78 >= 0.50,
        # attainable retention = 40/40 = 1.00 >= 0.85 -> guards_passed MUST be True!
        cands = []
        replies = {}
        idx = 0
        for h in range(40):
            for k in range(4):
                did = f"good_{h}_{k}"
                cands.append(
                    FineMathCandidate(
                        did,
                        f"good_{h}.edu",
                        1000,
                        length_bucket(1000),
                        4,
                        doc_key=f"{30000 + idx:040x}",
                    )
                )
                replies[did] = admit_r
                idx += 1
        for h in range(30):
            did = f"junk_{h}"
            cands.append(
                FineMathCandidate(
                    did,
                    f"junk_{h}.spam",
                    1000,
                    length_bucket(1000),
                    4,
                    doc_key=f"{30000 + idx:040x}",
                )
            )
            replies[did] = rej_r
            idx += 1

        res_ok = select_finemath_checked_prepack(
            cands, replies, target_tokens=100_000, check_report=passed, seed=42
        )
        self.assertTrue(res_ok["guards_passed"], res_ok["guard_failures"])
        self.assertEqual(res_ok["admitted_pool_unique_hosts"], 40)
        self.assertGreaterEqual(res_ok["attainable_unique_host_retention"], 0.85)
        self.assertGreaterEqual(res_ok["unique_host_retention"], 0.50)
        self.assertLess(res_ok["unique_host_retention"], 0.85)

        # 2) Catastrophic host collapse: 20 admitted hosts vs 80 rejected single-doc hosts -> raw
        # retention < 0.50 MUST FAIL!
        cands_bad = []
        replies_bad = {}
        idx2 = 0
        for h in range(20):
            for k in range(8):
                did = f"surv_{h}_{k}"
                cands_bad.append(
                    FineMathCandidate(
                        did,
                        f"surv_{h}.edu",
                        1000,
                        length_bucket(1000),
                        4,
                        doc_key=f"{40000 + idx2:040x}",
                    )
                )
                replies_bad[did] = admit_r
                idx2 += 1
        for h in range(80):
            did = f"drop_{h}"
            cands_bad.append(
                FineMathCandidate(
                    did,
                    f"drop_{h}.spam",
                    1000,
                    length_bucket(1000),
                    4,
                    doc_key=f"{40000 + idx2:040x}",
                )
            )
            replies_bad[did] = rej_r
            idx2 += 1
        res_bad = select_finemath_checked_prepack(
            cands_bad, replies_bad, target_tokens=100_000, check_report=passed, seed=42
        )
        self.assertFalse(res_bad["guards_passed"])
        self.assertTrue(
            any(f.startswith("unique_host_retention ") for f in res_bad["guard_failures"]),
            res_bad["guard_failures"],
        )
        self.assertFalse(
            any(
                f.startswith("attainable_unique_host_retention ") for f in res_bad["guard_failures"]
            )
        )

        # 3) Explicit caller relaxation: setting min_unique_host_retention=0.25 without overriding
        # min_absolute_host_retention MUST NOT be silently blocked by the default 0.50 floor.
        res_relaxed = select_finemath_checked_prepack(
            cands_bad,
            replies_bad,
            target_tokens=100_000,
            check_report=passed,
            min_unique_host_retention=0.25,
            seed=42,
        )
        self.assertTrue(res_relaxed["guards_passed"], res_relaxed["guard_failures"])
        self.assertGreaterEqual(
            res_relaxed["build_allowlist"]["attainable_unique_host_retention"], 0.85
        )

        # 4) Attainable retention failure while raw retention >= 0.50:
        # 25 "high" hosts (4k tok each, <= 8% host cap at 100k) + 50 "medium" hosts (2.1k tok each)
        # in same bucket.
        # Baseline mixes ~37-39 unique hosts to reach 100k; selector prefers high before medium and
        # fills 100k using
        # only the 25 high hosts while all 75 hosts are admitted -> raw ~0.64-0.68 >= 0.50,
        # attainable < 0.85 -> FAIL!
        med_r = {
            "status": "scored",
            "answers_asked_question": "yes",
            "reasoning_valid": "valid",
            "educational_substance": "medium",
        }
        cands_att = []
        replies_att = {}
        idx3 = 0
        for h in range(25):
            for k in range(2):
                did = f"hi_{h}_{k}"
                cands_att.append(
                    FineMathCandidate(
                        did,
                        f"hi_{h}.edu",
                        4_000,
                        length_bucket(4_000),
                        4,
                        doc_key=f"{50000 + idx3:040x}",
                    )
                )
                replies_att[did] = admit_r
                idx3 += 1
        for h in range(50):
            for k in range(2):
                did = f"md_{h}_{k}"
                cands_att.append(
                    FineMathCandidate(
                        did,
                        f"md_{h}.edu",
                        2_100,
                        length_bucket(2_100),
                        4,
                        doc_key=f"{50000 + idx3:040x}",
                    )
                )
                replies_att[did] = med_r
                idx3 += 1
        res_att = select_finemath_checked_prepack(
            cands_att,
            replies_att,
            target_tokens=100_000,
            check_report=passed,
            min_unique_host_retention=0.85,
            seed=42,
        )
        self.assertFalse(res_att["guards_passed"])
        self.assertGreaterEqual(res_att["unique_host_retention"], 0.50)
        self.assertLess(res_att["attainable_unique_host_retention"], 0.85)
        self.assertTrue(
            any(
                f.startswith("attainable_unique_host_retention ") for f in res_att["guard_failures"]
            ),
            res_att["guard_failures"],
        )
        self.assertFalse(
            any(f.startswith("unique_host_retention ") for f in res_att["guard_failures"]),
            res_att["guard_failures"],
        )

        # 5) Invalid host-retention thresholds (NaN, out-of-range, bool) MUST raise ValueError.
        for bad_val in (-0.1, 1.01, float("nan"), float("inf"), True, False):
            with self.assertRaises(ValueError):
                select_finemath_checked_prepack(
                    cands,
                    replies,
                    target_tokens=100_000,
                    check_report=passed,
                    min_unique_host_retention=bad_val,
                )
            with self.assertRaises(ValueError):
                select_finemath_checked_prepack(
                    cands,
                    replies,
                    target_tokens=100_000,
                    check_report=passed,
                    min_absolute_host_retention=bad_val,
                )


if __name__ == "__main__":
    unittest.main()
