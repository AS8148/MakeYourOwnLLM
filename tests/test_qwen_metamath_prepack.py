"""Unit & integration tests for Lane 5 MetaMathQA check suite, selector, worker compatibility, and C_data wiring."""

from __future__ import annotations

import random
import tempfile
import unittest
from pathlib import Path

from nanochat.datapipe import load_filter
from scripts.data_audit import qwen_fast_runner as fast_runner
from scripts.data_audit import qwen_selection_worker as worker
from scripts.data_audit.qwen_finemath_prepack import (
    price_finemath_scoring,
    price_sft_thinking_ab_preflight,
)
from scripts.data_audit.qwen_metamath_check import (
    METAMATH_CHECK_SCHEMA,
    METAMATH_PLANTED_CLASSES,
    METAMATH_PROMPT_MODE,
    METAMATH_RUBRIC,
    V8P1_AUDITED_METAMATH_ANSAUG_POSITIVES,
    V8P1_AUDITED_METAMATH_NEGATIVES,
    V8P1_AUDITED_METAMATH_REPHRASED_STD_POSITIVES,
    V8P1_AUDITED_METAMATH_REPHRASED_WK_POSITIVES,
    _plant_omitted_given_rephrase,
    build_metamath_check_benchmark,
    evaluate_metamath_check,
    load_metamath_replies_from_receipt,
    make_metamath_prompt,
    parse_metamath_verdict,
    write_metamath_worker_queue,
)
from scripts.data_audit.qwen_metamath_prepack import (
    MetaMathCandidate,
    price_five_lane_qwen_budget,
    price_metamath_scoring,
    price_metamath_thinking_ab_arm,
    select_metamath_prepack,
)
from scripts.data_audit.qwen_python_synth_prepack import price_python_synth_scoring
from scripts.data_audit.qwen_tinygsm_prepack import price_tinygsm_scoring
from scripts.data_audit.reviewed_sft_clean import (
    emit_qwen_sft_data_config,
    has_comment_annotated_placeholder_stub,
    has_top_level_trailing_print,
    is_multi_block_python_response,
    metamath_hygiene_defect_reason,
    tinygsm_has_cryptic_single_letter_vars,
    tinygsm_hygiene_defect_reason,
)
from scripts.prepare_data import build_config as prepare_data_build_config
from scripts.prepare_data import check_catalog as prepare_data_check_catalog
from tests.test_qwen_fast_runner import (
    CHECKPOINT as FR_CHECKPOINT,
)
from tests.test_qwen_fast_runner import (
    FM_AUDIT_REPLY,
    make_reply,
    mock_vllm_servers,
)
from tests.test_qwen_fast_runner import (
    REVISION as FR_REVISION,
)
from tests.test_qwen_selection_worker import CHECKPOINT, REVISION, replicas
from tests.test_qwen_selection_worker import reply as worker_reply


def _synth_mm_row(idx: int, *, rtype: str = "GSM_Rephrased", drop_num: bool = False) -> dict:
    a = 12 + idx
    b = 4 + (idx % 7)
    c = 3 + (idx % 5)
    ans = a * b + c
    orig_q = (
        f"Case {idx}: A bakery makes {a} trays of muffins each morning. "
        f"Each tray holds {b} muffins, and the baker sets aside {c} extra muffins for tasting. "
        f"How many muffins are there in total?"
    )
    if drop_num:
        # World-knowledge / derived variant where a number differs from orig_q
        q = (
            f"Case {idx}: If a bakery makes {a} trays with {b} muffins each plus {c} tasting muffins "
            f"across 1 dozen minus {12 - b} extra, wait: simply {a} trays of {b} and {c} extra — how many muffins?"
        )
    else:
        q = (
            f"Case {idx}: If a bakery makes {a} trays with {b} muffins per tray and sets aside "
            f"{c} additional muffins for tasting, how many muffins are there in total?"
        )
    resp = (
        f"The bakery makes {a} * {b} = {a * b} muffins on trays.\n"
        f"Adding the {c} extra tasting muffins gives {a * b} + {c} = {ans} muffins in total.\n"
        f"#### {ans}\nThe answer is: {ans}"
    )
    return {
        "type": rtype,
        "original_question": orig_q,
        "query": orig_q if rtype == "GSM_AnsAug" else q,
        "response": resp,
        "label": f"synth_{rtype}_{idx}",
    }


class TestV8p1SftHygieneAndTieBreaks(unittest.TestCase):
    def test_tinygsm_hygiene_rules_and_cryptic_vars(self):
        # 1. zero_op: catches hardcoded answer cheat
        cheat_resp = "```python\ndef solution():\n    x = 42\n    result = x\n    return result\n```"
        self.assertEqual(tinygsm_hygiene_defect_reason("What is 6 * 7?", cheat_resp), "zero_op")

        # Valid computing solution passes zero_op
        good_resp = "```python\ndef solution():\n    apples = 6\n    packs = 7\n    result = apples * packs\n    return result\n```"
        self.assertIsNone(tinygsm_hygiene_defect_reason("What is 6 * 7?", good_resp))
        self.assertFalse(tinygsm_has_cryptic_single_letter_vars(good_resp))

        # Cryptic single-letter-only vars (excluding boilerplate `result`)
        cryptic_resp = "```python\ndef solution():\n    a = 6\n    b = 7\n    result = a * b\n    return result\n```"
        self.assertIsNone(tinygsm_hygiene_defect_reason("What is 6 * 7?", cryptic_resp))
        self.assertTrue(tinygsm_has_cryptic_single_letter_vars(cryptic_resp))

        # 2. placeholder_template_leak (even inside a computing row!)
        ph_resp = "```python\ndef solution():\n    x = 6 * 7\n    # replace XXX with actual program result\n    return x\n```"
        self.assertEqual(tinygsm_hygiene_defect_reason("What is 6 * 7?", ph_resp), "placeholder_template_leak")

        # 3. student_prefix_leak (requires trailing digit so standard "Student: <problem>" wrapper is preserved!)
        self.assertEqual(
            tinygsm_hygiene_defect_reason("Student: 6) Carl bought 4 shirts...", good_resp),
            "student_prefix_leak",
        )
        self.assertIsNone(
            tinygsm_hygiene_defect_reason("Student: Sarah buys 10 trays of food. How much?", good_resp)
        )
        self.assertIsNone(tinygsm_hygiene_defect_reason("A student has 6 apples. How many?", good_resp))

    def test_python_synth_placeholder_stub_and_print_classifiers(self):
        # Comment-annotated placeholder stub -> rejected!
        stub1 = "def solve(x):\n    # TODO: implement this logic\n    pass\n"
        stub2 = "def solve(x):\n    # Placeholder for actual decoding\n    ...\n"
        stub3 = "def solve(x):\n    # Your code here\n    raise NotImplementedError()\n"
        self.assertTrue(has_comment_annotated_placeholder_stub(stub1))
        self.assertTrue(has_comment_annotated_placeholder_stub(stub2))
        self.assertTrue(has_comment_annotated_placeholder_stub(stub3))

        # "TODO" string literal inside task logic must not be flagged.
        todo_string_logic = (
            "def count_todos(items):\n"
            "    total = 0\n"
            "    for item in items:\n"
            "        if item == 'TODO':\n"
            "            total += 1\n"
            "        else:\n"
            "            pass\n"
            "    return total\n"
        )
        self.assertFalse(has_comment_annotated_placeholder_stub(todo_string_logic))

        # Top-level trailing print vs legitimate inner_print
        top_print = "def add(a, b):\n    return a + b\nprint(add(2, 3))\n"
        inner_print = "def add_verbose(a, b):\n    res = a + b\n    print(res)\n    return res\n"
        clean_code = "def add(a, b):\n    return a + b\n"
        self.assertTrue(has_top_level_trailing_print(top_print))
        self.assertFalse(has_top_level_trailing_print(inner_print))
        self.assertFalse(has_top_level_trailing_print(clean_code))

        # Multi-block vs single-block markdown
        self.assertFalse(is_multi_block_python_response("```python\ndef f(x): return x\n```"))
        self.assertTrue(is_multi_block_python_response("```python\ndef f(x): return x\n```\nOutput:\n```text\n5\n```"))

    def test_metamath_0flop_hygiene_rules(self):
        good_q = "Alice has 12 apples and buys 8 more. How many apples does she have?"
        good_r = (
            "Alice starts with 12 apples and buys 8 more apples.\n"
            "So she has 12 + 8 = 20 apples in total.\n#### 20\nThe answer is: 20"
        )
        self.assertIsNone(metamath_hygiene_defect_reason("GSM_Rephrased", good_q, good_r))
        self.assertEqual(
            metamath_hygiene_defect_reason("GSM_AnsAug", good_q, good_r + "\n#### 20"),
            "multi_####",
        )
        # Concise 1-step valid solutions (<80 chars, >=25 chars before ####) MUST pass (no short_lt80 FPs)!
        self.assertIsNone(
            metamath_hygiene_defect_reason(
                "GSM_AnsAug", good_q, "Adding the apples gives 12 + 8 = 20.\n#### 20"
            )
        )
        # Empty / stub reasoning (<25 chars before ####) is rejected as empty_stub
        self.assertEqual(
            metamath_hygiene_defect_reason("GSM_AnsAug", good_q, "12 + 8 = 20.\n#### 20"),
            "empty_stub",
        )
        self.assertEqual(
            metamath_hygiene_defect_reason(
                "GSM_Rephrased",
                "Alice has 12 apples and buys 8 more so she has 20 apples.",
                good_r,
            ),
            "rephrased_no_q",
        )
        # Declarative interrogative prompts ("calculate the total...", "asks for...") MUST pass!
        self.assertIsNone(
            metamath_hygiene_defect_reason(
                "GSM_Rephrased",
                "Alice has 12 apples and buys 8 more; calculate the total number of apples.",
                good_r,
            )
        )
        self.assertIsNone(
            metamath_hygiene_defect_reason(
                "GSM_Rephrased",
                "Janice was 6 years old two years ago. The question asks for Janice's age.",
                good_r,
            )
        )
        # Strictly consecutive/adjacent (gap == 1) exact repeated sentence >=25 chars -> dup_sentence
        dup_r = (
            "Alice starts with 12 apples and buys 8 more apples today.\n"
            "Alice starts with 12 apples and buys 8 more apples today.\n"
            "So she has 12 + 8 = 20 apples.\n#### 20"
        )
        self.assertEqual(metamath_hygiene_defect_reason("GSM_AnsAug", good_q, dup_r), "dup_sentence")
        # Non-adjacent repeated sentence (multi-day/multi-stage solution, gap > 1) MUST pass!
        multi_stage_r = (
            "On day 1, Alice sells half of her remaining cookies in the morning.\n"
            "So she has 16 / 2 = 8 cookies left after day 1.\n"
            "On day 2, Alice sells half of her remaining cookies in the morning.\n"
            "Wait: repeated boilerplate sentence across non-adjacent days.\n"
            "She ends with 8 / 2 = 4 cookies.\n"
            "Wait: repeated boilerplate sentence across non-adjacent days.\n"
            "#### 4"
        )
        self.assertIsNone(metamath_hygiene_defect_reason("GSM_AnsAug", good_q, multi_stage_r))


class TestQwenMetaMathLane5(unittest.TestCase):
    def test_pinned_control_integrity_and_prompt_format(self):
        self.assertEqual(len(V8P1_AUDITED_METAMATH_NEGATIVES), 30)
        og_cnt = sum(1 for _, lbl, _ in V8P1_AUDITED_METAMATH_NEGATIVES if lbl.startswith("omitted_given"))
        ld_cnt = len(V8P1_AUDITED_METAMATH_NEGATIVES) - og_cnt
        ansaug_neg_cnt = sum(1 for _, lbl, _ in V8P1_AUDITED_METAMATH_NEGATIVES if "ansaug" in lbl)
        self.assertEqual(og_cnt, 18)
        self.assertEqual(ld_cnt, 12)
        self.assertEqual(ansaug_neg_cnt, 11)
        self.assertEqual(len(V8P1_AUDITED_METAMATH_REPHRASED_WK_POSITIVES), 20)
        self.assertEqual(len(V8P1_AUDITED_METAMATH_REPHRASED_STD_POSITIVES), 25)
        self.assertEqual(len(V8P1_AUDITED_METAMATH_ANSAUG_POSITIVES), 45)
        all_pins = (
            V8P1_AUDITED_METAMATH_NEGATIVES
            + V8P1_AUDITED_METAMATH_REPHRASED_WK_POSITIVES
            + V8P1_AUDITED_METAMATH_REPHRASED_STD_POSITIVES
            + V8P1_AUDITED_METAMATH_ANSAUG_POSITIVES
        )
        self.assertEqual(len({idx for idx, _, _ in all_pins}), 120)
        self.assertEqual(len({h for _, _, h in all_pins}), 120)
        self.assertTrue(all(len(h) == 64 and all(c in "0123456789abcdef" for c in h) for _, _, h in all_pins))

        # Prompt includes ORIGINAL_QUESTION for GSM_Rephrased and omits it for GSM_AnsAug
        p_rep = make_metamath_prompt(
            "What is 2 + 2?",
            "2 + 2 = 4.\n#### 4",
            rtype="GSM_Rephrased",
            original_question="Find the sum of 2 and 2.",
        )
        self.assertIn("<ORIGINAL_QUESTION>\n", p_rep)
        self.assertIn("Find the sum of 2 and 2.", p_rep)
        p_aug = make_metamath_prompt(
            "What is 2 + 2?",
            "2 + 2 = 4.\n#### 4",
            rtype="GSM_AnsAug",
            original_question="What is 2 + 2?",
        )
        self.assertNotIn("<ORIGINAL_QUESTION>\n", p_aug)
        self.assertNotIn("</ORIGINAL_QUESTION>", p_aug)
        self.assertIn("world-knowledge", METAMATH_RUBRIC.lower())
        # Anti-leak: rubric must not cite specific real-control character names or control-specific examples
        for leaked_token in (
            "mandy",
            "keesha",
            "donovan",
            "antonella",
            "ricciana",
            "cards in a deck",
            "cups/tablespoons",
            "ounces/pounds",
            "inches/feet",
            "standard coin",
        ):
            self.assertNotIn(leaked_token, METAMATH_RUBRIC.lower())

    def test_plant_omitted_given_skips_roster_intro_and_requires_unique_operand(self):
        # Must not drop "Brittany has 3 gerbils: Puffy, Muffy, and Scruffy."
        gerbil_row = {
            "type": "GSM_Rephrased",
            "original_question": (
                "Brittany has 3 gerbils: Puffy, Muffy, and Scruffy. "
                "Puffy weighs 5 ounces more than Muffy. "
                "Muffy weighs 3 ounces less than Scruffy. "
                "If Scruffy weighs 12 ounces, how much would Puffy and Muffy weigh?"
            ),
            "query": "",
            "response": (
                "Muffy weighs 12 - 3 = 9 ounces.\n"
                "Puffy weighs 9 + 5 = 14 ounces.\n"
                "Combined weight is 9 + 14 = 23 ounces.\n#### 23"
            ),
        }
        planted = _plant_omitted_given_rephrase(gerbil_row, 10)
        self.assertIsNotNone(planted)
        _, reph_q, _ = planted
        # Must keep the roster intro and drop the sentence with unique operand 5!
        self.assertIn("Brittany has 3 gerbils", reph_q)
        self.assertNotIn("5 ounces more", reph_q)

    def test_200_case_benchmark_oracle_noisy_and_adversarial_scorers(self):
        src_rows = [_synth_mm_row(i, rtype="GSM_Rephrased") for i in range(1, 120)]
        nat_negs = (
            [{**_synth_mm_row(200 + i, rtype="GSM_Rephrased"), "label": f"omitted_given_unsolvable_{i:02d}"} for i in range(18)]
            + [{**_synth_mm_row(218, rtype="GSM_Rephrased"), "label": "logical_drift_reph_00"}]
            + [{**_synth_mm_row(219 + i, rtype="GSM_AnsAug"), "label": f"logical_drift_ansaug_{i:02d}"} for i in range(11)]
        )
        reph_wk = [_synth_mm_row(300 + i, rtype="GSM_Rephrased", drop_num=True) for i in range(20)]
        reph_std = [_synth_mm_row(400 + i, rtype="GSM_Rephrased") for i in range(25)]
        ansaug = [_synth_mm_row(500 + i, rtype="GSM_AnsAug") for i in range(45)]

        bench = build_metamath_check_benchmark(
            clean_source_rows=src_rows,
            natural_negatives=nat_negs,
            rephrased_wk_positives=reph_wk,
            rephrased_std_positives=reph_std,
            ansaug_positives=ansaug,
            per_planted_class=20,
            seed=42,
        )
        self.assertEqual(bench["schema"], METAMATH_CHECK_SCHEMA)
        self.assertEqual(len(bench["cases"]), 200)
        self.assertEqual(bench["counts"], {"planted_defect": 80, "natural_negative": 30, "clean_positive": 90})
        self.assertEqual(bench["natural_negative_groups"], {"omitted_given": 18, "logical_drift": 12})
        self.assertEqual(bench["natural_negative_rtypes"], {"GSM_Rephrased": 19, "GSM_AnsAug": 11})
        self.assertEqual(bench["parent_overlap_count"], 0)
        self.assertEqual(bench["distinct_negative_parents"], 30)
        self.assertEqual(bench["distinct_positive_parents"], 90)
        self.assertTrue(bench["all_cases_pass_v8p1_0flop"])
        self.assertEqual(set(bench["planted_by_class"].keys()), set(METAMATH_PLANTED_CLASSES))

        admit_r = {"status": "scored", "answers_asked_question": "yes", "reasoning_valid": "valid", "educational_substance": "high"}
        rej_r = {"status": "scored", "answers_asked_question": "no", "reasoning_valid": "flawed", "educational_substance": "low"}

        rng = random.Random(42)
        oracle, noisy, always_admit, brittle_wk, og_only, bad_mode0 = {}, {}, {}, {}, {}, {}
        for idx, c in enumerate(bench["cases"]):
            cid = c["case_id"]
            if c["expected_decision"] == "admit":
                oracle[cid] = admit_r
                noisy[cid] = admit_r if rng.random() < 0.96 else rej_r
                brittle_wk[cid] = rej_r if c["positive_group"] == "rephrased_world_knowledge" else admit_r
                og_only[cid] = admit_r
            else:
                oracle[cid] = rej_r
                noisy[cid] = rej_r if rng.random() < 0.94 else admit_r
                brittle_wk[cid] = rej_r
                # Adversarial omitted_given_only / ansaug_blind scorer catches all planted + omitted_given
                # rephrases, but completely ignores GSM_AnsAug / logical-drift reasoning errors!
                og_only[cid] = (
                    rej_r
                    if (c["channel"] == "planted_defect" or str(c["subtype"]).startswith("omitted_given"))
                    else admit_r
                )
            always_admit[cid] = admit_r
            bad_mode0[cid] = {"status": "unusable", "reason": "length"} if idx % 10 == 0 else oracle[cid]

        self.assertTrue(evaluate_metamath_check(bench, oracle)["passed"])
        ev_noisy = evaluate_metamath_check(bench, noisy)
        self.assertTrue(ev_noisy["passed"], ev_noisy["failures"])

        ev_aa = evaluate_metamath_check(bench, always_admit)
        self.assertFalse(ev_aa["passed"])
        self.assertTrue(any("planted_overall" in f for f in ev_aa["failures"]))

        ev_wk = evaluate_metamath_check(bench, brittle_wk)
        self.assertFalse(ev_wk["passed"])
        self.assertTrue(any("world_knowledge_positive_fpr" in f for f in ev_wk["failures"]))

        ev_og = evaluate_metamath_check(bench, og_only)
        self.assertFalse(ev_og["passed"])
        self.assertTrue(any("logical_drift_natural_negative" in f for f in ev_og["failures"]))
        self.assertTrue(any("ansaug_natural_negative" in f for f in ev_og["failures"]))

        ev_m0 = evaluate_metamath_check(bench, bad_mode0)
        self.assertFalse(ev_m0["passed"])
        self.assertTrue(any("unusable_or_abstain_rate" in f for f in ev_m0["failures"]))
        self.assertTrue(any("finish_reason_stop_rate" in f for f in ev_m0["failures"]))

    def test_untouched_worker_and_fast_runner_roundtrips(self):
        items = [
            {
                "id": "mm:clean_positive:rephrased_clean_00",
                "rtype": "GSM_Rephrased",
                "original_question": "What is 10 + 5?",
                "query": "Find the sum of 10 and 5.",
                "response": "10 + 5 = 15.\n#### 15",
            },
            {
                "id": "mm:planted:contradicted_final_answer:00",
                "rtype": "GSM_AnsAug",
                "original_question": "What is 6 * 7?",
                "query": "What is 6 * 7?",
                "response": "6 * 7 = 42, so the answer is 99.\n#### 42",
            },
        ]
        # Verify mm: check prefix is prioritized by qwen_fast_runner._PRIORITY_ID_RE
        self.assertTrue(fast_runner._PRIORITY_ID_RE.match(items[0]["id"]))
        self.assertTrue(fast_runner._PRIORITY_ID_RE.match(items[1]["id"]))

        with tempfile.TemporaryDirectory() as tmp:
            qpath = Path(tmp) / "mm.jsonl"
            rpath_worker = Path(tmp) / "mm_worker_receipt.jsonl"
            rpath_fast = Path(tmp) / "mm_fast_receipt.jsonl"
            qmeta = write_metamath_worker_queue(items, qpath, max_prompt_tokens=256, max_completion_tokens=64, enable_thinking=False)
            self.assertEqual(qmeta["prompt_mode"], METAMATH_PROMPT_MODE)

            # 1) Untouched qwen_selection_worker.py roundtrip
            ans_json = [
                '{"status":"scored","answers_asked_question":"yes","reasoning_valid":"valid","educational_substance":"high"}',
                '{"status":"scored","answers_asked_question":"no","reasoning_valid":"flawed","educational_substance":"low"}',
            ]
            def gen_w(idx, req):
                self.assertFalse(req["chat_template_kwargs"]["enable_thinking"])
                return worker_reply(req["request_id"], ans_json[idx % 2], completion=16, reasoning=0)

            with replicas(gen_w) as (endpoints, _):
                argv = [
                    "--queue", str(qpath), "--queue-sha256", qmeta["queue_sha256"],
                    "--receipt", str(rpath_worker), "--schema", worker.SCHEMA,
                    "--checkpoint", CHECKPOINT, "--revision", REVISION,
                    "--max-prompt-tokens", str(qmeta["max_prompt_tokens_total"]),
                    "--max-completion-tokens", str(qmeta["max_completion_tokens_total"]),
                    "--wall-seconds", "10", "--request-timeout-seconds", "2",
                    *(v for ep in endpoints for v in ("--endpoint", ep)),
                ]
                self.assertEqual(worker.main(argv), 0)
            replies_w, usage_w = load_metamath_replies_from_receipt(rpath_worker)
            self.assertEqual(parse_metamath_verdict(replies_w[items[0]["id"]])[0], "admit")
            self.assertEqual(parse_metamath_verdict(replies_w[items[1]["id"]])[0], "reject")
            self.assertEqual(usage_w["scored"], 2)

            # 2) qwen_fast_runner.py with --structured-json roundtrip
            def gen_f(idx, req):
                return make_reply(req["request_id"], FM_AUDIT_REPLY, completion=16, reasoning=0)

            with mock_vllm_servers(1, generate=gen_f) as (endpoints, _, _):
                argv_f = [
                    "--queue", str(qpath), "--queue-sha256", qmeta["queue_sha256"],
                    "--receipt", str(rpath_fast), "--schema", fast_runner.SCHEMA,
                    "--checkpoint", FR_CHECKPOINT, "--revision", FR_REVISION,
                    "--endpoint", endpoints[0], "--structured-json",
                    "--concurrency", "4", "--max-prompt-tokens", str(qmeta["max_prompt_tokens_total"]),
                    "--max-completion-tokens", str(qmeta["max_completion_tokens_total"]),
                    "--wall-seconds", "10", "--request-timeout-seconds", "5",
                ]
                self.assertEqual(fast_runner.main(argv_f), 0)
            replies_f, usage_f = load_metamath_replies_from_receipt(rpath_fast)
            self.assertEqual(len(replies_f), 2)
            self.assertEqual(usage_f["finish_reason_stop_rate"], 1.0)

    def test_select_metamath_prepack_diversity_zero_reject_and_5lane_c_data_parity(self):
        cands = []
        replies = {}
        for p_idx in range(40):
            pq = f"Parent problem {p_idx}"
            for k in range(6):
                rtype = "GSM_AnsAug" if k % 2 == 0 else "GSM_Rephrased"
                rid = f"mm:prod:{p_idx}_{k}"
                dk = f"{p_idx * 10 + k:040x}"
                cands.append(
                    MetaMathCandidate(
                        row_id=rid,
                        doc_key=dk,
                        rtype=rtype,
                        parent_question=pq,
                        query=f"Q {p_idx} {k}",
                        response=f"R {p_idx} {k}",
                        is_gpt3_arith=(k < 4),
                        is_known_good=(k == 0),
                    )
                )
                if k == 1:
                    # Reject some candidates to force Qwen turnover!
                    replies[rid] = {"status": "scored", "answers_asked_question": "no", "reasoning_valid": "flawed", "educational_substance": "low"}
                elif k in (2, 3):
                    replies[rid] = {"status": "scored", "answers_asked_question": "yes", "reasoning_valid": "valid", "educational_substance": "high"}
                else:
                    replies[rid] = {"status": "scored", "answers_asked_question": "yes", "reasoning_valid": "valid", "educational_substance": "medium"}

        check_ok = {"schema": METAMATH_CHECK_SCHEMA, "passed": True, "failures": []}
        res = select_metamath_prepack(cands, replies, check_report=check_ok, max_per_parent=2, val_buffer_count=5)
        self.assertTrue(res["guards_passed"], res["guard_failures"])
        self.assertEqual(res["min_parent_coverage"], 0.97)
        self.assertEqual(res["selected_count"], 80)
        self.assertEqual(res["distinct_selected_parents"], 40)
        self.assertEqual(res["parent_coverage"], 1.0)
        self.assertEqual(res["selected_verdict_breakdown"].get("reject", 0), 0)
        self.assertEqual(res["selected_type_breakdown"], {"GSM_AnsAug": 40, "GSM_Rephrased": 40})
        self.assertEqual(res["selected_substance_breakdown"]["high"], 80)  # preferred high over medium!
        self.assertEqual(len(res["val_buffer_row_ids"]), 5)
        self.assertTrue(set(res["selected_row_ids"]).isdisjoint(res["val_buffer_row_ids"]))

        # Parent-correlated unanimous rejections: 1/40 parents (97.5% >= 97.0%) passes with 0 rejects;
        # 2/40 parents (95.0% < 97.0%) fails guard explicitly.
        rej_reply = {"status": "scored", "answers_asked_question": "no", "reasoning_valid": "flawed", "educational_substance": "low"}
        replies_1drop = dict(replies)
        for k in range(6):
            replies_1drop[f"mm:prod:0_{k}"] = rej_reply
        res_1drop = select_metamath_prepack(cands, replies_1drop, check_report=check_ok, max_per_parent=2)
        self.assertTrue(res_1drop["guards_passed"], res_1drop["guard_failures"])
        self.assertEqual(res_1drop["parent_coverage"], 0.975)
        self.assertEqual(res_1drop["selected_verdict_breakdown"].get("reject", 0), 0)

        replies_2drop = dict(replies_1drop)
        for k in range(6):
            replies_2drop[f"mm:prod:1_{k}"] = rej_reply
        res_2drop = select_metamath_prepack(cands, replies_2drop, check_report=check_ok, max_per_parent=2)
        self.assertFalse(res_2drop["guards_passed"])
        self.assertTrue(any("parent_coverage 0.9500 < 0.9700" in f for f in res_2drop["guard_failures"]))

        for bad_cov in (0.0, -0.5, 1.01, float("nan"), True, False):
            with self.assertRaises(ValueError):
                select_metamath_prepack(cands, replies, check_report=check_ok, min_parent_coverage=bad_cov)

        # Verify 5-lane C_data exact integer parity + emit_qwen_sft_data_config Lane 5 wiring
        tg_p = price_tinygsm_scoring(60_000, 625, enable_thinking=True)
        py_p = price_python_synth_scoring(37_500, 391, enable_thinking=True)
        fm_p = price_finemath_scoring(368_000, 174, enable_thinking=False)
        comp_p = price_finemath_scoring(1_601_000, 194, avg_prompt_tokens=1_217, enable_thinking=False)
        mm_p = price_metamath_scoring(40_000, 200, enable_thinking=False)
        ab_p = price_sft_thinking_ab_preflight(625, 391)
        mm_ab = price_metamath_thinking_ab_arm(200, enable_thinking=True)
        comb5 = price_five_lane_qwen_budget(
            tg_p, py_p, fm_p, comp_p, mm_p, sft_ab_preflight_price=ab_p, metamath_ab_arm_price=mm_ab
        )
        ap = tg_p["active_params"]
        self.assertEqual(
            comb5["combined_c_data_expected_flops"],
            2 * ap * (comb5["combined_prompt_tokens"] + comb5["combined_expected_completion_tokens"]),
        )

        with tempfile.TemporaryDirectory() as tmp:
            sft_all = emit_qwen_sft_data_config(
                Path(tmp) / "sft_5lane.json",
                tinygsm_data_flops=int(tg_p["c_data_expected_flops"]),
                smoltalk_py_data_flops=int(py_p["c_data_expected_flops"]) // 2,
                magicoder_py_data_flops=int(py_p["c_data_expected_flops"]) - int(py_p["c_data_expected_flops"]) // 2,
                tinygsm_qwen_passed=True,
                python_synth_qwen_passed=True,
                metamath_qwen_passed=True,
                metamath_allowlist_path=Path(tmp) / "mm_allow.json",
                metamath_data_flops=int(mm_p["c_data_expected_flops"]),
                ab_preflight_data_flops=int(comb5["sft_ab_incremental_expected_flops"]),
                tinygsm_ab_data_flops=int(comb5["sft_ab_incremental_flops_by_lane"]["tinygsm"]["expected"]),
                python_synth_ab_data_flops=int(comb5["sft_ab_incremental_flops_by_lane"]["python_synth"]["expected"]),
                metamath_ab_data_flops=int(comb5["sft_ab_incremental_flops_by_lane"]["metamath"]["expected"]),
            )
            self.assertEqual(set(sft_all.keys()), {"comment", "sft"})
            self.assertEqual(prepare_data_build_config(sft_all, only={"__none__"}), {})
            for name, spec in sft_all["sft"].items():
                prepare_data_check_catalog("sft", name, spec)
                self.assertTrue(callable(load_filter(spec["filter"])))
            self.assertIn("final_metamath_qwen", sft_all["sft"])
            self.assertEqual(
                sft_all["sft"]["final_metamath_qwen"]["filter"],
                "scripts.data_audit.reviewed_sft_clean:keep_metamath_qwen_selected",
            )
            total_sft_flops = sum(s.get("data_flops", 0) for s in sft_all["sft"].values())
            total_pt_flops = int(fm_p["c_data_expected_flops"]) + int(comp_p["c_data_expected_flops"])
            self.assertEqual(total_sft_flops + total_pt_flops, int(comb5["combined_c_data_expected_flops"]))

            # Strict non-bool int validation for metamath_data_flops
            for bad in (None, 0, -5, True, 1.5):
                with self.assertRaises(ValueError):
                    emit_qwen_sft_data_config(
                        Path(tmp) / "bad_mm.json",
                        tinygsm_qwen_passed=False,
                        python_synth_qwen_passed=False,
                        metamath_qwen_passed=True,
                        metamath_data_flops=bad,
                    )
            with self.assertRaises(ValueError):
                emit_qwen_sft_data_config(
                    Path(tmp) / "bad_mm_fb.json",
                    tinygsm_qwen_passed=False,
                    python_synth_qwen_passed=False,
                    metamath_qwen_passed=False,
                    metamath_data_flops=100,
                )


if __name__ == "__main__":
    unittest.main()
