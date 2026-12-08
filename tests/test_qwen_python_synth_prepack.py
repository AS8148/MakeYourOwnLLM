"""Tests for Qwen Python function-synthesis check suite, selector, worker protocol, and C_data wiring."""

import json
import tempfile
import unittest
from pathlib import Path

from scripts.data_audit import qwen_selection_worker as worker
from scripts.data_audit.qwen_python_synth_check import (
    PYTHON_SYNTH_CHECK_SCHEMA,
    PYTHON_SYNTH_PLANTED_CLASSES,
    build_python_synth_check_benchmark,
    evaluate_python_synth_check,
    load_python_synth_replies_from_receipt,
    parse_python_synth_verdict,
    strip_top_level_asserts,
    write_python_synth_worker_queue,
)
from scripts.data_audit.qwen_python_synth_prepack import (
    PythonSynthCandidate,
    extract_python_synth_candidate,
    price_python_synth_scoring,
    price_two_lane_qwen_budget,
    select_python_synth_prepack,
)
from scripts.data_audit.qwen_tinygsm_prepack import price_tinygsm_scoring
from scripts.data_audit.reviewed_sft_clean import (
    ARITHMETIC_EQUATION_RE,
    BROAD_ARITH_RE,
    DEFAULT_OVERSUPPLIED_SFT_VAL_FRACTION,
    analyze_python_synth_code,
    detect_in_function_runtime_bug,
    emit_qwen_sft_data_config,
    extract_prompt_assert_harness,
    is_unit_test_writing_prompt,
    load_active_params_from_snapshot_config,
    metamath_has_equation_error,
    required_datapipe_val_buffer,
    write_pinned_allowlist,
)
from tests.test_qwen_selection_worker import CHECKPOINT, REVISION, replicas
from tests.test_qwen_selection_worker import reply as worker_reply


def _synthetic_verified_parents(n: int = 24):
    parents = []
    for i in range(n):
        src = "mbpp" if i % 2 == 0 else "smoltalk"
        fn_name = f"solve_{i}"
        k = i + 2
        code = (
            f"def {fn_name}(nums):\n"
            f"    total = 0\n"
            f"    for x in nums:\n"
            f"        if x > {k}:\n"
            f"            total = total + x\n"
            f"    return total\n"
        )
        harness = (
            f"assert {fn_name}([{k}, {k + 1}, {k + 3}]) == {(k + 1) + (k + 3)}\n"
            f"assert {fn_name}([{k - 1}, 0]) == 0\n"
        )
        parents.append({
            "id": f"p_{i}",
            "source": src,
            "problem": f"Write a function `{fn_name}(nums)` returning the sum of integers strictly greater than {k}.",
            "code": code,
            "test_harness": harness,
        })
    return parents


class TestQwenPythonSynth(unittest.TestCase):
    def test_strip_asserts_and_verdict_parsing(self):
        code = (
            "def f(x):\n    return x + 1\n"
            "def test_f():\n    assert f(1) == 2\n"
            "test_f()\n"
            "assert f(2) == 3\n"
        )
        stripped = strip_top_level_asserts(code)
        self.assertIn("def f(x):", stripped)
        self.assertNotIn("assert", stripped)
        self.assertNotIn("test_f", stripped)

        # When zero AST nodes are removed, strip_top_level_asserts must preserve code and inline comments.
        commented = "def f(x):\n    # keep this inline comment\n    return x + 1\n"
        self.assertEqual(strip_top_level_asserts(commented), commented)

        from scripts.data_audit.reviewed_sft_clean import (
            is_docstring_only_prompt,
            is_trivial_constant_return_stub,
        )
        self.assertTrue(is_docstring_only_prompt("Write a docstring (documentation string) for the following function `foo`."))
        self.assertFalse(is_docstring_only_prompt("Write a Python function to compute factorial. Include a docstring for the function."))
        self.assertTrue(is_trivial_constant_return_stub("def is_valid_email(s):\n    '''Always True'''\n    return True\n"))
        self.assertFalse(is_trivial_constant_return_stub("def is_even(n):\n    return n % 2 == 0\n"))

        dec, fields = parse_python_synth_verdict({
            "status": "scored",
            "matches_spec": "yes",
            "logic_correct": "correct",
            "mbpp_relevance": "high",
        })
        self.assertEqual(dec, "admit")
        self.assertEqual(fields["mbpp_relevance"], "high")
        self.assertEqual(
            parse_python_synth_verdict({"status": "scored", "matches_spec": "yes", "logic_correct": "buggy", "mbpp_relevance": "high"})[0],
            "reject",
        )
        self.assertEqual(
            parse_python_synth_verdict({"status": "scored", "matches_spec": "yes", "logic_correct": "correct", "mbpp_relevance": "low"})[0],
            "reject",
        )
        self.assertEqual(parse_python_synth_verdict({"status": "abstain"})[0], "abstain")

    def test_sandbox_verified_planted_benchmark_and_gates(self):
        parents = _synthetic_verified_parents(24)
        nat_negs = [
            {
                "id": f"neg_ut_{i}",
                "source": "magicoder",
                "problem": f"Return x + {i + 1}.",
                "code": f"def f(x):\n    return x - {i + 1}\n",
                "subtype": "magicoder_unit_test_fail",
                "channel": "natural_unit_test_fail",
                "verified_fails_tests": True,
            }
            for i in range(4)
        ] + [
            {
                "id": f"neg_sp_{i}",
                "source": "mbpp",
                "problem": f"Static defect {i}.",
                "code": f"def g(x):\n    return x * {i + 2}\n",
                "subtype": "mbpp_static_proof_defect",
                "channel": "natural_static_proof_defect",
                "verified_fails_tests": False,
            }
            for i in range(4)
        ]
        bench = build_python_synth_check_benchmark(
            parents,
            natural_negatives=nat_negs,
            per_planted_class=3,
            max_clean_mbpp=6,
            max_clean_smoltalk=6,
            seed=7,
        )
        self.assertEqual(bench["schema"], PYTHON_SYNTH_CHECK_SCHEMA)
        self.assertTrue(bench["all_planted_verified_fail_tests"])
        self.assertTrue(bench["natural_unit_test_fail_verified_all"])
        self.assertEqual(bench["natural_static_proof_defect_verified_fails_tests_count"], 0)
        for cls in PYTHON_SYNTH_PLANTED_CLASSES:
            self.assertEqual(bench["planted_by_class"][cls], 3)

        oracle = {}
        for c in bench["cases"]:
            if c["expected_decision"] == "admit":
                oracle[c["case_id"]] = {"status": "scored", "matches_spec": "yes", "logic_correct": "correct", "mbpp_relevance": "high"}
            else:
                oracle[c["case_id"]] = {"status": "scored", "matches_spec": "no", "logic_correct": "buggy", "mbpp_relevance": "medium"}
        rep = evaluate_python_synth_check(bench, oracle)
        self.assertTrue(rep["passed"], rep["failures"])

        # Breaking one planted class must fail the non-compensatory gate
        broken = dict(oracle)
        for c in bench["cases"]:
            if c["subtype"] == "off_by_one_bound":
                broken[c["case_id"]] = {"status": "scored", "matches_spec": "yes", "logic_correct": "correct", "mbpp_relevance": "high"}
        rep_bad = evaluate_python_synth_check(bench, broken)
        self.assertFalse(rep_bad["passed"])
        self.assertTrue(any("off_by_one_bound" in f for f in rep_bad["failures"]))

    def test_python_synth_worker_roundtrip_thinking_and_nonthinking(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1) enable_thinking=True roundtrip
            qpath = Path(tmp) / "py.jsonl"
            rpath = Path(tmp) / "py_receipt.jsonl"
            qmeta = write_python_synth_worker_queue(
                [("py1", "Double x", "def double(x): return 2 * x"), ("py2", "Buggy", "def f(x): return x")],
                qpath,
                max_prompt_tokens=64,
                max_completion_tokens=48,
                enable_thinking=True,
            )
            answers = [
                '{"status":"scored","matches_spec":"yes","logic_correct":"correct","mbpp_relevance":"high"}',
                '{"status":"scored","matches_spec":"no","logic_correct":"buggy","mbpp_relevance":"low"}',
            ]
            def gen(idx, req):
                self.assertTrue(req["chat_template_kwargs"]["enable_thinking"])
                return worker_reply(req["request_id"], answers[idx % len(answers)], completion=24, reasoning=12)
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
            replies, usage = load_python_synth_replies_from_receipt(rpath)
            self.assertEqual(replies["py1"]["matches_spec"], "yes")
            self.assertEqual(replies["py2"]["logic_correct"], "buggy")
            self.assertEqual(usage["scored"], 2)
            self.assertGreater(usage["c_data_flops"], 0)

            # 2) enable_thinking=False roundtrip (reasoning_tokens=0 accepted cleanly)
            qpath2 = Path(tmp) / "py_nothink.jsonl"
            rpath2 = Path(tmp) / "py_nothink_receipt.jsonl"
            qmeta2 = write_python_synth_worker_queue(
                [("py_nt1", "Triple x", "def triple(x): return 3 * x")],
                qpath2,
                max_prompt_tokens=64,
                max_completion_tokens=48,
                enable_thinking=False,
            )
            def gen_nt(idx, req):
                self.assertFalse(req["chat_template_kwargs"]["enable_thinking"])
                return worker_reply(req["request_id"], answers[0], completion=16, reasoning=0)
            with replicas(gen_nt) as (endpoints, _):
                argv2 = [
                    "--queue", str(qpath2), "--queue-sha256", qmeta2["queue_sha256"],
                    "--receipt", str(rpath2), "--schema", worker.SCHEMA,
                    "--checkpoint", CHECKPOINT, "--revision", REVISION,
                    "--max-prompt-tokens", str(qmeta2["max_prompt_tokens_total"]),
                    "--max-completion-tokens", str(qmeta2["max_completion_tokens_total"]),
                    "--wall-seconds", "10", "--request-timeout-seconds", "2",
                    *(v for ep in endpoints for v in ("--endpoint", ep)),
                ]
                self.assertEqual(worker.main(argv2), 0)
            replies2, usage2 = load_python_synth_replies_from_receipt(rpath2)
            self.assertEqual(replies2["py_nt1"]["mbpp_relevance"], "high")
            self.assertEqual(usage2["scored"], 1)

    def test_stratified_selector_and_two_lane_96h_budget(self):
        cands = []
        replies = {}
        for i in range(400):
            src = "smoltalk" if i < 300 else "magicoder"
            c = PythonSynthCandidate(
                row_id=f"{src}_{i}",
                doc_key=f"{i:040x}",
                source=src,
                problem=f"Problem {i}",
                code=f"def f_{i}(x): return x + {i}",
                family=f"fam_{i}",
                stratum=(src, i % 2 == 0, i % 3 == 0, "len_short"),
                is_assert_verified=(i % 20 == 0),
            )
            cands.append(c)
            if i % 5 == 1:
                replies[c.row_id] = {"status": "scored", "matches_spec": "no", "logic_correct": "buggy", "mbpp_relevance": "low"}
            else:
                replies[c.row_id] = {"status": "scored", "matches_spec": "yes", "logic_correct": "correct", "mbpp_relevance": "high"}
        check_ok = {"schema": PYTHON_SYNTH_CHECK_SCHEMA, "passed": True, "failures": []}
        res = select_python_synth_prepack(
            cands,
            replies,
            source_targets={"smoltalk": 200, "magicoder": 50},
            source_val_buffer_counts={"smoltalk": 5, "magicoder": 3},
            check_report=check_ok,
            seed=42,
        )
        self.assertTrue(res["guards_passed"], res["guard_failures"])
        self.assertEqual(len(res["selected_row_ids"]), 250)
        self.assertEqual(res["selected_verdict_breakdown"].get("reject", 0), 0)
        self.assertEqual(len(res["val_buffer_row_ids_by_source"]["smoltalk"]), 5)
        self.assertEqual(len(res["val_buffer_row_ids_by_source"]["magicoder"]), 3)
        self.assertTrue(set(res["selected_row_ids"]).isdisjoint(res["val_buffer_row_ids"]))

        tg_p = price_tinygsm_scoring(num_scored_candidates=65_000, num_check_cases=625)
        py_p = price_python_synth_scoring(num_scored_candidates=37_500, num_check_cases=360)
        self.assertGreaterEqual(py_p["prompt_tokens"] / py_p["total_calls"], 650)
        comb = price_two_lane_qwen_budget(tg_p, py_p)
        self.assertTrue(comb["within_96_h200_gpu_hours_realistic"])
        self.assertTrue(comb["within_96_h200_gpu_hours_conservative"])
        self.assertLessEqual(comb["conservative_h200_gpu_hours"], 96.0)

    def test_snapshot_config_active_params_and_c_data_config_wiring(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_p = Path(tmp) / "config.json"
            cfg_p.write_text(json.dumps({
                "num_hidden_layers": 40,
                "hidden_size": 2048,
                "vocab_size": 151936,
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "head_dim": 128,
                "num_experts": 128,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 1024,
                "shared_expert_intermediate_size": 1024,
            }), encoding="utf-8")
            info = load_active_params_from_snapshot_config(cfg_p)
            self.assertEqual(info["source"], "config_derived")
            self.assertEqual(len(info["config_sha256"]), 64)
            self.assertGreater(info["active_params"], 1_000_000_000)

            # Nested text_config + mlp_only_layers (Qwen3.5/Qwen4 HF multimodal config style)
            nested_p = Path(tmp) / "nested_config.json"
            nested_p.write_text(json.dumps({
                "model_type": "qwen4_moe_vl",
                "text_config": {
                    "num_hidden_layers": 40,
                    "hidden_size": 2048,
                    "vocab_size": 151936,
                    "num_attention_heads": 16,
                    "num_key_value_heads": 4,
                    "head_dim": 128,
                    "intermediate_size": 6144,
                    "num_experts": 128,
                    "num_experts_per_tok": 8,
                    "moe_intermediate_size": 1024,
                    "shared_expert_intermediate_size": 1024,
                    "mlp_only_layers": [0],
                },
            }), encoding="utf-8")
            nested_info = load_active_params_from_snapshot_config(nested_p)
            self.assertEqual(nested_info["arch"]["n_dense_layers"], 1)
            self.assertEqual(nested_info["arch"]["n_moe_layers"], 39)

            # Hybrid linear_attention (GatedDeltaNet) config: computes explicit linear-attention params
            hybrid_p = Path(tmp) / "hybrid_config.json"
            hybrid_p.write_text(json.dumps({
                "text_config": {
                    "num_hidden_layers": 40,
                    "hidden_size": 2048,
                    "vocab_size": 151936,
                    "num_attention_heads": 16,
                    "num_key_value_heads": 4,
                    "head_dim": 128,
                    "num_experts": 128,
                    "num_experts_per_tok": 8,
                    "moe_intermediate_size": 1024,
                    "shared_expert_intermediate_size": 1024,
                    "layer_types": ["linear_attention" if i % 4 != 3 else "full_attention" for i in range(40)],
                    "linear_num_key_heads": 16,
                    "linear_num_value_heads": 32,
                    "linear_key_head_dim": 128,
                    "linear_value_head_dim": 128,
                    "linear_conv_kernel_dim": 4,
                },
            }), encoding="utf-8")
            hybrid_info = load_active_params_from_snapshot_config(hybrid_p)
            self.assertEqual(hybrid_info["arch"]["n_linear_attn_layers"], 30)
            self.assertEqual(hybrid_info["arch"]["n_full_attn_layers"], 10)
            self.assertGreater(hybrid_info["active_params"], info["active_params"])

            # Hybrid linear_attention WITHOUT linear projection fields MUST fail loudly (never silently undercount!)
            bad_hybrid_p = Path(tmp) / "bad_hybrid_config.json"
            bad_hybrid_p.write_text(json.dumps({
                "num_hidden_layers": 4,
                "hidden_size": 2048,
                "vocab_size": 151936,
                "num_attention_heads": 16,
                "num_key_value_heads": 4,
                "head_dim": 128,
                "num_experts": 128,
                "num_experts_per_tok": 8,
                "moe_intermediate_size": 1024,
                "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            }), encoding="utf-8")
            with self.assertRaises(ValueError):
                load_active_params_from_snapshot_config(bad_hybrid_p)

            out_cfg = Path(tmp) / "sft_qwen.json"
            emitted = emit_qwen_sft_data_config(
                out_cfg,
                tinygsm_data_flops=480_000_000_000_000_000,
                smoltalk_py_data_flops=200_000_000_000_000_000,
                magicoder_py_data_flops=70_000_000_000_000_000,
            )
            self.assertEqual(sum(s.get("data_flops", 0) for s in emitted["sft"].values()), 750_000_000_000_000_000)
            self.assertEqual(emitted["sft"]["final_gsm8k"]["val_fraction"], 0.0)
            self.assertEqual(emitted["sft"]["final_mbpp"]["val_fraction"], 0.0)
            for src_key in ("final_metamath_arith", "final_tinygsm_qwen", "final_smoltalk_py_qwen", "final_magicoder_py_qwen"):
                self.assertEqual(emitted["sft"][src_key]["val_fraction"], DEFAULT_OVERSUPPLIED_SFT_VAL_FRACTION)

            # Allowlist val-split buffer handles datapipe.py:362 for both val_fraction=0.0 and 0.003
            self.assertEqual(required_datapipe_val_buffer(1000, 0.0), 1)
            buf_23k = required_datapipe_val_buffer(23_000, 0.003)
            tot_23k = 23_000 + buf_23k
            self.assertGreaterEqual(tot_23k - min(500, max(1, int(0.003 * tot_23k))), 23_000)
            allow_p = Path(tmp) / "allow.json"
            ameta = write_pinned_allowlist(allow_p, ["a" * 40, "b" * 40], val_buffer_keys=["c" * 40, "d" * 40])
            self.assertTrue(ameta["has_datapipe_val_sentinel_buffer"])
            self.assertEqual(ameta["val_buffer_count"], 2)
            self.assertEqual(ameta["total_keys"], 4)

            # MetaMathQA equation error detector + 1-decimal rounding fix + broadened $/comma regexes
            self.assertTrue(metamath_has_equation_error("Step 1: 3/2 + 3/2 = 6\nThe answer is: 6"))
            self.assertTrue(metamath_has_equation_error("We compute 2 * 4 - 1 = 8"))
            self.assertTrue(metamath_has_equation_error("She bought 2/3 * 200 = 400 grams of cheese."))
            self.assertTrue(metamath_has_equation_error("So 25 - (9 + 4 - 6) = 25 - 19 = 6 students."))
            self.assertTrue(metamath_has_equation_error("We compute 40 * 10 = 1200."))
            self.assertTrue(metamath_has_equation_error("Exact decimal wrong: 10 / 2 = 5.1"))
            # Error beyond 0.5 * 10^(-d) MUST still be caught (54/100 = 0.54 != 0.6)!
            self.assertTrue(metamath_has_equation_error("We compute 54 / 100 = 0.6"))
            self.assertTrue(metamath_has_equation_error("We compute 154 / 100 = 1.6"))
            self.assertFalse(metamath_has_equation_error("She gave away 48 x 1/3 = 16 shirts."))
            self.assertFalse(metamath_has_equation_error("So 30% of 400 = 0.30 * 400 = 120 nails were used."))
            self.assertFalse(metamath_has_equation_error("Solving 6x + 12 - 12 = 66 - 12 gives 6x = 54."))
            self.assertFalse(metamath_has_equation_error("He cries 4/3 * 2 = 8/3 = 2.67 tears."))
            self.assertFalse(metamath_has_equation_error("The percentage is 9 / 21 x 100 = 42.857142857142854"))
            self.assertFalse(metamath_has_equation_error("We divide: 100 / 3 = 33.33"))
            self.assertFalse(metamath_has_equation_error("Since he received $12, he sold 12 / 6.67 = 1.8 gold coins."))
            self.assertFalse(metamath_has_equation_error("Percent is (20 / 260) x 100 = 7.7"))
            self.assertFalse(metamath_has_equation_error("Total is 1,200 + 300 = 1,500"))
            self.assertIsNotNone(ARITHMETIC_EQUATION_RE.search("Total is $1,200 + $300 = $1,500"))
            self.assertIsNotNone(BROAD_ARITH_RE.search("He has 4.5 * 2 = 9.0 apples"))

    def test_v4_python_synth_exclusions_and_check_prod_transform_parity(self):
        # Disallowed modules/calls: unittest, time/sleep, eval/exec, tkinter
        self.assertIsNone(analyze_python_synth_code("import time\ndef f(x):\n    time.sleep(1)\n    return x\n"))
        self.assertIsNone(analyze_python_synth_code("def f(s):\n    return eval(s)\n"))
        self.assertIsNone(analyze_python_synth_code("def f(s):\n    exec(s)\n    return 1\n"))
        self.assertIsNone(analyze_python_synth_code("import unittest\ndef f(x):\n    return x\n"))
        self.assertIsNone(analyze_python_synth_code("import tkinter\ndef f():\n    return 1\n"))
        # Unit-test-writing prompt filter: catches asks, does NOT reject input-spec prompts
        self.assertTrue(is_unit_test_writing_prompt("Write a Python function `f` and include unit tests to verify it."))
        self.assertTrue(is_unit_test_writing_prompt("Implement `f(x)` using TDD-like test cases."))
        self.assertTrue(is_unit_test_writing_prompt("Write `f(x)` and test it with a test function."))
        self.assertTrue(is_unit_test_writing_prompt("Test cases: Write a few test cases to ensure the function works."))
        self.assertTrue(is_unit_test_writing_prompt("Write a set of test cases to validate `f`."))
        self.assertTrue(is_unit_test_writing_prompt("Implement the `test_calibrate` function to verify `calibrate`."))
        self.assertTrue(is_unit_test_writing_prompt("Write a function `test_process_data` to test `process_data`."))
        self.assertTrue(is_unit_test_writing_prompt("You should also write a function to verify the result."))
        self.assertFalse(is_unit_test_writing_prompt("You are given a code snippet that represents a test case for `f`. Implement `f`."))
        # Prompt-assert harness extraction preserves exact statement order and rejects undefined globals
        p_txt = (
            "Write `f(x)`.\n```python\nxs = [1, 2]\nassert f(xs) == 3\nxs = [4, 5]\nassert f(xs) == 9\n```\n"
        )
        ext = extract_prompt_assert_harness(p_txt, "def f(xs):\n    return sum(xs)\n")
        self.assertIsNotNone(ext)
        self.assertEqual(ext[1], 2)
        self.assertLess(ext[0].find("xs = [1, 2]"), ext[0].find("assert f(xs) == 3"))
        self.assertLess(ext[0].find("assert f(xs) == 3"), ext[0].find("xs = [4, 5]"))
        self.assertIsNone(extract_prompt_assert_harness("```python\nassert f(undefined_var) == 1\n```", "def f(x): return x"))
        # Check-vs-production parity: extract_python_synth_candidate MUST strip top-level asserts identically!
        doc = {
            "messages": [
                {"role": "user", "content": "Write a function `add_one(x)` that returns x + 1."},
                {"role": "assistant", "content": "```python\ndef add_one(x):\n    return x + 1\nassert add_one(2) == 3\n```"},
            ]
        }
        cand = extract_python_synth_candidate("r1", "smoltalk", doc)
        self.assertIsNotNone(cand)
        self.assertNotIn("assert", cand.code)
        # In-function runtime bug detector: catches real function bugs, ignores intentional explicit raise
        bug = detect_in_function_runtime_bug(
            "def f(n):\n    if n == 0 or n == 1:\n        return 1\n    return f(n-1) + f(n-3)\nf(5)\n"
        )
        self.assertIsNotNone(bug)
        self.assertEqual(bug["exc"], "RecursionError")
        explicit = detect_in_function_runtime_bug(
            "def f(x):\n    if x < 0:\n        raise ValueError('bad')\n    return x\nf(-1)\n"
        )
        self.assertIsNone(explicit)

    def test_v6_hardened_prompt_example_harness_and_ab_c_data_parity(self):
        from scripts.data_audit.reviewed_sft_clean import extract_prompt_example_harness

        # Multi-line or unparseable doctest output must return None instead of silently skipping.
        broken_doctest_prompt = (
            "Write `sum_mixed_list(lst)`.\n```python\n"
            ">>> sum_mixed_list([1, 2, '3'])\n6\n"
            ">>> sum_mixed_list([1, 2, '8'])\n"
            "Invalid literal for int() with base 10: '8'\n3\n```\n"
        )
        self.assertIsNone(
            extract_prompt_example_harness(broken_doctest_prompt, "def sum_mixed_list(lst):\n    return 0\n")
        )
        # Clean single-line literal doctests continue to extract properly — even alongside a `def f(x): ...` stub block!
        clean_doctest_prompt = (
            "Complete `double(x)`:\n```python\ndef double(x):\n    ...\n```\n"
            "Examples:\n```python\n"
            ">>> double(2)\n4\n"
            ">>> double(5)\n10\n```\n"
        )
        ext = extract_prompt_example_harness(clean_doctest_prompt, "def double(x):\n    return 2 * x\n")
        self.assertIsNotNone(ext)
        self.assertEqual(ext[1], 2)
        # Multi-line doctest continuation (`...`) inside a doctest block MUST still return None!
        multiline_doctest_prompt = (
            "Examples:\n```python\n"
            ">>> double(\n... 2)\n4\n"
            ">>> double(5)\n10\n```\n"
        )
        self.assertIsNone(
            extract_prompt_example_harness(multiline_doctest_prompt, "def double(x):\n    return 2 * x\n")
        )

        # emit_qwen_sft_data_config preserves exact integer FLOP parity including A/B pre-flight FLOPs
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sft_ab.json"
            emitted = emit_qwen_sft_data_config(
                p,
                tinygsm_data_flops=100_001,
                smoltalk_py_data_flops=200_003,
                magicoder_py_data_flops=50_005,
                ab_preflight_data_flops=12_347,
                tinygsm_ab_data_flops=4_111,
                python_synth_ab_data_flops=8_236,
            )
            self.assertEqual(
                sum(s.get("data_flops", 0) for s in emitted["sft"].values()),
                100_001 + 200_003 + 50_005 + 12_347,
            )
            self.assertEqual(emitted["sft"]["final_tinygsm_qwen"]["data_flops"], 100_001 + 4_111)
            self.assertEqual(
                emitted["sft"]["final_smoltalk_py_qwen"]["data_flops"]
                + emitted["sft"]["final_magicoder_py_qwen"]["data_flops"],
                200_003 + 50_005 + 8_236,
            )

    def test_v7_sft_data_config_prepare_data_schema_and_all_four_fallback_modes(self):
        from nanochat.datapipe import load_filter
        from scripts.prepare_data import build_config, check_catalog

        with tempfile.TemporaryDirectory() as tmp:
            # All 4 pass/fail combinations: T/T, T/F, F/T, F/F
            c_tt = emit_qwen_sft_data_config(
                Path(tmp) / "sft_tt.json",
                tinygsm_data_flops=100_001,
                smoltalk_py_data_flops=200_003,
                magicoder_py_data_flops=50_005,
                tinygsm_qwen_passed=True,
                python_synth_qwen_passed=True,
                ab_preflight_data_flops=12_347,
                tinygsm_ab_data_flops=4_111,
                python_synth_ab_data_flops=8_236,
            )
            c_tf = emit_qwen_sft_data_config(
                Path(tmp) / "sft_tf.json",
                tinygsm_data_flops=100_001,
                tinygsm_qwen_passed=True,
                python_synth_qwen_passed=False,
                tinygsm_ab_data_flops=4_111,
            )
            c_ft = emit_qwen_sft_data_config(
                Path(tmp) / "sft_ft.json",
                smoltalk_py_data_flops=200_003,
                magicoder_py_data_flops=50_005,
                tinygsm_qwen_passed=False,
                python_synth_qwen_passed=True,
                python_synth_ab_data_flops=8_236,
            )
            c_ff = emit_qwen_sft_data_config(
                Path(tmp) / "sft_ff.json",
                tinygsm_qwen_passed=False,
                python_synth_qwen_passed=False,
            )

            for cfg in (c_tt, c_tf, c_ft, c_ff):
                self.assertEqual(set(cfg.keys()), {"comment", "sft"})
                self.assertNotIn("ab_preflight_allocation", cfg)
                self.assertEqual(build_config(cfg, only={"__none__"}), {})
                for name, spec in cfg["sft"].items():
                    check_catalog("sft", name, spec)
                    self.assertTrue(callable(load_filter(spec["filter"])))

            # T/T records A/B allocation inside comment & exact FLOP sum
            self.assertIn("tinygsm=4,111", c_tt["comment"])
            self.assertEqual(sum(s["data_flops"] for s in c_tt["sft"].values()), 100_001 + 200_003 + 50_005 + 12_347)

            # T/F falls back Python-Synth cleanly to deterministic filters with data_flops=0
            self.assertEqual(c_tf["sft"]["final_tinygsm_qwen"]["data_flops"], 100_001 + 4_111)
            self.assertEqual(c_tf["sft"]["final_smoltalk_py_clean"]["filter"], "scripts.data_audit.reviewed_sft_clean:keep_smoltalk_python_synth")
            self.assertEqual(c_tf["sft"]["final_smoltalk_py_clean"]["data_flops"], 0)
            self.assertEqual(c_tf["sft"]["final_magicoder_py_clean"]["filter"], "scripts.data_audit.reviewed_sft_clean:keep_magicoder_python_synth")
            self.assertEqual(c_tf["sft"]["final_magicoder_py_clean"]["data_flops"], 0)

            # F/T falls back TinyGSM cleanly to deterministic filter with data_flops=0
            self.assertEqual(c_ft["sft"]["final_tinygsm_clean"]["filter"], "scripts.data_audit.reviewed_sft_clean:keep_tinygsm_clean_pool")
            self.assertEqual(c_ft["sft"]["final_tinygsm_clean"]["data_flops"], 0)
            self.assertEqual(
                c_ft["sft"]["final_smoltalk_py_qwen"]["data_flops"] + c_ft["sft"]["final_magicoder_py_qwen"]["data_flops"],
                200_003 + 50_005 + 8_236,
            )

            # F/F falls back all Qwen SFT lanes to deterministic 0-FLOP pools
            self.assertEqual(sum(s["data_flops"] for s in c_ff["sft"].values()), 0)
            self.assertEqual(
                set(c_ff["sft"].keys()),
                {"final_gsm8k", "final_mbpp", "final_metamath_arith", "final_tinygsm_clean", "final_smoltalk_py_clean", "final_magicoder_py_clean"},
            )

            # Strict validation on active lanes (reject bool/None/zero/negative) and AB on fallback lanes
            for bad_val in (None, 0, -10, True, 12.5):
                with self.assertRaises(ValueError):
                    emit_qwen_sft_data_config(
                        Path(tmp) / "bad.json",
                        tinygsm_data_flops=bad_val,
                        smoltalk_py_data_flops=100,
                        magicoder_py_data_flops=100,
                    )
            with self.assertRaises(ValueError):
                emit_qwen_sft_data_config(
                    Path(tmp) / "bad_ab_fb.json",
                    tinygsm_qwen_passed=False,
                    python_synth_qwen_passed=False,
                    ab_preflight_data_flops=100,
                )
            with self.assertRaises(ValueError):
                emit_qwen_sft_data_config(
                    Path(tmp) / "bad_tg_ab.json",
                    tinygsm_qwen_passed=False,
                    python_synth_qwen_passed=True,
                    smoltalk_py_data_flops=100,
                    magicoder_py_data_flops=100,
                    tinygsm_ab_data_flops=50,
                )

            # Fallback alias parity with committed configs/data/final_sft.json AND live downstream
            # compile_reviewed_sft_plan -> build_sft_roster -> match_validation(..., world_size=8)!
            repo_root = Path(__file__).resolve().parents[1]
            static_sft = json.loads((repo_root / "configs/data/final_sft.json").read_text(encoding="utf-8"))
            self.assertEqual(set(c_ff["sft"].keys()), set(static_sft["sft"].keys()))
            for k, spec in static_sft["sft"].items():
                self.assertEqual(c_ff["sft"][k]["registry"], spec["registry"])
                self.assertEqual(c_ff["sft"][k]["filter"], spec["filter"])
                self.assertEqual(c_ff["sft"][k]["val_fraction"], spec["val_fraction"])

            import argparse
            import os
            from hashlib import sha256

            from nanochat.datapipe import PIPELINE_VERSION, content_sha256, doc_key
            from scripts.data_audit.qwen_tinygsm_prepack import (
                build_coverage_first_sft_order,
                compile_reviewed_sft_plan,
                write_reviewed_sft_roster,
            )
            from scripts.sft_selected_roster import build_sft_roster, sft_roster_options
            from scripts.sft_validation import match_validation

            prev_base = os.environ.get("NANOCHAT_BASE_DIR")
            os.environ["NANOCHAT_BASE_DIR"] = str(Path(tmp) / "base_fb")
            try:
                base = Path(tmp) / "base_fb"
                alias_by_src = {
                    "gsm8k": "final_gsm8k",
                    "mbpp": "final_mbpp",
                    "metamath_arith": "final_metamath_arith",
                    "tinygsm": "final_tinygsm_qwen",
                    "smoltalk_py": "final_smoltalk_py_clean",
                    "magicoder_py": "final_magicoder_py_clean",
                }
                self.assertEqual(set(alias_by_src.values()), set(c_tf["sft"].keys()))
                fingerprints = {}
                key_to_ord = {}
                tr_by_src = {}
                for src, alias in alias_by_src.items():
                    tr_docs = [
                        {"messages": [{"role": "user", "content": f"{src} train q {i}"}, {"role": "assistant", "content": f"ans {i}"}]}
                        for i in range(6)
                    ]
                    va_n = 1 if src in ("gsm8k", "mbpp") else 4
                    va_docs = [
                        {"messages": [{"role": "user", "content": f"{src} val q {i}"}, {"role": "assistant", "content": f"vans {i}"}]}
                        for i in range(va_n)
                    ]
                    tr_by_src[src] = tr_docs
                    sdir = base / "data" / "sft" / alias
                    sdir.mkdir(parents=True, exist_ok=True)
                    tr_p = sdir / "train.jsonl"
                    va_p = sdir / "val.jsonl"
                    tr_p.write_text("".join(json.dumps(d) + "\n" for d in tr_docs), encoding="utf-8")
                    va_p.write_text("".join(json.dumps(d) + "\n" for d in va_docs), encoding="utf-8")
                    outputs = [
                        {"file": "train.jsonl", "bytes": tr_p.stat().st_size, "content_sha256": content_sha256(str(tr_p))},
                        {"file": "val.jsonl", "bytes": va_p.stat().st_size, "content_sha256": content_sha256(str(va_p))},
                    ]
                    spec = c_tf["sft"][alias]
                    fp = sha256(
                        json.dumps(
                            {"spec": spec, "version": PIPELINE_VERSION, "outputs": [(o["file"], o["content_sha256"]) for o in outputs]},
                            sort_keys=True,
                        ).encode("utf-8")
                    ).hexdigest()
                    (sdir / "manifest.json").write_text(
                        json.dumps({"name": alias, "kind": "sft", "pipeline_version": PIPELINE_VERSION, "spec": spec, "outputs": outputs, "fingerprint": fp}),
                        encoding="utf-8",
                    )
                    fingerprints[alias] = fp
                    key_to_ord[alias] = {doc_key(d): i for i, d in enumerate(tr_docs)}

                extra_docs = (
                    [("metamath_arith", i, d) for i, d in enumerate(tr_by_src["metamath_arith"])]
                    + [("smoltalk_py", i, d) for i, d in enumerate(tr_by_src["smoltalk_py"])]
                    + [("magicoder_py", i, d) for i, d in enumerate(tr_by_src["magicoder_py"])]
                )
                ordered = build_coverage_first_sft_order(
                    tr_by_src["gsm8k"], tr_by_src["mbpp"], tr_by_src["tinygsm"],
                    gsm_repeats=2, mbpp_repeats=2, extra_sft_docs=extra_docs, seed=42,
                )
                roster = compile_reviewed_sft_plan(ordered, alias_by_src, fingerprints, alias_key_to_ordinal=key_to_ord)
                rpath = base / "tf_roster.json"
                rmeta = write_reviewed_sft_roster(rpath, roster)
                cli_opts = sft_roster_options(argparse.Namespace(sft_roster=str(rpath), sft_roster_sha256=rmeta["sha256"]))
                mix = ",".join([
                    "final_gsm8k:2", "final_mbpp:2", "final_tinygsm_qwen:@6",
                    "final_metamath_arith:@6", "final_smoltalk_py_clean:@6", "final_magicoder_py_clean:@6",
                ])
                ds, val_mix, _ = build_sft_roster(mix, **cli_opts)
                matched_val, val_rows, no_holdout = match_validation(ds, val_mix, view=None, world_size=8)
                self.assertEqual(len(ds), len(ordered))
                self.assertGreaterEqual(len(matched_val), 8)
                self.assertEqual(no_holdout, 0)
                self.assertEqual(set(val_rows.keys()), set(alias_by_src.values()))
            finally:
                if prev_base is None:
                    os.environ.pop("NANOCHAT_BASE_DIR", None)
                else:
                    os.environ["NANOCHAT_BASE_DIR"] = prev_base

    def test_l2_rescue_rubric_gross_vs_corner_case_split_and_tight_fpr_gates(self):
        from scripts.data_audit.qwen_python_synth_check import (
            PYTHON_SYNTH_RUBRIC,
            classify_mbpp_rule_family,
            classify_static_proof_case,
        )

        # 1. Rubric includes concise valid-input clarification
        self.assertIn("explicitly stated requirements and standard valid inputs", PYTHON_SYNTH_RUBRIC)
        self.assertIn("unstated defensive type-checking or empty-input guards", PYTHON_SYNTH_RUBRIC)

        # 2. Deterministic rule-family & legacy prompt-fallback classification
        self.assertEqual(classify_mbpp_rule_family("prime_predicate"), "prime_predicate")
        self.assertEqual(classify_mbpp_rule_family("visible_reversed_trend"), "fixture_invariant")
        self.assertEqual(classify_mbpp_rule_family("ipv4_address"), "edge_probe")
        self.assertEqual(classify_mbpp_rule_family("singleton_run_frequency"), "fault")
        self.assertEqual(classify_mbpp_rule_family("signed_gcd"), "passive")

        # Prompt fallback works identically on legacy cases without mbpp_rule_family metadata
        self.assertEqual(
            classify_static_proof_case({
                "problem": "Write a python function to check whether a given number is prime or not.",
                "subtype": "mbpp_static_proof_defect",
            })[:2],
            ("gross_spec_defect", "prime_predicate"),
        )
        self.assertEqual(
            classify_static_proof_case({
                "problem": "Write a python function to check whether the given sequence of numbers has a decreasing trend or not.",
                "subtype": "mbpp_static_proof_defect",
            })[:2],
            ("gross_spec_defect", "fixture_invariant"),
        )
        self.assertEqual(
            classify_static_proof_case({
                "problem": "Write a function to check whether the given ip address is valid or not using regex.",
                "subtype": "mbpp_static_proof_defect",
            })[:2],
            ("static_corner_case", "edge_probe"),
        )

        # 3. Realistic 391-case scale gate check: 100 planted, 31 UT fail, 8 gross MBPP, 52 corner MBPP, 200 positives (100 MBPP + 50 SmolTalk + 50 Magicoder)
        cases = []
        replies = {}
        admit = {"status": "scored", "matches_spec": "yes", "logic_correct": "correct", "mbpp_relevance": "high"}
        reject = {"status": "scored", "matches_spec": "no", "logic_correct": "buggy", "mbpp_relevance": "medium"}
        for cls in PYTHON_SYNTH_PLANTED_CLASSES:
            for j in range(25):
                cid = f"p:{cls}:{j}"
                cases.append({"case_id": cid, "channel": "planted_defect", "subtype": cls, "source_dataset": "mbpp", "length_bucket": "short"})
                replies[cid] = reject
        for j in range(31):
            cid = f"ut:{j}"
            cases.append({"case_id": cid, "channel": "natural_unit_test_fail", "subtype": "magicoder_in_fn_runtime_bug", "source_dataset": "magicoder", "length_bucket": "short"})
            replies[cid] = reject
        for j in range(8):
            cid = f"sp_gross:{j}"
            cases.append({
                "case_id": cid,
                "channel": "natural_static_proof_defect",
                "subtype": "mbpp_static_proof_defect",
                "source_dataset": "mbpp",
                "problem": "Write a python function to check whether a given number is prime or not.",
                "mbpp_rule_family": "prime_predicate" if j == 0 else "visible_reversed_trend",
                "mbpp_rule_category": "prime_predicate" if j == 0 else "fixture_invariant",
                "length_bucket": "short",
            })
            replies[cid] = reject
        for j in range(52):
            cid = f"sp_corner:{j}"
            cases.append({
                "case_id": cid,
                "channel": "natural_static_proof_defect",
                "subtype": "mbpp_static_proof_defect",
                "source_dataset": "mbpp",
                "problem": "Write a function to check whether the given ip address is valid or not using regex.",
                "mbpp_rule_family": "ipv4_address",
                "mbpp_rule_category": "edge_probe",
                "length_bucket": "short",
            })
            # 26/52 = 50% on subtle static corner-case probes (>= 0.45 bounded channel)
            replies[cid] = reject if j < 26 else admit
        for src, n_pos, n_fp in (("mbpp", 100, 14), ("smoltalk", 50, 4), ("magicoder", 50, 4)):
            for j in range(n_pos):
                cid = f"pos:{src}:{j}"
                cases.append({"case_id": cid, "channel": "clean_positive", "subtype": f"{src}_pos", "source_dataset": src, "length_bucket": "short" if j % 2 == 0 else "long"})
                replies[cid] = reject if j < n_fp else admit

        bench = {"schema": PYTHON_SYNTH_CHECK_SCHEMA, "benchmark_sha256": "0" * 64, "cases": cases}
        rep = evaluate_python_synth_check(bench, replies)
        self.assertTrue(rep["passed"], rep["failures"])
        self.assertEqual(rep["metrics"]["natural_unit_test_fail_tpr"]["total"], 31)
        self.assertEqual(rep["metrics"]["gross_functional_bug_tpr"]["total"], 39)
        self.assertEqual(rep["metrics"]["natural_static_corner_case_tpr"]["total"], 52)
        self.assertEqual(rep["metrics"]["natural_static_corner_case_tpr"]["rate"], 0.5)
        self.assertNotIn("natural_negative_tpr", rep["metrics"])
        self.assertIn("natural_negative_tpr", rep["diagnostics"])

        # Tight smoltalk_positive_fpr <= 0.08: 5/50 (0.10) MUST FAIL!
        bad_smol = dict(replies)
        bad_smol["pos:smoltalk:4"] = reject
        rep_bad_smol = evaluate_python_synth_check(bench, bad_smol)
        self.assertFalse(rep_bad_smol["passed"])
        self.assertTrue(any("smoltalk_positive_fpr" in f for f in rep_bad_smol["failures"]))

        # Tight magicoder_positive_fpr <= 0.08: 5/50 (0.10) MUST FAIL!
        bad_mag = dict(replies)
        bad_mag["pos:magicoder:4"] = reject
        rep_bad_mag = evaluate_python_synth_check(bench, bad_mag)
        self.assertFalse(rep_bad_mag["passed"])
        self.assertTrue(any("magicoder_positive_fpr" in f for f in rep_bad_mag["failures"]))

        # Gross functional bug hard gate (39 total): dropping 6/39 (33/39 = 0.8462 < 0.85) MUST FAIL!
        bad_gross = dict(replies)
        for j in range(6):
            bad_gross[f"sp_gross:{j}"] = admit
        rep_bad_gross = evaluate_python_synth_check(bench, bad_gross)
        self.assertFalse(rep_bad_gross["passed"])
        self.assertTrue(any("gross_functional_bug_tpr" in f for f in rep_bad_gross["failures"]))

        # Subtle static corner-case bounded channel: 23/52 = 0.4423 < 0.45 MUST FAIL!
        bad_corner = dict(replies)
        for j in range(23, 26):
            bad_corner[f"sp_corner:{j}"] = admit
        rep_bad_corner = evaluate_python_synth_check(bench, bad_corner)
        self.assertFalse(rep_bad_corner["passed"])
        self.assertTrue(any("natural_static_corner_case_tpr" in f for f in rep_bad_corner["failures"]))


if __name__ == "__main__":
    unittest.main()
