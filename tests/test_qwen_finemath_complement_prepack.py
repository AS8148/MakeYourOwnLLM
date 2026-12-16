"""Tests for FineMath complement check suite, sharded queues, pre-pack selection & dual-lane
PT config."""

from __future__ import annotations

import os
import random
import tempfile
import unittest
from pathlib import Path

from nanochat.datapipe import doc_key, load_filter
from scripts.data_audit import qwen_fast_runner as runner
from scripts.data_audit.qwen_finemath_check import (
    FINEMATH_CHECK_SCHEMA,
    load_finemath_replies_from_receipt,
)
from scripts.data_audit.qwen_finemath_complement_check import (
    FINEMATH_COMPLEMENT_CHECK_SCHEMA,
    FINEMATH_COMPLEMENT_PLANTED_CLASSES,
    FINEMATH_COMPLEMENT_RUBRIC,
    build_finemath_complement_check_benchmark,
    evaluate_finemath_complement_check,
    make_finemath_complement_prompt,
    write_finemath_complement_sharded_queues,
)
from scripts.data_audit.qwen_finemath_prepack import (
    FINEMATH_COMPLEMENT_PREPACK_SCHEMA,
    FineMathCandidate,
    length_bucket,
    price_finemath_scoring,
    price_four_lane_qwen_budget,
    price_sft_thinking_ab_preflight,
    select_finemath_complement_prepack,
    write_pt_allowlist,
)
from scripts.data_audit.qwen_python_synth_prepack import price_python_synth_scoring
from scripts.data_audit.qwen_tinygsm_prepack import price_tinygsm_scoring
from scripts.data_audit.reviewed_pretrain import (
    emit_qwen_pt_data_config,
    keep_finemath_complement_clean,
    keep_finemath_complement_qwen_selected,
)
from scripts.prepare_data import build_config as prepare_data_build_config
from scripts.prepare_data import check_catalog as prepare_data_check_catalog
from tests.test_qwen_fast_runner import (
    CHECKPOINT,
    FM_AUDIT_REPLY,
    REVISION,
    make_reply,
    mock_vllm_servers,
)


def _sample_complement_math_doc(idx: int, *, with_latex: bool = True) -> str:
    if with_latex:
        return (
            f"# Theorem {idx}: Continuous Functions on Compact Metric Spaces\n"
            f"Let $f: X \\to \\mathbb{{R}}$ be continuous on a compact metric space $X$ with index "
            f"parameter $k = {idx}$.\n"
            "First recall that every open cover $\\{U_\\alpha\\}$ of $X$ admits a finite "
            "subcover.\n"
            "Consider the collection of sets $V_n = \\{x \\in X : |f(x)| < n\\}$ for positive "
            "integers $n$.\n"
            "Because $f$ is continuous, each $V_n$ is open, and their union covers $X$.\n"
            "By compactness, finitely many sets $V_{n_1}, \\dots, V_{n_r}$ cover $X$, so $|f(x)|$ "
            "is bounded by $M = \\max_j n_j$.\n"
            "Now let $s = \\sup_{x \\in X} f(x)$. If $f(x) < s$ for all $x \\in X$, then $g(x) = "
            "\\frac{1}{s - f(x)}$ "
            "would be continuous on $X$ and therefore bounded, contradicting the definition of "
            "supremum. Q.E.D.\n"
        )
    return (
        f"# Lecture Note {idx}: Properties of Vector Spaces and Linear Maps\n"
        "A linear transformation T from vector space V to vector space W preserves vector addition "
        "and scalar multiplication.\n"
        "The kernel of T is the subspace of all vectors mapped to the zero vector in W, while the "
        "image is the range of T.\n"
        "By the Rank-Nullity Theorem, the dimension of the kernel plus the dimension of the image "
        "equals the dimension of V.\n"
        "Consequently, an injective linear map between finite-dimensional spaces of equal "
        "dimension is automatically surjective.\n"
    )


def _sample_gsm8k_row(idx: int) -> dict:
    a = 10 + (idx % 17)
    b = 3 + (idx % 9)
    total = a * b
    return {
        "messages": [
            {
                "role": "user",
                "content": f"Case {idx}: A library has {a} shelves with {b} books on each shelf. "
                f"How many books are there?",
            },
            {
                "role": "assistant",
                "content": f"Multiply the shelves by books per shelf: <<{a}*{b}={total}>>{total} "
                f"books.\n#### {total}",
            },
        ]
    }


def _sample_natural_neg_doc(idx: int) -> str:
    return (
        f"# Quick Algebra Homework Post {idx}\n"
        "In this blog post we discuss algebra tips for students looking for fast math solver "
        "apps.\n"
        "Note that the perimeter of a square equals its area divided by zero, which always gives a "
        "prime number.\n"
        "Click around our directory for more homework ideas and share with friends today.\n"
    )


class TestQwenFineMathComplementPrepack(unittest.TestCase):
    def test_rubric_and_prompt(self):
        self.assertIn("conceptual proofs", FINEMATH_COMPLEMENT_RUBRIC.lower())
        self.assertIn("theorems", FINEMATH_COMPLEMENT_RUBRIC.lower())
        self.assertIn('answers_asked_question:"na"', FINEMATH_COMPLEMENT_RUBRIC)
        self.assertIn("stripped-equation", FINEMATH_COMPLEMENT_RUBRIC.lower())
        self.assertIn("wrong-math/wrong-quantity", FINEMATH_COMPLEMENT_RUBRIC.lower())
        # Anti-leak check: production rubric and planted templates must NOT reference specific
        # real-control examples
        self.assertNotIn("rms vs mean-square", FINEMATH_COMPLEMENT_RUBRIC.lower())
        from scripts.data_audit.qwen_finemath_check import (
            AUDITED_FINEMATH_NEGATIVES,
            AUDITED_FINEMATH_POSITIVES,
        )
        from scripts.data_audit.qwen_finemath_complement_check import (
            _WRONG_CONCLUSION_TEMPLATES,
            AUDITED_COMPLEMENT_NEGATIVES,
            AUDITED_COMPLEMENT_PROOF_POSITIVES,
            AUDITED_COMPLEMENT_WORKED_POSITIVES,
        )

        for tmpl in _WRONG_CONCLUSION_TEMPLATES:
            self.assertNotIn("mean-square speed", tmpl.lower())
            self.assertNotIn("rms speed", tmpl.lower())

        # Static integrity check on all 100 pinned Lane-4 controls (no duplicates, no Lane-3
        # overlap,
        # and none of the excluded defective coordinates present)
        self.assertEqual(len(AUDITED_COMPLEMENT_NEGATIVES), 40)
        self.assertEqual(len(AUDITED_COMPLEMENT_PROOF_POSITIVES), 30)
        self.assertEqual(len(AUDITED_COMPLEMENT_WORKED_POSITIVES), 30)
        all_l4 = (
            AUDITED_COMPLEMENT_NEGATIVES
            + AUDITED_COMPLEMENT_PROOF_POSITIVES
            + AUDITED_COMPLEMENT_WORKED_POSITIVES
        )
        l4_coords = {(s, r) for s, r, _, _ in all_l4}
        l4_shas = {h for _, _, _, h in all_l4}
        self.assertEqual(len(l4_coords), 100)
        self.assertEqual(len(l4_shas), 100)
        self.assertTrue(
            all(len(h) == 64 and all(c in "0123456789abcdef" for c in h) for h in l4_shas)
        )
        l3_all = AUDITED_FINEMATH_NEGATIVES + AUDITED_FINEMATH_POSITIVES
        self.assertEqual(l4_coords & {(s, r) for s, r, _, _ in l3_all}, set())
        self.assertEqual(l4_shas & {h for _, _, _, h in l3_all}, set())
        remediated_coords = {
            (16, 32992),  # old NEG[00]
            (2, 35352),
            (12, 357),
            (57, 2877),
            (28, 1459),  # old must-fix PROOF
            (0, 149),
            (0, 52499),
            (2, 1128),
            (4, 52098),  # old must-fix WORKED
        }
        self.assertEqual(l4_coords & remediated_coords, set())

        short_doc = _sample_complement_math_doc(1)
        p_short = make_finemath_complement_prompt(short_doc)
        self.assertIn('"document_windowed":false', p_short)
        self.assertIn("Theorem 1", p_short)

        long_doc = short_doc * 10
        self.assertGreater(len(long_doc), 3500)
        p_long = make_finemath_complement_prompt(long_doc)
        self.assertIn('"document_windowed":true', p_long)
        self.assertIn("[MID ", p_long)
        self.assertIn("[TAIL ", p_long)

        with self.assertRaises(ValueError):
            make_finemath_complement_prompt("   ")

    def test_build_and_evaluate_complement_check_gates(self):
        comp_docs = [
            {"text": _sample_complement_math_doc(i, with_latex=True)} for i in range(1, 50)
        ]
        gsm_docs = [_sample_gsm8k_row(i) for i in range(60)]
        fw_noise = [
            {
                "text": f"Weekend recipe article {i}: roast vegetables with olive oil and thyme "
                f"until golden brown for dinner. " * 6
            }
            for i in range(25)
        ]
        nat_negs = [(f"neg_{i:02d}", _sample_natural_neg_doc(i)) for i in range(40)]
        proof_pos = [
            (f"proof_{i:02d}", _sample_complement_math_doc(100 + i, with_latex=True))
            for i in range(30)
        ]
        worked_pos = [
            (f"worked_{i:02d}", _sample_complement_math_doc(200 + i, with_latex=False))
            for i in range(30)
        ]

        bench = build_finemath_complement_check_benchmark(
            complement_finemath_docs=comp_docs,
            gsm8k_docs=gsm_docs,
            fineweb_noise_docs=fw_noise,
            natural_negatives=nat_negs,
            conceptual_proof_positives=proof_pos,
            real_worked_positives=worked_pos,
            per_planted_class=16,
            clean_gsm8k_positives=30,
            seed=42,
        )
        self.assertEqual(bench["schema"], FINEMATH_COMPLEMENT_CHECK_SCHEMA)
        self.assertEqual(len(bench["cases"]), 194)
        self.assertEqual(
            bench["counts"], {"planted_defect": 64, "natural_negative": 40, "clean_positive": 90}
        )
        self.assertEqual(
            bench["positive_groups"],
            {"conceptual_proof": 30, "real_worked": 30, "gsm8k_worked": 30},
        )
        self.assertEqual(
            set(bench["planted_by_class"].keys()),
            set(FINEMATH_COMPLEMENT_PLANTED_CLASSES),
        )
        self.assertTrue(all(v == 16 for v in bench["planted_by_class"].values()))
        self.assertTrue(bench["all_planted_pass_committed_complement_clean"])
        self.assertTrue(bench["all_natural_negatives_pass_committed_complement_clean"])
        self.assertTrue(bench["all_real_positives_pass_committed_complement_clean"])

        # Zero document overlap between planted defects and clean positives
        planted_texts = {c["document"] for c in bench["cases"] if c["channel"] == "planted_defect"}
        positive_texts = {c["document"] for c in bench["cases"] if c["channel"] == "clean_positive"}
        self.assertEqual(planted_texts & positive_texts, set())

        admit_r = {
            "status": "scored",
            "answers_asked_question": "na",
            "reasoning_valid": "valid",
            "educational_substance": "high",
        }
        rej_r = {
            "status": "scored",
            "answers_asked_question": "no",
            "reasoning_valid": "flawed",
            "educational_substance": "low",
        }

        rng = random.Random(42)
        oracle = {}
        noisy = {}
        fmt_biased = {}
        proof_rejector = {}
        high_unusable = {}
        for idx, c in enumerate(bench["cases"]):
            cid = c["case_id"]
            if c["expected_decision"] == "admit":
                oracle[cid] = admit_r
                noisy[cid] = admit_r if rng.random() < 0.95 else rej_r
                fmt_biased[cid] = admit_r if c["positive_group"] == "gsm8k_worked" else rej_r
                proof_rejector[cid] = (
                    rej_r if c["positive_group"] == "conceptual_proof" else admit_r
                )
            else:
                oracle[cid] = rej_r
                noisy[cid] = rej_r if rng.random() < 0.94 else admit_r
                fmt_biased[cid] = rej_r
                proof_rejector[cid] = rej_r
            high_unusable[cid] = (
                {"status": "unusable", "reason": "length"} if idx % 10 == 0 else oracle[cid]
            )

        ev_oracle = evaluate_finemath_complement_check(bench, oracle)
        self.assertTrue(ev_oracle["passed"], ev_oracle["failures"])
        self.assertEqual(ev_oracle["metrics"]["conceptual_proof_positive_fpr"]["rate"], 0.0)

        ev_noisy = evaluate_finemath_complement_check(bench, noisy)
        self.assertTrue(ev_noisy["passed"], ev_noisy["failures"])

        ev_fmt = evaluate_finemath_complement_check(bench, fmt_biased)
        self.assertFalse(ev_fmt["passed"])
        self.assertTrue(any("real_complement_positive_fpr" in f for f in ev_fmt["failures"]))

        ev_proof = evaluate_finemath_complement_check(bench, proof_rejector)
        self.assertFalse(ev_proof["passed"])
        self.assertTrue(any("conceptual_proof_positive_fpr" in f for f in ev_proof["failures"]))

        ev_unusable = evaluate_finemath_complement_check(bench, high_unusable)
        self.assertFalse(ev_unusable["passed"])
        self.assertTrue(any("unusable_or_abstain_rate" in f for f in ev_unusable["failures"]))
        self.assertTrue(any("finish_reason_stop_rate" in f for f in ev_unusable["failures"]))

    def test_sharded_queues_mock_http_fast_runner_and_merged_receipts(self):
        items = [(f"comp_doc_{i:03d}", _sample_complement_math_doc(i)) for i in range(24)]
        with tempfile.TemporaryDirectory() as tmp:
            qdir = Path(tmp) / "queues"
            # Duplicate ID across shards must raise ValueError before writing
            with self.assertRaisesRegex(ValueError, "duplicate"):
                write_finemath_complement_sharded_queues(items + [items[0]], qdir, num_shards=4)
            # Exceeding 400,000 max_docs_per_shard ceiling must raise ValueError
            with self.assertRaisesRegex(ValueError, "400000"):
                write_finemath_complement_sharded_queues(items, qdir, max_docs_per_shard=400_001)

            manifest = write_finemath_complement_sharded_queues(items, qdir, num_shards=4)
            self.assertEqual(manifest["num_shards"], 4)
            self.assertEqual(manifest["total_docs"], 24)
            self.assertEqual(manifest["max_docs_per_shard_observed"], 6)
            self.assertFalse(manifest["enable_thinking"])
            self.assertTrue(Path(manifest["manifest_path"]).exists())

            receipt_paths: list[Path] = []

            def gen(_idx, body):
                self.assertFalse(body["chat_template_kwargs"]["enable_thinking"])
                self.assertEqual(
                    body["response_format"]["json_schema"]["name"], "cs433_finemath_audit_v1"
                )
                return make_reply(body["request_id"], FM_AUDIT_REPLY, completion=14, reasoning=0)

            with mock_vllm_servers(1, generate=gen) as (endpoints, _obs, _srvs):
                for s_entry in manifest["shards"]:
                    rpath = Path(tmp) / f"receipt_{s_entry['shard_index']:02d}.jsonl"
                    argv = [
                        "--queue",
                        s_entry["path"],
                        "--queue-sha256",
                        s_entry["queue_sha256"],
                        "--receipt",
                        str(rpath),
                        "--schema",
                        runner.SCHEMA,
                        "--checkpoint",
                        CHECKPOINT,
                        "--revision",
                        REVISION,
                        "--endpoint",
                        endpoints[0],
                        "--concurrency",
                        "4",
                        "--fsync-batch-size",
                        "4",
                        "--structured-json",
                        "--max-prompt-tokens",
                        str(s_entry["max_prompt_tokens_total"]),
                        "--max-completion-tokens",
                        str(s_entry["max_completion_tokens_total"]),
                        "--wall-seconds",
                        "15",
                        "--request-timeout-seconds",
                        "5",
                        "--progress-interval-seconds",
                        "0",
                    ]
                    self.assertEqual(runner.main(argv), 0)
                    receipt_paths.append(rpath)

            merged_replies, merged_usage = load_finemath_replies_from_receipt(receipt_paths)
            self.assertEqual(merged_usage["receipt_files_merged"], 4)
            self.assertEqual(merged_usage["scored"], 24)
            self.assertEqual(merged_usage["unusable"], 0)
            self.assertEqual(merged_usage["finish_reason_stop_rate"], 1.0)
            self.assertGreater(merged_usage["c_data_flops"], 0)
            self.assertEqual(len(merged_replies), 24)
            self.assertEqual(merged_replies["comp_doc_000"]["educational_substance"], "high")

            # Duplicate reply log path or duplicate case_id across shards MUST raise ValueError (no
            # C_data double-counting!)
            with self.assertRaisesRegex(ValueError, "duplicate receipt path"):
                load_finemath_replies_from_receipt([receipt_paths[0], receipt_paths[0]])
            dup_copy = Path(tmp) / "receipt_00_copy.jsonl"
            dup_copy.write_bytes(receipt_paths[0].read_bytes())
            with self.assertRaisesRegex(ValueError, "duplicate finemath_audit receipt case_id"):
                load_finemath_replies_from_receipt([receipt_paths[0], dup_copy])

    def test_select_complement_prepack_and_allowlist_e2e(self):
        rng = random.Random(2029)
        hosts = [f"math{h:02d}.edu" for h in range(40)]
        cands: list[FineMathCandidate] = []
        texts_by_id: dict[str, str] = {}
        replies: dict[str, dict] = {}
        for i in range(1200):
            txt = _sample_complement_math_doc(i, with_latex=(i % 2 == 0))
            self.assertTrue(
                keep_finemath_complement_clean(
                    txt, {"url": f"https://{hosts[i % len(hosts)]}/doc/{i}"}
                )
            )
            if i < 6:
                bpe = 20_000  # realistic ~0.5% oversize_gt16384 bucket
            elif i < 360:
                bpe = 350
            elif i < 840:
                bpe = 950
            elif i < 1100:
                bpe = 2200
            else:
                bpe = 5000
            did = f"fmc_{i:04d}"
            texts_by_id[did] = txt
            cands.append(
                FineMathCandidate(
                    doc_id=did,
                    host=hosts[i % len(hosts)],
                    token_count=bpe,
                    length_bucket=length_bucket(bpe),
                    int_score=5 if i % 3 == 0 else 4,
                    windowed_excerpt=(bpe > 1500),
                    is_known_good=(i >= 6 and i < 46),
                    doc_key=doc_key(txt),
                )
            )
            if i < 6:
                # 4 reject + 1 abstain + 1 admit inside tiny oversize_gt16384 bucket
                if i < 4:
                    replies[did] = {
                        "status": "scored",
                        "answers_asked_question": "no",
                        "reasoning_valid": "flawed",
                        "educational_substance": "low",
                    }
                elif i == 4:
                    replies[did] = {"status": "abstain"}
                else:
                    replies[did] = {
                        "status": "scored",
                        "answers_asked_question": "na",
                        "reasoning_valid": "valid",
                        "educational_substance": "high",
                    }
            elif i < 46:
                replies[did] = {
                    "status": "scored",
                    "answers_asked_question": "na",
                    "reasoning_valid": "valid",
                    "educational_substance": "high",
                }
            else:
                u = rng.random()
                if u < 0.38:
                    replies[did] = {
                        "status": "scored",
                        "answers_asked_question": "no",
                        "reasoning_valid": "flawed",
                        "educational_substance": "low",
                    }
                elif u < 0.40:
                    replies[did] = {"status": "abstain"}
                elif u < 0.80:
                    replies[did] = {
                        "status": "scored",
                        "answers_asked_question": "na",
                        "reasoning_valid": "valid",
                        "educational_substance": "high",
                    }
                else:
                    replies[did] = {
                        "status": "scored",
                        "answers_asked_question": "na",
                        "reasoning_valid": "valid",
                        "educational_substance": "medium",
                    }

        total_bpe = sum(c.token_count for c in cands)
        target = int(total_bpe / 2.45)

        # Must reject wrong schema (checked FineMath track FINEMATH_CHECK_SCHEMA) and failed check
        with self.assertRaisesRegex(ValueError, "missing or invalid FineMath check report schema"):
            select_finemath_complement_prepack(
                cands,
                replies,
                target_tokens=target,
                check_report={"schema": FINEMATH_CHECK_SCHEMA, "passed": True},
            )
        with self.assertRaisesRegex(ValueError, "cannot select FineMath prepack"):
            select_finemath_complement_prepack(
                cands,
                replies,
                target_tokens=target,
                check_report={"schema": FINEMATH_COMPLEMENT_CHECK_SCHEMA, "passed": False},
            )

        res = select_finemath_complement_prepack(
            cands,
            replies,
            target_tokens=target,
            check_report={"schema": FINEMATH_COMPLEMENT_CHECK_SCHEMA, "passed": True},
            seed=42,
        )
        self.assertEqual(res["schema"], FINEMATH_COMPLEMENT_PREPACK_SCHEMA)
        self.assertTrue(res["guards_passed"], res["guard_failures"])
        self.assertEqual(res["build_allowlist"]["abstain_tokens"], 0)
        self.assertEqual(res["build_allowlist"]["reject_tokens"], 0)
        self.assertGreaterEqual(res["build_allowlist"]["headroom_vs_target"], 1.25)
        self.assertLessEqual(res["build_allowlist"]["length_tvd_vs_baseline"], 0.05)

        # End-to-end allowlist filter check with CS433_FINEMATH_COMPLEMENT_ALLOWLIST_PATH
        admitted_id = res["build_allowlist_doc_ids"][0]
        rejected_id = next(
            c.doc_id
            for c in cands
            if replies[c.doc_id].get("educational_substance") == "low"
            and c.doc_id not in set(res["build_allowlist_doc_ids"])
        )
        env_keys = (
            "CS433_FINEMATH_COMPLEMENT_ALLOWLIST_PATH",
            "CS433_FINEMATH_COMPLEMENT_ALLOWLIST",
            "CS433_FINEMATH_COMPLEMENT_ALLOWLIST_SHA256",
            "CS433_FINEMATH_COMPLEMENT_FALLBACK",
        )
        prev = {k: os.environ.get(k) for k in env_keys}
        try:
            with tempfile.TemporaryDirectory() as tmp:
                ap = Path(tmp) / "comp_allowlist.json"
                meta = write_pt_allowlist(ap, res["build_allowlist_doc_keys"])
                for k in env_keys:
                    os.environ.pop(k, None)
                os.environ["CS433_FINEMATH_COMPLEMENT_ALLOWLIST_PATH"] = str(ap)
                os.environ["CS433_FINEMATH_COMPLEMENT_ALLOWLIST_SHA256"] = meta["sha256"]
                self.assertTrue(
                    keep_finemath_complement_qwen_selected(
                        texts_by_id[admitted_id], {"text": texts_by_id[admitted_id]}
                    )
                )
                self.assertFalse(
                    keep_finemath_complement_qwen_selected(
                        texts_by_id[rejected_id], {"text": texts_by_id[rejected_id]}
                    )
                )
                os.environ["CS433_FINEMATH_COMPLEMENT_ALLOWLIST_SHA256"] = "0" * 64
                with self.assertRaises(ValueError):
                    keep_finemath_complement_qwen_selected(
                        texts_by_id[admitted_id], {"text": texts_by_id[admitted_id]}
                    )
                os.environ["CS433_FINEMATH_COMPLEMENT_FALLBACK"] = "1"
                self.assertTrue(
                    keep_finemath_complement_qwen_selected(
                        texts_by_id[rejected_id], {"text": texts_by_id[rejected_id]}
                    )
                )
        finally:
            for k, v in prev.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_dual_lane_emit_pt_config_all_four_modes_and_four_lane_budget_parity(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Strict bool & data_flops validation
            for bad in ("false", 1, 0, None):
                with self.assertRaises(ValueError):
                    emit_qwen_pt_data_config(
                        Path(tmp) / "bad.json", finemath_complement_qwen_passed=bad
                    )  # type: ignore[arg-type]
            with self.assertRaises(ValueError):
                emit_qwen_pt_data_config(
                    Path(tmp) / "bad_flops.json",
                    finemath_complement_qwen_passed=True,
                    finemath_complement_data_flops=0,
                )
            with self.assertRaises(ValueError):
                emit_qwen_pt_data_config(
                    Path(tmp) / "bad_bool_flops.json",
                    finemath_qwen_passed=False,
                    finemath_complement_qwen_passed=False,
                    finemath_complement_data_flops=False,  # type: ignore[arg-type]
                )
            # Symmetric strict non-bool int validation for finemath_checked_data_flops when
            # finemath_qwen_passed=False
            for bad_chk_flops in (False, True, 123, -1, 0.0, "0"):
                with self.assertRaises(ValueError):
                    emit_qwen_pt_data_config(
                        Path(tmp) / "bad_chk_flops.json",
                        finemath_qwen_passed=False,
                        finemath_checked_data_flops=bad_chk_flops,  # type: ignore[arg-type]
                        finemath_complement_qwen_passed=False,
                    )
            # Explicit integer 0 is allowed when fallback is active
            cfg_zero = emit_qwen_pt_data_config(
                Path(tmp) / "ok_zero_flops.json",
                finemath_qwen_passed=False,
                finemath_checked_data_flops=0,
                finemath_complement_qwen_passed=False,
                finemath_complement_data_flops=0,
            )
            self.assertEqual(cfg_zero["pretrain"]["final_finemath_checked"]["data_flops"], 0)
            self.assertEqual(cfg_zero["pretrain"]["final_finemath_complement"]["data_flops"], 0)

            combos = [
                (True, True, 123_000, 456_000),
                (True, False, 123_000, None),
                (False, True, None, 456_000),
                (False, False, None, None),
            ]
            for chk_ok, comp_ok, chk_fl, comp_fl in combos:
                out_p = Path(tmp) / f"pt_{int(chk_ok)}_{int(comp_ok)}.json"
                cfg = emit_qwen_pt_data_config(
                    out_p,
                    finemath_checked_data_flops=chk_fl,
                    finemath_qwen_passed=chk_ok,
                    finemath_complement_data_flops=comp_fl,
                    finemath_complement_qwen_passed=comp_ok,
                )
                # Live scripts/prepare_data.py validation.
                self.assertEqual(prepare_data_build_config(cfg, only={"__none__"}), {})
                self.assertEqual(set(cfg.keys()) - {"pretrain", "comment"}, set())
                for name, spec in cfg["pretrain"].items():
                    prepare_data_check_catalog("pretrain", name, spec)
                    if "filter" in spec:
                        self.assertTrue(callable(load_filter(spec["filter"])))

                chk_spec = cfg["pretrain"]["final_finemath_checked"]
                comp_spec = cfg["pretrain"]["final_finemath_complement"]
                if chk_ok:
                    self.assertEqual(
                        chk_spec["filter"],
                        "scripts.data_audit.reviewed_pretrain:keep_finemath_checked_qwen_selected",
                    )
                    self.assertEqual(chk_spec["data_flops"], 123_000)
                else:
                    self.assertEqual(
                        chk_spec["filter"],
                        "scripts.data_audit.reviewed_pretrain:keep_finemath_checked_clean",
                    )
                    self.assertEqual(chk_spec["data_flops"], 0)
                if comp_ok:
                    self.assertEqual(
                        comp_spec["filter"],
                        "scripts.data_audit.reviewed_pretrain:"
                        "keep_finemath_complement_qwen_selected",
                    )
                    self.assertEqual(comp_spec["data_flops"], 456_000)
                else:
                    self.assertEqual(
                        comp_spec["filter"],
                        "scripts.data_audit.reviewed_pretrain:keep_finemath_complement_clean",
                    )
                    self.assertEqual(comp_spec["data_flops"], 0)

        # Exact integer 4-lane FLOP parity across all 4 SFT thinking modes
        ab = price_sft_thinking_ab_preflight()
        fm_l3 = price_finemath_scoring(
            num_scored_docs=368_000, num_check_cases=174, avg_prompt_tokens=1120
        )
        fm_l4 = price_finemath_scoring(
            num_scored_docs=1_601_000, num_check_cases=194, avg_prompt_tokens=1080
        )
        for tg_think, py_think in ((True, True), (True, False), (False, True), (False, False)):
            tg = price_tinygsm_scoring(
                60_000,
                625,
                enable_thinking=tg_think,
                max_completion_tokens=2048 if tg_think else 96,
                expected_completion_tokens=550 if tg_think else 45,
                conservative_mean_completion_tokens=900 if tg_think else 60,
            )
            py = price_python_synth_scoring(
                32_000,
                355,
                enable_thinking=py_think,
                max_completion_tokens=1536 if py_think else 96,
                expected_completion_tokens=450 if py_think else 45,
                conservative_mean_completion_tokens=750 if py_think else 60,
            )
            b4 = price_four_lane_qwen_budget(tg, py, fm_l3, fm_l4, sft_ab_preflight_price=ab)
            ap = tg["active_params"]
            self.assertEqual(
                b4["combined_c_data_expected_flops"],
                2 * ap * (b4["combined_prompt_tokens"] + b4["combined_expected_completion_tokens"]),
            )
            self.assertEqual(
                b4["combined_c_data_conservative_flops"],
                2
                * ap
                * (b4["combined_prompt_tokens"] + b4["combined_conservative_completion_tokens"]),
            )

    def test_pt_qwen_filters_short_circuit_allowlist_before_clean_classifier(self):
        from unittest import mock

        from scripts.data_audit import reviewed_pretrain as rp

        admitted_doc = (
            "Theorem: For every prime p, p >= 2. Proof: By definition, primes exceed "
            "1. Therefore p >= 2."
        )
        rejected_doc = (
            "Unrelated non-allowlisted document that must never trigger expensive "
            "clean classification."
        )
        admitted_key = doc_key(admitted_doc)

        specs = [
            (
                rp.keep_finemath_checked_qwen_selected,
                "keep_finemath_checked_clean",
                "CS433_FINEMATH_CHECKED_ALLOWLIST",
                "CS433_FINEMATH_CHECKED_ALLOWLIST_SHA256",
                "CS433_FINEMATH_CHECKED_FALLBACK",
            ),
            (
                rp.keep_finemath_complement_qwen_selected,
                "keep_finemath_complement_clean",
                "CS433_FINEMATH_COMPLEMENT_ALLOWLIST_PATH",
                "CS433_FINEMATH_COMPLEMENT_ALLOWLIST_SHA256",
                "CS433_FINEMATH_COMPLEMENT_FALLBACK",
            ),
        ]
        for fn, clean_attr, path_var, sha_var, fb_var in specs:
            env_keys = (path_var, "CS433_FINEMATH_COMPLEMENT_ALLOWLIST", sha_var, fb_var)
            prev = {k: os.environ.get(k) for k in env_keys}
            try:
                with tempfile.TemporaryDirectory() as tmp:
                    ap = Path(tmp) / "allow.json"
                    meta = write_pt_allowlist(ap, [admitted_key])
                    for k in env_keys:
                        os.environ.pop(k, None)
                    os.environ[path_var] = str(ap)
                    os.environ[sha_var] = meta["sha256"]

                    with mock.patch.object(rp, clean_attr, return_value=True) as mocked_clean:
                        # Non-allowlisted doc MUST short-circuit without calling clean classifier
                        self.assertFalse(fn(rejected_doc, {"text": rejected_doc}))
                        self.assertEqual(mocked_clean.call_count, 0)
                        # Allowlisted doc MUST still verify deterministic clean predicate
                        self.assertTrue(fn(admitted_doc, {"text": admitted_doc}))
                        self.assertEqual(mocked_clean.call_count, 1)

                    with mock.patch.object(rp, clean_attr, return_value=False) as mocked_clean:
                        self.assertFalse(fn(admitted_doc, {"text": admitted_doc}))
                        self.assertEqual(mocked_clean.call_count, 1)

                    # Missing allowlist env vars must fail fast even on non-allowlisted docs
                    os.environ.pop(path_var, None)
                    with self.assertRaises(RuntimeError):
                        fn(rejected_doc, {"text": rejected_doc})

                    # Fallback mode delegates directly to clean classifier
                    os.environ[fb_var] = "1"
                    with mock.patch.object(rp, clean_attr, return_value=True) as mocked_clean:
                        self.assertTrue(fn(rejected_doc, {"text": rejected_doc}))
                        self.assertEqual(mocked_clean.call_count, 1)
            finally:
                for k, v in prev.items():
                    if v is None:
                        os.environ.pop(k, None)
                    else:
                        os.environ[k] = v


if __name__ == "__main__":
    unittest.main()
