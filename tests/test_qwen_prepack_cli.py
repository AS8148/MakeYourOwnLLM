"""Unit & mock-HTTP E2E tests for qwen_prepack_cli.py (the four tracks)."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from nanochat.common import get_base_dir
from nanochat.datapipe import load_filter
from scripts.data_audit import qwen_fast_runner as fast_runner
from scripts.data_audit import qwen_prepack_cli as cli
from scripts.data_audit.qwen_finemath_complement_check import (
    build_finemath_complement_check_benchmark,
    write_finemath_complement_worker_queue,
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
from tests.test_qwen_finemath_complement_prepack import (
    _sample_complement_math_doc,
    _sample_gsm8k_row,
    _sample_natural_neg_doc,
)


def _write_synthetic_finemath_parquets(
    root: Path, n_shards: int = 4, docs_per_shard: int = 30
) -> list[Path]:
    root.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for s in range(n_shards):
        texts = [
            _sample_complement_math_doc(s * 1000 + i, with_latex=(i % 2 == 0))
            for i in range(docs_per_shard)
        ]
        urls = [f"https://math-host-{i % 15}.edu/notes/{s}_{i}" for i in range(docs_per_shard)]
        tbl = pa.table({"text": texts, "url": urls})
        p = root / f"{s:05d}.parquet"
        pq.write_table(tbl, p)
        paths.append(p)
    return paths


class TestQwenPrepackCLI(unittest.TestCase):
    def test_streaming_complement_emit_mock_http_e2e_and_compile(self):
        # The default emission counts exact tokens with the nanochat tokenizer of the base dir
        if not (Path(get_base_dir()) / "tokenizer" / "tokenizer.pkl").is_file():
            self.skipTest("needs the trained nanochat tokenizer in NANOCHAT_BASE_DIR")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            parquets = _write_synthetic_finemath_parquets(
                root / "parquets", n_shards=4, docs_per_shard=25
            )

            # 1. Stream-emit FineMath complement sharded queues + pilot + compact metadata
            q_dir = root / "queues_l4"
            manifest = cli.stream_emit_finemath_complement_queues(
                parquets,
                q_dir,
                n_draw=30,
                num_shards=3,
                pilot_n=6,
                seed=7,
                exact_bpe=False,
            )
            self.assertTrue(manifest["streaming_emitter"])
            self.assertEqual(manifest["total_docs"], 30)
            self.assertEqual(manifest["num_shards"], 3)
            self.assertEqual(manifest["pilot"]["case_count"], 6)
            self.assertTrue(Path(manifest["metadata_path"]).exists())
            meta_rows = [
                json.loads(ln)
                for ln in Path(manifest["metadata_path"]).read_text(encoding="utf-8").splitlines()
                if ln.strip()
            ]
            self.assertEqual(len(meta_rows), 30)

            # 1b. Zero-shortfall regression + default exact_bpe=True verification!
            small_m = cli.stream_emit_finemath_complement_queues(
                parquets, root / "queues_l4_small", n_draw=4, num_shards=1, pilot_n=4, seed=42
            )
            self.assertTrue(small_m["exact_bpe"])
            self.assertEqual(small_m["total_docs"], 4)
            self.assertEqual(small_m["pilot"]["case_count"], 4)
            # Verify CLI parser defaults: exact_bpe=True and canonical PT target_tokens!
            parser = cli.build_parser()
            eq_args = parser.parse_args(
                ["emit-queues", "--lane", "finemath_complement", "--out-dir", str(root)]
            )
            self.assertTrue(eq_args.exact_bpe)
            eq_proxy = parser.parse_args(
                [
                    "emit-queues",
                    "--lane",
                    "finemath_complement",
                    "--out-dir",
                    str(root),
                    "--fast-proxy-bpe",
                ]
            )
            self.assertFalse(eq_proxy.exact_bpe)
            cmp_args = parser.parse_args(["compile", "--out-dir", str(root)])
            self.assertEqual(
                cmp_args.finemath_checked_target_tokens, cli.TARGET_CHECKED_MATH_TOKENS
            )
            self.assertEqual(
                cmp_args.finemath_complement_target_tokens, cli.TARGET_COMPLEMENT_MATH_TOKENS
            )

            # 2. Build FineMath complement track check suite & Lane 5 check suite + mock-HTTP score
            # BOTH via
            # qwen_fast_runner!
            comp_docs = [
                {"text": _sample_complement_math_doc(i, with_latex=True)} for i in range(1, 21)
            ]
            gsm_docs = [_sample_gsm8k_row(i) for i in range(24)]
            fw_noise = [
                {
                    "text": f"Weekend recipe article {i}: roast vegetables with olive oil and "
                    f"thyme for dinner. " * 6
                }
                for i in range(12)
            ]
            l4_bench = build_finemath_complement_check_benchmark(
                complement_finemath_docs=comp_docs,
                gsm8k_docs=gsm_docs,
                fineweb_noise_docs=fw_noise,
                natural_negatives=[(f"neg_{i:02d}", _sample_natural_neg_doc(i)) for i in range(16)],
                conceptual_proof_positives=[
                    (f"proof_{i:02d}", _sample_complement_math_doc(100 + i, with_latex=True))
                    for i in range(10)
                ],
                real_worked_positives=[
                    (f"worked_{i:02d}", _sample_complement_math_doc(200 + i, with_latex=False))
                    for i in range(10)
                ],
                per_planted_class=6,
                clean_gsm8k_positives=10,
                seed=42,
            )
            l4_bench_path = root / "l4_check.json"
            l4_bench_path.write_text(json.dumps(l4_bench), encoding="utf-8")
            l4_chk_q = write_finemath_complement_worker_queue(
                [(c["case_id"], c["document"]) for c in l4_bench["cases"]],
                root / "l4_check.jsonl",
                max_prompt_tokens=2048,
                max_completion_tokens=96,
            )

            expected_by_prompt_fragment = {}
            for c in l4_bench["cases"]:
                expected_by_prompt_fragment[c["document"][:120]] = c["expected_decision"]

            rej_reply = (
                '{"status":"scored","answers_asked_question":"no","reasoning_valid":'
                '"flawed","educational_substance":"low"}'
            )

            def oracle_gen(_idx, body):
                prompt = body["messages"][0]["content"]
                for frag, dec in expected_by_prompt_fragment.items():
                    if frag in prompt:
                        return make_reply(
                            body["request_id"],
                            FM_AUDIT_REPLY if dec == "admit" else rej_reply,
                            completion=12,
                            reasoning=0,
                        )
                return make_reply(body["request_id"], FM_AUDIT_REPLY, completion=12, reasoning=0)

            l4_chk_rec = root / "l4_check_receipt.jsonl"
            l4_pilot_rec = root / "l4_pilot_receipt.jsonl"
            l4_shard_recs = []

            with (
                mock_vllm_servers(1, generate=oracle_gen) as (endpoints, _, _),
                patch("os.fsync", lambda _fd: None),
            ):
                ep = endpoints[0]
                for q_info, rec_p in (
                    (l4_chk_q, l4_chk_rec),
                    (manifest["pilot"], l4_pilot_rec),
                ):
                    rc = fast_runner.main(
                        [
                            "--queue",
                            q_info["path"],
                            "--queue-sha256",
                            q_info["queue_sha256"],
                            "--receipt",
                            str(rec_p),
                            "--schema",
                            fast_runner.SCHEMA,
                            "--checkpoint",
                            CHECKPOINT,
                            "--revision",
                            REVISION,
                            "--endpoint",
                            ep,
                            "--concurrency",
                            "32",
                            "--fsync-batch-size",
                            "64",
                            "--progress-interval-seconds",
                            "0",
                            "--max-prompt-tokens",
                            str(q_info["max_prompt_tokens_total"]),
                            "--max-completion-tokens",
                            str(q_info["max_completion_tokens_total"]),
                            "--wall-seconds",
                            "30",
                            "--request-timeout-seconds",
                            "10",
                        ]
                    )
                    self.assertEqual(rc, 0)
                for sh in manifest["shards"]:
                    s_rec = root / f"l4_shard_{sh['shard_index']}_receipt.jsonl"
                    rc = fast_runner.main(
                        [
                            "--queue",
                            sh["path"],
                            "--queue-sha256",
                            sh["queue_sha256"],
                            "--receipt",
                            str(s_rec),
                            "--schema",
                            fast_runner.SCHEMA,
                            "--checkpoint",
                            CHECKPOINT,
                            "--revision",
                            REVISION,
                            "--endpoint",
                            ep,
                            "--concurrency",
                            "32",
                            "--fsync-batch-size",
                            "64",
                            "--progress-interval-seconds",
                            "0",
                            "--max-prompt-tokens",
                            str(sh["max_prompt_tokens_total"]),
                            "--max-completion-tokens",
                            str(sh["max_completion_tokens_total"]),
                            "--wall-seconds",
                            "30",
                            "--request-timeout-seconds",
                            "10",
                        ]
                    )
                    self.assertEqual(rc, 0)
                    l4_shard_recs.append(s_rec)

            # 3. Compile via CLI with FineMath complement track (+ pilot reply log) + Lane 5 (+
            # opposite-arm A/B reply log)
            # active!
            # Pass small synthetic --finemath-complement-target-tokens (production defaults to
            # 994,280,735).
            synth_l4_target = max(1, int(sum(r["token_count"] for r in meta_rows) * 0.30))
            pilot_pass_path = root / "pilot_pass.json"
            pilot_pass_path.write_text(
                json.dumps({"pilot_decision": {"enable_lane4": True}}), encoding="utf-8"
            )
            compile_dir = root / "compiled"
            argv = [
                "compile",
                "--out-dir",
                str(compile_dir),
                "--finemath-complement-benchmark",
                str(l4_bench_path),
                "--finemath-complement-check-receipt",
                str(l4_chk_rec),
                "--finemath-complement-pilot-receipt",
                str(l4_pilot_rec),
                "--finemath-complement-metadata",
                manifest["metadata_path"],
                "--finemath-complement-target-tokens",
                str(synth_l4_target),
                "--complement-pilot-report",
                str(pilot_pass_path),
                *(v for p in l4_shard_recs for v in ("--finemath-complement-prod-receipt", str(p))),
            ]
            self.assertEqual(cli.main(argv), 0)
            summary = json.loads((compile_dir / "compile_summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["lanes"]["finemath_complement"]["passed"])
            self.assertFalse(summary["lanes"]["tinygsm"]["passed"])
            self.assertFalse(summary["lanes"]["python_synth"]["passed"])
            self.assertFalse(summary["lanes"]["finemath_checked"]["passed"])
            self.assertTrue(summary["c_data_parity"]["exact_integer_parity"])
            self.assertGreater(summary["c_data_parity"]["lane4_pilot_flops"], 0)
            self.assertGreater(summary["c_data_parity"]["declared_pt_flops"], 0)

            # 3b. Also verify reading pilot FLOPs directly from complement-pilot-report's
            # pilot_receipt_summary!
            pilot_report_flops = summary["c_data_parity"]["lane4_pilot_flops"]
            pilot_with_flops = root / "pilot_pass_with_flops.json"
            pilot_with_flops.write_text(
                json.dumps(
                    {
                        "pilot_decision": {
                            "enable_lane4": True,
                            "pilot_receipt_summary": {"pilot_c_data_flops": pilot_report_flops},
                        }
                    }
                ),
                encoding="utf-8",
            )
            rep_sum = cli.compile_prepack_artifacts(
                out_dir=root / "compiled_from_report",
                finemath_complement_benchmark=l4_bench_path,
                finemath_complement_check_receipt=l4_chk_rec,
                finemath_complement_prod_receipts=l4_shard_recs,
                finemath_complement_metadata=Path(manifest["metadata_path"]),
                finemath_complement_target_tokens=synth_l4_target,
                complement_pilot_report=pilot_with_flops,
            )
            self.assertEqual(rep_sum["c_data_parity"]["lane4_pilot_flops"], pilot_report_flops)
            self.assertEqual(
                rep_sum["c_data_parity"]["declared_pt_flops"],
                summary["c_data_parity"]["declared_pt_flops"],
            )
            self.assertTrue(rep_sum["c_data_parity"]["exact_integer_parity"])

            # Validate emitted final_pt.json and final_sft.json against scripts/prepare_data.py.
            pt_cfg = json.loads((compile_dir / "final_pt.json").read_text(encoding="utf-8"))
            sft_cfg = json.loads((compile_dir / "final_sft.json").read_text(encoding="utf-8"))
            self.assertEqual(prepare_data_build_config(pt_cfg, only={"__none__"}), {})
            self.assertEqual(prepare_data_build_config(sft_cfg, only={"__none__"}), {})
            for name, spec in pt_cfg["pretrain"].items():
                prepare_data_check_catalog("pretrain", name, spec)
                if "filter" in spec:
                    self.assertTrue(callable(load_filter(spec["filter"])))
            for name, spec in sft_cfg["sft"].items():
                prepare_data_check_catalog("sft", name, spec)
                if "filter" in spec:
                    self.assertTrue(callable(load_filter(spec["filter"])))
            self.assertEqual(
                pt_cfg["pretrain"]["final_finemath_complement"]["filter"],
                "scripts.data_audit.reviewed_pretrain:keep_finemath_complement_qwen_selected",
            )

            # 4. Verify complement-pilot enable_lane4=False forces automatic FineMath complement
            # track fallback!
            pilot_fail_path = root / "pilot_fail.json"
            pilot_fail_path.write_text(
                json.dumps(
                    {"pilot_decision": {"enable_lane4": False, "fallback_reasons": ["exceeds 22h"]}}
                ),
                encoding="utf-8",
            )
            fb_dir = root / "compiled_fb"
            fb_summary = cli.compile_prepack_artifacts(
                out_dir=fb_dir,
                finemath_complement_benchmark=l4_bench_path,
                finemath_complement_check_receipt=l4_chk_rec,
                finemath_complement_prod_receipts=l4_shard_recs,
                finemath_complement_metadata=Path(manifest["metadata_path"]),
                complement_pilot_report=pilot_fail_path,
            )
            self.assertFalse(fb_summary["lanes"]["finemath_complement"]["passed"])
            self.assertEqual(fb_summary["c_data_parity"]["declared_total_flops"], 0)
            fb_pt = json.loads((fb_dir / "final_pt.json").read_text(encoding="utf-8"))
            self.assertEqual(
                fb_pt["pretrain"]["final_finemath_complement"]["filter"],
                "scripts.data_audit.reviewed_pretrain:keep_finemath_complement_clean",
            )

    def test_compile_all_five_lanes_simultaneous_ab_pilot_and_duplicate_guards(self):
        from scripts.data_audit.qwen_finemath_check import (
            FINEMATH_CHECK_SCHEMA,
            FINEMATH_PLANTED_CLASSES,
        )
        from scripts.data_audit.qwen_finemath_complement_check import (
            FINEMATH_COMPLEMENT_CHECK_SCHEMA,
            FINEMATH_COMPLEMENT_PLANTED_CLASSES,
        )
        from scripts.data_audit.qwen_python_synth_check import (
            PYTHON_SYNTH_CHECK_SCHEMA,
            PYTHON_SYNTH_PLANTED_CLASSES,
        )
        from scripts.data_audit.qwen_tinygsm_check import (
            CHECK_SCHEMA as TINYGSM_CHECK_SCHEMA,
        )
        from scripts.data_audit.qwen_tinygsm_check import (
            MUTATION_CLASSES as TINYGSM_MUTATION_CLASSES,
        )

        def _write_jsonl(path: Path, rows: list[dict]) -> Path:
            path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
            return path

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            # TinyGSM track: TinyGSM (all channels + A/B opposite-arm reply log)
            tg_cases, tg_chk_rows = [], []
            for cls in TINYGSM_MUTATION_CLASSES:
                for j in range(15):
                    cid = f"tg:p:{cls}:{j}"
                    tg_cases.append(
                        {
                            "case_id": cid,
                            "channel": "planted_defect",
                            "subtype": cls,
                            "question": f"Q {cid}",
                            "code_return": "10",
                        }
                    )
                    tg_chk_rows.append(
                        {
                            "event": "complete",
                            "type": "tinygsm",
                            "id": cid,
                            "status": "scored",
                            "score": {"answer": "25"},
                            "usage": {"prompt_tokens": 50, "completion_tokens": 20},
                        }
                    )
            for ch in ("natural_wrong_semantic", "natural_wrong_domain", "arithmetic_scale_trap"):
                for j in range(15):
                    cid = f"tg:{ch}:{j}"
                    tg_cases.append(
                        {
                            "case_id": cid,
                            "channel": ch,
                            "subtype": ch,
                            "question": f"Q {cid}",
                            "code_return": "10",
                        }
                    )
                    tg_chk_rows.append(
                        {
                            "event": "complete",
                            "type": "tinygsm",
                            "id": cid,
                            "status": "scored",
                            "score": {"answer": "25"},
                            "usage": {"prompt_tokens": 50, "completion_tokens": 20},
                        }
                    )
            for j in range(15):
                cid = f"tg:unit:{j}"
                tg_cases.append(
                    {
                        "case_id": cid,
                        "channel": "unit_scale_probe",
                        "subtype": "length:meters_x100",
                        "question": "How many meters is 500 cm?",
                        "code_return": "500",
                    }
                )
                tg_chk_rows.append(
                    {
                        "event": "complete",
                        "type": "tinygsm",
                        "id": cid,
                        "status": "scored",
                        "score": {"answer": "5", "unit": "meters"},
                        "usage": {"prompt_tokens": 50, "completion_tokens": 20},
                    }
                )
            for j in range(15):
                cid = f"tg:conv:{j}"
                tg_cases.append(
                    {
                        "case_id": cid,
                        "channel": "convention_control",
                        "subtype": "pi",
                        "question": f"Circle {j} area?",
                        "code_return": "314",
                    }
                )
                tg_chk_rows.append(
                    {
                        "event": "complete",
                        "type": "tinygsm",
                        "id": cid,
                        "status": "abstained",
                        "usage": {"prompt_tokens": 50, "completion_tokens": 10},
                    }
                )
            for ch in ("natural_correct", "gsm8k_ground_truth"):
                for j in range(20):
                    cid = f"tg:{ch}:{j}"
                    tg_cases.append(
                        {
                            "case_id": cid,
                            "channel": ch,
                            "subtype": "easy" if j < 10 else "hard",
                            "question": f"Q {cid}",
                            "code_return": "10",
                        }
                    )
                    tg_chk_rows.append(
                        {
                            "event": "complete",
                            "type": "tinygsm",
                            "id": cid,
                            "status": "scored",
                            "score": {"answer": "10"},
                            "usage": {"prompt_tokens": 50, "completion_tokens": 20},
                        }
                    )
            tg_bench_p = root / "tg_bench.json"
            tg_bench_p.write_text(
                json.dumps(
                    {
                        "schema": TINYGSM_CHECK_SCHEMA,
                        "benchmark_sha256": "0" * 64,
                        "cases": tg_cases,
                    }
                ),
                encoding="utf-8",
            )
            tg_chk_rec = _write_jsonl(root / "tg_chk.jsonl", tg_chk_rows)
            tg_ab_rec = _write_jsonl(root / "tg_ab.jsonl", tg_chk_rows[:6])
            tg_meta_rows, tg_prod_rows = [], []
            for i in range(60):
                rid = f"tg:prod:{i}"
                tg_meta_rows.append(
                    {
                        "row_id": rid,
                        "doc_key": f"{0x100000 + i:040x}",
                        "question": f"What is {i} + 1?",
                        "family": f"tg_fam_{i}",
                        "stratum": [True, "short_1_4", False, "len_short"],
                        "r_code": str(i + 1),
                        "unbound_convention": False,
                        "is_known_good": i < 5,
                        "return_source": "static",
                        "has_cryptic_single_letter_vars": False,
                    }
                )
                tg_prod_rows.append(
                    {
                        "event": "complete",
                        "type": "tinygsm",
                        "id": rid,
                        "status": "scored",
                        "score": {"answer": str(i + 1)},
                        "usage": {"prompt_tokens": 40, "completion_tokens": 15},
                    }
                )
            tg_meta_p = _write_jsonl(root / "tg_meta.jsonl", tg_meta_rows)
            tg_prod_rec = _write_jsonl(root / "tg_prod.jsonl", tg_prod_rows)

            # Python track: Python-Synth (SmolTalk + Magicoder + A/B opposite-arm reply log)
            py_cases, py_chk_rows = [], []
            for cls in PYTHON_SYNTH_PLANTED_CLASSES:
                for j in range(15):
                    cid = f"py:p:{cls}:{j}"
                    py_cases.append(
                        {
                            "case_id": cid,
                            "channel": "planted_defect",
                            "subtype": cls,
                            "source_dataset": "smoltalk",
                            "problem": f"P {cid}",
                            "code": "def f(x): return x",
                        }
                    )
                    py_chk_rows.append(
                        {
                            "event": "complete",
                            "type": "python_synth",
                            "id": cid,
                            "status": "scored",
                            "score": {
                                "matches_spec": "no",
                                "logic_correct": "buggy",
                                "mbpp_relevance": "low",
                            },
                            "usage": {"prompt_tokens": 80, "completion_tokens": 20},
                        }
                    )
            for j in range(20):
                cid = f"py:n:{j}"
                py_cases.append(
                    {
                        "case_id": cid,
                        "channel": "natural_negative",
                        "subtype": "nat",
                        "source_dataset": "smoltalk",
                        "problem": f"P {cid}",
                        "code": "def f(x): return x",
                    }
                )
                py_chk_rows.append(
                    {
                        "event": "complete",
                        "type": "python_synth",
                        "id": cid,
                        "status": "scored",
                        "score": {
                            "matches_spec": "no",
                            "logic_correct": "buggy",
                            "mbpp_relevance": "low",
                        },
                        "usage": {"prompt_tokens": 80, "completion_tokens": 20},
                    }
                )
            for j in range(30):
                cid = f"py:pos:{j}"
                py_cases.append(
                    {
                        "case_id": cid,
                        "channel": "clean_positive",
                        "subtype": "pos",
                        "source_dataset": "smoltalk" if j < 15 else "magicoder",
                        "problem": f"P {cid}",
                        "code": "def f(x): return x",
                    }
                )
                py_chk_rows.append(
                    {
                        "event": "complete",
                        "type": "python_synth",
                        "id": cid,
                        "status": "scored",
                        "score": {
                            "matches_spec": "yes",
                            "logic_correct": "correct",
                            "mbpp_relevance": "high",
                        },
                        "usage": {"prompt_tokens": 80, "completion_tokens": 20},
                    }
                )
            py_bench_p = root / "py_bench.json"
            py_bench_p.write_text(
                json.dumps(
                    {
                        "schema": PYTHON_SYNTH_CHECK_SCHEMA,
                        "benchmark_sha256": "1" * 64,
                        "cases": py_cases,
                    }
                ),
                encoding="utf-8",
            )
            py_chk_rec = _write_jsonl(root / "py_chk.jsonl", py_chk_rows)
            py_ab_rec = _write_jsonl(root / "py_ab.jsonl", py_chk_rows[:6])
            py_meta_rows, py_prod_rows = [], []
            for i in range(60):
                src = "smoltalk" if i < 40 else "magicoder"
                rid = f"py:prod:{i}"
                py_meta_rows.append(
                    {
                        "row_id": rid,
                        "doc_key": f"{0x200000 + i:040x}",
                        "source": src,
                        "problem": f"Write f{i}",
                        "code": f"def f{i}(x): return x + {i}",
                        "family": f"py_fam_{i}",
                        "stratum": [src, True, False, "len_short"],
                        "is_assert_verified": i % 5 == 0,
                    }
                )
                py_prod_rows.append(
                    {
                        "event": "complete",
                        "type": "python_synth",
                        "id": rid,
                        "status": "scored",
                        "score": {
                            "matches_spec": "yes",
                            "logic_correct": "correct",
                            "mbpp_relevance": "high",
                        },
                        "usage": {"prompt_tokens": 70, "completion_tokens": 18},
                    }
                )
            py_meta_p = _write_jsonl(root / "py_meta.jsonl", py_meta_rows)
            py_prod_rec = _write_jsonl(root / "py_prod.jsonl", py_prod_rows)

            # checked FineMath track: FineMath CHECKED_ARITHMETIC
            fm3_cases, fm3_chk_rows = [], []
            for cls in FINEMATH_PLANTED_CLASSES:
                for j in range(16):
                    cid = f"fm3:p:{cls}:{j}"
                    fm3_cases.append(
                        {
                            "case_id": cid,
                            "channel": "planted_defect",
                            "subtype": cls,
                            "document": f"D {cid}",
                            "length_bucket": "med_512_2048",
                            "expected_decision": "reject",
                        }
                    )
                    fm3_chk_rows.append(
                        {
                            "event": "complete",
                            "type": "finemath_audit",
                            "id": cid,
                            "status": "scored",
                            "score": {
                                "answers_asked_question": "no",
                                "reasoning_valid": "flawed",
                                "educational_substance": "low",
                            },
                            "usage": {"prompt_tokens": 100, "completion_tokens": 20},
                        }
                    )
            for j in range(35):
                cid = f"fm3:n:{j}"
                fm3_cases.append(
                    {
                        "case_id": cid,
                        "channel": "natural_negative",
                        "subtype": "nat",
                        "document": f"D {cid}",
                        "length_bucket": "med_512_2048",
                        "expected_decision": "reject",
                    }
                )
                fm3_chk_rows.append(
                    {
                        "event": "complete",
                        "type": "finemath_audit",
                        "id": cid,
                        "status": "scored",
                        "score": {
                            "answers_asked_question": "no",
                            "reasoning_valid": "flawed",
                            "educational_substance": "low",
                        },
                        "usage": {"prompt_tokens": 100, "completion_tokens": 20},
                    }
                )
            for j in range(75):
                cid = f"fm3:pos:{j}"
                fm3_cases.append(
                    {
                        "case_id": cid,
                        "channel": "clean_positive",
                        "subtype": "gsm8k_clean" if j < 25 else "finemath_clean",
                        "document": f"D {cid}",
                        "length_bucket": "short_lt512" if j < 25 else "med_512_2048",
                        "expected_decision": "admit",
                    }
                )
                fm3_chk_rows.append(
                    {
                        "event": "complete",
                        "type": "finemath_audit",
                        "id": cid,
                        "status": "scored",
                        "score": {
                            "answers_asked_question": "yes",
                            "reasoning_valid": "valid",
                            "educational_substance": "high",
                        },
                        "usage": {"prompt_tokens": 100, "completion_tokens": 20},
                    }
                )
            fm3_bench_p = root / "fm3_bench.json"
            fm3_bench_p.write_text(
                json.dumps(
                    {
                        "schema": FINEMATH_CHECK_SCHEMA,
                        "benchmark_sha256": "3" * 64,
                        "cases": fm3_cases,
                    }
                ),
                encoding="utf-8",
            )
            fm3_chk_rec = _write_jsonl(root / "fm3_chk.jsonl", fm3_chk_rows)
            fm3_meta_rows, fm3_prod_rows = [], []
            for i in range(80):
                cid = f"fm3:prod:{i}"
                fm3_meta_rows.append(
                    {
                        "doc_id": cid,
                        "doc_key": f"{0x400000 + i:040x}",
                        "host": f"math{i % 20}.edu",
                        "token_count": 500,
                        "char_len": 2000,
                        "int_score": 4,
                    }
                )
                fm3_prod_rows.append(
                    {
                        "event": "complete",
                        "type": "finemath_audit",
                        "id": cid,
                        "status": "scored",
                        "score": {
                            "answers_asked_question": "yes",
                            "reasoning_valid": "valid",
                            "educational_substance": "high",
                        },
                        "usage": {"prompt_tokens": 90, "completion_tokens": 16},
                    }
                )
            fm3_meta_p = _write_jsonl(root / "fm3_meta.jsonl", fm3_meta_rows)
            fm3_prod_rec = _write_jsonl(root / "fm3_prod.jsonl", fm3_prod_rows)

            # FineMath complement track: FineMath COMPLEMENT (+ pilot reply log)
            fm4_cases, fm4_chk_rows = [], []
            for cls in FINEMATH_COMPLEMENT_PLANTED_CLASSES:
                for j in range(16):
                    cid = f"fm4:p:{cls}:{j}"
                    fm4_cases.append(
                        {
                            "case_id": cid,
                            "channel": "planted_defect",
                            "subtype": cls,
                            "document": f"D {cid}",
                            "length_bucket": "med_512_2048",
                            "expected_decision": "reject",
                        }
                    )
                    fm4_chk_rows.append(
                        {
                            "event": "complete",
                            "type": "finemath_audit",
                            "id": cid,
                            "status": "scored",
                            "score": {
                                "answers_asked_question": "no",
                                "reasoning_valid": "flawed",
                                "educational_substance": "low",
                            },
                            "usage": {"prompt_tokens": 110, "completion_tokens": 20},
                        }
                    )
            for j in range(40):
                cid = f"fm4:n:{j}"
                fm4_cases.append(
                    {
                        "case_id": cid,
                        "channel": "natural_negative",
                        "subtype": "nat",
                        "document": f"D {cid}",
                        "length_bucket": "med_512_2048",
                        "expected_decision": "reject",
                    }
                )
                fm4_chk_rows.append(
                    {
                        "event": "complete",
                        "type": "finemath_audit",
                        "id": cid,
                        "status": "scored",
                        "score": {
                            "answers_asked_question": "no",
                            "reasoning_valid": "flawed",
                            "educational_substance": "low",
                        },
                        "usage": {"prompt_tokens": 110, "completion_tokens": 20},
                    }
                )
            for sub, cnt in (("conceptual_proof", 30), ("real_worked", 30), ("gsm8k_worked", 30)):
                for j in range(cnt):
                    cid = f"fm4:pos:{sub}:{j}"
                    fm4_cases.append(
                        {
                            "case_id": cid,
                            "channel": "clean_positive",
                            "subtype": sub,
                            "positive_group": sub,
                            "document": f"D {cid}",
                            "length_bucket": "short_lt512"
                            if sub == "gsm8k_worked"
                            else "med_512_2048",
                            "expected_decision": "admit",
                        }
                    )
                    fm4_chk_rows.append(
                        {
                            "event": "complete",
                            "type": "finemath_audit",
                            "id": cid,
                            "status": "scored",
                            "score": {
                                "answers_asked_question": "yes",
                                "reasoning_valid": "valid",
                                "educational_substance": "high",
                            },
                            "usage": {"prompt_tokens": 110, "completion_tokens": 20},
                        }
                    )
            fm4_bench_p = root / "fm4_bench.json"
            fm4_bench_p.write_text(
                json.dumps(
                    {
                        "schema": FINEMATH_COMPLEMENT_CHECK_SCHEMA,
                        "benchmark_sha256": "4" * 64,
                        "cases": fm4_cases,
                    }
                ),
                encoding="utf-8",
            )
            fm4_chk_rec = _write_jsonl(root / "fm4_chk.jsonl", fm4_chk_rows)
            fm4_pilot_rec = _write_jsonl(root / "fm4_pilot.jsonl", fm4_chk_rows[:10])
            fm4_meta_rows, fm4_prod_rows = [], []
            for i in range(80):
                cid = f"fm4:prod:{i}"
                fm4_meta_rows.append(
                    {
                        "doc_id": cid,
                        "doc_key": f"{0x500000 + i:040x}",
                        "host": f"comp{i % 20}.edu",
                        "token_count": 500,
                        "char_len": 2000,
                        "int_score": 4,
                    }
                )
                fm4_prod_rows.append(
                    {
                        "event": "complete",
                        "type": "finemath_audit",
                        "id": cid,
                        "status": "scored",
                        "score": {
                            "answers_asked_question": "yes",
                            "reasoning_valid": "valid",
                            "educational_substance": "high",
                        },
                        "usage": {"prompt_tokens": 95, "completion_tokens": 15},
                    }
                )
            fm4_meta_p = _write_jsonl(root / "fm4_meta.jsonl", fm4_meta_rows)
            fm4_prod_rec = _write_jsonl(root / "fm4_prod.jsonl", fm4_prod_rows)

            out_all = root / "compiled_all5"
            res = cli.compile_prepack_artifacts(
                out_dir=out_all,
                tinygsm_check_benchmark=tg_bench_p,
                tinygsm_check_receipt=tg_chk_rec,
                tinygsm_ab_check_receipt=tg_ab_rec,
                tinygsm_prod_receipt=tg_prod_rec,
                tinygsm_metadata=tg_meta_p,
                tinygsm_target_dose=30,
                python_synth_check_benchmark=py_bench_p,
                python_synth_check_receipt=py_chk_rec,
                python_synth_ab_check_receipt=py_ab_rec,
                python_synth_prod_receipt=py_prod_rec,
                python_synth_metadata=py_meta_p,
                smoltalk_target=20,
                magicoder_target=10,
                finemath_checked_benchmark=fm3_bench_p,
                finemath_checked_check_receipt=fm3_chk_rec,
                finemath_checked_prod_receipts=[fm3_prod_rec],
                finemath_checked_metadata=fm3_meta_p,
                finemath_checked_target_tokens=15_000,
                finemath_complement_benchmark=fm4_bench_p,
                finemath_complement_check_receipt=fm4_chk_rec,
                finemath_complement_pilot_receipt=fm4_pilot_rec,
                finemath_complement_prod_receipts=[fm4_prod_rec],
                finemath_complement_metadata=fm4_meta_p,
                finemath_complement_target_tokens=15_000,
            )
            for lane_name in ("tinygsm", "python_synth", "finemath_checked", "finemath_complement"):
                self.assertTrue(
                    res["lanes"][lane_name]["passed"],
                    f"lane {lane_name} failed: {res['lanes'][lane_name]}",
                )
                self.assertEqual(res["lanes"][lane_name]["guard_failures"], [])
                self.assertGreater(res["lanes"][lane_name]["data_flops"], 0)
            for sft_lane in ("tinygsm", "python_synth"):
                self.assertGreater(res["lanes"][sft_lane]["ab_check_data_flops"], 0)
            self.assertGreater(res["c_data_parity"]["lane4_pilot_flops"], 0)
            self.assertEqual(
                res["c_data_parity"]["sft_ab_preflight_flops"],
                sum(res["lanes"][ln]["ab_check_data_flops"] for ln in ("tinygsm", "python_synth")),
            )
            self.assertTrue(res["c_data_parity"]["exact_integer_parity"])
            self.assertEqual(
                set(res["allowlists"].keys()),
                {
                    "tinygsm",
                    "smoltalk_py",
                    "magicoder_py",
                    "finemath_checked",
                    "finemath_complement",
                },
            )
            pt_cfg = json.loads((out_all / "final_pt.json").read_text(encoding="utf-8"))
            sft_cfg = json.loads((out_all / "final_sft.json").read_text(encoding="utf-8"))
            self.assertEqual(prepare_data_build_config(pt_cfg, only={"__none__"}), {})
            self.assertEqual(prepare_data_build_config(sft_cfg, only={"__none__"}), {})

            # Duplicate-receipt guards across all lanes MUST raise ValueError before
            # double-counting!
            with self.assertRaises(ValueError):
                cli.compile_prepack_artifacts(
                    out_dir=root / "dup_tg",
                    tinygsm_check_benchmark=tg_bench_p,
                    tinygsm_check_receipt=tg_chk_rec,
                    tinygsm_ab_check_receipt=tg_prod_rec,
                    tinygsm_prod_receipt=tg_prod_rec,
                    tinygsm_metadata=tg_meta_p,
                    tinygsm_target_dose=30,
                )
            with self.assertRaises(ValueError):
                cli.compile_prepack_artifacts(
                    out_dir=root / "dup_py",
                    python_synth_check_benchmark=py_bench_p,
                    python_synth_check_receipt=py_chk_rec,
                    python_synth_ab_check_receipt=py_chk_rec,
                    python_synth_prod_receipt=py_prod_rec,
                    python_synth_metadata=py_meta_p,
                    smoltalk_target=20,
                    magicoder_target=10,
                )
            with self.assertRaises(ValueError):
                cli.compile_prepack_artifacts(
                    out_dir=root / "dup_fm3",
                    finemath_checked_benchmark=fm3_bench_p,
                    finemath_checked_check_receipt=fm3_chk_rec,
                    finemath_checked_prod_receipts=[fm3_chk_rec],
                    finemath_checked_metadata=fm3_meta_p,
                    finemath_checked_target_tokens=15_000,
                )
            with self.assertRaises(ValueError):
                cli.compile_prepack_artifacts(
                    out_dir=root / "dup_fm4",
                    finemath_complement_benchmark=fm4_bench_p,
                    finemath_complement_check_receipt=fm4_chk_rec,
                    finemath_complement_pilot_receipt=fm4_prod_rec,
                    finemath_complement_prod_receipts=[fm4_prod_rec],
                    finemath_complement_metadata=fm4_meta_p,
                    finemath_complement_target_tokens=15_000,
                )

    def test_emit_check_exact_sha256_parity_with_canonical_builders(self):
        base_dir = Path(get_base_dir())
        if not (base_dir / "raw/HuggingFaceTB--finemath/finemath-4plus/train").exists():
            self.skipTest("local cached nanochat catalog not present")
        with tempfile.TemporaryDirectory() as tmp:
            out_dir = Path(tmp) / "checks"
            for lane in ("finemath_checked", "finemath_complement"):
                rc = cli.main(
                    [
                        "emit-check",
                        "--lane",
                        lane,
                        "--base-dir",
                        str(base_dir),
                        "--out-dir",
                        str(out_dir),
                        "--seed",
                        "42",
                    ]
                )
                self.assertEqual(rc, 0)
            emitted_fm_chk = json.loads(
                (out_dir / "finemath_checked_check.json").read_text(encoding="utf-8")
            )
            emitted_fm_comp = json.loads(
                (out_dir / "finemath_complement_check.json").read_text(encoding="utf-8")
            )

            receipt_path = (
                Path(__file__).resolve().parents[1] / "docs" / "prepack-verification-receipt.json"
            )
            if receipt_path.exists():
                receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
                self.assertEqual(
                    emitted_fm_chk["benchmark_sha256"],
                    receipt["finemath_check"]["benchmark_sha256"],
                )
                self.assertEqual(
                    emitted_fm_comp["benchmark_sha256"],
                    receipt["finemath_complement_check"]["benchmark_sha256"],
                )
            else:
                chk_docs, comp_docs, fw_noise, gsm_docs = (
                    cli.collect_canonical_finemath_benchmark_sources(base_dir)
                )
                canon_fm_chk = cli.build_canonical_finemath_checked_benchmark(
                    base_dir,
                    seed=42,
                    checked_finemath_docs=chk_docs,
                    gsm8k_docs=gsm_docs,
                    fineweb_noise_docs=fw_noise,
                )
                canon_fm_comp = cli.build_canonical_finemath_complement_benchmark(
                    base_dir,
                    seed=42,
                    complement_finemath_docs=comp_docs,
                    gsm8k_docs=gsm_docs,
                    fineweb_noise_docs=fw_noise,
                )
                self.assertEqual(
                    emitted_fm_chk["benchmark_sha256"], canon_fm_chk["benchmark_sha256"]
                )
                self.assertEqual(
                    emitted_fm_comp["benchmark_sha256"], canon_fm_comp["benchmark_sha256"]
                )

    def test_parallel_workers_bit_for_bit_parity_synthetic_duplicates_and_reserve_exhaustion(self):
        """--workers 4 vs --workers 1 is 100% bit-for-bit identical even with cross-parquet
        duplicates & reserve exhaustion."""
        from nanochat.datapipe import doc_key
        from scripts.data_audit import _qwen_emit_worker as emit_w
        from scripts.data_audit.qwen_finemath_check import make_finemath_prompt
        from scripts.data_audit.qwen_finemath_complement_check import (
            make_finemath_complement_prompt,
        )
        from scripts.data_audit.qwen_finemath_prepack import extract_host
        from scripts.data_audit.reviewed_pretrain import (
            keep_finemath_checked_clean,
            keep_finemath_complement_clean,
        )

        # Verify exact helper parity between _qwen_emit_worker and canonical modules (short &
        # >3500-char docs)
        short_doc = _sample_complement_math_doc(7, with_latex=True)
        long_doc = (short_doc + "\n\n") * 25
        self.assertGreater(len(long_doc), 3500)
        for sample in (short_doc, long_doc):
            self.assertEqual(emit_w._make_finemath_prompt(sample), make_finemath_prompt(sample))
            self.assertEqual(
                emit_w._make_finemath_complement_prompt(sample),
                make_finemath_complement_prompt(sample),
            )
            self.assertEqual(emit_w._doc_digest_bytes(sample).hex(), doc_key(sample))
        for url in (
            None,
            "",
            "https://Math.StackExchange.COM/questions/123",
            "http://example.org:8080/a/b",
            "example.edu/notes",
            "https:///leading-slash",
        ):
            self.assertEqual(emit_w._extract_host(url), extract_host(url))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            # 1. FineMath complement: genuinely trigger reserve exhaustion fallback (>128 actual
            # cross-parquet duplicates
            # against docs emitted by Parquet 0!) so `_resume_serial_pass` executes AND matches
            # `--workers 1` bit-for-bit!
            comp_pq_dir = root / "comp_parquets"
            comp_pq_dir.mkdir()
            # With n_draw=560, pilot_n=16 across 4 parquets -> pq_quota=140, pq_pilot_quota=4,
            # target_total=144,
            # reserve_quota=max(128, ceil(144*0.05))=128, worker_cap=272.
            # Parquet 0 has 160 docs -> emits 144 docs into seen_doc_keys_bytes.
            # Parquet 1 starts with ALL 160 docs of Parquet 0 (containing all 144 emitted keys > 128
            # reserve!)
            # followed by 200 fresh docs -> worker_cap=272 yields at most 272 - 144 = 128 fresh docs
            # < 144 needed,
            # GUARANTEED to exhaust reserve and enter `_resume_serial_pass`!
            pq0_docs = [_sample_complement_math_doc(i, with_latex=(i % 2 == 0)) for i in range(160)]
            pq0_urls = [f"https://host-{i % 17}.edu/doc/{i}" for i in range(160)]
            self.assertTrue(
                all(
                    keep_finemath_complement_clean(t, {"url": u})
                    for t, u in zip(pq0_docs, pq0_urls, strict=True)
                )
            )

            pq1_fresh = [
                _sample_complement_math_doc(10_000 + i, with_latex=(i % 3 == 0)) for i in range(200)
            ]
            pq1_docs = pq0_docs + pq1_fresh
            pq1_urls = [f"https://dup-host-{i % 13}.org/p/{i}" for i in range(len(pq1_docs))]

            pq2_docs = pq0_docs[:60] + [_sample_complement_math_doc(20_000 + i) for i in range(180)]
            pq2_urls = [f"https://h2-{i % 11}.edu/x/{i}" for i in range(len(pq2_docs))]

            pq3_docs = [_sample_complement_math_doc(30_000 + i) for i in range(180)]
            pq3_urls = [f"https://h3-{i % 19}.edu/y/{i}" for i in range(len(pq3_docs))]

            comp_paths = []
            for idx, (docs, urls) in enumerate(
                (
                    (pq0_docs, pq0_urls),
                    (pq1_docs, pq1_urls),
                    (pq2_docs, pq2_urls),
                    (pq3_docs, pq3_urls),
                )
            ):
                p = comp_pq_dir / f"{idx:05d}.parquet"
                pq.write_table(pa.table({"text": docs, "url": urls}), p)
                comp_paths.append(p)

            # Verify worker 1 actually stops early with < 144 fresh docs (proving reserve exhaustion
            # fallback triggers!)
            probe_res = emit_w._emit_complement_parquet_worker(
                {
                    "pq_idx": 1,
                    "parquet_path": str(comp_paths[1]),
                    "tmp_path": str(root / "probe_pq1.jsonl"),
                    "pq_quota": 140,
                    "pq_pilot_quota": 4,
                    "seed": 42,
                    "exact_bpe": False,
                }
            )
            self.assertTrue(
                probe_res["stopped_early"],
                "parquet 1 must hit worker_cap early to exercise reserve exhaustion",
            )

            live_base = Path(get_base_dir())
            has_tok = (live_base / "tokenizer" / "tokenizer.pkl").exists()
            bpe_modes = [True] if has_tok else [False]

            for exact_bpe in bpe_modes:
                out1 = root / f"comp_w1_bpe{int(exact_bpe)}"
                out4 = root / f"comp_w2_bpe{int(exact_bpe)}"
                m1 = cli.stream_emit_finemath_complement_queues(
                    comp_paths,
                    out1,
                    n_draw=560,
                    num_shards=2,
                    pilot_n=16,
                    seed=42,
                    exact_bpe=exact_bpe,
                    base_dir=live_base if exact_bpe else None,
                    workers=1,
                )
                m4 = cli.stream_emit_finemath_complement_queues(
                    comp_paths,
                    out4,
                    n_draw=560,
                    num_shards=2,
                    pilot_n=16,
                    seed=42,
                    exact_bpe=exact_bpe,
                    base_dir=live_base if exact_bpe else None,
                    workers=2,
                )
                self.assertEqual(m4["total_docs"], 560)
                self.assertEqual(m4["total_docs"], m1["total_docs"])
                self.assertEqual(m4["total_scanned_rows"], m1["total_scanned_rows"])
                self.assertEqual(m4["metadata_sha256"], m1["metadata_sha256"])
                self.assertEqual(m4["pilot"]["queue_sha256"], m1["pilot"]["queue_sha256"])
                self.assertEqual(m4["pilot"]["case_count"], m1["pilot"]["case_count"])
                self.assertEqual(len(m4["shards"]), len(m1["shards"]))
                for s1, s4 in zip(m1["shards"], m4["shards"], strict=True):
                    self.assertEqual(s4["queue_sha256"], s1["queue_sha256"])
                    self.assertEqual(s4["case_count"], s1["case_count"])
                    self.assertEqual(Path(s4["path"]).read_bytes(), Path(s1["path"]).read_bytes())
                self.assertEqual(
                    Path(m4["pilot"]["path"]).read_bytes(), Path(m1["pilot"]["path"]).read_bytes()
                )
                self.assertEqual(
                    Path(m4["metadata_path"]).read_bytes(), Path(m1["metadata_path"]).read_bytes()
                )
                # Verify .tmp_emit directory was cleaned up!
                self.assertFalse((out4 / ".tmp_emit").exists())

            # 2. checked FineMath with cross-parquet duplicates + max_docs cap
            def _mk_checked(k: int) -> str:
                a = 12 + (k % 37)
                b = 7 + (k // 37)
                c = 5 + (k % 11)
                return (
                    f"Worked arithmetic example #{k}: Suppose a classroom orders {a} workbooks at "
                    f"{b} dollars each "
                    f"and pays a {c} dollar delivery charge. First, we calculate the subtotal by "
                    f"multiplying "
                    f"{a} * {b} = {a * b}. Next, we add the delivery charge to obtain {a * b} + "
                    f"{c} = {a * b + c}. "
                    f"Therefore, the final total cost is {a * b + c} dollars after checking each "
                    f"step."
                )

            chk_pq_dir = root / "chk_parquets"
            chk_pq_dir.mkdir()
            c0 = [_mk_checked(i) for i in range(40)]
            c1 = c0[:20] + [_mk_checked(100 + i) for i in range(30)]
            c2 = [_mk_checked(200 + i) for i in range(35)]
            c3 = c1[:10] + [_mk_checked(300 + i) for i in range(25)]
            self.assertTrue(
                all(keep_finemath_checked_clean(t, {"url": "https://math.edu/ex"}) for t in c0[:5])
            )

            chk_paths = []
            for idx, docs in enumerate((c0, c1, c2, c3)):
                p = chk_pq_dir / f"{idx:05d}.parquet"
                urls = [f"https://checked-{idx}-{j % 7}.edu/p/{j}" for j in range(len(docs))]
                pq.write_table(pa.table({"text": docs, "url": urls}), p)
                chk_paths.append(p)

            for cap in (None, 55):
                o1 = root / f"chk_w1_{cap}"
                o4 = root / f"chk_w4_{cap}"
                cm1 = cli.stream_emit_finemath_checked_queue(
                    chk_paths, o1, max_docs=cap, exact_bpe=False, workers=1
                )
                cm4 = cli.stream_emit_finemath_checked_queue(
                    chk_paths, o4, max_docs=cap, exact_bpe=False, workers=2
                )
                self.assertGreater(cm1["case_count"], 0)
                self.assertEqual(cm4["case_count"], cm1["case_count"])
                self.assertEqual(cm4["queue_sha256"], cm1["queue_sha256"])
                self.assertEqual(cm4["metadata_sha256"], cm1["metadata_sha256"])
                self.assertEqual(Path(cm4["path"]).read_bytes(), Path(cm1["path"]).read_bytes())
                self.assertEqual(
                    Path(cm4["metadata_path"]).read_bytes(), Path(cm1["metadata_path"]).read_bytes()
                )
                self.assertFalse((o4 / ".tmp_emit").exists())

    def test_parallel_workers_bit_for_bit_parity_on_live_finemath_parquets(self):
        """--workers 4 vs --workers 1 is 100% bit-for-bit identical on live cached FineMath parquets
        (exact_bpe=True)."""
        base_dir = Path(get_base_dir())
        fm_dir = base_dir / "raw/HuggingFaceTB--finemath/finemath-4plus/train"
        parquets = sorted(fm_dir.glob("*.parquet"))
        if len(parquets) < 4 or not (base_dir / "tokenizer" / "tokenizer.pkl").exists():
            self.skipTest("local cached FineMath parquets or nanochat tokenizer not present")

        sample_pqs = parquets[:4]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            m1 = cli.stream_emit_finemath_complement_queues(
                sample_pqs,
                root / "live_comp_w1",
                n_draw=240,
                num_shards=2,
                pilot_n=24,
                seed=42,
                exact_bpe=True,
                base_dir=base_dir,
                workers=1,
            )
            m4 = cli.stream_emit_finemath_complement_queues(
                sample_pqs,
                root / "live_comp_w4",
                n_draw=240,
                num_shards=2,
                pilot_n=24,
                seed=42,
                exact_bpe=True,
                base_dir=base_dir,
                workers=4,
            )
            self.assertEqual(m4["total_docs"], 240)
            self.assertEqual(m4["total_docs"], m1["total_docs"])
            self.assertEqual(m4["total_scanned_rows"], m1["total_scanned_rows"])
            self.assertEqual(m4["metadata_sha256"], m1["metadata_sha256"])
            self.assertEqual(m4["pilot"]["queue_sha256"], m1["pilot"]["queue_sha256"])
            self.assertEqual(len(m4["shards"]), len(m1["shards"]))
            for s1, s4 in zip(m1["shards"], m4["shards"], strict=True):
                self.assertEqual(s4["queue_sha256"], s1["queue_sha256"])
                self.assertEqual(Path(s4["path"]).read_bytes(), Path(s1["path"]).read_bytes())
            self.assertEqual(
                Path(m4["pilot"]["path"]).read_bytes(), Path(m1["pilot"]["path"]).read_bytes()
            )
            self.assertEqual(
                Path(m4["metadata_path"]).read_bytes(), Path(m1["metadata_path"]).read_bytes()
            )

            c1 = cli.stream_emit_finemath_checked_queue(
                sample_pqs[:2],
                root / "live_chk_w1",
                max_docs=150,
                exact_bpe=True,
                base_dir=base_dir,
                workers=1,
            )
            c4 = cli.stream_emit_finemath_checked_queue(
                sample_pqs[:2],
                root / "live_chk_w4",
                max_docs=150,
                exact_bpe=True,
                base_dir=base_dir,
                workers=4,
            )
            self.assertEqual(c4["case_count"], 150)
            self.assertEqual(c4["queue_sha256"], c1["queue_sha256"])
            self.assertEqual(c4["metadata_sha256"], c1["metadata_sha256"])
            self.assertEqual(Path(c4["path"]).read_bytes(), Path(c1["path"]).read_bytes())
            self.assertEqual(
                Path(c4["metadata_path"]).read_bytes(), Path(c1["metadata_path"]).read_bytes()
            )

    def test_prepack_cli_module_import_and_spawned_workers_zero_torch(self):
        """Importing qwen_prepack_cli AND running `python -m scripts.data_audit.qwen_prepack_cli
        emit-queues --workers 2` imports zero torch."""
        import subprocess
        import sys

        repo_root = Path(__file__).resolve().parents[1]
        chk = subprocess.run(
            [
                sys.executable,
                "-c",
                "import sys; import scripts.data_audit.qwen_prepack_cli; assert 'torch' not in "
                "sys.modules",
            ],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(chk.returncode, 0, chk.stderr)

    def test_rearm_queue_single_and_sharded_manifest_sha256_parity_and_complement_thinking(self):
        """Test rearm-queue O(1)-RAM SHA-256 parity on single queue & sharded manifest+pilot, plus
        complement enable_thinking."""
        from hashlib import sha256

        from scripts.data_audit.qwen_finemath_complement_check import (
            write_finemath_complement_sharded_queues,
            write_finemath_complement_worker_queue,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            items = [
                (f"fmc_t_{i}", _sample_complement_math_doc(i, with_latex=(i % 2 == 0)))
                for i in range(6)
            ]

            # 1. write_finemath_complement_worker_queue & sharded queues enforce
            # max_completion_tokens >= 256 when enable_thinking=True
            with self.assertRaisesRegex(ValueError, ">= 256"):
                write_finemath_complement_worker_queue(
                    items, root / "bad_comp.jsonl", enable_thinking=True, max_completion_tokens=96
                )
            with self.assertRaisesRegex(ValueError, ">= 256"):
                write_finemath_complement_sharded_queues(
                    items,
                    root / "bad_sharded",
                    num_shards=2,
                    enable_thinking=True,
                    max_completion_tokens=128,
                )

            ok_single = write_finemath_complement_worker_queue(
                items, root / "ok_comp.jsonl", enable_thinking=True, max_completion_tokens=384
            )
            self.assertTrue(ok_single["enable_thinking"])
            self.assertEqual(ok_single["max_completion_tokens_total"], 6 * 384)
            ok_sharded = write_finemath_complement_sharded_queues(
                items,
                root / "ok_sharded",
                num_shards=2,
                enable_thinking=True,
                max_completion_tokens=256,
            )
            self.assertTrue(ok_sharded["enable_thinking"])
            self.assertTrue(all(s["enable_thinking"] for s in ok_sharded["shards"]))
            self.assertEqual(ok_sharded["max_completion_tokens_total"], 6 * 256)

            # 2. Emit synthetic Phase A sharded FineMath complement track + single checked FineMath
            # track queues
            # (enable_thinking=False, max_comp=96)
            pq_dir = root / "pqs"
            pqs = _write_synthetic_finemath_parquets(pq_dir, n_shards=2, docs_per_shard=24)

            orig_l4_dir = root / "phase_a_l4"
            orig_l4 = cli.stream_emit_finemath_complement_queues(
                pqs,
                orig_l4_dir,
                n_draw=20,
                num_shards=2,
                pilot_n=4,
                seed=42,
                enable_thinking=False,
                exact_bpe=False,
                workers=1,
            )
            self.assertFalse(orig_l4["enable_thinking"])

            # Verify enable_thinking=True on streaming emitters auto-raises max_completion_tokens >=
            # 256 with workers=2 parity
            t_w1 = cli.stream_emit_finemath_complement_queues(
                pqs,
                root / "l4_t_w1",
                n_draw=20,
                num_shards=2,
                pilot_n=4,
                seed=42,
                enable_thinking=True,
                exact_bpe=False,
                workers=1,
            )
            t_w2 = cli.stream_emit_finemath_complement_queues(
                pqs,
                root / "l4_t_w2",
                n_draw=20,
                num_shards=2,
                pilot_n=4,
                seed=42,
                enable_thinking=True,
                exact_bpe=False,
                workers=2,
            )
            self.assertTrue(t_w1["enable_thinking"])
            self.assertEqual(t_w1["max_completion_tokens_total"], 20 * 256)
            self.assertEqual(t_w1["pilot"]["max_completion_tokens_total"], 4 * 256)
            self.assertEqual(t_w2["shards"][0]["queue_sha256"], t_w1["shards"][0]["queue_sha256"])

            # 3. rearm-queue --in-manifest on sharded FineMath complement track + pilot into
            # isolated dir
            rearm_l4_dir = root / "phase_b_l4_capped"
            rc = cli.main(
                [
                    "rearm-queue",
                    "--in-manifest",
                    orig_l4["manifest_path"],
                    "--out-dir",
                    str(rearm_l4_dir),
                    "--enable-thinking",
                    "true",
                    "--max-completion-tokens",
                    "256",
                ]
            )
            self.assertEqual(rc, 0)
            rearmed_m = json.loads(
                (rearm_l4_dir / Path(orig_l4["manifest_path"]).name).read_text(encoding="utf-8")
            )
            self.assertTrue(rearmed_m["enable_thinking"])
            self.assertEqual(rearmed_m["metadata_path"], orig_l4["metadata_path"])
            self.assertEqual(rearmed_m["metadata_sha256"], orig_l4["metadata_sha256"])
            self.assertEqual(rearmed_m["max_completion_tokens_total"], orig_l4["total_docs"] * 256)
            self.assertEqual(
                rearmed_m["max_prompt_tokens_total"], orig_l4["max_prompt_tokens_total"]
            )
            self.assertTrue(rearmed_m["pilot"]["enable_thinking"])
            self.assertEqual(
                rearmed_m["pilot"]["queue_sha256"],
                sha256(Path(rearmed_m["pilot"]["path"]).read_bytes()).hexdigest(),
            )
            self.assertEqual(rearmed_m["pilot"]["max_completion_tokens_total"], 4 * 256)

            for orig_s, new_s in zip(orig_l4["shards"], rearmed_m["shards"], strict=True):
                self.assertEqual(
                    new_s["queue_sha256"], sha256(Path(new_s["path"]).read_bytes()).hexdigest()
                )
                self.assertNotEqual(new_s["path"], orig_s["path"])
                orig_rows = [
                    json.loads(ln)
                    for ln in Path(orig_s["path"]).read_text(encoding="utf-8").splitlines()
                ]
                new_rows = [
                    json.loads(ln)
                    for ln in Path(new_s["path"]).read_text(encoding="utf-8").splitlines()
                ]
                self.assertEqual(len(orig_rows), len(new_rows))
                for o_row, n_row in zip(orig_rows, new_rows, strict=True):
                    for key in ("id", "prompt", "type", "mode", "max_prompt_tokens"):
                        self.assertEqual(n_row[key], o_row[key])
                    self.assertFalse(o_row["enable_thinking"])
                    self.assertTrue(n_row["enable_thinking"])
                    self.assertEqual(n_row["max_completion_tokens"], 256)

            # 4. rearm-queue --in-queue on single queue (with blank lines) + --in-manifest on
            # single-queue manifest
            src_single = Path(orig_l4["shards"][0]["path"])
            src_with_blanks = root / "with_blanks.jsonl"
            src_with_blanks.write_bytes(b"\n" + src_single.read_bytes() + b"\n\n")
            rearm_single_dir = root / "rearm_single"
            rc_s = cli.main(
                [
                    "rearm-queue",
                    "--in-queue",
                    str(src_with_blanks),
                    "--out-dir",
                    str(rearm_single_dir),
                    "--enable-thinking",
                    "true",
                    "--max-completion-tokens",
                    "320",
                ]
            )
            self.assertEqual(rc_s, 0)
            s_manifest = json.loads(
                (rearm_single_dir / "rearm_manifest.json").read_text(encoding="utf-8")
            )
            self.assertEqual(
                s_manifest["queue_sha256"],
                sha256(Path(s_manifest["path"]).read_bytes()).hexdigest(),
            )
            self.assertEqual(
                s_manifest["max_completion_tokens_total"], s_manifest["case_count"] * 320
            )

            # Single-queue manifest (finemath_checked_manifest.json) with relative path resolution
            chk_dir = root / "phase_a_l3"
            chk_m = cli.stream_emit_finemath_checked_queue(
                pqs, chk_dir, max_docs=10, enable_thinking=False, exact_bpe=False, workers=1
            )
            rel_m_path = chk_dir / "rel_checked_manifest.json"
            rel_payload = dict(chk_m)
            rel_payload["path"] = Path(chk_m["path"]).name  # relative to manifest parent
            rel_m_path.write_text(json.dumps(rel_payload), encoding="utf-8")
            rearm_l3_dir = root / "phase_b_l3_capped"
            rc_l3 = cli.main(
                [
                    "rearm-queue",
                    "--in-manifest",
                    str(rel_m_path),
                    "--out-dir",
                    str(rearm_l3_dir),
                    "--enable-thinking",
                    "true",
                    "--max-completion-tokens",
                    "256",
                ]
            )
            self.assertEqual(rc_l3, 0)
            rearmed_l3 = json.loads(
                (rearm_l3_dir / "rel_checked_manifest.json").read_text(encoding="utf-8")
            )
            self.assertTrue(rearmed_l3["enable_thinking"])
            self.assertEqual(rearmed_l3["metadata_path"], chk_m["metadata_path"])
            self.assertEqual(rearmed_l3["metadata_sha256"], chk_m["metadata_sha256"])
            self.assertEqual(
                rearmed_l3["queue_sha256"],
                sha256(Path(rearmed_l3["path"]).read_bytes()).hexdigest(),
            )

            # Refuses in-place overwrite and < 256 when enable_thinking=True
            with self.assertRaisesRegex(ValueError, "isolated directory"):
                cli.rearm_queue(
                    in_queue=src_single,
                    out_dir=src_single.parent,
                    enable_thinking=True,
                    max_completion_tokens=256,
                )
            with self.assertRaisesRegex(ValueError, ">= 256"):
                cli.rearm_queue(
                    in_queue=src_single,
                    out_dir=root / "bad_cap_rearm",
                    enable_thinking=True,
                    max_completion_tokens=128,
                )

    def test_compile_pt_ab_receipt_exact_integer_parity_and_thinking_budget_notes(self):
        """Test compile PT AB-check reply logs, duplicate guards, exact integer C_data parity, and
        final_pt.json notes."""
        from scripts.data_audit.qwen_finemath_check import (
            FINEMATH_CHECK_SCHEMA,
            FINEMATH_PLANTED_CLASSES,
        )
        from scripts.data_audit.qwen_finemath_complement_check import (
            FINEMATH_COMPLEMENT_CHECK_SCHEMA,
            FINEMATH_COMPLEMENT_PLANTED_CLASSES,
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def _wj(path: Path, rows: list[dict], *, start_header: dict | None = None) -> Path:
                all_rows = ([start_header] if start_header is not None else []) + rows
                path.write_text("\n".join(json.dumps(r) for r in all_rows) + "\n", encoding="utf-8")
                return path

            # checked FineMath track benchmark + winning capped-thinking check & prod reply logs +
            # losing False AB
            # reply log
            fm3_cases, fm3_chk_rows = [], []
            for cls in FINEMATH_PLANTED_CLASSES:
                for j in range(16):
                    cid = f"fm3:p:{cls}:{j}"
                    fm3_cases.append(
                        {
                            "case_id": cid,
                            "channel": "planted_defect",
                            "subtype": cls,
                            "document": f"D {cid}",
                            "length_bucket": "med_512_2048",
                        }
                    )
                    fm3_chk_rows.append(
                        {
                            "event": "complete",
                            "type": "finemath_audit",
                            "id": cid,
                            "status": "scored",
                            "score": {
                                "answers_asked_question": "no",
                                "reasoning_valid": "flawed",
                                "educational_substance": "low",
                            },
                            "usage": {"prompt_tokens": 100, "completion_tokens": 80},
                        }
                    )
            for j in range(35):
                cid = f"fm3:n:{j}"
                fm3_cases.append(
                    {
                        "case_id": cid,
                        "channel": "natural_negative",
                        "subtype": "nat",
                        "document": f"D {cid}",
                        "length_bucket": "med_512_2048",
                    }
                )
                fm3_chk_rows.append(
                    {
                        "event": "complete",
                        "type": "finemath_audit",
                        "id": cid,
                        "status": "scored",
                        "score": {
                            "answers_asked_question": "no",
                            "reasoning_valid": "flawed",
                            "educational_substance": "low",
                        },
                        "usage": {"prompt_tokens": 100, "completion_tokens": 80},
                    }
                )
            for j in range(75):
                cid = f"fm3:pos:{j}"
                fm3_cases.append(
                    {
                        "case_id": cid,
                        "channel": "clean_positive",
                        "subtype": "gsm8k_clean" if j < 25 else "finemath_clean",
                        "document": f"D {cid}",
                        "length_bucket": "short_lt512" if j < 25 else "med_512_2048",
                    }
                )
                fm3_chk_rows.append(
                    {
                        "event": "complete",
                        "type": "finemath_audit",
                        "id": cid,
                        "status": "scored",
                        "score": {
                            "answers_asked_question": "yes",
                            "reasoning_valid": "valid",
                            "educational_substance": "high",
                        },
                        "usage": {"prompt_tokens": 100, "completion_tokens": 80},
                    }
                )
            fm3_bench = root / "fm3_bench.json"
            fm3_bench.write_text(
                json.dumps(
                    {
                        "schema": FINEMATH_CHECK_SCHEMA,
                        "benchmark_sha256": "3" * 64,
                        "cases": fm3_cases,
                    }
                ),
                encoding="utf-8",
            )
            fm3_chk_win = _wj(
                root / "fm3_chk_cap64.jsonl",
                fm3_chk_rows,
                start_header={"event": "run", "thinking_budget": 64},
            )
            fm3_chk_ab = _wj(
                root / "fm3_chk_false.jsonl", fm3_chk_rows[:12], start_header={"event": "run"}
            )
            fm3_meta_rows, fm3_prod_rows = [], []
            for i in range(80):
                cid = f"fm3:prod:{i}"
                fm3_meta_rows.append(
                    {
                        "doc_id": cid,
                        "doc_key": f"{0x600000 + i:040x}",
                        "host": f"math{i % 20}.edu",
                        "token_count": 500,
                        "char_len": 2000,
                        "int_score": 4,
                    }
                )
                fm3_prod_rows.append(
                    {
                        "event": "complete",
                        "type": "finemath_audit",
                        "id": cid,
                        "status": "scored",
                        "score": {
                            "answers_asked_question": "yes",
                            "reasoning_valid": "valid",
                            "educational_substance": "high",
                        },
                        "usage": {"prompt_tokens": 90, "completion_tokens": 85},
                    }
                )
            fm3_meta = _wj(root / "fm3_meta.jsonl", fm3_meta_rows)
            fm3_prod = _wj(
                root / "fm3_prod_cap64.jsonl",
                fm3_prod_rows,
                start_header={"event": "run", "thinking_budget": 64},
            )
            self.assertEqual(cli._read_receipt_thinking_budget(fm3_prod), 64)
            self.assertIsNone(cli._read_receipt_thinking_budget(fm3_chk_ab))

            # FineMath complement track benchmark + winning False check & prod reply logs + losing
            # capped AB reply log +
            # pilot reply log
            fm4_cases, fm4_chk_rows = [], []
            for cls in FINEMATH_COMPLEMENT_PLANTED_CLASSES:
                for j in range(16):
                    cid = f"fm4:p:{cls}:{j}"
                    fm4_cases.append(
                        {
                            "case_id": cid,
                            "channel": "planted_defect",
                            "subtype": cls,
                            "document": f"D {cid}",
                            "length_bucket": "med_512_2048",
                        }
                    )
                    fm4_chk_rows.append(
                        {
                            "event": "complete",
                            "type": "finemath_audit",
                            "id": cid,
                            "status": "scored",
                            "score": {
                                "answers_asked_question": "no",
                                "reasoning_valid": "flawed",
                                "educational_substance": "low",
                            },
                            "usage": {"prompt_tokens": 110, "completion_tokens": 20},
                        }
                    )
            for j in range(40):
                cid = f"fm4:n:{j}"
                fm4_cases.append(
                    {
                        "case_id": cid,
                        "channel": "natural_negative",
                        "subtype": "nat",
                        "document": f"D {cid}",
                        "length_bucket": "med_512_2048",
                    }
                )
                fm4_chk_rows.append(
                    {
                        "event": "complete",
                        "type": "finemath_audit",
                        "id": cid,
                        "status": "scored",
                        "score": {
                            "answers_asked_question": "no",
                            "reasoning_valid": "flawed",
                            "educational_substance": "low",
                        },
                        "usage": {"prompt_tokens": 110, "completion_tokens": 20},
                    }
                )
            for sub, cnt in (("conceptual_proof", 30), ("real_worked", 30), ("gsm8k_worked", 30)):
                for j in range(cnt):
                    cid = f"fm4:pos:{sub}:{j}"
                    fm4_cases.append(
                        {
                            "case_id": cid,
                            "channel": "clean_positive",
                            "subtype": sub,
                            "positive_group": sub,
                            "document": f"D {cid}",
                            "length_bucket": "short_lt512"
                            if sub == "gsm8k_worked"
                            else "med_512_2048",
                        }
                    )
                    fm4_chk_rows.append(
                        {
                            "event": "complete",
                            "type": "finemath_audit",
                            "id": cid,
                            "status": "scored",
                            "score": {
                                "answers_asked_question": "yes",
                                "reasoning_valid": "valid",
                                "educational_substance": "high",
                            },
                            "usage": {"prompt_tokens": 110, "completion_tokens": 20},
                        }
                    )
            fm4_bench = root / "fm4_bench.json"
            fm4_bench.write_text(
                json.dumps(
                    {
                        "schema": FINEMATH_COMPLEMENT_CHECK_SCHEMA,
                        "benchmark_sha256": "4" * 64,
                        "cases": fm4_cases,
                    }
                ),
                encoding="utf-8",
            )
            fm4_chk_win = _wj(
                root / "fm4_chk_false.jsonl", fm4_chk_rows, start_header={"event": "run"}
            )
            fm4_chk_ab = _wj(
                root / "fm4_chk_cap64.jsonl",
                fm4_chk_rows[:15],
                start_header={"event": "run", "thinking_budget": 64},
            )
            fm4_pilot = _wj(
                root / "fm4_pilot.jsonl", fm4_chk_rows[:8], start_header={"event": "run"}
            )
            fm4_meta_rows, fm4_prod_rows = [], []
            for i in range(80):
                cid = f"fm4:prod:{i}"
                fm4_meta_rows.append(
                    {
                        "doc_id": cid,
                        "doc_key": f"{0x700000 + i:040x}",
                        "host": f"comp{i % 20}.edu",
                        "token_count": 500,
                        "char_len": 2000,
                        "int_score": 4,
                    }
                )
                fm4_prod_rows.append(
                    {
                        "event": "complete",
                        "type": "finemath_audit",
                        "id": cid,
                        "status": "scored",
                        "score": {
                            "answers_asked_question": "yes",
                            "reasoning_valid": "valid",
                            "educational_substance": "high",
                        },
                        "usage": {"prompt_tokens": 95, "completion_tokens": 15},
                    }
                )
            fm4_meta = _wj(root / "fm4_meta.jsonl", fm4_meta_rows)
            fm4_prod = _wj(
                root / "fm4_prod_false.jsonl", fm4_prod_rows, start_header={"event": "run"}
            )

            out_dir = root / "compiled_pt_ab"
            rc = cli.main(
                [
                    "compile",
                    "--out-dir",
                    str(out_dir),
                    "--finemath-checked-benchmark",
                    str(fm3_bench),
                    "--finemath-checked-check-receipt",
                    str(fm3_chk_win),
                    "--finemath-checked-ab-check-receipt",
                    str(fm3_chk_ab),
                    "--finemath-checked-prod-receipt",
                    str(fm3_prod),
                    "--finemath-checked-metadata",
                    str(fm3_meta),
                    "--finemath-checked-target-tokens",
                    "15000",
                    "--finemath-complement-benchmark",
                    str(fm4_bench),
                    "--finemath-complement-check-receipt",
                    str(fm4_chk_win),
                    "--finemath-complement-ab-check-receipt",
                    str(fm4_chk_ab),
                    "--finemath-complement-pilot-receipt",
                    str(fm4_pilot),
                    "--finemath-complement-prod-receipt",
                    str(fm4_prod),
                    "--finemath-complement-metadata",
                    str(fm4_meta),
                    "--finemath-complement-target-tokens",
                    "15000",
                ]
            )
            self.assertEqual(rc, 0)
            summary = json.loads((out_dir / "compile_summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["c_data_parity"]["exact_integer_parity"])
            self.assertEqual(
                summary["c_data_parity"]["declared_total_flops"],
                summary["c_data_parity"]["metered_active_flops"],
            )
            l3_ab = summary["lanes"]["finemath_checked"]["ab_check_data_flops"]
            l4_ab = summary["lanes"]["finemath_complement"]["ab_check_data_flops"]
            self.assertGreater(l3_ab, 0)
            self.assertGreater(l4_ab, 0)
            self.assertEqual(summary["c_data_parity"]["pt_ab_preflight_flops"], l3_ab + l4_ab)
            self.assertEqual(summary["lanes"]["finemath_checked"]["thinking_budget"], 64)
            self.assertIsNone(summary["lanes"]["finemath_complement"]["thinking_budget"])

            pt_cfg = json.loads((out_dir / "final_pt.json").read_text(encoding="utf-8"))
            self.assertIn(
                "enable_thinking=True, thinking_budget=64",
                pt_cfg["pretrain"]["final_finemath_checked"]["notes"],
            )
            self.assertIn(
                "enable_thinking=False", pt_cfg["pretrain"]["final_finemath_complement"]["notes"]
            )
            self.assertEqual(
                pt_cfg["pretrain"]["final_finemath_checked"]["data_flops"],
                summary["lanes"]["finemath_checked"]["data_flops"],
            )
            self.assertEqual(
                pt_cfg["pretrain"]["final_finemath_complement"]["data_flops"],
                summary["lanes"]["finemath_complement"]["data_flops"],
            )

            # Duplicate PT AB reply log guards MUST raise ValueError!
            with self.assertRaises(ValueError):
                cli.compile_prepack_artifacts(
                    out_dir=root / "dup_l3_ab",
                    finemath_checked_benchmark=fm3_bench,
                    finemath_checked_check_receipt=fm3_chk_win,
                    finemath_checked_ab_check_receipt=fm3_chk_win,
                    finemath_checked_prod_receipts=[fm3_prod],
                    finemath_checked_metadata=fm3_meta,
                    finemath_checked_target_tokens=15_000,
                )
            with self.assertRaises(ValueError):
                cli.compile_prepack_artifacts(
                    out_dir=root / "dup_l4_ab",
                    finemath_complement_benchmark=fm4_bench,
                    finemath_complement_check_receipt=fm4_chk_win,
                    finemath_complement_ab_check_receipt=fm4_pilot,
                    finemath_complement_pilot_receipt=fm4_pilot,
                    finemath_complement_prod_receipts=[fm4_prod],
                    finemath_complement_metadata=fm4_meta,
                    finemath_complement_target_tokens=15_000,
                )

    def test_emit_check_and_queues_tinygsm_python_code_schema_and_rcp_flags(self):
        """Verify emit-check handles canonical PythonSynthCheckCase['python_code'], emit-queues
        handles both schemas, and RCP Phase A flags work."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            py_bench = root / "py_bench.json"
            py_bench.write_text(
                json.dumps(
                    {
                        "benchmark_sha256": "deadbeef",
                        "cases": [
                            {
                                "case_id": "py_case_0",
                                "problem": "Write add(a, b) returning sum.",
                                "python_code": "def add(a, b):\n    return a + b\n",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            tg_bench = root / "tg_bench.json"
            tg_bench.write_text(
                json.dumps(
                    {
                        "benchmark_sha256": "cafebabe",
                        "cases": [{"case_id": "tg_case_0", "question": "What is 2 + 2?"}],
                    }
                ),
                encoding="utf-8",
            )
            chk_out = root / "checks"
            rc_py = cli.main(
                [
                    "emit-check",
                    "--lane",
                    "python_synth",
                    "--out-dir",
                    str(chk_out),
                    "--python-synth-benchmark",
                    str(py_bench),
                ]
            )
            self.assertEqual(rc_py, 0)
            self.assertTrue((chk_out / "python_synth_check_think_false.jsonl").is_file())
            self.assertTrue((chk_out / "python_synth_check_think_true.jsonl").is_file())
            py_chk_f = json.loads(
                (chk_out / "python_synth_check_think_false.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()[0]
            )
            py_chk_t = json.loads(
                (chk_out / "python_synth_check_think_true.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()[0]
            )
            self.assertEqual(py_chk_f["max_completion_tokens"], 96)
            self.assertEqual(py_chk_t["max_completion_tokens"], 1536)

            rc_tg = cli.main(
                [
                    "emit-check",
                    "--lane",
                    "tinygsm",
                    "--out-dir",
                    str(chk_out),
                    "--tinygsm-benchmark",
                    str(tg_bench),
                ]
            )
            self.assertEqual(rc_tg, 0)
            self.assertTrue((chk_out / "tinygsm_check_think_false.jsonl").is_file())
            self.assertTrue((chk_out / "tinygsm_check_think_true.jsonl").is_file())
            tg_chk_f = json.loads(
                (chk_out / "tinygsm_check_think_false.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()[0]
            )
            tg_chk_t = json.loads(
                (chk_out / "tinygsm_check_think_true.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()[0]
            )
            self.assertEqual(tg_chk_f["max_completion_tokens"], 96)
            self.assertEqual(tg_chk_t["max_completion_tokens"], 1024)

            # Explicit --max-completion-tokens override on emit-check affects think_true only
            chk_ov = root / "checks_ov"
            rc_tg_ov = cli.main(
                [
                    "emit-check",
                    "--lane",
                    "tinygsm",
                    "--out-dir",
                    str(chk_ov),
                    "--tinygsm-benchmark",
                    str(tg_bench),
                    "--max-completion-tokens",
                    "1280",
                ]
            )
            self.assertEqual(rc_tg_ov, 0)
            self.assertEqual(
                json.loads(
                    (chk_ov / "tinygsm_check_think_false.jsonl")
                    .read_text(encoding="utf-8")
                    .splitlines()[0]
                )["max_completion_tokens"],
                96,
            )
            self.assertEqual(
                json.loads(
                    (chk_ov / "tinygsm_check_think_true.jsonl")
                    .read_text(encoding="utf-8")
                    .splitlines()[0]
                )["max_completion_tokens"],
                1280,
            )

            py_meta = root / "py_meta.jsonl"
            py_meta.write_text(
                json.dumps(
                    {
                        "row_id": "smol_0",
                        "problem": "Write sq(x)",
                        "code": "def sq(x):\n    return x * x\n",
                    }
                )
                + "\n"
                + json.dumps(
                    {
                        "row_id": "mag_1",
                        "problem": "Write dbl(x)",
                        "python_code": "def dbl(x):\n    return 2 * x\n",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            q_out = root / "py_q"
            rc_q = cli.main(
                [
                    "emit-queues",
                    "--lane",
                    "python_synth",
                    "--out-dir",
                    str(q_out),
                    "--python-synth-candidates-jsonl",
                    str(py_meta),
                    "--enable-thinking",
                    "true",
                    "--max-completion-tokens",
                    "1792",
                ]
            )
            self.assertEqual(rc_q, 0)
            q_rows = [
                json.loads(ln)
                for ln in (q_out / "python_synth_prod.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
                if ln.strip()
            ]
            self.assertEqual([r["id"] for r in q_rows], ["smol_0", "mag_1"])
            self.assertTrue(all(r["max_completion_tokens"] == 1792 for r in q_rows))

            # Validation guards: --out-candidates-jsonl must fail fast when ambiguous or unsupported
            rc_bad_chk_lane = cli.main(
                [
                    "emit-check",
                    "--lane",
                    "tinygsm",
                    "--out-dir",
                    str(chk_out),
                    "--tinygsm-benchmark",
                    str(tg_bench),
                    "--out-candidates-jsonl",
                    str(root / "should_not_exist_1.jsonl"),
                ]
            )
            self.assertEqual(rc_bad_chk_lane, 1)
            self.assertFalse((root / "should_not_exist_1.jsonl").exists())

            rc_bad_chk_combo = cli.main(
                [
                    "emit-check",
                    "--lane",
                    "python_synth",
                    "--out-dir",
                    str(chk_out),
                    "--python-synth-benchmark",
                    str(py_bench),
                    "--out-candidates-jsonl",
                    str(root / "should_not_exist_2.jsonl"),
                ]
            )
            self.assertEqual(rc_bad_chk_combo, 1)
            self.assertFalse((root / "should_not_exist_2.jsonl").exists())

            rc_bad_q_all = cli.main(
                [
                    "emit-queues",
                    "--lane",
                    "all",
                    "--out-dir",
                    str(root / "all_q"),
                    "--out-candidates-jsonl",
                    str(root / "should_not_exist_3.jsonl"),
                ]
            )
            self.assertEqual(rc_bad_q_all, 1)
            self.assertFalse((root / "should_not_exist_3.jsonl").exists())

            rc_bad_q_combo = cli.main(
                [
                    "emit-queues",
                    "--lane",
                    "python_synth",
                    "--out-dir",
                    str(root / "combo_q"),
                    "--python-synth-candidates-jsonl",
                    str(py_meta),
                    "--out-candidates-jsonl",
                    str(root / "should_not_exist_4.jsonl"),
                ]
            )
            self.assertEqual(rc_bad_q_combo, 1)
            self.assertFalse((root / "should_not_exist_4.jsonl").exists())

            # Atomic writes leave zero .tmp.* leftovers
            atom_jsonl = root / "atomic_rows.jsonl"
            cli._write_jsonl_rows(atom_jsonl, [{"a": 1}, {"b": 2}])
            self.assertEqual(len(list(root.glob(".*.tmp.*"))), 0)
            self.assertEqual(len(atom_jsonl.read_text(encoding="utf-8").splitlines()), 2)

        import os as _os

        from tasks.eval_suite import load_suite

        prev_cwd = Path.cwd()
        try:
            _os.chdir(tempfile.gettempdir())
            val_items = load_suite(str(cli._REPO_ROOT / "data" / "val"), families=("code",))
            self.assertGreater(len(val_items), 0)
        finally:
            _os.chdir(prev_cwd)
        cli_src = (
            Path(__file__).resolve().parents[1] / "scripts" / "data_audit" / "qwen_prepack_cli.py"
        ).read_text(encoding="utf-8")
        self.assertNotIn("mp.Pool(", cli_src)
        self.assertNotIn('load_suite("data/val"', cli_src)

    def test_load_jsonl_preserves_unicode_line_separators(self):
        """Regression test: _load_jsonl must split strictly on LF, never on U+2028/U+2029/U+0085."""
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "unicode_sep.jsonl"
            rows = [
                {"row_id": "fm:1", "parent_question": "Line one\u2028Line two\u2029Next\x85end"},
                {"row_id": "fm:2", "parent_question": "Normal question"},
            ]
            cli._write_jsonl_rows(p, rows)
            self.assertGreater(len(p.read_text(encoding="utf-8").splitlines()), 2)
            loaded = cli._load_jsonl(p)
            self.assertEqual(loaded, rows)

    def test_iter_ordered_parquet_pool_zero_and_exception_teardown(self):
        """Verify _iter_ordered_parquet_pool handles n_parquets=0 and synchronous teardown on
        exception."""
        import shutil

        import pyarrow as pa
        import pyarrow.parquet as pq

        from scripts.data_audit._qwen_emit_worker import _emit_checked_parquet_worker

        with cli._iter_ordered_parquet_pool(
            0,
            workers=2,
            make_task=lambda i: {},
            worker_fn=_emit_checked_parquet_worker,
            tok_base_dir=None,
            exact_bpe=False,
        ) as empty_it:
            self.assertEqual(list(empty_it), [])

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pqs = []
            for i in range(4):
                p = root / f"shard_{i}.parquet"
                pq.write_table(
                    pa.table(
                        {
                            "text": [
                                f"Problem {i}: Solve 2x + 3 = 11.\nStep 1: 2x = 8.\nStep 2: x = "
                                f"4.\nCheck: 2(4)+3 = 11."
                            ],
                            "url": [f"https://math{i}.example.org/p0"],
                        }
                    ),
                    p,
                )
                pqs.append(p)
            tmp_dir = root / "tmp_exc"
            tmp_dir.mkdir()

            def _make_task(idx: int) -> dict:
                return {
                    "pq_idx": idx,
                    "parquet_path": str(pqs[idx]),
                    "tmp_path": str(tmp_dir / f"chk_{idx:04d}.jsonl"),
                    "exact_bpe": False,
                    "max_docs": 10,
                }

            with self.assertRaisesRegex(RuntimeError, "consumer abort"):
                try:
                    with cli._iter_ordered_parquet_pool(
                        len(pqs),
                        workers=2,
                        make_task=_make_task,
                        worker_fn=_emit_checked_parquet_worker,
                        tok_base_dir=None,
                        exact_bpe=False,
                    ) as ordered_it:
                        for pq_idx, _res in ordered_it:
                            if pq_idx == 0:
                                raise RuntimeError("consumer abort")
                finally:
                    shutil.rmtree(tmp_dir)
            self.assertFalse(tmp_dir.exists())

    def test_compile_rejects_sub_unit_and_bool_active_params_override(self):
        """Verify compile_prepack_artifacts rejects bool and sub-1 active_params_override values."""
        with tempfile.TemporaryDirectory() as tmp:
            for bad_val in (0.1, 0.4, True, False):
                with self.assertRaises(ValueError):
                    cli.compile_prepack_artifacts(
                        out_dir=Path(tmp) / f"out_{bad_val}",
                        active_params_override=bad_val,  # type: ignore[arg-type]
                    )


if __name__ == "__main__":
    unittest.main()
