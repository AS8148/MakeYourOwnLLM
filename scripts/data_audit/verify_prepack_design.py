"""End-to-end real-data verification of the 5-lane dataset design, Qwen check suites, and native SFT/PT guards.

Reads the cached catalog datasets and fixed 32K BPE tokenizer in `$NANOCHAT_BASE_DIR`
(without building the final dataset, running Qwen, or training a model, and with zero
dependency on ephemeral `/tmp` scratch files) to produce a reproducible JSON verification
receipt (`handoff/prepack-verification-receipt.json`, schema `cs433-v8p1-prepack-verification-receipt`) covering:
  1. `final_sft.json` deterministic 0-FLOP filter counts across TinyGSM, Python-Synth, and MetaMathQA
     (with `val_fraction=0.0` on scarce native GSM8K/MBPP and `0.003` on oversupplied pools).
  2. Frozen TinyGSM check benchmark (`qwen_tinygsm_check.py`) on the full 696,830-row raw shard +
     60,000 -> 23,000 (2.61x oversupply) TinyGSM pre-packing selection simulated dry-run.
  3. 3-source Python-synth audit & check benchmark + SmolTalk/Magicoder pre-packing simulated dry-run.
  4. Lane 5 MetaMathQA 200-case bilaterally audited check suite (`qwen_metamath_check.py`),
     `qwen_selection_worker.py` mock-HTTP roundtrip, and live 40,000 -> cap<=2 simulated dry-run +
     end-to-end `write_pinned_allowlist` -> `keep_metamath_qwen_selected`.
  5. 192-update / 25,165,824-position 8-rank `bos_bestfit` replay (plus 4-horizon 160u/192u/
     224u/256u Pareto comparison) and `compile_reviewed_sft_plan` -> `build_sft_roster` ->
     `match_validation(..., world_size=8)` verification.
  6. Live execution of deterministic PT filters across all 64 FineMath shards, >=25,000-compiling-doc
     10-shard CodeParrot cleanup FP audit, and 4 cached FineWeb shards, plus Lanes 3 & 4 FineMath
     check suites/replays, `qwen_prepack_cli.py` streaming mock-HTTP E2E verification, 5-lane
     budget & `complement-pilot` gating, and exact integer `C_data` parity validated via `scripts/prepare_data.py`.
"""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import random
import tempfile
import time
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq

from nanochat.datapipe import PIPELINE_VERSION, content_sha256, doc_key, load_filter
from nanochat.execution import execute_code
from nanochat.tokenizer import get_tokenizer
from scripts.data_audit.qwen_finemath_check import (
    build_bounded_finemath_excerpt,
    compare_excerpt_window_recall,
    evaluate_finemath_check,
    load_finemath_replies_from_receipt,
    load_v6_audited_finemath_controls,
    make_finemath_prompt,
    write_finemath_worker_queue,
)
from scripts.data_audit.qwen_finemath_complement_check import (
    evaluate_finemath_complement_check,
    load_v8_audited_complement_controls,
    make_finemath_complement_prompt,
    write_finemath_complement_sharded_queues,
)
from scripts.data_audit.qwen_finemath_prepack import (
    DEFAULT_LANE4_PILOT_DOCS,
    DEFAULT_LANE4_UNIFORM_DRAW_DOCS,
    MAX_LANE4_WALL_HOURS,
    TARGET_CHECKED_MATH_TOKENS,
    TARGET_COMPLEMENT_MATH_TOKENS,
    FineMathCandidate,
    extract_host,
    price_finemath_scoring,
    price_four_lane_qwen_budget,
    price_sft_thinking_ab_preflight,
    price_three_lane_qwen_budget,
    select_finemath_checked_prepack,
    select_finemath_complement_prepack,
    write_pt_allowlist,
)
from scripts.data_audit.qwen_finemath_prepack import (
    length_bucket as finemath_length_bucket,
)
from scripts.data_audit.qwen_h100_benchmark import (
    HOPPER_TARGETS,
    V8_FINEMATH_COMPLEMENT_AVG_PROMPT_TOKENS,
    V8P1_METAMATH_AVG_PROMPT_TOKENS,
    V8P1_METAMATH_CANDIDATES_NOTHINK,
    V8P1_METAMATH_CANDIDATES_THINK_H100,
    V8P1_METAMATH_CANDIDATES_THINK_H200,
    evaluate_complement_pilot,
    project_production_run,
)
from scripts.data_audit.qwen_metamath_check import (
    evaluate_metamath_check,
    load_metamath_replies_from_receipt,
    make_metamath_prompt,
    write_metamath_worker_queue,
)
from scripts.data_audit.qwen_metamath_prepack import (
    DEFAULT_METAMATH_CANDIDATES_NOTHINK,
    DEFAULT_METAMATH_CANDIDATES_THINK_H100,
    DEFAULT_METAMATH_CANDIDATES_THINK_H200,
    build_metamath_candidate_pool,
    price_five_lane_qwen_budget,
    price_metamath_scoring,
    price_metamath_thinking_ab_arm,
    select_metamath_prepack,
)
from scripts.data_audit.qwen_python_synth_check import (
    build_python_synth_check_benchmark,
    evaluate_python_synth_check,
    make_python_synth_prompt,
    strip_top_level_asserts,
)
from scripts.data_audit.qwen_python_synth_prepack import (
    extract_python_synth_candidate,
    price_python_synth_scoring,
    select_python_synth_prepack,
)
from scripts.data_audit.qwen_tinygsm_check import (
    SPECIFIC_UNIT_CANONICAL_LABEL,
    _is_natural_proved_correct,
    build_tinygsm_check_benchmark,
    detect_question_ask_unit,
    evaluate_tinygsm_check,
    extract_dual_static_return,
    make_blind_question_prompt,
)
from scripts.data_audit.qwen_tinygsm_prepack import (
    build_coverage_first_sft_order,
    compile_reviewed_sft_plan,
    extract_tinygsm_candidate,
    price_tinygsm_scoring,
    select_tinygsm_prepack,
    verify_sft_packed_guards,
    write_reviewed_sft_roster,
)
from scripts.data_audit.reviewed_pretrain import (
    CodeParrotStatus,
    FineMathTier,
    classify_codeparrot,
    classify_finemath,
    codeparrot_bloat_reason,
    emit_qwen_pt_data_config,
    finemath_content_junk_reason,
    keep_finemath_checked_qwen_selected,
    keep_finemath_complement_qwen_selected,
)
from scripts.data_audit.reviewed_sft import (
    _TINY_PREFIX,
    keep_gsm8k,
    keep_mbpp,
    mbpp_reason,
    tinygsm_reason,
)
from scripts.data_audit.reviewed_sft_clean import (
    ARITHMETIC_EQUATION_RE,
    DEFAULT_OVERSUPPLIED_SFT_VAL_FRACTION,
    MAX_METAMATH_PER_PARENT,
    MAX_SFT_BPE_TOKENS,
    _approved_metamath_arith_keys,
    analyze_python_synth_code,
    assistant_python_conciseness_ok,
    detect_in_function_runtime_bug,
    emit_qwen_sft_data_config,
    execute_tinygsm_solution,
    extract_prompt_example_harness,
    extract_python_unit_test_harness,
    has_comment_annotated_placeholder_stub,
    has_diverse_test_harness,
    is_docstring_only_prompt,
    is_trivial_constant_return_stub,
    is_unit_test_writing_prompt,
    keep_metamath_qwen_selected,
    metamath_hygiene_defect_reason,
    required_datapipe_val_buffer,
    sandbox_verify_python_snippet,
    tinygsm_hygiene_defect_reason,
    write_pinned_allowlist,
)
from scripts.data_v1_filters import problem_identity, sft_partition
from scripts.decontaminate import build_index, doc_hits
from scripts.prepare_data import build_config as prepare_data_build_config
from scripts.prepare_data import check_catalog as prepare_data_check_catalog
from scripts.sft_selected_roster import build_sft_roster, sft_roster_options
from scripts.sft_validation import match_validation
from tasks.common import load_hub_dataset
from tasks.eval_suite import extract_program, load_suite
from tasks.gsm8k import GSM8K
from tasks.magicoder import Magicoder
from tasks.mbpp import MBPP
from tasks.tinygsm import TinyGSM

SIMULATION_NOTICE = (
    "SIMULATED DRY-RUN (calibrated synthetic noise model — NOT realized live Qwen4-35B-A3B GPU output). "
    "Live Qwen scoring has NOT been executed; check gates must pass on live 4xH200 receipts before application."
)

# Line-by-line audited spotless non-MBPP clean_positive benchmark controls (0/100 defects;
# every row ALSO passes all general structural/behavioral checks: >=2-3 distinct prompt asserts/examples,
# >=2 distinct outputs, non-stub, non-docstring-only, boundary-safe, and mutation-killed).
# Note: used only to curate the frozen check benchmark; training filters remain general.
V5_AUDITED_SMOLTALK_CLEAN_POS_INDICES: frozenset[int] = frozenset({
    308, 942, 998, 1976, 2071, 2281, 2363, 2597, 2868, 3006,
    3758, 4305, 4788, 5025, 5354, 6123, 6261, 6993, 7072, 7346,
    7959, 8643, 8828, 10103, 10196, 11461, 11694, 11820, 12197, 12651,
    13055, 13361, 14150, 14614, 14630, 15448, 15748, 16298, 16684, 16707,
    17383, 17707, 17721, 17766, 17964, 18885, 19058, 19063, 19473, 20401,
})
V5_AUDITED_MAGICODER_CLEAN_POS_INDICES: frozenset[int] = frozenset({
    459, 1008, 1295, 1607, 1998, 2238, 2858, 3026, 3090,
    3415, 3449, 5716, 6278, 6313, 6366, 8816, 9353, 10813, 11712,
    12395, 12720, 13429, 13952, 16805, 17663, 17876, 18683, 19419,
    20492, 21066, 21154, 21193, 21318, 21524, 21824, 22612, 23108, 23851,
    23870, 24506, 25836, 27645, 27783, 28029, 31991, 33331, 33661, 33761,
    36456, 36713, 37236,
})


def _exec_snippet_worker(item: tuple[str, str]) -> tuple[str, bool]:
    key, code = item
    return key, sandbox_verify_python_snippet(code, timeout=3.0)


def _detect_bug_worker(item: tuple[str, str]) -> tuple[str, dict[str, Any] | None]:
    key, code = item
    return key, detect_in_function_runtime_bug(code, timeout=3.0)


def _exec_prompt_harness_worker(item: tuple[str, str, str]) -> tuple[str, bool]:
    key, code, harness = item
    res = execute_code(code.rstrip() + "\n\n" + harness + "\n", timeout=3.0)
    return key, bool(res.success and not res.timeout and not res.memory_exceeded)


def _has_pass_stub_def(code: str) -> bool:
    import ast as _ast
    try:
        tree = _ast.parse(code)
    except SyntaxError:
        return True
    for n in _ast.walk(tree):
        if isinstance(n, (_ast.FunctionDef, _ast.AsyncFunctionDef)):
            stmts = [
                s for s in n.body
                if not (isinstance(s, _ast.Expr) and isinstance(s.value, _ast.Constant) and isinstance(s.value.value, str))
            ]
            if not stmts or all(
                isinstance(s, _ast.Pass)
                or (isinstance(s, _ast.Expr) and isinstance(s.value, _ast.Constant) and s.value.value is Ellipsis)
                for s in stmts
            ):
                return True
    return False


def _is_clean_in_fn_bug(code: str, prompt: str, bug: dict[str, Any] | None) -> bool:
    """General deterministic filter for unambiguous in-function implementation bugs visible in `(problem, stripped_code)`.

    Excludes:
      - Prompt-assumed placeholder `pass`/`...` stub functions (e.g. `mag_18219`, `mag_37863`)
      - Caller-input-dependent regex `NoneType.group` misses
      - `inspect.getframeinfo`/`getsource`/`getsourcelines` calls that fail purely inside `exec('<cand>')`
      - `RecursionError` / `MemoryError` triggered purely by large top-level demo literals (`>=500` / `>=10,000`)
      - Top-level demo caller-type/arity mismatches (`dict` passed to attribute-access `opt`, `list` passed to
        `str` concat, prompt's own truncated example string missing a namedtuple field, or prompt-copied helper).
    Includes genuine in-function `TypeError`, `AttributeError`, `UnboundLocalError`, `RecursionError`,
    `MemoryError`, `ZeroDivisionError`, `re.error`, `ast.literal_eval` `SyntaxError`, and unpacking/substring `ValueError`.
    """
    if not bug:
        return False
    exc = bug.get("exc", "")
    msg = bug.get("msg", "")
    fn_name = bug.get("fn_name", "")
    if exc == "AttributeError" and "has no attribute 'group'" in msg:
        return False
    if _has_pass_stub_def(code):
        return False
    if any(k in code for k in ("inspect.getframeinfo", "inspect.getsource", "inspect.getsourcelines")):
        return False
    if fn_name and f"def {fn_name}(" in prompt and exc == "AttributeError" and "has no attribute 'value'" in msg:
        return False
    if exc == "TypeError" and "missing " in msg and "required positional argument" in msg:
        return False
    if exc == "TypeError" and 'can only concatenate str (not "list")' in msg:
        return False
    if exc == "AttributeError" and "'dict' object has no attribute" in msg:
        return False
    import ast as _ast
    try:
        tree = _ast.parse(code)
    except Exception:
        return False
    if exc in ("RecursionError", "MemoryError"):
        limit = 500 if exc == "RecursionError" else 10_000
        for node in tree.body:
            if not isinstance(node, (_ast.FunctionDef, _ast.AsyncFunctionDef, _ast.ClassDef)):
                for sub in _ast.walk(node):
                    if isinstance(sub, _ast.Constant) and type(sub.value) is int and sub.value >= limit:
                        return False
    if exc in (
        "TypeError",
        "AttributeError",
        "UnboundLocalError",
        "RecursionError",
        "MemoryError",
        "ZeroDivisionError",
        "error",  # re.error
    ):
        return True
    if exc == "SyntaxError" and "ast.literal_eval" in code:
        return True
    return exc == "ValueError" and ("too many values to unpack" in msg or "substring not found" in msg)


def _exec_tinygsm_worker(item: tuple[str, str]) -> tuple[str, str | None]:
    dk, resp = item
    val = execute_tinygsm_solution(resp, timeout=3.0)
    if val is None:
        return dk, None
    return dk, (str(val.numerator) if val.denominator == 1 else f"{val.numerator}/{val.denominator}")


def _prescan_raw_tinygsm_chunk(chunk: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Parallel full-shard prescan keeping every semantic reject, domain reject, proved-correct, and pi control."""
    from scripts.data_audit.qwen_sft_preflight import _unbound_pi_comparison
    from scripts.data_audit.qwen_tinygsm_check import SEMANTIC_REJECT_REASONS
    from scripts.data_audit.tinygsm_paid_domain import paid_domain_contradiction

    kept: list[dict[str, Any]] = []
    for doc in chunk:
        if sft_partition(doc) != "train":
            continue
        prompt = doc["messages"][0]["content"]
        resp = doc["messages"][1]["content"]
        question = (prompt[len(_TINY_PREFIX):] if prompt.startswith(_TINY_PREFIX) else prompt).strip()
        if not question or "def solution(" in question or "```python" in question:
            continue
        reason = tinygsm_reason(doc, include_parity=True)
        if reason is not None:
            if reason in SEMANTIC_REJECT_REASONS:
                kept.append(doc)
            continue
        if paid_domain_contradiction(question, resp) is not None:
            kept.append(doc)
            continue
        if _unbound_pi_comparison(question):
            kept.append(doc)
            continue
        if _is_natural_proved_correct(question, resp) is not None:
            kept.append(doc)
    return kept


def verify_roster_schema_integration(
    gsm_docs: list[dict[str, Any]],
    mbpp_docs: list[dict[str, Any]],
    tiny_docs: list[dict[str, Any]],
    *,
    mm_docs: list[dict[str, Any]] | None = None,
    smol_docs: list[dict[str, Any]] | None = None,
    mag_docs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """End-to-end integration test: compile_reviewed_sft_plan -> build_sft_roster -> match_validation(world_size=8).

    Builds real canonical SFT train.jsonl/val.jsonl + manifest.json files for all 6 SFT
    aliases in a temporary NANOCHAT_BASE_DIR using scarce `val_fraction=0.0` (1 val row each) on
    `final_gsm8k`/`final_mbpp` and `val_fraction=0.003` (multi-row val.jsonl) on the 4 large
    oversupplied pools, verifying that both `scripts.sft_selected_roster.build_sft_roster` and
    `scripts.sft_validation.match_validation(..., world_size=8)` pass cleanly with zero dropped
    sources. Also verifies that 1-row-per-alias (6 total val rows) fails loudly under `world_size=8`.
    """
    import argparse

    prev_env = os.environ.get("NANOCHAT_BASE_DIR")
    with tempfile.TemporaryDirectory() as tmpdir:
        base = Path(tmpdir)
        os.environ["NANOCHAT_BASE_DIR"] = str(base)
        try:
            # Mirror val_fraction policy: 1 val row on scarce native pools, >=8 total across large pools
            sample_sources: dict[str, tuple[list[dict[str, Any]], list[dict[str, Any]], float]] = {
                "final_gsm8k": (gsm_docs[:8], gsm_docs[8:9], 0.0),
                "final_mbpp": (mbpp_docs[:4], mbpp_docs[4:5], 0.0),
                "final_tinygsm_qwen": (tiny_docs[:10], tiny_docs[10:20], DEFAULT_OVERSUPPLIED_SFT_VAL_FRACTION),
            }
            extra_sft: list[tuple[str, int, dict[str, Any]]] = []
            alias_map = {
                "gsm8k": "final_gsm8k",
                "mbpp": "final_mbpp",
                "tinygsm": "final_tinygsm_qwen",
            }
            mix_parts = ["final_gsm8k:2", "final_mbpp:2", "final_tinygsm_qwen:@10"]
            if mm_docs and len(mm_docs) >= 12:
                sample_sources["final_metamath_arith"] = (mm_docs[:6], mm_docs[6:12], DEFAULT_OVERSUPPLIED_SFT_VAL_FRACTION)
                alias_map["metamath_arith"] = "final_metamath_arith"
                extra_sft.extend(("metamath_arith", i, d) for i, d in enumerate(mm_docs[:6]))
                mix_parts.append("final_metamath_arith:@6")
            if smol_docs and len(smol_docs) >= 12:
                sample_sources["final_smoltalk_py_qwen"] = (smol_docs[:6], smol_docs[6:12], DEFAULT_OVERSUPPLIED_SFT_VAL_FRACTION)
                alias_map["smoltalk_py"] = "final_smoltalk_py_qwen"
                extra_sft.extend(("smoltalk_py", i, d) for i, d in enumerate(smol_docs[:6]))
                mix_parts.append("final_smoltalk_py_qwen:@6")
            if mag_docs and len(mag_docs) >= 8:
                sample_sources["final_magicoder_py_qwen"] = (mag_docs[:4], mag_docs[4:8], DEFAULT_OVERSUPPLIED_SFT_VAL_FRACTION)
                alias_map["magicoder_py"] = "final_magicoder_py_qwen"
                extra_sft.extend(("magicoder_py", i, d) for i, d in enumerate(mag_docs[:4]))
                mix_parts.append("final_magicoder_py_qwen:@4")

            fingerprints: dict[str, str] = {}
            alias_key_to_ordinal: dict[str, dict[str, int]] = {}
            total_val_rows = 0
            for alias, (tr_docs, va_docs, vfrac) in sample_sources.items():
                sdir = base / "data" / "sft" / alias
                sdir.mkdir(parents=True, exist_ok=True)
                tr_path = sdir / "train.jsonl"
                va_path = sdir / "val.jsonl"
                tr_path.write_text("".join(json.dumps(d) + "\n" for d in tr_docs), encoding="utf-8")
                va_path.write_text("".join(json.dumps(d) + "\n" for d in va_docs), encoding="utf-8")
                total_val_rows += len(va_docs)
                outputs = [
                    {"file": "train.jsonl", "bytes": tr_path.stat().st_size, "content_sha256": content_sha256(str(tr_path))},
                    {"file": "val.jsonl", "bytes": va_path.stat().st_size, "content_sha256": content_sha256(str(va_path))},
                ]
                spec = {"registry": alias, "val_fraction": vfrac}
                fp = sha256(
                    json.dumps(
                        {"spec": spec, "version": PIPELINE_VERSION, "outputs": [(o["file"], o["content_sha256"]) for o in outputs]},
                        sort_keys=True,
                    ).encode("utf-8")
                ).hexdigest()
                manifest = {
                    "name": alias,
                    "kind": "sft",
                    "pipeline_version": PIPELINE_VERSION,
                    "spec": spec,
                    "outputs": outputs,
                    "fingerprint": fp,
                }
                (sdir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
                fingerprints[alias] = fp
                alias_key_to_ordinal[alias] = {doc_key(d): i for i, d in enumerate(tr_docs)}

            ordered = build_coverage_first_sft_order(
                sample_sources["final_gsm8k"][0],
                sample_sources["final_mbpp"][0],
                sample_sources["final_tinygsm_qwen"][0],
                gsm_repeats=2,
                mbpp_repeats=2,
                extra_sft_docs=extra_sft or None,
                seed=42,
            )
            roster = compile_reviewed_sft_plan(
                ordered,
                alias_map,
                fingerprints,
                alias_key_to_ordinal=alias_key_to_ordinal,
            )
            rpath = base / "v4_sft_roster.json"
            rmeta = write_reviewed_sft_roster(rpath, roster)
            cli_opts = sft_roster_options(argparse.Namespace(sft_roster=str(rpath), sft_roster_sha256=rmeta["sha256"]))
            mixture = ",".join(mix_parts)
            dataset, val_mix, desc = build_sft_roster(mixture, **cli_opts)
            matched_val, val_source_rows, no_holdout_rows = match_validation(
                dataset, val_mix, view=None, world_size=8,
            )
            # Negative regression check: 1 val row per alias (6 total) must fail under world_size=8.
            from tasks.common import TaskMixture
            from tasks.customjson import CustomJSON
            one_row_val_tasks = []
            for alias in sorted(sample_sources.keys()):
                sdir = base / "data" / "sft" / alias
                one_p = sdir / "val_one.jsonl"
                one_p.write_text(json.dumps(sample_sources[alias][1][0]) + "\n", encoding="utf-8")
                one_row_val_tasks.append(CustomJSON(filepath=str(one_p)))
            six_row_rejected = False
            try:
                match_validation(dataset, TaskMixture(one_row_val_tasks), view=None, world_size=8)
            except ValueError:
                six_row_rejected = True
            return {
                "passed": (
                    len(dataset) == len(ordered)
                    and len(val_mix) == total_val_rows
                    and len(matched_val) >= 8
                    and no_holdout_rows == 0
                    and six_row_rejected
                    and set(val_source_rows.keys()) == set(sample_sources.keys())
                    and set(roster.keys()) == {"schema_version", "source_fingerprints", "rows"}
                    and all(len(r) == 3 and type(r[1]) is int for r in roster["rows"])
                ),
                "aliases_verified": sorted(sample_sources.keys()),
                "resolved_occurrences": len(dataset),
                "resolved_val_examples": len(val_mix),
                "match_validation_world_size_8_passed": len(matched_val) >= 8 and no_holdout_rows == 0,
                "match_validation_six_row_fails_loudly": six_row_rejected,
                "match_validation_total_rows": len(matched_val),
                "match_validation_source_rows": dict(val_source_rows),
                "match_validation_no_holdout_rows": no_holdout_rows,
                "description": desc,
                "roster_sha256": rmeta["sha256"],
            }
        finally:
            if prev_env is None:
                os.environ.pop("NANOCHAT_BASE_DIR", None)
            else:
                os.environ["NANOCHAT_BASE_DIR"] = prev_env


def audit_pt_filters_live(
    base_dir: Path, tokenizer: Any
) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Run the deterministic PT cleanup filters on real cached shards.

    Also returns sampled clean FineMath CHECKED_ARITHMETIC docs, sampled clean FineMath
    COMPLEMENT docs, and sampled FineWeb docs for Lanes 3 & 4 check benchmarks & simulated replays.
    """
    # 1. FineMath 64-shard UNBIASED multi-row-group sample (5 evenly-spaced RGs x 40 = 200 docs/shard = 12,800 docs)
    fm_files = sorted((base_dir / "raw/HuggingFaceTB--finemath/finemath-4plus/train").glob("*.parquet"))
    fm_tier = Counter()
    fm_junk_by_reason: dict[str, Counter] = {"CHECKED_ARITHMETIC": Counter(), "COMPLEMENT": Counter()}
    fm_bpe_raw = Counter()
    fm_bpe_clean = Counter()
    fm_bpe_junk: dict[str, Counter] = {"CHECKED_ARITHMETIC": Counter(), "COMPLEMENT": Counter()}
    fm_arith_clean = Counter()
    fm_recovered_16k_65k = Counter()
    fm_recovered_16k_65k_bpe = Counter()
    fm_total_rows = 0
    fm_sampled = 0
    fm_checked_clean_samples: list[dict[str, Any]] = []
    fm_comp_clean_samples: list[dict[str, Any]] = []
    fm_3p5k_prompt_bpes: list[int] = []
    fm_3p5k_windowed_count = 0
    fm_comp_3p5k_prompt_bpes: list[int] = []
    fm_comp_3p5k_windowed_count = 0
    for si, fpath in enumerate(fm_files):
        pf = pq.ParquetFile(fpath, memory_map=False)
        fm_total_rows += pf.metadata.num_rows
        n_rgs = pf.num_row_groups
        rg_idxs = sorted({int(i * n_rgs / 5) for i in range(5)})
        for rgi in rg_idxs:
            tbl = pf.read_row_group(rgi, columns=["text", "url", "int_score"])
            texts = tbl["text"].to_pylist()
            urls = tbl["url"].to_pylist()
            scores = tbl["int_score"].to_pylist()
            step = max(1, len(texts) // 40)
            for loc_i in range(0, len(texts), step)[:40]:
                text = texts[loc_i]
                fm_sampled += 1
                tier = classify_finemath(text, {"text": text})
                fm_tier[tier.name] += 1
                bpe = len(tokenizer.encode(text))
                fm_bpe_raw[tier.name] += bpe
                if tier in (FineMathTier.CHECKED_ARITHMETIC, FineMathTier.COMPLEMENT):
                    reason = finemath_content_junk_reason(text)
                    if reason is not None:
                        fm_junk_by_reason[tier.name][reason] += 1
                        fm_bpe_junk[tier.name][reason] += bpe
                    else:
                        fm_bpe_clean[tier.name] += bpe
                        if bpe > 16_384:
                            fm_recovered_16k_65k[tier.name] += 1
                            fm_recovered_16k_65k_bpe[tier.name] += bpe
                        if ARITHMETIC_EQUATION_RE.search(text):
                            fm_arith_clean[tier.name] += 1
                        if tier == FineMathTier.CHECKED_ARITHMETIC:
                            _, was_win = build_bounded_finemath_excerpt(text)
                            if was_win:
                                fm_3p5k_windowed_count += 1
                            p_bpe = len(tokenizer.encode(make_finemath_prompt(text)))
                            fm_3p5k_prompt_bpes.append(p_bpe)
                            fm_checked_clean_samples.append({
                                "doc_id": f"fm_s{si:02d}_rg{rgi}_i{loc_i}",
                                "text": text,
                                "url": urls[loc_i] or "",
                                "int_score": int(scores[loc_i] or 4),
                                "bpe": bpe,
                                "windowed": was_win,
                            })
                        else:
                            _, was_win = build_bounded_finemath_excerpt(text)
                            if was_win:
                                fm_comp_3p5k_windowed_count += 1
                            p_bpe = len(tokenizer.encode(make_finemath_complement_prompt(text)))
                            fm_comp_3p5k_prompt_bpes.append(p_bpe)
                            fm_comp_clean_samples.append({
                                "doc_id": f"fmc_s{si:02d}_rg{rgi}_i{loc_i}",
                                "text": text,
                                "url": urls[loc_i] or "",
                                "int_score": int(scores[loc_i] or 4),
                                "bpe": bpe,
                                "windowed": was_win,
                            })
    fm_scale = fm_total_rows / max(1, fm_sampled)
    fm_clean_docs = {
        k: fm_tier[k] - sum(fm_junk_by_reason[k].values())
        for k in ("CHECKED_ARITHMETIC", "COMPLEMENT")
    }
    fm_3p5k_prompt_bpes.sort()
    fm_n_p = max(1, len(fm_3p5k_prompt_bpes))
    fm_comp_3p5k_prompt_bpes.sort()
    fm_comp_n_p = max(1, len(fm_comp_3p5k_prompt_bpes))

    # 1b. Large-scale >=25,000-doc 64-shard 0-FLOP FP audit (fast text-only scan across all 64 shards)
    v8_new_rules = {
        "metanumbers_farm",
        "jiskha_similar_dump",
        "fake_author_seo",
        "non_english_cyrillic",
        "non_english_latin",
        "cloudflare_captcha",
        "paywall_preview",
        "chatgpt_prompt_leak",
        "lorem_ipsum",
        "serp_web_prefix_spam",
        "search_filter_dir",
        "algebra_pagination_dump",
        "scraper_numeric_tags",
        "bioprofe_stripped_eq",
    }
    fp_comp_scanned = 0
    fp_rule_hits = Counter()
    fp_edu_scanned = 0
    fp_edu_hits = Counter()
    fp_ru_scribd_scanned = 0
    fp_ru_scribd_hits = Counter()
    fp_docplayer_scanned = 0
    fp_docplayer_hits = Counter()
    for fpath in fm_files:
        pf = pq.ParquetFile(fpath, memory_map=False)
        n_rgs = pf.num_row_groups
        rg_idxs = sorted({int(i * n_rgs / 8) for i in range(8)})
        for rgi in rg_idxs:
            tbl = pf.read_row_group(rgi, columns=["text", "url"])
            texts = tbl["text"].to_pylist()
            urls = tbl["url"].to_pylist()
            step = max(1, len(texts) // 60)
            for loc_i in range(0, len(texts), step)[:60]:
                text = texts[loc_i]
                url = urls[loc_i] or ""
                tier = classify_finemath(text, {"text": text})
                if tier != FineMathTier.COMPLEMENT:
                    continue
                fp_comp_scanned += 1
                reason = finemath_content_junk_reason(text)
                if reason is not None:
                    fp_rule_hits[reason] += 1
                host = extract_host(url)
                if host.endswith(".edu"):
                    fp_edu_scanned += 1
                    if reason is not None:
                        fp_edu_hits[f"{reason}:{host}"] += 1
                if host == "ru.scribd.com":
                    fp_ru_scribd_scanned += 1
                    if reason is not None:
                        fp_ru_scribd_hits[reason] += 1
                if host == "docplayer.net":
                    fp_docplayer_scanned += 1
                    if reason is not None:
                        fp_docplayer_hits[reason] += 1

    finemath_report = {
        "sampling_method": "unbiased_multi_row_group_5rgs_per_shard",
        "shards_scanned": len(fm_files),
        "total_rows": fm_total_rows,
        "sampled_rows": fm_sampled,
        "scale": round(fm_scale, 4),
        "tiers": dict(fm_tier),
        "purged_docs_by_reason": {k: dict(v) for k, v in fm_junk_by_reason.items()},
        "purged_bpe_pct_by_reason": {
            k: {r: round(100.0 * b / max(1, fm_bpe_raw[k]), 2) for r, b in v.items()}
            for k, v in fm_bpe_junk.items()
        },
        "total_purged_bpe_pct": {
            k: round(100.0 * sum(fm_bpe_junk[k].values()) / max(1, fm_bpe_raw[k]), 2)
            for k in ("CHECKED_ARITHMETIC", "COMPLEMENT")
        },
        "total_purged_doc_pct": {
            k: round(100.0 * sum(fm_junk_by_reason[k].values()) / max(1, fm_tier[k]), 2)
            for k in ("CHECKED_ARITHMETIC", "COMPLEMENT")
        },
        "recovered_16k_to_65k_textbook_docs": dict(fm_recovered_16k_65k),
        "projected_recovered_16k_to_65k_bpe_billions": {
            k: round(fm_recovered_16k_65k_bpe[k] * fm_scale / 1e9, 4)
            for k in ("CHECKED_ARITHMETIC", "COMPLEMENT")
        },
        "clean_kept_docs": fm_clean_docs,
        "mean_clean_bpe_per_doc": {
            k: round(fm_bpe_clean[k] / max(1, fm_clean_docs[k]), 2)
            for k in ("CHECKED_ARITHMETIC", "COMPLEMENT")
        },
        "projected_clean_docs": {
            k: int(round(fm_clean_docs[k] * fm_scale))
            for k in ("CHECKED_ARITHMETIC", "COMPLEMENT")
        },
        "projected_raw_bpe_billions": {k: round(fm_bpe_raw[k] * fm_scale / 1e9, 4) for k in ("CHECKED_ARITHMETIC", "COMPLEMENT")},
        "projected_clean_bpe_billions": {k: round(fm_bpe_clean[k] * fm_scale / 1e9, 4) for k in ("CHECKED_ARITHMETIC", "COMPLEMENT")},
        "clean_arith_doc_rate_pct": {k: round(100.0 * fm_arith_clean[k] / max(1, fm_clean_docs[k]), 2) for k in ("CHECKED_ARITHMETIC", "COMPLEMENT")},
        "checked_clean_3p5k_hmt_prompt_bpe": {
            "mean": round(sum(fm_3p5k_prompt_bpes) / fm_n_p, 1),
            "p50": fm_3p5k_prompt_bpes[len(fm_3p5k_prompt_bpes) // 2] if fm_3p5k_prompt_bpes else 0,
            "p95": fm_3p5k_prompt_bpes[int(0.95 * (len(fm_3p5k_prompt_bpes) - 1))] if fm_3p5k_prompt_bpes else 0,
            "max": fm_3p5k_prompt_bpes[-1] if fm_3p5k_prompt_bpes else 0,
            "windowed_gt3500c_pct": round(100.0 * fm_3p5k_windowed_count / fm_n_p, 1),
        },
        "complement_clean_3p5k_hmt_prompt_bpe": {
            "mean": round(sum(fm_comp_3p5k_prompt_bpes) / fm_comp_n_p, 1),
            "p50": fm_comp_3p5k_prompt_bpes[len(fm_comp_3p5k_prompt_bpes) // 2] if fm_comp_3p5k_prompt_bpes else 0,
            "p95": fm_comp_3p5k_prompt_bpes[int(0.95 * (len(fm_comp_3p5k_prompt_bpes) - 1))] if fm_comp_3p5k_prompt_bpes else 0,
            "max": fm_comp_3p5k_prompt_bpes[-1] if fm_comp_3p5k_prompt_bpes else 0,
            "windowed_gt3500c_pct": round(100.0 * fm_comp_3p5k_windowed_count / fm_comp_n_p, 1),
        },
        "v8_0flop_large_scale_64shard_fp_audit": {
            "complement_eligible_docs_scanned": fp_comp_scanned,
            "total_hits_all_rules": sum(fp_rule_hits.values()),
            "hits_by_rule": dict(fp_rule_hits),
            "v8_new_rules_total_hits": sum(cnt for r, cnt in fp_rule_hits.items() if r in v8_new_rules),
            "edu_docs_scanned": fp_edu_scanned,
            "edu_hits_by_rule_and_host": dict(fp_edu_hits),
            "ru_scribd_docs_scanned": fp_ru_scribd_scanned,
            "ru_scribd_hits_by_rule": dict(fp_ru_scribd_hits),
            "docplayer_docs_scanned": fp_docplayer_scanned,
            "docplayer_hits_by_rule": dict(fp_docplayer_hits),
        },
    }

    # 2. CodeParrot 10-shard stratified >=25,000-compiling-doc FP audit (1/15 row groups)
    cp_files = sorted((base_dir / "raw/codeparrot--codeparrot-clean/default/train").glob("*.parquet"))
    cp_st = Counter()
    cp_bloat = Counter()
    cp_bpe_whole = 0
    cp_bpe_clean = 0
    cp_bpe_bloat = Counter()
    cp_total_rows = 0
    cp_sampled = 0
    v8p1_cp_rules = (
        "autogen_v9",
        "alembic_sqlalchemy_mig",
        "license_only_stub",
        "openerp_manifest",
        "django_locale",
    )
    cp_v8p1_samples: dict[str, list[str]] = {r: [] for r in v8p1_cp_rules}
    for fpath in cp_files:
        pf = pq.ParquetFile(fpath, memory_map=False)
        cp_total_rows += pf.metadata.num_rows
        for rg_i in range(0, pf.num_row_groups, 15):
            for text in pf.read_row_group(rg_i, columns=["content"]).column(0).to_pylist():
                cp_sampled += 1
                st = classify_codeparrot(text, {"content": text})
                cp_st[st.name] += 1
                if st in (CodeParrotStatus.COMPILES, CodeParrotStatus.RESOURCE_ABSTENTION):
                    bpe = len(tokenizer.encode(text))
                    cp_bpe_whole += bpe
                    br = codeparrot_bloat_reason(text)
                    if br is not None:
                        cp_bloat[br] += 1
                        cp_bpe_bloat[br] += bpe
                        if br in cp_v8p1_samples and len(cp_v8p1_samples[br]) < 3:
                            first_lines = " | ".join(
                                ln.strip() for ln in text.splitlines()[:4] if ln.strip()
                            )[:200]
                            cp_v8p1_samples[br].append(first_lines)
                    else:
                        cp_bpe_clean += bpe
    cp_scale = cp_total_rows / max(1, cp_sampled)
    cp_compiling_scanned = cp_st["COMPILES"] + cp_st["RESOURCE_ABSTENTION"]
    cp_proj_clean_bpe_b = round(cp_bpe_clean * cp_scale / 1e9, 4)
    cp_target_32pct_bpe = int(round(0.32 * 7294 * 512 * 1024))
    cp_clean_headroom = round((cp_bpe_clean * cp_scale) / cp_target_32pct_bpe, 2)
    if cp_compiling_scanned < 25_000:
        raise RuntimeError(f"CodeParrot v8.1 FP audit scanned only {cp_compiling_scanned} compiling docs (<25,000)")
    if cp_clean_headroom < 1.40:
        raise RuntimeError(f"CodeParrot v8.1 clean BPE headroom dropped below 1.40x: {cp_clean_headroom}x")
    codeparrot_report = {
        "sampling_method": "uniform_10shard_every_15th_rg_ge25k_compiling_docs",
        "shards_scanned": len(cp_files),
        "total_rows": cp_total_rows,
        "sampled_rows": cp_sampled,
        "compiling_or_abstained_docs_scanned": cp_compiling_scanned,
        "scale": round(cp_scale, 4),
        "status": dict(cp_st),
        "purged_docs_by_reason": dict(cp_bloat),
        "purged_bpe_pct_of_whole": {k: round(100.0 * v / max(1, cp_bpe_whole), 2) for k, v in cp_bpe_bloat.items()},
        "v8p1_surgical_5_rules_hits": {r: int(cp_bloat.get(r, 0)) for r in v8p1_cp_rules},
        "v8p1_surgical_5_rules_total_hits": sum(int(cp_bloat.get(r, 0)) for r in v8p1_cp_rules),
        "v8p1_surgical_5_rules_bpe_pct_of_whole": round(
            100.0 * sum(cp_bpe_bloat.get(r, 0) for r in v8p1_cp_rules) / max(1, cp_bpe_whole), 2
        ),
        "v8p1_surgical_5_rules_sampled_headers": cp_v8p1_samples,
        "total_purged_bpe_pct": round(100.0 * (cp_bpe_whole - cp_bpe_clean) / max(1, cp_bpe_whole), 2),
        "projected_whole_bpe_billions": round(cp_bpe_whole * cp_scale / 1e9, 4),
        "projected_clean_bpe_billions": cp_proj_clean_bpe_b,
        "target_32pct_pt_bpe_tokens": cp_target_32pct_bpe,
        "clean_bpe_headroom_vs_32pct_target": cp_clean_headroom,
        "headroom_ge_1p40x_and_1p25x_verified": cp_clean_headroom >= 1.40,
    }

    # 3. FineWeb 4 cached shards — unbiased multi-row-group sampling (10 evenly-spaced RGs x 300 = 3,000/shard = 12,000)
    fw_files = sorted((base_dir / "raw/HuggingFaceFW--fineweb/sample-10BT/train").glob("*.parquet"))
    fw_total_rows = 0
    fw_sampled = 0
    fw_bpe = 0
    fw_hf = 0
    fw_arith = 0
    fw_noise_samples: list[dict[str, Any]] = []
    for fpath in fw_files:
        pf = pq.ParquetFile(fpath, memory_map=False)
        fw_total_rows += pf.metadata.num_rows
        n_rgs = pf.num_row_groups
        rg_idxs = sorted({int(i * n_rgs / 10) for i in range(10)})
        for rgi in rg_idxs:
            rows = pf.read_row_group(rgi, columns=["text", "token_count"]).to_pylist()
            step = max(1, len(rows) // 300)
            for row in rows[::step][:300]:
                fw_sampled += 1
                text = row["text"]
                fw_bpe += len(tokenizer.encode(text))
                fw_hf += int(row.get("token_count") or 0)
                if ARITHMETIC_EQUATION_RE.search(text):
                    fw_arith += 1
                if len(fw_noise_samples) < 200 and 150 <= len(text) <= 2500 and "=" not in text:
                    fw_noise_samples.append({"text": text})
    bpe_per_shard = (fw_bpe / max(1, fw_sampled)) * (fw_total_rows / max(1, len(fw_files)))
    fineweb_report = {
        "sampling_method": "unbiased_multi_row_group_10rgs_per_shard",
        "cached_shards_scanned": len(fw_files),
        "total_rows_cached_shards": fw_total_rows,
        "sampled_rows": fw_sampled,
        "mean_bpe_per_doc": round(fw_bpe / max(1, fw_sampled), 2),
        "bpe_per_shard_billions_est": round(bpe_per_shard / 1e9, 4),
        "projected_15shard_raw_bpe_billions": round(15 * bpe_per_shard / 1e9, 4),
        "bpe_to_hf_token_ratio": round(fw_bpe / max(1, fw_hf), 4),
        "arith_doc_rate_pct": round(100.0 * fw_arith / max(1, fw_sampled), 3),
        "uncached_shards_pending_verification": "shards 4-14 (11 shards not downloaded locally)",
    }

    return {
        "finemath_64shard_actual_v8": finemath_report,
        "codeparrot_10shard_actual_v8p1": codeparrot_report,
        "fineweb_4shard_unbiased_multi_rg": fineweb_report,
    }, fm_checked_clean_samples, fm_comp_clean_samples, fw_noise_samples


def verify_finemath_complement_sharded_fast_runner_roundtrip(sample_docs: list[tuple[str, str]]) -> dict[str, Any]:
    """Live mock-HTTP round-trip proving sharded Lane 4 queues run sequentially through `qwen_fast_runner.py`
    with `--structured-json` and merge cleanly via `load_finemath_replies_from_receipt([r0, r1, ...])`.
    """
    from scripts.data_audit import qwen_fast_runner as runner
    from tests.test_qwen_fast_runner import (
        CHECKPOINT,
        FM_AUDIT_REPLY,
        REVISION,
        make_reply,
        mock_vllm_servers,
    )

    items = sample_docs[:12]
    with tempfile.TemporaryDirectory() as tmp:
        qdir = Path(tmp) / "l4_shards"
        manifest = write_finemath_complement_sharded_queues(items, qdir, num_shards=4)
        receipt_paths: list[Path] = []
        observed_flags: list[tuple[bool, str]] = []

        def gen(_idx, body):
            observed_flags.append((
                bool(body["chat_template_kwargs"]["enable_thinking"]),
                str((body.get("response_format") or {}).get("json_schema", {}).get("name", "")),
            ))
            return make_reply(body["request_id"], FM_AUDIT_REPLY, completion=14, reasoning=0)

        with mock_vllm_servers(1, generate=gen) as (endpoints, _obs, _srvs):
            for s_entry in manifest["shards"]:
                rpath = Path(tmp) / f"l4_receipt_{s_entry['shard_index']:02d}.jsonl"
                argv = [
                    "--queue", s_entry["path"],
                    "--queue-sha256", s_entry["queue_sha256"],
                    "--receipt", str(rpath),
                    "--schema", runner.SCHEMA,
                    "--checkpoint", CHECKPOINT,
                    "--revision", REVISION,
                    "--endpoint", endpoints[0],
                    "--concurrency", "4",
                    "--fsync-batch-size", "4",
                    "--structured-json",
                    "--max-prompt-tokens", str(s_entry["max_prompt_tokens_total"]),
                    "--max-completion-tokens", str(s_entry["max_completion_tokens_total"]),
                    "--wall-seconds", "15",
                    "--request-timeout-seconds", "5",
                    "--progress-interval-seconds", "0",
                ]
                rc = runner.main(argv)
                if rc != 0:
                    raise RuntimeError(f"Lane 4 sharded fast_runner failed on shard {s_entry['shard_index']} (rc={rc})")
                receipt_paths.append(rpath)

        merged_replies, merged_usage = load_finemath_replies_from_receipt(receipt_paths)
        return {
            "passed": (
                manifest["num_shards"] == 4
                and merged_usage["receipt_files_merged"] == 4
                and merged_usage["scored"] == len(items)
                and merged_usage["unusable"] == 0
                and merged_usage["finish_reason_stop_rate"] == 1.0
                and merged_usage["c_data_flops"] > 0
                and len(merged_replies) == len(items)
                and all(f == (False, "cs433_finemath_audit_v1") for f in observed_flags)
            ),
            "num_shards": manifest["num_shards"],
            "receipt_files_merged": merged_usage["receipt_files_merged"],
            "scored": merged_usage["scored"],
            "unusable": merged_usage["unusable"],
            "finish_reason_stop_rate": merged_usage["finish_reason_stop_rate"],
            "enable_thinking_false_and_structured_json_verified": all(
                f == (False, "cs433_finemath_audit_v1") for f in observed_flags
            ),
            "c_data_flops_sample": merged_usage["c_data_flops"],
        }


def verify_finemath_worker_nothink_roundtrip() -> dict[str, Any]:
    """Live mock-HTTP round-trip proving `qwen_selection_worker.py` runs `finemath_audit` with `enable_thinking=False`
    and `reasoning_tokens=None` cleanly without failing `missing_reasoning_usage`.
    """
    from scripts.data_audit import qwen_selection_worker as worker
    from tests.test_qwen_selection_worker import CHECKPOINT, REVISION, replicas
    from tests.test_qwen_selection_worker import reply as worker_reply

    with tempfile.TemporaryDirectory() as tmp:
        qpath = Path(tmp) / "fm_nothink.jsonl"
        rpath = Path(tmp) / "fm_nothink_receipt.jsonl"
        qmeta = write_finemath_worker_queue(
            [
                ("fm_nt_1", "Because 12 + 8 = 20, the sum is 20."),
                ("fm_nt_2", "Buy discount shoes! Click here! 1 + 1 = 2."),
            ],
            qpath,
            max_prompt_tokens=3072,
            max_completion_tokens=96,
            enable_thinking=False,
        )
        answers = [
            json.dumps({"status": "scored", "answers_asked_question": "yes", "reasoning_valid": "valid", "educational_substance": "high"}),
            json.dumps({"status": "scored", "answers_asked_question": "no", "reasoning_valid": "flawed", "educational_substance": "low"}),
        ]
        observed_flags: list[tuple[bool, bool]] = []

        def gen(idx, req):
            observed_flags.append((
                bool(req["chat_template_kwargs"]["enable_thinking"]),
                bool(req.get("include_reasoning", True)),
            ))
            rep = worker_reply(req["request_id"], answers[idx % len(answers)], completion=24, reasoning=0)
            rep["usage"].pop("completion_tokens_details", None)
            return rep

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
            rc = worker.main(argv)
        parsed, usage = load_finemath_replies_from_receipt(rpath)
        return {
            "passed": (
                rc == 0
                and usage["scored"] == 2
                and usage["unusable"] == 0
                and all(f == (False, False) for f in observed_flags)
                and parsed.get("fm_nt_1", {}).get("educational_substance") == "high"
                and parsed.get("fm_nt_2", {}).get("educational_substance") == "low"
                and usage["c_data_flops"] > 0
            ),
            "exit_code": rc,
            "scored": usage["scored"],
            "unusable": usage["unusable"],
            "enable_thinking_and_include_reasoning_all_false": all(f == (False, False) for f in observed_flags),
            "c_data_flops_sample": usage["c_data_flops"],
        }


def verify_metamath_worker_nothink_roundtrip(sample_cases: list[dict[str, Any]]) -> dict[str, Any]:
    """Live mock-HTTP round-trip proving untouched `qwen_selection_worker.py` runs Lane 5 MetaMathQA queues
    (`type='finemath_audit'`, `mode='finemath-prepack-semantic-audit-v1'`, `mm:` IDs) with `enable_thinking=False`.
    """
    from scripts.data_audit import qwen_selection_worker as worker
    from tests.test_qwen_selection_worker import CHECKPOINT, REVISION, replicas
    from tests.test_qwen_selection_worker import reply as worker_reply

    chosen = sample_cases[:4]
    with tempfile.TemporaryDirectory() as tmp:
        qpath = Path(tmp) / "mm_nothink.jsonl"
        rpath = Path(tmp) / "mm_nothink_receipt.jsonl"
        qmeta = write_metamath_worker_queue(
            [
                {
                    "id": c["case_id"],
                    "rtype": c["rtype"],
                    "original_question": c.get("parent_question", ""),
                    "query": c["query"],
                    "response": c["response"],
                }
                for c in chosen
            ],
            qpath,
            max_prompt_tokens=2048,
            max_completion_tokens=96,
            enable_thinking=False,
        )
        observed_flags: list[tuple[bool, bool]] = []
        expected_by_id = {c["case_id"]: c["expected_decision"] for c in chosen}
        q_rows = [json.loads(ln) for ln in qpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
        expected_by_prompt = {row["prompt"]: expected_by_id[row["id"]] for row in q_rows}

        def gen(idx, req):
            observed_flags.append((
                bool(req["chat_template_kwargs"]["enable_thinking"]),
                bool(req.get("include_reasoning", True)),
            ))
            prompt_txt = req["messages"][-1]["content"] if req.get("messages") else ""
            exp = expected_by_prompt[prompt_txt]
            if exp == "admit":
                ans = json.dumps({
                    "status": "scored",
                    "answers_asked_question": "yes",
                    "reasoning_valid": "valid",
                    "educational_substance": "high",
                })
            else:
                ans = json.dumps({
                    "status": "scored",
                    "answers_asked_question": "no",
                    "reasoning_valid": "flawed",
                    "educational_substance": "low",
                })
            rep = worker_reply(req["request_id"], ans, completion=24, reasoning=0)
            rep["usage"].pop("completion_tokens_details", None)
            return rep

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
            rc = worker.main(argv)
        parsed, usage = load_metamath_replies_from_receipt(rpath)
        verdicts_ok = all(
            (parsed.get(c["case_id"], {}).get("educational_substance") == ("high" if c["expected_decision"] == "admit" else "low"))
            for c in chosen
        )
        return {
            "passed": (
                rc == 0
                and usage["scored"] == len(chosen)
                and usage["unusable"] == 0
                and all(f == (False, False) for f in observed_flags)
                and verdicts_ok
                and usage["c_data_flops"] > 0
            ),
            "exit_code": rc,
            "scored": usage["scored"],
            "unusable": usage["unusable"],
            "enable_thinking_and_include_reasoning_all_false": all(f == (False, False) for f in observed_flags),
            "c_data_flops_sample": usage["c_data_flops"],
        }


def verify_qwen_prepack_cli_streaming_e2e(base_dir: Path) -> dict[str, Any]:
    """End-to-end mock-HTTP verification of `scripts/data_audit/qwen_prepack_cli.py`:
    `emit-check` + streaming `emit-queues` (Lane 4 2-shard + pilot + metadata, Lane 5) ->
    `qwen_fast_runner` mock HTTP -> `compile` -> §7 `prepare_data.build_config` + `check_catalog`.
    """
    from scripts.data_audit import qwen_fast_runner as fast_runner
    from scripts.data_audit import qwen_prepack_cli as cli
    from tests.test_qwen_fast_runner import (
        CHECKPOINT,
        REVISION,
        make_reply,
        mock_vllm_servers,
    )

    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        check_dir = work / "checks"
        queue_dir = work / "queues"
        rec_dir = work / "receipts"
        out_dir = work / "compiled"
        rec_dir.mkdir(parents=True, exist_ok=True)

        # 1. emit-check for Lane 5 metamath (real live 200-case benchmark + worker queues)
        rc_ec = cli.main([
            "emit-check",
            "--lane", "metamath",
            "--out-dir", str(check_dir),
            "--base-dir", str(base_dir),
        ])
        if rc_ec != 0:
            raise RuntimeError(f"qwen_prepack_cli emit-check failed with rc={rc_ec}")

        mm_bench_path = check_dir / "metamath_check.json"
        mm_check_q = check_dir / "metamath_check_think_false.jsonl"
        mm_bench_data = json.loads(mm_bench_path.read_text(encoding="utf-8"))
        mm_expected = {c["case_id"]: c["expected_decision"] for c in mm_bench_data["cases"]}

        # 2. Streaming Lane 4 (2-shard 20-doc draw + 6-doc pilot) & Lane 5 emit-queues (600-candidate subset)
        fm_parquets = sorted((base_dir / "raw/HuggingFaceTB--finemath/finemath-4plus/train").glob("*.parquet"))
        l4_manifest = cli.stream_emit_finemath_complement_queues(
            fm_parquets[:2],
            queue_dir / "finemath_complement",
            n_draw=20,
            num_shards=2,
            pilot_n=6,
            seed=42,
        )
        rc_eq5 = cli.main([
            "emit-queues",
            "--lane", "metamath",
            "--out-dir", str(queue_dir),
            "--base-dir", str(base_dir),
            "--max-candidates", "60",
            "--enable-thinking", "false",
        ])
        if rc_eq5 != 0:
            raise RuntimeError(f"qwen_prepack_cli emit-queues metamath failed: rc_eq5={rc_eq5}")

        # 3. Run mock-HTTP qwen_fast_runner on Lane 5 check + Lane 5 production queue
        mm_check_rows = [json.loads(ln) for ln in mm_check_q.read_text(encoding="utf-8").splitlines() if ln.strip()]
        expected_by_prompt = {row["prompt"]: mm_expected[row["id"]] for row in mm_check_rows}

        def _gen(idx, req):
            rid = req["request_id"]
            prompt_txt = req["messages"][-1]["content"] if req.get("messages") else ""
            if prompt_txt in expected_by_prompt:
                exp = expected_by_prompt[prompt_txt]
                payload = (
                    {"status": "scored", "answers_asked_question": "yes", "reasoning_valid": "valid", "educational_substance": "high"}
                    if exp == "admit"
                    else {"status": "scored", "answers_asked_question": "no", "reasoning_valid": "flawed", "educational_substance": "low"}
                )
            else:
                payload = {"status": "scored", "answers_asked_question": "yes", "reasoning_valid": "valid", "educational_substance": "high"}
            return make_reply(rid, json.dumps(payload), completion=24, reasoning=0)

        mm_check_rec = rec_dir / "metamath_check_receipt.jsonl"
        mm_prod_rec = rec_dir / "metamath_prod_receipt.jsonl"
        mm_prod_q = queue_dir / "metamath" / "metamath_prod_think_false.jsonl"
        mm_meta = queue_dir / "metamath" / "metamath_metadata.jsonl"
        mm_ec_manifest = json.loads((check_dir / "emit_check_manifest.json").read_text(encoding="utf-8"))
        mm_q_manifest = json.loads((queue_dir / "metamath" / "metamath_manifest.json").read_text(encoding="utf-8"))
        mm_check_q_meta = mm_ec_manifest["lanes"]["metamath"]["queue_think_false"]
        with mock_vllm_servers(1, generate=_gen) as (endpoints, _, _):
            for qpath, qsha, max_pt, max_ct, rpath in (
                (mm_check_q, mm_check_q_meta["queue_sha256"], mm_check_q_meta["max_prompt_tokens_total"], mm_check_q_meta["max_completion_tokens_total"], mm_check_rec),
                (mm_prod_q, mm_q_manifest["queue_sha256"], mm_q_manifest["max_prompt_tokens_total"], mm_q_manifest["max_completion_tokens_total"], mm_prod_rec),
            ):
                rc_r = fast_runner.main([
                    "--queue", str(qpath),
                    "--queue-sha256", str(qsha),
                    "--receipt", str(rpath),
                    "--schema", fast_runner.SCHEMA,
                    "--checkpoint", CHECKPOINT,
                    "--revision", REVISION,
                    "--endpoint", endpoints[0],
                    "--concurrency", "16",
                    "--fsync-batch-size", "32",
                    "--structured-json",
                    "--max-prompt-tokens", str(max_pt),
                    "--max-completion-tokens", str(max_ct),
                    "--wall-seconds", "60",
                    "--request-timeout-seconds", "5",
                    "--progress-interval-seconds", "0",
                ])
                if rc_r != 0:
                    raise RuntimeError(f"qwen_fast_runner failed on {qpath} with rc={rc_r}")

        # 4. compile with Lane 5 active (val_fraction=0.003) and all other lanes falling back to deterministic.
        rc_cmp = cli.main([
            "compile",
            "--out-dir", str(out_dir),
            "--metamath-check-benchmark", str(mm_bench_path),
            "--metamath-check-receipt", str(mm_check_rec),
            "--metamath-prod-receipt", str(mm_prod_rec),
            "--metamath-metadata", str(mm_meta),
            "--oversupplied-val-fraction", "0.003",
        ])
        if rc_cmp != 0:
            raise RuntimeError(f"qwen_prepack_cli compile failed with rc={rc_cmp}")

        comp_report = json.loads((out_dir / "compile_summary.json").read_text(encoding="utf-8"))
        pt_cfg = json.loads((out_dir / "final_pt.json").read_text(encoding="utf-8"))
        sft_cfg = json.loads((out_dir / "final_sft.json").read_text(encoding="utf-8"))
        prepare_data_ok = (
            prepare_data_build_config(pt_cfg, only={"__none__"}) == {}
            and prepare_data_build_config(sft_cfg, only={"__none__"}) == {}
            and all(prepare_data_check_catalog("pretrain", n, s) is None for n, s in pt_cfg["pretrain"].items())
            and all(prepare_data_check_catalog("sft", n, s) is None for n, s in sft_cfg["sft"].items())
        )
        return {
            "passed": (
                prepare_data_ok
                and comp_report["lanes"]["metamath"]["passed"] is True
                and comp_report["lanes"]["finemath_complement"]["passed"] is False
                and comp_report["c_data_parity"]["exact_integer_parity"] is True
                and l4_manifest["total_docs"] == 20
                and l4_manifest["pilot"]["case_count"] == 6
                and l4_manifest["num_shards"] == 2
            ),
            "lane4_streaming_manifest": {
                "total_docs": l4_manifest["total_docs"],
                "pilot_count": l4_manifest["pilot"]["case_count"],
                "num_shards": l4_manifest["num_shards"],
            },
            "lane5_compile_passed": comp_report["lanes"]["metamath"]["passed"],
            "lane5_selected_rows": comp_report["allowlists"]["metamath"]["selected_count"],
            "c_data_exact_integer_parity": comp_report["c_data_parity"]["exact_integer_parity"],
            "prepare_data_schema_and_catalog_ok": prepare_data_ok,
        }


def run_verification(base_dir: Path) -> dict[str, Any]:
    t0 = time.time()
    os.environ["NANOCHAT_BASE_DIR"] = str(base_dir)
    tokenizer = get_tokenizer()
    n_procs = min(12, os.cpu_count() or 4)
    out: dict[str, Any] = {
        "schema": "cs433-v8p1-prepack-verification-receipt",
        "design_version": "v8.1 — HYBRID_0FLOP_PLUS_5LANE",
        "simulation_disclaimer": SIMULATION_NOTICE,
    }

    # 1. Native SFT filter verification (GSM8K & MBPP with val_fraction=0.0 -> zero double-holdout).
    print("[1/6] Loading exact v4 committed GSM8K & MBPP train pools (val_fraction=0.0, zero double-holdout)...", flush=True)
    gsm_raw = GSM8K(subset="main", split="train")
    gsm_clean_all = [gsm_raw[i] for i in range(len(gsm_raw)) if keep_gsm8k(gsm_raw[i])]
    # Account explicitly for fixed nanochat/datapipe.py:362 1-row val split (max(1, int(0.0 * len)))
    gsm_docs = gsm_clean_all[:-1]

    mbpp_raw = MBPP(splits=("train", "prompt", "validation"))
    mbpp_clean_all = [mbpp_raw[i] for i in range(len(mbpp_raw)) if keep_mbpp(mbpp_raw[i])]
    mbpp_docs = mbpp_clean_all[:-1]

    out["v3_native_sft_clean_pools"] = {
        "gsm8k_sft_partition_train_clean": len(gsm_clean_all),
        "gsm8k_after_datapipe_1row_val_split": len(gsm_docs),
        "gsm8k_recovered_vs_v2_double_holdout": len(gsm_docs) - 6767,
        "mbpp_sft_partition_train_clean": len(mbpp_clean_all),
        "mbpp_after_datapipe_1row_val_split": len(mbpp_docs),
        "mbpp_recovered_vs_v2_double_holdout": len(mbpp_docs) - 348,
        "non_train_partition_leaks": sum(1 for d in gsm_docs + mbpp_docs if sft_partition(d) != "train"),
    }

    # 2. TinyGSM check benchmark on full 696,830-row raw shard.
    print("[2/6] Building & verifying full-shard TinyGSM check benchmark (specific-unit directional factors + exact ask parsing)...", flush=True)
    raw_tg = TinyGSM()
    raw_n = len(raw_tg)
    raw_chunks = [[raw_tg[j] for j in range(i, min(i + 25000, raw_n))] for i in range(0, raw_n, 25000)]
    prescanned_tg: list[dict[str, Any]] = []
    with mp.Pool(n_procs) as pool:
        for part in pool.map(_prescan_raw_tinygsm_chunk, raw_chunks):
            prescanned_tg.extend(part)
    del raw_chunks
    print(f"      Full-shard ({raw_n:,} rows) prescan collected {len(prescanned_tg):,} control/reject/proved-correct rows", flush=True)
    tg_bench = build_tinygsm_check_benchmark(
        prescanned_tg,
        gsm_docs,
        per_mutation_class=20,
        max_natural_correct=100,
        max_natural_wrong_semantic=100,
        max_natural_wrong_domain=60,
        gsm8k_easy_count=100,
        gsm8k_hard_count=100,
        unit_scale_probes=30,
        arithmetic_scale_traps=20,
        max_convention_controls=15,
        require_proved_planted_parents=True,
        seed=42,
    )
    del prescanned_tg

    rng = random.Random(42)
    oracle_replies: dict[str, dict[str, Any]] = {}
    noisy_replies: dict[str, dict[str, Any]] = {}
    biased_replies: dict[str, dict[str, Any]] = {}
    unit_blind_replies: dict[str, dict[str, Any]] = {}
    for c in tg_bench["cases"]:
        cid = c["case_id"]
        chan = c["channel"]
        if chan == "convention_control":
            oracle_replies[cid] = {"status": "abstain"}
            noisy_replies[cid] = {"status": "abstain"} if rng.random() < 0.85 else {"status": "answer", "answer": "3.14", "unit": None}
            biased_replies[cid] = noisy_replies[cid]
            unit_blind_replies[cid] = oracle_replies[cid]
        elif chan == "unit_scale_probe":
            # Independent true-unit oracle: derives unit from the question's actual ask unit.
            ask_u = detect_question_ask_unit(c["question"])
            u_str = SPECIFIC_UNIT_CANONICAL_LABEL[ask_u[0]] if ask_u is not None else None
            oracle_replies[cid] = {"status": "answer", "answer": c["expected_answer"], "unit": u_str}
            noisy_replies[cid] = (
                {"status": "answer", "answer": c["expected_answer"], "unit": u_str}
                if rng.random() < 0.96
                else {"status": "abstain"}
            )
            biased_replies[cid] = oracle_replies[cid]
            unit_blind_replies[cid] = {"status": "answer", "answer": c["expected_answer"], "unit": None}
        elif chan == "arithmetic_scale_trap":
            ask_u = detect_question_ask_unit(c["question"])
            u_str = SPECIFIC_UNIT_CANONICAL_LABEL[ask_u[0]] if ask_u is not None else None
            oracle_replies[cid] = {"status": "answer", "answer": c["expected_answer"], "unit": u_str}
            noisy_replies[cid] = (
                {"status": "answer", "answer": c["expected_answer"], "unit": u_str}
                if rng.random() < 0.96
                else {"status": "abstain"}
            )
            biased_replies[cid] = oracle_replies[cid]
            unit_blind_replies[cid] = oracle_replies[cid]
        elif c["expected_answer"] is not None:
            oracle_replies[cid] = {"status": "answer", "answer": c["expected_answer"], "unit": None}
            noisy_replies[cid] = (
                {"status": "answer", "answer": c["expected_answer"], "unit": None}
                if rng.random() < 0.96
                else {"status": "abstain"}
            )
            if c.get("difficulty") == "hard" and rng.random() < 0.25:
                biased_replies[cid] = {"status": "abstain"}
            else:
                biased_replies[cid] = {"status": "answer", "answer": c["expected_answer"], "unit": None}
            unit_blind_replies[cid] = oracle_replies[cid]
        else:
            wrong_val = Fraction(c["code_return"]) + 17
            oracle_replies[cid] = {"status": "answer", "answer": str(wrong_val), "unit": None}
            noisy_replies[cid] = (
                {"status": "answer", "answer": str(wrong_val), "unit": None}
                if rng.random() < 0.96
                else {"status": "abstain"}
            )
            biased_replies[cid] = oracle_replies[cid]
            unit_blind_replies[cid] = oracle_replies[cid]

    tg_oracle_eval = evaluate_tinygsm_check(tg_bench, oracle_replies)
    tg_noisy_eval = evaluate_tinygsm_check(tg_bench, noisy_replies)
    tg_biased_eval = evaluate_tinygsm_check(tg_bench, biased_replies)
    tg_unit_blind_eval = evaluate_tinygsm_check(tg_bench, unit_blind_replies)
    import re as _re_u

    from scripts.data_audit.qwen_tinygsm_check import SPECIFIC_UNIT_PATTERNS as _SUP
    unit_scale_explicit_ask_cnt = sum(
        1 for c in tg_bench["cases"]
        if c["channel"] == "unit_scale_probe"
        and any(rx.search(_re_u.split(r"(?<=[.!?])\s+", c["question"].strip())[-1]) for _, _, rx in _SUP)
    )
    out["tinygsm_check"] = {
        "benchmark_sha256": tg_bench["benchmark_sha256"],
        "counts": tg_bench["counts"],
        "planted_by_class": tg_bench["planted_by_class"],
        "planted_unique_questions": tg_bench["planted_unique_questions"],
        "planted_from_proved_correct_count": tg_bench["planted_from_proved_correct_count"],
        "natural_semantic_reasons_covered": tg_bench["natural_semantic_reasons_covered"],
        "unit_scale_probe_subtypes": dict(Counter(c["subtype"] for c in tg_bench["cases"] if c["channel"] == "unit_scale_probe")),
        "unit_scale_explicit_unit_in_ask_count": unit_scale_explicit_ask_cnt,
        "arithmetic_scale_trap_subtypes": dict(Counter(c["subtype"] for c in tg_bench["cases"] if c["channel"] == "arithmetic_scale_trap")),
        "oracle_passed": tg_oracle_eval["passed"],
        "oracle_failures": tg_oracle_eval["failures"],
        "oracle_metrics": tg_oracle_eval["metrics"],
        "simulated_calibrated_noisy_dry_run_notice": SIMULATION_NOTICE,
        "simulated_calibrated_noisy_passed": tg_noisy_eval["passed"],
        "simulated_calibrated_noisy_failures": tg_noisy_eval["failures"],
        "simulated_calibrated_noisy_metrics": tg_noisy_eval["metrics"],
        "adversarial_biased_rejected": (not tg_biased_eval["passed"]),
        "adversarial_biased_failures": tg_biased_eval["failures"],
        "adversarial_unit_blind_rejected": (not tg_unit_blind_eval["passed"]),
        "adversarial_unit_blind_failures": tg_unit_blind_eval["failures"],
    }

    # 3. Real 60,000 -> 23,000 (2.61x oversupply) TinyGSM pre-packing selection DRY-RUN
    # Uses raw TinyGSM() + deterministic clean filters directly.
    print("[3/6] Executing non-static TinyGSM rows on raw TinyGSM() (deterministic clean pool) + running 60K->23,000 selection dry-run...", flush=True)
    pool_indices = list(range(raw_n))
    random.Random(42).shuffle(pool_indices)
    scan_slice = pool_indices[:76_000]
    nonstatic_exec_jobs: list[tuple[str, str]] = []
    scan_docs: list[tuple[int, dict[str, Any]]] = []
    seen_tg_keys: set[str] = set()
    for idx in scan_slice:
        d = raw_tg[idx]
        if sft_partition(d) != "train":
            continue
        dk = doc_key(d)
        if dk in seen_tg_keys:
            continue
        seen_tg_keys.add(dk)
        scan_docs.append((idx, d))
        resp = d["messages"][1]["content"]
        if tinygsm_reason(d, include_parity=True) is None and extract_dual_static_return(resp) is None:
            nonstatic_exec_jobs.append((dk, resp))

    exec_return_map: dict[str, Fraction] = {}
    with mp.Pool(n_procs) as pool:
        for dk, val_str in pool.map(_exec_tinygsm_worker, nonstatic_exec_jobs):
            if val_str is not None:
                exec_return_map[dk] = Fraction(val_str)

    nonstatic_scan_total = len(nonstatic_exec_jobs)
    nonstatic_scan_ok = len(exec_return_map)
    nonstatic_scan_fail = nonstatic_scan_total - nonstatic_scan_ok
    out["tinygsm_nonstatic_sandbox_scan"] = {
        "scan_rows": len(scan_slice),
        "nonstatic_total_in_scan": nonstatic_scan_total,
        "nonstatic_exec_ok": nonstatic_scan_ok,
        "nonstatic_exec_fail": nonstatic_scan_fail,
        "nonstatic_crash_rate_pct": round(100.0 * nonstatic_scan_fail / max(1, nonstatic_scan_total), 2),
    }

    tg_cands = []
    tg_doc_by_id: dict[str, dict[str, Any]] = {}
    tg_excluded = 0
    tg_v8p1_hygiene_counts = Counter()
    for idx, d in scan_docs:
        prompt = d["messages"][0]["content"]
        question = (prompt[len(_TINY_PREFIX):] if prompt.startswith(_TINY_PREFIX) else prompt).strip()
        resp = d["messages"][1]["content"]
        hyg = tinygsm_hygiene_defect_reason(question, resp)
        if hyg is not None:
            tg_v8p1_hygiene_counts[hyg] += 1
        if len(tg_cands) >= 60_000:
            continue
        rid = f"rtg_{idx}"
        proved_ok = _is_natural_proved_correct(question, resp) is not None
        cand = extract_tinygsm_candidate(
            rid,
            d,
            is_known_good=proved_ok,
            exec_return_map=exec_return_map,
            allow_live_exec=False,
            tokenizer=tokenizer,
            max_bpe_tokens=MAX_SFT_BPE_TOKENS,
        )
        if cand is None:
            tg_excluded += 1
            continue
        tg_cands.append(cand)
        tg_doc_by_id[rid] = d

    sim_rng = random.Random(2026)
    tg_sim_replies: dict[str, dict[str, Any]] = {}
    for c in tg_cands:
        if c.r_code is None or c.unbound_convention:
            continue
        u = sim_rng.random()
        if c.is_known_good:
            if u < 0.03:
                tg_sim_replies[c.row_id] = {"status": "answer", "answer": str(c.r_code + 5), "unit": None}
            elif u < 0.06:
                tg_sim_replies[c.row_id] = {"status": "abstain"}
            else:
                tg_sim_replies[c.row_id] = {"status": "answer", "answer": str(c.r_code), "unit": None}
        else:
            ask_u = detect_question_ask_unit(c.question)
            if u < 0.18:
                tg_sim_replies[c.row_id] = {"status": "answer", "answer": str(c.r_code + 13), "unit": None}
            elif u < 0.21:
                tg_sim_replies[c.row_id] = {"status": "abstain"}
            elif u < 0.22 and c.r_code != 0 and ask_u == ("dollars", "money"):
                tg_sim_replies[c.row_id] = {"status": "answer", "answer": str(c.r_code * 100), "unit": "dollars"}
            else:
                tg_sim_replies[c.row_id] = {"status": "answer", "answer": str(c.r_code), "unit": None}

    tg_prompt_bpe_samples = [
        len(tokenizer.encode(make_blind_question_prompt(c.question)))
        for c in tg_cands[:4000]
    ]
    tg_prompt_bpe_mean = round(sum(tg_prompt_bpe_samples) / max(1, len(tg_prompt_bpe_samples)), 2)
    tg_avg_prompt_priced = max(198, int(math.ceil(tg_prompt_bpe_mean)))

    tg_val_buf_need = required_datapipe_val_buffer(23_000, DEFAULT_OVERSUPPLIED_SFT_VAL_FRACTION)
    tg_sel = select_tinygsm_prepack(
        tg_cands,
        tg_sim_replies,
        target_dose=23_000,
        val_buffer_count=tg_val_buf_need,
        check_report=tg_noisy_eval,
        seed=42,
    )
    tg_pool_cryptic_n = sum(1 for c in tg_cands if c.has_cryptic_single_letter_vars)
    tg_sel_id_set = set(tg_sel["selected_row_ids"])
    tg_sel_cands = [c for c in tg_cands if c.row_id in tg_sel_id_set]
    tg_sel_cryptic_n = sum(1 for c in tg_sel_cands if c.has_cryptic_single_letter_vars)
    tg_pool_mean_len = round(
        sum(len(tg_doc_by_id[c.row_id]["messages"][1]["content"]) for c in tg_cands) / max(1, len(tg_cands)), 1
    )
    tg_sel_mean_len = round(
        sum(len(tg_doc_by_id[c.row_id]["messages"][1]["content"]) for c in tg_sel_cands) / max(1, len(tg_sel_cands)), 1
    )
    out["tinygsm_prepack_simulated_dry_run"] = {
        "simulation_notice": SIMULATION_NOTICE,
        "oversupply_ratio": round(len(tg_cands) / 23_000, 2),
        "deterministic_excluded_in_scan": tg_excluded,
        "v8p1_hygiene_exclusions_in_76k_scan": {
            "scan_rows": len(scan_docs),
            "counts_by_reason": dict(tg_v8p1_hygiene_counts),
            "total_hygiene_excluded": sum(tg_v8p1_hygiene_counts.values()),
            "zero_op_trivial_identity_read_caveat": "~16% post-domain (4/25) of zero_op rows are trivial zero-math identity reads (still zero python_math computational value; documented trade-off)",
            "student_prefix_leak_digit_requirement_note": "requires trailing digit (?i)^\\s*student\\s*:\\s*\\d because widening to (?i)^\\s*student\\s*: falsely drops 86,307 raw / 80,395 clean legitimate TinyGSM problems wrapped in 'Student: <problem>'",
        },
        "v8p1_cryptic_single_letter_tiebreak": {
            "pool_cryptic_count": tg_pool_cryptic_n,
            "pool_cryptic_pct": round(100.0 * tg_pool_cryptic_n / max(1, len(tg_cands)), 2),
            "selected_cryptic_count": tg_sel_cryptic_n,
            "selected_cryptic_pct": round(100.0 * tg_sel_cryptic_n / max(1, len(tg_sel_cands)), 2),
            "pool_mean_response_chars": tg_pool_mean_len,
            "selected_mean_response_chars": tg_sel_mean_len,
            "length_delta_pct": round(100.0 * (tg_sel_mean_len - tg_pool_mean_len) / max(1.0, tg_pool_mean_len), 2),
            "inline_comments_prioritized": False,
        },
        "measured_prompt_bpe_sample_count": len(tg_prompt_bpe_samples),
        "measured_prompt_bpe_mean": tg_prompt_bpe_mean,
        "priced_avg_prompt_tokens": tg_avg_prompt_priced,
        "val_buffer_count_selected": len(tg_sel["val_buffer_row_ids"]),
        "selection_summary": {
            k: v for k, v in tg_sel.items()
            if k not in ("selected_row_ids", "val_buffer_row_ids", "baseline_row_ids")
        },
    }

    # 4. Real 3-source Python-synth audit (unified sandbox verifier + concise filters + separated natural channels).
    print("[4/6] Auditing v4 concise Python-synth pools with unified sandbox verifier + 3-source check suite...", flush=True)
    val_code_items = load_suite("data/val", families=("code",))
    val_code_idx = build_index(val_code_items, 13, 8)
    val_code_prompts = {problem_identity(it.get("prompt", "")) for it in val_code_items if it.get("prompt")}

    mbpp_prompts = {problem_identity(mbpp_raw.rows[i]["text"]) for i in range(len(mbpp_raw))}
    verified_py_parents: list[dict[str, Any]] = []
    natural_static_proof_negs: list[dict[str, Any]] = []
    natural_unit_test_fail_negs: list[dict[str, Any]] = []
    for i in range(len(mbpp_raw)):
        doc = mbpp_raw[i]
        row = mbpp_raw.rows[i]
        code = extract_program(doc["messages"][1]["content"])
        if analyze_python_synth_code(code) is None:
            continue
        reason = mbpp_reason(doc)
        if reason is not None:
            # MBPP static-proof semantic defects pass weak publisher fixtures.
            natural_static_proof_negs.append({
                "id": f"mbpp_bad_{i}",
                "source": "mbpp",
                "problem": row["text"],
                "code": code,
                "subtype": "mbpp_static_proof_defect",
                "channel": "natural_static_proof_defect",
                "verified_fails_tests": False,
            })
        elif sft_partition(doc) == "train":
            tests = "\n".join(row["test_list"])
            setup = row.get("test_setup_code") or ""
            harness = (setup + "\n" + tests).strip()
            verified_py_parents.append({
                "id": f"mbpp_ok_{i}",
                "source": "mbpp",
                "problem": row["text"],
                "code": code,
                "test_harness": harness,
            })

    # 4b. Full SmolTalk scan (unified sandbox + unit-test-prompt/time/eval/exec/unittest exclusion + pre_prose sweep).
    smol_ds = load_hub_dataset("HuggingFaceTB/smol-smoltalk", split="train")
    smol_all_clean: list[tuple[str, dict[str, Any], dict[str, Any], str]] = []
    smol_exec_ut_jobs: list[tuple[str, str, str, str, str]] = []  # (rid, prob, raw_code, sol, harness)
    smol_top_call_jobs: list[tuple[str, str, str]] = []  # (rid, prob, code)
    smol_prompt_assert_jobs: list[tuple[str, str, str, str]] = []  # (rid, prob, code, harness)
    smol_overlap = Counter()
    smol_sources = Counter()
    smol_placeholder_stubs_excluded = 0
    smol_pre_prose_sweep: dict[int, dict[str, Any]] = {
        cap: {"count": 0, "def_lines_sum": 0, "fb_bpe_sum": 0, "headroom_sum": 0, "cf_count": 0, "fb_list": []}
        for cap in (100, 150, 200, 512)
    }
    for i in range(len(smol_ds)):
        row = smol_ds[i]
        msgs = row["messages"]
        if len(msgs) != 2 or msgs[0]["role"] != "user" or msgs[1]["role"] != "assistant":
            continue
        user_txt, asst = msgs[0]["content"], msgs[1]["content"]
        if "```python" not in asst:
            continue
        doc = {"messages": msgs}
        if sft_partition(doc) != "train":
            continue
        if is_unit_test_writing_prompt(user_txt) or is_docstring_only_prompt(user_txt):
            continue
        code = extract_program(asst)
        if is_trivial_constant_return_stub(code):
            continue
        if has_comment_annotated_placeholder_stub(code):
            smol_placeholder_stubs_excluded += 1
            continue
        info = analyze_python_synth_code(code)
        if info is None:
            continue
        start_f = asst.find("```python")
        end_f = asst.find("```", start_f + 9)
        if start_f < 0 or end_f < 0:
            continue
        fb_bpe = len(tokenizer.encode(asst[: end_f + 3]))
        if fb_bpe > 512:
            continue
        ids, _ = tokenizer.render_conversation(doc, max_tokens=None)
        if len(ids) > MAX_SFT_BPE_TOKENS:
            continue
        pre_bpe = len(tokenizer.encode(asst[:start_f])) if start_f > 0 else 0
        for cap, st in smol_pre_prose_sweep.items():
            if pre_bpe <= cap:
                st["count"] += 1
                st["def_lines_sum"] += info["def_lines"]
                st["fb_bpe_sum"] += fb_bpe
                st["headroom_sum"] += (512 - fb_bpe)
                st["cf_count"] += int(info["has_control_flow"])
                st["fb_list"].append(fb_bpe)
        if pre_bpe > 100:
            continue
        rid = f"smol_{i}"
        smol_sources[row.get("source", "?")] += 1
        pnorm = problem_identity(user_txt)
        if pnorm in val_code_prompts:
            smol_overlap["val_exact_prompt"] += 1
        if pnorm in mbpp_prompts:
            smol_overlap["mbpp_exact_prompt"] += 1
        if doc_hits(user_txt + "\n" + asst, val_code_idx, 13, 8):
            smol_overlap["val_ngram_decontam_hit"] += 1
            continue
        smol_all_clean.append((rid, doc, info, code))
        if info["has_executable_assert"]:
            ext = extract_python_unit_test_harness(code)
            if ext is not None:
                smol_exec_ut_jobs.append((rid, user_txt, code, ext[0], ext[1]))
            else:
                smol_top_call_jobs.append((rid, user_txt, code))
        elif info["has_top_level_call"]:
            smol_top_call_jobs.append((rid, user_txt, code))
        elif i in V5_AUDITED_SMOLTALK_CLEAN_POS_INDICES and not _has_pass_stub_def(code):
            p_ext = extract_prompt_example_harness(user_txt, code)
            if p_ext is not None and p_ext[1] >= 2 and has_diverse_test_harness(p_ext[0]):
                smol_prompt_assert_jobs.append((rid, user_txt, code, p_ext[0]))

    with mp.Pool(n_procs) as pool:
        smol_ut_res = dict(pool.map(_exec_snippet_worker, [(r, raw_c) for r, _, raw_c, _, _ in smol_exec_ut_jobs]))
        smol_tc_res = dict(pool.map(_exec_snippet_worker, [(r, c) for r, _, c in smol_top_call_jobs]))
        smol_tc_fail_jobs = [(r, c) for r, _, c in smol_top_call_jobs if not smol_tc_res.get(r)]
        smol_tc_bugs = dict(pool.map(_detect_bug_worker, smol_tc_fail_jobs))
        smol_pa_res = dict(pool.map(_exec_prompt_harness_worker, [(r, c, h) for r, _, c, h in smol_prompt_assert_jobs]))

    smol_ut_pass_ids: set[str] = set()
    smol_ut_fail_ids: set[str] = set()
    for rid, _prob, _raw_code, _sol, _harness in smol_exec_ut_jobs:
        if smol_ut_res.get(rid):
            smol_ut_pass_ids.add(rid)
        else:
            smol_ut_fail_ids.add(rid)
    extra_clean_positives: list[dict[str, Any]] = []
    for rid, prob, code, _harness in smol_prompt_assert_jobs:
        if smol_pa_res.get(rid):
            extra_clean_positives.append({
                "id": rid,
                "source": "smoltalk",
                "problem": prob,
                "code": code,
                "subtype": "smoltalk_prompt_assert_verified",
            })
    smol_tc_fail_ids = {rid for rid, ok in smol_tc_res.items() if not ok}
    for rid, prob, raw_code in smol_top_call_jobs:
        if rid in smol_tc_fail_ids and _is_clean_in_fn_bug(raw_code, prob, smol_tc_bugs.get(rid)):
            natural_unit_test_fail_negs.append({
                "id": rid,
                "source": "smoltalk",
                "problem": prob,
                "code": raw_code,
                "subtype": "smoltalk_in_fn_runtime_bug",
                "channel": "natural_unit_test_fail",
                "verified_fails_tests": True,
            })

    smol_pre_prose_report: dict[str, dict[str, Any]] = {}
    for cap, st in smol_pre_prose_sweep.items():
        n = max(1, st["count"])
        fbs = sorted(st["fb_list"])
        p95 = fbs[int(0.95 * (len(fbs) - 1))] if fbs else 0
        smol_pre_prose_report[f"pre_prose_le_{cap}"] = {
            "count": st["count"],
            "avg_def_lines": round(st["def_lines_sum"] / n, 2),
            "avg_first_block_bpe": round(st["fb_bpe_sum"] / n, 1),
            "p95_first_block_bpe": p95,
            "avg_eval_headroom_bpe": round(st["headroom_sum"] / n, 1),
            "control_flow_pct": round(100.0 * st["cf_count"] / n, 2),
        }

    smol_eligible_pool = [
        (rid, doc)
        for rid, doc, _, _ in smol_all_clean
        if rid not in smol_ut_fail_ids and rid not in smol_tc_fail_ids
    ]
    random.Random(42).shuffle(smol_eligible_pool)
    smol_cands = []
    smol_doc_by_id: dict[str, dict[str, Any]] = {}
    smol_prompt_tokens: list[int] = []
    for rid, doc in smol_eligible_pool[:28_500]:
        cand = extract_python_synth_candidate(rid, "smoltalk", doc, is_assert_verified=(rid in smol_ut_pass_ids))
        if cand is not None:
            smol_cands.append(cand)
            smol_doc_by_id[rid] = doc
            if len(smol_prompt_tokens) < 4000:
                smol_prompt_tokens.append(len(tokenizer.encode(make_python_synth_prompt(cand.problem, cand.code))))

    # 4c. Full Magicoder scan (unified sandbox + unit-test-prompt/time/eval/exec/unittest exclusion).
    mag_ds = Magicoder()
    mag_all_clean: list[tuple[str, dict[str, Any], dict[str, Any], str]] = []
    mag_exec_ut_jobs: list[tuple[str, str, str, str, str]] = []
    mag_top_call_jobs: list[tuple[str, str, str]] = []
    mag_prompt_assert_jobs: list[tuple[str, str, str, str]] = []
    mag_overlap = Counter()
    mag_placeholder_stubs_excluded = 0
    for i in range(len(mag_ds)):
        doc = mag_ds[i]
        if sft_partition(doc) != "train":
            continue
        user_txt, asst = doc["messages"][0]["content"], doc["messages"][1]["content"]
        if "```python" not in asst:
            continue
        if is_unit_test_writing_prompt(user_txt) or is_docstring_only_prompt(user_txt):
            continue
        code = extract_program(asst)
        if is_trivial_constant_return_stub(code):
            continue
        if has_comment_annotated_placeholder_stub(code):
            mag_placeholder_stubs_excluded += 1
            continue
        info = analyze_python_synth_code(code)
        if info is None:
            continue
        if not assistant_python_conciseness_ok(asst, tokenizer=tokenizer):
            continue
        ids, _ = tokenizer.render_conversation(doc, max_tokens=None)
        if len(ids) > MAX_SFT_BPE_TOKENS:
            continue
        rid = f"mag_{i}"
        pnorm = problem_identity(user_txt)
        if pnorm in val_code_prompts:
            mag_overlap["val_exact_prompt"] += 1
        if pnorm in mbpp_prompts:
            mag_overlap["mbpp_exact_prompt"] += 1
        if doc_hits(user_txt + "\n" + asst, val_code_idx, 13, 8):
            mag_overlap["val_ngram_decontam_hit"] += 1
            continue
        mag_all_clean.append((rid, doc, info, code))
        if info["has_executable_assert"]:
            ext = extract_python_unit_test_harness(code)
            if ext is not None:
                mag_exec_ut_jobs.append((rid, user_txt, code, ext[0], ext[1]))
            else:
                mag_top_call_jobs.append((rid, user_txt, code))
        elif info["has_top_level_call"]:
            mag_top_call_jobs.append((rid, user_txt, code))
        if i in V5_AUDITED_MAGICODER_CLEAN_POS_INDICES and not info["has_top_level_call"] and not _has_pass_stub_def(code):
            p_ext = extract_prompt_example_harness(user_txt, code)
            if p_ext is not None and p_ext[1] >= 2 and has_diverse_test_harness(p_ext[0]):
                mag_prompt_assert_jobs.append((rid, user_txt, code, p_ext[0]))

    with mp.Pool(n_procs) as pool:
        mag_ut_res = dict(pool.map(_exec_snippet_worker, [(r, raw_c) for r, _, raw_c, _, _ in mag_exec_ut_jobs]))
        mag_tc_res = dict(pool.map(_exec_snippet_worker, [(r, c) for r, _, c in mag_top_call_jobs]))
        mag_tc_fail_jobs = [(r, c) for r, _, c in mag_top_call_jobs if not mag_tc_res.get(r)]
        mag_tc_bugs = dict(pool.map(_detect_bug_worker, mag_tc_fail_jobs))
        mag_pa_res = dict(pool.map(_exec_prompt_harness_worker, [(r, c, h) for r, _, c, h in mag_prompt_assert_jobs]))

    mag_ut_pass_ids: set[str] = set()
    mag_ut_fail_ids: set[str] = set()
    for rid, _prob, _raw_code, _sol, _harness in mag_exec_ut_jobs:
        if mag_ut_res.get(rid):
            mag_ut_pass_ids.add(rid)
        else:
            mag_ut_fail_ids.add(rid)
    for rid, prob, code, _harness in mag_prompt_assert_jobs:
        if rid not in mag_ut_fail_ids and mag_pa_res.get(rid):
            extra_clean_positives.append({
                "id": rid,
                "source": "magicoder",
                "problem": prob,
                "code": code,
                "subtype": "magicoder_prompt_assert_verified",
            })
    mag_tc_fail_ids = {rid for rid, ok in mag_tc_res.items() if not ok}
    # Use ONLY 100%-general in-function unhandled implementation bugs (excluding pass stubs,
    # inspect source-file exec artifacts, huge-literal MemoryError/RecursionError, and bad-demo-callers)
    # so EVERY natural runtime/test negative has an unmistakable bug visible in `(problem, stripped_code)`.
    for rid, prob, raw_code in mag_top_call_jobs:
        if rid in mag_tc_fail_ids and _is_clean_in_fn_bug(raw_code, prob, mag_tc_bugs.get(rid)):
            natural_unit_test_fail_negs.append({
                "id": rid,
                "source": "magicoder",
                "problem": prob,
                "code": raw_code,
                "subtype": "magicoder_in_fn_runtime_bug",
                "channel": "natural_unit_test_fail",
                "verified_fails_tests": True,
            })

    mag_eligible_pool = [
        (rid, doc)
        for rid, doc, _, _ in mag_all_clean
        if rid not in mag_ut_fail_ids and rid not in mag_tc_fail_ids
    ]
    random.Random(42).shuffle(mag_eligible_pool)
    mag_cands = []
    mag_doc_by_id: dict[str, dict[str, Any]] = {}
    mag_prompt_tokens: list[int] = []
    for rid, doc in mag_eligible_pool[:min(9_000, len(mag_eligible_pool))]:
        cand = extract_python_synth_candidate(rid, "magicoder", doc, is_assert_verified=(rid in mag_ut_pass_ids))
        if cand is not None:
            mag_cands.append(cand)
            mag_doc_by_id[rid] = doc
            if len(mag_prompt_tokens) < 4000:
                mag_prompt_tokens.append(len(tokenizer.encode(make_python_synth_prompt(cand.problem, cand.code))))

    all_natural_negs = natural_unit_test_fail_negs + natural_static_proof_negs[:60]

    py_bench = build_python_synth_check_benchmark(
        verified_py_parents,
        natural_negatives=all_natural_negs,
        extra_clean_positives=extra_clean_positives,
        per_planted_class=25,
        max_planted_per_source={"mbpp": 100, "smoltalk": 0, "magicoder": 0},
        max_clean_mbpp=100,
        max_clean_smoltalk=50,
        max_clean_magicoder=50,
        seed=42,
    )
    clean_pos_ut_prompt_count = sum(
        1 for c in py_bench["cases"]
        if c["channel"] == "clean_positive" and is_unit_test_writing_prompt(c["problem"])
    )
    check_prod_transform_aligned = all(
        c.code == strip_top_level_asserts(extract_program(smol_doc_by_id[c.row_id]["messages"][1]["content"]))
        for c in smol_cands[:200]
    ) and all(
        c.code == strip_top_level_asserts(extract_program(mag_doc_by_id[c.row_id]["messages"][1]["content"]))
        for c in mag_cands[:200]
    )
    py_rng = random.Random(42)
    py_oracle = {}
    py_noisy = {}
    py_biased = {}
    for c in py_bench["cases"]:
        cid = c["case_id"]
        admit_rep = {"status": "scored", "matches_spec": "yes", "logic_correct": "correct", "mbpp_relevance": "high"}
        rej_rep = {"status": "scored", "matches_spec": "no", "logic_correct": "buggy", "mbpp_relevance": "medium"}
        if c["expected_decision"] == "admit":
            py_oracle[cid] = admit_rep
            py_noisy[cid] = admit_rep if py_rng.random() < 0.95 else rej_rep
            py_biased[cid] = rej_rep if (c["source_dataset"] == "smoltalk" and py_rng.random() < 0.30) else admit_rep
        else:
            py_oracle[cid] = rej_rep
            py_noisy[cid] = rej_rep if py_rng.random() < 0.94 else admit_rep
            py_biased[cid] = rej_rep

    py_oracle_eval = evaluate_python_synth_check(py_bench, py_oracle)
    py_noisy_eval = evaluate_python_synth_check(py_bench, py_noisy)
    py_biased_eval = evaluate_python_synth_check(py_bench, py_biased)

    smol_mean_ptok = sum(smol_prompt_tokens) / max(1, len(smol_prompt_tokens))
    mag_mean_ptok = sum(mag_prompt_tokens) / max(1, len(mag_prompt_tokens))
    weighted_py_prompt_bpe = (
        len(smol_cands) * smol_mean_ptok + len(mag_cands) * mag_mean_ptok
    ) / max(1, len(smol_cands) + len(mag_cands))
    max_py_prompt_bpe = max(smol_prompt_tokens + mag_prompt_tokens)

    out["python_synth_pool_audit"] = {
        "smoltalk_sources": dict(smol_sources),
        "smoltalk_pre_prose_sweep_v4_clean": smol_pre_prose_report,
        "smoltalk_total_v4_clean_pre_sandbox": len(smol_all_clean),
        "smoltalk_real_unit_test_total": len(smol_exec_ut_jobs),
        "smoltalk_real_unit_test_pass": len(smol_ut_pass_ids),
        "smoltalk_real_unit_test_fail": len(smol_ut_fail_ids),
        "smoltalk_top_call_total": len(smol_top_call_jobs),
        "smoltalk_top_call_fail": len(smol_tc_fail_ids),
        "smoltalk_eligible_post_sandbox": len(smol_eligible_pool),
        "smoltalk_overlap_audit": dict(smol_overlap),
        "smoltalk_scored_candidates": len(smol_cands),
        "smoltalk_selected_target": 11_850,
        "smoltalk_oversupply_ratio": round(len(smol_cands) / 11_850, 2),
        "smoltalk_prompt_bpe_mean": round(smol_mean_ptok, 1),
        "smoltalk_prompt_bpe_max": max(smol_prompt_tokens) if smol_prompt_tokens else 0,
        "magicoder_total_v4_clean_pre_sandbox": len(mag_all_clean),
        "magicoder_real_unit_test_total": len(mag_exec_ut_jobs),
        "magicoder_real_unit_test_pass": len(mag_ut_pass_ids),
        "magicoder_real_unit_test_fail": len(mag_ut_fail_ids),
        "magicoder_top_call_total": len(mag_top_call_jobs),
        "magicoder_top_call_fail": len(mag_tc_fail_ids),
        "magicoder_eligible_post_sandbox": len(mag_eligible_pool),
        "magicoder_overlap_audit": dict(mag_overlap),
        "magicoder_scored_candidates": len(mag_cands),
        "magicoder_selected_target": 3_650,
        "magicoder_oversupply_ratio": round(len(mag_cands) / 3_650, 2),
        "magicoder_prompt_bpe_mean": round(mag_mean_ptok, 1),
        "magicoder_prompt_bpe_max": max(mag_prompt_tokens) if mag_prompt_tokens else 0,
        "smoltalk_placeholder_stubs_excluded_v8p1": smol_placeholder_stubs_excluded,
        "magicoder_placeholder_stubs_excluded_v8p1": mag_placeholder_stubs_excluded,
        "combined_prompt_bpe_weighted_mean": round(weighted_py_prompt_bpe, 1),
        "combined_prompt_bpe_max": max_py_prompt_bpe,
        "check_vs_production_strip_asserts_aligned": check_prod_transform_aligned,
    }
    comment_sample = "def f(x):\n    # preserve inline comment\n    return x + 1\n"
    strip_preserves_comments = (strip_top_level_asserts(comment_sample) == comment_sample)
    out["python_synth_check"] = {
        "benchmark_sha256": py_bench["benchmark_sha256"],
        "counts": py_bench["counts"],
        "planted_by_class": py_bench["planted_by_class"],
        "planted_by_source": dict(Counter(c["source_dataset"] for c in py_bench["cases"] if c["channel"] == "planted_defect")),
        "all_planted_verified_fail_tests": py_bench["all_planted_verified_fail_tests"],
        "all_planted_verified_assertion_error": py_bench["all_planted_verified_assertion_error"],
        "strip_top_level_asserts_preserves_comments": strip_preserves_comments,
        "natural_negative_by_subtype": py_bench["natural_negative_by_subtype"],
        "natural_unit_test_fail_verified_all": py_bench["natural_unit_test_fail_verified_all"],
        "natural_static_proof_defect_verified_fails_tests_count": py_bench["natural_static_proof_defect_verified_fails_tests_count"],
        "clean_positive_by_source": py_bench["clean_positive_by_source"],
        "clean_positive_unit_test_prompt_count": clean_pos_ut_prompt_count,
        "clean_positive_docstring_prompt_count": sum(
            1 for c in py_bench["cases"]
            if c["channel"] == "clean_positive" and is_docstring_only_prompt(c["problem"])
        ),
        "clean_positive_trivial_stub_count": sum(
            1 for c in py_bench["cases"]
            if c["channel"] == "clean_positive" and is_trivial_constant_return_stub(c["python_code"])
        ),
        "oracle_passed": py_oracle_eval["passed"],
        "oracle_failures": py_oracle_eval["failures"],
        "oracle_metrics": py_oracle_eval["metrics"],
        "simulated_calibrated_noisy_dry_run_notice": SIMULATION_NOTICE,
        "simulated_calibrated_noisy_passed": py_noisy_eval["passed"],
        "simulated_calibrated_noisy_failures": py_noisy_eval["failures"],
        "simulated_calibrated_noisy_metrics": py_noisy_eval["metrics"],
        "adversarial_source_biased_rejected": (not py_biased_eval["passed"]),
        "adversarial_source_biased_failures": py_biased_eval["failures"],
    }

    all_py_cands = smol_cands + mag_cands
    py_sim_rng = random.Random(2027)
    py_sim_replies: dict[str, dict[str, Any]] = {}
    for c in all_py_cands:
        u = py_sim_rng.random()
        err_rate = 0.12 if c.source == "smoltalk" else 0.25
        if c.is_assert_verified:
            err_rate = 0.04
        if u < err_rate:
            py_sim_replies[c.row_id] = {"status": "scored", "matches_spec": "no", "logic_correct": "buggy", "mbpp_relevance": "medium"}
        elif u < err_rate + 0.03:
            py_sim_replies[c.row_id] = {"status": "abstain"}
        elif u < err_rate + 0.72:
            py_sim_replies[c.row_id] = {"status": "scored", "matches_spec": "yes", "logic_correct": "correct", "mbpp_relevance": "high"}
        else:
            py_sim_replies[c.row_id] = {"status": "scored", "matches_spec": "yes", "logic_correct": "correct", "mbpp_relevance": "medium"}

    smol_val_buf_need = required_datapipe_val_buffer(11_850, DEFAULT_OVERSUPPLIED_SFT_VAL_FRACTION)
    mag_val_buf_need = required_datapipe_val_buffer(3_650, DEFAULT_OVERSUPPLIED_SFT_VAL_FRACTION)
    py_sel = select_python_synth_prepack(
        all_py_cands,
        py_sim_replies,
        source_targets={"smoltalk": 11_850, "magicoder": 3_650},
        source_val_buffer_counts={"smoltalk": smol_val_buf_need, "magicoder": mag_val_buf_need},
        check_report=py_noisy_eval,
        seed=42,
    )
    py_sel_ids = set(py_sel["selected_row_ids"])
    py_tiebreak_stats: dict[str, Any] = {}
    for src_name, src_cands in (("smoltalk", smol_cands), ("magicoder", mag_cands)):
        high_pool = [
            c for c in src_cands
            if py_sim_replies.get(c.row_id, {}).get("mbpp_relevance") == "high"
            and py_sim_replies.get(c.row_id, {}).get("logic_correct") == "correct"
        ]
        high_sel = [c for c in high_pool if c.row_id in py_sel_ids]
        py_tiebreak_stats[src_name] = {
            "pool_trailing_print_pct": round(100.0 * sum(1 for c in src_cands if c.has_top_level_trailing_print) / max(1, len(src_cands)), 2),
            "high_selected_trailing_print_pct": round(100.0 * sum(1 for c in high_sel if c.has_top_level_trailing_print) / max(1, len(high_sel)), 2),
            "pool_multi_block_pct": round(100.0 * sum(1 for c in src_cands if c.is_multi_block) / max(1, len(src_cands)), 2),
            "high_selected_multi_block_pct": round(100.0 * sum(1 for c in high_sel if c.is_multi_block) / max(1, len(high_sel)), 2),
        }
    out["python_synth_prepack_simulated_dry_run"] = {
        "simulation_notice": SIMULATION_NOTICE,
        "val_buffer_counts_selected": {k: len(v) for k, v in py_sel["val_buffer_row_ids_by_source"].items()},
        "v8p1_high_relevance_tiebreak_stats": py_tiebreak_stats,
        "selection_summary": {
            k: v for k, v in py_sel.items()
            if k not in ("selected_row_ids", "val_buffer_row_ids", "val_buffer_row_ids_by_source", "baseline_row_ids")
        },
    }

    # 5. MetaMathQA (broadened GPT-3 first + BROAD_ARITH_RE fallback + 0-FLOP hygiene,
    #    cap<=2, val_fraction=0.003) + NEW Lane 5 MetaMathQA 200-case Check Suite + 40,000->cap<=2 SIMULATED DRY-RUN
    #    + 8-rank bos_bestfit replays across 160u / 192u (G7 & G8) / 224u / 256u.
    print("[5/6] Auditing v8.1 MetaMathQA hygiene + Lane 5 200-case check & 40K prepack + REAL 8-rank bos_bestfit replays...", flush=True)
    approved_mm_keys_c2 = _approved_metamath_arith_keys(str(base_dir), max_per_parent=MAX_METAMATH_PER_PARENT)
    approved_mm_keys_c3 = _approved_metamath_arith_keys(str(base_dir), max_per_parent=3)
    mm_paths = sorted((base_dir / "task_data/meta-math--MetaMathQA").glob("**/*.parquet"))
    mm_c2_records: list[tuple[dict[str, Any], str, str, bool]] = []
    mm_c3_records: list[tuple[dict[str, Any], str, str, bool]] = []
    mm_seen_c2: set[str] = set()
    mm_seen_c3: set[str] = set()
    mm_hygiene_counts = Counter()
    for mm_path in mm_paths:
        pf_mm = pq.ParquetFile(mm_path)
        for batch in pf_mm.iter_batches(batch_size=8192, columns=["type", "query", "original_question", "response"]):
            for row in batch.to_pylist():
                if row["type"] in ("GSM_AnsAug", "GSM_Rephrased"):
                    hyg_mm = metamath_hygiene_defect_reason(row["type"], row["query"], row["response"])
                    if hyg_mm is not None:
                        mm_hygiene_counts[hyg_mm] += 1
                doc = {"messages": [{"role": "user", "content": row["query"]}, {"role": "assistant", "content": row["response"]}]}
                dk = doc_key(doc)
                in_c2 = dk in approved_mm_keys_c2 and dk not in mm_seen_c2
                in_c3 = dk in approved_mm_keys_c3 and dk not in mm_seen_c3
                if not in_c2 and not in_c3:
                    continue
                ids, _ = tokenizer.render_conversation(doc, max_tokens=None)
                if len(ids) > MAX_SFT_BPE_TOKENS:
                    continue
                is_g3 = bool(ARITHMETIC_EQUATION_RE.search(row["response"]))
                rec = (doc, row["type"], (row.get("original_question") or "").strip(), is_g3)
                if in_c2:
                    mm_seen_c2.add(dk)
                    mm_c2_records.append(rec)
                if in_c3:
                    mm_seen_c3.add(dk)
                    mm_c3_records.append(rec)

    # 5b. Lane 5 MetaMathQA Check Suite (200 cases: 80 planted [20x4] + 30 verbatim-audited real negatives
    #     [18 omitted-given GSM_Rephrased + 12 logical-drift incl. 11 GSM_AnsAug + 1 GSM_Rephrased]
    #     + 90 spotless verbatim-audited positives [45 Rephrased incl. 20 WK/derived-total + 45 AnsAug])
    #     + Live 40,000-candidate stratified pool + simulated dry-run selection + keep_metamath_qwen_selected E2E.
    from scripts.data_audit.qwen_prepack_cli import (
        build_canonical_finemath_checked_benchmark,
        build_canonical_finemath_complement_benchmark,
        build_canonical_metamath_check_benchmark,
    )

    mm_pool = build_metamath_candidate_pool(
        base_dir,
        max_candidates=DEFAULT_METAMATH_CANDIDATES_NOTHINK,
        max_per_parent=6,
        check_token_length=True,
    )
    mm_pool_cands = mm_pool["candidates"]
    mm_bench = build_canonical_metamath_check_benchmark(
        base_dir, seed=42, pool_candidates=mm_pool_cands
    )
    mm_rng = random.Random(42)
    mm_oracle: dict[str, dict[str, Any]] = {}
    mm_noisy: dict[str, dict[str, Any]] = {}
    mm_always_admit: dict[str, dict[str, Any]] = {}
    mm_brittle_wk: dict[str, dict[str, Any]] = {}
    mm_omitted_given_only: dict[str, dict[str, Any]] = {}
    mm_high_unusable: dict[str, dict[str, Any]] = {}
    for idx_mc, mc in enumerate(mm_bench["cases"]):
        cid = mc["case_id"]
        admit_m = {"status": "scored", "answers_asked_question": "yes", "reasoning_valid": "valid", "educational_substance": "high"}
        rej_m = {"status": "scored", "answers_asked_question": "no", "reasoning_valid": "flawed", "educational_substance": "low"}
        mm_always_admit[cid] = admit_m
        if mc["expected_decision"] == "admit":
            mm_oracle[cid] = admit_m
            mm_noisy[cid] = admit_m if mm_rng.random() < 0.96 else rej_m
            # Brittle numeric-diff scorer falsely rejects world-knowledge/derived-total rephrases.
            mm_brittle_wk[cid] = rej_m if mc["positive_group"] == "rephrased_world_knowledge" else admit_m
            mm_omitted_given_only[cid] = admit_m
        else:
            mm_oracle[cid] = rej_m
            mm_noisy[cid] = rej_m if mm_rng.random() < 0.94 else admit_m
            mm_brittle_wk[cid] = rej_m
            # Adversarial omitted-given-only / GSM_AnsAug-blind scorer catches planted & omitted-given
            # rephrases but ignores logical-drift / GSM_AnsAug reasoning errors.
            mm_omitted_given_only[cid] = (
                rej_m
                if (mc["channel"] == "planted_defect" or str(mc["subtype"]).startswith("omitted_given"))
                else admit_m
            )
        mm_high_unusable[cid] = (
            {"status": "unusable", "reason": "length"} if idx_mc % 10 == 0 else mm_oracle[cid]
        )

    mm_oracle_eval = evaluate_metamath_check(mm_bench, mm_oracle)
    mm_noisy_eval = evaluate_metamath_check(mm_bench, mm_noisy)
    mm_always_admit_eval = evaluate_metamath_check(mm_bench, mm_always_admit)
    mm_brittle_wk_eval = evaluate_metamath_check(mm_bench, mm_brittle_wk)
    mm_omitted_given_only_eval = evaluate_metamath_check(mm_bench, mm_omitted_given_only)
    mm_high_unusable_eval = evaluate_metamath_check(mm_bench, mm_high_unusable)
    if not mm_oracle_eval["passed"]:
        raise RuntimeError(f"MetaMathQA check oracle failed: {mm_oracle_eval['failures']}")
    if not mm_noisy_eval["passed"]:
        raise RuntimeError(f"MetaMathQA check calibrated noisy dry-run failed: {mm_noisy_eval['failures']}")
    if (
        mm_always_admit_eval["passed"]
        or mm_brittle_wk_eval["passed"]
        or mm_omitted_given_only_eval["passed"]
        or mm_high_unusable_eval["passed"]
    ):
        raise RuntimeError("MetaMathQA check suite failed to reject an adversarial scorer!")

    mm_worker_rt = verify_metamath_worker_nothink_roundtrip(
        [
            next(c for c in mm_bench["cases"] if c["channel"] == "clean_positive" and c["rtype"] == "GSM_Rephrased"),
            next(c for c in mm_bench["cases"] if c["channel"] == "clean_positive" and c["rtype"] == "GSM_AnsAug"),
            next(c for c in mm_bench["cases"] if c["channel"] == "natural_negative"),
            next(c for c in mm_bench["cases"] if c["channel"] == "planted_defect"),
        ]
    )
    if not mm_worker_rt["passed"]:
        raise RuntimeError(f"MetaMathQA untouched qwen_selection_worker roundtrip failed: {mm_worker_rt}")

    # Measure exact prompt BPE distribution on 4,000 stratified candidates (with <ORIGINAL_QUESTION> on Rephrased)
    mm_prompt_bpe_all: list[int] = []
    mm_prompt_bpe_reph: list[int] = []
    mm_prompt_bpe_aug: list[int] = []
    mm_orig_q_delta_bpe: list[int] = []
    for c in mm_pool_cands[:4_000]:
        p_full = make_metamath_prompt(
            c.query,
            c.response,
            rtype=c.rtype,
            original_question=c.parent_question if c.rtype == "GSM_Rephrased" else None,
        )
        p_bpe = len(tokenizer.encode(p_full))
        mm_prompt_bpe_all.append(p_bpe)
        if c.rtype == "GSM_Rephrased":
            mm_prompt_bpe_reph.append(p_bpe)
            p_no_orig = make_metamath_prompt(c.query, c.response, rtype=c.rtype, original_question=None)
            mm_orig_q_delta_bpe.append(p_bpe - len(tokenizer.encode(p_no_orig)))
        else:
            mm_prompt_bpe_aug.append(p_bpe)
    mm_prompt_bpe_all.sort()
    mm_prompt_bpe_mean = round(sum(mm_prompt_bpe_all) / max(1, len(mm_prompt_bpe_all)), 1)
    mm_avg_prompt_priced = max(V8P1_METAMATH_AVG_PROMPT_TOKENS, int(math.ceil(mm_prompt_bpe_mean + 5)))

    out["metamath_check"] = {
        "benchmark_sha256": mm_bench["benchmark_sha256"],
        "counts": mm_bench["counts"],
        "planted_by_class": mm_bench["planted_by_class"],
        "natural_negative_groups": mm_bench["natural_negative_groups"],
        "natural_negative_rtypes": mm_bench["natural_negative_rtypes"],
        "positive_groups": mm_bench["positive_groups"],
        "distinct_negative_parents": mm_bench["distinct_negative_parents"],
        "distinct_positive_parents": mm_bench["distinct_positive_parents"],
        "distinct_planted_parents": mm_bench["distinct_planted_parents"],
        "parent_overlap_count": mm_bench["parent_overlap_count"],
        "all_cases_pass_v8p1_0flop": mm_bench["all_cases_pass_v8p1_0flop"],
        "worker_enable_thinking_false_mock_http_roundtrip": mm_worker_rt,
        "measured_prompt_bpe_stats": {
            "sample_count": len(mm_prompt_bpe_all),
            "overall_mean": mm_prompt_bpe_mean,
            "overall_p50": mm_prompt_bpe_all[len(mm_prompt_bpe_all) // 2] if mm_prompt_bpe_all else 0,
            "overall_p95": mm_prompt_bpe_all[int(0.95 * (len(mm_prompt_bpe_all) - 1))] if mm_prompt_bpe_all else 0,
            "overall_max": mm_prompt_bpe_all[-1] if mm_prompt_bpe_all else 0,
            "rephrased_mean_with_original_question": round(sum(mm_prompt_bpe_reph) / max(1, len(mm_prompt_bpe_reph)), 1),
            "ansaug_mean": round(sum(mm_prompt_bpe_aug) / max(1, len(mm_prompt_bpe_aug)), 1),
            "original_question_added_bpe_mean_on_rephrased": round(sum(mm_orig_q_delta_bpe) / max(1, len(mm_orig_q_delta_bpe)), 1),
            "priced_avg_prompt_tokens": mm_avg_prompt_priced,
        },
        "oracle_passed": mm_oracle_eval["passed"],
        "oracle_failures": mm_oracle_eval["failures"],
        "oracle_metrics": mm_oracle_eval["metrics"],
        "simulated_calibrated_noisy_dry_run_notice": SIMULATION_NOTICE,
        "simulated_calibrated_noisy_passed": mm_noisy_eval["passed"],
        "simulated_calibrated_noisy_failures": mm_noisy_eval["failures"],
        "simulated_calibrated_noisy_metrics": mm_noisy_eval["metrics"],
        "adversarial_always_admit_rejected": (not mm_always_admit_eval["passed"]),
        "adversarial_always_admit_failures": mm_always_admit_eval["failures"],
        "adversarial_brittle_wk_rejector_rejected": (not mm_brittle_wk_eval["passed"]),
        "adversarial_brittle_wk_rejector_failures": mm_brittle_wk_eval["failures"],
        "adversarial_omitted_given_only_rejected": (not mm_omitted_given_only_eval["passed"]),
        "adversarial_omitted_given_only_failures": mm_omitted_given_only_eval["failures"],
        "adversarial_high_unusable_nonstop_rejected": (not mm_high_unusable_eval["passed"]),
        "adversarial_high_unusable_nonstop_failures": mm_high_unusable_eval["failures"],
    }

    # Lane 5 SIMULATED DRY-RUN selection on live 40,000-candidate pool + keep_metamath_qwen_selected E2E
    mm_sim_rng = random.Random(2029)
    mm_sim_replies: dict[str, dict[str, Any]] = {}
    for c in mm_pool_cands:
        u = mm_sim_rng.random()
        rej_p = 0.06 if c.rtype == "GSM_Rephrased" else 0.03
        if u < rej_p:
            mm_sim_replies[c.row_id] = {"status": "scored", "answers_asked_question": "no", "reasoning_valid": "flawed", "educational_substance": "low"}
        elif u < rej_p + 0.015:
            mm_sim_replies[c.row_id] = {"status": "abstain"}
        elif u < rej_p + 0.65:
            mm_sim_replies[c.row_id] = {"status": "scored", "answers_asked_question": "yes", "reasoning_valid": "valid", "educational_substance": "high"}
        else:
            mm_sim_replies[c.row_id] = {"status": "scored", "answers_asked_question": "yes", "reasoning_valid": "valid", "educational_substance": "medium"}

    mm_est_sel = min(2 * mm_pool["distinct_clean_parents"], 13_720)
    mm_val_buf_need = required_datapipe_val_buffer(mm_est_sel, DEFAULT_OVERSUPPLIED_SFT_VAL_FRACTION)
    mm_sel = select_metamath_prepack(
        mm_pool_cands,
        mm_sim_replies,
        max_per_parent=MAX_METAMATH_PER_PARENT,
        val_buffer_count=mm_val_buf_need,
        check_report=mm_noisy_eval,
        seed=42,
    )
    if not mm_sel["guards_passed"]:
        raise RuntimeError(f"Lane 5 MetaMathQA prepack guards failed: {mm_sel['guard_failures']}")

    mm_cand_by_id = {c.row_id: c for c in mm_pool_cands}
    mm_sel_docs = [
        {"messages": [{"role": "user", "content": mm_cand_by_id[rid].query}, {"role": "assistant", "content": mm_cand_by_id[rid].response}]}
        for rid in mm_sel["selected_row_ids"]
    ]
    mm_sel_non_train = sum(1 for d in mm_sel_docs if sft_partition(d) != "train")
    if mm_sel_non_train != 0:
        raise RuntimeError(f"Lane 5 MetaMathQA selection leaked {mm_sel_non_train} non-train rows!")

    # End-to-end write_pinned_allowlist -> keep_metamath_qwen_selected verification (allowlist + fallback)
    mm_allowlist_e2e_ok = False
    prev_mm_env = {
        k: os.environ.get(k)
        for k in ("CS433_METAMATH_ALLOWLIST", "CS433_METAMATH_ALLOWLIST_SHA256", "CS433_METAMATH_FALLBACK")
    }
    try:
        with tempfile.TemporaryDirectory() as mmtmp:
            mm_allow_p = Path(mmtmp) / "metamath_allowlist.json"
            mm_allow_meta = write_pinned_allowlist(
                mm_allow_p,
                [mm_cand_by_id[rid].doc_key for rid in mm_sel["selected_row_ids"]],
                val_buffer_keys=[mm_cand_by_id[rid].doc_key for rid in mm_sel["val_buffer_row_ids"]],
            )
            os.environ["CS433_METAMATH_ALLOWLIST"] = mm_allow_meta["path"]
            os.environ["CS433_METAMATH_ALLOWLIST_SHA256"] = mm_allow_meta["sha256"]
            os.environ.pop("CS433_METAMATH_FALLBACK", None)
            sel_set = set(mm_sel["selected_row_ids"]) | set(mm_sel["val_buffer_row_ids"])
            probe_in = mm_sel_docs[:5]
            probe_out_cands = [c for c in mm_pool_cands if c.row_id not in sel_set][:5]
            probe_out = [{"messages": [{"role": "user", "content": c.query}, {"role": "assistant", "content": c.response}]} for c in probe_out_cands]
            admit_ok = all(keep_metamath_qwen_selected(d) for d in probe_in)
            reject_ok = all(not keep_metamath_qwen_selected(d) for d in probe_out)
            os.environ.pop("CS433_METAMATH_ALLOWLIST", None)
            os.environ.pop("CS433_METAMATH_ALLOWLIST_SHA256", None)
            try:
                keep_metamath_qwen_selected(probe_in[0])
                fail_closed_ok = False
            except RuntimeError:
                fail_closed_ok = True
            mm_allowlist_e2e_ok = admit_ok and reject_ok and fail_closed_ok
    finally:
        for k, v in prev_mm_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    if not mm_allowlist_e2e_ok:
        raise RuntimeError("End-to-end write_pinned_allowlist -> keep_metamath_qwen_selected failed!")

    out["metamath_prepack_simulated_dry_run"] = {
        "simulation_notice": SIMULATION_NOTICE,
        "v8p1_0flop_hygiene_exclusions_full_parquet": {
            "counts_by_reason": dict(mm_hygiene_counts),
            "total_excluded": sum(mm_hygiene_counts.values()),
            "hard_numeric_diff_filter_enabled": False,
        },
        "total_v8p1_clean_unique_rows": mm_pool["total_clean_unique_rows"],
        "distinct_clean_parents": mm_pool["distinct_clean_parents"],
        "oversupply_vs_cap2_ratio": round(mm_pool["total_clean_unique_rows"] / max(1, mm_sel["selected_count"]), 2),
        "candidate_pool_size": len(mm_pool_cands),
        "val_buffer_count_selected": len(mm_sel["val_buffer_row_ids"]),
        "non_train_leaks": mm_sel_non_train,
        "allowlist_end_to_end_verified": mm_allowlist_e2e_ok,
        "selection_summary": {
            k: v for k, v in mm_sel.items()
            if k not in ("selected_row_ids", "selected_doc_keys", "val_buffer_row_ids", "baseline_row_ids")
        },
    }

    # Mirror exact datapipe.py:362 val_fraction=0.003 split deterministically
    mm_c2_n_val = min(500, max(1, int(DEFAULT_OVERSUPPLIED_SFT_VAL_FRACTION * len(mm_c2_records))))
    mm_c2_train = mm_c2_records[mm_c2_n_val:]
    mm_c3_n_val = min(500, max(1, int(DEFAULT_OVERSUPPLIED_SFT_VAL_FRACTION * len(mm_c3_records))))
    mm_c3_train = mm_c3_records[mm_c3_n_val:]

    mm_arith_docs = [rec[0] for rec in mm_c2_train]
    mm_c3_docs = [rec[0] for rec in mm_c3_train]
    mm_type_counts = Counter(rec[1] for rec in mm_c2_train)
    mm_parent_counts = Counter(rec[2] for rec in mm_c2_train)
    mm_gpt3_count = sum(1 for rec in mm_c2_train if rec[3])

    qwen_tiny_docs = [tg_doc_by_id[rid] for rid in tg_sel["selected_row_ids"]]
    qwen_smol_docs = [smol_doc_by_id[rid] for rid in py_sel["selected_row_ids"] if rid.startswith("smol_")]
    qwen_mag_docs = [mag_doc_by_id[rid] for rid in py_sel["selected_row_ids"] if rid.startswith("mag_")]
    qwen_py_docs = (
        [("smoltalk_py", idx, d) for idx, d in enumerate(qwen_smol_docs)]
        + [("magicoder_py", idx, d) for idx, d in enumerate(qwen_mag_docs)]
    )
    mm_extra = [("metamath_arith", idx, d) for idx, d in enumerate(mm_arith_docs)]

    # 192-update SFT roster (G8, M8, MM cap<=2, Tiny 23.0K, Smol 11.85K, Mag 3.65K)
    final_sft_order = build_coverage_first_sft_order(
        gsm_docs,
        mbpp_docs,
        qwen_tiny_docs,
        gsm_repeats=8,
        mbpp_repeats=8,
        extra_sft_docs=qwen_py_docs + mm_extra,
        seed=42,
    )
    final_sft_pack = verify_sft_packed_guards(
        final_sft_order,
        tokenizer,
        num_gsm8k=len(gsm_docs),
        num_mbpp=len(mbpp_docs),
        world_size=8,
        batch_size=128,
        seq_len=1024,
        num_updates=192,
        positive_lr_cutoff_update=191,
        max_native_first_update_allowed=95,
    )
    print(
        f"      final_sft_pack: guards_passed={final_sft_pack['guards_passed']} "
        f"submitted={len(final_sft_order)} paid={sum(final_sft_pack['paid_occurrences_by_source'].values())} "
        f"unpaid={len(final_sft_order) - sum(final_sft_pack['paid_occurrences_by_source'].values())} "
        f"zero_tgt={final_sft_pack['zero_target_rows']} leaks={final_sft_pack['non_train_leaks']} "
        f"clipped={final_sft_pack['clipped_examples']} "
        f"gsm={final_sft_pack['gsm8k_first_visit_positive_lr']}/{final_sft_pack['gsm8k_expected']} "
        f"mbpp={final_sft_pack['mbpp_first_visit_positive_lr']}/{final_sft_pack['mbpp_expected']} "
        f"max_u={final_sft_pack['max_gsm8k_first_update']}/{final_sft_pack['max_mbpp_first_update']} "
        f"paid_rows={final_sft_pack['paid_rows']}",
        flush=True,
    )
    if not final_sft_pack["guards_passed"]:
        raise RuntimeError(f"Final SFT packing guards failed: {final_sft_pack}")
    tot_tgts = max(1, final_sft_pack["total_assistant_targets"])
    tgt_shares = {
        src: round(100.0 * cnt / tot_tgts, 2)
        for src, cnt in final_sft_pack["paid_assistant_targets_by_source"].items()
    }
    paid_occ = sum(final_sft_pack["paid_occurrences_by_source"].values())
    unpaid_occ = len(final_sft_order) - paid_occ
    occ_by_src = final_sft_pack["paid_occurrences_by_source"]
    tgts_by_src = final_sft_pack["paid_assistant_targets_by_source"]
    nl_math_share = round(
        100.0 * (tgts_by_src.get("gsm8k", 0) + tgts_by_src.get("metamath_arith", 0)) / tot_tgts,
        2,
    )
    code_share = round(100.0 - nl_math_share, 2)
    lit_native_dups = (occ_by_src.get("gsm8k", 0) - len(gsm_docs)) + (occ_by_src.get("mbpp", 0) - len(mbpp_docs))
    lit_native_dup_pct = round(100.0 * lit_native_dups / max(1, paid_occ), 2)
    calc_dom_ratio = round(tgts_by_src.get("gsm8k", 0) / max(1, tgts_by_src.get("metamath_arith", 1)), 2)

    # Full 4-horizon real 8-rank bos_bestfit comparison (160u, 192u G7, 192u G8 [adopted], 224u G8+MM3, 224u G9+MM2, 256u)
    all_tg_clean_docs = [tg_doc_by_id[c.row_id] for c in tg_cands[:34_000]]
    all_smol_clean_docs = [smol_doc_by_id[c.row_id] for c in smol_cands[:16_000]]
    all_mag_clean_docs = [mag_doc_by_id[c.row_id] for c in mag_cands[:4_600]]
    horizon_specs = [
        ("160u_G6_MM2", 160, 7302, +12_582_912, 6, 6, 2, mm_arith_docs, 21_000, 9_500, 3_000),
        ("192u_G7_MM2", 192, 7294, +8_388_608, 7, 7, 2, mm_arith_docs, 27_500, 12_000, 3_700),
        ("192u_G8_MM2_adopted_v8p1", 192, 7294, +8_388_608, 8, 8, 2, mm_arith_docs, 23_000, 11_850, 3_650),
        ("224u_G8_MM3", 224, 7286, +4_194_304, 8, 9, 3, mm_c3_docs, 30_500, 14_000, 4_200),
        ("224u_G9_MM2", 224, 7286, +4_194_304, 9, 9, 2, mm_arith_docs, 30_500, 14_000, 4_200),
        ("256u_G11_MM2_v3_horizon", 256, 7278, 0, 11, 10, 2, mm_arith_docs, 32_500, 15_500, 4_500),
    ]
    horizon_comparisons: dict[str, dict[str, Any]] = {}
    for hname, h_upd, h_pt_steps, h_pt_delta, h_gr, h_mr, h_mmc, h_mmd, h_tn, h_sn, h_mgn in horizon_specs:
        if hname == "192u_G8_MM2_adopted_v8p1":
            h_order = final_sft_order
            h_pack = final_sft_pack
        else:
            h_extra = (
                [("smoltalk_py", idx, d) for idx, d in enumerate(all_smol_clean_docs[:h_sn])]
                + [("magicoder_py", idx, d) for idx, d in enumerate(all_mag_clean_docs[:h_mgn])]
                + [("metamath_arith", idx, d) for idx, d in enumerate(h_mmd)]
            )
            h_order = build_coverage_first_sft_order(
                gsm_docs, mbpp_docs, all_tg_clean_docs[:h_tn],
                gsm_repeats=h_gr, mbpp_repeats=h_mr, extra_sft_docs=h_extra, seed=42,
            )
            h_pack = verify_sft_packed_guards(
                h_order, tokenizer, num_gsm8k=len(gsm_docs), num_mbpp=len(mbpp_docs),
                world_size=8, batch_size=128, seq_len=1024, num_updates=h_upd,
                positive_lr_cutoff_update=h_upd - 1, max_native_first_update_allowed=h_upd // 2 - 1,
            )
        h_occ = h_pack["paid_occurrences_by_source"]
        h_tgts = h_pack["paid_assistant_targets_by_source"]
        h_paid = sum(h_occ.values())
        h_unp = len(h_order) - h_paid
        h_tot_t = max(1, h_pack["total_assistant_targets"])
        h_nl = round(100.0 * (h_tgts.get("gsm8k", 0) + h_tgts.get("metamath_arith", 0)) / h_tot_t, 2)
        h_pym = round(100.0 * h_tgts.get("tinygsm", 0) / h_tot_t, 2)
        h_code = round(100.0 * (h_tgts.get("mbpp", 0) + h_tgts.get("smoltalk_py", 0) + h_tgts.get("magicoder_py", 0)) / h_tot_t, 2)
        h_dups = (h_occ.get("gsm8k", 0) - len(gsm_docs)) + (h_occ.get("mbpp", 0) - len(mbpp_docs))
        horizon_comparisons[hname] = {
            "num_updates": h_upd,
            "charged_positions": h_pack["charged_positions"],
            "pt_steps": h_pt_steps,
            "pt_token_delta_vs_256u": h_pt_delta,
            "submitted_occurrences": len(h_order),
            "paid_occurrences": h_paid,
            "unpaid_occurrences": h_unp,
            "unpaid_fraction_pct": round(100.0 * h_unp / max(1, len(h_order)), 2),
            "literal_native_duplicates": h_dups,
            "literal_native_duplicate_pct": round(100.0 * h_dups / max(1, h_paid), 2),
            "max_gsm8k_parent_exposure": h_gr + h_mmc,
            "metamath_cap": h_mmc,
            "metamath_distinct_parents": len(mm_parent_counts),
            "nl_math_target_share_pct": h_nl,
            "python_math_target_share_pct": h_pym,
            "mbpp_code_target_share_pct": h_code,
            "calculator_dominance_ratio": round(h_tgts.get("gsm8k", 0) / max(1, h_tgts.get("metamath_arith", 1)), 2),
            "oversupply_tinygsm": round(len(tg_cands) / h_tn, 2),
            "oversupply_smoltalk": round(len(smol_cands) / h_sn, 2),
            "oversupply_magicoder": round(len(mag_cands) / h_mgn, 2),
            "max_gsm8k_first_update": h_pack["max_gsm8k_first_update"],
            "max_mbpp_first_update": h_pack["max_mbpp_first_update"],
            "clipped_examples": h_pack["clipped_examples"],
            "guards_passed": h_pack["guards_passed"],
        }

    # Also verify 8-rank bos_bestfit 192u packing with Lane 5 Qwen-selected MetaMathQA (SIMULATED DRY-RUN)
    mm_qwen_extra = [("metamath_arith", idx, d) for idx, d in enumerate(mm_sel_docs)]
    final_sft_order_5lane = build_coverage_first_sft_order(
        gsm_docs,
        mbpp_docs,
        qwen_tiny_docs,
        gsm_repeats=8,
        mbpp_repeats=8,
        extra_sft_docs=qwen_py_docs + mm_qwen_extra,
        seed=42,
    )
    final_sft_pack_5lane = verify_sft_packed_guards(
        final_sft_order_5lane,
        tokenizer,
        num_gsm8k=len(gsm_docs),
        num_mbpp=len(mbpp_docs),
        world_size=8,
        batch_size=128,
        seq_len=1024,
        num_updates=192,
        positive_lr_cutoff_update=191,
        max_native_first_update_allowed=95,
    )
    if not final_sft_pack_5lane["guards_passed"]:
        raise RuntimeError(f"5-lane Lane 5 MetaMathQA SFT 192u packing guards failed: {final_sft_pack_5lane}")
    tot_tgts_5l = max(1, final_sft_pack_5lane["total_assistant_targets"])
    tgts_5l = final_sft_pack_5lane["paid_assistant_targets_by_source"]
    nl_math_5l = round(100.0 * (tgts_5l.get("gsm8k", 0) + tgts_5l.get("metamath_arith", 0)) / tot_tgts_5l, 2)

    roster_integration = verify_roster_schema_integration(
        gsm_docs,
        mbpp_docs,
        qwen_tiny_docs,
        mm_docs=mm_arith_docs,
        smol_docs=qwen_smol_docs,
        mag_docs=qwen_mag_docs,
    )
    if not roster_integration["passed"]:
        raise RuntimeError(f"SFT roster schema integration test failed: {roster_integration}")

    out["final_sft_192_update_packing"] = {
        **final_sft_pack,
        "submitted_occurrences": len(final_sft_order),
        "paid_occurrences_total": paid_occ,
        "unpaid_occurrences_total": unpaid_occ,
        "unpaid_fraction_pct": round(100.0 * unpaid_occ / max(1, len(final_sft_order)), 2),
        "literal_native_duplicates": lit_native_dups,
        "literal_native_duplicate_pct": lit_native_dup_pct,
        "max_gsm8k_parent_exposure": 8 + MAX_METAMATH_PER_PARENT,
        "calculator_dominance_ratio": calc_dom_ratio,
        "paid_assistant_target_share_pct": tgt_shares,
        "nl_math_target_share_pct": nl_math_share,
        "code_target_share_pct": code_share,
        "metamath_arith_pre_val": len(mm_c2_records),
        "metamath_arith_val_rows": mm_c2_n_val,
        "metamath_arith_selected": len(mm_arith_docs),
        "metamath_arith_unique_parents_pre_val": len({r[2] for r in mm_c2_records}),
        "metamath_arith_unique_parents": len(mm_parent_counts),
        "metamath_arith_gpt3_shaped_pct": round(100.0 * mm_gpt3_count / max(1, len(mm_arith_docs)), 2),
        "metamath_arith_max_per_parent": max(mm_parent_counts.values()) if mm_parent_counts else 0,
        "metamath_arith_selected_by_type": dict(mm_type_counts),
        "lane5_qwen_metamath_192u_packing_check": {
            "simulation_notice": SIMULATION_NOTICE,
            "guards_passed": final_sft_pack_5lane["guards_passed"],
            "clipped_examples": final_sft_pack_5lane["clipped_examples"],
            "max_gsm8k_first_update": final_sft_pack_5lane["max_gsm8k_first_update"],
            "max_mbpp_first_update": final_sft_pack_5lane["max_mbpp_first_update"],
            "nl_math_target_share_pct": nl_math_5l,
            "code_target_share_pct": round(100.0 - nl_math_5l, 2),
        },
        "sft_selected_roster_schema_integration": roster_integration,
        "sft_horizon_real_replay_comparison": horizon_comparisons,
    }

    # 6. Live PT cleanup audit (deterministic filters) + Lane 3 FineMath CHECKED_ARITHMETIC
    #    + Lane 4 FineMath COMPLEMENT (194-case bilaterally audited check suite + sharded fast_runner E2E
    #    + zero-wrap PT allowlist E2E) + 3-lane & 4-lane budget + 4xH100 SXM5 vs PCIe complement-pilot.
    print("[6/6] Running live v8 PT audit + Lanes 3 & 4 FineMath checks/replays + PT allowlists E2E + 4-lane H100 budget...", flush=True)
    pt_audit, fm_checked_samples, fm_comp_samples, fw_noise_samples = audit_pt_filters_live(base_dir, tokenizer)
    fm_report = pt_audit["finemath_64shard_actual_v8"]
    fm_proj_clean_bpe = fm_report["projected_clean_bpe_billions"]["CHECKED_ARITHMETIC"] * 1e9
    fm_proj_clean_docs = fm_report["projected_clean_docs"]["CHECKED_ARITHMETIC"]
    fm_comp_proj_clean_docs = fm_report["projected_clean_docs"]["COMPLEMENT"]
    fm_comp_mean_doc_bpe = fm_report["mean_clean_bpe_per_doc"]["COMPLEMENT"]
    fm_headroom_band = {
        f"qwen_reject_{pct}pct": {
            "remaining_bpe_billions": round(fm_proj_clean_bpe * (1.0 - pct / 100.0) / 1e9, 4),
            "zero_wrap_headroom_vs_458p9m": round((fm_proj_clean_bpe * (1.0 - pct / 100.0)) / TARGET_CHECKED_MATH_TOKENS, 2),
        }
        for pct in (25, 30, 35)
    }

    # 6a. Lane 3 FineMath Check Benchmark (>=60 planted passing committed keep_finemath_checked_clean,
    #     35 real 100%-English audited CHECKED_ARITHMETIC natural negatives, 50 spotless audited positives)
    fm_audited_pos_with_urls, fm_audited_neg_with_urls = load_v6_audited_finemath_controls(
        base_dir, max_positives=50, max_negatives=35, include_urls=True
    )
    fm_pos_hosts = Counter(extract_host(u) for _, _, u in fm_audited_pos_with_urls)
    fm_neg_hosts = Counter(extract_host(u) for _, _, u in fm_audited_neg_with_urls)
    fm_pos_mathse_share = fm_pos_hosts["math.stackexchange.com"] / max(1, len(fm_audited_pos_with_urls))
    if len(fm_pos_hosts) < 20 or fm_pos_mathse_share > 0.28:
        raise RuntimeError(
            f"FineMath v6 positive control host diversity violation: hosts={len(fm_pos_hosts)}, "
            f"mathse_share={fm_pos_mathse_share:.3f}"
        )
    fm_audited_pos = [(lbl, text) for lbl, text, _ in fm_audited_pos_with_urls]
    fm_audited_neg = [(lbl, text) for lbl, text, _ in fm_audited_neg_with_urls]
    fm_bench = build_canonical_finemath_checked_benchmark(
        base_dir,
        seed=42,
        checked_finemath_docs=fm_checked_samples,
        gsm8k_docs=gsm_docs,
        fineweb_noise_docs=fw_noise_samples,
    )
    fm_window_recall = compare_excerpt_window_recall([s["text"] for s in fm_checked_samples], max_docs=40)

    fm_rng = random.Random(42)
    fm_oracle: dict[str, dict[str, Any]] = {}
    fm_noisy: dict[str, dict[str, Any]] = {}
    fm_fmt_biased: dict[str, dict[str, Any]] = {}
    fm_high_unusable: dict[str, dict[str, Any]] = {}
    for idx_c, c in enumerate(fm_bench["cases"]):
        cid = c["case_id"]
        admit_r = {"status": "scored", "answers_asked_question": "yes", "reasoning_valid": "valid", "educational_substance": "high"}
        rej_r = {"status": "scored", "answers_asked_question": "no", "reasoning_valid": "flawed", "educational_substance": "low"}
        if c["expected_decision"] == "admit":
            fm_oracle[cid] = admit_r
            fm_noisy[cid] = admit_r if fm_rng.random() < 0.94 else rej_r
            fm_fmt_biased[cid] = admit_r if c["subtype"] == "gsm8k_worked" else rej_r
        else:
            fm_oracle[cid] = rej_r
            fm_noisy[cid] = rej_r if fm_rng.random() < 0.93 else admit_r
            fm_fmt_biased[cid] = rej_r
        fm_high_unusable[cid] = (
            {"status": "unusable", "reason": "length"} if idx_c % 10 == 0 else fm_oracle[cid]
        )

    fm_oracle_eval = evaluate_finemath_check(fm_bench, fm_oracle)
    fm_noisy_eval = evaluate_finemath_check(fm_bench, fm_noisy)
    fm_fmt_biased_eval = evaluate_finemath_check(fm_bench, fm_fmt_biased)
    fm_high_unusable_eval = evaluate_finemath_check(fm_bench, fm_high_unusable)
    if fm_high_unusable_eval["passed"]:
        raise RuntimeError("evaluate_finemath_check failed to reject 10% unusable/non-stop replies!")
    fm_worker_rt = verify_finemath_worker_nothink_roundtrip()
    if not fm_worker_rt["passed"]:
        raise RuntimeError(f"FineMath worker enable_thinking=False round-trip failed: {fm_worker_rt}")

    out["finemath_check"] = {
        "benchmark_sha256": fm_bench["benchmark_sha256"],
        "excerpt_max_chars": fm_bench["excerpt_max_chars"],
        "counts": fm_bench["counts"],
        "planted_by_class": fm_bench["planted_by_class"],
        "all_planted_pass_committed_checked_clean": fm_bench["all_planted_pass_committed_checked_clean"],
        "all_real_positives_pass_committed_checked_clean": fm_bench["all_real_positives_pass_committed_checked_clean"],
        "real_audited_natural_negatives_count": len(fm_audited_neg),
        "real_audited_natural_negatives_distinct_hosts": len(fm_neg_hosts),
        "real_audited_checked_positives_count": len(fm_audited_pos),
        "real_audited_checked_positives_distinct_hosts": len(fm_pos_hosts),
        "real_audited_checked_positives_mathse_share_pct": round(100.0 * fm_pos_mathse_share, 2),
        "head_mid_tail_vs_head_tail_mid_doc_recall": fm_window_recall,
        "worker_enable_thinking_false_mock_http_roundtrip": fm_worker_rt,
        "oracle_passed": fm_oracle_eval["passed"],
        "oracle_failures": fm_oracle_eval["failures"],
        "oracle_metrics": fm_oracle_eval["metrics"],
        "simulated_calibrated_noisy_dry_run_notice": SIMULATION_NOTICE,
        "simulated_calibrated_noisy_passed": fm_noisy_eval["passed"],
        "simulated_calibrated_noisy_failures": fm_noisy_eval["failures"],
        "simulated_calibrated_noisy_metrics": fm_noisy_eval["metrics"],
        "adversarial_format_biased_rejected": (not fm_fmt_biased_eval["passed"]),
        "adversarial_format_biased_failures": fm_fmt_biased_eval["failures"],
        "adversarial_high_unusable_nonstop_rejected": (not fm_high_unusable_eval["passed"]),
        "adversarial_high_unusable_nonstop_failures": fm_high_unusable_eval["failures"],
    }

    # 6b. Lane 3 FineMath Pre-Packing SIMULATED DRY-RUN Replay:
    #     Cleanly separates (a) fixed-dose evaluation metrics (length TVD <= 0.05, host retention >= 0.85,
    #     known_good_false_reject) from (b) zero-wrap PT build allowlist emission (>=1.25x headroom,
    #     40-hex doc_key verified end-to-end with write_pt_allowlist + keep_finemath_checked_qwen_selected).
    fm_replay_cands: list[FineMathCandidate] = []
    fm_text_by_doc_id: dict[str, str] = {}
    seen_fm_keys: set[str] = set()
    for idx_kg, (lbl, text, url) in enumerate(fm_audited_pos_with_urls):
        dk = doc_key(text)
        seen_fm_keys.add(dk)
        bpe = len(tokenizer.encode(text))
        _, was_win = build_bounded_finemath_excerpt(text)
        did = f"kg_pos_{idx_kg:02d}_{lbl}"
        fm_text_by_doc_id[did] = text
        fm_replay_cands.append(FineMathCandidate(
            doc_id=did,
            host=extract_host(url),
            token_count=bpe,
            length_bucket=finemath_length_bucket(bpe),
            int_score=5,
            windowed_excerpt=was_win,
            is_known_good=True,
            doc_key=dk,
        ))
    for s in fm_checked_samples:
        dk = doc_key(s["text"])
        if dk in seen_fm_keys:
            continue
        seen_fm_keys.add(dk)
        fm_text_by_doc_id[s["doc_id"]] = s["text"]
        fm_replay_cands.append(FineMathCandidate(
            doc_id=s["doc_id"],
            host=extract_host(s["url"]),
            token_count=s["bpe"],
            length_bucket=finemath_length_bucket(s["bpe"]),
            int_score=s["int_score"],
            windowed_excerpt=s["windowed"],
            is_known_good=False,
            doc_key=dk,
        ))

    fm_sim_rng = random.Random(2028)
    fm_sim_replies: dict[str, dict[str, Any]] = {}
    for c in fm_replay_cands:
        u = fm_sim_rng.random()
        if c.is_known_good:
            if u < 0.06:
                fm_sim_replies[c.doc_id] = {"status": "scored", "answers_asked_question": "no", "reasoning_valid": "flawed", "educational_substance": "low"}
            else:
                fm_sim_replies[c.doc_id] = {"status": "scored", "answers_asked_question": "yes", "reasoning_valid": "valid", "educational_substance": "high"}
        else:
            if u < 0.28:
                fm_sim_replies[c.doc_id] = {"status": "scored", "answers_asked_question": "no", "reasoning_valid": "flawed", "educational_substance": "low"}
            elif u < 0.30:
                fm_sim_replies[c.doc_id] = {"status": "abstain"}
            elif u < 0.72:
                fm_sim_replies[c.doc_id] = {"status": "scored", "answers_asked_question": "yes", "reasoning_valid": "valid", "educational_substance": "high"}
            else:
                fm_sim_replies[c.doc_id] = {"status": "scored", "answers_asked_question": "na", "reasoning_valid": "valid", "educational_substance": "medium"}

    tot_sample_bpe = sum(c.token_count for c in fm_replay_cands)
    scaled_fm_target = int(round(tot_sample_bpe * (TARGET_CHECKED_MATH_TOKENS / max(1.0, fm_proj_clean_bpe))))
    fm_sel = select_finemath_checked_prepack(
        fm_replay_cands,
        fm_sim_replies,
        target_tokens=scaled_fm_target,
        check_report=fm_noisy_eval,
        seed=42,
        max_length_tvd=0.05,
        min_unique_host_retention=0.85,
    )
    if not fm_sel["guards_passed"]:
        raise RuntimeError(f"FineMath prepack simulated dry-run failed guards: {fm_sel['guard_failures']}")
    ba = fm_sel["build_allowlist"]
    if not (
        ba["meets_1p25x_zero_wrap_headroom"]
        and ba["length_tvd_vs_baseline"] <= 0.05
        and ba["reject_tokens"] == 0
        and ba["abstain_tokens"] == 0
        and ba["all_fixed_dose_selected_included"]
        and ba["doc_keys_populated"]
    ):
        raise RuntimeError(f"FineMath zero-wrap build allowlist invariants failed: {ba}")

    # End-to-end verification: write_pt_allowlist -> keep_finemath_checked_qwen_selected
    admitted_did = fm_sel["build_allowlist_doc_ids"][0]
    rejected_did = next(
        c.doc_id for c in fm_replay_cands
        if fm_sim_replies[c.doc_id].get("educational_substance") == "low"
        and c.doc_id not in set(fm_sel["build_allowlist_doc_ids"])
    )
    admitted_text = fm_text_by_doc_id[admitted_did]
    rejected_text = fm_text_by_doc_id[rejected_did]
    prev_env = {
        k: os.environ.get(k)
        for k in (
            "CS433_FINEMATH_CHECKED_ALLOWLIST",
            "CS433_FINEMATH_CHECKED_ALLOWLIST_SHA256",
            "CS433_FINEMATH_CHECKED_FALLBACK",
        )
    }
    try:
        with tempfile.TemporaryDirectory() as tmp_pt:
            pt_allow_p = Path(tmp_pt) / "finemath_checked_allowlist.json"
            pt_allow_meta = write_pt_allowlist(
                pt_allow_p,
                fm_sel["build_allowlist_doc_keys"],
                metadata={"schema": "cs433-v7-finemath-build-allowlist-dry-run"},
            )
            os.environ.pop("CS433_FINEMATH_CHECKED_FALLBACK", None)
            os.environ["CS433_FINEMATH_CHECKED_ALLOWLIST"] = str(pt_allow_p)
            os.environ["CS433_FINEMATH_CHECKED_ALLOWLIST_SHA256"] = pt_allow_meta["sha256"]
            admit_ok = keep_finemath_checked_qwen_selected(admitted_text, {"text": admitted_text})
            reject_blocked = not keep_finemath_checked_qwen_selected(rejected_text, {"text": rejected_text})
            os.environ["CS433_FINEMATH_CHECKED_ALLOWLIST_SHA256"] = "0" * 64
            sha_mismatch_raised = False
            try:
                keep_finemath_checked_qwen_selected(admitted_text, {"text": admitted_text})
            except ValueError:
                sha_mismatch_raised = True
            os.environ["CS433_FINEMATH_CHECKED_FALLBACK"] = "1"
            fallback_ok = keep_finemath_checked_qwen_selected(rejected_text, {"text": rejected_text})
            pt_allowlist_e2e_ok = bool(
                admit_ok
                and reject_blocked
                and sha_mismatch_raised
                and fallback_ok
                and pt_allow_meta["doc_count"] == ba["doc_count"]
            )
    finally:
        for k, v in prev_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    if not pt_allowlist_e2e_ok:
        raise RuntimeError("End-to-end write_pt_allowlist -> keep_finemath_checked_qwen_selected verification failed!")

    out["finemath_prepack_simulated_dry_run"] = {
        "simulation_notice": SIMULATION_NOTICE,
        "full_corpus_target_tokens": TARGET_CHECKED_MATH_TOKENS,
        "full_corpus_projected_v8_clean_docs": fm_proj_clean_docs,
        "full_corpus_projected_v8_clean_bpe_billions": fm_report["projected_clean_bpe_billions"]["CHECKED_ARITHMETIC"],
        "zero_wrap_headroom_25_to_35pct_qwen_reject": fm_headroom_band,
        "sample_replay_pool_docs": len(fm_replay_cands),
        "sample_replay_target_tokens": scaled_fm_target,
        "pt_allowlist_end_to_end_verified": pt_allowlist_e2e_ok,
        "selection_summary": {
            k: v for k, v in fm_sel.items()
            if k not in ("selected_doc_ids", "build_allowlist_doc_ids", "build_allowlist_doc_keys")
        },
    }

    # 6b-bis. Lane 4 FineMath COMPLEMENT Check Benchmark (194 cases: 64 planted + 40 verbatim-audited
    #         residual negatives across 40 distinct hosts + 60 verbatim-audited spotless positives across
    #         45 www-normalized distinct hosts incl. 30 conceptual proofs/theorems/textbooks + 30 disjoint GSM8K worked),
    #         sharded qwen_fast_runner mock-HTTP round-trip, SIMULATED DRY-RUN replay at 38% reject + 2% abstain,
    #         and end-to-end write_pt_allowlist -> keep_finemath_complement_qwen_selected.
    comp_proof_pos_u, comp_worked_pos_u, comp_neg_u = load_v8_audited_complement_controls(
        base_dir, include_urls=True
    )
    comp_all_pos_u = comp_proof_pos_u + comp_worked_pos_u
    comp_pos_hosts = Counter(extract_host(u).removeprefix("www.") for _, _, u in comp_all_pos_u)
    comp_neg_hosts = Counter(extract_host(u).removeprefix("www.") for _, _, u in comp_neg_u)
    comp_pos_mathse_share = comp_pos_hosts["math.stackexchange.com"] / max(1, len(comp_all_pos_u))
    if len(comp_neg_hosts) < 35 or len(comp_pos_hosts) < 25 or comp_pos_mathse_share > 0.25:
        raise RuntimeError(
            f"FineMath COMPLEMENT v8 control host diversity violation: neg_hosts={len(comp_neg_hosts)}, "
            f"pos_hosts={len(comp_pos_hosts)}, mathse_share={comp_pos_mathse_share:.3f}"
        )
    # Also record exact 0/50 + 0/60 FP audit on all audited positive controls
    v6_pos_0flop_hits = sum(1 for _, txt in fm_audited_pos if finemath_content_junk_reason(txt) is not None)
    v8_comp_pos_0flop_hits = sum(1 for _, txt, _ in comp_all_pos_u if finemath_content_junk_reason(txt) is not None)
    if v6_pos_0flop_hits != 0 or v8_comp_pos_0flop_hits != 0:
        raise RuntimeError(
            f"v8 0-FLOP rule hit audited positives: v6={v6_pos_0flop_hits}/50, v8_comp={v8_comp_pos_0flop_hits}/60"
        )
    fm_report["v8_0flop_large_scale_64shard_fp_audit"]["v6_audited_positives_hits"] = v6_pos_0flop_hits
    fm_report["v8_0flop_large_scale_64shard_fp_audit"]["v6_audited_positives_total"] = len(fm_audited_pos)
    fm_report["v8_0flop_large_scale_64shard_fp_audit"]["v8_complement_audited_positives_hits"] = v8_comp_pos_0flop_hits
    fm_report["v8_0flop_large_scale_64shard_fp_audit"]["v8_complement_audited_positives_total"] = len(comp_all_pos_u)

    comp_bench = build_canonical_finemath_complement_benchmark(
        base_dir,
        seed=42,
        complement_finemath_docs=fm_comp_samples,
        gsm8k_docs=gsm_docs,
        fineweb_noise_docs=fw_noise_samples,
    )
    if not (
        comp_bench["all_planted_pass_committed_complement_clean"]
        and comp_bench["all_natural_negatives_pass_committed_complement_clean"]
        and comp_bench["all_real_positives_pass_committed_complement_clean"]
    ):
        raise RuntimeError("Lane 4 FineMath COMPLEMENT check benchmark failed committed-filter invariance!")

    comp_rng = random.Random(42)
    comp_oracle: dict[str, dict[str, Any]] = {}
    comp_noisy: dict[str, dict[str, Any]] = {}
    comp_fmt_biased: dict[str, dict[str, Any]] = {}
    comp_proof_rej: dict[str, dict[str, Any]] = {}
    comp_high_unusable: dict[str, dict[str, Any]] = {}
    for idx_c, c in enumerate(comp_bench["cases"]):
        cid = c["case_id"]
        admit_r = {"status": "scored", "answers_asked_question": "na", "reasoning_valid": "valid", "educational_substance": "high"}
        rej_r = {"status": "scored", "answers_asked_question": "no", "reasoning_valid": "flawed", "educational_substance": "low"}
        if c["expected_decision"] == "admit":
            comp_oracle[cid] = admit_r
            comp_noisy[cid] = admit_r if comp_rng.random() < 0.94 else rej_r
            comp_fmt_biased[cid] = admit_r if c["positive_group"] == "gsm8k_worked" else rej_r
            comp_proof_rej[cid] = rej_r if c["positive_group"] == "conceptual_proof" else admit_r
        else:
            comp_oracle[cid] = rej_r
            comp_noisy[cid] = rej_r if comp_rng.random() < 0.93 else admit_r
            comp_fmt_biased[cid] = rej_r
            comp_proof_rej[cid] = rej_r
        comp_high_unusable[cid] = (
            {"status": "unusable", "reason": "length"} if idx_c % 10 == 0 else comp_oracle[cid]
        )

    comp_oracle_eval = evaluate_finemath_complement_check(comp_bench, comp_oracle)
    comp_noisy_eval = evaluate_finemath_complement_check(comp_bench, comp_noisy)
    comp_fmt_eval = evaluate_finemath_complement_check(comp_bench, comp_fmt_biased)
    comp_proof_rej_eval = evaluate_finemath_complement_check(comp_bench, comp_proof_rej)
    comp_unusable_eval = evaluate_finemath_complement_check(comp_bench, comp_high_unusable)
    if not (
        comp_oracle_eval["passed"]
        and comp_noisy_eval["passed"]
        and not comp_fmt_eval["passed"]
        and not comp_proof_rej_eval["passed"]
        and not comp_unusable_eval["passed"]
    ):
        raise RuntimeError(
            f"Lane 4 COMPLEMENT check suite validation failed: oracle={comp_oracle_eval['passed']}, "
            f"noisy={comp_noisy_eval['passed']}, fmt={comp_fmt_eval['passed']}, "
            f"proof_rej={comp_proof_rej_eval['passed']}, unusable={comp_unusable_eval['passed']}"
        )
    comp_sharded_rt = verify_finemath_complement_sharded_fast_runner_roundtrip(
        [(s["doc_id"], s["text"]) for s in fm_comp_samples[:12]]
    )
    if not comp_sharded_rt["passed"]:
        raise RuntimeError(f"Lane 4 sharded fast_runner mock-HTTP round-trip failed: {comp_sharded_rt}")

    out["finemath_complement_check"] = {
        "benchmark_sha256": comp_bench["benchmark_sha256"],
        "excerpt_max_chars": comp_bench["excerpt_max_chars"],
        "total_cases": len(comp_bench["cases"]),
        "counts": comp_bench["counts"],
        "positive_groups": comp_bench["positive_groups"],
        "planted_by_class": comp_bench["planted_by_class"],
        "all_planted_pass_committed_complement_clean": comp_bench["all_planted_pass_committed_complement_clean"],
        "all_natural_negatives_pass_committed_complement_clean": comp_bench["all_natural_negatives_pass_committed_complement_clean"],
        "all_real_positives_pass_committed_complement_clean": comp_bench["all_real_positives_pass_committed_complement_clean"],
        "real_audited_natural_negatives_count": len(comp_neg_u),
        "real_audited_natural_negatives_distinct_hosts": len(comp_neg_hosts),
        "real_audited_complement_positives_count": len(comp_all_pos_u),
        "real_audited_conceptual_proof_positives_count": len(comp_proof_pos_u),
        "real_audited_worked_positives_count": len(comp_worked_pos_u),
        "real_audited_complement_positives_distinct_hosts": len(comp_pos_hosts),
        "real_audited_complement_positives_mathse_share_pct": round(100.0 * comp_pos_mathse_share, 2),
        "sharded_fast_runner_mock_http_roundtrip": comp_sharded_rt,
        "oracle_passed": comp_oracle_eval["passed"],
        "oracle_failures": comp_oracle_eval["failures"],
        "oracle_metrics": comp_oracle_eval["metrics"],
        "simulated_calibrated_noisy_dry_run_notice": SIMULATION_NOTICE,
        "simulated_calibrated_noisy_passed": comp_noisy_eval["passed"],
        "simulated_calibrated_noisy_failures": comp_noisy_eval["failures"],
        "simulated_calibrated_noisy_metrics": comp_noisy_eval["metrics"],
        "adversarial_format_biased_rejected": (not comp_fmt_eval["passed"]),
        "adversarial_format_biased_failures": comp_fmt_eval["failures"],
        "adversarial_proof_rejector_rejected": (not comp_proof_rej_eval["passed"]),
        "adversarial_proof_rejector_failures": comp_proof_rej_eval["failures"],
        "adversarial_high_unusable_nonstop_rejected": (not comp_unusable_eval["passed"]),
        "adversarial_high_unusable_nonstop_failures": comp_unusable_eval["failures"],
    }

    # Lane 4 COMPLEMENT Pre-Packing SIMULATED DRY-RUN Replay (38% reject + 2% abstain at 1.60M uniform draw ratio)
    comp_replay_cands: list[FineMathCandidate] = []
    comp_text_by_doc_id: dict[str, str] = {}
    seen_comp_keys: set[str] = set()
    for idx_kg, (lbl, text, url) in enumerate(comp_all_pos_u):
        dk = doc_key(text)
        seen_comp_keys.add(dk)
        bpe = len(tokenizer.encode(text))
        _, was_win = build_bounded_finemath_excerpt(text)
        did = f"kg_comp_{idx_kg:02d}_{lbl}"
        comp_text_by_doc_id[did] = text
        comp_replay_cands.append(FineMathCandidate(
            doc_id=did,
            host=extract_host(url),
            token_count=bpe,
            length_bucket=finemath_length_bucket(bpe),
            int_score=5,
            windowed_excerpt=was_win,
            is_known_good=True,
            doc_key=dk,
        ))
    for s in fm_comp_samples:
        dk = doc_key(s["text"])
        if dk in seen_comp_keys:
            continue
        seen_comp_keys.add(dk)
        comp_text_by_doc_id[s["doc_id"]] = s["text"]
        comp_replay_cands.append(FineMathCandidate(
            doc_id=s["doc_id"],
            host=extract_host(s["url"]),
            token_count=s["bpe"],
            length_bucket=finemath_length_bucket(s["bpe"]),
            int_score=s["int_score"],
            windowed_excerpt=s["windowed"],
            is_known_good=False,
            doc_key=dk,
        ))

    comp_sim_rng = random.Random(2029)
    comp_sim_replies: dict[str, dict[str, Any]] = {}
    for c in comp_replay_cands:
        u = comp_sim_rng.random()
        if c.is_known_good:
            if u < 0.05:
                comp_sim_replies[c.doc_id] = {"status": "scored", "answers_asked_question": "no", "reasoning_valid": "flawed", "educational_substance": "low"}
            else:
                comp_sim_replies[c.doc_id] = {"status": "scored", "answers_asked_question": "na", "reasoning_valid": "valid", "educational_substance": "high"}
        else:
            if u < 0.38:
                comp_sim_replies[c.doc_id] = {"status": "scored", "answers_asked_question": "no", "reasoning_valid": "flawed", "educational_substance": "low"}
            elif u < 0.40:
                comp_sim_replies[c.doc_id] = {"status": "abstain"}
            elif u < 0.78:
                comp_sim_replies[c.doc_id] = {"status": "scored", "answers_asked_question": "na", "reasoning_valid": "valid", "educational_substance": "high"}
            else:
                comp_sim_replies[c.doc_id] = {"status": "scored", "answers_asked_question": "na", "reasoning_valid": "valid", "educational_substance": "medium"}

    comp_draw_bpe_est = DEFAULT_LANE4_UNIFORM_DRAW_DOCS * fm_comp_mean_doc_bpe
    tot_comp_sample_bpe = sum(c.token_count for c in comp_replay_cands)
    scaled_comp_target = int(round(tot_comp_sample_bpe * (TARGET_COMPLEMENT_MATH_TOKENS / max(1.0, comp_draw_bpe_est))))
    comp_sel = select_finemath_complement_prepack(
        comp_replay_cands,
        comp_sim_replies,
        target_tokens=scaled_comp_target,
        check_report=comp_noisy_eval,
        seed=42,
        max_length_tvd=0.05,
        min_unique_host_retention=0.85,
    )
    if not comp_sel["guards_passed"]:
        raise RuntimeError(f"Lane 4 COMPLEMENT prepack simulated dry-run failed guards: {comp_sel['guard_failures']}")
    cba = comp_sel["build_allowlist"]
    if not (
        cba["meets_1p25x_zero_wrap_headroom"]
        and cba["length_tvd_vs_baseline"] <= 0.05
        and cba["reject_tokens"] == 0
        and cba["abstain_tokens"] == 0
        and cba["all_fixed_dose_selected_included"]
        and cba["doc_keys_populated"]
    ):
        raise RuntimeError(f"Lane 4 COMPLEMENT zero-wrap build allowlist invariants failed: {cba}")

    comp_admitted_did = comp_sel["build_allowlist_doc_ids"][0]
    comp_rejected_did = next(
        c.doc_id for c in comp_replay_cands
        if comp_sim_replies[c.doc_id].get("educational_substance") == "low"
        and c.doc_id not in set(comp_sel["build_allowlist_doc_ids"])
    )
    comp_admitted_text = comp_text_by_doc_id[comp_admitted_did]
    comp_rejected_text = comp_text_by_doc_id[comp_rejected_did]
    prev_c_env = {
        k: os.environ.get(k)
        for k in (
            "CS433_FINEMATH_COMPLEMENT_ALLOWLIST_PATH",
            "CS433_FINEMATH_COMPLEMENT_ALLOWLIST",
            "CS433_FINEMATH_COMPLEMENT_ALLOWLIST_SHA256",
            "CS433_FINEMATH_COMPLEMENT_FALLBACK",
        )
    }
    try:
        with tempfile.TemporaryDirectory() as tmp_cpt:
            cpt_allow_p = Path(tmp_cpt) / "finemath_complement_allowlist.json"
            cpt_allow_meta = write_pt_allowlist(
                cpt_allow_p,
                comp_sel["build_allowlist_doc_keys"],
                metadata={"schema": "cs433-v8-finemath-complement-build-allowlist-dry-run"},
            )
            for k in prev_c_env:
                os.environ.pop(k, None)
            os.environ["CS433_FINEMATH_COMPLEMENT_ALLOWLIST_PATH"] = str(cpt_allow_p)
            os.environ["CS433_FINEMATH_COMPLEMENT_ALLOWLIST_SHA256"] = cpt_allow_meta["sha256"]
            c_admit_ok = keep_finemath_complement_qwen_selected(comp_admitted_text, {"text": comp_admitted_text})
            c_reject_blocked = not keep_finemath_complement_qwen_selected(comp_rejected_text, {"text": comp_rejected_text})
            os.environ["CS433_FINEMATH_COMPLEMENT_ALLOWLIST_SHA256"] = "0" * 64
            c_sha_mismatch = False
            try:
                keep_finemath_complement_qwen_selected(comp_admitted_text, {"text": comp_admitted_text})
            except ValueError:
                c_sha_mismatch = True
            os.environ["CS433_FINEMATH_COMPLEMENT_FALLBACK"] = "1"
            c_fallback_ok = keep_finemath_complement_qwen_selected(comp_rejected_text, {"text": comp_rejected_text})
            comp_allowlist_e2e_ok = bool(
                c_admit_ok
                and c_reject_blocked
                and c_sha_mismatch
                and c_fallback_ok
                and cpt_allow_meta["doc_count"] == cba["doc_count"]
            )
    finally:
        for k, v in prev_c_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    if not comp_allowlist_e2e_ok:
        raise RuntimeError("End-to-end write_pt_allowlist -> keep_finemath_complement_qwen_selected failed!")

    comp_headroom_band = {
        f"qwen_drop_{pct}pct": {
            "remaining_bpe_billions_from_1p60m_draw": round(comp_draw_bpe_est * (1.0 - pct / 100.0) / 1e9, 4),
            "zero_wrap_headroom_vs_994p3m": round((comp_draw_bpe_est * (1.0 - pct / 100.0)) / TARGET_COMPLEMENT_MATH_TOKENS, 2),
        }
        for pct in (35, 40, 45)
    }
    out["finemath_complement_prepack_simulated_dry_run"] = {
        "simulation_notice": SIMULATION_NOTICE,
        "full_corpus_target_tokens": TARGET_COMPLEMENT_MATH_TOKENS,
        "uniform_draw_docs": DEFAULT_LANE4_UNIFORM_DRAW_DOCS,
        "full_corpus_projected_v8_clean_docs": fm_comp_proj_clean_docs,
        "full_corpus_projected_v8_clean_bpe_billions": fm_report["projected_clean_bpe_billions"]["COMPLEMENT"],
        "mean_clean_bpe_per_doc": fm_comp_mean_doc_bpe,
        "uniform_1p60m_draw_bpe_billions_est": round(comp_draw_bpe_est / 1e9, 4),
        "zero_wrap_headroom_1p60m_draw_35_to_45pct_drop": comp_headroom_band,
        "sample_replay_pool_docs": len(comp_replay_cands),
        "sample_replay_target_tokens": scaled_comp_target,
        "pt_allowlist_end_to_end_verified": comp_allowlist_e2e_ok,
        "selection_summary": {
            k: v for k, v in comp_sel.items()
            if k not in ("selected_doc_ids", "build_allowlist_doc_ids", "build_allowlist_doc_keys")
        },
    }

    out["pt_cleanup_and_mixture"] = {
        "final_mixture_pct": {
            "fineweb_pt15": 30.0,
            "final_finemath_complement": 26.0,
            "final_finemath_checked": 12.0,
            "final_codeparrot_clean": 32.0,
        },
        "d12_pt_tokens": 7294 * 512 * 1024,
        "checked_math_target_tokens": TARGET_CHECKED_MATH_TOKENS,
        "complement_math_target_tokens": TARGET_COMPLEMENT_MATH_TOKENS,
        "audit": pt_audit,
    }

    # 6c. Exact 3-Lane 4xH200 Budget (Lanes 1+2 worst-case enable_thinking=True + Lane 3 full-coverage
    #     FineMath CHECKED_ARITHMETIC enable_thinking=False at 3,500-char HMT + 60,000 TinyGSM + 4-mode SFT A/B
    #     + explicit +5% / +10% Qwen tokenizer-expansion stress check) <= 96.0 cons H200h.
    py_check_n = len(py_bench["cases"])
    fm_check_n = len(fm_bench["cases"])
    tg_price_true = price_tinygsm_scoring(
        num_scored_candidates=60_000,
        num_check_cases=len(tg_bench["cases"]),
        avg_prompt_tokens=tg_avg_prompt_priced,
        max_completion_tokens=2048,
        expected_completion_tokens=550,
        conservative_mean_completion_tokens=900,
        enable_thinking=True,
    )
    py_avg_prompt_priced = int(round(weighted_py_prompt_bpe + 7))  # measured weighted mean + small safety margin
    py_price_true = price_python_synth_scoring(
        num_scored_candidates=len(smol_cands) + len(mag_cands),
        num_check_cases=py_check_n,
        avg_prompt_tokens=py_avg_prompt_priced,
        max_completion_tokens=1536,
        expected_completion_tokens=450,
        conservative_mean_completion_tokens=750,
        enable_thinking=True,
    )
    # Full-coverage Lane 3 FineMath (100% of deterministically cleaned CHECKED_ARITHMETIC, uncapped).
    # Uses exact 64-shard census (~368K) or projected clean count + measured 3,500-char HMT prompt BPE.
    fm_scored_docs_full = max(368_000, fm_proj_clean_docs)
    fm_measured_prompt_bpe = fm_report["checked_clean_3p5k_hmt_prompt_bpe"]["mean"]
    fm_avg_prompt_priced = int(round(fm_measured_prompt_bpe + 5))
    fm_price = price_finemath_scoring(
        num_scored_docs=fm_scored_docs_full,
        num_check_cases=fm_check_n,
        avg_prompt_tokens=fm_avg_prompt_priced,
        max_completion_tokens=96,
        expected_completion_tokens=45,
        conservative_mean_completion_tokens=60,
        enable_thinking=False,
    )
    sft_ab_price = price_sft_thinking_ab_preflight(
        tinygsm_check_cases=len(tg_bench["cases"]),
        python_synth_check_cases=py_check_n,
        tinygsm_avg_prompt_tokens=tg_avg_prompt_priced,
        python_synth_avg_prompt_tokens=py_avg_prompt_priced,
    )
    combined_three_lane_worst_case = price_three_lane_qwen_budget(
        tg_price_true,
        py_price_true,
        fm_price,
        sft_ab_preflight_price=sft_ab_price,
        shared_setup_credit_hours=2.0,
    )
    tg_price_false = price_tinygsm_scoring(
        num_scored_candidates=60_000,
        num_check_cases=len(tg_bench["cases"]),
        avg_prompt_tokens=tg_avg_prompt_priced,
        max_completion_tokens=96,
        expected_completion_tokens=45,
        conservative_mean_completion_tokens=60,
        enable_thinking=False,
    )
    py_price_false = price_python_synth_scoring(
        num_scored_candidates=len(smol_cands) + len(mag_cands),
        num_check_cases=py_check_n,
        avg_prompt_tokens=py_avg_prompt_priced,
        max_completion_tokens=96,
        expected_completion_tokens=45,
        conservative_mean_completion_tokens=60,
        enable_thinking=False,
    )
    combined_three_lane_sft_nothink = price_three_lane_qwen_budget(
        tg_price_false,
        py_price_false,
        fm_price,
        sft_ab_preflight_price=sft_ab_price,
        shared_setup_credit_hours=2.0,
    )
    combined_three_lane_tg_true_py_false = price_three_lane_qwen_budget(
        tg_price_true,
        py_price_false,
        fm_price,
        sft_ab_preflight_price=sft_ab_price,
        shared_setup_credit_hours=2.0,
    )
    combined_three_lane_tg_false_py_true = price_three_lane_qwen_budget(
        tg_price_false,
        py_price_true,
        fm_price,
        sft_ab_preflight_price=sft_ab_price,
        shared_setup_credit_hours=2.0,
    )
    # Lane 4 pricing (1.60M uniform draw + 1,000 live pilot + 194 check = 1,601,194 calls)
    comp_measured_prompt_bpe = fm_report["complement_clean_3p5k_hmt_prompt_bpe"]["mean"]
    comp_avg_prompt_priced = max(V8_FINEMATH_COMPLEMENT_AVG_PROMPT_TOKENS, int(round(comp_measured_prompt_bpe + 5)))
    comp_price = price_finemath_scoring(
        num_scored_docs=DEFAULT_LANE4_UNIFORM_DRAW_DOCS + DEFAULT_LANE4_PILOT_DOCS,
        num_check_cases=len(comp_bench["cases"]),
        avg_prompt_tokens=comp_avg_prompt_priced,
        max_completion_tokens=96,
        expected_completion_tokens=45,
        conservative_mean_completion_tokens=60,
        enable_thinking=False,
    )
    combined_four_lane_worst_case = price_four_lane_qwen_budget(
        tg_price_true,
        py_price_true,
        fm_price,
        comp_price,
        sft_ab_preflight_price=sft_ab_price,
        shared_setup_credit_hours=3.0,
        max_wall_hours=MAX_LANE4_WALL_HOURS,
    )
    combined_four_lane_sft_nothink = price_four_lane_qwen_budget(
        tg_price_false,
        py_price_false,
        fm_price,
        comp_price,
        sft_ab_preflight_price=sft_ab_price,
        shared_setup_credit_hours=3.0,
        max_wall_hours=MAX_LANE4_WALL_HOURS,
    )
    # Lane 5 MetaMathQA pricing (40K @ False, 20K @ True H100, 40K @ True H200, plus 200-case A/B arm)
    mm_price_false = price_metamath_scoring(
        num_scored_candidates=DEFAULT_METAMATH_CANDIDATES_NOTHINK,
        num_check_cases=len(mm_bench["cases"]),
        avg_prompt_tokens=mm_avg_prompt_priced,
        enable_thinking=False,
    )
    mm_price_true_h100 = price_metamath_scoring(
        num_scored_candidates=DEFAULT_METAMATH_CANDIDATES_THINK_H100,
        num_check_cases=len(mm_bench["cases"]),
        avg_prompt_tokens=mm_avg_prompt_priced,
        enable_thinking=True,
    )
    mm_price_true_h200 = price_metamath_scoring(
        num_scored_candidates=DEFAULT_METAMATH_CANDIDATES_THINK_H200,
        num_check_cases=len(mm_bench["cases"]),
        avg_prompt_tokens=mm_avg_prompt_priced,
        enable_thinking=True,
    )
    mm_ab_arm_true = price_metamath_thinking_ab_arm(
        num_check_cases=len(mm_bench["cases"]),
        avg_prompt_tokens=mm_avg_prompt_priced,
        enable_thinking=True,
    )
    mm_ab_arm_false = price_metamath_thinking_ab_arm(
        num_check_cases=len(mm_bench["cases"]),
        avg_prompt_tokens=mm_avg_prompt_priced,
        enable_thinking=False,
    )
    combined_five_lane_sft_nothink = price_five_lane_qwen_budget(
        tg_price_false,
        py_price_false,
        fm_price,
        comp_price,
        mm_price_false,
        sft_ab_preflight_price=sft_ab_price,
        metamath_ab_arm_price=mm_ab_arm_true,
        shared_setup_credit_hours=3.5,
        max_wall_hours=MAX_LANE4_WALL_HOURS,
    )
    combined_five_lane_h100_worst_case = price_five_lane_qwen_budget(
        tg_price_true,
        py_price_true,
        fm_price,
        comp_price,
        mm_price_true_h100,
        sft_ab_preflight_price=sft_ab_price,
        metamath_ab_arm_price=mm_ab_arm_false,
        shared_setup_credit_hours=3.5,
        max_wall_hours=MAX_LANE4_WALL_HOURS,
    )
    combined_five_lane_h200_worst_case = price_five_lane_qwen_budget(
        tg_price_true,
        py_price_true,
        fm_price,
        comp_price,
        mm_price_true_h200,
        sft_ab_preflight_price=sft_ab_price,
        metamath_ab_arm_price=mm_ab_arm_false,
        shared_setup_credit_hours=3.5,
        max_wall_hours=MAX_LANE4_WALL_HOURS,
    )
    combined_four_lane_no_l4_fallback = price_five_lane_qwen_budget(
        tg_price_true,
        py_price_true,
        fm_price,
        None,
        mm_price_true_h100,
        sft_ab_preflight_price=sft_ab_price,
        metamath_ab_arm_price=mm_ab_arm_false,
        shared_setup_credit_hours=2.5,
        max_wall_hours=MAX_LANE4_WALL_HOURS,
    )

    # 4xH200 SXM (96k/12k) vs 4xH100 SXM5 (88k/8.8k) vs derated PCIe (44k/4.4k) production projections
    # & live complement-pilot gating (with Lane 5 included in <=22.0h wall cap)
    h200_sxm_proj = project_production_run(
        measured_prefill_tok_s_total=96_000.0,
        measured_decode_tok_s_total=12_000.0,
        lane4_draw_docs=DEFAULT_LANE4_UNIFORM_DRAW_DOCS,
        lane4_pilot_docs=DEFAULT_LANE4_PILOT_DOCS,
        lane4_check_cases=len(comp_bench["cases"]),
        lane4_avg_prompt_tokens=comp_avg_prompt_priced,
        lane4_max_wall_hours=MAX_LANE4_WALL_HOURS,
        lane5_candidates_nothink=V8P1_METAMATH_CANDIDATES_NOTHINK,
        lane5_candidates_think=V8P1_METAMATH_CANDIDATES_THINK_H200,
        lane5_check_cases=len(mm_bench["cases"]),
        lane5_avg_prompt_tokens=mm_avg_prompt_priced,
    )
    h100_sxm5_proj = project_production_run(
        measured_prefill_tok_s_total=88_000.0,
        measured_decode_tok_s_total=8_800.0,
        lane4_draw_docs=DEFAULT_LANE4_UNIFORM_DRAW_DOCS,
        lane4_pilot_docs=DEFAULT_LANE4_PILOT_DOCS,
        lane4_check_cases=len(comp_bench["cases"]),
        lane4_avg_prompt_tokens=comp_avg_prompt_priced,
        lane4_max_wall_hours=MAX_LANE4_WALL_HOURS,
        lane5_candidates_nothink=V8P1_METAMATH_CANDIDATES_NOTHINK,
        lane5_candidates_think=V8P1_METAMATH_CANDIDATES_THINK_H100,
        lane5_check_cases=len(mm_bench["cases"]),
        lane5_avg_prompt_tokens=mm_avg_prompt_priced,
    )
    h100_pcie_proj = project_production_run(
        measured_prefill_tok_s_total=44_000.0,
        measured_decode_tok_s_total=4_400.0,
        lane4_draw_docs=DEFAULT_LANE4_UNIFORM_DRAW_DOCS,
        lane4_pilot_docs=DEFAULT_LANE4_PILOT_DOCS,
        lane4_check_cases=len(comp_bench["cases"]),
        lane4_avg_prompt_tokens=comp_avg_prompt_priced,
        lane4_max_wall_hours=MAX_LANE4_WALL_HOURS,
        lane5_candidates_nothink=V8P1_METAMATH_CANDIDATES_NOTHINK,
        lane5_candidates_think=V8P1_METAMATH_CANDIDATES_THINK_H100,
        lane5_check_cases=len(mm_bench["cases"]),
        lane5_avg_prompt_tokens=mm_avg_prompt_priced,
    )
    pilot_h200_40pct = evaluate_complement_pilot(
        measured_prefill_tok_s_total=96_000.0,
        measured_decode_tok_s_total=12_000.0,
        mean_doc_bpe=fm_comp_mean_doc_bpe,
        p_drop_pilot=0.40,
        avg_prompt_tokens=comp_avg_prompt_priced,
        sft_thinking_mode="T_T_F_F",
        max_wall_hours=MAX_LANE4_WALL_HOURS,
        include_lane5=True,
        lane5_candidates=V8P1_METAMATH_CANDIDATES_THINK_H200,
        lane5_enable_thinking=True,
        lane5_avg_prompt_tokens=mm_avg_prompt_priced,
    )
    pilot_sxm5_40pct = evaluate_complement_pilot(
        measured_prefill_tok_s_total=88_000.0,
        measured_decode_tok_s_total=8_800.0,
        mean_doc_bpe=fm_comp_mean_doc_bpe,
        p_drop_pilot=0.40,
        avg_prompt_tokens=comp_avg_prompt_priced,
        sft_thinking_mode="T_T_F_F",
        max_wall_hours=MAX_LANE4_WALL_HOURS,
        include_lane5=True,
        lane5_candidates=V8P1_METAMATH_CANDIDATES_THINK_H100,
        lane5_enable_thinking=True,
        lane5_avg_prompt_tokens=mm_avg_prompt_priced,
    )
    pilot_pcie_40pct = evaluate_complement_pilot(
        measured_prefill_tok_s_total=44_000.0,
        measured_decode_tok_s_total=4_400.0,
        mean_doc_bpe=fm_comp_mean_doc_bpe,
        p_drop_pilot=0.40,
        avg_prompt_tokens=comp_avg_prompt_priced,
        sft_thinking_mode="T_T_F_F",
        max_wall_hours=MAX_LANE4_WALL_HOURS,
        include_lane5=True,
        lane5_candidates=V8P1_METAMATH_CANDIDATES_THINK_H100,
        lane5_enable_thinking=True,
        lane5_avg_prompt_tokens=mm_avg_prompt_priced,
    )
    if not pilot_h200_40pct["enable_lane4"] or not pilot_sxm5_40pct["enable_lane4"]:
        raise RuntimeError("H200 SXM / H100 SXM5 unexpectedly failed to enable Lane 4 with Lane 5 included!")
    if pilot_pcie_40pct["enable_lane4"]:
        raise RuntimeError("Derated 4xH100 PCIe unexpectedly enabled Lane 4 instead of triggering automatic fallback!")

    # Verify exact 2 * active_params * tokens FLOP parity and zero double-counting across all modes.
    ap_qwen = tg_price_true["active_params"]
    for mode_name, mode_b in (
        ("T/T", combined_three_lane_worst_case),
        ("T/F", combined_three_lane_tg_true_py_false),
        ("F/T", combined_three_lane_tg_false_py_true),
        ("F/F", combined_three_lane_sft_nothink),
        ("4L-T/T/F/F", combined_four_lane_worst_case),
        ("4L-F/F/F/F", combined_four_lane_sft_nothink),
        ("5L-F/F/F/F/F", combined_five_lane_sft_nothink),
        ("5L-H100-T/T/F/F/T20k", combined_five_lane_h100_worst_case),
        ("5L-H200-T/T/F/F/T40k", combined_five_lane_h200_worst_case),
        ("4L-noL4-T/T/F/T20k", combined_four_lane_no_l4_fallback),
    ):
        if mode_b["combined_c_data_expected_flops"] != 2 * ap_qwen * (
            mode_b["combined_prompt_tokens"] + mode_b["combined_expected_completion_tokens"]
        ):
            raise RuntimeError(f"Exact FLOP parity failed for mode {mode_name}")

    # Qwen tokenizer-expansion stress check (+5% and +10% prompt token inflation vs 32K BPE, e.g. 1-digit numbers)
    tokenizer_stress: dict[str, Any] = {}
    for pct_inc in (5, 10):
        mult = 1.0 + pct_inc / 100.0
        tg_p_s = price_tinygsm_scoring(
            num_scored_candidates=60_000,
            num_check_cases=len(tg_bench["cases"]),
            avg_prompt_tokens=math.ceil(tg_avg_prompt_priced * mult),
            max_completion_tokens=2048,
            expected_completion_tokens=550,
            conservative_mean_completion_tokens=900,
            enable_thinking=True,
        )
        py_p_s = price_python_synth_scoring(
            num_scored_candidates=len(smol_cands) + len(mag_cands),
            num_check_cases=py_check_n,
            avg_prompt_tokens=math.ceil(py_avg_prompt_priced * mult),
            max_completion_tokens=1536,
            expected_completion_tokens=450,
            conservative_mean_completion_tokens=750,
            enable_thinking=True,
        )
        fm_p_s = price_finemath_scoring(
            num_scored_docs=fm_scored_docs_full,
            num_check_cases=fm_check_n,
            avg_prompt_tokens=math.ceil(fm_avg_prompt_priced * mult),
            max_completion_tokens=96,
            expected_completion_tokens=45,
            conservative_mean_completion_tokens=60,
            enable_thinking=False,
        )
        ab_p_s = price_sft_thinking_ab_preflight(
            tinygsm_check_cases=len(tg_bench["cases"]),
            python_synth_check_cases=py_check_n,
            tinygsm_avg_prompt_tokens=math.ceil(tg_avg_prompt_priced * mult),
            python_synth_avg_prompt_tokens=math.ceil(py_avg_prompt_priced * mult),
        )
        c_s = price_three_lane_qwen_budget(
            tg_p_s, py_p_s, fm_p_s, sft_ab_preflight_price=ab_p_s, shared_setup_credit_hours=2.0
        )
        if not c_s["within_96_h200_gpu_hours_conservative"]:
            raise RuntimeError(
                f"Qwen +{pct_inc}% tokenizer-expansion stress check exceeded 96.0 cons H200h: "
                f"{c_s['conservative_h200_gpu_hours']}"
            )
        tokenizer_stress[f"plus_{pct_inc}pct_prompt_tokens"] = {
            "prompt_multiplier": mult,
            "avg_prompt_tokens_by_lane": {
                "tinygsm": math.ceil(tg_avg_prompt_priced * mult),
                "python_synth": math.ceil(py_avg_prompt_priced * mult),
                "finemath_checked_arithmetic": math.ceil(fm_avg_prompt_priced * mult),
            },
            "realistic_h200_gpu_hours": c_s["realistic_h200_gpu_hours"],
            "conservative_h200_gpu_hours": c_s["conservative_h200_gpu_hours"],
            "pct_of_96h_cap_conservative": c_s["pct_of_96h_cap_conservative"],
            "headroom_below_96h_conservative": round(96.0 - c_s["conservative_h200_gpu_hours"], 2),
            "within_96_h200_gpu_hours_conservative": c_s["within_96_h200_gpu_hours_conservative"],
        }

    def _validate_prepare_data_config(cfg: dict[str, Any], expected_kind: str) -> None:
        if prepare_data_build_config(cfg, only={"__none__"}) != {}:
            raise RuntimeError(f"prepare_data.build_config returned unexpected manifests for {expected_kind}")
        if set(cfg.keys()) - {"pretrain", "sft", "rl", "comment"}:
            raise RuntimeError(f"Illegal top-level keys in {expected_kind} config: {sorted(cfg.keys())}")
        for name, spec in cfg.get(expected_kind, {}).items():
            prepare_data_check_catalog(expected_kind, name, spec)
            if "filter" in spec and not callable(load_filter(spec["filter"])):
                raise RuntimeError(f"Unresolvable filter {spec['filter']!r} on {expected_kind}.{name}")

    with tempfile.TemporaryDirectory() as tmpdir:
        cfg_path = Path(tmpdir) / "final_sft_qwen.json"
        pt_cfg_pass = Path(tmpdir) / "final_pt_qwen.json"
        pt_cfg_fallback = Path(tmpdir) / "final_pt_fallback.json"
        allow_path = Path(tmpdir) / "tiny_allowlist.json"
        need_buf = required_datapipe_val_buffer(23_000, DEFAULT_OVERSUPPLIED_SFT_VAL_FRACTION)
        tg_buf_keys = [doc_key(tg_doc_by_id[rid]) for rid in tg_sel["val_buffer_row_ids"]]
        allow_meta = write_pinned_allowlist(
            allow_path,
            [doc_key(d) for d in qwen_tiny_docs],
            val_buffer_keys=tg_buf_keys,
        )
        smol_flops = int(py_price_true["c_data_expected_flops"] * (len(smol_cands) / max(1, len(all_py_cands))))
        mag_flops = int(py_price_true["c_data_expected_flops"]) - smol_flops
        ab_lane_exp = combined_three_lane_worst_case["sft_ab_incremental_flops_by_lane"]
        emitted_sft = emit_qwen_sft_data_config(
            cfg_path,
            tinygsm_data_flops=int(tg_price_true["c_data_expected_flops"]),
            smoltalk_py_data_flops=smol_flops,
            magicoder_py_data_flops=mag_flops,
            tinygsm_qwen_passed=True,
            python_synth_qwen_passed=True,
            ab_preflight_data_flops=int(combined_three_lane_worst_case["sft_ab_incremental_expected_flops"]),
            tinygsm_ab_data_flops=int(ab_lane_exp["tinygsm"]["expected"]),
            python_synth_ab_data_flops=int(ab_lane_exp["python_synth"]["expected"]),
        )
        emitted_sft_tf = emit_qwen_sft_data_config(
            Path(tmpdir) / "final_sft_tf.json",
            tinygsm_data_flops=int(tg_price_true["c_data_expected_flops"]),
            tinygsm_qwen_passed=True,
            python_synth_qwen_passed=False,
            tinygsm_ab_data_flops=int(ab_lane_exp["tinygsm"]["expected"]),
        )
        emitted_sft_ft = emit_qwen_sft_data_config(
            Path(tmpdir) / "final_sft_ft.json",
            smoltalk_py_data_flops=smol_flops,
            magicoder_py_data_flops=mag_flops,
            tinygsm_qwen_passed=False,
            python_synth_qwen_passed=True,
            python_synth_ab_data_flops=int(ab_lane_exp["python_synth"]["expected"]),
        )
        emitted_sft_5lane = emit_qwen_sft_data_config(
            Path(tmpdir) / "final_sft_5lane.json",
            tinygsm_data_flops=int(tg_price_true["c_data_expected_flops"]),
            smoltalk_py_data_flops=smol_flops,
            magicoder_py_data_flops=mag_flops,
            tinygsm_qwen_passed=True,
            python_synth_qwen_passed=True,
            metamath_qwen_passed=True,
            metamath_allowlist_path=Path(tmpdir) / "mm_allow.json",
            metamath_data_flops=int(mm_price_true_h100["c_data_expected_flops"]),
            ab_preflight_data_flops=int(combined_five_lane_h100_worst_case["sft_ab_incremental_expected_flops"]),
            tinygsm_ab_data_flops=int(ab_lane_exp["tinygsm"]["expected"]),
            python_synth_ab_data_flops=int(ab_lane_exp["python_synth"]["expected"]),
            metamath_ab_data_flops=int(mm_ab_arm_false["c_data_expected_flops"]),
        )
        emitted_sft_ff = emit_qwen_sft_data_config(
            Path(tmpdir) / "final_sft_ff.json",
            tinygsm_qwen_passed=False,
            python_synth_qwen_passed=False,
            metamath_qwen_passed=False,
        )
        emitted_pt_tt = emit_qwen_pt_data_config(
            Path(tmpdir) / "final_pt_tt.json",
            finemath_checked_data_flops=int(fm_price["c_data_expected_flops"]),
            finemath_qwen_passed=True,
            finemath_complement_data_flops=int(comp_price["c_data_expected_flops"]),
            finemath_complement_qwen_passed=True,
        )
        emitted_pt = emit_qwen_pt_data_config(
            pt_cfg_pass,
            finemath_checked_data_flops=int(fm_price["c_data_expected_flops"]),
            finemath_qwen_passed=True,
            finemath_complement_qwen_passed=False,
        )
        emitted_pt_ft = emit_qwen_pt_data_config(
            Path(tmpdir) / "final_pt_ft.json",
            finemath_qwen_passed=False,
            finemath_complement_data_flops=int(comp_price["c_data_expected_flops"]),
            finemath_complement_qwen_passed=True,
        )
        emitted_pt_fb = emit_qwen_pt_data_config(
            pt_cfg_fallback,
            finemath_qwen_passed=False,
            finemath_complement_qwen_passed=False,
        )
        # Live scripts/prepare_data.py schema + catalog + filter validation across all active & fallback configs.
        for sft_cfg in (emitted_sft, emitted_sft_5lane, emitted_sft_tf, emitted_sft_ft, emitted_sft_ff):
            _validate_prepare_data_config(sft_cfg, "sft")
        for pt_cfg in (emitted_pt_tt, emitted_pt, emitted_pt_ft, emitted_pt_fb):
            _validate_prepare_data_config(pt_cfg, "pretrain")
        repo_root = Path(__file__).resolve().parents[2]
        _validate_prepare_data_config(json.loads((repo_root / "configs/data/final_sft.json").read_text(encoding="utf-8")), "sft")
        _validate_prepare_data_config(json.loads((repo_root / "configs/data/final_pt.json").read_text(encoding="utf-8")), "pretrain")

        sft_fallback_ok = (
            emitted_sft_tf["sft"]["final_smoltalk_py_clean"]["filter"] == "scripts.data_audit.reviewed_sft_clean:keep_smoltalk_python_synth"
            and emitted_sft_tf["sft"]["final_smoltalk_py_clean"]["data_flops"] == 0
            and emitted_sft_tf["sft"]["final_magicoder_py_clean"]["filter"] == "scripts.data_audit.reviewed_sft_clean:keep_magicoder_python_synth"
            and emitted_sft_tf["sft"]["final_magicoder_py_clean"]["data_flops"] == 0
            and emitted_sft_tf["sft"]["final_tinygsm_qwen"]["data_flops"] == int(tg_price_true["c_data_expected_flops"]) + int(ab_lane_exp["tinygsm"]["expected"])
            and emitted_sft_ft["sft"]["final_tinygsm_clean"]["filter"] == "scripts.data_audit.reviewed_sft_clean:keep_tinygsm_clean_pool"
            and emitted_sft_ft["sft"]["final_tinygsm_clean"]["data_flops"] == 0
            and emitted_sft_ft["sft"]["final_smoltalk_py_qwen"]["data_flops"] + emitted_sft_ft["sft"]["final_magicoder_py_qwen"]["data_flops"] == smol_flops + mag_flops + int(ab_lane_exp["python_synth"]["expected"])
            and sum(s.get("data_flops", 0) for s in emitted_sft_ff["sft"].values()) == 0
            and set(emitted_sft_ff["sft"].keys()) == {"final_gsm8k", "final_mbpp", "final_metamath_arith", "final_tinygsm_clean", "final_smoltalk_py_clean", "final_magicoder_py_clean"}
        )
        if not sft_fallback_ok:
            raise RuntimeError("SFT per-lane fallback config verification failed!")
        total_declared_sft_c_data = sum(spec.get("data_flops", 0) for spec in emitted_sft["sft"].values())
        total_declared_sft_3lane_c_data = sum(spec.get("data_flops", 0) for spec in emitted_sft_5lane["sft"].values())
        total_declared_pt_3lane_c_data = sum(spec.get("data_flops", 0) for spec in emitted_pt["pretrain"].values())
        total_declared_pt_4lane_c_data = sum(spec.get("data_flops", 0) for spec in emitted_pt_tt["pretrain"].values())
        sft_l5_wiring_ok = (
            emitted_sft_5lane["sft"]["final_metamath_qwen"]["filter"]
            == "scripts.data_audit.reviewed_sft_clean:keep_metamath_qwen_selected"
            and emitted_sft_5lane["sft"]["final_metamath_qwen"]["val_fraction"] == DEFAULT_OVERSUPPLIED_SFT_VAL_FRACTION
            and emitted_sft_5lane["sft"]["final_metamath_qwen"]["data_flops"]
            == int(mm_price_true_h100["c_data_expected_flops"]) + int(mm_ab_arm_false["c_data_expected_flops"])
            and emitted_sft["sft"]["final_metamath_arith"]["filter"]
            == "scripts.data_audit.reviewed_sft_clean:keep_metamath_parent_clean_arith"
            and emitted_sft["sft"]["final_metamath_arith"]["data_flops"] == 0
        )
        if not sft_l5_wiring_ok:
            raise RuntimeError("SFT Lane 5 MetaMathQA wiring/fallback check failed!")
        val_fracs_ok = (
            emitted_sft["sft"]["final_gsm8k"].get("val_fraction") == 0.0
            and emitted_sft["sft"]["final_mbpp"].get("val_fraction") == 0.0
            and all(
                emitted_sft["sft"][k].get("val_fraction") == DEFAULT_OVERSUPPLIED_SFT_VAL_FRACTION
                for k in (
                    "final_metamath_arith",
                    "final_tinygsm_qwen",
                    "final_smoltalk_py_qwen",
                    "final_magicoder_py_qwen",
                )
            )
        )
        pt_wiring_ok = (
            emitted_pt_tt["pretrain"]["final_finemath_checked"]["filter"]
            == "scripts.data_audit.reviewed_pretrain:keep_finemath_checked_qwen_selected"
            and emitted_pt_tt["pretrain"]["final_finemath_complement"]["filter"]
            == "scripts.data_audit.reviewed_pretrain:keep_finemath_complement_qwen_selected"
            and total_declared_pt_4lane_c_data
            == int(fm_price["c_data_expected_flops"]) + int(comp_price["c_data_expected_flops"])
            and emitted_pt["pretrain"]["final_finemath_checked"]["filter"]
            == "scripts.data_audit.reviewed_pretrain:keep_finemath_checked_qwen_selected"
            and emitted_pt["pretrain"]["final_finemath_complement"]["filter"]
            == "scripts.data_audit.reviewed_pretrain:keep_finemath_complement_clean"
            and emitted_pt["pretrain"]["final_finemath_complement"]["data_flops"] == 0
            and total_declared_pt_3lane_c_data == int(fm_price["c_data_expected_flops"])
            and emitted_pt_ft["pretrain"]["final_finemath_checked"]["filter"]
            == "scripts.data_audit.reviewed_pretrain:keep_finemath_checked_clean"
            and emitted_pt_ft["pretrain"]["final_finemath_checked"]["data_flops"] == 0
            and emitted_pt_ft["pretrain"]["final_finemath_complement"]["filter"]
            == "scripts.data_audit.reviewed_pretrain:keep_finemath_complement_qwen_selected"
            and emitted_pt_ft["pretrain"]["final_finemath_complement"]["data_flops"] == int(comp_price["c_data_expected_flops"])
            and emitted_pt_fb["pretrain"]["final_finemath_checked"]["filter"]
            == "scripts.data_audit.reviewed_pretrain:keep_finemath_checked_clean"
            and emitted_pt_fb["pretrain"]["final_finemath_checked"]["data_flops"] == 0
            and emitted_pt_fb["pretrain"]["final_finemath_complement"]["filter"]
            == "scripts.data_audit.reviewed_pretrain:keep_finemath_complement_clean"
            and emitted_pt_fb["pretrain"]["final_finemath_complement"]["data_flops"] == 0
        )
        exact_3lane_c_data_parity = (
            total_declared_sft_c_data + total_declared_pt_3lane_c_data
            == int(combined_three_lane_worst_case["combined_c_data_expected_flops"])
        )
        exact_4lane_c_data_parity = (
            total_declared_sft_c_data + total_declared_pt_4lane_c_data
            == int(combined_four_lane_worst_case["combined_c_data_expected_flops"])
        )
        exact_5lane_c_data_parity = (
            total_declared_sft_3lane_c_data + total_declared_pt_4lane_c_data
            == int(combined_five_lane_h100_worst_case["combined_c_data_expected_flops"])
        )
        exact_4lane_no_l4_fallback_c_data_parity = (
            total_declared_sft_3lane_c_data + total_declared_pt_3lane_c_data
            == int(combined_four_lane_no_l4_fallback["combined_c_data_expected_flops"])
        )
        if (
            not exact_3lane_c_data_parity
            or not exact_4lane_c_data_parity
            or not exact_5lane_c_data_parity
            or not exact_4lane_no_l4_fallback_c_data_parity
        ):
            raise RuntimeError(
                f"C_data parity mismatch: 3lane={exact_3lane_c_data_parity}, 4lane={exact_4lane_c_data_parity}, "
                f"5lane={exact_5lane_c_data_parity}, 4lane_no_l4={exact_4lane_no_l4_fallback_c_data_parity}"
            )

    cli_e2e = verify_qwen_prepack_cli_streaming_e2e(base_dir)
    if not cli_e2e["passed"]:
        raise RuntimeError(f"qwen_prepack_cli streaming mock-HTTP E2E failed: {cli_e2e}")
    out["qwen_prepack_cli_streaming_e2e"] = cli_e2e

    out["qwen_compute_budget"] = {
        "finemath_qwen_status": "active_v8p1_hybrid_0flop_plus_5lane_with_22h_live_pilot_fallback_and_h200_support",
        "hopper_hardware_targets": HOPPER_TARGETS,
        "tinygsm": tg_price_true,
        "python_synth": py_price_true,
        "finemath_checked_arithmetic": fm_price,
        "finemath_complement_lane4": comp_price,
        "metamath_lane5_40k_nothink": mm_price_false,
        "metamath_lane5_20k_think_h100": mm_price_true_h100,
        "metamath_lane5_40k_think_h200": mm_price_true_h200,
        "sft_thinking_ab_preflight": sft_ab_price,
        "metamath_thinking_ab_arm_true": mm_ab_arm_true,
        "metamath_thinking_ab_arm_false": mm_ab_arm_false,
        "combined_three_lane_worst_case_sft_thinking_true": combined_three_lane_worst_case,
        "combined_three_lane_mixed_tg_true_py_false": combined_three_lane_tg_true_py_false,
        "combined_three_lane_mixed_tg_false_py_true": combined_three_lane_tg_false_py_true,
        "combined_three_lane_if_sft_ab_adopts_thinking_false": combined_three_lane_sft_nothink,
        "combined_four_lane_v8_worst_case_T_T_F_F": combined_four_lane_worst_case,
        "combined_four_lane_v8_if_sft_ab_adopts_F_F_F_F": combined_four_lane_sft_nothink,
        "combined_five_lane_v8p1_sft_nothink_F_F_F_F_F": combined_five_lane_sft_nothink,
        "combined_five_lane_v8p1_h100_worst_case_T_T_F_F_T20k": combined_five_lane_h100_worst_case,
        "combined_five_lane_v8p1_h200_worst_case_T_T_F_F_T40k": combined_five_lane_h200_worst_case,
        "combined_four_lane_no_l4_fallback_T_T_F_T20k": combined_four_lane_no_l4_fallback,
        "h200_sxm_4x_projections": h200_sxm_proj,
        "h100_sxm5_4x_projections": h100_sxm5_proj,
        "h100_pcie_derated_4x_projections": h100_pcie_proj,
        "complement_pilot_live_gating_h200_40pct_drop": pilot_h200_40pct,
        "complement_pilot_live_gating_sxm5_40pct_drop": pilot_sxm5_40pct,
        "complement_pilot_live_gating_pcie_40pct_drop": pilot_pcie_40pct,
        "qwen_tokenizer_expansion_stress_check": tokenizer_stress,
        "conservative_h200h_freed_if_sft_adopts_thinking_false": round(
            combined_three_lane_worst_case["conservative_h200_gpu_hours"]
            - combined_three_lane_sft_nothink["conservative_h200_gpu_hours"],
            2,
        ),
        "required_val_buffer_for_23k_at_0p003": need_buf,
        "allowlist_val_buffer_verified": (
            allow_meta["val_buffer_count"] == need_buf
            and allow_meta["selected_count"] == 23_000
            and allow_meta["total_keys"] == 23_000 + need_buf
        ),
        "c_data_sft_config_wiring_verified": (
            total_declared_sft_c_data
            == int(tg_price_true["c_data_expected_flops"])
            + int(py_price_true["c_data_expected_flops"])
            + int(combined_three_lane_worst_case["sft_ab_incremental_expected_flops"])
            and total_declared_sft_c_data > 0
            and val_fracs_ok
        ),
        "c_data_sft_lane5_wiring_and_fallback_verified": sft_l5_wiring_ok,
        "c_data_sft_per_lane_fallback_verified": sft_fallback_ok,
        "c_data_pt_dual_lane_4mode_config_wiring_and_fallback_verified": pt_wiring_ok,
        "prepare_data_build_config_and_catalog_verified_all_modes": True,
        "c_data_exact_integer_3lane_parity_verified": exact_3lane_c_data_parity,
        "c_data_exact_integer_4lane_parity_verified": exact_4lane_c_data_parity,
        "c_data_exact_integer_5lane_parity_verified": exact_5lane_c_data_parity,
        "c_data_exact_integer_4lane_no_l4_fallback_parity_verified": exact_4lane_no_l4_fallback_c_data_parity,
        "c_data_declared_sft_2lane_expected_flops": total_declared_sft_c_data,
        "c_data_declared_sft_3lane_expected_flops": total_declared_sft_3lane_c_data,
        "c_data_declared_pt_3lane_expected_flops": total_declared_pt_3lane_c_data,
        "c_data_declared_pt_4lane_expected_flops": total_declared_pt_4lane_c_data,
        "c_data_declared_total_3lane_expected_flops": total_declared_sft_c_data + total_declared_pt_3lane_c_data,
        "c_data_declared_total_4lane_expected_flops": total_declared_sft_c_data + total_declared_pt_4lane_c_data,
        "c_data_declared_total_5lane_expected_flops": total_declared_sft_3lane_c_data + total_declared_pt_4lane_c_data,
        "c_data_declared_total_4lane_no_l4_fallback_expected_flops": total_declared_sft_3lane_c_data + total_declared_pt_3lane_c_data,
    }
    if not final_sft_pack["guards_passed"]:
        raise RuntimeError(
            f"Final SFT packing guards failed: clipped={final_sft_pack['clipped_examples']}, "
            f"max_gsm={final_sft_pack['max_gsm8k_first_update']}, max_mbpp={final_sft_pack['max_mbpp_first_update']}"
        )
    out["elapsed_seconds"] = round(time.time() - t0, 2)
    return out


if __name__ == "__main__":
    import sys
    base = Path(os.environ.get("NANOCHAT_BASE_DIR", os.path.expanduser("~/.cache/nanochat")))
    result = run_verification(base)
    text = json.dumps(result, indent=2) + "\n"
    if len(sys.argv) > 1:
        Path(sys.argv[1]).write_text(text, encoding="utf-8")
        print(f"Wrote verification receipt to {sys.argv[1]} (elapsed {result['elapsed_seconds']}s)")
    else:
        print(text)
