"""Python candidates (SmolTalk and Magicoder) for the Qwen selection, a fixed-dose selector, and
cost estimates.

`extract_python_synth_candidate` turns a SmolTalk or Magicoder conversation that passed the
deterministic filters into a candidate: the task, the code, and features for stratification
(length, one or several code blocks, a trailing print). `qwen_prepack_cli emit-check --lane
python_synth` uses it to write the candidate pool and its metadata.

`select_python_synth_prepack` picks a fixed number of admitted rows per source, keeping the
length distribution of the pool and preferring high MBPP relevance and a single clean code block;
the `price_*` functions estimate the cost of scoring. The delivered model uses the full admitted
pools instead (21,862 SmolTalk and 6,630 Magicoder rows, written by `qwen_sft_allowlists`).

Qwen never writes training text: it reviews unchanged originals.
"""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any

from nanochat.datapipe import doc_key
from scripts.data_audit.qwen_python_synth_check import (
    PYTHON_SYNTH_CHECK_SCHEMA,
    parse_python_synth_verdict,
    strip_top_level_asserts,
)
from scripts.data_audit.qwen_tinygsm_prepack import (
    MAX_H200_GPU_HOURS,
    _allocate_stratum_quotas,
    _total_variation_distance,
)
from scripts.data_audit.reviewed_sft_clean import (
    REFERENCE_PRE_RUN_ACTIVE_PARAMS_QWEN4_35B_A3B,
    analyze_python_synth_code,
    has_comment_annotated_placeholder_stub,
    has_top_level_trailing_print,
    is_docstring_only_prompt,
    is_multi_block_python_response,
    is_trivial_constant_return_stub,
    is_unit_test_writing_prompt,
)
from scripts.data_v1_filters import problem_family, sft_partition
from tasks.eval_suite import extract_program

PYTHON_SYNTH_PREPACK_SCHEMA = "qwen-python-synth-prepack-selection-v1"
DEFAULT_SMOLTALK_TARGET = 11_850
DEFAULT_MAGICODER_TARGET = 3_650


@dataclass(frozen=True)
class PythonSynthCandidate:
    """Pre-packing Python function-synthesis candidate from SmolTalk or Magicoder."""

    row_id: str
    doc_key: str
    source: str  # 'smoltalk' or 'magicoder'
    problem: str
    code: str
    family: str
    stratum: tuple[str, bool, bool, str]  # (source, is_concise_le10, has_cf, len_bucket)
    is_assert_verified: bool = False
    has_top_level_trailing_print: bool = False
    is_multi_block: bool = False


def _len_bucket(total_chars: int) -> str:
    """Bin of a candidate by rendered length in characters."""
    if total_chars < 900:
        return "len_short"
    if total_chars < 1700:
        return "len_med"
    return "len_long"


def extract_python_synth_candidate(
    row_id: str,
    source: str,
    doc: dict[str, Any],
    *,
    is_assert_verified: bool = False,
) -> PythonSynthCandidate | None:
    """Extract deterministic profile for a clean pure-stdlib Python `def` candidate."""
    if source not in ("smoltalk", "magicoder"):
        raise ValueError(f"unsupported Python synth source: {source!r}")
    if sft_partition(doc) != "train":
        return None
    msgs = doc.get("messages")
    if not isinstance(msgs, list) or len(msgs) != 2:
        return None
    problem = msgs[0]["content"].strip()
    if is_unit_test_writing_prompt(problem) or is_docstring_only_prompt(problem):
        return None
    asst = msgs[1]["content"]
    if "```python" not in asst:
        return None
    raw_code = extract_program(asst)
    if is_trivial_constant_return_stub(raw_code):
        return None
    if has_comment_annotated_placeholder_stub(raw_code):
        return None
    info = analyze_python_synth_code(raw_code)
    if info is None:
        return None
    # Apply the EXACT same canonical `strip_top_level_asserts()` transform used in
    # `build_python_synth_check_benchmark` so check and production Qwen prompts have zero skew.
    code = strip_top_level_asserts(raw_code)
    stratum = (
        source,
        bool(info["is_concise_le10"]),
        bool(info["has_control_flow"]),
        _len_bucket(len(problem) + len(asst)),
    )
    return PythonSynthCandidate(
        row_id=row_id,
        doc_key=doc_key(doc),
        source=source,
        problem=problem,
        code=code,
        family=problem_family(problem),
        stratum=stratum,
        is_assert_verified=is_assert_verified,
        has_top_level_trailing_print=has_top_level_trailing_print(raw_code),
        is_multi_block=is_multi_block_python_response(asst),
    )


def select_python_synth_prepack(
    candidates: list[PythonSynthCandidate],
    qwen_replies: dict[str, dict[str, Any]],
    *,
    source_targets: dict[str, int] | None = None,
    source_val_buffer_counts: dict[str, int] | None = None,
    check_report: dict[str, Any],
    seed: int = 42,
    max_stratum_tvd: float = 0.05,
    min_family_retention: float = 0.97,
) -> dict[str, Any]:
    """Select an exact fixed-dose Python function-synthesis roster BEFORE packing.

    Hard gates:
      - `check_report['passed']` MUST be True.
      - Rejected rows (`matches_spec == 'no'` or `logic_correct == 'buggy'` or `mbpp_relevance ==
      'low'`)
        NEVER enter training.
      - Enforces per-source exact targets, complexity/length stratum TVD <= 0.05, and
        distinct problem-family retention >= 0.97.
    """
    if (
        not isinstance(check_report, dict)
        or check_report.get("schema") != PYTHON_SYNTH_CHECK_SCHEMA
    ):
        raise ValueError("missing or invalid Python-synth check report schema")
    if not check_report.get("passed"):
        raise ValueError(
            f"cannot select Python-synth prepack: check suite failed "
            f"({check_report.get('failures')})"
        )

    targets = dict(
        source_targets
        or {"smoltalk": DEFAULT_SMOLTALK_TARGET, "magicoder": DEFAULT_MAGICODER_TARGET}
    )
    target_dose = sum(targets.values())
    if target_dose <= 0 or any(v < 0 for v in targets.values()):
        raise ValueError("invalid source_targets")

    # Deduplicate by stock doc_key
    unique_cands: list[PythonSynthCandidate] = []
    seen_keys: set[str] = set()
    for c in candidates:
        if c.doc_key in seen_keys:
            continue
        seen_keys.add(c.doc_key)
        unique_cands.append(c)

    rng = random.Random(seed)
    shuffled = list(unique_cands)
    rng.shuffle(shuffled)

    # Fixed-dose uniform baseline respecting exact per-source targets
    by_src_all: dict[str, list[PythonSynthCandidate]] = defaultdict(list)
    for c in shuffled:
        by_src_all[c.source].append(c)
    baseline: list[PythonSynthCandidate] = []
    for src, need in sorted(targets.items()):
        if len(by_src_all[src]) < need:
            raise ValueError(
                f"candidate supply for {src} ({len(by_src_all[src])}) < target ({need})"
            )
        baseline.extend(by_src_all[src][:need])

    baseline_strata = Counter(c.stratum for c in baseline)
    baseline_families = {c.family for c in baseline}
    baseline_ids = {c.row_id for c in baseline}

    verdicts: dict[str, str] = {}
    verdict_counts: Counter = Counter()
    high_by_stratum: dict[Any, list[PythonSynthCandidate]] = defaultdict(list)
    med_by_stratum: dict[Any, list[PythonSynthCandidate]] = defaultdict(list)
    abstain_by_stratum: dict[Any, list[PythonSynthCandidate]] = defaultdict(list)

    kg_total = 0
    kg_rejected = 0

    for c in shuffled:
        dec, fields = parse_python_synth_verdict(qwen_replies.get(c.row_id))
        verdicts[c.row_id] = dec
        verdict_counts[dec] += 1
        if c.is_assert_verified:
            kg_total += 1
            if dec == "reject":
                kg_rejected += 1
        if dec == "admit":
            if fields and fields["mbpp_relevance"] == "high":
                high_by_stratum[c.stratum].append(c)
            else:
                med_by_stratum[c.stratum].append(c)
        elif dec == "abstain":
            abstain_by_stratum[c.stratum].append(c)
        # 'reject' is strictly excluded.

    # Allocate quotas per source independently so exact source_targets are preserved
    quotas: dict[Any, int] = {}
    for src, need in sorted(targets.items()):
        if need == 0:
            continue
        src_base = Counter({s: cnt for s, cnt in baseline_strata.items() if s[0] == src})
        quotas.update(_allocate_stratum_quotas(src_base, need))

    selected: list[PythonSynthCandidate] = []
    selected_ids: set[str] = set()
    used_families: set[str] = set()
    backfill_abstain = 0

    def _pick(
        pool: list[PythonSynthCandidate], need: int, *, prefer_clean_format: bool = False
    ) -> list[PythonSynthCandidate]:
        """Pick up to `need` unselected candidates of a pool, best ranked first."""
        if need <= 0 or not pool:
            return []
        avail = [c for c in pool if c.row_id not in selected_ids]
        if prefer_clean_format:
            # Safe tie-break inside mbpp_relevance == 'high': prefer single clean code block with
            # zero
            # top-level trailing print(...) while preserving legitimate inner_print inside def/class
            # bodies.
            avail.sort(
                key=lambda c: (
                    1 if (c.has_top_level_trailing_print or c.is_multi_block) else 0,
                    1 if c.is_multi_block else 0,
                    1 if c.has_top_level_trailing_print else 0,
                )
            )
        fresh = [c for c in avail if c.family not in used_families]
        rep = [c for c in avail if c.family in used_families]
        chosen = fresh[:need]
        if len(chosen) < need:
            chosen.extend(rep[: need - len(chosen)])
        for c in chosen:
            selected_ids.add(c.row_id)
            used_families.add(c.family)
        return chosen

    # Pass 1: exact stratum quota fill (high relevance [clean-block tie-break] -> medium -> abstain
    # backfill)
    for stratum in sorted(quotas.keys(), key=str):
        need = quotas[stratum]
        got = _pick(high_by_stratum[stratum], need, prefer_clean_format=True)
        selected.extend(got)
        rem = need - len(got)
        if rem > 0:
            m_got = _pick(med_by_stratum[stratum], rem)
            selected.extend(m_got)
            rem -= len(m_got)
        if rem > 0:
            a_got = _pick(abstain_by_stratum[stratum], rem)
            backfill_abstain += len(a_got)
            selected.extend(a_got)

    # Pass 2: top off any per-source shortfall across strata within the same source
    sel_by_src = Counter(c.source for c in selected)
    for src, need in sorted(targets.items()):
        rem = need - sel_by_src[src]
        if rem <= 0:
            continue
        for bucket_map, is_abs, pref_clean in (
            (high_by_stratum, False, True),
            (med_by_stratum, False, False),
            (abstain_by_stratum, True, False),
        ):
            if rem <= 0:
                break
            flat = [c for s in sorted(bucket_map, key=str) if s[0] == src for c in bucket_map[s]]
            picks = _pick(flat, rem, prefer_clean_format=pref_clean)
            selected.extend(picks)
            rem -= len(picks)
            if is_abs:
                backfill_abstain += len(picks)

    if len(selected) != target_dose:
        raise ValueError(
            f"insufficient non-rejected Python-synth originals to fill target_dose={target_dose}: "
            f"got {len(selected)}"
        )

    selected_strata = Counter(c.stratum for c in selected)
    stratum_tvd = _total_variation_distance(baseline_strata, selected_strata)
    family_retention = len(used_families) / max(1, len(baseline_families))

    guard_failures: list[str] = []
    if stratum_tvd > max_stratum_tvd:
        guard_failures.append(f"stratum_tvd {stratum_tvd:.4f} > {max_stratum_tvd}")
    if family_retention < min_family_retention:
        guard_failures.append(f"family_retention {family_retention:.4f} < {min_family_retention}")

    entered = [c.row_id for c in selected if c.row_id not in baseline_ids]
    left = [c.row_id for c in baseline if c.row_id not in selected_ids]

    # Select strictly disjoint Qwen-admitted runner-up val buffer rows per source for
    # datapipe.py:362
    val_buf_by_src: dict[str, list[str]] = {}
    val_buf_all: list[str] = []
    if source_val_buffer_counts:
        buf_seen = set(selected_ids)
        for src, buf_need in sorted(source_val_buffer_counts.items()):
            if buf_need < 0:
                raise ValueError(f"negative val buffer count for {src}: {buf_need}")
            picked_buf: list[str] = []
            for bucket_map in (high_by_stratum, med_by_stratum):
                if len(picked_buf) >= buf_need:
                    break
                for s in sorted(bucket_map, key=str):
                    if s[0] != src:
                        continue
                    for c in bucket_map[s]:
                        if c.row_id not in buf_seen:
                            buf_seen.add(c.row_id)
                            picked_buf.append(c.row_id)
                            if len(picked_buf) >= buf_need:
                                break
                    if len(picked_buf) >= buf_need:
                        break
            if len(picked_buf) < buf_need:
                raise ValueError(
                    f"insufficient disjoint Qwen-admitted val buffer rows for {src}: need "
                    f"{buf_need}, got {len(picked_buf)}"
                )
            val_buf_by_src[src] = picked_buf
            val_buf_all.extend(picked_buf)

    return {
        "schema": PYTHON_SYNTH_PREPACK_SCHEMA,
        "target_dose": target_dose,
        "source_targets": targets,
        "candidate_pool_size": len(unique_cands),
        "guards_passed": len(guard_failures) == 0,
        "guard_failures": guard_failures,
        "stratum_tvd": round(stratum_tvd, 5),
        "baseline_distinct_families": len(baseline_families),
        "selected_distinct_families": len(used_families),
        "family_retention": round(family_retention, 5),
        "turnover": {
            "entered_count": len(entered),
            "left_count": len(left),
            "retained_count": target_dose - len(entered),
            "turnover_fraction": round(len(entered) / target_dose, 4),
        },
        "baseline_verdict_breakdown": dict(Counter(verdicts[c.row_id] for c in baseline)),
        "selected_verdict_breakdown": dict(Counter(verdicts[c.row_id] for c in selected)),
        "pool_verdict_breakdown": dict(verdict_counts),
        "backfill_abstain_count": backfill_abstain,
        "known_good_false_reject": {
            "rejected": kg_rejected,
            "total": kg_total,
            "rate": round(kg_rejected / kg_total, 4) if kg_total else 0.0,
        },
        "baseline_trailing_print_count": sum(1 for c in baseline if c.has_top_level_trailing_print),
        "selected_trailing_print_count": sum(1 for c in selected if c.has_top_level_trailing_print),
        "baseline_multi_block_count": sum(1 for c in baseline if c.is_multi_block),
        "selected_multi_block_count": sum(1 for c in selected if c.is_multi_block),
        "selected_row_ids": [c.row_id for c in selected],
        "val_buffer_row_ids": val_buf_all,
        "val_buffer_row_ids_by_source": val_buf_by_src,
        "baseline_row_ids": [c.row_id for c in baseline],
    }


def price_python_synth_scoring(
    num_scored_candidates: int,
    num_check_cases: int,
    *,
    avg_prompt_tokens: int = 660,
    max_completion_tokens: int = 1536,
    expected_completion_tokens: int = 450,
    conservative_mean_completion_tokens: int = 750,
    enable_thinking: bool = True,
    active_params: int = REFERENCE_PRE_RUN_ACTIVE_PARAMS_QWEN4_35B_A3B,
    active_params_source: str = "pre_run_reference_estimate",
    num_gpus: int = 4,
    realistic_prefill_tok_s_per_gpu: float = 15_000.0,
    conservative_prefill_tok_s_per_gpu: float = 5_000.0,
    realistic_decode_tok_s_per_gpu: float = 1500.0,
    conservative_decode_tok_s_per_gpu: float = 500.0,
    fixed_overhead_hours: float = 1.0,
) -> dict[str, Any]:
    """Compute thinking-safe 4xH200 wall-clock and C_data FLOP envelope for Python-synth audits."""
    if num_scored_candidates < 0 or num_check_cases < 0 or num_gpus <= 0:
        raise ValueError("invalid scoring counts or GPU count")
    if enable_thinking and max_completion_tokens < 1024:
        raise ValueError(
            "thinking-enabled Python-synth audit requires max_completion_tokens >= 1024"
        )

    total_calls = num_scored_candidates + num_check_cases
    prompt_tokens = total_calls * avg_prompt_tokens
    expected_gen = total_calls * expected_completion_tokens
    conservative_gen = total_calls * conservative_mean_completion_tokens
    cap_gen = total_calls * max_completion_tokens

    c_data_expected_flops = 2 * active_params * (prompt_tokens + expected_gen)
    c_data_conservative_flops = 2 * active_params * (prompt_tokens + conservative_gen)
    c_data_upper_flops = 2 * active_params * (prompt_tokens + cap_gen)

    realistic_hours = (
        fixed_overhead_hours
        + prompt_tokens / (num_gpus * realistic_prefill_tok_s_per_gpu * 3600.0)
        + expected_gen / (num_gpus * realistic_decode_tok_s_per_gpu * 3600.0)
    )
    conservative_hours = (
        fixed_overhead_hours
        + prompt_tokens / (num_gpus * conservative_prefill_tok_s_per_gpu * 3600.0)
        + conservative_gen / (num_gpus * conservative_decode_tok_s_per_gpu * 3600.0)
    )
    return {
        "enable_thinking": enable_thinking,
        "max_completion_tokens_per_call": max_completion_tokens,
        "expected_completion_tokens_per_call": expected_completion_tokens,
        "conservative_mean_completion_tokens_per_call": conservative_mean_completion_tokens,
        "num_scored_candidates": num_scored_candidates,
        "num_check_cases": num_check_cases,
        "total_calls": total_calls,
        "prompt_tokens": prompt_tokens,
        "expected_completion_tokens": expected_gen,
        "conservative_completion_tokens": conservative_gen,
        "max_completion_tokens": cap_gen,
        "active_params": active_params,
        "active_params_source": active_params_source,
        "c_data_expected_flops": c_data_expected_flops,
        "c_data_conservative_flops": c_data_conservative_flops,
        "c_data_upper_flops": c_data_upper_flops,
        "realistic_wall_hours_exact": realistic_hours,
        "conservative_wall_hours_exact": conservative_hours,
        "realistic_wall_hours": round(realistic_hours, 2),
        "realistic_h200_gpu_hours": round(realistic_hours * num_gpus, 2),
        "conservative_wall_hours": round(conservative_hours, 2),
        "conservative_h200_gpu_hours": round(conservative_hours * num_gpus, 2),
        "within_96_h200_gpu_hours_realistic": realistic_hours * num_gpus <= MAX_H200_GPU_HOURS,
        "within_96_h200_gpu_hours_conservative": conservative_hours * num_gpus
        <= MAX_H200_GPU_HOURS,
    }


def price_two_lane_qwen_budget(
    tinygsm_price: dict[str, Any],
    python_synth_price: dict[str, Any],
    *,
    shared_setup_credit_hours: float = 1.0,
    num_gpus: int = 4,
) -> dict[str, Any]:
    """Combine TinyGSM + Python-synth thinking-safe Qwen budgets and verify <= 96 H200 GPU-hours."""
    tg_r = float(
        tinygsm_price.get("realistic_wall_hours_exact", tinygsm_price["realistic_wall_hours"])
    )
    py_r = float(
        python_synth_price.get(
            "realistic_wall_hours_exact", python_synth_price["realistic_wall_hours"]
        )
    )
    tg_c = float(
        tinygsm_price.get("conservative_wall_hours_exact", tinygsm_price["conservative_wall_hours"])
    )
    py_c = float(
        python_synth_price.get(
            "conservative_wall_hours_exact", python_synth_price["conservative_wall_hours"]
        )
    )
    real_wall = max(0.0, tg_r + py_r - shared_setup_credit_hours)
    cons_wall = max(0.0, tg_c + py_c - shared_setup_credit_hours)
    return {
        "lanes": ["tinygsm", "python_synth"],
        "combined_calls": tinygsm_price["total_calls"] + python_synth_price["total_calls"],
        "combined_prompt_tokens": tinygsm_price["prompt_tokens"]
        + python_synth_price["prompt_tokens"],
        "combined_expected_completion_tokens": tinygsm_price["expected_completion_tokens"]
        + python_synth_price["expected_completion_tokens"],
        "combined_conservative_completion_tokens": tinygsm_price["conservative_completion_tokens"]
        + python_synth_price["conservative_completion_tokens"],
        "combined_c_data_expected_flops": tinygsm_price["c_data_expected_flops"]
        + python_synth_price["c_data_expected_flops"],
        "combined_c_data_conservative_flops": tinygsm_price["c_data_conservative_flops"]
        + python_synth_price["c_data_conservative_flops"],
        "combined_c_data_upper_flops": tinygsm_price["c_data_upper_flops"]
        + python_synth_price["c_data_upper_flops"],
        "realistic_wall_hours": round(real_wall, 2),
        "realistic_h200_gpu_hours": round(real_wall * num_gpus, 2),
        "conservative_wall_hours": round(cons_wall, 2),
        "conservative_h200_gpu_hours": round(cons_wall * num_gpus, 2),
        "within_96_h200_gpu_hours_realistic": real_wall * num_gpus <= MAX_H200_GPU_HOURS,
        "within_96_h200_gpu_hours_conservative": cons_wall * num_gpus <= MAX_H200_GPU_HOURS,
    }
