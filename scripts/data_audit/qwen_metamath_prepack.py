"""Pre-packing stratified Qwen Lane 5 MetaMathQA selector, candidate pool builder, and 5-lane budget pricer.

Selects an exact per-parent-capped (`cap <= 2`, `<= 13,574` pre-val / `13,534` post-val) MetaMathQA
roster across 100% of clean GSM8K train parents (~6,859 parents) from a stratified candidate pool
of up to `40,000` clean candidates (`<= 6`/parent for `enable_thinking=False` or 4xH200 `True`;
auto-capped to `<= 20,000` = `<= 3`/parent if `enable_thinking=True` wins the A/B gate on 4xH100 SXM5).

Qwen4-35B-A3B never generates training text; it audits unchanged approved MetaMathQA originals
(comparing `GSM_Rephrased` against parent `original_question`) and ranks admitted candidates by
pedagogical quality (`high` > `medium`), preserving `1` `GSM_AnsAug` + `1` `GSM_Rephrased` per
parent where both are admitted, admitting zero `reject` rows, and preserving 100% parent coverage.
"""

from __future__ import annotations

import math
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

from nanochat.datapipe import doc_key
from scripts.data_audit.qwen_finemath_prepack import (
    MAX_LANE4_WALL_HOURS,
    price_four_lane_qwen_budget,
)
from scripts.data_audit.qwen_metamath_check import (
    METAMATH_CHECK_SCHEMA,
    parse_metamath_verdict,
)
from scripts.data_audit.qwen_tinygsm_prepack import MAX_H200_GPU_HOURS
from scripts.data_audit.reviewed_sft import gsm8k_reason
from scripts.data_audit.reviewed_sft_clean import (
    ARITHMETIC_EQUATION_RE,
    BROAD_ARITH_RE,
    MAX_METAMATH_PER_PARENT,
    MAX_SFT_BPE_TOKENS,
    REFERENCE_PRE_RUN_ACTIVE_PARAMS_QWEN4_35B_A3B,
    metamath_has_equation_error,
    metamath_hygiene_defect_reason,
    rendered_sft_token_length,
)
from scripts.data_v1_filters import sft_partition
from tasks.eval_suite import extract_math_answer, math_answers_match

METAMATH_PREPACK_SCHEMA = "qwen-metamath-prepack-selection-v1"
DEFAULT_METAMATH_CANDIDATES_NOTHINK = 40_000  # <= 6/parent across ~6,859 parents
DEFAULT_METAMATH_CANDIDATES_THINK_H100 = 20_000  # <= 3/parent auto-cap on 4xH100 SXM5 if thinking=True
DEFAULT_METAMATH_CANDIDATES_THINK_H200 = 40_000  # <= 6/parent on 4xH200
DEFAULT_METAMATH_CHECK_CASES = 200
DEFAULT_METAMATH_AVG_PROMPT_TOKENS = 605  # measured 4,000-cand mean 599.9 (incl. +77.9 original_question on Rephrased) + 5 margin
# Real GSM8K/MetaMathQA contains ~1.2% parent-correlated defective parents (all 1..6 augmentations
# unanimously rejected by Qwen; final_gsm8k still covers 100% of clean GSM8K parents x8 in SFT).
# A 0.97 floor catches catastrophic scorer collapse (>3% parent loss) without rejecting genuine
# parent-level defect filtering under the zero-reject invariant.
DEFAULT_MIN_METAMATH_PARENT_COVERAGE = 0.97


@dataclass(frozen=True)
class MetaMathCandidate:
    row_id: str
    doc_key: str
    rtype: str  # 'GSM_AnsAug' or 'GSM_Rephrased'
    parent_question: str
    query: str
    response: str
    is_gpt3_arith: bool
    is_known_good: bool = False


def build_metamath_candidate_pool(
    base_dir: Any,
    *,
    max_candidates: int = DEFAULT_METAMATH_CANDIDATES_NOTHINK,
    max_per_parent: int = 6,
    check_token_length: bool = True,
) -> dict[str, Any]:
    """Stream cached MetaMathQA parquets and build a stratified balanced candidate pool across all clean parents.

    Selects up to `max_per_parent` clean rows per parent (alternating `GSM_AnsAug` and `GSM_Rephrased`,
    preferring tier-0 GPT-3 arithmetic shapes before tier-1 broad arithmetic) capped at `max_candidates`
    while guaranteeing 100% coverage of all distinct clean parents before filling deeper per-parent slots.
    """
    import pyarrow.parquet as pq

    from tasks.gsm8k import GSM8K
    from tasks.gsm8k import extract_answer as extract_gsm8k_answer

    if max_candidates <= 0 or max_per_parent <= 0:
        raise ValueError("max_candidates and max_per_parent must be positive")

    base_str = str(Path(base_dir))
    prev_env = os.environ.get("NANOCHAT_BASE_DIR")
    changed_env = prev_env != base_str
    if changed_env:
        os.environ["NANOCHAT_BASE_DIR"] = base_str
    try:
        gsm = GSM8K(subset="main", split="train")
        clean_parent_ans: dict[str, str] = {}
        for i in range(len(gsm)):
            d = gsm[i]
            if sft_partition(d) != "train" or gsm8k_reason(d) is not None:
                continue
            q = d["messages"][0]["content"].strip()
            parts = d["messages"][1]["content"]
            full_text = (
                "".join(p["text"] for p in parts if p.get("type") == "text")
                if isinstance(parts, list)
                else str(parts)
            )
            ans = extract_gsm8k_answer(full_text)
            if ans is not None:
                clean_parent_ans[q] = ans
    finally:
        if changed_env:
            if prev_env is None:
                os.environ.pop("NANOCHAT_BASE_DIR", None)
            else:
                os.environ["NANOCHAT_BASE_DIR"] = prev_env

    mm_root = Path(base_str) / "task_data" / "meta-math--MetaMathQA"
    parquets = sorted(mm_root.glob("**/*.parquet"))
    if not parquets:
        raise RuntimeError(f"MetaMathQA parquet cache not found under {mm_root}")

    by_parent: dict[str, dict[str, dict[str, tuple[int, str, MetaMathCandidate]]]] = defaultdict(
        lambda: {"GSM_AnsAug": {}, "GSM_Rephrased": {}}
    )
    total_clean_pool = 0
    row_idx = 0
    for ppath in parquets:
        pf = pq.ParquetFile(ppath)
        for batch in pf.iter_batches(batch_size=8192, columns=["type", "query", "original_question", "response"]):
            for row in batch.to_pylist():
                cur_idx = row_idx
                row_idx += 1
                rtype = row["type"]
                if rtype not in ("GSM_AnsAug", "GSM_Rephrased"):
                    continue
                orig_q = (row.get("original_question") or "").strip()
                parent_ans = clean_parent_ans.get(orig_q)
                if parent_ans is None:
                    continue
                resp = row["response"]
                if "<<" in resp:
                    continue
                is_gpt3 = bool(ARITHMETIC_EQUATION_RE.search(resp))
                if not is_gpt3 and not BROAD_ARITH_RE.search(resp):
                    continue
                if not math_answers_match(extract_math_answer(resp), parent_ans):
                    continue
                if metamath_has_equation_error(resp):
                    continue
                if metamath_hygiene_defect_reason(rtype, row["query"], resp) is not None:
                    continue
                doc = {
                    "messages": [
                        {"role": "user", "content": row["query"]},
                        {"role": "assistant", "content": resp},
                    ]
                }
                if sft_partition(doc) != "train":
                    continue
                if (
                    check_token_length
                    and (len(row["query"]) + len(resp)) >= MAX_SFT_BPE_TOKENS - 64
                    and rendered_sft_token_length(doc) > MAX_SFT_BPE_TOKENS
                ):
                    continue
                dk = doc_key(doc)
                bucket = by_parent[orig_q][rtype]
                if dk in bucket:
                    continue
                total_clean_pool += 1
                tie = sha256(f"{orig_q}\0{dk}".encode("utf-8")).hexdigest()
                tier = 0 if is_gpt3 else 1
                cand = MetaMathCandidate(
                    row_id=f"mm:prod:{cur_idx}:{dk[:12]}",
                    doc_key=dk,
                    rtype=rtype,
                    parent_question=orig_q,
                    query=row["query"],
                    response=resp,
                    is_gpt3_arith=is_gpt3,
                )
                bucket[dk] = (tier, tie, cand)

    # Build round-robin depth-first strata across all clean parents so every parent gets slots 1..k evenly
    per_parent_ordered: dict[str, list[MetaMathCandidate]] = {}
    for orig_q in sorted(by_parent.keys()):
        aug = sorted(by_parent[orig_q]["GSM_AnsAug"].values(), key=lambda x: (x[0], x[1]))
        rep = sorted(by_parent[orig_q]["GSM_Rephrased"].values(), key=lambda x: (x[0], x[1]))
        ordered: list[MetaMathCandidate] = []
        i_a = i_r = 0
        start_rep = (sha256(orig_q.encode("utf-8")).digest()[0] & 1) == 1
        while len(ordered) < max_per_parent and (i_a < len(aug) or i_r < len(rep)):
            a_tier = aug[i_a][0] if i_a < len(aug) else 99
            r_tier = rep[i_r][0] if i_r < len(rep) else 99
            if a_tier < r_tier:
                ordered.append(aug[i_a][2])
                i_a += 1
            elif r_tier < a_tier:
                ordered.append(rep[i_r][2])
                i_r += 1
            else:
                turn_rep = ((len(ordered) % 2 == 1) ^ start_rep)
                if turn_rep and i_r < len(rep):
                    ordered.append(rep[i_r][2])
                    i_r += 1
                elif i_a < len(aug):
                    ordered.append(aug[i_a][2])
                    i_a += 1
                elif i_r < len(rep):
                    ordered.append(rep[i_r][2])
                    i_r += 1
        per_parent_ordered[orig_q] = ordered

    selected_pool: list[MetaMathCandidate] = []
    sorted_parents = sorted(per_parent_ordered.keys())
    for depth in range(max_per_parent):
        if len(selected_pool) >= max_candidates:
            break
        for orig_q in sorted_parents:
            if len(selected_pool) >= max_candidates:
                break
            plist = per_parent_ordered[orig_q]
            if depth < len(plist):
                selected_pool.append(plist[depth])

    type_counts = Counter(c.rtype for c in selected_pool)
    return {
        "total_clean_unique_rows": total_clean_pool,
        "distinct_clean_parents": len(sorted_parents),
        "candidate_pool_size": len(selected_pool),
        "max_candidates": max_candidates,
        "max_per_parent": max_per_parent,
        "pool_type_counts": dict(type_counts),
        "candidates": selected_pool,
    }


def select_metamath_prepack(
    candidates: list[MetaMathCandidate],
    qwen_replies: dict[str, dict[str, Any]],
    *,
    check_report: dict[str, Any],
    max_per_parent: int = MAX_METAMATH_PER_PARENT,
    val_buffer_count: int = 0,
    min_parent_coverage: float = DEFAULT_MIN_METAMATH_PARENT_COVERAGE,
    seed: int = 42,
) -> dict[str, Any]:
    """Select an exact per-parent-capped (`cap <= 2`) MetaMathQA roster using Lane 5 Qwen verdicts.

    Hard gates:
      - `check_report['schema'] == METAMATH_CHECK_SCHEMA` and `check_report['passed'] == True`.
      - Zero `reject` rows are ever admitted.
      - Distinct `doc_key` enforced across selected roster + strictly disjoint val buffer.
      - Per-parent cap `<= max_per_parent` (default `2`), preferring `admit` (`high` > `medium`),
        preserving `1 GSM_AnsAug + 1 GSM_Rephrased` where both admitted, else top `2` admitted,
        and backfilling `abstain` only when `< max_per_parent` admitted candidates exist for a parent.
      - `parent_coverage >= min_parent_coverage` (default `0.97`, allowing ~1–2% parent-correlated
        GSM8K/MetaMathQA defects to be purged cleanly while still blocking scorer collapse).
    """
    if not isinstance(check_report, dict) or check_report.get("schema") != METAMATH_CHECK_SCHEMA:
        raise ValueError("missing or invalid MetaMathQA check report schema")
    if not check_report.get("passed"):
        raise ValueError(f"cannot select MetaMathQA prepack: check suite failed ({check_report.get('failures')})")
    if max_per_parent <= 0:
        raise ValueError("max_per_parent must be positive")
    if val_buffer_count < 0:
        raise ValueError(f"val_buffer_count must be non-negative (got {val_buffer_count})")
    if (
        isinstance(min_parent_coverage, bool)
        or not isinstance(min_parent_coverage, (int, float))
        or not math.isfinite(float(min_parent_coverage))
        or not (0.0 < float(min_parent_coverage) <= 1.0)
    ):
        raise ValueError(f"min_parent_coverage must be finite in (0, 1] (got {min_parent_coverage!r})")
    min_parent_coverage = float(min_parent_coverage)

    # Deduplicate by stock doc_key deterministically
    unique_cands: list[MetaMathCandidate] = []
    seen_keys: set[str] = set()
    for c in candidates:
        if c.doc_key in seen_keys:
            continue
        seen_keys.add(c.doc_key)
        unique_cands.append(c)

    if not unique_cands:
        raise ValueError("empty MetaMathQA candidate pool")

    # Group by parent
    by_parent: dict[str, list[MetaMathCandidate]] = defaultdict(list)
    for c in unique_cands:
        by_parent[c.parent_question].append(c)

    def _baseline_sort_key(c: MetaMathCandidate) -> tuple[int, str]:
        return (0 if c.is_gpt3_arith else 1, sha256(f"{c.parent_question}\0{c.doc_key}".encode("utf-8")).hexdigest())

    # Deterministic hash-order baseline (identical logic to _approved_metamath_arith_keys)
    baseline: list[MetaMathCandidate] = []
    for orig_q in sorted(by_parent.keys()):
        p_cands = by_parent[orig_q]
        aug = sorted((c for c in p_cands if c.rtype == "GSM_AnsAug"), key=_baseline_sort_key)
        rep = sorted((c for c in p_cands if c.rtype == "GSM_Rephrased"), key=_baseline_sort_key)
        picked: list[MetaMathCandidate] = []
        i_a = i_r = 0
        start_rep = (sha256(orig_q.encode("utf-8")).digest()[0] & 1) == 1
        while len(picked) < max_per_parent and (i_a < len(aug) or i_r < len(rep)):
            a_tier = 0 if (i_a < len(aug) and aug[i_a].is_gpt3_arith) else (1 if i_a < len(aug) else 99)
            r_tier = 0 if (i_r < len(rep) and rep[i_r].is_gpt3_arith) else (1 if i_r < len(rep) else 99)
            if a_tier < r_tier:
                picked.append(aug[i_a])
                i_a += 1
            elif r_tier < a_tier:
                picked.append(rep[i_r])
                i_r += 1
            else:
                turn_rep = ((len(picked) % 2 == 1) ^ start_rep)
                if turn_rep and i_r < len(rep):
                    picked.append(rep[i_r])
                    i_r += 1
                elif i_a < len(aug):
                    picked.append(aug[i_a])
                    i_a += 1
                elif i_r < len(rep):
                    picked.append(rep[i_r])
                    i_r += 1
        baseline.extend(picked)

    # Parse all Qwen verdicts
    verdicts: dict[str, str] = {}
    substance: dict[str, str] = {}
    verdict_counts: Counter = Counter()
    kg_total = 0
    kg_rejected = 0
    for c in unique_cands:
        dec, fields = parse_metamath_verdict(qwen_replies.get(c.row_id))
        verdicts[c.row_id] = dec
        substance[c.row_id] = fields["educational_substance"] if fields else "none"
        verdict_counts[dec] += 1
        if c.is_known_good:
            kg_total += 1
            if dec == "reject":
                kg_rejected += 1

    def _qwen_rank_key(c: MetaMathCandidate) -> tuple[int, int, str]:
        sub_rank = 0 if substance[c.row_id] == "high" else (1 if substance[c.row_id] == "medium" else 2)
        return (sub_rank, 0 if c.is_gpt3_arith else 1, sha256(f"{seed}\0{c.doc_key}".encode("utf-8")).hexdigest())

    selected: list[MetaMathCandidate] = []
    selected_ids: set[str] = set()
    backfill_abstain = 0
    runner_up_admitted: list[MetaMathCandidate] = []

    for orig_q in sorted(by_parent.keys()):
        p_cands = by_parent[orig_q]
        admitted_aug = sorted(
            (c for c in p_cands if verdicts[c.row_id] == "admit" and c.rtype == "GSM_AnsAug"),
            key=_qwen_rank_key,
        )
        admitted_rep = sorted(
            (c for c in p_cands if verdicts[c.row_id] == "admit" and c.rtype == "GSM_Rephrased"),
            key=_qwen_rank_key,
        )
        abstain_pool = sorted(
            (c for c in p_cands if verdicts[c.row_id] == "abstain"),
            key=_baseline_sort_key,
        )

        picked: list[MetaMathCandidate] = []
        # Preserve 1 AnsAug + 1 Rephrased diversity where both admitted (for max_per_parent >= 2)
        if max_per_parent >= 2 and admitted_aug and admitted_rep:
            picked.append(admitted_aug[0])
            picked.append(admitted_rep[0])
            remaining_admitted = sorted(admitted_aug[1:] + admitted_rep[1:], key=_qwen_rank_key)
        else:
            remaining_admitted = sorted(admitted_aug + admitted_rep, key=_qwen_rank_key)

        while len(picked) < max_per_parent and remaining_admitted:
            picked.append(remaining_admitted.pop(0))

        # Backfill abstain only if parent is still under cap (never admit reject)
        while len(picked) < max_per_parent and abstain_pool:
            picked.append(abstain_pool.pop(0))
            backfill_abstain += 1

        for c in picked:
            selected.append(c)
            selected_ids.add(c.row_id)
        runner_up_admitted.extend(remaining_admitted)

    # Strictly disjoint Qwen-admitted runner-up val buffer keys for datapipe.py:362
    val_buf_ids: list[str] = []
    if val_buffer_count > 0:
        runner_up_admitted.sort(key=_qwen_rank_key)
        buf_seen = set(selected_ids)
        for c in runner_up_admitted:
            if c.row_id not in buf_seen:
                buf_seen.add(c.row_id)
                val_buf_ids.append(c.row_id)
                if len(val_buf_ids) >= val_buffer_count:
                    break
        if len(val_buf_ids) < val_buffer_count:
            raise ValueError(
                f"insufficient disjoint Qwen-admitted MetaMathQA val buffer rows: need {val_buffer_count}, got {len(val_buf_ids)}"
            )

    baseline_ids = {c.row_id for c in baseline}
    entered = [c.row_id for c in selected if c.row_id not in baseline_ids]
    left = [c.row_id for c in baseline if c.row_id not in selected_ids]

    sel_parents = {c.parent_question for c in selected}
    all_parents = set(by_parent.keys())
    parent_coverage = len(sel_parents) / max(1, len(all_parents))
    sel_verdict_counts = Counter(verdicts[c.row_id] for c in selected)
    base_verdict_counts = Counter(verdicts[c.row_id] for c in baseline)
    sel_sub_counts = Counter(substance[c.row_id] for c in selected)
    sel_type_counts = Counter(c.rtype for c in selected)
    base_type_counts = Counter(c.rtype for c in baseline)

    # Check per-parent cap invariant and zero rejects
    parent_counts = Counter(c.parent_question for c in selected)
    max_obs_per_parent = max(parent_counts.values()) if parent_counts else 0
    guard_failures: list[str] = []
    if sel_verdict_counts.get("reject", 0) > 0:
        guard_failures.append(f"admitted {sel_verdict_counts['reject']} rejected rows")
    if max_obs_per_parent > max_per_parent:
        guard_failures.append(f"max_obs_per_parent {max_obs_per_parent} > {max_per_parent}")
    if parent_coverage < min_parent_coverage:
        guard_failures.append(f"parent_coverage {parent_coverage:.4f} < {min_parent_coverage:.4f}")

    return {
        "schema": METAMATH_PREPACK_SCHEMA,
        "candidate_pool_size": len(unique_cands),
        "distinct_pool_parents": len(all_parents),
        "distinct_selected_parents": len(sel_parents),
        "parent_coverage": round(parent_coverage, 5),
        "min_parent_coverage": min_parent_coverage,
        "max_per_parent_cap": max_per_parent,
        "max_observed_per_parent": max_obs_per_parent,
        "baseline_selected_count": len(baseline),
        "selected_count": len(selected),
        "guards_passed": len(guard_failures) == 0,
        "guard_failures": guard_failures,
        "turnover": {
            "entered_count": len(entered),
            "left_count": len(left),
            "retained_count": len(selected) - len(entered),
            "turnover_fraction": round(len(entered) / max(1, len(selected)), 4),
        },
        "baseline_verdict_breakdown": dict(base_verdict_counts),
        "selected_verdict_breakdown": dict(sel_verdict_counts),
        "pool_verdict_breakdown": dict(verdict_counts),
        "selected_substance_breakdown": dict(sel_sub_counts),
        "baseline_type_breakdown": dict(base_type_counts),
        "selected_type_breakdown": dict(sel_type_counts),
        "backfill_abstain_count": backfill_abstain,
        "known_good_false_reject": {
            "rejected": kg_rejected,
            "total": kg_total,
            "rate": round(kg_rejected / kg_total, 4) if kg_total else 0.0,
        },
        "selected_row_ids": [c.row_id for c in selected],
        "selected_doc_keys": [c.doc_key for c in selected],
        "val_buffer_row_ids": val_buf_ids,
        "baseline_row_ids": [c.row_id for c in baseline],
    }


def price_metamath_scoring(
    num_scored_candidates: int = DEFAULT_METAMATH_CANDIDATES_NOTHINK,
    num_check_cases: int = DEFAULT_METAMATH_CHECK_CASES,
    *,
    avg_prompt_tokens: int = DEFAULT_METAMATH_AVG_PROMPT_TOKENS,
    enable_thinking: bool = False,
    max_completion_tokens: int | None = None,
    expected_completion_tokens: int | None = None,
    conservative_mean_completion_tokens: int | None = None,
    active_params: int = REFERENCE_PRE_RUN_ACTIVE_PARAMS_QWEN4_35B_A3B,
    active_params_source: str = "pre_run_reference_estimate",
    num_gpus: int = 4,
    realistic_prefill_tok_s_per_gpu: float = 15_000.0,
    conservative_prefill_tok_s_per_gpu: float = 5_000.0,
    realistic_decode_tok_s_per_gpu: float = 1_500.0,
    conservative_decode_tok_s_per_gpu: float = 500.0,
    fixed_overhead_hours: float = 0.5,
) -> dict[str, Any]:
    """Price Lane 5 MetaMathQA semantic audit C_data FLOPs and 4-GPU wall/GPU-hour envelope."""
    if num_scored_candidates < 0 or num_check_cases < 0 or num_gpus <= 0 or avg_prompt_tokens <= 0:
        raise ValueError("invalid MetaMathQA scoring counts or GPU count")
    resolved_max_comp = (1536 if enable_thinking else 96) if max_completion_tokens is None else int(max_completion_tokens)
    resolved_exp_comp = (400 if enable_thinking else 45) if expected_completion_tokens is None else int(expected_completion_tokens)
    resolved_cons_comp = (650 if enable_thinking else 60) if conservative_mean_completion_tokens is None else int(conservative_mean_completion_tokens)
    if enable_thinking and resolved_max_comp < 1024:
        raise ValueError("thinking-enabled MetaMathQA scoring requires max_completion_tokens >= 1024")

    total_calls = num_scored_candidates + num_check_cases
    prompt_tokens = total_calls * avg_prompt_tokens
    exp_gen = total_calls * resolved_exp_comp
    cons_gen = total_calls * resolved_cons_comp
    cap_gen = total_calls * resolved_max_comp

    c_data_exp = 2 * active_params * (prompt_tokens + exp_gen)
    c_data_cons = 2 * active_params * (prompt_tokens + cons_gen)
    c_data_cap = 2 * active_params * (prompt_tokens + cap_gen)

    real_wall = (
        fixed_overhead_hours
        + prompt_tokens / (num_gpus * realistic_prefill_tok_s_per_gpu * 3600.0)
        + exp_gen / (num_gpus * realistic_decode_tok_s_per_gpu * 3600.0)
    )
    cons_wall = (
        fixed_overhead_hours
        + prompt_tokens / (num_gpus * conservative_prefill_tok_s_per_gpu * 3600.0)
        + cons_gen / (num_gpus * conservative_decode_tok_s_per_gpu * 3600.0)
    )
    return {
        "lane": "metamath_semantic_audit",
        "enable_thinking": enable_thinking,
        "avg_prompt_tokens_per_call": avg_prompt_tokens,
        "max_completion_tokens_per_call": resolved_max_comp,
        "expected_completion_tokens_per_call": resolved_exp_comp,
        "conservative_mean_completion_tokens_per_call": resolved_cons_comp,
        "num_scored_candidates": num_scored_candidates,
        "num_check_cases": num_check_cases,
        "total_calls": total_calls,
        "prompt_tokens": prompt_tokens,
        "expected_completion_tokens": exp_gen,
        "conservative_completion_tokens": cons_gen,
        "max_completion_tokens": cap_gen,
        "active_params": active_params,
        "active_params_source": active_params_source,
        "c_data_expected_flops": c_data_exp,
        "c_data_conservative_flops": c_data_cons,
        "c_data_upper_flops": c_data_cap,
        "realistic_wall_hours_exact": real_wall,
        "conservative_wall_hours_exact": cons_wall,
        "realistic_wall_hours": round(real_wall, 2),
        "realistic_gpu_hours": round(real_wall * num_gpus, 2),
        "conservative_wall_hours": round(cons_wall, 2),
        "conservative_gpu_hours": round(cons_wall * num_gpus, 2),
        "within_96_h200_gpu_hours_realistic": real_wall * num_gpus <= MAX_H200_GPU_HOURS,
        "within_96_h200_gpu_hours_conservative": cons_wall * num_gpus <= MAX_H200_GPU_HOURS,
    }


def price_metamath_thinking_ab_arm(
    num_check_cases: int = DEFAULT_METAMATH_CHECK_CASES,
    *,
    avg_prompt_tokens: int = DEFAULT_METAMATH_AVG_PROMPT_TOKENS,
    enable_thinking: bool = True,
    active_params: int = REFERENCE_PRE_RUN_ACTIVE_PARAMS_QWEN4_35B_A3B,
    num_gpus: int = 4,
    realistic_prefill_tok_s_per_gpu: float = 15_000.0,
    conservative_prefill_tok_s_per_gpu: float = 5_000.0,
    realistic_decode_tok_s_per_gpu: float = 1_500.0,
    conservative_decode_tok_s_per_gpu: float = 500.0,
) -> dict[str, Any]:
    """Price the single incremental A/B arm (opposite of production thinking mode) on the 200-case MetaMathQA check."""
    return price_metamath_scoring(
        num_scored_candidates=0,
        num_check_cases=num_check_cases,
        avg_prompt_tokens=avg_prompt_tokens,
        enable_thinking=enable_thinking,
        active_params=active_params,
        num_gpus=num_gpus,
        realistic_prefill_tok_s_per_gpu=realistic_prefill_tok_s_per_gpu,
        conservative_prefill_tok_s_per_gpu=conservative_prefill_tok_s_per_gpu,
        realistic_decode_tok_s_per_gpu=realistic_decode_tok_s_per_gpu,
        conservative_decode_tok_s_per_gpu=conservative_decode_tok_s_per_gpu,
        fixed_overhead_hours=0.0,
    )


def price_five_lane_qwen_budget(
    tinygsm_price: dict[str, Any],
    python_synth_price: dict[str, Any],
    finemath_checked_price: dict[str, Any],
    finemath_complement_price: dict[str, Any] | None,
    metamath_price: dict[str, Any],
    *,
    sft_ab_preflight_price: dict[str, Any] | None = None,
    metamath_ab_arm_price: dict[str, Any] | None = None,
    shared_setup_credit_hours: float = 3.5,
    num_gpus: int = 4,
    max_wall_hours: float = MAX_LANE4_WALL_HOURS,
) -> dict[str, Any]:
    """Combine all 5 Qwen lanes (TinyGSM + Python-Synth + FineMath Checked + optional Complement + MetaMathQA).

    When `finemath_complement_price` is None, prices the 4-lane SFT+L3 fallback (L1+L2+L3+L5).
    Preserves exact unrounded wall/GPU-hour summation, zero A/B double-counting, and exact integer
    `2 * active_params * (prompt + completion)` FLOP parity.
    """
    if finemath_complement_price is not None:
        base = price_four_lane_qwen_budget(
            tinygsm_price,
            python_synth_price,
            finemath_checked_price,
            finemath_complement_price,
            sft_ab_preflight_price=sft_ab_preflight_price,
            shared_setup_credit_hours=0.0,
            num_gpus=num_gpus,
            max_wall_hours=max_wall_hours,
        )
        lanes = list(base["lanes"]) + ["metamath_semantic_audit"]
    else:
        from scripts.data_audit.qwen_finemath_prepack import (
            price_three_lane_qwen_budget,
        )

        base = price_three_lane_qwen_budget(
            tinygsm_price,
            python_synth_price,
            finemath_checked_price,
            sft_ab_preflight_price=sft_ab_preflight_price,
            shared_setup_credit_hours=0.0,
            num_gpus=num_gpus,
        )
        lanes = list(base["lanes"]) + ["metamath_semantic_audit"]

    mm_ab_calls = int(metamath_ab_arm_price["total_calls"]) if metamath_ab_arm_price else 0
    mm_ab_prompt = int(metamath_ab_arm_price["prompt_tokens"]) if metamath_ab_arm_price else 0
    mm_ab_exp_comp = int(metamath_ab_arm_price["expected_completion_tokens"]) if metamath_ab_arm_price else 0
    mm_ab_cons_comp = int(metamath_ab_arm_price["conservative_completion_tokens"]) if metamath_ab_arm_price else 0
    mm_ab_max_comp = int(metamath_ab_arm_price["max_completion_tokens"]) if metamath_ab_arm_price else 0
    mm_ab_exp_flops = int(metamath_ab_arm_price["c_data_expected_flops"]) if metamath_ab_arm_price else 0
    mm_ab_cons_flops = int(metamath_ab_arm_price["c_data_conservative_flops"]) if metamath_ab_arm_price else 0
    mm_ab_cap_flops = int(metamath_ab_arm_price["c_data_upper_flops"]) if metamath_ab_arm_price else 0
    mm_ab_real_h = float(metamath_ab_arm_price.get("realistic_wall_hours_exact", 0.0)) if metamath_ab_arm_price else 0.0
    mm_ab_cons_h = float(metamath_ab_arm_price.get("conservative_wall_hours_exact", 0.0)) if metamath_ab_arm_price else 0.0

    l5_r = float(metamath_price.get("realistic_wall_hours_exact", metamath_price["realistic_wall_hours"]))
    l5_c = float(metamath_price.get("conservative_wall_hours_exact", metamath_price["conservative_wall_hours"]))

    real_wall = max(0.0, base["realistic_wall_hours_exact"] + l5_r + mm_ab_real_h - shared_setup_credit_hours)
    cons_wall = max(0.0, base["conservative_wall_hours_exact"] + l5_c + mm_ab_cons_h - shared_setup_credit_hours)
    real_gpu_h_exact = real_wall * num_gpus
    cons_gpu_h_exact = cons_wall * num_gpus

    ab_by_lane = dict(base.get("sft_ab_incremental_flops_by_lane", {}))
    if metamath_ab_arm_price is not None:
        ab_by_lane["metamath"] = {
            "expected": mm_ab_exp_flops,
            "conservative": mm_ab_cons_flops,
            "upper": mm_ab_cap_flops,
        }

    return {
        "lanes": lanes,
        "includes_lane4_complement": finemath_complement_price is not None,
        "includes_sft_thinking_ab_preflight": base["includes_sft_thinking_ab_preflight"] or (metamath_ab_arm_price is not None),
        "sft_ab_incremental_expected_flops": int(base["sft_ab_incremental_expected_flops"]) + mm_ab_exp_flops,
        "sft_ab_incremental_flops_by_lane": ab_by_lane,
        "combined_calls": int(base["combined_calls"]) + int(metamath_price["total_calls"]) + mm_ab_calls,
        "combined_prompt_tokens": int(base["combined_prompt_tokens"]) + int(metamath_price["prompt_tokens"]) + mm_ab_prompt,
        "combined_expected_completion_tokens": (
            int(base["combined_expected_completion_tokens"])
            + int(metamath_price["expected_completion_tokens"])
            + mm_ab_exp_comp
        ),
        "combined_conservative_completion_tokens": (
            int(base["combined_conservative_completion_tokens"])
            + int(metamath_price["conservative_completion_tokens"])
            + mm_ab_cons_comp
        ),
        "combined_max_completion_tokens": (
            int(base["combined_max_completion_tokens"])
            + int(metamath_price["max_completion_tokens"])
            + mm_ab_max_comp
        ),
        "combined_c_data_expected_flops": (
            int(base["combined_c_data_expected_flops"])
            + int(metamath_price["c_data_expected_flops"])
            + mm_ab_exp_flops
        ),
        "combined_c_data_conservative_flops": (
            int(base["combined_c_data_conservative_flops"])
            + int(metamath_price["c_data_conservative_flops"])
            + mm_ab_cons_flops
        ),
        "combined_c_data_upper_flops": (
            int(base["combined_c_data_upper_flops"])
            + int(metamath_price["c_data_upper_flops"])
            + mm_ab_cap_flops
        ),
        "realistic_wall_hours_exact": real_wall,
        "conservative_wall_hours_exact": cons_wall,
        "realistic_wall_hours": round(real_wall, 2),
        "realistic_gpu_hours": round(real_gpu_h_exact, 2),
        "conservative_wall_hours": round(cons_wall, 2),
        "conservative_gpu_hours": round(cons_gpu_h_exact, 2),
        "max_wall_hours_cap": max_wall_hours,
        "fits_wall_cap_realistic": real_wall <= max_wall_hours,
        "fits_wall_cap_conservative": cons_wall <= max_wall_hours,
        "within_96_h200_gpu_hours_realistic": real_gpu_h_exact <= MAX_H200_GPU_HOURS,
        "within_96_h200_gpu_hours_conservative": cons_gpu_h_exact <= MAX_H200_GPU_HOURS,
    }


__all__ = [
    "DEFAULT_METAMATH_AVG_PROMPT_TOKENS",
    "DEFAULT_METAMATH_CANDIDATES_NOTHINK",
    "DEFAULT_METAMATH_CANDIDATES_THINK_H100",
    "DEFAULT_METAMATH_CANDIDATES_THINK_H200",
    "DEFAULT_METAMATH_CHECK_CASES",
    "DEFAULT_MIN_METAMATH_PARENT_COVERAGE",
    "METAMATH_PREPACK_SCHEMA",
    "MetaMathCandidate",
    "build_metamath_candidate_pool",
    "price_five_lane_qwen_budget",
    "price_metamath_scoring",
    "price_metamath_thinking_ab_arm",
    "select_metamath_prepack",
]
