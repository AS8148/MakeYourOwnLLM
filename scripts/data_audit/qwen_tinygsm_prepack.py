"""TinyGSM candidates for the Qwen selection, a fixed-dose selector, and its cost estimate.

`extract_tinygsm_candidate` turns a TinyGSM row that passed the deterministic filters into a
candidate: the question, the static value of its solution (or the value found by running it in
the sandbox), and features for stratification (number of statements, control flow, length).
`qwen_prepack_cli` uses it to write the TinyGSM candidates and their metadata.

`select_tinygsm_prepack` picks a fixed number of rows that Qwen corroborated, keeping the
distribution of program complexity and length of the pool; `price_tinygsm_scoring` estimates the
cost of scoring. The delivered model uses the full corroborated pool instead (412,295 rows,
written by `qwen_sft_allowlists`), not this fixed-dose roster.

Qwen never sees the solution code and never writes training text.
"""

from __future__ import annotations

import ast
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from nanochat.datapipe import doc_key
from scripts.data_audit._tinygsm_static import _unbound_pi_comparison
from scripts.data_audit.qwen_tinygsm_check import (
    CHECK_SCHEMA,
    classify_qwen_vs_code,
    extract_dual_static_return,
)
from scripts.data_audit.reviewed_sft import _TINY_PREFIX, tinygsm_reason
from scripts.data_audit.reviewed_sft_clean import (
    REFERENCE_PRE_RUN_ACTIVE_PARAMS_QWEN4_35B_A3B,
    tinygsm_has_cryptic_single_letter_vars,
    tinygsm_hygiene_defect_reason,
)
from scripts.data_audit.tinygsm_paid_domain import paid_domain_contradiction
from scripts.data_v1_filters import _tiny_entry, problem_family, sft_partition

PREPACK_SCHEMA = "qwen-tinygsm-prepack-selection-v4"
DEFAULT_TARGET_DOSE = 23_000
MAX_H200_GPU_HOURS = 96.0

_CONTROL_FLOW_NODES = (
    ast.If,
    ast.IfExp,
    ast.For,
    ast.While,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
)


@dataclass(frozen=True)
class TinyCandidate:
    """Pre-packing TinyGSM candidate row with static/sandbox return metadata."""

    row_id: str
    doc_key: str
    question: str
    family: str
    stratum: tuple[bool, str, bool, str]  # (is_static_return, stmt_bin, has_cf, len_bucket)
    r_code: Fraction | None
    unbound_convention: bool
    is_known_good: bool = False
    return_source: str = "static"  # 'static' or 'sandbox_exec' or 'unverified_nonstatic'
    has_cryptic_single_letter_vars: bool = False


def _stmt_bin(stmt_count: int) -> str:
    """Bin of a solution by statement count: 1-4, 5-8 or 9 and more."""
    if stmt_count <= 4:
        return "short_1_4"
    if stmt_count <= 8:
        return "med_5_8"
    return "long_9plus"


def _length_bucket(total_chars: int) -> str:
    """Bin of a TinyGSM row by rendered length in characters."""
    if total_chars < 550:
        return "len_short"
    if total_chars < 850:
        return "len_med"
    return "len_long"


def extract_tinygsm_candidate(
    row_id: str,
    doc: dict[str, Any],
    *,
    is_known_good: bool = False,
    exec_return_map: dict[str, Fraction] | None = None,
    allow_live_exec: bool = False,
    drop_unexecuted_nonstatic: bool = False,
    tokenizer: Any = None,
    max_bpe_tokens: int = 1025,
) -> TinyCandidate | None:
    """Extract deterministic profile for an eligible train TinyGSM original, or None if excluded.

    When `exec_return_map` or `allow_live_exec=True` is supplied, non-static rows are
    resolved via `nanochat.execution` (`float(solution())`): crashing rows are excluded
    deterministically (0 FLOPs) and valid finite-return rows receive their exact `r_code`
    so Qwen scores them blind rather than admitting them unscored.
    """
    if sft_partition(doc) != "train":
        return None
    if tinygsm_reason(doc, include_parity=True) is not None:
        return None
    prompt = doc["messages"][0]["content"]
    resp = doc["messages"][1]["content"]
    question = (prompt.removeprefix(_TINY_PREFIX)).strip()
    if not question:
        return None
    if paid_domain_contradiction(question, resp) is not None:
        return None
    if tinygsm_hygiene_defect_reason(question, resp) is not None:
        return None
    if tokenizer is not None and (len(prompt) + len(resp)) >= max_bpe_tokens - 32:
        ids, _ = tokenizer.render_conversation(doc, max_tokens=None)
        if len(ids) > max_bpe_tokens:
            return None

    dk = doc_key(doc)
    r_code = extract_dual_static_return(resp)
    return_source = "static"
    if r_code is None:
        if exec_return_map is not None:
            if dk in exec_return_map:
                r_code = exec_return_map[dk]
                return_source = "sandbox_exec"
            elif allow_live_exec:
                from scripts.data_audit.reviewed_sft_clean import (
                    execute_tinygsm_solution,
                )

                r_code = execute_tinygsm_solution(resp)
                if r_code is None:
                    return None
                return_source = "sandbox_exec"
            else:
                # Row failed sandbox execution (absent from verified ok map); exclude
                # deterministically.
                return None
        elif allow_live_exec:
            from scripts.data_audit.reviewed_sft_clean import execute_tinygsm_solution

            r_code = execute_tinygsm_solution(resp)
            if r_code is None:
                return None
            return_source = "sandbox_exec"
        elif drop_unexecuted_nonstatic:
            return None
        else:
            return_source = "unverified_nonstatic"

    stmt_count = 0
    has_cf = False
    entry = _tiny_entry(resp)
    if entry is not None:
        _, _, fn = entry
        for node in ast.walk(fn):
            if isinstance(node, ast.stmt):
                stmt_count += 1
            if isinstance(node, _CONTROL_FLOW_NODES):
                has_cf = True
    stratum = (
        return_source == "static",
        _stmt_bin(stmt_count),
        has_cf,
        _length_bucket(len(prompt) + len(resp)),
    )
    return TinyCandidate(
        row_id=row_id,
        doc_key=dk,
        question=question,
        family=problem_family(prompt),
        stratum=stratum,
        r_code=r_code,
        unbound_convention=bool(_unbound_pi_comparison(question)),
        is_known_good=is_known_good,
        return_source=return_source,
        has_cryptic_single_letter_vars=tinygsm_has_cryptic_single_letter_vars(resp),
    )


def price_tinygsm_scoring(
    num_scored_candidates: int,
    num_check_cases: int,
    *,
    avg_prompt_tokens: int = 198,
    max_completion_tokens: int = 2048,
    expected_completion_tokens: int = 550,
    conservative_mean_completion_tokens: int = 900,
    enable_thinking: bool = True,
    active_params: int = REFERENCE_PRE_RUN_ACTIVE_PARAMS_QWEN4_35B_A3B,
    active_params_source: str = "pre_run_reference_estimate",
    num_gpus: int = 4,
    realistic_decode_tok_s_per_gpu: float = 1500.0,
    conservative_decode_tok_s_per_gpu: float = 500.0,
    prefill_tok_s_per_gpu: float = 15_000.0,
    conservative_prefill_tok_s_per_gpu: float = 5_000.0,
    fixed_overhead_hours: float = 1.5,
) -> dict[str, Any]:
    """Compute thinking-safe single-pass C_data FLOPs and 4xH200 wall-clock/GPU-hour envelope.

    No phantom second pass: every queued call runs once with generous `max_completion_tokens`
    (2,048 when `enable_thinking=True`) to eliminate truncation traps.
    """
    if num_scored_candidates < 0 or num_check_cases < 0 or num_gpus <= 0:
        raise ValueError("invalid scoring counts or GPU count")
    if enable_thinking and max_completion_tokens < 1024:
        raise ValueError("thinking-enabled TinyGSM scoring requires max_completion_tokens >= 1024")

    total_calls = num_scored_candidates + num_check_cases
    prompt_tokens = total_calls * avg_prompt_tokens
    expected_gen_tokens = total_calls * expected_completion_tokens
    conservative_gen_tokens = total_calls * conservative_mean_completion_tokens
    cap_gen_tokens = total_calls * max_completion_tokens

    expected_total_tokens = prompt_tokens + expected_gen_tokens
    conservative_total_tokens = prompt_tokens + conservative_gen_tokens
    cap_total_tokens = prompt_tokens + cap_gen_tokens

    c_data_expected_flops = 2 * active_params * expected_total_tokens
    c_data_conservative_flops = 2 * active_params * conservative_total_tokens
    c_data_cap_upper_flops = 2 * active_params * cap_total_tokens

    realistic_prefill_hours = prompt_tokens / (num_gpus * prefill_tok_s_per_gpu * 3600.0)
    conservative_prefill_hours = prompt_tokens / (
        num_gpus * conservative_prefill_tok_s_per_gpu * 3600.0
    )
    realistic_decode_hours = expected_gen_tokens / (
        num_gpus * realistic_decode_tok_s_per_gpu * 3600.0
    )
    conservative_decode_hours = conservative_gen_tokens / (
        num_gpus * conservative_decode_tok_s_per_gpu * 3600.0
    )

    realistic_wall_hours = fixed_overhead_hours + realistic_prefill_hours + realistic_decode_hours
    conservative_wall_hours = (
        fixed_overhead_hours + conservative_prefill_hours + conservative_decode_hours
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
        "expected_completion_tokens": expected_gen_tokens,
        "conservative_completion_tokens": conservative_gen_tokens,
        "max_completion_tokens": cap_gen_tokens,
        "active_params": active_params,
        "active_params_source": active_params_source,
        "c_data_expected_flops": c_data_expected_flops,
        "c_data_conservative_flops": c_data_conservative_flops,
        "c_data_upper_flops": c_data_cap_upper_flops,
        "realistic_wall_hours_exact": realistic_wall_hours,
        "conservative_wall_hours_exact": conservative_wall_hours,
        "realistic_wall_hours": round(realistic_wall_hours, 2),
        "realistic_h200_gpu_hours": round(realistic_wall_hours * num_gpus, 2),
        "conservative_wall_hours": round(conservative_wall_hours, 2),
        "conservative_h200_gpu_hours": round(conservative_wall_hours * num_gpus, 2),
        "within_96_h200_gpu_hours_realistic": realistic_wall_hours * num_gpus <= MAX_H200_GPU_HOURS,
        "within_96_h200_gpu_hours_conservative": conservative_wall_hours * num_gpus
        <= MAX_H200_GPU_HOURS,
    }


def _total_variation_distance(dist_a: Counter, dist_b: Counter) -> float:
    """Total variation distance between two categorical distributions."""
    total_a = sum(dist_a.values())
    total_b = sum(dist_b.values())
    if total_a == 0 or total_b == 0:
        return 1.0
    keys = set(dist_a) | set(dist_b)
    return 0.5 * sum(abs(dist_a[k] / total_a - dist_b[k] / total_b) for k in keys)


def _allocate_stratum_quotas(baseline_counts: Counter, target_dose: int) -> dict[Any, int]:
    """Largest-remainder proportional quota allocation summing exactly to target_dose."""
    total = sum(baseline_counts.values())
    if total <= 0 or target_dose <= 0:
        raise ValueError("baseline_counts and target_dose must be positive")
    exact = {k: (v * target_dose) / total for k, v in baseline_counts.items()}
    quotas = {k: math.floor(val) for k, val in exact.items()}
    rem = target_dose - sum(quotas.values())
    order = sorted(exact.keys(), key=lambda k: (-(exact[k] - quotas[k]), str(k)))
    for k in order[:rem]:
        quotas[k] += 1
    return quotas


def select_tinygsm_prepack(
    candidates: list[TinyCandidate],
    qwen_replies: dict[str, dict[str, Any]],
    *,
    target_dose: int = DEFAULT_TARGET_DOSE,
    val_buffer_count: int = 0,
    check_report: dict[str, Any],
    seed: int = 42,
    max_stratum_tvd: float = 0.05,
    min_family_retention: float = 0.97,
) -> dict[str, Any]:
    """Select an exact fixed-dose TinyGSM roster BEFORE packing with complexity guards.

    Hard gates:
      - check_report['passed'] MUST be True.
      - Contradicted rows (r_qwen != r_code outside 2*TOLERANCE) are NEVER admitted.
      - Distinct doc_keys enforced across the selected dose.
    """
    if not isinstance(check_report, dict) or check_report.get("schema") != CHECK_SCHEMA:
        raise ValueError("missing or invalid TinyGSM check report schema")
    if not check_report.get("passed"):
        raise ValueError(
            f"cannot select TinyGSM prepack: check suite failed ({check_report.get('failures')})"
        )
    if target_dose <= 0:
        raise ValueError("target_dose must be positive")

    # Deduplicate by stock doc_key deterministically
    unique_cands: list[TinyCandidate] = []
    seen_keys: set[str] = set()
    for c in candidates:
        if c.doc_key in seen_keys:
            continue
        seen_keys.add(c.doc_key)
        unique_cands.append(c)

    if len(unique_cands) < target_dose:
        raise ValueError(
            f"candidate pool ({len(unique_cands)}) smaller than target_dose ({target_dose})"
        )

    rng = random.Random(seed)
    shuffled = list(unique_cands)
    rng.shuffle(shuffled)

    # Fixed-dose uniform baseline (first target_dose from shuffled eligible pool)
    baseline = shuffled[:target_dose]
    baseline_strata = Counter(c.stratum for c in baseline)
    baseline_families = {c.family for c in baseline}
    baseline_ids = {c.row_id for c in baseline}

    # Classify every candidate
    verdicts: dict[str, str] = {}
    verdict_counts: Counter = Counter()
    by_stratum_corroborated: dict[Any, list[TinyCandidate]] = defaultdict(list)
    by_stratum_unresolved: dict[Any, list[TinyCandidate]] = defaultdict(list)
    by_stratum_protected_unscored: dict[Any, list[TinyCandidate]] = defaultdict(list)

    known_good_total = 0
    known_good_false_rejected = 0

    for c in shuffled:
        if c.r_code is None:
            verdicts[c.row_id] = "protected_nonstatic"
            verdict_counts["protected_nonstatic"] += 1
            by_stratum_protected_unscored[c.stratum].append(c)
            continue
        if c.unbound_convention:
            verdicts[c.row_id] = "screened_unbound_convention"
            verdict_counts["screened_unbound_convention"] += 1
            by_stratum_unresolved[c.stratum].append(c)
            continue
        v = classify_qwen_vs_code(qwen_replies.get(c.row_id), c.r_code, question=c.question)
        verdicts[c.row_id] = v
        verdict_counts[v] += 1
        if c.is_known_good:
            known_good_total += 1
            if v == "contradicted":
                known_good_false_rejected += 1
        if v == "corroborated":
            by_stratum_corroborated[c.stratum].append(c)
        elif v in ("abstain", "unit_scale_mismatch", "borderline"):
            by_stratum_unresolved[c.stratum].append(c)
        # 'contradicted' is strictly excluded and never enters any selectable bucket.

    # Stratum-preserving quota fill with lexical-family-first priority
    quotas = _allocate_stratum_quotas(baseline_strata, target_dose)
    selected: list[TinyCandidate] = []
    selected_ids: set[str] = set()
    used_families: set[str] = set()
    backfill_unresolved = 0

    def _pick_from(pool: list[TinyCandidate], need: int) -> list[TinyCandidate]:
        """Pick up to `need` unselected candidates of a pool, best ranked first."""
        if need <= 0 or not pool:
            return []
        # Safe length-neutral tie-break within each (stratum, verdict) group:
        # demote cryptic single-letter-only variable solutions (~1.17%), NEVER prioritizing
        # inline comments (which inflate length +32.5% and skew 192u packing / Math-Code balance).
        ordered = sorted(
            (c for c in pool if c.row_id not in selected_ids),
            key=lambda c: (1 if c.has_cryptic_single_letter_vars else 0),
        )
        fresh_fam = [c for c in ordered if c.family not in used_families]
        repeat_fam = [c for c in ordered if c.family in used_families]
        chosen = fresh_fam[:need]
        if len(chosen) < need:
            chosen.extend(repeat_fam[: need - len(chosen)])
        for c in chosen:
            selected_ids.add(c.row_id)
            used_families.add(c.family)
        return chosen

    # Pass 1: fill each stratum up to its exact baseline quota.
    # Sandbox-verified non-static rows have r_code != None and live in
    # by_stratum_corroborated / by_stratum_unresolved (scored blind by Qwen).
    # Only unexecuted non-static rows fall into by_stratum_protected_unscored.
    for stratum in sorted(quotas.keys(), key=str):
        need = quotas[stratum]
        if by_stratum_corroborated[stratum] or by_stratum_unresolved[stratum]:
            picks = _pick_from(by_stratum_corroborated[stratum], need)
            selected.extend(picks)
            rem = need - len(picks)
            if rem > 0:
                extra = _pick_from(by_stratum_unresolved[stratum], rem)
                backfill_unresolved += len(extra)
                selected.extend(extra)
                rem = need - len(picks) - len(extra)
            if rem > 0 and by_stratum_protected_unscored[stratum]:
                selected.extend(_pick_from(by_stratum_protected_unscored[stratum], rem))
        elif by_stratum_protected_unscored[stratum]:
            selected.extend(_pick_from(by_stratum_protected_unscored[stratum], need))

    # Pass 2: if any stratum still fell short, fill remaining slots from corroborated pool first
    if len(selected) < target_dose:
        rem = target_dose - len(selected)
        all_corr = [
            c for s in sorted(by_stratum_corroborated, key=str) for c in by_stratum_corroborated[s]
        ]
        picks = _pick_from(all_corr, rem)
        selected.extend(picks)
    if len(selected) < target_dose:
        rem = target_dose - len(selected)
        all_unres = [
            c for s in sorted(by_stratum_unresolved, key=str) for c in by_stratum_unresolved[s]
        ]
        extra = _pick_from(all_unres, rem)
        backfill_unresolved += len(extra)
        selected.extend(extra)

    if len(selected) != target_dose:
        raise ValueError(
            f"insufficient non-contradicted TinyGSM originals to fill target_dose={target_dose}: "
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

    sel_verdict_counts = Counter(verdicts[c.row_id] for c in selected)
    base_verdict_counts = Counter(verdicts[c.row_id] for c in baseline)
    entered = [c.row_id for c in selected if c.row_id not in baseline_ids]
    left = [c.row_id for c in baseline if c.row_id not in selected_ids]

    # Select strictly disjoint Qwen-corroborated runner-up val buffer rows for datapipe.py:362
    val_buf_ids: list[str] = []
    if val_buffer_count < 0:
        raise ValueError(f"val_buffer_count must be non-negative; got {val_buffer_count}")
    if val_buffer_count > 0:
        buf_seen = set(selected_ids)
        for s in sorted(by_stratum_corroborated, key=str):
            for c in by_stratum_corroborated[s]:
                if c.row_id not in buf_seen:
                    buf_seen.add(c.row_id)
                    val_buf_ids.append(c.row_id)
                    if len(val_buf_ids) >= val_buffer_count:
                        break
            if len(val_buf_ids) >= val_buffer_count:
                break
        if len(val_buf_ids) < val_buffer_count:
            raise ValueError(
                f"insufficient disjoint corroborated TinyGSM val buffer rows: need "
                f"{val_buffer_count}, got {len(val_buf_ids)}"
            )

    return {
        "schema": PREPACK_SCHEMA,
        "target_dose": target_dose,
        "candidate_pool_size": len(unique_cands),
        "guards_passed": len(guard_failures) == 0,
        "guard_failures": guard_failures,
        "stratum_tvd": round(stratum_tvd, 5),
        "baseline_distinct_families": len(baseline_families),
        "selected_distinct_families": len(used_families),
        "family_retention": round(family_retention, 5),
        "selected_sandbox_exec_count": sum(
            1 for c in selected if c.return_source == "sandbox_exec"
        ),
        "selected_unverified_nonstatic_count": sum(
            1 for c in selected if c.return_source == "unverified_nonstatic"
        ),
        "baseline_cryptic_single_letter_count": sum(
            1 for c in baseline if c.has_cryptic_single_letter_vars
        ),
        "selected_cryptic_single_letter_count": sum(
            1 for c in selected if c.has_cryptic_single_letter_vars
        ),
        "turnover": {
            "entered_count": len(entered),
            "left_count": len(left),
            "retained_count": target_dose - len(entered),
            "turnover_fraction": round(len(entered) / target_dose, 4),
        },
        "baseline_verdict_breakdown": dict(base_verdict_counts),
        "selected_verdict_breakdown": dict(sel_verdict_counts),
        "pool_verdict_breakdown": dict(verdict_counts),
        "backfill_unresolved_count": backfill_unresolved,
        "known_good_false_reject": {
            "rejected": known_good_false_rejected,
            "total": known_good_total,
            "rate": round(known_good_false_rejected / known_good_total, 4)
            if known_good_total
            else 0.0,
        },
        "selected_row_ids": [c.row_id for c in selected],
        "val_buffer_row_ids": val_buf_ids,
        "baseline_row_ids": [c.row_id for c in baseline],
    }
