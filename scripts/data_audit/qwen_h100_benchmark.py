"""Automated 4xH200/H100 Qwen4-35B-A3B micro-benchmark, parity sweep, and SFT A/B decision gate.

Runs the frozen check suites (`finemath_check`, `finemath_complement_check`, `tinygsm_check`,
`python_synth_check`, `metamath_check`) across configurable Hopper serving & client sweep points
(`concurrency`, `kv_cache_dtype`, `mtp_tokens`, `structured_json`, and the SFT
`enable_thinking=False` vs `True` A/B decision gate), verifies 100% check-suite verdict parity
against baseline, compares measured prefill/decode tok/s against Hopper targets, projects
3-lane / 4-lane / 5-lane wall-clock time and `C_data` FLOPs, and writes a structured JSON report
(`schema: qwen-h100-benchmark-v1`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

if __package__:
    from . import qwen_fast_runner as fast_runner
    from .qwen_finemath_check import (
        evaluate_finemath_check,
        load_finemath_replies_from_receipt,
        parse_finemath_verdict,
    )
    from .qwen_finemath_complement_check import evaluate_finemath_complement_check
    from .qwen_finemath_prepack import (
        DEFAULT_LANE4_PILOT_DOCS,
        DEFAULT_LANE4_UNIFORM_DRAW_DOCS,
        MAX_LANE4_WALL_HOURS,
        TARGET_COMPLEMENT_MATH_TOKENS,
        price_finemath_scoring,
        price_four_lane_qwen_budget,
        price_sft_thinking_ab_preflight,
        price_three_lane_qwen_budget,
    )
    from .qwen_metamath_check import (
        evaluate_metamath_check,
        load_metamath_replies_from_receipt,
        parse_metamath_verdict,
    )
    from .qwen_metamath_prepack import (
        DEFAULT_METAMATH_AVG_PROMPT_TOKENS,
        DEFAULT_METAMATH_CANDIDATES_NOTHINK,
        DEFAULT_METAMATH_CANDIDATES_THINK_H100,
        DEFAULT_METAMATH_CANDIDATES_THINK_H200,
        DEFAULT_METAMATH_CHECK_CASES,
        price_five_lane_qwen_budget,
        price_metamath_scoring,
        price_metamath_thinking_ab_arm,
    )
    from .qwen_python_synth_check import (
        evaluate_python_synth_check,
        load_python_synth_replies_from_receipt,
        parse_python_synth_verdict,
    )
    from .qwen_python_synth_prepack import price_python_synth_scoring
    from .qwen_tinygsm_check import (
        _number,
        classify_qwen_vs_code,
        evaluate_tinygsm_check,
        load_tinygsm_replies_from_receipt,
    )
    from .qwen_tinygsm_prepack import price_tinygsm_scoring
    from .reviewed_sft_clean import (
        REFERENCE_PRE_RUN_ACTIVE_PARAMS_QWEN4_35B_A3B,
        load_active_params_from_snapshot_config,
    )
else:
    import qwen_fast_runner as fast_runner
    from qwen_finemath_check import (
        evaluate_finemath_check,
        load_finemath_replies_from_receipt,
        parse_finemath_verdict,
    )
    from qwen_finemath_complement_check import evaluate_finemath_complement_check
    from qwen_finemath_prepack import (
        DEFAULT_LANE4_PILOT_DOCS,
        DEFAULT_LANE4_UNIFORM_DRAW_DOCS,
        MAX_LANE4_WALL_HOURS,
        TARGET_COMPLEMENT_MATH_TOKENS,
        price_finemath_scoring,
        price_four_lane_qwen_budget,
        price_sft_thinking_ab_preflight,
        price_three_lane_qwen_budget,
    )
    from qwen_metamath_check import (
        evaluate_metamath_check,
        load_metamath_replies_from_receipt,
        parse_metamath_verdict,
    )
    from qwen_metamath_prepack import (
        DEFAULT_METAMATH_AVG_PROMPT_TOKENS,
        DEFAULT_METAMATH_CANDIDATES_NOTHINK,
        DEFAULT_METAMATH_CANDIDATES_THINK_H100,
        DEFAULT_METAMATH_CANDIDATES_THINK_H200,
        DEFAULT_METAMATH_CHECK_CASES,
        price_five_lane_qwen_budget,
        price_metamath_scoring,
        price_metamath_thinking_ab_arm,
    )
    from qwen_python_synth_check import (
        evaluate_python_synth_check,
        load_python_synth_replies_from_receipt,
        parse_python_synth_verdict,
    )
    from qwen_python_synth_prepack import price_python_synth_scoring
    from qwen_tinygsm_check import (
        _number,
        classify_qwen_vs_code,
        evaluate_tinygsm_check,
        load_tinygsm_replies_from_receipt,
    )
    from qwen_tinygsm_prepack import price_tinygsm_scoring
    from reviewed_sft_clean import (
        REFERENCE_PRE_RUN_ACTIVE_PARAMS_QWEN4_35B_A3B,
        load_active_params_from_snapshot_config,
    )


BENCHMARK_SCHEMA = "qwen-h100-benchmark-v1"

# 3-lane production + check counts (total deduplicated calls = 469,225)
V7_TINYGSM_SCORED_CANDIDATES = 60_000
V7_TINYGSM_CHECK_CASES = 625
V7_PYTHON_SYNTH_SCORED_CANDIDATES = 37_500
V7_PYTHON_SYNTH_CHECK_CASES = 391
V7_FINEMATH_SCORED_DOCS = 369_519
V8_FINEMATH_SCORED_DOCS = 368_000
V7_FINEMATH_CHECK_CASES = 174
V7_TOTAL_CALLS = 469_225

# Lane 4 COMPLEMENT defaults (uniform stratified draw + 1,000-doc live pilot + 194 check)
V8_FINEMATH_COMPLEMENT_DRAW_DOCS = DEFAULT_LANE4_UNIFORM_DRAW_DOCS  # 1,600,000
V8_FINEMATH_COMPLEMENT_PILOT_DOCS = DEFAULT_LANE4_PILOT_DOCS  # 1,000
V8_FINEMATH_COMPLEMENT_CHECK_CASES = 194
V8_FINEMATH_COMPLEMENT_AVG_PROMPT_TOKENS = 1_217  # measured 64-shard 3,500-char HMT mean 1,212.1 + 5 margin
V8_TOTAL_4LANE_CALLS = (
    V7_TOTAL_CALLS
    + V8_FINEMATH_COMPLEMENT_DRAW_DOCS
    + V8_FINEMATH_COMPLEMENT_PILOT_DOCS
    + V8_FINEMATH_COMPLEMENT_CHECK_CASES
)

# Lane 5 MetaMathQA defaults (40K @ False or H200 True; auto-capped 20K @ True on 4xH100 SXM5)
V8P1_METAMATH_CANDIDATES_NOTHINK = DEFAULT_METAMATH_CANDIDATES_NOTHINK  # 40,000
V8P1_METAMATH_CANDIDATES_THINK_H100 = DEFAULT_METAMATH_CANDIDATES_THINK_H100  # 20,000
V8P1_METAMATH_CANDIDATES_THINK_H200 = DEFAULT_METAMATH_CANDIDATES_THINK_H200  # 40,000
V8P1_METAMATH_CHECK_CASES = DEFAULT_METAMATH_CHECK_CASES  # 200
V8P1_METAMATH_AVG_PROMPT_TOKENS = DEFAULT_METAMATH_AVG_PROMPT_TOKENS  # 605 (measured 599.9 + 5 margin)

HOPPER_TARGETS: dict[str, dict[str, Any]] = {
    "h200_sxm": {
        "label": "4x H200 SXM (141GB HBM3e, 4.8 TB/s/GPU; 96 H200h official allowance)",
        "target_prefill_tok_s_per_gpu": 24_000.0,
        "target_decode_tok_s_per_gpu": 3_000.0,
        "min_acceptable_prefill_tok_s_per_gpu": 14_000.0,
        "min_acceptable_decode_tok_s_per_gpu": 1_800.0,
        "official_gpu_hours_allowance": 96.0,
    },
    "h100_sxm5": {
        "label": "4x H100 SXM5 (80GB HBM3, 3.35 TB/s/GPU)",
        "target_prefill_tok_s_per_gpu": 22_000.0,
        "target_decode_tok_s_per_gpu": 2_200.0,
        "min_acceptable_prefill_tok_s_per_gpu": 12_000.0,
        "min_acceptable_decode_tok_s_per_gpu": 1_200.0,
    },
    "h100_pcie": {
        "label": "4x H100 PCIe (80GB HBM2e, 2.0 TB/s/GPU)",
        "target_prefill_tok_s_per_gpu": 14_000.0,
        "target_decode_tok_s_per_gpu": 1_350.0,
        "min_acceptable_prefill_tok_s_per_gpu": 8_000.0,
        "min_acceptable_decode_tok_s_per_gpu": 800.0,
    },
    "v7_conservative_floor": {
        "label": "v7 Conservative 96-GPUh Budget Floor",
        "target_prefill_tok_s_per_gpu": 5_000.0,
        "target_decode_tok_s_per_gpu": 500.0,
        "min_acceptable_prefill_tok_s_per_gpu": 5_000.0,
        "min_acceptable_decode_tok_s_per_gpu": 500.0,
    },
    "v7_realistic_ref": {
        "label": "v7 Realistic Reference",
        "target_prefill_tok_s_per_gpu": 15_000.0,
        "target_decode_tok_s_per_gpu": 1_500.0,
        "min_acceptable_prefill_tok_s_per_gpu": 15_000.0,
        "min_acceptable_decode_tok_s_per_gpu": 1_500.0,
    },
}


@dataclass(frozen=True)
class SweepPoint:
    name: str
    endpoints: tuple[str, ...]
    concurrency: int
    kv_cache_dtype: str = "auto"
    mtp_tokens: int = 3
    structured_json: bool = False
    local_tokenizer: bool = False
    thinking_budget: int | None = None


PT_HEADLINE_CHANNELS = frozenset({
    "planted_overall",
    "natural_negative_tpr",
    "clean_positive_fpr",
    "real_finemath_positive_fpr",
    "real_complement_positive_fpr",
    "conceptual_proof_positive_fpr",
    "finish_reason_stop_rate",
    "unusable_or_abstain_rate",
    "length_fpr_gap",
})


def _validate_optional_thinking_budget(val: int | None, name: str) -> int | None:
    if val is None:
        return None
    if type(val) is not int or val < 16:
        raise ValueError(f"{name} must be None or integer >= 16 (got {val!r})")
    return val


def _sft_capped_completion_params(
    uncap_exp: int,
    uncap_cons: int,
    sft_thinking_budget: int | None,
) -> tuple[int, int]:
    if sft_thinking_budget is None:
        return uncap_exp, uncap_cons
    return (
        min(uncap_exp, round(0.75 * sft_thinking_budget) + 30),
        min(uncap_cons, sft_thinking_budget + 35),
    )


def _pt_capped_completion_params(pt_thinking_budget: int | None) -> tuple[bool, int, int, int]:
    if pt_thinking_budget is None:
        return False, 96, 45, 60
    return (
        True,
        max(256, pt_thinking_budget + 128),
        pt_thinking_budget + 30,
        pt_thinking_budget + 35,
    )


# ---------------------------------------------------------------------------
# 1. Verdict Extraction & 100% Parity Verification
# ---------------------------------------------------------------------------

def _canonical_verdict(
    lane: str,
    case_id: str,
    reply: dict[str, Any] | None,
    *,
    tinygsm_cases: dict[str, dict[str, Any]] | None = None,
) -> Any:
    if reply is None:
        return ("missing",)
    if not isinstance(reply, dict):
        return ("invalid_type", type(reply).__name__)
    if reply.get("status") == "unusable":
        return ("unusable", str(reply.get("reason") or "unusable"))
    if lane in ("finemath_audit", "finemath_complement"):
        dec, _ = parse_finemath_verdict(reply)
        return dec
    if lane == "metamath":
        dec, _ = parse_metamath_verdict(reply)
        return dec
    if lane == "python_synth":
        dec, _ = parse_python_synth_verdict(reply)
        return dec
    if lane == "tinygsm":
        if tinygsm_cases is not None and case_id in tinygsm_cases:
            case = tinygsm_cases[case_id]
            r_code = _number(case["code_return"])
            if r_code is None:
                raise ValueError(f"invalid code_return in TinyGSM benchmark case {case_id}")
            return classify_qwen_vs_code(reply, r_code, question=case.get("question"))
        return (reply.get("status"), reply.get("answer"), reply.get("unit"))
    raise ValueError(f"unsupported benchmark lane: {lane!r}")


def compare_verdict_parity(
    lane: str,
    baseline_replies: dict[str, dict[str, Any]],
    candidate_replies: dict[str, dict[str, Any]],
    *,
    benchmark: dict[str, Any] | None = None,
    min_verdict_agreement: float = 1.0,
) -> dict[str, Any]:
    """Compare candidate vs baseline replies case-by-case and enforce parity (default 100%)."""
    tinygsm_cases: dict[str, dict[str, Any]] | None = None
    if benchmark is not None and isinstance(benchmark.get("cases"), list):
        case_ids = [c["case_id"] for c in benchmark["cases"]]
        if lane == "tinygsm":
            tinygsm_cases = {c["case_id"]: c for c in benchmark["cases"]}
    else:
        case_ids = sorted(set(baseline_replies) | set(candidate_replies))

    if not case_ids:
        raise ValueError("cannot compare verdict parity on an empty case set")

    verdict_matches = 0
    exact_matches = 0
    diffs: list[dict[str, Any]] = []
    for cid in case_ids:
        b_rep = baseline_replies.get(cid)
        c_rep = candidate_replies.get(cid)
        if b_rep == c_rep:
            exact_matches += 1
        b_v = _canonical_verdict(lane, cid, b_rep, tinygsm_cases=tinygsm_cases)
        c_v = _canonical_verdict(lane, cid, c_rep, tinygsm_cases=tinygsm_cases)
        if b_v == c_v:
            verdict_matches += 1
        else:
            diffs.append({"case_id": cid, "baseline_verdict": b_v, "candidate_verdict": c_v})

    total = len(case_ids)
    verdict_agreement = verdict_matches / total
    exact_agreement = exact_matches / total
    return {
        "lane": lane,
        "total_cases": total,
        "verdict_matches": verdict_matches,
        "verdict_agreement_rate": round(verdict_agreement, 6),
        "exact_reply_matches": exact_matches,
        "exact_reply_match_rate": round(exact_agreement, 6),
        "diff_count": len(diffs),
        "diff_samples": diffs[:50],
        "min_verdict_agreement": min_verdict_agreement,
        "parity_passed": verdict_agreement >= min_verdict_agreement - 1e-12,
    }


# ---------------------------------------------------------------------------
# 2. Mandatory SFT `enable_thinking=False` vs `True` A/B Decision Gate
# ---------------------------------------------------------------------------

def _extract_directional_channels(metrics: dict[str, Any], prefix: str = "") -> dict[str, tuple[str, float]]:
    """Extract every directional rate/gap channel from a check-suite report's `metrics` dict.

    Returns `{channel_name: (direction, value)}` where direction is:
      - `"higher"`: TPR / separation / fidelity (`cp95_lower` blocks)
      - `"lower"`: FPR / forced-answer / bias gap (`cp95_upper` blocks & scalar `*_gap` floats)
    """
    channels: dict[str, tuple[str, float]] = {}
    for key, val in sorted(metrics.items()):
        full = f"{prefix}.{key}" if prefix else key
        if isinstance(val, dict):
            if "rate" in val and "cp95_lower" in val:
                channels[full] = ("higher", float(val["rate"]))
            elif "rate" in val and "cp95_upper" in val:
                channels[full] = ("lower", float(val["rate"]))
            else:
                channels.update(_extract_directional_channels(val, prefix=full))
        elif isinstance(val, (int, float)) and not isinstance(val, bool) and key.endswith("_gap"):
            channels[full] = ("lower", float(val))
    return channels


def evaluate_sft_thinking_ab_gate(
    lane: str,
    false_report: dict[str, Any],
    true_report: dict[str, Any],
    *,
    max_delta_pp: float = 2.0,
) -> dict[str, Any]:
    """Apply the SFT `enable_thinking=False` vs `True` A/B decision rule.

    Decision rule:
      Adopt `enable_thinking=False` for a lane iff:
        1. `false_report["passed"] == True` (passes every point & CP95 bound), AND
        2. Every directional TPR/FPR/gap channel in `false_report` stays within
           `<= max_delta_pp` (default 2.0 percentage points = 0.02) of `true_report`
           in the adverse direction (`false >= true - 0.02` for higher-is-better;
           `false <= true + 0.02` for lower-is-better).
      Otherwise:
        - If `true_report["passed"] == True`: run that lane in budgeted `enable_thinking=True`.
        - If neither arm passes: fall back to the deterministic clean pool (`data_flops: 0`).
    """
    if lane not in ("tinygsm", "python_synth", "metamath"):
        raise ValueError(f"SFT thinking A/B gate applies to 'tinygsm', 'python_synth', or 'metamath', got {lane!r}")
    if max_delta_pp < 0:
        raise ValueError("max_delta_pp must be non-negative")

    f_sha = false_report.get("benchmark_sha256")
    t_sha = true_report.get("benchmark_sha256")
    if f_sha is not None and t_sha is not None and f_sha != t_sha:
        raise ValueError(
            f"SFT A/B reports were evaluated on different benchmarks ({f_sha!r} vs {t_sha!r})"
        )

    max_delta = max_delta_pp / 100.0
    false_passed = bool(false_report.get("passed"))
    true_passed = bool(true_report.get("passed"))

    false_channels = _extract_directional_channels(false_report.get("metrics") or {})
    true_channels = _extract_directional_channels(true_report.get("metrics") or {})
    if not false_channels or not true_channels:
        raise ValueError("SFT A/B reports must contain non-empty directional metrics channels")

    comparisons: dict[str, dict[str, Any]] = {}
    violations: list[str] = []

    if not false_passed:
        violations.append(
            f"enable_thinking=False failed check suite gates: {false_report.get('failures')}"
        )

    for chan in sorted(set(true_channels) | set(false_channels)):
        if chan not in false_channels:
            violations.append(f"missing channel {chan} in enable_thinking=False report")
            continue
        if chan not in true_channels:
            violations.append(f"missing channel {chan} in enable_thinking=True report")
            continue
        direction, true_val = true_channels[chan]
        false_dir, false_val = false_channels[chan]
        if direction != false_dir:
            violations.append(f"channel {chan} direction mismatch ({direction} vs {false_dir})")
            continue
        if direction == "higher":
            adverse_drop = true_val - false_val
        else:
            adverse_drop = false_val - true_val
        within_bound = adverse_drop <= max_delta + 1e-9
        comparisons[chan] = {
            "direction": direction,
            "enable_thinking_true": round(true_val, 4),
            "enable_thinking_false": round(false_val, 4),
            "adverse_delta_pp": round(adverse_drop * 100.0, 2),
            "within_bound": within_bound,
        }
        if not within_bound:
            violations.append(
                f"{chan}: enable_thinking=False regressed by {adverse_drop * 100.0:.2f} pp > {max_delta_pp:.2f} pp "
                f"(false={false_val:.4f}, true={true_val:.4f})"
            )

    if false_passed and not violations:
        decision = "adopt_enable_thinking_false"
        recommended: bool | None = False
    elif true_passed:
        decision = "use_budgeted_enable_thinking_true"
        recommended = True
    else:
        decision = "fallback_deterministic"
        recommended = None

    return {
        "lane": lane,
        "decision": decision,
        "recommended_enable_thinking": recommended,
        "max_delta_pp": max_delta_pp,
        "false_arm_passed": false_passed,
        "true_arm_passed": true_passed,
        "channel_comparisons": comparisons,
        "violations": violations,
    }


def evaluate_pt_thinking_ab_gate(
    lane: str,
    false_report: dict[str, Any],
    capped_report: dict[str, Any],
    *,
    thinking_budget: int,
    measured_prefill_tok_s_total: float,
    measured_decode_tok_s_total: float,
    sft_thinking_mode: str = "T_T_F_F",
    sft_thinking_budget: int | None = None,
    lane3_thinking_budget: int | None = None,
    lane5_enable_thinking: bool = False,
    lane5_candidates: int | None = None,
    max_wall_hours: float = MAX_LANE4_WALL_HOURS,
    min_gain_pp: float = 2.0,
    max_regression_pp: float = 2.0,
    max_per_class_regression_pp: float = 7.0,
    prefer_capped_thinking: bool = False,
    num_gpus: int = 4,
    active_params: int = REFERENCE_PRE_RUN_ACTIVE_PARAMS_QWEN4_35B_A3B,
    active_params_source: str = "pre_run_reference_estimate",
    shared_setup_overhead_hours: float = 0.5,
) -> dict[str, Any]:
    """Sequential PT A/B gate comparing enable_thinking=False vs capped thinking budget K."""
    if lane not in ("finemath_audit", "finemath_complement"):
        raise ValueError(f"PT thinking A/B gate applies to 'finemath_audit' or 'finemath_complement', got {lane!r}")
    if type(thinking_budget) is not int or thinking_budget < 16:
        raise ValueError(f"thinking_budget must be an integer >= 16 (got {thinking_budget!r})")
    _validate_optional_thinking_budget(sft_thinking_budget, "sft_thinking_budget")
    _validate_optional_thinking_budget(lane3_thinking_budget, "lane3_thinking_budget")
    if sft_thinking_mode not in ("T_T_F_F", "T_F_F_F", "F_T_F_F", "F_F_F_F"):
        raise ValueError(f"unsupported sft_thinking_mode: {sft_thinking_mode!r}")
    if min_gain_pp < 0 or max_regression_pp < 0 or max_per_class_regression_pp < 0:
        raise ValueError("min_gain_pp, max_regression_pp, and max_per_class_regression_pp must be non-negative")

    f_sha = false_report.get("benchmark_sha256")
    c_sha = capped_report.get("benchmark_sha256")
    if f_sha is not None and c_sha is not None and f_sha != c_sha:
        raise ValueError(
            f"PT A/B reports were evaluated on different benchmarks ({f_sha!r} vs {c_sha!r})"
        )

    false_passed = bool(false_report.get("passed"))
    capped_passed = bool(capped_report.get("passed"))
    false_channels = _extract_directional_channels(false_report.get("metrics") or {})
    capped_channels = _extract_directional_channels(capped_report.get("metrics") or {})
    if not false_channels or not capped_channels:
        raise ValueError("PT A/B reports must contain non-empty directional metrics channels")

    headline_comparisons: dict[str, dict[str, Any]] = {}
    per_class_comparisons: dict[str, dict[str, Any]] = {}
    headline_gains_raw: list[float] = []
    headline_regs_raw: list[float] = []
    per_class_regs_raw: list[float] = []
    missing_or_mismatch: list[str] = []

    for chan in sorted(set(false_channels) | set(capped_channels)):
        if chan not in false_channels:
            missing_or_mismatch.append(f"missing channel {chan} in enable_thinking=False report")
            continue
        if chan not in capped_channels:
            missing_or_mismatch.append(f"missing channel {chan} in capped-thinking report")
            continue
        f_dir, f_val = false_channels[chan]
        c_dir, c_val = capped_channels[chan]
        if f_dir != c_dir:
            missing_or_mismatch.append(f"channel {chan} direction mismatch ({f_dir} vs {c_dir})")
            continue
        gain_pp = ((c_val - f_val) if f_dir == "higher" else (f_val - c_val)) * 100.0
        regression_pp = max(0.0, -gain_pp)
        entry = {
            "direction": f_dir,
            "enable_thinking_false": round(f_val, 4),
            "capped_thinking": round(c_val, 4),
            "gain_pp": round(gain_pp, 2),
            "regression_pp": round(regression_pp, 2),
        }
        if chan.startswith("planted_per_class."):
            per_class_comparisons[chan] = entry
            per_class_regs_raw.append(regression_pp)
        elif chan in PT_HEADLINE_CHANNELS or "." not in chan:
            headline_comparisons[chan] = entry
            headline_gains_raw.append(gain_pp)
            headline_regs_raw.append(regression_pp)
        else:
            per_class_comparisons[chan] = entry
            per_class_regs_raw.append(regression_pp)

    max_headline_gain_pp = max(headline_gains_raw, default=0.0)
    max_headline_regression_pp = max(headline_regs_raw, default=0.0)
    max_per_class_regression_pp_obs = max(per_class_regs_raw, default=0.0)

    l5_cands_nothink = V8P1_METAMATH_CANDIDATES_NOTHINK if lane5_candidates is None else int(lane5_candidates)
    l5_cands_think = V8P1_METAMATH_CANDIDATES_THINK_H100 if lane5_candidates is None else int(lane5_candidates)
    mode5_key = f"{sft_thinking_mode}_{'T' if lane5_enable_thinking else 'F'}"

    proj_l3_budget = thinking_budget if lane == "finemath_audit" else lane3_thinking_budget
    proj_l4_budget = thinking_budget if lane == "finemath_complement" else None
    proj_capped = project_production_run(
        measured_prefill_tok_s_total=measured_prefill_tok_s_total,
        measured_decode_tok_s_total=measured_decode_tok_s_total,
        num_gpus=num_gpus,
        active_params=active_params,
        active_params_source=active_params_source,
        shared_setup_overhead_hours=shared_setup_overhead_hours,
        lane4_max_wall_hours=max_wall_hours,
        lane5_candidates_nothink=l5_cands_nothink,
        lane5_candidates_think=l5_cands_think,
        sft_thinking_budget=sft_thinking_budget,
        lane3_thinking_budget=proj_l3_budget,
        lane4_thinking_budget=proj_l4_budget,
    )
    proj_false = project_production_run(
        measured_prefill_tok_s_total=measured_prefill_tok_s_total,
        measured_decode_tok_s_total=measured_decode_tok_s_total,
        num_gpus=num_gpus,
        active_params=active_params,
        active_params_source=active_params_source,
        shared_setup_overhead_hours=shared_setup_overhead_hours,
        lane4_max_wall_hours=max_wall_hours,
        lane5_candidates_nothink=l5_cands_nothink,
        lane5_candidates_think=l5_cands_think,
        sft_thinking_budget=sft_thinking_budget,
        lane3_thinking_budget=None if lane == "finemath_audit" else lane3_thinking_budget,
        lane4_thinking_budget=None,
    )
    m5_capped = proj_capped["projections_5lane_v8p1"][mode5_key]
    m5_false = proj_false["projections_5lane_v8p1"][mode5_key]
    capped_fits_wall_cap = bool(m5_capped["fits_22h_wall_cap_derated_70pct"])

    reasons: list[str] = list(missing_or_mismatch)
    if not false_passed and not capped_passed:
        decision = "fallback_deterministic"
        recommended_enable_thinking: bool | None = None
        recommended_budget: int | None = None
        reasons.append("both enable_thinking=False and capped-thinking arms failed check-suite gates")
    elif false_passed and not capped_passed:
        decision = "false"
        recommended_enable_thinking = False
        recommended_budget = None
        reasons.append(f"capped-thinking arm failed check-suite gates: {capped_report.get('failures')}")
    elif capped_passed and not false_passed:
        if capped_fits_wall_cap:
            decision = "capped_thinking"
            recommended_enable_thinking = True
            recommended_budget = thinking_budget
            reasons.append(
                f"rescued lane: enable_thinking=False failed gates while capped-thinking K={thinking_budget} "
                f"passed and fits {m5_capped['derated_70pct_wall_hours']:.2f}h <= {max_wall_hours:.2f}h"
            )
        else:
            decision = "fallback_deterministic"
            recommended_enable_thinking = None
            recommended_budget = None
            reasons.append(
                f"enable_thinking=False failed gates and capped-thinking K={thinking_budget} exceeds wall cap "
                f"({m5_capped['derated_70pct_wall_hours']:.2f}h > {max_wall_hours:.2f}h)"
            )
    else:
        # Both arms passed check-suite gates
        fits_headline_reg = max_headline_regression_pp <= max_regression_pp + 1e-9
        fits_class_reg = max_per_class_regression_pp_obs <= max_per_class_regression_pp + 1e-9
        meets_gain_or_prefer = prefer_capped_thinking or (max_headline_gain_pp >= min_gain_pp - 1e-9)
        if not capped_fits_wall_cap:
            reasons.append(
                f"capped-thinking K={thinking_budget} exceeds wall cap "
                f"({m5_capped['derated_70pct_wall_hours']:.2f}h > {max_wall_hours:.2f}h)"
            )
        if not fits_headline_reg:
            reasons.append(
                f"max_headline_regression_pp {max_headline_regression_pp:.2f} > {max_regression_pp:.2f}"
            )
        if not fits_class_reg:
            reasons.append(
                f"max_per_class_regression_pp {max_per_class_regression_pp_obs:.2f} > {max_per_class_regression_pp:.2f}"
            )
        if not meets_gain_or_prefer:
            reasons.append(
                f"max_headline_gain_pp {max_headline_gain_pp:.2f} < {min_gain_pp:.2f} (and prefer_capped_thinking=False)"
            )
        if not missing_or_mismatch and capped_fits_wall_cap and fits_headline_reg and fits_class_reg and meets_gain_or_prefer:
            decision = "capped_thinking"
            recommended_enable_thinking = True
            recommended_budget = thinking_budget
            reasons.append(
                f"promoted capped-thinking K={thinking_budget} "
                f"(gain={max_headline_gain_pp:.2f}pp, headline_reg={max_headline_regression_pp:.2f}pp, "
                f"class_reg={max_per_class_regression_pp_obs:.2f}pp, wall={m5_capped['derated_70pct_wall_hours']:.2f}h)"
            )
        else:
            decision = "false"
            recommended_enable_thinking = False
            recommended_budget = None

    return {
        "lane": lane,
        "decision": decision,
        "recommended_enable_thinking": recommended_enable_thinking,
        "recommended_thinking_budget": recommended_budget,
        "thinking_budget": thinking_budget,
        "false_arm_passed": false_passed,
        "capped_arm_passed": capped_passed,
        "capped_fits_wall_cap": capped_fits_wall_cap,
        "prefer_capped_thinking": bool(prefer_capped_thinking),
        "max_headline_gain_pp": round(max_headline_gain_pp, 2),
        "max_headline_regression_pp": round(max_headline_regression_pp, 2),
        "max_per_class_regression_pp": round(max_per_class_regression_pp_obs, 2),
        "thresholds": {
            "min_gain_pp": min_gain_pp,
            "max_regression_pp": max_regression_pp,
            "max_per_class_regression_pp": max_per_class_regression_pp,
            "max_wall_hours": max_wall_hours,
        },
        "mode5_key": mode5_key,
        "sft_thinking_budget": sft_thinking_budget,
        "lane3_thinking_budget_conditioned": lane3_thinking_budget if lane == "finemath_complement" else None,
        "headline_comparisons": headline_comparisons,
        "per_class_comparisons": per_class_comparisons,
        "reasons": reasons,
        "five_lane_projection_capped": m5_capped,
        "five_lane_projection_false": m5_false,
    }


# ---------------------------------------------------------------------------
# 3. 4xH100 Throughput Target Comparison & 469,225-Call Projection
# ---------------------------------------------------------------------------

def project_production_run(
    *,
    measured_prefill_tok_s_total: float,
    measured_decode_tok_s_total: float,
    num_gpus: int = 4,
    active_params: int = REFERENCE_PRE_RUN_ACTIVE_PARAMS_QWEN4_35B_A3B,
    active_params_source: str = "pre_run_reference_estimate",
    shared_setup_overhead_hours: float = 0.5,
    lane4_draw_docs: int = V8_FINEMATH_COMPLEMENT_DRAW_DOCS,
    lane4_pilot_docs: int = V8_FINEMATH_COMPLEMENT_PILOT_DOCS,
    lane4_check_cases: int = V8_FINEMATH_COMPLEMENT_CHECK_CASES,
    lane4_avg_prompt_tokens: int = V8_FINEMATH_COMPLEMENT_AVG_PROMPT_TOKENS,
    lane4_max_wall_hours: float = MAX_LANE4_WALL_HOURS,
    lane5_candidates_nothink: int = V8P1_METAMATH_CANDIDATES_NOTHINK,
    lane5_candidates_think: int = V8P1_METAMATH_CANDIDATES_THINK_H100,
    lane5_check_cases: int = V8P1_METAMATH_CHECK_CASES,
    lane5_avg_prompt_tokens: int = V8P1_METAMATH_AVG_PROMPT_TOKENS,
    sft_thinking_budget: int | None = None,
    lane3_thinking_budget: int | None = None,
    lane4_thinking_budget: int | None = None,
) -> dict[str, Any]:
    """Compare measured throughput against Hopper targets and project 3-lane, 4-lane, and 5-lane runs."""
    if (
        isinstance(measured_prefill_tok_s_total, bool)
        or not isinstance(measured_prefill_tok_s_total, (int, float))
        or not math.isfinite(measured_prefill_tok_s_total)
        or measured_prefill_tok_s_total <= 0
    ):
        raise ValueError(
            f"measured_prefill_tok_s_total must be a finite positive number (got {measured_prefill_tok_s_total!r})"
        )
    if (
        isinstance(measured_decode_tok_s_total, bool)
        or not isinstance(measured_decode_tok_s_total, (int, float))
        or not math.isfinite(measured_decode_tok_s_total)
        or measured_decode_tok_s_total <= 0
    ):
        raise ValueError(
            f"measured_decode_tok_s_total must be a finite positive number (got {measured_decode_tok_s_total!r})"
        )
    if isinstance(num_gpus, bool) or not isinstance(num_gpus, int) or num_gpus <= 0:
        raise ValueError(f"num_gpus must be a positive integer (got {num_gpus!r})")
    if lane4_draw_docs < 0 or lane4_pilot_docs < 0 or lane4_check_cases < 0 or lane4_avg_prompt_tokens <= 0:
        raise ValueError("invalid Lane 4 sizing parameters")
    if lane5_candidates_nothink < 0 or lane5_candidates_think < 0 or lane5_check_cases < 0 or lane5_avg_prompt_tokens <= 0:
        raise ValueError("invalid Lane 5 sizing parameters")
    _validate_optional_thinking_budget(sft_thinking_budget, "sft_thinking_budget")
    _validate_optional_thinking_budget(lane3_thinking_budget, "lane3_thinking_budget")
    _validate_optional_thinking_budget(lane4_thinking_budget, "lane4_thinking_budget")

    l3_think, l3_cap_comp, l3_exp_comp, l3_cons_comp = _pt_capped_completion_params(lane3_thinking_budget)
    l4_think, l4_cap_comp, l4_exp_comp, l4_cons_comp = _pt_capped_completion_params(lane4_thinking_budget)
    tg_t_exp, tg_t_cons = _sft_capped_completion_params(550, 900, sft_thinking_budget)
    py_t_exp, py_t_cons = _sft_capped_completion_params(450, 750, sft_thinking_budget)
    mm_t_exp, mm_t_cons = _sft_capped_completion_params(400, 650, sft_thinking_budget)

    prefill_per_gpu = measured_prefill_tok_s_total / num_gpus
    decode_per_gpu = measured_decode_tok_s_total / num_gpus

    target_comparison: dict[str, dict[str, Any]] = {}
    for key, spec in HOPPER_TARGETS.items():
        tp = spec["target_prefill_tok_s_per_gpu"]
        td = spec["target_decode_tok_s_per_gpu"]
        mp = spec["min_acceptable_prefill_tok_s_per_gpu"]
        md = spec["min_acceptable_decode_tok_s_per_gpu"]
        target_comparison[key] = {
            "label": spec["label"],
            "prefill_ratio_vs_target": round(prefill_per_gpu / tp, 3),
            "decode_ratio_vs_target": round(decode_per_gpu / td, 3),
            "meets_min_acceptable": prefill_per_gpu >= mp and decode_per_gpu >= md,
            "meets_target": prefill_per_gpu >= tp and decode_per_gpu >= td,
        }

    # 3-lane, 4-lane, and 5-lane pricing using measured per-GPU speeds.
    # Per-lane fixed_overhead_hours sum: L1(1.5) + L2(1.0) + L3(1.0) + L4(1.0) + L5(0.5) = 5.0h.
    setup_credit_3lane = max(0.0, 3.5 - shared_setup_overhead_hours)
    setup_credit_4lane = max(0.0, 4.5 - shared_setup_overhead_hours)
    setup_credit_5lane = max(0.0, 5.0 - shared_setup_overhead_hours)
    setup_credit_4lane_no_l4 = max(0.0, 4.0 - shared_setup_overhead_hours)

    fm_price = price_finemath_scoring(
        V7_FINEMATH_SCORED_DOCS,
        V7_FINEMATH_CHECK_CASES,
        enable_thinking=l3_think,
        max_completion_tokens=l3_cap_comp,
        expected_completion_tokens=l3_exp_comp,
        conservative_mean_completion_tokens=l3_cons_comp,
        active_params=active_params,
        active_params_source=active_params_source,
        num_gpus=num_gpus,
        realistic_prefill_tok_s_per_gpu=prefill_per_gpu,
        conservative_prefill_tok_s_per_gpu=prefill_per_gpu * 0.7,
        realistic_decode_tok_s_per_gpu=decode_per_gpu,
        conservative_decode_tok_s_per_gpu=decode_per_gpu * 0.7,
    )
    fm_price_v8 = price_finemath_scoring(
        V8_FINEMATH_SCORED_DOCS,
        V7_FINEMATH_CHECK_CASES,
        enable_thinking=l3_think,
        max_completion_tokens=l3_cap_comp,
        expected_completion_tokens=l3_exp_comp,
        conservative_mean_completion_tokens=l3_cons_comp,
        active_params=active_params,
        active_params_source=active_params_source,
        num_gpus=num_gpus,
        realistic_prefill_tok_s_per_gpu=prefill_per_gpu,
        conservative_prefill_tok_s_per_gpu=prefill_per_gpu * 0.7,
        realistic_decode_tok_s_per_gpu=decode_per_gpu,
        conservative_decode_tok_s_per_gpu=decode_per_gpu * 0.7,
    )
    fm_price_p10 = price_finemath_scoring(
        V7_FINEMATH_SCORED_DOCS,
        V7_FINEMATH_CHECK_CASES,
        avg_prompt_tokens=math.ceil(1175 * 1.10),
        enable_thinking=l3_think,
        max_completion_tokens=l3_cap_comp,
        expected_completion_tokens=l3_exp_comp,
        conservative_mean_completion_tokens=l3_cons_comp,
        active_params=active_params,
        active_params_source=active_params_source,
        num_gpus=num_gpus,
        realistic_prefill_tok_s_per_gpu=prefill_per_gpu,
        conservative_prefill_tok_s_per_gpu=prefill_per_gpu * 0.7,
        realistic_decode_tok_s_per_gpu=decode_per_gpu,
        conservative_decode_tok_s_per_gpu=decode_per_gpu * 0.7,
    )
    fm_price_v8_p10 = price_finemath_scoring(
        V8_FINEMATH_SCORED_DOCS,
        V7_FINEMATH_CHECK_CASES,
        avg_prompt_tokens=math.ceil(1175 * 1.10),
        enable_thinking=l3_think,
        max_completion_tokens=l3_cap_comp,
        expected_completion_tokens=l3_exp_comp,
        conservative_mean_completion_tokens=l3_cons_comp,
        active_params=active_params,
        active_params_source=active_params_source,
        num_gpus=num_gpus,
        realistic_prefill_tok_s_per_gpu=prefill_per_gpu,
        conservative_prefill_tok_s_per_gpu=prefill_per_gpu * 0.7,
        realistic_decode_tok_s_per_gpu=decode_per_gpu,
        conservative_decode_tok_s_per_gpu=decode_per_gpu * 0.7,
    )
    l4_price = price_finemath_scoring(
        lane4_draw_docs + lane4_pilot_docs,
        lane4_check_cases,
        avg_prompt_tokens=lane4_avg_prompt_tokens,
        enable_thinking=l4_think,
        max_completion_tokens=l4_cap_comp,
        expected_completion_tokens=l4_exp_comp,
        conservative_mean_completion_tokens=l4_cons_comp,
        active_params=active_params,
        active_params_source=active_params_source,
        num_gpus=num_gpus,
        realistic_prefill_tok_s_per_gpu=prefill_per_gpu,
        conservative_prefill_tok_s_per_gpu=prefill_per_gpu * 0.7,
        realistic_decode_tok_s_per_gpu=decode_per_gpu,
        conservative_decode_tok_s_per_gpu=decode_per_gpu * 0.7,
    )
    l4_price_p10 = price_finemath_scoring(
        lane4_draw_docs + lane4_pilot_docs,
        lane4_check_cases,
        avg_prompt_tokens=math.ceil(lane4_avg_prompt_tokens * 1.10),
        enable_thinking=l4_think,
        max_completion_tokens=l4_cap_comp,
        expected_completion_tokens=l4_exp_comp,
        conservative_mean_completion_tokens=l4_cons_comp,
        active_params=active_params,
        active_params_source=active_params_source,
        num_gpus=num_gpus,
        realistic_prefill_tok_s_per_gpu=prefill_per_gpu,
        conservative_prefill_tok_s_per_gpu=prefill_per_gpu * 0.7,
        realistic_decode_tok_s_per_gpu=decode_per_gpu,
        conservative_decode_tok_s_per_gpu=decode_per_gpu * 0.7,
    )
    l5_false_price = price_metamath_scoring(
        lane5_candidates_nothink,
        lane5_check_cases,
        avg_prompt_tokens=lane5_avg_prompt_tokens,
        enable_thinking=False,
        active_params=active_params,
        active_params_source=active_params_source,
        num_gpus=num_gpus,
        realistic_prefill_tok_s_per_gpu=prefill_per_gpu,
        conservative_prefill_tok_s_per_gpu=prefill_per_gpu * 0.7,
        realistic_decode_tok_s_per_gpu=decode_per_gpu,
        conservative_decode_tok_s_per_gpu=decode_per_gpu * 0.7,
    )
    l5_false_price_p10 = price_metamath_scoring(
        lane5_candidates_nothink,
        lane5_check_cases,
        avg_prompt_tokens=math.ceil(lane5_avg_prompt_tokens * 1.10),
        enable_thinking=False,
        active_params=active_params,
        active_params_source=active_params_source,
        num_gpus=num_gpus,
        realistic_prefill_tok_s_per_gpu=prefill_per_gpu,
        conservative_prefill_tok_s_per_gpu=prefill_per_gpu * 0.7,
        realistic_decode_tok_s_per_gpu=decode_per_gpu,
        conservative_decode_tok_s_per_gpu=decode_per_gpu * 0.7,
    )
    l5_true_price = price_metamath_scoring(
        lane5_candidates_think,
        lane5_check_cases,
        avg_prompt_tokens=lane5_avg_prompt_tokens,
        enable_thinking=True,
        expected_completion_tokens=mm_t_exp,
        conservative_mean_completion_tokens=mm_t_cons,
        active_params=active_params,
        active_params_source=active_params_source,
        num_gpus=num_gpus,
        realistic_prefill_tok_s_per_gpu=prefill_per_gpu,
        conservative_prefill_tok_s_per_gpu=prefill_per_gpu * 0.7,
        realistic_decode_tok_s_per_gpu=decode_per_gpu,
        conservative_decode_tok_s_per_gpu=decode_per_gpu * 0.7,
    )
    l5_true_price_p10 = price_metamath_scoring(
        lane5_candidates_think,
        lane5_check_cases,
        avg_prompt_tokens=math.ceil(lane5_avg_prompt_tokens * 1.10),
        enable_thinking=True,
        expected_completion_tokens=mm_t_exp,
        conservative_mean_completion_tokens=mm_t_cons,
        active_params=active_params,
        active_params_source=active_params_source,
        num_gpus=num_gpus,
        realistic_prefill_tok_s_per_gpu=prefill_per_gpu,
        conservative_prefill_tok_s_per_gpu=prefill_per_gpu * 0.7,
        realistic_decode_tok_s_per_gpu=decode_per_gpu,
        conservative_decode_tok_s_per_gpu=decode_per_gpu * 0.7,
    )
    l5_ab_true = price_metamath_scoring(
        num_scored_candidates=0,
        num_check_cases=lane5_check_cases,
        avg_prompt_tokens=lane5_avg_prompt_tokens,
        enable_thinking=True,
        expected_completion_tokens=mm_t_exp,
        conservative_mean_completion_tokens=mm_t_cons,
        active_params=active_params,
        num_gpus=num_gpus,
        realistic_prefill_tok_s_per_gpu=prefill_per_gpu,
        conservative_prefill_tok_s_per_gpu=prefill_per_gpu * 0.7,
        realistic_decode_tok_s_per_gpu=decode_per_gpu,
        conservative_decode_tok_s_per_gpu=decode_per_gpu * 0.7,
        fixed_overhead_hours=0.0,
    )
    l5_ab_true_p10 = price_metamath_scoring(
        num_scored_candidates=0,
        num_check_cases=lane5_check_cases,
        avg_prompt_tokens=math.ceil(lane5_avg_prompt_tokens * 1.10),
        enable_thinking=True,
        expected_completion_tokens=mm_t_exp,
        conservative_mean_completion_tokens=mm_t_cons,
        active_params=active_params,
        num_gpus=num_gpus,
        realistic_prefill_tok_s_per_gpu=prefill_per_gpu,
        conservative_prefill_tok_s_per_gpu=prefill_per_gpu * 0.7,
        realistic_decode_tok_s_per_gpu=decode_per_gpu,
        conservative_decode_tok_s_per_gpu=decode_per_gpu * 0.7,
        fixed_overhead_hours=0.0,
    )
    l5_ab_false = price_metamath_thinking_ab_arm(
        lane5_check_cases,
        avg_prompt_tokens=lane5_avg_prompt_tokens,
        enable_thinking=False,
        active_params=active_params,
        num_gpus=num_gpus,
        realistic_prefill_tok_s_per_gpu=prefill_per_gpu,
        conservative_prefill_tok_s_per_gpu=prefill_per_gpu * 0.7,
        realistic_decode_tok_s_per_gpu=decode_per_gpu,
        conservative_decode_tok_s_per_gpu=decode_per_gpu * 0.7,
    )
    l5_ab_false_p10 = price_metamath_thinking_ab_arm(
        lane5_check_cases,
        avg_prompt_tokens=math.ceil(lane5_avg_prompt_tokens * 1.10),
        enable_thinking=False,
        active_params=active_params,
        num_gpus=num_gpus,
        realistic_prefill_tok_s_per_gpu=prefill_per_gpu,
        conservative_prefill_tok_s_per_gpu=prefill_per_gpu * 0.7,
        realistic_decode_tok_s_per_gpu=decode_per_gpu,
        conservative_decode_tok_s_per_gpu=decode_per_gpu * 0.7,
    )
    ab_price = price_sft_thinking_ab_preflight(
        V7_TINYGSM_CHECK_CASES,
        V7_PYTHON_SYNTH_CHECK_CASES,
        thinking_true_tinygsm_exp_comp=tg_t_exp,
        thinking_true_tinygsm_cons_comp=tg_t_cons,
        thinking_true_py_exp_comp=py_t_exp,
        thinking_true_py_cons_comp=py_t_cons,
        active_params=active_params,
        num_gpus=num_gpus,
        realistic_prefill_tok_s_per_gpu=prefill_per_gpu,
        conservative_prefill_tok_s_per_gpu=prefill_per_gpu * 0.7,
        realistic_decode_tok_s_per_gpu=decode_per_gpu,
        conservative_decode_tok_s_per_gpu=decode_per_gpu * 0.7,
    )
    ab_price_p10 = price_sft_thinking_ab_preflight(
        V7_TINYGSM_CHECK_CASES,
        V7_PYTHON_SYNTH_CHECK_CASES,
        tinygsm_avg_prompt_tokens=math.ceil(198 * 1.10),
        python_synth_avg_prompt_tokens=math.ceil(660 * 1.10),
        thinking_true_tinygsm_exp_comp=tg_t_exp,
        thinking_true_tinygsm_cons_comp=tg_t_cons,
        thinking_true_py_exp_comp=py_t_exp,
        thinking_true_py_cons_comp=py_t_cons,
        active_params=active_params,
        num_gpus=num_gpus,
        realistic_prefill_tok_s_per_gpu=prefill_per_gpu,
        conservative_prefill_tok_s_per_gpu=prefill_per_gpu * 0.7,
        realistic_decode_tok_s_per_gpu=decode_per_gpu,
        conservative_decode_tok_s_per_gpu=decode_per_gpu * 0.7,
    )

    modes_3lane: dict[str, dict[str, Any]] = {}
    modes_4lane: dict[str, dict[str, Any]] = {}
    modes_5lane: dict[str, dict[str, Any]] = {}
    modes_4lane_no_l4: dict[str, dict[str, Any]] = {}
    for mode3, mode4, tg_think, py_think in (
        ("T_T_F", "T_T_F_F", True, True),
        ("T_F_F", "T_F_F_F", True, False),
        ("F_T_F", "F_T_F_F", False, True),
        ("F_F_F", "F_F_F_F", False, False),
    ):
        tg_price = price_tinygsm_scoring(
            V7_TINYGSM_SCORED_CANDIDATES,
            V7_TINYGSM_CHECK_CASES,
            enable_thinking=tg_think,
            max_completion_tokens=2048 if tg_think else 96,
            expected_completion_tokens=tg_t_exp if tg_think else 45,
            conservative_mean_completion_tokens=tg_t_cons if tg_think else 60,
            active_params=active_params,
            active_params_source=active_params_source,
            num_gpus=num_gpus,
            prefill_tok_s_per_gpu=prefill_per_gpu,
            conservative_prefill_tok_s_per_gpu=prefill_per_gpu * 0.7,
            realistic_decode_tok_s_per_gpu=decode_per_gpu,
            conservative_decode_tok_s_per_gpu=decode_per_gpu * 0.7,
        )
        tg_price_p10 = price_tinygsm_scoring(
            V7_TINYGSM_SCORED_CANDIDATES,
            V7_TINYGSM_CHECK_CASES,
            avg_prompt_tokens=math.ceil(198 * 1.10),
            enable_thinking=tg_think,
            max_completion_tokens=2048 if tg_think else 96,
            expected_completion_tokens=tg_t_exp if tg_think else 45,
            conservative_mean_completion_tokens=tg_t_cons if tg_think else 60,
            active_params=active_params,
            active_params_source=active_params_source,
            num_gpus=num_gpus,
            prefill_tok_s_per_gpu=prefill_per_gpu,
            conservative_prefill_tok_s_per_gpu=prefill_per_gpu * 0.7,
            realistic_decode_tok_s_per_gpu=decode_per_gpu,
            conservative_decode_tok_s_per_gpu=decode_per_gpu * 0.7,
        )
        py_price = price_python_synth_scoring(
            V7_PYTHON_SYNTH_SCORED_CANDIDATES,
            V7_PYTHON_SYNTH_CHECK_CASES,
            enable_thinking=py_think,
            max_completion_tokens=1536 if py_think else 96,
            expected_completion_tokens=py_t_exp if py_think else 45,
            conservative_mean_completion_tokens=py_t_cons if py_think else 60,
            active_params=active_params,
            active_params_source=active_params_source,
            num_gpus=num_gpus,
            realistic_prefill_tok_s_per_gpu=prefill_per_gpu,
            conservative_prefill_tok_s_per_gpu=prefill_per_gpu * 0.7,
            realistic_decode_tok_s_per_gpu=decode_per_gpu,
            conservative_decode_tok_s_per_gpu=decode_per_gpu * 0.7,
        )
        py_price_p10 = price_python_synth_scoring(
            V7_PYTHON_SYNTH_SCORED_CANDIDATES,
            V7_PYTHON_SYNTH_CHECK_CASES,
            avg_prompt_tokens=math.ceil(660 * 1.10),
            enable_thinking=py_think,
            max_completion_tokens=1536 if py_think else 96,
            expected_completion_tokens=py_t_exp if py_think else 45,
            conservative_mean_completion_tokens=py_t_cons if py_think else 60,
            active_params=active_params,
            active_params_source=active_params_source,
            num_gpus=num_gpus,
            realistic_prefill_tok_s_per_gpu=prefill_per_gpu,
            conservative_prefill_tok_s_per_gpu=prefill_per_gpu * 0.7,
            realistic_decode_tok_s_per_gpu=decode_per_gpu,
            conservative_decode_tok_s_per_gpu=decode_per_gpu * 0.7,
        )
        combined3 = price_three_lane_qwen_budget(
            tg_price,
            py_price,
            fm_price,
            sft_ab_preflight_price=ab_price,
            shared_setup_credit_hours=setup_credit_3lane,
            num_gpus=num_gpus,
        )
        modes_3lane[mode3] = {
            "total_calls": combined3["combined_calls"],
            "expected_wall_hours": combined3["realistic_wall_hours"],
            "expected_gpu_hours": combined3["realistic_h200_gpu_hours"],
            "derated_70pct_wall_hours": combined3["conservative_wall_hours"],
            "derated_70pct_gpu_hours": combined3["conservative_h200_gpu_hours"],
            "within_96_gpu_hours_expected": combined3["within_96_h200_gpu_hours_realistic"],
            "within_96_gpu_hours_derated_70pct": combined3["within_96_h200_gpu_hours_conservative"],
            "c_data_expected_flops": combined3["combined_c_data_expected_flops"],
            "c_data_conservative_flops": combined3["combined_c_data_conservative_flops"],
            "c_data_upper_flops": combined3["combined_c_data_upper_flops"],
        }
        combined4 = price_four_lane_qwen_budget(
            tg_price,
            py_price,
            fm_price,
            l4_price,
            sft_ab_preflight_price=ab_price,
            shared_setup_credit_hours=setup_credit_4lane,
            num_gpus=num_gpus,
            max_wall_hours=lane4_max_wall_hours,
        )
        combined4_p10 = price_four_lane_qwen_budget(
            tg_price_p10,
            py_price_p10,
            fm_price_p10,
            l4_price_p10,
            sft_ab_preflight_price=ab_price_p10,
            shared_setup_credit_hours=setup_credit_4lane,
            num_gpus=num_gpus,
            max_wall_hours=lane4_max_wall_hours,
        )
        modes_4lane[mode4] = {
            "total_calls": combined4["combined_calls"],
            "lane4_calls": l4_price["total_calls"],
            "lane4_draw_docs": lane4_draw_docs,
            "lane4_avg_prompt_tokens": lane4_avg_prompt_tokens,
            "expected_wall_hours": combined4["realistic_wall_hours"],
            "expected_gpu_hours": combined4["realistic_gpu_hours"],
            "derated_70pct_wall_hours": combined4["conservative_wall_hours"],
            "derated_70pct_gpu_hours": combined4["conservative_gpu_hours"],
            "plus_10pct_tok_derated_70pct_wall_hours": combined4_p10["conservative_wall_hours"],
            "plus_10pct_tok_derated_70pct_gpu_hours": combined4_p10["conservative_gpu_hours"],
            "fits_22h_wall_cap_expected": combined4["fits_wall_cap_realistic"],
            "fits_22h_wall_cap_derated_70pct": combined4["fits_wall_cap_conservative"],
            "fits_22h_wall_cap_plus_10pct_tok_derated_70pct": combined4_p10["fits_wall_cap_conservative"],
            "recommended_enable_lane4": combined4["fits_wall_cap_conservative"],
            "c_data_expected_flops": combined4["combined_c_data_expected_flops"],
            "c_data_conservative_flops": combined4["combined_c_data_conservative_flops"],
            "c_data_upper_flops": combined4["combined_c_data_upper_flops"],
            "c_data_lane4_expected_flops": l4_price["c_data_expected_flops"],
            "c_data_exact_integer_parity": (
                combined4["combined_c_data_expected_flops"]
                == 2 * active_params * (
                    combined4["combined_prompt_tokens"] + combined4["combined_expected_completion_tokens"]
                )
            ),
        }

        # 5-lane projections (L3 at V8_FINEMATH_SCORED_DOCS=368K + L4 + L5 MetaMathQA)
        for l5_suffix, l5_p, l5_p10, l5_ab, l5_ab_p10, l5_think, l5_cands in (
            ("F", l5_false_price, l5_false_price_p10, l5_ab_true, l5_ab_true_p10, False, lane5_candidates_nothink),
            ("T", l5_true_price, l5_true_price_p10, l5_ab_false, l5_ab_false_p10, True, lane5_candidates_think),
        ):
            mode5 = f"{mode4}_{l5_suffix}"
            comb5 = price_five_lane_qwen_budget(
                tg_price,
                py_price,
                fm_price_v8,
                l4_price,
                l5_p,
                sft_ab_preflight_price=ab_price,
                metamath_ab_arm_price=l5_ab,
                shared_setup_credit_hours=setup_credit_5lane,
                num_gpus=num_gpus,
                max_wall_hours=lane4_max_wall_hours,
            )
            comb5_p10 = price_five_lane_qwen_budget(
                tg_price_p10,
                py_price_p10,
                fm_price_v8_p10,
                l4_price_p10,
                l5_p10,
                sft_ab_preflight_price=ab_price_p10,
                metamath_ab_arm_price=l5_ab_p10,
                shared_setup_credit_hours=setup_credit_5lane,
                num_gpus=num_gpus,
                max_wall_hours=lane4_max_wall_hours,
            )
            modes_5lane[mode5] = {
                "total_calls": comb5["combined_calls"],
                "lane3_scored_docs": V8_FINEMATH_SCORED_DOCS,
                "lane4_calls": l4_price["total_calls"],
                "lane4_draw_docs": lane4_draw_docs,
                "lane5_calls": l5_p["total_calls"],
                "lane5_candidates": l5_cands,
                "lane5_enable_thinking": l5_think,
                "expected_wall_hours": comb5["realistic_wall_hours"],
                "expected_gpu_hours": comb5["realistic_gpu_hours"],
                "derated_70pct_wall_hours": comb5["conservative_wall_hours"],
                "derated_70pct_gpu_hours": comb5["conservative_gpu_hours"],
                "plus_10pct_tok_derated_70pct_wall_hours": comb5_p10["conservative_wall_hours"],
                "plus_10pct_tok_derated_70pct_gpu_hours": comb5_p10["conservative_gpu_hours"],
                "fits_22h_wall_cap_expected": comb5["fits_wall_cap_realistic"],
                "fits_22h_wall_cap_derated_70pct": comb5["fits_wall_cap_conservative"],
                "fits_22h_wall_cap_plus_10pct_tok_derated_70pct": comb5_p10["fits_wall_cap_conservative"],
                "recommended_enable_lane4": comb5["fits_wall_cap_conservative"],
                "c_data_expected_flops": comb5["combined_c_data_expected_flops"],
                "c_data_conservative_flops": comb5["combined_c_data_conservative_flops"],
                "c_data_upper_flops": comb5["combined_c_data_upper_flops"],
                "c_data_lane4_expected_flops": l4_price["c_data_expected_flops"],
                "c_data_lane5_expected_flops": l5_p["c_data_expected_flops"],
                "c_data_exact_integer_parity": (
                    comb5["combined_c_data_expected_flops"]
                    == 2 * active_params * (
                        comb5["combined_prompt_tokens"] + comb5["combined_expected_completion_tokens"]
                    )
                ),
            }

        # 4-lane fallback without Lane 4 (L1 + L2 + L3 + L5) for both Lane 5 False and True
        for l5_suffix, l5_p, l5_ab in (
            ("F", l5_false_price, l5_ab_true),
            ("T", l5_true_price, l5_ab_false),
        ):
            comb4_nol4 = price_five_lane_qwen_budget(
                tg_price,
                py_price,
                fm_price_v8,
                None,
                l5_p,
                sft_ab_preflight_price=ab_price,
                metamath_ab_arm_price=l5_ab,
                shared_setup_credit_hours=setup_credit_4lane_no_l4,
                num_gpus=num_gpus,
                max_wall_hours=lane4_max_wall_hours,
            )
            modes_4lane_no_l4[f"{mode3}_{l5_suffix}"] = {
                "total_calls": comb4_nol4["combined_calls"],
                "expected_wall_hours": comb4_nol4["realistic_wall_hours"],
                "expected_gpu_hours": comb4_nol4["realistic_gpu_hours"],
                "derated_70pct_wall_hours": comb4_nol4["conservative_wall_hours"],
                "derated_70pct_gpu_hours": comb4_nol4["conservative_gpu_hours"],
                "within_96_gpu_hours_expected": comb4_nol4["within_96_h200_gpu_hours_realistic"],
                "within_96_gpu_hours_derated_70pct": comb4_nol4["within_96_h200_gpu_hours_conservative"],
                "c_data_expected_flops": comb4_nol4["combined_c_data_expected_flops"],
                "c_data_conservative_flops": comb4_nol4["combined_c_data_conservative_flops"],
                "c_data_upper_flops": comb4_nol4["combined_c_data_upper_flops"],
            }

    return {
        "num_gpus": num_gpus,
        "measured_prefill_tok_s_total": round(measured_prefill_tok_s_total, 1),
        "measured_decode_tok_s_total": round(measured_decode_tok_s_total, 1),
        "measured_prefill_tok_s_per_gpu": round(prefill_per_gpu, 1),
        "measured_decode_tok_s_per_gpu": round(decode_per_gpu, 1),
        "active_params": active_params,
        "active_params_source": active_params_source,
        "thinking_budgets": {
            "sft": sft_thinking_budget,
            "lane3": lane3_thinking_budget,
            "lane4": lane4_thinking_budget,
        },
        "target_comparison": target_comparison,
        "projections_469225_calls": modes_3lane,
        "projections_4lane_v8": modes_4lane,
        "projections_5lane_v8p1": modes_5lane,
        "projections_4lane_no_l4_fallback_v8p1": modes_4lane_no_l4,
    }


def evaluate_complement_pilot(
    *,
    measured_prefill_tok_s_total: float,
    measured_decode_tok_s_total: float,
    mean_doc_bpe: float,
    p_drop_pilot: float | None = None,
    pilot_receipt_path: Path | None = None,
    avg_prompt_tokens: int | None = None,
    sft_thinking_mode: str = "T_T_F_F",
    include_lane5: bool = True,
    lane5_enable_thinking: bool = False,
    lane5_candidates: int | None = None,
    lane5_avg_prompt_tokens: int = V8P1_METAMATH_AVG_PROMPT_TOKENS,
    target_tokens: int = TARGET_COMPLEMENT_MATH_TOKENS,
    headroom_factor: float = 1.38,
    drop_safety_margin: float = 0.03,
    max_wall_hours: float = MAX_LANE4_WALL_HOURS,
    max_available_clean_docs: int = 5_800_000,
    num_gpus: int = 4,
    active_params: int = REFERENCE_PRE_RUN_ACTIVE_PARAMS_QWEN4_35B_A3B,
    active_params_source: str = "pre_run_reference_estimate",
    shared_setup_overhead_hours: float = 0.5,
    sft_thinking_budget: int | None = None,
    lane3_thinking_budget: int | None = None,
    lane4_thinking_budget: int | None = None,
) -> dict[str, Any]:
    """Evaluate the mandatory 2-min 1,000-doc Lane 4 live pilot, compute dynamic N_draw, and decide enable_lane4.

    Formula:
      `N_draw = ceil(1.38 * 994,280,735 / (mean_bpe * (1 - p_drop_pilot - 0.03)))`
    Enables Lane 4 (`enable_lane4: True`) iff the dynamically sized 5-lane (Lanes 1-5 when
    `include_lane5=True`) or 4-lane run (under official 70%-derated+conservative throughput) fits
    within `<= max_wall_hours` (default `22.0h` wall / `88.0` GPUh on 4 GPUs) AND
    `N_draw <= max_available_clean_docs`; otherwise recommends automatic deterministic fallback.
    """
    if isinstance(mean_doc_bpe, bool) or not isinstance(mean_doc_bpe, (int, float)) or not math.isfinite(mean_doc_bpe) or mean_doc_bpe <= 0:
        raise ValueError(f"mean_doc_bpe must be a finite positive number (got {mean_doc_bpe!r})")
    if p_drop_pilot is not None and (
        isinstance(p_drop_pilot, bool)
        or not isinstance(p_drop_pilot, (int, float))
        or not math.isfinite(p_drop_pilot)
    ):
        raise ValueError(f"p_drop_pilot must be a finite number in [0.0, 1.0] (got {p_drop_pilot!r})")
    if type(include_lane5) is not bool:
        raise ValueError(f"include_lane5 must be bool (got {include_lane5!r})")
    if type(lane5_enable_thinking) is not bool:
        raise ValueError(f"lane5_enable_thinking must be bool (got {lane5_enable_thinking!r})")
    if avg_prompt_tokens is not None and (type(avg_prompt_tokens) is not int or avg_prompt_tokens <= 0):
        raise ValueError(f"avg_prompt_tokens must be a positive integer (got {avg_prompt_tokens!r})")
    if type(lane5_avg_prompt_tokens) is not int or lane5_avg_prompt_tokens <= 0:
        raise ValueError(f"lane5_avg_prompt_tokens must be a positive integer (got {lane5_avg_prompt_tokens!r})")
    if sft_thinking_mode not in ("T_T_F_F", "T_F_F_F", "F_T_F_F", "F_F_F_F"):
        raise ValueError(f"unsupported sft_thinking_mode: {sft_thinking_mode!r}")

    pilot_summary: dict[str, Any] | None = None
    if pilot_receipt_path is not None:
        replies, usage = load_finemath_replies_from_receipt(
            pilot_receipt_path, active_params=active_params
        )
        n_pilot = len(replies)
        if n_pilot == 0:
            raise ValueError(f"pilot receipt {pilot_receipt_path} contains zero finemath_audit replies")
        verdict_counts: dict[str, int] = {"admit": 0, "reject": 0, "abstain": 0}
        for raw in replies.values():
            dec, _ = parse_finemath_verdict(raw)
            verdict_counts[dec] = verdict_counts.get(dec, 0) + 1
        measured_p_drop = (verdict_counts["reject"] + verdict_counts["abstain"]) / n_pilot
        p_drop = measured_p_drop if p_drop_pilot is None else float(p_drop_pilot)
        metered_calls = int(
            usage.get("metered_usage_calls", int(usage.get("scored", 0)) + int(usage.get("abstained", 0)))
        )
        if avg_prompt_tokens is None and usage["prompt_tokens"] > 0 and metered_calls > 0:
            avg_prompt_tokens = max(1, int(math.ceil(usage["prompt_tokens"] / metered_calls)))
        mode0_ok = (
            float(usage["finish_reason_stop_rate"]) >= 0.95
            and float(usage["unusable_rate"]) <= 0.05
        )
        pilot_summary = {
            "receipt_path": str(pilot_receipt_path),
            "pilot_docs_scored": n_pilot,
            "metered_calls": metered_calls,
            "metered_usage_calls": metered_calls,
            "measured_avg_completion_tokens": (
                round(usage["completion_tokens"] / metered_calls, 2) if metered_calls > 0 else 0.0
            ),
            "verdict_counts": verdict_counts,
            "measured_p_drop_pilot": round(measured_p_drop, 4),
            "finish_reason_stop_rate": usage["finish_reason_stop_rate"],
            "unusable_rate": usage["unusable_rate"],
            "mode0_health_passed": mode0_ok,
            "pilot_c_data_flops": usage["c_data_flops"],
        }
    else:
        if p_drop_pilot is None:
            raise ValueError("either --pilot-receipt or --p-drop-pilot must be provided")
        p_drop = float(p_drop_pilot)

    if not math.isfinite(p_drop) or not (0.0 <= p_drop <= 1.0):
        raise ValueError(f"p_drop_pilot must be in [0.0, 1.0] (got {p_drop!r})")

    resolved_prompt_tokens = int(avg_prompt_tokens or V8_FINEMATH_COMPLEMENT_AVG_PROMPT_TOKENS)
    eff_keep_rate = 1.0 - p_drop - drop_safety_margin
    reasons: list[str] = []

    if pilot_summary is not None and not pilot_summary["mode0_health_passed"]:
        if float(pilot_summary["finish_reason_stop_rate"]) < 0.95:
            reasons.append(
                f"pilot finish_reason_stop_rate {pilot_summary['finish_reason_stop_rate']:.4f} < 0.9500"
            )
        if float(pilot_summary["unusable_rate"]) > 0.05:
            reasons.append(
                f"pilot unusable_rate {pilot_summary['unusable_rate']:.4f} > 0.0500"
            )

    if eff_keep_rate <= 0.05:
        n_draw = max_available_clean_docs + 1
        reasons.append(
            f"effective_keep_rate {eff_keep_rate:.4f} <= 0.05 (p_drop_pilot={p_drop:.4f} too high)"
        )
    else:
        n_draw = int(math.ceil((headroom_factor * target_tokens) / (mean_doc_bpe * eff_keep_rate)))
        if n_draw > max_available_clean_docs:
            reasons.append(
                f"n_draw {n_draw:,} exceeds available clean COMPLEMENT pool {max_available_clean_docs:,}"
            )

    proj_draw = min(n_draw, max_available_clean_docs)
    l5_cands_nothink = V8P1_METAMATH_CANDIDATES_NOTHINK if lane5_candidates is None else int(lane5_candidates)
    l5_cands_think = V8P1_METAMATH_CANDIDATES_THINK_H100 if lane5_candidates is None else int(lane5_candidates)
    proj = project_production_run(
        measured_prefill_tok_s_total=measured_prefill_tok_s_total,
        measured_decode_tok_s_total=measured_decode_tok_s_total,
        num_gpus=num_gpus,
        active_params=active_params,
        active_params_source=active_params_source,
        shared_setup_overhead_hours=shared_setup_overhead_hours,
        lane4_draw_docs=proj_draw,
        lane4_pilot_docs=V8_FINEMATH_COMPLEMENT_PILOT_DOCS,
        lane4_check_cases=V8_FINEMATH_COMPLEMENT_CHECK_CASES,
        lane4_avg_prompt_tokens=resolved_prompt_tokens,
        lane4_max_wall_hours=max_wall_hours,
        lane5_candidates_nothink=l5_cands_nothink,
        lane5_candidates_think=l5_cands_think,
        lane5_avg_prompt_tokens=lane5_avg_prompt_tokens,
        sft_thinking_budget=sft_thinking_budget,
        lane3_thinking_budget=lane3_thinking_budget,
        lane4_thinking_budget=lane4_thinking_budget,
    )
    m4 = proj["projections_4lane_v8"][sft_thinking_mode]
    mode5_key = f"{sft_thinking_mode}_{'T' if lane5_enable_thinking else 'F'}"
    m5 = proj["projections_5lane_v8p1"][mode5_key]
    mode3_key = sft_thinking_mode[:5]  # e.g. "T_T_F_F" -> "T_T_F"
    m3 = proj["projections_469225_calls"][mode3_key]

    gated_proj = m5 if include_lane5 else m4
    gate_label = "5-lane (incl. Lane 5 MetaMathQA)" if include_lane5 else "4-lane"
    if not gated_proj["fits_22h_wall_cap_derated_70pct"]:
        reasons.append(
            f"{gate_label} derated_70pct_wall_hours {gated_proj['derated_70pct_wall_hours']:.2f}h > "
            f"{max_wall_hours:.2f}h cap ({num_gpus * max_wall_hours:.1f} GPUh)"
        )

    enable_lane4 = len(reasons) == 0
    recommended_shards = max(4, min(8, math.ceil(proj_draw / 250_000))) if proj_draw <= 3_200_000 else math.ceil(proj_draw / 250_000)
    return {
        "enable_lane4": enable_lane4,
        "recommended_action": (
            "enable_lane4_sharded_run"
            if enable_lane4
            else (
                "fallback_to_v8p1_4lane_no_l4_plus_v8p1_0flop_cleanup"
                if include_lane5
                else "fallback_to_v7_3lane_plus_v8_0flop_cleanup"
            )
        ),
        "fallback_reasons": reasons,
        "sft_thinking_mode": sft_thinking_mode,
        "thinking_budgets": {
            "sft": sft_thinking_budget,
            "lane3": lane3_thinking_budget,
            "lane4": lane4_thinking_budget,
        },
        "include_lane5_in_wall_cap": include_lane5,
        "lane5_mode_key": mode5_key,
        "target_complement_tokens": target_tokens,
        "headroom_factor": headroom_factor,
        "drop_safety_margin": drop_safety_margin,
        "mean_doc_bpe": round(mean_doc_bpe, 2),
        "p_drop_pilot": round(p_drop, 4),
        "effective_keep_rate": round(eff_keep_rate, 4),
        "n_draw": n_draw,
        "avg_prompt_tokens": resolved_prompt_tokens,
        "recommended_num_shards": recommended_shards,
        "docs_per_shard_est": int(math.ceil(proj_draw / max(1, recommended_shards))),
        "max_wall_hours_cap": max_wall_hours,
        "max_gpu_hours_cap": round(max_wall_hours * num_gpus, 1),
        "pilot_receipt_summary": pilot_summary,
        "five_lane_projection": m5,
        "four_lane_projection": m4,
        "three_lane_v7_fallback_projection": m3,
        "four_lane_no_l4_fallback_projection": proj["projections_4lane_no_l4_fallback_v8p1"][
            f"{mode3_key}_{'T' if lane5_enable_thinking else 'F'}"
        ],
        "all_four_lane_modes": proj["projections_4lane_v8"],
        "all_five_lane_modes": proj["projections_5lane_v8p1"],
    }


# ---------------------------------------------------------------------------
# 4. End-to-End Micro-Benchmark Sweep Runner
# ---------------------------------------------------------------------------

def _load_replies_and_evaluate(
    lane: str,
    receipt_path: Path,
    benchmark: dict[str, Any] | None,
    *,
    active_params: int | None = None,
    snapshot_config_path: Path | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any], dict[str, Any] | None]:
    eff_snap = None if active_params is not None else snapshot_config_path
    if lane == "finemath_audit":
        replies, usage = load_finemath_replies_from_receipt(
            receipt_path, active_params=active_params, snapshot_config_path=eff_snap
        )
        report = (
            evaluate_finemath_check(benchmark, replies, usage_summary=usage)
            if benchmark is not None
            else None
        )
        return replies, usage, report
    if lane == "finemath_complement":
        replies, usage = load_finemath_replies_from_receipt(
            receipt_path, active_params=active_params, snapshot_config_path=eff_snap
        )
        report = (
            evaluate_finemath_complement_check(benchmark, replies, usage_summary=usage)
            if benchmark is not None
            else None
        )
        return replies, usage, report
    if lane == "metamath":
        replies, usage = load_metamath_replies_from_receipt(
            receipt_path, active_params=active_params, snapshot_config_path=eff_snap
        )
        report = evaluate_metamath_check(benchmark, replies) if benchmark is not None else None
        return replies, usage, report
    if lane == "tinygsm":
        replies, usage = load_tinygsm_replies_from_receipt(
            receipt_path, active_params=active_params, snapshot_config_path=eff_snap
        )
        report = evaluate_tinygsm_check(benchmark, replies) if benchmark is not None else None
        return replies, usage, report
    if lane == "python_synth":
        replies, usage = load_python_synth_replies_from_receipt(
            receipt_path, active_params=active_params, snapshot_config_path=eff_snap
        )
        report = evaluate_python_synth_check(benchmark, replies) if benchmark is not None else None
        return replies, usage, report
    raise ValueError(f"unsupported lane: {lane!r}")


def _queue_token_caps(queue_path: Path, *, expected_lane: str | None = None) -> tuple[str, int, int]:
    raw = queue_path.read_bytes()
    digest = sha256(raw).hexdigest()
    max_prompt = 0
    max_completion = 0
    total_rows = 0
    matching_lane_rows = 0
    expected_row_type = "finemath_audit" if expected_lane in ("finemath_complement", "metamath") else expected_lane
    for line in raw.splitlines():
        if not line.strip():
            continue
        row = json.loads(line.decode("utf-8"))
        total_rows += 1
        if expected_row_type is None or row.get("type") == expected_row_type:
            matching_lane_rows += 1
        max_prompt += int(row["max_prompt_tokens"])
        max_completion += int(row["max_completion_tokens"])
    if total_rows == 0:
        raise ValueError(f"benchmark queue {queue_path} is empty")
    if expected_row_type is not None and matching_lane_rows == 0:
        raise ValueError(f"benchmark queue {queue_path} contains zero rows of lane type {expected_row_type!r}")
    return digest, max(1, max_prompt), max(1, max_completion)


def run_sweep_point(
    *,
    lane: str,
    queue_path: Path,
    benchmark: dict[str, Any] | None,
    point: SweepPoint,
    checkpoint: str,
    revision: str,
    work_dir: Path,
    sweep_index: int = 0,
    wall_seconds: int = 1800,
    request_timeout_seconds: int = 120,
    fsync_batch_size: int = 128,
    snapshot_config_path: Path | None = None,
    active_params: int | None = None,
    tokenizer_obj: Any = None,
    trust_remote_code: bool = False,
    thinking_kwarg_mode: str = "auto",
    reasoning_effort_true: str = fast_runner.DEFAULT_REASONING_EFFORT_TRUE,
    reasoning_effort_false: str = fast_runner.DEFAULT_REASONING_EFFORT_FALSE,
    thinking_budget_mode: str = "native",
    allow_model_dir_root: bool = False,
    runner_python: str | None = None,
) -> dict[str, Any]:
    """Execute one sweep point via qwen_fast_runner and return telemetry + parsed replies + check report."""
    q_sha, max_p, max_c = _queue_token_caps(queue_path, expected_lane=lane)
    safe_name = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in point.name)
    receipt_path = work_dir / f"{lane}__{sweep_index:02d}_{safe_name}.receipt.jsonl"
    if receipt_path.exists():
        receipt_path.unlink()

    if runner_python is not None and tokenizer_obj is None:
        telemetry_path = work_dir / f"{lane}__{sweep_index:02d}_{safe_name}.telemetry.json"
        if telemetry_path.exists():
            telemetry_path.unlink()
        cmd = [
            str(runner_python),
            "-m",
            "scripts.data_audit.qwen_fast_runner",
            "--queue", str(queue_path),
            "--queue-sha256", q_sha,
            "--receipt", str(receipt_path),
            "--schema", fast_runner.SCHEMA,
            "--checkpoint", checkpoint,
            "--revision", revision,
            "--backend", "http",
            "--concurrency", str(point.concurrency),
            "--max-prompt-tokens", str(max_p),
            "--max-completion-tokens", str(max_c),
            "--wall-seconds", str(wall_seconds),
            "--request-timeout-seconds", str(request_timeout_seconds),
            "--fsync-batch-size", str(fsync_batch_size),
            "--chunk-size", str(fast_runner.DEFAULT_CHUNK_SIZE),
            "--sort-order", "desc",
            "--priority-count", "0",
            "--max-retries", str(fast_runner.DEFAULT_MAX_RETRIES),
            "--progress-interval-seconds", "0.0",
            "--telemetry-out", str(telemetry_path),
            "--thinking-kwarg-mode", thinking_kwarg_mode,
            "--reasoning-effort-true", reasoning_effort_true,
            "--reasoning-effort-false", reasoning_effort_false,
        ]
        for ep in point.endpoints:
            cmd.extend(["--endpoint", ep])
        if point.local_tokenizer:
            cmd.append("--local-tokenizer")
        if point.structured_json:
            cmd.append("--structured-json")
        if point.thinking_budget is not None:
            cmd.extend(["--thinking-budget", str(point.thinking_budget), "--thinking-budget-mode", thinking_budget_mode])
        if snapshot_config_path is not None:
            cmd.extend(["--snapshot-config", str(snapshot_config_path)])
        if active_params is not None:
            cmd.extend(["--active-params", str(active_params)])
        if trust_remote_code:
            cmd.append("--trust-remote-code")
        if allow_model_dir_root:
            cmd.append("--allow-model-dir-root")
        repo_root = str(Path(__file__).resolve().parents[2])
        env = dict(os.environ)
        existing_pp = env.get("PYTHONPATH", "")
        if repo_root not in existing_pp.split(os.pathsep):
            env["PYTHONPATH"] = f"{repo_root}{os.pathsep}{existing_pp}" if existing_pp else repo_root
        subprocess.run(cmd, env=env, check=True)
        telemetry = json.loads(telemetry_path.read_text(encoding="utf-8"))
    else:
        ns = argparse.Namespace(
            queue=queue_path,
            queue_sha256=q_sha,
            receipt=receipt_path,
            schema=fast_runner.SCHEMA,
            checkpoint=checkpoint,
            revision=revision,
            endpoint=list(point.endpoints),
            endpoints=None,
            backend="http",
            concurrency=point.concurrency,
            max_prompt_tokens=max_p,
            max_completion_tokens=max_c,
            wall_seconds=wall_seconds,
            request_timeout_seconds=request_timeout_seconds,
            fsync_batch_size=fsync_batch_size,
            chunk_size=fast_runner.DEFAULT_CHUNK_SIZE,
            sort_order="desc",
            priority_count=0,
            no_preserve_check_prefix=False,
            local_tokenizer=point.local_tokenizer,
            tokenizer_path=None,
            require_local_tokenizer=False,
            max_model_len=None,
            structured_json=point.structured_json,
            thinking_budget=point.thinking_budget,
            thinking_budget_mode=thinking_budget_mode,
            skip_thinking_budget_probe=False,
            max_retries=fast_runner.DEFAULT_MAX_RETRIES,
            progress_interval_seconds=0.0,
            telemetry_out=None,
            snapshot_config=snapshot_config_path,
            active_params=active_params,
            trust_remote_code=trust_remote_code,
            thinking_kwarg_mode=thinking_kwarg_mode,
            reasoning_effort_true=reasoning_effort_true,
            reasoning_effort_false=reasoning_effort_false,
            allow_model_dir_root=allow_model_dir_root,
        )
        telemetry = fast_runner.run(ns, tokenizer_obj=tokenizer_obj)
    replies, usage, report = _load_replies_and_evaluate(
        lane,
        receipt_path,
        benchmark,
        active_params=active_params,
        snapshot_config_path=snapshot_config_path,
    )
    return {
        "point": {
            "name": point.name,
            "endpoints": list(point.endpoints),
            "concurrency": point.concurrency,
            "kv_cache_dtype": point.kv_cache_dtype,
            "mtp_tokens": point.mtp_tokens,
            "structured_json": point.structured_json,
            "local_tokenizer": point.local_tokenizer,
            "thinking_budget": point.thinking_budget,
        },
        "lane": lane,
        "receipt_path": str(receipt_path),
        "telemetry": telemetry,
        "usage": usage,
        "check_report": report,
        "replies": replies,
    }


def run_micro_benchmark(
    *,
    lane: str,
    queue_path: Path,
    sweep_points: list[SweepPoint],
    checkpoint: str,
    revision: str,
    benchmark: dict[str, Any] | None = None,
    work_dir: Path | None = None,
    num_gpus: int = 4,
    wall_seconds: int = 1800,
    request_timeout_seconds: int = 120,
    snapshot_config_path: Path | None = None,
    active_params: int | None = None,
    min_verdict_agreement: float = 1.0,
    tokenizer_obj: Any = None,
    trust_remote_code: bool = False,
    thinking_kwarg_mode: str = "auto",
    reasoning_effort_true: str = fast_runner.DEFAULT_REASONING_EFFORT_TRUE,
    reasoning_effort_false: str = fast_runner.DEFAULT_REASONING_EFFORT_FALSE,
    thinking_budget_mode: str = "native",
    allow_model_dir_root: bool = False,
    runner_python: str | None = None,
) -> dict[str, Any]:
    """Run all sweep points for a check queue, verify 100% parity vs baseline, and project 469,225 calls."""
    if not sweep_points:
        raise ValueError("at least one sweep point is required")

    if active_params is not None:
        resolved_params = int(active_params)
        params_source = "explicit_caller"
    elif snapshot_config_path is not None:
        info = load_active_params_from_snapshot_config(snapshot_config_path)
        resolved_params = int(info["active_params"])
        params_source = str(info["source"])
    else:
        resolved_params = REFERENCE_PRE_RUN_ACTIVE_PARAMS_QWEN4_35B_A3B
        params_source = "pre_run_reference_estimate"

    tmp_ctx = tempfile.TemporaryDirectory(prefix="qwen_h100_bench_") if work_dir is None else None
    actual_dir = Path(tmp_ctx.name) if tmp_ctx is not None else Path(work_dir)
    actual_dir.mkdir(parents=True, exist_ok=True)
    try:
        raw_results = [
            run_sweep_point(
                lane=lane,
                queue_path=queue_path,
                benchmark=benchmark,
                point=pt,
                checkpoint=checkpoint,
                revision=revision,
                work_dir=actual_dir,
                sweep_index=idx,
                wall_seconds=wall_seconds,
                request_timeout_seconds=request_timeout_seconds,
                snapshot_config_path=snapshot_config_path,
                active_params=resolved_params,
                tokenizer_obj=tokenizer_obj,
                trust_remote_code=trust_remote_code,
                thinking_kwarg_mode=thinking_kwarg_mode,
                reasoning_effort_true=reasoning_effort_true,
                reasoning_effort_false=reasoning_effort_false,
                thinking_budget_mode=thinking_budget_mode,
                allow_model_dir_root=allow_model_dir_root,
                runner_python=runner_python,
            )
            for idx, pt in enumerate(sweep_points)
        ]
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    baseline = raw_results[0]
    sweep_records: list[dict[str, Any]] = []
    passing_candidates: list[dict[str, Any]] = []

    for idx, res in enumerate(raw_results):
        parity = (
            {
                "lane": lane,
                "total_cases": len(res["replies"]),
                "verdict_matches": len(res["replies"]),
                "verdict_agreement_rate": 1.0,
                "exact_reply_matches": len(res["replies"]),
                "exact_reply_match_rate": 1.0,
                "diff_count": 0,
                "diff_samples": [],
                "min_verdict_agreement": min_verdict_agreement,
                "parity_passed": True,
                "is_baseline": True,
            }
            if idx == 0
            else compare_verdict_parity(
                lane,
                baseline["replies"],
                res["replies"],
                benchmark=benchmark,
                min_verdict_agreement=min_verdict_agreement,
            )
        )
        check_passed = True if res["check_report"] is None else bool(res["check_report"]["passed"])
        record = {
            "point": res["point"],
            "telemetry": res["telemetry"],
            "usage": res["usage"],
            "check_report": res["check_report"],
            "parity_vs_baseline": parity,
            "eligible": bool(parity["parity_passed"] and check_passed),
        }
        sweep_records.append(record)
        if record["eligible"]:
            passing_candidates.append(record)

    best = (
        max(passing_candidates, key=lambda r: (r["telemetry"]["total_tok_s"], r["telemetry"]["req_s"]))
        if passing_candidates
        else sweep_records[0]
    )
    prefill_tok_s = max(1.0, float(best["telemetry"]["prefill_tok_s"]))
    decode_tok_s = max(1.0, float(best["telemetry"]["decode_tok_s"]))
    projection = project_production_run(
        measured_prefill_tok_s_total=prefill_tok_s,
        measured_decode_tok_s_total=decode_tok_s,
        num_gpus=num_gpus,
        active_params=resolved_params,
        active_params_source=params_source,
    )

    return {
        "schema": BENCHMARK_SCHEMA,
        "lane": lane,
        "checkpoint": checkpoint,
        "revision": revision,
        "num_gpus": num_gpus,
        "sweep_count": len(sweep_records),
        "all_parity_passed": all(r["parity_vs_baseline"]["parity_passed"] for r in sweep_records),
        "best_point": best["point"],
        "best_eligible": best["eligible"],
        "best_telemetry": best["telemetry"],
        "sweep_results": sweep_records,
        "production_projection": projection,
    }


VALID_SWEEP_KEYS = frozenset(
    {"concurrency", "kv", "mtp", "structured", "local_tok", "endpoints", "thinking_budget"}
)
VALID_KV_DTYPES = frozenset({"auto", "nvfp4", "fp8"})


def _parse_optional_budget_str(raw: str | None) -> int | None:
    if raw is None:
        return None
    s = raw.strip().lower()
    if s in ("", "0", "none", "off", "null"):
        return None
    val = int(s)
    if val < 16:
        raise ValueError(f"thinking_budget must be 0/none or integer >= 16 (got {raw!r})")
    return val


def _parse_bool_flag(raw: str, key: str) -> bool:
    low = raw.lower()
    if low in ("1", "true", "yes"):
        return True
    if low in ("0", "false", "no"):
        return False
    raise ValueError(f"invalid boolean value {raw!r} for sweep key {key!r}")


def parse_sweep_spec(spec: str, default_endpoints: list[str]) -> SweepPoint:
    """Parse `--sweep` spec: `name:concurrency=<n>,kv=<auto|nvfp4|fp8>,mtp=<0..3>,structured=<0|1>,local_tok=<0|1>,endpoints=<u1;u2>`."""
    if ":" in spec:
        name, body = spec.split(":", 1)
    else:
        name, body = spec, ""
    kv: dict[str, str] = {}
    for item in body.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"invalid sweep key=value token {item!r} in {spec!r}")
        k, v = item.split("=", 1)
        key = k.strip()
        if key not in VALID_SWEEP_KEYS:
            raise ValueError(
                f"unknown sweep key {key!r} in {spec!r}; valid keys: {sorted(VALID_SWEEP_KEYS)}"
            )
        kv[key] = v.strip()

    concurrency = int(kv.get("concurrency", 256))
    if not 1 <= concurrency <= fast_runner.MAX_TOTAL_CONCURRENCY:
        raise ValueError(f"sweep concurrency must be in 1..{fast_runner.MAX_TOTAL_CONCURRENCY}, got {concurrency}")
    kv_dtype = kv.get("kv", "auto")
    if kv_dtype not in VALID_KV_DTYPES:
        raise ValueError(f"sweep kv must be one of {sorted(VALID_KV_DTYPES)}, got {kv_dtype!r}")
    mtp = int(kv.get("mtp", 3))
    if mtp not in (0, 1, 2, 3):
        raise ValueError(f"sweep mtp must be 0, 1, 2, or 3, got {mtp}")
    structured = _parse_bool_flag(kv.get("structured", "0"), "structured")
    local_tok = _parse_bool_flag(kv.get("local_tok", "0"), "local_tok")
    thinking_budget = _parse_optional_budget_str(kv.get("thinking_budget"))

    endpoints = (
        tuple(fast_runner.parse_endpoints(kv["endpoints"].split(";")))
        if "endpoints" in kv
        else tuple(default_endpoints)
    )
    return SweepPoint(
        name=name.strip() or "default",
        endpoints=endpoints,
        concurrency=concurrency,
        kv_cache_dtype=kv_dtype,
        mtp_tokens=mtp,
        structured_json=structured,
        local_tokenizer=local_tok,
        thinking_budget=thinking_budget,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="4xH200/H100 Qwen4-35B-A3B micro-benchmark parity sweep, SFT thinking A/B gate, and wall-clock projection tool."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # Subcommand 1: live parity & throughput sweep on a check queue
    p_sweep = sub.add_parser("sweep", help="Run micro-benchmark parity & throughput sweep on a check queue")
    p_sweep.add_argument(
        "--lane", choices=("finemath_audit", "finemath_complement", "metamath", "tinygsm", "python_synth"), required=True
    )
    p_sweep.add_argument("--queue", type=Path, required=True)
    p_sweep.add_argument("--benchmark", type=Path, help="Optional frozen check-suite benchmark JSON")
    p_sweep.add_argument("--checkpoint", required=True)
    p_sweep.add_argument("--revision", required=True)
    p_sweep.add_argument("--endpoint", action="append", help="Default loopback endpoint(s)")
    p_sweep.add_argument("--endpoints", help="Comma-separated default loopback endpoints")
    p_sweep.add_argument(
        "--sweep",
        action="append",
        help="Sweep point spec `name:concurrency=256,kv=auto,mtp=3,structured=0,local_tok=1` (repeat; first is baseline)",
    )
    p_sweep.add_argument("--num-gpus", type=int, default=4)
    p_sweep.add_argument("--wall-seconds", type=int, default=1800)
    p_sweep.add_argument("--request-timeout-seconds", type=int, default=120)
    p_sweep.add_argument("--snapshot-config", type=Path)
    p_sweep.add_argument("--active-params", type=fast_runner._parse_positive_active_params, default=None)
    p_sweep.add_argument("--trust-remote-code", action="store_true")
    p_sweep.add_argument(
        "--thinking-kwarg-mode",
        choices=fast_runner.THINKING_KWARG_MODES,
        default="auto",
    )
    p_sweep.add_argument("--reasoning-effort-true", type=str, default=fast_runner.DEFAULT_REASONING_EFFORT_TRUE)
    p_sweep.add_argument("--reasoning-effort-false", type=str, default=fast_runner.DEFAULT_REASONING_EFFORT_FALSE)
    p_sweep.add_argument(
        "--thinking-budget-mode",
        choices=("native", "vllm-xargs", "sglang-custom"),
        default="native",
    )
    p_sweep.add_argument(
        "--min-verdict-agreement",
        type=float,
        default=1.0,
        help="Minimum verdict agreement rate vs baseline sweep point (default: 1.0; use 0.95 for non-batch-invariant FP8 GDN)",
    )
    p_sweep.add_argument("--allow-model-dir-root", action="store_true")
    p_sweep.add_argument(
        "--runner-python",
        type=str,
        default=None,
        help="Optional Python executable with transformers installed to execute qwen_fast_runner sweep points via subprocess",
    )
    p_sweep.add_argument("--work-dir", type=Path)
    p_sweep.add_argument("--out", type=Path, help="Write structured JSON report to this path")

    # Subcommand 2: mandatory SFT enable_thinking=False vs True A/B decision gate
    p_ab = sub.add_parser("sft-ab-gate", help="Evaluate mandatory SFT enable_thinking=False vs True A/B gate")
    p_ab.add_argument("--lane", choices=("tinygsm", "python_synth", "metamath"), required=True)
    p_ab.add_argument("--benchmark", type=Path, required=True, help="Frozen check-suite benchmark JSON")
    p_ab.add_argument("--false-receipt", type=Path, required=True, help="Receipt from enable_thinking=False arm")
    p_ab.add_argument("--true-receipt", type=Path, required=True, help="Receipt from enable_thinking=True arm")
    p_ab.add_argument("--max-delta-pp", type=float, default=2.0)
    p_ab.add_argument("--snapshot-config", type=Path)
    p_ab.add_argument("--active-params", type=fast_runner._parse_positive_active_params, default=None)
    p_ab.add_argument("--out", type=Path)

    # Subcommand 3: offline wall-clock & C_data projection from measured tok/s
    p_proj = sub.add_parser("project", help="Project 3-lane, 4-lane, and 5-lane 4xH200/H100 wall-clock & C_data from measured tok/s")
    p_proj.add_argument("--prefill-tok-s", type=float, required=True, help="Aggregate cluster prefill tok/s")
    p_proj.add_argument("--decode-tok-s", type=float, required=True, help="Aggregate cluster decode tok/s")
    p_proj.add_argument("--num-gpus", type=int, default=4)
    p_proj.add_argument("--lane4-draw-docs", type=int, default=V8_FINEMATH_COMPLEMENT_DRAW_DOCS)
    p_proj.add_argument("--lane4-avg-prompt-tokens", type=int, default=V8_FINEMATH_COMPLEMENT_AVG_PROMPT_TOKENS)
    p_proj.add_argument("--lane5-avg-prompt-tokens", type=int, default=V8P1_METAMATH_AVG_PROMPT_TOKENS)
    p_proj.add_argument("--lane5-candidates-think", type=int, default=V8P1_METAMATH_CANDIDATES_THINK_H100)
    p_proj.add_argument("--sft-thinking-budget", type=_parse_optional_budget_str, default=None)
    p_proj.add_argument("--lane3-thinking-budget", type=_parse_optional_budget_str, default=None)
    p_proj.add_argument("--lane4-thinking-budget", type=_parse_optional_budget_str, default=None)
    p_proj.add_argument("--snapshot-config", type=Path)
    p_proj.add_argument("--active-params", type=fast_runner._parse_positive_active_params, default=None)
    p_proj.add_argument("--out", type=Path)

    # Subcommand 3.5: Sequential PT capped-thinking A/B gate (Lane 3 -> Lane 4)
    p_pt_ab = sub.add_parser(
        "pt-ab-gate",
        help="Evaluate sequential PT enable_thinking=False vs capped-thinking budget K A/B gate",
    )
    p_pt_ab.add_argument("--lane", choices=("finemath_audit", "finemath_complement"), required=True)
    p_pt_ab.add_argument("--benchmark", type=Path, required=True, help="Frozen PT check-suite benchmark JSON")
    p_pt_ab.add_argument("--false-receipt", type=Path, required=True, help="Receipt from enable_thinking=False arm")
    p_pt_ab.add_argument("--capped-receipt", type=Path, required=True, help="Receipt from capped-thinking arm")
    p_pt_ab.add_argument("--thinking-budget", type=int, required=True, help="Reasoning token budget K (>= 16)")
    p_pt_ab.add_argument("--prefill-tok-s", type=float, required=True, help="Measured aggregate cluster prefill tok/s")
    p_pt_ab.add_argument("--decode-tok-s", type=float, required=True, help="Measured aggregate cluster decode tok/s")
    p_pt_ab.add_argument(
        "--sft-mode",
        choices=("T_T_F_F", "T_F_F_F", "F_T_F_F", "F_F_F_F"),
        default="T_T_F_F",
        help="Resolved SFT thinking mode (default: T_T_F_F)",
    )
    p_pt_ab.add_argument("--sft-thinking-budget", type=_parse_optional_budget_str, default=None)
    p_pt_ab.add_argument("--lane3-thinking-budget", type=_parse_optional_budget_str, default=None)
    p_pt_ab.add_argument("--lane5-enable-thinking", action="store_true")
    p_pt_ab.add_argument("--lane5-candidates", type=int, default=None)
    p_pt_ab.add_argument("--max-wall-hours", type=float, default=MAX_LANE4_WALL_HOURS)
    p_pt_ab.add_argument("--min-gain-pp", type=float, default=2.0)
    p_pt_ab.add_argument("--max-regression-pp", type=float, default=2.0)
    p_pt_ab.add_argument("--max-per-class-regression-pp", type=float, default=7.0)
    p_pt_ab.add_argument("--prefer-capped-thinking", action="store_true")
    p_pt_ab.add_argument("--num-gpus", type=int, default=4)
    p_pt_ab.add_argument("--snapshot-config", type=Path)
    p_pt_ab.add_argument("--active-params", type=fast_runner._parse_positive_active_params, default=None)
    p_pt_ab.add_argument("--out", type=Path)

    # Subcommand 4: mandatory 2-min 1,000-doc Lane 4 COMPLEMENT pilot sizing & <=22.0h wall-clock gate
    p_pilot = sub.add_parser(
        "complement-pilot",
        help="Evaluate 1,000-doc Lane 4 COMPLEMENT live pilot, compute dynamic N_draw, and decide enable_lane4",
    )
    p_pilot.add_argument("--prefill-tok-s", type=float, required=True, help="Measured aggregate cluster prefill tok/s")
    p_pilot.add_argument("--decode-tok-s", type=float, required=True, help="Measured aggregate cluster decode tok/s")
    p_pilot.add_argument("--mean-bpe", type=float, required=True, help="Mean nanochat BPE/doc of clean COMPLEMENT pool")
    p_pilot.add_argument("--pilot-receipt", type=Path, help="Live 1,000-doc pilot qwen-selection-v1 receipt JSONL")
    p_pilot.add_argument("--p-drop-pilot", type=float, help="Measured pilot reject+abstain fraction (overrides receipt if set)")
    p_pilot.add_argument("--avg-prompt-tokens", type=int, help="Override mean Lane 4 prompt tokens/call")
    p_pilot.add_argument(
        "--sft-mode",
        choices=("T_T_F_F", "T_F_F_F", "F_T_F_F", "F_F_F_F"),
        default="T_T_F_F",
        help="SFT/PT thinking mode to gate against <=22.0h wall cap (default worst-case T_T_F_F)",
    )
    p_pilot.add_argument("--lane5-enable-thinking", action="store_true", help="Gate 5-lane wall cap with Lane 5 enable_thinking=True")
    p_pilot.add_argument("--lane5-candidates", type=int, help="Override Lane 5 candidate count")
    p_pilot.add_argument("--lane5-avg-prompt-tokens", type=int, default=V8P1_METAMATH_AVG_PROMPT_TOKENS, help="Override mean Lane 5 prompt tokens/call")
    p_pilot.add_argument("--no-lane5", action="store_true", help="Exclude Lane 5 from <=22.0h wall-clock gate (4-lane only)")
    p_pilot.add_argument("--max-wall-hours", type=float, default=MAX_LANE4_WALL_HOURS)
    p_pilot.add_argument("--num-gpus", type=int, default=4)
    p_pilot.add_argument("--sft-thinking-budget", type=_parse_optional_budget_str, default=None)
    p_pilot.add_argument("--lane3-thinking-budget", type=_parse_optional_budget_str, default=None)
    p_pilot.add_argument("--lane4-thinking-budget", type=_parse_optional_budget_str, default=None)
    p_pilot.add_argument("--snapshot-config", type=Path)
    p_pilot.add_argument("--active-params", type=fast_runner._parse_positive_active_params, default=None)
    p_pilot.add_argument("--out", type=Path)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "sweep":
            if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", args.checkpoint):
                raise ValueError("--checkpoint must be an explicit namespace/model identifier")
            if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
                raise ValueError("--revision must be an exact 40-character lowercase hex digest")
            default_eps = fast_runner.parse_endpoints(args.endpoint, args.endpoints)
            if args.sweep:
                points = [parse_sweep_spec(spec, default_eps) for spec in args.sweep]
            else:
                points = [
                    SweepPoint("baseline_c128", tuple(default_eps), concurrency=128),
                    SweepPoint("high_c256", tuple(default_eps), concurrency=256),
                    SweepPoint("high_c512", tuple(default_eps), concurrency=512),
                ]
            bench = json.loads(args.benchmark.read_text(encoding="utf-8")) if args.benchmark else None
            report = run_micro_benchmark(
                lane=args.lane,
                queue_path=args.queue,
                sweep_points=points,
                checkpoint=args.checkpoint,
                revision=args.revision,
                benchmark=bench,
                work_dir=args.work_dir,
                num_gpus=args.num_gpus,
                wall_seconds=args.wall_seconds,
                request_timeout_seconds=args.request_timeout_seconds,
                snapshot_config_path=args.snapshot_config,
                active_params=args.active_params,
                min_verdict_agreement=float(args.min_verdict_agreement),
                trust_remote_code=bool(args.trust_remote_code),
                thinking_kwarg_mode=str(args.thinking_kwarg_mode),
                reasoning_effort_true=str(args.reasoning_effort_true),
                reasoning_effort_false=str(args.reasoning_effort_false),
                thinking_budget_mode=str(args.thinking_budget_mode),
                allow_model_dir_root=bool(args.allow_model_dir_root),
                runner_python=args.runner_python,
            )
        elif args.command == "sft-ab-gate":
            bench = json.loads(args.benchmark.read_text(encoding="utf-8"))
            _, f_usage, f_report = _load_replies_and_evaluate(
                args.lane,
                args.false_receipt,
                bench,
                active_params=args.active_params,
                snapshot_config_path=args.snapshot_config,
            )
            _, t_usage, t_report = _load_replies_and_evaluate(
                args.lane,
                args.true_receipt,
                bench,
                active_params=args.active_params,
                snapshot_config_path=args.snapshot_config,
            )
            assert f_report is not None and t_report is not None
            gate = evaluate_sft_thinking_ab_gate(
                args.lane, f_report, t_report, max_delta_pp=args.max_delta_pp
            )
            report = {
                "schema": BENCHMARK_SCHEMA,
                "command": "sft-ab-gate",
                "gate": gate,
                "false_arm_usage": f_usage,
                "true_arm_usage": t_usage,
                "false_arm_report": f_report,
                "true_arm_report": t_report,
            }
        elif args.command == "pt-ab-gate":
            if args.active_params is not None:
                ap = int(args.active_params)
                src = "explicit_caller"
            elif args.snapshot_config is not None:
                info = load_active_params_from_snapshot_config(args.snapshot_config)
                ap = int(info["active_params"])
                src = str(info["source"])
            else:
                ap = REFERENCE_PRE_RUN_ACTIVE_PARAMS_QWEN4_35B_A3B
                src = "pre_run_reference_estimate"
            bench = json.loads(args.benchmark.read_text(encoding="utf-8"))
            _, f_usage, f_report = _load_replies_and_evaluate(
                args.lane,
                args.false_receipt,
                bench,
                active_params=args.active_params,
                snapshot_config_path=args.snapshot_config,
            )
            _, c_usage, c_report = _load_replies_and_evaluate(
                args.lane,
                args.capped_receipt,
                bench,
                active_params=args.active_params,
                snapshot_config_path=args.snapshot_config,
            )
            assert f_report is not None and c_report is not None
            gate = evaluate_pt_thinking_ab_gate(
                args.lane,
                f_report,
                c_report,
                thinking_budget=args.thinking_budget,
                measured_prefill_tok_s_total=args.prefill_tok_s,
                measured_decode_tok_s_total=args.decode_tok_s,
                sft_thinking_mode=args.sft_mode,
                sft_thinking_budget=args.sft_thinking_budget,
                lane3_thinking_budget=args.lane3_thinking_budget,
                lane5_enable_thinking=bool(args.lane5_enable_thinking),
                lane5_candidates=args.lane5_candidates,
                max_wall_hours=args.max_wall_hours,
                min_gain_pp=args.min_gain_pp,
                max_regression_pp=args.max_regression_pp,
                max_per_class_regression_pp=args.max_per_class_regression_pp,
                prefer_capped_thinking=bool(args.prefer_capped_thinking),
                num_gpus=args.num_gpus,
                active_params=ap,
                active_params_source=src,
            )
            report = {
                "schema": BENCHMARK_SCHEMA,
                "command": "pt-ab-gate",
                "gate": gate,
                "false_arm_usage": f_usage,
                "capped_arm_usage": c_usage,
                "false_arm_report": f_report,
                "capped_arm_report": c_report,
            }
        elif args.command == "complement-pilot":
            if args.active_params is not None:
                ap = int(args.active_params)
                src = "explicit_caller"
            elif args.snapshot_config is not None:
                info = load_active_params_from_snapshot_config(args.snapshot_config)
                ap = int(info["active_params"])
                src = str(info["source"])
            else:
                ap = REFERENCE_PRE_RUN_ACTIVE_PARAMS_QWEN4_35B_A3B
                src = "pre_run_reference_estimate"
            report = {
                "schema": BENCHMARK_SCHEMA,
                "command": "complement-pilot",
                "pilot_decision": evaluate_complement_pilot(
                    measured_prefill_tok_s_total=args.prefill_tok_s,
                    measured_decode_tok_s_total=args.decode_tok_s,
                    mean_doc_bpe=args.mean_bpe,
                    p_drop_pilot=args.p_drop_pilot,
                    pilot_receipt_path=args.pilot_receipt,
                    avg_prompt_tokens=args.avg_prompt_tokens,
                    sft_thinking_mode=args.sft_mode,
                    include_lane5=not args.no_lane5,
                    lane5_enable_thinking=bool(args.lane5_enable_thinking),
                    lane5_candidates=args.lane5_candidates,
                    lane5_avg_prompt_tokens=args.lane5_avg_prompt_tokens,
                    max_wall_hours=args.max_wall_hours,
                    num_gpus=args.num_gpus,
                    active_params=ap,
                    active_params_source=src,
                    sft_thinking_budget=args.sft_thinking_budget,
                    lane3_thinking_budget=args.lane3_thinking_budget,
                    lane4_thinking_budget=args.lane4_thinking_budget,
                ),
            }
        else:
            if args.active_params is not None:
                ap = int(args.active_params)
                src = "explicit_caller"
            elif args.snapshot_config is not None:
                info = load_active_params_from_snapshot_config(args.snapshot_config)
                ap = int(info["active_params"])
                src = str(info["source"])
            else:
                ap = REFERENCE_PRE_RUN_ACTIVE_PARAMS_QWEN4_35B_A3B
                src = "pre_run_reference_estimate"
            report = {
                "schema": BENCHMARK_SCHEMA,
                "command": "project",
                "projection": project_production_run(
                    measured_prefill_tok_s_total=args.prefill_tok_s,
                    measured_decode_tok_s_total=args.decode_tok_s,
                    num_gpus=args.num_gpus,
                    active_params=ap,
                    active_params_source=src,
                    lane4_draw_docs=args.lane4_draw_docs,
                    lane4_avg_prompt_tokens=args.lane4_avg_prompt_tokens,
                    lane5_candidates_think=args.lane5_candidates_think,
                    lane5_avg_prompt_tokens=args.lane5_avg_prompt_tokens,
                    sft_thinking_budget=args.sft_thinking_budget,
                    lane3_thinking_budget=args.lane3_thinking_budget,
                    lane4_thinking_budget=args.lane4_thinking_budget,
                ),
            }
    except (ValueError, fast_runner.WorkerError, OSError) as exc:
        print(f"qwen h100 benchmark: {exc}", file=sys.stderr)
        return 1

    text = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
