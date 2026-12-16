"""Selectors of the two FineMath pretraining tracks, and cost estimates of the Qwen runs.

`select_finemath_checked_prepack` and `select_finemath_complement_prepack` turn Qwen's verdicts
on FineMath documents into an allowlist of `doc_key`s. Admitted documents are taken by tier (high
substance before medium), spread over length buckets and web hosts (each host has a cap on its
share of tokens) until a token target is reached; abstentions can fill the rest when admitted
documents are short. The build allowlist is filled beyond the target (a 1.35x headroom) so that
`prepare_data`, which drops duplicates, contaminated and validation documents, still delivers
the target. The selectors also report how close the selection stays to the candidate pool
(length distribution, host retention). `qwen_prepack_cli compile` calls them.

The `price_*` functions estimate the GPU hours and data FLOPs of scoring the queues, from token
counts and measured throughputs; they plan the runs and select nothing.
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from scripts.data_audit.qwen_finemath_check import (
    FINEMATH_CHECK_SCHEMA,
    parse_finemath_verdict,
)
from scripts.data_audit.qwen_finemath_complement_check import (
    FINEMATH_COMPLEMENT_CHECK_SCHEMA,
    write_finemath_complement_sharded_queues,
)
from scripts.data_audit.qwen_tinygsm_prepack import (
    MAX_H200_GPU_HOURS,
    _total_variation_distance,
)
from scripts.data_audit.reviewed_pretrain import write_pt_allowlist
from scripts.data_audit.reviewed_sft_clean import (
    REFERENCE_PRE_RUN_ACTIVE_PARAMS_QWEN4_35B_A3B,
)

FINEMATH_PREPACK_SCHEMA = "qwen-finemath-prepack-selection-v1"
FINEMATH_COMPLEMENT_PREPACK_SCHEMA = "qwen-finemath-complement-prepack-selection-v1"
TARGET_CHECKED_MATH_TOKENS = (
    458_898_801  # exact 12.0% of 3,824,156,672 PT tokens (7,294 x 512 x 1,024)
)
TARGET_COMPLEMENT_MATH_TOKENS = (
    994_280_735  # exact 26.0% of 3,824,156,672 PT tokens (7,294 x 512 x 1,024)
)
DEFAULT_COMPLEMENT_DRAW_DOCS = 1_600_000
DEFAULT_COMPLEMENT_PILOT_DOCS = 1_000
MAX_COMPLEMENT_WALL_HOURS = 22.0
MAX_SCORED_DOC_TOKENS = 16_384

_HOST_RE = re.compile(r"^[a-z]+://([^/]+)", re.IGNORECASE)


@dataclass(frozen=True)
class FineMathCandidate:
    """Pre-packing FineMath candidate metadata record used for stratified token-budget selection."""

    doc_id: str
    host: str
    token_count: int
    length_bucket: str
    int_score: int
    oversize_unscored: bool = False
    windowed_excerpt: bool = False
    is_known_good: bool = False
    doc_key: str = ""


def extract_host(url: str | None) -> str:
    """Extract a normalized lowercase hostname from `url`, or `'unknown'` when missing."""
    if not url:
        return "unknown"
    m = _HOST_RE.match(url.strip())
    if m:
        return m.group(1).lower()
    return url.strip().split("/")[0].lower() or "unknown"


def length_bucket(token_count: int) -> str:
    """Map a document's BPE token count into its canonical stratification length bucket."""
    if token_count < 600:
        return "short_lt600"
    if token_count < 2000:
        return "med_600_2000"
    if token_count <= MAX_SCORED_DOC_TOKENS:
        return "long_2000_16384"
    return "oversize_gt16384"


def price_finemath_scoring(
    num_scored_docs: int,
    num_check_cases: int,
    *,
    avg_prompt_tokens: int = 1175,
    max_completion_tokens: int = 96,
    expected_completion_tokens: int = 45,
    conservative_mean_completion_tokens: int = 60,
    enable_thinking: bool = False,
    active_params: int = REFERENCE_PRE_RUN_ACTIVE_PARAMS_QWEN4_35B_A3B,
    active_params_source: str = "pre_run_reference_estimate",
    num_gpus: int = 4,
    realistic_prefill_tok_s_per_gpu: float = 15_000.0,
    conservative_prefill_tok_s_per_gpu: float = 5_000.0,
    realistic_decode_tok_s_per_gpu: float = 1500.0,
    conservative_decode_tok_s_per_gpu: float = 500.0,
    fixed_overhead_hours: float = 1.0,
) -> dict[str, Any]:
    """Compute C_data FLOPs and 4xH200 wall-clock/GPU-hour envelope for checked FineMath
    (`enable_thinking=False`)."""
    if num_scored_docs < 0 or num_check_cases < 0 or num_gpus <= 0:
        raise ValueError("invalid scoring counts or GPU count")
    total_calls = num_scored_docs + num_check_cases
    prompt_tokens = total_calls * avg_prompt_tokens
    expected_gen = total_calls * expected_completion_tokens
    conservative_gen = total_calls * conservative_mean_completion_tokens
    max_gen = total_calls * max_completion_tokens

    c_data_expected_flops = 2 * active_params * (prompt_tokens + expected_gen)
    c_data_conservative_flops = 2 * active_params * (prompt_tokens + conservative_gen)
    c_data_upper_flops = 2 * active_params * (prompt_tokens + max_gen)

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
        "avg_prompt_tokens_per_call": avg_prompt_tokens,
        "max_completion_tokens_per_call": max_completion_tokens,
        "expected_completion_tokens_per_call": expected_completion_tokens,
        "conservative_mean_completion_tokens_per_call": conservative_mean_completion_tokens,
        "num_scored_docs": num_scored_docs,
        "num_check_cases": num_check_cases,
        "total_calls": total_calls,
        "prompt_tokens": prompt_tokens,
        "expected_completion_tokens": expected_gen,
        "conservative_completion_tokens": conservative_gen,
        "max_completion_tokens": max_gen,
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


def price_sft_thinking_ab_preflight(
    tinygsm_check_cases: int = 625,
    python_synth_check_cases: int = 391,
    *,
    tinygsm_avg_prompt_tokens: int = 198,
    python_synth_avg_prompt_tokens: int = 660,
    thinking_true_tinygsm_exp_comp: int = 550,
    thinking_true_tinygsm_cons_comp: int = 900,
    thinking_true_py_exp_comp: int = 450,
    thinking_true_py_cons_comp: int = 750,
    thinking_false_exp_comp: int = 45,
    thinking_false_cons_comp: int = 60,
    active_params: int = REFERENCE_PRE_RUN_ACTIVE_PARAMS_QWEN4_35B_A3B,
    num_gpus: int = 4,
    realistic_prefill_tok_s_per_gpu: float = 15_000.0,
    conservative_prefill_tok_s_per_gpu: float = 5_000.0,
    realistic_decode_tok_s_per_gpu: float = 1500.0,
    conservative_decode_tok_s_per_gpu: float = 500.0,
) -> dict[str, Any]:
    """Price the mandatory SFT `enable_thinking=False` vs `True` pre-flight A/B on both frozen check
    suites."""

    def _arm(
        calls: int, prompt_toks: int, exp_gen: int, cons_gen: int, max_gen: int
    ) -> dict[str, Any]:
        """Realistic and conservative GPU hours of one arm of the thinking A/B pre-run."""
        r_h = prompt_toks / (num_gpus * realistic_prefill_tok_s_per_gpu * 3600.0) + exp_gen / (
            num_gpus * realistic_decode_tok_s_per_gpu * 3600.0
        )
        c_h = prompt_toks / (num_gpus * conservative_prefill_tok_s_per_gpu * 3600.0) + cons_gen / (
            num_gpus * conservative_decode_tok_s_per_gpu * 3600.0
        )
        return {
            "calls": calls,
            "prompt_tokens": prompt_toks,
            "expected_completion_tokens": exp_gen,
            "conservative_completion_tokens": cons_gen,
            "max_completion_tokens": max_gen,
            "c_data_expected_flops": 2 * active_params * (prompt_toks + exp_gen),
            "c_data_conservative_flops": 2 * active_params * (prompt_toks + cons_gen),
            "c_data_upper_flops": 2 * active_params * (prompt_toks + max_gen),
            "realistic_wall_hours_exact": r_h,
            "conservative_wall_hours_exact": c_h,
            "realistic_wall_hours": round(r_h, 4),
            "conservative_wall_hours": round(c_h, 4),
        }

    tg_prompt = tinygsm_check_cases * tinygsm_avg_prompt_tokens
    py_prompt = python_synth_check_cases * python_synth_avg_prompt_tokens
    single_pass_prompt = tg_prompt + py_prompt
    total_cases = tinygsm_check_cases + python_synth_check_cases

    tg_false = _arm(
        tinygsm_check_cases,
        tg_prompt,
        tinygsm_check_cases * thinking_false_exp_comp,
        tinygsm_check_cases * thinking_false_cons_comp,
        tinygsm_check_cases * 96,
    )
    py_false = _arm(
        python_synth_check_cases,
        py_prompt,
        python_synth_check_cases * thinking_false_exp_comp,
        python_synth_check_cases * thinking_false_cons_comp,
        python_synth_check_cases * 96,
    )
    tg_true = _arm(
        tinygsm_check_cases,
        tg_prompt,
        tinygsm_check_cases * thinking_true_tinygsm_exp_comp,
        tinygsm_check_cases * thinking_true_tinygsm_cons_comp,
        tinygsm_check_cases * 2048,
    )
    py_true = _arm(
        python_synth_check_cases,
        py_prompt,
        python_synth_check_cases * thinking_true_py_exp_comp,
        python_synth_check_cases * thinking_true_py_cons_comp,
        python_synth_check_cases * 1536,
    )
    false_arm = _arm(
        total_cases,
        single_pass_prompt,
        tg_false["expected_completion_tokens"] + py_false["expected_completion_tokens"],
        tg_false["conservative_completion_tokens"] + py_false["conservative_completion_tokens"],
        tg_false["max_completion_tokens"] + py_false["max_completion_tokens"],
    )
    true_arm = _arm(
        total_cases,
        single_pass_prompt,
        tg_true["expected_completion_tokens"] + py_true["expected_completion_tokens"],
        tg_true["conservative_completion_tokens"] + py_true["conservative_completion_tokens"],
        tg_true["max_completion_tokens"] + py_true["max_completion_tokens"],
    )
    f_real_h = false_arm["realistic_wall_hours_exact"]
    f_cons_h = false_arm["conservative_wall_hours_exact"]
    t_real_h = true_arm["realistic_wall_hours_exact"]
    t_cons_h = true_arm["conservative_wall_hours_exact"]
    tot_real_h = f_real_h + t_real_h
    tot_cons_h = f_cons_h + t_cons_h
    return {
        "tinygsm_check_cases": tinygsm_check_cases,
        "python_synth_check_cases": python_synth_check_cases,
        "total_calls_both_arms": 2 * total_cases,
        "enable_thinking_false_realistic_h200_gpu_hours": round(f_real_h * num_gpus, 2),
        "enable_thinking_false_conservative_h200_gpu_hours": round(f_cons_h * num_gpus, 2),
        "enable_thinking_true_realistic_h200_gpu_hours": round(t_real_h * num_gpus, 2),
        "enable_thinking_true_conservative_h200_gpu_hours": round(t_cons_h * num_gpus, 2),
        "realistic_wall_hours_exact": tot_real_h,
        "conservative_wall_hours_exact": tot_cons_h,
        "realistic_wall_hours": round(tot_real_h, 4),
        "realistic_h200_gpu_hours": round(tot_real_h * num_gpus, 2),
        "conservative_wall_hours": round(tot_cons_h, 4),
        "conservative_wall_minutes": round(tot_cons_h * 60.0, 1),
        "conservative_h200_gpu_hours": round(tot_cons_h * num_gpus, 2),
        "pct_of_96h_cap_conservative": round(
            100.0 * (tot_cons_h * num_gpus) / MAX_H200_GPU_HOURS, 2
        ),
        "c_data_expected_flops": false_arm["c_data_expected_flops"]
        + true_arm["c_data_expected_flops"],
        "c_data_conservative_flops": false_arm["c_data_conservative_flops"]
        + true_arm["c_data_conservative_flops"],
        "c_data_upper_flops": false_arm["c_data_upper_flops"] + true_arm["c_data_upper_flops"],
        "false_arm": false_arm,
        "true_arm": true_arm,
        "tinygsm_false_arm": tg_false,
        "tinygsm_true_arm": tg_true,
        "python_synth_false_arm": py_false,
        "python_synth_true_arm": py_true,
        "decision_rule": (
            "Run both frozen SFT check suites under enable_thinking=False and enable_thinking=True "
            "FIRST on 4xH200s. "
            "Adopt enable_thinking=False for a lane iff it passes EVERY point & CP95 bound AND "
            "stays within <=2.0 pp "
            "of enable_thinking=True on every TPR/FPR channel; otherwise run that lane in budgeted "
            "enable_thinking=True."
        ),
    }


def price_combined_qwen_budget(
    tinygsm_price: dict[str, Any],
    finemath_price: dict[str, Any],
    *,
    shared_setup_credit_hours: float = 1.0,
    num_gpus: int = 4,
) -> dict[str, Any]:
    """Combine TinyGSM + FineMath Qwen budgets and verify <= 96 H200 GPU-hours."""
    tg_r = float(
        tinygsm_price.get("realistic_wall_hours_exact", tinygsm_price["realistic_wall_hours"])
    )
    fm_r = float(
        finemath_price.get("realistic_wall_hours_exact", finemath_price["realistic_wall_hours"])
    )
    tg_c = float(
        tinygsm_price.get("conservative_wall_hours_exact", tinygsm_price["conservative_wall_hours"])
    )
    fm_c = float(
        finemath_price.get(
            "conservative_wall_hours_exact", finemath_price["conservative_wall_hours"]
        )
    )
    real_wall = max(0.0, tg_r + fm_r - shared_setup_credit_hours)
    cons_wall = max(0.0, tg_c + fm_c - shared_setup_credit_hours)
    return {
        "combined_calls": tinygsm_price["total_calls"] + finemath_price["total_calls"],
        "combined_c_data_expected_flops": tinygsm_price["c_data_expected_flops"]
        + finemath_price["c_data_expected_flops"],
        "combined_c_data_upper_flops": tinygsm_price["c_data_upper_flops"]
        + finemath_price["c_data_upper_flops"],
        "realistic_wall_hours_exact": real_wall,
        "conservative_wall_hours_exact": cons_wall,
        "realistic_wall_hours": round(real_wall, 2),
        "realistic_h200_gpu_hours": round(real_wall * num_gpus, 2),
        "conservative_wall_hours": round(cons_wall, 2),
        "conservative_h200_gpu_hours": round(cons_wall * num_gpus, 2),
        "within_96_h200_gpu_hours_realistic": real_wall * num_gpus <= MAX_H200_GPU_HOURS,
        "within_96_h200_gpu_hours_conservative": cons_wall * num_gpus <= MAX_H200_GPU_HOURS,
    }


def price_three_lane_qwen_budget(
    tinygsm_price: dict[str, Any],
    python_synth_price: dict[str, Any],
    finemath_price: dict[str, Any],
    *,
    sft_ab_preflight_price: dict[str, Any] | None = None,
    shared_setup_credit_hours: float = 2.0,
    num_gpus: int = 4,
) -> dict[str, Any]:
    """Combine all 3 Qwen lanes (TinyGSM + Python-Synth + FineMath) + per-lane incremental SFT A/B
    arm.

    Because `tinygsm_price` and `python_synth_price` already include the check-suite calls for their
    executed `enable_thinking` mode, each SFT lane adds ONLY its *alternate* A/B arm across all 4
    mode combinations (`T/T`, `T/F`, `F/T`, `F/F`), guaranteeing zero double-counting, exact integer
    FLOP == 2 * active_params * tokens parity, and exact unrounded wall/GPU-hour summation.
    """
    ab_real = ab_cons = 0.0
    ab_calls = ab_prompt = ab_exp_gen = ab_cons_gen = ab_max_gen = 0
    ab_exp_flops = ab_cons_flops = ab_upper_flops = 0
    ab_incremental_arm = "none"
    ab_flops_by_lane: dict[str, dict[str, int]] = {
        "tinygsm": {"expected": 0, "conservative": 0, "upper": 0},
        "python_synth": {"expected": 0, "conservative": 0, "upper": 0},
    }
    if sft_ab_preflight_price is not None:
        tg_think = bool(tinygsm_price.get("enable_thinking", True))
        py_think = bool(python_synth_price.get("enable_thinking", True))
        has_per_lane = all(
            isinstance(sft_ab_preflight_price.get(k), dict)
            for k in (
                "tinygsm_false_arm",
                "tinygsm_true_arm",
                "python_synth_false_arm",
                "python_synth_true_arm",
            )
        )
        if has_per_lane:
            tg_arm = sft_ab_preflight_price["tinygsm_false_arm" if tg_think else "tinygsm_true_arm"]
            py_arm = sft_ab_preflight_price[
                "python_synth_false_arm" if py_think else "python_synth_true_arm"
            ]
            if tg_think and py_think:
                ab_incremental_arm = "enable_thinking_false_only"
            elif (not tg_think) and (not py_think):
                ab_incremental_arm = "enable_thinking_true_only"
            elif tg_think and (not py_think):
                ab_incremental_arm = "tinygsm_false_and_python_synth_true"
            else:
                ab_incremental_arm = "tinygsm_true_and_python_synth_false"
            ab_calls = int(tg_arm["calls"]) + int(py_arm["calls"])
            ab_prompt = int(tg_arm["prompt_tokens"]) + int(py_arm["prompt_tokens"])
            ab_exp_gen = int(tg_arm["expected_completion_tokens"]) + int(
                py_arm["expected_completion_tokens"]
            )
            ab_cons_gen = int(tg_arm["conservative_completion_tokens"]) + int(
                py_arm["conservative_completion_tokens"]
            )
            ab_max_gen = int(tg_arm["max_completion_tokens"]) + int(py_arm["max_completion_tokens"])
            ab_exp_flops = int(tg_arm["c_data_expected_flops"]) + int(
                py_arm["c_data_expected_flops"]
            )
            ab_cons_flops = int(tg_arm["c_data_conservative_flops"]) + int(
                py_arm["c_data_conservative_flops"]
            )
            ab_upper_flops = int(tg_arm["c_data_upper_flops"]) + int(py_arm["c_data_upper_flops"])
            ab_real = float(
                tg_arm.get("realistic_wall_hours_exact", tg_arm["realistic_wall_hours"])
            ) + float(py_arm.get("realistic_wall_hours_exact", py_arm["realistic_wall_hours"]))
            ab_cons = float(
                tg_arm.get("conservative_wall_hours_exact", tg_arm["conservative_wall_hours"])
            ) + float(
                py_arm.get("conservative_wall_hours_exact", py_arm["conservative_wall_hours"])
            )
            ab_flops_by_lane = {
                "tinygsm": {
                    "expected": int(tg_arm["c_data_expected_flops"]),
                    "conservative": int(tg_arm["c_data_conservative_flops"]),
                    "upper": int(tg_arm["c_data_upper_flops"]),
                },
                "python_synth": {
                    "expected": int(py_arm["c_data_expected_flops"]),
                    "conservative": int(py_arm["c_data_conservative_flops"]),
                    "upper": int(py_arm["c_data_upper_flops"]),
                },
            }
        else:
            # Legacy fallback for custom dicts lacking per-lane keys
            if tg_think and py_think and isinstance(sft_ab_preflight_price.get("false_arm"), dict):
                arm = sft_ab_preflight_price["false_arm"]
                ab_incremental_arm = "enable_thinking_false_only"
            elif (
                (not tg_think)
                and (not py_think)
                and isinstance(sft_ab_preflight_price.get("true_arm"), dict)
            ):
                arm = sft_ab_preflight_price["true_arm"]
                ab_incremental_arm = "enable_thinking_true_only"
            else:
                raise ValueError(
                    "Mixed-mode SFT pricing requires per-lane arms from "
                    "price_sft_thinking_ab_preflight"
                )
            ab_calls = int(arm["calls"])
            ab_prompt = int(arm["prompt_tokens"])
            ab_exp_gen = int(arm["expected_completion_tokens"])
            ab_cons_gen = int(arm["conservative_completion_tokens"])
            ab_max_gen = int(arm["max_completion_tokens"])
            ab_exp_flops = int(arm["c_data_expected_flops"])
            ab_cons_flops = int(arm["c_data_conservative_flops"])
            ab_upper_flops = int(arm["c_data_upper_flops"])
            ab_real = float(arm.get("realistic_wall_hours_exact", arm["realistic_wall_hours"]))
            ab_cons = float(
                arm.get("conservative_wall_hours_exact", arm["conservative_wall_hours"])
            )

    tg_r = float(
        tinygsm_price.get("realistic_wall_hours_exact", tinygsm_price["realistic_wall_hours"])
    )
    py_r = float(
        python_synth_price.get(
            "realistic_wall_hours_exact", python_synth_price["realistic_wall_hours"]
        )
    )
    fm_r = float(
        finemath_price.get("realistic_wall_hours_exact", finemath_price["realistic_wall_hours"])
    )
    tg_c = float(
        tinygsm_price.get("conservative_wall_hours_exact", tinygsm_price["conservative_wall_hours"])
    )
    py_c = float(
        python_synth_price.get(
            "conservative_wall_hours_exact", python_synth_price["conservative_wall_hours"]
        )
    )
    fm_c = float(
        finemath_price.get(
            "conservative_wall_hours_exact", finemath_price["conservative_wall_hours"]
        )
    )

    real_wall = max(0.0, tg_r + py_r + fm_r + ab_real - shared_setup_credit_hours)
    cons_wall = max(0.0, tg_c + py_c + fm_c + ab_cons - shared_setup_credit_hours)
    cons_gpu_h_exact = cons_wall * num_gpus
    real_gpu_h_exact = real_wall * num_gpus
    cons_gpu_h = round(cons_gpu_h_exact, 2)
    real_gpu_h = round(real_gpu_h_exact, 2)
    return {
        "lanes": ["tinygsm", "python_synth", "finemath_checked_arithmetic"],
        "includes_sft_thinking_ab_preflight": sft_ab_preflight_price is not None,
        "sft_ab_incremental_arm": ab_incremental_arm,
        "sft_ab_incremental_expected_flops": ab_exp_flops,
        "sft_ab_incremental_flops_by_lane": ab_flops_by_lane,
        "combined_calls": (
            tinygsm_price["total_calls"]
            + python_synth_price["total_calls"]
            + finemath_price["total_calls"]
            + ab_calls
        ),
        "combined_prompt_tokens": (
            tinygsm_price["prompt_tokens"]
            + python_synth_price["prompt_tokens"]
            + finemath_price["prompt_tokens"]
            + ab_prompt
        ),
        "combined_expected_completion_tokens": (
            tinygsm_price["expected_completion_tokens"]
            + python_synth_price["expected_completion_tokens"]
            + finemath_price["expected_completion_tokens"]
            + ab_exp_gen
        ),
        "combined_conservative_completion_tokens": (
            tinygsm_price["conservative_completion_tokens"]
            + python_synth_price["conservative_completion_tokens"]
            + finemath_price["conservative_completion_tokens"]
            + ab_cons_gen
        ),
        "combined_max_completion_tokens": (
            tinygsm_price["max_completion_tokens"]
            + python_synth_price["max_completion_tokens"]
            + finemath_price["max_completion_tokens"]
            + ab_max_gen
        ),
        "combined_c_data_expected_flops": (
            tinygsm_price["c_data_expected_flops"]
            + python_synth_price["c_data_expected_flops"]
            + finemath_price["c_data_expected_flops"]
            + ab_exp_flops
        ),
        "combined_c_data_conservative_flops": (
            tinygsm_price["c_data_conservative_flops"]
            + python_synth_price["c_data_conservative_flops"]
            + finemath_price["c_data_conservative_flops"]
            + ab_cons_flops
        ),
        "combined_c_data_upper_flops": (
            tinygsm_price["c_data_upper_flops"]
            + python_synth_price["c_data_upper_flops"]
            + finemath_price["c_data_upper_flops"]
            + ab_upper_flops
        ),
        "realistic_wall_hours_exact": real_wall,
        "conservative_wall_hours_exact": cons_wall,
        "realistic_wall_hours": round(real_wall, 2),
        "realistic_h200_gpu_hours": real_gpu_h,
        "conservative_wall_hours": round(cons_wall, 2),
        "conservative_h200_gpu_hours": cons_gpu_h,
        "pct_of_96h_cap_realistic": round(100.0 * real_gpu_h_exact / MAX_H200_GPU_HOURS, 1),
        "pct_of_96h_cap_conservative": round(100.0 * cons_gpu_h_exact / MAX_H200_GPU_HOURS, 1),
        "within_96_h200_gpu_hours_realistic": real_gpu_h_exact <= MAX_H200_GPU_HOURS,
        "within_96_h200_gpu_hours_conservative": cons_gpu_h_exact <= MAX_H200_GPU_HOURS,
    }


def price_four_lane_qwen_budget(
    tinygsm_price: dict[str, Any],
    python_synth_price: dict[str, Any],
    finemath_checked_price: dict[str, Any],
    finemath_complement_price: dict[str, Any],
    *,
    sft_ab_preflight_price: dict[str, Any] | None = None,
    shared_setup_credit_hours: float = 3.0,
    num_gpus: int = 4,
    max_wall_hours: float = MAX_COMPLEMENT_WALL_HOURS,
) -> dict[str, Any]:
    """Combine all 4 Qwen lanes (TinyGSM + Python-Synth + FineMath CHECKED + FineMath COMPLEMENT) +
    SFT A/B.

    Preserves exact unrounded wall/GPU-hour summation, zero check-arm double-counting, and exact
    integer `2 * active_params * tokens` FLOP parity across all 4 `(T/T, T/F, F/T, F/F)` SFT modes.
    """
    three = price_three_lane_qwen_budget(
        tinygsm_price,
        python_synth_price,
        finemath_checked_price,
        sft_ab_preflight_price=sft_ab_preflight_price,
        shared_setup_credit_hours=0.0,
        num_gpus=num_gpus,
    )
    l4_r = float(
        finemath_complement_price.get(
            "realistic_wall_hours_exact", finemath_complement_price["realistic_wall_hours"]
        )
    )
    l4_c = float(
        finemath_complement_price.get(
            "conservative_wall_hours_exact", finemath_complement_price["conservative_wall_hours"]
        )
    )
    real_wall = max(0.0, three["realistic_wall_hours_exact"] + l4_r - shared_setup_credit_hours)
    cons_wall = max(0.0, three["conservative_wall_hours_exact"] + l4_c - shared_setup_credit_hours)
    real_gpu_h_exact = real_wall * num_gpus
    cons_gpu_h_exact = cons_wall * num_gpus
    return {
        "lanes": [
            "tinygsm",
            "python_synth",
            "finemath_checked_arithmetic",
            "finemath_complement",
        ],
        "includes_sft_thinking_ab_preflight": three["includes_sft_thinking_ab_preflight"],
        "sft_ab_incremental_arm": three["sft_ab_incremental_arm"],
        "sft_ab_incremental_expected_flops": three["sft_ab_incremental_expected_flops"],
        "sft_ab_incremental_flops_by_lane": three["sft_ab_incremental_flops_by_lane"],
        "combined_calls": three["combined_calls"] + finemath_complement_price["total_calls"],
        "combined_prompt_tokens": (
            three["combined_prompt_tokens"] + finemath_complement_price["prompt_tokens"]
        ),
        "combined_expected_completion_tokens": (
            three["combined_expected_completion_tokens"]
            + finemath_complement_price["expected_completion_tokens"]
        ),
        "combined_conservative_completion_tokens": (
            three["combined_conservative_completion_tokens"]
            + finemath_complement_price["conservative_completion_tokens"]
        ),
        "combined_max_completion_tokens": (
            three["combined_max_completion_tokens"]
            + finemath_complement_price["max_completion_tokens"]
        ),
        "combined_c_data_expected_flops": (
            three["combined_c_data_expected_flops"]
            + finemath_complement_price["c_data_expected_flops"]
        ),
        "combined_c_data_conservative_flops": (
            three["combined_c_data_conservative_flops"]
            + finemath_complement_price["c_data_conservative_flops"]
        ),
        "combined_c_data_upper_flops": (
            three["combined_c_data_upper_flops"] + finemath_complement_price["c_data_upper_flops"]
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


def _compute_host_cap_shares(
    hosts: set[str],
    base_host_toks: Counter,
    base_toks: int,
    *,
    max_host_share_floor: float,
    max_host_multiplier: float,
    max_host_share_ceiling: float,
) -> dict[str, float]:
    """Compute per-host maximum token share caps relative to the uniform baseline."""
    cap_shares: dict[str, float] = {}
    denom = max(1, base_toks)
    for host in hosts:
        base_share = base_host_toks[host] / denom
        if base_share >= max_host_share_ceiling:
            cap_share = base_share + 0.01
        else:
            cap_share = min(
                max_host_share_ceiling, max(max_host_share_floor, max_host_multiplier * base_share)
            )
        cap_shares[host] = cap_share
    return cap_shares


class _SelectionState:
    """Mutable selection accumulator enforcing per-host token caps and host-diverse fills."""

    __slots__ = (
        "backfill_abstain_toks",
        "docs",
        "host_caps",
        "host_toks",
        "ids",
        "len_toks",
        "toks",
    )

    def __init__(
        self,
        host_caps: dict[str, int],
        *,
        seed_docs: Sequence[FineMathCandidate] = (),
        seed_ids: set[str] | None = None,
        seed_host_toks: Counter | None = None,
        seed_len_toks: Counter | None = None,
        seed_toks: int = 0,
    ) -> None:
        """Start a selection with per-host token caps, optionally seeded with documents."""
        self.host_caps = host_caps
        self.docs: list[FineMathCandidate] = list(seed_docs)
        self.ids: set[str] = set(seed_ids) if seed_ids is not None else set()
        self.host_toks: Counter = (
            Counter(seed_host_toks) if seed_host_toks is not None else Counter()
        )
        self.len_toks: Counter = Counter(seed_len_toks) if seed_len_toks is not None else Counter()
        self.toks = seed_toks
        self.backfill_abstain_toks = 0

    def add(self, cand: FineMathCandidate, *, is_abstain: bool = False) -> None:
        """Add one document and update the token counts per host and per length."""
        self.docs.append(cand)
        self.ids.add(cand.doc_id)
        self.host_toks[cand.host] += cand.token_count
        self.len_toks[cand.length_bucket] += cand.token_count
        self.toks += cand.token_count
        if is_abstain:
            self.backfill_abstain_toks += cand.token_count

    def try_fill(
        self,
        pool: list[FineMathCandidate],
        bucket_budget: int,
        *,
        is_abstain: bool = False,
        unseen_hosts_only: bool = False,
        global_limit: int | None = None,
    ) -> int:
        """Add pool documents within the bucket budget and host caps; return tokens added."""
        added = 0
        for c in pool:
            if added >= bucket_budget:
                break
            if global_limit is not None and self.toks >= global_limit:
                break
            if c.doc_id in self.ids:
                continue
            if unseen_hosts_only and c.host in self.host_toks:
                continue
            if self.host_toks[c.host] + c.token_count > self.host_caps[c.host]:
                continue
            self.add(c, is_abstain=is_abstain)
            added += c.token_count
        return added

    def fill_host_diverse(
        self,
        pool: list[FineMathCandidate],
        budget: int,
        *,
        is_abstain: bool = False,
        global_limit: int | None = None,
    ) -> int:
        """Fill from unseen hosts first, then from any host; return tokens added."""
        got_local = self.try_fill(
            pool,
            budget,
            is_abstain=is_abstain,
            unseen_hosts_only=True,
            global_limit=global_limit,
        )
        if got_local < budget and (global_limit is None or self.toks < global_limit):
            got_local += self.try_fill(
                pool,
                budget - got_local,
                is_abstain=is_abstain,
                unseen_hosts_only=False,
                global_limit=global_limit,
            )
        return got_local


def _balanced_bucket_topoff(
    state: _SelectionState,
    *,
    target_toks: int,
    base_len_toks: Counter,
    high_by_bucket: dict[str, list[FineMathCandidate]],
    med_by_bucket: dict[str, list[FineMathCandidate]],
) -> None:
    """Top off `state` up to `target_toks` by picking the lowest fill-ratio bucket (`high` before
    `medium`)."""
    if state.toks < target_toks:
        buckets_sorted = sorted(base_len_toks.keys())
        tier_pools = (high_by_bucket, med_by_bucket)
        unseen_ptrs = [dict.fromkeys(buckets_sorted, 0) for _ in tier_pools]
        any_ptrs = [dict.fromkeys(buckets_sorted, 0) for _ in tier_pools]

        def _peek_feasible(t_idx: int, bucket: str, unseen_only: bool) -> FineMathCandidate | None:
            """Next document of a tier and length bucket that still fits its host cap."""
            pool = tier_pools[t_idx][bucket]
            ptrs = unseen_ptrs[t_idx] if unseen_only else any_ptrs[t_idx]
            p = ptrs[bucket]
            n_pool = len(pool)
            while p < n_pool:
                c = pool[p]
                if c.doc_id in state.ids or (
                    state.host_toks[c.host] + c.token_count > state.host_caps[c.host]
                ):
                    p += 1
                    continue
                if unseen_only and c.host in state.host_toks:
                    p += 1
                    continue
                ptrs[bucket] = p
                return c
            ptrs[bucket] = n_pool
            return None

        while state.toks < target_toks:
            chosen: FineMathCandidate | None = None
            for t_idx in range(len(tier_pools)):
                best_key: tuple[float, str] | None = None
                best_cand: FineMathCandidate | None = None
                for b in buckets_sorted:
                    cand = _peek_feasible(t_idx, b, unseen_only=True)
                    if cand is None:
                        cand = _peek_feasible(t_idx, b, unseen_only=False)
                    if cand is None:
                        continue
                    ratio = state.len_toks[b] / max(1, base_len_toks[b])
                    k = (ratio, b)
                    if best_key is None or k < best_key:
                        best_key = k
                        best_cand = cand
                if best_cand is not None:
                    chosen = best_cand
                    break
            if chosen is None:
                break
            state.add(chosen)

    if state.toks < target_toks:
        extra_buckets = sorted((set(high_by_bucket) | set(med_by_bucket)) - set(base_len_toks))
        for b in extra_buckets:
            if state.toks >= target_toks:
                break
            state.fill_host_diverse(
                high_by_bucket[b], target_toks - state.toks, global_limit=target_toks
            )
            if state.toks < target_toks:
                state.fill_host_diverse(
                    med_by_bucket[b], target_toks - state.toks, global_limit=target_toks
                )


def _solve_adaptive_build_allowlist(
    sel_state: _SelectionState,
    *,
    base_toks: int,
    base_len_toks: Counter,
    high_by_bucket: dict[str, list[FineMathCandidate]],
    med_by_bucket: dict[str, list[FineMathCandidate]],
    unscored_oversize: list[FineMathCandidate],
    host_cap_shares: dict[str, float],
    target_tokens: int,
    build_target_tokens: int,
    min_zero_wrap_tokens: int,
    max_length_tvd: float,
) -> tuple[_SelectionState, int, float]:
    """Solve fixed-point host-capped stratified zero-wrap build allowlist with adaptive TVD
    pullback."""
    admitted_host_toks: Counter = Counter(sel_state.host_toks)
    for b_map in (high_by_bucket, med_by_bucket):
        for pool in b_map.values():
            for c in pool:
                if c.doc_id not in sel_state.ids:
                    admitted_host_toks[c.host] += c.token_count
    total_admitted_tokens = sum(admitted_host_toks.values())

    def _fill_stratified_build(cap_scale: int, target_fill_tokens: int) -> _SelectionState:
        """Fill the build allowlist by tier and length with host caps scaled to `cap_scale`."""
        caps: dict[str, int] = {
            host: max(sel_state.host_toks[host], math.floor(cap_share * cap_scale))
            for host, cap_share in host_cap_shares.items()
        }
        b_state = _SelectionState(
            caps,
            seed_docs=sel_state.docs,
            seed_ids=sel_state.ids,
            seed_host_toks=sel_state.host_toks,
            seed_len_toks=sel_state.len_toks,
            seed_toks=sel_state.toks,
        )
        # Pass B1: stratified fill proportional to baseline length shares (`high` before `medium`,
        # unseen hosts first)
        for bucket in sorted(base_len_toks.keys()):
            b_quota = round(target_fill_tokens * (base_len_toks[bucket] / max(1, base_toks)))
            extra_need = max(0, b_quota - b_state.len_toks[bucket])
            if extra_need <= 0:
                continue
            got = b_state.fill_host_diverse(high_by_bucket[bucket], extra_need)
            if got < extra_need:
                got += b_state.fill_host_diverse(med_by_bucket[bucket], extra_need - got)
            if bucket == "oversize_gt16384" and got < extra_need and unscored_oversize:
                b_state.fill_host_diverse(unscored_oversize, extra_need - got)

        # Pass B2: if proportional fill fell short of 1.25x zero-wrap floor, top off balanced to
        # `min_zero_wrap_tokens`.
        _balanced_bucket_topoff(
            b_state,
            target_toks=min_zero_wrap_tokens,
            base_len_toks=base_len_toks,
            high_by_bucket=high_by_bucket,
            med_by_bucket=med_by_bucket,
        )
        return b_state

    def _solve_fixed_point_build(target_fill_tokens: int) -> _SelectionState:
        """Find the host-cap scale at which the capped allowlist reaches its token target."""
        cap_scale = min(target_fill_tokens, max(target_tokens, total_admitted_tokens))
        for _ in range(16):
            capped_total = sum(
                max(sel_state.host_toks[h], min(toks, math.floor(host_cap_shares[h] * cap_scale)))
                for h, toks in admitted_host_toks.items()
            )
            next_scale = min(target_fill_tokens, max(target_tokens, capped_total))
            if next_scale >= cap_scale:
                break
            cap_scale = next_scale
        res = _fill_stratified_build(cap_scale, target_fill_tokens)
        for _ in range(8):
            next_cap_scale = min(cap_scale, max(target_tokens, res.toks))
            if next_cap_scale >= cap_scale:
                break
            cap_scale = next_cap_scale
            res = _fill_stratified_build(cap_scale, target_fill_tokens)
        return res

    effective_build_target = build_target_tokens
    build_state = _solve_fixed_point_build(build_target_tokens)
    build_len_tvd = _total_variation_distance(base_len_toks, build_state.len_toks)

    # Adaptive quota pullback: if a supply-limited bucket caused `build_target_tokens` (> 1.25x) to
    # over-fill surplus buckets past `max_length_tvd`, smoothly pull `effective_build_target` down
    # toward `min_zero_wrap_tokens` (1.25x) to recover the highest-headroom stratified allowlist
    # that satisfies BOTH `headroom >= 1.25` AND `length_tvd_vs_baseline <= max_length_tvd`.
    if (
        build_state.toks > min_zero_wrap_tokens
        and build_len_tvd > max_length_tvd
        and build_target_tokens > min_zero_wrap_tokens
    ):
        floor_res = _solve_fixed_point_build(min_zero_wrap_tokens)
        floor_tvd = _total_variation_distance(base_len_toks, floor_res.len_toks)
        if floor_res.toks >= min_zero_wrap_tokens and floor_tvd <= max_length_tvd:
            lo = min_zero_wrap_tokens
            hi = build_target_tokens
            best_res = floor_res
            best_target = min_zero_wrap_tokens
            for _ in range(6):
                mid = (lo + hi) // 2
                if mid <= lo or mid >= hi:
                    break
                mid_res = _solve_fixed_point_build(mid)
                mid_tvd = _total_variation_distance(base_len_toks, mid_res.len_toks)
                if mid_res.toks >= min_zero_wrap_tokens and mid_tvd <= max_length_tvd:
                    best_res = mid_res
                    best_target = mid
                    lo = mid
                else:
                    hi = mid
            build_state = best_res
            effective_build_target = best_target
            build_len_tvd = _total_variation_distance(base_len_toks, build_state.len_toks)
        elif floor_res.toks >= min_zero_wrap_tokens and floor_tvd < build_len_tvd:
            build_state = floor_res
            effective_build_target = min_zero_wrap_tokens
            build_len_tvd = floor_tvd

    return build_state, effective_build_target, build_len_tvd


def select_finemath_checked_prepack(
    candidates: list[FineMathCandidate],
    qwen_replies: dict[str, dict[str, Any]],
    *,
    target_tokens: int = TARGET_CHECKED_MATH_TOKENS,
    check_report: dict[str, Any],
    seed: int = 42,
    max_host_share_floor: float = 0.08,
    max_host_multiplier: float = 2.0,
    max_host_share_ceiling: float = 0.20,
    max_length_tvd: float = 0.05,
    min_unique_host_retention: float = 0.85,
    min_absolute_host_retention: float = 0.50,
    build_headroom_multiplier: float = 1.35,
    _expected_check_schema: str = FINEMATH_CHECK_SCHEMA,
    _output_schema: str = FINEMATH_PREPACK_SCHEMA,
) -> dict[str, Any]:
    """Select an exact fixed-token-budget FineMath tier and stratified zero-wrap build allowlist.

    Hard gates:
      - `check_report['passed']` must be True.
      - Never admits 'reject' verdicts (including windowed-excerpt oversize docs).
      - Enforces per-host token share cap, unique-host retention, and bounded length-bucket TVD on
      BOTH
        the fixed-dose evaluation slice AND the stratified `high`-before-`medium` zero-wrap
        `build_allowlist`
        (plus `>= 1.25x` zero-wrap headroom, zero `reject_tokens`, and zero `abstain_tokens` in
        `build_allowlist`).
    """
    if not isinstance(check_report, dict) or check_report.get("schema") != _expected_check_schema:
        raise ValueError(
            f"missing or invalid FineMath check report schema (expected {_expected_check_schema!r})"
        )
    if not check_report.get("passed"):
        raise ValueError(
            f"cannot select FineMath prepack: check suite failed ({check_report.get('failures')})"
        )
    if target_tokens <= 0:
        raise ValueError("target_tokens must be positive")
    if not candidates:
        raise ValueError("empty FineMath candidate pool")
    if (
        isinstance(build_headroom_multiplier, bool)
        or not isinstance(build_headroom_multiplier, (int, float))
        or not math.isfinite(build_headroom_multiplier)
        or build_headroom_multiplier < 1.25
    ):
        raise ValueError(
            f"build_headroom_multiplier must be a finite number >= 1.25 (got "
            f"{build_headroom_multiplier!r})"
        )
    for param_name, param_val in (
        ("min_unique_host_retention", min_unique_host_retention),
        ("min_absolute_host_retention", min_absolute_host_retention),
    ):
        if (
            isinstance(param_val, bool)
            or not isinstance(param_val, (int, float))
            or not math.isfinite(float(param_val))
            or not (0.0 <= float(param_val) <= 1.0)
        ):
            raise ValueError(f"{param_name} must be finite in [0, 1] (got {param_val!r})")
    min_unique_host_retention = float(min_unique_host_retention)
    min_absolute_host_retention = float(min_absolute_host_retention)
    effective_abs_host_retention = min(min_absolute_host_retention, min_unique_host_retention)

    rng = random.Random(seed)
    shuffled = list(candidates)
    rng.shuffle(shuffled)

    # Uniform fixed-budget baseline
    baseline: list[FineMathCandidate] = []
    base_toks = 0
    for c in shuffled:
        if base_toks >= target_tokens:
            break
        baseline.append(c)
        base_toks += c.token_count
    if base_toks < target_tokens:
        raise ValueError(f"candidate supply ({base_toks}) below target_tokens ({target_tokens})")

    baseline_ids = {c.doc_id for c in baseline}
    base_len_toks: Counter = Counter()
    base_host_toks: Counter = Counter()
    for c in baseline:
        base_len_toks[c.length_bucket] += c.token_count
        base_host_toks[c.host] += c.token_count

    # Classify candidates
    verdict_counts: Counter = Counter()
    verdicts: dict[str, str] = {}
    high_by_bucket: dict[str, list[FineMathCandidate]] = defaultdict(list)
    med_by_bucket: dict[str, list[FineMathCandidate]] = defaultdict(list)
    unscored_oversize: list[FineMathCandidate] = []
    abstain_by_bucket: dict[str, list[FineMathCandidate]] = defaultdict(list)

    kg_total = 0
    kg_rejected = 0

    for c in shuffled:
        if c.oversize_unscored:
            verdicts[c.doc_id] = "oversize_unscored"
            verdict_counts["oversize_unscored"] += 1
            unscored_oversize.append(c)
            continue
        decision, fields = parse_finemath_verdict(qwen_replies.get(c.doc_id))
        verdicts[c.doc_id] = decision
        verdict_counts[decision] += 1
        if c.is_known_good:
            kg_total += 1
            if decision == "reject":
                kg_rejected += 1
        if decision == "admit":
            if fields and fields["educational_substance"] == "high":
                high_by_bucket[c.length_bucket].append(c)
            else:
                med_by_bucket[c.length_bucket].append(c)
        elif decision == "abstain":
            abstain_by_bucket[c.length_bucket].append(c)
        # 'reject' never enters training.

    # Host caps (in tokens): prevent a single host from growing past ceiling or doubling
    # uncontrollably
    host_cap_shares = _compute_host_cap_shares(
        {c.host for c in shuffled},
        base_host_toks,
        base_toks,
        max_host_share_floor=max_host_share_floor,
        max_host_multiplier=max_host_multiplier,
        max_host_share_ceiling=max_host_share_ceiling,
    )
    host_cap_tokens = {
        host: math.ceil(cap_share * target_tokens) for host, cap_share in host_cap_shares.items()
    }
    sel_state = _SelectionState(host_cap_tokens)

    # Pass 1: preserve length-bucket proportions from ADMITTED pools ONLY (`high` before `medium`,
    # unseen hosts first). Never backfill `abstain` inside Pass 1 when a small bucket (such as
    # `oversize_gt16384`, ~0.44% of docs) falls short — Pass 2 will top off cross-bucket from
    # remaining admitted docs first, and only fall back to `abstain` if total host-capped admitted
    # supply across ALL buckets cannot reach `target_tokens`.
    for bucket in sorted(base_len_toks.keys()):
        b_budget = round(target_tokens * (base_len_toks[bucket] / max(1, base_toks)))
        got = sel_state.fill_host_diverse(
            high_by_bucket[bucket], b_budget, global_limit=target_tokens
        )
        if got < b_budget:
            got += sel_state.fill_host_diverse(
                med_by_bucket[bucket], b_budget - got, global_limit=target_tokens
            )
        if bucket == "oversize_gt16384" and got < b_budget and unscored_oversize:
            sel_state.fill_host_diverse(
                unscored_oversize, b_budget - got, global_limit=target_tokens
            )

    # Pass 2: top off remaining tokens to reach exact target_tokens from cross-bucket admitted pools
    # FIRST (dynamically picking the non-exhausted bucket with smallest fill ratio, `high` before
    # `medium`, unseen hosts first, respecting host caps) so small-bucket deficits never pull in
    # `abstain` docs or skew a single length bucket. Only fall back to `abstain_by_bucket` if total
    # host-capped admitted supply across ALL buckets is below `target_tokens`.
    _balanced_bucket_topoff(
        sel_state,
        target_toks=target_tokens,
        base_len_toks=base_len_toks,
        high_by_bucket=high_by_bucket,
        med_by_bucket=med_by_bucket,
    )

    if sel_state.toks < target_tokens:
        flat_abstain = [c for b in sorted(abstain_by_bucket) for c in abstain_by_bucket[b]]
        sel_state.fill_host_diverse(
            flat_abstain,
            target_tokens - sel_state.toks,
            is_abstain=True,
            global_limit=target_tokens,
        )

    selected = sel_state.docs
    selected_ids = sel_state.ids
    sel_host_toks = sel_state.host_toks
    sel_len_toks = sel_state.len_toks
    sel_toks = sel_state.toks
    backfill_abstain_toks = sel_state.backfill_abstain_toks

    if sel_toks < target_tokens:
        raise ValueError(
            f"insufficient admitted FineMath docs to fill target_tokens={target_tokens:,}: got "
            f"{sel_toks:,}"
        )

    len_tvd = _total_variation_distance(base_len_toks, sel_len_toks)
    max_host_share = (
        max((v / max(1, sel_toks)) for v in sel_host_toks.values()) if sel_host_toks else 0.0
    )
    base_max_host_share = (
        max((v / max(1, base_toks)) for v in base_host_toks.values()) if base_host_toks else 0.0
    )
    admitted_pool_unique_hosts = len(
        {
            c.host
            for pool in (*high_by_bucket.values(), *med_by_bucket.values(), unscored_oversize)
            for c in pool
        }
    )
    unique_host_retention = len(sel_host_toks) / max(1, len(base_host_toks))
    attainable_host_denom = max(1, min(len(base_host_toks), admitted_pool_unique_hosts))
    attainable_unique_host_retention = len(sel_host_toks) / attainable_host_denom
    guard_failures: list[str] = []
    if len_tvd > max_length_tvd:
        guard_failures.append(f"length_tvd {len_tvd:.4f} > {max_length_tvd}")
    host_share_limit = (
        max(
            max_host_share_floor,
            min(max_host_share_ceiling, base_max_host_share * max_host_multiplier),
        )
        if base_max_host_share < max_host_share_ceiling
        else base_max_host_share + 0.02
    )
    if max_host_share > host_share_limit + 0.01:
        guard_failures.append(
            f"selected_max_host_share {max_host_share:.4f} > {host_share_limit + 0.01:.4f}"
        )
    if attainable_unique_host_retention < min_unique_host_retention:
        guard_failures.append(
            f"attainable_unique_host_retention {attainable_unique_host_retention:.4f} < "
            f"{min_unique_host_retention}"
        )
    if unique_host_retention < effective_abs_host_retention:
        guard_failures.append(
            f"unique_host_retention {unique_host_retention:.4f} < {effective_abs_host_retention}"
        )

    entered = [c for c in selected if c.doc_id not in baseline_ids]
    left = [c for c in baseline if c.doc_id not in selected_ids]
    high_ids = {c.doc_id for pool in high_by_bucket.values() for c in pool}
    selected_high_share = sum(c.token_count for c in selected if c.doc_id in high_ids) / max(
        1, sel_toks
    )

    # Separate zero-wrap PT build allowlist emission under exact fixed-point host-cap enforcement.
    build_target_tokens = round(target_tokens * build_headroom_multiplier)
    min_zero_wrap_tokens = math.ceil(1.25 * target_tokens)
    build_state, effective_build_target, build_len_tvd = _solve_adaptive_build_allowlist(
        sel_state,
        base_toks=base_toks,
        base_len_toks=base_len_toks,
        high_by_bucket=high_by_bucket,
        med_by_bucket=med_by_bucket,
        unscored_oversize=unscored_oversize,
        host_cap_shares=host_cap_shares,
        target_tokens=target_tokens,
        build_target_tokens=build_target_tokens,
        min_zero_wrap_tokens=min_zero_wrap_tokens,
        max_length_tvd=max_length_tvd,
    )
    build_docs = build_state.docs
    build_ids = build_state.ids
    build_host_toks = build_state.host_toks
    build_toks = build_state.toks

    build_max_host_share = (
        max((v / max(1, build_toks)) for v in build_host_toks.values()) if build_host_toks else 0.0
    )
    build_unique_host_retention = len(build_host_toks) / max(1, len(base_host_toks))
    build_attainable_unique_host_retention = len(build_host_toks) / attainable_host_denom
    build_headroom = build_toks / max(1, target_tokens)
    build_meets_1p25x = build_headroom >= 1.25
    build_high_share = sum(c.token_count for c in build_docs if c.doc_id in high_ids) / max(
        1, build_toks
    )
    build_reject_toks = sum(c.token_count for c in build_docs if verdicts[c.doc_id] == "reject")
    build_abstain_toks = sum(c.token_count for c in build_docs if verdicts[c.doc_id] == "abstain")

    # Enforce ALL build_allowlist guards directly inside guards_passed / guard_failures
    if not build_meets_1p25x:
        guard_failures.append(f"build_allowlist_headroom {build_headroom:.4f} < 1.2500")
    if build_len_tvd > max_length_tvd:
        guard_failures.append(f"build_allowlist_length_tvd {build_len_tvd:.4f} > {max_length_tvd}")
    if build_max_host_share > host_share_limit + 0.01:
        guard_failures.append(
            f"build_allowlist_max_host_share {build_max_host_share:.4f} > "
            f"{host_share_limit + 0.01:.4f}"
        )
    if build_reject_toks > 0:
        guard_failures.append(f"build_allowlist_reject_tokens {build_reject_toks} > 0")
    if build_abstain_toks > 0:
        guard_failures.append(f"build_allowlist_abstain_tokens {build_abstain_toks} > 0")

    build_doc_keys = [c.doc_key for c in build_docs if c.doc_key]
    if build_doc_keys:
        if len(build_doc_keys) != len(build_docs):
            raise ValueError(
                "partial FineMathCandidate.doc_key population: populate 40-hex doc_key on all "
                "candidates"
            )
        for k in build_doc_keys:
            if len(k) != 40 or any(ch not in "0123456789abcdef" for ch in k):
                raise ValueError(f"invalid 40-hex FineMathCandidate.doc_key: {k!r}")

    return {
        "schema": _output_schema,
        "target_tokens": target_tokens,
        "selected_tokens": sel_toks,
        "baseline_tokens": base_toks,
        "guards_passed": len(guard_failures) == 0,
        "guard_failures": guard_failures,
        "length_tvd": round(len_tvd, 5),
        "selected_high_substance_token_share": round(selected_high_share, 4),
        "baseline_unique_hosts": len(base_host_toks),
        "admitted_pool_unique_hosts": admitted_pool_unique_hosts,
        "selected_unique_hosts": len(sel_host_toks),
        "unique_host_retention": round(unique_host_retention, 4),
        "attainable_unique_host_retention": round(attainable_unique_host_retention, 4),
        "baseline_max_host_share": round(base_max_host_share, 4),
        "selected_max_host_share": round(max_host_share, 4),
        "oversize_windowed_scored_docs": sum(1 for c in shuffled if c.windowed_excerpt),
        "oversize_unscored_docs": sum(1 for c in selected if c.oversize_unscored),
        "turnover": {
            "entered_docs": len(entered),
            "entered_tokens": sum(c.token_count for c in entered),
            "left_docs": len(left),
            "left_tokens": sum(c.token_count for c in left),
            "token_turnover_fraction": round(
                sum(c.token_count for c in entered) / max(1, sel_toks), 4
            ),
        },
        "baseline_verdict_tokens": dict(
            Counter(
                {
                    v: sum(c.token_count for c in baseline if verdicts[c.doc_id] == v)
                    for v in set(verdicts.values())
                }
            )
        ),
        "selected_verdict_tokens": dict(
            Counter(
                {
                    v: sum(c.token_count for c in selected if verdicts[c.doc_id] == v)
                    for v in set(verdicts.values())
                }
            )
        ),
        "backfill_abstain_tokens": backfill_abstain_toks,
        "known_good_false_reject": {
            "rejected": kg_rejected,
            "total": kg_total,
            "rate": round(kg_rejected / kg_total, 4) if kg_total else 0.0,
        },
        "build_allowlist": {
            "policy": "stratified_high_first_host_capped_zero_wrap_headroom",
            "build_headroom_multiplier": build_headroom_multiplier,
            "target_tokens": build_target_tokens,
            "effective_target_tokens": effective_build_target,
            "doc_count": len(build_docs),
            "tokens": build_toks,
            "headroom_vs_target": round(build_headroom, 4),
            "meets_1p25x_zero_wrap_headroom": build_meets_1p25x,
            "high_substance_token_share": round(build_high_share, 4),
            "unique_hosts": len(build_host_toks),
            "unique_host_retention": round(build_unique_host_retention, 4),
            "attainable_unique_host_retention": round(build_attainable_unique_host_retention, 4),
            "max_host_share": round(build_max_host_share, 4),
            "length_tvd_vs_baseline": round(build_len_tvd, 5),
            "reject_tokens": build_reject_toks,
            "abstain_tokens": build_abstain_toks,
            "all_fixed_dose_selected_included": selected_ids.issubset(build_ids),
            "doc_keys_populated": len(build_doc_keys) == len(build_docs),
        },
        "selected_doc_ids": [c.doc_id for c in selected],
        "build_allowlist_doc_ids": [c.doc_id for c in build_docs],
        "build_allowlist_doc_keys": build_doc_keys,
    }


def select_finemath_complement_prepack(
    candidates: list[FineMathCandidate],
    qwen_replies: dict[str, dict[str, Any]],
    *,
    target_tokens: int = TARGET_COMPLEMENT_MATH_TOKENS,
    check_report: dict[str, Any],
    seed: int = 42,
    max_host_share_floor: float = 0.08,
    max_host_multiplier: float = 2.0,
    max_host_share_ceiling: float = 0.20,
    max_length_tvd: float = 0.05,
    min_unique_host_retention: float = 0.85,
    min_absolute_host_retention: float = 0.50,
    build_headroom_multiplier: float = 1.35,
) -> dict[str, Any]:
    """Select an exact fixed-token-budget FineMath complement tier and stratified zero-wrap
    allowlist.

    Reuses the exact fixed stratified `high`-before-`medium` zero-wrap `build_allowlist` engine at
    `TARGET_COMPLEMENT_MATH_TOKENS = 994,280,735` (26.0% of 3,824,156,672 PT tokens), strictly gated
    on `FINEMATH_COMPLEMENT_CHECK_SCHEMA` passing all Mode 0/1/2/3 + conceptual-proof sub-gates.
    """
    return select_finemath_checked_prepack(
        candidates,
        qwen_replies,
        target_tokens=target_tokens,
        check_report=check_report,
        seed=seed,
        max_host_share_floor=max_host_share_floor,
        max_host_multiplier=max_host_multiplier,
        max_host_share_ceiling=max_host_share_ceiling,
        max_length_tvd=max_length_tvd,
        min_unique_host_retention=min_unique_host_retention,
        min_absolute_host_retention=min_absolute_host_retention,
        build_headroom_multiplier=build_headroom_multiplier,
        _expected_check_schema=FINEMATH_COMPLEMENT_CHECK_SCHEMA,
        _output_schema=FINEMATH_COMPLEMENT_PREPACK_SCHEMA,
    )


__all__ = [
    "DEFAULT_COMPLEMENT_PILOT_DOCS",
    "DEFAULT_COMPLEMENT_DRAW_DOCS",
    "FINEMATH_COMPLEMENT_PREPACK_SCHEMA",
    "FINEMATH_PREPACK_SCHEMA",
    "MAX_COMPLEMENT_WALL_HOURS",
    "MAX_SCORED_DOC_TOKENS",
    "TARGET_CHECKED_MATH_TOKENS",
    "TARGET_COMPLEMENT_MATH_TOKENS",
    "FineMathCandidate",
    "extract_host",
    "length_bucket",
    "price_combined_qwen_budget",
    "price_finemath_scoring",
    "price_four_lane_qwen_budget",
    "price_sft_thinking_ab_preflight",
    "price_three_lane_qwen_budget",
    "select_finemath_checked_prepack",
    "select_finemath_complement_prepack",
    "write_finemath_complement_sharded_queues",
    "write_pt_allowlist",
]
