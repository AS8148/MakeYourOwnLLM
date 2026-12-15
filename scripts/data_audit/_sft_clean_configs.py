"""SFT data config builders and emitters with deduplicated C_data accounting."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from scripts.data_audit._sft_clean_io import DEFAULT_OVERSUPPLIED_SFT_VAL_FRACTION

STAGE_B2C_TINYGSM_FULL_DATA_FLOPS = 1_317_370_964_931_379_200
STAGE_B2C_SMOLTALK_PY_DATA_FLOPS = 138_640_796_193_089_125
STAGE_B2C_MAGICODER_PY_DATA_FLOPS = 43_781_304_060_975_515


def emit_qwen_sft_data_config(
    out_path: str | Path,
    *,
    tinygsm_data_flops: int | None = None,
    smoltalk_py_data_flops: int | None = None,
    magicoder_py_data_flops: int | None = None,
    tinygsm_qwen_passed: bool = True,
    python_synth_qwen_passed: bool = True,
    metamath_qwen_passed: bool = False,
    metamath_allowlist_path: str | Path | None = None,
    metamath_data_flops: int | None = None,
    ab_preflight_data_flops: int = 0,
    tinygsm_ab_data_flops: int | None = None,
    python_synth_ab_data_flops: int | None = None,
    metamath_ab_data_flops: int | None = None,
    oversupplied_val_fraction: float = DEFAULT_OVERSUPPLIED_SFT_VAL_FRACTION,
    notes: str = "",
) -> dict[str, Any]:
    """Emit a `scripts/prepare_data.py` SFT data config with metered `data_flops` (C_data) and per-lane fallback."""
    if type(tinygsm_qwen_passed) is not bool:
        raise ValueError(f"tinygsm_qwen_passed must be bool (got {tinygsm_qwen_passed!r})")
    if type(python_synth_qwen_passed) is not bool:
        raise ValueError(f"python_synth_qwen_passed must be bool (got {python_synth_qwen_passed!r})")
    if type(metamath_qwen_passed) is not bool:
        raise ValueError(f"metamath_qwen_passed must be bool (got {metamath_qwen_passed!r})")

    if tinygsm_qwen_passed:
        if type(tinygsm_data_flops) is not int or tinygsm_data_flops <= 0:
            raise ValueError(
                f"tinygsm_data_flops must be a positive integer FLOP count when tinygsm_qwen_passed=True (got {tinygsm_data_flops!r})"
            )
    elif tinygsm_data_flops is not None and (type(tinygsm_data_flops) is not int or tinygsm_data_flops != 0):
        raise ValueError(
            f"tinygsm_data_flops must be None or integer 0 when tinygsm_qwen_passed=False (got {tinygsm_data_flops!r})"
        )
    if python_synth_qwen_passed:
        for name, val in (
            ("smoltalk_py_data_flops", smoltalk_py_data_flops),
            ("magicoder_py_data_flops", magicoder_py_data_flops),
        ):
            if type(val) is not int or val <= 0:
                raise ValueError(
                    f"{name} must be a positive integer FLOP count when python_synth_qwen_passed=True (got {val!r})"
                )
    else:
        for name, val in (
            ("smoltalk_py_data_flops", smoltalk_py_data_flops),
            ("magicoder_py_data_flops", magicoder_py_data_flops),
        ):
            if val is not None and (type(val) is not int or val != 0):
                raise ValueError(
                    f"{name} must be None or integer 0 when python_synth_qwen_passed=False (got {val!r})"
                )
    if metamath_qwen_passed:
        if type(metamath_data_flops) is not int or metamath_data_flops <= 0:
            raise ValueError(
                f"metamath_data_flops must be a positive integer FLOP count when metamath_qwen_passed=True (got {metamath_data_flops!r})"
            )
    elif metamath_data_flops is not None and (type(metamath_data_flops) is not int or metamath_data_flops != 0):
        raise ValueError(
            f"metamath_data_flops must be None or integer 0 when metamath_qwen_passed=False (got {metamath_data_flops!r})"
        )
    if type(ab_preflight_data_flops) is not int or ab_preflight_data_flops < 0:
        raise ValueError(f"ab_preflight_data_flops must be a non-negative integer (got {ab_preflight_data_flops!r})")
    if not (0.0 < oversupplied_val_fraction <= 0.05):
        raise ValueError(f"oversupplied_val_fraction must be in (0, 0.05]; got {oversupplied_val_fraction!r}")

    tg_ab = 0
    smol_ab = 0
    mag_ab = 0
    mm_ab = 0
    if (
        tinygsm_ab_data_flops is not None
        or python_synth_ab_data_flops is not None
        or metamath_ab_data_flops is not None
    ):
        for ab_name, ab_val in (
            ("tinygsm_ab_data_flops", tinygsm_ab_data_flops),
            ("python_synth_ab_data_flops", python_synth_ab_data_flops),
            ("metamath_ab_data_flops", metamath_ab_data_flops),
        ):
            if ab_val is not None and (type(ab_val) is not int or ab_val < 0):
                raise ValueError(f"{ab_name} must be a non-negative integer (got {ab_val!r})")
        tg_ab = 0 if tinygsm_ab_data_flops is None else tinygsm_ab_data_flops
        py_ab = 0 if python_synth_ab_data_flops is None else python_synth_ab_data_flops
        mm_ab = 0 if metamath_ab_data_flops is None else metamath_ab_data_flops
        if not tinygsm_qwen_passed and tg_ab > 0:
            raise ValueError(
                f"tinygsm_ab_data_flops must be 0 or None when tinygsm_qwen_passed=False (got {tg_ab!r})"
            )
        if not python_synth_qwen_passed and py_ab > 0:
            raise ValueError(
                f"python_synth_ab_data_flops must be 0 or None when python_synth_qwen_passed=False (got {py_ab!r})"
            )
        if not metamath_qwen_passed and mm_ab > 0:
            raise ValueError(
                f"metamath_ab_data_flops must be 0 or None when metamath_qwen_passed=False (got {mm_ab!r})"
            )
        if ab_preflight_data_flops > 0 and (tg_ab + py_ab + mm_ab) != ab_preflight_data_flops:
            raise ValueError(
                f"tinygsm_ab_data_flops ({tg_ab}) + python_synth_ab_data_flops ({py_ab}) "
                f"+ metamath_ab_data_flops ({mm_ab}) != ab_preflight_data_flops ({ab_preflight_data_flops})"
            )
        if py_ab > 0:
            assert smoltalk_py_data_flops is not None and magicoder_py_data_flops is not None
            py_denom = smoltalk_py_data_flops + magicoder_py_data_flops
            smol_ab = (py_ab * smoltalk_py_data_flops) // py_denom
            mag_ab = py_ab - smol_ab
    elif ab_preflight_data_flops > 0:
        active_weights: list[tuple[str, int]] = []
        if tinygsm_qwen_passed:
            assert tinygsm_data_flops is not None
            active_weights.append(("tg", tinygsm_data_flops))
        if python_synth_qwen_passed:
            assert smoltalk_py_data_flops is not None and magicoder_py_data_flops is not None
            active_weights.append(("smol", smoltalk_py_data_flops))
            active_weights.append(("mag", magicoder_py_data_flops))
        if metamath_qwen_passed:
            assert metamath_data_flops is not None
            active_weights.append(("mm", metamath_data_flops))
        if not active_weights:
            raise ValueError(
                "ab_preflight_data_flops must be 0 when all Qwen SFT lanes are False"
            )
        denom = sum(w for _, w in active_weights)
        alloc: dict[str, int] = {}
        rem = ab_preflight_data_flops
        for k, w in active_weights[1:]:
            share = (ab_preflight_data_flops * w) // denom
            alloc[k] = share
            rem -= share
        alloc[active_weights[0][0]] = rem
        tg_ab = alloc.get("tg", 0)
        smol_ab = alloc.get("smol", 0)
        mag_ab = alloc.get("mag", 0)
        mm_ab = alloc.get("mm", 0)

    total_ab = tg_ab + smol_ab + mag_ab + mm_ab
    ab_comment_suffix = (
        f" Incremental SFT A/B pre-flight FLOPs allocated: tinygsm={tg_ab:,}, smoltalk_py={smol_ab:,}, "
        f"magicoder_py={mag_ab:,}"
        + (f", metamath={mm_ab:,}" if mm_ab > 0 else "")
        + f" (total={total_ab:,})."
        if total_ab > 0
        else ""
    )

    sft_sources: dict[str, dict[str, Any]] = {
        "final_gsm8k": {
            "registry": "gsm8k",
            "filter": "scripts.data_audit.reviewed_sft:keep_gsm8k",
            "val_fraction": 0.0,
            "data_flops": 0,
        },
        "final_mbpp": {
            "registry": "mbpp",
            "filter": "scripts.data_audit.reviewed_sft:keep_mbpp",
            "val_fraction": 0.0,
            "data_flops": 0,
        },
    }

    if metamath_qwen_passed:
        assert metamath_data_flops is not None
        mm_allow_note = (
            f" (allowlist_path={Path(metamath_allowlist_path)})"
            if metamath_allowlist_path is not None
            else ""
        )
        sft_sources["final_metamath_qwen"] = {
            "registry": "metamathqa",
            "filter": "scripts.data_audit.reviewed_sft_clean:keep_metamath_qwen_selected",
            "val_fraction": oversupplied_val_fraction,
            "data_flops": metamath_data_flops + mm_ab,
            "notes": (
                notes
                or (
                    "Lane 5 Qwen4-35B-A3B semantic audit & quality ranking over parent-clean "
                    f"MetaMathQA (cap<=2/parent, original_question constraint check){mm_allow_note}"
                )
            )
            + (f" (+{mm_ab:,} incremental A/B FLOPs)" if mm_ab > 0 else ""),
        }
    else:
        sft_sources["final_metamath_arith"] = {
            "registry": "metamathqa",
            "filter": "scripts.data_audit.reviewed_sft_clean:keep_metamath_parent_clean_arith",
            "val_fraction": oversupplied_val_fraction,
            "data_flops": 0,
        }

    if tinygsm_qwen_passed:
        assert tinygsm_data_flops is not None
        sft_sources["final_tinygsm_qwen"] = {
            "registry": "tinygsm",
            "filter": "scripts.data_audit.reviewed_sft_clean:keep_tinygsm_qwen_selected",
            "val_fraction": oversupplied_val_fraction,
            "data_flops": tinygsm_data_flops + tg_ab,
            "notes": (notes or "Qwen4-35B-A3B blind-question pre-packing selection over sandbox-verified TinyGSM")
            + (f" (+{tg_ab:,} incremental A/B FLOPs)" if tg_ab > 0 else ""),
        }
    else:
        sft_sources["final_tinygsm_clean"] = {
            "registry": "tinygsm",
            "filter": "scripts.data_audit.reviewed_sft_clean:keep_tinygsm_clean_pool",
            "val_fraction": oversupplied_val_fraction,
            "data_flops": 0,
            "notes": notes or (
                "Automatic fallback to deterministically cleaned TinyGSM pool "
                "(Lane 1 Qwen check gate did not pass; no allowlist required)"
            ),
        }

    if python_synth_qwen_passed:
        assert smoltalk_py_data_flops is not None and magicoder_py_data_flops is not None
        sft_sources["final_smoltalk_py_qwen"] = {
            "registry": "smoltalk",
            "filter": "scripts.data_audit.reviewed_sft_clean:keep_smoltalk_py_qwen_selected",
            "val_fraction": oversupplied_val_fraction,
            "data_flops": smoltalk_py_data_flops + smol_ab,
            "notes": (notes or "Qwen4-35B-A3B spec+logic pre-packing selection over concise pure-stdlib SmolTalk Python")
            + (f" (+{smol_ab:,} incremental A/B FLOPs)" if smol_ab > 0 else ""),
        }
        sft_sources["final_magicoder_py_qwen"] = {
            "registry": "magicoder",
            "filter": "scripts.data_audit.reviewed_sft_clean:keep_magicoder_py_qwen_selected",
            "val_fraction": oversupplied_val_fraction,
            "data_flops": magicoder_py_data_flops + mag_ab,
            "notes": (notes or "Qwen4-35B-A3B spec+logic pre-packing selection over concise sandbox-clean Magicoder Python")
            + (f" (+{mag_ab:,} incremental A/B FLOPs)" if mag_ab > 0 else ""),
        }
    else:
        sft_sources["final_smoltalk_py_clean"] = {
            "registry": "smoltalk",
            "filter": "scripts.data_audit.reviewed_sft_clean:keep_smoltalk_python_synth",
            "val_fraction": oversupplied_val_fraction,
            "data_flops": 0,
            "notes": notes or (
                "Automatic fallback to deterministically cleaned SmolTalk Python pool "
                "(Lane 2 Qwen check gate did not pass; no allowlist required)"
            ),
        }
        sft_sources["final_magicoder_py_clean"] = {
            "registry": "magicoder",
            "filter": "scripts.data_audit.reviewed_sft_clean:keep_magicoder_python_synth",
            "val_fraction": oversupplied_val_fraction,
            "data_flops": 0,
            "notes": notes or (
                "Automatic fallback to deterministically cleaned Magicoder Python pool "
                "(Lane 2 Qwen check gate did not pass; no allowlist required)"
            ),
        }

    cfg = {
        "comment": (
            "SFT data config with Qwen4-35B-A3B pre-packing selection (Lanes 1, 2, 5), per-lane automatic "
            "deterministic fallback, and metered C_data (data_flops, incl. incremental SFT thinking A/B "
            "pre-flight FLOPs). Scarce native pools (final_gsm8k, final_mbpp) use val_fraction=0.0; "
            f"oversupplied pools use val_fraction={oversupplied_val_fraction} so 8-GPU "
            "chat_sft.py match_validation(..., world_size=8) retains all sources. "
            f"Lane status: tinygsm_qwen_passed={tinygsm_qwen_passed}, "
            f"python_synth_qwen_passed={python_synth_qwen_passed}, "
            f"metamath_qwen_passed={metamath_qwen_passed}."
            + ab_comment_suffix
        ),
        "sft": sft_sources,
    }
    Path(out_path).write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return cfg


def build_stage_b2c_sft_data_config(
    *,
    tinygsm_full_data_flops: int = STAGE_B2C_TINYGSM_FULL_DATA_FLOPS,
    smoltalk_py_bare_data_flops: int = STAGE_B2C_SMOLTALK_PY_DATA_FLOPS,
    smoltalk_py_1def_data_flops: int = 0,
    magicoder_py_purebare_data_flops: int = STAGE_B2C_MAGICODER_PY_DATA_FLOPS,
    oversupplied_val_fraction: float = DEFAULT_OVERSUPPLIED_SFT_VAL_FRACTION,
) -> dict[str, Any]:
    """Build SFT catalog data config with deduplicated Qwen4-35B-A3B `C_data` accounting."""
    for name, val in (
        ("tinygsm_full_data_flops", tinygsm_full_data_flops),
        ("smoltalk_py_bare_data_flops", smoltalk_py_bare_data_flops),
        ("smoltalk_py_1def_data_flops", smoltalk_py_1def_data_flops),
        ("magicoder_py_purebare_data_flops", magicoder_py_purebare_data_flops),
    ):
        if type(val) is not int or val < 0:
            raise ValueError(f"{name} must be a non-negative integer (got {val!r})")
    if not (0.0 < oversupplied_val_fraction <= 0.05):
        raise ValueError(f"oversupplied_val_fraction must be in (0, 0.05]; got {oversupplied_val_fraction!r}")
    return {
        "comment": (
            "Stage B.2C SFT catalog data config with deduplicated Qwen4-35B-A3B C_data accounting. "
            "Scarce native pools (final_gsm8k, final_gsm8k_1_2call_clean, final_mbpp) use val_fraction=0.0; "
            f"oversupplied Qwen-selected pools use val_fraction={oversupplied_val_fraction}. "
            "Wave-1 deduplication assigns full Lane-2 SmolTalk Python C_data to final_smoltalk_py_b2c_bare "
            "and 0 to final_smoltalk_py_qwen_1def to prevent double-counting in make_submission.py. "
            "b2c_w0_cpu always invokes scripts.prepare_data with --only for new_sft_sources (never touching reused sources)."
        ),
        "sft": {
            "final_gsm8k": {
                "registry": "gsm8k",
                "filter": "scripts.data_audit.reviewed_sft:keep_gsm8k",
                "val_fraction": 0.0,
                "data_flops": 0,
            },
            "final_gsm8k_1_2call_clean": {
                "registry": "gsm8k",
                "filter": "scripts.data_audit.reviewed_sft_clean:keep_gsm8k_1_2call_clean",
                "val_fraction": 0.0,
                "data_flops": 0,
                "notes": "Deterministic 1-2 call exact binary-op GSM8K traces with zero uncalled text equations",
            },
            "final_gsm8k_1call_clean": {
                "registry": "gsm8k",
                "filter": "scripts.data_audit.reviewed_sft_clean:keep_gsm8k_1call_clean",
                "val_fraction": 0.0,
                "data_flops": 0,
                "notes": "Deterministic exact-1-call binary-op GSM8K traces with zero uncalled text equations (strict subset of final_gsm8k_1_2call_clean)",
            },
            "final_mbpp": {
                "registry": "mbpp",
                "filter": "scripts.data_audit.reviewed_sft:keep_mbpp",
                "val_fraction": 0.0,
                "data_flops": 0,
            },
            "final_tinygsm_qwen_full": {
                "registry": "tinygsm",
                "filter": "scripts.data_audit.reviewed_sft_clean:keep_tinygsm_qwen_selected",
                "val_fraction": oversupplied_val_fraction,
                "data_flops": tinygsm_full_data_flops,
                "notes": "Uncapped Qwen4-35B-A3B blind-solve selection over sandbox-verified TinyGSM",
            },
            "final_smoltalk_py_b2c_bare": {
                "registry": "smoltalk",
                "filter": "scripts.data_audit.reviewed_sft_clean:keep_smoltalk_py_qwen_bare",
                "val_fraction": oversupplied_val_fraction,
                "data_flops": smoltalk_py_bare_data_flops,
                "notes": "Stage B.2C bare-fence (pre_prose == 0) Qwen4-35B-A3B SmolTalk Python subset (carries Lane-2 SmolTalk C_data)",
            },
            "final_smoltalk_py_qwen_1def": {
                "registry": "smoltalk",
                "filter": "scripts.data_audit.reviewed_sft_clean:keep_smoltalk_py_qwen_1def",
                "val_fraction": oversupplied_val_fraction,
                "data_flops": smoltalk_py_1def_data_flops,
                "notes": "Single-top-def (num_top_defs == 1) concise Qwen4-35B-A3B SmolTalk Python subset (C_data deduplicated on final_smoltalk_py_b2c_bare)",
            },
            "final_smoltalk_py_qwen_1def_mbpp": {
                "registry": "smoltalk",
                "filter": "scripts.data_audit.reviewed_sft_clean:keep_smoltalk_py_qwen_1def_mbpp",
                "val_fraction": oversupplied_val_fraction,
                "data_flops": 0,
                "notes": "MBPP-shaped (no ClassDef, len(user)<=600, len(assistant)<=500) single-top-def Qwen4-35B-A3B SmolTalk Python subset (C_data deduplicated on final_smoltalk_py_b2c_bare)",
            },
            "final_magicoder_py_qwen_purebare": {
                "registry": "magicoder",
                "filter": "scripts.data_audit.reviewed_sft_clean:keep_magicoder_py_qwen_purebare",
                "val_fraction": oversupplied_val_fraction,
                "data_flops": magicoder_py_purebare_data_flops,
                "notes": "Bare-fence (pre_prose == 0) Qwen4-35B-A3B Magicoder Python subset",
            },
        },
    }


def emit_stage_b2c_sft_data_config(out_path: str | Path, **kwargs: Any) -> dict[str, Any]:
    """Write SFT data config JSON to `out_path` and return the config dict."""
    cfg = build_stage_b2c_sft_data_config(**kwargs)
    Path(out_path).write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return cfg


def build_stage_b4_w5_sft_data_config(
    *,
    tinygsm_hyg_data_flops: int = STAGE_B2C_TINYGSM_FULL_DATA_FLOPS,
    magicoder_1def_mbpp_data_flops: int = STAGE_B2C_MAGICODER_PY_DATA_FLOPS,
    oversupplied_val_fraction: float = DEFAULT_OVERSUPPLIED_SFT_VAL_FRACTION,
) -> dict[str, Any]:
    """Build additive `scripts/prepare_data.py` SFT config for the 4 pure-selection lanes."""
    for name, val in (
        ("tinygsm_hyg_data_flops", tinygsm_hyg_data_flops),
        ("magicoder_1def_mbpp_data_flops", magicoder_1def_mbpp_data_flops),
    ):
        if type(val) is not int or val < 0:
            raise ValueError(f"{name} must be a non-negative integer (got {val!r})")
    if not (0.0 < oversupplied_val_fraction <= 0.05):
        raise ValueError(f"oversupplied_val_fraction must be in (0, 0.05]; got {oversupplied_val_fraction!r}")
    return {
        "comment": (
            "Stage B.4 Wave 5 additive pure-selection SFT lanes (zero text edits). "
            "Invoke scripts.prepare_data with --only to build only these 4 lanes without modifying existing lanes. "
            "Scarce disjoint GSM8K lanes use val_fraction=0.0 and data_flops=0; "
            f"Qwen-derived oversupplied lanes use val_fraction={oversupplied_val_fraction} with accurate metered data_flops."
        ),
        "sft": {
            "final_gsm8k_3plus_clean": {
                "registry": "gsm8k",
                "filter": "scripts.data_audit.reviewed_sft_clean:keep_gsm8k_3plus_clean",
                "val_fraction": 0.0,
                "data_flops": 0,
                "notes": "Deterministic 3+-call exact binary-op GSM8K traces with zero uncalled text equations (disjoint from 1call_clean and 2call_clean)",
            },
            "final_gsm8k_2call_clean": {
                "registry": "gsm8k",
                "filter": "scripts.data_audit.reviewed_sft_clean:keep_gsm8k_2call_clean",
                "val_fraction": 0.0,
                "data_flops": 0,
                "notes": "Deterministic exact-2-call binary-op GSM8K traces with zero uncalled text equations (disjoint from 1call_clean and 3plus_clean)",
            },
            "final_tinygsm_qwen_hyg": {
                "registry": "tinygsm",
                "filter": "scripts.data_audit.reviewed_sft_clean:keep_tinygsm_qwen_hyg",
                "val_fraction": oversupplied_val_fraction,
                "data_flops": tinygsm_hyg_data_flops,
                "notes": "Pure-selection hygiene subset of final_tinygsm_qwen_full (drops FloorDiv // and //=, int(a/b), print(), return<0, verified meta-prompt leaks; preserves hint: and Student:)",
            },
            "final_magicoder_py_qwen_1def_mbpp": {
                "registry": "magicoder",
                "filter": "scripts.data_audit.reviewed_sft_clean:keep_magicoder_py_qwen_1def_mbpp",
                "val_fraction": oversupplied_val_fraction,
                "data_flops": magicoder_1def_mbpp_data_flops,
                "notes": "Pure-selection concise MBPP-shaped subset of final_magicoder_py_qwen_purebare (1 top def, no ClassDef, single fence block, len(assistant)<=750)",
            },
        },
    }


def emit_stage_b4_w5_sft_data_config(out_path: str | Path, **kwargs: Any) -> dict[str, Any]:
    """Write additive 4-lane SFT data config JSON to `out_path` and return the config dict."""
    cfg = build_stage_b4_w5_sft_data_config(**kwargs)
    Path(out_path).write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return cfg


def build_stage_b4_w5v2_sft_data_config(
    *,
    tinygsm_surg_data_flops: int = STAGE_B2C_TINYGSM_FULL_DATA_FLOPS,
    oversupplied_val_fraction: float = DEFAULT_OVERSUPPLIED_SFT_VAL_FRACTION,
) -> dict[str, Any]:
    """Build additive `scripts/prepare_data.py` SFT config for `final_tinygsm_qwen_surg`."""
    if type(tinygsm_surg_data_flops) is not int or tinygsm_surg_data_flops < 0:
        raise ValueError(f"tinygsm_surg_data_flops must be a non-negative integer (got {tinygsm_surg_data_flops!r})")
    if not (0.0 < oversupplied_val_fraction <= 0.05):
        raise ValueError(f"oversupplied_val_fraction must be in (0, 0.05]; got {oversupplied_val_fraction!r}")
    return {
        "comment": (
            "Stage B.4 Wave 5 v2 additive surgical pure-selection TinyGSM SFT lane (zero text edits). "
            "Invoke scripts.prepare_data with --only final_tinygsm_qwen_surg to build without modifying existing lanes. "
            f"Uses val_fraction={oversupplied_val_fraction} with accurate metered data_flops."
        ),
        "sft": {
            "final_tinygsm_qwen_surg": {
                "registry": "tinygsm",
                "filter": "scripts.data_audit.reviewed_sft_clean:keep_tinygsm_qwen_surg",
                "val_fraction": oversupplied_val_fraction,
                "data_flops": tinygsm_surg_data_flops,
                "notes": (
                    "Zero-starvation surgical pure-selection subset of final_tinygsm_qwen_full "
                    "(drops verified 100%-precision meta-prompt leaks without lead_dash FP, print calls including "
                    "'print (x)', return<0, gratuitous-only FloorDiv // and //=, and gratuitous-only int(a/b); "
                    "preserves genuine/non-static FloorDiv, clean bulleted word problems, hint:, and Student:)"
                ),
            },
        },
    }


def emit_stage_b4_w5v2_sft_data_config(out_path: str | Path, **kwargs: Any) -> dict[str, Any]:
    """Write surgical TinyGSM SFT data config JSON to `out_path` and return the config dict."""
    cfg = build_stage_b4_w5v2_sft_data_config(**kwargs)
    Path(out_path).write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return cfg
