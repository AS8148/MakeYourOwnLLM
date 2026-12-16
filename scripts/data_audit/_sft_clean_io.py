"""Shared pieces of the SFT filters: length limits, tokenizer, allowlist and cache loading.

The Qwen-selected SFT filters read two kinds of files named by environment variables, each
checked against its SHA-256 so that a rebuild reads exactly the same selection:

- a doc_key allowlist (`CS433_<SOURCE>_ALLOWLIST` and `..._SHA256`), the rows that the local
  open-weight Qwen model selected;
- the TinyGSM execution cache (`CS433_TINYGSM_EXEC_CACHE` and `..._SHA256`), the value of
  `float(solution())` for answers whose return value cannot be read statically. Reading it
  instead of running the code makes the 3-second sandbox runs deterministic on a busy machine.

`emit_qwen_sft_data_config` writes a `scripts/prepare_data.py` SFT config with the `data_flops`
of each Qwen-selected source; `qwen_prepack_cli` calls it.
"""

from __future__ import annotations

import gzip
import json
import math
import os
import sys
from fractions import Fraction
from functools import cache
from hashlib import sha256
from pathlib import Path
from typing import Any

from nanochat.datapipe import doc_key
from scripts.data_audit._allowlist_io import (
    _HEX40_RE,  # noqa: F401
    load_pinned_allowlist,
    write_allowlist_json,
)

# Context of 1024 tokens plus the shifted target: a longer conversation would be clipped.
MAX_SFT_BPE_TOKENS = 1025
# The evaluation decodes at most 512 tokens greedily: the first code block must fit in them.
MAX_PYTHON_SYNTH_FIRST_BLOCK_BPE = 512
# At most this much prose before the ```python fence, so the answer gets to the code quickly.
MAX_PYTHON_SYNTH_PRE_PROSE_BPE = 100
# Validation share of the oversupplied Qwen sources: at least 150 internal validation rows,
# enough for the 8-GPU validation of the SFT run.
DEFAULT_OVERSUPPLIED_SFT_VAL_FRACTION = 0.003
# SHA-256 of `configs/allowlists/tinygsm_exec_cache.json.gz`, used when no digest is passed.
TINYGSM_EXEC_CACHE_SHA256 = "e6f1f48fcfb4d22a00b4024e1b071e12a39c32a62a928ab8209375b138c482d2"

# Loaded on first use by `_get_tok`, so importing the filters needs no tokenizer file.
_TOKENIZER = None


def _facade(name: str, fallback: Any) -> Any:
    """Look `name` up on `reviewed_sft_clean` when it is loaded, else use `fallback`.

    Tests replace `_get_tok` and `rendered_sft_token_length` on `reviewed_sft_clean`; looking the
    functions up there lets those replacements reach the code in this package.
    """
    mod = sys.modules.get("scripts.data_audit.reviewed_sft_clean")
    if mod is not None:
        return getattr(mod, name, fallback)
    return fallback


def _get_tok() -> Any:
    """Load the course tokenizer once and reuse it."""
    global _TOKENIZER
    if _TOKENIZER is None:
        from nanochat.tokenizer import get_tokenizer

        _TOKENIZER = get_tokenizer()
    return _TOKENIZER


def rendered_sft_token_length(document: dict[str, Any]) -> int:
    """Number of tokens of the conversation rendered with the course tokenizer."""
    tok = _facade("_get_tok", _get_tok)()
    ids, _ = tok.render_conversation(document, max_tokens=None)
    return len(ids)


@cache
def _load_exec_cache(path_str: str, expected_sha256: str | None = None) -> dict[str, Fraction]:
    """Load the TinyGSM execution cache {doc_key: value}, checking its SHA-256 when known."""
    raw_bytes = Path(path_str).read_bytes()
    pin = expected_sha256
    if pin is None and Path(path_str).name == "tinygsm_exec_cache.json.gz":
        pin = TINYGSM_EXEC_CACHE_SHA256
    if pin is not None:
        if not isinstance(pin, str) or not pin.strip():
            raise ValueError(f"Exec cache SHA-256 pin must be non-empty for {path_str}")
        actual = sha256(raw_bytes).hexdigest()
        if actual != pin:
            raise ValueError(
                f"Exec cache SHA-256 mismatch for {path_str}: expected {pin}, got {actual}"
            )
    if path_str.lower().endswith(".json.gz"):
        raw = json.loads(gzip.decompress(raw_bytes).decode("utf-8"))
    else:
        raw = json.loads(raw_bytes.decode("utf-8"))
    out: dict[str, Fraction] = {}
    for k, v in raw.items():
        try:
            fval = float(v)
            if math.isfinite(fval):
                out[k] = Fraction(str(v))
        except (ValueError, TypeError):
            continue
    return out


def _load_env_exec_cache() -> dict[str, Fraction] | None:
    """Load the execution cache named by `CS433_TINYGSM_EXEC_CACHE`, or None when unset."""
    cache_path = os.environ.get("CS433_TINYGSM_EXEC_CACHE")
    if not cache_path:
        return None
    sha_pin = os.environ.get("CS433_TINYGSM_EXEC_CACHE_SHA256", "")
    if not sha_pin:
        raise RuntimeError(
            "CS433_TINYGSM_EXEC_CACHE requires CS433_TINYGSM_EXEC_CACHE_SHA256 SHA-256 pin"
        )
    return _load_exec_cache(cache_path, expected_sha256=sha_pin)


@cache
def _load_pinned_allowlist(path_str: str, expected_sha256: str) -> frozenset[str]:
    """Load a doc_key allowlist after checking its SHA-256 (cached per path and digest)."""
    return load_pinned_allowlist(
        path_str,
        expected_sha256,
        require_nonempty=False,
        allow_txt_gz=True,
        label="Allowlist",
    )


def _check_env_allowlist(document: dict[str, Any], path_var: str, sha_var: str) -> bool:
    """True when the conversation's doc_key is in the allowlist named by `path_var`."""
    path_str = os.environ.get(path_var)
    if not path_str:
        raise RuntimeError(
            f"Qwen-selected filter requires {path_var} pointing to a pinned doc_key allowlist JSON"
        )
    sha_str = os.environ.get(sha_var, "")
    if not sha_str:
        raise RuntimeError(f"Qwen-selected filter requires {sha_var} SHA-256 pin")
    return doc_key(document) in _load_pinned_allowlist(path_str, sha_str)


def required_datapipe_val_buffer(selected_count: int, val_fraction: float) -> int:
    """Fewest extra rows so that `train.jsonl` still holds `selected_count` rows.

    `prepare_data` moves `val_fraction` of the rows (at least 1, at most 500, none when there are
    20 rows or fewer) to the validation split; this is the inverse of that rule.
    """
    if selected_count <= 0:
        return 0
    if val_fraction < 0.0 or val_fraction >= 1.0:
        raise ValueError(f"val_fraction must be in [0, 1); got {val_fraction!r}")
    for extra in range(502):
        total = selected_count + extra
        n_val = min(500, max(1, int(float(val_fraction) * total))) if total > 20 else 0
        if total - n_val >= selected_count:
            return extra
    return 500


def write_pinned_allowlist(
    out_path: str | Path,
    selected_doc_keys: list[str],
    *,
    sentinel_buffer_key: str | None = None,
    val_buffer_keys: list[str] | None = None,
) -> dict[str, Any]:
    """Write a pinned doc_key allowlist JSON, including Qwen-admitted val-split buffer keys."""
    keys = list(dict.fromkeys(selected_doc_keys))
    selected_unique = len(keys)
    extra_pool: list[str] = []
    if sentinel_buffer_key is not None:
        extra_pool.append(sentinel_buffer_key)
    if val_buffer_keys:
        extra_pool.extend(val_buffer_keys)
    buffer_added = 0
    for k in extra_pool:
        if k not in keys:
            keys.append(k)
            buffer_added += 1
    payload = {
        "schema_version": 1,
        "selected_count": selected_unique,
        "val_buffer_count": buffer_added,
        "has_datapipe_val_sentinel_buffer": buffer_added > 0,
        "doc_keys": keys,
    }
    digest = write_allowlist_json(out_path, payload)
    return {
        "path": str(out_path),
        "sha256": digest,
        "total_keys": len(keys),
        "selected_count": selected_unique,
        "val_buffer_count": buffer_added,
        "has_datapipe_val_sentinel_buffer": buffer_added > 0,
    }


def _validate_source_flops(name: str, value: int | None, *, passed: bool, flag_name: str) -> None:
    """Check that a source's FLOPs are a positive int when it passed, else None or 0."""
    if passed:
        if type(value) is not int or value <= 0:
            raise ValueError(
                f"{name} must be a positive integer FLOP count when {flag_name}=True (got "
                f"{value!r})"
            )
    elif value is not None and (type(value) is not int or value != 0):
        raise ValueError(f"{name} must be None or integer 0 when {flag_name}=False (got {value!r})")


def _allocate_sft_ab_flops(
    *,
    tinygsm_qwen_passed: bool,
    python_synth_qwen_passed: bool,
    tinygsm_data_flops: int | None,
    smoltalk_py_data_flops: int | None,
    magicoder_py_data_flops: int | None,
    ab_preflight_data_flops: int,
    tinygsm_ab_data_flops: int | None,
    python_synth_ab_data_flops: int | None,
) -> tuple[int, int, int]:
    """Split the FLOPs of the A/B pre-flight runs among TinyGSM, SmolTalk and Magicoder.

    Explicit per-source values win; otherwise the total is split in proportion to each source's
    selection FLOPs, the remainder going to the first active source so the sum is exact.
    """
    if tinygsm_ab_data_flops is not None or python_synth_ab_data_flops is not None:
        for ab_name, ab_val in (
            ("tinygsm_ab_data_flops", tinygsm_ab_data_flops),
            ("python_synth_ab_data_flops", python_synth_ab_data_flops),
        ):
            if ab_val is not None and (type(ab_val) is not int or ab_val < 0):
                raise ValueError(f"{ab_name} must be a non-negative integer (got {ab_val!r})")
        tg_ab = 0 if tinygsm_ab_data_flops is None else tinygsm_ab_data_flops
        py_ab = 0 if python_synth_ab_data_flops is None else python_synth_ab_data_flops
        if not tinygsm_qwen_passed and tg_ab > 0:
            raise ValueError(
                f"tinygsm_ab_data_flops must be 0 or None when tinygsm_qwen_passed=False "
                f"(got {tg_ab!r})"
            )
        if not python_synth_qwen_passed and py_ab > 0:
            raise ValueError(
                f"python_synth_ab_data_flops must be 0 or None when "
                f"python_synth_qwen_passed=False (got {py_ab!r})"
            )
        if ab_preflight_data_flops > 0 and (tg_ab + py_ab) != ab_preflight_data_flops:
            raise ValueError(
                f"tinygsm_ab_data_flops ({tg_ab}) + python_synth_ab_data_flops ({py_ab}) "
                f"!= ab_preflight_data_flops ({ab_preflight_data_flops})"
            )
        smol_ab = mag_ab = 0
        if py_ab > 0:
            assert smoltalk_py_data_flops is not None and magicoder_py_data_flops is not None
            py_denom = smoltalk_py_data_flops + magicoder_py_data_flops
            smol_ab = (py_ab * smoltalk_py_data_flops) // py_denom
            mag_ab = py_ab - smol_ab
        return tg_ab, smol_ab, mag_ab
    if ab_preflight_data_flops <= 0:
        return 0, 0, 0
    active_weights: list[tuple[str, int]] = []
    if tinygsm_qwen_passed:
        assert tinygsm_data_flops is not None
        active_weights.append(("tg", tinygsm_data_flops))
    if python_synth_qwen_passed:
        assert smoltalk_py_data_flops is not None and magicoder_py_data_flops is not None
        active_weights.append(("smol", smoltalk_py_data_flops))
        active_weights.append(("mag", magicoder_py_data_flops))
    if not active_weights:
        raise ValueError("ab_preflight_data_flops must be 0 when all Qwen SFT lanes are False")
    denom = sum(weight for _, weight in active_weights)
    alloc: dict[str, int] = {}
    rem = ab_preflight_data_flops
    for key, weight in active_weights[1:]:
        share = (ab_preflight_data_flops * weight) // denom
        alloc[key] = share
        rem -= share
    alloc[active_weights[0][0]] = rem
    return alloc.get("tg", 0), alloc.get("smol", 0), alloc.get("mag", 0)


def emit_qwen_sft_data_config(
    out_path: str | Path,
    *,
    tinygsm_data_flops: int | None = None,
    smoltalk_py_data_flops: int | None = None,
    magicoder_py_data_flops: int | None = None,
    tinygsm_qwen_passed: bool = True,
    python_synth_qwen_passed: bool = True,
    ab_preflight_data_flops: int = 0,
    tinygsm_ab_data_flops: int | None = None,
    python_synth_ab_data_flops: int | None = None,
    oversupplied_val_fraction: float = DEFAULT_OVERSUPPLIED_SFT_VAL_FRACTION,
    notes: str = "",
) -> dict[str, Any]:
    """Write a `prepare_data` SFT config with the Qwen-selected sources and their FLOPs."""
    if type(tinygsm_qwen_passed) is not bool:
        raise ValueError(f"tinygsm_qwen_passed must be bool (got {tinygsm_qwen_passed!r})")
    if type(python_synth_qwen_passed) is not bool:
        raise ValueError(
            f"python_synth_qwen_passed must be bool (got {python_synth_qwen_passed!r})"
        )
    _validate_source_flops(
        "tinygsm_data_flops",
        tinygsm_data_flops,
        passed=tinygsm_qwen_passed,
        flag_name="tinygsm_qwen_passed",
    )
    for name, val in (
        ("smoltalk_py_data_flops", smoltalk_py_data_flops),
        ("magicoder_py_data_flops", magicoder_py_data_flops),
    ):
        _validate_source_flops(
            name, val, passed=python_synth_qwen_passed, flag_name="python_synth_qwen_passed"
        )
    if type(ab_preflight_data_flops) is not int or ab_preflight_data_flops < 0:
        raise ValueError(
            f"ab_preflight_data_flops must be a non-negative integer (got "
            f"{ab_preflight_data_flops!r})"
        )
    if not (0.0 < oversupplied_val_fraction <= 0.05):
        raise ValueError(
            f"oversupplied_val_fraction must be in (0, 0.05]; got {oversupplied_val_fraction!r}"
        )

    tg_ab, smol_ab, mag_ab = _allocate_sft_ab_flops(
        tinygsm_qwen_passed=tinygsm_qwen_passed,
        python_synth_qwen_passed=python_synth_qwen_passed,
        tinygsm_data_flops=tinygsm_data_flops,
        smoltalk_py_data_flops=smoltalk_py_data_flops,
        magicoder_py_data_flops=magicoder_py_data_flops,
        ab_preflight_data_flops=ab_preflight_data_flops,
        tinygsm_ab_data_flops=tinygsm_ab_data_flops,
        python_synth_ab_data_flops=python_synth_ab_data_flops,
    )
    total_ab = tg_ab + smol_ab + mag_ab
    ab_comment_suffix = (
        f" Incremental SFT A/B pre-flight FLOPs allocated: tinygsm={tg_ab:,}, "
        f"smoltalk_py={smol_ab:,}, "
        f"magicoder_py={mag_ab:,} (total={total_ab:,})."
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

    if tinygsm_qwen_passed:
        assert tinygsm_data_flops is not None
        sft_sources["final_tinygsm_qwen"] = {
            "registry": "tinygsm",
            "filter": "scripts.data_audit.reviewed_sft_clean:keep_tinygsm_qwen_selected",
            "val_fraction": oversupplied_val_fraction,
            "data_flops": tinygsm_data_flops + tg_ab,
            "notes": (
                notes
                or "Qwen4-35B-A3B blind-question pre-packing selection over sandbox-verified "
                "TinyGSM"
            )
            + (f" (+{tg_ab:,} incremental A/B FLOPs)" if tg_ab > 0 else ""),
        }
    else:
        sft_sources["final_tinygsm_clean"] = {
            "registry": "tinygsm",
            "filter": "scripts.data_audit.reviewed_sft_clean:keep_tinygsm_clean_pool",
            "val_fraction": oversupplied_val_fraction,
            "data_flops": 0,
            "notes": notes
            or (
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
            "notes": (
                notes
                or "Qwen4-35B-A3B spec+logic pre-packing selection over concise pure-stdlib "
                "SmolTalk Python"
            )
            + (f" (+{smol_ab:,} incremental A/B FLOPs)" if smol_ab > 0 else ""),
        }
        sft_sources["final_magicoder_py_qwen"] = {
            "registry": "magicoder",
            "filter": "scripts.data_audit.reviewed_sft_clean:keep_magicoder_py_qwen_selected",
            "val_fraction": oversupplied_val_fraction,
            "data_flops": magicoder_py_data_flops + mag_ab,
            "notes": (
                notes
                or "Qwen4-35B-A3B spec+logic pre-packing selection over concise sandbox-clean "
                "Magicoder Python"
            )
            + (f" (+{mag_ab:,} incremental A/B FLOPs)" if mag_ab > 0 else ""),
        }
    else:
        sft_sources["final_smoltalk_py_clean"] = {
            "registry": "smoltalk",
            "filter": "scripts.data_audit.reviewed_sft_clean:keep_smoltalk_python_synth",
            "val_fraction": oversupplied_val_fraction,
            "data_flops": 0,
            "notes": notes
            or (
                "Automatic fallback to deterministically cleaned SmolTalk Python pool "
                "(Lane 2 Qwen check gate did not pass; no allowlist required)"
            ),
        }
        sft_sources["final_magicoder_py_clean"] = {
            "registry": "magicoder",
            "filter": "scripts.data_audit.reviewed_sft_clean:keep_magicoder_python_synth",
            "val_fraction": oversupplied_val_fraction,
            "data_flops": 0,
            "notes": notes
            or (
                "Automatic fallback to deterministically cleaned Magicoder Python pool "
                "(Lane 2 Qwen check gate did not pass; no allowlist required)"
            ),
        }

    cfg = {
        "comment": (
            "SFT data config with Qwen4-35B-A3B pre-packing selection (Lanes 1-2), "
            "per-lane automatic "
            "deterministic fallback, and metered C_data (data_flops, incl. incremental SFT "
            "thinking A/B "
            "pre-flight FLOPs). Scarce native pools (final_gsm8k, final_mbpp) use "
            "val_fraction=0.0; "
            f"oversupplied pools use val_fraction={oversupplied_val_fraction}. "
            f"Lane status: tinygsm_qwen_passed={tinygsm_qwen_passed}, "
            f"python_synth_qwen_passed={python_synth_qwen_passed}." + ab_comment_suffix
        ),
        "sft": sft_sources,
    }
    Path(out_path).write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return cfg
