"""Shared SFT clean constants, tokenizer length helper, allowlist/cache I/O, and facade lookup."""

from __future__ import annotations

import gzip
import json
import math
import os
import re
import sys
from fractions import Fraction
from functools import cache
from hashlib import sha256
from pathlib import Path
from typing import Any

from nanochat.datapipe import doc_key

MAX_SFT_BPE_TOKENS = 1025  # seq_len (1024) + 1 BOS/target shift -> guarantees clipped_examples == 0
MAX_PYTHON_SYNTH_FIRST_BLOCK_BPE = 512  # matches fixed 512-token greedy evaluation solver
MAX_PYTHON_SYNTH_PRE_PROSE_BPE = 100  # caps verbose preamble chatter before ```python
MAX_METAMATH_PER_PARENT = 2  # covers all 6,859 distinct clean GSM8K parents at ~13.5K rows (0 FLOPs)
DEFAULT_OVERSUPPLIED_SFT_VAL_FRACTION = 0.003  # yields >=150 internal val rows for 8-GPU match_validation
TINYGSM_EXEC_CACHE_SHA256 = "e6f1f48fcfb4d22a00b4024e1b071e12a39c32a62a928ab8209375b138c482d2"

_HEX40_RE = re.compile(r"^[0-9a-f]{40}$")
_TOKENIZER = None


def _facade(name: str, fallback: Any) -> Any:
    """Resolve `name` through the `reviewed_sft_clean` facade when loaded so mock patches work."""
    mod = sys.modules.get("scripts.data_audit.reviewed_sft_clean")
    if mod is not None:
        return getattr(mod, name, fallback)
    return fallback


def _get_tok() -> Any:
    global _TOKENIZER
    if _TOKENIZER is None:
        from nanochat.tokenizer import get_tokenizer

        _TOKENIZER = get_tokenizer()
    return _TOKENIZER


def rendered_sft_token_length(document: dict[str, Any]) -> int:
    """Exact rendered token length under the fixed nanochat 32K BPE tokenizer."""
    tok = _facade("_get_tok", _get_tok)()
    ids, _ = tok.render_conversation(document, max_tokens=None)
    return len(ids)


@cache
def _load_exec_cache(path_str: str, expected_sha256: str | None = None) -> dict[str, Fraction]:
    raw_bytes = Path(path_str).read_bytes()
    pin = expected_sha256
    if pin is None and Path(path_str).name == "tinygsm_exec_cache.json.gz":
        pin = TINYGSM_EXEC_CACHE_SHA256
    if pin is not None:
        if not isinstance(pin, str) or not pin.strip():
            raise ValueError(f"Exec cache SHA-256 pin must be non-empty for {path_str}")
        actual = sha256(raw_bytes).hexdigest()
        if actual != pin:
            raise ValueError(f"Exec cache SHA-256 mismatch for {path_str}: expected {pin}, got {actual}")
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
    """Load `CS433_TINYGSM_EXEC_CACHE` with fail-closed `CS433_TINYGSM_EXEC_CACHE_SHA256` verification."""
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
    raw = Path(path_str).read_bytes()
    actual = sha256(raw).hexdigest()
    if expected_sha256 and actual != expected_sha256:
        raise ValueError(f"Allowlist SHA-256 mismatch for {path_str}: expected {expected_sha256}, got {actual}")
    lower = path_str.lower()
    if lower.endswith(".json.gz"):
        payload = json.loads(gzip.decompress(raw).decode("utf-8"))
        keys = payload.get("doc_keys") if isinstance(payload, dict) else payload
        if not isinstance(keys, list) or not all(isinstance(k, str) and _HEX40_RE.fullmatch(k) for k in keys):
            raise ValueError(f"Invalid doc_key allowlist in {path_str}")
        return frozenset(keys)
    if lower.endswith(".txt.gz"):
        lines = gzip.decompress(raw).decode("utf-8").splitlines()
        keys = [line.strip() for line in lines if line.strip()]
        if not all(_HEX40_RE.fullmatch(k) for k in keys):
            raise ValueError(f"Invalid line-delimited 40-hex doc_key allowlist in {path_str}")
        return frozenset(keys)
    payload = json.loads(raw.decode("utf-8"))
    keys = payload.get("doc_keys") if isinstance(payload, dict) else payload
    if not isinstance(keys, list) or not all(isinstance(k, str) and _HEX40_RE.fullmatch(k) for k in keys):
        raise ValueError(f"Invalid doc_key allowlist in {path_str}")
    return frozenset(keys)


def _check_env_allowlist(document: dict[str, Any], path_var: str, sha_var: str) -> bool:
    path_str = os.environ.get(path_var)
    if not path_str:
        raise RuntimeError(f"Qwen-selected filter requires {path_var} pointing to a pinned doc_key allowlist JSON")
    sha_str = os.environ.get(sha_var, "")
    if not sha_str:
        raise RuntimeError(f"Qwen-selected filter requires {sha_var} SHA-256 pin")
    return doc_key(document) in _load_pinned_allowlist(path_str, sha_str)


def required_datapipe_val_buffer(selected_count: int, val_fraction: float) -> int:
    """Exact minimum extra Qwen-admitted buffer rows so `train.jsonl` keeps >= `selected_count` rows."""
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
    raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
    Path(out_path).write_bytes(raw)
    return {
        "path": str(out_path),
        "sha256": sha256(raw).hexdigest(),
        "total_keys": len(keys),
        "selected_count": selected_unique,
        "val_buffer_count": buffer_added,
        "has_datapipe_val_sentinel_buffer": buffer_added > 0,
    }
