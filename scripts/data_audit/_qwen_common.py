"""Small helpers shared by the Qwen modules, with no heavy imports.

Canonical JSON, SHA-256 of text, one-sided Clopper-Pearson bounds for the gates of the check
suites, the number of active parameters of the served model, the usage summary of a reply log
(tokens and data FLOPs, `2 * active parameters * tokens`) and the writer of worker queues. No
torch, pyarrow, datasets or nanochat import, so the HTTP runners and worker processes stay light.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable
from hashlib import sha256
from pathlib import Path
from typing import Any

if __package__:
    from ._qwen_snapshot_config import (
        REFERENCE_PRE_RUN_ACTIVE_PARAMS_QWEN4_35B_A3B,
        load_active_params_from_snapshot_config,
    )
else:
    from _qwen_snapshot_config import (
        REFERENCE_PRE_RUN_ACTIVE_PARAMS_QWEN4_35B_A3B,
        load_active_params_from_snapshot_config,
    )


def json_canonical(value: Any) -> str:
    """Serialize `value` to canonical compact UTF-8 JSON with sorted keys."""
    return json.dumps(
        value, ensure_ascii=False, allow_nan=False, sort_keys=True, separators=(",", ":")
    )


def sha256_text(text: str) -> str:
    """Return the hex SHA-256 digest of UTF-8 encoded `text`."""
    return sha256(text.encode("utf-8")).hexdigest()


def _binom_cdf_le(k: int, n: int, p: float) -> float:
    """Exact P(Bin(n, p) <= k) using log-space summation."""
    if k < 0:
        return 0.0
    if k >= n:
        return 1.0
    if p <= 0.0:
        return 1.0
    if p >= 1.0:
        return 0.0
    log_p = math.log(p)
    log_q = math.log1p(-p)
    log_n_fact = math.lgamma(n + 1)
    logs = [
        log_n_fact - math.lgamma(i + 1) - math.lgamma(n - i + 1) + i * log_p + (n - i) * log_q
        for i in range(k + 1)
    ]
    m = max(logs)
    return min(1.0, math.exp(m) * sum(math.exp(x - m) for x in logs))


def clopper_pearson_lower(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1 - alpha) lower confidence bound for k/n."""
    if n <= 0 or k <= 0:
        return 0.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        tail_ge = 1.0 - _binom_cdf_le(k - 1, n, mid)
        if tail_ge < alpha:
            lo = mid
        else:
            hi = mid
    return lo


def clopper_pearson_upper(k: int, n: int, alpha: float = 0.05) -> float:
    """Exact one-sided (1 - alpha) upper confidence bound for k/n."""
    if n <= 0 or k >= n:
        return 1.0
    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if _binom_cdf_le(k, n, mid) > alpha:
            lo = mid
        else:
            hi = mid
    return hi


def rate_block(hits: int, total: int, *, bound_kind: str, alpha: float = 0.05) -> dict[str, Any]:
    """Return hit count, total, rounded rate, and one-sided Clopper-Pearson bound."""
    rate = hits / total if total else 0.0
    bound = (
        clopper_pearson_lower(hits, total, alpha)
        if bound_kind == "lower"
        else clopper_pearson_upper(hits, total, alpha)
    )
    return {
        "hits": hits,
        "total": total,
        "rate": round(rate, 4),
        f"cp95_{bound_kind}": round(bound, 4),
    }


def resolve_active_params(
    *,
    active_params: int | None = None,
    snapshot_config_path: Any = None,
    prefer_explicit: bool = False,
    explicit_source: str = "explicit_caller",
    default_source: str = "reference_estimate",
) -> tuple[int, str, str | None]:
    """Resolve `(active_params, source_label, snapshot_config_sha256)` for C_data metering.

    When `prefer_explicit=True` and `active_params is not None`, short-circuits
    immediately without reading `snapshot_config_path`.
    """
    if prefer_explicit and active_params is not None:
        return int(active_params), explicit_source, None
    if snapshot_config_path is not None:
        info = load_active_params_from_snapshot_config(snapshot_config_path)
        return int(info["active_params"]), str(info["source"]), info.get("config_sha256")
    if active_params is not None:
        return int(active_params), explicit_source, None
    return REFERENCE_PRE_RUN_ACTIVE_PARAMS_QWEN4_35B_A3B, default_source, None


def build_usage_summary(
    *,
    prompt_tokens: int,
    completion_tokens: int,
    active_params: int,
    active_params_source: str,
    snapshot_config_sha256: str | None,
    scored: int,
    abstained: int,
    unusable: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the standardized reply log usage and C_data summary dictionary."""
    total_tokens = prompt_tokens + completion_tokens
    summary: dict[str, Any] = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "active_params": active_params,
        "active_params_source": active_params_source,
        "snapshot_config_sha256": snapshot_config_sha256,
        "c_data_flops": 2 * active_params * total_tokens,
        "scored": scored,
        "abstained": abstained,
        "unusable": unusable,
    }
    if extra:
        summary.update(extra)
    return summary


def write_worker_queue(
    rendered_items: Iterable[tuple[str, str]],
    out_path: Any,
    *,
    case_type: str,
    mode: str,
    label: str,
    max_prompt_tokens: int,
    max_completion_tokens: int,
    enable_thinking: bool,
) -> dict[str, Any]:
    """Write a canonical `qwen_selection_worker.py` JSONL queue and return its SHA-256 manifest."""
    path = Path(out_path)
    lines: list[bytes] = []
    seen: set[str] = set()
    for case_id, prompt in rendered_items:
        if case_id in seen:
            raise ValueError(f"duplicate {label} queue case_id: {case_id}")
        seen.add(case_id)
        row = {
            "id": case_id,
            "prompt": prompt,
            "type": case_type,
            "mode": mode,
            "max_prompt_tokens": int(max_prompt_tokens),
            "max_completion_tokens": int(max_completion_tokens),
            "enable_thinking": bool(enable_thinking),
        }
        lines.append((json_canonical(row) + "\n").encode("utf-8"))
    payload = b"".join(lines)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return {
        "path": str(path),
        "queue_sha256": sha256(payload).hexdigest(),
        "case_count": len(lines),
        "enable_thinking": bool(enable_thinking),
        "max_prompt_tokens_total": len(lines) * int(max_prompt_tokens),
        "max_completion_tokens_total": len(lines) * int(max_completion_tokens),
    }
