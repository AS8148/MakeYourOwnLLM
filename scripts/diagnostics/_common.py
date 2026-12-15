"""Shared constants, hashing, JSON parsing, and checkpoint helpers for diagnostics."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import subprocess
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from typing import Any
from unittest.mock import patch

REPO_ROOT = Path(__file__).resolve().parents[2]
COURSE_REVISION = "a5c7c4a7b1d650e1f2e990788f28ffd1d75088e0"
BUDGET_FLOPS = 3_000_000_000_000_000_000

PROTECTED_COURSE_PATHS = frozenset({
    "scripts/evaluate.py",
    "scripts/chat_rl.py",
    "scripts/prepare_data.py",
    "scripts/tok_train.py",
    "scripts/make_submission.py",
    "solvers/default.py",
    "tasks/eval_suite.py",
    "tasks/gsm8k.py",
    "tasks/mbpp.py",
    "tasks/metamath.py",
    "tasks/tinygsm.py",
    "tasks/smoltalk.py",
    "tasks/magicoder.py",
    "nanochat/__init__.py",
    "nanochat/checkpoint_manager.py",
    "nanochat/common.py",
    "nanochat/compute.py",
    "nanochat/engine.py",
    "nanochat/execution.py",
    "nanochat/flash_attention.py",
    "nanochat/inference.py",
    "nanochat/optim.py",
    "nanochat/tokenizer.py",
    "nanochat/rl.py",
    "nanochat/datapipe.py",
    "nanochat/dataset.py",
    "nanochat/rl_exclude.json",
    "data/val/math_val.jsonl",
    "data/val/code_val.jsonl",
})

EVALUATOR_COURSE_PATHS = (
    "scripts/evaluate.py",
    "scripts/make_submission.py",
    "solvers/default.py",
    "tasks/eval_suite.py",
    *(
        f"nanochat/{stem}.py"
        for stem in (
            "__init__",
            "checkpoint_manager",
            "common",
            "compute",
            "engine",
            "execution",
            "flash_attention",
            "inference",
            "optim",
            "tokenizer",
        )
    ),
)

_RELEASED_VAL_FILES = ("math_val.jsonl", "code_val.jsonl")
_KNOWN_COURSE_BLOBS = PROTECTED_COURSE_PATHS | frozenset(f"data/val/{name}" for name in _RELEASED_VAL_FILES)

_SHA256_RE = re.compile(r"[0-9a-f]{64}")
_CHECKPOINT_ID_RE = re.compile(r"(base|sft|rl):([^:\s/\\]+):([0-9]+)")


def require(predicate: object, message: str) -> None:
    """Raise ValueError with `message` when `predicate` is falsy."""
    if not predicate:
        raise ValueError(message)


def sha256_bytes(data: bytes) -> str:
    """Return the hex SHA-256 digest of raw bytes."""
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: str | Path) -> str:
    """Return the hex SHA-256 digest of a file streamed in 1 MiB blocks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_json(value: Any) -> str:
    """Return the canonical sorted-key JSON SHA-256 digest of `value`."""
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return sha256_bytes(encoded)


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate JSON object key")
    return result


def _bad_constant(value: str) -> Any:
    raise ValueError(f"invalid JSON number {value}")


def decode_json(payload: str | bytes) -> Any:
    """Parse strict JSON rejecting duplicate keys and NaN/Infinity constants."""
    text_data = payload.decode("utf-8") if isinstance(payload, bytes) else payload
    return json.loads(text_data, object_pairs_hook=_unique_object, parse_constant=_bad_constant)


def read_json(path: str | Path) -> dict[str, Any]:
    """Read and strictly decode a JSON object from `path`."""
    target = Path(path)
    value = decode_json(target.read_bytes())
    require(isinstance(value, dict), f"{target}: expected JSON object")
    return value


def source_revision(root: Path | None = None) -> str | None:
    """Return the current git HEAD commit hash, or None outside a git checkout."""
    cwd = REPO_ROOT if root is None else Path(root)
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=cwd, stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


@cache
def course_file_sha256(name: str) -> str:
    """Return the SHA-256 digest of a protected course file at COURSE_REVISION from git."""
    require(name in _KNOWN_COURSE_BLOBS, f"no protected course pin for {name}")
    env = {**os.environ, "GIT_NO_REPLACE_OBJECTS": "1"}
    try:
        proc = subprocess.run(
            ["git", "show", f"{COURSE_REVISION}:{name}"],
            cwd=REPO_ROOT,
            env=env,
            capture_output=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ValueError(f"cannot resolve protected course blob {name} at {COURSE_REVISION} in {REPO_ROOT}") from exc
    return sha256_bytes(proc.stdout)


def check_course_files(paths: Any, *, root: Path | None = None) -> dict[str, str]:
    """Verify working-tree files match COURSE_REVISION bit-for-bit."""
    base = (REPO_ROOT if root is None else Path(root)).resolve()
    verified: dict[str, str] = {}
    for name in paths:
        require(name in PROTECTED_COURSE_PATHS, f"no protected course pin for {name}")
        expected = course_file_sha256(name)
        target = base / name
        require(
            target.resolve() == target and target.is_file() and sha256_file(target) == expected,
            f"protected course source differs from {COURSE_REVISION}: {name}",
        )
        verified[name] = expected
    return verified


def is_sha256(value: object) -> bool:
    """True iff `value` is a 64-character lowercase hexadecimal SHA-256 digest."""
    return isinstance(value, str) and _SHA256_RE.fullmatch(value) is not None


def is_nonneg_number(value: object) -> bool:
    """True iff `value` is a finite non-negative int or float (excluding bool)."""
    return type(value) in (int, float) and (type(value) is int or math.isfinite(value)) and value >= 0


def is_nonneg_int(value: object) -> bool:
    """True iff `value` is a non-negative integer (excluding bool)."""
    return type(value) is int and value >= 0


def is_nonblank_text(value: object) -> bool:
    """True iff `value` is a non-empty, non-whitespace string."""
    return isinstance(value, str) and bool(value.strip())


def parse_checkpoint_id(value: str) -> tuple[str, str, int]:
    """Parse `stage:tag:step` into `(stage, tag, step)` or raise ValueError."""
    require(isinstance(value, str), f"invalid checkpoint id: {value!r}")
    match = _CHECKPOINT_ID_RE.fullmatch(value)
    require(match is not None, f"expected stage:tag:step checkpoint id, got {value!r}")
    stage, tag, step_str = match.groups()
    step = int(step_str)
    require(tag not in {".", ".."} and step >= 0, f"invalid checkpoint id: {value!r}")
    return stage, tag, step


def is_checkpoint_id(value: object) -> bool:
    """True iff `value` matches `stage:tag:step` with a safe non-dot tag."""
    if not isinstance(value, str):
        return False
    try:
        parse_checkpoint_id(value)
    except ValueError:
        return False
    return True


def _equal_number(actual: object, expected: float) -> bool:
    """Compare non-negative numbers with float64 tolerance (handles >2^53 datapipe FLOPs)."""
    return is_nonneg_number(actual) and math.isclose(float(actual), float(expected), rel_tol=1e-14, abs_tol=0.0)


def make_receipt(tool: str, run_id: str, *, status: str, scope: str, **fields: Any) -> dict[str, Any]:
    """Build a schema_version=1 diagnostic receipt dictionary."""
    return {
        "schema_version": 1,
        "tool": tool,
        "run_id": run_id,
        "status": status,
        "scope": scope,
        **fields,
    }


@contextmanager
def _cpu_offline_imports():
    """Force offline CPU-only imports so FlashAttention CUDA discovery never triggers."""
    import torch

    with (
        patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1"}),
        patch.object(torch.cuda, "is_available", return_value=False),
        patch.object(torch.cuda, "device_count", return_value=0),
    ):
        yield


def checkpoint_model_config(config: dict[str, Any]) -> Any:
    """Validate a saved `model_config` dict and construct a `GPTConfig`."""
    from nanochat.checkpoint_manager import _patch_missing_config_keys
    from nanochat.gpt import GPTConfig

    require(isinstance(config, dict) and bool(config), "missing resolved model_config")
    valid_fields = set(GPTConfig.__dataclass_fields__)
    require(set(config) <= valid_fields, f"unknown GPTConfig fields: {sorted(set(config) - valid_fields)}")
    kwargs = config.copy()
    _patch_missing_config_keys(kwargs)
    return GPTConfig(**kwargs)


def load_checkpoint_model(checkpoint_path: Path, meta_path: Path, device: Any) -> tuple[Any, dict[str, Any]]:
    """Load a `GPT` model and metadata dictionary from explicit checkpoint/meta paths."""
    import torch

    from nanochat.gpt import GPT

    meta = read_json(meta_path)
    config = checkpoint_model_config(meta["model_config"])
    with torch.device("meta"):
        model = GPT(config)
    model.to_empty(device=device)
    model.init_weights()
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    cleaned = {k.removeprefix("_orig_mod."): v for k, v in state.items()}
    model.load_state_dict(cleaned, strict=True, assign=True)
    model.eval()
    return model, meta
