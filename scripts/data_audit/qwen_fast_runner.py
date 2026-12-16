"""Ask Qwen about every case of a queue through a local vLLM server, fast, and log each reply.

This runner scored the production queues of the Qwen data selection. It does the same job as
`qwen_selection_worker` and writes the same reply log (`--receipt`, JSONL, format
`qwen-selection-v1`, read by the `load_*_replies_from_receipt` functions of the check modules),
reusing that module's checks of each reply, but is built for throughput on 4 GPUs:

- requests go to one data-parallel server (`--endpoint`) or to several replicas (`--endpoints`),
  always to the replica with the fewest requests in flight;
- HTTP connections are kept alive and transient errors (429, 502-504, resets) are retried with
  backoff within each request's deadline;
- prompts can be tokenized locally with the snapshot's tokenizer (`--local-tokenizer`), checked
  against the token ids the server echoes, instead of one `/tokenize` call per case;
- cases are sent in length-sorted batches of the same type and thinking mode, controls first, so
  the server's prefix cache is reused;
- the log is fsynced in groups: each batch of `submit` lines before it is sent, completions every
  `--fsync-batch-size` lines;
- optional: JSON-constrained decoding for cases without thinking (`--structured-json`), a cap on
  thinking tokens (`--thinking-budget`), and an in-process vLLM backend (`--backend offline-vllm`).

A run resumes from its log after a crash or preemption: a lock file prevents two runners on one
log, SIGTERM drains in-flight requests before exiting with code 143, and `--require-complete`
exits with code 2 while cases remain. The token counts of the log give the data FLOPs
`2 * active parameters * tokens`, with the active parameters read from the snapshot's config.json
(`--snapshot-config`). Usage (server started with `runs/qwen_h100_serve.sh`):

    python -m scripts.data_audit.qwen_fast_runner --queue queue.jsonl --queue-sha256 HEX \\
        --receipt replies.jsonl --schema qwen-selection-v1 \\
        --checkpoint Qwen/Qwen4-35B-A3B-FP8 --revision REVISION \\
        --endpoint http://127.0.0.1:8000 --concurrency 256 --local-tokenizer \\
        --snapshot-config SNAPSHOT/config.json --max-prompt-tokens 4096 \\
        --max-completion-tokens 256 --wall-seconds 86400 --request-timeout-seconds 240 \\
        --allow-cross-node-resume --require-complete --fsync-batch-size 256
"""

from __future__ import annotations

import argparse
import importlib
import importlib.util
import json
import math
import os
import random
import re
import resource
import signal
import subprocess
import sys
import threading
import time
from array import array
from collections import defaultdict
from collections.abc import Callable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeoutError
from contextlib import contextmanager, suppress
from dataclasses import dataclass
from fcntl import LOCK_EX, LOCK_NB, flock
from pathlib import Path, PurePosixPath
from queue import Empty, SimpleQueue
from threading import Event, Lock
from typing import Any

import requests
import urllib3.exceptions as urllib3_exc
from requests.adapters import HTTPAdapter

if __package__:
    from . import qwen_selection_worker as worker
    from ._qwen_common import resolve_active_params
    from ._qwen_snapshot_config import REFERENCE_PRE_RUN_ACTIVE_PARAMS_QWEN4_35B_A3B
else:
    import qwen_selection_worker as worker
    from _qwen_common import resolve_active_params
    from _qwen_snapshot_config import REFERENCE_PRE_RUN_ACTIVE_PARAMS_QWEN4_35B_A3B


RUNNER_VERSION = "qwen-fast-runner-v1"
SCHEMA = worker.SCHEMA
MAX_WALL_SECONDS = worker.MAX_WALL_SECONDS
MAX_RESPONSE_BYTES = worker.MAX_RESPONSE_BYTES
NS = worker.NS

MAX_TOTAL_CONCURRENCY = 2048
DEFAULT_CONCURRENCY = 512
DEFAULT_FSYNC_BATCH_SIZE = 128
DEFAULT_FSYNC_INTERVAL_SECONDS = 5.0
DEFAULT_GRACEFUL_DRAIN_SECONDS = 25.0
DEFAULT_LOCK_WAIT_SECONDS = 0.0
DEFAULT_CHUNK_SIZE = 2048
DEFAULT_MAX_RETRIES = 3
RETRYABLE_STATUS_CODES = frozenset({429, 502, 503, 504})
MIN_THINKING_BUDGET = 16
THINKING_BUDGET_COMPLETION_HEADROOM = 96
THINKING_BUDGET_MODES = ("native", "vllm-xargs", "sglang-custom")
THINKING_KWARG_MODES = ("auto", "enable_thinking", "reasoning_effort")
DEFAULT_REASONING_EFFORT_TRUE = "low"
DEFAULT_REASONING_EFFORT_FALSE = "off"
DEFAULT_REASONING_PARSER = "qwen4"
_THINKING_BUDGET_PROBE_PROMPT = (
    'Compute 17*23 + 19*29 + 31*37 step by step, then reply ONLY with {"ok":true}.'
)
_THINKING_BUDGET_PROBE_BUDGET = 16
_THINKING_BUDGET_PROBE_MAX_COMPLETION = 160
_THINKING_BUDGET_PROBE_TOLERANCE = 12
_MAX_HTTP_ERROR_BODY_BYTES = 512
_UUID_RE = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)
_HAS_DETACHED_STRAGGLERS = False

_PRIORITY_ID_RE = re.compile(
    r"^(?:check|control|ctrl|calib"
    r"|fmc?:(?:planted|natural_negative|clean_positive):"
    r"|mm:(?:planted|natural_negative|clean_positive):"
    r"|py:(?:planted|natural_|clean_positive):"
    r"|planted:|natural:|gsm8k:|unit_scale:|arith_scale_trap:|convention:)",
    re.IGNORECASE,
)

WorkerError = worker.WorkerError
TransportError = worker.TransportError
Case = worker.Case
Deadline = worker.Deadline


# ---------------------------------------------------------------------------
# Strict JSON Schemas for optional --structured-json (enable_thinking=False ONLY)
# ---------------------------------------------------------------------------

STRUCTURED_JSON_SCHEMAS: dict[str, dict[str, Any]] = {
    "finemath_audit": {
        "anyOf": [
            {
                "type": "object",
                "properties": {
                    "status": {"const": "scored"},
                    "answers_asked_question": {"type": "string", "enum": ["yes", "no", "na"]},
                    "reasoning_valid": {"type": "string", "enum": ["valid", "flawed", "unclear"]},
                    "educational_substance": {"type": "string", "enum": ["high", "medium", "low"]},
                },
                "required": [
                    "status",
                    "answers_asked_question",
                    "reasoning_valid",
                    "educational_substance",
                ],
                "additionalProperties": False,
            },
            {
                "type": "object",
                "properties": {
                    "status": {"const": "abstain"},
                },
                "required": ["status"],
                "additionalProperties": False,
            },
        ]
    },
    "python_synth": {
        "anyOf": [
            {
                "type": "object",
                "properties": {
                    "status": {"const": "scored"},
                    "matches_spec": {"type": "string", "enum": ["yes", "no"]},
                    "logic_correct": {"type": "string", "enum": ["correct", "buggy"]},
                    "mbpp_relevance": {"type": "string", "enum": ["high", "medium", "low"]},
                },
                "required": [
                    "status",
                    "matches_spec",
                    "logic_correct",
                    "mbpp_relevance",
                ],
                "additionalProperties": False,
            },
            {
                "type": "object",
                "properties": {
                    "status": {"const": "abstain"},
                },
                "required": ["status"],
                "additionalProperties": False,
            },
        ]
    },
    "tinygsm": {
        "anyOf": [
            {
                "type": "object",
                "properties": {
                    "status": {"const": "answer"},
                    "answer": {"type": "string", "minLength": 1, "maxLength": 128},
                    "unit": {
                        "anyOf": [
                            {"type": "string", "minLength": 1, "maxLength": 64},
                            {"type": "null"},
                        ]
                    },
                },
                "required": ["status", "answer", "unit"],
                "additionalProperties": False,
            },
            {
                "type": "object",
                "properties": {
                    "status": {"const": "abstain"},
                },
                "required": ["status"],
                "additionalProperties": False,
            },
        ]
    },
}


def validate_structured_json_cases(cases: dict[str, Case] | list[Case]) -> None:
    """Strictly gate --structured-json to enable_thinking=False supported lanes."""
    iterable = cases.values() if isinstance(cases, dict) else cases
    for case in iterable:
        if case.enable_thinking:
            raise ValueError(
                f"--structured-json is strictly forbidden for enable_thinking=True case {case.id!r}"
            )
        if case.type not in STRUCTURED_JSON_SCHEMAS:
            raise ValueError(
                f"--structured-json does not support case type {case.type!r} (case {case.id!r}); "
                f"supported types: {sorted(STRUCTURED_JSON_SCHEMAS)}"
            )


def build_structured_response_format(case: Case) -> dict[str, Any]:
    """Return OpenAI/vLLM response_format JSON schema for an enable_thinking=False case."""
    if case.enable_thinking:
        raise ValueError(
            f"--structured-json is strictly forbidden for enable_thinking=True case {case.id!r}"
        )
    schema = STRUCTURED_JSON_SCHEMAS.get(case.type)
    if schema is None:
        raise ValueError(f"--structured-json does not support case type {case.type!r}")
    return {
        "type": "json_schema",
        "json_schema": {
            "name": f"cs433_{case.type}_v1",
            "strict": True,
            "schema": schema,
        },
    }


# ---------------------------------------------------------------------------
# Graceful Drain Coordination (SIGTERM / SIGINT)
# ---------------------------------------------------------------------------


class DrainState:
    """Thread-safe preemption drain coordinator with bounded shutdown deadline."""

    def __init__(self, drain_seconds: float = DEFAULT_GRACEFUL_DRAIN_SECONDS):
        """Start without a drain request; `drain_seconds` is the grace period after SIGTERM."""
        if not math.isfinite(drain_seconds) or drain_seconds < 0.0:
            raise WorkerError("graceful_drain_seconds must be a finite non-negative number")
        self.event = Event()
        self.drain_seconds = float(drain_seconds)
        self._lock = Lock()
        self._deadline_mono: float | None = None
        self._signal_num: int | None = None

    def trigger(self, signum: int | None = None) -> None:
        """Start draining: stop new requests and set the drain deadline once."""
        with self._lock:
            if self._deadline_mono is None:
                self._deadline_mono = time.monotonic() + self.drain_seconds
                self._signal_num = signum
        self.event.set()

    def is_draining(self) -> bool:
        return self.event.is_set()

    def remaining(self) -> float | None:
        """Seconds left before the drain deadline, or None when not draining."""
        with self._lock:
            if self._deadline_mono is None:
                return None
            return max(0.0, self._deadline_mono - time.monotonic())


# ---------------------------------------------------------------------------
# Reply log with group commits (same format as qwen_selection_worker)
# ---------------------------------------------------------------------------


class GroupCommitReplyLog:
    """Append-only qwen-selection-v1 JSONL ledger with deadlock-free two-lock group-commit
    os.fsync().

    Preserves the exact durability and replay rules of `qwen_selection_worker.ReplyLog`:
    - Exclusive non-blocking flock (with optional bounded `--lock-wait-seconds` retry for NFSv4
    lease
      expiration), same-boot or optional `--allow-cross-node-resume` verification, and
      torn-trailing-line
      truncation on resume.
    - Strict two-lock ordering (`self._io_lock` -> `self.lock`; NEVER acquire `_io_lock` inside
      `with self.lock:`) so worker threads staging completions under `self.lock` never stall on
      `os.fsync()`
      while preserving strict FIFO `at_unix_ns` monotonicity in the written stream.
    - `append_and_flush()` writes + flushes + `os.fsync()`s immediately (used for the
      `run` header, interrupted closures on resume, and every `submit` batch BEFORE its
      HTTP requests are dispatched).
    - `append_complete()` buffers completions and triggers a group-commit `os.fsync()`
      every `fsync_batch_size` completions, every `fsync_interval_seconds`, or immediately
      (blocking) on `budget_violation`.
    - `seal()` drains remaining records and marks the ledger closed under `_io_lock` -> `self.lock`
      so any late-waking detached thread silently no-ops instead of hitting closed-fd `ValueError`.
    """

    def __init__(
        self,
        stream,
        manifest: dict[str, Any],
        cases: dict[str, Case],
        *,
        fsync_batch_size: int = DEFAULT_FSYNC_BATCH_SIZE,
        fsync_interval_seconds: float = DEFAULT_FSYNC_INTERVAL_SECONDS,
        allow_cross_node_resume: bool = False,
        lock_wait_seconds: float = DEFAULT_LOCK_WAIT_SECONDS,
        drain_state: DrainState | None = None,
    ):
        """Lock the reply log, replay its lines and remember what is already done."""
        if not worker._integer(fsync_batch_size, 1):
            raise WorkerError("fsync_batch_size must be a positive integer")
        if not math.isfinite(fsync_interval_seconds) or fsync_interval_seconds <= 0.0:
            raise WorkerError("fsync_interval_seconds must be a finite positive number")
        if not math.isfinite(lock_wait_seconds) or lock_wait_seconds < 0.0:
            raise WorkerError("lock_wait_seconds must be a finite non-negative number")
        self.stream = stream
        self._io_lock = Lock()
        self.lock = Lock()
        self.fsync_batch_size = int(fsync_batch_size)
        self.fsync_interval_seconds = float(fsync_interval_seconds)
        self.run_id = worker._digest(manifest)
        self.cases = cases
        self.pending: dict[str, dict[str, Any]] = {}
        self.finished: set[str] = set()
        self.stopped = Event()
        self.last_ns = 0
        self.fsync_count = 0
        self.cross_node_resumed = False
        self._buffer: list[bytes] = []
        self._buffered_completes = 0
        self._io_failed = False
        self._closed = False
        self._last_flush_mono = time.monotonic()

        header = {"event": "run", "run_id": self.run_id, **manifest}
        boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        lock_deadline = time.monotonic() + float(lock_wait_seconds)
        warned_lock = False
        while True:
            try:
                flock(stream.fileno(), LOCK_EX | LOCK_NB)
                break
            except BlockingIOError:
                if (
                    drain_state is not None and drain_state.is_draining()
                ) or time.monotonic() >= lock_deadline:
                    raise
                if not warned_lock:
                    print(
                        f"qwen_fast_runner: receipt file locked; waiting up to "
                        f"{lock_wait_seconds:.1f}s for lock release...",
                        file=sys.stderr,
                    )
                    warned_lock = True
                wait_step = min(1.0, max(0.05, lock_deadline - time.monotonic()))
                if drain_state is not None:
                    drain_state.event.wait(timeout=wait_step)
                else:
                    time.sleep(wait_step)

        stream.seek(0)
        first = self._read_line()
        if first is None:
            self.started_ns = time.time_ns()
            self.started_boot_ns = worker._boottime_ns()
            self.append_and_flush(
                [
                    {
                        **header,
                        "started_at_unix_ns": self.started_ns,
                        "started_at_boottime_ns": self.started_boot_ns,
                        "boot_id": boot_id,
                    }
                ]
            )
        else:
            self.started_ns = first.pop("started_at_unix_ns", None)
            self.last_ns = first.pop("at_unix_ns", None)
            self.started_boot_ns = first.pop("started_at_boottime_ns", None)
            header_boot_id = first.pop("boot_id", None)
            if header_boot_id != boot_id:
                if not allow_cross_node_resume:
                    raise WorkerError("receipt cannot resume on another boot")
                if (
                    not isinstance(header_boot_id, str)
                    or not _UUID_RE.fullmatch(header_boot_id)
                    or not worker._integer(self.started_boot_ns, 1)
                ):
                    raise WorkerError(
                        "receipt boot_id or started_at_boottime_ns invalid for cross-node resume"
                    )
                self.cross_node_resumed = True
            else:
                if not worker._integer(self.started_boot_ns, 1):
                    raise WorkerError("receipt cannot resume on another boot")
                if worker._boottime_ns() < self.started_boot_ns:
                    raise WorkerError("kernel clock moved backward since receipt start")
            if (
                first != header
                or not worker._integer(self.started_ns, 1)
                or self.last_ns != self.started_ns
            ):
                raise WorkerError("receipt manifest does not match this run")
            while (record := self._read_line()) is not None:
                self._replay(record)
        if not worker._integer(self.last_ns, 1) or time.time_ns() < self.last_ns:
            raise WorkerError("clock moved backward since the receipt was written")
        if self.stopped.is_set():
            raise WorkerError("receipt contains a replica budget violation; cannot resume")

    def _read_line(self) -> dict[str, Any] | None:
        """Read one complete line, cutting off a torn last line left by a crash."""
        start = self.stream.tell()
        line = self.stream.readline()
        if not line:
            return None
        if not line.endswith(b"\n"):
            self.stream.truncate(start)
            self.stream.seek(start)
            os.fsync(self.stream.fileno())
            self.fsync_count += 1
            return None
        try:
            result = worker._decode(line)
        except (ValueError, RecursionError):
            raise WorkerError("malformed receipt record") from None
        if not isinstance(result, dict):
            raise WorkerError("invalid receipt record")
        return result

    def identity(self, case: Case) -> dict[str, str]:
        """Fields that tie a log line to its case and to this run."""
        return {
            "id": case.id,
            "type": case.type,
            "mode": case.mode,
            "row_sha256": case.row_sha256,
            "request_id": worker._digest([self.run_id, case.id, case.row_sha256]),
            "run_id": self.run_id,
        }

    def _replay(self, record: dict[str, Any]) -> None:
        """Apply one logged event to the in-memory state, refusing inconsistent lines."""
        case_id = record.get("id")
        case = self.cases.get(case_id) if isinstance(case_id, str) else None
        now = record.get("at_unix_ns")
        if (
            case is None
            or case_id in self.finished
            or not worker._integer(now, self.last_ns)
            or any(record.get(key) != value for key, value in self.identity(case).items())
        ):
            raise WorkerError("invalid or duplicate receipt case/request identity")
        self.last_ns = now
        event = record.get("event")
        if event == "submit" and case_id not in self.pending:
            if (
                not worker._integer(record.get("reserved_prompt_tokens"), 1)
                or record["reserved_prompt_tokens"] > case.max_prompt_tokens
                or record.get("reserved_completion_tokens") != case.max_completion_tokens
            ):
                raise WorkerError("invalid receipt reservation")
            self.pending[case_id] = record
        elif event == "complete" and case_id in self.pending:
            del self.pending[case_id]
            self.finished.add(case_id)
            if record.get("reason") == "budget_violation":
                self.stopped.set()
        elif event == "skip" and case_id not in self.pending:
            self.finished.add(case_id)
        else:
            raise WorkerError("invalid or duplicate receipt event")

    def _stage_locked(self, record: dict[str, Any]) -> None:
        """Time-stamp a record and add it to the write buffer (lock held)."""
        now = record.get("started_at_unix_ns", time.time_ns())
        if now < self.last_ns:
            self.stopped.set()
            raise WorkerError("clock moved backward during scoring")
        stamped = {**record, "at_unix_ns": now}
        self._buffer.append((worker._json(stamped) + "\n").encode("utf-8"))
        self.last_ns = now
        if record.get("reason") == "budget_violation":
            self.stopped.set()

    def _drain_and_fsync(self, *, blocking: bool) -> None:
        """Drain staged buffer and fsync under strict `_io_lock` -> `self.lock` order."""
        if not self._io_lock.acquire(blocking=blocking):
            return
        try:
            while True:
                with self.lock:
                    if self._io_failed or self._closed or not self._buffer:
                        return
                    payload = b"".join(self._buffer)
                    self._buffer.clear()
                    self._buffered_completes = 0
                try:
                    self.stream.write(payload)
                    self.stream.flush()
                    os.fsync(self.stream.fileno())
                except OSError:
                    with self.lock:
                        self._io_failed = True
                        self._buffer.clear()
                        self._buffered_completes = 0
                        self.stopped.set()
                    raise
                with self.lock:
                    self.fsync_count += 1
                    self._last_flush_mono = time.monotonic()
                    if not self._buffer:
                        return
                    if not blocking and (
                        self._buffered_completes < self.fsync_batch_size
                        and (time.monotonic() - self._last_flush_mono) < self.fsync_interval_seconds
                    ):
                        return
        finally:
            self._io_lock.release()

    def append_and_flush(self, records: list[dict[str, Any]]) -> bool:
        """Append one or more records and durably fsync them before returning.

        Returns False without writing any submits/skips if `self.stopped` is already set.
        """
        if not records:
            return not self.stopped.is_set()
        with self._io_lock:
            with self.lock:
                if self._closed or self._io_failed:
                    return False
                if (
                    any(rec.get("event") in ("submit", "skip") for rec in records)
                    and self.stopped.is_set()
                ):
                    return False
                for rec in records:
                    self._stage_locked(rec)
                payload = b"".join(self._buffer)
                self._buffer.clear()
                self._buffered_completes = 0
            try:
                self.stream.write(payload)
                self.stream.flush()
                os.fsync(self.stream.fileno())
            except OSError:
                with self.lock:
                    self._io_failed = True
                    self._buffer.clear()
                    self._buffered_completes = 0
                    self.stopped.set()
                raise
            with self.lock:
                self.fsync_count += 1
                self._last_flush_mono = time.monotonic()
            return True

    def append_complete(self, record: dict[str, Any]) -> None:
        """Buffer a completion record and group-commit every `fsync_batch_size` or
        `fsync_interval_seconds`."""
        is_budget_violation = record.get("reason") == "budget_violation"
        should_flush = False
        with self.lock:
            if self._closed or self._io_failed:
                return
            self._stage_locked(record)
            self._buffered_completes += 1
            if (
                is_budget_violation
                or self._buffered_completes >= self.fsync_batch_size
                or (time.monotonic() - self._last_flush_mono) >= self.fsync_interval_seconds
            ):
                should_flush = True
        if should_flush:
            self._drain_and_fsync(blocking=is_budget_violation)

    def flush(self) -> None:
        self._drain_and_fsync(blocking=True)

    def seal(self) -> None:
        """Drain and fsync any buffered records, then atomically close the ledger to late detached
        threads."""
        with self._io_lock:
            while True:
                with self.lock:
                    if self._closed:
                        return
                    if self._io_failed or not self._buffer:
                        self._closed = True
                        return
                    payload = b"".join(self._buffer)
                    self._buffer.clear()
                    self._buffered_completes = 0
                try:
                    self.stream.write(payload)
                    self.stream.flush()
                    os.fsync(self.stream.fileno())
                except OSError:
                    with self.lock:
                        self._io_failed = True
                        self._closed = True
                        self.stopped.set()
                    raise
                with self.lock:
                    self.fsync_count += 1
                    self._last_flush_mono = time.monotonic()


# ---------------------------------------------------------------------------
# High-Concurrency Persistent HTTP Keep-Alive Client
# ---------------------------------------------------------------------------


class KeepAliveClient:
    """Thread-safe persistent HTTP keep-alive client built on requests.Session + urllib3.

    Zero `Connection: close` storms, zero per-request `threading.Timer` threads,
    no redirect following, no proxy interception, strict response byte caps, and
    bounded exponential backoff retries on transient HTTP 429/502/503/504/reset.
    """

    def __init__(
        self,
        *,
        pool_connections: int = 16,
        pool_maxsize: int = DEFAULT_CONCURRENCY + 32,
        max_retries: int = DEFAULT_MAX_RETRIES,
        backoff_base_seconds: float = 0.05,
        backoff_max_seconds: float = 2.0,
        drain_state: DrainState | None = None,
    ):
        """Open a pooled HTTP session with retry settings and an optional drain state."""
        self.max_retries = max(0, int(max_retries))
        self.backoff_base_seconds = float(backoff_base_seconds)
        self.backoff_max_seconds = float(backoff_max_seconds)
        self.drain_state = drain_state
        self.session = requests.Session()
        self.session.trust_env = False  # Never intercept local loopback via HTTP_PROXY.
        adapter = HTTPAdapter(
            pool_connections=max(1, int(pool_connections)),
            pool_maxsize=max(1, int(pool_maxsize)),
            max_retries=0,
        )
        self.session.mount("http://", adapter)
        self.session.headers.update(
            {
                "Connection": "keep-alive",
                "Accept-Encoding": "identity",
            }
        )
        self._retry_count = 0
        self._retry_lock = Lock()

    def _effective_rem(self, deadline: Deadline, expires: float) -> float:
        """Seconds left for a request: request timeout, run deadline and drain deadline."""
        rem = min(expires - time.monotonic(), deadline.remaining())
        if self.drain_state is not None:
            d_rem = self.drain_state.remaining()
            if d_rem is not None:
                rem = min(rem, d_rem)
        return rem

    @property
    def retry_count(self) -> int:
        with self._retry_lock:
            return self._retry_count

    def close(self) -> None:
        self.session.close()

    def __enter__(self) -> KeepAliveClient:  # noqa: PYI034
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def _sleep_backoff(self, attempt: int, deadline: Deadline, expires: float) -> bool:
        """Wait an exponential backoff with jitter; False if no time is left to retry."""
        if self.drain_state is not None and self.drain_state.is_draining():
            return False
        delay = min(self.backoff_max_seconds, self.backoff_base_seconds * (2**attempt))
        jitter = delay * (0.5 + 0.5 * random.random())
        rem = self._effective_rem(deadline, expires)
        if rem <= 0.01:
            return False
        time.sleep(min(jitter, max(0.0, rem - 0.005)))
        if self.drain_state is not None and self.drain_state.is_draining():
            return False
        return self._effective_rem(deadline, expires) > 0

    def request_json(
        self,
        endpoint: str,
        path: str,
        deadline: Deadline,
        timeout: float,
        payload: dict[str, Any] | None = None,
        *,
        retry_transient: bool = True,
    ) -> dict[str, Any]:
        """Send one HTTP request with retries and deadlines and return the decoded JSON."""
        initial_rem = min(deadline.remaining(), float(timeout))
        if self.drain_state is not None:
            d_rem = self.drain_state.remaining()
            if d_rem is not None:
                initial_rem = min(initial_rem, d_rem)
        if initial_rem <= 0:
            raise TransportError("request deadline reached")
        expires = time.monotonic() + initial_rem
        url = f"{endpoint}{path}"
        body_bytes = None if payload is None else worker._json(payload).encode("utf-8")
        method = "POST" if body_bytes is not None else "GET"
        headers = {"Content-Type": "application/json"} if body_bytes is not None else None
        max_attempts = (self.max_retries + 1) if retry_transient else 1

        last_error = "local HTTP transport failed"
        for attempt in range(max_attempts):
            rem = self._effective_rem(deadline, expires)
            if rem <= 0:
                raise TransportError("request deadline reached")
            connect_t = min(rem, 10.0)
            try:
                with self.session.request(
                    method,
                    url,
                    data=body_bytes,
                    headers=headers,
                    timeout=(connect_t, rem),
                    allow_redirects=False,
                    stream=True,
                ) as response:
                    status = response.status_code
                    if status in RETRYABLE_STATUS_CODES:
                        last_error = f"transient HTTP status {status}"
                        if attempt + 1 < max_attempts and self._sleep_backoff(
                            attempt, deadline, expires
                        ):
                            with self._retry_lock:
                                self._retry_count += 1
                            continue
                        err_snippet = ""
                        with suppress(Exception):
                            raw_err = response.raw.read(
                                _MAX_HTTP_ERROR_BODY_BYTES, decode_content=True
                            )
                            if raw_err:
                                err_snippet = raw_err.decode("utf-8", errors="replace").strip()
                        detail = f": {err_snippet}" if err_snippet else ""
                        raise TransportError(f"unexpected HTTP status {status}{detail}")
                    if status != 200:
                        err_snippet = ""
                        with suppress(Exception):
                            raw_err = response.raw.read(
                                _MAX_HTTP_ERROR_BODY_BYTES, decode_content=True
                            )
                            if raw_err:
                                err_snippet = raw_err.decode("utf-8", errors="replace").strip()
                        detail = f": {err_snippet}" if err_snippet else ""
                        raise TransportError(f"unexpected HTTP status {status}{detail}")

                    cl_header = response.headers.get("Content-Length")
                    expected_len: int | None = None
                    if cl_header is not None and not response.headers.get("Content-Encoding"):
                        try:
                            expected_len = int(cl_header)
                        except ValueError:
                            raise TransportError("invalid HTTP Content-Length") from None
                        if expected_len > MAX_RESPONSE_BYTES:
                            raise TransportError("oversized HTTP response")

                    def _tighten_sock_timeout(seconds: float) -> None:
                        """Lower the socket timeout so a slow body cannot outlive the deadline."""
                        raw = response.raw
                        sock = getattr(getattr(raw, "_connection", None), "sock", None)
                        if sock is None:
                            sock = getattr(
                                getattr(
                                    getattr(getattr(raw, "_fp", None), "fp", None), "raw", None
                                ),
                                "_sock",
                                None,
                            )
                        if sock is not None:
                            with suppress(OSError):
                                sock.settimeout(max(1e-3, seconds))

                    read_fn = getattr(response.raw, "read1", response.raw.read)
                    chunks: list[bytes] = []
                    total = 0
                    while True:
                        chunk_rem = self._effective_rem(deadline, expires)
                        if chunk_rem <= 0:
                            response.raw.close()
                            raise TransportError("request deadline reached")
                        _tighten_sock_timeout(chunk_rem)
                        chunk = read_fn(65536, decode_content=True)
                        if not chunk:
                            break
                        if self._effective_rem(deadline, expires) <= 0:
                            response.raw.close()
                            raise TransportError("request deadline reached")
                        total += len(chunk)
                        if total > MAX_RESPONSE_BYTES:
                            response.raw.close()
                            raise TransportError("oversized HTTP response")
                        chunks.append(chunk)
                    if self._effective_rem(deadline, expires) <= 0:
                        response.raw.close()
                        raise TransportError("request deadline reached")
                    raw_body = b"".join(chunks)
                    if expected_len is not None and len(raw_body) != expected_len:
                        response.raw.close()
                        raise TransportError("incomplete HTTP response")
                    break
            except TransportError:
                raise
            except (
                requests.exceptions.Timeout,
                urllib3_exc.TimeoutError,
                TimeoutError,
            ):
                raise TransportError("request deadline reached") from None
            except (
                requests.exceptions.ConnectionError,
                requests.exceptions.ChunkedEncodingError,
                urllib3_exc.ProtocolError,
                urllib3_exc.DecodeError,
                OSError,
            ):
                if self._effective_rem(deadline, expires) <= 0:
                    raise TransportError("request deadline reached") from None
                last_error = "local HTTP transport failed"
                if attempt + 1 < max_attempts and self._sleep_backoff(attempt, deadline, expires):
                    with self._retry_lock:
                        self._retry_count += 1
                    continue
                raise TransportError(last_error) from None
            except (requests.exceptions.RequestException, urllib3_exc.HTTPError):
                raise TransportError("local HTTP transport failed") from None
        else:
            raise TransportError(last_error)

        try:
            decoded = worker._decode(raw_body)
        except (ValueError, RecursionError):
            raise TransportError("malformed HTTP JSON") from None
        if not isinstance(decoded, dict):
            raise TransportError("expected HTTP JSON object")
        return decoded


# ---------------------------------------------------------------------------
# Dynamic Least-In-Flight Endpoint Pool
# ---------------------------------------------------------------------------


class EndpointPool:
    """Routes requests across 1 (DP=4 unified) or N (multi-replica) endpoints by least in-flight."""

    def __init__(self, endpoints: list[str]):
        """Track the requests in flight on each endpoint."""
        if not endpoints:
            raise WorkerError("at least one loopback endpoint is required")
        self.endpoints = list(endpoints)
        self._lock = Lock()
        self._in_flight = [0] * len(self.endpoints)
        self._dispatched = [0] * len(self.endpoints)
        self._rr_cursor = 0

    def acquire(self) -> tuple[int, str]:
        """Take the endpoint with the fewest requests in flight (round robin on ties)."""
        with self._lock:
            n = len(self.endpoints)
            best_idx = self._rr_cursor % n
            best_load = self._in_flight[best_idx]
            for offset in range(1, n):
                idx = (self._rr_cursor + offset) % n
                load = self._in_flight[idx]
                if load < best_load:
                    best_load = load
                    best_idx = idx
            self._in_flight[best_idx] += 1
            self._dispatched[best_idx] += 1
            self._rr_cursor = (best_idx + 1) % n
            return best_idx, self.endpoints[best_idx]

    def release(self, idx: int) -> None:
        with self._lock:
            self._in_flight[idx] = max(0, self._in_flight[idx] - 1)

    def total_in_flight(self) -> int:
        with self._lock:
            return sum(self._in_flight)

    def dispatched_counts(self) -> dict[str, int]:
        with self._lock:
            return dict(zip(self.endpoints, self._dispatched, strict=True))


# ---------------------------------------------------------------------------
# Model Pinning + Optional Local Pinned Tokenizer Pre-Pass
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ModelPinInfo:
    """Verified `/v1/models` identity, snapshot root, and context limit returned by a replica."""

    served_model: str
    snapshot_root: str
    max_model_len: int | None


def _resolve_thinking_kwarg_mode(
    mode: str,
    snapshot_root: str | Path | None = None,
) -> str:
    """Resolve `auto|enable_thinking|reasoning_effort` against optional local snapshot files."""
    if mode not in THINKING_KWARG_MODES:
        raise WorkerError(
            f"unsupported --thinking-kwarg-mode: {mode!r} (expected one of {THINKING_KWARG_MODES})"
        )
    if mode != "auto":
        return mode
    if snapshot_root is not None:
        root_path = Path(snapshot_root)
        if root_path.is_dir():
            candidates = [
                root_path / "tokenizer_config.json",
                *sorted(root_path.glob("encoding_*.py")),
            ]
            chunks: list[str] = []
            for path in candidates:
                if path.is_file():
                    with suppress(OSError):
                        chunks.append(path.read_text(encoding="utf-8", errors="ignore"))
            if chunks:
                combined = "\n".join(chunks)
                if "reasoning_effort" in combined and (
                    "enable_thinking" not in combined or "SUPPORTED_REASONING_EFFORTS" in combined
                ):
                    return "reasoning_effort"
    return "enable_thinking"


def _build_thinking_kwargs(
    enable_thinking: bool,
    mode: str = "enable_thinking",
    effort_true: str = DEFAULT_REASONING_EFFORT_TRUE,
    effort_false: str = DEFAULT_REASONING_EFFORT_FALSE,
) -> dict[str, Any]:
    """Build `chat_template_kwargs` / `apply_chat_template` kwargs for the resolved mode."""
    if mode == "reasoning_effort":
        effort = effort_true if enable_thinking else effort_false
        if not isinstance(effort, str) or not effort.strip():
            raise WorkerError(f"reasoning_effort value must be a non-empty string (got {effort!r})")
        return {"reasoning_effort": effort}
    if mode == "enable_thinking":
        return {"enable_thinking": bool(enable_thinking)}
    raise WorkerError(f"unsupported resolved thinking_kwarg_mode: {mode!r}")


def _validate_model_dir_root(
    root: str,
    revision: str,
    *,
    allow_model_dir_root: bool,
    expected_model_root: str | Path | None = None,
) -> None:
    """Check the model root reported by `/v1/models` against the pinned revision."""
    path = PurePosixPath(root)
    if not path.is_absolute():
        raise WorkerError(f"model root must be an absolute path (got {root!r})")
    if path.parts[-2:] == ("snapshots", revision):
        return
    if not allow_model_dir_root:
        raise WorkerError(f"model root {root!r} does not end in /snapshots/{revision}")
    root_path = Path(root)
    if not (root_path.is_dir() and (root_path / "config.json").is_file()):
        raise WorkerError(
            f"model root {root!r} is not a local model directory containing config.json"
        )
    if expected_model_root is not None:
        exp_path = Path(expected_model_root)
        if exp_path.exists():
            try:
                same = root_path.resolve(strict=True) == exp_path.resolve(strict=True)
            except OSError:
                same = False
            if not same:
                raise WorkerError(
                    f"server model root {root!r} does not match expected model directory "
                    f"{str(expected_model_root)!r}"
                )


def _check_models(
    client: KeepAliveClient,
    endpoints: list[str],
    model: str,
    revision: str,
    deadline: Deadline,
    timeout: float,
    *,
    allow_model_dir_root: bool = False,
    expected_model_root: str | Path | None = None,
) -> ModelPinInfo:
    """Check that every endpoint serves exactly the pinned checkpoint and revision."""
    roots: set[str] = set()
    max_lens: list[int] = []
    for endpoint in endpoints:
        response = client.request_json(
            endpoint, "/v1/models", deadline, timeout, retry_transient=False
        )
        cards = response.get("data")
        if not (isinstance(cards, list) and len(cards) == 1 and isinstance(cards[0], dict)):
            raise WorkerError(f"replica {endpoint} does not advertise the pinned local snapshot")
        card = cards[0]
        root = card.get("root")
        if card.get("id") != model or not isinstance(root, str):
            raise WorkerError(f"replica {endpoint} does not advertise the pinned local snapshot")
        try:
            _validate_model_dir_root(
                root,
                revision,
                allow_model_dir_root=allow_model_dir_root,
                expected_model_root=expected_model_root,
            )
        except WorkerError as exc:
            if not allow_model_dir_root:
                raise WorkerError(
                    f"replica {endpoint} does not advertise the pinned local snapshot"
                ) from None
            raise WorkerError(f"replica {endpoint}: {exc}") from None
        roots.add(root)
        ml = card.get("max_model_len")
        if worker._integer(ml, 1):
            max_lens.append(int(ml))
    if len(roots) != 1:
        raise WorkerError(f"endpoints advertise mismatched snapshot roots: {sorted(roots)}")
    return ModelPinInfo(
        served_model=model,
        snapshot_root=next(iter(roots)),
        max_model_len=min(max_lens) if max_lens else None,
    )


def _chat_payload_base(
    case: Case,
    model: str,
    *,
    thinking_kwarg_mode: str = "enable_thinking",
    reasoning_effort_true: str = DEFAULT_REASONING_EFFORT_TRUE,
    reasoning_effort_false: str = DEFAULT_REASONING_EFFORT_FALSE,
) -> dict[str, Any]:
    """The chat request of a case, with its thinking switch in the server's format."""
    return {
        "model": model,
        "messages": [{"role": "user", "content": case.prompt}],
        "add_generation_prompt": True,
        "continue_final_message": False,
        "add_special_tokens": False,
        "chat_template_kwargs": _build_thinking_kwargs(
            case.enable_thinking,
            thinking_kwarg_mode,
            reasoning_effort_true,
            reasoning_effort_false,
        ),
    }


def _apply_thinking_budget_payload(
    payload: dict[str, Any],
    thinking_budget: int | None,
    thinking_budget_mode: str,
) -> None:
    """Add the thinking-token budget to a request in the server's format."""
    if thinking_budget is None:
        return
    if thinking_budget_mode == "native":
        payload["thinking_token_budget"] = thinking_budget
    elif thinking_budget_mode == "vllm-xargs":
        payload["vllm_xargs"] = {"thinking_budget": thinking_budget}
    elif thinking_budget_mode == "sglang-custom":
        payload["custom_params"] = {"thinking_budget": thinking_budget}
    else:
        raise WorkerError(f"unsupported --thinking-budget-mode: {thinking_budget_mode!r}")


def _probe_thinking_budget(
    client: KeepAliveClient,
    endpoint: str,
    model: str,
    deadline: Deadline,
    timeout: float,
    *,
    thinking_budget_mode: str,
    thinking_kwarg_mode: str = "enable_thinking",
    reasoning_effort_true: str = DEFAULT_REASONING_EFFORT_TRUE,
    reasoning_effort_false: str = DEFAULT_REASONING_EFFORT_FALSE,
) -> int:
    """Send 1 diagnostic request to prove the live server honors thinking budgets and audit
    telemetry."""
    probe_budget = _THINKING_BUDGET_PROBE_BUDGET
    guidance = (
        "Ensure vLLM was launched with --reasoning-config "
        '\'{"reasoning_start_str":"<think>","reasoning_end_str":"</think>"}\', '
        "or fall back via --mtp-tokens 0, VLLM_USE_V2_MODEL_RUNNER=0, "
        "or --thinking-budget-mode vllm-xargs|sglang-custom."
    )
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": _THINKING_BUDGET_PROBE_PROMPT}],
        "add_generation_prompt": True,
        "continue_final_message": False,
        "add_special_tokens": False,
        "chat_template_kwargs": _build_thinking_kwargs(
            True, thinking_kwarg_mode, reasoning_effort_true, reasoning_effort_false
        ),
        "n": 1,
        "stream": False,
        "seed": 0,
        "temperature": 0,
        "top_p": 1,
        "max_completion_tokens": _THINKING_BUDGET_PROBE_MAX_COMPLETION,
        "return_token_ids": True,
        "include_reasoning": True,
        "request_id": f"thinking-budget-probe-{time.time_ns()}",
    }
    _apply_thinking_budget_payload(payload, probe_budget, thinking_budget_mode)
    try:
        response = client.request_json(
            endpoint, "/v1/chat/completions", deadline, timeout, payload, retry_transient=False
        )
    except TransportError as exc:
        raise WorkerError(
            f"thinking-budget pre-flight probe failed on {endpoint} (mode={thinking_budget_mode}): "
            f"{exc}. {guidance}"
        ) from None

    choices = response.get("choices")
    if not (isinstance(choices, list) and len(choices) >= 1 and isinstance(choices[0], dict)):
        raise WorkerError(
            f"thinking-budget pre-flight probe on {endpoint} returned invalid choices. {guidance}"
        )
    choice = choices[0]
    finish_reason = choice.get("finish_reason")
    if finish_reason != "stop":
        raise WorkerError(
            f"thinking-budget pre-flight probe on {endpoint} expected finish_reason='stop', "
            f"got {finish_reason!r}. {guidance}"
        )

    usage = response.get("usage")
    if not isinstance(usage, dict):
        raise WorkerError(
            f"thinking-budget pre-flight probe on {endpoint} missing usage object. {guidance}"
        )
    completion_tokens = usage.get("completion_tokens")
    if type(completion_tokens) is not int or completion_tokens <= 0:
        raise WorkerError(
            f"thinking-budget pre-flight probe on {endpoint} invalid "
            f"completion_tokens={completion_tokens!r}. {guidance}"
        )
    details = usage.get("completion_tokens_details")
    reasoning_tokens = details.get("reasoning_tokens") if isinstance(details, dict) else None
    max_probe_reasoning = probe_budget + _THINKING_BUDGET_PROBE_TOLERANCE
    if type(reasoning_tokens) is not int or not (1 <= reasoning_tokens <= max_probe_reasoning):
        raise WorkerError(
            f"thinking-budget pre-flight probe on {endpoint} (mode={thinking_budget_mode}) "
            f"reported reasoning_tokens={reasoning_tokens!r}, expected 1 <= reasoning_tokens <= "
            f"{max_probe_reasoning}. "
            f"{guidance}"
        )
    if completion_tokens <= reasoning_tokens:
        raise WorkerError(
            f"thinking-budget pre-flight probe on {endpoint} reported "
            f"completion_tokens={completion_tokens} "
            f"<= reasoning_tokens={reasoning_tokens} (no post-thinking answer emitted). {guidance}"
        )

    token_ids = choice.get("token_ids")
    if (
        not isinstance(token_ids, list)
        or len(token_ids) != completion_tokens
        or not all(type(t) is int for t in token_ids)
    ):
        raise WorkerError(
            f"thinking-budget pre-flight probe on {endpoint} token_ids length/type mismatch "
            f"(got {len(token_ids) if isinstance(token_ids, list) else type(token_ids).__name__}, "
            f"expected {completion_tokens} ints). {guidance}"
        )
    prompt_token_ids = response.get("prompt_token_ids")
    if (
        not isinstance(prompt_token_ids, list)
        or not prompt_token_ids
        or not all(type(t) is int for t in prompt_token_ids)
    ):
        raise WorkerError(
            f"thinking-budget pre-flight probe on {endpoint} returned empty or non-int "
            f"prompt_token_ids. {guidance}"
        )
    message = choice.get("message")
    content = message.get("content") if isinstance(message, dict) else None
    if not isinstance(content, str) or not content.strip():
        raise WorkerError(
            f"thinking-budget pre-flight probe on {endpoint} returned empty assistant content. "
            f"{guidance}"
        )
    return reasoning_tokens


def _remote_tokenize(
    client: KeepAliveClient,
    endpoint: str,
    case: Case,
    model: str,
    deadline: Deadline,
    timeout: float,
    *,
    thinking_kwarg_mode: str = "enable_thinking",
    reasoning_effort_true: str = DEFAULT_REASONING_EFFORT_TRUE,
    reasoning_effort_false: str = DEFAULT_REASONING_EFFORT_FALSE,
) -> tuple[dict[str, Any], list[int], int]:
    """Tokenize the chat prompt of a case with the server's `/tokenize`."""
    chat = _chat_payload_base(
        case,
        model,
        thinking_kwarg_mode=thinking_kwarg_mode,
        reasoning_effort_true=reasoning_effort_true,
        reasoning_effort_false=reasoning_effort_false,
    )
    tokenized = client.request_json(endpoint, "/tokenize", deadline, timeout, chat)
    tokens = tokenized.get("tokens")
    count, context = tokenized.get("count"), tokenized.get("max_model_len")
    if (
        not worker._integer(count, 1)
        or not worker._integer(context, 1)
        or not isinstance(tokens, list)
        or len(tokens) != count
        or not all(map(worker._integer, tokens))
    ):
        raise WorkerError(f"replica {endpoint} returned invalid tokenization")
    return chat, tokens, int(context)


class LocalTokenizerAdapter:
    """Thin wrapper around a pinned HF AutoTokenizer verified against `/v1/models` `root`."""

    def __init__(
        self,
        tokenizer: Any,
        snapshot_root: str,
        max_model_len: int,
        *,
        thinking_kwarg_mode: str = "enable_thinking",
        reasoning_effort_true: str = DEFAULT_REASONING_EFFORT_TRUE,
        reasoning_effort_false: str = DEFAULT_REASONING_EFFORT_FALSE,
    ):
        """Wrap the snapshot's tokenizer with the server's chat template settings."""
        self.tokenizer = tokenizer
        self.snapshot_root = snapshot_root
        self.max_model_len = int(max_model_len)
        self.thinking_kwarg_mode = thinking_kwarg_mode
        self.reasoning_effort_true = reasoning_effort_true
        self.reasoning_effort_false = reasoning_effort_false
        self._batch_enabled = True

    def tokenize_case(self, case: Case) -> list[int]:
        """Token ids of the chat prompt of one case, as the server would compute them."""
        messages = [{"role": "user", "content": case.prompt}]
        think_kwargs = _build_thinking_kwargs(
            case.enable_thinking,
            self.thinking_kwarg_mode,
            self.reasoning_effort_true,
            self.reasoning_effort_false,
        )
        try:
            raw = self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
                **think_kwargs,
            )
        except TypeError as exc:
            # Never silently drop enable_thinking=False; only fall back if enable_thinking=True
            # and the tokenizer's apply_chat_template signature explicitly rejects that kwarg.
            if (
                self.thinking_kwarg_mode != "enable_thinking"
                or not case.enable_thinking
                or "enable_thinking" not in str(exc)
            ):
                raise WorkerError(
                    f"local tokenizer apply_chat_template failed for case {case.id} "
                    f"(enable_thinking={case.enable_thinking}, kwargs={think_kwargs}): {exc}"
                ) from None
            raw = self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=True,
            )
        if hasattr(raw, "input_ids"):
            raw = raw.input_ids
        elif isinstance(raw, dict) and "input_ids" in raw:
            raw = raw["input_ids"]
        if isinstance(raw, list) and raw and isinstance(raw[0], list):
            raw = raw[0]
        tokens = [int(t) for t in raw]
        if not tokens or not all(worker._integer(t) for t in tokens):
            raise WorkerError(f"local tokenizer returned invalid token IDs for case {case.id}")
        return tokens

    def _tokenize_batch_raw(
        self, batch: list[Case], enable_thinking: bool
    ) -> list[list[int]] | None:
        """Token ids of a batch with one thinking setting, or None if batching fails."""
        if not batch:
            return []
        conversations = [[{"role": "user", "content": c.prompt}] for c in batch]
        think_kwargs = _build_thinking_kwargs(
            enable_thinking,
            self.thinking_kwarg_mode,
            self.reasoning_effort_true,
            self.reasoning_effort_false,
        )
        try:
            raw = self.tokenizer.apply_chat_template(
                conversations,
                tokenize=True,
                add_generation_prompt=True,
                **think_kwargs,
            )
        except TypeError as exc:
            if (
                self.thinking_kwarg_mode != "enable_thinking"
                or not enable_thinking
                or "enable_thinking" not in str(exc)
            ):
                return None
            try:
                raw = self.tokenizer.apply_chat_template(
                    conversations,
                    tokenize=True,
                    add_generation_prompt=True,
                )
            except Exception:  # noqa: BLE001
                return None
        except Exception:  # noqa: BLE001
            return None

        if hasattr(raw, "input_ids"):
            raw = raw.input_ids
        elif isinstance(raw, dict) and "input_ids" in raw:
            raw = raw["input_ids"]
        if not isinstance(raw, list) or len(raw) != len(batch):
            return None
        out: list[list[int]] = []
        for seq in raw:
            if not isinstance(seq, list) or not seq:
                return None
            toks = [int(t) for t in seq]
            if not all(worker._integer(t) for t in toks):
                return None
            out.append(toks)
        return out

    def tokenize_cases_batch(self, cases: list[Case], *, batch_size: int = 2048) -> list[list[int]]:
        """Tokenize cases in batches when verified, falling back cleanly to `tokenize_case`."""
        if not cases:
            return []
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if not self._batch_enabled:
            return [self.tokenize_case(c) for c in cases]

        results: list[list[int]] = []
        n = len(cases)
        pos = 0
        while pos < n:
            end = min(n, pos + batch_size)
            flag = cases[pos].enable_thinking
            run_end = pos + 1
            while run_end < end and cases[run_end].enable_thinking == flag:
                run_end += 1
            sub = cases[pos:run_end]
            batched = self._tokenize_batch_raw(sub, flag)
            if batched is None:
                results.extend(self.tokenize_case(c) for c in sub)
            else:
                results.extend(batched)
            pos = run_end
        return results


def load_local_tokenizer(
    *,
    pin: ModelPinInfo,
    revision: str,
    tokenizer_path: str | Path | None = None,
    tokenizer_obj: Any = None,
    max_model_len_override: int | None = None,
    client: KeepAliveClient | None = None,
    probe_endpoint: str | None = None,
    probe_case: Case | None = None,
    probe_cases: list[Case] | None = None,
    deadline: Deadline | None = None,
    timeout: float = 30.0,
    require_local: bool = False,
    trust_remote_code: bool = False,
    allow_model_dir_root: bool = False,
    thinking_kwarg_mode: str = "enable_thinking",
    reasoning_effort_true: str = DEFAULT_REASONING_EFFORT_TRUE,
    reasoning_effort_false: str = DEFAULT_REASONING_EFFORT_FALSE,
) -> LocalTokenizerAdapter | None:
    """Load and pin a local HF tokenizer matching `/v1/models` `root`, or return None to fall
    back."""
    target_path = str(tokenizer_path) if tokenizer_path is not None else pin.snapshot_root
    posix_target = PurePosixPath(target_path)
    if tokenizer_obj is None:
        if not posix_target.is_absolute():
            raise WorkerError(f"local tokenizer path {target_path!r} must be an absolute path")
        if not allow_model_dir_root and posix_target.parts[-2:] != ("snapshots", revision):
            raise WorkerError(
                f"local tokenizer path {target_path!r} does not end in /snapshots/{revision}"
            )
        if (
            allow_model_dir_root
            and posix_target.parts[-2:] != ("snapshots", revision)
            and Path(target_path).is_dir()
            and not (Path(target_path) / "config.json").is_file()
        ):
            raise WorkerError(f"local tokenizer path {target_path!r} does not contain config.json")
        if tokenizer_path is not None and posix_target != PurePosixPath(pin.snapshot_root):
            # Allow symlink-equivalent paths only if both exist and resolve identically.
            try:
                same = Path(target_path).resolve(strict=True) == Path(pin.snapshot_root).resolve(
                    strict=True
                )
            except OSError:
                same = False
            if not same:
                raise WorkerError(
                    f"--tokenizer-path {target_path!r} does not match /v1/models root "
                    f"{pin.snapshot_root!r}"
                )

    tok = tokenizer_obj
    if tok is None:
        if not Path(target_path).is_dir():
            if require_local:
                raise WorkerError(
                    f"local tokenizer snapshot directory not accessible: {target_path}"
                )
            print(
                f"qwen_fast_runner: local tokenizer dir {target_path!r} not accessible; "
                "falling back to concurrent /tokenize RPCs",
                file=sys.stderr,
            )
            return None
        try:
            transformers_mod = importlib.import_module("transformers")
            auto_tok = transformers_mod.AutoTokenizer
            tok_kwargs: dict[str, Any] = {"local_files_only": True}
            if trust_remote_code:
                tok_kwargs["trust_remote_code"] = True
            tok = auto_tok.from_pretrained(target_path, **tok_kwargs)
        except Exception as exc:  # noqa: BLE001
            if require_local:
                raise WorkerError(
                    f"failed to load local tokenizer from {target_path}: {exc}"
                ) from None
            print(
                f"qwen_fast_runner: local tokenizer unavailable ({exc}); "
                "falling back to concurrent /tokenize RPCs",
                file=sys.stderr,
            )
            return None

    # Build minimal pre-flight probe list: at most 1 case per distinct enable_thinking value (<=2
    # RPCs
    # out of 469,225) to catch any chat-template mismatch BEFORE writing a single submit record.
    probes: list[Case] = []
    if probe_cases:
        seen_think: set[bool] = set()
        for c in probe_cases:
            if c.enable_thinking not in seen_think:
                seen_think.add(c.enable_thinking)
                probes.append(c)
    elif probe_case is not None:
        probes.append(probe_case)

    context = max_model_len_override or pin.max_model_len
    batch_verified = True
    if client is not None and probe_endpoint is not None and probes and deadline is not None:
        probed_context: int | None = None
        for p_case in probes:
            _, remote_tokens, srv_ctx = _remote_tokenize(
                client,
                probe_endpoint,
                p_case,
                pin.served_model,
                deadline,
                timeout,
                thinking_kwarg_mode=thinking_kwarg_mode,
                reasoning_effort_true=reasoning_effort_true,
                reasoning_effort_false=reasoning_effort_false,
            )
            probed_context = srv_ctx if probed_context is None else min(probed_context, srv_ctx)
            effective_ctx = int(context or probed_context)
            adapter = LocalTokenizerAdapter(
                tok,
                pin.snapshot_root,
                effective_ctx,
                thinking_kwarg_mode=thinking_kwarg_mode,
                reasoning_effort_true=reasoning_effort_true,
                reasoning_effort_false=reasoning_effort_false,
            )
            local_tokens = adapter.tokenize_case(p_case)
            if local_tokens != remote_tokens:
                raise WorkerError(
                    f"local tokenizer pre-flight mismatch vs server /tokenize on case {p_case.id} "
                    f"(enable_thinking={p_case.enable_thinking}): "
                    f"local={len(local_tokens)} tokens, server={len(remote_tokens)} tokens"
                )
            if p_case.enable_thinking is False and hasattr(tok, "decode") and callable(tok.decode):
                tail_ids = local_tokens[-16:]
                decoded_tail: Any = None
                try:
                    decoded_tail = tok.decode(tail_ids, skip_special_tokens=False)
                except TypeError:
                    with suppress(TypeError, ValueError, RuntimeError):
                        decoded_tail = tok.decode(tail_ids)
                except (ValueError, RuntimeError):
                    decoded_tail = None
                if isinstance(decoded_tail, str):
                    last_open = decoded_tail.rfind("<think>")
                    last_close = decoded_tail.rfind("</think>")
                    if last_open != -1 and last_open > last_close:
                        raise WorkerError(
                            f"local tokenizer emitted unclosed <think> tag for "
                            f"enable_thinking=False "
                            f"on case {p_case.id} (tail={decoded_tail!r}); check "
                            f"--thinking-kwarg-mode"
                        )
            # Verify batched apply_chat_template parity against remote /tokenize; disable batch if
            # it fails or disagrees.
            if batch_verified:
                second_case = next(
                    (
                        c
                        for c in (probe_cases or [])
                        if c.enable_thinking == p_case.enable_thinking and c.id != p_case.id
                    ),
                    None,
                )
                if second_case is not None:
                    expected_pair = [remote_tokens, adapter.tokenize_case(second_case)]
                    batched_pair = adapter._tokenize_batch_raw(
                        [p_case, second_case], p_case.enable_thinking
                    )
                    if batched_pair != expected_pair:
                        batch_verified = False
                else:
                    batched_single = adapter._tokenize_batch_raw(
                        [p_case, p_case], p_case.enable_thinking
                    )
                    if batched_single != [remote_tokens, remote_tokens]:
                        batch_verified = False
        context = context or probed_context

    if context is None:
        raise WorkerError(
            "cannot determine max_model_len for --local-tokenizer; pass --max-model-len or enable "
            "/v1/models max_model_len"
        )
    final_adapter = LocalTokenizerAdapter(
        tok,
        pin.snapshot_root,
        int(context),
        thinking_kwarg_mode=thinking_kwarg_mode,
        reasoning_effort_true=reasoning_effort_true,
        reasoning_effort_false=reasoning_effort_false,
    )
    final_adapter._batch_enabled = batch_verified
    return final_adapter


# ---------------------------------------------------------------------------
# Priority-Staged Length-Sorted Micro-Batching
# ---------------------------------------------------------------------------


def plan_execution_order(
    cases: list[Case],
    *,
    priority_count: int = 0,
    priority_ids: set[str] | None = None,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    sort_order: str = "desc",
    preserve_check_prefix: bool = True,
    token_lengths: dict[str, int] | None = None,
) -> list[Case]:
    """Order cases for high throughput while preserving priority controls & prefix-cache contiguity.

    1. Keeps leading check/control cases first in exact queue order (`priority_ids` if supplied from
       the original queue before resume filtering, else `priority_count` if > 0, else leading
       contiguous IDs matching check/control prefixes when `preserve_check_prefix`).
    2. Groups production cases by `(type, mode, enable_thinking)` lane in first-seen order so
       different rubrics/lanes are NEVER interleaved (maximizing vLLM `--enable-prefix-caching`).
    3. Slices each lane into chunks of `chunk_size` and sorts within each chunk by prompt length
       (`desc` = longest-first LPT to minimize stragglers, `asc`, or `none`).
    """
    if sort_order not in ("desc", "asc", "none"):
        raise ValueError(f"unsupported sort_order: {sort_order!r}")
    if chunk_size < 1:
        raise ValueError("chunk_size must be >= 1")
    if priority_count < 0:
        raise ValueError("priority_count must be >= 0")

    if priority_ids is not None:
        priority_cases = [c for c in cases if c.id in priority_ids]
        prod_cases = [c for c in cases if c.id not in priority_ids]
    else:
        if priority_count > 0:
            split_idx = min(priority_count, len(cases))
        elif preserve_check_prefix:
            split_idx = 0
            while split_idx < len(cases) and _PRIORITY_ID_RE.match(cases[split_idx].id):
                split_idx += 1
        else:
            split_idx = 0
        priority_cases = list(cases[:split_idx])
        prod_cases = list(cases[split_idx:])
    if not prod_cases or sort_order == "none":
        return priority_cases + prod_cases

    # Group by (type, mode, enable_thinking) preserving first-seen lane order without interleaving.
    lane_order: list[tuple[str, str, bool]] = []
    by_lane: dict[tuple[str, str, bool], list[tuple[int, Case]]] = defaultdict(list)
    for orig_idx, case in enumerate(prod_cases):
        key = (case.type, case.mode, case.enable_thinking)
        if key not in by_lane:
            lane_order.append(key)
        by_lane[key].append((orig_idx, case))

    def _length(case: Case) -> int:
        """Prompt length of a case in tokens if known, else in characters."""
        if token_lengths is not None and case.id in token_lengths:
            return token_lengths[case.id]
        return len(case.prompt)

    ordered_prod: list[Case] = []
    for lane_key in lane_order:
        items = by_lane[lane_key]
        for start in range(0, len(items), chunk_size):
            chunk = items[start : start + chunk_size]
            if sort_order == "desc":
                chunk.sort(key=lambda pair: (-_length(pair[1]), pair[0]))
            else:
                chunk.sort(key=lambda pair: (_length(pair[1]), pair[0]))
            ordered_prod.extend(case for _, case in chunk)

    return priority_cases + ordered_prod


# ---------------------------------------------------------------------------
# Live Throughput & C_data Telemetry
# ---------------------------------------------------------------------------


class ThroughputTracker:
    """Thread-safe rolling/cumulative throughput and running C_data FLOP tracker."""

    def __init__(
        self,
        total_cases: int,
        *,
        active_params: int = REFERENCE_PRE_RUN_ACTIVE_PARAMS_QWEN4_35B_A3B,
        active_params_source: str = "reference_estimate",
    ):
        """Start the counters of a run, for the progress lines and the telemetry file."""
        self.total_cases = int(total_cases)
        self.active_params = int(active_params)
        self.active_params_source = active_params_source
        self.start_mono = time.monotonic()
        self.inference_start_mono = self.start_mono
        self._lock = Lock()
        self.completed = 0
        self.scored = 0
        self.abstained = 0
        self.unusable = 0
        self.skipped = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.reasoning_tokens = 0
        self.peak_concurrency = 0

    def mark_inference_start(self) -> None:
        with self._lock:
            self.inference_start_mono = time.monotonic()

    def observe_concurrency(self, active: int) -> None:
        with self._lock:
            self.peak_concurrency = max(self.peak_concurrency, active)

    def record_skip(self) -> None:
        """Count a case that was logged as unusable without a request."""
        with self._lock:
            self.completed += 1
            self.skipped += 1
            self.unusable += 1

    def record_outcome(self, outcome: dict[str, Any]) -> None:
        """Count a finished request by status and add its tokens."""
        with self._lock:
            self.completed += 1
            status = outcome.get("status")
            if status == "scored":
                self.scored += 1
            elif status == "abstained":
                self.abstained += 1
            else:
                self.unusable += 1
            usage = outcome.get("usage")
            if isinstance(usage, dict):
                self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
                self.completion_tokens += int(usage.get("completion_tokens") or 0)
                self.reasoning_tokens += int(usage.get("reasoning_tokens") or 0)

    def snapshot(self, *, active_concurrency: int = 0) -> dict[str, Any]:
        """Current counts, rates and data FLOPs of the run."""
        with self._lock:
            now = time.monotonic()
            total_elapsed = max(1e-6, now - self.start_mono)
            elapsed = max(1e-6, now - self.inference_start_mono)
            setup_seconds = max(0.0, self.inference_start_mono - self.start_mono)
            req_s = self.completed / elapsed
            prefill_tok_s = self.prompt_tokens / elapsed
            decode_tok_s = self.completion_tokens / elapsed
            total_tokens = self.prompt_tokens + self.completion_tokens
            remaining = max(0, self.total_cases - self.completed)
            eta_s = (remaining / req_s) if req_s > 0 else None
            c_data_flops = 2 * self.active_params * total_tokens
            return {
                "elapsed_seconds": round(elapsed, 3),
                "setup_seconds": round(setup_seconds, 3),
                "total_elapsed_seconds": round(total_elapsed, 3),
                "completed_cases": self.completed,
                "total_cases": self.total_cases,
                "scored": self.scored,
                "abstained": self.abstained,
                "unusable": self.unusable,
                "skipped": self.skipped,
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "reasoning_tokens": self.reasoning_tokens,
                "total_tokens": total_tokens,
                "req_s": round(req_s, 2),
                "prefill_tok_s": round(prefill_tok_s, 1),
                "decode_tok_s": round(decode_tok_s, 1),
                "total_tok_s": round(total_tokens / elapsed, 1),
                "active_concurrency": active_concurrency,
                "peak_concurrency": self.peak_concurrency,
                "eta_seconds": None if eta_s is None else round(eta_s, 1),
                "active_params": self.active_params,
                "active_params_source": self.active_params_source,
                "running_c_data_flops": c_data_flops,
            }


# ---------------------------------------------------------------------------
# Optional Modular Offline vllm.LLM Backend Adapter (--backend offline-vllm)
# ---------------------------------------------------------------------------


def offline_output_to_openai_response(
    *,
    request_id: str,
    model: str,
    prompt_token_ids: list[int],
    output_token_ids: list[int],
    output_text: str,
    finish_reason: str,
    enable_thinking: bool,
    reasoning_parser: Any | None = None,
    tokenizer: Any | None = None,
) -> dict[str, Any]:
    """Convert a vLLM offline RequestOutput into an exact OpenAI ChatCompletion dict.

    Invokes vLLM's native `qwen4` reasoning parser when `enable_thinking=True` so
    `reasoning_tokens` and `content` match `vllm serve --reasoning-parser qwen4` bit-for-bit.
    """
    content = output_text
    reasoning_tokens: int | None = 0 if not enable_thinking else None

    if enable_thinking:
        if reasoning_parser is None:
            raise WorkerError(
                "offline-vllm requires vLLM's qwen4 reasoning parser when enable_thinking=True"
            )
        if hasattr(reasoning_parser, "extract_reasoning_content"):
            parsed_reasoning, parsed_content = reasoning_parser.extract_reasoning_content(
                output_text, None
            )
        elif hasattr(reasoning_parser, "extract_reasoning"):
            parsed_reasoning, parsed_content = reasoning_parser.extract_reasoning(output_text, None)
        else:
            raise WorkerError("unsupported vLLM reasoning parser interface")
        content = "" if parsed_content is None else parsed_content
        if parsed_reasoning is None:
            reasoning_tokens = 0
        elif hasattr(reasoning_parser, "count_reasoning_tokens"):
            reasoning_tokens = int(
                reasoning_parser.count_reasoning_tokens(output_token_ids, parsed_reasoning)
            )
        elif (
            hasattr(reasoning_parser, "think_end_token_id")
            and worker._integer(getattr(reasoning_parser, "think_end_token_id", None))
            and reasoning_parser.think_end_token_id in output_token_ids
        ):
            # Exact reasoning boundary up to and including </think> token ID (never miscounts
            # trailing EOS).
            reasoning_tokens = output_token_ids.index(reasoning_parser.think_end_token_id) + 1
        elif tokenizer is not None:
            reasoning_ids = tokenizer.encode(parsed_reasoning, add_special_tokens=False)
            reasoning_tokens = min(len(output_token_ids), len(reasoning_ids))
        else:
            raise WorkerError(
                "offline-vllm needs tokenizer or count_reasoning_tokens to meter reasoning_tokens"
            )

    completion_tokens = len(output_token_ids)
    prompt_tokens = len(prompt_token_ids)
    return {
        "id": f"chatcmpl-{request_id}",
        "object": "chat.completion",
        "model": model,
        "prompt_token_ids": list(prompt_token_ids),
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
        },
        "choices": [
            {
                "index": 0,
                "finish_reason": finish_reason,
                "token_ids": list(output_token_ids),
                "message": {
                    "role": "assistant",
                    "content": content,
                },
            }
        ],
    }


def _resolve_worker_gpu_id(rank: int) -> str:
    """The GPU id that offline worker `rank` should use."""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if visible:
        devices = [d.strip() for d in visible.split(",") if d.strip()]
        if rank < len(devices):
            return devices[rank]
    return str(rank)


def _resolve_offline_engram_cpu_offload(engram_mode: str) -> bool | None:
    """Whether the offline backend keeps the Engram table on CPU (auto: GPUs under 120 GB)."""
    if engram_mode == "off":
        return None
    if engram_mode == "gpu":
        return False
    if engram_mode == "cpu":
        return True
    if engram_mode != "auto":
        raise WorkerError(f"unsupported --engram-mode: {engram_mode!r}")
    try:
        cmd = ["nvidia-smi"]
        visible = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
        if visible and visible.lower() not in ("all", "void", "nodevfiles", "none"):
            cmd.extend(["-i", visible])
        cmd.extend(["--query-gpu=memory.total", "--format=csv,noheader,nounits"])
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            check=False,
            timeout=5.0,
        )
        if proc.returncode == 0:
            vrams = [
                int(line.strip().split(".")[0]) for line in proc.stdout.splitlines() if line.strip()
            ]
            if vrams and min(vrams) >= 120_000:
                return False
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return True


def _offline_vllm_worker_process(
    rank: int,
    gpu_id: str,
    snapshot_dir: str,
    model: str,
    *,
    max_model_len: int,
    gpu_memory_utilization: float,
    kv_cache_dtype: str,
    mtp_tokens: int,
    structured_json: bool,
    engram_cpu_offload: bool | None,
    task_queue: Any,
    result_queue: Any,
    thinking_budget: int | None = None,
    trust_remote_code: bool = False,
    reasoning_parser: str = DEFAULT_REASONING_PARSER,
) -> None:
    """Persistent per-GPU worker running one independent vllm.LLM(tensor_parallel_size=1) replica.

    Loads weights ONCE on startup and serves all chunks over `task_queue` until receiving `None`.
    """
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_id
    try:
        import inspect

        vllm_mod = importlib.import_module("vllm")
        reasoning_mod = importlib.import_module("vllm.reasoning")
        LLM = vllm_mod.LLM
        SamplingParams = vllm_mod.SamplingParams
        StructuredOutputsParams = getattr(
            importlib.import_module("vllm.sampling_params"),
            "StructuredOutputsParams",
            None,
        )
        parser_cls = (
            reasoning_mod.ReasoningParserManager.get_reasoning_parser(reasoning_parser)
            if reasoning_parser and reasoning_parser.lower() not in ("off", "none")
            else None
        )

        llm_params = inspect.signature(LLM.__init__).parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in llm_params.values())
        engine_arg_names: set[str] | None = None
        with suppress(Exception):
            arg_utils = importlib.import_module("vllm.engine.arg_utils")
            engine_args_cls = getattr(arg_utils, "EngineArgs", None)
            if engine_args_cls is not None:
                engine_arg_names = set(inspect.signature(engine_args_cls.__init__).parameters)

        def _supports_llm_kwarg(name: str) -> bool:
            """True if this vLLM version accepts the keyword `name`."""
            if name in llm_params:
                return True
            if engine_arg_names is not None:
                return name in engine_arg_names
            return has_var_kw

        llm_kwargs: dict[str, Any] = {
            "model": snapshot_dir,
            "tensor_parallel_size": 1,
            "max_model_len": max_model_len,
            "gpu_memory_utilization": gpu_memory_utilization,
            "kv_cache_dtype": kv_cache_dtype,
            "enable_prefix_caching": True,
            "enable_chunked_prefill": True,
        }
        if trust_remote_code and _supports_llm_kwarg("trust_remote_code"):
            llm_kwargs["trust_remote_code"] = True
        if _supports_llm_kwarg("language_model_only"):
            llm_kwargs["language_model_only"] = True
        elif _supports_llm_kwarg("limit_mm_per_prompt"):
            llm_kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0}
        if engram_cpu_offload is not None and _supports_llm_kwarg("engram_config"):
            if engram_cpu_offload:
                llm_kwargs["engram_config"] = {"cpu_offload": True, "dp_shared_memory": False}
            else:
                llm_kwargs["engram_config"] = {"cpu_offload": False}
        if mtp_tokens > 0:
            llm_kwargs["speculative_config"] = {
                "method": "mtp",
                "num_speculative_tokens": mtp_tokens,
                "index_share_for_mtp_iteration": True,
            }
        if thinking_budget is not None:
            sp_params = inspect.signature(SamplingParams).parameters
            if "thinking_token_budget" not in sp_params:
                raise RuntimeError(
                    "installed vLLM SamplingParams lacks 'thinking_token_budget'; "
                    "cannot enforce --thinking-budget in --backend offline-vllm"
                )
            vllm_config_mod = importlib.import_module("vllm.config")
            ReasoningConfig = getattr(vllm_config_mod, "ReasoningConfig", None)
            if ReasoningConfig is None:
                raise RuntimeError(
                    "installed vLLM vllm.config lacks ReasoningConfig; "
                    "cannot enforce --thinking-budget in --backend offline-vllm"
                )
            rc_params = inspect.signature(ReasoningConfig).parameters
            if "reasoning_start_str" not in rc_params or "reasoning_end_str" not in rc_params:
                raise RuntimeError(
                    "vllm.config.ReasoningConfig lacks reasoning_start_str/reasoning_end_str"
                )
            if not _supports_llm_kwarg("reasoning_config"):
                raise RuntimeError("vllm.LLM.__init__ does not accept reasoning_config")
            llm_kwargs["reasoning_config"] = ReasoningConfig(
                reasoning_start_str="<think>",
                reasoning_end_str="</think>",
            )
        llm = LLM(**llm_kwargs)
        tokenizer = llm.get_tokenizer()
        parser = parser_cls(tokenizer) if parser_cls is not None else None
        result_queue.put({"type": "ready", "rank": rank, "ok": True})
    except Exception as exc:  # noqa: BLE001
        result_queue.put(
            {"type": "ready", "rank": rank, "ok": False, "error": f"{type(exc).__name__}: {exc}"}
        )
        return

    while True:
        chunk_msg = task_queue.get()
        if chunk_msg is None:
            return
        chunk_id, cases_payload = chunk_msg
        try:
            prompts = []
            sampling_params_list = []
            for item in cases_payload:
                prompts.append({"prompt_token_ids": item["prompt_token_ids"]})
                sp_kwargs: dict[str, Any] = {
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "seed": 0,
                    "max_tokens": item["max_completion_tokens"],
                }
                if structured_json:
                    if StructuredOutputsParams is None:
                        raise RuntimeError(
                            "vLLM StructuredOutputsParams not available in installed vLLM"
                        )
                    sp_kwargs["structured_outputs"] = StructuredOutputsParams(
                        json=STRUCTURED_JSON_SCHEMAS[item["type"]]
                    )
                if thinking_budget is not None and item["enable_thinking"]:
                    sp_kwargs["thinking_token_budget"] = thinking_budget
                sampling_params_list.append(SamplingParams(**sp_kwargs))

            outputs = llm.generate(prompts, sampling_params_list, use_tqdm=False)
            converted = []
            for item, req_out in zip(cases_payload, outputs, strict=True):
                out0 = req_out.outputs[0]
                resp = offline_output_to_openai_response(
                    request_id=item["request_id"],
                    model=model,
                    prompt_token_ids=list(req_out.prompt_token_ids),
                    output_token_ids=list(out0.token_ids),
                    output_text=out0.text,
                    finish_reason=out0.finish_reason or "stop",
                    enable_thinking=item["enable_thinking"],
                    reasoning_parser=parser if item["enable_thinking"] else None,
                    tokenizer=tokenizer,
                )
                converted.append((item["id"], resp))
            result_queue.put(
                {
                    "type": "batch",
                    "chunk_id": chunk_id,
                    "rank": rank,
                    "ok": True,
                    "results": converted,
                }
            )
        except Exception as exc:  # noqa: BLE001
            result_queue.put(
                {
                    "type": "batch",
                    "chunk_id": chunk_id,
                    "rank": rank,
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
            return


class OfflineVLLMBackend:
    """Clean modular backend for persistent 4x independent `vllm.LLM` worker processes."""

    def __init__(
        self,
        *,
        snapshot_dir: str | Path,
        model: str,
        revision: str,
        num_workers: int = 4,
        max_model_len: int = 4096,
        gpu_memory_utilization: float = 0.92,
        kv_cache_dtype: str = "auto",
        mtp_tokens: int = 3,
        structured_json: bool = False,
        engram_cpu_offload: bool | None = True,
        thinking_budget: int | None = None,
        trust_remote_code: bool = False,
        reasoning_parser: str = DEFAULT_REASONING_PARSER,
        allow_model_dir_root: bool = False,
        thinking_kwarg_mode: str = "auto",
        reasoning_effort_true: str = DEFAULT_REASONING_EFFORT_TRUE,
        reasoning_effort_false: str = DEFAULT_REASONING_EFFORT_FALSE,
        _skip_vllm_check: bool = False,
        _worker_target: Any = None,
    ):
        """Configure the in-process vLLM workers (one per GPU) for a pinned snapshot."""
        if not _skip_vllm_check and importlib.util.find_spec("vllm") is None:
            raise ImportError(
                "offline-vllm backend requires `vllm` (Day-0 Qwen4 container: "
                "`vllm/vllm-openai:qwen4`). "
                "On CPU/dev machines without vLLM installed, use the default `--backend http` mode."
            )
        _validate_model_dir_root(
            str(snapshot_dir),
            revision,
            allow_model_dir_root=allow_model_dir_root,
        )
        self.snapshot_dir = str(snapshot_dir)
        self.model = model
        self.revision = revision
        self.num_workers = max(1, int(num_workers))
        self.max_model_len = int(max_model_len)
        self.gpu_memory_utilization = float(gpu_memory_utilization)
        self.kv_cache_dtype = kv_cache_dtype
        self.mtp_tokens = int(mtp_tokens)
        self.structured_json = bool(structured_json)
        self.engram_cpu_offload = None if engram_cpu_offload is None else bool(engram_cpu_offload)
        if thinking_budget is not None and (
            type(thinking_budget) is not int or thinking_budget < MIN_THINKING_BUDGET
        ):
            raise WorkerError(
                f"require thinking_budget to be None or an integer >= {MIN_THINKING_BUDGET} (got "
                f"{thinking_budget!r})"
            )
        self.thinking_budget = thinking_budget
        self.trust_remote_code = bool(trust_remote_code)
        self.reasoning_parser = str(reasoning_parser)
        self.thinking_kwarg_mode = _resolve_thinking_kwarg_mode(
            thinking_kwarg_mode, self.snapshot_dir
        )
        self.reasoning_effort_true = str(reasoning_effort_true)
        self.reasoning_effort_false = str(reasoning_effort_false)
        self._worker_target = _worker_target or _offline_vllm_worker_process

    def _poll_result(
        self, result_queue: Any, expected_ranks: set[int], procs: dict[int, Any]
    ) -> dict[str, Any]:
        """Wait for a worker result, failing if a worker process died."""
        while True:
            try:
                return result_queue.get(timeout=0.25)
            except Empty:
                for rank in sorted(expected_ranks):
                    proc = procs[rank]
                    if not proc.is_alive():
                        # Drain one last time in case the worker posted right before exiting.
                        try:
                            return result_queue.get_nowait()
                        except Empty:
                            raise WorkerError(
                                f"offline-vllm worker rank {rank} exited unexpectedly "
                                f"(exitcode={proc.exitcode}) without returning results"
                            ) from None

    def run_cases(
        self,
        cases: list[Case],
        receipt: GroupCommitReplyLog,
        tracker: ThroughputTracker,
        *,
        batch_size: int = DEFAULT_CHUNK_SIZE,
        deadline: Deadline | None = None,
        tokenizer_obj: Any = None,
    ) -> None:
        """Score the cases with the offline workers and log each result."""
        import multiprocessing as mp

        if not cases:
            return

        if tokenizer_obj is not None:
            tok = tokenizer_obj
        else:
            transformers_mod = importlib.import_module("transformers")
            tok_kwargs: dict[str, Any] = {"local_files_only": True}
            if self.trust_remote_code:
                tok_kwargs["trust_remote_code"] = True
            tok = transformers_mod.AutoTokenizer.from_pretrained(self.snapshot_dir, **tok_kwargs)
        adapter = LocalTokenizerAdapter(
            tok,
            self.snapshot_dir,
            self.max_model_len,
            thinking_kwarg_mode=self.thinking_kwarg_mode,
            reasoning_effort_true=self.reasoning_effort_true,
            reasoning_effort_false=self.reasoning_effort_false,
        )

        active_workers = min(self.num_workers, max(1, len(cases)))
        ctx = mp.get_context("spawn")
        task_queues: dict[int, Any] = {rank: ctx.Queue() for rank in range(active_workers)}
        result_queue = ctx.Queue()
        procs: dict[int, Any] = {}

        try:
            for rank in range(active_workers):
                worker_kwargs: dict[str, Any] = {
                    "max_model_len": self.max_model_len,
                    "gpu_memory_utilization": self.gpu_memory_utilization,
                    "kv_cache_dtype": self.kv_cache_dtype,
                    "mtp_tokens": self.mtp_tokens,
                    "structured_json": self.structured_json,
                    "engram_cpu_offload": self.engram_cpu_offload,
                    "task_queue": task_queues[rank],
                    "result_queue": result_queue,
                }
                if self.thinking_budget is not None:
                    worker_kwargs["thinking_budget"] = self.thinking_budget
                if self.trust_remote_code:
                    worker_kwargs["trust_remote_code"] = True
                if self.reasoning_parser != DEFAULT_REASONING_PARSER:
                    worker_kwargs["reasoning_parser"] = self.reasoning_parser
                p = ctx.Process(
                    target=self._worker_target,
                    args=(rank, _resolve_worker_gpu_id(rank), self.snapshot_dir, self.model),
                    kwargs=worker_kwargs,
                )
                p.start()
                procs[rank] = p

            # Wait for all persistent workers to finish loading weights BEFORE writing any submits.
            waiting_ready = set(range(active_workers))
            startup_errors: list[str] = []
            while waiting_ready:
                msg = self._poll_result(result_queue, waiting_ready, procs)
                r = int(msg["rank"])
                waiting_ready.discard(r)
                if not msg.get("ok"):
                    startup_errors.append(f"rank {r}: {msg.get('error')}")
            if startup_errors:
                raise WorkerError("; ".join(startup_errors))

            tracker.mark_inference_start()
            for chunk_id, start in enumerate(range(0, len(cases), batch_size)):
                if receipt.stopped.is_set() or (deadline is not None and deadline.remaining() <= 0):
                    break
                chunk = cases[start : start + batch_size]
                skip_records: list[dict[str, Any]] = []
                submit_records: list[dict[str, Any]] = []
                dispatch_items: list[tuple[Case, dict[str, str], list[int]]] = []
                for case in chunk:
                    tokens = adapter.tokenize_case(case)
                    identity = receipt.identity(case)
                    count = len(tokens)
                    if (
                        count > case.max_prompt_tokens
                        or count + case.max_completion_tokens > self.max_model_len
                    ):
                        reason = "prompt_cap" if count > case.max_prompt_tokens else "context_cap"
                        skip_records.append(
                            {
                                "event": "skip",
                                **identity,
                                **worker._unusable(reason),
                                "tokenized_prompt_tokens": count,
                            }
                        )
                        continue
                    submit_records.append(
                        {
                            "event": "submit",
                            **identity,
                            "endpoint": f"offline-vllm://gpu-pool-{self.num_workers}",
                            "reserved_prompt_tokens": count,
                            "reserved_completion_tokens": case.max_completion_tokens,
                            "prompt_tokens_sha256": worker._digest(tokens),
                        }
                    )
                    dispatch_items.append((case, identity, tokens))

                if skip_records or submit_records:
                    if not receipt.append_and_flush(skip_records + submit_records):
                        break
                    for _ in skip_records:
                        tracker.record_skip()
                if not dispatch_items:
                    continue

                shards: list[list[dict[str, Any]]] = [[] for _ in range(active_workers)]
                item_by_id: dict[str, tuple[Case, dict[str, str], list[int]]] = {}
                for idx, (case, identity, tokens) in enumerate(dispatch_items):
                    item_by_id[case.id] = (case, identity, tokens)
                    shards[idx % active_workers].append(
                        {
                            "id": case.id,
                            "type": case.type,
                            "request_id": identity["request_id"],
                            "prompt_token_ids": tokens,
                            "max_completion_tokens": case.max_completion_tokens,
                            "enable_thinking": case.enable_thinking,
                        }
                    )

                dispatched_ranks: set[int] = set()
                for rank, shard in enumerate(shards):
                    if not shard:
                        continue
                    task_queues[rank].put((chunk_id, shard))
                    dispatched_ranks.add(rank)

                worker_errors: list[str] = []
                identity_error: WorkerError | None = None
                while dispatched_ranks:
                    msg = self._poll_result(result_queue, dispatched_ranks, procs)
                    r = int(msg["rank"])
                    dispatched_ranks.discard(r)
                    if not msg.get("ok"):
                        worker_errors.append(f"rank {r}: {msg.get('error')}")
                        continue
                    for cid, response in msg["results"]:
                        case, identity, tokens = item_by_id[cid]
                        outcome = worker._result(
                            case, response, identity["request_id"], self.model, tokens
                        )
                        receipt.append_complete({"event": "complete", **identity, **outcome})
                        tracker.record_outcome(outcome)
                        if outcome["reason"] == "response_identity":
                            receipt.stopped.set()
                            if identity_error is None:
                                identity_error = WorkerError(
                                    f"offline-vllm rank {r} returned a mismatched request or model "
                                    f"ID"
                                )
                receipt.flush()
                if worker_errors:
                    raise WorkerError("; ".join(worker_errors))
                if identity_error is not None:
                    raise identity_error
        finally:
            for tq in task_queues.values():
                with suppress(Exception):
                    tq.put_nowait(None)
            for p in procs.values():
                p.join(timeout=5.0)
                if p.is_alive():
                    p.terminate()
                    p.join(timeout=2.0)


# ---------------------------------------------------------------------------
# High-Concurrency HTTP Execution Pipeline
# ---------------------------------------------------------------------------


def _generate_one(
    client: KeepAliveClient,
    endpoint_pool: EndpointPool,
    endpoint_idx: int,
    endpoint: str,
    case: Case,
    chat: dict[str, Any],
    tokens: list[int],
    identity: dict[str, str],
    receipt: GroupCommitReplyLog,
    tracker: ThroughputTracker,
    deadline: Deadline,
    timeout: float,
    *,
    structured_json: bool,
    verify_local_tokens: bool,
    thinking_budget: int | None = None,
    thinking_budget_mode: str = "native",
    drain_state: DrainState | None = None,
) -> None:
    """Send one chat request, validate the reply and return its log record."""
    payload: dict[str, Any] = {
        **chat,
        "n": 1,
        "stream": False,
        "seed": 0,
        "temperature": 0,
        "top_p": 1,
        "max_completion_tokens": case.max_completion_tokens,
        "truncate_prompt_tokens": len(tokens),
        "return_token_ids": True,
        # Keep include_reasoning=True even when enable_thinking=False: Day-0 Qwen4 vLLM
        # (0.1.dev26393+) drops choice["token_ids"]=None when include_reasoning=False, which
        # fails strict audit usage validation even though reasoning_tokens=0 and reasoning=None.
        "include_reasoning": True,
        "request_id": identity["request_id"],
    }
    if structured_json:
        payload["response_format"] = build_structured_response_format(case)
    _apply_thinking_budget_payload(payload, thinking_budget, thinking_budget_mode)

    try:
        try:
            response = client.request_json(
                endpoint, "/v1/chat/completions", deadline, timeout, payload, retry_transient=True
            )
        except TransportError:
            if drain_state is not None and drain_state.is_draining():
                # Graceful SIGTERM/SIGINT drain cancelled or timed out this in-flight request;
                # leave its durable submit pending so the next resume marks it interrupted cleanly.
                return
            reason = "deadline" if deadline.remaining() <= 0 else "transport"
            outcome = worker._unusable(reason)
            receipt.append_complete({"event": "complete", **identity, **outcome})
            tracker.record_outcome(outcome)
            if reason != "deadline":
                raise WorkerError(f"replica {endpoint} failed after submitting {case.id}") from None
            return

        outcome = worker._result(case, response, identity["request_id"], chat["model"], tokens)
        receipt.append_complete({"event": "complete", **identity, **outcome})
        tracker.record_outcome(outcome)

        if outcome["reason"] == "response_identity":
            receipt.stopped.set()
            raise WorkerError(f"replica {endpoint} returned a mismatched request or model ID")
        if verify_local_tokens and response.get("prompt_token_ids") != tokens:
            receipt.stopped.set()
            raise WorkerError(
                f"local tokenizer prompt_token_ids mismatch on case {case.id}: "
                f"local={len(tokens)} tokens vs "
                f"server={len(response.get('prompt_token_ids') or [])} tokens"
            )
    finally:
        endpoint_pool.release(endpoint_idx)


def _pretokenize_local_cases(
    cases: list[Case],
    local_adapter: LocalTokenizerAdapter,
    drain_state: DrainState | None,
) -> tuple[dict[str, array], dict[str, int] | None, bool]:
    """Pre-tokenize cases locally in 2,048-case batches using compact uint32 arrays."""
    local_token_cache: dict[str, array] = {}
    token_lengths: dict[str, int] | None = None
    draining_before_dispatch = False
    for start in range(0, len(cases), 2048):
        if drain_state is not None and drain_state.is_draining():
            draining_before_dispatch = True
            break
        batch_cases = cases[start : start + 2048]
        batch_tokens = local_adapter.tokenize_cases_batch(batch_cases, batch_size=2048)
        for case, toks in zip(batch_cases, batch_tokens, strict=True):
            if any(t < 0 or t >= (1 << 32) for t in toks):
                raise WorkerError(
                    f"local tokenizer returned out-of-range uint32 token ID for case {case.id}"
                )
            local_token_cache[case.id] = array("I", toks)
    if not draining_before_dispatch:
        token_lengths = {cid: len(arr) for cid, arr in local_token_cache.items()}
    return local_token_cache, token_lengths, draining_before_dispatch


def _tokenize_dispatch_batch(
    wave: list[Case],
    *,
    local_adapter: LocalTokenizerAdapter | None,
    local_token_cache: dict[str, array],
    tok_pool: ThreadPoolExecutor,
    client: KeepAliveClient,
    endpoint_pool: EndpointPool,
    model: str,
    deadline: Deadline,
    timeout: float,
    resolved_thinking_kwarg_mode: str,
    reasoning_effort_true: str,
    reasoning_effort_false: str,
    drain_state: DrainState | None,
    has_error: Callable[[], bool],
) -> tuple[list[tuple[Case, dict[str, Any], list[int], int]], bool, bool]:
    """Tokenize one dispatch batch locally or via concurrent `/tokenize` RPCs.

    Returns `(tokenized_wave, tok_stop, wave_stragglers)` so callers propagate
    straggler state into non-blocking pool teardown on SIGTERM during `/tokenize`.
    """
    tokenized_wave: list[tuple[Case, dict[str, Any], list[int], int]] = []
    if local_adapter is not None:
        for case in wave:
            chat = _chat_payload_base(
                case,
                model,
                thinking_kwarg_mode=resolved_thinking_kwarg_mode,
                reasoning_effort_true=reasoning_effort_true,
                reasoning_effort_false=reasoning_effort_false,
            )
            toks_list = local_token_cache.pop(case.id).tolist()
            tokenized_wave.append((case, chat, toks_list, local_adapter.max_model_len))
        return tokenized_wave, False, False

    def _tok_with_release(ep_i: int, ep_url: str, c: Case) -> tuple[dict[str, Any], list[int], int]:
        """Tokenize one case remotely and free its endpoint slot afterwards."""
        try:
            return _remote_tokenize(
                client,
                ep_url,
                c,
                model,
                deadline,
                timeout,
                thinking_kwarg_mode=resolved_thinking_kwarg_mode,
                reasoning_effort_true=reasoning_effort_true,
                reasoning_effort_false=reasoning_effort_false,
            )
        finally:
            endpoint_pool.release(ep_i)

    tok_futures: list[tuple[Case, Future[tuple[dict[str, Any], list[int], int]]]] = []
    for case in wave:
        if drain_state is not None and drain_state.is_draining():
            break
        ep_idx, ep = endpoint_pool.acquire()
        tok_futures.append((case, tok_pool.submit(_tok_with_release, ep_idx, ep, case)))

    tok_stop = False
    wave_stragglers = False
    try:
        for case, tfut in tok_futures:
            while True:
                if drain_state is not None and drain_state.is_draining():
                    d_rem = drain_state.remaining()
                    if d_rem is None or d_rem <= 0:
                        tok_stop = True
                        wave_stragglers = True
                        break
                    wait_s = min(d_rem, 0.25)
                else:
                    wait_s = 0.25
                try:
                    chat, toks, ctx = tfut.result(timeout=wait_s)
                    tokenized_wave.append((case, chat, toks, ctx))
                    break
                except FuturesTimeoutError:
                    if deadline.remaining() <= 0:
                        tok_stop = True
                        break
                    continue
                except TransportError:
                    if deadline.remaining() <= 0 or (
                        drain_state is not None and drain_state.is_draining()
                    ):
                        tok_stop = True
                        break
                    if has_error():
                        tok_stop = True
                        break
                    raise
            if tok_stop:
                for _, rem_fut in tok_futures:
                    rem_fut.cancel()
                if any(not rem_fut.done() for _, rem_fut in tok_futures):
                    wave_stragglers = True
                break
    except BaseException:
        for _, rem_fut in tok_futures:
            rem_fut.cancel()
        raise
    return tokenized_wave, tok_stop, wave_stragglers


def _stage_batch_records(
    tokenized_wave: list[tuple[Case, dict[str, Any], list[int], int]],
    *,
    receipt: GroupCommitReplyLog,
    endpoint_pool: EndpointPool,
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, Any]],
    list[tuple[int, str, Case, dict[str, Any], list[int], dict[str, str]]],
]:
    """Classify tokenized batch entries into durable skip vs submit records and acquire
    endpoints."""
    skip_records: list[dict[str, Any]] = []
    submit_records: list[dict[str, Any]] = []
    to_dispatch: list[tuple[int, str, Case, dict[str, Any], list[int], dict[str, str]]] = []
    for case, chat, toks, ctx in tokenized_wave:
        identity = receipt.identity(case)
        count = len(toks)
        if count > case.max_prompt_tokens or count + case.max_completion_tokens > ctx:
            reason = "prompt_cap" if count > case.max_prompt_tokens else "context_cap"
            skip_records.append(
                {
                    "event": "skip",
                    **identity,
                    **worker._unusable(reason),
                    "tokenized_prompt_tokens": count,
                }
            )
            continue
        ep_idx, ep = endpoint_pool.acquire()
        submit_records.append(
            {
                "event": "submit",
                **identity,
                "endpoint": ep,
                "reserved_prompt_tokens": count,
                "reserved_completion_tokens": case.max_completion_tokens,
                "prompt_tokens_sha256": worker._digest(toks),
            }
        )
        to_dispatch.append((ep_idx, ep, case, chat, toks, identity))
    return skip_records, submit_records, to_dispatch


def _drain_and_shutdown_pools(
    active: set[Future[None]],
    *,
    retire: Callable[..., bool],
    drain_state: DrainState | None,
    receipt: GroupCommitReplyLog,
    client: KeepAliveClient,
    gen_pool: ThreadPoolExecutor,
    tok_pool: ThreadPoolExecutor,
    stragglers_left: bool,
) -> None:
    """Drain in-flight generation futures within graceful drain budget and tear down pools."""
    while active:
        if drain_state is not None and drain_state.is_draining():
            d_rem = drain_state.remaining()
            if d_rem is None or d_rem <= 0:
                stragglers_left = True
                break
            retire(block=True, seconds=min(d_rem, 0.25))
        else:
            retire(block=True, seconds=0.25)
    receipt.flush()
    if stragglers_left:
        global _HAS_DETACHED_STRAGGLERS
        _HAS_DETACHED_STRAGGLERS = True
        receipt.seal()
        client.close()
        gen_pool.shutdown(wait=False, cancel_futures=True)
        tok_pool.shutdown(wait=False, cancel_futures=True)
    else:
        gen_pool.shutdown(wait=True)
        tok_pool.shutdown(wait=True)


def _execute_http_pipeline(
    *,
    cases: list[Case],
    endpoints: list[str],
    concurrency: int,
    model: str,
    revision: str,
    receipt: GroupCommitReplyLog,
    tracker: ThroughputTracker,
    deadline: Deadline,
    timeout: float,
    fsync_batch_size: int,
    chunk_size: int,
    sort_order: str,
    priority_count: int,
    priority_ids: set[str] | None,
    preserve_check_prefix: bool,
    structured_json: bool,
    local_tokenizer: bool,
    tokenizer_path: str | Path | None,
    tokenizer_obj: Any,
    require_local_tokenizer: bool,
    max_model_len_override: int | None,
    max_retries: int,
    progress_interval_seconds: float,
    thinking_budget: int | None = None,
    thinking_budget_mode: str = "native",
    skip_thinking_budget_probe: bool = False,
    drain_state: DrainState | None = None,
    trust_remote_code: bool = False,
    thinking_kwarg_mode: str = "auto",
    reasoning_effort_true: str = DEFAULT_REASONING_EFFORT_TRUE,
    reasoning_effort_false: str = DEFAULT_REASONING_EFFORT_FALSE,
    allow_model_dir_root: bool = False,
    expected_model_root: str | Path | None = None,
) -> dict[str, Any]:
    """Score all remaining cases over HTTP: tokenize, log submits, dispatch, log completions."""
    endpoint_pool = EndpointPool(endpoints)
    tokenizer_mode = "remote_concurrent"
    local_adapter: LocalTokenizerAdapter | None = None
    probe_reasoning_tokens: int | None = None
    # Use a dedicated tokenize helper pool when using remote concurrent /tokenize so
    # tokenization never starves in-flight /v1/chat/completions workers.
    tok_workers = min(max(len(endpoints) * 16, 32), max(1, concurrency))

    with KeepAliveClient(
        pool_connections=max(len(endpoints) * 4, 16),
        pool_maxsize=max(concurrency + tok_workers + 64, 64),
        max_retries=max_retries,
        drain_state=drain_state,
    ) as client:
        pin = _check_models(
            client,
            endpoints,
            model,
            revision,
            deadline,
            timeout,
            allow_model_dir_root=allow_model_dir_root,
            expected_model_root=expected_model_root,
        )
        resolved_thinking_kwarg_mode = _resolve_thinking_kwarg_mode(
            thinking_kwarg_mode,
            tokenizer_path if tokenizer_path is not None else pin.snapshot_root,
        )

        if thinking_budget is not None and not skip_thinking_budget_probe:
            probe_reasoning_tokens = _probe_thinking_budget(
                client,
                endpoints[0],
                model,
                deadline,
                timeout,
                thinking_budget_mode=thinking_budget_mode,
                thinking_kwarg_mode=resolved_thinking_kwarg_mode,
                reasoning_effort_true=reasoning_effort_true,
                reasoning_effort_false=reasoning_effort_false,
            )

        if local_tokenizer:
            local_adapter = load_local_tokenizer(
                pin=pin,
                revision=revision,
                tokenizer_path=tokenizer_path,
                tokenizer_obj=tokenizer_obj,
                max_model_len_override=max_model_len_override,
                client=client,
                probe_endpoint=endpoints[0],
                probe_cases=cases,
                deadline=deadline,
                timeout=timeout,
                require_local=require_local_tokenizer,
                trust_remote_code=trust_remote_code,
                allow_model_dir_root=allow_model_dir_root,
                thinking_kwarg_mode=resolved_thinking_kwarg_mode,
                reasoning_effort_true=reasoning_effort_true,
                reasoning_effort_false=reasoning_effort_false,
            )
            if local_adapter is not None:
                tokenizer_mode = "local_pinned"

        # Pre-tokenize locally in 2,048-case batches using compact 4-byte `array("I")` (9x lower RSS
        # than Python list[int]) and pop entries on dispatch.
        local_token_cache: dict[str, array] = {}
        token_lengths: dict[str, int] | None = None
        draining_before_dispatch = False
        if local_adapter is not None:
            local_token_cache, token_lengths, draining_before_dispatch = _pretokenize_local_cases(
                cases, local_adapter, drain_state
            )

        if draining_before_dispatch or (drain_state is not None and drain_state.is_draining()):
            early_result: dict[str, Any] = {
                "tokenizer_mode": tokenizer_mode,
                "snapshot_root": pin.snapshot_root,
                "endpoint_dispatched": endpoint_pool.dispatched_counts(),
                "http_retries": client.retry_count,
                "fsync_count": receipt.fsync_count,
            }
            if probe_reasoning_tokens is not None:
                early_result["probe_reasoning_tokens"] = probe_reasoning_tokens
            return early_result

        planned = plan_execution_order(
            cases,
            priority_count=priority_count,
            priority_ids=priority_ids,
            chunk_size=chunk_size,
            sort_order=sort_order,
            preserve_check_prefix=preserve_check_prefix,
            token_lengths=token_lengths,
        )

        # Cap submit batch size to min(concurrency, fsync_batch_size) so we never have more
        # durable submits on disk than requests immediately dispatched into the in-flight pool.
        # In steady state (len(active) > 0), wait until at least `refill_threshold` slots are
        # free (or only fewer cases remain) before issuing the next submit batch.
        submit_wave_cap = max(1, min(concurrency, fsync_batch_size))
        if concurrency >= 64:
            refill_threshold = min(submit_wave_cap, max(1, concurrency // 4))
        else:
            refill_threshold = min(submit_wave_cap, max(1, concurrency // 2))
        tracker.mark_inference_start()
        last_progress = time.monotonic()

        active: set[Future[None]] = set()
        done: SimpleQueue[Future[None]] = SimpleQueue()
        first_error: BaseException | None = None

        def retire(*, block: bool = False, seconds: float | None = None) -> bool:
            """Collect one finished request, keeping the first error."""
            nonlocal first_error
            try:
                fut = done.get(block=block, timeout=seconds)
            except Empty:
                return False
            active.discard(fut)
            try:
                fut.result()
            except BaseException as exc:  # noqa: BLE001
                if first_error is None:
                    first_error = exc
                    receipt.stopped.set()
            return True

        def maybe_log_progress() -> None:
            """Print a progress line every `progress_interval_seconds`."""
            nonlocal last_progress
            if progress_interval_seconds <= 0:
                return
            now = time.monotonic()
            if now - last_progress >= progress_interval_seconds:
                last_progress = now
                snap = tracker.snapshot(active_concurrency=len(active))
                eta_str = "n/a" if snap["eta_seconds"] is None else f"{snap['eta_seconds']:.1f}s"
                print(
                    f"[qwen_fast_runner] {snap['completed_cases']}/{snap['total_cases']} "
                    f"({snap['req_s']:.1f} req/s | prefill {snap['prefill_tok_s']:.0f} tok/s | "
                    f"decode {snap['decode_tok_s']:.0f} tok/s | active "
                    f"{snap['active_concurrency']} | "
                    f"ETA {eta_str} | C_data {snap['running_c_data_flops']:.3e})",
                    file=sys.stderr,
                )

        # Explicitly manage thread pools (never `with ThreadPoolExecutor` blocking on
        # `shutdown(wait=True)`)
        # so SIGTERM graceful drain never hangs past `--graceful-drain-seconds`.
        gen_pool = ThreadPoolExecutor(max_workers=concurrency)
        tok_pool = ThreadPoolExecutor(max_workers=tok_workers)
        stragglers_left = False
        idx = 0
        total = len(planned)
        try:
            while idx < total:
                while retire():
                    pass
                if (
                    first_error is not None
                    or receipt.stopped.is_set()
                    or deadline.remaining() <= 0
                    or (drain_state is not None and drain_state.is_draining())
                ):
                    break

                free_slots = concurrency - len(active)
                remaining = total - idx
                min_wave = min(refill_threshold, remaining) if active else 1
                if free_slots < min_wave:
                    rem = deadline.remaining()
                    if rem <= 0:
                        break
                    retire(block=True, seconds=min(rem, 0.25))
                    maybe_log_progress()
                    continue

                wave_size = min(free_slots, submit_wave_cap, remaining)
                wave = planned[idx : idx + wave_size]
                idx += wave_size

                # Tokenize this batch (local popped array("I") OR concurrent keep-alive /tokenize
                # RPCs).
                tokenized_wave, tok_stop, wave_stragglers = _tokenize_dispatch_batch(
                    wave,
                    local_adapter=local_adapter,
                    local_token_cache=local_token_cache,
                    tok_pool=tok_pool,
                    client=client,
                    endpoint_pool=endpoint_pool,
                    model=model,
                    deadline=deadline,
                    timeout=timeout,
                    resolved_thinking_kwarg_mode=resolved_thinking_kwarg_mode,
                    reasoning_effort_true=reasoning_effort_true,
                    reasoning_effort_false=reasoning_effort_false,
                    drain_state=drain_state,
                    has_error=lambda: first_error is not None,
                )
                stragglers_left |= wave_stragglers
                if tok_stop:
                    break

                while retire():
                    pass
                if (
                    first_error is not None
                    or receipt.stopped.is_set()
                    or deadline.remaining() <= 0
                    or (drain_state is not None and drain_state.is_draining())
                ):
                    break

                skip_records, submit_records, to_dispatch = _stage_batch_records(
                    tokenized_wave, receipt=receipt, endpoint_pool=endpoint_pool
                )

                if deadline.remaining() <= 0 or (
                    drain_state is not None and drain_state.is_draining()
                ):
                    for ep_idx, *_ in to_dispatch:
                        endpoint_pool.release(ep_idx)
                    if skip_records and receipt.append_and_flush(skip_records):
                        for _ in skip_records:
                            tracker.record_skip()
                    break

                # Durable submit-before-dispatch: single os.fsync() per batch.
                if skip_records or submit_records:
                    ok = receipt.append_and_flush(skip_records + submit_records)
                    if not ok:
                        for ep_idx, *_ in to_dispatch:
                            endpoint_pool.release(ep_idx)
                        break
                    for _ in skip_records:
                        tracker.record_skip()

                for ep_idx, ep, case, chat, toks, identity in to_dispatch:
                    fut = gen_pool.submit(
                        _generate_one,
                        client,
                        endpoint_pool,
                        ep_idx,
                        ep,
                        case,
                        chat,
                        toks,
                        identity,
                        receipt,
                        tracker,
                        deadline,
                        timeout,
                        structured_json=structured_json,
                        verify_local_tokens=(local_adapter is not None),
                        thinking_budget=thinking_budget,
                        thinking_budget_mode=thinking_budget_mode,
                        drain_state=drain_state,
                    )
                    active.add(fut)
                    fut.add_done_callback(done.put)
                tracker.observe_concurrency(len(active))
                maybe_log_progress()
        finally:
            _drain_and_shutdown_pools(
                active,
                retire=retire,
                drain_state=drain_state,
                receipt=receipt,
                client=client,
                gen_pool=gen_pool,
                tok_pool=tok_pool,
                stragglers_left=stragglers_left,
            )

        if first_error is not None:
            raise first_error

        result: dict[str, Any] = {
            "tokenizer_mode": tokenizer_mode,
            "thinking_kwarg_mode": resolved_thinking_kwarg_mode,
            "snapshot_root": pin.snapshot_root,
            "endpoint_dispatched": endpoint_pool.dispatched_counts(),
            "http_retries": client.retry_count,
            "fsync_count": receipt.fsync_count,
        }
        if probe_reasoning_tokens is not None:
            result["probe_reasoning_tokens"] = probe_reasoning_tokens
        return result


# ---------------------------------------------------------------------------
# Endpoint Parsing & Public Run Entrypoint
# ---------------------------------------------------------------------------


def parse_endpoints(
    raw_endpoints: list[str] | None, comma_endpoints: str | None = None
) -> list[str]:
    """Parse, validate, and deduplicate loopback replica endpoint URLs from CLI flags."""
    items: list[str] = []
    if raw_endpoints:
        for entry in raw_endpoints:
            for part in entry.split(","):
                stripped = part.strip()
                if stripped:
                    items.append(stripped)
    if comma_endpoints:
        for part in comma_endpoints.split(","):
            stripped = part.strip()
            if stripped:
                items.append(stripped)
    if not items:
        raise WorkerError("at least one loopback --endpoint or --endpoints value is required")
    normalized: list[str] = []
    seen: set[str] = set()
    for item in items:
        try:
            norm = worker._endpoint(item)
        except argparse.ArgumentTypeError as exc:
            raise WorkerError(str(exc)) from None
        if norm in seen:
            raise WorkerError(f"duplicate endpoint specified: {norm}")
        seen.add(norm)
        normalized.append(norm)
    return normalized


@contextmanager
def _install_drain_signals(drain_state: DrainState) -> Iterator[None]:
    """Install SIGTERM/SIGINT graceful-drain handlers on the main thread and restore on exit."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def _on_signal(signum: int, _frame: Any) -> None:
        drain_state.trigger(signum)

    prev_sigterm = signal.signal(signal.SIGTERM, _on_signal)
    prev_sigint = signal.signal(signal.SIGINT, _on_signal)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, prev_sigterm)
        signal.signal(signal.SIGINT, prev_sigint)


def _validate_run_args(args: argparse.Namespace) -> dict[str, Any]:
    """Validate runner CLI arguments, endpoints, and RLIMIT_NOFILE floor."""
    backend = getattr(args, "backend", "http")
    if backend not in ("http", "offline-vllm"):
        raise WorkerError(f"unsupported backend: {backend!r}")

    if backend == "http":
        endpoints = parse_endpoints(
            getattr(args, "endpoint", None), getattr(args, "endpoints", None)
        )
    else:
        endpoints = [f"offline-vllm://gpu-pool-{getattr(args, 'num_workers', 4)}"]

    concurrency = int(getattr(args, "concurrency", DEFAULT_CONCURRENCY))
    if not worker._integer(concurrency, 1) or concurrency > MAX_TOTAL_CONCURRENCY:
        raise WorkerError(f"require 1 <= --concurrency <= {MAX_TOTAL_CONCURRENCY}")
    if not 1 <= args.request_timeout_seconds <= args.wall_seconds <= MAX_WALL_SECONDS:
        raise WorkerError("require 1 <= request timeout <= wall seconds <= 86400")
    fsync_batch_size = int(getattr(args, "fsync_batch_size", DEFAULT_FSYNC_BATCH_SIZE))
    if not worker._integer(fsync_batch_size, 1):
        raise WorkerError("require --fsync-batch-size >= 1")
    fsync_interval_seconds = float(
        getattr(args, "fsync_interval_seconds", DEFAULT_FSYNC_INTERVAL_SECONDS)
    )
    if not math.isfinite(fsync_interval_seconds) or fsync_interval_seconds <= 0.0:
        raise WorkerError("require --fsync-interval-seconds > 0")
    graceful_drain_seconds = float(
        getattr(args, "graceful_drain_seconds", DEFAULT_GRACEFUL_DRAIN_SECONDS)
    )
    if not math.isfinite(graceful_drain_seconds) or graceful_drain_seconds < 0.0:
        raise WorkerError("require --graceful-drain-seconds >= 0")
    lock_wait_seconds = float(getattr(args, "lock_wait_seconds", DEFAULT_LOCK_WAIT_SECONDS))
    if not math.isfinite(lock_wait_seconds) or lock_wait_seconds < 0.0:
        raise WorkerError("require --lock-wait-seconds >= 0")
    allow_cross_node_resume = bool(getattr(args, "allow_cross_node_resume", False))
    chunk_size = int(getattr(args, "chunk_size", DEFAULT_CHUNK_SIZE))
    if not worker._integer(chunk_size, 1):
        raise WorkerError("require --chunk-size >= 1")
    if args.receipt.exists() and args.queue.samefile(args.receipt):
        raise WorkerError("queue and receipt must be separate files")

    # Auto-raise RLIMIT_NOFILE for high-concurrency HTTP keep-alive sockets and fail fast if too
    # low.
    if backend == "http":
        soft_nofile, hard_nofile = resource.getrlimit(resource.RLIMIT_NOFILE)
        target_nofile = concurrency * 4 + 1024
        if hard_nofile == resource.RLIM_INFINITY:
            desired_nofile = max(soft_nofile, target_nofile)
        else:
            desired_nofile = min(hard_nofile, max(soft_nofile, target_nofile))
        if desired_nofile > soft_nofile:
            with suppress(OSError, ValueError):
                resource.setrlimit(resource.RLIMIT_NOFILE, (desired_nofile, hard_nofile))
            soft_nofile, hard_nofile = resource.getrlimit(resource.RLIMIT_NOFILE)
        if soft_nofile < concurrency + 128:
            raise WorkerError(
                f"RLIMIT_NOFILE soft limit ({soft_nofile}) is below required {concurrency + 128} "
                f"for --concurrency {concurrency}; raise `ulimit -n` or lower --concurrency"
            )

    return {
        "backend": backend,
        "endpoints": endpoints,
        "concurrency": concurrency,
        "fsync_batch_size": fsync_batch_size,
        "fsync_interval_seconds": fsync_interval_seconds,
        "graceful_drain_seconds": graceful_drain_seconds,
        "lock_wait_seconds": lock_wait_seconds,
        "allow_cross_node_resume": allow_cross_node_resume,
        "chunk_size": chunk_size,
    }


def _validate_queue_options(
    args: argparse.Namespace,
    cases: dict[str, Case],
    *,
    backend: str,
) -> tuple[bool, int | None, str, bool]:
    """Validate structured-JSON and thinking-budget constraints against the loaded queue."""
    structured_json = bool(getattr(args, "structured_json", False))
    thinking_budget = getattr(args, "thinking_budget", None)
    raw_budget_mode = getattr(args, "thinking_budget_mode", None)
    thinking_budget_mode = "native" if raw_budget_mode is None else str(raw_budget_mode)
    skip_thinking_budget_probe = bool(getattr(args, "skip_thinking_budget_probe", False))
    if thinking_budget_mode not in THINKING_BUDGET_MODES:
        raise WorkerError(
            f"unsupported --thinking-budget-mode: {thinking_budget_mode!r} "
            f"(expected one of {THINKING_BUDGET_MODES})"
        )
    if structured_json:
        validate_structured_json_cases(cases)
    if thinking_budget is not None:
        if type(thinking_budget) is not int or thinking_budget < MIN_THINKING_BUDGET:
            raise WorkerError(
                f"require --thinking-budget to be an integer >= {MIN_THINKING_BUDGET} (got "
                f"{thinking_budget!r})"
            )
        if structured_json:
            raise WorkerError("--thinking-budget cannot be combined with --structured-json")
        if backend == "offline-vllm" and thinking_budget_mode != "native":
            raise WorkerError("--backend offline-vllm only supports --thinking-budget-mode native")
        min_comp_cap = thinking_budget + THINKING_BUDGET_COMPLETION_HEADROOM
        for case in cases.values():
            if case.enable_thinking is not True:
                raise WorkerError(
                    f"--thinking-budget {thinking_budget} requires uniform enable_thinking=True "
                    f"across the queue "
                    f"(found enable_thinking={case.enable_thinking!r} on case {case.id!r}; "
                    f"prevents operator error and vLLM sync_batch SWAP aliasing)"
                )
            if case.max_completion_tokens < min_comp_cap:
                raise WorkerError(
                    f"--thinking-budget {thinking_budget} requires max_completion_tokens >= "
                    f"{min_comp_cap} "
                    f"(case {case.id!r} has max_completion_tokens={case.max_completion_tokens})"
                )
    return structured_json, thinking_budget, thinking_budget_mode, skip_thinking_budget_probe


def _resolve_runner_active_params(args: argparse.Namespace) -> tuple[int, str, Any]:
    """Resolve active_params for live C_data telemetry (explicit `--active-params` overrides
    `--snapshot-config`)."""
    snapshot_config = getattr(args, "snapshot_config", None)
    active_params_arg = getattr(args, "active_params", None)
    parsed_explicit = (
        _parse_positive_active_params(active_params_arg) if active_params_arg is not None else None
    )
    active_params, active_params_source, _ = resolve_active_params(
        active_params=parsed_explicit,
        snapshot_config_path=snapshot_config,
        prefer_explicit=True,
        default_source="pre_run_reference_estimate",
    )
    return active_params, active_params_source, snapshot_config


def _dispatch_backend(
    args: argparse.Namespace,
    *,
    backend: str,
    endpoints: list[str],
    model: str,
    concurrency: int,
    fsync_batch_size: int,
    chunk_size: int,
    priority_count: int,
    priority_ids: set[str] | None,
    structured_json: bool,
    thinking_budget: int | None,
    thinking_budget_mode: str,
    skip_thinking_budget_probe: bool,
    remaining_cases: list[Case],
    receipt: GroupCommitReplyLog,
    tracker: ThroughputTracker,
    deadline: Deadline,
    drain_state: DrainState,
    snapshot_config: Any,
    tokenizer_obj: Any,
) -> dict[str, Any]:
    """Execute remaining queue cases through either the offline-vllm or HTTP backend."""
    trust_remote_code = bool(getattr(args, "trust_remote_code", False))
    thinking_kwarg_mode = str(getattr(args, "thinking_kwarg_mode", "auto") or "auto")
    reasoning_effort_true = str(
        getattr(args, "reasoning_effort_true", DEFAULT_REASONING_EFFORT_TRUE)
        or DEFAULT_REASONING_EFFORT_TRUE
    )
    reasoning_effort_false = str(
        getattr(args, "reasoning_effort_false", DEFAULT_REASONING_EFFORT_FALSE)
        or DEFAULT_REASONING_EFFORT_FALSE
    )
    reasoning_parser = str(
        getattr(args, "reasoning_parser", DEFAULT_REASONING_PARSER) or DEFAULT_REASONING_PARSER
    )
    allow_model_dir_root = bool(getattr(args, "allow_model_dir_root", False))
    expected_model_root = getattr(args, "tokenizer_path", None) or (
        Path(snapshot_config).parent if snapshot_config is not None else None
    )
    if backend == "offline-vllm":
        snap_dir = getattr(args, "snapshot_dir", None)
        if not snap_dir:
            raise WorkerError("--snapshot-dir is required when --backend offline-vllm")
        engram_cpu_offload = _resolve_offline_engram_cpu_offload(
            str(getattr(args, "engram_mode", "auto"))
        )
        engine = OfflineVLLMBackend(
            snapshot_dir=snap_dir,
            model=model,
            revision=args.revision,
            num_workers=int(getattr(args, "num_workers", 4)),
            max_model_len=int(getattr(args, "max_model_len", None) or 4096),
            gpu_memory_utilization=float(getattr(args, "gpu_memory_utilization", 0.92)),
            kv_cache_dtype=str(getattr(args, "kv_cache_dtype", "auto")),
            mtp_tokens=int(getattr(args, "mtp_tokens", 3)),
            structured_json=structured_json,
            engram_cpu_offload=engram_cpu_offload,
            thinking_budget=thinking_budget,
            trust_remote_code=trust_remote_code,
            reasoning_parser=reasoning_parser,
            allow_model_dir_root=allow_model_dir_root,
            thinking_kwarg_mode=thinking_kwarg_mode,
            reasoning_effort_true=reasoning_effort_true,
            reasoning_effort_false=reasoning_effort_false,
        )
        planned = plan_execution_order(
            remaining_cases,
            priority_count=priority_count,
            priority_ids=priority_ids,
            chunk_size=chunk_size,
            sort_order=str(getattr(args, "sort_order", "desc")),
            preserve_check_prefix=not bool(getattr(args, "no_preserve_check_prefix", False)),
        )
        engine.run_cases(
            planned,
            receipt,
            tracker,
            batch_size=chunk_size,
            deadline=deadline,
            tokenizer_obj=tokenizer_obj,
        )
        return {
            "tokenizer_mode": "offline_vllm_local",
            "thinking_kwarg_mode": engine.thinking_kwarg_mode,
            "endpoint_dispatched": {endpoints[0]: len(planned)},
            "http_retries": 0,
            "fsync_count": receipt.fsync_count,
        }

    return _execute_http_pipeline(
        cases=remaining_cases,
        endpoints=endpoints,
        concurrency=concurrency,
        model=model,
        revision=args.revision,
        receipt=receipt,
        tracker=tracker,
        deadline=deadline,
        timeout=float(args.request_timeout_seconds),
        fsync_batch_size=fsync_batch_size,
        chunk_size=chunk_size,
        sort_order=str(getattr(args, "sort_order", "desc")),
        priority_count=priority_count,
        priority_ids=priority_ids,
        preserve_check_prefix=not bool(getattr(args, "no_preserve_check_prefix", False)),
        structured_json=structured_json,
        local_tokenizer=bool(getattr(args, "local_tokenizer", False)),
        tokenizer_path=getattr(args, "tokenizer_path", None),
        tokenizer_obj=tokenizer_obj,
        require_local_tokenizer=bool(getattr(args, "require_local_tokenizer", False)),
        max_model_len_override=getattr(args, "max_model_len", None),
        max_retries=int(getattr(args, "max_retries", DEFAULT_MAX_RETRIES)),
        progress_interval_seconds=float(getattr(args, "progress_interval_seconds", 10.0)),
        thinking_budget=thinking_budget,
        thinking_budget_mode=thinking_budget_mode,
        skip_thinking_budget_probe=skip_thinking_budget_probe,
        drain_state=drain_state,
        trust_remote_code=trust_remote_code,
        thinking_kwarg_mode=thinking_kwarg_mode,
        reasoning_effort_true=reasoning_effort_true,
        reasoning_effort_false=reasoning_effort_false,
        allow_model_dir_root=allow_model_dir_root,
        expected_model_root=expected_model_root,
    )


def run(
    args: argparse.Namespace,
    *,
    tokenizer_obj: Any = None,
    _drain_state: DrainState | None = None,
) -> dict[str, Any]:
    """Execute a pinned queue and return a telemetry summary dict."""
    global _HAS_DETACHED_STRAGGLERS
    _HAS_DETACHED_STRAGGLERS = False
    cfg = _validate_run_args(args)
    backend = cfg["backend"]
    endpoints = cfg["endpoints"]
    concurrency = cfg["concurrency"]
    fsync_batch_size = cfg["fsync_batch_size"]
    fsync_interval_seconds = cfg["fsync_interval_seconds"]
    graceful_drain_seconds = cfg["graceful_drain_seconds"]
    lock_wait_seconds = cfg["lock_wait_seconds"]
    allow_cross_node_resume = cfg["allow_cross_node_resume"]
    chunk_size = cfg["chunk_size"]

    cases = worker._load_queue(args)
    structured_json, thinking_budget, thinking_budget_mode, skip_thinking_budget_probe = (
        _validate_queue_options(args, cases, backend=backend)
    )
    active_params, active_params_source, snapshot_config = _resolve_runner_active_params(args)

    model = f"{args.checkpoint}@{args.revision}"
    manifest = {
        "schema": args.schema,
        "runner": RUNNER_VERSION,
        "backend": backend,
        "queue_sha256": args.queue_sha256,
        "case_count": len(cases),
        "checkpoint": args.checkpoint,
        "revision": args.revision,
        "served_model": model,
        "endpoints": endpoints,
        "max_prompt_tokens": args.max_prompt_tokens,
        "max_completion_tokens": args.max_completion_tokens,
        "wall_seconds": args.wall_seconds,
        "request_timeout_seconds": args.request_timeout_seconds,
        "concurrency": concurrency,
        "structured_json": structured_json,
    }
    if thinking_budget is not None:
        manifest["thinking_budget"] = thinking_budget
        if thinking_budget_mode != "native":
            manifest["thinking_budget_mode"] = thinking_budget_mode

    drain_state = _drain_state if _drain_state is not None else DrainState(graceful_drain_seconds)

    with _install_drain_signals(drain_state):
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        with args.receipt.open("a+b") as stream:
            receipt = GroupCommitReplyLog(
                stream,
                manifest,
                cases,
                fsync_batch_size=fsync_batch_size,
                fsync_interval_seconds=fsync_interval_seconds,
                allow_cross_node_resume=allow_cross_node_resume,
                lock_wait_seconds=lock_wait_seconds,
                drain_state=drain_state,
            )
            try:
                dir_fd = os.open(args.receipt.parent, os.O_RDONLY | os.O_DIRECTORY)
                try:
                    os.fsync(dir_fd)
                finally:
                    os.close(dir_fd)

                if receipt.pending:
                    interrupted = [
                        {
                            "event": "complete",
                            **receipt.identity(cases[cid]),
                            **worker._unusable("interrupted"),
                        }
                        for cid in receipt.pending
                    ]
                    receipt.append_and_flush(interrupted)

                priority_count = int(getattr(args, "priority_count", 0))
                if priority_count < 0:
                    raise WorkerError("require --priority-count >= 0")
                all_cases_list = list(cases.values())
                priority_ids: set[str] | None = (
                    {c.id for c in all_cases_list[:priority_count]} if priority_count > 0 else None
                )
                remaining_cases = [
                    case
                    for case in all_cases_list
                    if case.id not in receipt.finished and case.id not in receipt.pending
                ]
                wall_ns = args.wall_seconds * NS
                if receipt.cross_node_resumed:
                    remaining_wall_ns = max(0, (receipt.started_ns + wall_ns) - time.time_ns())
                    deadline = Deadline(
                        receipt.started_ns + wall_ns, worker._boottime_ns() + remaining_wall_ns
                    )
                else:
                    deadline = Deadline(
                        receipt.started_ns + wall_ns, receipt.started_boot_ns + wall_ns
                    )
                tracker = ThroughputTracker(
                    len(remaining_cases),
                    active_params=active_params,
                    active_params_source=active_params_source,
                )

                extra: dict[str, Any] = {
                    "tokenizer_mode": "skipped_empty",
                    "endpoint_dispatched": {},
                    "http_retries": 0,
                    "fsync_count": receipt.fsync_count,
                }
                if remaining_cases and deadline.remaining() > 0 and not drain_state.is_draining():
                    extra = _dispatch_backend(
                        args,
                        backend=backend,
                        endpoints=endpoints,
                        model=model,
                        concurrency=concurrency,
                        fsync_batch_size=fsync_batch_size,
                        chunk_size=chunk_size,
                        priority_count=priority_count,
                        priority_ids=priority_ids,
                        structured_json=structured_json,
                        thinking_budget=thinking_budget,
                        thinking_budget_mode=thinking_budget_mode,
                        skip_thinking_budget_probe=skip_thinking_budget_probe,
                        remaining_cases=remaining_cases,
                        receipt=receipt,
                        tracker=tracker,
                        deadline=deadline,
                        drain_state=drain_state,
                        snapshot_config=snapshot_config,
                        tokenizer_obj=tokenizer_obj,
                    )
                receipt.flush()
                if receipt.stopped.is_set():
                    raise WorkerError(
                        "replica reported usage above its durable reservation; run stopped"
                    )
            finally:
                with suppress(OSError):
                    receipt.seal()

    remaining_unfinished_cases = max(0, len(remaining_cases) - tracker.completed)
    drained_early = bool(drain_state.is_draining() and remaining_unfinished_cases > 0)

    summary = {
        "runner": RUNNER_VERSION,
        "backend": backend,
        "run_id": receipt.run_id,
        "served_model": model,
        "endpoints": endpoints,
        "concurrency": concurrency,
        "structured_json": structured_json,
        "thinking_budget": thinking_budget,
        "thinking_budget_mode": thinking_budget_mode,
        "resumed_finished_cases": len(receipt.finished),
        "cross_node_resumed": receipt.cross_node_resumed,
        "remaining_unfinished_cases": remaining_unfinished_cases,
        "drained_early": drained_early,
        **tracker.snapshot(active_concurrency=0),
        **extra,
        "fsync_count": receipt.fsync_count,
    }
    telemetry_out = getattr(args, "telemetry_out", None)
    if telemetry_out is not None:
        Path(telemetry_out).parent.mkdir(parents=True, exist_ok=True)
        Path(telemetry_out).write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    return summary


def _parse_positive_active_params(raw: str | float) -> int:
    """Parse `--active-params` as a positive integer."""
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"active_params must be a finite positive number (got {raw!r})") from exc
    if not math.isfinite(val) or val <= 0:
        raise ValueError(f"active_params must be a finite positive number (got {raw!r})")
    rounded = round(val)
    if rounded <= 0:
        raise ValueError(f"active_params must round to >= 1 (got {raw!r})")
    return int(rounded)


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser for `qwen_fast_runner`."""
    parser = argparse.ArgumentParser(
        description="High-throughput 4xH200/H100 Qwen4-35B-A3B scoring runner with "
        "qwen-selection-v1 audit parity."
    )
    parser.add_argument("--queue", type=Path, required=True, help="Input scoring queue JSONL")
    parser.add_argument(
        "--queue-sha256",
        type=lambda v: worker._hash_arg(v, 64),
        required=True,
        help="Expected 64-hex SHA-256 digest of --queue",
    )
    parser.add_argument(
        "--receipt",
        type=Path,
        required=True,
        help="Output/resume qwen-selection-v1 reply log JSONL",
    )
    parser.add_argument(
        "--schema", choices=(SCHEMA,), default=SCHEMA, help="Reply log schema version"
    )
    parser.add_argument(
        "--checkpoint", required=True, help="Pinned model identifier (namespace/model)"
    )
    parser.add_argument(
        "--revision",
        type=lambda v: worker._hash_arg(v, 40),
        required=True,
        help="Exact 40-hex snapshot revision",
    )
    parser.add_argument(
        "--endpoint",
        action="append",
        help="Loopback endpoint (single DP=4 server or repeat for multi-replica dynamic routing)",
    )
    parser.add_argument(
        "--endpoints",
        help="Comma-separated loopback endpoints for dynamic least-in-flight routing",
    )
    parser.add_argument(
        "--backend",
        choices=("http", "offline-vllm"),
        default="http",
        help="Execution backend: persistent keep-alive HTTP (default) or offline 4x vllm.LLM",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=DEFAULT_CONCURRENCY,
        help=f"Total in-flight requests across all endpoints (1..{MAX_TOTAL_CONCURRENCY}, "
        f"default: {DEFAULT_CONCURRENCY})",
    )
    parser.add_argument(
        "--max-prompt-tokens",
        type=worker._positive,
        required=True,
        help="Cumulative prompt token cap",
    )
    parser.add_argument(
        "--max-completion-tokens",
        type=worker._positive,
        required=True,
        help="Cumulative completion token cap",
    )
    parser.add_argument(
        "--wall-seconds",
        type=worker._positive,
        required=True,
        help="Wall-clock deadline in seconds",
    )
    parser.add_argument(
        "--request-timeout-seconds",
        type=worker._positive,
        required=True,
        help="Per-request HTTP deadline in seconds",
    )
    parser.add_argument(
        "--fsync-batch-size",
        type=worker._positive,
        default=DEFAULT_FSYNC_BATCH_SIZE,
        help=f"Group-commit os.fsync() batch size for submit waves & completions (default: "
        f"{DEFAULT_FSYNC_BATCH_SIZE})",
    )
    parser.add_argument(
        "--fsync-interval-seconds",
        type=float,
        default=DEFAULT_FSYNC_INTERVAL_SECONDS,
        help=f"Max seconds between completion group-commit fsyncs (default: "
        f"{DEFAULT_FSYNC_INTERVAL_SECONDS})",
    )
    parser.add_argument(
        "--allow-cross-node-resume",
        action="store_true",
        help="Allow resuming an existing reply log on a different host/boot (re-anchors wall "
        "deadline via UTC)",
    )
    parser.add_argument(
        "--lock-wait-seconds",
        type=float,
        default=DEFAULT_LOCK_WAIT_SECONDS,
        help="Seconds to retry flock(LOCK_EX|LOCK_NB) with 1s polling (e.g. 95.0 on RCP NFSv4)",
    )
    parser.add_argument(
        "--graceful-drain-seconds",
        type=float,
        default=DEFAULT_GRACEFUL_DRAIN_SECONDS,
        help=f"Max seconds to drain in-flight requests and fsync on SIGTERM/SIGINT (default: "
        f"{DEFAULT_GRACEFUL_DRAIN_SECONDS})",
    )
    parser.add_argument(
        "--require-complete",
        action="store_true",
        help="Return exit code 2 if remaining_unfinished_cases > 0 (when not drained early via "
        "SIGTERM/SIGINT)",
    )
    parser.add_argument(
        "--chunk-size",
        type=worker._positive,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Length-sorting chunk size per rubric lane (default: {DEFAULT_CHUNK_SIZE})",
    )
    parser.add_argument(
        "--sort-order",
        choices=("desc", "asc", "none"),
        default="desc",
        help="Prompt-length sorting within each rubric chunk (default: desc / LPT)",
    )
    parser.add_argument(
        "--priority-count",
        type=int,
        default=0,
        help="Keep first N remaining cases strictly in queue order before length-sorted "
        "production chunks",
    )
    parser.add_argument(
        "--no-preserve-check-prefix",
        action="store_true",
        help="Disable automatic check/control ID prefix preservation when --priority-count is 0",
    )
    parser.add_argument(
        "--local-tokenizer",
        action="store_true",
        help="Use pinned local HF AutoTokenizer verified against /v1/models root (eliminates "
        "/tokenize RPCs)",
    )
    parser.add_argument(
        "--tokenizer-path",
        type=Path,
        help="Optional explicit local snapshot dir for --local-tokenizer",
    )
    parser.add_argument(
        "--require-local-tokenizer",
        action="store_true",
        help="Fail instead of falling back to concurrent /tokenize if local tokenizer cannot be "
        "loaded",
    )
    parser.add_argument(
        "--max-model-len", type=worker._positive, help="Optional max_model_len override"
    )
    parser.add_argument(
        "--structured-json",
        action="store_true",
        help="Send strict vLLM JSON schema response_format (strictly forbidden on "
        "enable_thinking=True cases)",
    )
    parser.add_argument(
        "--thinking-budget",
        type=int,
        default=None,
        help="Per-request reasoning token budget (>= 16) for uniform enable_thinking=True queues "
        "(default: uncapped)",
    )
    parser.add_argument(
        "--thinking-budget-mode",
        choices=THINKING_BUDGET_MODES,
        default="native",
        help="Thinking budget transport: native vLLM thinking_token_budget (default), vllm-xargs, "
        "or sglang-custom",
    )
    parser.add_argument(
        "--skip-thinking-budget-probe",
        action="store_true",
        help="Skip the 1-request live pre-flight thinking-budget probe before dispatching the "
        "queue",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=DEFAULT_MAX_RETRIES,
        help=f"Max retries on transient HTTP 429/502/503/504/reset errors (default: "
        f"{DEFAULT_MAX_RETRIES})",
    )
    parser.add_argument(
        "--progress-interval-seconds",
        type=float,
        default=10.0,
        help="Telemetry progress log interval in seconds (default: 10.0)",
    )
    parser.add_argument(
        "--telemetry-out", type=Path, help="Optional path to write JSON telemetry summary"
    )
    parser.add_argument(
        "--snapshot-config",
        type=Path,
        help="Optional snapshot config.json for exact C_data active_params",
    )
    parser.add_argument(
        "--active-params",
        type=_parse_positive_active_params,
        help="Optional explicit active_params override (int or float, e.g. 3.8e9) for telemetry",
    )

    # Offline vllm.LLM backend options
    parser.add_argument(
        "--snapshot-dir",
        type=Path,
        help="Pinned local snapshot directory for --backend offline-vllm",
    )
    parser.add_argument(
        "--num-workers", type=worker._positive, default=4, help="GPU worker count for offline-vllm"
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.92,
        help="GPU memory fraction for offline-vllm (default: 0.92)",
    )
    parser.add_argument(
        "--kv-cache-dtype",
        choices=("auto", "nvfp4", "fp8"),
        default="auto",
        help="KV cache dtype for offline-vllm (default: auto)",
    )
    parser.add_argument(
        "--mtp-tokens",
        type=int,
        default=3,
        help="MTP speculative token depth for offline-vllm; 0 disables (default: 3)",
    )
    parser.add_argument(
        "--trust-remote-code",
        action="store_true",
        help="Pass trust_remote_code=True to local HF AutoTokenizer and offline vLLM",
    )
    parser.add_argument(
        "--thinking-kwarg-mode",
        choices=THINKING_KWARG_MODES,
        default="auto",
        help="Chat-template thinking kwarg mode: auto|enable_thinking|reasoning_effort (default: "
        "auto)",
    )
    parser.add_argument(
        "--reasoning-effort-true",
        type=str,
        default=DEFAULT_REASONING_EFFORT_TRUE,
        help="reasoning_effort value when enable_thinking=True in reasoning_effort mode (default: "
        "low)",
    )
    parser.add_argument(
        "--reasoning-effort-false",
        type=str,
        default=DEFAULT_REASONING_EFFORT_FALSE,
        help="reasoning_effort value when enable_thinking=False in reasoning_effort mode "
        "(default: off)",
    )
    parser.add_argument(
        "--reasoning-parser",
        type=str,
        default=DEFAULT_REASONING_PARSER,
        help="Reasoning parser name for offline-vllm (default: qwen4)",
    )
    parser.add_argument(
        "--allow-model-dir-root",
        action="store_true",
        help="Allow local model directory roots without /snapshots/<40-hex> when config.json "
        "exists",
    )
    parser.add_argument(
        "--engram-mode",
        choices=("auto", "gpu", "cpu", "off"),
        default="auto",
        help="Engram placement for --backend offline-vllm (default: auto)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse CLI arguments, execute the scoring run, and map drain/completion status to exit
    codes."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", args.checkpoint):
        parser.error("--checkpoint must be an explicit namespace/model identifier")
    try:
        summary = run(args)
    except (WorkerError, ValueError, ImportError, OSError) as exc:
        print(f"qwen fast runner: {exc}", file=sys.stderr)
        return 1
    if summary.get("drained_early"):
        return 143
    if (
        getattr(args, "require_complete", False)
        and summary.get("remaining_unfinished_cases", 0) > 0
    ):
        return 2
    return 0


if __name__ == "__main__":
    rc = main()
    if rc == 143 or _HAS_DETACHED_STRAGGLERS:
        # Reply log is already flushed, fsynced, sealed, and closed; telemetry is written.
        # Bypass atexit's concurrent.futures.thread._python_exit() join on detached straggler
        # threads so SIGTERM exits immediately within --graceful-drain-seconds.
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(rc)
    sys.exit(rc)
