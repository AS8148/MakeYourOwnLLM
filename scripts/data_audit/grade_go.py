"""Direct OpenCode Go grading with a durable, fail-closed submission ledger.

Calling run authorizes new requests. First confirm Extra Usage is OFF in the
Go workspace; Go's read-only usage API does not expose that setting. The
client cannot prevent server-side balance fallback before the first affected
response, so it stops new submissions on non-Go or missing accounting. Use a
small pilot to verify support for the requested reasoning and output limits.
"""

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from contextlib import closing
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from hashlib import sha256
import json
from os import fstat
from pathlib import Path
from queue import Empty, SimpleQueue
import sqlite3
import sys
from threading import Event

import requests

from . import grade_prompt


_BASE = "https://opencode.ai/inference/go"
_CHAT = _BASE + "/openai/v1/chat/completions"
_USAGE = _BASE + "/v1/usage"
_MODEL = "deepseek-v4.1-flash"
_MODEL_IDS = frozenset({_MODEL, "deepseek-v4.1-flash-1017", "deepseek/deepseek-v4.1-flash-1017"})
_USER_AGENT = "cs433-dataset-grader/1.0"
_TIMEOUT = (10, 120)
_GO_SOURCES = frozenset({"go", "go-plus"})
_BILLING_SOURCES = _GO_SOURCES | {"free", "balance", "byok"}
_METERS = ("rolling", "weekly", "monthly")

# Peak US-dollar-equivalent price: $0.30/M input, $1.20/M output. Using integer
# nanodollars avoids exceeding an authorization because of floating-point sums.
_NANO_PER_DOLLAR = 1_000_000_000
_INPUT_RATE = 300
_OUTPUT_RATE = 1_200

# Prompt/completion are reported by the Chat Completions API. The billed input
# excludes cache reads and writes. Output includes reasoning; do not add the
# reasoning count again. Absent details remain NULL, not measured zeros.
_TOKEN_FIELDS = (
    "prompt_tokens", "completion_tokens", "reasoning_tokens", "cache_read_tokens",
    "cache_write_5m_tokens", "cache_write_1h_tokens", "billed_input_tokens", "billed_output_tokens",
)
_MONEY_FIELDS = ("allowance", "cost", "list_cost")
# allowance is the provider's reported plan-usage debit; cost is balance spend;
# list_cost is priced usage, not an additional charge.
_USAGE_FIELDS = (*_TOKEN_FIELDS, *_MONEY_FIELDS, "billing_source")
_STATUSES = ("graded", "invalid", "error", "pending")
_LOCAL_STOPS = frozenset({"limit", "allowance", "plan_exhausted"})
_SCHEMA = f"""
CREATE TABLE IF NOT EXISTS run_metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS grades (
    id TEXT PRIMARY KEY,
    source TEXT NOT NULL,
    partition TEXT NOT NULL,
    stratum TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN {repr(_STATUSES)}),
    verdict_json TEXT,
    error TEXT,
    input_tokens INTEGER NOT NULL,
    reserved_input_tokens INTEGER NOT NULL,
    reserved_cost_nanodollars INTEGER NOT NULL,
    {', '.join(f'{field} INTEGER' for field in _TOKEN_FIELDS)},
    {', '.join(f'{field} REAL' for field in _MONEY_FIELDS)},
    billing_source TEXT
);
"""
_FINISH_SQL = (
    "UPDATE grades SET status = ?, verdict_json = ?, error = ?, "
    + ", ".join(f"{field} = ?" for field in _USAGE_FIELDS)
    + " WHERE id = ?"
)
_AGGREGATE_SQL = (
    "COUNT(*) AS rows, "
    + ", ".join(f"COUNT(CASE WHEN status = '{status}' THEN 1 END) AS {status}" for status in _STATUSES)
    + ", COUNT(CASE WHEN billing_source = 'balance' THEN 1 END) AS balance_billed, "
    + ", ".join(f"SUM({field}) AS {field}" for field in ("input_tokens", *_TOKEN_FIELDS, *_MONEY_FIELDS))
)


class _Transport:
    """Borrow one keep-alive HTTP session per simultaneous request."""

    def __init__(self, key: str):
        self._headers = {"Authorization": f"Bearer {key}", "User-Agent": _USER_AGENT, "Accept": "application/json"}
        self._idle = SimpleQueue()

    def request(self, method: str, url: str, **kwargs) -> tuple[int | None, dict]:
        try:
            session = self._idle.get_nowait()
        except Empty:
            session = requests.Session()
            # Do not discover ambient credentials, proxies, or netrc auth.
            session.trust_env = False
            session.headers.update(self._headers)
        try:
            with session.request(method, url, timeout=_TIMEOUT, allow_redirects=False, **kwargs) as response:
                try:
                    body = response.json()
                except (ValueError, RecursionError):
                    body = None
                return response.status_code, _obj(body)
        except requests.RequestException:
            # Exception text may contain authentication material; do not retain it.
            return None, {}
        finally:
            self._idle.put(session)

    def close(self) -> None:
        while not self._idle.empty():
            self._idle.get_nowait().close()


@dataclass
class _Outcome:
    status: str
    usage: dict
    verdict: dict | None = None
    error: str | None = None
    stop: str | None = None


def _obj(value) -> dict:
    return value if isinstance(value, dict) else {}


def _count(value) -> int | None:
    # The gateway model's context and output are far smaller than this bound.
    return value if type(value) is int and 0 <= value < 2**31 else None


def _money(value) -> float | None:
    if type(value) in (int, float) and 0 <= value <= sys.float_info.max:
        return float(value)
    return None


def _usage(body: dict) -> dict:
    usage = _obj(body.get("usage"))
    opencode = _obj(usage.get("opencode"))
    tokens = _obj(opencode.get("tokens"))
    reasoning = _count(tokens.get("reasoning"))
    if reasoning is None:
        reasoning = _count(_obj(usage.get("completion_tokens_details")).get("reasoning_tokens"))
    cache_read = _count(tokens.get("cache_read"))
    if cache_read is None:
        cache_read = _count(_obj(usage.get("prompt_tokens_details")).get("cached_tokens"))
    source = opencode.get("billing_source")
    return {
        "prompt_tokens": _count(usage.get("prompt_tokens")),
        "completion_tokens": _count(usage.get("completion_tokens")),
        "reasoning_tokens": reasoning,
        "cache_read_tokens": cache_read,
        "cache_write_5m_tokens": _count(tokens.get("cache_write_5m")),
        "cache_write_1h_tokens": _count(tokens.get("cache_write_1h")),
        "billed_input_tokens": _count(tokens.get("input")),
        "billed_output_tokens": _count(tokens.get("output")),
        "allowance": _money(opencode.get("allowance")),
        "billing_source": (source if source in _BILLING_SOURCES else "unknown") if isinstance(source, str) else None,
        "cost": _money(usage.get("cost")),
        "list_cost": _money(opencode.get("list_cost")),
    }


def _http_error(status: int | None) -> str | None:
    if status is None:
        return "transport_error"
    if 300 <= status < 400:
        return "redirect_refused"
    if status == 429:
        return "rate_limited"
    if status != 200:
        return f"http_{status}"
    return None


def _go_usage(transport: _Transport) -> tuple[dict | None, str | None]:
    status, body = transport.request("GET", _USAGE)
    failure = _http_error(status)
    if failure is not None:
        return None, failure
    usage = _obj(body.get("usage"))
    meters = {}
    for name in _METERS:
        meter = _obj(usage.get(name))
        state, percent = meter.get("status"), _count(meter.get("percent"))
        if state not in ("ok", "rate-limited") or percent is None or percent > 100:
            return None, "usage_unavailable"
        meters[name] = {"status": state, "percent": percent}
    if any(meter["status"] == "rate-limited" or meter["percent"] == 100 for meter in meters.values()):
        return meters, "rate_limited"
    return meters, None


def _accounting_error(usage: dict, reserved_input: int, max_output: int, reserved_cost: int) -> str | None:
    if usage["billing_source"] == "balance" or (usage["cost"] is not None and usage["cost"] > 0):
        return "balance_billing"
    if any(usage[field] is None for field in (
        "prompt_tokens", "completion_tokens", "allowance", "billing_source", "cost",
    )):
        return "missing_accounting"
    if usage["billing_source"] not in _GO_SOURCES:
        return "unexpected_billing_source"
    billed_input = usage["billed_input_tokens"]
    if billed_input is not None:
        billed_input += sum(usage[field] or 0 for field in (
            "cache_read_tokens", "cache_write_5m_tokens", "cache_write_1h_tokens",
        ))
    observed_input = max(usage["prompt_tokens"], billed_input or 0)
    observed_output = max(usage["completion_tokens"], usage["billed_output_tokens"] or 0, usage["reasoning_tokens"] or 0)
    for field in ("allowance", "list_cost"):
        if usage[field] is not None and Decimal(str(usage[field])).scaleb(9) > reserved_cost:
            return "reservation_exceeded"
    if observed_input > reserved_input or observed_output > max_output:
        return "reservation_exceeded"
    return None


def _score(
    transport: _Transport, row: dict, messages: list, effort: str, max_output: int,
    reserved_input: int, reserved_cost: int, halt: Event,
) -> _Outcome:
    session_id = sha256(f"cs433-dataset-grader:{row['id']}".encode()).hexdigest()
    status, body = transport.request(
        "POST", _CHAT,
        headers={"x-opencode-session": session_id},
        json={
            "model": _MODEL,
            "messages": messages,
            "stream": False,
            "response_format": {"type": "json_object"},
            "reasoning_effort": effort,
            "max_tokens": max_output,
        },
    )
    usage = _usage(body)
    failure = _http_error(status) or _accounting_error(usage, reserved_input, max_output, reserved_cost)
    if failure is None and "error" in body:
        failure = "provider_error"
    if failure is None and str(body.get("model", "")).lower() not in _MODEL_IDS:
        failure = "unexpected_model"
    if failure is not None:
        halt.set()
        return _Outcome("error", usage, error=failure, stop=failure)

    choices = body.get("choices")
    choice = _obj(choices[0]) if isinstance(choices, list) and len(choices) == 1 else {}
    message = _obj(choice.get("message"))
    content = message.get("content")
    if choice.get("finish_reason") != "stop" or message.get("tool_calls") or not isinstance(content, str):
        return _Outcome("invalid", usage, error="incomplete_verdict")
    try:
        verdict = grade_prompt.validate_verdict(content, row)
    except ValueError:
        return _Outcome("invalid", usage, error="invalid_verdict")
    return _Outcome("graded", usage, verdict=verdict)


def _initialize(db: sqlite3.Connection, settings: dict) -> None:
    db.executescript(_SCHEMA)
    with db:
        db.executemany(
            "INSERT OR IGNORE INTO run_metadata (key, value) VALUES (?, ?)", settings.items(),
        )
        if dict(db.execute("SELECT key, value FROM run_metadata")) != settings:
            raise ValueError("results belong to a different plan or incompatible grading settings")


def _new_rows(handle, db: sqlite3.Connection):
    for line_number, line in enumerate(handle, 1):
        try:
            row = json.loads(line)
        except (ValueError, RecursionError):
            raise ValueError(f"invalid plan JSON at line {line_number}") from None
        if (
            not isinstance(row, dict)
            or any(not isinstance(row.get(field), str) or not row[field] for field in ("id", "source", "partition"))
            or "stratum" not in row
            or _count(row.get("input_tokens")) is None
        ):
            raise ValueError(f"invalid plan row at line {line_number}")
        if db.execute("SELECT 1 FROM grades WHERE id = ?", (row["id"],)).fetchone() is None:
            yield row


def _claim(db: sqlite3.Connection, row: dict, reserved_input: int, reserved_cost: int) -> bool:
    # A committed pending marker is written before possible transmission. A
    # process death may leave it behind; resume never repeats an ambiguous bill.
    with db:
        return db.execute(
            """INSERT INTO grades (id, source, partition, stratum, status, input_tokens,
                                   reserved_input_tokens, reserved_cost_nanodollars)
               VALUES (?, ?, ?, ?, 'pending', ?, ?, ?) ON CONFLICT(id) DO NOTHING""",
            (
                row["id"], row["source"], row["partition"], json.dumps(row["stratum"], ensure_ascii=False),
                row["input_tokens"], reserved_input, reserved_cost,
            ),
        ).rowcount == 1


def _save(db: sqlite3.Connection, row_id: str, outcome: _Outcome) -> None:
    with db:
        db.execute(
            _FINISH_SQL,
            (
                outcome.status, json.dumps(outcome.verdict, ensure_ascii=False) if outcome.verdict is not None else None,
                outcome.error, *(outcome.usage[field] for field in _USAGE_FIELDS), row_id,
            ),
        )


def _summarize(db: sqlite3.Connection) -> dict:
    total = dict(db.execute(f"SELECT {_AGGREGATE_SQL} FROM grades").fetchone())
    by_source = {}
    for record in db.execute(f"SELECT source, {_AGGREGATE_SQL} FROM grades GROUP BY source ORDER BY source"):
        counts = dict(record)
        source = counts.pop("source")
        by_source[source] = counts
    for counts in (total, *by_source.values()):
        counts["ungraded"] = counts["rows"] - counts["graded"]
    return {**total, "by_source": by_source}


def _plan_state(handle) -> tuple[int, int, int]:
    stat = fstat(handle.fileno())
    return stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _submit(db, handle, *, plan_state, key, concurrency, limit, effort, max_output_tokens, budget) -> dict:
    rows = _new_rows(handle, db)
    usage_before = None
    submitted = reserved = 0
    stop = None
    halt = Event()
    flight = {}
    with closing(_Transport(key)) as transport, ThreadPoolExecutor(max_workers=concurrency) as executor:
        try:
            while True:
                while stop is None and not halt.is_set() and len(flight) < concurrency:
                    if limit is not None and submitted >= limit:
                        stop = "limit"
                        break
                    row = next(rows, None)
                    if row is None:
                        stop = "plan_exhausted"
                        break
                    # Count the whole planned prompt, plus 20% tokenizer slack
                    # and 128 tokens for chat framing. Reserve uncached input and
                    # the entire output cap; do not credit unused reservations.
                    tokens = row["input_tokens"]
                    reserved_input = tokens + (tokens + 4) // 5 + 128
                    cost = reserved_input * _INPUT_RATE + max_output_tokens * _OUTPUT_RATE
                    if reserved + cost > budget:
                        stop = "allowance"
                        break
                    if usage_before is None:
                        usage_before, stop = _go_usage(transport)
                        if stop is not None:
                            break
                    messages = grade_prompt.messages(row)
                    if halt.is_set():
                        break
                    if _plan_state(handle) != plan_state:
                        raise ValueError("plan changed during grading")
                    if not _claim(db, row, reserved_input, cost):
                        continue
                    submitted += 1
                    reserved += cost
                    future = executor.submit(
                        _score, transport, row, messages, effort, max_output_tokens,
                        reserved_input, cost, halt,
                    )
                    flight[future] = row["id"]
                if not flight:
                    break
                for future in wait(flight, return_when=FIRST_COMPLETED).done:
                    outcome = future.result()
                    _save(db, flight[future], outcome)
                    del flight[future]
                    if outcome.stop is not None and (stop is None or stop in _LOCAL_STOPS):
                        stop = outcome.stop
        finally:
            # On interruption no more work is submitted. Save each already
            # submitted request as it settles; hard termination leaves pending.
            for future in as_completed(flight):
                _save(db, flight[future], future.result())
    return {
        **_summarize(db),
        "submitted": submitted,
        "reserved_usd": reserved / _NANO_PER_DOLLAR,
        "stop_reason": stop,
        "usage_before": usage_before,
    }


def run(
    plan: Path, results: Path, *, key: str, concurrency: int, limit: int | None,
    effort: str, max_output_tokens: int, allowance: float,
) -> dict:
    """Grade new rows in immutable JSONL plan order, persisting to SQLite.

    The caller must have confirmed Go Extra Usage is off. Each invocation caps
    the sum of input/output reservations for its new submissions; it cannot
    independently bound the gateway's tokenizer, limit handling, or pricing.
    Stop if a response exceeds its reservation; already in-flight work may
    finish. The requested effort is not evidence that the provider honored it.

    Reports combine stored outcomes (including malformed and pending) by
    source, while `submitted` and `reserved_usd` describe this invocation only.
    Provider accounting is summed only where observed; NULL sums mean no
    observations. To rerun explicitly authorized ungraded work, use a separate
    plan/results database rather than deleting the original attempts.
    """
    if not isinstance(key, str) or not key.strip():
        raise ValueError("a caller-supplied Go API key is required")
    if type(concurrency) is not int or concurrency < 1:
        raise ValueError("concurrency must be a positive integer")
    if limit is not None and _count(limit) is None:
        raise ValueError("limit must be a non-negative integer or None")
    if effort not in ("none", "low", "high"):
        raise ValueError("effort must be none, low, or high")
    if not _count(max_output_tokens):
        raise ValueError("max_output_tokens must be a positive integer")
    try:
        budget = Decimal(str(allowance))
    except InvalidOperation:
        raise ValueError("allowance must be finite and non-negative") from None
    if not budget.is_finite() or budget < 0:
        raise ValueError("allowance must be finite and non-negative")
    if plan.resolve() == results.resolve() or (results.exists() and plan.samefile(results)):
        raise ValueError("plan and results must be distinct files")

    with plan.open("rb") as handle:
        plan_state = _plan_state(handle)
        digest = sha256()
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
        if _plan_state(handle) != plan_state:
            raise ValueError("plan changed while computing its fingerprint")
        handle.seek(0)
        settings = {
            "plan_sha256": digest.hexdigest(),
            "rubric_sha256": sha256(Path(grade_prompt.__file__).read_bytes()).hexdigest(),
            "endpoint": _CHAT,
            "model": _MODEL,
            "effort": effort,
            "max_output_tokens": str(max_output_tokens),
            "protocol_version": "1",
        }
        with closing(sqlite3.connect(results)) as db:
            db.row_factory = sqlite3.Row
            _initialize(db, settings)
            report = _submit(
                db, handle, plan_state=plan_state, key=key, concurrency=concurrency, limit=limit, effort=effort,
                max_output_tokens=max_output_tokens, budget=budget.scaleb(9),
            )
    return {**report, "allowance_usd": float(budget), "settings": settings}
