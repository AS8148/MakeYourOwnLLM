"""Ask a locally served Qwen model about every case of a queue and log each reply (simple worker).

Scoring step of the Qwen data selection, in its plain form. The worker reads a queue JSONL
written by `qwen_prepack_cli emit-check` or `emit-queues` (one case per line: id, type, mode,
prompt, token caps), sends each case as one chat request to four local vLLM replicas, and appends
every event to a reply log (`--receipt`, JSONL, format `qwen-selection-v1`). `qwen_fast_runner`,
which scored the production queues, writes the same format and reuses the reply checks of this
module; the `load_*_replies_from_receipt` functions of the check modules read the log.

The log is append-only and fsynced: a `submit` line is written before each request and a
`complete` line after it, so a run resumes with the same files and flags. A request that was
submitted but never completed is logged as unusable and never sent again. Token caps and the
wall deadline cover the whole run, restarts included; the deadline also uses the suspend-aware
kernel clock, so resuming after a reboot is refused rather than granted a fresh time window.
Cases keep their round-robin replica and are admitted in queue order (put the controls first).

Case types: `tinygsm` (answer a TinyGSM question without seeing its code), `python_synth` (review
a SmolTalk or Magicoder program), `finemath_audit` (review a FineMath document) and `finemath`
(compare two originals). A `finemath` prompt delimits the originals with the standalone lines
`<<<A>>>`, `<<<END A>>>`, `<<<B>>>`, `<<<END B>>>`, in that order; an original containing a marker
is unsupported, and quotes are logged as character offsets into the original.

Serve the same snapshot on each GPU (`runs/qwen_h100_serve.sh`), with a model path ending in
`/snapshots/<revision>` and the served name `<checkpoint>@<revision>`; the worker checks
`/v1/models` before scoring. Usage:

    python -m scripts.data_audit.qwen_selection_worker --queue queue.jsonl --queue-sha256 HEX \\
        --receipt replies.jsonl --schema qwen-selection-v1 \\
        --checkpoint Qwen/Qwen4-35B-A3B-FP8 --revision REVISION \\
        --endpoint http://127.0.0.1:8001 --endpoint http://127.0.0.1:8002 \\
        --endpoint http://127.0.0.1:8003 --endpoint http://127.0.0.1:8004 \\
        --max-prompt-tokens 4096 --max-completion-tokens 1024 \\
        --wall-seconds 86400 --request-timeout-seconds 600
"""

import argparse
import json
import math
import os
import re
import socket
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from fcntl import LOCK_EX, LOCK_NB, flock
from fractions import Fraction
from hashlib import sha256
from http.client import HTTPConnection, HTTPException
from pathlib import Path, PurePosixPath
from queue import Empty, SimpleQueue
from threading import Event, Lock, Timer
from urllib.parse import urlsplit

SCHEMA = "qwen-selection-v1"
FINEMATH_AUDIT_MODE = "finemath-prepack-semantic-audit-v1"
PYTHON_SYNTH_AUDIT_MODE = "python-synth-prepack-audit-v1"
MAX_WALL_SECONDS = 24 * 60 * 60
MAX_CONCURRENCY_PER_REPLICA = 16
MAX_RESPONSE_BYTES = 16 << 20
NS = 1_000_000_000
QUEUE_FIELDS = {"id", "prompt", "type", "mode", "max_prompt_tokens", "max_completion_tokens"}
OPTIONAL_QUEUE_FIELDS = {"enable_thinking"}
MARKERS = re.compile(r"^<<<(?:A|END A|B|END B)>>>(?:\n|$)", re.MULTILINE)
NUMBER = re.compile(
    r"[+-]?\$?(?:"
    r"(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?(?:[eE][+-]?[0-9]{1,2})?"
    r"|\.[0-9]+(?:[eE][+-]?[0-9]{1,2})?"
    r"|[0-9]+/[1-9][0-9]*"
    r")"
)
UNIT = re.compile(
    r"[A-Za-z0-9µμ°$%¢€£¥]"
    r"(?:[A-Za-z0-9µμ°$%¢€£¥.\-'’/^\(\) ]{0,62}[A-Za-z0-9µμ°$%¢€£¥.)%])?"
)


class WorkerError(ValueError):
    """A queue, ledger, or replica did not satisfy the run rules."""


class TransportError(WorkerError):
    """Recoverable local HTTP transport, timeout, or response-framing failure."""


def _json(value):
    """Canonical compact JSON (sorted keys, no NaN) used for hashing and for the log lines."""
    return json.dumps(
        value, ensure_ascii=False, allow_nan=False, separators=(",", ":"), sort_keys=True
    )


def _digest(value):
    return sha256(_json(value).encode("utf-8")).hexdigest()


def _decode(data):
    """Parse JSON bytes, refusing duplicate keys and non-finite numbers."""

    def unique(pairs):
        """Build a dict from JSON pairs, refusing a key that appears twice."""
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("duplicate JSON key")
            result[key] = value
        return result

    def finite(value):
        """Parse a JSON number, refusing NaN and infinities."""
        number = float(value)
        if not math.isfinite(number):
            raise ValueError("nonfinite JSON number")
        return number

    if isinstance(data, bytes):
        data = data.decode("utf-8")
    return json.loads(data, object_pairs_hook=unique, parse_float=finite, parse_constant=finite)


def _integer(value, minimum=0):
    return type(value) is int and value >= minimum


def _label(value):
    """True for a short printable label without surrounding spaces."""
    return (
        isinstance(value, str)
        and 0 < len(value) <= 256
        and value.isprintable()
        and value == value.strip()
    )


def _blocks(prompt):
    """Split a FineMath prompt into its two originals A and B at the reserved markers."""
    markers = list(MARKERS.finditer(prompt))
    names = ["<<<A>>>", "<<<END A>>>", "<<<B>>>", "<<<END B>>>"]
    if [m.group().rstrip("\n") for m in markers] != names or any(
        prompt.count(name) != 1 for name in names
    ):
        raise ValueError("ambiguous FineMath markers")
    a, end_a, b, end_b = markers
    result = {"A": prompt[a.end() : end_a.start() - 1], "B": prompt[b.end() : end_b.start() - 1]}
    if not all(text.strip() for text in result.values()):
        raise ValueError("empty FineMath original")
    return result


@dataclass(frozen=True)
class Case:
    """Validated scoring queue row pinned by its canonical SHA-256 digest."""

    id: str
    prompt: str
    type: str
    mode: str
    max_prompt_tokens: int
    max_completion_tokens: int
    row_sha256: str
    enable_thinking: bool = True


def _parse_worker_number(raw):
    """Parse strict numeric reply (including commas, leading $, scientific notation) to exact
    Fraction."""
    if not isinstance(raw, str):
        raise ValueError  # noqa: TRY004
    cleaned = raw.strip()
    if len(cleaned) > 128 or not NUMBER.fullmatch(cleaned):
        raise ValueError
    norm = cleaned.replace(",", "").replace("$", "")
    try:
        val = Fraction(norm)
    except (ValueError, ZeroDivisionError) as exc:
        raise ValueError from exc
    if not math.isfinite(float(val)):
        raise ValueError
    # Bound canonical Fraction representation so downstream parsers round-trip losslessly.
    if len(str(abs(val.numerator))) > 36 or len(str(val.denominator)) > 36:
        raise ValueError
    return val


def _valid_worker_unit(unit):
    """Validate natural English/SI unit phrases including hyphens, periods, apostrophes, and
    parentheticals."""
    if unit is None:
        return True
    if (
        not isinstance(unit, str)
        or not 0 < len(unit) <= 64
        or unit != unit.strip()
        or not unit.isprintable()
    ):
        return False
    if "  " in unit or not UNIT.fullmatch(unit):
        return False
    if unit.count("(") != unit.count(")") or unit.count("(") > 1:
        return False
    tokens = re.findall(r"[a-z]+", unit.lower())
    return not set(tokens) & {"or", "about", "approximately", "unknown"}


def _load_queue(args):
    """Read and validate the queue JSONL; return its cases, SHA-256 and token caps."""
    digest = sha256()
    cases = {}
    prompt = completion = 0
    with args.queue.open("rb") as stream:
        for number, line in enumerate(stream, 1):
            digest.update(line)
            try:
                row = _decode(line)
                if not isinstance(row, dict) or not (
                    QUEUE_FIELDS <= row.keys() <= (QUEUE_FIELDS | OPTIONAL_QUEUE_FIELDS)
                ):
                    raise ValueError("unexpected queue fields")
                enable_thinking = row.get("enable_thinking", True)
                if type(enable_thinking) is not bool:
                    raise ValueError("enable_thinking must be a boolean")
                if (
                    not _label(row["id"])
                    or not _label(row["mode"])
                    or row["type"] not in ("tinygsm", "finemath", "finemath_audit", "python_synth")
                ):
                    raise ValueError("invalid ID, type, or mode")
                text = row["prompt"]
                if not isinstance(text, str) or not text.strip():
                    raise ValueError("empty or non-string prompt")
                if row["type"] == "finemath_audit":
                    if row["mode"] != FINEMATH_AUDIT_MODE:
                        raise ValueError("invalid FineMath audit mode")
                    text.encode("utf-8")
                elif row["type"] == "python_synth":
                    if row["mode"] != PYTHON_SYNTH_AUDIT_MODE:
                        raise ValueError("invalid Python synthesis audit mode")
                    text.encode("utf-8")
                else:
                    text.encode("utf-8")  # Reject JSON escapes for isolated surrogate code points.
                    if row["type"] == "finemath":
                        _blocks(text)
                if row["id"] in cases:
                    raise ValueError("duplicate case ID")
                if not _integer(row["max_prompt_tokens"], 1) or not _integer(
                    row["max_completion_tokens"], 1
                ):
                    raise ValueError("invalid per-case token cap")
            except (ValueError, RecursionError) as exc:
                raise WorkerError(
                    f"invalid queue row {number}: "
                    f"{exc if type(exc) is ValueError else 'malformed JSON or UTF-8'}"
                ) from None
            prompt += row["max_prompt_tokens"]
            completion += row["max_completion_tokens"]
            cases[row["id"]] = Case(
                id=row["id"],
                prompt=row["prompt"],
                type=row["type"],
                mode=row["mode"],
                max_prompt_tokens=row["max_prompt_tokens"],
                max_completion_tokens=row["max_completion_tokens"],
                row_sha256=sha256(line).hexdigest(),
                enable_thinking=enable_thinking,
            )
    if digest.hexdigest() != args.queue_sha256:
        raise WorkerError("queue SHA-256 does not match the pinned bytes")
    if prompt > args.max_prompt_tokens or completion > args.max_completion_tokens:
        raise WorkerError(
            f"queue reservations exceed the run budget ({prompt} prompt, {completion} completion)"
        )
    return cases


def _endpoint(value):
    """Parse `--endpoint`: a loopback http URL with an explicit port."""
    try:
        url = urlsplit(value)
        if (
            url.scheme != "http"
            or url.path not in ("", "/")
            or url.hostname not in ("127.0.0.1", "::1")
            or not url.port
        ):
            raise ValueError
        host = "[::1]" if url.hostname == "::1" else url.hostname
        normalized = f"http://{host}:{url.port}"
        if value not in (normalized, normalized + "/"):
            raise ValueError
    except ValueError:
        raise argparse.ArgumentTypeError(
            "use http://127.0.0.1:<port> or http://[::1]:<port>"
        ) from None
    return normalized


def _hash_arg(value, length):
    """Parse a lowercase hex digest of the given length."""
    if not re.fullmatch(rf"[0-9a-f]{{{length}}}", value):
        raise argparse.ArgumentTypeError(f"use an exact {length}-character lowercase hex digest")
    return value


def _positive(value):
    """Parse a positive integer."""
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def _boottime_ns():
    # CLOCK_BOOTTIME is 7 in Linux's ABI; not all Python builds export the name.
    return time.clock_gettime_ns(getattr(time, "CLOCK_BOOTTIME", 7))


class ReplyLog:
    """Crash-safe `flock`-locked JSONL ledger with durable submit-before-dispatch accounting."""

    def __init__(self, stream, manifest, cases):
        """Open the reply log, replay its lines and remember what is already done."""
        self.stream = stream
        self.lock = Lock()
        self.run_id = _digest(manifest)
        self.cases = cases
        self.pending = {}
        self.finished = set()
        self.stopped = Event()
        self.last_ns = 0
        header = {"event": "run", "run_id": self.run_id, **manifest}
        boot_id = Path("/proc/sys/kernel/random/boot_id").read_text().strip()
        flock(stream.fileno(), LOCK_EX | LOCK_NB)
        stream.seek(0)
        first = self._read_line()
        if first is None:
            self.started_ns = time.time_ns()
            self.started_boot_ns = _boottime_ns()
            self.append(
                {
                    **header,
                    "started_at_unix_ns": self.started_ns,
                    "started_at_boottime_ns": self.started_boot_ns,
                    "boot_id": boot_id,
                }
            )
        else:
            self.started_ns = first.pop("started_at_unix_ns", None)
            self.last_ns = first.pop("at_unix_ns", None)
            self.started_boot_ns = first.pop("started_at_boottime_ns", None)
            if first.pop("boot_id", None) != boot_id or not _integer(self.started_boot_ns, 1):
                raise WorkerError("receipt cannot resume on another boot")
            if _boottime_ns() < self.started_boot_ns:
                raise WorkerError("kernel clock moved backward since receipt start")
            if (
                first != header
                or not _integer(self.started_ns, 1)
                or self.last_ns != self.started_ns
            ):
                raise WorkerError("receipt manifest does not match this run")
            while (record := self._read_line()) is not None:
                self._replay(record)
        if not _integer(self.last_ns, 1) or time.time_ns() < self.last_ns:
            raise WorkerError("clock moved backward since the receipt was written")
        if self.stopped.is_set():
            raise WorkerError("receipt contains a replica budget violation; cannot resume")

    def _read_line(self):
        """Read one complete line, cutting off a torn last line left by a crash."""
        start = self.stream.tell()
        line = self.stream.readline()
        if not line:
            return None
        if not line.endswith(b"\n"):
            # A torn submit was never fsynced, so could not have authorized a send.
            # A torn complete leaves the durable submit charged at its full cap.
            self.stream.truncate(start)
            self.stream.seek(start)
            os.fsync(self.stream.fileno())
            return None
        try:
            result = _decode(line)
        except (ValueError, RecursionError):
            raise WorkerError("malformed receipt record") from None
        if not isinstance(result, dict):
            raise WorkerError("invalid receipt record")
        return result

    def identity(self, case):
        """Fields that tie a log line to its case and to this run."""
        return {
            "id": case.id,
            "type": case.type,
            "mode": case.mode,
            "row_sha256": case.row_sha256,
            "request_id": _digest([self.run_id, case.id, case.row_sha256]),
            "run_id": self.run_id,
        }

    def _replay(self, record):
        """Apply one logged event to the in-memory state, refusing inconsistent lines."""
        case_id = record.get("id")
        case = self.cases.get(case_id) if isinstance(case_id, str) else None
        now = record.get("at_unix_ns")
        if (
            case is None
            or case_id in self.finished
            or not _integer(now, self.last_ns)
            or any(record.get(key) != value for key, value in self.identity(case).items())
        ):
            raise WorkerError("invalid or duplicate receipt case/request identity")
        self.last_ns = now
        event = record.get("event")
        if event == "submit" and case_id not in self.pending:
            if (
                not _integer(record.get("reserved_prompt_tokens"), 1)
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

    def append(self, record):
        """Write and fsync one event; refuse new submits once the run is stopping."""
        with self.lock:
            if record["event"] == "submit" and self.stopped.is_set():
                return False
            # Serialize and sync each submit before its HTTP request can begin.
            now = record.get("started_at_unix_ns", time.time_ns())
            if now < self.last_ns:
                self.stopped.set()
                raise WorkerError("clock moved backward during scoring")
            record = {**record, "at_unix_ns": now}
            data = (_json(record) + "\n").encode("utf-8")
            try:
                self.stream.write(data)
                self.stream.flush()
                os.fsync(self.stream.fileno())
            except OSError:
                self.stopped.set()
                raise
            self.last_ns = now
            if record.get("reason") == "budget_violation":
                self.stopped.set()
            return True


class Deadline:
    """Dual wall-clock and monotonic boottime deadline guarding scoring runs."""

    def __init__(self, stop_ns, stop_boot_ns):
        self.stop_ns = stop_ns
        self.stop_boot_ns = stop_boot_ns

    def remaining(self):
        """Seconds left before the deadline, by both clocks."""
        return min(self.stop_ns - time.time_ns(), self.stop_boot_ns - _boottime_ns()) / NS


def _http(endpoint, path, deadline, timeout, payload=None):
    """Send one HTTP request with a hard deadline and return the decoded JSON reply."""
    expires = time.monotonic() + min(deadline.remaining(), timeout)
    url = urlsplit(endpoint)
    connection = HTTPConnection(url.hostname, url.port)
    timer = None

    def remaining():
        """Seconds left for this request, raising TimeoutError when none are left."""
        seconds = min(expires - time.monotonic(), deadline.remaining())
        if seconds <= 0:
            raise TimeoutError
        return seconds

    # HTTPConnection has per-operation timeouts only. A watchdog also interrupts
    # drip-fed headers/bodies at the absolute deadline via the connected socket.
    def cancel(sock):
        """Shut down the socket so a blocked read returns at the deadline."""
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    try:
        data = None if payload is None else _json(payload).encode("utf-8")
        connection.timeout = remaining()
        connection.connect()
        connection.auto_open = False
        timer = Timer(remaining(), cancel, (connection.sock,))
        timer.daemon = True
        timer.start()
        connection.request(
            "POST" if data is not None else "GET",
            path,
            body=data,
            headers={"Content-Type": "application/json", "Connection": "close"},
        )
        with connection.getresponse() as response:
            if response.status != 200:
                raise TransportError(f"unexpected HTTP status {response.status}")
            length = response.length
            if length is not None and length > MAX_RESPONSE_BYTES:
                raise TransportError("oversized HTTP response")
            body = response.read(MAX_RESPONSE_BYTES + 1)
        remaining()
        if len(body) > MAX_RESPONSE_BYTES:
            raise TransportError("oversized HTTP response")
        if length is not None and len(body) != length:
            raise TransportError("incomplete HTTP response")
    except (OSError, HTTPException) as exc:
        timed_out = (
            isinstance(exc, TimeoutError)
            or time.monotonic() >= expires
            or deadline.remaining() <= 0
        )
        raise TransportError(
            "request deadline reached" if timed_out else "local HTTP transport failed"
        ) from None
    finally:
        if timer is not None:
            timer.cancel()
        connection.close()
    try:
        result = _decode(body)
    except (ValueError, RecursionError):
        raise TransportError("malformed HTTP JSON") from None
    if not isinstance(result, dict):
        raise TransportError("expected HTTP JSON object")
    return result


def _check_model(endpoint, model, revision, deadline, timeout):
    """Check that the server serves exactly the pinned checkpoint and revision."""
    response = _http(endpoint, "/v1/models", deadline, timeout)
    cards = response.get("data")
    if isinstance(cards, list) and len(cards) == 1 and isinstance(cards[0], dict):
        card = cards[0]
        root = card.get("root")
        if card.get("id") == model and isinstance(root, str):
            path = PurePosixPath(root)
            if path.is_absolute() and path.parts[-2:] == ("snapshots", revision):
                return
    raise WorkerError(f"replica {endpoint} does not advertise the pinned local snapshot")


def _scoring_value(case, content):
    """Validate Qwen's JSON answer for this case type; None means it abstained."""
    if not isinstance(content, str):
        raise ValueError  # noqa: TRY004
    result = _decode(content)
    if not isinstance(result, dict):
        raise ValueError  # noqa: TRY004
    if result == {"status": "abstain"}:
        return None
    if (
        case.type == "tinygsm"
        and result.keys() == {"status", "answer", "unit"}
        and result["status"] == "answer"
    ):
        answer, unit = result["answer"], result["unit"]
        val = _parse_worker_number(answer)
        if not _valid_worker_unit(unit):
            raise ValueError
        return {"answer": str(val), "unit": unit}
    if case.type == "python_synth":
        if (
            result.keys() != {"status", "matches_spec", "logic_correct", "mbpp_relevance"}
            or result["status"] != "scored"
            or result["matches_spec"] not in ("yes", "no")
            or result["logic_correct"] not in ("correct", "buggy")
            or result["mbpp_relevance"] not in ("high", "medium", "low")
        ):
            raise ValueError
        return {
            "matches_spec": result["matches_spec"],
            "logic_correct": result["logic_correct"],
            "mbpp_relevance": result["mbpp_relevance"],
        }
    if case.type == "finemath_audit":
        if (
            result.keys()
            != {"status", "answers_asked_question", "reasoning_valid", "educational_substance"}
            or result["status"] != "scored"
            or result["answers_asked_question"] not in ("yes", "no", "na")
            or result["reasoning_valid"] not in ("valid", "flawed", "unclear")
            or result["educational_substance"] not in ("high", "medium", "low")
        ):
            raise ValueError
        return {
            "answers_asked_question": result["answers_asked_question"],
            "reasoning_valid": result["reasoning_valid"],
            "educational_substance": result["educational_substance"],
        }
    if (
        case.type != "finemath"
        or result.keys() != {"status", "preference", "citations"}
        or result["status"] != "prefer"
        or result["preference"] not in ("A", "B")
    ):
        raise ValueError
    originals = _blocks(case.prompt)
    citations = result["citations"]
    if not isinstance(citations, list) or len(citations) != 2:
        raise ValueError
    references = {}
    for citation in citations:
        if not isinstance(citation, dict) or citation.keys() != {"side", "quote"}:
            raise ValueError
        side, quote = citation["side"], citation["quote"]
        if side not in ("A", "B") or side in references:
            raise ValueError
        if not isinstance(quote, str) or not 8 <= len(quote) <= 240 or not quote.strip():
            raise ValueError
        text = originals[side]
        start = text.find(quote)
        if start == -1 or text.find(quote, start + 1) != -1:
            raise ValueError
        references[side] = {"side": side, "start": start, "end": start + len(quote)}
    return {"preference": result["preference"], "citations": [references["A"], references["B"]]}


def _usage(response):
    """Read the token usage of a reply, or None if it is missing or inconsistent."""
    raw = response.get("usage")
    if not isinstance(raw, dict):
        return None
    prompt, completion, total = (
        raw.get(key) for key in ("prompt_tokens", "completion_tokens", "total_tokens")
    )
    if not _integer(prompt, 1) or not _integer(completion):
        return None
    details = raw.get("completion_tokens_details")
    reasoning = details.get("reasoning_tokens") if isinstance(details, dict) else None
    if not _integer(reasoning) or reasoning > completion:
        reasoning = None
    return {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": total if _integer(total) else None,
        "reasoning_tokens": reasoning,
        "non_reasoning_completion_tokens": None if reasoning is None else completion - reasoning,
    }


def _unusable(reason, usage=None):
    return {"status": "unusable", "reason": reason, "score": None, "usage": usage}


def _result(case, response, request_id, model, tokens):
    """Turn one chat reply into a log record: scored, abstained or unusable with a reason."""
    if response.get("id") != f"chatcmpl-{request_id}" or response.get("model") != model:
        return _unusable("response_identity")
    usage = _usage(response)
    if usage is None:
        return _unusable("invalid_usage")
    prompt, completion = usage["prompt_tokens"], usage["completion_tokens"]
    if prompt > len(tokens) or completion > case.max_completion_tokens:
        return _unusable("budget_violation", usage)
    prompt_ids = response.get("prompt_token_ids")
    if (
        prompt != len(tokens)
        or usage["total_tokens"] != prompt + completion
        or prompt_ids != tokens
        or not all(map(_integer, prompt_ids))
    ):
        return _unusable("usage_mismatch", usage)
    choices = response.get("choices")
    if not isinstance(choices, list) or len(choices) != 1 or not isinstance(choices[0], dict):
        return _unusable("invalid_response", usage)
    choice = choices[0]
    if not _integer(choice.get("index")) or choice["index"] != 0:
        return _unusable("invalid_response", usage)
    finish = choice.get("finish_reason")
    if finish == "length":
        return _unusable("length", usage)
    if completion == case.max_completion_tokens:
        return _unusable("completion_cap", usage)
    if finish != "stop":
        return _unusable("invalid_finish", usage)
    if case.enable_thinking:
        if usage["reasoning_tokens"] is None:
            return _unusable("missing_reasoning_usage", usage)
        reasoning_tokens = usage["reasoning_tokens"]
    else:
        reasoning_tokens = 0 if usage["reasoning_tokens"] is None else usage["reasoning_tokens"]
        if usage["reasoning_tokens"] is None:
            usage = {**usage, "reasoning_tokens": 0, "non_reasoning_completion_tokens": completion}
    generated = choice.get("token_ids")
    if (
        completion <= reasoning_tokens
        or not isinstance(generated, list)
        or len(generated) != completion
        or not all(map(_integer, generated))
    ):
        return _unusable("usage_mismatch", usage)
    message = choice.get("message")
    if (
        not isinstance(message, dict)
        or message.get("role") != "assistant"
        or any(message.get(key) for key in ("refusal", "tool_calls", "function_call", "audio"))
    ):
        return _unusable("invalid_response", usage)
    try:
        score = _scoring_value(case, message.get("content"))
    except (ValueError, RecursionError):
        return _unusable("invalid_reply", usage)
    return {
        "status": "abstained" if score is None else "scored",
        "reason": None,
        "score": score,
        "usage": usage,
    }


def _tokenize(endpoint, case, model, deadline, timeout):
    """Ask the server to tokenize the chat prompt of a case."""
    chat = {
        "model": model,
        "messages": [{"role": "user", "content": case.prompt}],
        "add_generation_prompt": True,
        "continue_final_message": False,
        "add_special_tokens": False,
        "chat_template_kwargs": {"enable_thinking": case.enable_thinking},
    }
    tokenized = _http(endpoint, "/tokenize", deadline, timeout, chat)
    tokens = tokenized.get("tokens")
    count, context = tokenized.get("count"), tokenized.get("max_model_len")
    if (
        not _integer(count, 1)
        or not _integer(context, 1)
        or not isinstance(tokens, list)
        or len(tokens) != count
        or not all(map(_integer, tokens))
    ):
        raise WorkerError(f"replica {endpoint} returned invalid tokenization")
    return chat, tokens, context


def _generate(endpoint, case, chat, tokens, identity, receipt, deadline, timeout):
    """Log the submit, send the chat request and log its completion."""
    try:
        response = _http(
            endpoint,
            "/v1/chat/completions",
            deadline,
            timeout,
            {
                **chat,
                "n": 1,
                "stream": False,
                "seed": 0,
                "temperature": 0,
                "top_p": 1,
                "max_completion_tokens": case.max_completion_tokens,
                "truncate_prompt_tokens": len(tokens),
                "return_token_ids": True,
                "include_reasoning": case.enable_thinking,
                "request_id": identity["request_id"],
            },
        )
    except TransportError:
        reason = "deadline" if deadline.remaining() <= 0 else "transport"
        receipt.append({"event": "complete", **identity, **_unusable(reason)})
        if reason != "deadline":
            raise WorkerError(f"replica {endpoint} failed after submitting {case.id}") from None
        return
    outcome = _result(case, response, identity["request_id"], chat["model"], tokens)
    receipt.append({"event": "complete", **identity, **outcome})
    if outcome["reason"] == "response_identity":
        raise WorkerError(f"replica {endpoint} returned a mismatched request or model ID")


def _schedule(pool, remaining_cases, endpoints, concurrency, model, receipt, deadline, timeout):
    """Run the remaining cases on the replicas, keeping at most `concurrency` per replica."""
    available = [concurrency] * len(endpoints)
    active = {}
    done = SimpleQueue()

    def retire(*, block=False, seconds=None):
        """Collect one finished request and free its replica slot."""
        try:
            future = done.get(block=block, timeout=seconds)
        except Empty:
            return False
        available[active.pop(future)] += 1
        future.result()
        return True

    for lane, case in remaining_cases:
        # Do not skip a busy lane's head: replicas cannot race ahead of the
        # queue's priority order. A slot lasts through the durable completion.
        while retire():
            pass
        while available[lane] == 0 and not receipt.stopped.is_set():
            seconds = deadline.remaining()
            if seconds <= 0:
                break
            retire(block=True, seconds=seconds)
        if available[lane] == 0 or receipt.stopped.is_set() or deadline.remaining() <= 0:
            break
        endpoint = endpoints[lane]
        chat, tokens, context = _tokenize(endpoint, case, model, deadline, timeout)
        while retire():
            pass
        identity = receipt.identity(case)
        count = len(tokens)
        if count > case.max_prompt_tokens or count + case.max_completion_tokens > context:
            reason = "prompt_cap" if count > case.max_prompt_tokens else "context_cap"
            receipt.append(
                {"event": "skip", **identity, **_unusable(reason), "tokenized_prompt_tokens": count}
            )
            continue
        if deadline.remaining() <= 0 or not receipt.append(
            {
                "event": "submit",
                **identity,
                "endpoint": endpoint,
                "reserved_prompt_tokens": count,
                "reserved_completion_tokens": case.max_completion_tokens,
                "prompt_tokens_sha256": _digest(tokens),
            }
        ):
            break
        future = pool.submit(
            _generate, endpoint, case, chat, tokens, identity, receipt, deadline, timeout
        )
        available[lane] -= 1
        active[future] = lane
        future.add_done_callback(done.put)

    for future in active:
        future.result()


def run(args):
    """Score a pinned queue on four replicas and log every reply durably."""
    try:
        endpoints = [_endpoint(endpoint) for endpoint in args.endpoint]
    except argparse.ArgumentTypeError as exc:
        raise WorkerError(str(exc)) from None
    if len(endpoints) != 4 or len({urlsplit(item).port for item in endpoints}) != 4:
        raise WorkerError("exactly four loopback replicas with distinct ports are required")
    concurrency = args.concurrency_per_replica
    if not _integer(concurrency, 1) or concurrency > MAX_CONCURRENCY_PER_REPLICA:
        raise WorkerError(
            f"require 1 <= --concurrency-per-replica <= {MAX_CONCURRENCY_PER_REPLICA}"
        )
    if not 1 <= args.request_timeout_seconds <= args.wall_seconds <= MAX_WALL_SECONDS:
        raise WorkerError("require 1 <= request timeout <= wall seconds <= 86400")
    if args.receipt.exists() and args.queue.samefile(args.receipt):
        raise WorkerError("queue and receipt must be separate files")
    cases = _load_queue(args)
    model = f"{args.checkpoint}@{args.revision}"
    manifest = {
        "schema": args.schema,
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
        "concurrency_per_replica": concurrency,
    }
    with args.receipt.open("a+b") as stream:
        receipt = ReplyLog(stream, manifest, cases)
        # Persist a newly created ledger directory entry before any inference.
        dir_fd = os.open(args.receipt.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
        for case_id in receipt.pending:
            receipt.append(
                {
                    "event": "complete",
                    **receipt.identity(cases[case_id]),
                    **_unusable("interrupted"),
                }
            )
        remaining_cases = [
            (index % len(endpoints), case)
            for index, case in enumerate(cases.values())
            if case.id not in receipt.finished and case.id not in receipt.pending
        ]
        wall_ns = args.wall_seconds * NS
        deadline = Deadline(receipt.started_ns + wall_ns, receipt.started_boot_ns + wall_ns)
        if not remaining_cases or deadline.remaining() <= 0:
            return
        with ThreadPoolExecutor(max_workers=len(endpoints) * concurrency) as pool:
            probes = [
                pool.submit(
                    _check_model,
                    endpoint,
                    model,
                    args.revision,
                    deadline,
                    args.request_timeout_seconds,
                )
                for endpoint in endpoints
            ]
            for probe in probes:
                probe.result()
            _schedule(
                pool,
                remaining_cases,
                endpoints,
                concurrency,
                model,
                receipt,
                deadline,
                args.request_timeout_seconds,
            )
        if receipt.stopped.is_set():
            raise WorkerError("replica reported usage above its durable reservation; run stopped")


def main(argv=None):
    """Parse CLI arguments and run the `qwen-selection-v1` scoring worker."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--queue-sha256", type=lambda value: _hash_arg(value, 64), required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    parser.add_argument("--schema", choices=(SCHEMA,), required=True)
    parser.add_argument(
        "--checkpoint", required=True, help="Pinned model identifier used in the served-model alias"
    )
    parser.add_argument("--revision", type=lambda value: _hash_arg(value, 40), required=True)
    parser.add_argument(
        "--endpoint",
        action="append",
        type=_endpoint,
        required=True,
        help="Repeat once for each local replica",
    )
    parser.add_argument(
        "--concurrency-per-replica",
        type=int,
        default=1,
        help=f"Concurrent scoring requests per replica (1–{MAX_CONCURRENCY_PER_REPLICA}, default: "
        f"1)",
    )
    for flag in (
        "max-prompt-tokens",
        "max-completion-tokens",
        "wall-seconds",
        "request-timeout-seconds",
    ):
        parser.add_argument(f"--{flag}", type=_positive, required=True)
    args = parser.parse_args(argv)
    if not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", args.checkpoint):
        parser.error("--checkpoint must be an explicit namespace/model identifier")
    try:
        run(args)
    except (WorkerError, OSError) as exc:
        print(f"qwen selection: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
