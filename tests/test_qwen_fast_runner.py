"""Comprehensive unit and multi-threaded mock-HTTP integration tests for the 4xH100 Qwen4 fast
stack."""

from __future__ import annotations

import fcntl
import json
import os
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import contextmanager, redirect_stderr, suppress
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from io import StringIO
from pathlib import Path
from threading import Event, Lock, Thread
from unittest.mock import patch

from scripts.data_audit import qwen_fast_runner as runner
from scripts.data_audit import qwen_selection_worker as worker
from scripts.data_audit.qwen_finemath_check import (
    FINEMATH_PROMPT_MODE,
    load_finemath_replies_from_receipt,
)
from scripts.data_audit.qwen_python_synth_check import (
    PYTHON_SYNTH_PROMPT_MODE,
    load_python_synth_replies_from_receipt,
)
from scripts.data_audit.qwen_tinygsm_check import (
    PROMPT_MODE as TINYGSM_PROMPT_MODE,
)
from scripts.data_audit.qwen_tinygsm_check import (
    load_tinygsm_replies_from_receipt,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SERVE_SCRIPT = REPO_ROOT / "runs" / "qwen_h100_serve.sh"

CHECKPOINT = "Qwen/Qwen4-35B-A3B-FP8"
REVISION = "ab" * 20
MODEL = f"{CHECKPOINT}@{REVISION}"
SNAPSHOT_ROOT = f"/models/Qwen4-35B-A3B-FP8/snapshots/{REVISION}"
TOKENS = [101, 102, 103, 104, 105]

TINY_REPLY = '{"status":"answer","answer":"42.5","unit":"meters"}'
PY_REPLY = (
    '{"status":"scored","matches_spec":"yes","logic_correct":"correct","mbpp_relevance":"high"}'
)
FM_AUDIT_REPLY = (
    '{"status":"scored","answers_asked_question":"yes","reasoning_valid":"valid",'
    '"educational_substance":"high"}'
)
ABSTAIN_REPLY = '{"status":"abstain"}'
PAIR_A = "Step 1: isolate x by dividing both sides by 3."
PAIR_B = "Just guess x equals 4 without steps."
PAIR_PROMPT = f"Compare:\n<<<A>>>\n{PAIR_A}\n<<<END A>>>\n<<<B>>>\n{PAIR_B}\n<<<END B>>>"
PAIR_REPLY = json.dumps(
    {
        "status": "prefer",
        "preference": "A",
        "citations": [
            {"side": "A", "quote": "isolate x by dividing"},
            {"side": "B", "quote": "guess x equals 4"},
        ],
    }
)


def make_row(
    case_id: str,
    prompt: str | None = None,
    *,
    kind: str = "tinygsm",
    mode: str | None = None,
    prompt_cap: int = 16,
    completion_cap: int = 32,
    enable_thinking: bool = True,
) -> dict:
    if mode is None:
        if kind == "finemath_audit":
            mode = FINEMATH_PROMPT_MODE
        elif kind == "python_synth":
            mode = PYTHON_SYNTH_PROMPT_MODE
        elif kind == "tinygsm":
            mode = TINYGSM_PROMPT_MODE
        else:
            mode = "blind-1"
    return {
        "id": case_id,
        "prompt": f"Prompt for {case_id}" if prompt is None else prompt,
        "type": kind,
        "mode": mode,
        "max_prompt_tokens": prompt_cap,
        "max_completion_tokens": completion_cap,
        "enable_thinking": enable_thinking,
    }


def make_reply(
    request_id: str,
    content: str = TINY_REPLY,
    *,
    prompt: list[int] | None = None,
    completion: int = 12,
    reasoning: int | None = 6,
    finish: str = "stop",
    model: str = MODEL,
) -> dict:
    p_toks = TOKENS if prompt is None else prompt
    usage: dict = {
        "prompt_tokens": len(p_toks),
        "completion_tokens": completion,
        "total_tokens": len(p_toks) + completion,
    }
    if reasoning is not None:
        usage["completion_tokens_details"] = {"reasoning_tokens": reasoning}
    return {
        "id": f"chatcmpl-{request_id}",
        "object": "chat.completion",
        "model": model,
        "prompt_token_ids": list(p_toks),
        "usage": usage,
        "choices": [
            {
                "index": 0,
                "finish_reason": finish,
                "token_ids": list(range(completion)),
                "message": {
                    "role": "assistant",
                    "reasoning": "SECRET-PRIVATE-REASONING-MUST-NOT-LEAK",
                    "content": content,
                },
            }
        ],
    }


class CountingThreadingHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, server_address, handler_cls, index: int):
        self.index = index
        self.accept_count = 0
        self._accept_lock = Lock()
        super().__init__(server_address, handler_cls)

    def get_request(self):
        sock, addr = super().get_request()
        with self._accept_lock:
            self.accept_count += 1
        return sock, addr


@contextmanager
def mock_vllm_servers(
    count: int = 1,
    *,
    generate=None,
    tokenize=None,
    advertise_max_model_len: int | None = 4096,
    unpinned: int | None = None,
    redirect: int | None = None,
    snapshot_root: str = SNAPSHOT_ROOT,
):
    obs_lock = Lock()
    observed: list[tuple[int, str, dict | None]] = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True

        def log_message(self, *_):
            pass

        def _send_json(self, data: dict, status: int = 200) -> None:
            body = json.dumps(data).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            try:
                self.wfile.write(body)
            except BrokenPipeError:
                # Some tests make the client give up before the reply (timeouts, draining)
                self.close_connection = True

        def do_GET(self):
            idx = self.server.index
            with obs_lock:
                observed.append((idx, self.path, None))
            if idx == redirect:
                self.send_response(307)
                self.send_header("Location", "http://127.0.0.1:9/redirected")
                self.send_header("Content-Length", "0")
                self.send_header("Connection", "close")
                self.end_headers()
                self.close_connection = True
                return
            if self.path != "/v1/models":
                self._send_json({"error": "not found"}, status=404)
                return
            rev = REVISION if idx != unpinned else "cd" * 20
            root = snapshot_root if idx != unpinned else f"/models/snapshots/{rev}"
            card: dict = {"id": MODEL, "root": root}
            if advertise_max_model_len is not None:
                card["max_model_len"] = advertise_max_model_len
            self._send_json({"data": [card]})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length))
            idx = self.server.index
            with obs_lock:
                observed.append((idx, self.path, body))
            if self.path == "/tokenize":
                if tokenize is not None:
                    res = tokenize(idx, body)
                else:
                    res = {"count": len(TOKENS), "max_model_len": 4096, "tokens": TOKENS}
                self._send_json(res)
                return
            if self.path == "/v1/chat/completions":
                if generate is not None:
                    out = generate(idx, body)
                    if isinstance(out, tuple):
                        status, payload = out
                        self._send_json(payload, status=status)
                        return
                    self._send_json(out)
                else:
                    self._send_json(make_reply(body["request_id"]))
                return
            self._send_json({"error": "not found"}, status=404)

    servers, threads, endpoints = [], [], []
    try:
        for i in range(count):
            srv = CountingThreadingHTTPServer(("127.0.0.1", 0), Handler, i)
            servers.append(srv)
            endpoints.append(f"http://127.0.0.1:{srv.server_port}")
            t = Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.002}, daemon=True)
            t.start()
            threads.append(t)
        yield endpoints, observed, servers
    finally:
        for srv in servers:
            srv.shutdown()
            srv.server_close()
        for t in threads:
            t.join(timeout=5)


class FakeLocalTokenizer:
    def __init__(self, tokens: list[int] | None = None):
        self._tokens = TOKENS if tokens is None else list(tokens)
        self.calls = 0

    def apply_chat_template(
        self, messages, *, tokenize=True, add_generation_prompt=True, enable_thinking=True
    ):
        self.calls += 1
        return list(self._tokens)


def _fake_offline_persistent_worker(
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
    engram_cpu_offload: bool,
    task_queue,
    result_queue,
) -> None:
    """Top-level spawnable fake persistent worker for testing OfflineVLLMBackend multi-chunk
    lifecycle."""
    init_count_file = os.environ.get("TEST_OFFLINE_INIT_LOG")
    if init_count_file:
        with open(init_count_file, "a", encoding="utf-8") as fh:
            fh.write(f"init:{rank}:{gpu_id}\n")
    result_queue.put({"type": "ready", "rank": rank, "ok": True})
    while True:
        msg = task_queue.get()
        if msg is None:
            return
        chunk_id, payload = msg
        results = []
        for item in payload:
            resp = make_reply(
                item["request_id"],
                TINY_REPLY,
                prompt=item["prompt_token_ids"],
                completion=10,
                reasoning=0,
                model=model,
            )
            results.append((item["id"], resp))
        result_queue.put(
            {"type": "batch", "chunk_id": chunk_id, "rank": rank, "ok": True, "results": results}
        )


def _fake_offline_crashing_worker(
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
    engram_cpu_offload: bool,
    task_queue,
    result_queue,
) -> None:
    """Spawnable worker that simulates abrupt OOM/SIGKILL crash on first batch (must never
    deadlock)."""
    result_queue.put({"type": "ready", "rank": rank, "ok": True})
    msg = task_queue.get()
    if msg is None:
        return
    os._exit(137)


class FastRunnerIntegrationTests(unittest.TestCase):
    def setUp(self):
        self._real_fsync = os.fsync
        self._fsync_patch = patch("os.fsync", lambda _fd: None)
        self._fsync_patch.start()
        self.addCleanup(self._fsync_patch.stop)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.queue = self.root / "queue.jsonl"
        self.receipt = self.root / "receipt.jsonl"

    def write_queue(self, rows: list[dict]) -> str:
        raw = "".join(
            json.dumps(r, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n"
            for r in rows
        ).encode("utf-8")
        self.queue.write_bytes(raw)
        return sha256(raw).hexdigest()

    def build_argv(
        self,
        endpoints: list[str],
        *,
        concurrency: int = 32,
        fsync_batch_size: int = 16,
        prompt_cap: int = 100_000,
        completion_cap: int = 100_000,
        wall: int = 30,
        timeout: int = 5,
        extra: list[str] | None = None,
        use_comma_endpoints: bool = False,
    ) -> list[str]:
        q_sha = sha256(self.queue.read_bytes()).hexdigest()
        argv = [
            "--queue",
            str(self.queue),
            "--queue-sha256",
            q_sha,
            "--receipt",
            str(self.receipt),
            "--schema",
            runner.SCHEMA,
            "--checkpoint",
            CHECKPOINT,
            "--revision",
            REVISION,
            "--concurrency",
            str(concurrency),
            "--fsync-batch-size",
            str(fsync_batch_size),
            "--max-prompt-tokens",
            str(prompt_cap),
            "--max-completion-tokens",
            str(completion_cap),
            "--wall-seconds",
            str(wall),
            "--request-timeout-seconds",
            str(timeout),
            "--progress-interval-seconds",
            "0",
        ]
        if use_comma_endpoints:
            argv.extend(["--endpoints", ",".join(endpoints)])
        else:
            for ep in endpoints:
                argv.extend(["--endpoint", ep])
        if extra:
            argv.extend(extra)
        return argv

    def records(self) -> list[dict]:
        return [json.loads(line) for line in self.receipt.read_bytes().splitlines() if line.strip()]

    def test_dp4_single_endpoint_high_concurrency_keepalive_reuse_and_group_fsync(self):
        """48 concurrent requests over 1 unified DP=4 endpoint reuse keep-alive sockets & batch
        fsyncs."""
        n = 48
        rows = [make_row(f"case-{i:04d}", enable_thinking=False) for i in range(n)]
        self.write_queue(rows)
        telemetry_path = self.root / "telemetry.json"

        def gen(_idx, body):
            return make_reply(body["request_id"], TINY_REPLY, completion=10, reasoning=0)

        with mock_vllm_servers(1, generate=gen) as (endpoints, observed, servers):
            argv = self.build_argv(
                endpoints,
                concurrency=24,
                fsync_batch_size=12,
                extra=["--telemetry-out", str(telemetry_path)],
            )
            self.assertEqual(runner.main(argv), 0)
            accepts = servers[0].accept_count

        telemetry = json.loads(telemetry_path.read_text(encoding="utf-8"))
        self.assertEqual(telemetry["completed_cases"], n)
        self.assertEqual(telemetry["scored"], n)
        self.assertEqual(telemetry["unusable"], 0)
        total_http = len(observed)
        self.assertGreaterEqual(total_http, 2 * n)
        self.assertLess(
            accepts,
            n,
            f"expected keep-alive reuse, got {accepts} TCP accepts for {total_http} HTTP requests",
        )
        self.assertLess(
            telemetry["fsync_count"], 18, f"expected batched fsyncs, got {telemetry['fsync_count']}"
        )

        r_bytes = self.receipt.read_bytes()
        replies, usage = load_tinygsm_replies_from_receipt(self.receipt)
        self.assertEqual(len(replies), n)
        self.assertEqual(usage["scored"], n)
        self.assertNotIn(b"SECRET-PRIVATE-REASONING", r_bytes)

    def test_multi_replica_dynamic_least_in_flight_avoids_head_of_line_blocking(self):
        """When replica 0 stalls, dynamic least-in-flight routing shifts load to replicas 1..3."""
        n = 48
        rows = [make_row(f"item-{i:03d}", enable_thinking=False) for i in range(n)]
        self.write_queue(rows)
        telemetry_path = self.root / "tele_dyn.json"

        def gen(idx, body):
            if idx == 0:
                time.sleep(0.04)
            return make_reply(body["request_id"], TINY_REPLY, completion=8, reasoning=0)

        with mock_vllm_servers(4, generate=gen) as (endpoints, _obs, _srvs):
            argv = self.build_argv(
                endpoints,
                concurrency=16,
                fsync_batch_size=8,
                use_comma_endpoints=True,
                extra=["--telemetry-out", str(telemetry_path)],
            )
            self.assertEqual(runner.main(argv), 0)

        tele = json.loads(telemetry_path.read_text(encoding="utf-8"))
        dispatched = tele["endpoint_dispatched"]
        self.assertEqual(len(dispatched), 4)
        slow_ep = endpoints[0]
        fast_eps = endpoints[1:]
        fast_avg = sum(dispatched[ep] for ep in fast_eps) / 3.0
        # Fast replicas should absorb strictly more requests than the stalled replica 0.
        self.assertGreater(fast_avg, dispatched[slow_ep])

    def test_submit_before_dispatch_crash_resume_idempotency_and_torn_line(self):
        """Submits are durably on disk before HTTP dispatch; crash + torn line resumes cleanly."""
        self._fsync_patch.stop()
        rows = [make_row(f"c{i}", enable_thinking=False) for i in range(8)]
        self.write_queue(rows)
        submit_visible_before_http: list[bool] = []
        orig_result = worker._result

        def check_submit_and_reply(_idx, body):
            recs = self.records()
            seen = any(
                r["event"] == "submit" and r["request_id"] == body["request_id"] for r in recs
            )
            submit_visible_before_http.append(seen)
            return make_reply(body["request_id"], TINY_REPLY, completion=10, reasoning=0)

        def crash_on_c2(case, *args, **kwargs):
            if case.id == "c2":
                raise runner.WorkerError("simulated power loss after submit")
            return orig_result(case, *args, **kwargs)

        with mock_vllm_servers(1, generate=check_submit_and_reply) as (endpoints, observed, _srvs):
            argv = self.build_argv(
                endpoints, concurrency=2, fsync_batch_size=2, extra=["--sort-order", "none"]
            )
            stderr = StringIO()
            with patch.object(worker, "_result", crash_on_c2), redirect_stderr(stderr):
                self.assertEqual(runner.main(argv), 1)
            self.assertIn("simulated power loss", stderr.getvalue())
            self.assertTrue(submit_visible_before_http and all(submit_visible_before_http))

            # Append a simulated torn trailing JSON line before resuming.
            with self.receipt.open("ab") as fh:
                fh.write(b'{"event":"complete","id":"partial-torn')

            # Resume with identical flags: must truncate torn line, mark c2 interrupted, finish
            # rest.
            self.assertEqual(runner.main(argv), 0)
            calls_after_resume = len(observed)
            # Second resume must be a complete no-op (0 HTTP calls).
            self.assertEqual(runner.main(argv), 0)
            self.assertEqual(len(observed), calls_after_resume)

        recs = self.records()
        completes = {r["id"]: r for r in recs if r["event"] == "complete"}
        self.assertEqual(set(completes), {f"c{i}" for i in range(8)})
        self.assertEqual(completes["c2"]["status"], "unusable")
        self.assertEqual(completes["c2"]["reason"], "interrupted")
        # All non-interrupted cases scored cleanly and were never re-issued.
        self.assertEqual(sum(1 for r in completes.values() if r["status"] == "scored"), 7)
        replies, usage = load_tinygsm_replies_from_receipt(self.receipt)
        self.assertEqual(len(replies), 8)
        self.assertEqual(usage["scored"], 7)

    def test_local_tokenizer_eliminates_tokenize_rpcs_and_rejects_echoed_mismatch(self):
        """--local-tokenizer uses <=1 pre-flight probe per thinking mode and rejects pre-flight &
        echoed mismatches."""
        rows = [make_row(f"lt-{i}", enable_thinking=False) for i in range(6)]
        self.write_queue(rows)
        fake_tok = FakeLocalTokenizer(TOKENS)

        with mock_vllm_servers(1, advertise_max_model_len=4096) as (endpoints, observed, _srvs):
            args = runner.build_parser().parse_args(
                self.build_argv(endpoints, concurrency=4, extra=["--local-tokenizer"])
            )
            summary = runner.run(args, tokenizer_obj=fake_tok)
            self.assertEqual(summary["tokenizer_mode"], "local_pinned")
            self.assertEqual(summary["scored"], 6)
            tokenize_calls = [p for _, p, _ in observed if p == "/tokenize"]
            # Exactly 1 pre-flight parity probe (not 6 per-case RPCs)!
            self.assertEqual(len(tokenize_calls), 1)
            self.assertGreaterEqual(fake_tok.calls, 6)

        # Pre-flight mismatch must fail BEFORE writing any submit record to reply log!
        receipt_pre = self.root / "receipt_preflight_mismatch.jsonl"
        with mock_vllm_servers(1, advertise_max_model_len=4096) as (endpoints, observed_pre, _srvs):
            argv_pre = self.build_argv(endpoints, concurrency=2, extra=["--local-tokenizer"])
            argv_pre[argv_pre.index("--receipt") + 1] = str(receipt_pre)
            args_pre = runner.build_parser().parse_args(argv_pre)
            with self.assertRaisesRegex(runner.WorkerError, "local tokenizer pre-flight mismatch"):
                runner.run(args_pre, tokenizer_obj=FakeLocalTokenizer([1, 2, 3]))
            # Zero /v1/chat/completions dispatched!
            self.assertFalse(any(p == "/v1/chat/completions" for _, p, _ in observed_pre))
        recs_pre = [
            json.loads(line) for line in receipt_pre.read_bytes().splitlines() if line.strip()
        ]
        self.assertEqual([r["event"] for r in recs_pre], ["run"])

        # Now inject echoed prompt_token_ids mismatch on chat completion: must fail hard
        # immediately!
        receipt2 = self.root / "receipt_mismatch.jsonl"

        def bad_echo(_idx, body):
            return make_reply(
                body["request_id"],
                TINY_REPLY,
                prompt=[999, 998, 997, 996, 995],
                completion=10,
                reasoning=0,
            )

        with mock_vllm_servers(1, generate=bad_echo, advertise_max_model_len=4096) as (
            endpoints,
            _obs,
            _srvs,
        ):
            argv2 = self.build_argv(endpoints, concurrency=1, extra=["--local-tokenizer"])
            argv2[argv2.index("--receipt") + 1] = str(receipt2)
            args2 = runner.build_parser().parse_args(argv2)
            with self.assertRaisesRegex(
                runner.WorkerError, "local tokenizer prompt_token_ids mismatch"
            ):
                runner.run(args2, tokenizer_obj=FakeLocalTokenizer(TOKENS))

        recs2 = [json.loads(line) for line in receipt2.read_bytes().splitlines() if line.strip()]
        comp2 = [r for r in recs2 if r["event"] == "complete"]
        self.assertTrue(any(r["reason"] == "usage_mismatch" for r in comp2))

        # LocalTokenizerAdapter must NEVER silently drop enable_thinking=False on TypeError!
        class NoThinkTok:
            def apply_chat_template(self, messages, *, tokenize=True, add_generation_prompt=True):
                return list(TOKENS)

        adapter = runner.LocalTokenizerAdapter(NoThinkTok(), SNAPSHOT_ROOT, 4096)
        with self.assertRaisesRegex(runner.WorkerError, "apply_chat_template failed"):
            adapter.tokenize_case(
                runner.Case(**make_row("no-think", enable_thinking=False), row_sha256="0" * 64)
            )

    def test_local_tokenizer_fallback_and_require_flag(self):
        """Unavailable local snapshot dir cleanly falls back to remote /tokenize unless
        --require-local-tokenizer."""
        rows = [make_row("fb-1", enable_thinking=False)]
        self.write_queue(rows)

        with mock_vllm_servers(1, snapshot_root=f"/nonexistent/snapshots/{REVISION}") as (
            endpoints,
            observed,
            _srvs,
        ):
            stderr = StringIO()
            with redirect_stderr(stderr):
                args = runner.build_parser().parse_args(
                    self.build_argv(endpoints, concurrency=2, extra=["--local-tokenizer"])
                )
                summary = runner.run(args)
            self.assertEqual(summary["tokenizer_mode"], "remote_concurrent")
            self.assertEqual(summary["scored"], 1)
            self.assertTrue(any(p == "/tokenize" for _, p, _ in observed))

            # With --require-local-tokenizer, it must reject instead of falling back.
            r2 = self.root / "r_req.jsonl"
            argv_req = self.build_argv(
                endpoints, concurrency=2, extra=["--local-tokenizer", "--require-local-tokenizer"]
            )
            argv_req[argv_req.index("--receipt") + 1] = str(r2)
            stderr2 = StringIO()
            with redirect_stderr(stderr2):
                self.assertEqual(runner.main(argv_req), 1)
            self.assertIn("not accessible", stderr2.getvalue())

    def test_transient_http_retry_backoff_and_redirect_rejection(self):
        """HTTP 429/503 retries succeed; 307 redirect is rejected without following."""
        rows = [make_row("retry-1", enable_thinking=False)]
        self.write_queue(rows)
        attempts = {"n": 0}
        tele_path = self.root / "retry_tele.json"

        def flaky_gen(_idx, body):
            attempts["n"] += 1
            if attempts["n"] == 1:
                return 429, {"error": "rate_limited"}
            if attempts["n"] == 2:
                return 503, {"error": "overloaded"}
            return make_reply(body["request_id"], TINY_REPLY, completion=8, reasoning=0)

        with mock_vllm_servers(1, generate=flaky_gen) as (endpoints, _obs, _srvs):
            argv = self.build_argv(
                endpoints, concurrency=2, extra=["--telemetry-out", str(tele_path)]
            )
            self.assertEqual(runner.main(argv), 0)

        tele = json.loads(tele_path.read_text(encoding="utf-8"))
        self.assertEqual(tele["scored"], 1)
        self.assertGreaterEqual(tele["http_retries"], 2)

        # Redirect must fail without following.
        r_redir = self.root / "r_redir.jsonl"
        with mock_vllm_servers(1, redirect=0) as (endpoints, observed, _srvs):
            argv_r = self.build_argv(endpoints, concurrency=1)
            argv_r[argv_r.index("--receipt") + 1] = str(r_redir)
            stderr = StringIO()
            with redirect_stderr(stderr):
                self.assertEqual(runner.main(argv_r), 1)
            self.assertIn("unexpected HTTP status 307", stderr.getvalue())
            self.assertTrue(all(p == "/v1/models" for _, p, _ in observed))

    def test_structured_json_gating_and_schema_payload(self):
        """--structured-json raises ValueError on enable_thinking=True and sends exact schema on
        False."""
        # Case 1: enable_thinking=True MUST raise ValueError!
        self.write_queue([make_row("think-1", kind="tinygsm", enable_thinking=True)])
        with mock_vllm_servers(1) as (endpoints, observed, _srvs):
            args_bad = runner.build_parser().parse_args(
                self.build_argv(endpoints, concurrency=2, extra=["--structured-json"])
            )
            with self.assertRaisesRegex(ValueError, "strictly forbidden"):
                runner.run(args_bad)
            self.assertEqual(observed, [])

        # Case 2: enable_thinking=False across finemath_audit, python_synth, tinygsm sends valid
        # response_format!
        rows = [
            make_row("fm-1", kind="finemath_audit", enable_thinking=False),
            make_row("py-1", kind="python_synth", enable_thinking=False),
            make_row("tg-1", kind="tinygsm", enable_thinking=False),
        ]
        self.write_queue(rows)
        seen_formats: dict[str, dict] = {}

        def gen(_idx, body):
            prompt = body["messages"][0]["content"]
            rf = body.get("response_format")
            if "fm-1" in prompt:
                seen_formats["fm-1"] = rf
                return make_reply(body["request_id"], FM_AUDIT_REPLY, completion=14, reasoning=0)
            if "py-1" in prompt:
                seen_formats["py-1"] = rf
                return make_reply(body["request_id"], PY_REPLY, completion=14, reasoning=0)
            seen_formats["tg-1"] = rf
            return make_reply(body["request_id"], TINY_REPLY, completion=14, reasoning=0)

        with mock_vllm_servers(1, generate=gen) as (endpoints, _obs, _srvs):
            self.assertEqual(
                runner.main(self.build_argv(endpoints, concurrency=3, extra=["--structured-json"])),
                0,
            )

        for key, lane_name in (
            ("fm-1", "finemath_audit"),
            ("py-1", "python_synth"),
            ("tg-1", "tinygsm"),
        ):
            rf = seen_formats[key]
            self.assertEqual(rf["type"], "json_schema")
            self.assertTrue(rf["json_schema"]["strict"])
            self.assertEqual(rf["json_schema"]["name"], f"cs433_{lane_name}_v1")
            self.assertEqual(rf["json_schema"]["schema"], runner.STRUCTURED_JSON_SCHEMAS[lane_name])

        # Verify all 3 reply log loaders parse this exact reply log cleanly.
        fm_replies, fm_usage = load_finemath_replies_from_receipt(self.receipt)
        py_replies, py_usage = load_python_synth_replies_from_receipt(self.receipt)
        tg_replies, tg_usage = load_tinygsm_replies_from_receipt(self.receipt)
        self.assertEqual(
            fm_replies["fm-1"],
            {
                "status": "scored",
                "answers_asked_question": "yes",
                "reasoning_valid": "valid",
                "educational_substance": "high",
            },
        )
        self.assertEqual(fm_usage["finish_reason_stop_rate"], 1.0)
        self.assertEqual(
            py_replies["py-1"],
            {
                "status": "scored",
                "matches_spec": "yes",
                "logic_correct": "correct",
                "mbpp_relevance": "high",
            },
        )
        self.assertEqual(py_usage["scored"], 1)
        self.assertEqual(
            tg_replies["tg-1"], {"status": "answer", "answer": "85/2", "unit": "meters"}
        )
        self.assertEqual(tg_usage["scored"], 1)

    def test_audit_parity_completion_cap_markdown_rejection_skip_and_pairwise(self):
        """Enforces completion_cap, reasoning_tokens < completion, markdown rejection, skips, and
        pairwise offsets."""
        rows = [
            make_row("cap-hit", kind="finemath_audit", completion_cap=16, enable_thinking=False),
            make_row("md-fence", kind="finemath_audit", completion_cap=32, enable_thinking=False),
            make_row("think-bad", kind="tinygsm", completion_cap=32, enable_thinking=True),
            make_row(
                "overlong", kind="tinygsm", prompt_cap=3, completion_cap=32, enable_thinking=False
            ),
            make_row(
                "pair-ok", PAIR_PROMPT, kind="finemath", completion_cap=32, enable_thinking=True
            ),
        ]
        self.write_queue(rows)

        def gen(_idx, body):
            p = body["messages"][0]["content"]
            if "cap-hit" in p:
                # Exact completion == max_completion_tokens with finish_reason="stop" MUST be
                # unusable("completion_cap")!
                return make_reply(
                    body["request_id"], FM_AUDIT_REPLY, completion=16, reasoning=0, finish="stop"
                )
            if "md-fence" in p:
                return make_reply(
                    body["request_id"],
                    f"```json\n{FM_AUDIT_REPLY}\n```",
                    completion=18,
                    reasoning=0,
                )
            if "think-bad" in p:
                # reasoning_tokens == completion_tokens -> usage_mismatch!
                return make_reply(body["request_id"], TINY_REPLY, completion=12, reasoning=12)
            return make_reply(body["request_id"], PAIR_REPLY, completion=20, reasoning=8)

        with mock_vllm_servers(1, generate=gen) as (endpoints, _obs, _srvs):
            self.assertEqual(runner.main(self.build_argv(endpoints, concurrency=4)), 0)

        recs = self.records()
        by_id = {r["id"]: r for r in recs if r["event"] in ("complete", "skip")}
        self.assertEqual(
            (by_id["cap-hit"]["status"], by_id["cap-hit"]["reason"]), ("unusable", "completion_cap")
        )
        self.assertEqual(
            (by_id["md-fence"]["status"], by_id["md-fence"]["reason"]),
            ("unusable", "invalid_reply"),
        )
        self.assertEqual(
            (by_id["think-bad"]["status"], by_id["think-bad"]["reason"]),
            ("unusable", "usage_mismatch"),
        )
        self.assertEqual(
            (by_id["overlong"]["event"], by_id["overlong"]["reason"]), ("skip", "prompt_cap")
        )
        self.assertEqual(by_id["pair-ok"]["status"], "scored")
        self.assertEqual(by_id["pair-ok"]["score"]["preference"], "A")

        raw = self.receipt.read_bytes()
        for forbidden in (b"SECRET-PRIVATE-REASONING", b"```json", b"isolate x by dividing"):
            self.assertNotIn(forbidden, raw)

    def test_budget_violation_poisons_receipt_on_resume(self):
        rows = [make_row("over-cap", completion_cap=16, enable_thinking=False)]
        self.write_queue(rows)

        def over_gen(_idx, body):
            return make_reply(body["request_id"], TINY_REPLY, completion=17, reasoning=0)

        with mock_vllm_servers(1, generate=over_gen) as (endpoints, observed, _srvs):
            argv = self.build_argv(endpoints, concurrency=1)
            stderr = StringIO()
            with redirect_stderr(stderr):
                self.assertEqual(runner.main(argv), 1)
            self.assertIn("above its durable reservation", stderr.getvalue())
            before = len(observed)
            stderr2 = StringIO()
            with redirect_stderr(stderr2):
                self.assertEqual(runner.main(argv), 1)
            self.assertIn("budget violation", stderr2.getvalue())
            self.assertEqual(len(observed), before)

    def test_steady_state_group_fsync_no_per_request_degeneration(self):
        """With realistic GPU latency & --local-tokenizer, steady-state fsyncs stay batched (not
        1/req)."""
        n = 48
        rows = [make_row(f"ss-{i:03d}", enable_thinking=False) for i in range(n)]
        self.write_queue(rows)

        def gen(_idx, body):
            time.sleep(0.008 + (hash(body["request_id"]) % 8) * 0.001)
            return make_reply(body["request_id"], TINY_REPLY, completion=10, reasoning=0)

        with mock_vllm_servers(1, generate=gen) as (endpoints, _obs, _srvs):
            args = runner.build_parser().parse_args(
                self.build_argv(
                    endpoints,
                    concurrency=24,
                    fsync_batch_size=12,
                    extra=["--local-tokenizer"],
                )
            )
            summary = runner.run(args, tokenizer_obj=FakeLocalTokenizer(TOKENS))

        self.assertEqual(summary["scored"], n)
        self.assertLessEqual(
            summary["fsync_count"], 16, f"fsync storm regressed: {summary['fsync_count']}"
        )
        self.assertIn("setup_seconds", summary)
        self.assertIn("total_elapsed_seconds", summary)

    def test_priority_count_resume_and_concurrent_budget_violation_skip_safety(self):
        """Resume with --priority-count preserves original priority set; budget violation stops
        skips cleanly."""
        rows = [
            make_row("p0", "short", kind="finemath_audit", enable_thinking=False),
            make_row("p1", "short", kind="finemath_audit", enable_thinking=False),
            make_row("prod-short", "x" * 10, kind="finemath_audit", enable_thinking=False),
            make_row("prod-long", "x" * 200, kind="finemath_audit", enable_thinking=False),
        ]
        self.write_queue(rows)
        dispatch_order: list[str] = []
        orig_result = worker._result

        def gen(_idx, body):
            p = body["messages"][0]["content"]
            dispatch_order.append(p)
            return make_reply(body["request_id"], FM_AUDIT_REPLY, completion=10, reasoning=0)

        def fail_on_p0(case, *args, **kwargs):
            if case.id == "p0":
                raise runner.WorkerError("stop after p0")
            return orig_result(case, *args, **kwargs)

        with mock_vllm_servers(1, generate=gen) as (endpoints, _obs, _srvs):
            argv = self.build_argv(
                endpoints, concurrency=1, fsync_batch_size=1, extra=["--priority-count", "2"]
            )
            with patch.object(worker, "_result", fail_on_p0), redirect_stderr(StringIO()):
                self.assertEqual(runner.main(argv), 1)
            dispatch_order.clear()
            # Resume: p1 is still priority, then prod-long MUST come before prod-short (desc sort)!
            self.assertEqual(runner.main(argv), 0)

        self.assertEqual(dispatch_order, ["short", "x" * 200, "x" * 10])

        # Also verify concurrent budget_violation blocks subsequent skip records from being written.
        q2 = self.root / "bv_skip.jsonl"
        r2 = self.root / "bv_skip.receipt.jsonl"
        rows2 = [
            make_row("bv-0", completion_cap=16, enable_thinking=False),
            make_row("skip-after", prompt_cap=2, completion_cap=16, enable_thinking=False),
        ]
        q2_bytes = "".join(
            json.dumps(r, separators=(",", ":"), sort_keys=True) + "\n" for r in rows2
        ).encode("utf-8")
        q2.write_bytes(q2_bytes)

        def over_gen(_idx, body):
            return make_reply(body["request_id"], TINY_REPLY, completion=17, reasoning=0)

        with mock_vllm_servers(1, generate=over_gen) as (endpoints, _obs, _srvs):
            argv2 = [
                "--queue",
                str(q2),
                "--queue-sha256",
                sha256(q2_bytes).hexdigest(),
                "--receipt",
                str(r2),
                "--schema",
                runner.SCHEMA,
                "--checkpoint",
                CHECKPOINT,
                "--revision",
                REVISION,
                "--endpoint",
                endpoints[0],
                "--concurrency",
                "1",
                "--fsync-batch-size",
                "1",
                "--sort-order",
                "none",
                "--max-prompt-tokens",
                "1000",
                "--max-completion-tokens",
                "1000",
                "--wall-seconds",
                "30",
                "--request-timeout-seconds",
                "5",
                "--progress-interval-seconds",
                "0",
            ]
            with redirect_stderr(StringIO()):
                self.assertEqual(runner.main(argv2), 1)
        recs2 = [json.loads(line) for line in r2.read_bytes().splitlines() if line.strip()]
        self.assertFalse(any(r.get("event") == "skip" for r in recs2))


class OrderingAndOfflineTests(unittest.TestCase):
    def setUp(self):
        p = patch("os.fsync", lambda _fd: None)
        p.start()
        self.addCleanup(p.stop)

    def _case(
        self,
        cid: str,
        prompt: str,
        kind: str = "finemath_audit",
        mode: str = FINEMATH_PROMPT_MODE,
        think: bool = False,
    ):
        return runner.Case(
            id=cid,
            prompt=prompt,
            type=kind,
            mode=mode,
            max_prompt_tokens=1024,
            max_completion_tokens=96,
            row_sha256="0" * 64,
            enable_thinking=think,
        )

    def test_priority_prefix_length_sorting_and_prefix_cache_contiguity(self):
        cases = [
            self._case("check-0", "short"),
            self._case("control-1", "a much longer control prompt"),
            # Mixed production lanes (intentionally interleaved in input):
            self._case("fm-short", "x" * 10, "finemath_audit", FINEMATH_PROMPT_MODE, False),
            self._case("py-short", "y" * 20, "python_synth", PYTHON_SYNTH_PROMPT_MODE, True),
            self._case("fm-long", "x" * 200, "finemath_audit", FINEMATH_PROMPT_MODE, False),
            self._case("py-long", "y" * 300, "python_synth", PYTHON_SYNTH_PROMPT_MODE, True),
            self._case("fm-med", "x" * 80, "finemath_audit", FINEMATH_PROMPT_MODE, False),
        ]
        ordered = runner.plan_execution_order(cases, chunk_size=2, sort_order="desc")
        ids = [c.id for c in ordered]
        # 1. Check/control prefix preserved in exact queue order!
        self.assertEqual(ids[:2], ["check-0", "control-1"])
        # 2. Lanes are NEVER interleaved: all finemath_audit together, then all python_synth
        # together!
        prod = ordered[2:]
        self.assertEqual(
            [c.type for c in prod],
            ["finemath_audit", "finemath_audit", "finemath_audit", "python_synth", "python_synth"],
        )
        # 3. Within chunk 1 of finemath_audit (fm-short, fm-long), descending LPT puts fm-long
        # before fm-short!
        self.assertEqual([c.id for c in prod[:3]], ["fm-long", "fm-short", "fm-med"])
        self.assertEqual([c.id for c in prod[3:]], ["py-long", "py-short"])

        # Ascending order check
        ordered_asc = runner.plan_execution_order(
            cases, priority_count=1, chunk_size=10, sort_order="asc"
        )
        self.assertEqual(ordered_asc[0].id, "check-0")
        fm_asc = [c.id for c in ordered_asc[1:] if c.type == "finemath_audit"]
        self.assertEqual(fm_asc[0], "fm-short")
        self.assertEqual(fm_asc[-1], "fm-long")

        # Check-suite case ID prefixes (incl. FineMath complement track `fmc:`) must be preserved at
        # the front.
        length_cases = [
            self._case("fm:planted:swapped_question:000", "a"),
            self._case("fmc:clean_positive:proof:000:stacks", "aa"),
            self._case(
                "py:clean_positive:mbpp:001", "b", "python_synth", PYTHON_SYNTH_PROMPT_MODE, False
            ),
            self._case("gsm8k:hard:002", "c", "tinygsm", TINYGSM_PROMPT_MODE, False),
            self._case("prod-a", "x" * 10),
            self._case("prod-b", "x" * 300),
        ]
        length_order = runner.plan_execution_order(length_cases, chunk_size=10, sort_order="desc")
        self.assertEqual(
            [c.id for c in length_order],
            [
                "fm:planted:swapped_question:000",
                "fmc:clean_positive:proof:000:stacks",
                "py:clean_positive:mbpp:001",
                "gsm8k:hard:002",
                "prod-b",
                "prod-a",
            ],
        )

    def test_offline_vllm_clean_import_error_and_reasoning_parser_conversion(self):
        with (
            patch.object(runner.importlib.util, "find_spec", return_value=None),
            self.assertRaisesRegex(ImportError, "vllm/vllm-openai:qwen4"),
        ):
            runner.OfflineVLLMBackend(
                snapshot_dir=SNAPSHOT_ROOT,
                model=MODEL,
                revision=REVISION,
            )

        class MockQwen4Parser:
            def extract_reasoning_content(self, text, _req):
                think, ans = text.split("</think>", 1)
                return think.replace("<think>", ""), ans.strip()

            def count_reasoning_tokens(self, output_token_ids, _reasoning):
                return len(output_token_ids) - 4

        resp = runner.offline_output_to_openai_response(
            request_id="req123",
            model=MODEL,
            prompt_token_ids=TOKENS,
            output_token_ids=list(range(14)),
            output_text=f"<think>private chain</think>{TINY_REPLY}",
            finish_reason="stop",
            enable_thinking=True,
            reasoning_parser=MockQwen4Parser(),
        )
        case = runner.Case(
            **make_row("off-1", completion_cap=32, enable_thinking=True), row_sha256="0" * 64
        )
        outcome = worker._result(case, resp, "req123", MODEL, TOKENS)
        self.assertEqual(outcome["status"], "scored")
        self.assertEqual(outcome["score"], {"answer": "85/2", "unit": "meters"})
        self.assertEqual(outcome["usage"]["reasoning_tokens"], 10)
        self.assertEqual(outcome["usage"]["non_reasoning_completion_tokens"], 4)

        # Also test think_end_token_id reasoning token boundary (no EOS miscounting)!
        class ThinkEndIdParser:
            think_end_token_id = 9999

            def extract_reasoning_content(self, text, _req):
                think, ans = text.split("</think>", 1)
                return think.replace("<think>", ""), ans.strip()

        out_ids = [
            10,
            11,
            12,
            9999,
            20,
            21,
            22,
            23,
            2,
        ]  # 4 reasoning tokens (incl </think>), 4 content + 1 EOS
        resp_tid = runner.offline_output_to_openai_response(
            request_id="req456",
            model=MODEL,
            prompt_token_ids=TOKENS,
            output_token_ids=out_ids,
            output_text=f"<think>chain</think>{TINY_REPLY}",
            finish_reason="stop",
            enable_thinking=True,
            reasoning_parser=ThinkEndIdParser(),
        )
        self.assertEqual(resp_tid["usage"]["completion_tokens_details"]["reasoning_tokens"], 4)

    def test_offline_vllm_persistent_workers_multi_chunk_single_init_and_crash_no_deadlock(self):
        """OfflineVLLMBackend initializes persistent workers ONCE across 3 chunks & fails cleanly on
        crash."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            q_path = root / "off_q.jsonl"
            r_path = root / "off_r.jsonl"
            init_log = root / "init_log.txt"
            rows = [make_row(f"off-{i:02d}", enable_thinking=False) for i in range(6)]
            q_bytes = "".join(
                json.dumps(r, separators=(",", ":"), sort_keys=True) + "\n" for r in rows
            ).encode("utf-8")
            q_path.write_bytes(q_bytes)
            cases = {
                r["id"]: runner.Case(
                    **r,
                    row_sha256=sha256(
                        (json.dumps(r, separators=(",", ":"), sort_keys=True) + "\n").encode()
                    ).hexdigest(),
                )
                for r in rows
            }

            manifest = {
                "schema": runner.SCHEMA,
                "runner": runner.RUNNER_VERSION,
                "backend": "offline-vllm",
                "queue_sha256": sha256(q_bytes).hexdigest(),
                "case_count": len(cases),
                "checkpoint": CHECKPOINT,
                "revision": REVISION,
                "served_model": MODEL,
                "endpoints": ["offline-vllm://gpu-pool-2"],
                "max_prompt_tokens": 10000,
                "max_completion_tokens": 10000,
                "wall_seconds": 60,
                "request_timeout_seconds": 10,
                "concurrency": 2,
                "structured_json": False,
            }
            backend = runner.OfflineVLLMBackend(
                snapshot_dir=SNAPSHOT_ROOT,
                model=MODEL,
                revision=REVISION,
                num_workers=2,
                _skip_vllm_check=True,
                _worker_target=_fake_offline_persistent_worker,
            )
            with (
                patch.dict(
                    os.environ,
                    {"TEST_OFFLINE_INIT_LOG": str(init_log), "CUDA_VISIBLE_DEVICES": "4,5"},
                ),
                r_path.open("a+b") as stream,
            ):
                receipt = runner.GroupCommitReplyLog(stream, manifest, cases, fsync_batch_size=4)
                tracker = runner.ThroughputTracker(len(cases))
                dl = runner.Deadline(
                    time.time_ns() + 30 * runner.NS, worker._boottime_ns() + 30 * runner.NS
                )
                # batch_size=2 across 6 cases -> 3 chunks, MUST init each of the 2 workers ONCE (2
                # lines total)!
                backend.run_cases(
                    list(cases.values()),
                    receipt,
                    tracker,
                    batch_size=2,
                    deadline=dl,
                    tokenizer_obj=FakeLocalTokenizer(TOKENS),
                )
                receipt.flush()

            inits = init_log.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(sorted(inits), ["init:0:4", "init:1:5"])
            replies, usage = load_tinygsm_replies_from_receipt(r_path)
            self.assertEqual(len(replies), 6)
            self.assertEqual(usage["scored"], 6)

            # Abrupt worker crash (os._exit(137)) MUST raise WorkerError cleanly without
            # deadlocking!
            r_crash = root / "off_crash.jsonl"
            crash_backend = runner.OfflineVLLMBackend(
                snapshot_dir=SNAPSHOT_ROOT,
                model=MODEL,
                revision=REVISION,
                num_workers=1,
                _skip_vllm_check=True,
                _worker_target=_fake_offline_crashing_worker,
            )
            with r_crash.open("a+b") as stream:
                receipt2 = runner.GroupCommitReplyLog(stream, manifest, cases, fsync_batch_size=4)
                tracker2 = runner.ThroughputTracker(len(cases))
                with self.assertRaisesRegex(runner.WorkerError, "exited unexpectedly"):
                    crash_backend.run_cases(
                        list(cases.values())[:2],
                        receipt2,
                        tracker2,
                        batch_size=2,
                        tokenizer_obj=FakeLocalTokenizer(TOKENS),
                    )

    def test_keepalive_slow_drip_peer_incomplete_body_and_invalid_endpoints(self):
        class SlowDripHandler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                if self.path == "/slow":
                    self.send_response(200)
                    self.send_header("Content-Length", "2")
                    self.end_headers()
                    self.wfile.write(b"{")
                    self.wfile.flush()
                    time.sleep(0.25)
                    with suppress(OSError):
                        self.wfile.write(b"}")
                elif self.path == "/drip_stall":
                    self.send_response(200)
                    self.send_header("Content-Length", "10")
                    self.end_headers()
                    self.wfile.write(b"{")
                    self.wfile.flush()
                    time.sleep(0.15)
                    try:
                        self.wfile.write(b'"')
                        self.wfile.flush()
                        time.sleep(0.50)
                    except OSError:
                        pass
                elif self.path == "/incomplete":
                    self.send_response(200)
                    self.send_header("Content-Length", "100")
                    self.end_headers()
                    self.wfile.write(b'{"a":1}')
                    self.wfile.flush()

        with HTTPServer(("127.0.0.1", 0), SlowDripHandler) as srv:
            srv.timeout = 1.0
            t = Thread(
                target=lambda: (srv.handle_request(), srv.handle_request(), srv.handle_request()),
                daemon=True,
            )
            t.start()
            try:
                url = f"http://127.0.0.1:{srv.server_port}"
                dl = runner.Deadline(
                    time.time_ns() + 2 * runner.NS, worker._boottime_ns() + 2 * runner.NS
                )
                with runner.KeepAliveClient(max_retries=0) as client:
                    with self.assertRaisesRegex(runner.TransportError, "deadline"):
                        client.request_json(url, "/slow", dl, 0.08, retry_transient=False)
                    t0 = time.monotonic()
                    with self.assertRaisesRegex(runner.TransportError, "deadline"):
                        client.request_json(url, "/drip_stall", dl, 0.20, retry_transient=False)
                    # Per-read socket timeout tightening must NOT overshoot to 0.35s!
                    self.assertLess(time.monotonic() - t0, 0.29)
                    with self.assertRaisesRegex(runner.TransportError, "incomplete|transport"):
                        client.request_json(url, "/incomplete", dl, 1.0, retry_transient=False)
            finally:
                t.join(timeout=2)

        for bad_ep in (
            "http://localhost:8000",
            "https://127.0.0.1:8000",
            "http://127.0.0.1:8000/v1",
        ):
            with self.assertRaises(runner.WorkerError):
                runner.parse_endpoints([bad_ep])
        with self.assertRaisesRegex(runner.WorkerError, "duplicate endpoint"):
            runner.parse_endpoints(["http://127.0.0.1:8000", "http://127.0.0.1:8000"])

    def test_200_plus_concurrent_requests_zero_socket_errors_and_local_tok_probe(self):
        """Exercise concurrency=200 across 240 requests + single /tokenize probe when max_model_len
        omitted."""
        with tempfile.TemporaryDirectory() as tmp:
            q_path = Path(tmp) / "q240.jsonl"
            r_path = Path(tmp) / "r240.jsonl"
            rows = [make_row(f"hi-{i:04d}", enable_thinking=False) for i in range(200)]
            q_bytes = "".join(
                json.dumps(r, separators=(",", ":"), sort_keys=True) + "\n" for r in rows
            ).encode("utf-8")
            q_path.write_bytes(q_bytes)

            def gen(_idx, body):
                return make_reply(body["request_id"], TINY_REPLY, completion=10, reasoning=0)

            # advertise_max_model_len=None forces exactly ONE /tokenize probe + parity check!
            with mock_vllm_servers(1, generate=gen, advertise_max_model_len=None) as (
                endpoints,
                observed,
                servers,
            ):
                args = runner.build_parser().parse_args(
                    [
                        "--queue",
                        str(q_path),
                        "--queue-sha256",
                        sha256(q_bytes).hexdigest(),
                        "--receipt",
                        str(r_path),
                        "--schema",
                        runner.SCHEMA,
                        "--checkpoint",
                        CHECKPOINT,
                        "--revision",
                        REVISION,
                        "--endpoint",
                        endpoints[0],
                        "--concurrency",
                        "200",
                        "--fsync-batch-size",
                        "64",
                        "--local-tokenizer",
                        "--max-prompt-tokens",
                        "100000",
                        "--max-completion-tokens",
                        "100000",
                        "--wall-seconds",
                        "30",
                        "--request-timeout-seconds",
                        "10",
                        "--progress-interval-seconds",
                        "0",
                    ]
                )
                summary = runner.run(args, tokenizer_obj=FakeLocalTokenizer(TOKENS))
                accepts = servers[0].accept_count

            self.assertEqual(summary["scored"], 200)
            self.assertEqual(summary["unusable"], 0)
            self.assertEqual(summary["tokenizer_mode"], "local_pinned")
            # Exactly 1 /tokenize pre-flight probe (not 200)!
            self.assertEqual(sum(1 for _, p, _ in observed if p == "/tokenize"), 1)
            self.assertLess(accepts, 200)

    def test_empty_queue_and_expired_wall_clock_resume(self):
        with tempfile.TemporaryDirectory() as tmp:
            q_path = Path(tmp) / "empty.jsonl"
            r_path = Path(tmp) / "empty.receipt.jsonl"
            q_path.write_bytes(b"")
            with mock_vllm_servers(1) as (endpoints, observed, _srvs):
                argv = [
                    "--queue",
                    str(q_path),
                    "--queue-sha256",
                    sha256(b"").hexdigest(),
                    "--receipt",
                    str(r_path),
                    "--schema",
                    runner.SCHEMA,
                    "--checkpoint",
                    CHECKPOINT,
                    "--revision",
                    REVISION,
                    "--endpoint",
                    endpoints[0],
                    "--concurrency",
                    "4",
                    "--max-prompt-tokens",
                    "16",
                    "--max-completion-tokens",
                    "32",
                    "--wall-seconds",
                    "10",
                    "--request-timeout-seconds",
                    "2",
                    "--progress-interval-seconds",
                    "0",
                ]
                self.assertEqual(runner.main(argv), 0)
                self.assertEqual(observed, [])

            # Non-empty queue with expired wall clock on resume does 0 HTTP calls.
            q2 = Path(tmp) / "exp.jsonl"
            r2 = Path(tmp) / "exp.receipt.jsonl"
            q2_bytes = (json.dumps(make_row("exp-1", enable_thinking=False)) + "\n").encode("utf-8")
            q2.write_bytes(q2_bytes)
            with mock_vllm_servers(1, unpinned=0) as (endpoints, observed, _srvs):
                argv2 = [
                    "--queue",
                    str(q2),
                    "--queue-sha256",
                    sha256(q2_bytes).hexdigest(),
                    "--receipt",
                    str(r2),
                    "--schema",
                    runner.SCHEMA,
                    "--checkpoint",
                    CHECKPOINT,
                    "--revision",
                    REVISION,
                    "--endpoint",
                    endpoints[0],
                    "--concurrency",
                    "2",
                    "--max-prompt-tokens",
                    "64",
                    "--max-completion-tokens",
                    "64",
                    "--wall-seconds",
                    "2",
                    "--request-timeout-seconds",
                    "2",
                    "--progress-interval-seconds",
                    "0",
                ]
                stderr = StringIO()
                with redirect_stderr(stderr):
                    self.assertEqual(runner.main(argv2), 1)
                header = json.loads(r2.read_bytes().splitlines()[0])
                observed.clear()
                with patch.object(
                    runner.time,
                    "time_ns",
                    return_value=header["started_at_unix_ns"] + 5 * runner.NS,
                ):
                    self.assertEqual(runner.main(argv2), 0)
                self.assertEqual(observed, [])


class ServeScriptTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_serve_script_syntax_and_dry_run_modes(self):
        chk = subprocess.run(
            ["bash", "-n", str(SERVE_SCRIPT)], capture_output=True, text=True, check=False
        )
        self.assertEqual(chk.returncode, 0, chk.stderr)

        # vLLM DP=4 dry-run
        vllm_dry = subprocess.run(
            [
                "bash",
                str(SERVE_SCRIPT),
                "--dry-run",
                "--skip-preflight",
                "--engine",
                "vllm",
                "--snapshot-dir",
                SNAPSHOT_ROOT,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(vllm_dry.returncode, 0, vllm_dry.stderr)
        self.assertIn("--data-parallel-size 4", vllm_dry.stdout)
        self.assertIn("--api-server-count 4", vllm_dry.stdout)
        self.assertIn("--language-model-only", vllm_dry.stdout)
        self.assertIn("--reasoning-parser qwen4", vllm_dry.stdout)
        self.assertIn("dp_shared_memory", vllm_dry.stdout)
        self.assertIn("--speculative-config", vllm_dry.stdout)

        # SGLang dry-run
        sg_dry = subprocess.run(
            [
                "bash",
                str(SERVE_SCRIPT),
                "--dry-run",
                "--skip-preflight",
                "--engine",
                "sglang",
                "--snapshot-dir",
                SNAPSHOT_ROOT,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(sg_dry.returncode, 0, sg_dry.stderr)
        self.assertIn("sglang.launch_server", sg_dry.stdout)
        self.assertIn("--ple-offload-embedding", sg_dry.stdout)
        self.assertIn("--qsa-indexer-dtype fp8_e4m3", sg_dry.stdout)
        self.assertIn("--speculative-algorithm NEXTN", sg_dry.stdout)

        # Multi-replica dry-run
        mr_dry = subprocess.run(
            [
                "bash",
                str(SERVE_SCRIPT),
                "--dry-run",
                "--skip-preflight",
                "--multi-replica",
                "--snapshot-dir",
                SNAPSHOT_ROOT,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(mr_dry.returncode, 0, mr_dry.stderr)
        self.assertIn("Replica 3 (CUDA_VISIBLE_DEVICES=3", mr_dry.stdout)

        # Unpinned snapshot path must be rejected!
        bad_snap = subprocess.run(
            [
                "bash",
                str(SERVE_SCRIPT),
                "--dry-run",
                "--skip-preflight",
                "--snapshot-dir",
                "/models/unpinned",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(bad_snap.returncode, 0)
        self.assertIn("/snapshots/<40-hex-revision>", bad_snap.stderr)

        # --dflash2-model with --engine vllm and invalid numeric args must be rejected!
        bad_df = subprocess.run(
            [
                "bash",
                str(SERVE_SCRIPT),
                "--dry-run",
                "--skip-preflight",
                "--engine",
                "vllm",
                "--dflash2-model",
                "/m",
                "--snapshot-dir",
                SNAPSHOT_ROOT,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(bad_df.returncode, 0)
        bad_dp = subprocess.run(
            [
                "bash",
                str(SERVE_SCRIPT),
                "--dry-run",
                "--skip-preflight",
                "--dp-size",
                "0",
                "--snapshot-dir",
                SNAPSHOT_ROOT,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(bad_dp.returncode, 0)

        # Multi-replica must respect outer CUDA_VISIBLE_DEVICES!
        env_gpus = dict(os.environ, CUDA_VISIBLE_DEVICES="4,5,6,7")
        mr_env = subprocess.run(
            [
                "bash",
                str(SERVE_SCRIPT),
                "--dry-run",
                "--skip-preflight",
                "--multi-replica",
                "--snapshot-dir",
                SNAPSHOT_ROOT,
            ],
            env=env_gpus,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(mr_env.returncode, 0, mr_env.stderr)
        self.assertIn("Replica 0 (CUDA_VISIBLE_DEVICES=4", mr_env.stdout)
        self.assertIn("Replica 3 (CUDA_VISIBLE_DEVICES=7", mr_env.stdout)

        # Mocked preflight_checks: handle [N/A] power limit without bash syntax error & detect low
        # VRAM!
        fake_bin = self.root / "fake_bin"
        fake_bin.mkdir()
        smi = fake_bin / "nvidia-smi"
        smi.write_text(
            '#!/usr/bin/env bash\nfor i in 0 1 2 3; do echo "$i, NVIDIA H100 PCIe, 81559, [N/A]"; '
            "done\n",
            encoding="utf-8",
        )
        smi.chmod(0o755)
        fake_df = fake_bin / "df"
        fake_df.write_text(
            '#!/usr/bin/env bash\nif [[ "$*" == *"--output=avail"* ]]; then echo "Avail"; echo '
            '"64G"; else echo "tmpfs 64G 0 64G 0% /dev/shm"; fi\n',
            encoding="utf-8",
        )
        fake_df.chmod(0o755)
        fake_awk = fake_bin / "awk"
        fake_awk.write_text(
            '#!/usr/bin/env bash\nif [[ "$*" == *"/proc/meminfo"* ]]; then echo "128"; else exec '
            '/usr/bin/awk "$@"; fi\n',
            encoding="utf-8",
        )
        fake_awk.chmod(0o755)
        env_pf = dict(os.environ, PATH=f"{fake_bin}:{os.environ['PATH']}")
        pf_ok = subprocess.run(
            ["bash", str(SERVE_SCRIPT), "--dry-run", "--snapshot-dir", SNAPSHOT_ROOT],
            env=env_pf,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(pf_ok.returncode, 0, pf_ok.stderr)
        self.assertNotIn("syntax error", pf_ok.stderr)
        self.assertIn("H100 PCIe", pf_ok.stdout)
        self.assertIn("Pre-Flight Passed", pf_ok.stdout)

        # Low-VRAM GPU (e.g. 24GB 4090) must fail preflight!
        smi.write_text(
            '#!/usr/bin/env bash\nfor i in 0 1 2 3; do echo "$i, NVIDIA GeForce RTX 4090, 24564, '
            '450"; done\n',
            encoding="utf-8",
        )
        pf_low = subprocess.run(
            ["bash", str(SERVE_SCRIPT), "--dry-run", "--snapshot-dir", SNAPSHOT_ROOT],
            env=env_pf,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(pf_low.returncode, 0)
        self.assertIn("76000 MiB required", pf_low.stderr)


class RCPOptimizationSuiteTests(unittest.TestCase):
    def setUp(self):
        p = patch("os.fsync", lambda _fd: None)
        p.start()
        self.addCleanup(p.stop)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.queue = self.root / "queue.jsonl"
        self.receipt = self.root / "receipt.jsonl"

    def write_queue(self, rows: list[dict]) -> str:
        raw = "".join(
            json.dumps(r, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n"
            for r in rows
        ).encode("utf-8")
        self.queue.write_bytes(raw)
        return sha256(raw).hexdigest()

    def build_argv(
        self,
        endpoints: list[str],
        *,
        concurrency: int = 8,
        wall: int = 30,
        timeout: int = 5,
        extra: list[str] | None = None,
    ) -> list[str]:
        q_sha = sha256(self.queue.read_bytes()).hexdigest()
        argv = [
            "--queue",
            str(self.queue),
            "--queue-sha256",
            q_sha,
            "--receipt",
            str(self.receipt),
            "--schema",
            runner.SCHEMA,
            "--checkpoint",
            CHECKPOINT,
            "--revision",
            REVISION,
            "--concurrency",
            str(concurrency),
            "--fsync-batch-size",
            "4",
            "--max-prompt-tokens",
            "100000",
            "--max-completion-tokens",
            "100000",
            "--wall-seconds",
            str(wall),
            "--request-timeout-seconds",
            str(timeout),
            "--progress-interval-seconds",
            "0",
        ]
        for ep in endpoints:
            argv.extend(["--endpoint", ep])
        if extra:
            argv.extend(extra)
        return argv

    def test_zero_torch_and_zero_pyarrow_imports_and_reexports(self):
        """qwen_fast_runner imports zero torch/pyarrow/datasets; _qwen_emit_worker imports zero
        torch."""
        env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
        p_runner = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; import scripts.data_audit.qwen_fast_runner; "
                    "assert 'torch' not in sys.modules, 'torch leaked'; "
                    "assert 'pyarrow' not in sys.modules, 'pyarrow leaked'; "
                    "assert 'datasets' not in sys.modules, 'datasets leaked'"
                ),
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(p_runner.returncode, 0, p_runner.stderr)

        p_worker = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; import scripts.data_audit._qwen_emit_worker; "
                    "assert 'torch' not in sys.modules, 'torch leaked into emit worker'"
                ),
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(p_worker.returncode, 0, p_worker.stderr)

        from scripts.data_audit import _qwen_snapshot_config as snap_cfg
        from scripts.data_audit import reviewed_sft_clean

        self.assertEqual(
            reviewed_sft_clean.REFERENCE_PRE_RUN_ACTIVE_PARAMS_QWEN4_35B_A3B,
            snap_cfg.REFERENCE_PRE_RUN_ACTIVE_PARAMS_QWEN4_35B_A3B,
        )
        self.assertIs(
            reviewed_sft_clean.load_active_params_from_snapshot_config,
            snap_cfg.load_active_params_from_snapshot_config,
        )

    def test_cross_node_resume_rejected_by_default_and_reanchored_with_flag(self):
        """Different boot_id is rejected by default, allowed with --allow-cross-node-resume + wall
        re-anchor."""
        rows = [make_row(f"cn-{i}", enable_thinking=False) for i in range(6)]
        self.write_queue(rows)

        # First partial run: complete 2 cases then stop by failing on cn-2? Easier: run with 6
        # cases,
        # rewrite reply log header boot_id to another UUID and huge started_at_boottime_ns
        # (simulating
        # older node).
        with mock_vllm_servers(1) as (endpoints, _obs, _srvs):
            # Run 2 cases via partial reply log by truncating after first 2 completes
            argv_base = self.build_argv(endpoints, concurrency=1, wall=60, timeout=5)
            rc = runner.main(argv_base)
            self.assertEqual(rc, 0)

        lines = [json.loads(ln) for ln in self.receipt.read_bytes().splitlines() if ln.strip()]
        # Keep header + first 2 submit/complete pairs (leaving 4 cases unfinished!)
        header = dict(lines[0])
        other_uuid = "11111111-2222-3333-4444-555555555555"
        header["boot_id"] = other_uuid
        # Set started_at_boottime_ns far above current host's boottime to prove re-anchoring avoids
        # instant expiry!
        header["started_at_boottime_ns"] = worker._boottime_ns() + 10_000_000 * runner.NS
        kept = [header] + lines[1:5]
        self.receipt.write_bytes("".join(worker._json(r) + "\n" for r in kept).encode("utf-8"))

        # 1. Default (without --allow-cross-node-resume) rejects another boot_id;
        #    bind a dedicated server on the exact port recorded in header["endpoints"][0].
        orig_port = int(header["endpoints"][0].rsplit(":", 1)[1])

        def _make_fixed_port_server():
            class H(BaseHTTPRequestHandler):
                def log_message(self, *_a):
                    pass

                def _send(self, code, payload):
                    body = json.dumps(payload).encode("utf-8")
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

                def do_GET(self):
                    if self.path == "/v1/models":
                        self._send(
                            200,
                            {"data": [{"id": MODEL, "root": SNAPSHOT_ROOT, "max_model_len": 4096}]},
                        )
                    else:
                        self._send(404, {})

                def do_POST(self):
                    raw = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                    body = json.loads(raw)
                    if self.path == "/tokenize":
                        self._send(
                            200,
                            {"tokens": list(TOKENS), "count": len(TOKENS), "max_model_len": 4096},
                        )
                    elif self.path == "/v1/chat/completions":
                        self._send(
                            200,
                            make_reply(body["request_id"], TINY_REPLY, completion=8, reasoning=0),
                        )
                    else:
                        self._send(404, {})

            srv = ThreadingHTTPServer(("127.0.0.1", orig_port), H)
            t = Thread(target=srv.serve_forever, daemon=True)
            t.start()
            return srv

        srv = _make_fixed_port_server()
        try:
            ep_list = [f"http://127.0.0.1:{orig_port}"]
            args_no_flag = runner.build_parser().parse_args(
                self.build_argv(ep_list, concurrency=1, wall=60, timeout=5)
            )
            with self.assertRaisesRegex(runner.WorkerError, "cannot resume on another boot"):
                runner.run(args_no_flag)

            # 2. Invalid non-UUID boot_id MUST still be rejected even with
            # --allow-cross-node-resume!
            bad_header = dict(header, boot_id="not-a-valid-uuid")
            self.receipt.write_bytes(
                "".join(worker._json(r) + "\n" for r in ([bad_header] + lines[1:5])).encode("utf-8")
            )
            args_with_flag = runner.build_parser().parse_args(
                self.build_argv(
                    ep_list, concurrency=1, wall=60, timeout=5, extra=["--allow-cross-node-resume"]
                )
            )
            with self.assertRaisesRegex(runner.WorkerError, "invalid for cross-node resume"):
                runner.run(args_with_flag)

            # 3. Valid UUID boot_id WITH --allow-cross-node-resume succeeds & finishes remaining 4
            # cases!
            self.receipt.write_bytes("".join(worker._json(r) + "\n" for r in kept).encode("utf-8"))
            tel_path = self.root / "cn_telemetry.json"
            args_ok = runner.build_parser().parse_args(
                self.build_argv(
                    ep_list,
                    concurrency=1,
                    wall=60,
                    timeout=5,
                    extra=["--allow-cross-node-resume", "--telemetry-out", str(tel_path)],
                )
            )
            summary = runner.run(args_ok)
            self.assertTrue(summary["cross_node_resumed"])
            self.assertEqual(summary["resumed_finished_cases"], 2)
            self.assertEqual(summary["scored"], 4)
            self.assertEqual(summary["remaining_unfinished_cases"], 0)
            self.assertFalse(summary["drained_early"])
        finally:
            srv.shutdown()
            srv.server_close()

    def test_lock_wait_seconds_retry_acquires_after_release(self):
        """--lock-wait-seconds retries flock(LOCK_EX|LOCK_NB) until the holder releases."""
        rows = [make_row("lk-0", enable_thinking=False)]
        self.write_queue(rows)
        self.receipt.write_bytes(b"")

        holder = self.receipt.open("a+b")
        fcntl.flock(holder.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            with mock_vllm_servers(1) as (endpoints, _obs, _srvs):
                # lock_wait_seconds=0 fails immediately with BlockingIOError
                args_zero = runner.build_parser().parse_args(
                    self.build_argv(endpoints, concurrency=1, extra=["--lock-wait-seconds", "0"])
                )
                with self.assertRaises(BlockingIOError):
                    runner.run(args_zero)

                # Release lock from background thread after 0.3s; runner with --lock-wait-seconds
                # 3.0 must succeed!
                def _release_later():
                    time.sleep(0.08)
                    fcntl.flock(holder.fileno(), fcntl.LOCK_UN)
                    holder.close()

                t = Thread(target=_release_later, daemon=True)
                t.start()
                err_buf = StringIO()
                with redirect_stderr(err_buf):
                    rc = runner.main(
                        self.build_argv(
                            endpoints, concurrency=1, extra=["--lock-wait-seconds", "3.0"]
                        )
                    )
                t.join(timeout=2.0)
                self.assertEqual(rc, 0)
                self.assertIn("waiting up to 3.0s", err_buf.getvalue())
        finally:
            if not holder.closed:
                holder.close()

    def test_sigterm_graceful_drain_exit_143_seal_and_require_complete_exit_2(self):
        """SIGTERM drains within --graceful-drain-seconds without hanging, exits 143, and
        --require-complete exits 2 on deadline."""
        rows = [make_row(f"dr-{i}", enable_thinking=False) for i in range(12)]
        self.write_queue(rows)
        release_slow = Event()
        started_slow = Event()
        fast_done = 0
        mu = Lock()

        def gen(_idx, body):
            nonlocal fast_done
            with mu:
                cur = fast_done
                fast_done += 1
            if cur < 2:
                return make_reply(body["request_id"], TINY_REPLY, completion=8, reasoning=0)
            started_slow.set()
            release_slow.wait(timeout=8.0)
            return make_reply(body["request_id"], TINY_REPLY, completion=8, reasoning=0)

        tel_drain = self.root / "drain_tel.json"
        with mock_vllm_servers(1, generate=gen) as (endpoints, _obs, _srvs):

            def _send_sigterm():
                started_slow.wait(timeout=5.0)
                time.sleep(0.02)
                os.kill(os.getpid(), signal.SIGTERM)

            sig_thread = Thread(target=_send_sigterm, daemon=True)
            sig_thread.start()
            t0 = time.monotonic()
            rc = runner.main(
                self.build_argv(
                    endpoints,
                    concurrency=4,
                    wall=30,
                    timeout=10,
                    extra=[
                        "--graceful-drain-seconds",
                        "0.15",
                        "--require-complete",
                        "--telemetry-out",
                        str(tel_drain),
                    ],
                )
            )
            elapsed = time.monotonic() - t0
            release_slow.set()
            sig_thread.join(timeout=2.0)

        # Must exit 143 quickly (NOT hang for 8s waiting for ThreadPoolExecutor shutdown!)
        self.assertEqual(rc, 143)
        self.assertLess(elapsed, 3.0)
        tel = json.loads(tel_drain.read_text(encoding="utf-8"))
        self.assertTrue(tel["drained_early"])
        self.assertGreater(tel["remaining_unfinished_cases"], 0)

        # --require-complete returns exit code 2 when wall deadline expires (not drained early)
        receipt_dl = self.root / "receipt_dl.jsonl"
        tel_dl = self.root / "tel_dl.json"
        dl_release = Event()

        def slow_gen(_idx, body):
            dl_release.wait(timeout=4.0)
            return make_reply(body["request_id"], TINY_REPLY, completion=8, reasoning=0)

        with mock_vllm_servers(1, generate=slow_gen) as (endpoints, _obs, _srvs):
            argv_dl = self.build_argv(
                endpoints,
                concurrency=2,
                wall=1,
                timeout=1,
                extra=["--require-complete", "--telemetry-out", str(tel_dl)],
            )
            argv_dl[argv_dl.index("--receipt") + 1] = str(receipt_dl)
            rc_dl = runner.main(argv_dl)
            dl_release.set()

        self.assertEqual(rc_dl, 2)
        dl_summary = json.loads(tel_dl.read_text(encoding="utf-8"))
        self.assertFalse(dl_summary["drained_early"])
        self.assertGreater(dl_summary["remaining_unfinished_cases"], 0)

    def test_two_lock_group_commit_receipt_stress_oserror_and_seal(self):
        """Two-lock GroupCommitReceipt handles concurrent writes monotonically, propagates OSError,
        and seals cleanly."""
        n_cases = 64
        rows = [make_row(f"st-{i}", enable_thinking=False) for i in range(n_cases)]
        q_sha = self.write_queue(rows)
        args = runner.build_parser().parse_args(self.build_argv(["http://127.0.0.1:8000"]))
        cases = worker._load_queue(args)
        manifest = {"schema": runner.SCHEMA, "queue_sha256": q_sha, "case_count": n_cases}

        r_path = self.root / "stress_receipt.jsonl"
        with r_path.open("a+b") as stream:
            rec = runner.GroupCommitReplyLog(
                stream, manifest, cases, fsync_batch_size=8, fsync_interval_seconds=0.02
            )
            submits = [
                {
                    "event": "submit",
                    **rec.identity(c),
                    "endpoint": "http://127.0.0.1:8000",
                    "reserved_prompt_tokens": 5,
                    "reserved_completion_tokens": c.max_completion_tokens,
                    "prompt_tokens_sha256": worker._digest(TOKENS),
                }
                for c in cases.values()
            ]
            self.assertTrue(rec.append_and_flush(submits))

            errors: list[BaseException] = []

            def _worker_complete(subset):
                try:
                    for c in subset:
                        rec.append_complete(
                            {
                                "event": "complete",
                                **rec.identity(c),
                                "status": "abstained",
                                "reason": "abstain",
                                "score": None,
                                "usage": {
                                    "prompt_tokens": 5,
                                    "completion_tokens": 2,
                                    "reasoning_tokens": 0,
                                },
                            }
                        )
                        time.sleep(0.001)
                except BaseException as exc:  # noqa: BLE001
                    errors.append(exc)

            case_list = list(cases.values())
            threads = [Thread(target=_worker_complete, args=(case_list[i::8],)) for i in range(8)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10.0)
            self.assertEqual(errors, [])
            rec.flush()
            rec.seal()

        # Verify strict monotonic at_unix_ns and clean replay on reopened reply log
        recs = [json.loads(ln) for ln in r_path.read_bytes().splitlines() if ln.strip()]
        ts = [r["at_unix_ns"] for r in recs]
        self.assertEqual(ts, sorted(ts))
        self.assertEqual(sum(1 for r in recs if r["event"] == "complete"), n_cases)

        # Late append_complete after seal + closed stream MUST silently no-op (zero closed-fd
        # ValueError)
        c0 = case_list[0]
        rec.append_complete(
            {"event": "complete", **rec.identity(c0), **worker._unusable("transport")}
        )
        self.assertFalse(
            rec.append_and_flush(
                [{"event": "skip", **rec.identity(c0), **worker._unusable("prompt_cap")}]
            )
        )

        # OSError propagation on failing stream
        r_err = self.root / "err_receipt.jsonl"
        with r_err.open("a+b") as real_stream:
            rec_err = runner.GroupCommitReplyLog(real_stream, manifest, cases, fsync_batch_size=1)

            class FailingStream:
                def write(self, _data):
                    raise OSError("ENOSPC simulated")

                def flush(self):
                    pass

                def fileno(self):
                    return real_stream.fileno()

            rec_err.stream = FailingStream()
            with self.assertRaises(OSError):
                rec_err.append_complete(
                    {"event": "complete", **rec_err.identity(c0), **worker._unusable("transport")}
                )
            self.assertTrue(rec_err._io_failed)
            self.assertTrue(rec_err.stopped.is_set())

    def test_batched_local_tokenization_and_uint32_array_cache_parity(self):
        """LocalTokenizerAdapter.tokenize_cases_batch matches single-case parity and falls back
        cleanly on broken batch."""
        rows = [make_row(f"bt-{i}", enable_thinking=(i % 2 == 0)) for i in range(10)]
        self.write_queue(rows)

        class BatchCapableTok:
            def __init__(self):
                self.batch_calls = 0
                self.single_calls = 0

            def _encode_one(self, prompt: str, enable_thinking: bool) -> list[int]:
                base = 200 if enable_thinking else 100
                return [base + (ord(ch) % 50) for ch in prompt[:12]]

            def apply_chat_template(
                self, messages, *, tokenize=True, add_generation_prompt=True, enable_thinking=True
            ):
                if messages and isinstance(messages[0], list):
                    self.batch_calls += 1
                    return [
                        self._encode_one(conv[0]["content"], enable_thinking) for conv in messages
                    ]
                self.single_calls += 1
                return self._encode_one(messages[0]["content"], enable_thinking)

        batch_tok = BatchCapableTok()

        def mock_tok(_idx, body):
            et = body["chat_template_kwargs"]["enable_thinking"]
            toks = batch_tok._encode_one(body["messages"][0]["content"], et)
            return {"tokens": toks, "count": len(toks), "max_model_len": 4096}

        def mock_gen(_idx, body):
            et = body["chat_template_kwargs"]["enable_thinking"]
            toks = batch_tok._encode_one(body["messages"][0]["content"], et)
            return make_reply(
                body["request_id"], TINY_REPLY, prompt=toks, completion=10, reasoning=0
            )

        with mock_vllm_servers(
            1, tokenize=mock_tok, generate=mock_gen, advertise_max_model_len=4096
        ) as (
            endpoints,
            observed,
            _srvs,
        ):
            args = runner.build_parser().parse_args(
                self.build_argv(endpoints, concurrency=4, extra=["--local-tokenizer"])
            )
            summary = runner.run(args, tokenizer_obj=batch_tok)
            self.assertEqual(summary["tokenizer_mode"], "local_pinned")
            self.assertEqual(summary["scored"], 10)
            self.assertEqual(summary["remaining_unfinished_cases"], 0)
            self.assertGreaterEqual(batch_tok.batch_calls, 2)
            # Only 2 remote /tokenize probes (1 per enable_thinking mode), not 10!
            self.assertEqual(sum(1 for _, p, _ in observed if p == "/tokenize"), 2)

        # Broken batch tokenizer (pads batch incorrectly) must fall back cleanly to single-case
        # tokenize_case
        class BrokenBatchTok(BatchCapableTok):
            def apply_chat_template(
                self, messages, *, tokenize=True, add_generation_prompt=True, enable_thinking=True
            ):
                if messages and isinstance(messages[0], list):
                    return [[999, 999] for _ in messages]
                return super().apply_chat_template(
                    messages,
                    tokenize=tokenize,
                    add_generation_prompt=add_generation_prompt,
                    enable_thinking=enable_thinking,
                )

        broken_tok = BrokenBatchTok()
        r2 = self.root / "batch_fallback_receipt.jsonl"
        with mock_vllm_servers(
            1, tokenize=mock_tok, generate=mock_gen, advertise_max_model_len=4096
        ) as (
            endpoints,
            _obs,
            _srvs,
        ):
            argv2 = self.build_argv(endpoints, concurrency=4, extra=["--local-tokenizer"])
            argv2[argv2.index("--receipt") + 1] = str(r2)
            args2 = runner.build_parser().parse_args(argv2)
            summary2 = runner.run(args2, tokenizer_obj=broken_tok)
            self.assertEqual(summary2["scored"], 10)
            self.assertGreaterEqual(broken_tok.single_calls, 10)

    def test_serve_script_h200_engram_cgroup_v2_cuda_visible_and_pipeline_syntax(self):
        """Test H200 --engram-mode auto/gpu/cpu, reclaimable cgroup v2, CUDA_VISIBLE_DEVICES,
        caches, and bash -n."""
        chk = subprocess.run(
            ["bash", "-n", str(SERVE_SCRIPT)],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(chk.returncode, 0, chk.stderr)

        # 1. Explicit --engram-mode gpu --skip-preflight --dry-run resolves gpu + 512/32768 + local
        # caches
        cache_dir = self.root / "nvme_cache"
        env_clean = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
        env_clean["LOCAL_CACHE_ROOT"] = str(cache_dir)
        gpu_dry = subprocess.run(
            [
                "bash",
                str(SERVE_SCRIPT),
                "--engram-mode",
                "gpu",
                "--dry-run",
                "--skip-preflight",
                "--snapshot-dir",
                SNAPSHOT_ROOT,
            ],
            env=env_clean,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(gpu_dry.returncode, 0, gpu_dry.stderr)
        self.assertIn('{"cpu_offload":false}', gpu_dry.stdout.replace("\\", ""))
        self.assertIn("--max-num-seqs 512", gpu_dry.stdout)
        self.assertIn("--max-num-batched-tokens 32768", gpu_dry.stdout)
        self.assertIn(f"DG_JIT_CACHE_DIR={cache_dir}/deepgemm", gpu_dry.stdout)
        self.assertIn(f"CUDA_CACHE_PATH={cache_dir}/cuda", gpu_dry.stdout)

        # SGLang in GPU engram mode emits --no-ple-offload-embedding
        sg_gpu = subprocess.run(
            [
                "bash",
                str(SERVE_SCRIPT),
                "--engine",
                "sglang",
                "--engram-mode",
                "gpu",
                "--dry-run",
                "--skip-preflight",
                "--snapshot-dir",
                SNAPSHOT_ROOT,
            ],
            env=env_clean,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(sg_gpu.returncode, 0, sg_gpu.stderr)
        self.assertIn("--no-ple-offload-embedding", sg_gpu.stdout)

        # 2. CUDA_VISIBLE_DEVICES="" / "void" / "NoDevFiles" / "none" / insufficient count MUST fail
        # fast!
        for bad_cvd in ("", "void", "NoDevFiles", "none", "0,1"):
            bad_env = dict(env_clean, CUDA_VISIBLE_DEVICES=bad_cvd)
            res = subprocess.run(
                [
                    "bash",
                    str(SERVE_SCRIPT),
                    "--dry-run",
                    "--skip-preflight",
                    "--snapshot-dir",
                    SNAPSHOT_ROOT,
                ],
                env=bad_env,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(
                res.returncode, 0, f"expected failure for CUDA_VISIBLE_DEVICES={bad_cvd!r}"
            )

        # 3. Mocked H200 (>=120,000 MiB) + reclaimable-aware cgroup v2 + CUDA_VISIBLE_DEVICES -i
        # forwarding
        fake_bin = self.root / "fake_bin_rcp"
        fake_bin.mkdir()
        smi_log = self.root / "smi_args.log"
        smi = fake_bin / "nvidia-smi"
        smi.write_text(
            f'#!/usr/bin/env bash\necho "$*" >> "{smi_log}"\n'
            'for i in 0 1 2 3; do echo "$i, NVIDIA H200, 143771, 700"; done\n',
            encoding="utf-8",
        )
        smi.chmod(0o755)
        fake_df = fake_bin / "df"
        fake_df.write_text(
            '#!/usr/bin/env bash\nif [[ "$*" == *"--output=avail"* ]]; then echo "Avail"; echo '
            '"8G"; else echo "tmpfs 8G 0 8G 0% /dev/shm"; fi\n',
            encoding="utf-8",
        )
        fake_df.chmod(0o755)
        fake_awk = fake_bin / "awk"
        fake_awk.write_text(
            '#!/usr/bin/env bash\nif [[ "$*" == *"/proc/meminfo"* ]]; then echo "256"; else exec '
            '/usr/bin/awk "$@"; fi\n',
            encoding="utf-8",
        )
        fake_awk.chmod(0o755)

        cg_root = self.root / "cgroup_v2"
        cg_root.mkdir()
        gib = 1024**3
        # memory.max = 64 GiB, memory.current = 56 GiB, file = 40 GiB, shmem = 4 GiB
        # -> reclaimable = 36 GiB, active_used = 20 GiB, cgroup_avail = 44 GiB!
        (cg_root / "memory.max").write_text(f"{64 * gib}\n", encoding="utf-8")
        (cg_root / "memory.current").write_text(f"{56 * gib}\n", encoding="utf-8")
        (cg_root / "memory.stat").write_text(
            f"file {40 * gib}\nshmem {4 * gib}\n", encoding="utf-8"
        )

        env_h200 = dict(
            env_clean,
            PATH=f"{fake_bin}:{os.environ['PATH']}",
            CGROUP_ROOT=str(cg_root),
            CUDA_VISIBLE_DEVICES="4,5,6,7",
        )
        h200_res = subprocess.run(
            [
                "bash",
                str(SERVE_SCRIPT),
                "--engram-mode",
                "auto",
                "--dry-run",
                "--snapshot-dir",
                SNAPSHOT_ROOT,
            ],
            env=env_h200,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(h200_res.returncode, 0, h200_res.stderr)
        self.assertIn("Resolved Engram mode: gpu", h200_res.stdout)
        self.assertIn("Cgroup reclaimable-aware available RAM: 44 GiB", h200_res.stdout)
        self.assertIn('{"cpu_offload":false}', h200_res.stdout.replace("\\", ""))
        self.assertIn("--max-num-seqs 512", h200_res.stdout)
        self.assertIn("--max-num-batched-tokens 32768", h200_res.stdout)
        self.assertIn("-i 4,5,6,7", smi_log.read_text(encoding="utf-8"))

        # Explicit --max-num-seqs / --max-num-batched-tokens are NOT overridden on H200
        h200_ovr = subprocess.run(
            [
                "bash",
                str(SERVE_SCRIPT),
                "--engram-mode",
                "auto",
                "--max-num-seqs",
                "384",
                "--max-num-batched-tokens",
                "24576",
                "--dry-run",
                "--snapshot-dir",
                SNAPSHOT_ROOT,
            ],
            env=env_h200,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(h200_ovr.returncode, 0, h200_ovr.stderr)
        self.assertIn("--max-num-seqs 384", h200_ovr.stdout)
        self.assertIn("--max-num-batched-tokens 24576", h200_ovr.stdout)

        # Low reclaimable cgroup v2 RAM (12 GiB avail < 24 GiB gpu hard min) MUST fail even when
        # host has 256 GiB!
        (cg_root / "memory.stat").write_text(f"file {8 * gib}\nshmem {4 * gib}\n", encoding="utf-8")
        low_cg = subprocess.run(
            [
                "bash",
                str(SERVE_SCRIPT),
                "--engram-mode",
                "auto",
                "--dry-run",
                "--snapshot-dir",
                SNAPSHOT_ROOT,
            ],
            env=env_h200,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(low_cg.returncode, 0)
        self.assertIn("Available RAM (12 GiB) < 24 GiB", low_cg.stderr)

        # 4. Mocked H100 (81559 MiB) resolves cpu -> 8 GiB /dev/shm fails with --large-shm hint!
        (cg_root / "memory.stat").write_text(
            f"file {40 * gib}\nshmem {4 * gib}\n", encoding="utf-8"
        )
        smi.write_text(
            '#!/usr/bin/env bash\nfor i in 0 1 2 3; do echo "$i, NVIDIA H100 80GB HBM3, 81559, '
            '700"; done\n',
            encoding="utf-8",
        )
        h100_shm_fail = subprocess.run(
            [
                "bash",
                str(SERVE_SCRIPT),
                "--engram-mode",
                "auto",
                "--dry-run",
                "--snapshot-dir",
                SNAPSHOT_ROOT,
            ],
            env=env_h200,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(h100_shm_fail.returncode, 0)
        self.assertIn("Resolved Engram mode: cpu", h100_shm_fail.stdout)
        self.assertIn("--shm-size=32g", h100_shm_fail.stderr)

    def test_subprocess_sigterm_graceful_drain_no_atexit_hang_and_remote_tokenize_straggler(self):
        """Real subprocess SIGTERM drains without hanging in atexit._python_exit (both
        /v1/chat/completions & /tokenize)."""
        rows = [make_row(f"sub-{i}", enable_thinking=False) for i in range(6)]
        self.write_queue(rows)

        # 1. Hung /v1/chat/completions in real subprocess must exit 143 within ~0.5-3.0s (NOT hang
        # 15s!)
        gen_started = Event()
        gen_release = Event()

        def hung_gen(_idx, body):
            gen_started.set()
            gen_release.wait(timeout=12.0)
            return make_reply(body["request_id"], TINY_REPLY, completion=8, reasoning=0)

        tel_sub = self.root / "sub_drain_tel.json"
        rec_sub = self.root / "sub_drain_receipt.jsonl"
        with mock_vllm_servers(1, generate=hung_gen) as (endpoints, _obs, _srvs):
            argv = self.build_argv(
                endpoints,
                concurrency=2,
                wall=30,
                timeout=15,
                extra=[
                    "--graceful-drain-seconds",
                    "0.15",
                    "--require-complete",
                    "--telemetry-out",
                    str(tel_sub),
                ],
            )
            argv[argv.index("--receipt") + 1] = str(rec_sub)
            proc = subprocess.Popen(
                [sys.executable, "-m", "scripts.data_audit.qwen_fast_runner", *argv],
                cwd=str(REPO_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            self.assertTrue(
                gen_started.wait(timeout=8.0), "subprocess never reached /v1/chat/completions"
            )
            time.sleep(0.05)
            t0 = time.monotonic()
            proc.send_signal(signal.SIGTERM)
            try:
                _out, err = proc.communicate(timeout=4.0)
            finally:
                gen_release.set()
            elapsed = time.monotonic() - t0
            self.assertEqual(proc.returncode, 143, f"expected rc=143, got {proc.returncode}: {err}")
            self.assertLess(elapsed, 4.0)

        tel = json.loads(tel_sub.read_text(encoding="utf-8"))
        self.assertTrue(tel["drained_early"])
        self.assertGreater(tel["remaining_unfinished_cases"], 0)

        # 2. Hung remote /tokenize sibling future on SIGTERM must NOT block in
        # tok_pool.shutdown(wait=True)
        tok_started = Event()
        tok_release = Event()
        tok_count = 0
        tok_mu = Lock()

        def mixed_tok(_idx, body):
            nonlocal tok_count
            with tok_mu:
                n = tok_count
                tok_count += 1
            if n == 0:
                # Raise error after brief pause while sibling is hung
                tok_started.wait(timeout=5.0)
                time.sleep(0.05)
                raise RuntimeError("trigger transport error on sibling")
            tok_started.set()
            tok_release.wait(timeout=12.0)
            return {"tokens": [1, 2, 3, 4], "count": 4, "max_model_len": 4096}

        tel_tok = self.root / "tok_drain_tel.json"
        rec_tok = self.root / "tok_drain_receipt.jsonl"
        with mock_vllm_servers(1, tokenize=mixed_tok) as (endpoints, _obs, _srvs):
            argv_tok = self.build_argv(
                endpoints,
                concurrency=2,
                wall=30,
                timeout=15,
                extra=[
                    "--graceful-drain-seconds",
                    "0.15",
                    "--max-retries",
                    "0",
                    "--telemetry-out",
                    str(tel_tok),
                ],
            )
            argv_tok[argv_tok.index("--receipt") + 1] = str(rec_tok)
            proc2 = subprocess.Popen(
                [sys.executable, "-m", "scripts.data_audit.qwen_fast_runner", *argv_tok],
                cwd=str(REPO_ROOT),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            self.assertTrue(tok_started.wait(timeout=8.0), "subprocess never reached /tokenize")
            t0 = time.monotonic()
            proc2.send_signal(signal.SIGTERM)
            try:
                _out2, err2 = proc2.communicate(timeout=4.0)
            finally:
                tok_release.set()
            elapsed2 = time.monotonic() - t0
            self.assertEqual(
                proc2.returncode,
                143,
                f"expected rc=143 on /tokenize drain, got {proc2.returncode}: {err2}",
            )
            self.assertLess(elapsed2, 4.0)

    def test_serve_script_cgroup_v1_and_offline_engram_mode(self):
        """Exercise cgroup v1 reclaimable memory preflight in qwen_h100_serve.sh and
        _resolve_offline_engram_cpu_offload."""
        fake_bin = self.root / "fake_bin_v1"
        fake_bin.mkdir()
        (fake_bin / "nvidia-smi").write_text(
            '#!/usr/bin/env bash\nfor i in 0 1 2 3; do echo "$i, NVIDIA H200, 143771, 700"; done\n',
            encoding="utf-8",
        )
        (fake_bin / "nvidia-smi").chmod(0o755)
        (fake_bin / "df").write_text(
            '#!/usr/bin/env bash\nif [[ "$*" == *"--output=avail"* ]]; then echo "Avail"; echo '
            '"8G"; else echo "tmpfs 8G 0 8G 0% /dev/shm"; fi\n',
            encoding="utf-8",
        )
        (fake_bin / "df").chmod(0o755)
        (fake_bin / "awk").write_text(
            '#!/usr/bin/env bash\nif [[ "$*" == *"/proc/meminfo"* ]]; then echo "256"; else exec '
            '/usr/bin/awk "$@"; fi\n',
            encoding="utf-8",
        )
        (fake_bin / "awk").chmod(0o755)

        cg_v1 = self.root / "cgroup_v1"
        (cg_v1 / "memory").mkdir(parents=True)
        gib = 1024**3
        # limit = 64 GiB, usage = 54 GiB, total_cache = 30 GiB, total_shmem = 6 GiB
        # -> reclaimable = 24 GiB, active = 30 GiB, avail = 34 GiB (>= 24 GiB gpu hard min)
        (cg_v1 / "memory" / "memory.limit_in_bytes").write_text(f"{64 * gib}\n", encoding="utf-8")
        (cg_v1 / "memory" / "memory.usage_in_bytes").write_text(f"{54 * gib}\n", encoding="utf-8")
        (cg_v1 / "memory" / "memory.stat").write_text(
            f"total_cache {30 * gib}\ntotal_shmem {6 * gib}\n", encoding="utf-8"
        )

        env_v1 = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
        env_v1["PATH"] = f"{fake_bin}:{os.environ['PATH']}"
        env_v1["CGROUP_ROOT"] = str(cg_v1)
        env_v1["LOCAL_CACHE_ROOT"] = str(self.root / "v1_cache")

        ok = subprocess.run(
            [
                "bash",
                str(SERVE_SCRIPT),
                "--engram-mode",
                "auto",
                "--dry-run",
                "--snapshot-dir",
                SNAPSHOT_ROOT,
            ],
            env=env_v1,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(ok.returncode, 0, ok.stderr)
        self.assertIn("Cgroup reclaimable-aware available RAM: 34 GiB", ok.stdout)

        # Lower total_cache so avail = 14 GiB (< 24 GiB gpu hard min) -> must fail!
        (cg_v1 / "memory" / "memory.stat").write_text(
            f"total_cache {10 * gib}\ntotal_shmem {6 * gib}\n", encoding="utf-8"
        )
        fail = subprocess.run(
            [
                "bash",
                str(SERVE_SCRIPT),
                "--engram-mode",
                "auto",
                "--dry-run",
                "--snapshot-dir",
                SNAPSHOT_ROOT,
            ],
            env=env_v1,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertNotEqual(fail.returncode, 0)
        self.assertIn("Available RAM (14 GiB) < 24 GiB", fail.stderr)

        # OfflineVLLMBackend --engram-mode helper tests
        from unittest import mock

        self.assertFalse(runner._resolve_offline_engram_cpu_offload("gpu"))
        self.assertTrue(runner._resolve_offline_engram_cpu_offload("cpu"))
        seen_cmds: list[list[str]] = []

        def _fake_smi_h200(cmd, **_kw):
            seen_cmds.append(list(cmd))
            return subprocess.CompletedProcess(cmd, 0, stdout="143771\n143771\n", stderr="")

        def _fake_smi_h100(cmd, **_kw):
            return subprocess.CompletedProcess(cmd, 0, stdout="81559\n81559\n", stderr="")

        with mock.patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": "2,3"}):
            with mock.patch.object(runner.subprocess, "run", side_effect=_fake_smi_h200):
                self.assertFalse(runner._resolve_offline_engram_cpu_offload("auto"))
            self.assertIn("-i", seen_cmds[-1])
            self.assertIn("2,3", seen_cmds[-1])
            with mock.patch.object(runner.subprocess, "run", side_effect=_fake_smi_h100):
                self.assertTrue(runner._resolve_offline_engram_cpu_offload("auto"))


class CappedThinkingBudgetAndPTABGateTests(unittest.TestCase):
    def setUp(self):
        p = patch("os.fsync", lambda _fd: None)
        p.start()
        self.addCleanup(p.stop)
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.queue = self.root / "queue.jsonl"
        self.receipt = self.root / "receipt.jsonl"

    def write_queue(self, rows: list[dict], path: Path | None = None) -> str:
        target = path or self.queue
        raw = "".join(
            json.dumps(r, ensure_ascii=False, separators=(",", ":"), sort_keys=True) + "\n"
            for r in rows
        ).encode("utf-8")
        target.write_bytes(raw)
        return sha256(raw).hexdigest()

    def build_argv(
        self,
        endpoints: list[str],
        *,
        queue_path: Path | None = None,
        receipt_path: Path | None = None,
        extra: list[str] | None = None,
    ) -> list[str]:
        q_path = queue_path or self.queue
        r_path = receipt_path or self.receipt
        q_sha = sha256(q_path.read_bytes()).hexdigest()
        argv = [
            "--queue",
            str(q_path),
            "--queue-sha256",
            q_sha,
            "--receipt",
            str(r_path),
            "--schema",
            runner.SCHEMA,
            "--checkpoint",
            CHECKPOINT,
            "--revision",
            REVISION,
            "--concurrency",
            "4",
            "--fsync-batch-size",
            "4",
            "--max-prompt-tokens",
            "100000",
            "--max-completion-tokens",
            "100000",
            "--wall-seconds",
            "30",
            "--request-timeout-seconds",
            "5",
            "--progress-interval-seconds",
            "0",
        ]
        for ep in endpoints:
            argv.extend(["--endpoint", ep])
        if extra:
            argv.extend(extra)
        return argv

    def test_thinking_budget_payloads_modes_probe_manifest_isolation_and_zero_heavy_imports(self):
        """Test native/vllm-xargs/sglang-custom payloads, live probe, manifest run_id isolation, and
        zero heavy imports."""
        env = dict(os.environ, PYTHONPATH=str(REPO_ROOT))
        p_imp = subprocess.run(
            [
                sys.executable,
                "-c",
                (
                    "import sys; import scripts.data_audit.qwen_fast_runner; "
                    "banned = {'torch', 'pyarrow', 'tiktoken', 'rustbpe', 'datasets', "
                    "'scripts.data_audit.vllm_thinking_budget_lp'}; "
                    "leaked = banned & set(sys.modules); "
                    "assert not leaked, f'leaked: {leaked}'"
                ),
            ],
            cwd=str(REPO_ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(p_imp.returncode, 0, p_imp.stderr)

        rows = [
            make_row(f"tb-{i}", kind="finemath_audit", completion_cap=256, enable_thinking=True)
            for i in range(3)
        ]
        self.write_queue(rows)

        mode_checks = [
            ("native", lambda b, k: b.get("thinking_token_budget") == k),
            ("vllm-xargs", lambda b, k: b.get("vllm_xargs") == {"thinking_budget": k}),
            ("sglang-custom", lambda b, k: b.get("custom_params") == {"thinking_budget": k}),
        ]
        run_ids: dict[str, str] = {}

        for mode, matcher in mode_checks:
            seen_chat: list[dict] = []

            def gen(_idx, body, _seen=seen_chat):
                _seen.append(dict(body))
                req_id = body["request_id"]
                if req_id.startswith("thinking-budget-probe-"):
                    return make_reply(req_id, '{"ok":true}', completion=22, reasoning=14)
                return make_reply(req_id, FM_AUDIT_REPLY, completion=40, reasoning=24)

            r_path = self.root / f"receipt_{mode}.jsonl"
            with mock_vllm_servers(1, generate=gen) as (endpoints, _obs, _srvs):
                args = runner.build_parser().parse_args(
                    self.build_argv(
                        endpoints,
                        receipt_path=r_path,
                        extra=["--thinking-budget", "64", "--thinking-budget-mode", mode],
                    )
                )
                summary = runner.run(args)
            self.assertEqual(summary["scored"], 3)
            self.assertEqual(summary["thinking_budget"], 64)
            self.assertEqual(summary["thinking_budget_mode"], mode)
            self.assertEqual(summary["probe_reasoning_tokens"], 14)
            # 1 probe + 3 queue items
            self.assertEqual(len(seen_chat), 4)
            probe_reqs = [
                b for b in seen_chat if b["request_id"].startswith("thinking-budget-probe-")
            ]
            prod_reqs = [
                b for b in seen_chat if not b["request_id"].startswith("thinking-budget-probe-")
            ]
            self.assertEqual(len(probe_reqs), 1)
            self.assertEqual(len(prod_reqs), 3)
            self.assertTrue(
                matcher(probe_reqs[0], 16), f"probe payload mismatch for {mode}: {probe_reqs[0]}"
            )
            self.assertEqual(probe_reqs[0]["max_completion_tokens"], 160)
            for req in prod_reqs:
                self.assertTrue(matcher(req, 64), f"prod payload mismatch for {mode}: {req}")

            header = json.loads(r_path.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(header["thinking_budget"], 64)
            if mode == "native":
                self.assertNotIn("thinking_budget_mode", header)
            else:
                self.assertEqual(header["thinking_budget_mode"], mode)
            run_ids[mode] = header["run_id"]

        # Distinct modes produce distinct run_ids
        self.assertEqual(len(set(run_ids.values())), 3)

        # Uncapped run omits thinking_budget from reply log header (backward-compatible run_id),
        # and distinct budgets isolate run_ids & skip probe when --skip-thinking-budget-probe is
        # passed.
        seen_skip: list[dict] = []

        def gen_skip(_idx, body):
            seen_skip.append(dict(body))
            return make_reply(body["request_id"], FM_AUDIT_REPLY, completion=40, reasoning=24)

        r_uncap = self.root / "receipt_uncap.jsonl"
        r_b96 = self.root / "receipt_b96.jsonl"
        with mock_vllm_servers(1, generate=gen_skip) as (endpoints, _obs, _srvs):
            sum_uncap = runner.run(
                runner.build_parser().parse_args(self.build_argv(endpoints, receipt_path=r_uncap))
            )
            self.assertIsNone(sum_uncap["thinking_budget"])
            self.assertNotIn("probe_reasoning_tokens", sum_uncap)
            h_uncap = json.loads(r_uncap.read_text(encoding="utf-8").splitlines()[0])
            self.assertNotIn("thinking_budget", h_uncap)
            self.assertNotIn("thinking_budget_mode", h_uncap)

            seen_skip.clear()
            sum_96 = runner.run(
                runner.build_parser().parse_args(
                    self.build_argv(
                        endpoints,
                        receipt_path=r_b96,
                        extra=["--thinking-budget", "96", "--skip-thinking-budget-probe"],
                    )
                )
            )
            self.assertEqual(len(seen_skip), 3)
            self.assertNotIn("probe_reasoning_tokens", sum_96)
            h_96 = json.loads(r_b96.read_text(encoding="utf-8").splitlines()[0])
            self.assertEqual(h_96["thinking_budget"], 96)
            self.assertNotEqual(h_96["run_id"], h_uncap["run_id"])

            # Cross-budget resume into r_b96 with --thinking-budget 64 MUST fail manifest mismatch!
            with self.assertRaisesRegex(runner.WorkerError, "receipt"):
                runner.run(
                    runner.build_parser().parse_args(
                        self.build_argv(
                            endpoints,
                            receipt_path=r_b96,
                            extra=["--thinking-budget", "64", "--skip-thinking-budget-probe"],
                        )
                    )
                )

    def test_thinking_budget_probe_http_errors_reasoning_zero_and_queue_guards(self):
        """Test HTTP 400/422 verbatim probe errors, reasoning_tokens==0 rejection, mixed queue &
        completion cap guards."""
        # 1. Mixed enable_thinking queue MUST be rejected (prevents operator error & vLLM sync_batch
        # SWAP aliasing)
        mixed_q = self.root / "mixed.jsonl"
        self.write_queue(
            [
                make_row("m0", kind="finemath_audit", completion_cap=256, enable_thinking=True),
                make_row("m1", kind="finemath_audit", completion_cap=256, enable_thinking=False),
            ],
            mixed_q,
        )
        with self.assertRaisesRegex(runner.WorkerError, "uniform enable_thinking=True"):
            runner.run(
                runner.build_parser().parse_args(
                    self.build_argv(
                        ["http://127.0.0.1:8000"],
                        queue_path=mixed_q,
                        receipt_path=self.root / "r_mixed.jsonl",
                        extra=["--thinking-budget", "64"],
                    )
                )
            )

        # 2. max_completion_tokens < K + 96 MUST be rejected
        low_cap_q = self.root / "low_cap.jsonl"
        self.write_queue(
            [make_row("lc0", kind="finemath_audit", completion_cap=159, enable_thinking=True)],
            low_cap_q,
        )
        with self.assertRaisesRegex(runner.WorkerError, "max_completion_tokens >= 160"):
            runner.run(
                runner.build_parser().parse_args(
                    self.build_argv(
                        ["http://127.0.0.1:8000"],
                        queue_path=low_cap_q,
                        receipt_path=self.root / "r_low.jsonl",
                        extra=["--thinking-budget", "64"],
                    )
                )
            )

        # 3. K < 16 and --structured-json conflict MUST be rejected
        ok_q = self.root / "ok.jsonl"
        self.write_queue(
            [make_row("ok0", kind="finemath_audit", completion_cap=256, enable_thinking=True)],
            ok_q,
        )
        with self.assertRaisesRegex(runner.WorkerError, ">= 16"):
            runner.run(
                runner.build_parser().parse_args(
                    self.build_argv(
                        ["http://127.0.0.1:8000"],
                        queue_path=ok_q,
                        receipt_path=self.root / "r_k15.jsonl",
                        extra=["--thinking-budget", "15"],
                    )
                )
            )
        with self.assertRaises((runner.WorkerError, ValueError)):
            runner.run(
                runner.build_parser().parse_args(
                    self.build_argv(
                        ["http://127.0.0.1:8000"],
                        queue_path=ok_q,
                        receipt_path=self.root / "r_sj.jsonl",
                        extra=["--thinking-budget", "64", "--structured-json"],
                    )
                )
            )

        # 4. Probe HTTP 400 / 422 verbatim error body surfaces with fallback guidance
        for status_code, err_text in (
            (400, '{"error":"reasoning_config must be configured for thinking_token_budget"}'),
            (422, '{"detail":"Extra inputs are not permitted: thinking_token_budget"}'),
        ):

            def _make_err_server(code=status_code, body_txt=err_text):
                class ErrHandler(BaseHTTPRequestHandler):
                    def log_message(self, *_a):
                        pass

                    def do_GET(self):
                        body = json.dumps(
                            {"data": [{"id": MODEL, "root": SNAPSHOT_ROOT, "max_model_len": 4096}]}
                        ).encode("utf-8")
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)

                    def do_POST(self):
                        _ = self.rfile.read(int(self.headers.get("Content-Length", "0")))
                        raw = body_txt.encode("utf-8")
                        self.send_response(code)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Content-Length", str(len(raw)))
                        self.end_headers()
                        self.wfile.write(raw)

                srv = ThreadingHTTPServer(("127.0.0.1", 0), ErrHandler)
                t = Thread(target=srv.serve_forever, daemon=True)
                t.start()
                return srv

            srv = _make_err_server()
            try:
                ep = f"http://127.0.0.1:{srv.server_address[1]}"
                with self.assertRaises(runner.WorkerError) as ctx:
                    runner.run(
                        runner.build_parser().parse_args(
                            self.build_argv(
                                [ep],
                                queue_path=ok_q,
                                receipt_path=self.root / f"r_err_{status_code}.jsonl",
                                extra=["--thinking-budget", "64"],
                            )
                        )
                    )
                msg = str(ctx.exception)
                self.assertIn(f"unexpected HTTP status {status_code}", msg)
                self.assertIn(err_text[:40], msg)
                self.assertIn("--mtp-tokens 0", msg)
                self.assertIn("VLLM_USE_V2_MODEL_RUNNER=0", msg)
                self.assertIn("--thinking-budget-mode", msg)
            finally:
                srv.shutdown()
                srv.server_close()

        # 5. Probe rejecting reasoning_tokens == 0, reasoning_tokens > probe_budget + 12, and
        # finish_reason != "stop"
        bad_probe_cases = [
            (
                "zero_reasoning",
                lambda b: make_reply(b["request_id"], '{"ok":true}', completion=10, reasoning=0),
            ),
            (
                "over_budget",
                lambda b: make_reply(b["request_id"], '{"ok":true}', completion=50, reasoning=40),
            ),
            (
                "length_finish",
                lambda b: make_reply(
                    b["request_id"], '{"ok":true}', completion=20, reasoning=10, finish="length"
                ),
            ),
            (
                "no_post_think",
                lambda b: make_reply(b["request_id"], '{"ok":true}', completion=10, reasoning=10),
            ),
            (
                "empty_content",
                lambda b: make_reply(b["request_id"], "   ", completion=20, reasoning=10),
            ),
        ]
        for label, bad_fn in bad_probe_cases:
            with (
                mock_vllm_servers(1, generate=lambda _i, b, _fn=bad_fn: _fn(b)) as (
                    endpoints,
                    _obs,
                    _srvs,
                ),
                self.assertRaisesRegex(runner.WorkerError, "thinking-budget pre-flight probe"),
            ):
                runner.run(
                    runner.build_parser().parse_args(
                        self.build_argv(
                            endpoints,
                            queue_path=ok_q,
                            receipt_path=self.root / f"r_probe_{label}.jsonl",
                            extra=["--thinking-budget", "64"],
                        )
                    )
                )

    def test_vllm_thinking_budget_lp_prompt_suffix_masking_and_mtp_rejection(self):
        """Test Tier-3 LP prompt-suffix detection, mid-doc non-triggering, masking at budget, SWAP
        move, and MTP error."""
        from types import SimpleNamespace

        from scripts.data_audit.vllm_thinking_budget_lp import (
            ThinkingBudgetController,
            ThinkingBudgetLogitsProcessor,
        )

        # 1. MTP / speculative_config MUST raise ValueError at init
        with self.assertRaisesRegex(ValueError, "speculative"):
            ThinkingBudgetLogitsProcessor(
                SimpleNamespace(speculative_config={"method": "mtp", "num_speculative_tokens": 3}),
                think_start_id=10,
                think_end_id=11,
            )

        lp = ThinkingBudgetLogitsProcessor(
            SimpleNamespace(speculative_config=None),
            think_start_id=10,
            think_end_id=11,
        )
        self.assertFalse(lp.is_argmax_invariant())

        # 2. Prompt ending with <think> in last 4 tokens enters in_thinking immediately,
        #    while mid-doc <think> earlier than prompt[-4:] does NOT false-trigger!
        out_prefill_think: list[int] = []
        out_mid_doc_think: list[int] = []
        batch_add = SimpleNamespace(
            removed=[],
            added=[
                (
                    0,
                    SimpleNamespace(extra_args={"thinking_budget": 3}),
                    [1, 2, 3, 10, 5],
                    out_prefill_think,
                ),
                (
                    1,
                    SimpleNamespace(extra_args={"thinking_budget": 2}),
                    [1, 10, 2, 3, 4, 5, 6],
                    out_mid_doc_think,
                ),
            ],
            moved=[],
        )
        lp.update_state(batch_add)
        self.assertTrue(lp.controller.requests[0].in_thinking)
        self.assertFalse(lp.controller.requests[1].in_thinking)

        # Before reaching budget (0 < 3), logits are untouched
        logits = [[1.0] * 16, [2.0] * 16]
        lp.apply(logits)
        self.assertEqual(logits[0][0], 1.0)
        self.assertEqual(logits[1][0], 2.0)

        # After 3 reasoning tokens on req 0 -> force </think> (token 11 = 0.0, all others = -inf);
        # req 1 generated 5 tokens without opening <think> -> still NOT masked!
        out_prefill_think.extend([20, 21, 22])
        out_mid_doc_think.extend([30, 31, 32, 33, 34])
        logits2 = [[1.0] * 16, [2.0] * 16]
        lp.apply(logits2)
        self.assertEqual(logits2[0][11], 0.0)
        self.assertTrue(all(v == float("-inf") for i, v in enumerate(logits2[0]) if i != 11))
        self.assertEqual(logits2[1][0], 2.0)

        # Once </think> (11) is emitted on req 0, masking stops cleanly
        out_prefill_think.append(11)
        logits3 = [[1.5] * 16, [2.5] * 16]
        lp.apply(logits3)
        self.assertEqual(logits3[0][0], 1.5)

        # If req 1 opens <think> during generation and hits budget=2, it gets masked
        out_mid_doc_think.extend([10, 40, 41])
        logits4 = [[1.5] * 16, [2.5] * 16]
        lp.apply(logits4)
        self.assertEqual(logits4[1][11], 0.0)
        self.assertTrue(all(v == float("-inf") for i, v in enumerate(logits4[1]) if i != 11))

        # SWAP move exchanges indices cleanly without aliasing
        ctrl = ThinkingBudgetController(think_start_id=10, think_end_id=11)
        ctrl.add_request(0, 4, [10], [])
        ctrl.add_request(1, 8, [1], [])
        ctrl.update_state(SimpleNamespace(removed=[], added=[], moved=[(0, 1, "SWAP")]))
        self.assertEqual(ctrl.requests[0].budget, 8)
        self.assertEqual(ctrl.requests[1].budget, 4)

        # Edge cases: output_tok_ids=None does not crash; invalid bool/float budgets raise
        # ValueError
        ctrl.update_state(
            SimpleNamespace(
                removed=[],
                added=[(2, SimpleNamespace(extra_args={"thinking_budget": 5}), [10], None)],
                moved=[],
            )
        )
        self.assertFalse(ctrl.should_force_think_end(2))
        for bad_budget in (True, 16.5, 0, -2):
            with self.assertRaises(ValueError):
                ctrl.update_state(
                    SimpleNamespace(
                        removed=[],
                        added=[
                            (
                                3,
                                SimpleNamespace(extra_args={"thinking_budget": bad_budget}),
                                [10],
                                [],
                            )
                        ],
                        moved=[],
                    )
                )

    def test_offline_vllm_worker_thinking_budget_happy_path_and_fail_fast(self):
        """Exercise _offline_vllm_worker_process ReasoningConfig + thinking_token_budget wiring and
        fail-fast guard."""
        import queue as _queue
        import types
        from unittest import mock

        captured_llm_kwargs: dict = {}
        captured_sp_kwargs: list[dict] = []

        class FakeReasoningConfig:
            def __init__(self, *, reasoning_start_str: str, reasoning_end_str: str):
                self.reasoning_start_str = reasoning_start_str
                self.reasoning_end_str = reasoning_end_str

        class FakeSamplingParams:
            def __init__(
                self,
                *,
                temperature: float = 0.0,
                top_p: float = 1.0,
                seed: int = 0,
                max_tokens: int = 16,
                thinking_token_budget: int | None = None,
            ):
                captured_sp_kwargs.append(
                    {"max_tokens": max_tokens, "thinking_token_budget": thinking_token_budget}
                )

        class FakeTokenizer:
            def encode(self, text: str, add_special_tokens: bool = False):
                return [1, 2, 3] if text else []

        class FakeParser:
            def __init__(self, _tok):
                pass

            def extract_reasoning(self, text: str, _req):
                return ("thought", text)

        class FakeLLM:
            def __init__(self, **kwargs):
                captured_llm_kwargs.update(kwargs)

            def get_tokenizer(self):
                return FakeTokenizer()

            def generate(self, prompts, sampling_params, use_tqdm=False):
                out0 = types.SimpleNamespace(
                    token_ids=[1, 2, 3, 4, 5], text=FM_AUDIT_REPLY, finish_reason="stop"
                )
                return [
                    types.SimpleNamespace(prompt_token_ids=p["prompt_token_ids"], outputs=[out0])
                    for p in prompts
                ]

        fake_vllm = types.ModuleType("vllm")
        fake_vllm.LLM = FakeLLM
        fake_vllm.SamplingParams = FakeSamplingParams
        fake_cfg = types.ModuleType("vllm.config")
        fake_cfg.ReasoningConfig = FakeReasoningConfig
        fake_sp = types.ModuleType("vllm.sampling_params")
        fake_reas = types.ModuleType("vllm.reasoning")
        fake_reas.ReasoningParserManager = types.SimpleNamespace(
            get_reasoning_parser=lambda _name: FakeParser
        )

        task_q: _queue.Queue = _queue.Queue()
        res_q: _queue.Queue = _queue.Queue()
        task_q.put(
            (
                0,
                [
                    {
                        "id": "c0",
                        "type": "finemath_audit",
                        "request_id": "req-0",
                        "prompt_token_ids": [10, 11],
                        "max_completion_tokens": 256,
                        "enable_thinking": True,
                    }
                ],
            )
        )
        task_q.put(None)
        with mock.patch.dict(
            sys.modules,
            {
                "vllm": fake_vllm,
                "vllm.config": fake_cfg,
                "vllm.sampling_params": fake_sp,
                "vllm.reasoning": fake_reas,
            },
        ):
            runner._offline_vllm_worker_process(
                0,
                "0",
                SNAPSHOT_ROOT,
                MODEL,
                max_model_len=4096,
                gpu_memory_utilization=0.92,
                kv_cache_dtype="auto",
                mtp_tokens=3,
                structured_json=False,
                engram_cpu_offload=False,
                task_queue=task_q,
                result_queue=res_q,
                thinking_budget=64,
            )
        ready = res_q.get(timeout=5)
        self.assertTrue(ready["ok"], ready)
        batch = res_q.get(timeout=5)
        self.assertTrue(batch["ok"], batch)
        rc_obj = captured_llm_kwargs["reasoning_config"]
        self.assertEqual(
            (rc_obj.reasoning_start_str, rc_obj.reasoning_end_str), ("<think>", "</think>")
        )
        self.assertEqual(captured_sp_kwargs[0]["thinking_token_budget"], 64)

        # Fail-fast when SamplingParams lacks thinking_token_budget
        class OldSamplingParams:
            def __init__(
                self,
                *,
                temperature: float = 0.0,
                top_p: float = 1.0,
                seed: int = 0,
                max_tokens: int = 16,
            ):
                pass

        fake_vllm_old = types.ModuleType("vllm")
        fake_vllm_old.LLM = FakeLLM
        fake_vllm_old.SamplingParams = OldSamplingParams
        res_q2: _queue.Queue = _queue.Queue()
        with mock.patch.dict(
            sys.modules,
            {
                "vllm": fake_vllm_old,
                "vllm.config": fake_cfg,
                "vllm.sampling_params": fake_sp,
                "vllm.reasoning": fake_reas,
            },
        ):
            runner._offline_vllm_worker_process(
                0,
                "0",
                SNAPSHOT_ROOT,
                MODEL,
                max_model_len=4096,
                gpu_memory_utilization=0.92,
                kv_cache_dtype="auto",
                mtp_tokens=3,
                structured_json=False,
                engram_cpu_offload=False,
                task_queue=_queue.Queue(),
                result_queue=res_q2,
                thinking_budget=64,
            )
        ready2 = res_q2.get(timeout=5)
        self.assertFalse(ready2["ok"])
        self.assertIn("thinking_token_budget", ready2["error"])

    def test_serve_script_reasoning_config_and_thinking_budget_lp_mtp_conflict(self):
        """Test qwen_h100_serve.sh --reasoning-config auto/off/JSON and
        --thinking-budget-logits-processor + MTP exit 2."""
        env_clean = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
        env_clean["LOCAL_CACHE_ROOT"] = str(self.root / "srv_cache")

        # 1. Default vLLM dry-run emits --reasoning-config
        # '{"reasoning_start_str":"<think>","reasoning_end_str":"</think>"}'
        res_auto = subprocess.run(
            [
                "bash",
                str(SERVE_SCRIPT),
                "--dry-run",
                "--skip-preflight",
                "--snapshot-dir",
                SNAPSHOT_ROOT,
            ],
            env=env_clean,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_auto.returncode, 0, res_auto.stderr)
        self.assertIn("--reasoning-config", res_auto.stdout)
        self.assertIn(
            '{"reasoning_start_str":"<think>","reasoning_end_str":"</think>"}',
            res_auto.stdout.replace("\\", ""),
        )
        self.assertIn("Reasoning config:", res_auto.stdout)
        self.assertIn("Thinking budget LP: off", res_auto.stdout)

        # 2. --reasoning-config off omits --reasoning-config
        res_off = subprocess.run(
            [
                "bash",
                str(SERVE_SCRIPT),
                "--reasoning-config",
                "off",
                "--dry-run",
                "--skip-preflight",
                "--snapshot-dir",
                SNAPSHOT_ROOT,
            ],
            env=env_clean,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_off.returncode, 0, res_off.stderr)
        self.assertNotIn("--reasoning-config", res_off.stdout)

        # 3. --thinking-budget-logits-processor with --mtp-tokens > 0 MUST hard-error exit 2 on BOTH
        # vLLM and SGLang!
        for engine in ("vllm", "sglang"):
            conflict = subprocess.run(
                [
                    "bash",
                    str(SERVE_SCRIPT),
                    "--engine",
                    engine,
                    "--mtp-tokens",
                    "3",
                    "--thinking-budget-logits-processor",
                    "--dry-run",
                    "--skip-preflight",
                    "--snapshot-dir",
                    SNAPSHOT_ROOT,
                ],
                env=env_clean,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(
                conflict.returncode,
                2,
                f"expected exit 2 for {engine}+MTP+LP, got {conflict.returncode}",
            )
            self.assertIn("incompatible with --mtp-tokens", conflict.stderr)

        # 4. With --mtp-tokens 0, vLLM emits --logits-processors and SGLang emits
        # --enable-custom-logit-processor
        vllm_lp = subprocess.run(
            [
                "bash",
                str(SERVE_SCRIPT),
                "--engine",
                "vllm",
                "--mtp-tokens",
                "0",
                "--thinking-budget-logits-processor",
                "--dry-run",
                "--skip-preflight",
                "--snapshot-dir",
                SNAPSHOT_ROOT,
            ],
            env=env_clean,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(vllm_lp.returncode, 0, vllm_lp.stderr)
        self.assertIn(
            "--logits-processors "
            "scripts.data_audit.vllm_thinking_budget_lp:ThinkingBudgetLogitsProcessor",
            vllm_lp.stdout.replace("\\", ""),
        )

        sglang_lp = subprocess.run(
            [
                "bash",
                str(SERVE_SCRIPT),
                "--engine",
                "sglang",
                "--mtp-tokens",
                "0",
                "--thinking-budget-logits-processor",
                "--dry-run",
                "--skip-preflight",
                "--snapshot-dir",
                SNAPSHOT_ROOT,
            ],
            env=env_clean,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(sglang_lp.returncode, 0, sglang_lp.stderr)
        self.assertIn("--enable-custom-logit-processor", sglang_lp.stdout)

        # 5. Non-dry-run --reasoning-config auto with mocked `vllm` printing >800KB help MUST NOT
        # hit pipefail SIGPIPE!
        fake_bin = self.root / "fake_vllm_bin"
        fake_bin.mkdir()
        fake_vllm = fake_bin / "vllm"
        fake_vllm.write_text(
            "#!/usr/bin/env python3\n"
            "import sys\n"
            "if len(sys.argv) >= 3 and sys.argv[1] == 'serve' and sys.argv[2] == '--help':\n"
            "    print('  --reasoning-config JSON')\n"
            "    for i in range(10000):\n"
            "        print(f'  --opt-{i:05d} ' + 'x' * 80)\n"
            "    sys.exit(0)\n"
            "print('EXEC_VLLM_ARGS:', ' '.join(sys.argv[1:]))\n",
            encoding="utf-8",
        )
        fake_vllm.chmod(0o755)
        real_snap = self.root / "models" / "snapshots" / REVISION
        real_snap.mkdir(parents=True)
        env_mock_vllm = dict(env_clean, PATH=f"{fake_bin}:{env_clean['PATH']}")
        res_live_auto = subprocess.run(
            ["bash", str(SERVE_SCRIPT), "--skip-preflight", "--snapshot-dir", str(real_snap)],
            env=env_mock_vllm,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res_live_auto.returncode, 0, res_live_auto.stderr)
        self.assertIn("--reasoning-config", res_live_auto.stdout)
        self.assertIn("EXEC_VLLM_ARGS:", res_live_auto.stdout)
        self.assertIn(
            '{"reasoning_start_str":"<think>","reasoning_end_str":"</think>"}', res_live_auto.stdout
        )

        # 6. Malformed JSON --reasoning-config and SGLang --dflash2-model + LP MUST hard-error exit
        # 2
        bad_json = subprocess.run(
            [
                "bash",
                str(SERVE_SCRIPT),
                "--reasoning-config",
                "{not valid json}",
                "--dry-run",
                "--skip-preflight",
                "--snapshot-dir",
                SNAPSHOT_ROOT,
            ],
            env=env_clean,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(bad_json.returncode, 2)
        dflash_conflict = subprocess.run(
            [
                "bash",
                str(SERVE_SCRIPT),
                "--engine",
                "sglang",
                "--mtp-tokens",
                "0",
                "--dflash2-model",
                "/tmp/draft",
                "--thinking-budget-logits-processor",
                "--dry-run",
                "--skip-preflight",
                "--snapshot-dir",
                SNAPSHOT_ROOT,
            ],
            env=env_clean,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(dflash_conflict.returncode, 2)


class LiveQwen4CompatTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="qwen4_live_compat_")
        self.root = Path(self._tmp.name)

    def tearDown(self) -> None:
        self._tmp.cleanup()

    def test_serve_script_bf16_h200_downgrade_dp1_api_count_and_live_help_gating(self) -> None:
        env_clean = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
        fake_bin = self.root / "fake_bin"
        fake_bin.mkdir()

        # Fake H200 nvidia-smi (1 GPU, 143771 MiB) + fake df + fake free/awk
        (fake_bin / "nvidia-smi").write_text(
            "#!/usr/bin/env bash\necho '0, NVIDIA H200, 143771, 700'\n",
            encoding="utf-8",
        )
        (fake_bin / "nvidia-smi").chmod(0o755)
        (fake_bin / "df").write_text(
            '#!/usr/bin/env bash\nif [[ "$*" == *"--output=avail"* ]]; then printf '
            '"Avail\\n64G\\n"; else echo "tmpfs 64G 0 64G /dev/shm"; fi\n',
            encoding="utf-8",
        )
        (fake_bin / "df").chmod(0o755)
        (fake_bin / "awk").write_text(
            '#!/usr/bin/env bash\nif [[ "$*" == *"/proc/meminfo"* ]]; then echo "128"; else exec '
            '/usr/bin/awk "$@"; fi\n',
            encoding="utf-8",
        )
        (fake_bin / "awk").chmod(0o755)

        # 1. BF16 nested text_config without quantization_config on H200 -> auto downgrades to cpu +
        # 256/16384!
        bf16_snap = self.root / "bf16_model" / "snapshots" / REVISION
        bf16_snap.mkdir(parents=True)
        (bf16_snap / "config.json").write_text(
            json.dumps({"text_config": {"dtype": "bfloat16", "hidden_size": 2048}}),
            encoding="utf-8",
        )
        env_h200 = dict(
            env_clean, PATH=f"{fake_bin}:{env_clean['PATH']}", CGROUP_ROOT=str(self.root / "no_cg")
        )
        bf16_res = subprocess.run(
            [
                "bash",
                str(SERVE_SCRIPT),
                "--engram-mode",
                "auto",
                "--dp-size",
                "1",
                "--dry-run",
                "--snapshot-dir",
                str(bf16_snap),
            ],
            env=env_h200,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(bf16_res.returncode, 0, bf16_res.stderr)
        self.assertIn("Resolved Engram mode: cpu", bf16_res.stdout)
        self.assertIn("--api-server-count 1", bf16_res.stdout)
        self.assertIn("--max-num-seqs 256", bf16_res.stdout)
        self.assertIn("--max-num-batched-tokens 16384", bf16_res.stdout)

        # 2. FP8 config.json on H200 -> stays gpu + 512/32768!
        fp8_snap = self.root / "fp8_model" / "snapshots" / REVISION
        fp8_snap.mkdir(parents=True)
        (fp8_snap / "config.json").write_text(
            json.dumps(
                {
                    "text_config": {"dtype": "bfloat16"},
                    "quantization_config": {"quant_method": "fp8"},
                }
            ),
            encoding="utf-8",
        )
        fp8_res = subprocess.run(
            [
                "bash",
                str(SERVE_SCRIPT),
                "--engram-mode",
                "auto",
                "--dp-size",
                "1",
                "--dry-run",
                "--snapshot-dir",
                str(fp8_snap),
            ],
            env=env_h200,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(fp8_res.returncode, 0, fp8_res.stderr)
        self.assertIn("Resolved Engram mode: gpu", fp8_res.stdout)
        self.assertIn("--max-num-seqs 512", fp8_res.stdout)

        # 3. --allow-non-snapshot-dir + --engram-mode off + --tp-size 2 + --quantization fp8 +
        # --reasoning-parser off + --trust-remote-code
        direct_dir = self.root / "qwen4-35b-a3b"
        direct_dir.mkdir()
        (direct_dir / "config.json").write_text(json.dumps({"dtype": "bfloat16"}), encoding="utf-8")
        (direct_dir / "encoding_qwen4.py").write_text(
            "SUPPORTED_REASONING_EFFORTS = ('xhigh', 'high', 'low', 'off')\n", encoding="utf-8"
        )
        direct_res = subprocess.run(
            [
                "bash",
                str(SERVE_SCRIPT),
                "--allow-non-snapshot-dir",
                "--snapshot-dir",
                str(direct_dir),
                "--dp-size",
                "1",
                "--tp-size",
                "2",
                "--engram-mode",
                "off",
                "--quantization",
                "fp8",
                "--reasoning-parser",
                "off",
                "--trust-remote-code",
                "--dry-run",
                "--skip-preflight",
            ],
            env=env_clean,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(direct_res.returncode, 0, direct_res.stderr)
        self.assertIn("--tensor-parallel-size 2", direct_res.stdout)
        self.assertIn("--api-server-count 1", direct_res.stdout)
        self.assertIn("--quantization fp8", direct_res.stdout)
        self.assertIn("--trust-remote-code", direct_res.stdout)
        self.assertNotIn("--engram-config", direct_res.stdout)
        self.assertNotIn("--reasoning-parser", direct_res.stdout)

        # 4. Live DRY_RUN=0 with vllm lacking --language-model-only & --engram-config -> fallback
        # --limit-mm-per-prompt + auto --trust-remote-code!
        (fake_bin / "vllm").write_text(
            "#!/usr/bin/env python3\n"
            "import sys\n"
            "if len(sys.argv) >= 3 and sys.argv[1] == 'serve' and sys.argv[2] == '--help':\n"
            "    print('  --limit-mm-per-prompt JSON')\n"
            "    sys.exit(0)\n"
            "print('EXEC_VLLM:', ' '.join(sys.argv[1:]))\n",
            encoding="utf-8",
        )
        (fake_bin / "vllm").chmod(0o755)
        live_res = subprocess.run(
            [
                "bash",
                str(SERVE_SCRIPT),
                "--allow-non-snapshot-dir",
                "--snapshot-dir",
                str(direct_dir),
                "--dp-size",
                "1",
                "--skip-preflight",
            ],
            env=dict(env_clean, PATH=f"{fake_bin}:{env_clean['PATH']}", VLLM_BATCH_INVARIANT="1"),
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(live_res.returncode, 0, live_res.stderr)
        self.assertIn("--limit-mm-per-prompt", live_res.stdout)
        self.assertNotIn("--language-model-only", live_res.stdout)
        self.assertNotIn("--engram-config", live_res.stdout)
        self.assertIn("--trust-remote-code", live_res.stdout)

    def test_reasoning_effort_kwarg_mode_trust_remote_code_and_allow_model_dir_root(self) -> None:
        # 1. _resolve_thinking_kwarg_mode auto detection
        both_dir = self.root / "both_enc"
        both_dir.mkdir()
        (both_dir / "encoding_qwen4.py").write_text(
            "def f(enable_thinking=None, reasoning_effort=None): pass\n", encoding="utf-8"
        )
        self.assertEqual(runner._resolve_thinking_kwarg_mode("auto", both_dir), "enable_thinking")

        effort_only_dir = self.root / "effort_only"
        effort_only_dir.mkdir()
        (effort_only_dir / "encoding_custom.py").write_text(
            "def f(reasoning_effort='off'): pass\n", encoding="utf-8"
        )
        self.assertEqual(
            runner._resolve_thinking_kwarg_mode("auto", effort_only_dir), "reasoning_effort"
        )

        qwen4_efforts_dir = self.root / "qwen4_efforts"
        qwen4_efforts_dir.mkdir()
        (qwen4_efforts_dir / "encoding_qwen4.py").write_text(
            "SUPPORTED_REASONING_EFFORTS = ('off', 'low', 'high', 'xhigh')\n"
            "THINKING_MAPPING = {(True, None): 'high', (False, None): 'off'}\n"
            "def normalize_thinking_controls(enable_thinking=None, reasoning_effort='high'): "
            "pass\n",
            encoding="utf-8",
        )
        self.assertEqual(
            runner._resolve_thinking_kwarg_mode("auto", qwen4_efforts_dir), "reasoning_effort"
        )
        self.assertEqual(
            runner._build_thinking_kwargs(True, "reasoning_effort", "low", "off"),
            {"reasoning_effort": "low"},
        )
        self.assertEqual(
            runner._build_thinking_kwargs(False, "reasoning_effort", "low", "off"),
            {"reasoning_effort": "off"},
        )

        # 2. HTTP pipeline with --allow-model-dir-root + --thinking-kwarg-mode reasoning_effort
        # ("low"/"off")
        direct_model = self.root / "qwen4-35b-a3b"
        direct_model.mkdir()
        (direct_model / "config.json").write_text(
            json.dumps(
                {"num_active_parameters": 3_000_000_000, "text_config": {"dtype": "bfloat16"}}
            ),
            encoding="utf-8",
        )

        observed_tok_kwargs: list[dict] = []
        observed_gen_kwargs: list[dict] = []

        def _tok_fn(_idx, body):
            observed_tok_kwargs.append(dict(body.get("chat_template_kwargs") or {}))
            return {"tokens": [1, 2, 3, 4], "count": 4, "max_model_len": 4096}

        def _gen_fn(_idx, body):
            observed_gen_kwargs.append(dict(body.get("chat_template_kwargs") or {}))
            is_think = (body.get("chat_template_kwargs") or {}).get("reasoning_effort") == "low"
            return make_reply(
                body["request_id"],
                TINY_REPLY,
                prompt=[1, 2, 3, 4],
                completion=18 if is_think else 10,
                reasoning=8 if is_think else 0,
            )

        q_path = self.root / "re_queue.jsonl"
        q_raw = (
            "\n".join(
                json.dumps(r, sort_keys=True)
                for r in (
                    make_row("c-off", "P1", enable_thinking=False, completion_cap=64),
                    make_row("c-low", "P2", enable_thinking=True, completion_cap=128),
                )
            )
            + "\n"
        )
        q_path.write_text(q_raw, encoding="utf-8")
        q_sha = sha256(q_raw.encode("utf-8")).hexdigest()
        rec_path = self.root / "re_receipt.jsonl"

        with mock_vllm_servers(
            1,
            snapshot_root=str(direct_model),
            tokenize=_tok_fn,
            generate=_gen_fn,
            advertise_max_model_len=4096,
        ) as (endpoints, _obs, _srvs):
            # Without --allow-model-dir-root, direct model dir MUST fail strict pin!
            ns_strict = runner.build_parser().parse_args(
                [
                    "--queue",
                    str(q_path),
                    "--queue-sha256",
                    q_sha,
                    "--receipt",
                    str(self.root / "strict.jsonl"),
                    "--checkpoint",
                    CHECKPOINT,
                    "--revision",
                    REVISION,
                    "--endpoint",
                    endpoints[0],
                    "--max-prompt-tokens",
                    "500",
                    "--max-completion-tokens",
                    "500",
                    "--wall-seconds",
                    "30",
                    "--request-timeout-seconds",
                    "10",
                ]
            )
            with self.assertRaises(runner.WorkerError):
                runner.run(ns_strict)

            # With --allow-model-dir-root + --thinking-kwarg-mode reasoning_effort -> succeeds and
            # sends low/off!
            ns_ok = runner.build_parser().parse_args(
                [
                    "--queue",
                    str(q_path),
                    "--queue-sha256",
                    q_sha,
                    "--receipt",
                    str(rec_path),
                    "--checkpoint",
                    CHECKPOINT,
                    "--revision",
                    REVISION,
                    "--endpoint",
                    endpoints[0],
                    "--max-prompt-tokens",
                    "500",
                    "--max-completion-tokens",
                    "500",
                    "--wall-seconds",
                    "30",
                    "--request-timeout-seconds",
                    "10",
                    "--allow-model-dir-root",
                    "--trust-remote-code",
                    "--thinking-kwarg-mode",
                    "reasoning_effort",
                    "--reasoning-effort-true",
                    "low",
                    "--reasoning-effort-false",
                    "off",
                    "--snapshot-config",
                    str(direct_model / "config.json"),
                ]
            )
            summary = runner.run(ns_ok)
            self.assertEqual(summary["thinking_kwarg_mode"], "reasoning_effort")
            self.assertEqual(summary["completed_cases"], 2)
            self.assertIn({"reasoning_effort": "off"}, observed_tok_kwargs)
            self.assertIn({"reasoning_effort": "low"}, observed_tok_kwargs)
            self.assertIn({"reasoning_effort": "off"}, observed_gen_kwargs)
            self.assertIn({"reasoning_effort": "low"}, observed_gen_kwargs)

        # 3. load_local_tokenizer passes trust_remote_code=True and rejects unclosed <think> on
        # enable_thinking=False!
        import types

        seen_from_pretrained: dict[str, object] = {}

        class _BadNoThinkTok:
            def apply_chat_template(
                self, messages, tokenize=True, add_generation_prompt=True, **kwargs
            ):
                return [1, 2, 3, 4]

            def decode(self, ids, skip_special_tokens=False):
                return "<|im_start|>assistant\n<think>\n"

        fake_tf = types.SimpleNamespace(
            AutoTokenizer=types.SimpleNamespace(
                from_pretrained=lambda path, **kw: (
                    seen_from_pretrained.update(kw),
                    _BadNoThinkTok(),
                )[1]
            )
        )
        with (
            mock_vllm_servers(
                1,
                snapshot_root=str(direct_model),
                tokenize=lambda _i, _b: {"tokens": [1, 2, 3, 4], "count": 4, "max_model_len": 4096},
                advertise_max_model_len=4096,
            ) as (endpoints, _obs, _srvs),
            runner.KeepAliveClient() as client,
        ):
            pin = runner._check_models(
                client,
                endpoints,
                f"{CHECKPOINT}@{REVISION}",
                REVISION,
                runner.Deadline(time.time_ns() + 10**10, time.monotonic_ns() + 10**10),
                5.0,
                allow_model_dir_root=True,
            )
            probe_case = worker.Case(
                id="c-off",
                type="tinygsm_audit",
                mode="m",
                enable_thinking=False,
                prompt="P",
                max_prompt_tokens=64,
                max_completion_tokens=64,
                row_sha256="a" * 64,
            )
            with (
                patch.object(runner.importlib, "import_module", return_value=fake_tf),
                self.assertRaises(runner.WorkerError) as ctx,
            ):
                runner.load_local_tokenizer(
                    pin=pin,
                    revision=REVISION,
                    client=client,
                    probe_endpoint=endpoints[0],
                    probe_cases=[probe_case],
                    deadline=runner.Deadline(time.time_ns() + 10**10, time.monotonic_ns() + 10**10),
                    timeout=5.0,
                    require_local=True,
                    trust_remote_code=True,
                    allow_model_dir_root=True,
                )
            self.assertIn("unclosed <think>", str(ctx.exception))
            self.assertTrue(seen_from_pretrained.get("trust_remote_code"))

    def test_prepack_compile_allowlists_env_and_active_params_override(self) -> None:
        from scripts.data_audit import qwen_prepack_cli as cli

        out_dir = self.root / "compiled_out"
        override_params = 4_200_000_000
        rc = cli.main(
            [
                "compile",
                "--out-dir",
                str(out_dir),
                "--active-params",
                str(override_params),
            ]
        )
        self.assertEqual(rc, 0)
        summary = json.loads((out_dir / "compile_summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["active_params"], override_params)
        self.assertEqual(summary["active_params_source"], "explicit_cli_override")
        env_file = Path(summary["allowlists_env_path"])
        self.assertTrue(env_file.is_file())
        # Verify allowlists.env is valid bash syntax
        chk = subprocess.run(
            ["bash", "-n", str(env_file)], capture_output=True, text=True, check=False
        )
        self.assertEqual(chk.returncode, 0, chk.stderr)

    def test_serve_multi_replica_tp2_slices_gpus_per_replica(self) -> None:
        env_clean = {k: v for k, v in os.environ.items() if k != "CUDA_VISIBLE_DEVICES"}
        res = subprocess.run(
            [
                "bash",
                str(SERVE_SCRIPT),
                "--snapshot-dir",
                f"/tmp/m/snapshots/{REVISION}",
                "--dp-size",
                "2",
                "--tp-size",
                "2",
                "--multi-replica",
                "--dry-run",
                "--skip-preflight",
            ],
            env=env_clean,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("2 independent TP=2 servers", res.stdout)
        self.assertIn("Replica 0 (CUDA_VISIBLE_DEVICES=0,1,", res.stdout)
        self.assertIn("Replica 1 (CUDA_VISIBLE_DEVICES=2,3,", res.stdout)

    def test_active_params_overrides_unparseable_snapshot_config_across_runner_and_benchmark(
        self,
    ) -> None:
        # Config with novel unrecognized layer_type that would fail
        # load_active_params_from_snapshot_config
        novel_model = self.root / "novel_qwen4"
        novel_model.mkdir()
        novel_cfg = novel_model / "config.json"
        novel_cfg.write_text(
            json.dumps(
                {
                    "num_hidden_layers": 1,
                    "hidden_size": 128,
                    "vocab_size": 1000,
                    "num_attention_heads": 2,
                    "layer_types": ["novel_qwen4_op"],
                }
            ),
            encoding="utf-8",
        )
        q_path = self.root / "ap_q.jsonl"
        q_raw = (
            json.dumps(
                make_row("ap-1", "P", enable_thinking=False, completion_cap=64), sort_keys=True
            )
            + "\n"
        )
        q_path.write_text(q_raw, encoding="utf-8")
        q_sha = sha256(q_raw.encode("utf-8")).hexdigest()
        rec_path = self.root / "ap_rec.jsonl"

        with mock_vllm_servers(
            1,
            snapshot_root=str(novel_model),
            tokenize=lambda _i, _b: {"tokens": [1, 2, 3, 4], "count": 4, "max_model_len": 4096},
            generate=lambda _i, b: make_reply(
                b["request_id"], TINY_REPLY, prompt=[1, 2, 3, 4], completion=10
            ),
            advertise_max_model_len=4096,
        ) as (endpoints, _obs, _srvs):
            # Scientific notation 3.8e9 MUST override --snapshot-config without crashing!
            ns = runner.build_parser().parse_args(
                [
                    "--queue",
                    str(q_path),
                    "--queue-sha256",
                    q_sha,
                    "--receipt",
                    str(rec_path),
                    "--checkpoint",
                    CHECKPOINT,
                    "--revision",
                    REVISION,
                    "--endpoint",
                    endpoints[0],
                    "--max-prompt-tokens",
                    "500",
                    "--max-completion-tokens",
                    "500",
                    "--wall-seconds",
                    "30",
                    "--request-timeout-seconds",
                    "10",
                    "--allow-model-dir-root",
                    "--snapshot-config",
                    str(novel_cfg),
                    "--active-params",
                    "3.8e9",
                ]
            )
            summary = runner.run(ns)
            self.assertEqual(summary["active_params"], 3_800_000_000)
            self.assertEqual(summary["active_params_source"], "explicit_caller")

    def test_offline_vllm_worker_kwarg_inspection_fallback_and_engram_off(self) -> None:
        import queue as std_queue
        import types

        captured_llm_kwargs: dict[str, object] = {}

        class _FakeEngineArgs:
            # Simulates a vLLM build WITHOUT language_model_only or engram_config, WITH
            # limit_mm_per_prompt & trust_remote_code
            def __init__(
                self,
                model=None,
                tensor_parallel_size=1,
                max_model_len=4096,
                gpu_memory_utilization=0.92,
                kv_cache_dtype="auto",
                enable_prefix_caching=True,
                enable_chunked_prefill=True,
                trust_remote_code=False,
                limit_mm_per_prompt=None,
            ):
                pass

        class _FakeLLM:
            def __init__(self, **kwargs):
                captured_llm_kwargs.update(kwargs)

            def get_tokenizer(self):
                return object()

        fake_vllm = types.SimpleNamespace(LLM=_FakeLLM, SamplingParams=object)
        fake_reasoning = types.SimpleNamespace(
            ReasoningParserManager=types.SimpleNamespace(
                get_reasoning_parser=lambda name: (lambda tok: None)
            )
        )
        fake_arg_utils = types.SimpleNamespace(EngineArgs=_FakeEngineArgs)
        fake_sampling_params = types.SimpleNamespace(StructuredOutputsParams=None)

        def _fake_import(name: str):
            if name == "vllm":
                return fake_vllm
            if name == "vllm.reasoning":
                return fake_reasoning
            if name == "vllm.engine.arg_utils":
                return fake_arg_utils
            if name == "vllm.sampling_params":
                return fake_sampling_params
            raise ImportError(name)

        task_q: std_queue.Queue = std_queue.Queue()
        res_q: std_queue.Queue = std_queue.Queue()
        task_q.put(None)  # exit immediately after ready
        with patch.object(runner.importlib, "import_module", side_effect=_fake_import):
            runner._offline_vllm_worker_process(
                rank=0,
                gpu_id="0",
                snapshot_dir=f"/tmp/m/snapshots/{REVISION}",
                model=f"{CHECKPOINT}@{REVISION}",
                max_model_len=4096,
                gpu_memory_utilization=0.92,
                kv_cache_dtype="auto",
                mtp_tokens=0,
                structured_json=False,
                engram_cpu_offload=None,
                task_queue=task_q,
                result_queue=res_q,
                trust_remote_code=True,
                reasoning_parser="off",
            )
        ready = res_q.get_nowait()
        self.assertTrue(ready["ok"], ready)
        self.assertTrue(captured_llm_kwargs.get("trust_remote_code"))
        self.assertNotIn("engram_config", captured_llm_kwargs)
        self.assertNotIn("language_model_only", captured_llm_kwargs)
        self.assertEqual(captured_llm_kwargs.get("limit_mm_per_prompt"), {"image": 0, "video": 0})

    def test_vllm_grouped_help_all_discovery_and_include_reasoning_preserved(self) -> None:
        # 1. Grouped vLLM `--help` advertising `--help=all` must fetch `--help=all` in
        # qwen_h100_serve.sh.
        fake_bin = self.root / "fake_bin_help_all"
        fake_bin.mkdir()
        (fake_bin / "vllm").write_text(
            "#!/usr/bin/env python3\n"
            "import sys\n"
            "if len(sys.argv) >= 3 and sys.argv[1] == 'serve' and sys.argv[2] == '--help':\n"
            "    print('Config Groups:\\n  Use `--help=all` to show all available flags at "
            "once.')\n"
            "    sys.exit(0)\n"
            "if len(sys.argv) >= 3 and sys.argv[1] == 'serve' and sys.argv[2] == '--help=all':\n"
            "    print('  --language-model-only\\n  --engram-config JSON\\n  --attention-config "
            "JSON\\n"
            "  --disable-flashinfer-autotune\\n  --reasoning-config JSON')\n"
            "    sys.exit(0)\n"
            "print('EXEC_VLLM:', ' '.join(sys.argv[1:]))\n",
            encoding="utf-8",
        )
        (fake_bin / "vllm").chmod(0o755)
        model_dir = self.root / "qwen4_fp8"
        model_dir.mkdir()
        (model_dir / "config.json").write_text(
            json.dumps({"quantization_config": {"quant_method": "fp8"}}), encoding="utf-8"
        )
        (model_dir / "encoding_qwen4.py").write_text("reasoning_effort = 'off'\n", encoding="utf-8")
        env_clean = {
            k: v
            for k, v in os.environ.items()
            if k not in ("CUDA_VISIBLE_DEVICES", "VLLM_BATCH_INVARIANT")
        }
        env_clean["PATH"] = f"{fake_bin}:{env_clean.get('PATH', '')}"
        res = subprocess.run(
            [
                "bash",
                str(SERVE_SCRIPT),
                "--allow-non-snapshot-dir",
                "--snapshot-dir",
                str(model_dir),
                "--dp-size",
                "1",
                "--skip-preflight",
                "--reasoning-config",
                "auto",
            ],
            env=env_clean,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("--language-model-only", res.stdout)
        self.assertIn("--engram-config", res.stdout)
        self.assertIn("--attention-config.indexer_kv_dtype fp8", res.stdout)
        self.assertIn("--disable-flashinfer-autotune", res.stdout)
        self.assertIn("--reasoning-config", res.stdout)

        # 2. qwen_fast_runner keeps include_reasoning=True even on enable_thinking=False cases
        # so Day-0 Qwen4 vLLM preserves choice["token_ids"] alongside reasoning_tokens=0.
        observed_include_reasoning: list[bool] = []
        queue_path = self.root / "off_inc.jsonl"
        receipt_path = self.root / "off_inc.receipt.jsonl"
        q_raw = (
            json.dumps(
                make_row("c-off", "P1", enable_thinking=False, completion_cap=64), sort_keys=True
            )
            + "\n"
        )
        queue_path.write_text(q_raw, encoding="utf-8")
        q_sha = sha256(q_raw.encode("utf-8")).hexdigest()

        def tok_check(_idx: int, _body: dict) -> dict:
            return {"tokens": [1, 2, 3, 4], "count": 4, "max_model_len": 4096}

        def gen_check(_idx: int, req: dict) -> dict:
            observed_include_reasoning.append(bool(req.get("include_reasoning")))
            return make_reply(
                req["request_id"],
                TINY_REPLY,
                prompt=[1, 2, 3, 4],
                completion=10,
                reasoning=0,
            )

        with mock_vllm_servers(
            1,
            snapshot_root=str(model_dir),
            tokenize=tok_check,
            generate=gen_check,
            advertise_max_model_len=4096,
        ) as (endpoints, _obs, _srvs):
            ns = runner.build_parser().parse_args(
                [
                    "--queue",
                    str(queue_path),
                    "--queue-sha256",
                    q_sha,
                    "--receipt",
                    str(receipt_path),
                    "--checkpoint",
                    CHECKPOINT,
                    "--revision",
                    REVISION,
                    "--endpoint",
                    endpoints[0],
                    "--allow-model-dir-root",
                    "--thinking-kwarg-mode",
                    "reasoning_effort",
                    "--reasoning-effort-false",
                    "off",
                    "--max-prompt-tokens",
                    "512",
                    "--max-completion-tokens",
                    "128",
                    "--wall-seconds",
                    "30",
                    "--request-timeout-seconds",
                    "5",
                    "--require-complete",
                ]
            )
            summary = runner.run(ns)
        self.assertEqual(summary["scored"], 1)
        self.assertEqual(summary["unusable"], 0)
        self.assertEqual(observed_include_reasoning, [True])

    def test_finemath_rubrics_cover_refutations(self) -> None:
        from scripts.data_audit.qwen_finemath_check import FINEMATH_RUBRIC
        from scripts.data_audit.qwen_finemath_complement_check import (
            FINEMATH_COMPLEMENT_RUBRIC,
        )

        self.assertIn("refutation", FINEMATH_RUBRIC.lower())
        self.assertIn("erratum", FINEMATH_RUBRIC.lower())
        self.assertIn("refuted", FINEMATH_COMPLEMENT_RUBRIC.lower())
        self.assertIn("errata", FINEMATH_COMPLEMENT_RUBRIC.lower())


class TestQwenCommonPrimitives(unittest.TestCase):
    """Fast unit tests for pure-stdlib `_qwen_common` and `_allowlist_io` helpers."""

    def test_qwen_common_ast_import_isolation(self) -> None:
        import ast

        src_path = (
            Path(__file__).resolve().parents[1] / "scripts" / "data_audit" / "_qwen_common.py"
        )
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        allowed = set(sys.stdlib_module_names) | {"_qwen_snapshot_config"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    self.assertIn(
                        top, allowed, f"Disallowed import in _qwen_common.py: {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    self.assertEqual(node.module, "_qwen_snapshot_config")
                else:
                    top = (node.module or "").split(".")[0]
                    self.assertIn(
                        top, allowed, f"Disallowed from-import in _qwen_common.py: {node.module}"
                    )

    def test_resolve_active_params_precedence_and_unparseable_short_circuit(self) -> None:
        from scripts.data_audit._qwen_common import resolve_active_params
        from scripts.data_audit._qwen_snapshot_config import (
            REFERENCE_PRE_RUN_ACTIVE_PARAMS_QWEN4_35B_A3B,
        )

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            valid_cfg = root / "valid_config.json"
            valid_raw = json.dumps({"num_active_parameters": 4_200_000_000}).encode("utf-8")
            valid_cfg.write_bytes(valid_raw)
            valid_sha = sha256(valid_raw).hexdigest()

            bad_cfg = root / "bad_config.json"
            bad_cfg.write_text("{not-valid-json", encoding="utf-8")

            # prefer_explicit=False (default): snapshot config beats active_params
            ap, src, digest = resolve_active_params(
                active_params=123, snapshot_config_path=valid_cfg
            )
            self.assertEqual((ap, src, digest), (4_200_000_000, "config_explicit", valid_sha))

            # prefer_explicit=False without snapshot: uses active_params
            ap, src, digest = resolve_active_params(active_params=123)
            self.assertEqual((ap, src, digest), (123, "explicit_caller", None))

            # prefer_explicit=False with neither: uses reference default
            ap, src, digest = resolve_active_params()
            self.assertEqual(
                (ap, src, digest),
                (REFERENCE_PRE_RUN_ACTIVE_PARAMS_QWEN4_35B_A3B, "reference_estimate", None),
            )

            # prefer_explicit=True: short-circuits BEFORE reading unparseable snapshot config
            ap, src, digest = resolve_active_params(
                active_params=3_800_000_000,
                snapshot_config_path=bad_cfg,
                prefer_explicit=True,
                explicit_source="explicit_cli_override",
                default_source="pre_run_reference_estimate",
            )
            self.assertEqual((ap, src, digest), (3_800_000_000, "explicit_cli_override", None))

            # prefer_explicit=True with active_params=None and no snapshot: uses custom
            # default_source
            ap, src, digest = resolve_active_params(
                prefer_explicit=True,
                default_source="pre_run_reference_estimate",
            )
            self.assertEqual(
                (ap, src, digest),
                (REFERENCE_PRE_RUN_ACTIVE_PARAMS_QWEN4_35B_A3B, "pre_run_reference_estimate", None),
            )

    def test_write_allowlist_json_sha256_and_trailing_newline_parity(self) -> None:
        from scripts.data_audit._allowlist_io import write_allowlist_json

        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "allowlist.json"
            payload = {"b": [2, 1], "a": 1, "doc_keys": ["0" * 40]}
            digest = write_allowlist_json(out, payload)
            raw = out.read_bytes()
            self.assertTrue(raw.endswith(b"\n"))
            expected_raw = (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
            self.assertEqual(raw, expected_raw)
            self.assertEqual(digest, sha256(expected_raw).hexdigest())


class TestHttpTokenizeStragglerTeardown(unittest.TestCase):
    """Verify SIGTERM mid-/tokenize straggler propagation and error cancellation."""

    def test_execute_http_pipeline_sigterm_during_remote_tokenize_detaches_without_hanging(
        self,
    ) -> None:
        import threading
        from concurrent.futures import ThreadPoolExecutor

        block_ev = threading.Event()

        def slow_remote_tok(*_args, **_kwargs):
            block_ev.wait(timeout=10.0)
            return ({}, [1, 2, 3], 4096)

        with tempfile.TemporaryDirectory() as td:
            receipt_path = Path(td) / "r.jsonl"
            case = worker.Case(
                id="c1",
                prompt="hi",
                type="finemath_audit",
                mode="m",
                max_prompt_tokens=100,
                max_completion_tokens=16,
                enable_thinking=False,
                row_sha256="a" * 64,
            )
            cases = {"c1": case}
            manifest = {
                "schema": "test",
                "runner": runner.RUNNER_VERSION,
                "backend": "http",
                "queue_sha256": "0" * 64,
                "case_count": 1,
                "checkpoint": "m",
                "revision": "rev",
                "served_model": "m@rev",
                "endpoints": ["http://127.0.0.1:8000"],
                "max_prompt_tokens": 100,
                "max_completion_tokens": 16,
                "wall_seconds": 60,
                "request_timeout_seconds": 10,
                "concurrency": 2,
                "structured_json": False,
            }
            drain = runner.DrainState(0.05)
            deadline = worker.Deadline(
                time.time_ns() + 60 * runner.NS, time.monotonic_ns() + 60 * runner.NS
            )
            tracker = runner.ThroughputTracker(1, active_params=1000, active_params_source="test")
            fake_pin = runner.ModelPinInfo(
                served_model="m@rev", snapshot_root="/tmp/snap", max_model_len=4096
            )
            runner._HAS_DETACHED_STRAGGLERS = False
            with receipt_path.open("a+b") as fh:
                receipt = runner.GroupCommitReplyLog(fh, manifest, cases, drain_state=drain)
                timer = threading.Timer(0.05, lambda: drain.trigger(15))
                try:
                    with (
                        patch.object(runner, "_check_models", return_value=fake_pin),
                        patch.object(runner, "_remote_tokenize", side_effect=slow_remote_tok),
                    ):
                        timer.start()
                        t0 = time.monotonic()
                        runner._execute_http_pipeline(
                            cases=[case],
                            endpoints=["http://127.0.0.1:8000"],
                            concurrency=2,
                            model="m@rev",
                            revision="rev",
                            receipt=receipt,
                            tracker=tracker,
                            deadline=deadline,
                            timeout=10.0,
                            fsync_batch_size=1,
                            chunk_size=1,
                            sort_order="none",
                            priority_count=0,
                            priority_ids=None,
                            preserve_check_prefix=False,
                            structured_json=False,
                            local_tokenizer=False,
                            tokenizer_path=None,
                            tokenizer_obj=None,
                            require_local_tokenizer=False,
                            max_model_len_override=None,
                            max_retries=0,
                            progress_interval_seconds=0.0,
                            drain_state=drain,
                        )
                        elapsed = time.monotonic() - t0
                        self.assertLess(elapsed, 1.5)
                        self.assertTrue(runner._HAS_DETACHED_STRAGGLERS)
                finally:
                    timer.cancel()
                    block_ev.set()
                    receipt.seal()
                    runner._HAS_DETACHED_STRAGGLERS = False

        # Verify unhandled error in _tokenize_http_wave cancels queued remaining futures
        started: list[str] = []
        gate = threading.Event()

        def fail_first(_client, _ep_url, c, *_args, **_kwargs):
            started.append(c.id)
            if c.id == "c0":
                raise worker.WorkerError("boom")
            gate.wait(timeout=2.0)
            return ({}, [1], 4096)

        c0 = worker.Case(
            id="c0",
            prompt="hi",
            type="finemath_audit",
            mode="m",
            max_prompt_tokens=100,
            max_completion_tokens=16,
            enable_thinking=False,
            row_sha256="b" * 64,
        )
        c1 = worker.Case(
            id="c1",
            prompt="hi",
            type="finemath_audit",
            mode="m",
            max_prompt_tokens=100,
            max_completion_tokens=16,
            enable_thinking=False,
            row_sha256="c" * 64,
        )
        c2 = worker.Case(
            id="c2",
            prompt="hi",
            type="finemath_audit",
            mode="m",
            max_prompt_tokens=100,
            max_completion_tokens=16,
            enable_thinking=False,
            row_sha256="d" * 64,
        )
        ep_pool = runner.EndpointPool(["http://127.0.0.1:8000"])
        deadline2 = worker.Deadline(
            time.time_ns() + 60 * runner.NS, time.monotonic_ns() + 60 * runner.NS
        )
        tok_pool = ThreadPoolExecutor(max_workers=1)
        try:
            with (
                patch.object(runner, "_remote_tokenize", side_effect=fail_first),
                self.assertRaises(worker.WorkerError),
            ):
                runner._tokenize_dispatch_batch(
                    [c0, c1, c2],
                    local_adapter=None,
                    local_token_cache={},
                    tok_pool=tok_pool,
                    client=None,  # type: ignore[arg-type]
                    endpoint_pool=ep_pool,
                    model="m@rev",
                    deadline=deadline2,
                    timeout=10.0,
                    resolved_thinking_kwarg_mode="chat_template_kwargs",
                    reasoning_effort_true="medium",
                    reasoning_effort_false="none",
                    drain_state=None,
                    has_error=lambda: False,
                )
        finally:
            gate.set()
            tok_pool.shutdown(wait=True)
        # With max_workers=1, c0 fails and c2 (queued behind c1) must have been cancelled before
        # running.
        self.assertNotIn("c2", started)


if __name__ == "__main__":
    unittest.main()
