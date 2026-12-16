"""Exercise the production reply log rules without a model or hosted service."""

import json
import tempfile
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, redirect_stderr
from hashlib import sha256
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
from io import StringIO
from pathlib import Path
from threading import Event, Lock, Thread
from unittest.mock import patch

from scripts.data_audit import qwen_selection_worker as worker

CHECKPOINT = "Qwen/offline-fixture"
REVISION = "12" * 20
MODEL = f"{CHECKPOINT}@{REVISION}"
TOKENS = [71, 72, 73, 74]
TINY = '{"status":"answer","answer":"4.60","unit":"liters"}'
ABSTAIN = '{"status":"abstain"}'
A = "β: Divide both sides by 2."
B = "This jumps to the answer."
PAIR = f"Compare: \n<<<A>>>\n{A}\n<<<END A>>>\n<<<B>>>\n{B}\n<<<END B>>>"
PREFER = json.dumps(
    {
        "status": "prefer",
        "preference": "A",
        "citations": [
            {"side": "A", "quote": "Divide both sides"},
            {"side": "B", "quote": "jumps to the answer"},
        ],
    }
)


def row(key, prompt=None, kind="tinygsm", prompt_cap=8, completion_cap=16):
    return {
        "id": key,
        "prompt": key if prompt is None else prompt,
        "type": kind,
        "mode": "blind-1",
        "max_prompt_tokens": prompt_cap,
        "max_completion_tokens": completion_cap,
    }


def reply(request_id, content=TINY, *, prompt=TOKENS, completion=12, reasoning=8, finish="stop"):
    return {
        "id": f"chatcmpl-{request_id}",
        "object": "chat.completion",
        "model": MODEL,
        "prompt_token_ids": prompt,
        "usage": {
            "prompt_tokens": len(prompt),
            "completion_tokens": completion,
            "total_tokens": len(prompt) + completion,
            "completion_tokens_details": {"reasoning_tokens": reasoning},
        },
        "choices": [
            {
                "index": 0,
                "finish_reason": finish,
                "token_ids": list(range(completion)),
                "message": {
                    "role": "assistant",
                    "reasoning": "discard-private-thinking",
                    "content": content,
                },
            }
        ],
    }


@contextmanager
def replicas(generate=None, *, unpinned=None, redirect=None):
    class LocalVLLM(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def send_json(self, data):
            body = json.dumps(data).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            index = self.server.index
            observed.append((index, self.path, None))
            if index == redirect:
                self.send_response(307)
                self.send_header("Location", endpoints[(index + 1) % 4] + "/redirected")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            if self.path != "/v1/models":
                self.send_error(404)
                return
            revision = REVISION if index != unpinned else "ba" * 20
            self.send_json({"data": [{"id": MODEL, "root": f"/models/snapshots/{revision}"}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            index = self.server.index
            observed.append((index, self.path, body))
            if self.path == "/tokenize":
                self.send_json({"count": len(TOKENS), "max_model_len": 1024, "tokens": TOKENS})
            elif self.path == "/v1/chat/completions":
                self.send_json(
                    reply(body["request_id"]) if generate is None else generate(index, body)
                )
            else:
                self.send_error(404)

    servers, threads, endpoints, observed = [], [], [], []
    try:
        for i in range(4):
            server = ThreadingHTTPServer(("127.0.0.1", 0), LocalVLLM)
            server.index = i
            servers.append(server)
            endpoints.append(f"http://127.0.0.1:{server.server_port}")
            thread = Thread(
                target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
            )
            thread.start()
            threads.append(thread)
        yield endpoints, observed
    finally:
        for server in servers:
            server.shutdown()
            server.server_close()
        for thread in threads:
            thread.join()


class WorkerTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.queue = Path(self.tmp.name) / "queue.jsonl"
        self.receipt = Path(self.tmp.name) / "receipt.jsonl"

    def arguments(self, endpoints, *, prompt=64, completion=128, wall=10, concurrency=None):
        argv = [
            "--queue",
            str(self.queue),
            "--queue-sha256",
            sha256(self.queue.read_bytes()).hexdigest(),
            "--receipt",
            str(self.receipt),
            "--schema",
            worker.SCHEMA,
            "--checkpoint",
            CHECKPOINT,
            "--revision",
            REVISION,
            "--max-prompt-tokens",
            str(prompt),
            "--max-completion-tokens",
            str(completion),
            "--wall-seconds",
            str(wall),
            "--request-timeout-seconds",
            "2",
            *(value for endpoint in endpoints for value in ("--endpoint", endpoint)),
        ]
        if concurrency is not None:
            argv.extend(("--concurrency-per-replica", str(concurrency)))
        return argv

    def write_queue(self, *rows):
        self.queue.write_text(
            "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in rows), encoding="utf-8"
        )

    def records(self):
        return [json.loads(line) for line in self.receipt.read_bytes().splitlines()]

    def rejection(self, argv, message):
        stderr = StringIO()
        with redirect_stderr(stderr):
            self.assertEqual(worker.main(argv), 1)
        self.assertIn(message, stderr.getvalue())

    def test_all_replicas_produce_a_pinned_receipt_with_exact_usage(self):
        originals = [row("answer"), row("abstain"), row("pair", PAIR, "finemath"), row("invalid")]
        self.write_queue(*originals)
        submitted_before_send = []

        def generate(index, request):
            submitted_before_send.append(
                any(
                    item["event"] == "submit" and item["request_id"] == request["request_id"]
                    for item in self.records()
                )
            )
            return reply(
                request["request_id"], [TINY, ABSTAIN, PREFER, "invalid-private-output"][index]
            )

        with replicas(generate) as (endpoints, observed):
            self.assertEqual(worker.main(self.arguments(endpoints)), 0)
        records = self.records()
        header = records[0]
        self.assertEqual(
            (header["event"], header["schema"], header["queue_sha256"], header["served_model"]),
            ("run", "qwen-selection-v1", sha256(self.queue.read_bytes()).hexdigest(), MODEL),
        )
        self.assertCountEqual(
            (index for index, path, _ in observed if path == "/v1/chat/completions"), range(4)
        )
        inference = {
            index: body for index, path, body in observed if path == "/v1/chat/completions"
        }
        self.assertEqual(
            {index: body["messages"] for index, body in inference.items()},
            {i: [{"role": "user", "content": item["prompt"]}] for i, item in enumerate(originals)},
        )
        self.assertTrue(all(submitted_before_send))
        submissions = {item["id"]: item for item in records if item["event"] == "submit"}
        completions = {item["id"]: item for item in records if item["event"] == "complete"}
        self.assertEqual(set(completions), {item["id"] for item in originals})
        self.assertEqual(len({item["request_id"] for item in completions.values()}), 4)
        for i, line in enumerate(self.queue.read_bytes().splitlines(keepends=True)):
            key = originals[i]["id"]
            submit, complete, request = submissions[key], completions[key], inference[i]
            self.assertEqual(complete["row_sha256"], sha256(line).hexdigest())
            self.assertEqual(complete["run_id"], header["run_id"])
            self.assertEqual(submit["request_id"], complete["request_id"])
            self.assertEqual(request["request_id"], complete["request_id"])
            self.assertEqual(
                (request["truncate_prompt_tokens"], request["max_completion_tokens"]), (4, 16)
            )
            self.assertEqual(
                complete["usage"],
                {
                    "prompt_tokens": 4,
                    "completion_tokens": 12,
                    "total_tokens": 16,
                    "reasoning_tokens": 8,
                    "non_reasoning_completion_tokens": 4,
                },
            )
        self.assertEqual(completions["answer"]["score"], {"answer": "23/5", "unit": "liters"})
        self.assertEqual(
            (completions["abstain"]["status"], completions["abstain"]["score"]), ("abstained", None)
        )
        self.assertEqual(
            (completions["invalid"]["reason"], completions["invalid"]["score"]),
            ("invalid_reply", None),
        )
        score = completions["pair"]["score"]
        self.assertEqual(score["preference"], "A")
        self.assertEqual(
            [{"A": A, "B": B}[c["side"]][c["start"] : c["end"]] for c in score["citations"]],
            ["Divide both sides", "jumps to the answer"],
        )
        for raw in (b"discard-private-thinking", b"invalid-private-output", b"Divide both sides"):
            self.assertNotIn(raw, self.receipt.read_bytes())

    def test_queue_bounds_duplicates_and_replica_pin_precede_raw_prompts(self):
        with replicas(unpinned=2) as (endpoints, observed):
            self.write_queue(row("same"), row("same"))
            self.rejection(self.arguments(endpoints), "duplicate case ID")
            self.write_queue(row("first"), row("second"))
            self.rejection(self.arguments(endpoints, completion=31), "reservations exceed")
            self.rejection(self.arguments(endpoints, wall=86_401), "86400")
            self.rejection(self.arguments(endpoints[:3]), "four loopback replicas")
            changed = self.arguments(endpoints)
            self.queue.write_bytes(self.queue.read_bytes() + b" ")
            self.rejection(changed, "invalid queue row")
            self.write_queue(row("first"), row("third"))
            self.rejection(changed, "SHA-256")
            self.assertEqual(observed, [])
            self.rejection(self.arguments(endpoints), "pinned local snapshot")
            self.assertEqual(
                sorted((i, path) for i, path, _ in observed), [(i, "/v1/models") for i in range(4)]
            )

    def test_not_forwarding_redirects_or_accepting_hostnames(self):
        self.write_queue(row("not-sent"))
        with replicas(redirect=0) as (endpoints, observed):
            self.rejection(self.arguments(endpoints), "unexpected HTTP status 307")
            self.assertTrue(all(path == "/v1/models" for _, path, _ in observed))
        for value in (
            "http://localhost:8000",
            "http://127.0.0.1:80@remote.example:80",
            "http://127.0.0.1:80?x",
            "https://127.0.0.1:80",
            "http://127.0.0.1:80/v1",
            "http://127.1:80",
        ):
            with (
                self.subTest(value=value),
                redirect_stderr(StringIO()),
                self.assertRaises(SystemExit),
            ):
                worker.main(self.arguments([value] * 4))

    def test_overlong_prompt_is_unusable_without_generation(self):
        self.write_queue(row("tight", prompt_cap=3))
        with replicas() as (endpoints, observed):
            self.assertEqual(worker.main(self.arguments(endpoints)), 0)
        self.assertEqual([path for _, path, body in observed if body is not None], ["/tokenize"])
        skipped = self.records()[1]
        self.assertEqual(
            (
                skipped["event"],
                skipped["status"],
                skipped["reason"],
                skipped["score"],
                skipped["usage"],
            ),
            ("skip", "unusable", "prompt_cap", None, None),
        )

    def test_balanced_concurrency_does_not_bypass_queue_priority(self):
        keys = [f"{stage}-{i}" for stage in ("control", "view-1", "view-2") for i in range(4)]
        self.write_queue(*(row(key) for key in keys))
        full = Event()
        release = Event()
        lock = Lock()
        active = [0] * 4
        peaks = [0] * 4

        def generate(index, req):
            with lock:
                active[index] += 1
                peaks[index] = max(peaks[index], active[index])
                if active == [2] * 4:
                    full.set()
            try:
                release.wait(1.5)
                return reply(req["request_id"])
            finally:
                with lock:
                    active[index] -= 1

        with (
            replicas(generate) as (endpoints, observed),
            ThreadPoolExecutor(max_workers=1) as executor,
        ):
            for invalid in (0, 17):
                self.rejection(
                    self.arguments(endpoints, concurrency=invalid), "concurrency-per-replica"
                )
            self.assertEqual(observed, [])
            argv = self.arguments(endpoints, prompt=96, completion=192, concurrency=2)
            result = executor.submit(worker.main, argv)
            try:
                self.assertTrue(full.wait(1.0), "all four replicas should have two calls in flight")
                self.assertEqual(
                    [r["id"] for r in self.records() if r["event"] == "submit"], keys[:8]
                )
            finally:
                release.set()
            self.assertEqual(result.result(), 0)

        submissions = [r for r in self.records() if r["event"] == "submit"]
        self.assertEqual(
            [(r["id"], r["endpoint"]) for r in submissions],
            [(key, endpoints[i % 4]) for i, key in enumerate(keys)],
        )
        self.assertEqual(peaks, [2] * 4)

    def test_restart_does_not_reissue_a_durable_submit_with_a_torn_completion(self):
        self.write_queue(*(row(str(i)) for i in range(5)))
        result = worker._result

        def lose_result(case, *args):
            if case.id == "0":
                raise worker.WorkerError("simulated crash after send")
            return result(case, *args)

        with replicas() as (endpoints, observed):
            argv = self.arguments(endpoints, prompt=40, completion=80)
            with patch.object(worker, "_result", lose_result):
                self.rejection(argv, "simulated crash")
            first = next(x for x in self.records() if x["event"] == "submit" and x["id"] == "0")
            count = len(observed)
            self.rejection(
                self.arguments(endpoints, prompt=41, completion=80), "manifest does not match"
            )
            self.assertEqual(len(observed), count)
            with self.receipt.open("ab") as stream:
                stream.write(b'{"event":"complete","id":')
            self.assertEqual(worker.main(argv), 0)
            self.assertEqual(worker.main(argv), 0)
        generation = [
            body["messages"][0]["content"]
            for _, path, body in observed
            if path == "/v1/chat/completions"
        ]
        self.assertEqual(sorted(generation), ["0", "1", "2", "3", "4"])
        interrupted = next(x for x in self.records() if x["event"] == "complete" and x["id"] == "0")
        self.assertEqual(
            (
                interrupted["request_id"],
                interrupted["reason"],
                interrupted["score"],
                interrupted["usage"],
            ),
            (first["request_id"], "interrupted", None, None),
        )
        self.assertEqual(
            sum(x["reserved_completion_tokens"] for x in self.records() if x["event"] == "submit"),
            80,
        )

    def test_expired_prior_run_cannot_resume_with_a_fresh_wall_clock(self):
        self.write_queue(row("unsubmitted"))
        with replicas(unpinned=0) as (endpoints, observed):
            argv = self.arguments(endpoints, wall=2, concurrency=2)
            self.rejection(argv, "pinned local snapshot")
            header = self.records()[0]
            observed.clear()
            with patch.object(
                worker.time, "time_ns", return_value=header["started_at_unix_ns"] + 3 * worker.NS
            ):
                self.assertEqual(worker.main(argv), 0)
                self.rejection(
                    self.arguments(endpoints, wall=10, concurrency=2), "manifest does not match"
                )
                self.rejection(
                    self.arguments(endpoints, wall=2, concurrency=3), "manifest does not match"
                )
            with patch.object(
                worker,
                "_boottime_ns",
                return_value=header["started_at_boottime_ns"] + 3 * worker.NS,
            ):
                self.assertEqual(worker.main(argv), 0)
            self.assertEqual(observed, [])

    def test_over_cap_replica_report_poisoned_on_resume(self):
        self.write_queue(row("over"))
        with replicas(lambda _, req: reply(req["request_id"], completion=17)) as (
            endpoints,
            observed,
        ):
            argv = self.arguments(endpoints)
            self.rejection(argv, "above its durable reservation")
            count = len(observed)
            self.rejection(argv, "receipt contains a replica budget violation")
            self.assertEqual(len(observed), count)
        complete = self.records()[-1]
        self.assertEqual(
            (complete["reason"], complete["usage"]["completion_tokens"], complete["score"]),
            ("budget_violation", 17, None),
        )

    def test_replay_rejects_a_duplicate_submit(self):
        self.write_queue(row("one"))
        with replicas() as (endpoints, observed):
            argv = self.arguments(endpoints)
            self.assertEqual(worker.main(argv), 0)
            header, submit, _ = self.receipt.read_bytes().splitlines(keepends=True)
            self.receipt.write_bytes(header + submit + submit)
            count = len(observed)
            self.rejection(argv, "duplicate receipt event")
            self.assertEqual(len(observed), count)


class ReplyTests(unittest.TestCase):
    def outcome(self, content=TINY, *, kind="tinygsm", prompt=None, transform=None, **kwargs):
        case = worker.Case(**row("case", prompt, kind), row_sha256="unused")
        response = reply("id", content, **kwargs)
        if transform is not None:
            transform(response)
        return worker._result(case, response, "id", MODEL, TOKENS)

    def test_length_cap_and_unverifiable_telemetry_never_score(self):
        trials = [
            ("length", {"completion": 16, "finish": "length"}),
            ("completion_cap", {"completion": 16}),
            ("missing_reasoning_usage", {"reasoning": None}),
            ("usage_mismatch", {"reasoning": 12}),
            ("invalid_finish", {"finish": "tool_calls"}),
            (
                "usage_mismatch",
                {"transform": lambda data: data.update(prompt_token_ids=[11, 12, 13, 14])},
            ),
            (
                "invalid_response",
                {"transform": lambda data: data["choices"].append(data["choices"][0])},
            ),
            ("response_identity", {"transform": lambda data: data.update(id="chatcmpl-other")}),
        ]
        for reason, kwargs in trials:
            with self.subTest(reason=reason):
                result = self.outcome(**kwargs)
                self.assertEqual(
                    (result["status"], result["reason"], result["score"]),
                    ("unusable", reason, None),
                )
        self.assertEqual(
            self.outcome(completion=16, finish="length")["usage"]["reasoning_tokens"], 8
        )
        self.assertIsNone(self.outcome(reasoning=None)["usage"]["non_reasoning_completion_tokens"])

    def test_malformed_ambiguous_and_nonfinite_values_never_score(self):
        for content in (
            '{"status":"answer","answer":"4","answer":"5","unit":null}',
            '{"status":"answer","answer":"4 or 5","unit":null}',
            '{"status":"answer","answer":"3/0","unit":null}',
            '{"status":"answer","answer":"NaN","unit":null}',
            '{"status":"answer","answer":Infinity,"unit":null}',
            '{"status":"answer","answer":"4","unit":"milligrams or grams"}',
            '{"status":"abstain","answer":"1"}',
            "```json\n" + TINY + "\n```",
        ):
            with self.subTest(content=content):
                result = self.outcome(content)
                self.assertEqual(
                    (result["status"], result["reason"], result["score"]),
                    ("unusable", "invalid_reply", None),
                )

    def test_finemath_citations_must_bind_uniquely_to_both_originals(self):
        for content, prompt in (
            (PREFER.replace("Divide both sides", "Invented statement"), PAIR),
            (PREFER.replace('"side": "A"', '"side": "B"'), PAIR),
            (PREFER, PAIR.replace(A, A + " Divide both sides again.")),
            (PREFER, PAIR.replace(A, A + "\n<<<A>>>")),
        ):
            with self.subTest(prompt=prompt, reply=content):
                outcome = self.outcome(content, kind="finemath", prompt=prompt)
                self.assertEqual((outcome["reason"], outcome["score"]), ("invalid_reply", None))

    def test_total_request_deadline_interrupts_a_slow_local_peer(self):
        class Slow(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"{")
                time.sleep(0.3)
                try:
                    self.wfile.write(b"}")
                except OSError:
                    pass

        with HTTPServer(("127.0.0.1", 0), Slow) as server:
            server.timeout = 0.5
            thread = Thread(target=server.handle_request, daemon=True)
            thread.start()
            try:
                deadline = worker.Deadline(
                    time.time_ns() + worker.NS, worker._boottime_ns() + worker.NS
                )
                with self.assertRaisesRegex(worker.TransportError, "deadline"):
                    worker._http(f"http://127.0.0.1:{server.server_port}", "/slow", deadline, 0.08)
            finally:
                thread.join()


if __name__ == "__main__":
    unittest.main()
