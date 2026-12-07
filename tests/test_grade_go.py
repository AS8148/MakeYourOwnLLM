"""Synthetic HTTP fixtures; no API credentials or live calls."""

from contextlib import closing
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
from threading import Barrier
import unittest
from unittest.mock import patch

import requests

from scripts.data_audit import grade_go


_CHAT = "https://opencode.ai/inference/go/openai/v1/chat/completions"
_USAGE = "https://opencode.ai/inference/go/v1/usage"
_KEY = "synthetic-http-fixture-key"


def _result(row_id):
    return {
        "model": "deepseek-v4.1-flash",
        "choices": [{
            "finish_reason": "stop",
            "message": {"content": json.dumps({
                "id": row_id, "correctness": "correct", "signal": "ordinary", "issue": "none", "evidence": "",
            })},
        }],
        "usage": {
            "prompt_tokens": 1000,
            "completion_tokens": 40,
            "cost": 0,
            "opencode": {
                "billing_source": "go",
                "allowance": 0.0001,
                "list_cost": 0.000348,
                "tokens": {
                    "input": 900, "output": 40, "reasoning": 10, "cache_read": 100,
                    "cache_write_5m": 0, "cache_write_1h": 0,
                },
            },
        },
    }


class GoGrading(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.plan = Path(directory.name) / "plan.jsonl"
        self.results = Path(directory.name) / "grades.sqlite"
        self.rows = [
            {
                "id": f"row-{i}", "source": source, "partition": "random", "input_tokens": 1000,
                "fields": {"text": f"An original example: {i} é"},
                "stratum": {"flag": "LOCAL-STRATUM-ONLY"}, "locator": "LOCAL-LOCATOR-ONLY",
                "sha256": "LOCAL-DIGEST-ONLY",
            }
            for i, source in enumerate(("tinygsm", "tinygsm", "mbpp", "mbpp"))
        ]
        self.meters = {name: {"status": "ok", "percent": 30} for name in ("rolling", "weekly", "monthly")}
        self.write_plan(*self.rows)
        self.calls = []
        self.reply = lambda row_id: (200, _result(row_id), {})
        transport = patch.object(requests.adapters.HTTPAdapter, "send", autospec=True, side_effect=self.send)
        transport.start()
        self.addCleanup(transport.stop)

    def write_plan(self, *rows):
        self.plan.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def send(self, adapter, request, **kwargs):
        if request.method == "GET":
            self.assertEqual(request.url, _USAGE)
            self.calls.append(("GET", None, request, None))
            status, body, headers = 200, {"usage": self.meters}, {}
        else:
            self.assertEqual((request.method, request.url), ("POST", _CHAT))
            sent = json.loads(request.body)
            row_id = json.loads(sent["messages"][1]["content"])["id"]
            self.calls.append(("POST", row_id, request, sent))
            status, body, headers = self.reply(row_id)
        response = requests.Response()
        response.request = request
        response.url = request.url
        response.status_code = status
        response.headers.update(headers)
        response._content = json.dumps(body).encode()
        response._content_consumed = True
        return response

    def run_grade(self, **overrides):
        options = {
            "key": _KEY, "concurrency": 1, "limit": None, "effort": "low", "max_output_tokens": 100,
            "allowance": 0.1,
        }
        return grade_go.run(self.plan, self.results, **(options | overrides))

    def records(self):
        with closing(sqlite3.connect(self.results)) as db:
            db.row_factory = sqlite3.Row
            return {row["id"]: dict(row) for row in db.execute("SELECT * FROM grades")}

    def test_direct_requests_resume_in_plan_order_and_count_invalid_usage(self):
        def reply(row_id):
            body = _result(row_id)
            if row_id == "row-1":
                body["choices"][0]["message"]["content"] = "Not a verdict. Sensitive body text."
            return 200, body, {}

        self.reply = reply
        first = self.run_grade(limit=2)
        self.assertEqual((first["stop_reason"], first["graded"], first["invalid"]), ("limit", 1, 1))
        self.assertEqual(first["by_source"]["tinygsm"]["prompt_tokens"], 2000)
        self.assertEqual(first["by_source"]["tinygsm"]["completion_tokens"], 80)
        self.assertEqual(first["by_source"]["tinygsm"]["reasoning_tokens"], 20)
        self.assertEqual(first["by_source"]["tinygsm"]["cache_read_tokens"], 200)
        self.assertAlmostEqual(first["by_source"]["tinygsm"]["allowance"], 0.0002)
        self.assertEqual(first["by_source"]["tinygsm"]["cost"], 0)

        second = self.run_grade(limit=1)
        self.assertEqual((second["submitted"], second["graded"], second["ungraded"]), (1, 2, 1))
        self.assertEqual([(method, row_id) for method, row_id, *_ in self.calls], [
            ("GET", None), ("POST", "row-0"), ("POST", "row-1"), ("GET", None), ("POST", "row-2"),
        ])
        first_post = self.calls[1]
        request, sent = first_post[2:]
        self.assertEqual(request.headers["Authorization"], f"Bearer {_KEY}")
        self.assertIn("cs433", request.headers["User-Agent"])
        self.assertEqual(sent["model"], "deepseek-v4.1-flash")
        self.assertEqual(sent["reasoning_effort"], "low")
        self.assertEqual(sent["max_tokens"], 100)
        self.assertFalse(sent["stream"])
        self.assertEqual(sent["response_format"], {"type": "json_object"})
        self.assertNotIn("tools", sent)
        self.assertEqual(json.loads(sent["messages"][1]["content"]), {
            "id": "row-0", "fields": self.rows[0]["fields"],
        })
        self.assertNotIn("LOCAL-", json.dumps(sent))
        self.assertNotEqual(request.headers["x-opencode-session"], self.calls[2][2].headers["x-opencode-session"])

        records = self.records()
        self.assertEqual(json.loads(records["row-0"]["verdict_json"])["correctness"], "correct")
        self.assertEqual(json.loads(records["row-0"]["stratum"]), self.rows[0]["stratum"])
        self.assertEqual(records["row-1"]["status"], "invalid")
        self.assertIsNone(records["row-1"]["verdict_json"])
        self.assertEqual(records["row-1"]["error"], "invalid_verdict")
        self.assertNotIn(b"Sensitive body text", self.results.read_bytes())

        self.results = self.results.with_name("explicit-rerun.sqlite")
        self.run_grade(limit=1)
        self.assertEqual(self.calls[-1][2].headers["x-opencode-session"], request.headers["x-opencode-session"])

    def test_allowance_reserves_peak_uncached_prompt_and_full_output_before_sending(self):
        # One row: (1000 + 200 + 128) * $0.30/M + 100 * $1.20/M = $0.0005184.
        blocked = self.run_grade(allowance=0.000518399)
        self.assertEqual((blocked["submitted"], blocked["stop_reason"]), (0, "allowance"))
        self.assertEqual(self.calls, [])
        allowed = self.run_grade(allowance=0.0010368, concurrency=3)
        self.assertEqual((allowed["submitted"], allowed["stop_reason"]), (2, "allowance"))
        self.assertEqual(allowed["reserved_usd"], 0.0010368)
        self.assertEqual({row_id for method, row_id, *_ in self.calls if method == "POST"}, {"row-0", "row-1"})

    def test_conflicting_plan_or_settings_refuses_resume_before_network(self):
        self.run_grade(limit=1)
        self.calls.clear()
        digest = sha256(self.plan.read_bytes()).hexdigest()
        with sqlite3.connect(self.results) as db:
            self.assertEqual(db.execute("SELECT value FROM run_metadata WHERE key = 'plan_sha256'").fetchone(), (digest,))
        with self.assertRaisesRegex(ValueError, "incompatible grading settings"):
            self.run_grade(effort="high")
        with self.assertRaisesRegex(ValueError, "incompatible grading settings"):
            self.run_grade(max_output_tokens=101)
        self.write_plan(*reversed(self.rows))
        with self.assertRaisesRegex(ValueError, "different plan"):
            self.run_grade()
        self.assertEqual(self.calls, [])
        self.assertEqual(self.records()["row-0"]["status"], "graded")

    def test_read_only_meters_block_submission_when_provider_limit_is_spent(self):
        self.meters["weekly"] = {"status": "rate-limited", "percent": 100}
        report = self.run_grade()
        self.assertEqual((report["submitted"], report["stop_reason"]), (0, "rate_limited"))
        self.assertEqual([call[0] for call in self.calls], ["GET"])
        self.assertEqual(self.records(), {})

    def test_provider_halts_keep_observed_usage_and_do_not_retry(self):
        self.write_plan(self.rows[0])
        for expected in ("balance_billing", "missing_accounting", "unexpected_model", "reservation_exceeded",
                         "rate_limited", "redirect_refused", "transport_error"):
            with self.subTest(expected=expected):
                self.results = self.results.with_name(f"{expected}.sqlite")
                self.calls.clear()

                def reply(row_id):
                    self.assertEqual(self.records()[row_id]["status"], "pending")
                    body = _result(row_id)
                    if expected == "balance_billing":
                        body["usage"]["opencode"]["billing_source"] = "balance"
                        body["usage"]["cost"] = 0.000348
                    if expected == "missing_accounting":
                        del body["usage"]["opencode"]["allowance"]
                    if expected == "unexpected_model":
                        body["model"] = "different-model"
                    if expected == "reservation_exceeded":
                        # The standard prompt count can omit billed cache reads.
                        body["usage"]["opencode"]["tokens"]["cache_read"] = 500
                    if expected == "rate_limited":
                        return 429, {"error": {"message": _KEY}}, {}
                    if expected == "redirect_refused":
                        return 307, body, {"Location": "https://wrong.invalid/never"}
                    if expected == "transport_error":
                        raise requests.ConnectionError(f"sensitive failure: {_KEY}")
                    return 200, body, {}

                self.reply = reply
                report = self.run_grade()
                self.assertEqual((report["stop_reason"], report["error"], report["graded"]), (expected, 1, 0))
                record = self.records()["row-0"]
                self.assertIsNone(record["verdict_json"])
                self.assertEqual(record["error"], expected)
                if expected == "balance_billing":
                    self.assertEqual(record["billing_source"], "balance")
                    self.assertEqual(record["cost"], 0.000348)
                self.assertNotIn(_KEY.encode(), self.results.read_bytes())
                resumed = self.run_grade()
                self.assertEqual((resumed["submitted"], resumed["stop_reason"]), (0, "plan_exhausted"))
                self.assertEqual([call[0] for call in self.calls], ["GET", "POST"])

    def test_rate_limit_does_not_enqueue_more_than_in_flight_concurrency(self):
        requests_arrived = Barrier(2, timeout=5)

        def reply(row_id):
            requests_arrived.wait()
            return 429, {}, {}

        self.reply = reply
        report = self.run_grade(concurrency=2)
        self.assertEqual((report["stop_reason"], report["submitted"], report["error"]), ("rate_limited", 2, 2))
        self.assertEqual(set(self.records()), {"row-0", "row-1"})

    def test_interruption_persists_in_flight_outcomes_and_submits_nothing_more(self):
        with patch.object(grade_go, "wait", side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):
                self.run_grade(concurrency=2)
        self.assertEqual({row_id: record["status"] for row_id, record in self.records().items()}, {
            "row-0": "graded", "row-1": "graded",
        })
        report = self.run_grade(limit=1)
        self.assertEqual((report["submitted"], report["graded"]), (1, 3))
        self.assertEqual(self.calls[-1][1], "row-2")
